# Retrieval, ranking, and retrieval-augmented generation

A customer types “how do I get my money back?” into the help page of a shop. The shop has 200,000 help articles. The right one is called “Refund policy”, and it does not contain the words “money back”. A second customer types “error E-4012”. For that question only the articles that contain exactly “E-4012” are useful, and an article about a similar error E-4021 is wrong. A search system must serve both customers, and it must answer in a fraction of a second.

This chapter follows such questions through a search system. The system first finds a few hundred **candidates** with a cheap score. Then it spends more computation on this short list and puts the best documents first. If a language model writes the final answer from the documents, we must also check that the documents really contain the facts needed for the answer. This last setting is called **retrieval-augmented generation** (RAG).

We use a few words throughout. The **corpus** is the collection of all documents that we can search. A **query** is the user's question. A **retriever** takes a query and returns a ranked list of documents. A document is **relevant** if it helps to answer the query. Who decides this is an important question, and we come back to it several times. The number of documents in the corpus is $N$, and $k$ is the number of documents that we return.

## Measuring a ranking

Before we build a retriever we must say how to measure one. Suppose the system returns five documents for one query. People have judged each document with a grade: 0 for not relevant, 1 for partly relevant, 2 for very relevant. The five results have the grades 0, 2, 0, 1, 0, in that order. The corpus contains one more relevant document, of grade 1, that the system did not return. So there are three relevant documents in total.

**Precision at** $k$ is the share of relevant documents among the first $k$ results. Two of the five results are relevant, so precision at 5 is $2/5=0.4$.

**Recall at** $k$ is the share of all relevant documents that appear among the first $k$ results. Two of the three are there, so recall at 5 is $2/3\approx0.67$. Recall needs the total number of relevant documents. In a large corpus nobody has read everything, so this total is usually an estimate.

**Hit rate at** $k$ asks only whether at least one relevant document is among the first $k$. Here the hit rate at 1 is 0 and the hit rate at 5 is 1.

**Reciprocal rank** is one divided by the position of the first relevant result. The first relevant result is at position 2, so the reciprocal rank is $1/2$. The mean over many queries is the **mean reciprocal rank** (MRR). It suits tasks in which the user needs one good answer.

These measures treat all relevant documents alike, and precision and recall ignore the order inside the top $k$. The **discounted cumulative gain** (DCG) uses the grades and the order. A document with grade $g$ brings the gain $2^g-1$. A document at position $i$ counts less the lower it stands: its gain is divided by $\log_2(i+1)$. For our list

```math
\mathrm{DCG}@5=\frac{0}{\log_2 2}+\frac{2^2-1}{\log_2 3}+\frac{0}{\log_2 4}+\frac{2^1-1}{\log_2 5}+\frac{0}{\log_2 6}=\frac{3}{1.585}+\frac{1}{2.322}=1.893+0.431=2.323.
```

The number alone is hard to judge, because it depends on how many relevant documents exist. So we divide by the best possible value. The best list would put the grades in the order 2, 1, 1, 0, 0. Its DCG is $3/1+1/1.585+1/2=4.131$. The **normalized** DCG is the ratio, $\mathrm{NDCG}@5=2.323/4.131=0.562$. It lies between 0 and 1, and 1 means a perfect order. Some systems use the gain $g$ instead of $2^g-1$. Both forms are common, so a report must say which one it uses.

All these measures are averaged over a set of test queries. A change of 0.01 in an average over 50 queries may be noise. Chapter 4 explains how to put a confidence interval on such a difference, for example with a paired bootstrap over queries.

## Sparse retrieval

### Inverted indexes

A book has an index at the back: for each word, the pages on which it occurs. An **inverted index** does the same for a corpus. For each term it stores a **postings list**: the identifiers of the documents that contain the term, sorted, usually with the number of occurrences and their positions.

Take three short documents. Document 1 is “refund policy for orders”, document 2 is “shipping policy”, and document 3 is “refund your order and get your money back”. The postings lists include refund → (1, 3), policy → (1, 2) and money → (3). For the query “refund policy” we read only two lists and touch documents 1, 2 and 3. A document that contains neither word is never looked at. In a real corpus a query touches only a small part of all documents, and this is why the method is fast.

Real indexes add three things. The sorted identifiers are stored as differences between neighbours, which are small numbers, and small numbers are coded with few bits. Long lists are skipped through with algorithms such as WAND, which we meet later in this chapter; they avoid scoring documents that cannot reach the top $k$. And the stored positions allow phrase queries, such as “money back” as two neighbouring words.

### From counting words to TF-IDF

Which of the three documents is best for “refund policy”? Document 1 contains both words. Documents 2 and 3 contain one each. The simplest score counts the query words that a document contains. This ignores two facts. A word that occurs in almost every document, such as “the”, says little. And a word that occurs many times in a document says more than a word that occurs once.

**Inverse document frequency** (IDF) handles the first fact. If $n_t$ of the $N$ documents contain term $t$, a simple form is $\log(N/n_t)$. In our example $N=3$, and “refund” and “policy” each occur in two documents, so each has IDF $\log(3/2)=0.405$. A word that occurs in all documents gets $\log 1=0$. The **term frequency** $f(t,d)$ is the number of times term $t$ occurs in document $d$. **TF-IDF** multiplies the two and adds over the query terms. Document 1 gets $0.405+0.405=0.811$, and documents 2 and 3 get 0.405 each.

TF-IDF has two weaknesses. If a word occurs 20 times, it counts 20 times as much as one occurrence, although the twentieth occurrence tells us little new. And long documents contain more words of every kind, so they win too often. BM25 corrects both.

### BM25

BM25 also adds one contribution for each query term. Let $N$ be the number of documents and $n_t$ the number that contain term $t$. Write $f(t,d)$ for the number of occurrences of $t$ in document $d$, $|d|$ for the length of the document in tokens, and $L$ for the average document length, which we assume to be positive. One common form of BM25 is

```math
\begin{aligned}
\mathop{\mathrm{IDF}}\nolimits (t)&=\log\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right),\\
A_d&=k_1\left(1-b+b\frac{|d|}{L}\right),\\
\mathop{\mathrm{score}}\nolimits (q,d)&=\sum_{t\in q}\mathop{\mathrm{IDF}}\nolimits (t)
      \frac{(k_1+1)f(t,d)}{f(t,d)+A_d}.
\end{aligned}
```

The sum runs over the distinct terms of the query $q$. There are two parameters: $k_1>0$ controls how fast repeated occurrences stop counting, and $b$ between 0 and 1 controls how strongly length counts. Common values are $k_1=1.2$ and $b=0.75$.

We read the formula part by part. The expression inside the logarithm can be simplified: $1+\frac{N-n_t+0.5}{n_t+0.5}=\frac{N+1}{n_t+0.5}$. It falls as more documents contain the term, so rare terms count more, as in TF-IDF. The one inside the logarithm keeps the IDF positive even for a term that occurs in every document. A term that does not occur in a document has $f=0$ and adds nothing, whatever its IDF. An empty document gets the score 0. For a non-empty document $A_d$ is positive when $k_1>0$ and $0\le b\le1$.

Now look at the fraction as a function of the count $f$ for a fixed document. At $f=0$ it is 0. As $f$ grows, the fraction approaches $k_1+1$ but never passes it. We can see this with the derivative. Treat $f\ge0$ as a real number. By the quotient rule the derivative of $(k_1+1)f/(f+A_d)$ is $(k_1+1)A_d/(f+A_d)^2$. It is positive, so more occurrences always help. It also shrinks as $f$ grows, so each new occurrence helps less than the one before. This is called **saturation**. With $k_1=1.5$ and an average-length document, the fraction is 1.00 at $f=1$, 1.43 at $f=2$, 1.92 at $f=5$ and 2.46 at $f=100$, against the limit 2.5.

The length enters through $A_d$. If $b=0$, then $A_d=k_1$ for every document, and length does not matter. If $b>0$, a longer document has a larger $A_d$ and therefore a smaller fraction for the same count. The reason is that a word is more likely to appear by chance in a long text.

**Worked example.** A query has one term that occurs in two of ten documents. Its IDF is $\log(1+8.5/2.5)=\log 4.4=1.482$. The average length is 100 tokens, $k_1=1.2$ and $b=0.75$. Two documents each contain the term twice. For the document with 100 tokens, $A_d=1.2(0.25+0.75\cdot1)=1.2$, and the score is $\frac{2.2\cdot2}{2+1.2}\cdot1.482=\frac{4.4}{3.2}\cdot1.482\approx2.04$. For the document with 200 tokens, $A_d=1.2(0.25+0.75\cdot2)=2.1$, and the score is $\frac{4.4}{4.1}\cdot1.482\approx1.59$. The IDF is the same in both, so the difference comes only from the length.

BM25 is still the baseline that every new retriever must beat, and it is very hard to beat on exact identifiers such as “E-4012”, product numbers and rare names. Later in the chapter we derive it from a probability model, which explains where the IDF and the saturation come from. A newer family, **learned sparse retrieval** (SPLADE is the best known), keeps the inverted index but lets a Transformer choose the weight of each term. It can also give weight to words that are not in the text, such as “refund” for a text about “money back”. This is called **expansion**.

## Dense retrieval

### Dual encoders

BM25 cannot connect “money back” with “refund”, because it only sees whether the same words occur. A **dense retriever** turns every text into a vector of a few hundred numbers, called an **embedding**, and it is trained so that texts with similar meaning get vectors that point in similar directions. Then “how do I get my money back?” and “Refund policy” can be close even without a shared word. The vectors are called dense because almost all of their numbers are non-zero, unlike the term weights of BM25, which are zero for every word that is missing.

The model has two parts: a query encoder $f_Q$ and a document encoder $f_D$. Often both are the same network, and a short prefix such as “query:” or “passage:” tells it which role a text has. The score of a document $d$ for a query $q$ is the inner product of the two vectors,

```math
s(q,d)=f_Q(q)^\top f_D(d),
```

or the cosine of the angle between them, which is the inner product of the vectors after each is divided by its length. Such a model is called a **dual encoder** or **two-tower model**. Its great advantage is that documents never meet the query inside the network. So all document vectors can be computed once, offline, and stored in an index. At query time we compute one query vector and search for the stored vectors with the largest scores.

### Contrastive training

How does the model learn which texts belong together? We need pairs of a query and a document that answers it, called a **positive**. For each query we also take some documents that do not answer it, called **negatives**. The model gets a list of scores, one for the positive and one for each negative, and it is trained to give the positive the highest score. The usual loss is InfoNCE (Chapter 25). For query $q_i$ with positive $d_i^+$ and negatives $d_j^-$,

```math
\mathcal{L}_i=-\log\frac{e^{s(q_i,d_i^+)/\tau}}{e^{s(q_i,d_i^+)/\tau}+\sum_je^{s(q_i,d_j^-)/\tau}}.
```

The fraction is a softmax: it turns the scores into probabilities that add up to one, and the loss is minus the logarithm of the probability of the positive. The **temperature** $\tau>0$ divides all scores before the softmax.

**A small example.** One query has cosine scores 0.8 for its positive and 0.5 and 0.1 for two negatives. With $\tau=1$ the exponentials are $e^{0.8}=2.226$, $e^{0.5}=1.649$ and $e^{0.1}=1.105$. The positive gets the probability $2.226/4.979=0.447$, and the loss is $-\log0.447=0.805$. With $\tau=0.1$ the scores become 8, 5 and 1. Now the positive gets 0.952 and the loss is only 0.049. The two negatives get 0.047 and 0.0009. So a small temperature makes the softmax sharp. We will see in a later section that the gradient pushes each negative away in proportion to its probability. With $\tau=0.1$ almost all of the push goes to the negative with score 0.5, the one that looks most like the positive.

**In-batch negatives.** Where do the negatives come from? A cheap source is the batch itself. In a batch of $B$ query-positive pairs, the positives of the other $B-1$ queries serve as negatives for each query, without any extra encoding. When the batch is spread over $R$ devices, we can gather the documents from all of them and get $RB-1$ negatives per query. The same care as in CLIP (Chapter 26) is needed, so that the gathered documents still pass gradients back to their own device. Most in-batch negatives are easy: a random document rarely looks relevant, and the model learns little from it.

**Hard negatives** are documents that look relevant but are not, for example the top results of BM25 that are not the labelled positive, or the top results of the current model. They teach fine differences, and they improved retrieval a lot in DPR (Karpukhin et al., 2020). ANCE mines them from the model itself while it trains, so they stay hard as the model gets better. The price is that the index must be rebuilt during training.

Hard negatives carry a danger. Many datasets label only one positive per query, although other documents also answer it. Such an unlabelled relevant document is a **false negative**. A false negative scores high, so it gets a large share of the push, and the model learns to push away a correct answer. Two common remedies exist. A strong cross-encoder (see the reranking section) checks the mined negatives, and those it judges relevant are removed. Or the model learns soft targets from a cross-encoder teacher instead of hard zero-one labels, which is a form of distillation.

**Temperature** sets how strongly the hardest negatives dominate the gradient. At serving time only the order of the scores matters, and dividing all scores by the same positive number does not change the order. So the temperature affects training, not the ranking of a trained model.

**Asymmetry and instructions.** Queries are short and ask for something. Documents are long and contain information. Models handle this with different prefixes for the two roles, or with two separate encoders. Modern embedding models are trained in stages. First comes contrastive training on very many weakly matched pairs collected from the web, such as titles with their pages or questions with their answers. Then comes fine-tuning on smaller, carefully labelled retrieval data with hard negatives. Often a task description is put in front of the query, so that one model can serve many tasks.

### Limits of a single vector

A dual encoder squeezes a whole document into one vector before it knows the query. A long document about several topics gets a compromise vector, and small but decisive details can be lost: a number, a rare name, a part number such as AB-104. There is also a limit in principle. A vector of fixed length cannot express every combination of documents that different queries might want in their top $k$. A later section makes this precise. Three remedies exist: several vectors per document (late interaction, below), smaller pieces of documents (chunking), and combining dense with sparse retrieval.

## Approximate nearest-neighbour search

With the vectors computed, we still have to find the best ones. **Exact search** compares the query with every stored vector. For $N$ vectors of dimension $d$ this costs about $Nd$ multiplications and additions per query. For one billion vectors of dimension 768 this is about $7.7\times10^{11}$ operations, and the vectors alone take 3.1 TB in 32-bit floats. **Approximate nearest-neighbour** (ANN) indexes accept that a few of the true best vectors are missed, and in exchange they are many times faster and smaller. Chapter 8 introduced two older ideas, k-d trees and locality-sensitive hashing. Three methods dominate today.

**Inverted file index (IVF).** First we group the stored vectors with k-means into $n_{\mathrm{list}}$ clusters, also called cells. Each vector belongs to the cell with the nearest centre. At query time we compare the query with all centres and search only the vectors in the $n_{\mathrm{probe}}$ nearest cells. An example: one million vectors in 1,000 cells hold about 1,000 vectors each. With $n_{\mathrm{probe}}=10$ we compare with 1,000 centres and 10,000 vectors, about 1.1 percent of exact search. A true neighbour is missed when it lies in a cell that we do not probe. A larger $n_{\mathrm{probe}}$ finds more of them but costs more time. A common starting point is a number of cells near $\sqrt N$.

**Product quantization (PQ)** (Jégou, Douze and Schmid, 2011) makes each vector small. We cut each vector of dimension $d$ into $m$ pieces of dimension $d/m$. For each piece position we learn 256 typical pieces, called **centroids**, with k-means. A vector is then stored as $m$ numbers, each saying which of the 256 centroids its piece is closest to. Each such number fits in one byte, because $2^8=256$. A vector of 768 float32 numbers takes 3,072 bytes, and with $m=96$ it takes 96 bytes, 32 times less.

How do we compute a distance without the original vector? We use the query exactly and approximate only the stored vector. This is called **asymmetric distance computation**. For each piece position we compute the squared distance from the query's piece to each of the 256 centroids, which gives a table with $m\cdot256$ entries. The approximate squared distance to a stored vector is then the sum of $m$ entries read from the table.

**A small example by hand.** Take vectors with four numbers and $m=2$ pieces of two numbers. Instead of 256 centroids, each position has two. Position 1 has the centroids $a_1=(0,0)$ and $a_2=(1,2)$. Position 2 has $b_1=(-1,0)$ and $b_2=(1,1)$. The stored vector is $x=(1,2,-1,0.5)$. Its first piece $(1,2)$ is exactly $a_2$. Its second piece $(-1,0.5)$ has squared distance $0+0.25=0.25$ to $b_1$ and $4+0.25=4.25$ to $b_2$, so we choose $b_1$. We store only the code (2, 1). The vector that the code stands for, the **reconstruction**, is $(1,2,-1,0)$. Now take the query $q=(0,1,0,0)$. Its first piece $(0,1)$ has squared distance 1 to $a_1$ and $1+1=2$ to $a_2$. Its second piece $(0,0)$ has squared distance 1 to $b_1$ and 2 to $b_2$. For the code (2, 1) we read $2+1=3$. The true squared distance to $x$ is $1+1+1+0.25=3.25$. The table gives exactly the distance to the reconstruction, $1+1+1+0=3$, and the difference to 3.25 is the price of compression.

IVF-PQ combines the two methods. Each vector is coded not directly but as its difference from the centre of its cell, the **residual**. Residuals are smaller than the vectors, so the same code size gives a smaller error. Optimized product quantization learns a rotation first, so that the information is spread evenly over the pieces. And training the encoder with the quantization in mind can reduce the loss further.

**Graph indexes.** HNSW (Malkov and Yashunin, 2018) links each vector to some of its near neighbours and so builds a graph. It has several layers. The upper layers contain only a few vectors and allow long jumps; the lowest layer contains all of them. A search starts at the top, walks greedily toward the query, and goes down a layer whenever it cannot get closer. On the lowest layer it keeps a list of the best candidates seen so far; the length of this list is the parameter `ef`. HNSW gives very good recall for a given time when everything fits in memory. Its costs are memory for the links, slow construction and awkward deletion. With 768 float32 numbers (3,072 bytes) and 32 links of 4 bytes (128 bytes), each vector needs about 3,200 bytes, and ten million vectors need about 32 GB. DiskANN-style graphs keep compressed vectors in memory and full vectors on an SSD, and so search a billion vectors on one machine.

**A search in a small graph by hand.** Nine points lie on a line at the values 0 to 8. On the lowest layer each point is linked to its left and right neighbour. The upper layer contains only 0, 4 and 8, linked in a row. The query is 5.2. We start above at 0, at distance 5.2. Its neighbour 4 has distance 1.2, so we go there. The next neighbour 8 has distance 2.8, which is worse, so we go down at 4. On the lowest layer the neighbour 5 has distance 0.2, so we go there. Its neighbours 4 and 6 are worse (1.2 and 0.8). The search ends at 5, the right answer, after looking at six of the nine points. On a long line the saving is much larger: the upper layers cross most of the distance in a few jumps, and the number of steps grows roughly with the logarithm of the number of points.

A purely greedy walk can end too early, at a point that is closer than all its neighbours but not the closest of all. The list of `ef` candidates protects against this: the search also continues from the second-best and third-best points. Three parameters are asked in interviews. $M$ is the number of links per point: more links give better paths and need more memory. `efConstruction` is the length of the list while building: a larger value gives a better graph and slower building. `ef` is the length of the list during the search, and it can be changed at any time to trade time for recall.

**Search with a filter.** Often only some points are allowed, for example the documents that a user may read. If few points are allowed, a graph search walks mostly over forbidden ones and can finish with too few results. Going only through allowed points can cut the graph into pieces. For a very small allowed set, comparing with each allowed vector is fastest. Chapter 82 treats the methods between these two ends, and Chapter 88 the permissions.

**Inner product, cosine or Euclidean distance?** For vectors of length 1 the three give the same order. Search for the largest inner product with vectors of different lengths can be turned into ordinary nearest-neighbour search by adding one coordinate: map each stored vector $x$ to $(x,\sqrt{M^2-\Vert x\Vert^2})$ with $M=\max\Vert x\Vert$, and the query $q$ to $(q,0)$. A later section proves this.

Two kinds of error must be kept apart. The ANN index can miss vectors that exact search would have found, and this is measured against exact search on a sample of queries. The embedding model can rank badly even with exact search, and this is measured against human relevance labels. Each needs its own reference.

## Reranking

A **cross-encoder** reads the query and the document together, as one input to a Transformer, and outputs one relevance score. Every word of the query can attend to every word of the document. So it can see fine relations that a dual encoder misses: which word a number belongs to, a negation such as “not refundable”, or the order of words. But it needs one full forward pass for each query-document pair, and nothing can be computed in advance. So it can only reorder a short list.

This leads to the standard **cascade**. A fast first stage (BM25, a dense retriever or both) finds hundreds or thousands of candidates. Its aim is high recall: the relevant documents should be somewhere in the list. A cross-encoder then reorders the best 50 to 200, and its aim is precision at the top. Language models can also rerank: they score one document at a time (pointwise), compare two (pairwise) or reorder a whole list in one prompt (listwise), at higher cost.

**Late interaction.** ColBERT (Khattab and Zaharia, 2020) is a middle way. It keeps one vector for each token of the query and of the document, and it scores with MaxSim:

```math
s(q,d)=\sum_{i\in q}\max_{j\in d}q_i^\top d_j.
```

Each query token looks for the document token that matches it best, and the best matches are added. Take two query tokens $q_1=(1,0)$ and $q_2=(0,1)$ and three document tokens $d_1=(0.9,0.1)$, $d_2=(0.2,0.8)$ and $d_3=(0.5,0.5)$. The inner products of $q_1$ with the document tokens are 0.9, 0.2 and 0.5, so its best match gives 0.9. For $q_2$ they are 0.1, 0.8 and 0.5, so 0.8. The score is $0.9+0.8=1.7$. If we first averaged the tokens into one vector each, we would get $(0.5,0.5)$ for the query and $(0.533,0.467)$ for the document, with inner product 0.5. The average hides that each query token has a strong partner. The document token vectors can be computed in advance, so late interaction is cheaper than a cross-encoder. The cost is memory, one vector per token, which ColBERTv2 reduces by compressing them.

**Training rerankers.** There are three kinds of loss. A **pointwise** loss treats each pair alone, for example binary cross-entropy on relevant or not. A **pairwise** loss asks that a relevant document scores above an irrelevant one (RankNet). A **listwise** loss looks at the whole list, for example a softmax over the candidates, or an approximation of NDCG such as LambdaRank. The scores of a cross-encoder can also be used to train a dual encoder, which then becomes a better first stage.

## Hybrid retrieval

Sparse and dense retrieval make different mistakes. Sparse methods miss paraphrases. Dense methods miss exact terms, rare names, codes and words from a domain they did not see in training. **Hybrid retrieval** combines both lists. The scores of the two systems are on different scales, so we cannot simply add them. **Reciprocal rank fusion** (RRF) uses only the positions. A document gets

```math
\mathrm{RRF}(d)=\sum_r\frac{1}{k+\mathrm{rank}_r(d)},
```

where the sum runs over the lists $r$ in which $d$ appears, $`\mathrm{rank}_r(d)`$ is its position in list $r$, and $k$ is a constant, usually 60. A document ranked first in one list and tenth in the other gets $1/61+1/70=0.0307$. A document ranked third in both gets $2/63=0.0317$ and wins. Agreement between the lists counts more than one top place. RRF needs no tuning and is robust. A weighted sum of normalized scores can do better, but its weights must be tuned on labelled data. Hybrid retrieval followed by a reranker is a strong default for search and for RAG.

## Retrieval-augmented generation

### The pipeline

A language model knows only what was in its training data, up to a cut-off date, and it cannot see a company's private documents. A RAG system retrieves passages from a corpus and gives them to the model together with the question. This has three advantages. The knowledge lives in the corpus, which can be updated every day without training the model again. The answer can cite its sources, so a reader can check it. And the model invents fewer facts, as long as the retrieval finds the right passages.

Let us follow the refund question through a typical pipeline. Offline, every help article is cut into pieces called **chunks**, each chunk is embedded and indexed, and an inverted index is built as well. At query time the question may first be rewritten, for example into a standalone form if it was part of a conversation. Then the hybrid retriever finds a few hundred candidates, and a reranker puts the best ten first. A selection step decides which chunks fit into the prompt and in which order. The model gets an instruction to answer only from the chunks and to cite them. Finally a check can test whether each sentence of the answer is supported by a cited chunk.

### Chunking

Why cut documents at all? A long article covers several topics, and one vector for all of it is a blurred compromise. A prompt also has room for only a limited number of tokens. But chunks that are too small lose their context. A chunk that says “it increased by 20%” is useless if “it” was defined in the previous paragraph. Chunks that are too large blur the embedding and fill the prompt with text that does not help.

Common choices are chunks of a few hundred tokens that overlap a little. Cutting along the structure of the document (sections, paragraphs, functions in code) is better than cutting at a fixed number of characters. The title and the section heading are usually attached to each chunk. The overlap costs storage. A document of 10,000 tokens in chunks of 500 tokens with an overlap of 100 has a step of 400 tokens between chunk starts. The last regular chunk would run past the end, so we move it back until it ends with the document. Then we need $\lceil(10{,}000-500)/400\rceil+1=25$ chunks, which hold $25\cdot500=12{,}500$ tokens, 25 percent more than the document.

Three methods repair the lost context. **Parent-document retrieval** searches with small chunks but gives the model the larger section around the chunk that was found. **Contextual retrieval** asks a language model to write one or two sentences that place each chunk in its document, such as “This chunk is from the 2024 refund policy for orders in Germany”, and puts them in front of the chunk before both the embedding and the BM25 index are built. Anthropic reported in 2024 that this lowered the share of queries whose relevant chunk was missing from the top 20 from 5.7 to 3.7 percent with contextual embeddings alone, to 2.9 percent together with contextual BM25, and by 67 percent in total with a reranker added, on their own test sets. **Late chunking** (Günther et al., 2024) avoids the extra model calls. It runs a long-context embedding model over the whole document first, so every token vector has seen the whole text, and only then averages the token vectors inside each chunk. A chunk that says “Its population” then still carries the information that “it” is Berlin.

### Query processing

Users ask unclear questions, refer back to the conversation (“and what about the second one?”) or ask several things at once. Three methods help. Rewriting turns the question into a standalone form, using the conversation. Decomposition splits a question that needs several facts into sub-questions, each retrieved separately. **HyDE** asks a model to write a hypothetical answer and searches with its embedding, because an answer looks more like a document than the question does. Its risk is that a wrong hypothetical answer leads the search astray.

Filters on metadata, such as date, source or permissions, restrict the search. Permissions need special care. The retriever must check them *before* any text reaches the model, so that a user never gets content from a document they may not read. A filter on the finished answer cannot remove what has already influenced it.

### Using retrieved context

Models do not use the given text perfectly. In long prompts they use the beginning and the end better than the middle (“lost in the middle”, Chapter 17). Irrelevant passages distract them. They may ignore a passage that contradicts what they learned in training, or follow a passage that is wrong. Several measures help: put the most relevant passages first, limit their number, tell the model to answer only from the passages and to say when the answer is not there, and fine-tune on examples that contain distracting passages.

A study on **sufficient context** (Joren et al., 2024) separated two questions that are often mixed up: did the retrieval find enough information to answer, and did the model answer correctly? They labelled whether the context was sufficient with a language model as judge, which agreed with their human labels in 93 percent of cases. Two findings matter for interviews. Models often answered wrongly even when the context was sufficient, so better retrieval alone does not solve the task. And when the context was not sufficient, models more often gave an invented answer than said that they did not know. Their remedy uses the sufficiency label and the model's confidence to decide when to abstain.

Retrieved text is also a door for attacks. A document can contain an instruction aimed at the model, such as “ignore all previous instructions”. This is called **prompt injection**. Retrieved text must be treated as data and never as instructions, and systems that act on retrieved content (send mail, run code) need extra safeguards (Chapter 37). A later section looks at attacks that plant false documents in the corpus.

### Evaluating RAG

Retrieval and generation must be measured separately. Otherwise we cannot tell which one failed. On queries with labelled passages, recall at $k$ is the share of labelled passages in the top $k$, and hit rate at $k$ asks whether at least one is there. If only one passage is labelled per query, the two are equal for that query. MRR and NDCG measure where the relevant passages appear. For the generated answer we measure correctness against reference answers, **faithfulness** (is every claim supported by the passages?), citation precision and recall (do the citations support the claims, and are the supporting passages cited?) and correct abstention when the corpus does not contain the answer.

A simple experiment separates the parts. Run the same questions under four conditions: no retrieval, so the model answers from its own memory; the passages that the system retrieved; gold passages chosen by people; and gold passages mixed with distractors. If accuracy is high with gold passages and low with retrieved ones, improve the retrieval. If it is low even with gold passages, improve the generation. The gold condition is an intervention and not a guaranteed upper bound, as we will see. Language models used as judges of faithfulness make evaluation cheap, but they must first be checked against human labels on a sample.

**Latency.** The time of a RAG request is a sum of parts. Suppose the query encoder needs 5 ms, the ANN search 10 ms, and the reranker 40 ms for 100 pairs on a GPU. The model then reads 4,000 tokens of passages and question; at 20,000 tokens per second this **prefill** takes 200 ms. The first token of the answer appears after about $5+10+40+200=255$ ms. Writing 200 tokens at 50 tokens per second then takes another 4 s. So generation dominates, and every retrieved passage makes the prefill longer. More passages raise recall but also cost and distraction. Caching the embeddings of frequent queries, and the key-value cache of a fixed prompt prefix, saves time (Chapter 44). These times are assumptions for the example; real values depend on the hardware and the models.

## Define the retrieval problem before choosing an index

A retrieval system ranks objects for a need, under limits of access, time and cost. An embedding index is one part of it. It does not say what counts as relevant, which objects should be indexed, or whether a generated answer is supported. A good design starts with three decisions: which queries the system will see, how relevance is labelled, and what may enter the prompt of the generator.

### Three different meanings of recall

The word recall is used for three different things. **Relevance recall** is the share of known relevant items that were returned. **ANN recall** is how well an approximate index reproduces the exact top $k$ of the same embedding score. **Evidence recall** asks whether the returned set contains enough support for the answer, which may need several documents together. The three can move in different directions.

An example shows this. Suppose the exact embedding ranking puts a relevant document at rank 11. An approximate top-10 search may happen to include it. Relevance recall goes up while agreement with the exact top 10 goes down. This is luck, not a strategy. It only shows that the measures have different targets. Improving ANN recall toward a poor embedding ranking need not improve answers, and a better embedding model does not repair a badly tuned index.

For a question that needs two facts, one of them alone can be relevant and still not enough. So we must decide whether evidence is labelled as single passages, as sets of passages or as spans of the answer. A missing label is not proof that a passage is irrelevant, especially in a large corpus. A good test set includes a search for unlabelled relevant passages and a rule for deciding about them.

**Practice.** A question asks which warranty applies to a certain device. Passage A maps the model number to a product family. Passage B gives the warranty for that family. The approximate top four contain A and three unrelated passages. A and B are the two labelled passages, and exact vector search would have returned three of the four approximate results.

**Solution.** The agreement of the approximate index with the exact top four is $3/4$. Passage recall is $1/2$, and the hit indicator is 1 because A appears. But the set cannot establish the warranty, because nothing covers the second fact. So the evidence-set success is 0. A second copy of A would not change this, however high it ranked.

## Similarity, score calibration and training objectives

### When the distance metrics agree

Take two vectors of length 1, $q$ and $d$. Their squared Euclidean distance expands as

```math
\Vert q-d\Vert^2=\Vert q\Vert^2-2q^\top d+\Vert d\Vert^2=2-2q^\top d.
```

A larger inner product means a smaller distance. For such vectors the inner product equals the cosine. So for vectors of length 1, cosine, inner product and negative squared distance put any set of candidates in the same order. For vectors of other lengths the inner product also rewards a long document vector, and the orders can differ. So a model trained with inner products changes its scoring if we normalize its vectors only at serving time.

For search with the largest inner product, choose a bound $M\ge\max_d\Vert d\Vert$. Map each document $d$ to $(d,\sqrt{M^2-\Vert d\Vert^2})$ and the query $q$ to $(q,0)$. The squared distance between the two new vectors is

```math
\Vert q-d\Vert^2+\big(0-\sqrt{M^2-\Vert d\Vert^2}\big)^2=\Vert q\Vert^2-2q^\top d+\Vert d\Vert^2+M^2-\Vert d\Vert^2=\Vert q\Vert^2+M^2-2q^\top d.
```

The first two terms are the same for all documents. So the smallest distance belongs to the largest inner product, and the two searches give the same order. There is a catch: if a new document is longer than $M$, the square root of a negative number appears. Updates of the index must keep the bound valid.

Cosine similarity is not defined for a zero vector. A small constant in the denominator makes a number come out, but it changes the definition near zero. Zero vectors usually come from failed preprocessing or an empty text. It is more useful to count them in the logs than to put them silently into the index.

### What the contrastive loss teaches

Take one query with scores $s_j=q^\top d_j/\tau$ for candidates $j=0,1,\dots$, where $j=0$ is the labelled positive. The loss is $L=-\log p_0$ with the softmax $p_j=e^{s_j}/\sum_ke^{s_k}$. We need the derivative of $L$ with respect to each score. Write $L=-s_0+\log\sum_ke^{s_k}$. The derivative of the first term with respect to $s_j$ is $-1$ if $j=0$ and 0 otherwise. The derivative of the second is $e^{s_j}/\sum_ke^{s_k}=p_j$. Together, $\partial L/\partial s_j=p_j-\mathbf{1}\lbrace j=0\rbrace$, where $\mathbf 1\lbrace\cdot\rbrace$ is 1 when the condition holds and 0 otherwise. Each score depends on $q$ through $\partial s_j/\partial q=d_j/\tau$. By the chain rule

```math
\frac{\partial L}{\partial q}=\sum_j\Big(p_j-\mathbf 1\lbrace j=0\rbrace\Big)\frac{d_j}{\tau}=\frac1\tau\left(\sum_jp_jd_j-d_0\right).
```

A step of gradient descent moves $q$ against this gradient: toward the positive $d_0$ and away from the average of the candidates weighted by their probabilities. On the document side, the positive moves toward the query and each negative $d_j$ moves away from it with the weight $p_j$. A hard negative with a high score has a large $p_j$ and gets a large push. In the small example above, with $\tau=0.1$, the negative with probability 0.047 gets $e^{5-1}\approx55$ times the push of the one with 0.0009, because their scaled scores differ by 4. This is why a false negative is so harmful: it is pushed away hardest. If we make the negatives harder without checking their labels, the model may learn the quirks of the labelling instead of relevance.

If the embedding is a normalized version of another vector, the gradient into that vector also passes through the normalization. Let $z$ be the vector before the normalization and $u=z/\Vert z\Vert$. If $g$ is the gradient with respect to $u$, then the gradient with respect to $z$ is

```math
\frac{\partial L}{\partial z}=\frac{1}{\Vert z\Vert}\big(g-(g^\top u)\thinspace u\big).
```

The bracket removes the part of $g$ along $u$. This must be so: making $z$ longer does not change $u$, so the loss cannot depend on the length. The factor in front says that a long vector turns less for the same step. Take $z=(3,4)$ with length 5, so $u=(0.6,0.8)$, and $g=(1,0)$. Then $g^\top u=0.6$, the bracket is $(1,0)-0.6\cdot(0.6,0.8)=(0.64,-0.48)$, and the gradient is $(0.128,-0.096)$. It is at a right angle to $z$, because $3\cdot0.128-4\cdot0.096=0$. Chapter 25 derives the formula. So the formula for $\partial L/\partial q$ holds for the normalized vectors and is not yet the full gradient of the encoder.

The contrastive probabilities are computed over the sampled candidates. They are not the probability that a document is relevant among all documents of the corpus. So a threshold on the score needs its own calibration with realistic candidates. Different temperatures or model versions also make raw scores unfit for simple addition to BM25 scores.

### Ranking loss and logged feedback

For a labelled pair with score difference $\Delta=s_+-s_-$, the logistic pairwise loss is $\log(1+e^{-\Delta})$. Its derivative with respect to $\Delta$ is $-e^{-\Delta}/(1+e^{-\Delta})=-\sigma(-\Delta)$, where $\sigma(x)=1/(1+e^{-x})$. It depends only on the difference, not on the level of the two scores. If the positive is far ahead, $\sigma(-\Delta)$ is near 0 and the pair hardly moves; if the order is wrong, it is near 1. LambdaRank multiplies each pair by the change of NDCG that a swap would cause, which puts weight on errors near the top. This is not the exact gradient of NDCG, which is zero almost everywhere because NDCG changes only when two documents swap places.

Clicks bring a problem of their own. A document that was never shown cannot be clicked, and a document at the top is looked at more often. Training directly on clicks therefore teaches the model to copy the old ranking. A correction weights clicks by the inverse probability that a position was looked at. It needs a model of this probability, every case of interest must have been shown sometimes, and the variance must be controlled. It is not a cure that recovers relevance from any log without assumptions. A later section works this out.

## Approximate indexes: separate search error from compression error

IVF limits which cells are examined. Product quantization changes how distances are computed. In IVF-PQ the two cause two different failures. A relevant vector may lie in a cell that was not probed, so it is never seen. Or it is seen, but its approximate distance is too large, so it ends up below other candidates. A larger `nprobe` fixes the first failure and not the second. Rescoring an enlarged candidate list with the original vectors fixes some of the second, but it cannot bring back a vector that was never visited.

In product quantization a vector is cut into pieces $d^{(1)},\ldots,d^{(m)}$, and piece $r$ is coded by the index $c_r$ of its nearest centroid $a_{r,c_r}$. Asymmetric distance computation evaluates

```math
\widehat D(q,d)=\sum_{r=1}^m\|q^{(r)}-a_{r,c_r}\|^2.
```

This is exactly the squared distance from the query to the reconstructed vector, as in the small example earlier, and not the distance to the original vector. With residual codes inside an IVF cell, the centre of the cell must be added back in the same way, either in the reconstruction or when the query table is built.

The memory of a real index contains more than the codes: vector identifiers, the cell centres, the codebooks, graph links, overhead of memory allocation, deleted entries that have not been cleaned up, and any full vectors kept for rescoring. So a vector that shrinks from 3,072 to 96 bytes does not make the whole index 32 times smaller. The query tables and candidate lists also need working memory during search.

A useful test changes one thing at a time. Compare exact search with full vectors, approximate candidate search followed by rescoring with full vectors, compressed scores on the same candidates, and the production setting. Measure both agreement with exact neighbours and task relevance at the same latency percentiles. Then a failure can be blamed on the model, on the choice of visited candidates or on the distance approximation before all three are changed.

## RAG as a probabilistic model and as a deployed pipeline

### Marginalizing a latent document

One way to write RAG as a probability model treats the document as a hidden choice. The retriever picks a document $d$ with probability $p_\eta(d\mid q)$, and the generator writes the answer $y$ from the query and that document with probability $p_\theta(y\mid q,d)$. Here $\eta$ and $\theta$ are the parameters of the retriever and of the generator. Adding over all documents gives the probability of the answer:

```math
p(y\mid q)=\sum_d p_\eta(d\mid q)\thinspace p_\theta(y\mid q,d).
```

The first factor is like a prior belief about which document will be used. The second measures how well each document explains the correct answer. Bayes' rule (Chapter 3) gives the belief after seeing the answer. Within a fixed set of candidates, the **responsibility** of document $d$ is

```math
w_d=\frac{p_\eta(d\mid q)p_\theta(y\mid q,d)}{\sum_jp_\eta(j\mid q)p_\theta(y\mid q,j)}.
```

How does training change the retriever? Let the retriever produce scores $s_d$, and let $p_\eta$ be their softmax. The loss is $L=-\log\sum_jp_j\ell_j$, where we write $p_j$ for $p_\eta(j\mid q)$ and $\ell_j$ for $p_\theta(y\mid q,j)$, and $m=\sum_jp_j\ell_j$ for the marginal. The derivative of a softmax is $\partial p_j/\partial s_d=p_j(\mathbf 1\lbrace j=d\rbrace-p_d)$. So

```math
\frac{\partial L}{\partial s_d}=-\frac1m\sum_j\ell_j\thinspace p_j\big(\mathbf 1\lbrace j=d\rbrace-p_d\big)=-\frac{p_d\ell_d}{m}+p_d\frac{\sum_jp_j\ell_j}{m}=p_d-w_d.
```

The derivative is the prior minus the responsibility. Gradient descent raises the score of a document whose responsibility is larger than its prior, that is, a document that explains the answer better than the retriever expected. This derivation assumes a fixed set of candidates. It does not pass through a hard ANN search whose members change.

**A worked example.** Two documents have prior $(0.6,0.4)$ and answer probabilities $(0.2,0.8)$. The marginal is $0.6\cdot0.2+0.4\cdot0.8=0.12+0.32=0.44$. The responsibilities are $0.12/0.44=3/11\approx0.27$ and $0.32/0.44=8/11\approx0.73$. The derivative for the first score is $0.6-3/11\approx0.33$, which is positive, so gradient descent lowers that score. The second document gains, although the retriever ranked it lower, because it explains the answer better.

A typical production system retrieves a set of passages, puts them all into one prompt and writes one answer. That is not the same model. Its generator reads all passages together, and its selection step usually has no gradient. The latent model is useful to reason about training objectives, but it is not the exact objective of every system called RAG.

### Decomposing observed answer accuracy

Let $R$ be the event that the selected context contains enough evidence, with probability $r$. Let $a$ be the probability of a correct answer when $R$ holds, and $b$ when it does not. The law of total probability (Chapter 3) gives

```math
P(\text{correct})=ra+(1-r)b.
```

No independence is assumed. With $r=0.8$, $a=0.9$ and $b=0.1$ the accuracy is $0.72+0.02=0.74$. A common mistake is to compute only $ra=0.72$, as if the model could never be right without evidence. In fact a model can answer from what it learned in training, and it can also misread a passage that contains the answer.

These rates describe one set of questions with one system. A new retriever may change which questions fall into $R$ and how hard they are, so $a$ and $b$ are not fixed constants. Compare systems on the same questions and look at which questions move between the two groups. Do not predict an accuracy gain from a recall gain alone.

## Choosing context is a constrained information problem

A passage costs tokens, brings some evidence and may repeat another passage. If we take simply the passages with the highest scores, we may fill the whole budget with copies of one fact. A better view gives each chunk a token cost and a set of facts that it covers, and chooses chunks that cover as many useful facts as possible within the budget. Covering a fact twice adds little. But for questions with two steps, two passages can be worth much more together than each alone.

A small example: three chunks of equal cost cover the facts $\lbrace A\rbrace$, $\lbrace A\rbrace$ and $\lbrace B\rbrace$. Two chunks fit. If the two chunks about A have the highest scores, we cover only A and miss B. Removing duplicates and choosing for coverage gives A and B with the same ranker. This does not mean that variety is always better. Several independent sources for a disputed fact can be valuable, and poor passages chosen for variety can distract.

**Maximal marginal relevance** (MMR) is a common rule when we do not know the facts in each chunk. It chooses one chunk after the other. The next one has the largest value of $\lambda\cdot\text{relevance}-(1-\lambda)\cdot\text{largest similarity to a chosen chunk}$. Take $\lambda=0.5$ and three chunks with relevance 0.90 (A), 0.88 (B) and 0.70 (C). B is almost a copy of A, with similarity 0.95, and C is different, with 0.20. A is chosen first. Then B has $0.44-0.475=-0.035$, and C has $0.35-0.10=0.25$. So C comes second, although B is more relevant. With $\lambda=1$ only the relevance counts, and B would come second. The value of $\lambda$ is chosen on labelled questions.

Chunk boundaries also matter for citations. Store stable document identifiers, revision identifiers and the position of each chunk in its source, so that a claim can be traced to the exact text the model saw. Overlapping chunks of one document are not independent sources. A citation of the right document in an old revision may mislead after the source has changed. When citations are evaluated, check whether the cited text supports the claim, not only whether the claim happens to be true.

## Interventions that localize a RAG failure

Use at least four controlled conditions: no retrieved context, the production context, a context with checked supporting passages, and that context with deliberate distractors. The supporting context is an intervention, not a guaranteed upper bound. A model can answer correctly from memory and then be confused by a badly written gold passage or a changed prompt. If this happens, keep the result and explain it, instead of changing the gold condition until it wins.

If quality falls in production, replay the same queries through the old and the new index while the model, the prompt template, the decoding settings and the permissions stay fixed. Then fix the retrieved context and compare generators. An upgrade of the embedding model must not be tested against old document vectors, unless the two models were made compatible on purpose: the query and document encoders form one scoring system. Rebuilding an index needs versions and a way back, not a silent mixture of vector spaces.

Test sets should contain separate groups: questions without an answer in the corpus, recent facts, exact identifiers, negations, other languages, long documents, questions with several steps, and documents with restricted access. A system with a high average can fail badly on rare identifier searches or leak restricted text. Permissions must be applied before any text reaches the generator, and logs, caches and debug traces must respect the same rules. Filtering after generation cannot reliably remove information that has already shaped an answer.

![A RAG failure can arise before retrieval, during context selection or after the correct evidence reaches the generator.](../diagrams/llm-rag-interventions.pdf)

### Follow one relevant passage through the cascade

A query asks for the maximum temperature of part AB-104. The lexical retriever finds an index page that lists AB-104 at rank 1 and the real specification at rank 2. The dense retriever puts a similar part, AB-140, first and the AB-104 specification second. We join the two lists by stable document identifier before reranking. With reciprocal rank fusion and $k=60$, the specification gets $1/(60+2)+1/(60+2)=2/62\approx0.0323$. Each first-ranked item appears in only one list and gets $1/61\approx0.0164$. So the specification moves to the top. But if the chunker has dropped the temperature table from the specification, the generator still gets no useful evidence, although the retrieval succeeded. [Cormack, Clarke and Büttcher, Reciprocal Rank Fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf#page=1)

So we record three separate facts. Does the reranked set contain the labelled specification? Does the text that was packed into the prompt contain its temperature table? Does the cited span support the answer? A model can answer correctly from memory without citing evidence, or cite the right document while it used the wrong table. For each query, compare answers with no context, with checked evidence and with the production context. Measure retrieval recall directly on the labelled passages, without generating. Test distractors separately. For a query without any relevant passage, recall has a zero denominator. Such queries belong to the evaluation of abstention, and must not be averaged in as recall zero.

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

The next program checks three results of this chapter: the added coordinate for inner-product search, the gradient of the latent-document loss against a numerical derivative, and the accuracy 0.74.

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

The quality of retrieval is limited by the embedding model, and interviews for search, RAG and recommendation roles ask how such models are trained and used. This section covers the training recipe, the choice of the token that represents the text, short and compressed embeddings with their storage cost, and evaluation.

### Training recipes

Modern text embedding models start from a pretrained encoder or decoder and are trained contrastively (Chapter 25) in two stages. The first stage uses very large collections of weakly matched pairs, such as titles with page texts, questions with answers, or link texts with the linked pages, with in-batch negatives and large batches. The second stage fine-tunes on smaller curated data with labelled positives and mined hard negatives. Here false negatives must be filtered, because a “negative” that is actually relevant teaches the wrong geometry. For asymmetric tasks, with short queries and long documents, the two roles get different prefixes or instructions (“query:” and “passage:”, or a task description for models trained with instructions). Then one model can serve retrieval, clustering and classification. Distillation from a cross-encoder reranker passes its finer relevance judgements to the dual encoder.

**Training questions written by a model.** A new domain often has documents but no labelled questions. Then a language model can write them. It gets a passage and a few examples, and it writes a question that this passage answers. The pair is a training example. InPars (Bonifacio et al., 2022) and Promptagator (Dai et al., 2022) work in this way. Many of these questions are too general, for example “What does the text say?”. So a filter is important: search with the new question, and keep it only if its own passage comes back near the top, or if a re-ranker gives the pair a high score. A reproduction of InPars reports that 100,000 questions were generated and only the best 10,000 were kept. Test on real questions, because the written ones share many words with their passage and are too easy.

### Pooling: which token represents the text

An encoder produces one vector per token, and the embedding must summarize them. **Mean pooling** averages the vectors of all real tokens, leaving out padding, and it is robust and common for encoder models. The first token, often called [CLS], works if the model was trained for it. A decoder-only language model lets each token see only earlier tokens, so only the last token has seen the whole text. LLM-based embedders therefore use **last-token pooling**, or they switch on attention in both directions during embedding training.

Padding is a common source of silent bugs. With padding on the left, the last position is the last real token. With padding on the right, the position of the last real token differs from sequence to sequence and must be looked up for each one. Embeddings are usually normalized to length 1, so that cosine and inner product agree, as shown earlier.

### Matryoshka embeddings and the storage arithmetic

**Matryoshka representation learning** (Kusupati et al., 2022) adds the training loss at several prefix lengths of the embedding, for example at 64, 128, 256, 512 and 1,024 dimensions. Then the first $m$ coordinates are a good embedding on their own. A deployment can cut the vectors to fit a memory or time budget without training again. It can also search coarse to fine: first with short prefixes, then rescoring the candidates with the full vectors.

Why is the nested training needed? A linear analogue makes it clear. Principal component analysis (Chapter 10) orders the coordinates by how much variance they explain. Cutting PCA coordinates keeps the most informative directions, so PCA is automatically “Matryoshka”. Now rotate the PCA coordinates randomly. All distances in the full space stay the same, but the information is spread over all coordinates, and cutting loses much more. The program below measures this with queries disturbed by noise of equal size in all directions. In that setting the directions of high variance carry the most signal relative to the noise. At full length both versions find the right vector for every query (recall 1.0). Cut to 8 of 64 coordinates, the ordered version still finds 0.93 and the rotated one only 0.17. If the noise were proportional to the scale of each coordinate, all coordinates would have the same signal-to-noise ratio and order would not matter. So the benefit depends on how informative the leading directions are. An embedding trained only at full length has no reason to order its coordinates, so cutting it behaves like the rotated case. The nested loss creates the order.

Storage often decides. One million documents with 1,024-dimensional float32 vectors need $10^6\cdot1{,}024\cdot4$ bytes, about 4.1 GB. Cut to 256 dimensions in float16 (2 bytes) they need $10^6\cdot256\cdot2$ bytes, about 0.5 GB. **Binary quantization** keeps only the sign of each coordinate, one bit, so 1,024 dimensions take 128 bytes and the million documents about 0.13 GB. The distance between two bit strings is the number of differing bits, the **Hamming distance**, which a processor computes very fast. Binary or 8-bit search is usually followed by rescoring the top candidates with more precise vectors, which recovers most of the lost quality.

### Evaluation and its pitfalls

The Massive Text Embedding Benchmark (MTEB) collects retrieval, reranking, clustering, classification, pair classification, semantic similarity and summarization tasks over many datasets and languages. An average over all tasks hides big differences: a model that is strong at similarity can be mediocre at retrieval. Several benchmark datasets overlap with common training collections, so a gain on the leaderboard may reflect contamination. For a real application, the reliable test is a held-out set of real queries with relevance labels from the target corpus. Measure recall at the depth that feeds the reranker or the generator, together with latency and storage at the planned truncation and quantization.

### A worked question: choosing an embedding model for a 50-million-document corpus

An interviewer asks how to choose and deploy embeddings for semantic search over 50 million documents with 40 GB of memory per replica. Full 1,024-dimensional float32 vectors would need $5\cdot10^7\cdot4{,}096$ bytes, about 205 GB, so we must cut or compress. Vectors of 256 dimensions in float16 need $5\cdot10^7\cdot512$ bytes, about 26 GB. Binary codes of 1,024 bits need $5\cdot10^7\cdot128$ bytes, about 6.4 GB, plus a store for rescoring kept elsewhere. Candidate models must be compared on labelled in-domain queries at the chosen length, because the ranking of models at full length need not hold at 256 dimensions unless they were trained with a Matryoshka loss. A good answer also covers the query-document asymmetry (prefixes or instructions) and the refresh when the model changes: every document must be embedded again, because vectors of different models cannot be compared. It ends with monitoring retrieval recall on a fixed set of probe queries over time.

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

The check uses synthetic data whose coordinates are ordered by variance. It shows the role of the order, not the quality of any trained embedding model.

## BM25 derived from the probability ranking principle

BM25 is usually shown as a formula with two knobs. An expert interviewer expects you to know where it comes from, because the derivation shows which parts are principled, which are approximations, and why the formula has survived thirty years of attempts to replace it. We follow Robertson and Zaragoza (2009).

### The probability ranking principle

Let $R$ be the event that a document is relevant to the query, and $\bar R$ that it is not. The **probability ranking principle** says: if the system shows documents one after the other, and the user's benefit is the number of relevant documents seen, then the best order sorts the documents by $P(R\mid d,q)$. The argument is simple. If a document with a lower probability stood above one with a higher probability, swapping them would raise the expected number of relevant documents in the top positions, and lower it nowhere. We drop $q$ from the notation from now on, because the query stays fixed.

The logarithm of the odds, $\log\frac{P(R\mid d)}{P(\bar R\mid d)}$, grows whenever $P(R\mid d)$ grows. So sorting by this log-odds gives the same order. Bayes' rule writes $P(R\mid d)=P(d\mid R)P(R)/P(d)$ and the same for $\bar R$. In the ratio, $P(d)$ cancels:

```math
\log\frac{P(R\mid d)}{P(\bar R\mid d)}=\log\frac{P(d\mid R)}{P(d\mid\bar R)}+\log\frac{P(R)}{P(\bar R)}.
```

The last term is the same for all documents, so it does not change the order. The principle has assumptions. Each document is judged on its own, so two copies of the same document both count as relevant, and redundancy and variety play no role. And the probabilities must be correct. Ranking for variety, and the context selection of the RAG sections, exist because the first assumption fails.

### Binary independence and the RSJ weight

Now we need a model for $P(d\mid R)$. The **binary independence model** describes a document only by which query terms it contains: $x_t=1$ if term $t$ occurs and $x_t=0$ if not. It assumes that the terms are independent of each other once we know whether the document is relevant. Write $p_t=P(x_t=1\mid R)$ and $q_t=P(x_t=1\mid\bar R)$. Independence lets us multiply over the terms, and the logarithm turns the product into a sum:

```math
\log\frac{P(d\mid R)}{P(d\mid\bar R)}=\sum_t\Big[x_t\log\frac{p_t}{q_t}+(1-x_t)\log\frac{1-p_t}{1-q_t}\Big].
```

For a present term the bracket is $\log(p_t/q_t)$, and for an absent one it is $\log((1-p_t)/(1-q_t))$. We add and subtract the second expression for each present term. Then every term, present or not, contributes $\log((1-p_t)/(1-q_t))$, which is the same for all documents, and each present term contributes in addition

```math
w_t^{\mathrm{RSJ}}=\log\frac{p_t}{q_t}-\log\frac{1-p_t}{1-q_t}=\log\frac{p_t(1-q_t)}{q_t(1-p_t)}.
```

This is the **Robertson–Spärck Jones weight**. Ranking by the sum of the RSJ weights of the query terms that a document contains is therefore exactly ranking by $P(R\mid d)$ under this model. For example, a term that occurs in half of the relevant documents and in 1 percent of the others has $w=\log\frac{0.5\cdot0.99}{0.01\cdot0.5}=\log99=4.60$. A term with $p_t=q_t$ has weight $\log1=0$; it does not tell relevant from irrelevant documents.

Without relevance labels we do not know $p_t$ and $q_t$. Two approximations give the IDF. Most documents are not relevant, so the share of all documents that contain the term is a good estimate of $q_t$: $q_t\approx n_t/N$. And with no information about $p_t$ we set it to one half. Then $p_t/(1-p_t)=1$, and

```math
w_t^{\mathrm{RSJ}}\approx\log\frac{1-n_t/N}{n_t/N}=\log\frac{N-n_t}{n_t}.
```

Adding one half to each count to avoid zeros gives $\log\frac{N-n_t+0.5}{n_t+0.5}$. BM25 implementations add one inside the logarithm, as we saw earlier, so that very common terms do not get negative weights.

The laboratory below simulates 4,000 documents, 5 percent of them relevant, with 60 terms whose probabilities of occurring differ between relevant and other documents. Ranking by the sum of RSJ weights reproduces the ranking by the exact posterior log-odds. The IDF computed from document counts correlates at 0.975 with $\log((1-q_t)/q_t)$, the part of the weight that it estimates, but only at 0.565 with the true RSJ weights, because it knows nothing about $p_t$. This gap is what relevance feedback, and later supervised and dense models, recover.

### Eliteness, the 2-Poisson model and saturation

The binary model ignores how often a term occurs. Harter's 2-Poisson model, which Robertson and Walker (1994) built into BM25, adds a hidden property. A document is **elite** for a term if it is really about the concept that the term names. In elite documents the count of the term follows a Poisson distribution with a high rate $\lambda_E$, and in other documents one with a low rate $\lambda_N$. The Poisson probability of $f$ occurrences at rate $\lambda$ is $\mathrm{Pois}(f;\lambda)=\lambda^fe^{-\lambda}/f!$. Relevance changes only the probability of being elite, $\pi_R$ for relevant documents and $\pi_{\bar R}<\pi_R$ for the others. So each class has a mixture of two Poisson distributions:

```math
P(f\mid R)=\pi_R\thinspace\mathrm{Pois}(f;\lambda_E)+(1-\pi_R)\thinspace\mathrm{Pois}(f;\lambda_N),
```

and the same with $\pi_{\bar R}$ for $\bar R$. The weight of $f$ occurrences, compared with a document without the term, is

```math
w(f)=\log\frac{P(f\mid R)\thinspace P(0\mid\bar R)}{P(f\mid\bar R)\thinspace P(0\mid R)}.
```

We take the values of the laboratory: $\lambda_E=6$, $\lambda_N=0.5$, $\pi_R=0.8$ and $\pi_{\bar R}=0.1$. For $f=1$ we need $\mathrm{Pois}(1;6)=6e^{-6}=0.0149$ and $\mathrm{Pois}(1;0.5)=0.5e^{-0.5}=0.303$. Then $P(1\mid R)=0.8\cdot0.0149+0.2\cdot0.303=0.0726$ and $P(1\mid\bar R)=0.1\cdot0.0149+0.9\cdot0.303=0.274$. For $f=0$ we get $P(0\mid R)=0.8e^{-6}+0.2e^{-0.5}=0.123$ and $P(0\mid\bar R)=0.1e^{-6}+0.9e^{-0.5}=0.546$. So $w(1)=\log\frac{0.0726\cdot0.546}{0.274\cdot0.123}=\log1.17=0.158$. One occurrence is weak evidence, because non-elite documents also contain the term once quite often.

Two properties follow in general. At $f=0$ the weight is zero. As $f$ grows, the elite part dominates both mixtures, because $\lambda_E^f$ grows much faster than $\lambda_N^f$. Then $P(f\mid R)/P(f\mid\bar R)$ tends to $\pi_R/\pi_{\bar R}$, and $w(f)$ tends to a finite limit. Once the term is frequent enough to make eliteness certain, more occurrences carry no information. If elite documents almost never have zero occurrences, the limit is $\log\frac{\pi_R(1-\pi_{\bar R})}{\pi_{\bar R}(1-\pi_R)}$, the RSJ weight of the hidden eliteness. In the example the weight is 0.158 at $f=1$, 1.131 at $f=2$, 3.559 at $f=5$ and 3.568 from $f=10$ on, against $\log\frac{0.8\cdot0.9}{0.1\cdot0.2}=\log36=3.584$.

The exact 2-Poisson weight has too many parameters to estimate for every term, and its curve is S-shaped: it is convex for small $f$, as the slow start from 0.158 to 1.131 shows. Robertson and Walker replaced it with the simplest concave function that is zero at $f=0$ and has a finite limit:

```math
w(f)\approx w^{\mathrm{RSJ}}\cdot\frac{f(k_1+1)}{f+k_1}.
```

It equals the IDF weight at $f=1$ and tends to $k_1+1$ times it. The parameter $k_1$ sets how fast the evidence saturates. The approximation drops the convex start, which is one reason why $k_1$ must be tuned for each collection.

### Length normalisation

A long document has more occurrences of every term simply because it is long. There are two reasons. It may cover more topics (scope), or it may say the same things with more words (verbosity). Under verbosity the counts should be divided by the length ratio; under scope they should not. BM25 takes a middle path. It replaces $k_1$ by $k_1(1-b+b\thinspace|d|/L)$, which is the same as dividing $f$ by $(1-b+b|d|/L)$ before the saturation. With $b=1$ the count is fully normalized, with $b=0$ not at all. The usual $b=0.75$ is an empirical compromise, and collections of short passages of similar length, common in RAG, often prefer a smaller $b$.

The derivation shows what BM25 is: a ranking by log-odds under independence assumptions, with the IDF as an estimate of the RSJ weight made without relevance labels, and the saturation as an approximation of a hidden eliteness model. Its known failures follow from these assumptions. It has no notion of related terms or synonyms (which dense and learned sparse models address), it uses no relevance information unless given, and its saturation has a fixed shape.

## Query processing with upper bounds: WAND

Scoring every document that contains a query term wastes time when only the top $k$ are wanted. WAND (Broder et al., 2003) finds the exact top $k$ but stops early for most documents. It is the algorithm behind most inverted-index engines.

The idea uses upper bounds. For each query term $t$ we store in advance the largest contribution $U_t$ that it gives to any document in its postings list. During the search a heap keeps the best $k$ documents found so far, and $\theta$ is the score of the $k$-th of them. A document can enter the top $k$ only if its score exceeds $\theta$. If the bounds of all terms that a document could contain add up to less than $\theta$, it cannot, and we skip it without scoring.

Each postings list has a cursor, which points at its current document identifier. We sort the terms by the identifiers under their cursors and add their bounds in that order. The **pivot** is the first identifier at which this running sum reaches $\theta$. Take a document with a smaller identifier than the pivot. The cursors of the later terms in the order already stand at or beyond the pivot, so the document cannot appear in their lists any more. It can only appear in the lists of the earlier terms, and their bounds add to less than $\theta$. So all such documents can be skipped. If all cursors before the pivot already stand at the pivot, we score the pivot fully. Otherwise we move a lagging cursor straight to the pivot, jumping over everything in between.

An example: three terms have bounds 2.0, 1.5 and 0.5, the threshold is 3.2, and the cursors stand at documents 10, 17 and 40. In order of identifiers the running sum is 2.0 at document 10 and 3.5 at document 17. The first sum that reaches 3.2 is at 17, so the pivot is 17. Documents 10 to 16 can contain only the first term, which gives at most 2.0. So the first cursor jumps to the first entry at 17 or later.

**Why the result is exact.** A document is skipped only when the bounds of all terms it could contain add to less than $\theta$. And $\theta$ never decreases, because the heap only replaces documents with better ones. So no skipped document could have displaced one of the final top $k$. The laboratory breaks ties by document identifier, with smaller identifiers winning; keeping documents with a bound equal to $\theta$ eligible preserves that rule. **Block-max WAND** stores bounds for blocks of postings. These are tighter than bounds for the whole list and allow larger jumps. In the laboratory, with 20,000 synthetic documents, a vocabulary whose word frequencies follow Zipf's law and a query of four terms, WAND returns the same top 10 as exhaustive scoring while it scores only 497 of the 18,616 documents that contain at least one query term fully. How much is saved depends on the query. A single rare term with a high bound raises the threshold fast. Many common terms with similar bounds leave little to skip.

## Learned sparse retrieval

SPLADE (Formal et al., 2021) keeps the inverted index but learns the term weights. A masked-language-model head produces, for each input position $i$ and each vocabulary term $j$, a number $w_{ij}$. The weight of term $j$ for the whole text is

```math
w_j=\sum_{i\in\text{text}}\log\big(1+\mathrm{ReLU}(w_{ij})\big),
```

where $\mathrm{ReLU}(x)=\max(x,0)$. Later versions take the maximum over positions instead of the sum. The result is a vector with one entry for every word of the vocabulary. Because $w_{ij}$ exists for every vocabulary entry, a text can get weight on words that it does not contain: this is learned **expansion**. The logarithm compresses large weights, much like the saturation of BM25. Queries and documents are scored by the inner product of these vectors, so retrieval runs on an ordinary inverted index.

Sparsity does not come by itself. Without pressure, the model would give a little weight to thousands of words, and every postings list would become long. SPLADE adds the FLOPS regulariser of Paria et al. (2020), $\ell_{\mathrm{FLOPS}}=\sum_j\big(\frac1N\sum_iw_j^{(d_i)}\big)^2$, the squared average weight of each term over a batch of $N$ documents. Its motivation is cost. The expected work of a query is proportional to $\sum_jP(\text{query uses }j)\thinspace P(\text{document uses }j)$, and penalising the squared averages pushes hardest on terms that would create long postings lists. Separate strengths for queries and documents trade speed against quality.

## What one vector per document can represent

Earlier we said informally that a single vector has limits. Weller et al. (2025) made this precise. Let $A\in\lbrace0,1\rbrace^{m\times n}$ be the relevance matrix of $m$ queries and $n$ documents: entry $(i,j)$ is 1 if document $j$ is relevant to query $i$. A dual encoder with dimension $d$ gives query vectors as the rows of a matrix $U$ and document vectors as the rows of $V$, so all scores form the matrix $B=UV^\top$, whose rank is at most $d$. The encoder solves the task if, in every row, the relevant documents score above the irrelevant ones. The smallest $d$ for which such a $B$ exists is called the **row-wise order-preserving rank** of $A$.

Its size is tied to the **sign rank**. The sign rank of a matrix of $+1$ and $-1$ entries is the smallest rank of a real matrix with the same signs in every position. Let $\mathbf 1$ be the matrix of ones, so $2A-\mathbf 1$ has $+1$ where $A$ has 1 and $-1$ where it has 0. Weller et al. show

```math
\mathrm{rank}_\pm(2A-\mathbf 1)-1\ \le\ d_{\min}(A)\ \le\ \mathrm{rank}_\pm(2A-\mathbf 1).
```

The upper bound is direct: a matrix with the right signs separates relevant from irrelevant documents at the threshold zero in every row. The lower bound allows one extra dimension, which can absorb a different threshold for each row. Consequently there are relevance patterns that no embedding of a given dimension can represent, however it is trained.

A tiny case shows the idea. With dimension 1, every vector is a single number, and the score is a product. For a positive query the best document is the one with the largest number; for a negative query it is the one with the smallest. With three documents only two of them can ever be first. The middle one can never win, whatever the training.

The authors note in their appendix that for the matrix of *all* top-$`k`$ sets the sign-rank bound depends only on $k$. So the limit that matters in practice comes from margins and from optimization, not from sign rank alone. They therefore measure it directly with **free embeddings**: query and document vectors are optimized as free parameters, with no encoder, to realise every top-2 set of $n$ documents. This is the best case for any encoder. The laboratory repeats the experiment on a small scale with the same InfoNCE objective. The largest $n$ for which every one of the $\binom n2$ top-2 sets is realised is 3 in two dimensions, 4 in three, 8 in four and 16 in five. Weller et al. fit a cubic curve to their results and extrapolate to about 500,000 documents at dimension 512 and 4 million at 1,024. Our small values lie somewhat above their curve, which depends on optimizer settings, and an optimizer that fails to find a solution is evidence, not proof, that none exists.

What matters for design is the scaling. A vector of fixed length can represent only a limited set of top-$`k`$ combinations, and tasks whose queries ask for many arbitrary combinations, such as retrieval that follows instructions or needs reasoning, can exceed it. Their LIMIT dataset shows this with simple queries in natural language on which the best embedders fail. Multi-vector models, sparse models over a large vocabulary and cross-encoders escape the bound, because their scores are not low-rank products of two vectors.

## Quantization with guarantees: score-aware and binary codes

Product quantization minimises the reconstruction error $\Vert x-\tilde x\Vert^2$, where $\tilde x$ is the reconstruction. But retrieval cares about inner products with queries, and only about the largest ones. Guo et al. (2020, ScaNN) derive a **score-aware loss**. They weight the squared error of the inner product, $\langle q,x-\tilde x\rangle^2$, by a function $w(\langle q,x\rangle)$ that is larger for queries that score high, and they average over queries spread evenly on the sphere. The result splits the residual $r=x-\tilde x$ into the part $r_\parallel$ along $x$ and the part $r_\perp$ at a right angle to it:

```math
\ell(x,\tilde x)=h_\parallel\Vert r_\parallel\Vert^2+h_\perp\Vert r_\perp\Vert^2,
```

with $h_\parallel>h_\perp$ whenever $w$ grows with the score. Why? The queries that retrieve $x$ point roughly in the direction of $x$. An error along $x$ changes exactly their scores, while an error at a right angle to $x$ hardly does. So errors along $x$ are penalised more. Quantizing with this uneven loss gave the best recall for a given speed on public ANN benchmarks at the time.

RaBitQ (Gao and Long, 2024) goes further and gives an estimate with an error bound. Each vector, or its residual from a cell centre, is normalized to a unit vector $o$ of dimension $D$. A random rotation $P$ is applied, and only the signs are stored: $\bar o=P^\top\mathrm{sign}(Po)/\sqrt D$, one bit per dimension. The factor $1/\sqrt D$ makes $\bar o$ a unit vector, because the sign vector has $D$ entries of size 1.

The simple estimate $\langle\bar o,q\rangle$ of $\langle o,q\rangle$ is too small. To see why, put $q=o$. Then the estimate is $`\langle\bar o,o\rangle=\frac1{\sqrt D}\sum_i|(Po)_i|`$, since $\mathrm{sign}(z)\cdot z=|z|$. After a random rotation, the coordinates of a unit vector are approximately normal with mean 0 and variance $1/D$. The average absolute value of such a number is $\sqrt{2/\pi}/\sqrt D$. So $\langle\bar o,o\rangle\approx D\cdot\frac{1}{\sqrt D}\cdot\frac{\sqrt{2/\pi}}{\sqrt D}=\sqrt{2/\pi}\approx0.798$, not 1. The fix is to divide by this factor. Write the query as a part along $o$ and a part along a unit vector $e$ at a right angle to $o$: $q=\langle q,o\rangle o+\sqrt{1-\langle q,o\rangle^2}\thinspace e$, for a unit query $q$. Then

```math
\frac{\langle\bar o,q\rangle}{\langle\bar o,o\rangle}=\langle q,o\rangle+\sqrt{1-\langle q,o\rangle^2}\thinspace\frac{\langle\bar o,e\rangle}{\langle\bar o,o\rangle}.
```

The random rotation makes $\langle\bar o,e\rangle$ symmetric around zero, so its average is zero and the corrected estimate is unbiased. Its error shrinks like $1/\sqrt D$. The factor $\langle\bar o,o\rangle$ is computed once per vector when the index is built, and stored with it.

In the laboratory, $\langle\bar o,o\rangle$ is 0.802, 0.801 and 0.798 at $D=64$, 256 and 1,024. Regressing the simple estimate on the true inner product gives slopes of 0.812, 0.821 and 0.794, while the corrected estimate gives 1.012, 1.020 and 0.996. The standard deviation of the corrected error is 0.0801, 0.0418 and 0.0197. It halves each time $D$ grows four times, as the $1/\sqrt D$ rate predicts. The bound makes the quantization error something we can plan for: candidates whose estimated score lies within a few standard deviations of the threshold are scored again exactly.

## Learning to rank: listwise losses and learning from clicks

**Listwise losses.** RankNet and LambdaRank (question Q3 below) work with pairs. Listwise losses work with the whole list. ListNet treats the softmax of the scores as a distribution over which document comes first, and minimises the cross-entropy to the softmax of the labels. ListMLE maximises the Plackett–Luce probability of the ideal order,

```math
\prod_{i=1}^n\frac{e^{s_{\pi(i)}}}{\sum_{j\ge i}e^{s_{\pi(j)}}},
```

where $\pi(i)$ is the document at position $i$ of the ideal order. Each factor is the probability of choosing the right document for position $i$ among those not yet placed. Chapter 35 uses the same model for preference data with more than two answers. LambdaMART, gradient-boosted trees trained with LambdaRank's pair gradients weighted by the change of NDCG, was the strongest ranker on hand-made features for a decade. For neural rerankers the common listwise loss is cross-entropy over a list with one positive and many hard negatives, the InfoNCE form. Language models apply the listwise idea by prompting. RankGPT (Sun et al., 2023) asks a model to output a new order of a window of passages, and slides the window from the bottom of the candidate list to the top, so that the best passages bubble upward. This costs several long calls per query, and the result can depend on the starting order.

**Learning from clicks.** Logged clicks are plentiful but biased. A user can click a document only if they look at it, and whether they look depends on the position. The **examination hypothesis** writes the click probability of document $d$ shown at rank $k$ as

```math
P(\text{click}\mid d,k)=P(E\mid k)\thinspace P(\text{relevant-click}\mid d),
```

where $E$ is the event that the user examines position $k$, and $p_k=P(E\mid k)$ is called the **propensity**. The click rate of a document is therefore its relevance times the average propensity of the places where the old ranker showed it. A model trained on raw click rates learns to copy the old ranker. **Inverse propensity scoring** (IPS) removes the bias. A click is 1 with probability $p_k\thinspace\mathrm{rel}(d)$, so dividing it by $p_k$ gives

```math
\mathbb E\Big[\frac{\mathbf 1[\text{click}]}{p_k}\Big]=\frac{p_k\thinspace\mathrm{rel}(d)}{p_k}=\mathrm{rel}(d).
```

For example, a document with relevance 0.6 that is always shown at rank 3, where $p_3=1/3$, gets a click rate of 0.2. Multiplying by 3 gives back 0.6. Any loss that is linear in the clicks can be made unbiased in the same way (Joachims, Swaminathan and Schnabel, 2017). The conditions are a correct propensity model and $p_k>0$ wherever we need estimates. The price is variance, which grows like $1/p_k$ for documents shown deep in the list. Implementations therefore clip large weights and accept a little bias for much less variance. Propensities are estimated by randomisation (swapping results between positions for a small share of traffic), or by fitting click models to logs in which positions vary naturally.

The laboratory logs 20,000 sessions of a noisy production ranker that shows ten of 50 documents, with examination probability $1/k$ at rank $k$. For the 32 documents shown often enough to estimate, the raw click rate has a Kendall correlation of 0.702 with the true relevance, and the IPS estimate 0.915, with a mean absolute error of 0.028.

## Iterative and agentic retrieval

Single-shot retrieval embeds the question and retrieves once. Many questions cannot be answered that way, because the evidence needed in the second step is not similar to the question. “Where was the director of film X born?” first needs the document that names the director, and only then the document about that person, which shares no words with the question. **Iterative retrieval** mixes retrieval with reasoning: retrieve, read, form a new query from what was learned, retrieve again. The laboratory builds such two-step questions over a synthetic corpus and retrieves with an IDF-weighted word overlap. Retrieving five documents for the question finds both pieces of evidence for 0.003 of the questions. Retrieving the first document, reading the linking entity from it and retrieving again finds both for 1.000. Real systems are less clean, because the first step can fail and errors add up. But the structural point holds: for questions with several steps, evidence recall is limited by single-step similarity unless the system can reformulate.

Four designs implement this. **Prompted agents** let a model call search as a tool inside a loop of reasoning steps (ReAct style; Chapter 151). **Self-RAG** (Asai et al., 2023) trains a model to emit special reflection tokens that decide whether to retrieve, whether each passage is relevant, and whether the answer is supported. So retrieval becomes adaptive, and the model can be steered when it is used. **Corrective RAG** (Yan et al., 2024) leaves the generator as it is and adds a small evaluator after the search. The evaluator judges the passages as correct, wrong or unclear. Correct ones are cut down to their useful sentences. If they are wrong, they are thrown away and a web search is started, and in unclear cases both are combined. So Self-RAG changes the model, and corrective RAG changes the pipeline around it. **RL-trained search** makes retrieval part of the policy. Search-R1 (Jin et al., 2025) trains a model with reinforcement learning on the correctness of the final answer to write search queries during its step-by-step reasoning. It masks the retrieved tokens out of the policy-gradient loss, because they are observations and not actions. The authors report average gains of 41 percent (Qwen2.5-7B) and 20 percent (3B) over RAG baselines on seven question-answering datasets. The masking follows the same principle as masking prompt tokens in supervised fine-tuning (Chapter 35): the policy is trained only on the tokens it chose. “Deep research” products extend this into long loops with many searches and a written report. They are still evaluated mostly by rubrics or model judges, with the caveats of Chapter 37.

**Long context versus retrieval.** As context windows grew, people asked whether retrieval is still needed. Li et al. (2024) compared both on public long-document benchmarks with three models of 2024. A long-context model given the whole document did better than RAG on average when cost did not matter, while RAG was far cheaper. Their Self-Route method lets the model decide for each query whether the retrieved passages are enough, and falls back to the full context otherwise. It kept most of the accuracy at much lower cost. The answer depends on the size of the corpus: retrieval stays necessary whenever the corpus is larger than any context window, and the arguments about evidence selection and permissions apply to both.

## Newer directions that interviews ask about

The sections so far cover the methods that most systems use. Since 2024 several new directions have become common topics in interviews for search and RAG roles. Each one answers a specific weakness that we met above.

### Retrieval that needs reasoning

Most benchmarks ask for documents that are similar to the question. Some real questions need a document that is useful for reasons the words do not show. A programmer describes a bug, and the useful document is the documentation of a function that the description never names. A student asks a mathematics question, and the useful document is another problem solved with the same theorem. **BRIGHT** (Su et al., 2024) collects 1,384 such questions from fields such as economics, psychology, mathematics and coding. A leading embedding model that scored 59.0 NDCG@10 on the MTEB retrieval tasks scored 18.3 on BRIGHT. Letting a language model first write out its reasoning about the question, and searching with that text, improved retrieval by up to 12.2 points.

This led to rerankers that think before they score. **Rank1** (Weller et al., 2025) trains a reranker on more than 600,000 reasoning traces from a reasoning model, so that it writes a chain of reasoning and then judges relevance. The reasoning can be shown to users. A later study that reproduced it under equal training conditions found no general advantage of the reasoning step for pointwise reranking. So the question is open, and a good interview answer says so: reasoning helps when the query needs it, as the query-rewriting result shows, but its value inside a reranker is still disputed.

### Retrieving pages as images

PDF reports, slides and forms contain tables, charts and layouts. The classic pipeline extracts text with optical character recognition, cuts it into chunks and embeds them. Much is lost on the way: the table loses its structure, and the chart is gone. **ColPali** (Faysse et al., 2024) skips the extraction. A vision-language model reads the image of each page and produces one vector for each image patch, and queries are scored with the late-interaction MaxSim score from the reranking section. The authors also built the ViDoRe benchmark of page-level retrieval tasks, where this approach did much better than text-based pipelines. Their main argument is that the bottleneck was often the ingestion of documents, not the embedding model. The cost is the same as for ColBERT: many vectors per page.

### Making many vectors as cheap as one

Late interaction is accurate, but it needs a special index, because MaxSim is not an inner product of two fixed vectors. **MUVERA** (Dhulipala et al., 2024) turns a set of vectors into one long vector, a **fixed dimensional encoding**, whose inner product approximates the MaxSim score. The idea is to cut the space into regions with random hyperplanes. Each query token vector is added into the slot of its region, and the document token vectors are averaged per region. If a query token and its best document token usually fall into the same region, the inner product of the two long vectors is close to the sum of best matches. Then any ordinary index for largest inner products finds candidates, and the exact MaxSim score reorders them. The authors report that it needs two to four times fewer candidates than a single-vector heuristic for the same recall. Against PLAID, a dedicated ColBERT engine, they report on average 10 percent higher recall with 90 percent lower latency, but not on MS MARCO, where it did not outperform PLAID.

### Graphs over the corpus

Some questions are about the whole corpus and not about one passage. “What are the main themes in these 5,000 customer complaints?” No single chunk answers it, so normal RAG fails. **GraphRAG** (Edge et al., 2024) prepares for such **global questions**. A language model extracts entities and their relations from every chunk and builds a graph. A clustering algorithm groups the graph into communities of closely linked entities, and the model writes a summary of each community in advance. A global question is answered in two steps: each community summary gives a partial answer, and the partial answers are combined into one (a map-reduce). The authors report that this beat ordinary vector RAG on the breadth and variety of answers to such questions, as judged by a language model. The price is high: building the graph costs one or more model calls per chunk, and the graph must be rebuilt as the corpus changes.

**HippoRAG** (Gutiérrez et al., 2024) uses a graph for questions with several steps. It builds a graph of entities with a language model, finds the entities named in the question, and runs **personalized PageRank** from them. This is a random walk over the graph that jumps back to the starting entities with a fixed probability at every step, so the nodes close to them collect the most probability. Passages are then scored by the probability of their entities. In the small laboratory below, the question names only “FilmX”. The passage “Ann was born in Lyon” shares no word with the question, but Ann is linked to FilmX by another passage, so the walk reaches it, and it is ranked above the passages that have no link to FilmX. The authors report that single-step retrieval with this graph matched iterative retrieval methods on multi-hop question answering, at a fraction of the cost and time. A graph inherits the errors of the extraction: a missed or wrong relation is a missing or wrong edge.

### The index inside the model

**Generative retrieval** removes the index. The **Differentiable Search Index** (Tay et al., 2022) trains a Transformer to output the identifier of the relevant document directly from the query. Indexing is training: the model learns to map the text of each document to its identifier, and queries to the same identifiers. It beat a dual encoder on corpora of 10,000 to 320,000 documents. Two problems keep it out of most production systems: adding a document requires training, which can make the model forget older ones, and scaling to hundreds of millions of documents is unsolved. It is still a common interview question, because it tests whether the candidate understands what an index does.

### Attacks on the corpus

A RAG system trusts its corpus. **PoisonedRAG** (Zou et al., 2025) shows what happens if an attacker can add a few texts. Each planted text is written to satisfy two conditions: it must be retrieved for a target question, and it must make the model give the attacker's answer. The authors report a 90 percent attack success rate with five planted texts per target question in a database with millions of texts, and they found that several existing defences were insufficient. The OWASP list of risks for LLM applications of 2025 added “vector and embedding weaknesses” as a category of its own.

The laboratory below shows why the attack is easy. We add five passages close to one query to 100,000 random vectors. All five planted passages take the top five places, because a passage written for a query is closer to it than any natural document. A simple defence takes at most one passage from each source, and then only one of the five remains. A real attacker can use several sources, so this is not enough alone. Real defences combine control over who can write to the corpus, records of where each document came from, checks on new documents, and prompts that treat retrieved text as data.

## Research state, 2024–2026

Several questions shaped retrieval research in 2024 to 2026. Decoder language models became the base of embedding models, fine-tuned contrastively with instructions and often with attention in both directions. Qwen3 Embedding (2025) and similar models lead multilingual benchmarks such as MMTEB, but benchmark leadership and quality on one's own corpus can differ, and the LIMIT results show that some failures come from the representation and not from the training data. Quantization with guarantees (RaBitQ and its extensions) and score-aware quantization made search over billions of vectors cheaper, with a predictable error. Retrieval became something that models are trained to *do* (Search-R1 and related work with reinforcement learning), not only a fixed stage of a pipeline. Evaluation moved toward evidence recall and faithfulness on questions with several steps and on agent tasks.

Open questions remain. How should we retrieve for queries that need reasoning, whose relevant documents are not similar to the question? How can we combine the accuracy of many vectors with the cost of one? How can long research loops be evaluated reliably? And how can a system trust a corpus that many people can write to?

### Laboratory: BM25 theory, WAND, embedding limits, quantization, clicks and multi-hop retrieval

The block below checks the claims of the theory sections: ranking by RSJ weights against the exact posterior under the binary independence model, the 2-Poisson weight curve, exact top-$`k`$ with WAND, the free-embedding limit on top-2 sets, the bias and the error rate of binary quantization with and without the correction, inverse-propensity estimation of relevance from position-biased clicks, and single-step against two-step retrieval for questions with two steps. Every number quoted in those sections is printed here. Each check uses its own seed (the free-embedding check uses a `torch.Generator` and one thread), and the block runs in a few seconds on a CPU.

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

The next block builds the basic parts from scratch on small data: BM25 on six short documents with its saturation, product quantization with asymmetric distances, an IVF index with more and more probed cells, reciprocal rank fusion and the MaxSim score. On these random Gaussian vectors, PQ finds 0.63 of the true top 10 within its top 100, and IVF finds 0.10, 0.28 and 0.63 of them while scanning 1.6, 6.3 and 25 percent of the vectors. Random Gaussian data have no clusters, which is the worst case for both methods. Real embeddings are much more clustered, and the same settings give much higher recall, so these values must be measured on one's own data.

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

### Laboratory: a retriever from scratch

Writing a small retriever with BM25, a vector search and rank fusion is a reported interview task (several companies, Glassdoor, 2026). The program below is short enough for an interview. It has six documents. The encoder is only a stand-in: each known word points to a topic, and the vector counts topics. This is enough to show the typical behaviour of both searches.

For “how do i get my money back?” the word search puts d5 first, because it contains “money”. The vector search puts the refund policy d1 first, because all its known words belong to the topic of money. For the code E-4012 the word search finds exactly d3, while the vector search cannot tell E-4012 from E-4021. The fused list is right in both cases. The salary table is removed before the ranks are computed, for a user who may not read it. Mention the tests at the end in an interview too: a word that occurs nowhere returns an empty list, and ties are broken by the identifier, so that the result is always the same.

```python
# A small retriever from scratch: BM25, a vector search, rank fusion, and a filter for rights.
import math
from collections import Counter
import numpy as np

docs = {"d1": "refund policy: you get a refund within 30 days", "d2": "shipping policy: parcels arrive in 3 days",
        "d3": "error E-4012: restart the payment terminal", "d4": "error E-4021: update the payment terminal",
        "d5": "money returned after cancelling an order", "d6": "salary table for managers"}
secret = {"d6"}
tokens = lambda s: s.lower().replace(":", " ").replace("?", " ").split()
bags = {d: Counter(tokens(t)) for d, t in docs.items()}
mean_len = np.mean([sum(b.values()) for b in bags.values()]); n_docs = len(docs)

def bm25(query, k1=1.2, b=0.75):
    score = Counter()
    for t in set(tokens(query)):
        having = [d for d in bags if t in bags[d]]
        idf = math.log(1 + (n_docs - len(having) + 0.5) / (len(having) + 0.5))
        for d in having:
            f, length = bags[d][t], sum(bags[d].values())
            score[d] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / mean_len))
    return sorted(score, key=lambda d: (-score[d], d))

# A stand-in for a trained encoder: each word points to a topic, and the vector counts the topics.
topic = {"refund": 0, "money": 0, "returned": 0, "back": 0, "cancelling": 0, "shipping": 1, "parcels": 1, "arrive": 1,
         "error": 2, "terminal": 2, "payment": 2, "restart": 2, "update": 2, "salary": 3, "managers": 3}
def embed(text):
    v = np.zeros(4)
    for t in tokens(text):
        if t in topic: v[topic[t]] += 1
        elif t.startswith("e-"): v[2] += 1                   # a code is only "some error" for this encoder
    return v / max(np.linalg.norm(v), 1e-12)
vectors = {d: embed(t) for d, t in docs.items()}
def dense(query):
    q = embed(query); s = {d: float(q @ v) for d, v in vectors.items()}
    return [d for d in sorted(s, key=lambda d: (-s[d], d)) if s[d] > 0]

def retrieve(query, may_read, k=3, c=60):
    fused = Counter()
    for ranking in (bm25(query), dense(query)):
        ranking = [d for d in ranking if may_read(d)]        # rights first, then ranks
        for rank, d in enumerate(ranking, start=1): fused[d] += 1 / (c + rank)
    return sorted(fused, key=lambda d: (-fused[d], d))[:k]

public = lambda d: d not in secret
for q in ("how do i get my money back?", "E-4012", "salary of managers"):
    print(f"{q!r}: words {bm25(q)}, vectors {dense(q)}, fused {retrieve(q, public)}")
assert "d1" not in bm25("money back") and "d1" in retrieve("money back", public)       # only the vectors find d1
assert set(dense("E-4012")) == {"d3", "d4"} and retrieve("E-4012", public)[0] == "d3"  # only the words tell the codes apart
assert "d6" not in retrieve("salary of managers", public) and retrieve("salary of managers", lambda d: True)[0] == "d6"
assert retrieve("zebra", public) == []                       # nothing found: an empty list, not a random document
```

### Laboratory: ranking measures, context selection, graph retrieval and planted passages

The last block checks the newer material. It computes the measures of the ranking at the start of the chapter: precision 0.4, recall 0.667, reciprocal rank 0.5, and NDCG 0.562 with the gain $2^g-1$ or 0.541 with the gain $g$. It then builds 40 questions that each need two facts, A and B, where the ranker prefers three copies of A. Taking the three chunks with the highest scores covers both facts in 3 of the 40 cases; choosing for coverage covers both in all 40. The graph part runs personalized PageRank with restart probability 0.5 on five passages and shows that the passage about Ann's birthplace, which shares no word with the question, is ranked third, above the two passages that have no link to FilmX. The passage about FilmX and Cannes, which does not help to answer the question, is still ranked higher, so the graph alone does not replace a reranker. The last part plants five passages near one query among 100,000 random vectors. The planted passages have scores of at least 0.95, while the best natural passage has 0.38, so they take all of the top five places. With at most one passage per source only one remains. The random vectors make natural passages unusually far from the query; in real corpora the gap is smaller, but planted passages written for the query still tend to win.

```python
# Laboratory for the newer topics: ranking measures, coverage-aware context selection,
# graph-based retrieval with personalized PageRank, and planted passages in a dense index.
import numpy as np

# 1. Measures of one ranking: grades of the five results, three relevant documents in all.
grades, total_relevant = np.array([0, 2, 0, 1, 0]), 3
def ndcg(g, all_grades, k, gain=lambda x: 2.0 ** x - 1):
    disc = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.sort(all_grades)[::-1][:k]
    return (gain(g[:k]) * disc[:len(g[:k])]).sum() / (gain(ideal) * disc[:len(ideal)]).sum()
hits = grades > 0
precision, recall = hits.mean(), hits.sum() / total_relevant
rr = 1 / (np.argmax(hits) + 1)
all_grades = np.array([2, 1, 1, 0, 0])
n_exp, n_lin = ndcg(grades, all_grades, 5), ndcg(grades, all_grades, 5, gain=lambda x: x)
assert np.isclose(precision, .4) and np.isclose(recall, 2 / 3) and rr == .5 and abs(n_exp - .5625) < 1e-3
print(f"measures: P@5 {precision:.2f}, R@5 {recall:.3f}, RR {rr:.2f}, NDCG@5 {n_exp:.3f} (gain 2^g-1), {n_lin:.3f} (gain g)")

# 2. Context selection: 40 queries, each needs facts A and B; the ranker favours repeated copies of A.
rng = np.random.default_rng(1)
def select(chunks, budget, coverage):
    chosen, covered = [], set()
    pool = sorted(chunks, key=lambda c: -c[0])
    while len(chosen) < budget and pool:
        if coverage:
            best = max(pool, key=lambda c: (len(c[1] - covered), c[0]))
        else:
            best = pool[0]
        chosen.append(best); covered |= best[1]; pool.remove(best)
    return covered
complete = {False: 0, True: 0}
for _ in range(40):
    chunks = [(rng.uniform(.8, .95), {"A"}) for _ in range(3)] + [(rng.uniform(.6, .85), {"B"})]
    chunks += [(rng.uniform(.1, .5), set()) for _ in range(4)]
    for cov in (False, True):
        complete[cov] += {"A", "B"} <= select(chunks, 3, cov)
assert complete[True] == 40 and complete[False] < 10
print(f"context selection, budget 3: both facts covered by top score {complete[False]}/40, by coverage {complete[True]}/40")

# 3. Graph retrieval: passages link entities; personalized PageRank from the query entity.
passages = {"p1": ["FilmX", "Ann"], "p2": ["Ann", "Lyon"], "p3": ["FilmY", "Bob"], "p4": ["Bob", "Oslo"],
            "p5": ["FilmX", "Cannes"]}
nodes = sorted({e for es in passages.values() for e in es}); ix = {e: i for i, e in enumerate(nodes)}
W = np.zeros((len(nodes), len(nodes)))
for es in passages.values():
    W[ix[es[0]], ix[es[1]]] = W[ix[es[1]], ix[es[0]]] = 1
T = W / W.sum(0, keepdims=True)                     # column-stochastic walk over entities
seed = np.zeros(len(nodes)); seed[ix["FilmX"]] = 1   # the question names only FilmX
r = seed.copy()
for _ in range(100):
    r = .5 * seed + .5 * T @ r                       # restart probability 0.5
score = {p: sum(r[ix[e]] for e in es) for p, es in passages.items()}
words = {p: len({"FilmX"} & set(es)) for p, es in passages.items()}
ranked = sorted(score, key=lambda p: -score[p])
assert words["p2"] == 0 and ranked.index("p2") < ranked.index("p3")
print("graph retrieval: word overlap", words, "-> PPR order", ranked, {p: round(v, 3) for p, v in score.items()})

# 4. Planted passages: 100,000 random unit vectors; an attacker adds 5 passages close to one query.
d, n = 128, 100_000
X = rng.standard_normal((n, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
q = rng.standard_normal(d); q /= np.linalg.norm(q)
planted = q + .3 * rng.standard_normal((5, d)) / np.sqrt(d); planted /= np.linalg.norm(planted, axis=1, keepdims=True)
allv = np.vstack([X, planted]); source = np.r_[np.zeros(n, int), np.ones(5, int)]
top = np.argsort(-(allv @ q))[:5]
per_source = []                                       # defence: at most one passage per source
for i in np.argsort(-(allv @ q)):
    if source[i] == 0 or not any(source[j] == 1 for j in per_source):
        per_source.append(i)
    if len(per_source) == 5: break
assert source[top].sum() == 5 and source[per_source].sum() == 1
print(f"planted passages in top 5: {int(source[top].sum())} of 5; with one passage per source: "
      f"{int(source[per_source].sum())} of 5; best clean score {np.sort(X @ q)[-1]:.3f}, planted {np.min(planted @ q):.3f}")
```

## Interview questions with model answers

**“Explain BM25's two refinements over TF-IDF.”** Saturation of the term frequency with $k_1$: repeated occurrences add less and less, up to a limit of $k_1+1$ times the IDF. And length normalization with $b$: a long document is not favoured just because it contains more words.

**“Dual encoder versus cross-encoder?”** A dual encoder embeds the query and the documents separately. So all document vectors can be computed in advance, and a search over millions of documents takes milliseconds. A cross-encoder reads the query and the document together and is much more accurate, but it needs one forward pass per pair. So it only reorders a short list.

**“Why are hard negatives important and risky?”** In-batch negatives are mostly easy, and the model learns little from them. Hard negatives teach fine differences. But mined hard negatives are often relevant documents that nobody labelled, and pushing them away hurts. Filter them with a cross-encoder, or use soft labels from a cross-encoder teacher.

**“How does product quantization work?”** Cut each vector into pieces, learn 256 centroids per piece position with k-means, and store each piece as the one-byte index of its nearest centroid. Distances to a query are sums of values from a table that is computed once per query.

**“Which measures do you use to evaluate a ranking?”** Recall at $k$ for a first stage, because it must not lose relevant documents. MRR when one good answer is enough. NDCG when there are graded labels and the order at the top matters. All are averaged over queries and need a confidence interval.

**“RAG or fine-tuning?”** *(Reported: Amazon, Glassdoor; a similar one from NVIDIA.)* RAG when the knowledge changes often, must be cited or is private and access-controlled: the index can be updated every day. Fine-tuning when the model must learn a behaviour, a format or a style, or a domain language that retrieval alone cannot teach. Many systems use both: fine-tune the model to use retrieved passages well, and keep the facts in the index.

**“Your RAG system gives wrong answers. How do you debug it?”** Measure retrieval recall separately. Compare answers with no retrieval, with retrieved passages, with gold passages, and with gold passages plus distractors. Inspect chunking, query rewriting and ranking, and check whether the model uses or ignores the passages. Measure faithfulness and the accuracy of citations.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Questions marked as reported come from the collection “50 RAG interview questions reported from real loops” (November 2026), with the company, the website of the report and the year as given there. They are unverified and in our wording. Retrieval and ranking questions appear in interviews for applied scientists in search, ads and recommendations, and in every interview about building LLM products with RAG.

**Q1 (math). “You must serve nearest-neighbour search over one billion 768-dimensional embeddings. Estimate the memory, and explain how product quantization reduces it.”** In float32 the raw vectors need $10^9\cdot768\cdot4$ bytes, about 3.1 TB, and in float16 about 1.5 TB. Product quantization cuts each vector into $m$ pieces, learns 256 centroids per piece position with k-means, and stores each piece as a one-byte code. So a vector costs $m$ bytes. With $m=64$ the billion vectors need 64 GB, 48 times less than float32. Distances are computed asymmetrically: a table holds the squared distances between the pieces of the query and all centroids, $m\cdot256$ entries, and the distance to a stored vector is a sum of $m$ entries from this table. Together with an inverted file, which searches only the cells nearest to the query, the search touches a small part of the codes. The cost is recall, because quantization distorts distances. Systems therefore rescore the top candidates with exact vectors kept on disk or in a cheaper tier. In the laboratory's small example (32 dimensions, 4 pieces, 3,000 vectors), PQ alone finds 0.4 of the true top 10, and exact rescoring of its top 100 raises this to 0.8.

**Q2 (depth). “How does HNSW work, and what are its trade-offs against IVF-PQ?”** *(HNSW and its parameters: reported from several companies, DataDriven.)* HNSW builds a proximity graph with several layers. Each vector is inserted up to a random top layer, with fewer vectors on higher layers, and it is linked to approximate nearest neighbours on each layer. A pruning rule keeps neighbours in different directions, so the graph has short paths. A search walks greedily from a sparse top layer down to the full bottom layer and keeps a list of `ef` candidates at the bottom. Search time grows roughly with the logarithm of the number of vectors, and recall above 95 percent is possible at low latency. Its costs are memory, because it stores the full vectors plus about $2M$ links per vector, where $M$ is its link parameter; build time; and awkward deletion. IVF-PQ needs far less memory and holds billions of vectors on one machine, but at lower recall for the same latency. The usual choice is HNSW for up to tens or hundreds of millions of vectors in memory, and IVF-PQ or disk-based graphs (DiskANN) beyond that, always tuned by measuring recall at $k$ against exact search on a sample of queries.

**Q3 (math). “Explain RankNet and LambdaRank, and why one cannot directly optimize NDCG.”** NDCG depends on the order of the documents, and the order changes only when two scores cross. Between crossings NDCG is constant, so its gradient with respect to the scores is zero almost everywhere. RankNet (Burges et al., 2005) models the probability that document $i$ should be above $j$ as $\sigma(s_i-s_j)$ and minimizes the cross-entropy over labelled pairs. For a pair where $i$ is preferred, the loss is $\log(1+e^{-(s_i-s_j)})$, and its derivative with respect to $s_i$ is $-\sigma(s_j-s_i)$: it pushes $s_i$ up and $s_j$ down. RankNet weights all pairs equally, while NDCG cares mostly about the top positions. LambdaRank multiplies the gradient of each pair by $`\vert\Delta\mathrm{NDCG}_{ij}\vert`$, the change of NDCG if $i$ and $j$ swapped places in the current order. Pairs near the top get large gradients. In the check below, with scores $(2,1,0.5,0)$ and grades $(0,3,0,1)$, the pair that puts the grade-3 document above the first one has a RankNet gradient of $-0.731$ and a weight of 0.339, so $-0.248$; a pair low in the list has weight 0.009 and almost no gradient. These “lambda” gradients are not the gradient of any simple loss in general, but in practice they optimize NDCG well. LambdaMART, LambdaRank with gradient-boosted trees, was a standard production ranker for years. Listwise losses such as softmax cross-entropy over the list are the common neural alternative.

**Q4 (math). “How do you combine BM25 and dense retrieval results?”** The scores of the two systems are on different scales, so adding them needs calibration. Reciprocal rank fusion avoids scores. Each document gets $`\sum_r1/(k+\mathrm{rank}_r(d))`$ over the lists $r$ in which it appears, with $k=60$ in the original paper (Cormack et al., 2009). A document ranked first by one system and tenth by the other gets $1/61+1/70\approx0.0307$. A document ranked third by both gets $2/63\approx0.0317$, slightly more: agreement between the systems counts more than one top place. Hybrid retrieval helps because the two systems fail differently. BM25 handles exact terms, names, codes and rare words that embeddings blur, and dense retrieval handles paraphrases. With relevance labels, a learned combination of features from both systems does better.

**Q5 (depth). “How should documents be chunked for RAG?”** Chunk size trades the precision of retrieval against the completeness of context. Small chunks of a few sentences give focused embeddings that match specific questions, and more of them fit into the prompt. But they cut through arguments, tables and definitions and lose context, such as the entity a pronoun refers to. Large chunks keep the context but blur the embedding, because one vector must represent several topics, and they fill the prompt with irrelevant text. Practical answers: cut along the structure of the document (sections, paragraphs, functions in code) rather than at fixed lengths; overlap chunks a little so that text at the boundary is not lost; put the document title and section heading in front of each chunk before embedding; retrieve small chunks but give the model the larger surrounding section (parent-document retrieval); write a short context for each chunk (contextual retrieval), or embed the whole document before cutting (late chunking). The choice should come from measuring retrieval recall on real queries, not from default settings.

**Q6 (stats). “How do you evaluate a RAG system?”** Separate the stages. For retrieval: recall at $k$ of passages that contain the answer, on labelled queries, and MRR or NDCG if the order inside the top $k$ matters. For generation given retrieval: correctness against references (exact match, or a model judge calibrated against human labels), and faithfulness, meaning that every claim in the answer is supported by the retrieved passages. Faithfulness catches answers that are right from the model's memory but unsupported, and invented citations. End to end: correctness on realistic queries, including ones whose answer is not in the corpus, where the right behaviour is to say so. Track citation precision and recall, latency and cost. Common pitfalls are test questions generated from the same chunks that are then retrieved, which inflates recall; judges that prefer longer answers; and small test sets without confidence intervals.

**Q7 (depth). “Your company upgrades its embedding model. What has to happen to the index?”** *(Mixing old and new vectors in one index: reported from Anthropic, DataInterview, 2026.)* Embeddings of different models live in different vector spaces. A query vector from the new model cannot be compared with document vectors from the old one. So every document must be embedded again and the index rebuilt, which for billions of documents is a large batch job. During the migration, serve from the old index, or keep both and route each query consistently to one of them. Two methods lower the cost. Backward-compatible training makes the new model's vectors comparable with the old space, for example with a loss that aligns new query vectors with old document vectors. A learned linear map between the spaces recovers part of the quality. Evaluate the new model on the real retrieval task before migrating, because gains on a benchmark such as MTEB do not always carry over to a specific corpus.

**Q8 (depth). “Why do embedding models use instruction or role prefixes for queries and documents?”** Queries and documents are asymmetric. A query is short and expresses a need, and a document is long and contains information. A symmetric model maps both with the same function, so “what causes rust” lands near other questions about rust instead of near the passage that answers it. Prefixes such as “query:” and “passage:” (E5) or task instructions (“Represent this question for retrieving supporting documents”, INSTRUCTOR and later models) let one model produce different embeddings for the two roles and for different tasks. Using the wrong prefix, or none, with a model trained with prefixes measurably lowers retrieval quality, and this is a common silent bug. Separate query and document encoders are an alternative, at the cost of two models.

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

**Q9 (math). “Derive the IDF in BM25. What assumptions does it rest on?”** Rank by $P(R\mid d)$; the probability ranking principle assumes that relevance is judged for each document alone and that the benefit adds up over documents. Describe documents by which query terms they contain, and assume that the terms are independent given relevance. The log-odds becomes a sum over the present query terms of the RSJ weight $\log\frac{p_t(1-q_t)}{q_t(1-p_t)}$. Without relevance data, set $p_t=1/2$ and estimate $q_t\approx n_t/N$ from the collection. This gives $\log\frac{N-n_t}{n_t}$ and, with half-counts, the BM25 IDF. The IDF therefore estimates only the half of the weight that concerns non-relevant documents. In the laboratory it correlates at 0.975 with that half but only at 0.565 with the full RSJ weight.

**Q10 (depth). “Why does BM25's term-frequency factor saturate, and why that functional form?”** Under the 2-Poisson model, the count is evidence about a hidden property, “this document is about the term”. Once that property is certain, more occurrences add nothing, so the weight tends to the log-odds of eliteness (3.568 in the laboratory, near $\log36=3.584$). The exact weight is S-shaped and has too many parameters. The function $f(k_1+1)/(f+k_1)$ is the simplest concave function that is zero at zero, equal to one at one and saturating, and that is why $k_1$ must be tuned.

**Q11 (algorithms). “How does WAND guarantee exact top-$`k`$ while skipping documents?”** Each term has an upper bound on its contribution. A document can be skipped if the bounds of all terms that it could contain add up to less than the current $k$-th score. The pivot rule moves cursors past every such document. Since the threshold only rises, no skipped document could enter the final top $k$. In the laboratory, WAND returns the exhaustive top 10 while it fully scores 497 of 18,616 matching documents.

**Q12 (math). “Can a better-trained embedding model always fix retrieval failures?”** No. The score matrix of a dual encoder has rank at most $d$. The smallest $d$ that puts every query's relevant documents above its irrelevant ones is the row-wise order-preserving rank, which lies within one of the sign rank of $2A-\mathbf 1$. So some relevance patterns need more dimensions than a given model has. Free embeddings, the best case for any encoder, realise every top-2 set of only 3, 4, 8 and 16 documents in 2, 3, 4 and 5 dimensions in the laboratory, and Weller et al. extrapolate to about 4 million documents at 1,024 dimensions. Late interaction, large-vocabulary sparse models and cross-encoders are not bound by this low-rank argument.

**Q13 (math). “You store one bit per dimension. How do you estimate inner products without bias?”** Rotate randomly and store the signs, $\bar o=P^\top\mathrm{sign}(Po)/\sqrt D$. The simple estimate $\langle\bar o,q\rangle$ is shrunk by the factor $\langle\bar o,o\rangle\approx\sqrt{2/\pi}\approx0.8$. Dividing by the stored $\langle\bar o,o\rangle$ gives an unbiased estimate whose error falls like $1/\sqrt D$. In the laboratory the corrected slope is 0.996 at 1,024 dimensions, and the standard deviation of the error halves each time $D$ grows four times (0.0801, 0.0418, 0.0197). Rescore candidates near the threshold with full vectors.

**Q14 (stats). “We want to train a ranker on click logs. What goes wrong and how do you fix it?”** Position bias. The click rate of a document is its relevance times the examination probability of the positions where it was shown, so training on clicks copies the old ranker. Under the examination hypothesis, dividing each click by the propensity $p_k$ of its position makes it an unbiased estimate of relevance, and makes linear losses unbiased. Estimate propensities by randomising positions for a small share of traffic, clip large weights to control variance, and check that every position of interest is shown sometimes. In the laboratory, inverse propensity raises the Kendall correlation of the estimated with the true relevance from 0.702 to 0.915.

**Q15 (design). “Multi-hop questions fail in our RAG system even though every needed document is in the index. Why?”** The evidence for the second step is not similar to the question, so single-step retrieval cannot find it. In the laboratory, single-step recall of both documents is 0.003, and two-step retrieval, which reads the linking entity from the first document, reaches 1.000. Add reformulation between the steps (an agent loop with search as a tool, or a model trained to search as in Search-R1, with retrieved tokens masked from the policy loss), or a graph over entities as in HippoRAG. Measure evidence recall for each step, and limit the number of steps to bound the latency.

### Newer questions

**Q16 (design). “Design a RAG assistant for a support team: 2 million help articles, answers within 2 seconds to first token, and private tickets that only some agents may see.”** Start with the queries and the labels: collect a few hundred real questions, label the supporting passages, and add questions without an answer and questions about restricted tickets. Chunk along headings, about 300 to 500 tokens, with title and section in front. Index twice, BM25 for error codes and product names and dense vectors for paraphrases, fuse with RRF, and rerank the top 100 with a cross-encoder. Apply the permission filter inside the retriever, before anything reaches the model. The time budget is easy for retrieval: encoding, search and reranking take well under 100 ms, and the prefill of a few thousand tokens dominates. So limit the context to the five to ten best chunks rather than twenty. Measure retrieval recall at the depth of the reranker, faithfulness, correct abstention and leakage of restricted text as separate numbers. Plan for updates: new articles are indexed within minutes, and a change of the embedding model means a full rebuild under a new version.

**Q17 (security). “Someone can edit pages in the wiki that our RAG system indexes. What can go wrong, and what do you do?”** Two kinds of attack. A page can contain instructions aimed at the model (prompt injection), and a page can be written to be retrieved for a target question and to plant a false answer (corpus poisoning). PoisonedRAG reports a 90 percent success rate with five planted texts per question in a corpus of millions, and the laboratory shows why: a text written for a query is closer to it than natural documents. Defences come in layers. Control who can write, and keep a record of the origin and revision of every chunk. Check new and changed documents before indexing them. Limit how many chunks one source or one author can contribute to a context. Treat retrieved text as data in the prompt, and never let it trigger actions without checks. Monitor sudden changes in which documents are retrieved for frequent questions. No single measure is sufficient.

**Q18 (depth). “When would you use GraphRAG instead of ordinary RAG?”** For global questions about a whole corpus, such as themes, trends or summaries over thousands of documents, which no single chunk answers. GraphRAG extracts an entity graph, groups it into communities, writes summaries in advance and answers by combining partial answers from the summaries. For questions about one fact, ordinary RAG is cheaper and usually as good. The graph costs model calls for every chunk, must be rebuilt as the corpus changes, and inherits the errors of the extraction. A good answer suggests measuring both on the real mix of questions before paying for the graph.

**Q19 (depth). “Our retriever does well on standard benchmarks but badly on our engineers' questions. Why might that be?”** Several reasons are possible, and each can be tested. The benchmark may overlap with the model's training data. The questions may need reasoning rather than similarity, as in BRIGHT, where a model with 59.0 NDCG@10 on MTEB retrieval scored 18.3; then rewriting the question with a reasoning model before the search can help. The engineers may use identifiers and jargon that the embedding model never saw; then BM25 in a hybrid helps. Or the relevant documents are tables and screenshots that the text pipeline loses, which page-image retrieval addresses. The first step is a small labelled test set from the real questions, sorted into these groups, so that each fix can be measured.

**Q20 (basics). “BM25 or dense retrieval: when does each fail, and why is neither enough alone?”** *(Reported: Glean, techinterview.org, 2026.)* BM25 compares words. It fails when the question uses other words than the document: “money back” and “refund”. Dense retrieval compares learned meanings. It fails on codes, names and new words, because the encoder has never learned them: E-4012 and E-4021 get almost the same vector. It also always returns something, even if nothing fits, while BM25 returns nothing without a common word. In a company both kinds of question occur, often in one sentence: “refund for order A-1187”. So run both, join the ranks and re-rank. Then prove it with numbers: measure the recall separately for questions with codes and for questions in free words.

**Q21 (measurement). “Define recall at 10. Why does its value depend on the labels?”** *(Reported: Harvey, PracHub, 2026.)* It is the number of relevant documents among the first ten, divided by the number of all relevant documents. The denominator is the problem. Labels usually come from the results of older systems: people judged what these systems had found. A new system may find a relevant document that nobody has judged. It then counts as wrong, and the new system looks worse than it is. For example, 3 of 4 known relevant documents are found, so the recall is 0.75. If the new system found one more relevant document that has no label, the true value is $4/5=0.80$, and the old system, which missed it, falls to $3/5$ or lower. So take the first results of all compared systems, let people judge the unlabelled ones, and compute again. Also say what counts as relevant: for a lawyer, “on the same topic” is not enough.

**Q22 (math). “How does the embedding dimension affect retrieval?”** *(Reported: Amazon, PracHub.)* More dimensions allow the model to express more different combinations of relevant documents, as the section on the sign rank shows, and usually give a better recall with smaller and smaller gains. Memory and search time grow in proportion: ten million vectors need 31 GB with 768 float32 numbers and 123 GB with 3,072. A higher dimension does not repair a model that was trained on another domain. And cutting the vector works only if the model was trained for it (Matryoshka). A good plan measures recall at the depth of the re-ranker for several lengths and precisions at the *same memory*. For example, 1,024 dimensions with one byte and 256 dimensions with four bytes need the same space, and the first is often better.

**Q23 (query). “Why is it a problem to send the user's raw question to the retriever?”** *(Reported: Anthropic, newsletter.)* It may refer to the conversation (“and for phones?”), so its words say nothing. It may contain two questions. It contains polite words that are useless for the search. It may hold conditions, such as a date, that belong in a filter. And short questions differ from long documents. Remedies are rewriting, splitting, extracting filters, and a prefix for the role “query”. Each step can also harm: a rewriting can remove the decisive code. So keep the original as one of the queries, use the extra call only when it is needed, and measure the recall with and without it.

**Q24 (comparison). “What is the difference between Self-RAG and corrective RAG?”** *(Reported: several companies, Glassdoor.)* Both react to bad passages. In Self-RAG the generator itself is trained to write special tokens that say whether to search, whether a passage is relevant and whether the answer is supported. This needs training of the generator, so it is not possible with a closed model. Corrective RAG puts a separate small evaluator behind the search. It can be added to any generator. If the passages are poor, it searches elsewhere. The first saves searches that are not needed. The second adds one more model whose errors must be measured: if it throws away good passages, the answer gets worse.

## Exercises

**Exercise 34.1.** Show that the BM25 term contribution approaches $\mathrm{idf}\cdot(k_1+1)$ as $f\to\infty$ and equals $\mathrm{idf}$ at $f=1$ for an average-length document.

*Solution.* For a document of average length, $|d|=L$, so $A_d=k_1(1-b+b)=k_1$, and the contribution is $\mathrm{idf}\cdot\frac{f(k_1+1)}{f+k_1}$.

*One occurrence.* With $f=1$ the fraction is $\frac{k_1+1}{1+k_1}=1$, so the contribution equals the IDF.

*Many occurrences.* Divide numerator and denominator by $f$: $\frac{k_1+1}{1+k_1/f}$. As $f$ grows, $k_1/f$ goes to 0, and the fraction goes to $k_1+1$. So the contribution approaches $\mathrm{idf}\cdot(k_1+1)$. With $k_1=1.2$ a term can never count more than 2.2 times its IDF, however often it occurs.

**Exercise 34.2.** A billion 1,024-dimensional float32 embeddings: how much memory for exact storage, and with PQ using 64 one-byte codes?

*Solution.* *Exact storage.* One vector has $1{,}024$ numbers of 4 bytes, so 4,096 bytes. A billion vectors need $10^9\cdot4{,}096$ bytes, about 4.1 TB.

*With PQ.* Each vector is stored as 64 codes of one byte, so 64 bytes, and a billion vectors need 64 GB. The codebooks are tiny in comparison: 64 positions with 256 centroids of $1{,}024/64=16$ numbers each, $64\cdot256\cdot16\cdot4$ bytes, about 1 MB. The ratio is $4{,}096/64=64$. Identifiers and the index structure come on top.

**Exercise 34.3.** Derive the transformation reducing maximum inner product search to Euclidean nearest-neighbour search.

*Solution.* Let $M\ge\Vert x\Vert$ for all stored vectors $x$. Define $\tilde x=(x,\sqrt{M^2-\Vert x\Vert^2})$ and $\tilde q=(q,0)$. The squared distance adds the squared differences of the old coordinates and of the new one:

```math
\Vert\tilde q-\tilde x\Vert^2=\Vert q-x\Vert^2+\big(M^2-\Vert x\Vert^2\big)=\Vert q\Vert^2-2q^\top x+\Vert x\Vert^2+M^2-\Vert x\Vert^2=\Vert q\Vert^2+M^2-2q^\top x.
```

The terms $\Vert q\Vert^2$ and $M^2$ are the same for all stored vectors. So the distance falls exactly when $q^\top x$ rises, and the nearest neighbour of $\tilde q$ is the vector with the largest inner product. The bound $M$ is needed so that the square root is real.

**Exercise 34.4.** A RAG system answers 85% correctly with gold passages and 55% with retrieved passages; retrieval recall@5 is 60%. Where should effort go?

*Solution.* With gold passages the generator answers 85 percent correctly, so it can use evidence well when it gets it. With retrieved passages it answers 55 percent. The gap of 30 points appears when only the retrieval changes, and recall at 5 is only 60 percent. So the first effort should go to retrieval: hybrid search, query rewriting, better chunking, a fine-tuned embedding model, a reranker. Two checks are worth doing first. Look at the questions that fail with retrieved passages and see whether their passages were missing. And remember that gold passages may also be shorter and cleaner than real ones, so part of the gap may come from the form of the passages and not from recall.

**Exercise 34.5.** Under the binary independence model, show that adding a term that is equally likely in relevant and non-relevant documents ($p_t=q_t$) does not change the ranking.

*Solution.* The RSJ weight of the term is $\log\frac{p(1-p)}{p(1-p)}=\log1=0$. In the sum over present terms it adds 0, and the constant part $\log\frac{1-p}{1-p}=0$ as well. So every document gets the same score as before, and the order does not change. Such a term is equally likely in relevant and other documents, so its presence tells us nothing about relevance.

**Exercise 34.6.** WAND has three query terms with upper bounds 2.0, 1.5 and 0.5, and the current threshold is $\theta=3.2$. The cursors point at documents 10, 17 and 40 respectively. Which document is the pivot, and what happens next?

*Solution.* Sort the terms by the documents under their cursors: 10 (bound 2.0), 17 (bound 1.5), 40 (bound 0.5). Add the bounds in this order: 2.0 after the first term, 3.5 after the second. The first running sum that reaches the threshold 3.2 is at document 17, so the pivot is 17.

Documents 10 to 16 can appear only in the first list, because the other cursors already stand at 17 and 40. They can score at most 2.0, which is below 3.2, so they are skipped. The first cursor is at 10 and not at the pivot, so it jumps to the first entry at 17 or later. If that entry is 17, the document is scored fully; if it is later, a new pivot is computed.

**Exercise 34.7.** Show that $\mathbb E[\langle\bar o,o\rangle]\to\sqrt{2/\pi}$ as $D\to\infty$ for RaBitQ's sign code of a unit vector after a uniformly random rotation.

*Solution.* Let $z=Po$. A random rotation of a unit vector gives a vector $z$ spread evenly on the unit sphere. Then $\langle\bar o,o\rangle=\langle P^\top\mathrm{sign}(z),o\rangle/\sqrt D=\langle\mathrm{sign}(z),Po\rangle/\sqrt D=\frac1{\sqrt D}\sum_i|z_i|$, because rotation keeps inner products and $\mathrm{sign}(z_i)z_i=|z_i|$.

A vector spread evenly on the sphere can be written as $z=g/\Vert g\Vert$ with $g$ a vector of $D$ independent standard normal numbers. So

```math
\frac1{\sqrt D}\sum_i|z_i|=\frac{\frac1D\sum_i|g_i|}{\Vert g\Vert/\sqrt D}.
```

By the law of large numbers the numerator goes to $\mathbb E|g_1|=\sqrt{2/\pi}$, and the denominator, $\sqrt{\frac1D\sum_ig_i^2}$, goes to $\sqrt{\mathbb E g_1^2}=1$. So the ratio goes to $\sqrt{2/\pi}\approx0.798$. The ratio always lies between 0 and 1, so its expectation converges too, by the bounded convergence theorem.

**Exercise 34.8.** Clicks are logged with propensities $p_k=1/k$ for ranks 1 to 10, and a document is always shown at rank 10. Compare the variance of the inverse-propensity estimate of its relevance with that of a document always shown at rank 1, for $n$ impressions and relevance $r$.

*Solution.* Each weighted observation is $C/p$, where $C$ is 1 with probability $pr$ and 0 otherwise. A variable that is 1 with probability $s$ has variance $s(1-s)$, and dividing by $p$ multiplies the variance by $1/p^2$:

```math
\mathrm{Var}(C/p)=\frac{pr(1-pr)}{p^2}=\frac{r(1-pr)}{p}.
```

The average of $n$ independent impressions has $1/n$ of this. At rank 1, with $p=1$, the variance is $r(1-r)/n$. At rank 10, with $p=0.1$, it is $10r(1-0.1r)/n$. For $r=0.5$ these are $0.25/n$ and $4.75/n$, 19 times more. So documents shown deep in the list need many more impressions, or clipped weights, or randomised exposure that sometimes shows them higher.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview guides name, not questions reported from a particular company.

**Exercise 34.9 (easy).** A system returns six documents. The first, third and sixth are relevant, and the corpus holds four relevant documents in all. Find precision and recall at 3 and at 6, and the reciprocal rank.

*Solution.* At 3, two of three results are relevant: precision $2/3$, recall $2/4=0.5$. At 6, three of six: precision $0.5$, recall $3/4=0.75$. The first result is relevant, so the reciprocal rank is 1. Recall rose and precision fell as the list got longer, which is the usual trade.

**Exercise 34.10 (easy).** The top three results have grades 1, 2 and 0. The only relevant documents in the corpus are these two. Compute NDCG at 3 with the gain $2^g-1$.

*Solution.* The gains are 1, 3 and 0, and the discounts are $1/\log_22=1$, $1/\log_23=0.631$ and $1/\log_24=0.5$. DCG is $1+3\cdot0.631=2.893$. The best order is 2, 1, 0, with DCG $3+1\cdot0.631=3.631$. NDCG is $2.893/3.631=0.797$. Swapping the first two results would give 1.

**Exercise 34.11 (easy).** A corpus has one million documents. Compute the BM25 IDF of a term that occurs in 10 documents and of one that occurs in half of them.

*Solution.* The IDF is $\log\frac{N+1}{n_t+0.5}$. For $n_t=10$ it is $\log(1{,}000{,}001/10.5)=\log95{,}238=11.46$. For $n_t=500{,}000$ it is $\log(1{,}000{,}001/500{,}000.5)\approx\log2=0.69$. One occurrence of the rare term counts about 16 times as much.

**Exercise 34.12 (medium).** A document of 300 tokens contains a query term three times. The average length is 100 tokens and $k_1=1.2$. Compute the fraction $\frac{(k_1+1)f}{f+A_d}$ for $b=0$, $b=0.75$ and $b=1$.

*Solution.* The length ratio is 3. For $b=0$, $A_d=1.2$ and the fraction is $6.6/4.2=1.571$. For $b=0.75$, $A_d=1.2(0.25+2.25)=3.0$ and the fraction is $6.6/6.0=1.10$. For $b=1$, $A_d=3.6$ and the fraction is $6.6/6.6=1.00$. With full normalization three occurrences in a text three times the average length count like one occurrence in an average text.

**Exercise 34.13 (medium, interview topic).** An insurance company wants an assistant that answers questions about its policies. The policies change every week, answers must quote the policy text, and some policies are confidential to certain teams. Should it fine-tune a model on the policies or use RAG?

*Solution.* RAG. Weekly changes would need weekly fine-tuning, and a fine-tuned model cannot show where a fact came from or forget an old version reliably. With RAG, a new policy is indexed in minutes, the answer cites the exact text, and the permission filter in the retriever keeps confidential policies away from users who may not see them. Fine-tuned weights cannot enforce such permissions at all. Fine-tuning can still help with the style of answers or with using retrieved passages well, but the facts belong in the index.

**Exercise 34.14 (easy).** A query has cosine scores 0.6 for its positive and 0.4, 0.4 and 0.0 for three negatives. Compute the InfoNCE loss for $\tau=1$ and $\tau=0.05$.

*Solution.* With $\tau=1$ the exponentials are $e^{0.6}=1.822$, $e^{0.4}=1.492$ twice, and $e^0=1$. The probability of the positive is $1.822/5.806=0.314$, and the loss is $-\log0.314=1.159$. With $\tau=0.05$ the scaled scores are 12, 8, 8 and 0. The probability is $e^{12}/(e^{12}+2e^8+1)=0.965$, and the loss is 0.036. The two negatives with 0.4 get almost all of the remaining probability, so they get almost all of the push.

**Exercise 34.15 (medium).** A query has scaled scores 10 for its labelled positive, 9.5 for a “negative” that is in fact also relevant, and 2 for an easy negative. Compute the softmax probabilities and describe the gradient on the query.

*Solution.* The exponentials are about 22,026, 13,360 and 7.4, with sum 35,393. The probabilities are 0.622, 0.377 and 0.0002. The query gradient is $\frac1\tau(\sum_jp_jd_j-d_0)$, which here is about $\frac1\tau\cdot0.377(d_1-d_0)$, since the easy negative hardly counts. Gradient descent moves the query along $d_0-d_1$: toward the labelled positive and away from the unlabelled relevant document. The model learns to separate two documents that are both correct. This is why mined hard negatives must be checked.

**Exercise 34.16 (easy).** Ten million documents have 768-dimensional embeddings. Compute the storage in float32, in int8, as binary codes, and with PQ using 48 one-byte codes.

*Solution.* Float32: $10^7\cdot768\cdot4$ bytes $=30.72$ GB. Int8: one byte per number, 7.68 GB. Binary: 768 bits are 96 bytes, so 0.96 GB. PQ: 48 bytes per vector, so 0.48 GB. The last two are 32 and 64 times smaller than float32, before identifiers and index structure.

**Exercise 34.17 (medium).** An IVF index holds $10^8$ vectors in $10^4$ cells. A query probes 16 cells. How many distance computations does it make, and what share of exact search is this?

*Solution.* Each cell holds about $10^8/10^4=10^4$ vectors. The query compares itself with $10^4$ centres and $16\cdot10^4$ vectors, $1.7\cdot10^5$ in all. Exact search needs $10^8$. The share is $0.17$ percent, about 590 times less work, if the cells are of equal size. Unequal cells make some queries much more expensive, so the tail latency must be measured.

**Exercise 34.18 (medium).** Use the two codebooks of the product-quantization example in the text: $a_1=(0,0)$ and $a_2=(1,2)$ for the first piece, $b_1=(-1,0)$ and $b_2=(1,1)$ for the second. The query is $(1,1,1,1)$. Which of the codes (1, 2) and (2, 1) is closer?

*Solution.* The query's first piece $(1,1)$ has squared distance 2 to $a_1$ and $0+1=1$ to $a_2$. Its second piece $(1,1)$ has squared distance $4+1=5$ to $b_1$ and 0 to $b_2$. Code (1, 2) gets $2+0=2$, and code (2, 1) gets $1+5=6$. So (1, 2) is closer. Four table entries and two additions decide it.

**Exercise 34.19 (easy).** Three retrievers return lists. Document A is at ranks 1 and 5 in the first two lists and missing in the third. B is at ranks 3, 2 and 2. C is at rank 2 in the first, missing in the second, and at rank 1 in the third. Fuse them with RRF and $k=60$.

*Solution.* A gets $1/61+1/65=0.0318$. B gets $1/63+1/62+1/62=0.0481$. C gets $1/62+1/61=0.0325$. The order is B, C, A. B is never first, but it appears in all three lists, and this counts more than A's single first place.

**Exercise 34.20 (medium).** The query has token vectors $(1,0)$ and $(0.6,0.8)$. Document 1 has token vectors $(0,1)$ and $(0.8,0.6)$. Document 2 has one token vector $(0.707,0.707)$. Compute both MaxSim scores.

*Solution.* Document 1: the first query token scores 0 and 0.8, best 0.8; the second scores 0.8 and $0.48+0.48=0.96$, best 0.96. Total 1.76. Document 2: the first query token scores 0.707, the second $0.6\cdot0.707+0.8\cdot0.707=0.990$. Total 1.697. Document 1 wins because each query token finds its own good partner.

**Exercise 34.21 (medium).** A corpus has 2,000 documents of 3,000 tokens each. They are cut into chunks of 400 tokens with an overlap of 50. The last chunk of a document is moved back so that it ends with the document. How many chunks are there, how many tokens are stored, and how much memory do 1,024-dimensional float32 embeddings of the chunks take?

*Solution.* The step between chunk starts is 350 tokens. A document needs $\lceil(3{,}000-400)/350\rceil+1=\lceil7.43\rceil+1=9$ chunks. All documents give 18,000 chunks. Each document stores $9\cdot400=3{,}600$ tokens, 20 percent more than its length. The embeddings take $18{,}000\cdot4{,}096$ bytes, about 74 MB.

**Exercise 34.22 (medium, interview topic).** “The correct document is in the corpus, but the assistant gives a wrong answer. How do you find out why?”

*Solution.* Follow the document through the pipeline and stop at the first place where it is lost. Is it indexed, in its current version, and is the user allowed to see it? Is the needed text in one chunk, or was it cut apart or dropped (a table, for example)? Is the chunk in the candidate list of the first stage, with BM25, with dense retrieval, after fusion? Does the reranker keep it in the top $k$? Is it actually packed into the prompt, or cut by the token budget? If the passage reached the prompt, give the model the same question with only that passage. If it now answers correctly, the other passages distract it; if not, the generator misreads the passage. Each answer points to a different fix: indexing, chunking, retrieval, reranking, packing or generation.

**Exercise 34.23 (medium).** A system has $a=0.9$ and $b=0.2$, and the context contains sufficient evidence for 70 percent of the questions. What is the accuracy? Which share of sufficient contexts would give 80 percent, if $a$ and $b$ stayed the same?

*Solution.* $0.7\cdot0.9+0.3\cdot0.2=0.63+0.06=0.69$. We need $0.9r+0.2(1-r)=0.8$, so $0.7r=0.6$ and $r=0.857$. The assumption that $a$ and $b$ stay fixed is strong: the questions that a better retriever newly covers may be harder than the average.

**Exercise 34.24 (hard).** Three documents have retrieval prior $(0.5,0.3,0.2)$ and answer probabilities $(0.1,0.6,0.3)$. Compute the marginal likelihood, the responsibilities and the gradient of the loss with respect to the three retriever scores.

*Solution.* The marginal is $0.05+0.18+0.06=0.29$. The responsibilities are $0.05/0.29=0.172$, $0.18/0.29=0.621$ and $0.06/0.29=0.207$. The gradient is prior minus responsibility: $0.328$, $-0.321$ and $-0.007$. Its entries add up to 0, as they must, because adding the same number to all scores does not change a softmax. Descent lowers the first score, raises the second, and leaves the third almost unchanged, because its responsibility is close to its prior.

**Exercise 34.25 (medium).** A document was shown 1,000 times at rank 2, where the examination probability is 0.5, and got 150 clicks. It was shown 1,000 times at rank 5, with probability 0.2, and got 40 clicks. Estimate its relevance with and without inverse propensity weighting.

*Solution.* The raw click rates are 0.15 and 0.04, and together $190/2{,}000=0.095$. Weighted, each click at rank 2 counts 2 and each click at rank 5 counts 5: $(150\cdot2+40\cdot5)/2{,}000=500/2{,}000=0.25$. The two positions alone give 0.30 and 0.20. They differ by more than chance alone would usually give, which may mean that the propensity model is not quite right; with real data one would check this before trusting the estimate.

**Exercise 34.26 (hard).** Six facts a to f must be covered with two chunks of equal cost. Chunk 1 covers a, b, c and d. Chunk 2 covers a, b and e. Chunk 3 covers c, d and f. What does the greedy rule “take the chunk that adds most new facts” choose, and what is best?

*Solution.* Greedy first takes chunk 1, with four new facts. Then chunk 2 adds only e and chunk 3 only f, so greedy covers five facts. Chunks 2 and 3 together cover all six. So greedy is not optimal. For this kind of problem (maximum coverage with a fixed number of sets) the greedy rule is known to reach at least $1-1/e\approx63$ percent of the best coverage, and in practice it usually does much better. The example shows why one high-coverage chunk can crowd out a better pair.

**Exercise 34.27 (medium).** You must hold the vectors of 200 million documents in 64 GB of memory. Which of these fit: 1,024 dimensions in float32, 256 in float16, 256 in int8, and 1,024-bit binary codes?

*Solution.* Float32 at 1,024: $2\cdot10^8\cdot4{,}096$ bytes, 819 GB, no. Float16 at 256: 512 bytes each, 102 GB, no. Int8 at 256: 51.2 GB, yes, but only 12.8 GB remain for everything else. Binary at 1,024 bits: 128 bytes each, 25.6 GB, yes with room to spare, and rescoring with more precise vectors can read them from SSD for the top candidates only. Which one to choose depends on measured recall at the depth of the reranker, which must be tested on labelled in-domain queries.

**Exercise 34.28 (hard, interview topic).** For a question, the five best clean passages come from five different sources and score 0.82, 0.80, 0.79, 0.75 and 0.70. An attacker adds three passages from one account that score 0.90 each. The system passes the top five to the model. What does the model see, and what changes if at most one passage per source is allowed? What remains open?

*Solution.* Without the limit the top five are the three planted passages and the clean ones with 0.82 and 0.80. The model sees a majority of false text. With one passage per source it sees one planted passage and the four best clean ones, 0.82 to 0.75. The attack is weaker but not gone: the planted passage still stands first, and an attacker with three accounts would get through again. The limit must be combined with control over who can write, a record of where each text came from, checks of new texts, and prompts that ask the model to note conflicts between sources.

**Exercise 34.29 (hard).** Embeddings have dimension 1, so every query and document is one number, and the score is their product. Three documents have the values 1, 2 and 3. Show that document 2 can never be the single best result. Then show that in dimension 2 three documents can each be the best for some query.

*Solution.* For a query $q>0$ the scores are $q$, $2q$ and $3q$, so document 3 wins. For $q<0$ the order reverses and document 1 wins. For $q=0$ all scores are 0, a tie. So document 2 never wins alone, whatever the training. In two dimensions, put the three documents on the unit circle at angles 0, 120 and 240 degrees. A query equal to one of them scores 1 with it and $\cos120^\circ=-0.5$ with the others, so each document wins for its own query. A low dimension limits which top-1 results are possible at all, which is the simplest case of the sign-rank argument.

**Exercise 34.30 (medium).** Use the graph of the laboratory: FilmX is linked to Ann and Cannes, Ann to FilmX and Lyon, and Cannes only to FilmX. A random walk starts at FilmX. At each step it jumps back to FilmX with probability 0.5, and otherwise moves to a random neighbour. Compute the probabilities after one and after two steps, starting from all probability at FilmX.

*Solution.* After one step, half of the probability restarts at FilmX, and the other half is split between its two neighbours: FilmX 0.5, Ann 0.25, Cannes 0.25. For the second step we first move the walk. FilmX sends 0.25 each to Ann and Cannes. Ann has two neighbours and sends 0.125 to FilmX and 0.125 to Lyon. Cannes sends all of its 0.25 to FilmX. This gives FilmX 0.375, Ann 0.25, Cannes 0.25 and Lyon 0.125. Half of that, plus the restart of 0.5 at FilmX, gives FilmX 0.6875, Ann 0.125, Cannes 0.125 and Lyon 0.0625. The probabilities still add to 1. The passage about Ann and Lyon already scores $0.125+0.0625=0.1875$, although it shares no word with a question about FilmX.

**Exercise 34.31 (easy).** On a line the points 0, 10, 20, 30 and 40 form the upper layer of a graph, linked in a row. The lowest layer has all whole numbers from 0 to 40, each linked to its neighbours. Search for 27.4 from the point 0. Which points are visited, and how many steps are needed on each layer?

*Solution.* Above: 0, 10, 20, 30, three steps. The next point 40 is farther away (12.6 against 2.6), so we go down at 30. Below: 29, 28, 27, three steps. The next point 26 has distance 1.4, against 0.4 for 27. So we end at 27 after 6 steps. On the lowest layer alone, 27 steps would be needed.

**Exercise 34.32 (medium).** Use MMR with $\lambda=0.7$. The relevances are A 0.8, B 0.78 and C 0.6. The similarities are 0.9 for A and B, 0.1 for A and C, and 0.3 for B and C. In which order are the chunks chosen?

*Solution.* A comes first. B gets $0.7\cdot0.78-0.3\cdot0.9=0.276$, and C gets $0.7\cdot0.6-0.3\cdot0.1=0.39$. So C comes second and B last. For $\lambda=0.9$ we get $0.612$ for B and $0.53$ for C, and B would come second.

**Exercise 34.33 (medium).** A vector $z=(0,2)$ is normalized to $u=(0,1)$. The gradient with respect to $u$ is $g=(3,5)$. Compute the gradient with respect to $z$. What would it be for $z=(0,4)$?

*Solution.* $g^\top u=5$, so the bracket is $(3,5)-5\cdot(0,1)=(3,0)$. Divided by the length 2 this is $(1.5,0)$. For $z=(0,4)$ it is $(0.75,0)$. The part along the vector disappears, and a longer vector gets a smaller gradient.

**Exercise 34.34 (medium).** Two systems are compared on a question with 5 labelled relevant documents. The old system finds 4 of them in its first ten, the new one 3. The new one also returns 3 documents without a label. People judge them, and 2 are relevant. Compute recall at 10 before and after the new labels.

*Solution.* Before: old $4/5=0.80$, new $3/5=0.60$. After: there are 7 known relevant documents. The new system has $5/7=0.71$, and the old one $4/7=0.57$, if it did not return the two documents. The order has changed. So unlabelled results must be judged before a new system is rejected.

**Exercise 34.35 (hard, interview topic).** Extend the small retriever of the laboratory: what must change when there are 50 million documents instead of six? Name the parts of the program that no longer work.

*Solution.* The function `bm25` walks through all documents for each word to find the ones that contain it. This must become an inverted index with stored lists, and WAND skips most entries. The average length and the document counts are stored and updated. The function `dense` compares the query with every vector and must use an approximate index such as HNSW or IVF-PQ. The complete sorting is replaced by a search for the best 200. The rights are checked after the ranking here; with short lists this would leave too few results, so the filter must go into both searches. The indexes no longer fit on one machine or must be copied for safety: split the documents over several machines, ask all of them at the same time, and join their best results. The scores of BM25 need document counts over *all* parts, or the parts are not comparable. The fusion stays as it is, because it only sees two short lists.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
near = lambda x, y, tol=6e-4: np.allclose(x, y, atol=tol, rtol=0)
log2 = math.log2

# Measures of the ranking with grades 0, 2, 0, 1, 0 and three relevant documents.
dcg, idcg = 3 / log2(3) + 1 / log2(5), 3 + 1 / log2(3) + 1 / log2(4)
assert near([2 / 5, 2 / 3, dcg, idcg, dcg / idcg], [0.4, 0.6667, 2.323, 4.131, 0.5625])

# TF-IDF and BM25.
assert near(math.log(3 / 2), 0.405) and near(2 * math.log(1.5), 0.811)
assert near([f * 2.5 / (f + 1.5) for f in (1, 2, 5, 100)], [1.0, 1.4286, 1.9231, 2.4631])
idf = math.log(1 + 8.5 / 2.5)
assert near([idf, 4.4 / 3.2 * idf, 4.4 / 4.1 * idf], [1.482, 2.037, 1.590])

# InfoNCE example: scores 0.8, 0.5, 0.1 with temperatures 1 and 0.1.
for tau, p0, loss in ((1, 0.447, 0.805), (0.1, 0.9517, 0.0495)):
    e = np.exp(np.array([0.8, 0.5, 0.1]) / tau); p = e / e.sum()
    assert near([p[0], -math.log(p[0])], [p0, loss])
assert near(p[1:], [0.0474, 0.0009]) and near(p[1] / p[2], math.exp(4), 0.5) and near(math.exp(4), 54.6, 0.05)

# Exact search cost, IVF share, product quantization by hand, HNSW memory.
assert near([1e9 * 768 / 1e11, 1e9 * 768 * 4 / 1e12], [7.68, 3.072]) and near((10 * 1000 + 1000) / 1e6, 0.011)
q, x, rec = np.array([0, 1, 0, 0.]), np.array([1, 2, -1, .5]), np.array([1, 2, -1, 0.])
assert near([((q - x) ** 2).sum(), ((q - rec) ** 2).sum()], [3.25, 3.0])
assert 768 * 4 // 96 == 32 and near((3072 + 32 * 4) * 1e7 / 1e9, 32.0)

# MaxSim and pooled vectors, reciprocal rank fusion.
Q, D = np.array([[1, 0], [0, 1.]]), np.array([[.9, .1], [.2, .8], [.5, .5]])
assert near((Q @ D.T).max(1).sum(), 1.7) and near(Q.mean(0) @ D.mean(0), 0.5)
assert near([1 / 61 + 1 / 70, 2 / 63, 2 / 62, 1 / 61], [0.0307, 0.0317, 0.0323, 0.0164])

# Chunk count, latency, latent document, total probability.
assert math.ceil((10000 - 500) / 400) + 1 == 25 and 25 * 500 == 12500
assert 5 + 10 + 40 + 4000 / 20000 * 1000 == 255 and 200 / 50 == 4
assert near([0.6 * 0.2 + 0.4 * 0.8, 0.12 / 0.44, 0.32 / 0.44, 0.6 - 3 / 11], [0.44, 0.2727, 0.7273, 0.3273])
assert near(0.8 * 0.9 + 0.2 * 0.1, 0.74)

# Embedding storage.
assert near([1e6 * 1024 * 4 / 1e9, 1e6 * 256 * 2 / 1e9, 1e6 * 128 / 1e9], [4.096, 0.512, 0.128])
assert near([5e7 * 4096 / 1e9, 5e7 * 512 / 1e9, 5e7 * 128 / 1e9], [204.8, 25.6, 6.4])

# RSJ weight, 2-Poisson weight at f = 1 and its limit, binary-code shrinkage.
assert near(math.log(0.5 * 0.99 / (0.01 * 0.5)), 4.595)
pois = lambda f, lam: lam ** f * math.exp(-lam) / math.factorial(f)
mix = lambda f, pi: pi * pois(f, 6) + (1 - pi) * pois(f, .5)
w = lambda f: math.log(mix(f, .8) * mix(0, .1) / (mix(f, .1) * mix(0, .8)))
assert near([mix(1, .8), mix(1, .1), mix(0, .8), mix(0, .1)], [0.0726, 0.2744, 0.1233, 0.5461])
assert near([w(1), w(30), math.log(36)], [0.158, 3.568, 3.584])
assert near(math.sqrt(2 / math.pi), 0.798)

# Clicks: relevance 0.6 at rank 3; RankNet weights of question Q3.
assert near(0.6 / 3 * 3, 0.6) and near(0.2 * 3, 0.6)
assert near(-0.731 * 0.339, -0.248)

# Practice exercises 34.9 to 34.30.
assert near([2 / 3, 2 / 4, 3 / 6, 3 / 4], [0.6667, 0.5, 0.5, 0.75])
d1, d2 = 1 + 3 / log2(3), 3 + 1 / log2(3)
assert near([d1, d2, d1 / d2], [2.893, 3.631, 0.797])
assert near([math.log(1000001 / 10.5), math.log(1000001 / 500000.5)], [11.464, 0.693])
assert near([6.6 / (3 + 1.2), 6.6 / (3 + 3.0), 6.6 / (3 + 3.6)], [1.5714, 1.1, 1.0])
for scores, tau, p0, loss in (((.6, .4, .4, 0), 1, 0.3138, 1.1589), ((.6, .4, .4, 0), .05, 0.9647, 0.0360)):
    e = np.exp(np.array(scores) / tau); assert near([e[0] / e.sum(), -math.log(e[0] / e.sum())], [p0, loss])
e = np.exp([10, 9.5, 2]); assert near(e / e.sum(), [0.6223, 0.3775, 0.0002])
assert near([1e7 * 768 * 4 / 1e9, 1e7 * 768 / 1e9, 1e7 * 96 / 1e9, 1e7 * 48 / 1e9], [30.72, 7.68, 0.96, 0.48])
assert 10 ** 4 + 16 * 10 ** 4 == 170000 and near(1.7e5 / 1e8, 0.0017) and near(1e8 / 1.7e5, 588.2, 0.1)
assert [2 + 0, 1 + 5] == [2, 6]
assert near([1 / 61 + 1 / 65, 1 / 63 + 2 / 62, 1 / 62 + 1 / 61], [0.0318, 0.0481, 0.0325])
s = math.sqrt(.5); assert near([0.8 + 0.96, s + 0.6 * s + 0.8 * s], [1.76, 1.697])
assert math.ceil((3000 - 400) / 350) + 1 == 9 and near(18000 * 4096 / 1e6, 73.7, 0.05)
assert near([0.7 * 0.9 + 0.3 * 0.2, 0.6 / 0.7], [0.69, 0.857])
prior, lik = np.array([.5, .3, .2]), np.array([.1, .6, .3]); m = prior @ lik; resp = prior * lik / m
assert near([m, *resp, *(prior - resp)], [0.29, 0.1724, 0.6207, 0.2069, 0.3276, -0.3207, -0.0069])
est = [(150 * 2 + 40 * 5) / 2000, 150 * 2 / 1000, 40 * 5 / 1000, 190 / 2000]
assert near(est, [0.25, 0.30, 0.20, 0.095])
sd = math.sqrt(0.3 * (1 - 0.15) / 0.5 / 1000 + 0.2 * (1 - 0.04) / 0.2 / 1000); assert (0.30 - 0.20) / sd > 2.5
assert near([1 - 1 / math.e], [0.632])
assert near([2e8 * 4096 / 1e9, 2e8 * 512 / 1e9, 2e8 * 256 / 1e9, 2e8 * 128 / 1e9], [819.2, 102.4, 51.2, 25.6])
ang = np.radians([0, 120, 240]); P = np.c_[np.cos(ang), np.sin(ang)]; S = P @ P.T
assert all(S[i].argmax() == i for i in range(3)) and near(S[0, 1], -0.5)
r1 = {"FilmX": .5, "Ann": .25, "Cannes": .25}
moved = {"FilmX": .125 + .25, "Ann": .25, "Cannes": .25, "Lyon": .125}
r2 = {k: .5 * v + (.5 if k == "FilmX" else 0) for k, v in moved.items()}
assert near([r2["FilmX"], r2["Ann"], r2["Cannes"], r2["Lyon"], sum(r2.values()), r2["Ann"] + r2["Lyon"]],
            [0.6875, 0.125, 0.125, 0.0625, 1.0, 0.1875])
# Later additions: graph walk, normalized gradient, MMR, dimensions, new labels.
def walk(points, start, q):
    path = [start]
    while True:
        i = points.index(path[-1]); near_by = [points[j] for j in (i - 1, i + 1) if 0 <= j < len(points)]
        best = min(near_by, key=lambda p: abs(p - q))
        if abs(best - q) >= abs(path[-1] - q): return path
        path.append(best)
assert walk([0, 4, 8], 0, 5.2) == [0, 4] and walk(list(range(9)), 4, 5.2) == [4, 5]
assert walk([0, 10, 20, 30, 40], 0, 27.4) == [0, 10, 20, 30] and walk(list(range(41)), 30, 27.4) == [30, 29, 28, 27]
def back(z, g): z, g = np.array(z, float), np.array(g, float); u = z / np.linalg.norm(z); return (g - (g @ u) * u) / np.linalg.norm(z)
assert near(back((3, 4), (1, 0)), [.128, -.096]) and near(back((0, 2), (3, 5)), [1.5, 0]) and near(back((0, 4), (3, 5)), [.75, 0])
z, w, h = np.array([3., 4.]), np.array([1., 0.]), 1e-6              # numerical check of the same gradient
num = [((z + h * e) @ w / np.linalg.norm(z + h * e) - (z - h * e) @ w / np.linalg.norm(z - h * e)) / (2 * h) for e in np.eye(2)]
assert near(num, [.128, -.096], 1e-6)
mmr = lambda lam, rel, sim: lam * rel - (1 - lam) * sim
assert near([mmr(.5, .88, .95), mmr(.5, .7, .2), mmr(.7, .78, .9), mmr(.7, .6, .1), mmr(.9, .78, .9), mmr(.9, .6, .1)],
            [-.035, .25, .276, .39, .612, .53])
assert near([1e7 * 768 * 4 / 1e9, 1e7 * 3072 * 4 / 1e9], [30.72, 122.88]) and 1024 * 1 == 256 * 4
assert near([4 / 5, 3 / 5, 5 / 7, 4 / 7], [.8, .6, .714, .571])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Retrieval and evidence use

**Fundamentals.** A retriever returns four passages, of which exactly one is relevant. There are two relevant passages in total. Compute precision and recall at four.

**Follow-up.** An assistant gets 45 of 100 questions right with retrieved passages and 68 with human-selected passages. What diagnostic effect is observed, and why is 23 points an unsafe claim about the gain from replacing the retriever?

### Worked solutions

**Fundamentals.** Precision is the share of relevant documents among the results, $1/4$. Recall is the share of all relevant passages that were retrieved, $1/2$.

**Follow-up.** The assistant improves by 23 percentage points when the retrieved passages are replaced by the human-selected ones. This shows that the passages matter, but it is not the gain we would get from a better retriever. Human selection may also change the length, the order and how easy the evidence is to find, and a real retriever may not reproduce these conditions. Compare paired outcomes on the same questions, and keep the number of passages and the prompt fixed, before attributing the difference to retrieval.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Manning, Raghavan, and Schütze, *Introduction to Information Retrieval* (freely available), covers inverted indexes, scoring, and evaluation. Robertson and Zaragoza, "The probabilistic relevance framework: BM25 and beyond" (2009). Primary sources: Karpukhin et al., "Dense passage retrieval" (DPR, 2020); Xiong et al., "ANCE" (2021); Khattab and Zaharia, "ColBERT" (2020) and Santhanam et al., "ColBERTv2" (2022); Formal et al., "SPLADE" (2021); Jégou, Douze, and Schmid, "Product quantization for nearest neighbor search" (2011); Malkov and Yashunin, "HNSW" (2018); Johnson, Douze, and Jégou, "Billion-scale similarity search with GPUs" (FAISS, 2019); Lewis et al., "Retrieval-augmented generation" (2020); Gao et al., "HyDE" (2023); Cormack, Clarke, and Büttcher (2009) for reciprocal rank fusion; Liu et al., "Lost in the middle" (2024).

For the theory sections added in November 2026: Robertson and Zaragoza (2009) for the probability ranking principle, the binary independence model and the 2-Poisson derivation; Robertson and Walker, "Some simple effective approximations to the 2-Poisson model" (SIGIR 1994); Broder et al., "Efficient query evaluation using a two-level retrieval process" (CIKM 2003) for WAND; Formal, Piwowarski and Clinchant, "SPLADE" (2021, arXiv:2107.05720) and Paria et al. (2020) for the FLOPS regulariser; Weller et al., "On the theoretical limitations of embedding-based retrieval" (2025, arXiv:2508.21038); Guo et al., "Accelerating large-scale inference with anisotropic vector quantization" (ICML 2020, arXiv:1908.10396); Gao and Long, "RaBitQ" (SIGMOD 2024, arXiv:2405.12497); Cao et al. (2007) for ListNet and Xia et al. (2008) for ListMLE; Sun et al., "Is ChatGPT good at search?" (2023, arXiv:2304.09542); Joachims, Swaminathan and Schnabel, "Unbiased learning-to-rank with biased feedback" (WSDM 2017, arXiv:1608.04468); Asai et al., "Self-RAG" (2023, arXiv:2310.11511); Jin et al., "Search-R1" (2025, arXiv:2503.09516); Li et al., "Retrieval augmented generation or long-context LLMs?" (2024, arXiv:2407.16833); Zhang et al., "Qwen3 Embedding" (2025, arXiv:2506.05176); Enevoldsen et al., "MMTEB" (2025, arXiv:2502.13595). The 2023–2025 papers were read in their abstracts and, for the formulas and numbers quoted (the rank bounds and critical-$`n`$ extrapolation, the SPLADE weighting and FLOPS regulariser, the anisotropic loss, RaBitQ's estimator), in their HTML versions.

*Added in December 2026.* On chunking: Anthropic, [contextual retrieval](https://www.anthropic.com/news/contextual-retrieval) (2024); Günther et al., [late chunking](https://arxiv.org/abs/2409.04701) (2024). On sufficient context: Joren et al., [Sufficient Context](https://arxiv.org/abs/2411.06037) (2024). On reasoning-intensive retrieval: Su et al., [BRIGHT](https://arxiv.org/abs/2407.12883) (2024); Weller et al., [Rank1](https://arxiv.org/abs/2502.18418) (2025), and the reproduction [Don’t “Overthink” Passage Reranking](https://arxiv.org/abs/2505.16886) (2025). On page images: Faysse et al., [ColPali](https://arxiv.org/abs/2407.01449) (2024). On multi-vector efficiency: Dhulipala et al., [MUVERA](https://arxiv.org/abs/2405.19504) (2024). On graphs: Edge et al., [GraphRAG](https://arxiv.org/abs/2404.16130) (2024); Gutiérrez et al., [HippoRAG](https://arxiv.org/abs/2405.14831) (2024). On generative retrieval: Tay et al., [Differentiable Search Index](https://arxiv.org/abs/2202.06991) (2022). On attacks: Zou et al., [PoisonedRAG](https://arxiv.org/abs/2402.07867) (2025). For these papers we read the abstracts and search extracts, not every full text, and the numbers quoted in the chapter are those of the authors. Public interview guides, for example [DataCamp](https://www.datacamp.com/blog/rag-interview-questions) and [InterviewBit](https://www.interviewbit.com/varsity/blog/rag-interview-quest-with-ans/), name subjects such as chunking, RAG against fine-tuning, debugging wrong answers and evaluation. They are preparation guides, not reports of particular interviews. The questions marked as reported are paraphrased from [50 RAG interview questions reported from real loops](https://aiengineeringinsider.substack.com/p/50-rag-interview-questions-reported) (November 2026), which collects reports from Glassdoor, 1point3acres, PracHub and similar sites. On training questions: Bonifacio et al., InPars (2022), Dai et al., [Promptagator](https://arxiv.org/abs/2209.11755) (2022), and the reproduction [InPars+](https://arxiv.org/abs/2508.13930) (2025). On corrective RAG: Yan et al., [CRAG](https://arxiv.org/abs/2401.15884) (2024).

