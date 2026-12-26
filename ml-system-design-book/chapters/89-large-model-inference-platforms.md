# Large-model inference platforms

Two people press “send” at the same moment. Anna asks: “Give me a title for this mail.” Ben pastes a report of 100 pages and asks for a summary. Both get answers of about 300 words. Still, the work is very different. The model must read Ben's report before it can write the first word, and it must keep notes about the whole report in memory while it writes. If both requests run on the same machine, Ben's report can make Anna wait.

A platform for large models serves thousands of such requests at the same time, for many customers, on very expensive machines. This chapter builds one. First we calculate what one request costs in time and memory. From this we derive how many requests one machine can serve. Then we decide which request runs next, where it runs, how many machines we need, and what happens when something breaks. Chapter 44 derives the models of a single server in more detail, and Chapter 88 describes the products that use the platform.

## Workload and objectives

### The life of one request

A language model works with **tokens**, which are words or pieces of words. A request passes through two phases. In the **prefill** the model reads the whole prompt at once. At the end it knows the first token of the answer. In the **decode** phase it writes the answer, one token per step. Each step needs the tokens written before, so the steps cannot be done at the same time.

While reading a token, each layer computes two vectors for it, a key and a value (Chapter 16). Later tokens need them again. So they are stored in the **KV cache** and not computed again. The cache of a request grows by one entry with every token and stays in memory until the request is finished.

Two times describe what the user feels. The **time to first token** (TTFT) contains the waiting, the prefill and the first step. The **time per output token** (TPOT) is the time between two tokens. Suppose that a request waits 0.1 s, its prompt needs 0.4 s, and each of the 400 output tokens needs 25 ms. The first token appears after about 0.5 s, and the answer is complete after $0.5+399\cdot0.025\approx10.5$ s. A TPOT of 25 ms means 40 tokens per second. This is faster than most people read. A program that waits for the complete answer cares about the 10.5 s.

### Different requests, different goals

A chat has short or medium prompts, and the user watches the answer. A question about long documents has a huge prompt and a short answer. An assistant for programmers sends the same growing conversation again and again, with calls of tools in between. A batch job, such as summarizing a million reviews, has no waiting user and only a deadline. Such groups are called **request classes**.

The lengths are very uneven. Most prompts are short, and a few have hundreds of thousands of tokens. So an average is not enough. If 99 requests have 1,000 tokens and one has 200,000, the average is 2,990, and two thirds of the work comes from one request.

A **service objective** says what must hold, for whom and how often. An example: for chat prompts below 8,000 tokens, 95 percent of the first tokens appear within 1 s, and 95 percent of the requests have an average TPOT below 40 ms. The number of tokens per second alone is no good goal, because a server can produce many tokens while everybody waits. **Goodput** counts only the requests that met their objectives. If a server finishes 100 requests per second and 70 meet both limits, its goodput is 70 requests per second.

The following (invented) measurement of one replica shows why the difference matters:

| Requests arriving per second | Finished per second | Within the limits per second |
|---|---|---|
| 10 | 10 | 10 |
| 15 | 15 | 14.5 |
| 18 | 18 | 12 |
| 25 | 19 | 3 |

At 25 the machine works harder than ever, and almost all users are unhappy: the lines are long, and nearly every answer comes too late. The useful capacity of this replica is about 15 requests per second and not 19. So capacity is always measured together with the limits.

## The performance model for capacity planning

### Prefill: arithmetic is the limit

A model with $P$ weights uses each weight about once for each token: one multiplication and one addition. So one token costs about $2P$ floating-point operations. For a prompt of $n$ tokens this is $2Pn$. All tokens of the prompt can be computed together, so the processor is well used. If it sustains $F$ operations per second, it reads

```math
r_p=\frac{F}{2P}
```

prompt tokens per second. Our example in this chapter is a model with 100 billion weights ($P=10^{11}$) on four accelerators that together sustain $F=1.6\cdot10^{15}$ operations per second. So $r_p=1.6\cdot10^{15}/(2\cdot10^{11})=8{,}000$ tokens per second. A prompt of 4,000 tokens needs 0.5 s.

The formula leaves out one part. In attention each token is compared with all earlier ones. How much work is this in one layer of width $H$ for $S$ tokens? A layer has several heads. Together their queries have $H$ numbers per token, and so have the keys. One score is an inner product: multiply number by number and add. For all heads together this needs $H$ multiplications and $H$ additions for each pair of tokens, so $2H$. There are $S\cdot S$ pairs, which gives $2S^2H$. Then each token collects a weighted sum of the values of all tokens. For each pair, $H$ numbers are multiplied by the weight and added, again $2H$. So the second part also costs $2S^2H$, and together it is $4S^2H$. A token looks only at earlier tokens, so half of this is needed. For $L$ layers this is $2LS^2H$, or $2LSH$ per token. This grows with the length, while $2P$ does not. With $L=96$ and $H=8{,}192$, the two are equal at $S=P/(LH)\approx127{,}000$ tokens. So for prompts of a few thousand tokens we may ignore attention, and for a prompt of 127,000 tokens it doubles the work.

### Decode: reading memory is the limit

In a decode step each request gets one new token. The arithmetic is small, $2P$ operations. But the processor must read *all* weights from its memory. With two bytes per weight our model has 200 GB. The four accelerators read together 13.4 TB per second. So one step needs at least $200/13{,}400$ s $=14.9$ ms, even for a single request. The arithmetic would need only $2\cdot10^{11}/1.6\cdot10^{15}$ s $=0.125$ ms. The processor waits for memory almost all the time.

This explains why **batching** is so important. If 64 requests take the step together, the weights are read only once for all of them. Each request adds the reading of its own cache and its own arithmetic. For a batch of $B$ requests with an average of $\bar\ell$ cached tokens, the step takes about

```math
t_{\text{step}}(B)\approx\max\negthinspace\left(\frac{W+B\thinspace\bar\ell\thinspace m_{\text{KV}}}{\text{BW}},\ \frac{2P\thinspace B}{F}\right).
```

Here $W$ is the size of the weights in bytes, $m_{\text{KV}}$ is the size of the cache for one token, and BW is the memory bandwidth. The first term is the time for reading, the second the time for arithmetic, and the slower one counts, because both happen at the same time.

How large is $m_{\text{KV}}$? Each of $L$ layers stores a key and a value (factor 2) for each of $n_{kv}$ heads with $d_h$ numbers of $b$ bytes. Our model has 96 layers, 8 heads, 128 numbers per head and 2 bytes:

```math
m_{\text{KV}}=2\thinspace L\thinspace n_{kv}\thinspace d_h\thinspace b=2\cdot96\cdot8\cdot128\cdot2=393{,}216\ \text{bytes}.
```

Only the heads for keys and values count. In grouped-query attention (Chapter 18) many query heads share one of them, and this is why the cache is small enough.

The laboratory computes the step time for caches of 2,000 tokens per request:

| Batch | Step | All requests together | Each request |
|---|---|---|---|
| 1 | 15.0 ms | 67 tokens/s | 67 tokens/s |
| 8 | 15.4 ms | 520 tokens/s | 65 tokens/s |
| 32 | 16.8 ms | 1,904 tokens/s | 60 tokens/s |
| 64 | 18.7 ms | 3,426 tokens/s | 54 tokens/s |
| 128 | 22.4 ms | 5,705 tokens/s | 45 tokens/s |
| 256 | 32.0 ms | 8,000 tokens/s | 31 tokens/s |

From batch 1 to 64 the machine produces 51 times as many tokens, and each user loses only 20 percent of the speed. At 256 the arithmetic becomes the limit. From there on a larger batch slows every request, and the total no longer grows.

### Lines in front of the machine

A replica can be fast and the user can still wait, because others came first. Two results from the theory of queues are enough for most interviews.

**Little's law.** The average number of requests in a system equals the arrival rate times the average time that a request stays: $N=\lambda T$. To see why, let every request pay one cent per second of its stay. Seen from the requests, each pays $T$ cents on average, and $\lambda$ of them arrive per second. So the income is $\lambda T$ per second. Seen from the system, at each moment $N$ requests are present, and each pays one cent per second: $N$ per second. It is the same money. The law needs no assumption about the kind of arrivals. If 100 requests per second arrive and each stays 10 s, then 1,000 are in the system, and we need room for 1,000 caches.

**The waiting time near the limit.** Suppose requests arrive according to a Poisson process with rate $\lambda$. Over a short interval of length $dt$, the chance of an arrival is approximately $\lambda\,dt$, independently of the earlier queue history. One machine serves requests in arrival order, each in exactly $s$ seconds. Assume $\rho=\lambda s<1$, so there is enough capacity for a steady queue. In the long run the server spends $s$ seconds on each of the $\lambda$ requests per second, so it is busy a fraction $\rho$ of the time. Let $W$ be the mean time from arrival until service begins.

Poisson arrivals sample the queue as it looks at an arbitrary time. To see the connection, consider any queue state that occupies a fraction $f$ of the time. The probability of an arrival in the next short interval is the same in that state as in every other state. So approximately a fraction $f$ of all arrivals see it just before joining. An arrival thus finds the server busy with probability $\rho$. Given that it is busy, the remaining time is uniformly spread between 0 and $s$ because all services have that same length. This gives a mean remaining service of $\rho s/2$ including idle arrivals. The arrival must also wait for every request already in line. Little's law gives $\lambda W$ such requests on average, and each needs $s$ seconds. Their contribution is $\lambda Ws=\rho W$.

```math
W=\frac{\rho s}2+\rho W\quad\Longrightarrow\quad W=\frac{\rho}{2(1-\rho)}\thinspace s.
```

At $\rho=0.5$ the wait is half a service time. At 0.8 it is 2 service times, at 0.9 it is 4.5, and at 0.98 it is 24.5. Now let the service times be independent draws of a random duration $S$, independent of the arrivals, with a finite second moment. A service of length $x$ occupies $x$ seconds of the busy timeline, so it is sampled by arrivals in proportion to $x$. During that service the average remaining time is $x/2$. Weighting by the time occupied gives a mean of $\mathbb E[S\cdot S/2]/\mathbb E[S]$ when the server is busy. The requests already queued each need $\mathbb E[S]$ seconds on average because their own service times have yet to affect how long they wait. The same equation for $W$ therefore holds with $\rho=\lambda\mathbb E[S]$ and $\mathbb E[S^2]/(2\mathbb E[S])$ in place of $s/2$. At the same mean service time, greater variance raises the wait because $\mathbb E[S^2]=\operatorname{Var}(S)+(\mathbb E[S])^2$. [MIT queueing notes](https://web.mit.edu/modiano/www/6.263/lec8.pdf)

An example: 9 of 10 prompts take 0.1 s and one takes 2 s. The mean is 0.29 s. The mean of the squares is $0.9\cdot0.01+0.1\cdot4=0.409$. At $\rho=0.7$ the wait is $\frac{0.7}{0.3}\cdot\frac{0.409}{2\cdot0.29}=1.65$ s. If all prompts took 0.29 s, it would be only 0.34 s. So a few long prompts make everybody wait five times longer, at the same total load. This is the reason for separate pools and for prefill in pieces.

### Memory is the second limit

The four accelerators have 80 GB each, 320 GB together. The weights take 200 GB. After working memory and a reserve, about 100 GB remain for the cache. This is room for $10^{11}/393{,}216\approx254{,}000$ tokens. With 2,000 tokens per request, 127 requests fit. So the batch of 256 in the table is impossible on this machine. A single request with 128,000 tokens would take half of the room.

So a replica has several capacities, and the smallest one counts:

```math
C=\min(C_{\text{memory}},\ C_{\text{latency}},\ C_{\text{compute}}).
```

Suppose that 64 requests fit into memory, but the TPOT limit is already reached with 32. Then the capacity is 32. In practice one measures a table like the one above with the real model and picks the largest batch that keeps the objective. If the limit is 50 ms and the measured steps are 20, 27, 36 and 58 ms for 8, 32, 64 and 128 requests, we choose 64, even though 128 gives more tokens per second.

### Five places where time is lost

Most performance questions become easy if we first name the scarce resource. It can be the arithmetic, the bandwidth of the memory, the size of the memory, the connection between devices, or the waiting line in front of them. Each needs another remedy. More arithmetic does not help a decode that waits for memory. A faster kernel does not help a request that waits in a line. A processor can also report “100 percent busy” while it waits for memory, because this number only says that some work was running.

The opposite reading is possible too: the display of the arithmetic units shows little use, and still each step is slow. Then the memory bandwidth is probably at its limit, and faster arithmetic would change nothing.

### Five formulas to remember

With these five you can estimate most of this chapter on a whiteboard.

| What | Formula | In our example |
|---|---|---|
| Memory for the weights | $W=P\cdot b_w$, with $b_w$ bytes per weight | $10^{11}\cdot2=200$ GB |
| Reading speed of the prefill | $r_p=F/(2P)$ | 8,000 tokens per second |
| Shortest decode step | $W/\text{BW}$ | 14.9 ms |
| Cache per token | $2\thinspace L\thinspace n_{kv}\thinspace d_h\thinspace b$ | 393 KB |
| Requests in the system | arrival rate times time in the system (Little's law) | 100 per second for 10 s: 1,000 |

## Serving-engine mechanisms

An **engine** is the program that runs the model on one replica. Examples are vLLM, SGLang and TensorRT-LLM. It uses a handful of mechanisms, and interviewers expect you to explain each with its reason and its price.

### Continuous batching

Take a machine with two places and four requests that need 4, 1, 2 and 1 tokens. With **static batching** the first two run together until both are finished, and then the next two:

| Step | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Place 1 | R1 | R1 | R1 | R1 | R3 | R3 |
| Place 2 | R2 | – | – | – | R4 | – |

Request 2 is finished after one step, and its place stays empty for three. All four are done after 6 steps, and 8 of 12 places were used.

With **continuous batching** a waiting request moves in as soon as a place is free:

| Step | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Place 1 | R1 | R1 | R1 | R1 |
| Place 2 | R2 | R3 | R3 | R4 |

Now 4 steps are enough, and no place is ever empty. With real lengths the difference is larger. If one of 32 answers has 2,000 tokens and the others have 100, static batching leaves 31 places empty for 1,900 steps.

The method was introduced by Orca (2022). After every step the scheduler decides anew who takes part. In the laboratory, with 8 places and very uneven lengths, static batching uses 2.7 places on average and continuous batching 7.9. That is 2.9 times the throughput on the same machine.

### Paged KV memory

How much memory should a request get? We do not know how long the answer will be. If each request gets one continuous piece for the maximum of 32,000 tokens and uses 2,000, then 94 percent is wasted.

**Paged memory** (PagedAttention in vLLM, 2023) works like the memory of an operating system. The cache is divided into small blocks of, for example, 16 tokens. A request gets a new block only when the last one is full. A table says where its blocks are; they need not lie next to each other. At most one block per request is partly empty, so at most 15 places are wasted. Blocks can also be shared: if two requests begin with the same text, both tables point to the same blocks. If one of them needs to change a shared block, it first gets its own copy.

### Chunked prefill

Ben's report has 80,000 tokens. At 8,000 tokens per second the prefill takes 10 s. If it runs in one piece, nobody else on this replica gets a token for 10 s.

**Chunked prefill** (Sarathi-Serve, 2024) cuts the prompt into pieces and mixes them with decode steps. With pieces of 512 tokens, each step gets $512/8{,}000=64$ ms longer. Ben waits a little longer, and the others continue to write, but slower. Even 64 ms may be too much for a TPOT limit of 40 ms. So the size of the pieces must follow from the limit.

In the current vLLM documentation (read in December 2026) this is the default. In each step all waiting decodes come first, and the rest of a token budget is filled with prefill. The budget is the parameter `max_num_batched_tokens`. A small value, such as 2,048, gives an even stream of tokens. A large one, above 8,192, gives faster first tokens and more throughput. This one number moves the compromise between the two users.

### Prefix caching

Many requests begin with the same text: the instructions of a product, a long document, or the earlier turns of a conversation. If the cache of this beginning is kept, the next request can skip its prefill. How does the engine find it?

It computes a **hash** for every full block, and this hash includes the hash of the block before. So the hash of block 3 depends on the tokens of blocks 1, 2 and 3. Two requests have the same hash for a block only if everything up to there is the same. The engine looks up block after block, until the first one that is unknown. 

A small example with blocks of 4 tokens. The first request has the tokens [A B C D] [E F G H] [I J]. Two blocks are full. Their hashes are $h_1=\mathrm{hash}(\text{start},ABCD)$ and $h_2=\mathrm{hash}(h_1,EFGH)$. The last block is not full and is not stored for others. The second request is [A B C D] [E F G H] [K L M N]. The engine computes $h_1$ and $h_2$, finds both, and reads only the last four tokens. The third request is [X B C D] [E F G H]. Its first hash is different. Its second block has the same tokens as before, but its hash contains the first one, so it is different as well. This is right: the numbers in the cache for “E F G H” depend on everything before them.

One changed token at the beginning changes all later hashes. This is why the date should not stand in the first line of a prompt. SGLang uses a tree instead of a table of hashes, with the same effect.

If memory is needed, blocks that no running request uses are removed, the longest unused first. The end of a text is removed before its beginning, because a block is useless without the ones before it.

**What must match.** The key contains more than the text: the version of the model and of the tokenizer, the adapter, and images if there are any. The numbers in the cache of another version have the same shape and are still wrong.

**Caches reveal something.** A stored beginning gives a faster first token. Somebody could therefore test whether another customer recently sent a certain text. Gu et al. (2025) examined 17 providers in autumn 2024 and found signs of a cache shared between all users at seven of them. The remedy is to add a secret of the tenant to the first hash. vLLM offers this as a “cache salt”. Then only requests with the same salt share blocks. The price is that a public instruction text is stored once for each tenant.

### Speculative decoding

A decode step reads all weights to produce one token per request. Checking several proposed tokens costs almost the same, because the weights are still read only once. **Speculative decoding** uses this. A small, fast **draft** model proposes $k$ tokens. The large model then processes all of them in one step, and accepts them from the left until the first one that it rejects. A special rule for accepting and replacing tokens makes sure that the answers have exactly the same probabilities as without the draft.

**The rule.** Let $q(x)$ be the probability that the draft gives to token $x$, and $p(x)$ that of the large model. The draft proposes $x$ at random according to $q$. We accept it with probability $\min(1,p(x)/q(x))$. So a token that the draft likes too much is sometimes refused. After a refusal we draw a replacement from the probabilities that the draft has neglected: from $\max(0,p(x)-q(x))$, divided by its sum.

*By hand.* There are two tokens, A and B. The draft says 0.7 and 0.3, and the large model 0.5 and 0.5. If A is proposed, we accept it with probability $0.5/0.7=0.714$. If B is proposed, we always accept it. So A comes out with $0.7\cdot0.714=0.5$. B comes out directly with 0.3. In the remaining cases, $0.7\cdot0.286=0.2$, we draw a replacement. Only B was neglected ($0.5-0.3=0.2$), so the replacement is B. Together B has $0.3+0.2=0.5$. Both have exactly the probabilities of the large model.

*In general.* Token $x$ is proposed and accepted with probability $q(x)\min(1,p(x)/q(x))=\min(q(x),p(x))$. The probability of a refusal is $1-\sum_y\min(q(y),p(y))$. This equals $\sum_y\max(0,p(y)-q(y))$, because $p(y)=\min(q(y),p(y))+\max(0,p(y)-q(y))$ and the $p(y)$ add up to 1. So the refusal cancels with the sum in the replacement rule, and the replacement adds exactly $\max(0,p(x)-q(x))$. The total is $\min(q(x),p(x))+\max(0,p(x)-q(x))=p(x)$. The rate of acceptance is $\sum_y\min(q(y),p(y))$, here $0.5+0.3=0.8$. It is high if the two models agree.

How many tokens do we gain per step? For this calculation assume the output does not end during the step, and that each proposed token has the same conditional acceptance probability $\alpha$ given that all earlier proposals were accepted. The chance of accepting the first $i$ tokens is then $\alpha^i$, by multiplication of conditional probabilities. Each accepted position contributes one token with that probability. The large model also gives one token of its own, either the replacement for the first rejection or the token after the last accepted proposal. Add the expected contributions to get

```math
1+\alpha+\alpha^2+\cdots+\alpha^k=\frac{1-\alpha^{k+1}}{1-\alpha}.
```

For $\alpha<1$, multiply the sum by $1-\alpha$ and the middle terms cancel. When $\alpha=1$, all proposals are accepted and the sum is $k+1$. For $\alpha=0.8$ and $k=4$ the sum is $1+0.8+0.64+0.512+0.410=3.36$ tokens. Assume one verification pass costs as much as an ordinary large-model step and each draft step costs 10 percent of that time. The speed-up is then $3.36/(1+4\cdot0.1)=2.4$. With $k=12$ it is 2.15, because late proposals are rarely accepted and still cost time. The best $k$ here is 6, with 2.47. For $\alpha=0.6$ the best is $k=3$, with 1.67.

In a large batch the gain shrinks. The arithmetic for rejected tokens is then no longer free, because the processor has little idle time. So speculation suits small batches with strict limits, long answers and predictable text such as code. The proposals can also come from extra prediction heads of the model itself (Medusa) or simply from the prompt, for example when a text is copied with small changes.

### How the answer is chosen matters too

The usual method keeps one text per request. **Beam search** keeps the $b$ best beginnings at the same time (Chapter 33). It needs up to $b$ places in the batch and $b$ caches, although the common beginning can be shared. It is useful for translation and rarely for chat. The same holds if a product asks for eight answers and chooses the best: the prefill is paid once, and the decode eight times.

Some models avoid the growing cache. State-space models (Chapter 19) keep a state of fixed size, whatever the length of the text. Then a long context costs no more memory than a short one. The price is that details from far back can be lost, and many models therefore mix both kinds of layers.

### Smaller numbers

**Quantization** stores weights with fewer bits (Chapter 45). Take the four weights 0.80, −0.30, 0.05 and −0.62. With 4 bits we can use the whole numbers from −7 to 7. We choose a common factor, the largest absolute value divided by 7: $0.80/7=0.114$. Dividing and rounding gives 7, −3, 0 and −5. The engine stores these four small numbers and the factor. Multiplied back they are 0.80, −0.34, 0 and −0.57. The small weight 0.05 has disappeared, and the others are slightly wrong. If one weight in the group were 8.0, the factor would be ten times larger, and all others would become 0 or ±1. This is why each small group has its own factor, and why single large values are treated separately. With 8 instead of 16 bits our model has 100 GB. A small-batch decode step must read only half, so it becomes almost twice as fast. In addition 100 GB of memory become free, and the room for the cache doubles from 100 to 200 GB. The prefill gains less, because it is limited by arithmetic. It becomes faster only if the hardware computes faster with small numbers.

The **cache** can be quantized too. For long contexts this can bring more than smaller weights, because the cache then takes the larger part of the memory. Both must be tested on the real tasks and at the real lengths. An error that is invisible at 4,000 tokens can appear at 100,000.

### The same prompt, different answers

At temperature 0 the model always takes the most probable token. One would expect the same answer every time. In practice answers differ. A test by Thinking Machines (2025) reports 80 different answers for 1,000 equal requests to a normal engine. The main reason, according to the authors, is the batch. Computers round after each addition, so the result of a sum depends slightly on the order (Chapter 6). With another batch size the kernels add in another order. If two tokens are almost equally probable, a tiny difference decides, and from there the texts differ. And the batch depends on the other users.

Kernels whose result does not depend on the batch remove the effect. In their test the run time rose from 26 to 42 s. For most products this is not worth it. For tests, for reinforcement learning and for investigations it can be.

### The work beside the accelerator

Text is cut into tokens, tokens are turned back into text, and thousands of connections stay open. A character such as an emoji can consist of several tokens, so the server must hold back incomplete ones. If a user has a slow connection, unsent text piles up, and its amount must be limited. If the user closes the window, the message must reach the scheduler, or the machine writes an answer for nobody. All this runs on normal processors. If they are too slow, the accelerator waits for the next step.

## Parallelism and the size of a replica

A **replica** is a group of devices that together hold one copy of the model.

**Tensor parallelism** splits every layer over several devices. Each device reads only its part of the weights, so the step becomes faster, and the memory for the cache grows. But the devices must exchange results in every layer, usually twice.

Let us estimate the gain. Our model has 96 layers. Suppose that one exchange takes 20 microseconds among 4 devices and 30 among 8. With 4 devices, reading the weights takes 14.9 ms, and the $2\cdot96$ exchanges take 3.8 ms: together 18.7 ms. With 8 devices, reading takes 7.5 ms and the exchanges 5.8 ms: together 13.3 ms. So twice as many devices make the step only 1.4 times faster, and each token costs 40 percent more device time. With 16 devices, reading would take 3.7 ms, but the exchanges would dominate. (The times of the exchanges are assumptions. They are short, because the data are small. What counts is the delay of starting.) **Pipeline parallelism** gives each device whole layers. It allows models that do not fit into one server. A single request does not become faster, because it passes the devices one after the other: with two groups, each reads half of the weights in 7.5 ms, and together these are again 14.9 ms plus the transfer. But while the second group works on one batch, the first can work on another. So two batches run at the same time, and the throughput doubles. **Expert parallelism** is used for mixtures of experts (Chapter 20). Each token visits only a few experts, which live on different devices.

DeepSeek-V3 is a well-known example. It has 671 billion weights, but only 37 billion are used for one token. So the arithmetic per token is that of a 37-billion model, $2\cdot37=74$ billion operations. The memory must still hold all 671 billion. With one byte each this is 671 GB, more than eight devices with 80 GB. Now think of a layer with 256 experts, of which each token visits 8. If only one request is active, 8 experts have one token each and 248 have nothing. With 256 requests each expert gets $256\cdot8/256=8$ tokens on average. So such models need large batches, and therefore many devices that work together. If one expert gets four times as many tokens as the others, everybody waits for its device. Large batches even this out.

How large should a replica be? Suppose that the model fits on two devices, with little room for the cache. With four devices the room for the cache grows much more than twofold, since the weights are stored only once. With eight, each step contains more communication, and one failure takes eight devices out of service. If one device fails on a given day with probability 0.1 percent, a replica with two fails with 0.2 and one with eight with $1-0.999^8=0.8$ percent. The usual choice is the *smallest* group that gives enough room for the cache and keeps the time limits. More throughput comes from more replicas.

A smaller model can therefore save more than its size suggests. If it fits on one device, all communication disappears, more room is left for the cache, and a new replica starts faster.

## Disaggregated prefill and decode

Prefill needs arithmetic, and decode needs memory bandwidth. On the same machine they also disturb each other. **Disaggregation** gives each phase its own machines (DistServe, Splitwise, Mooncake). A prefill replica reads the prompt. Then it sends the cache to a decode replica, which writes the answer.

The price is the transfer. A prompt of 10,000 tokens has $10{,}000\cdot393{,}216$ bytes, about 3.9 GB. Over a connection of 50 GB per second this takes 79 ms. This can be hidden in part: the cache of layer 1 is sent while layer 2 is still being computed. The transfer must also be able to fail safely. If the decode replica dies, the request starts again with the prefill. If nobody fetches the cache, it must be deleted after some time.

When is it worth it? With long prompts, strict limits for the time per token, a large fleet and a fast network. A small fleet loses flexibility: at one moment the prefill machines have nothing to do, while the decode machines are full. For short prompts, chunked prefill on common machines is simpler and often as good.

## Where KV state should live: pool ratio, transfer bandwidth and tiered caches

### The ratio of the two pools

Our platform must read one million prompt tokens and write 300,000 tokens per second. A prefill replica reads 8,000 per second, so we need $10^6/8{,}000=125$. A decode replica writes 3,100 within the limit, so we need $300{,}000/3{,}100=97$. The ratio is 1.29. It belongs to this traffic. If users send longer documents tomorrow, we need more prefill replicas. So real systems let some machines change their role.

### How much data moves

Each prompt token creates $m_{\text{KV}}$ bytes that must move. A prefill replica therefore produces

```math
r_p\thinspace m_{\text{KV}}=\frac{F\thinspace m_{\text{KV}}}{2P}=8{,}000\cdot393{,}216\approx3.15\ \text{GB per second},
```

and 125 of them 393 GB per second. For one connection this is little, and for the network as a whole it is a lot. It also comes in bursts of several GB.

### Load a stored beginning, or compute it again?

A stored beginning of $\ell$ tokens can lie in slower memory: in the main memory of the host, on a local disk, or on another machine. Loading it takes $\ell m_{\text{KV}}/R$ seconds at a rate of $R$ bytes per second. Computing it again takes $2P\ell/F$ seconds. Loading is faster if

```math
\frac{\ell\thinspace m_{\text{KV}}}{R}<\frac{2P\ell}{F}\iff R>\frac{F\thinspace m_{\text{KV}}}{2P}.
```

The length $\ell$ cancels. The right side is the 3.15 GB per second from above. In words: a store is worth reading from if it delivers the cache faster than the prefill would produce it. For 10,000 tokens, computing takes 1,250 ms. The laboratory compares:

| Store | Time for 10,000 tokens |
|---|---|
| Main memory of the host, four PCIe links | 20 ms |
| Local disks | 164 ms |
| Other machine, network with 100 Gbit/s | 315 ms |
| Other machine, network with 25 Gbit/s | 1,268 ms |

The last one is no better than computing. For very long texts loading is even better than the formula says, because we ignored attention. Models with a small cache per token make such stores attractive. This is one reason for grouped-query and latent attention (Chapter 18). A store is only useful if its contents are asked for again. Chapter 44 derives the hit rate.

DeepSeek published numbers of one day of its service in 2025. Of 608 billion input tokens, 342 billion, or 56 percent, came from a cache on disks. So more than half of the prefill was avoided.

```python
# Lab 89.C: where KV state should live, for the worked design (100B dense, 393 KB of KV per token).
R89C_P, R89C_MKV = 1e11, 2*96*8*128*2          # parameters; KV bytes per token
R89C_F = 1.6e15                                 # effective FLOP/s of one 4-GPU replica in prefill
R89C_IN, R89C_OUT = 1.0e6, 3.0e5                # fleet input and output tokens per second at peak
R89C_PREFILL_RATE = R89C_F/(2*R89C_P)           # prompt tokens/s per replica
R89C_DECODE_RATE = 3100.0                       # output tokens/s per replica at the TPOT objective
r89c_np, r89c_nd = R89C_IN/R89C_PREFILL_RATE, R89C_OUT/R89C_DECODE_RATE
print(f"prefill replicas {r89c_np:.0f}, decode replicas {r89c_nd:.0f}, ratio {r89c_np/r89c_nd:.2f}")
print(f"KV produced by the fleet {R89C_IN*R89C_MKV/1e9:.0f} GB/s; per prefill replica {R89C_PREFILL_RATE*R89C_MKV/1e9:.2f} GB/s")
# Reading a cached prefix of l tokens from a tier with bandwidth B beats recomputing it when
# l*m_KV/B < 2*P*l/F, i.e. B > F*m_KV/(2P); the prefix length cancels (attention FLOPs ignored).
r89c_breakeven = R89C_F*R89C_MKV/(2*R89C_P)
print(f"break-even tier bandwidth per replica {r89c_breakeven/1e9:.2f} GB/s")
for r89c_name, r89c_bw in (('host DRAM over PCIe 5 x4', 4*50e9), ('local NVMe x4', 4*6e9), ('remote store, 100 Gb/s NIC', 12.5e9),
                           ('remote store, 25 Gb/s NIC', 3.1e9)):
    r89c_load = 10_000*R89C_MKV/r89c_bw
    r89c_recompute = 10_000/R89C_PREFILL_RATE
    print(f"  {r89c_name:28s} load 10k-token prefix {1e3*r89c_load:7.1f} ms vs recompute {1e3*r89c_recompute:6.0f} ms")
```

### Calculate what a shared prefix saves

100 active requests begin with the same 1,024 tokens. Each has 256 further prompt tokens of its own and has written 128 tokens. The cache needs 128 KiB per token.

Without sharing we store $100\cdot(1{,}024+256+128)=140{,}800$ tokens. With sharing we store the beginning once and 384 tokens for each request: $1{,}024+100\cdot384=39{,}424$. In memory this is 17,600 MiB against 4,928 MiB. We save 72 percent.

This does not make the writing faster by itself. In each step every request must still *read* the shared part, because attention needs it. We save memory and prefill. More requests then fit into the batch, and this raises the throughput. The [vLLM documentation](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) describes the implementation.

```python
requests, shared, private = 100, 1024, 256 + 128
kib_per_token = 128
independent_mib = requests * (shared + private) * kib_per_token // 1024
shared_mib = (shared + requests * private) * kib_per_token // 1024
assert (independent_mib, shared_mib) == (17600, 4928)
```

The example assumes that the lengths are multiples of the block size. In a real count, add half-empty blocks and blocks that are kept for later.

## Scheduling, admission, preemption, and fairness

After every step the scheduler makes three decisions. Which running requests continue? Which waiting requests may start? And which piece of which prompt is read in this step?

**Admission** means that a request may start. It should start only if there will be enough memory until its end. But the length of its answer is unknown. If the memory runs out, the scheduler must stop a running request. This is called **preemption**. Its cache is either copied to the memory of the host or thrown away and computed again later.

**Priorities.** Chat comes before batch jobs. Batch jobs fill the free places and are the first to be stopped. A trap is the **priority inversion**: a long batch request holds the memory that an urgent request needs. Then the batch request must be stopped, or priority exists only on paper.

**Short jobs first** lowers the average waiting time. Take jobs of 10 and 1 minutes that arrive together. In the order long, short they finish after 10 and 11 minutes, on average 10.5. In the order short, long they finish after 1 and 11, on average 6. We do not know the output length, but we can estimate it from the kind of request or with a small model. Long jobs could wait for ever, so their priority must grow with their waiting time.

**Limits.** Every line needs a maximum length, also the ones before the accelerator. If the line is full, the platform answers at once with “try again later”. This is better than accepting a request and letting it miss its deadline, because then the work is done and nobody uses it.

## Reserving KV memory: overcommitment, overflow and preemption

Each running request needs one more cache entry in every step. How much memory should we keep free for this growth? There are three policies. We can reserve the maximal output length for each request. Then the memory never overflows. We can reserve a typical length. Or we can reserve nothing and act when the memory is full.

### Why the maximum is wasteful

Let each output have at most $M=2{,}048$ tokens, the mean $\mu=600$ and the standard deviation $\sigma=500$. For $B=100$ requests the first policy reserves $100\cdot2{,}048=204{,}800$ tokens. The expected need is only $100\cdot600=60{,}000$. Some answers are longer, but others are shorter, and this evens out.

How much reserve is needed for bad luck? The lengths are independent, so their variances add. The sum has variance $B\sigma^2$ and standard deviation $\sqrt B\thinspace\sigma=10\cdot500=5{,}000$. By the central limit theorem (Chapter 3) the sum is approximately normal. With probability 99.9 percent it stays below the mean plus $z=3.09$ standard deviations:

```math
B\mu+z\sqrt B\thinspace\sigma=60{,}000+3.09\cdot5{,}000=75{,}450.
```

This is 37 percent of the worst case. Per request the need is $\mu+z\sigma/\sqrt B$. The second part shrinks as the group grows. This effect, called **statistical multiplexing**, is also the reason why an insurance company needs less reserve per customer than a single person. It depends on the limit $M$. Without it, one endless answer could be larger than all the others together.

### Why reserving nothing can fail

Suppose that the scheduler admits requests until the memory is completely full. In the next step every request needs one more entry, and there is none. So one request is stopped and its cache is deleted. Now there is free memory, and the scheduler admits a new request. In the next step the memory is full again. The machine is busy with reading the same prompts again and again. This is called **thrashing**.

The cure is a **watermark**: stop admitting when, for example, 90 percent of the memory is in use. The remaining 10 percent are a common reserve for the growth of all.

### Copy or compute again?

A stopped request has $\ell$ cached tokens. Copying them out and back takes $2\ell m_{\text{KV}}/R$ seconds, where $R$ is the rate of the connection to the host. Computing them again takes $2P\ell/F$. The factor 2 on the left stands for two directions. So copying is faster if

```math
R>\frac{F\thinspace m_{\text{KV}}}{P}.
```

For our model this is 6.3 GB per second, and four PCIe links give about 200. So copying would be about thirty times faster. Nevertheless vLLM computes again by default. Its documentation says that this has less overhead in the current architecture. Copying also needs host memory and makes the bookkeeping harder. The better question is why requests are stopped at all. If it happens often, lower the number of parallel requests or add memory.

### The three policies in a simulation

One replica with 250,000 cache tokens gets 10 requests per second, which is a little too much:

| Policy | Output tokens/s | Preemptions per 1,000 requests | Share of prefill spent on repeating |
|---|---|---|---|
| Reserve the maximum | 3,710 | 0 | 0 |
| Reserve 600 tokens | 5,162 | 0 | 0 |
| Reserve nothing | 4,264 | 526 | 33 percent |
| Reserve nothing, 10 percent watermark | 5,316 | 0 | 0 |

Reserving the maximum gives away 30 percent of the throughput. Reserving nothing wastes a third of the prefill. At 8 requests per second the three other policies keep up, with a 99th percentile of the waiting time of 0.3 to 0.6 s. The first does not: 402 requests are still waiting at the end, and the 99th percentile is 54 s. The numbers belong to these lengths. The order of the policies is typical.

```python
import numpy as np

# Lab 89.A: KV reservation policies, overcommitment and preemption on one replica.
r89a_rng = np.random.default_rng(8901)
R89A_K = 250_000                 # KV capacity in tokens (worked design: about 100 GB at 393 KB/token)
R89A_MAX_OUT = 2048              # enforced maximum output length
R89A_T_WEIGHTS = 0.015           # s per decode step to stream the weights
R89A_T_KV = 393e3/13.4e12        # s per cached token read per step
R89A_T_PREFILL = 1/8000          # s per prompt token (compute-bound prefill)

def r89a_lengths(n, rng):
    p = np.minimum(np.round(rng.lognormal(np.log(300), 0.8, n)), 8000).astype(int)
    o = np.minimum(np.round(rng.lognormal(np.log(400), 1.0, n)), R89A_MAX_OUT).astype(int)
    return p, np.maximum(o, 1)

# Statistical multiplexing: pooled reservation for B sequences versus B worst cases.
r89a_draw = r89a_lengths(400_000, r89a_rng)[1]
r89a_mu, r89a_sd = r89a_draw.mean(), r89a_draw.std()
for r89a_B in (10, 60, 200):
    r89a_sums = r89a_rng.choice(r89a_draw, size=(20_000, r89a_B)).sum(axis=1)
    r89a_gauss = r89a_B*r89a_mu + 3.09*np.sqrt(r89a_B)*r89a_sd
    print(f"B={r89a_B:3d}: worst case {r89a_B*R89A_MAX_OUT:7d}, pooled 0.999 quantile {np.quantile(r89a_sums, .999):8.0f}, "
          f"normal approximation {r89a_gauss:8.0f} output tokens")

def r89a_run(reserve, horizon=300.0, lam=10.0, seed=8902, watermark=0.0):
    rng = np.random.default_rng(seed)
    n = int(lam*horizon*1.3)
    P, O = r89a_lengths(n, rng)
    arrivals = np.cumsum(rng.exponential(1/lam, n))
    queue, run = [], []          # run entries: [id, cached tokens, generated, target, reservation]
    nxt, clock, out_tokens, prefill_tokens, recompute_tokens = 0, 0.0, 0, 0, 0
    preempt, done, first = 0, 0, {}
    while clock < horizon:
        while nxt < n and arrivals[nxt] <= clock:
            queue.append([nxt, P[nxt], 0]); nxt += 1        # [id, tokens to prefill, generated so far]
        held = sum(max(r[1], r[4]) for r in run)
        step_prefill = 0
        while queue:
            rid, pre, gen = queue[0]
            res = max(P[rid] + reserve, pre)
            if held + res + len(run) + 1 > (1 - watermark)*R89A_K:
                break
            queue.pop(0); held += res
            run.append([rid, pre, gen, O[rid], res])
            step_prefill += pre
            if gen > 0: recompute_tokens += pre
            if rid not in first: first[rid] = clock
        # Growth by one token each; preempt the most recently admitted while memory overflows.
        while run and sum(r[1] for r in run) + len(run) > R89A_K:
            v = run.pop(); preempt += 1
            queue.insert(0, [v[0], v[1], v[2]])
        ctx = sum(r[1] for r in run)
        clock += R89A_T_WEIGHTS + ctx*R89A_T_KV + step_prefill*R89A_T_PREFILL
        prefill_tokens += step_prefill
        still = []
        for r in run:
            r[1] += 1; r[2] += 1; out_tokens += 1
            if r[2] >= r[3]: done += 1
            else: still.append(r)
        run = still
    lat = np.array([first[i] - arrivals[i] for i in first])
    return dict(tok_s=out_tokens/clock, done=done, preempt_per_k=1000*preempt/max(done, 1),
                recompute=recompute_tokens/max(prefill_tokens, 1), wait_p99=np.quantile(lat, .99), backlog=len(queue))

for r89a_lam in (10.0, 8.0):
    print(f"arrival rate {r89a_lam} requests/s")
    for r89a_name, r89a_res, r89a_wm in (('reserve maximum (2,048)', R89A_MAX_OUT, 0.0), ('reserve 600 tokens', 600, 0.0),
                                         ('reserve 0, no watermark', 0, 0.0), ('reserve 0, 10% watermark', 0, 0.1)):
        r89a_m = r89a_run(r89a_res, lam=r89a_lam, watermark=r89a_wm)
        print(f"  {r89a_name:26s} {r89a_m['tok_s']:6.0f} output tok/s, {r89a_m['done']:5d} done, "
              f"{r89a_m['preempt_per_k']:6.1f} preemptions/1000, recompute share {r89a_m['recompute']:.3f}, "
              f"p99 wait {r89a_m['wait_p99']:5.2f} s, backlog {r89a_m['backlog']}")
```

## Fair sharing measured in tokens

Customer A sends requests with answers of 400 tokens, and customer B with 40. Both send more than the machine can serve. A third customer, C, sends only a few. What is a fair rule?

**First come, first served** helps the one who sends most. C must wait behind all the others. **One request from each in turn** looks fair, but A's requests are ten times longer. So A gets about ten times as much of the machine.

The remedy is to count tokens. The **virtual token counter** (Sheng et al., 2024) keeps one counter per customer. It rises by $w_{\text{in}}$ for each prompt token and by $w_{\text{out}}$ for each written token. When a place becomes free, the customer with the smallest counter is next.

*A small example.* All weights are 1 and there are no prompts. Both counters begin at 0. A gets a place and writes 400 tokens: counter 400. Now B is always next, until its counter also reaches 400, which takes ten requests. Then A has its turn again. Both have received 400 tokens.

One detail is important. Suppose that B sleeps for a week, and A's counter reaches ten million. When B returns with counter 0, it would block A for days. So a customer who returns gets the smallest counter among the active ones. Unused time is not saved up.

**Why the difference stays small.** Look at a machine with one place, and let both customers always have work. Let $U$ be the largest amount by which one request can raise a counter. We claim that the two counters never differ by more than $U$. At the beginning both are 0. Suppose that it is true before the next request, and that A has the smaller counter: $c_A\le c_B\le c_A+U$. The rule serves A, and its counter rises by at most $U$. Then $c_A$ is at most $c_B+U$, and it is still at least $c_B-U$. So the difference is again at most $U$. By repeating this, it holds for ever. After an hour or after a year, both have received the same up to one large request. With many places the argument is similar, and the constant also contains the size of the batch. If one customer has paid for twice as much, their counter runs at half speed.

In the laboratory C waits 14,357 steps on average under “first come, first served”, 8.5 steps with taking turns, and 1.4 steps with counters. A and B get 83 and 13 percent of the machine with taking turns, and 49 percent each with counters.

A fair share is no promise about time. C can still wait if the machine is full of long requests. So we also need priorities, and enough machines.

```python
# Lab 89.B: sharing a batched server among tenants: FCFS, request round robin and a virtual token counter.
R89B_SLOTS = 64                   # concurrent sequences per replica
R89B_TENANTS = {                  # name: (requests per step, prompt tokens, output tokens)
    'A': (0.60, 200, 400),        # backlogged, long outputs
    'B': (0.60, 200, 40),         # backlogged, short outputs
    'C': (0.02, 200, 40),         # light tenant, well under any fair share
}
R89B_W_IN, R89B_W_OUT = 0.5, 1.0  # counter charge per input and output token

def r89b_run(policy, steps=40_000, seed=8911):
    rng = np.random.default_rng(seed)
    names = list(R89B_TENANTS)
    queues = {u: [] for u in names}
    counter = {u: 0.0 for u in names}
    served = {u: 0.0 for u in names}
    waits = {u: [] for u in names}
    running, rr, fifo = [], 0, []
    gap = []
    for step in range(steps):
        for u in names:
            for _ in range(rng.poisson(R89B_TENANTS[u][0])):
                if policy == 'vtc' and not queues[u] and not any(r[0] == u for r in running):
                    active = [counter[v] for v in names if queues[v] or any(r[0] == v for r in running)]
                    if active:
                        counter[u] = max(counter[u], min(active))   # counter lift: no credit for idleness
                queues[u].append(step); fifo.append((step, u))
        while len(running) < R89B_SLOTS and any(queues.values()):
            if policy == 'fcfs':
                t, u = fifo.pop(0); queues[u].remove(t)
            else:
                if policy == 'rr':
                    order = names[rr:] + names[:rr]; rr = (rr + 1) % len(names)
                    u = next(v for v in order if queues[v])
                else:
                    u = min((v for v in names if queues[v]), key=lambda v: counter[v])
                t = queues[u].pop(0)
                fifo.remove((t, u))
            waits[u].append(step - t)
            running.append([u, R89B_TENANTS[u][2]])
            counter[u] += R89B_W_IN*R89B_TENANTS[u][1]; served[u] += R89B_W_IN*R89B_TENANTS[u][1]
        still = []
        for r in running:
            counter[r[0]] += R89B_W_OUT; served[r[0]] += R89B_W_OUT
            r[1] -= 1
            if r[1] > 0: still.append(r)
        running = still
        if step > steps//4:
            gap.append(served['A'] - served['B'])
    return served, waits, np.array(gap)

for r89b_pol in ('fcfs', 'rr', 'vtc'):
    r89b_s, r89b_w, r89b_gap = r89b_run(r89b_pol)
    r89b_tot = sum(r89b_s.values())
    print(f"{r89b_pol:4s}: service share A {r89b_s['A']/r89b_tot:.3f}, B {r89b_s['B']/r89b_tot:.3f}, C {r89b_s['C']/40_000:.2f} units/step; "
          f"C mean wait {np.mean(r89b_w['C']):7.1f} steps, p99 {np.quantile(r89b_w['C'], .99):7.0f}; "
          f"A-B service gap range over time {r89b_gap.min():9.0f} .. {r89b_gap.max():9.0f}")
```

## Routing

Several levels decide where a request goes. First a region is chosen, by distance, health, free capacity and the rules for the customer's data. Then a replica is chosen.

For the replica there are two wishes that pull against each other. One is **balance**: send the request where the least work is waiting. Count the waiting *tokens* and not the requests. The other is **affinity**: send it to the replica that has its beginning in the cache.

A small calculation shows how to combine them. Replica 1 holds 8,000 of the 10,000 prompt tokens, but 12,000 tokens are waiting there. Replica 2 holds nothing, and 1,000 tokens are waiting. Both read 8,000 per second. At replica 1 the request must wait for $12{,}000+2{,}000=14{,}000$ tokens, 1.75 s. At replica 2 it is $1{,}000+10{,}000=11{,}000$ tokens, 1.38 s. So replica 2 is better, although the cache is lost. With 5,000 waiting tokens replica 1 would win. A router that computes such an estimate for each replica avoids both extremes. NVIDIA's Dynamo, for example, combines the overlap with the cache and the load of the workers.

A simpler method sends each conversation by its identifier always to the same replica, unless the load there is above a limit. Then the next one takes over. Very different classes, such as prompts with more than 100,000 tokens, get their own replicas.

## Serving many models and adapters on one fleet

A company has 500 customers, each with its own fine-tuned variant. 500 replicas would mostly sleep. If the variants are LoRA adapters (Chapters 58 and 88), they share the base model. For each request the engine computes the shared part $xW$ and adds the small part $xA_iB_i$ of its customer. In one batch, each row can use another adapter (S-LoRA, Punica). For a matrix with $d=8{,}192$ and rank $r=16$ the additional work is $2r/d=0.4$ percent. The adapters lie in the host memory, and the ones in use are copied to the accelerator. The adapter belongs into the key of the prefix cache.

If the variants are complete models, they must be loaded and unloaded. This takes from seconds to minutes. It is acceptable for models that are rarely used and whose users can wait. Keep their weights on local disks, and tell the customers about the first slow answer.

## Agents and reasoning models as customers

Two newer kinds of request have changed the platforms. A **reasoning model** writes long hidden thoughts before it answers. The output of one request can be 200 tokens or 20,000. This moves work from prefill to decode and makes the memory hard to plan. Users wait for the end of the thoughts, so the time to the first *visible* token counts. A budget for thoughts per request is therefore a tool for capacity too.

An **agent** sends one conversation many times. It writes a tool call, waits for the tool, and continues with the result. In step 20 the prompt may have 50,000 tokens, and all but the last few hundred are old. Without a prefix cache, the work grows with the square of the number of steps (Chapter 88).

Now a question appears that chats did not have. The agent waits for a tool. Should its cache stay in memory? If we keep it, it blocks room for others. If we delete it, we must read everything again.

Let us compare. A replica has room for $K$ cache tokens and reads $r_p$ tokens per second. Holding $\ell$ tokens for $D$ seconds blocks the share $\ell/K$ of the memory. If memory is the limit, this costs the share $\ell/K$ of the replica's work, which is $D\thinspace\ell/K$ seconds. Reading them again costs $\ell/r_p$ seconds. The two are equal for

```math
D_0=\frac{K}{r_p}=\frac{250{,}000}{8{,}000}\approx31\ \text{s}.
```

The length $\ell$ cancels again. So hold the cache for short tools, such as a file search, and delete it for long ones, such as a test run of ten minutes.

But we do not know how long the tool will take. A simple rule is: hold for $D_0$ seconds, then delete. **This rule never costs more than twice the best possible.** If the tool returns before $D_0$, holding was right, and we paid only for holding, like a planner who knows the future. If it takes longer, we paid for holding until $D_0$ and for one reading. Both cost the same, so we paid two readings. The planner would have deleted at once and paid one. This argument is known as the ski rental problem: rent skis until the rent has reached the price, and then buy.

In the laboratory 80 percent of the tools take 5 s on average and the others 120 s. Compared with the planner, deleting at once costs 3.29 times as much, holding always 2.94, the rule 1.51, and holding for only 15 s 1.41. So knowledge about the durations can improve on the rule. Continuum (2025) uses predicted durations of the tools in this way. A third option is to copy the cache to the host, where memory is cheaper.

## Capacity planning and autoscaling

Plan in tokens and not in requests. For each class, estimate the input and output tokens per second at the peak. Measure on one replica how many tokens it delivers *while keeping the objectives* and with the real mix of lengths. Divide, and add reserve.

**A complete example.** A model with 70 billion weights in 8 bits needs 70 GB. We use two devices with 80 GB each. Of the 160 GB, 70 are weights and 20 are reserve, so 70 remain for the cache. With 0.3 MB per token this is room for 233,000 tokens. With 6,000 tokens per request, 38 requests fit. But the measurement shows that the TPOT limit holds only up to 24. So we plan with 24, and with them the replica writes 900 tokens per second. The traffic needs 7,000 tokens per second. This gives $7{,}000/900=7.8$ replicas. We do not want to run at the limit, so we plan for 60 percent load: $7.8/0.6=13$ replicas, or 26 devices. Then we ask what happens if a whole server or a zone fails.

**Load tests.** Use recorded lengths and arrival times, because averages hide the hard cases. Change one thing at a time: prompt lengths of 512, 4,000, 32,000 and 128,000 tokens, output lengths of 64, 512 and 2,000, and several loads. Record both times, the memory, and stopped requests. Keep the load *open*: requests arrive at their planned times, even if the server is slow. If a test program sends the next request only after the last answer, a slow server gets less load, and the test looks better than reality.

**Autoscaling** adds and removes replicas. What should trigger it? Not the load of the accelerator, which is always high with batching. Good signals are the waiting tokens divided by the reading speed, which is the expected delay, and the share of the cache memory in use. A new replica needs minutes until its weights are loaded, so scaling must look ahead.

*What goes wrong without this.* Ten replicas can serve 100 requests per second. At 9:00 the load jumps from 90 to 130. The scaler sees a line and orders 3 replicas, which will be ready at 9:10. At 9:01 the line is longer, and it orders 3 more. It does so every minute. At 9:10 it has ordered 30, although 3 were needed for the load. From 9:10 on far too many are running, the scaler removes them, and the game begins again. The remedy: count the replicas that are already starting, and compute the target from the load and not from the last target. The line that has grown in the meantime needs a little extra. In 10 minutes $30\cdot600=18{,}000$ requests have piled up. With 13 replicas nothing is left to work them off. With 16 there are 30 spare requests per second, and the line is gone after another 10 minutes. So the target must contain the load *and* the line. When a replica is removed, it first gets no new requests, and then finishes the running ones.

**Faster starts.** A replica of our model must load 200 GB. From a remote store with 2 GB per second this takes 100 s for one replica. If 50 replicas start together and share this store, each waits much longer. So keep the weights on local disks, and let new replicas copy from neighbours that already have them. After loading, the engine prepares its kernels and runs some test requests. Only then may the router send real ones.

**Different machines.** A fleet often contains several generations of accelerators. An older one with much memory and little arithmetic can still be good for decode or for small models, and it is fine for batch jobs. Measure each kind separately, and give the router the true speed. If all get the same share, the slowest kind determines the 99th percentile.

**The empty night.** Traffic often varies tenfold. Batch jobs fill the free hours: jobs with a deadline of 24 hours at a lower price, evaluations and the creation of training data. They must be able to stop at any time.

## Headroom for a fleet that starts slowly

A replica needs $\tau=10$ minutes from the decision until it can work. So the capacity at 10:00 was decided at 9:50. How much must we keep in reserve?

**The normal rise.** Suppose that the load follows a daily curve between 30,000 and 300,000 output tokens per second. We write it as $\lambda(t)=165{,}000+135{,}000\sin(2\pi t/T)$ with $T=1{,}440$ minutes. Its slope is the derivative, $135{,}000\cdot\frac{2\pi}{T}\cos(2\pi t/T)$. The cosine is at most 1, so the steepest rise is $135{,}000\cdot2\pi/1{,}440=589$ tokens per second in each minute. In 10 minutes this is 5,890, about 2 percent of the peak.

A **reactive** scaler looks at the load now and is therefore always 10 minutes late. A **predictive** one uses the forecast for the time when the new replica will be ready. It must plan for the *larger* of the load now and the load then. Otherwise it removes machines in the evening before the load has gone.

**Errors of the forecast.** The real load is the forecast times a random factor. Suppose that its logarithm is normal with standard deviation $s=0.05$. With a reserve of $h=10$ percent we are short if the factor is above 1.1. The probability is

```math
1-\Phi\Big(\frac{\ln(1+h)}{s}\Big)=1-\Phi\Big(\frac{0.0953}{0.05}\Big)=1-\Phi(1.91)=0.028,
```

where $\Phi$ is the distribution function of the normal distribution. So in about 3 of 100 minutes the load is too high. With 30 percent reserve this practically never happens. But a sudden event, such as a product launch, is in no forecast. For this we keep some replicas warm, and a plan for what to switch off.

**The loss of a region.** $R$ regions share the peak load $\Lambda$. If one fails, the others must take over, each $\Lambda/(R-1)$. If we give up a share $d$ of the load, for example batch jobs and free users, each needs only $\Lambda(1-d)/(R-1)$. In normal operation it needs $\Lambda/R$. The larger value counts, for each of the $R$ regions:

```math
\text{fleet}=\Lambda\max\Big(1,\ \frac{R(1-d)}{R-1}\Big).
```

With three regions and $d=0$ this is 1.5 times the peak. With $d=0.25$ it is 1.125 times. With $d=1/3$ no additional reserve is needed. So the decision what to switch off is worth as much as many machines.

**Simulation of three days**, with random noise and one unexpected burst of 25 percent:

| Policy | Replica-hours | Minutes with too little | Tokens above capacity |
|---|---|---|---|
| Always enough for the peak | 9,504 | none | none |
| Reactive, 10 percent reserve | 3,943 | 32.5 percent | 1.56 percent |
| Predictive, no reserve | 3,866 | 40.2 percent | 2.16 percent |
| Predictive, 10 percent reserve | 4,249 | 3.0 percent | 0.33 percent |
| Predictive, 30 percent reserve | 5,014 | 0.4 percent | 0.05 percent |

The predictive scaler with 10 percent reserve needs less than half of the fixed fleet. The remaining shortage comes mostly from the burst. For it, we must decide which requests have to wait.

```python
# Lab 89.D: replicas for a diurnal load when a new replica takes tau minutes to become ready.
r89d_rng = np.random.default_rng(8931)
R89D_MU = 3100.0                       # output tokens/s per replica at the latency objective
R89D_TAU = 10                          # minutes from the scale-up decision to a serving replica
r89d_t = np.arange(3*1440)             # three days, one-minute resolution
r89d_mean = 300_000*(0.55 + 0.45*np.sin(2*np.pi*(r89d_t - 360)/1440))     # peak 300k tok/s, trough 30k
r89d_noise = np.exp(r89d_rng.normal(0, 0.05, r89d_t.size))
r89d_burst = np.ones(r89d_t.size); r89d_burst[2*1440+600:2*1440+640] = 1.25   # one 40-minute 25% burst
r89d_load = r89d_mean*r89d_noise*r89d_burst

def r89d_policy(kind, headroom):
    target = np.empty_like(r89d_load)
    for i in range(r89d_t.size):
        if kind == 'reactive':                 # last observed minute
            base = r89d_load[max(i - 1, 0)]
        else:                                  # forecast mean now and tau minutes ahead (covers both)
            base = max(r89d_mean[i], r89d_mean[min(i + R89D_TAU, r89d_t.size - 1)])
        target[i] = np.ceil(base*(1 + headroom)/R89D_MU)
    ready, pending, n = np.empty_like(target), [], 0      # pending: minutes at which launched replicas become ready
    for i in range(r89d_t.size):
        n += sum(1 for p in pending if p == i); pending = [p for p in pending if p > i]
        if target[i] > n + len(pending):
            pending += [i + R89D_TAU]*int(target[i] - n - len(pending))
        elif target[i] < n + len(pending):
            excess = int(n + len(pending) - target[i])
            cancel = min(excess, len(pending)); pending = pending[:len(pending) - cancel]
            n -= excess - cancel                          # scale-down is immediate
        ready[i] = n
    short = np.maximum(r89d_load - ready*R89D_MU, 0)
    return ready.sum()/60, (short > 0).mean()*100, short.sum()/r89d_load.sum()*100

# The ramp in one lead time and the noise give the headroom a predictive policy needs.
r89d_slope = 300_000*0.45*2*np.pi/1440
print(f"max ramp {r89d_slope:.0f} tok/s per minute: {100*r89d_slope*R89D_TAU/300_000:.1f}% of peak in {R89D_TAU} min")
print(f"static peak fleet: {np.ceil(r89d_load.max()/R89D_MU):.0f} replicas, {np.ceil(r89d_load.max()/R89D_MU)*r89d_t.size/60:.0f} replica-hours")
for r89d_kind, r89d_h in (('reactive', 0.0), ('reactive', 0.10), ('predictive', 0.0), ('predictive', 0.10), ('predictive', 0.30)):
    r89d_hours, r89d_min, r89d_lost = r89d_policy(r89d_kind, r89d_h)
    print(f"{r89d_kind:10s} headroom {r89d_h:.2f}: {r89d_hours:6.0f} replica-hours, short in {r89d_min:5.2f}% of minutes, "
          f"{r89d_lost:.3f}% of tokens over capacity")
from math import erf, log, sqrt
for r89d_h in (0.10, 0.30):
    print(f"P(noise exceeds headroom {r89d_h:.2f}) = {0.5*(1 - erf(log(1 + r89d_h)/0.05/sqrt(2))):.4f}")
for r89d_d in (0.0, 0.25, 1/3):
    print(f"three regions, shed {r89d_d:.2f} of load in failover: fleet = {max(1, 3*(1 - r89d_d)/2):.3f} x peak")
```

## The way of a request through the platform

It helps to have the complete path in mind.

The request arrives at an **entrance** close to the user. It checks the key, the size and the limits of the customer. The limit counts tokens per minute. The output is unknown, so the entrance first takes the maximal output from the customer's budget and gives back the rest at the end. The request gets an identifier.

Then the text is cut into tokens. Now the length is known, and the **router** can compare the replicas. It sends the request to one of them and remembers which one. The **scheduler** there puts it into the line of its class. When it is admitted, the engine looks for the beginning in its cache, reserves blocks, and reads the rest in pieces.

From the first token on, the text flows back in small packets. The front server adds a running number to each packet. If the connection of the user breaks for two seconds, the program can say “continue after packet 57” and misses nothing. When the answer ends or the user cancels, the blocks are given back, the shared ones stay for a while, and the exact number of tokens is recorded for the bill.

Each step has its own failure. If the entrance is overloaded, it refuses early and cheaply. If the router's information is two seconds old, it may send ten requests to the same “free” replica, so it adds its own recent decisions to the reported load. If the replica dies, the front server still has the prompt and all packets sent so far, and it starts the request again elsewhere from this point.

## Reliability and multi-region operation

**What fails.** Devices have memory errors, links break, programs hang. If one device of a replica fails, the whole replica stops. Sometimes a device does not fail but becomes slow. Then all others wait for it in every step. So watch the time of each device, and not only whether it is alive.

**What must survive.** The text of the conversation is precious. The cache is not, because it can be computed again. The service in front of the replicas keeps the prompt and all tokens written so far. If a replica dies in the middle of an answer, another one reads the prompt and the written part and continues. The user sees a pause. With a random choice of tokens the rest will differ from what the first replica would have written, but it fits the beginning.

**Repeating safely.** The connection breaks, and the program of the customer sends the request again. Without protection the answer is computed and paid twice. A tool might even act twice. So each request has an identifier, and the server recognizes a repetition.

**A request that kills.** A certain input makes the engine crash. The request is repeated on the next replica, which crashes too. After a few repetitions the fleet is down. So count the attempts of each request, stop after two or three, and keep the input for an investigation. If a batch fails, try its requests separately to find the guilty one.

**When a region fails**, the others are not empty. The platform switches off batch jobs and free use first, then limits the length of answers, and then uses a smaller model. Customers whose data must stay in one country cannot simply be moved. The caches in the new region are empty, so for some minutes the prefill needs much more work than usual. Let the traffic return step by step.

**New versions.** A new model or engine first gets a copy of real requests, whose answers are thrown away. Then it gets one percent of the real traffic. Compare the times, the *length* of the answers and the quality. A model that writes 30 percent more needs about 30 percent more decode capacity, although every single step is as fast as before. Old cache entries must not be used with the new version.

## Observability and debugging

For each request record the waiting time, the prefill, the first token, the gaps between tokens, the numbers of tokens, the hits in the cache, preemptions, and which replica and version answered. For each replica record the batch size, the memory in use, the tokens per second and the step time of each device.

Then a fault can be found by its pattern:

| What you see | Likely causes | First checks and remedies |
|---|---|---|
| First token slow, later tokens normal | Waiting line, long prompts, lost cache hits | Waiting time against prefill time; more prefill capacity, better routing |
| First token normal, later tokens slow | Batch too large, full memory, slow device | Batch, preemptions, step time per device; lower the batch, more decode replicas |
| Slow only for long texts | Reading of large caches, chunks too large | Time per token against length; own replicas for long texts |
| Only the 99th percentile is worse | Preemption, bursts, one bad device | Compare slow requests with normal ones by replica and length |
| Larger batch, no more throughput | Arithmetic limit, communication, memory full | Step time against batch size |
| Smaller weights, no more speed | Prefill was the limit, slow conversion | Which phase dominates? Are there fast kernels? |
| Many cache hits, first token still slow | Prefix short, waiting dominates, cache on a slow store | Saved prefill against the whole time |
| Speculation makes it slower | Few accepted tokens, expensive draft, large batch | Accepted tokens per step, time of the draft |

A small set of prompts with known answers runs all the time on every replica. It finds numerical errors, for example after a change of kernels, that no time measurement shows.

## Cost

A replica costs 12 dollars per hour and writes 3,000 tokens per second. In one hour these are $3{,}000\cdot3{,}600=10.8$ million tokens. So a million tokens costs $12/10.8=1.11$ dollars. If the replica is busy only half of the time, it costs twice as much. So the cost depends on the batch and the load as much as on the hardware.

Published numbers allow a check with a real system. DeepSeek reported in 2025 that a node with eight H800 accelerators delivers on average 73,700 input tokens per second, including cache hits, or 14,800 output tokens per second. They calculated 2 dollars per accelerator and hour, so 16 dollars per node. This gives $16/(14{,}800\cdot3{,}600)$ dollars per output token, or 0.30 dollars per million, and 0.06 dollars per million input tokens. Output is about five times as expensive as input here. They also published a theoretical profit margin of 545 percent. It assumes that every token is paid at the full price, which was not the case.

Cost per token is still not the goal. A model that needs two attempts costs twice. Compare the cost per *solved* task.

## Safety checks in the serving path

Some requests must be refused, and some answers must be stopped (Chapter 97). The checks are models themselves and need time. A check of the input can run at the same time as the prefill. If it says no, the request is cancelled before the first token is shown. The output is checked in pieces, for example sentence by sentence. The last piece is held back until it has been checked. This adds a small delay. A check that runs only at the end comes too late, because the user has already read the text. If the check itself fails, a rule must say whether the answer is stopped or passed.

## Execute a scheduling trade-off on an arrival trace

We follow three requests by hand. Request L of customer A arrives at 0 ms, has a long prompt with 200 ms of prefill, and writes 5 tokens. Request S1 of customer B arrives at 1 ms and S2 at 2 ms. Each has 1 ms of prefill and writes 2 tokens. Each token after the first takes 1 ms. The machine does one thing at a time.

**First come, first served.** L is read until 200 and has its first token there. It writes four more tokens until 204. S1 is read until 205 and finishes at 206. S2 has its first token at 207 and finishes at 208. The times to the first token are 200 ms for L, $205-1=204$ for S1, and $207-2=205$ for S2.

**Pieces and turns.** Now a turn has at most 10 ms of prefill or one token, and the customers take turns. L gets the first turn until 10. B is next: S1 is read until 11 and has its first token, 10 ms after its arrival. L continues until 21. S1 writes its second token until 22. L continues until 32. S2 is read until 33, 31 ms after its arrival. L ends its prefill at 204 and has everything at 208.

Both plans finish at 208 ms and do the same work. But S1 now waits 10 instead of 204 ms, S2 31 instead of 205, and L only 4 ms more. A number such as “work per second” does not see any difference. With limits of 40 ms for short and 220 ms for long requests, the first plan breaks two promises and the second none.

The example is not a proof. Three requests say nothing about a 99th percentile. On a real machine a step contains many requests, and its time depends on them. But the mechanism is real: a long piece of work that cannot be interrupted blocks everybody.

```python
from copy import deepcopy

p89_trace = [dict(name='A-long', tenant='A', arrival=0., prefill=200., tokens=5, deadline=220.),
             dict(name='B-short', tenant='B', arrival=1., prefill=1., tokens=2, deadline=40.),
             dict(name='B-next', tenant='B', arrival=2., prefill=1., tokens=2, deadline=40.)]

def p89_schedule_trace(tenant_round_robin):
    requests = deepcopy(p89_trace)
    for request in requests:
        request.update(remaining=request['tokens'], first=None, done=None)
    queues = {'A': [], 'B': []}
    tenants = list(queues)
    now, pending, cursor = 0., 0, 0
    events = []
    while pending < len(requests) or any(queues.values()):
        while pending < len(requests) and requests[pending]['arrival'] <= now:
            request = requests[pending]
            queues[request['tenant']].append(request)
            pending += 1
        if not any(queues.values()):
            now = requests[pending]['arrival']
            continue
        if tenant_round_robin:
            for offset in range(len(tenants)):
                selected = (cursor+offset) % len(tenants)
                if queues[tenants[selected]]:
                    tenant = tenants[selected]
                    cursor = (selected+1) % len(tenants)
                    break
        else:
            tenant = min((q[0] for q in queues.values() if q),
                         key=lambda request: request['arrival'])['tenant']
        request = queues[tenant][0]
        start = now
        if request['prefill'] > 0:
            service = min(10., request['prefill']) if tenant_round_robin else request['prefill']
            request['prefill'] -= service
            now += service
            phase = 'prefill'
            if request['prefill'] == 0:
                request['first'] = now
                request['remaining'] -= 1
        else:
            now += 1.
            request['remaining'] -= 1
            phase = 'decode'
        events.append((start, now, request['name'], phase))
        if request['remaining'] == 0:
            request['done'] = now
            queues[tenant].pop(0)
    metrics = {r['name']:dict(ttft=r['first']-r['arrival'],
                             completion=r['done']-r['arrival'],
                             deadline_missed=r['first']-r['arrival'] > r['deadline'])
               for r in requests}
    return metrics, events, now

p89_fifo, p89_fifo_events, p89_fifo_end = p89_schedule_trace(False)
p89_fair, p89_fair_events, p89_fair_end = p89_schedule_trace(True)
assert p89_fifo_end == p89_fair_end == 208.
assert [p89_fifo[name]['ttft'] for name in ['A-long', 'B-short', 'B-next']] == [200., 204., 205.]
assert [p89_fair[name]['ttft'] for name in ['A-long', 'B-short', 'B-next']] == [204., 10., 31.]
assert sum(m['deadline_missed'] for m in p89_fifo.values()) == 2
assert not any(m['deadline_missed'] for m in p89_fair.values())
print('FIFO', p89_fifo)
print('Chunked tenant round-robin', p89_fair)
print('First chunked service events', p89_fair_events[:8])
```

Taking turns is only fair because the pieces have similar sizes. And no order helps if more work arrives than the machine can do. Then the admission must refuse.

## Worked incident: twice as many replicas, almost no throughput gain

A team doubles its replicas from 4 to 8. The throughput rises by only 5 percent. Why?

128 requests are active, and there are not more. With 4 replicas each has a batch of 32. Let a step take $15+0.05B$ ms: 15 ms for the weights and a little for each request. With $B=32$ this is 16.6 ms. All together write $128/0.0166=7{,}711$ tokens per second. With 8 replicas, $B=16$ and a step takes 15.8 ms: 8,101 tokens per second. The cost per token rises by 90 percent.

The weights are now read by twice as many machines for the same requests. More machines help if requests are *waiting*. Here none was waiting. If the waiting time was the problem, the change may still have been right. So name the goal first. Then change one thing at a time: the number of replicas, and separately the size of a replica. Fill the caches before you measure, because new replicas start with empty ones.

A related surprise: “There is free memory, but the request fails.” The total may be free, but not on the device that needs it, or not in the pool that the engine uses for this purpose. Record which allocation of which size failed in which pool.

```python
from math import isclose

active = 128
rates = {}
for replicas in [4, 8]:
    batch = active/replicas
    step_seconds = (15+.05*batch)/1000
    rates[replicas] = active/step_seconds
relative_rate = rates[8]/rates[4]
relative_cost_per_token = (8/rates[8])/(4/rates[4])
assert isclose(relative_rate, 16.6/15.8)
assert isclose(relative_cost_per_token, 2/relative_rate)
assert .05 < relative_rate-1 < .052
assert .90 < relative_cost_per_token-1 < .91
print("Closed-population rates:", rates, "relative cost/token:", relative_cost_per_token)
```

## Worked incident: from 23 to 24 requests per second

**Interview question** (reported from Crusoe in a candidate's account on FastPrep and listed on PracHub): “Prefill and decode run on separate servers. When the load rises from 23 to 24 requests per second, the latency of the prefill server jumps. How do you debug this?”

*First idea: the server is almost full.* Suppose that one prefill takes $s=41$ ms and requests are read one after the other. Then the capacity is $1/0.041=24.4$ per second. At 23 the server is busy for the share $\rho=23\cdot0.041=0.943$ of the time, and at 24 for 0.984. For random arrivals and a constant service time, the formula from the beginning of this chapter gives the mean waiting time

```math
W=\frac{\rho}{2(1-\rho)}\thinspace s.
```

At 23 this is 339 ms, and at 24 it is 1,261 ms. The load rose by 4 percent and the wait by a factor of 3.7, because $1-\rho$ fell from 0.057 to 0.016. The laboratory confirms the formula, and the 99th percentile rises from 1.8 to 4.8 s. So a jump near the limit needs no error at all.

*Second idea: something changes at this load.* A cache may no longer fit, so hits are lost and each prefill takes longer. The finished caches may not leave fast enough, because the decode servers are full. Then the prefill server must hold them and cannot start new work. The batch may cross a size for which no fast kernel was prepared. Or the 24th request comes from another customer with longer prompts.

*How to decide.* Split the latency into waiting and computing. If only the waiting grows, a saturated queue is a plausible explanation. If the computing time per token also grows, compare prompt lengths, cache hits, occupied memory and transfer times at both loads. Measure at 20 and 22 requests/s as well. Under the one-server model, 25 requests/s exceeds capacity, so use that rate only as a bounded overload test and watch backlog growth. Below capacity, a smooth curve like $1/(1-\rho)$ suggests queueing. An abrupt change in service time suggests a threshold in the serving system. Remedies for the queue include more capacity, better batching of short prompts and a limit that keeps $\rho$ below 0.8.

## Worked design: a global platform for a 100-billion-parameter model

**Task.** The model of this chapter: 100 billion weights in 16 bits, 96 layers, 393 KB of cache per token. At the peak one million input and 300,000 output tokens per second arrive, and ten times less at night. 95 percent of the first tokens within 1.5 s for prompts up to 16,000 tokens, and 95 percent of the TPOT values below 40 ms. Batch jobs with 24 hours of time. Three regions.

**One replica.** 200 GB of weights need at least three devices of 80 GB, and then almost nothing is left for the cache. Four devices leave about 100 GB, room for 254,000 tokens. We plan with 60 requests with up to 4,000 tokens, on average 2,000. A step reads the weights in 14.9 ms and the caches ($60\cdot2{,}000\cdot393$ KB $=47$ GB) in 3.5 ms. With some overhead we count 19 ms. This is below 40 ms and gives $60/0.019\approx3{,}100$ tokens per second. For the prefill we found 8,000 tokens per second.

A check of the limit for the first token: 16,000 tokens need 2 s on one replica. This breaks the promise of 1.5 s! So long prompts need more help: a larger group of devices for prefill, a high share of cache hits, or an honest limit for shorter prompts. In an interview, finding such a contradiction yourself is worth more than a smooth story.

**The fleet.** 97 replicas for decode and 125 for prefill, about 222 replicas or 888 devices at the peak. With 25 percent reserve this is about 1,110 devices. To survive the loss of a region without giving anything up, multiply by 1.5: about 1,670. If a quarter of the load may be switched off, 1.125 is enough: about 1,250. The difference is 420 devices. This is a decision for the business and not only for engineers.

**Engine.** Continuous batching, paged memory with a watermark, prefill in pieces, a prefix cache with a salt per customer. Weights in 8 bits if the quality tests allow it: this halves the reading of weights and doubles the room for the cache. Then the replica can be planned anew.

**Separate or together?** The prompts are long and the limits strict, so separate prefill and decode are worth a test. The network must carry 393 GB per second at the peak. Begin with common replicas and prefill in pieces, because this is simpler. Separate them if the measurement shows that prefill disturbs the TPOT.

**Operation.** Scaling by forecast with 10 percent reserve and some warm replicas. Limits in tokens for each customer, counters for fairness, batch jobs at night. The conversation is stored in two regions, and the caches are not. Watch both times by class, the stopped requests and the length of the answers.

**What would change the design?** A mixture-of-experts model reads fewer weights per token, and the communication between devices becomes the limit. Shorter outputs move machines from decode to prefill. A higher share of cache hits saves prefill replicas directly: with 50 percent hits, 63 instead of 125.

## A complete interview: an inference platform with a tail-latency contract

**Prompt.** “Design an inference service for many customers. It handles ten million requests per day, with a peak of four times the average. The median input is 1,000 tokens and the median output 200. The 99th percentile of the time to the first token must be below 1.2 s. Accepted interactive requests get at least 30 tokens per second. Some prompts contain private documents.” All hardware numbers below are assumptions.

### Establish the unit and admission contract

Ten million per day are $10^7/86{,}400=116$ requests per second on average and 463 at the peak. But the *medians* do not give the token load. We need the averages, and we need to know how long the longest requests are and whether they arrive together. So I ask for the distribution.

At 30 tokens per second, 200 tokens take 6.7 s. **Little's law** says: the number of requests in the system is the arrival rate times the time each one stays. At the peak that is $463\cdot6.7\approx3{,}100$ requests at the same time, if 200 were the average.

What do we promise when we accept a request? A maximal prompt length, a maximal output length, and room in memory. Without a maximal output length no finite memory is safe. If the line is too long, we refuse at once.

### Separate three capacities: arithmetic, memory and latency

Take a model with 10 billion weights on a device with 80 GiB. The weights in 16 bits need 20 billion bytes, which is 18.6 GiB; we reserve 20. With 12 GiB for other purposes, 48 GiB remain for the cache. The model has 32 layers, 8 heads for keys and values, 128 numbers per head and 2 bytes, so a token needs

```math
2\cdot32\cdot8\cdot128\cdot2=131{,}072\ \text{bytes}=128\ \text{KiB}.
```

So $48\cdot1{,}024\cdot1{,}024/128=393{,}216$ tokens fit. If we reserve 4,096 prompt and 512 output tokens for each request, that is 4,608, and 85 requests fit.

Does a batch of 85 keep 33 ms per token? The memory calculation does not say. We must measure the step time for this batch. And we must plan the prefill, which would interrupt the others if it ran in one piece.

**Interviewer.** “Can shared beginnings multiply this number?” **Candidate.** They save memory for common parts, as long as model, tokens and adapter are the same. They do not save the reading in each step. For private texts, sharing is allowed only inside one customer, with a salt in the key. And I do not promise capacity that exists only if the hits occur. If the hits fail, the accepted requests must still fit.

### The scheduler chooses a constrained workload each iteration

In every step the running requests get their token first. The rest of the time budget goes to pieces of prefill. The budget is a *time*, because 1,000 prefill tokens and 1,000 decode tokens cost very different amounts. Between customers the counters decide, and within a customer the deadline. Requests that were cancelled give their memory back, but only after the running step has ended, because the device may still be reading it.

### Cache correctness is a model-state contract

An entry belongs to exactly one version of the model, tokenizer, template and adapter, and to one customer. If a private document was changed or a right was withdrawn, the old text must not come back through the cache. A short lifetime alone does not guarantee this. So the version of the document and the rights are checked before the prompt is built (Chapter 88), and then a changed prompt has another key.

With speculation, the cache contains entries for proposed tokens. If they are rejected, their entries must be removed before the next step.

### Disaggregation and capacity planning

If I separate the phases, 4,096 tokens with 128 KiB each are 512 MiB. Over a connection of 25 GB per second this takes 21.5 ms, if nobody else uses it. I need a rule for failures: repeat the transfer, repeat the prefill, or refuse. For the fleet I use the measured throughput *at 30 tokens per second for each user*. A maximal value from a data sheet, reached with 5 tokens per second for each user, is useless here.

### Evaluation and a 10-minute incident follow-up

Before the launch I replay recorded traffic with its lengths and bursts, and also a failed device, an empty cache and a slow network.

**Interviewer.** “After switching on the prefix cache the 99th percentile of the first token doubled, although the accelerators are better used. What do you check?” **Candidate.** I compare requests with and without a hit. Perhaps the search in the cache waits for a lock. Perhaps removing old blocks takes time. Perhaps more requests now fit into the batch, and the steps became longer. Or the router now sends too many requests to the replica with the popular beginning. Better use of the accelerator is not the goal.

**Interviewer.** “Can we simply leave the slowest one percent out of the statistics?” **Candidate.** No. If we refuse requests, they count as refused, and we report this number. If long prompts need another promise, we define a class for them in advance.

### Implementation checks for capacity and state compatibility

```python
import math

p89_kv_bytes = 2*32*8*128*2
p89_pool = 48*(1 << 30)
p89_slots = p89_pool//p89_kv_bytes
p89_reserved_per_request = 4096+512
assert p89_kv_bytes == 128*(1 << 10)
assert p89_slots == 393216
assert p89_slots//p89_reserved_per_request == 85
p89_transfer_bytes = 4096*p89_kv_bytes
assert p89_transfer_bytes == 512*(1 << 20)
assert math.isclose(p89_transfer_bytes/25e9, .02147483648)
assert math.isclose(10_000_000/86400*4, 462.962962962963)


def p89_can_admit(reservations, prompt_tokens, output_limit, capacity):
    if prompt_tokens < 0 or output_limit < 0:
        raise ValueError('negative token count')
    return sum(reservations)+prompt_tokens+output_limit <= capacity

p89_reservations = []
for p89_i in range(85):
    assert p89_can_admit(p89_reservations, 4096, 512, p89_slots)
    p89_reservations.append(4608)
assert not p89_can_admit(p89_reservations, 4096, 512, p89_slots)
# Two same-length cache entries can be semantically incompatible.
p89_key1 = ('tenant-a', 'model-v1', 'adapter-a', 'tokenizer-v1', 'document-rev3')
p89_key2 = ('tenant-b', 'model-v1', 'adapter-a', 'tokenizer-v1', 'document-rev3')
assert p89_key1 != p89_key2
print('Inference reservation bound, KV transfer arithmetic and tenant namespace: pass')
```

## Research state, 2023–2026

The basic mechanisms are described in primary papers: continuous batching (Orca, 2022), paged memory (vLLM, 2023), the tree of prefixes (SGLang, 2023), prefill in pieces (Sarathi-Serve, 2024) and separate phases (DistServe and Splitwise, 2024). Mooncake (2024) builds the whole system around a distributed store for caches. Llumnix (2024) moves running requests between replicas. For fairness there is the token counter (2024), for the feeling of the reader Andes (2024), for adapters S-LoRA and Punica (2023), and for fast starts ServerlessLLM (2024). Since 2025, frameworks above the engines, such as Dynamo, combine routing by cache, separate phases and stores on several levels.

The work has moved from single chats to agents and reasoning models. DeepSeek-V3 and its published inference system show how large mixtures of experts are served: prefill and decode are separate, and the experts are spread over many devices.

Open questions remain. How can we give guarantees for the 99th percentile when the output lengths are unknown? How large should each level of the cache be, if the hit rate depends on the routing? How should a platform treat an agent, whose value lies in the finished task and not in the single request? And how can answers be made repeatable without losing much speed? Most of the papers were read here in their abstracts. The numbers in our calculations are derived or simulated, unless a source is named.

## Implementation laboratory

The first program computes the table of batch sizes. The second compares static with continuous batching. The third tests the formula for speculative decoding by simulation and computes how much prefill a prefix cache saves.

```python
import numpy as np
rng = np.random.default_rng(21)

# 1. Decode step time and throughput vs batch size for a 100B model on 4 accelerators (BF16).
P, layers, kv_heads, head_dim, bytes_ = 100e9, 96, 8, 128, 2
W = P * bytes_; bw = 4 * 3.35e12; flops = 4 * 0.4e15
kv_per_token = 2 * layers * kv_heads * head_dim * bytes_
context = 2_000
for B in [1, 8, 32, 64, 128, 256]:
    mem_time = (W + B * context * kv_per_token) / bw
    compute_time = 2 * P * B / flops
    step = max(mem_time, compute_time)
    print(f"batch {B:3d}: step {1e3*step:6.1f} ms ({'memory' if mem_time >= compute_time else 'compute'}-bound), "
          f"throughput {B / step:7.0f} tokens/s, per-sequence {1 / step:5.1f} tokens/s")
kv_capacity = 4 * 80e9 - W - 4 * 5e9
print(f"KV per token {kv_per_token / 1e3:.0f} KB; capacity {kv_capacity / 1e9:.0f} GB = {kv_capacity / kv_per_token:,.0f} tokens of context")
```

```python
# 2. Static vs continuous batching: 8 slots, output lengths heavy-tailed; one decode step per time unit.
lengths = np.clip(rng.lognormal(5, 1.0, 2_000).astype(int), 5, 4_000)
def static(slots=8):
    t, latencies = 0, []
    for i in range(0, len(lengths), slots):
        batch = lengths[i:i + slots]; t += batch.max(); latencies += [t] * len(batch)  # all wait for the longest
    return lengths.sum() / t, t
def continuous(slots=8):
    t, queue, running, done = 0, list(lengths), [], 0
    while queue or running:
        while queue and len(running) < slots: running.append(queue.pop(0))
        running = [r - 1 for r in running]; t += 1
        done += sum(r == 0 for r in running); running = [r for r in running if r > 0]
    return lengths.sum() / t, t
for name, fn in [("static", static), ("continuous", continuous)]:
    thr, total = fn()
    print(f"{name:10s} batching: {thr:.2f} tokens per step (max 8), total steps {total:,}")
```

```python
# 3. Speculative decoding: expected tokens per target pass (1 - a^(k+1)) / (1 - a), checked by simulation.
def simulate(alpha, k, passes=200_000):
    accepted = rng.random((passes, k)) < alpha
    run = np.argmin(np.c_[accepted, np.zeros(passes, bool)], axis=1)   # first rejection position
    values = run + 1  # accepted drafts plus one target token
    return values.mean(), values.std(ddof=1)/np.sqrt(passes)
import itertools
for alpha, k in [(0.6, 4), (0.8, 4), (0.8, 8), (0.9, 4)]:
    formula = (1-alpha**(k+1))/(1-alpha)
    exact = 0.
    for pattern in itertools.product((False, True), repeat=k):
        successes = sum(pattern)
        probability = alpha**successes * (1-alpha)**(k-successes)
        payoff = next((i for i, yes in enumerate(pattern) if not yes), k) + 1
        exact += probability*payoff
    estimate, standard_error = simulate(alpha, k)
    assert np.isclose(exact, formula, atol=1e-12)
    assert abs(estimate-formula) < 6*standard_error
    print(f"alpha {alpha}, k {k}: exact {exact:.6f}, MC {estimate:.6f}, "
          f"MC standard error {standard_error:.6f}")

# 4. Prefix caching: share of prefill saved when requests share a 3,000-token system prompt.
prompt_user = rng.integers(50, 2_000, 10_000)
for hit_rate in [0.0, 0.5, 0.9]:
    saved = hit_rate * 3_000 * len(prompt_user) / ((3_000 + prompt_user).sum())
    print(f"prefix-cache hit rate {hit_rate:.1f}: prefill tokens saved {saved:.1%}")
```

If all requests share 3,000 tokens of instructions, a hit rate of 50 percent saves 37 percent of the prefill, and 90 percent save 67 percent.

### Laboratory: batches of 100 ms, saturation, and memory during a tool call

The last program belongs to three questions of this chapter. In the first part every batch takes 100 ms and holds up to 32 requests (question Q8 below). The second simulates the server with 23 and 24 requests per second. The third compares rules for holding the cache of a waiting agent.

```python
# Laboratory: batches that take 100 ms, the last step before saturation, and memory held during a tool call.
import numpy as np
rng = np.random.default_rng(8901)

# 1. Every batch takes 0.1 s and holds up to 32 requests. When should a waiting batch start?
def batch_service(rate, workers, max_wait, size=32, n=60_000):
    arrive = np.cumsum(rng.exponential(1 / rate, n)); free = np.zeros(workers); done = np.empty(n); i = batches = 0
    while i < n:
        w = free.argmin(); ready = max(free[w], arrive[i])
        full = arrive[min(i + size - 1, n - 1)]              # when the batch would be full
        start = max(ready, min(full, arrive[i] + max_wait))  # a full batch, or the oldest request has waited enough
        j = min(int(np.searchsorted(arrive, start, side="right")), i + size)
        done[i:j] = start + 0.1; free[w] = start + 0.1; i = j; batches += 1
    lat = 1000 * (done - arrive); return lat.mean(), np.quantile(lat, 0.99), n / batches
print("one worker holds up to 320 requests/s")
for rate, workers in ((50, 1), (250, 1), (310, 1), (2000, 9)):
    for wait in (0.0, 0.05):
        m, q, b = batch_service(rate, workers, wait)
        print(f"rate {rate:4d}, workers {workers}, wait up to {1000 * wait:2.0f} ms: mean {m:4.0f} ms, p99 {q:4.0f} ms, batch {b:4.1f}")

# 2. One prefill server needs 41 ms per request, one after the other. Load grows from 20 to 24 requests/s.
def queue(rate, service=0.041, n=400_000):
    gaps = rng.exponential(1 / rate, n); w = np.zeros(n)
    for i in range(1, n): w[i] = max(0.0, w[i - 1] + service - gaps[i])
    return 1000 * w.mean(), 1000 * np.quantile(w, 0.99)
print(f"capacity {1 / 0.041:.1f} requests/s")
for rate in (12, 20, 22, 23, 24):
    rho = rate * 0.041; formula = 1000 * 0.041 * rho / (2 * (1 - rho)); m, q = queue(rate)
    print(f"{rate} requests/s: busy {rho:.3f}, mean wait {m:5.0f} ms (formula {formula:5.0f}), p99 {q:5.0f} ms")

# 3. An agent waits for a tool. Holding its cache costs memory, dropping it costs a new prefill.
K, r_p = 250_000, 8_000                                      # cache tokens of a replica, prefill tokens per second
limit = K / r_p                                              # seconds after which holding has cost one prefill
tool = np.where(rng.random(200_000) < 0.8, rng.exponential(5, 200_000), rng.exponential(120, 200_000))
cost = lambda ttl: np.where(tool <= ttl, tool, ttl + limit)  # in seconds of holding; a prefill is worth `limit`
best = np.minimum(tool, limit)                               # what a planner would pay who knew the duration
print(f"break-even {limit:.1f} s; cost relative to a planner who knows the duration:")
for name, ttl in (("drop at once", 0.0), ("hold 15 s", 15.0), ("hold until break-even", limit), ("hold always", 1e9)):
    print(f"  {name:22s} {cost(ttl).mean() / best.mean():.2f}")
assert np.all(cost(limit) <= 2 * best + 1e-9)
```

One result of the first part is surprising. With 9 workers and 2,000 requests per second, starting a batch at once gives a mean time of 142 ms, and waiting up to 50 ms for a full batch gives 108 ms. The reason is that the workers fall into step. If several are free, the first takes the few waiting requests, the second the next few, and soon all have started at almost the same moment. Then nobody is free for nearly 100 ms. Waiting for full batches spreads the starts evenly. With a single worker there is no such effect, and near the limit waiting only makes the slowest requests slower: 462 against 373 ms.

## Interview questions with model answers

**“Why is LLM decode memory-bound, and what follows?”** Each step produces one token per request, but it must read all weights and the caches. So the processor waits for memory. A larger batch shares the reading of the weights, until the memory is full or the time per token too long. Everything that reduces the bytes helps: smaller weights, a smaller cache, fewer key-value heads.

**“What does continuous batching solve?”** In a fixed batch the finished requests leave empty places until the longest one ends, and new requests wait. With continuous batching the scheduler fills free places after every step.

**“When does prefill/decode disaggregation help?”** With long prompts, strict limits for the time per token, a fast network and a large fleet. With short prompts or few machines, prefill in pieces on common machines is simpler.

**“How do you route requests to exploit prefix caching without overloading replicas?”** Estimate for each replica the waiting tokens plus the part of the prompt that is not in its cache, and choose the smallest sum. A simpler way: each conversation has a fixed replica, and above a load limit the next one takes over.

**“Why plan capacity in tokens rather than requests?”** One request can cost a thousand times as much as another. Input tokens cost prefill, and output tokens cost decode.

**“A region fails. What happens to in-flight conversations?”** The text is stored in a second region. There a replica reads it again and continues. The caches are lost, and this is acceptable. The platform switches off batch jobs and free use, if the capacity is not enough.

**“What is goodput?”** The number of requests per second that keep all their time limits. It falls when a server is overloaded, even if the tokens per second still rise.

**“Why can the first token be slow although the machines have free capacity?”** The prompt may be very long, the cache may be missed, the router may send too much to one replica, or the time is lost before the engine: in the check of the login, the search for documents or the network.

## Hard interview questions with worked answers

Questions marked as reported come from public collections of interview reports. They are unverified and in our wording.

**Q1 (p99). “After a model update, p99 TPOT doubled while p50 is unchanged. Diagnose.”** Half of the requests are as fast as before, so the step itself did not become slower everywhere. Something hits a few. First compare the length of the answers: the new model may write more, so more requests run at the same time, the memory fills, and some are stopped. Check the memory in use and the number of preemptions. Next compare the replicas: one slow device or one replica with an old configuration can produce the slowest percent alone. Then look at the prefill: if the new engine reads prompts in larger pieces, tokens of others wait during these steps. The remedies follow: a smaller batch, a watermark, removal of the bad device, smaller pieces. Until the cause is known, send the affected class back to the old version.

**Q2 (capacity). “Traffic varies 10x daily. How do you avoid paying for idle accelerators at night without hurting daytime latency?”** Scale by the forecast, early enough for the slow start. Fill the night with jobs that can wait: batch requests at a lower price, evaluations, training data. They must be able to stop at once and to continue later. Keep some warm replicas for surprises. If the machines are rented for a year, switching them off saves nothing, and then the batch jobs are the only gain. So ask first how the machines are paid.

**Q3 (speculation). “Speculative decoding gave 2.5x speed-up in benchmarks but only 1.1x in production. Why?”** The test probably used one request at a time. There the processor has idle time, and checking proposals is almost free. In production the batch is large, and rejected tokens cost real time. The proposals may also be accepted less often: other topics, other languages, a higher temperature. Suppose that $\alpha$ falls from 0.9 to 0.6 with $k=4$. The accepted tokens per step fall from 4.1 to 2.3. With a draft cost of 10 percent per token the speed-up falls from 2.9 to 1.65, even before the effect of the batch. Switch speculation on only for small batches, and adapt $k$ to the measured acceptance.

**Q4 (fairness). “One enterprise customer's batch job saturates a shared cluster and interactive users of other customers see TTFT of 20 seconds. Fix it.”** At once: limit the tokens per minute of this customer and give chat a higher priority. A running batch request is stopped if chat needs the memory. Then permanently: own classes with own limits, a token counter for each customer, and a separate entrance for batch jobs with a deadline instead of a time limit. Offer this customer a lower price for it. Test with a copy of the same load.

**Q5 (memory policy). “Our engine admits requests until KV memory is full and preempts when it overflows. Under load, throughput falls and p99 rises. Explain and fix.”** All running requests grow in every step, so a full memory overflows in the next one. A request is stopped, its place is given away at once, and the cycle repeats. The machine reads the same prompts many times. In the laboratory this took a third of the prefill, and the throughput was 4,264 instead of 5,316 tokens per second. Stop admitting at a watermark. Its size follows from the expected growth of the running requests plus a safety term with $\sqrt B$. Limit the length of the answers. Reserving the maximum for everybody is safe but cost 30 percent of the throughput.

**Q6 (fairness). “Two enterprise tenants both saturate the fleet; one sends long generations, the other short ones. With round robin by request they complain about fairness. What do you change?”** Count tokens and not requests. Each customer has a counter that rises with the tokens really processed, and the smallest counter is next. A customer who returns after a pause begins at the smallest active counter. The difference then stays bounded. If one has paid for more, its counter runs more slowly. Separate limits for the waiting time are still needed.

**Q7 (autoscaling). “Replicas take ten minutes to start. How much headroom do you keep, and what covers what headroom cannot?”** Three parts. The normal rise in ten minutes, here about 2 percent of the peak. The error of the forecast: with 5 percent noise, 10 percent reserve is exceeded in 3 percent of the minutes. And events that no forecast knows: for them a few warm replicas and a list of what is switched off first. For the loss of one of $R$ regions the fleet must be $R(1-d)/(R-1)$ times the peak, if we give up the share $d$. A useful addition is to shorten the ten minutes: weights on local disks, prepared kernels, copies from a neighbour.

**Q8 (design). “Design a service that collects requests into batches for a model. Assume that each batch takes 100 ms.”** *(Reported: Anthropic, software engineer, PracHub, 2026.)* First ask what the 100 ms contain. I assume only the model, for any batch up to 32 requests with short prompts and answers. Then one worker finishes at most $32/0.1=320$ requests per second. For 2,000 per second we need $2{,}000/320=6.25$, so at least 7 workers, which would be 89 percent busy. With 9 it is 69 percent.

*The path.* The client sends a request to a stateless front server. It checks the login and the size, gives an identifier, and puts the request into a queue for this model. A scheduler forms batches for free workers. The result goes back to the front server that holds the open connection, found by the identifier.

*When does a batch start?* If a worker is free and 32 requests wait, at once. If fewer wait, we choose between starting now and waiting a little. With one worker, starting at once is best in our simulation, because the next batch collects during these 100 ms anyway. With 9 workers a short waiting time helped, because the starts were spread more evenly. So make the time a parameter and measure.

*Latency.* With 250 requests per second on one worker the mean is 151 ms: 100 ms for the model and about 50 ms of waiting for the running batch. At 310 of 320 the 99th percentile is 373 ms.

*Failures.* If a worker dies, its requests return to the queue, with a counter. A request that has failed twice is run alone, so that it cannot destroy other batches. Requests whose client has gone are removed before a batch is formed. If the queue holds more than can be done before the time limit, new requests are refused.

*Then question the assumption.* Real batches do not take a fixed time. A long answer keeps the whole batch waiting. This leads to continuous batching, where the unit is one step and not one batch. Long and short prompts are limited by tokens and not by number. Several models need separate queues, because their requests cannot share a batch.

**Q9 (design). “Design an LLM serving system that scales automatically. How do you keep it from adding and removing replicas all the time?”** *(Reported: Crusoe, software engineer, PracHub, 2026; the second part is listed as a follow-up.)* The signal must describe the delay: waiting tokens divided by reading speed, and the memory in use. The load of the accelerator is useless, because it is high in any case. Oscillation comes from the delay. The line is long, we order five replicas, and before they are ready we order five more. So count replicas that are already starting. Use two limits, for example add above 80 percent and remove below 50. Add quickly and remove slowly, only after the load has been low for 15 minutes. When removing, stop new requests first, let the running ones finish, and move long conversations by sending their text elsewhere. Choose a replica whose cache is worth little. Look at the forecast, so that the morning rise is not a surprise.

**Q10 (estimate). “Serve a 100B model at 50 tokens per second for each user.”** 50 tokens per second are 20 ms per step. In 16 bits the weights are 200 GB. Four devices read 13.4 TB per second, so the weights alone take 14.9 ms. Only 5 ms remain for the caches, the communication and all overhead. In practice memory does not reach its full rate either. With 80 percent of it, the weights take 18.7 ms, and the goal is almost impossible. With 8-bit weights it is 9.3 ms, and there is room for a useful batch. Eight devices instead of four also halve the reading, but add communication. Speculative decoding can give 50 tokens per second with fewer steps. I would choose 8 bits first, because it helps every user and also gives more room for the cache. The condition is that the quality holds.

**Q11 (long context). “We want to support 128,000 tokens of context. What changes?”** Calculate first. With 393 KB per token one such request needs 50 GB of cache, half of the room of our replica. The prefill needs $128{,}000/8{,}000=16$ s without attention, and about twice that with it. So a first token within a second is impossible without a cache hit. Remedies: a smaller cache per token, by fewer heads, latent attention or 8 bits. More devices for the prefill of one request. Prefill in pieces, or the others stand still. An own pool, so that short requests do not wait. A price that follows the cost. And a test of the quality, because a model that accepts long inputs does not always use them well (Chapter 37). Often retrieval or a summary is the better product.

**Q12 (review). “Read this design for a batch job service and find the problems: workers take a file with requests, process it and write one result file at the end.”** *(A review of a batch inference design is reported: Anthropic, PracHub.)* If a worker dies after 90 percent, everything is lost. So split the file into parts of, for example, 1,000 requests, and store each result with its identifier as soon as it is ready. A repetition skips finished ones. If two workers take the same part, both may write, so writing must be harmless when repeated, for example under a fixed key. One bad request must not stop its part: record the error for this line and go on. The order of the results differs from the order of the input, so the identifier must be in each line. The design says nothing about priority: these jobs must give way to chat. It has no limit per customer: one file with a billion lines blocks all. The user needs a progress report, a way to cancel, and a rule for the deadline. For efficiency, sort by common beginnings, so that the prefix cache works, and mix lengths so that the memory stays full.

**Q13 (choice). “You may pick only one optimization for this service. Which one?”** I ask which limit is active. If requests wait and the batch is small because the memory is full, a smaller cache or smaller weights bring most. If prompts are long and repeated, it is the prefix cache: with a hit rate of 50 percent half of the prefill disappears. If single users complain about slow writing and the load is low, it is speculation. If the prompts disturb the writing, it is prefill in pieces. If none of these is known, my one choice is the measurement: time in the line, prefill, time per token, memory in use, and hit rate, for each class.

**Q14 (agents). “Our coding agents make 40 model calls per task, and most of the cost is input. What do you do?”** Each call sends the whole history. With 1,000 new tokens per call, call 40 sends 40,000 tokens, and all calls together $1{,}000\cdot(1+\cdots+40)=820{,}000$, although only 40,000 are different. So the hit rate decides. Send all calls of a task to the same replica. Keep the beginning unchanged: no date, a fixed order of the tools, and add text only at the end. A summary in the middle destroys the cache from there on, so do it rarely. Hold the cache during short tool calls and copy it to the host for long ones. If 95 percent of the tokens hit and cost one tenth, the input costs $0.05+0.95\cdot0.1=14.5$ percent of the full price.

## Exercises

**Exercise 89.1.** A model has 80 layers, 8 KV heads of dimension 128, and FP8 KV caches. How much KV memory does a 32,000-token context take?

*Solution.* One token needs a key and a value (2) in 80 layers for 8 heads with 128 numbers of 1 byte: $2\cdot80\cdot8\cdot128\cdot1=163{,}840$ bytes, or 160 KiB. For 32,000 tokens this is $32{,}000\cdot163{,}840=5.24\cdot10^9$ bytes, about 5.2 GB. With 16 bits it would be twice as much.

**Exercise 89.2.** Speculative decoding with acceptance probability 0.7 and 5 draft tokens: expected tokens per target pass?

*Solution.* The large model accepts the proposals from the left. At least $j$ of them are accepted with probability $0.7^j$. The expected number of accepted ones is the sum of these probabilities: $0.7+0.49+0.343+0.240+0.168=1.941$. One token of the large model itself is added. This gives 2.94 tokens per step. The formula gives the same: $(1-0.7^6)/(1-0.7)=0.882/0.3=2.94$.

This counts tokens per *step*. For the speed-up in time we must also count the draft. See [Leviathan et al., Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html).

**Exercise 89.3.** A decode step reads 140 GB of weights from 3 accelerators with 3.35 TB/s each. What is the minimum step time, and the maximum tokens per second for one sequence?

*Solution.* Together the three devices read $3\cdot3.35=10.05$ TB per second. The weights need $140/10{,}050$ s $=13.9$ ms. So one request can get at most $1/0.0139=72$ tokens per second. The caches, the communication and the fact that memory never reaches its full rate lower this number.

**Exercise 89.4.** Transferring a 20,000-token KV cache at 393 KB per token over a 100 GB/s link takes how long?

*Solution.* The cache has $20{,}000\cdot393$ KB $=7.86$ GB. At 100 GB per second the transfer takes 78.6 ms. If layers are sent while others are still being computed, only a part of this delays the first tokens. If two such transfers share the connection, each takes twice as long.

**Exercise 89.5.** A replica produces 3,000 output tokens per second and costs 12 USD per hour. What is the decode cost per million output tokens?

*Solution.* In one hour the replica writes $3{,}000\cdot3{,}600=10.8$ million tokens for 12 dollars. A million costs $12/10.8=1.11$ dollars. This holds only if the replica is always full. At a load of 50 percent it is 2.22 dollars.

**Exercise 89.6.** Output lengths have mean 600 and standard deviation 500, capped at 2,048. How much growth should be reserved for 100 concurrent sequences at a 0.999 overflow probability under the normal approximation, and how does it compare with the worst case?

*Solution.* The mean sum is $100\cdot600=60{,}000$. The standard deviation of the sum is $\sqrt{100}\cdot500=5{,}000$. For an overflow probability of 0.001 we add 3.09 standard deviations: $60{,}000+15{,}450=75{,}450$ tokens. The worst case is $100\cdot2{,}048=204{,}800$. So 37 percent of it is enough.

The calculation assumes independent lengths and a normal sum. The limit of 2,048 makes this reasonable. If all requests come from one customer with long answers, they are not independent, and the reserve is too small.

**Exercise 89.7.** A model with 8 KV heads of dimension 128 in 64 layers stores KV in FP8 (128 KiB per token) and has $3\times10^{10}$ parameters; a replica sustains $10^{15}$ FLOP/s in prefill. Above what tier bandwidth is loading a cached prefix faster than recomputing it?

*Solution.* Computing $\ell$ tokens takes $2P\ell/F$ and loading them $\ell m_{\text{KV}}/R$. They are equal for

```math
R=\frac{F\thinspace m_{\text{KV}}}{2P}=\frac{10^{15}\cdot131{,}072}{6\cdot10^{10}}=2.2\cdot10^9\ \text{bytes per second}.
```

So a store must deliver more than 2.2 GB per second. A network with 25 Gbit/s delivers about 3.1 GB per second and is already a little faster than computing. We ignored attention, which makes computing slower for long texts, and the time to find the entry, which matters for short ones.

**Exercise 89.8.** Four regions share a peak load. What fraction of load must be shed during the loss of one region for the fleet to need no failure reserve?

*Solution.* The fleet needs $\Lambda\max(1,\frac{R(1-d)}{R-1})$. No additional reserve is needed if the second value is at most 1: $R(1-d)\le R-1$. Dividing by $R$ gives $1-d\le1-1/R$, so $d\ge1/R$. For four regions this is 25 percent. This is plausible: one region carried exactly a quarter of the load, and just this quarter is given up.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview reports or guides name.

**Exercise 89.9 (easy).** A request waits 0.2 s, its prefill takes 0.6 s, and it writes 300 tokens with 30 ms each. When does the first token appear, and when is the answer complete? Count the first token as part of the prefill.

*Solution.* The first token appears after 0.8 s. The other 299 tokens take 8.97 s, so the answer is complete after 9.77 s. Prefill twice as fast would save 0.3 s, and decode twice as fast 4.5 s. For a program that waits for the whole answer, the second is more useful.

**Exercise 89.10 (easy).** A model has 40 layers, 10 key-value heads with 64 numbers and 2 bytes. How large is the cache per token? How many tokens fit into 24 GB?

*Solution.* $2\cdot40\cdot10\cdot64\cdot2=102{,}400$ bytes. In 24 GB there is room for $24\cdot10^9/102{,}400=234{,}375$ tokens.

**Exercise 89.11 (easy).** Two groups of requests have the same mean prompt length. Must the 99th percentile of the first token be the same?

*Solution.* No. In one group all prompts may have 2,000 tokens. In the other, most have 500 and a few 100,000. In the second group the long ones are slow themselves and also delay the others. Arrival in bursts, cache hits and the scheduler play a role too. The mean gives only the total work.

**Exercise 89.12 (easy).** Of three jobs with 8, 2 and 4 s that arrive together, which order gives the smallest mean finishing time?

*Solution.* Shortest first: 2, 4, 8 finish at 2, 6 and 14, mean 7.33 s. In the given order they finish at 8, 10 and 14, mean 10.67 s. The last job always ends at 14. Only the waiting is distributed differently.

**Exercise 89.13 (medium).** A step takes $10+0.1B$ ms. The TPOT limit is 25 ms. What is the largest batch, and how many tokens per second does it give? How many without a limit at most?

*Solution.* $10+0.1B\le25$ gives $B=150$ and $150/0.025=6{,}000$ tokens per second. Without a limit the rate is $B/(10+0.1B)$ per ms, which approaches $1/0.1=10$ per ms, or 10,000 per second. With the limit we have 60 percent of this.

**Exercise 89.14 (medium).** A cache uses blocks of 16 tokens. A request has 32,001 tokens and 2,100 blocks are free. How many blocks does it need, and how far can it grow afterwards?

*Solution.* $\lceil32{,}001/16\rceil=2{,}001$ blocks. The last one contains one token, so 15 more fit there. The 99 free blocks hold 1,584 tokens. If no other request takes them, it can grow by 1,599 tokens.

**Exercise 89.15 (medium).** A replica has eight devices with 80 GB each. The weights take 200 GB and other uses 40 GB. A request needs 12 GiB. How many fit? What does a person get who mixes GB and GiB?

*Solution.* $640-200-40=400$ GB remain, which are $400\cdot10^9$ bytes. 12 GiB are $12\cdot2^{30}=12.88\cdot10^9$ bytes. $400/12.88=31.04$, so 31. Without the conversion one gets 33 and plans two requests too many. Even 31 is only an upper limit, because the parts must fit on each single device.

**Exercise 89.16 (medium).** Tensor parallelism over four devices is used for a model with two key-value heads. Is the cache per device a quarter of the whole?

*Solution.* Not necessarily. Two heads cannot be divided evenly among four devices. Some engines copy each head to two devices. Then each device holds half, and the replica stores the cache twice. So check the layout of the engine before dividing by the number of devices.

**Exercise 89.17 (medium).** Prompts of 6,000 tokens arrive with a common beginning of 4,000. The hit rate is 80 percent. How much prefill is saved? How many of 125 prefill replicas are still needed?

*Solution.* Each hit saves $4{,}000/6{,}000$ of the work. On average $0.8\cdot0.667=53$ percent is saved. $0.467\cdot125=58.3$, so 59 replicas. If the hit rate falls to 40 percent after a failure, 92 are needed. So the hit rate belongs into the plan for failures.

**Exercise 89.18 (medium).** A draft model proposes $k=3$ tokens with acceptance 0.7. A draft step costs 15 percent of a large step. Compute the speed-up. For which acceptance is there no gain?

*Solution.* Tokens per step: $1+0.7+0.49+0.343=2.533$. Time: $1+3\cdot0.15=1.45$. Speed-up 1.75. There is no gain if $1+\alpha+\alpha^2+\alpha^3=1.45$. For $\alpha=0.33$ the sum is $1.475$, and for $0.32$ it is $1.455$. So below about 0.32 speculation loses.

**Exercise 89.19 (medium).** Replica 1 has 6,000 of 8,000 prompt tokens in its cache and 9,000 tokens waiting. Replica 2 has none and 2,000 waiting. Which one should get the request? At how many waiting tokens does the answer change?

*Solution.* Replica 1: $9{,}000+2{,}000=11{,}000$. Replica 2: $2{,}000+8{,}000=10{,}000$. Choose replica 2. The answer changes when replica 1 has fewer than 8,000 waiting tokens. This rule looks only at this request. If it moves, the beginning is stored twice, which costs memory but helps later requests.

**Exercise 89.20 (medium, interview topic).** One worker finishes a batch of 16 requests in 200 ms. 500 requests per second arrive. How many workers are needed for at most 75 percent load? What is the smallest possible mean latency?

*Solution.* One worker finishes $16/0.2=80$ per second. $500/80=6.25$, and $6.25/0.75=8.3$, so 9 workers with 69 percent load. The latency is at least 200 ms for the batch, plus the time to collect the batch and the wait for a free worker. Halving the batch to 8 helps only if a smaller batch is also faster.

**Exercise 89.21 (medium).** A prefill server needs 50 ms per request. Compute the mean waiting time at 10, 16 and 19 requests per second for random arrivals. What would a second server change at 19, if each gets half?

*Solution.* $\rho=0.5$, $0.8$ and $0.95$. $W=\frac{\rho}{2(1-\rho)}\cdot50$ ms gives 25, 100 and 475 ms. With two servers each has 9.5 per second, $\rho=0.475$ and $W=22.6$ ms. Doubling the machines lowers the wait by a factor of 21. A common line for both would be even better.

**Exercise 89.22 (medium).** Four regions share the peak. The company accepts to give up 10 percent of the load after the loss of a region. How large must the fleet be? Compare with two regions.

*Solution.* Four: $4\cdot0.9/3=1.2$ times the peak. Two: $2\cdot0.9/1=1.8$ times. More regions make the loss of one cheaper. But each region must still be large enough for good batches.

**Exercise 89.23 (medium).** A tenant with weight 2 and a tenant with weight 1 always have work. Their requests write 100 and 300 tokens. How does the counter rule share the machine, and how many requests does each finish per 3,000 tokens?

*Solution.* The counter of the first rises half as fast per token. So it gets two thirds of the tokens: 2,000 of 3,000. That is 20 requests. The other gets 1,000 tokens, 3.3 requests.

**Exercise 89.24 (medium).** Can a limit of 10 ms for each piece of prefill guarantee that every short request gets its first token within 40 ms?

*Solution.* No. It limits only how long the request waits for the *current* piece. If ten other short requests or many pieces of other customers are in front, the wait is longer. The guarantee needs a limit for all the work in front, and this is the task of the admission.

**Exercise 89.25 (hard).** Why can an admission rule that counts only the used blocks fail near the end of the answers? Give an example with numbers.

*Solution.* Each accepted request still grows. Let there be room for 10,000 tokens and 20 requests with 480 tokens each: 9,600 are in use, and the rule sees 400 free. After 20 more steps the 20 requests have used the 400. If each still wants to write 100 tokens, 1,600 are missing. So the rule must count the expected growth, or it must have a plan for stopping requests.

**Exercise 89.26 (hard).** Show that the rule “hold the cache for $D_0$ seconds, then delete” costs at most twice the optimum, and that no fixed time $T$ has a better worst case.

*Solution.* Measure costs so that holding costs 1 per second and a new prefill costs $D_0$. A planner who knows the duration $t$ pays $\min(t,D_0)$. The rule with time $T$ pays $t$ if $t\le T$, and $T+D_0$ otherwise.

*Upper limit.* For $T=D_0$: if $t\le D_0$, both pay $t$. If $t>D_0$, we pay $2D_0$ and the planner $D_0$.

*No better time.* Let the tool return just after $T$. We pay $T+D_0$. If $T< D_0$, the planner pays about $T$, and the ratio is $1+D_0/T>2$. If $T>D_0$, the planner pays $D_0$, and the ratio is $1+T/D_0>2$. So $T=D_0$ is the best fixed time. A random time or knowledge about the durations can be better on average.

**Exercise 89.27 (hard).** A replica has 100 GB for its cache at 16 bits, and one request needs 12 GB. The weights are 200 GB. Compare three changes: weights in 8 bits, cache in 8 bits, both. How many requests fit?

*Solution.* Now: $100/12=8$. Weights in 8 bits free 100 GB: $200/12=16$. Cache in 8 bits: $100/6=16$. Both: $200/6=33$. Each change alone doubles the number, and both together multiply it by four. If the weights had only 50 GB, 8 bits would free 25 GB and give 10 requests, while the smaller cache would still double the number. So for models with long contexts and few weights the cache is the better target.

**Exercise 89.28 (hard, interview topic).** The cost per token of a platform must fall by half in three months. The accelerators are 85 percent busy, the average batch is 12, the memory for the cache is 40 percent full, the hit rate is 10 percent, and the TPOT is 18 ms with a limit of 50 ms. What do you do?

*Solution.* “85 percent busy” says little. The batch is small, although memory and time have room: 18 ms against 50. So either the limit for the batch is set too low, or the requests are spread over too many replicas. First raise the limit and remove replicas until the TPOT is about 40 ms. If a step takes $15+0.25B$ ms (this gives 18 at 12), a batch of 60 takes 30 ms and writes 2,000 instead of 667 tokens per second. This alone lowers the decode cost to a third. The memory allows it only in part: 12 requests use 40 percent, so 30 fit, with 22.5 ms and 1,333 tokens per second, exactly twice as many. So the goal for decode is reached without new technology. Next the hit rate: look at the prompts, move changing parts to the end and route by conversation. Then 8-bit weights for more room. After every step check the 99th percentile and the quality.

**Exercise 89.29 (hard).** A scale-out lowered the waiting time but did not raise the throughput. Was it a failure? Which numbers do you need?

*Solution.* It depends on the goal. If users waited too long, the change may be right, although each token now costs more. Needed are the goodput before and after, the times by class, the cost per successful request and the waiting time before. If nobody had waited, the change only made the batches smaller. If the goal was throughput, the reason lies elsewhere: too few requests, or a common bottleneck in front of the replicas.

**Exercise 89.30 (hard, interview topic).** Estimate the fleet for a coding assistant: 100,000 active developers, each starts an agent task every 20 minutes at the peak. A task makes 25 calls. A call has 30,000 input tokens on average, of which 90 percent hit the cache, and 400 output tokens. A replica reads 10,000 new tokens per second or writes 3,000 tokens per second.

*Solution.* Tasks: $100{,}000/1{,}200=83.3$ per second. Calls: 2,083 per second. New input: $2{,}083\cdot3{,}000=6.25$ million tokens per second, so 625 replicas for prefill. Output: $2{,}083\cdot400=833{,}000$, so 278 replicas. Together about 900, and with a load of 70 percent about 1,290.

The hit rate is the most sensitive number. At 80 percent the new input doubles, and 625 more replicas are needed. At 95 percent 312 can go. So most of the effort should go into the hit rate: stable prompts, routing by task, and holding the caches during tool calls. The size of the caches must be checked too. If a task lasts 5 minutes, $83.3\cdot300=25{,}000$ tasks are active at once, with 30,000 tokens each: 750 million tokens. With 254,000 per replica this would fill 2,950 replicas. So the caches of waiting tasks must go to host memory or to a shared store.

**Exercise 89.31 (easy).** A machine has three places. Five requests need 5, 2, 2, 3 and 1 steps and arrive together. How many steps do static and continuous batching need?

*Solution.* Static: the first three run 5 steps, the last two 3 steps, together 8. Continuous: place 1 has request 1 in steps 1 to 5. Place 2 has request 2 in steps 1 and 2 and then request 4 in steps 3 to 5. Place 3 has request 3 in steps 1 and 2 and then request 5 in step 3. All is done after 5 steps. The work of 13 steps used 13 of 24 places in the first case and 13 of 15 in the second.

**Exercise 89.32 (medium).** The draft gives three tokens the probabilities 0.6, 0.3 and 0.1, and the large model 0.4, 0.4 and 0.2. Compute the acceptance rate and the probabilities of the replacement. Check the first token.

*Solution.* The acceptance rate is $\min(0.6,0.4)+\min(0.3,0.4)+\min(0.1,0.2)=0.4+0.3+0.1=0.8$. Neglected are 0, 0.1 and 0.1, so the replacement is the second or the third token with probability one half each. Token 1 comes out with $0.6\cdot0.4/0.6=0.4$, as it should. Token 2: $0.3+0.2\cdot0.5=0.4$. Token 3: $0.1+0.1=0.2$.

**Exercise 89.33 (medium).** 95 percent of the prompts take 0.05 s and 5 percent take 3 s on one prefill server. Requests arrive at random with 3 per second. Compute the load and the mean waiting time. What happens if the long ones get their own server?

*Solution.* The mean time is $0.95\cdot0.05+0.05\cdot3=0.1975$ s, so $\rho=0.593$. The mean of the squares is $0.95\cdot0.0025+0.05\cdot9=0.4524$. The wait is $\frac{\lambda\cdot0.4524}{2(1-\rho)}=\frac{1.357}{0.815}=1.67$ s. A short prompt that needs 0.05 s waits 33 times as long as it works. With separate servers the short ones have 2.85 per second, $\rho=0.1425$, and wait $\frac{0.1425}{2\cdot0.8575}\cdot0.05=0.004$ s. The long ones have 0.15 per second, $\rho=0.45$, and wait $\frac{0.45}{1.1}\cdot3=1.23$ s. Both groups win, at the price of a second server.

**Exercise 89.34 (medium).** Reading the weights takes 20 ms on 2 devices. The model has 60 layers with 2 exchanges each. An exchange takes 10 microseconds on 2 devices, 20 on 4 and 30 on 8. Compute the step time for 2, 4 and 8 devices and the device time per step.

*Solution.* 2 devices: $20+1.2=21.2$ ms. 4: $10+2.4=12.4$ ms. 8: $5+3.6=8.6$ ms. The device time is 42, 50 and 69 ms. So 8 devices are 2.5 times as fast as 2 and cost 62 percent more per token. Take 8 only if the limit for the time per token demands it, or if the additional memory allows a larger batch.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
near = lambda x, y, tol=6e-4: np.allclose(x, y, atol=tol, rtol=0)
rel = lambda x, y, tol=6e-3: np.allclose(x, y, atol=0, rtol=tol)

# One request, uneven lengths, prefill, attention, decode, cache.
P, F, BW, W, m = 1e11, 1.6e15, 13.4e12, 200e9, 2 * 96 * 8 * 128 * 2
assert near([.1 + .4 + 399 * .025, (99 * 1000 + 200_000) / 100, 200 / 299], [10.475, 2990, .6689])
assert F / (2 * P) == 8000 and rel([W / BW * 1000, 2 * P / F * 1000], [14.9, .125]) and rel(P / (96 * 8192), 127_000)
assert m == 393_216 and rel([1e11 / m, 1e11 / m / 2000], [254_313, 127.2]) and rel([3426 / 67, 1 - 53.5 / 66.7], [51.1, .198])

# Mechanisms.
spec = lambda a, k, c: (1 - a ** (k + 1)) / (1 - a) / (1 + k * c)
assert near([30 / 32, 512 / 8, 80_000 / 8000], [.9375, 64, 10]) and rel([spec(.8, 4, 0), spec(.8, 4, .1), spec(.8, 12, .1)], [3.36, 2.4, 2.15])
assert max(range(1, 30), key=lambda k: spec(.8, k, .1)) == 6 and max(range(1, 30), key=lambda k: spec(.6, k, .1)) == 3
assert rel([spec(.8, 6, .1), spec(.6, 3, .1), 1 - .999 ** 8, 1 - .999 ** 2], [2.47, 1.67, .008, .002], .01)

# Moving and storing caches.
assert rel([10_000 * m / 1e9, 10_000 * m / 50e9 * 1000, 8000 * m / 1e9, 125 * 8000 * m / 1e9], [3.93, 78.6, 3.15, 393])
assert rel([1e6 / 8000, 3e5 / 3100, 125 / 97, 342 / 608], [125, 96.8, 1.29, .5625])
assert 100 * (1024 + 256 + 128) == 140_800 and 1024 + 100 * 384 == 39_424 and near([140_800 / 8, 39_424 / 8, 1 - 39_424 / 140_800], [17_600, 4928, .72])

# Scheduling, reservation, routing, adapters, agents.
assert (10 + 11) / 2 == 10.5 and (1 + 11) / 2 == 6 and near(60_000 + 3.09 * 5000, 75_450) and near(75_450 / 204_800, .3684)
assert rel(F * m / P / 1e9, 6.29) and near([14_000 / 8000, 11_000 / 8000, 2 * 16 / 8192], [1.75, 1.375, .0039]) and 250_000 / 8000 == 31.25

# Capacity, headroom, regions, cost.
assert rel([70e9 / .3e6, 70e9 / .3e6 / 6000, 7000 / 900, 7000 / 900 / .6], [233_333, 38.9, 7.78, 12.96])
assert rel([135_000 * 2 * math.pi / 1440, 5890 / 300_000], [589, .0196])
phi = lambda x: .5 * (1 + math.erf(x / math.sqrt(2)))
assert near([1 - phi(math.log(1.1) / .05), math.log(1.1)], [.0283, .0953]) and near([3 / 2, 3 * .75 / 2, 3 * (2 / 3) / 2], [1.5, 1.125, 1])
assert rel([12 / 10.8, 16 / (14_800 * .0036), 16 / (73_700 * .0036)], [1.11, .30, .0603])

# Incidents and designs.
assert rel([128 / .0166, 128 / .0158, 2 / ((128 / .0158) / (128 / .0166)) - 1], [7711, 8101, .904])
wait = lambda rate, s: 1000 * s * rate * s / (2 * (1 - rate * s))
assert rel([wait(23, .041), wait(24, .041), wait(24, .041) / wait(23, .041), 1 / .041], [339, 1261, 3.72, 24.4])
assert rel([60 * 2000 * m / 1e9, 60 * 2000 * m / BW * 1000, 60 / .019, 16_000 / 8000], [47.2, 3.52, 3158, 2])
assert (97 + 125) * 4 == 888 and rel([888 * 1.25, 888 * 1.25 * 1.5, 888 * 1.25 * 1.125], [1110, 1665, 1249])
assert rel([1e7 / 86_400, 4e7 / 86_400, 463 * 200 / 30, 20e9 / 2 ** 30], [115.7, 463, 3087, 18.63])
assert 2 * 32 * 8 * 128 * 2 == 128 * 1024 and 48 * 1024 * 1024 // 128 == 393_216 and 393_216 // 4608 == 85
assert 4096 * 128 // 1024 == 512 and rel(512 * 2 ** 20 / 25e9 * 1000, 21.5)

# Questions.
assert rel([spec(.9, 4, 0), spec(.6, 4, 0), spec(.9, 4, .1), spec(.6, 4, .1)], [4.1, 2.31, 2.93, 1.65]) and 32 / .1 == 320
assert rel([2000 / 320 / 7, 2000 / 320 / 9, 14.925 / .8, 14.925 / 2 / .8], [.893, .694, 18.7, 9.3])
assert rel([128_000 * m / 1e9, 128_000 / 8000], [50.3, 16]) and 1000 * sum(range(1, 41)) == 820_000 and near(.05 + .95 * .1, .145)

# Exercises 89.1 to 89.30.
assert 2 * 80 * 8 * 128 == 163_840 and rel([32_000 * 163_840 / 1e9, (1 - .7 ** 6) / .3, 140 / 10.05, 20_000 * m / 1e8], [5.24, 2.94, 13.9, 78.6])
assert rel([1e15 * 131_072 / 6e10 / 1e9, 25 / 8], [2.18, 3.125]) and near([.2 + .6 + 299 * .03], [9.77])
assert 2 * 40 * 10 * 64 * 2 == 102_400 and 24e9 / 102_400 == 234_375 and near([(2 + 6 + 14) / 3, (8 + 10 + 14) / 3], [7.3333, 10.6667])
assert 10 + .1 * 150 == 25 and near(150 / .025, 6000) and math.ceil(32_001 / 16) == 2001 and 99 * 16 + 15 == 1599
assert int(400e9 // (12 * 2 ** 30)) == 31 and 400 // 12 == 33 and near([.8 * 4 / 6, (1 - .8 * 4 / 6) * 125, (1 - .4 * 4 / 6) * 125], [.5333, 58.333, 91.667])
assert near([1 + .7 + .49 + .343, 2.533 / 1.45], [2.533, 1.7469]) and sum(.32 ** j for j in range(4)) > 1.45 > sum(.31 ** j for j in range(4))
assert rel([500 / 80 / .75, 500 / 80 / 9], [8.33, .694]) and near([wait(r, .05) for r in (10, 16, 19, 9.5)], [25, 100, 475, 22.619], .01)
assert near([4 * .9 / 3, 2 * .9], [1.2, 1.8]) and 20 * 480 + 400 == 10_000 and 20 * 100 - 400 == 1600
assert [100 // 12, 200 // 12, 100 // 6, 200 // 6, 125 // 12] == [8, 16, 16, 33, 10]
step = lambda B: 15 + .25 * B
assert step(12) == 18 and rel([12 / .018, 60 / .030, 30 / .0225], [667, 2000, 1333]) and 12 / .4 == 30
tasks = 100_000 / 1200; calls = 25 * tasks
assert rel([tasks, calls, calls * 3000 / 1e6, calls * 400, calls * 3000 / 1e4, calls * 400 / 3000], [83.3, 2083, 6.25, 833_333, 625, 277.8])
assert rel([(625 + 278) / .7, tasks * 300, tasks * 300 * 30_000 / 1e6, 7.5e8 / 254_313], [1290, 25_000, 750, 2949])
# Later additions: queues, batching tables, acceptance rule, quantization, parallel steps, scaling.
pk = lambda lam, probs, times: lam * sum(p * t * t for p, t in zip(probs, times)) / (2 * (1 - lam * sum(p * t for p, t in zip(probs, times))))
assert near([r / (2 * (1 - r)) for r in (.5, .8, .9, .98)], [.5, 2, 4.5, 24.5]) and rel([pk(.7 / .29, (.9, .1), (.1, 2)), pk(.7 / .29, (1,), (.29,))], [1.645, .338])
def batching(need, places):
    static = sum(max(need[i:i + places]) for i in range(0, len(need), places)); wait, run, steps = list(need), [], 0
    while wait or run:
        while wait and len(run) < places: run.append(wait.pop(0))
        run = [x - 1 for x in run if x > 1]; steps += 1
    return static, steps
assert batching([4, 1, 2, 1], 2) == (6, 4) and batching([5, 2, 2, 3, 1], 3) == (8, 5)
def accept(q, p):
    q, p = np.array(q), np.array(p); keep = np.minimum(q, p); rest = np.maximum(0, p - q)
    return keep.sum(), keep + (1 - keep.sum()) * rest / rest.sum()
for q_, p_, a_ in (((.7, .3), (.5, .5), .8), ((.6, .3, .1), (.4, .4, .2), .8)): r_ = accept(q_, p_); assert near(r_[0], a_) and near(r_[1], p_)
w_ = np.array([.8, -.3, .05, -.62]); s_ = .8 / 7; z_ = np.round(w_ / s_); assert list(z_) == [7, -3, 0, -5] and near(z_ * s_, [.8, -.343, 0, -.571])
assert rel([14.925 + 192 * .02, 14.925 / 2 + 192 * .03, 18.765 / 13.222, 2 * 13.222 / 18.765], [18.77, 13.22, 1.42, 1.41]) and 2 * 37 == 74
assert 30 * 600 == 18_000 and 18_000 / 30 / 60 == 10 and rel([pk(3, (.95, .05), (.05, 3)), pk(2.85, (1,), (.05,)), pk(.15, (1,), (3,))], [1.665, .00415, 1.227])
assert near([20 + .12 * 10, 10 + .12 * 20, 5 + .12 * 30], [21.2, 12.4, 8.6]) and near([2 * 21.2, 4 * 12.4, 8 * 8.6], [42.4, 49.6, 68.8])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Inference admission and queues

**Fundamentals.** One worker can complete 50 equal requests per second. Requests arrive at 60 per second continuously. What is the average backlog increase if all requests are admitted?

**Follow-up.** An LLM worker sees short and long requests with variable token counts. Give a more robust admission policy than a fixed count of in-flight requests.

### Worked solutions

**Fundamentals.** Every second 60 requests arrive and 50 are finished. So the line grows by 10 per second, 600 per minute. After one minute a new request waits $600/50=12$ s. The line never becomes shorter by itself. Only fewer arrivals or more capacity help.

**Follow-up.** A fixed number of requests is a bad measure, because one request can cost a thousand times as much as another. Count three things: the prompt tokens that still wait for prefill, the output tokens that are expected, and the cache memory that is reserved. From the first two follows an estimate of the delay. Admit a request if this delay is below its limit and the memory is enough. The estimate needs a declared maximal output length.

Then test the rule by groups of length. If only long requests are refused or late, the rule is unfair to them, and they need their own limits.

## Further reading

Gyeong-In Yu et al., "Orca: a distributed serving system for transformer-based generative models" (OSDI 2022). Woosuk Kwon et al., "Efficient memory management for large language model serving with PagedAttention" (SOSP 2023). Amey Agrawal et al., "Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve" (OSDI 2024), on chunked prefill. Yinmin Zhong et al., "DistServe" (OSDI 2024); Pratyush Patel et al., "Splitwise" (ISCA 2024); Ruoyu Qin et al., "Mooncake" (2024). Lianmin Zheng et al., "SGLang: efficient execution of structured language model programs" (2024). Yaniv Leviathan, Matan Kalman and Yossi Matias, "Fast inference from transformers via speculative decoding" (ICML 2023); Tianle Cai et al., "Medusa" (2024). Reiner Pope et al., "Efficiently scaling transformer inference" (MLSys 2023). Chapter 44 derives the performance model, Chapter 42 parallelism, and Chapter 45 quantization.

*Added for the theory sections (November 2026):* Sheng et al., "Fairness in serving large language models" (OSDI 2024, arXiv:2401.00588); Zheng et al., "SGLang" (2023, arXiv:2312.07104); Qin et al., "Mooncake" (2024, arXiv:2407.00079); Sun et al., "Llumnix" (OSDI 2024, arXiv:2406.03243); Sheng et al., "S-LoRA" (2023, arXiv:2311.03285); Chen et al., "Punica" (2023, arXiv:2310.18547); Fu et al., "ServerlessLLM" (OSDI 2024, arXiv:2401.14351); Miao et al., "SpotServe" (2023, arXiv:2311.15566); Liu et al., "Andes" (2024, arXiv:2404.16283); Stojkovic et al., "DynamoLLM" (2024, arXiv:2408.00741); DeepSeek-AI, "DeepSeek-V3 technical report" (2024, arXiv:2412.19437); Demers, Keshav and Shenker, "Analysis and simulation of a fair queueing algorithm" (SIGCOMM 1989).

**Primary course material (Appendix E).** [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02); [D04: CMU 10-414/714 Deep Learning Systems: Algorithms and Implementation, Fall 2026 slides](source:D04); [D05: MIT 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2024 slides](source:D05); [D11: Large-model inference and serving systems](source:D11).

*Added in December 2026.* Documentation: [vLLM, optimization and tuning](https://docs.vllm.ai/en/latest/configuration/optimization.html) and [vLLM, prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/); [NVIDIA Dynamo, overall architecture](https://docs.nvidia.com/dynamo/latest/design-docs/overall-architecture). On caches shared between users: Gu et al., [Auditing prompt caching in language model APIs](https://arxiv.org/abs/2502.07776) (2025). On agents: [Continuum](https://arxiv.org/abs/2511.02230) (2025). On equal answers for equal prompts: He and Thinking Machines Lab, “Defeating nondeterminism in LLM inference” (2025), read through [a summary by Simon Willison](https://simonwillison.net/2025/Sep/11/defeating-nondeterminism) and other reports. The numbers of DeepSeek's service come from [a report about its inference system overview](https://www.analyticsvidhya.com/blog/2025/03/deepseek-inference-system-overview/) (2025), not from the original page. Except for the vLLM tuning page, these sources were read as abstracts and search extracts. The questions marked as reported come from PracHub ([batches of 100 ms](https://prachub.com/interview-questions/design-a-batched-llm-inference-service-assuming-each-batch-takes-100-ms), [automatic scaling](https://prachub.com/interview-questions/design-an-autoscaling-llm-inference-serving-system)) and [a candidate account on FastPrep](https://www.fastprep.io/experience/crusoe-inference-engineer-interview-experience-1-experience-1zzcc1e6j2). We could not verify them. Parts of the text come from the chapter “Large-Model Inference” of the first edition of this handbook.

