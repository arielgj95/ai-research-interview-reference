# Serving, inference architecture, and deployment

An inference request arrives while a new model is rolling out. One copy of the service is warm, another is still loading the model, and a third is answering requests with the previous version. The load balancer must decide where new requests can go. The service must also decide what to do with requests already in progress.

Training ends with a file of numbers. **Serving** is everything that turns this file into answers for users: running the model, on enough machines, fast enough, at an acceptable price, and without interruption when a machine fails or a new version arrives. **Inference** means computing the model's output for one input.

This chapter follows a request through the system. It begins with the question of when predictions should be computed at all. It then looks inside one model server, multiplies that server to carry the traffic, protects it against failures, and replaces the model without harming users. The last part covers many models on one fleet, tests, and complete interview answers.

A few words are used throughout. A **replica** is one running copy of the service that can answer any request by itself. A **fleet** is all replicas together. **QPS** means requests per second. **p99 latency** is the time within which 99% of the requests are answered. A **latency target** is a promise such as "p99 below 100 ms". Chapter 69 explains these terms and the estimates built on them.

## Serving modes

The first decision is when the prediction is computed. There are five common answers.

| Mode | When it computes | Typical delay | Example |
|---|---|---|---|
| **Batch** | On a schedule, for a known list of inputs; the results are stored | Hours | Tomorrow's email recommendations |
| **Online**, or synchronous | When the request arrives, while the caller waits | Milliseconds | Ranking a search page |
| **Asynchronous** | After the request has been accepted; the caller gets the result later | Seconds to minutes | Transcribing an uploaded video |
| **Streaming**, or nearline | Whenever an event arrives, without a waiting user | Seconds | Updating the fraud risk of an account |
| **On-device** | On the user's phone, car or robot | Milliseconds, no network | Unlocking a phone with a face |

In batch mode, the online part of the system only looks up a stored result by a key. This is fast and simple. In online mode, the model itself is part of the request path and must meet the latency target at the busiest moment of the day.

In asynchronous mode, the server puts the job into a queue and immediately returns a job number. The caller asks for the result later, or the server calls back when it is ready. The queue absorbs bursts, because nobody is waiting with an open connection. On-device inference removes the network and keeps the data on the device, but memory, battery and updates become the limits (Chapter 87).

### Batch or online: a calculation

A shop has 100 million registered users. On a normal day 8 million of them visit, and each visit asks for recommendations 5 times. This makes 40 million requests per day.

Suppose a million predictions cost 0.50 euros in batch and 2.00 euros online. These prices are assumptions, but the direction is typical. A batch job keeps its machines fully busy and can use cheap spare capacity at night. An online fleet is built for the peak and is partly idle for the rest of the day.

| Plan | Predictions per day | Cost per day |
|---|---|---|
| Batch for every registered user | 100 million | 50 euros |
| Online for every request | 40 million | 80 euros |
| Batch only for users seen in the last 30 days | 25 million | 12.50 euros |

Batch costs less per prediction, but it also computes predictions that nobody will read. In the first plan, 92 of 100 million are wasted. To compare in general, let $U$ be the number of inputs that batch must cover and $Q$ the number of requests. Batch costs $c_bU$ and online costs $c_oQ$, where $c_b$ and $c_o$ are the prices per prediction. Batch is cheaper when

```math
c_bU< c_oQ\quad\Longleftrightarrow\quad \frac QU>\frac{c_b}{c_o}.
```

Here $c_b/c_o=0.25$, and there are $Q/U=40/100=0.4$ requests for each covered user. So batch wins, even with the waste. With 20 million requests the ratio would be 0.2 and online would win.

Cost is only one part of the decision. Three other questions often settle it before any price is compared.

*Can the inputs be listed in advance?* Users and products can be listed. Search queries, photos and chat messages cannot. If they cannot, batch is impossible, except for the most frequent ones.

*How quickly does a prediction become wrong?* A batch prediction is as old as the last run. A customer who has just bought a tent should not see tents all day. For a daily email, one day is fine.

*What happens to somebody who is not in the table?* A user who registered an hour ago has no stored result. Every batch system needs a fallback for a missing key, for example the most popular items.

**The usual answer is a mixture.** Compute the slow and stable part in advance, and only the part that depends on this moment online. A recommender computes the vectors of all products every night, updates a list of the user's last clicks within seconds, and lets a small online model combine both when the page is opened. In the third plan of the table, the users seen recently receive batch results, and the others get an online prediction if they appear.

### Making a batch job reliable

A batch job looks easy, so it is often designed badly. Suppose 25 million predictions must be ready in 2 hours, and one worker makes 2,000 per second. The work is $25{,}000{,}000/2{,}000=12{,}500$ worker-seconds. Two hours are 7,200 seconds, so $12{,}500/7{,}200\approx1.74$ workers are needed, which means at least 2. With 4 workers the job takes 52 minutes and leaves time to repeat work after a failure.

Four rules make such a job safe. First, cut the input into many small parts, for example 1,000 parts of 25,000 users. If a worker dies, only its current part is repeated. Second, make each part **idempotent**: running it twice must leave the same result as running it once. Writing to a file whose name is fixed by the part number does this; appending rows to a table does not. Third, check the complete output before using it: the number of rows, the share of missing values, the distribution of the scores. Fourth, publish everything at once. Write the new results under a new version name and then change one pointer from the old version to the new one. Users never see half of today's results mixed with half of yesterday's, and going back means changing the pointer again.

## Anatomy of a model server

Now consider an online request. Inside the serving process it passes through several stages. The times are an example for a ranking model.

| Stage | What happens | Example time |
|---|---|---|
| Parsing and validation | Read the request, reject malformed input | 1 ms |
| **Feature assembly** | Fetch stored features, compute the ones that depend on this request (Chapter 73) | 40 ms |
| **Preprocessing** | Scale numbers, split text into tokens, decode images | 6 ms |
| Waiting for a **batch** | Requests are collected and computed together | 4 ms |
| Model computation | The network or tree ensemble runs | 8 ms |
| **Postprocessing** | Calibrate, apply thresholds and business rules, format the answer | 1 ms |

The total is 60 ms, and the model needs only 8 of them. Making the model twice as fast saves 4 ms, or 7%. Making the feature lookup twice as fast saves 20 ms, or 33%. This is why the first step of every optimization is to measure each stage. An engineer who starts by changing the model often works on the wrong part.

Preprocessing has a second danger. It must do exactly the same as in training. If training resized images with one method and the server uses another, no error appears, but the predictions become worse. Use the same code in both places when you can.

### From a trained model to a running service

Interviewers sometimes begin with a basic question: "You have a trained PyTorch model. How do you put it into production?" The steps are the following.

First save the learned numbers and the information needed to rebuild the model. A Python pickle file can execute code when it is loaded, so never load one from an untrusted source. Formats such as safetensors hold only numbers. Optionally **export** the model to a graph format such as ONNX. The graph describes the operations without needing the training code, and a specialized program, the **runtime**, executes it. After every conversion, compare the outputs of both versions on a few thousand real inputs, because a conversion can change results slightly or fail for some shapes.

Next write a small service around it. It loads the model once at the start, not once per request. It offers an interface, for example HTTP with JSON, or gRPC, which sends compact binary messages and is quicker for large feature vectors. Pack the service with its exact libraries into a **container**, an image that runs in the same way on every machine. An **orchestrator** such as Kubernetes starts the wanted number of containers, restarts broken ones and moves them away from failed machines. In front of them stands a load balancer. The rest of this chapter is about doing each of these steps well.

### Dynamic batching, by hand

An accelerator such as a GPU computes many inputs together almost as quickly as one. **Batching** uses this. **Static batching** waits until a fixed number of requests has arrived. At night, a request could then wait forever. **Dynamic batching** starts when the batch is full or when the first request in it has waited for a fixed time, whichever happens first.

Suppose a batch of $b$ requests takes $4+b$ milliseconds: 4 ms of fixed cost and 1 ms for each request. Up to four requests fit, and the longest wait is 5 ms. Requests arrive at the times 0, 1, 2, 3, 20 and 23 ms.

At time 3 the first batch is full. It runs for 8 ms and ends at 11. At time 20 a new request arrives and could wait until 25. The one from time 23 joins it. The batch starts at 25, runs for 6 ms and ends at 31. Compare this with serving one request after another, 5 ms each:

| Arrival | Ends, batched | Latency, batched | Ends, one by one | Latency, one by one |
|---|---|---|---|---|
| 0 | 11 | 11 | 5 | 5 |
| 1 | 11 | 10 | 10 | 9 |
| 2 | 11 | 9 | 15 | 13 |
| 3 | 11 | 8 | 20 | 17 |
| 20 | 31 | 11 | 25 | 5 |
| 23 | 31 | 8 | 30 | 7 |

Batching improves the worst case during the burst, from 17 to 11 ms. For the lonely request at time 20 it makes things worse, from 5 to 11 ms. This is the whole trade: batching helps when requests compete, and it costs waiting time when they do not.

**How large must the batches be?** Let a batch take $a+cb$ milliseconds, where $a$ is the fixed cost and $c$ the cost per request. The server completes $b/(a+cb)$ requests per millisecond. To keep up with $\lambda$ arrivals per millisecond, it needs

```math
\frac{b}{a+cb}\ge\lambda .
```

Multiply by the positive denominator: $b\ge\lambda a+\lambda cb$. Bring both terms with $b$ to the left: $b(1-\lambda c)\ge\lambda a$. If $\lambda c< 1$, divide:

```math
b\ge\frac{\lambda a}{1-\lambda c}.
```

With $a=4$, $c=1$ and 400 requests per second, so $\lambda=0.4$ per millisecond, this gives $b\ge1.6/0.6\approx2.67$. An average batch of 3 is enough and one of 2 is not. If $\lambda c\ge1$, no batch size helps: the cost per request alone uses all the time, and more replicas are needed. Here that limit is 1,000 requests per second.

These are averages. Random bursts still form queues, and waiting grows sharply as the load approaches the capacity (Chapter 69). At 105% load, the queue never stops growing, and after some time every request arrives too late. This is called **queueing collapse**. The cure is to refuse some requests early, as described below under load shedding.

### CPU or GPU

A CPU serves small models well: linear models, decision trees and small networks. It needs no batches, and one more machine is easy to add. A GPU is worth its price only when there is enough parallel work to keep it busy. A calculation shows the difference. Suppose a CPU machine costs 0.40 euros per hour and answers 100 requests per second. A GPU machine costs 2.50 euros and answers 2,500 with full batches.

At 50 requests per second, one CPU machine is enough, and the GPU would cost six times as much while standing idle for 98% of the time. At 2,000 requests per second we need 20 CPU machines for 8 euros or one GPU for 2.50. The costs are equal at $2.50/0.40=6.25$ CPU machines, which is about 625 requests per second. Below this the CPU is cheaper, above it the GPU is. For a real decision, measure both at the latency target and add the spare replicas.

Many services are **hybrid**. CPUs do the parsing, the feature lookups and the tokenization, and the GPU does only the large matrix computations. Each copy between the two takes time, so it is better to move the data once than to go back and forth. If the fleet contains several generations of GPUs, the load balancer must know that a new one can take more requests than an old one.

### Making the same model faster

Some techniques leave the function of the model unchanged. A **graph compiler** (TensorRT, XLA, `torch.compile`) reads the whole computation and merges small steps into larger ones. Then fewer intermediate results are written to memory. A GPU program is a sequence of small jobs, called kernels, and the CPU has to start each of them. **CUDA graphs** record the sequence once and replay it with a single start. This helps when the kernels are so short that starting them takes most of the time.

A compiled program usually fits only one shape of input. If every sentence length caused a new compilation, the server would stop for seconds again and again. **Shape bucketing** avoids this. The inputs are filled up, or **padded**, to one of a few fixed lengths, such as 64, 128, 256 and 512. A text of 70 tokens uses the program for 128. The price is that 58 of 128 positions, 45%, are computed for nothing. More buckets waste less and need more compiled programs. The laboratory measures this trade.

In many servers the hidden cost is not on the GPU at all. Converting a long list of features to JSON, slow Python code and pauses while Python cleans up memory are frequent reasons for a slow p99. One Python process also executes only one thread of Python code at a time in the standard version. Servers therefore often run several processes. Each one may hold its own copy of the model, so four processes with a 3 GB model need 12 GB.

**Quantization** stores and computes numbers with fewer bits (Chapter 45). A small example shows the idea. Three weights are 0.52, −1.27 and 0.03. An 8-bit integer can hold the values from −127 to 127, so choose the **scale** $1.27/127=0.01$. Divide by the scale and round: 52, −127 and 3. To use the weights, multiply by the scale again. Each weight now takes one byte instead of two or four, and the rounding error is at most half the scale, 0.005.

This error is small for large weights and large for tiny ones. Suppose another output channel of the same layer has weights no larger than 0.04. With the common scale 0.01, its weight 0.032 becomes 3 and is read back as 0.030, an error of 6%. With its own scale $0.04/127\approx0.000315$ it becomes 102, is read back as 0.03213, and the error is 0.4%. This is why **per-channel** scales are more accurate than one **per-tensor** scale.

There are two further choices.

| Choice | Options | Meaning |
|---|---|---|
| What is quantized | **Weight-only** | Weights are stored in 8 or 4 bits and converted back during the computation. Fewer bytes are read from memory |
| | **Weights and activations** | The multiplication itself uses small numbers, if the hardware can do this |
| When | **Post-training quantization** | Scales are chosen after training, with some sample data |
| | **Quantization-aware training** | Training already simulates the rounding, which costs more and is more accurate at very few bits |

Quantization does not always make a model faster. A model with 7 billion weights takes 14 GB with 2 bytes each and 7 GB with 1 byte. If generating a token means reading all weights once, and the memory delivers 1,000 GB per second, reading takes 14 ms or 7 ms. When reading is the slowest part, the speed almost doubles. When the arithmetic or the feature lookup is the slowest part, weight-only quantization saves nothing, and the conversion back costs a little. So measure the speed on the real hardware, and measure the quality on real data, also for rare groups of inputs.

## Scaling

### How many replicas

A model server that remembers nothing between requests is **stateless**: any replica can answer any request. Then capacity grows by adding identical replicas behind a load balancer. Three numbers give the size of the fleet:

```math
N=\left\lceil\frac{Q}{q\thinspace u}\right\rceil+N_f .
```

Here $Q$ is the peak traffic in requests per second. The number $q$ is what one replica sustains while meeting the latency target, measured with realistic requests. The factor $u$, below 1, is the share of $q$ that we plan to use. $N_f$ is the number of extra replicas for failures, and the brackets mean rounding up.

*Example.* The peak is 12,000 requests per second, one replica sustains 250, and we plan with $u=0.6$. Then $12{,}000/(250\times0.6)=80$ replicas are needed. They stand in three **zones**, separate buildings with separate power. If one zone fails, the other two must carry everything, so each zone needs 40 replicas. The total is 120, and $N_f=40$. The same calculation covers a deployment during which some replicas are restarting, as long as not both happen at once.

### Load balancing

**Round robin** gives the requests to the replicas in turn. This is fair only if all requests cost the same. Take two replicas and four requests that arrive together with the costs 10, 1, 10 and 1. Round robin sends both long ones to the first replica, which gets 20 units of work, and both short ones to the second, which gets 2.

Model requests do differ. Scoring 1,000 candidates costs far more than scoring 100. So the load balancer should look at the actual load. **Least outstanding requests** chooses the replica with the fewest unfinished requests. **Power of two choices** picks two replicas at random and takes the less busy one. This is nearly as good and does not need a complete view of the fleet (Chapter 69).

**Sticky routing** always sends the same user to the same replica. That replica can keep something useful in memory, such as the user's data or the already processed beginning of a conversation (Chapter 89). The price is a less even load, and the memory is lost when the replica fails. Hold it as a copy, never as the only place where something is stored.

### Autoscaling

Traffic changes during the day, so the number of replicas should change too. **Reactive** autoscaling measures the present load and corrects the number. A common rule, used by Kubernetes, is

```math
\text{new number}=\left\lceil\text{present number}\times\frac{\text{measured value}}{\text{target value}}\right\rceil .
```

With 10 replicas at 90% utilization and a target of 60%, it asks for $10\times0.9/0.6=15$ replicas. The same traffic then gives $10\times0.9/15=60$%.

What should be measured? CPU utilization says little about a model on a GPU. GPU utilization tells only that some work was running, not whether requests are waiting. The number of waiting requests and the latency show overload directly.

**The difficulty is the starting time.** A new replica must get a machine, download the model, load it into memory, compile it, and **warm up**: it runs some typical requests so that all programs and caches are ready before real users arrive. For a large model this can take minutes. Suppose the fleet handles 1,000 requests per second, the traffic jumps to 1,500, and new replicas need 5 minutes. During these 300 seconds, 500 requests per second are left over. The queue grows to 150,000 requests, and the last of them would wait 150 seconds. Even if the capacity then doubles to 2,000 per second, only 500 per second are free to empty the queue, and this takes another 5 minutes. For ten minutes nobody would be served in time. It is much better to refuse one third of the requests at once and serve the other two thirds quickly.

**Predictive** autoscaling avoids the gap when the rise can be foreseen, such as every morning or before a football match. It starts replicas for the load that is expected when they will be ready.

A controller that reacts to every small change will **oscillate**. It adds replicas, the load per replica falls, it removes them, and the load rises again. Two rules calm it. **Hysteresis** uses different limits for the two directions, for example add above 70% and remove below 45%. A **cooldown** allows the next change only after some minutes. Scaling up should be quick, and scaling down slow, because too few replicas hurt users and too many cost only money.

Two more terms are useful. **Scale-out** means more replicas, and it raises the throughput. **Scale-up** means larger machines, and it is needed when the model does not fit into a small one. Cheap machines that the provider may take back at any time are suitable for work that can be interrupted, such as batch jobs, but not for the last replicas of an interactive service.

**How much headroom does an autoscaler need?** This can be calculated. Use these symbols:

| Symbol | Meaning |
|---|---|
| $\lambda(t)$ | Traffic at time $t$, in requests per second |
| $D$ | **Provisioning delay**: time from the decision to a ready replica |
| $u$ | Target utilization, between 0 and 1 |
| $r$ | How fast the traffic grows, in requests per second per minute |
| $\rho(t)$ | The utilization that is really reached |

At time $t$ the fleet has the size that was ordered $D$ minutes earlier, when the traffic was $\lambda(t-D)$. The autoscaler ordered a capacity of $\lambda(t-D)/u$, so that this earlier traffic would use the share $u$. The present traffic is larger. Utilization is traffic divided by capacity:

```math
\rho(t)=\frac{\lambda(t)}{\lambda(t-D)/u}=u\thinspace\frac{\lambda(t)}{\lambda(t-D)} .
```

If the traffic grows steadily, it has gained $rD$ in the meantime: $\lambda(t)=\lambda(t-D)+rD$. Therefore

```math
\rho(t)=u\Big(1+\frac{rD}{\lambda(t-D)}\Big).
```

The fleet is not overloaded as long as $\rho(t)\le1$. Write $\lambda_0$ for the traffic at the moment of the decision. The condition becomes

```math
u\le\frac{\lambda_0}{\lambda_0+rD} .
```

In words: the target may be at most the old load divided by the load one delay later. If the traffic can grow by 40% during the delay, the target must be below $1/1.4\approx0.71$. Rounding up to whole replicas helps a little, and random bursts hurt, so choose a somewhat lower value.

The formula also shows what a faster start is worth. Take $\lambda_0=1{,}000$ and $r=40$ per minute. With a delay of 10 minutes the target must be below $1000/1400\approx0.71$. With 5 minutes it may be $1000/1200\approx0.83$. The faster start saves about one seventh of the replicas. Predictive scaling changes the formula in another way: it replaces the old traffic by a forecast of the traffic at time $t$, so that only the error of the forecast needs headroom. A cooldown before scaling up has the opposite effect, because it makes $D$ longer.

The laboratory lets the traffic rise from 1,000 to 3,400 requests per second, by 40 per minute, with 100 requests per second per replica.

| Target $u$ | Delay | Highest utilization, simulated | Predicted | Minutes above 100% |
|---|---|---|---|---|
| 0.6 | 5 min | 0.71 | 0.72 | 0 |
| 0.8 | 5 min | 0.95 | 0.96 | 0 |
| 0.8 | 10 min | 1.11 | 1.12 | 14 |
| 0.9 | 5 min | 1.07 | 1.08 | 8 |

The simulated values are slightly lower because the number of replicas is rounded up.

```python
import numpy as np, math
# Autoscaling with a provisioning delay. Traffic ramps linearly; every minute the scaler sets the replica count
# for the current load at target utilization u, but new replicas serve only D minutes later.
# Utilization at time t is about u * lambda(t) / lambda(t - D) = u (1 + r D / lambda(t - D)) during a ramp of slope r.
cap = 100.0                                                      # requests/s per replica
minutes = np.arange(0, 120)
lam = np.where(minutes < 30, 1000.0, np.minimum(1000.0 + 40.0 * (minutes - 30), 3400.0))   # ramp of 40 req/s per minute
for u, D in [(0.6, 5), (0.8, 5), (0.8, 10), (0.9, 5)]:
    want = np.ceil(lam / (cap * u))
    have = np.concatenate([np.full(D, want[0]), want[:-D]])     # decisions take D minutes to take effect
    util = lam / (have * cap)
    pred = (u * lam[D:] / lam[:-D]).max()
    print(f"target u={u:.1f}, delay {D:2d} min: peak utilization {util.max():.2f} (predicted {pred:.2f}), "
          f"minutes above 100% {int((util > 1).sum())}")
```

### When the model does not fit on one device

A large model can be divided among several devices, which then form one replica together.

With **tensor parallelism**, each layer is divided. All devices work on the same layer at the same time and exchange partial results within every layer. If a layer stack takes 40 ms on one device, four devices might need $40/4=10$ ms plus 3 ms for the exchange. Latency falls, but the connection between the devices must be very fast, so they should sit in one machine.

With **pipeline parallelism**, each device holds some of the layers, as in an assembly line. Four stages of 10 ms still need 40 ms for one request, plus the transfers. But a new request can enter every 10 ms, so the throughput is four times higher. Little data moves between the stages.

A replica made of several devices fails if any one of them fails. If each device works 99.9% of the time, independently of the others, eight devices all work $0.999^8\approx99.2$% of the time. The failure plan must therefore count whole replicas. As a rule, use the smallest group into which the model and its working memory fit, and then add replicas. Use larger groups if a single request would otherwise be too slow (Chapter 89).

## Caching

A cache keeps a result so that it need not be computed again (Chapter 70). Different things can be stored.

| What is cached | Useful when | Example |
|---|---|---|
| **Predictions** | The same input returns, and the answer changes slowly | Results of a popular search for visitors who are not logged in |
| **Features** | The answer is always different but parts of the input repeat | Data of a popular product |
| **Embeddings** | An expensive network depends on only one side | Vectors of all products, computed once |

Suppose a hit takes 2 ms, a miss 50 ms, and 60% of the requests are hits. The mean latency is $0.6\times2+0.4\times50=21.2$ ms, and the model sees only 40% of the traffic. The p99 does not improve at all, because far more than 1% of the requests still miss.

The saving has a dangerous side. If the fleet is sized for 40% of the traffic and the cache is emptied, for example by a restart, the load becomes $1/0.4=2.5$ times as high within seconds. Keep enough reserve, warm the cache slowly, or be ready to refuse requests.

**The key must contain everything that can change the answer.** This includes the version of the model and of the features, the language, and the user or customer if the result depends on them. A missing model version returns old predictions after a release. A missing customer number can show one customer's data to another. Each entry also needs a **time to live**, after which it is discarded, chosen by how long the answer stays true. Sometimes time is not a good enough rule. When a customer buys a tent, the stored recommendations are wrong at once, even if they are only a minute old. Then the event itself should delete or refresh the entry. This is called **event-driven invalidation**. It keeps the results fresher, but every place that changes the data must send the event, and a lost event leaves a wrong entry. So keep a time to live as a second protection.

**Request coalescing** handles many identical requests at the same moment. A popular entry expires, and 500 requests ask for it within the 50 ms that the computation needs. Without protection, the model computes the same answer 500 times. With coalescing, the first request computes and the other 499 wait for its result.

Personalized results are hard to cache, because each user's input is different. Cache the parts that do not depend on the user, and compute the personal part live.

## Resilience

Some part of a large system is always broken. The aim is that a fault makes the answers slightly worse and does not stop them. Chapter 70 explains the general patterns. Here is what they mean for a model service.

**Pass on the deadline.** The user's request may take 100 ms in total. After the gateway and the feature lookup, 65 ms remain. The ranker should receive this number together with the request. If only 20 ms were left and the ranking takes 40, it should not start at all, but return the simple fallback. If every service uses its own fixed limit instead, machines work on answers for which nobody is waiting any longer.

**Limit retries.** Repeating a failed call helps against a rare, short fault. During overload it makes things worse. If three layers of services each try three times, one user request can cause $3^3=27$ calls at the bottom, exactly when that service is weakest. Retry in one layer only, wait a random and growing time in between, and set a budget, such as "retries may add at most 10% to the traffic".

**Hedged requests** fight rare slow answers. If the first replica has not answered after the p95 time, ask a second one and take the first answer. This adds about 5% more requests. It is allowed only if asking twice does no harm.

A **circuit breaker** counts recent failures of a dependency. After too many, it stops calling and uses the fallback at once. After a pause it lets a test request through and returns to normal if that succeeds. **Bulkheads** separate resources, like the walls in a ship. Interactive requests and batch jobs get separate queues and workers, so a flood of batch work cannot stop the interactive traffic.

**Graceful degradation** means having an ordered list of simpler answers.

| Step | Used when | Quality |
|---|---|---|
| Full model with all features | Normal operation | Best |
| Full model, default values for optional features | A feature service is slow | Slightly worse |
| Smaller or older model | The full model is overloaded | Worse |
| Stored results from the last batch run | No model answers | Old |
| Most popular items, or a fixed rule | Nothing else works | Poor but useful |

Two rules belong to such a list. Test each step regularly, because a fallback that is never used will fail when it is needed. And count how many requests each step serves. A service can report 100% availability while 30% of its users receive the list of popular items.

**Load shedding** refuses requests early when there are too many. A quick "try again later" costs almost nothing, while a request that waits and then expires costs the full computation. Refuse the least important work first: batch jobs before interactive requests, and optional features before payments.

**Two health checks answer two questions.** **Liveness** asks: is the process still working? If not, restart it. **Readiness** asks: can it answer requests now, with the right model loaded and warmed up? If not, send it no traffic, but leave it running. Mixing them up is a classic mistake. If a service that needs 3 minutes to load its model fails a liveness check after 1 minute, it is restarted, loads again, and never becomes ready. A readiness check that depends on a shared database is dangerous too: when the database is slow, all replicas leave the load balancer together, and the fallbacks cannot answer either.

A **fault domain** is a group of machines that can fail together, such as a rack with one power supply or a whole zone. Spread the replicas over several. A region close to the users shortens the network path, and some laws require that data stays in a country, which is called **data residency**. Each region needs its own copy of the model, the features and the indexes. If it should also take over for another region, it needs free capacity for that traffic.

## Releasing models

Releasing a model carries two risks. The software can fail: it crashes, or it is too slow. And the software can work perfectly while the predictions are worse. A good release process looks for both kinds of fault in small steps (Figure 76.1). Each step lets the new version touch more users, and only after the step before has passed.

![Figure 76.1. Progressive release of a model bundle. Offline gates qualify the artifact; shadow traffic tests mechanics and prediction differences without user impact; a canary exposes a small fraction of users with automated comparison; the experiment measures product impact; ramp-up and rollback are configuration changes, not deployments.](../diagrams/sd-release-pipeline.pdf)

### What exactly is released

The learned weights alone do not define the behaviour. The **model registry** stores each model with its origin, its evaluation results and its approvals (Chapter 75). The unit of release is a **bundle** of all parts that must fit together: the weights, the preprocessing and tokenizer versions, the feature definitions, the index built with the matching encoder, the calibration, the thresholds and the business rules (Chapter 68).

Parts that do not fit usually produce no error. A tokenizer from another version still returns valid numbers, but they stand for other words. A new query encoder still finds nearest neighbours in an old index, but they are the wrong ones. So a bundle gets one version number and is never changed afterwards. Every answer is logged with the version that produced it.

**Moving the files takes time.** A new version with 400 GB of weights for 1,000 machines means moving 400 TB. From a central store that delivers 100 GB per second, this takes 4,000 seconds, more than an hour. If machines that already have the file pass it on, the number of copies doubles in each round, and ten rounds are enough, because $2^{10}=1{,}024$. At 10 GB per second a copy takes 40 seconds, so ten rounds take about 400 seconds. Sending the file in small pieces makes it faster still, because a machine can pass on the first piece before it has received the last. Copy the files to the machines before the release begins, so that the switch itself does not wait for them.

### Four ways to put a new version into production

| Method | Who gets the new version | Shows | Does not show | Extra capacity |
|---|---|---|---|---|
| **Shadow** | Nobody; it receives a copy of the requests | Errors, latency, different predictions | How users react | Up to double |
| **Canary** | A small share, such as 1–5% | Faults that affect real users | Small effects and rare cases | Small |
| **Blue–green** | Everybody, at one moment | Nothing in advance | – | Double during the switch |
| **Rolling** | Replica after replica is replaced | Faults, if the process stops at the first signs | Which user saw which version, unless it is logged | Very little |

**Shadow deployment** is the safest first contact with real traffic. The new model computes its answers, they are logged, and the users see only the old ones. Compare the two sets. Suppose 300 of 10,000 decisions differ. This is only 3%. But if 200 of them are among the 500 requests in Spanish, then 40% of the Spanish decisions have changed, against about 1% of the others. Look at such groups before continuing. A shadow model must not cause any side effect: it must not send an email, charge a card or write into the production cache. It also doubles the load on the feature store, so that service must be ready for it. A shadow cannot tell whether users like the new results, because they never see them.

A **canary** is named after the birds that warned miners of gas. A small share of the real users gets the new version, and its numbers are compared with those of the old one: errors, latency, the share of fallbacks, the distribution of the scores, and early business numbers. Choose the users by a hash of their identifier. Then the same user always sees the same version. For the comparison, start some fresh replicas of the old version at the same time as the canary. Otherwise a new process with empty caches is compared with an old warm one, and it looks slower for that reason alone. **Automated canary analysis** makes this comparison by a fixed rule and stops the release if something becomes clearly worse.

**Blue–green deployment** keeps two complete environments. Blue serves the users, green is prepared and tested, and then all traffic is switched at once. Going back is equally quick. A **rolling deployment** needs almost no additional machines, but for a while both versions answer. If one user must see consistent results during a visit, the routing has to take the version into account.

**The order of a full release** is: tests offline, shadow, canary, and then a randomized **A/B test**, which measures whether the product becomes better (Chapter 96). For rankings, **interleaving** mixes the results of both models into one list and counts whose results are clicked. It needs far fewer users, but it measures preference and not sales (Chapter 79). At the end the share of traffic grows step by step, often region by region. A fault that was missed then hits one region and not the world.

A canary and an A/B test look alike, because both divide the users. They ask different questions. The canary asks within minutes or hours, "Is something broken?" The A/B test asks over days or weeks, "Is it better?"

### Reading a canary by hand

After some time the old version has answered 20,000 requests with 20 errors, and the canary 20,000 with 38. Is the canary worse, or is this chance?

First assume that both have the same error rate. The best estimate uses all requests: $\bar p=58/40{,}000=0.00145$. The result of one request, failed (1) or not (0), has the variance $\bar p(1-\bar p)$. The difference between two averages of $n=20{,}000$ requests each has the standard deviation

```math
s=\sqrt{\bar p(1-\bar p)\Big(\frac1n+\frac1n\Big)}=\sqrt{0.00145\times0.99855\times\frac{2}{20{,}000}}\approx0.000381 .
```

The observed difference is $38/20{,}000-20/20{,}000=0.0009$. It is $z=0.0009/0.000381\approx2.37$ standard deviations. If both versions were equal, a value this large or larger in the bad direction would appear in about 0.9% of all canaries. This is good reason to stop and look. Chapter 4 explains such tests in detail.

**How many requests does a canary need?** Assume for a moment that the normal error rate $p_0$ is known, and we want to detect a rise to $p_1$. We alarm when the measured rate $\hat p$ is above a limit $h$. Two wishes fix the limit and the number $n$.

*Few false alarms.* If nothing is wrong, $\hat p$ varies around $p_0$ with the standard deviation $\sqrt{p_0(1-p_0)/n}$. To alarm by mistake in only 5% of the cases, put the limit 1.645 standard deviations higher, because a normal variable exceeds this value with probability 5%:

```math
h=p_0+1.645\sqrt{\frac{p_0(1-p_0)}{n}} .
```

*Few missed faults.* If the release is bad, $\hat p$ varies around $p_1$. To be above the limit in 80% of the cases, the limit must lie 0.842 standard deviations below $p_1$:

```math
h=p_1-0.842\sqrt{\frac{p_1(1-p_1)}{n}} .
```

Set the two equal, bring the terms with $n$ to one side, multiply by $\sqrt n$, and square:

```math
n=\left(\frac{1.645\sqrt{p_0(1-p_0)}+0.842\sqrt{p_1(1-p_1)}}{p_1-p_0}\right)^2 .
```

For a rise from 0.1% to 0.2%, the two roots are 0.03161 and 0.04468. The numerator is $0.0520+0.0376=0.0896$. Dividing by 0.001 gives 89.6, and the square is about 8,030. With more digits the laboratory finds 8,027 requests.

In reality the normal rate is not known but measured on a comparison group, which adds noise of its own. The number then rises to about 18,500 requests in each group, as the laboratory at the end of the chapter computes. A large service collects these in seconds, a small one in minutes or hours. The number depends on the size of the change squared: to find a change half as large, about four times as many requests are needed.

### Canary statistics and the exposure of a bad release

**Looking again and again breaks the test.** The calculation above allows one look, after $n$ requests. A real canary is watched all the time. At each look, chance has a new opportunity to cross the limit. In the laboratory, a release without any fault is tested every 1,000 requests up to 40,000, each time with a 5% limit. In the end, 29.2% of these good releases have caused an alarm at least once.

**A test made for continuous watching.** Wald's **sequential probability ratio test**, or SPRT, collects evidence request by request. It compares two statements: "the error rate is $p_0$" and "the error rate is $p_1$". Let $x_i=1$ if request $i$ failed and 0 if not. Under the statement with rate $p$, a failure has the probability $p$ and a success $1-p$. So a failure is $p_1/p_0$ times as probable under the second statement as under the first, and a success is $(1-p_1)/(1-p_0)$ times as probable. For independent requests these ratios are multiplied. Logarithms turn the product into a sum:

```math
\Lambda_n=\sum_{i=1}^n\Big[x_i\ln\frac{p_1}{p_0}+(1-x_i)\ln\frac{1-p_1}{1-p_0}\Big].
```

Only one of the two terms in the bracket is active, because $x_i$ is 1 or 0. With 0.1% and 0.2%, each failure adds $\ln2\approx0.693$ and each success subtracts about 0.0010.

After each request there are three possible decisions. Let $\alpha$ be the accepted rate of false alarms and $\beta$ the accepted rate of missed faults:

```math
\Lambda_n\ge\ln\frac{1-\beta}{\alpha}\Rightarrow\text{ stop, bad};\qquad \Lambda_n\le\ln\frac{\beta}{1-\alpha}\Rightarrow\text{ stop, good};\qquad\text{otherwise continue.}
```

For $\alpha=0.05$ and $\beta=0.2$, the limits are $\ln16\approx2.773$ and $\ln(0.2/0.95)\approx-1.558$. If no request fails, the release is accepted after about $1.558/0.0010\approx1{,}560$ requests. If five requests fail among the first 696, the sum is still above 2.773 and the release is stopped.

**Why may we look after every request?** Take any sequence of results that ends with the alarm "bad". At that moment, the ratio of its probability under $p_1$ to its probability under $p_0$ is at least $A=(1-\beta)/\alpha$. So its probability under $p_0$ is at most $1/A$ times that under $p_1$. Add this over all sequences that end with an alarm, whatever their lengths:

```math
P_0(\text{alarm})\le\frac1A\thinspace P_1(\text{alarm})\le\frac1A=\frac{\alpha}{1-\beta}.
```

The bound never used a fixed number of requests. This is why continuous watching is allowed. Here it guarantees a false alarm rate of at most $0.05/0.8=6.25$%. The same argument for the other limit bounds the missed faults by $\beta/(1-\alpha)\approx21$%. The actual rates are usually below these bounds, because the sum jumps a little past a limit and does not stop exactly on it.

The simulation gives these results:

| Test | False alarms | Bad releases found | Requests, no fault | Requests, bad release |
|---|---|---|---|---|
| Fixed number, one look | 5% (planned) | 80% (planned) | 8,027 | 8,027 |
| SPRT | 3.7% | 81.2% | 4,424 on average | 5,401 on average |

The sequential test decides earlier on average. It still has limits. It needs the value of $p_1$ in advance, and here the normal rate $p_0$ was taken as known. Methods called **always-valid** tests allow continuous comparison of two groups without fixing the size of the effect (Johari et al., 2015; Chapter 96). Requests of the same user are also not independent, so treat the calculated error rates as approximate.

**What the size of a canary changes.** A smaller canary harms fewer users, but not for the reason most people expect. Suppose the test needs $n$ requests on the new version to detect the fault. This number does not depend on the share $f$ of the traffic. A small share only takes longer to collect them. With a total traffic of $\lambda$ requests per minute, the canary receives $f\lambda$ per minute and needs $n/(f\lambda)$ minutes.

After that, the bad version continues to run. It takes $L$ minutes until the monitoring reports the problem and somebody reacts, and $R$ minutes to go back to the old version. In this time it answers another $f\lambda(L+R)$ requests. Together:

```math
\text{bad answers}\approx n+f\lambda\thinspace(L+R),\qquad \text{time}\approx\frac{n}{f\lambda}+L+R .
```

The share $f$ limits only the second part of the damage. For $\lambda=10{,}000$ requests per minute, $L=10$ and $R=5$, with the $n\approx5{,}400$ requests of the sequential test:

| Share $f$ | Requests answered by the bad version | Minutes until it is gone |
|---|---|---|
| 100% | 155,401 | 15.5 |
| 25% | 42,901 | 17.2 |
| 5% | 12,901 | 25.8 |
| 1% | 6,901 | 69.0 |

Going from 100% to 5% avoids most of the damage and costs ten minutes. Going from 5% to 1% saves 6,000 requests and costs 43 minutes more. Once $f\lambda(L+R)$ is small compared with $n$, a still smaller canary mainly slows down the release. Detecting faults faster and going back faster help in every row.

A canary cannot find everything. A fault too small for $n$ requests, one that appears only under full load, or one in a rare group of users will pass. So continue to watch while the share grows.

```python
# Canary analysis for an error rate. Baseline 0.1%; a bad release has 0.2%. The canary receives 1,000
# requests per minute. (1) Peeking at a fixed-horizon test every 1,000 requests inflates false alarms.
# (2) Wald's sequential probability ratio test keeps them near alpha and stops early under a real regression.
cn_rng = np.random.default_rng(7602)
p0, p1, alpha, beta = 0.001, 0.002, 0.05, 0.2
n_fixed = int(math.ceil(((1.6449 * math.sqrt(p0 * (1 - p0)) + 0.8416 * math.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2))
def cn_peek(p, looks=40, step=1000):
    errs = np.cumsum(cn_rng.random(looks * step) < p)[step - 1::step]
    n = np.arange(1, looks + 1) * step
    z = (errs / n - p0) / np.sqrt(p0 * (1 - p0) / n)
    return (z > 1.6449).any()
a_hi, a_lo = math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))
inc1, inc0 = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
def cn_sprt(p, max_n=50_000):
    x = cn_rng.random(max_n) < p
    llr = np.cumsum(np.where(x, inc1, inc0))
    hit = np.flatnonzero((llr >= a_hi) | (llr <= a_lo))
    if hit.size == 0: return None, max_n
    return bool(llr[hit[0]] >= a_hi), hit[0] + 1
print(f"fixed-horizon sample size per arm (one-sided 5%, power 80%): {n_fixed:,} requests")
print(f"peeking every 1,000 requests up to 40,000 with no regression: false alarm rate "
      f"{np.mean([cn_peek(p0) for _ in range(2000)]):.3f} (nominal {alpha})")
for name, p in [("no regression", p0), ("bad release", p1)]:
    res = [cn_sprt(p) for _ in range(1500)]
    alarm = np.mean([r[0] is True for r in res]); n_used = np.mean([r[1] for r in res])
    undecided = np.mean([r[0] is None for r in res])
    print(f"SPRT, {name:13s}: alarm rate {alarm:.3f}, mean requests to a decision {n_used:,.0f}, undecided after 50,000 {undecided:.3f}")
# Exposure of a bad release by canary fraction f: the canary needs about n requests to detect it (mean SPRT
# sample under the regression), and after detection f * lam * (L + R) more requests reach the bad version,
# where L is the monitoring delay and R the rollback time.
n_detect = np.mean([r[1] for r in res])                 # from the 'bad release' runs above
lam, L, R = 10_000, 10, 5                                # requests per minute; minutes
for f in [1.0, 0.25, 0.05, 0.01]:
    exposed = n_detect + f * lam * (L + R)
    print(f"canary fraction {f:4.2f}: requests served by the bad version {exposed:9,.0f}, "
          f"minutes from launch to rollback {n_detect / (f * lam) + L + R:6.1f}")
```

### Going back

**Rollback** means returning to the previous version. It should take seconds and be practised before it is needed. This works if the old bundle is still loaded on enough replicas and the choice of version is a setting. If the old model has to be downloaded again, a rollback takes as long as a release.

The difficult case is **state**: things that the new version has written and the old one must read. If the new version has stored feature values in a new format, the old one may fail on them or, worse, misread them. The standard protection is to make the change in three steps, called **expand, migrate, contract**. Take the renaming of a field from `age` to `age_years` as an example.

| Step | Writers | Readers | Can we go back? |
|---|---|---|---|
| **Expand** | Write `age` | Understand both names | Yes |
| **Migrate** | Write both names; old records are converted in the background | Move to `age_years` | Yes, `age` is still correct |
| **Contract** | Write only `age_years`; later `age` is deleted | Read `age_years` | No longer to versions that need `age` |

The rule behind the table is simple: every version to which we might return must be able to read everything that has been written. The step that destroys information comes last, and only when the old version is retired for good. In a model system, state includes feature definitions, indexes, cache entries, parameters learned online, and the logs from which the next model will be trained.

### Roll back without mixing model, features and cache

Consider a ranker release that replaces weights W1 with W2 and changes the feature transformation from F1 to F2. Both transformations produce vectors of length 32. A check of the length therefore cannot notice the wrong combination of W1 and F2. The release also caches feature vectors. If the cache key is only the user ID, then right after a rollback the old model W1 can receive an F2 vector that the new version stored.

The solution is a bundle that names the weights, the feature version and the part of the cache to use. A request reads the name of the active bundle once, at its beginning, and keeps it until the end. A rollback changes the bundle for new requests only. A request that started with W2 finishes with W2 and F2, or it is cancelled on purpose. Keep the old bundle warm until a rollback has been tested under load. Otherwise the switch works, but the requests time out while the old weights are being loaded.

```python
bundles = {"old": ("W1", "F1"), "new": ("W2", "F2")}
vectors = {("F1", "shopper"): (1, 2), ("F2", "shopper"): (2, 1)}

def ranker_inputs(frozen_bundle, shopper):
    weights, feature_version = bundles[frozen_bundle]
    return weights, vectors[(feature_version, shopper)]

active = "new"
in_flight = active
active = "old"  # Rollback changes the next admission.
assert ranker_inputs(in_flight, "shopper") == ("W2", (2, 1))
assert ranker_inputs(active, "shopper") == ("W1", (1, 2))
```

In production, the cache key also needs everything else that must match, such as the customer and the allowed age of the features. Log the bundle name with each request, so that a mixed result can be explained if one occurs.

## Multi-model and multi-tenant serving

Large companies run hundreds or thousands of models, and most of them receive little traffic. One replica for each would waste most of the machines. A **multi-model server** holds several models and chooses by the model name in the request. Models that do not fit wait on disk. When one is needed, it is loaded, and the one that has not been used for the longest time is removed. This is a **model cache**.

The first request after a removal pays for the loading. Suppose there are 500 models of 2 GB each, and one GPU has 40 GB free, so 20 models fit. The 20 most popular receive 90% of the requests. If loading takes 4 seconds, 10% of the requests wait at least 4 seconds. The mean rises by 0.4 seconds, and the p99 is above 4 seconds. This may be acceptable for an internal tool and not for a product page. Remedies are to keep the popular models loaded permanently, to keep the others in the main memory of the machine, from where they load faster, or to send the same model always to the same few replicas.

**Multi-tenancy** means that several customers or teams, the **tenants**, share the machines. Each needs a limit on its use, and its inputs, outputs and cached results must never reach another. Separate machines for each tenant are the safest solution and the least efficient.

### Fair queueing between tenants

Sharing a queue means sharing the waiting time. If all requests stand in one line, first in, first out, a tenant that sends a flood fills the line, and everybody else waits behind it. A reserved share of the capacity that exists only in a contract does not help.

What would be fair? A common definition is **max-min fairness**. Nobody gets more than they ask for, and what is left over is divided equally among those who want more. With a capacity of 100 and demands of 30, 60 and 200, an equal share would be about 33. The first tenant wants only 30 and gets them. The remaining 70 are divided between the other two, 35 each.

**Fair queueing** approaches this. Each tenant has its own queue, and the server visits the queues in turn. If the requests have different sizes, taking one request from each is not fair. **Deficit round robin** (Shreedhar and Varghese, 1996) solves this with a small account for each tenant. At every visit, a fixed amount called the **quantum** is paid in. The server handles requests as long as the account covers their cost, and what remains is kept for the next round. When a queue becomes empty, its account is set to zero, so nobody can save up for a later flood.

Take a quantum of 100 tokens. Tenant A has many requests of 60 tokens each, and tenant B has requests of 300.

| Round | A: account | A is served | A keeps | B: account | B is served | B keeps |
|---|---|---|---|---|---|---|
| 1 | 100 | 60 | 40 | 100 | – | 100 |
| 2 | 140 | 60, 60 | 20 | 200 | – | 200 |
| 3 | 120 | 60, 60 | 0 | 300 | 300 | 0 |

After three rounds both have received 300 tokens, although A was served five times and B once. A tenant who sends less than a fair share finds its queue almost empty, and waits only for about one round of the others, however much they send. Different quanta give paying customers larger shares. If the quantum is at least as large as the largest request, every visit to a waiting tenant serves something, and the work per request stays constant. For language models, count tokens or GPU time and not requests, because one request can cost a thousand times as much as another (Chapter 89).

In the laboratory, a server completes 100 requests per second. Tenant A sends 30 per second, and tenant B floods it with 200. All requests cost the same here, so the scheduler simply alternates between the two queues.

| Queue | A: p99 latency | A: completed per second | A: refused | B: completed per second |
|---|---|---|---|---|
| One line for all | 5,010 ms | 13.2 | 943 | 86.8 |
| Fair | 116 ms | 29.9 | 0 | 70.1 |

With one line, the well-behaved tenant loses more than half of its requests and waits 5 seconds for the others. With fair queues it hardly notices the flood.

```python
from collections import deque
# Two tenants share a model server that completes 100 requests per second (10 ms each). Tenant A sends
# 30 requests/s; tenant B floods at 200 requests/s. FIFO lets B's backlog delay A; deficit round robin
# (per-tenant queues served in turn, quantum of one request) gives each backlogged tenant half the capacity.
fq_rng = np.random.default_rng(7603)
T = 60.0
arr = sorted([(t, 'A') for t in np.cumsum(fq_rng.exponential(1 / 30, 3000)) if t < T] +
             [(t, 'B') for t in np.cumsum(fq_rng.exponential(1 / 200, 20000)) if t < T])
def fq_run(policy, service=0.01, max_queue=500):
    queues = {'A': deque(), 'B': deque()}; fifo = deque(); lat = {'A': [], 'B': []}; dropped = {'A': 0, 'B': 0}
    t, i, turn = 0.0, 0, 0
    while t < T:
        while i < len(arr) and arr[i][0] <= t:                    # admit arrivals up to now
            at, who = arr[i]; i += 1
            q = fifo if policy == 'fifo' else queues[who]
            if len(q) < max_queue: q.append((at, who))
            else: dropped[who] += 1
        if policy == 'fifo':
            job = fifo.popleft() if fifo else None
        else:
            order = ['A', 'B'] if turn == 0 else ['B', 'A']; job = None
            for who in order:
                if queues[who]: job = queues[who].popleft(); turn = 1 - turn; break
        if job is None:
            t = arr[i][0] if i < len(arr) else T; continue
        t += service; lat[job[1]].append(t - job[0])
    return {k: (np.percentile(v, 99) * 1000, len(v) / T, dropped[k]) for k, v in lat.items()}
for policy in ['fifo', 'drr']:
    r = fq_run(policy)
    print(f"{policy:4s}: tenant A p99 {r['A'][0]:7.1f} ms, throughput {r['A'][1]:5.1f}/s, dropped {r['A'][2]:5d} | "
          f"tenant B p99 {r['B'][0]:7.1f} ms, throughput {r['B'][1]:5.1f}/s, dropped {r['B'][2]:5d}")
```

### Many variants of one large model

A company may offer the same language model adapted to thousands of customers. Storing complete copies is hopeless. **Adapters** such as LoRA store only a small change (Chapter 35). A layer with a $4{,}096\times4{,}096$ matrix has about 16.8 million weights. An adapter of rank 16 adds two thin matrices with $2\times4{,}096\times16=131{,}072$ weights, less than 1%. All customers share the large matrix. Requests for different adapters can even stand in the same batch: the large matrix is applied to all of them together, and each request adds the small correction of its own adapter. Systems such as Punica and S-LoRA do this. Chapter 44 works through such a batch.

Even so, many slightly different versions need tests, monitoring and capacity. This is called **version explosion**. Remove a version deliberately when another one is better for all of its users.

## Cascades and routing at serving time

Not every request needs the most expensive model. A **cascade** asks a cheap model first and passes a request on, or **escalates** it, only when the cheap model is unsure. Let the small model cost $c_s$, the large one $c_l$, and let $e$ be the share of requests that are escalated. Every request pays for the small model, and the share $e$ pays for the large one as well:

```math
\text{mean cost}=c_s+e\thinspace c_l .
```

With $c_s=1$, $c_l=10$ and $e=0.2$ this is 3, a saving of 70% against always using the large model. The cascade is cheaper as long as $c_s+e\thinspace c_l< c_l$, that is $e< 1-c_s/c_l=0.9$.

The quality needs the same care. Of 1,000 requests, the small model is confident on 800, and 97% of these answers are right. The other 200 are hard. They go to the large model, which gets 85% right. The total is $776+170=946$ right answers. The large model alone would get 98% of the easy ones, so $784+170=954$. We lose 0.8 percentage points and save 70% of the cost. Whether this is a good exchange depends on the product. The escalated requests also wait for both models, so measure the latency of this group separately.

Everything depends on recognizing the hard cases. **Confidence routing** uses the small model's own probability. A model can be confidently wrong, so calibrate it (Chapter 11), and check its errors on the requests that were *not* escalated by sending a small random sample of them to the large model as well. **Early exit** is the same idea inside one network: an easy input leaves after some of the layers. A **router** is a separate small model that reads the request and decides before anything else runs, so nobody pays twice. For language models it predicts how much better the large model would be for this prompt (Chapter 89). **Human escalation** sends the most uncertain or most serious cases to people (Chapter 74).

## Validation and consistency

A model always returns something. If the age is 999 or a field is missing, it still gives a confident number. **Input validation** checks required fields, types and ranges first, and rejects the request or uses a documented default. It must also limit the size of the input. A picture of 50,000 × 50,000 pixels takes 7.5 GB when it is decoded with three bytes per pixel, and one such request can stop a replica for everybody. **Output validation** checks the result: probabilities between 0 and 1, no undefined values (NaN), and generated text that has the required format.

The most common silent error is a difference in preprocessing between training and serving (Chapter 73). Images are resized by another method, accents are treated differently, or the tokenizer has a new version. Put the version into the bundle and compare it when the model is loaded. A useful test stores a few hundred raw inputs with the outputs from training, and requires the server to reproduce them.

**Will the same input always give the same output?** Not exactly. Computers round after each addition, so the order matters: $(0.1+0.2)+0.3$ gives 0.6000000000000001 in double precision, and $0.1+(0.2+0.3)$ gives 0.6. A GPU may add in a different order when the batch has another size, so the last digits of a prediction can depend on which other requests are in the batch. This is normally harmless, unless a threshold lies exactly there. In tests, compare with a small tolerance.

Generative models also draw random numbers on purpose. The temperature, top-$`k`$ and top-$`p`$ settings control how much (Chapter 33). **Constrained decoding** permits only tokens that keep the text valid under a given grammar, for example correct JSON. It guarantees the form but not the truth of the content. If an answer must be reproduced later, log the version of the model, the sampling settings and the random seed.

## Observability

A service must tell us what it is doing. This has two layers (Chapter 77). The *system layer* contains the latency of each stage, throughput, errors, the length of the queues, the use of each resource and the share of fallbacks. A **trace** follows one request through all services and shows where its time went. The *model layer* contains the distribution of inputs and predictions, compared with training and with last week, and the quality once the true answers are known.

**Logging only a sample without fooling yourself.** Storing every request can be too expensive, but the rare ones are often the interesting ones. Suppose a fraud system sees 100,000 payments a day. It flags 1,000 of them and logs all of these. Of the other 99,000 it logs a random 1%, which is 990. Later, 400 of the flagged payments and 5 of the logged unflagged ones turn out to be fraud. The naive rate is $405/1{,}990\approx20$%, which is nonsense. Each logged unflagged payment stands for 100 payments, so the estimate is

```math
\frac{400+100\times5}{100{,}000}=0.9\%.
```

Always store the probability with which a request was logged. Dividing by this probability, here multiplying by 100, corrects the estimate. It remains uncertain, because it rests on only 5 cases.

**Cost attribution** assigns the cost to models, customers and kinds of requests. Teams reduce costs that they can see.

## Performance testing

The maximum speed in a data sheet is not the capacity of a service. Measure it with realistic requests: the real mixture of short and long inputs and of few and many candidates. A **load test** raises the traffic step by step and records the latency. Here is an invented example for one replica with a target of p99 below 100 ms:

| Requests per second | p50 | p99 |
|---|---|---|
| 100 | 20 ms | 35 ms |
| 200 | 22 ms | 42 ms |
| 300 | 26 ms | 70 ms |
| 350 | 35 ms | 140 ms |
| 400 | 90 ms | 900 ms |

This replica can complete 400 requests per second, but its useful capacity is 300, since at 350 the target is already missed. The number 300 is the $q$ in the capacity formula. The whole table, latency against throughput, is called the **performance envelope**, and the place where the p99 begins to climb steeply is its **knee**. The median looks healthy at 350, which is why the percentile in the target is the one to watch. Let the test tool send requests at fixed times, even if earlier ones are unanswered. A tool that waits for each answer slows down together with the server and hides the queue (Chapter 69).

| Test | Question |
|---|---|
| **Load test** | Does the target hold at the expected peak? |
| **Saturation test** | Where does it break, and does it then refuse politely or collapse? |
| **Soak test** | Does memory use grow over many hours? |
| **Chaos test** | What happens when a replica is killed, a dependency becomes slow or a zone is cut off? |

## Domain shapes

The same building blocks take different forms in different products.

**Recommendation and search.** One request asks several sources and index parts at the same time, collects a few hundred candidates, fetches their features and scores them. Three things matter most. More candidates improve the result but cost features and computing time. The slowest of the parallel calls decides the latency (Chapter 69). And all candidates of a request should be scored in one batch. Calling the model separately for each of 500 candidates is a common and expensive mistake.

**Payment fraud.** The decision has some tens of milliseconds, and a payment must never hang. If the model does not answer in time, a fixed rule decides: accept small amounts, and ask for an additional confirmation for large ones. The features include counters such as "payments with this card in the last ten minutes", which are read with a strict deadline. Every decision is stored with its features, because the true label arrives weeks later (Chapter 81).

**Robots.** Two kinds of deadline exist. In a **hard real-time** loop, for example motor control several hundred times per second, a late result is a failure, so the longest possible computing time must be bounded. In a **soft real-time** task, such as recognizing objects ten times per second, an occasional delay is acceptable. The usual design has layers. A large model plans about once per second, or when the task changes. A small policy on the robot follows the plan, for example 50 times per second. A simple safety controller below both can always stop the motion. If the connection or the planner fails, the lower layers continue safely (Chapter 94).

**Language models.** Here the server is no longer stateless, and requests differ enormously. The model writes one token at a time. For each token of the prompt and of the answer it keeps two vectors per attention head, the **key** and the **value**, in the **KV cache**. Without the cache it would have to recompute them for each new token. The memory for one token is

```math
2\thinspace L\thinspace n_{kv}\thinspace d_h\thinspace b\ \text{ bytes},
```

where 2 stands for key and value, $L$ is the number of layers, $n_{kv}$ the number of heads with their own keys and values, $d_h$ the length of each vector, and $b$ the number of bytes per number. For a model with $L=80$, $n_{kv}=8$, $d_h=128$ and $b=2$ this is 327,680 bytes. A conversation of 4,000 tokens needs about 1.31 GB. If 60 GB are free after loading the weights, at most 45 such conversations fit at the same time, no matter how fast the processor is.

A request has two phases. **Prefill** reads the whole prompt at once, and its speed is limited by the arithmetic. **Decode** produces one token after another, and its speed is usually limited by reading the weights from memory. The user notices two times: the **time to first token**, and the **time per output token** after that. With 0.1 seconds of waiting, 0.3 seconds of prefill and 20 ms per token, the first token appears after about 0.4 seconds. An answer of 500 tokens is complete after about $0.4+500\times0.02=10.4$ seconds. Text that appears while it is written feels much faster than text that appears after 10 seconds.

The main techniques are these. **Continuous batching** lets requests join and leave the batch after every token, so a short answer need not wait for a long one. **Paged memory** gives out the cache in small blocks, so no large gaps remain unused. **Prefix caching** keeps the cache of a common beginning, such as a long system instruction. **Speculative decoding** lets a small model propose several tokens, which the large one checks together. **Disaggregation** puts prefill and decode on different machines. Chapter 44 derives these techniques, and Chapter 89 builds a whole platform from them.

### Research on deployment and autoscaling

Two lines of recent work extend the calculations of this chapter.

The first concerns the signal for autoscaling. For language models, the number of requests and the GPU utilization react late. TokenScale (Lai et al., 2025) measures instead how many tokens per second pass through prefill, network and decode. During a burst, it lets decode machines do prefill work until new replicas are ready. According to the abstract, latency targets were met for 80–96% of the requests on production traces, compared with 50–88% before. In the language of this chapter, it shortens the effective delay $D$.

The second concerns safe watching. The always-valid tests mentioned above allow teams to look at an experiment or a canary at any time without raising the rate of false alarms (Johari et al., 2015).

## A worked interview answer: a product-ranking service

*"Design the serving system for a product-ranking model at 100,000 requests per second with a p99 of 100 ms."*

**Step 1: clarify.** Ask what is ranked, how many candidates there are, how fresh the results must be, what may happen if the model fails, and whether 100,000 is the peak or the average. Assume 500 candidates per request, and that 100,000 is the peak.

**Step 2: divide the time.** Give 25 ms to the parallel search for candidates, 15 ms to the features, 30 ms to scoring and 10 ms to rules and re-ranking. This is 80 ms and leaves 20 ms for the network and the conversion of data. Say that these are planning values: the p99 of a sum is not the sum of the p99 values, so the whole path must be measured (Chapter 69).

**Step 3: size the scorer.** Suppose a load test shows that one GPU replica scores 400 requests per second, with 500 candidates each, while meeting its 30 ms. At 60% planned use, the fleet needs $100{,}000/(400\times0.6)\approx417$ replicas. Round to 420. To survive the loss of one of three zones, two zones must carry the load, so each gets 210. The total is 630. This is expensive, so mention the alternative: a small first model that reduces 500 candidates to 100 before the large one.

**Step 4: the features.** Fetching 500 products one by one would be hopeless. Use one combined read per store, keep all features of a product together, and hold the most popular products in the memory of the server. Also calculate the traffic. If the features of one product take 2 KB, a request moves $500\times2=1{,}000$ KB, or 1 MB, and 100,000 requests per second move 100 GB per second inside the data centre. This is a strong argument for the local copies, for compact number formats and for fewer candidates. A missing feature gets the same default value as in training.

**Step 5: failure.** If the large ranker does not answer, use the light one. If ranking fails completely, show stored popular results. Pass on the deadline, and limit retries. Report how many requests use each step.

**Step 6: changing load.** Traffic follows a daily pattern, so start replicas ahead of it. Use the queue length to react to surprises. Send no traffic to a replica that is not warmed up.

**Step 7: releases.** Release weights, feature definitions and thresholds as one bundle. Run a shadow, a 2% canary with an automatic stop, an A/B test, and then region by region. The old bundle stays loaded.

**Step 8: watching.** Report the latency of each stage, the share of fallbacks, the distribution of scores, and the cost per thousand requests.

### The tempting shortcuts

Interviewers often suggest a quick fix to see whether you accept it.

| Suggestion | What to answer |
|---|---|
| "Just add more replicas" | Useless if the limit is a shared part, such as the feature store. It may even add load there |
| "Batch more" | More throughput, but more waiting. If the p99 is already too high, it may get worse |
| "Quantize it" | Helps if the model is the slow part and the hardware is fast with small numbers. Check the quality |
| "Cache it" | Works if inputs repeat. Personal and quickly changing results rarely do |
| "Use GPUs" | A small tree model at 10 requests per second is cheaper and often faster on a CPU |
| "The average latency is 30 ms" | Says nothing about the p99, which could be 600 ms |
| "The data sheet says 5,000 per second" | At the latency target it may be 2,500. Plan with the measured value |

The order of work is always the same. Measure the stages. Improve the slowest one. Remove unnecessary work: fewer candidates, cheaper features, results computed in advance. Then make the remaining work efficient with batching, compilation and quantization. Add machines last.

## Implementation laboratory

The laboratory has three parts. It compares reactive with predictive autoscaling when replicas start slowly. It calculates how many requests a canary needs when the normal error rate is measured on a comparison group. And it measures how much computation is lost by padding.

```python
import numpy as np
from scipy.stats import norm
rng = np.random.default_rng(8)

# 1. Autoscaling with a 5-minute replica start time: reactive vs predictive.
minutes = np.arange(24 * 60)
traffic = 20_000 + 15_000 * np.sin((minutes / 1440) * 2 * np.pi - np.pi / 2) ** 2   # daily cycle, req/s
traffic = traffic + np.where((minutes > 720) & (minutes < 760), 25_000, 0)          # a sudden 40-minute event spike
traffic = traffic * rng.normal(1, 0.03, len(minutes))
per_replica, target_util, startup = 400.0, 0.6, 5

def run(policy):
    ready = np.zeros(len(minutes)); pending = []   # (ready_time, count)
    replicas = int(traffic[0] / (per_replica * target_util)) + 1
    overload_minutes, replica_minutes = 0, 0
    for t in minutes:
        replicas += sum(c for rt, c in pending if rt == t); pending = [(rt, c) for rt, c in pending if rt > t]
        load = traffic[t] / (replicas * per_replica)
        overload_minutes += load > 0.9
        replica_minutes += replicas
        if policy == "reactive":
            desired = int(np.ceil(traffic[t] / (per_replica * target_util)))
        else:   # predictive: provision for the forecast load startup minutes ahead (forecast knows the daily cycle and the scheduled event)
            future = min(t + startup, len(minutes) - 1)
            desired = int(np.ceil(1.05 * traffic[future] / (per_replica * target_util)))
        in_flight = sum(c for _, c in pending)
        if desired > replicas + in_flight:
            pending.append((t + startup, desired - replicas - in_flight))
        elif desired < replicas - 5:
            replicas -= min(replicas - desired, 3)     # scale down slowly (hysteresis)
    return overload_minutes, replica_minutes / len(minutes)

for policy in ["reactive", "predictive"]:
    over, mean_replicas = run(policy)
    print(f"{policy:10s}: minutes above 90% load {over:4d}, mean replicas {mean_replicas:6.1f}")
```

```python
# 2. Canary sizing: requests per group to detect an error-rate increase p0 -> p1
# with a one-sided test at level alpha and power 1 - beta.
def n_per_group(p0, p1, alpha=0.05, power=0.8):
    za, zb = norm.ppf(1 - alpha), norm.ppf(power)
    pbar = (p0 + p1) / 2
    num = (za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    return int(np.ceil(num / (p1 - p0) ** 2))

for p0, p1 in [(0.001, 0.002), (0.001, 0.0015), (0.01, 0.012), (0.05, 0.055)]:
    n = n_per_group(p0, p1)
    print(f"error rate {p0:.4f} -> {p1:.4f}: {n:8d} requests per group "
          f"({n / (0.02 * 100_000):6.0f} s at 2% of 100k req/s, {n / (0.02 * 5_000) / 60:5.1f} min at 2% of 5k req/s)")

# Check by simulation for the first case.
n = n_per_group(0.001, 0.002); hits = 0
for _ in range(2000):
    a, b = rng.binomial(n, 0.001), rng.binomial(n, 0.002)
    p = (a + b) / (2 * n); se = np.sqrt(2 * p * (1 - p) / n)
    hits += (b - a) / n / se > norm.ppf(0.95)
print(f"simulated power: {hits / 2000:.2f}")
```

```python
# 3. Shape bucketing: padding waste for sequence lengths under different bucket sets.
lengths = np.clip(rng.lognormal(5, 0.8, 100_000).astype(int), 1, 4096)
for buckets in [[4096], [512, 1024, 2048, 4096], [64, 128, 256, 512, 1024, 2048, 4096],
                list(range(64, 4097, 64))]:
    padded = np.array(buckets)[np.searchsorted(buckets, lengths)]
    print(f"{len(buckets):3d} buckets: padding waste {1 - lengths.sum() / padded.sum():.3f}")
```

**Autoscaling.** The traffic follows a daily curve with a sudden event of 40 minutes. The reactive policy copes with the slow daily change, because the 60% target leaves enough reserve. At the start of the event, it stays above 90% load for five minutes, exactly the starting time of a replica. The predictive policy knows the event in advance and has no overloaded minute. It uses about 5% more replicas on average. The result depends on a perfect forecast; a surprise would hit both policies in the same way.

**Canary.** To detect a rise from 0.1% to 0.2%, about 18,500 requests are needed in each group. A 2% canary of a service with 100,000 requests per second collects them in nine seconds, and one with 5,000 per second in three minutes. For a rise of only 50%, to 0.15%, more than three times as many are needed. The simulated chance of detection is 0.81, close to the planned 0.80.

**Padding.** The lengths are strongly skewed: most are short and a few very long. With a single length of 4,096, 95% of the computation is padding. Seven lengths, each twice the one before, waste about 31%, and 64 lengths in steps of 64 waste about 13%.

## Interview questions with model answers

**"Batch or online inference for daily product recommendations sent by email?"** Batch. The recipients are known in advance, one day of delay does not matter, and batch is cheaper. Online would add a latency target and a fleet with no benefit.

**"How do you roll out a new model safely?"** Release one versioned bundle. Test it offline. Run it in shadow to check errors, latency and differences. Give it to a small share of users and compare automatically with fresh replicas of the old version. Measure the benefit with an A/B test. Increase the share region by region, and keep the old bundle loaded so that going back takes seconds.

**"What does a shadow test not tell you?"** How users react. They see only the old results, so their clicks say nothing about the new ones. It also misses faults that appear only when the new answers are really used.

**"How do you autoscale a GPU service whose replicas take ten minutes to start?"** React to waiting requests rather than to GPU utilization. Start replicas ahead of the known daily pattern. Keep some warm spare replicas for surprises and refuse unimportant requests in the meantime. Also shorten the start: keep the weights on the machine and store the compiled program.

**"How do you serve 2,000 fine-tuned variants of one 7B model?"** Load the base model once and store each variant as a small adapter. Put requests for different adapters into the same batch. Keep the adapters in use on the GPU and the others in main memory. Keep each customer's data and cache entries separate.

**"The p99 doubled after a release, but the model did not change. Where do you look?"** Compare traces of the old and the new version stage by stage. Typical causes are a new feature from a slow source, a changed library in the preprocessing, larger messages, another batch setting, pauses for memory cleaning, or a different mix of requests at that hour.

## Hard interview questions with worked answers

**Q1 (capacity under failure). "A service needs 300 replicas at peak and must survive the loss of one zone. Compare two and three zones."** With three zones, the two that remain must carry the full load. Each zone needs 150 replicas, and the total is 450, or 1.5 times the need. With two zones, the one that remains must carry everything, so each needs 300, and the total is 600. In general, with $k$ zones the factor is $k/(k-1)$. More zones need less reserve, but more traffic crosses between them and there is more to operate.

**Q2 (release). "A new ranker passed the offline tests and the shadow. On the 5% canary, the click rate is unchanged, but the share of fallbacks rose from 0.5% to 3%. Do you continue?"** No. The new version fails or is too slow six times as often. The click rate hides this, because the fallback results are quite good. Look for a slow new feature, a longer tail of the model's latency, too little memory, or a file missing on some replicas. The share of fallbacks should be a guardrail that stops the release automatically. Do not simply compare the clicks of the requests without fallback either: if long or difficult requests fail more often, the remaining ones are an easier group.

**Q3 (caching personal results). "Product wants to cache ranking results to cut the cost by 50%. When does this work?"** To save half of the computation, at least half of the requests must find a valid stored result. That happens only if the same input returns while the result is still correct. A personal ranking changes with every click of the user. So cache what is shared: candidate lists for groups of users, product features and product vectors. Cache complete results for visitors who are not logged in, and for a personal page only during a short time, for users who reload it. Measure the hit rate in the logs before building anything. Put the versions of the model and the features into the key.

**Q4 (shapes and batching). "A text classifier gets inputs of 10 to 2,000 tokens. The throughput is poor. What do you change?"** If each batch is padded to its longest text, one text of 2,000 tokens among 31 texts of 50 leads to $32\times2{,}000=64{,}000$ computed positions, of which only $31\times50+2{,}000=3{,}550$ are real. That is 94% waste. Sort requests into length groups and batch within a group. Or use a runtime that stores texts of different lengths one after another without padding. Give very long texts their own replicas, so they do not delay the short ones. Limit the length if the quality allows it. Prepare compiled programs for the chosen lengths.

**Q5 (canary design). "We canary every release on 1% of the traffic for an hour. Is that safe, and is it efficient?"** Calculate what it can see. In one hour the new version gets $n=0.01\times\lambda\times60$ requests, with $\lambda$ per minute. With 10,000 per minute this is 6,000. From the formula above, this is just enough, on average, for a sequential test to find a doubling of a 0.1% error rate, and hopeless for a rise of 10%. A share of 5% finds the same fault five times faster, and the additional damage is only $f\lambda(L+R)$. So a larger canary for a shorter time is often better here. Watch it with a sequential test and not by repeating an ordinary test. And continue to watch while the share grows, because some faults appear only at full load.

**Q6 (autoscaling). "We autoscale on GPU utilization with a target of 85%. Every morning we miss our latency target for twenty minutes. Fix it."** With an 85% target, the reserve covers a growth of $1/0.85-1\approx18$%. If the traffic grows more than this while a new replica starts, the fleet is overloaded. In addition, GPU utilization reacts late and cannot show how many requests are waiting. The morning rise is known, so order the capacity for the load expected at $t+D$ at the time $t$. Shorten the start with weights already on the machine and with a few warm spare replicas. For surprises, react to the queue length. Until all this works, simply lower the target before the morning.

## Exercises

**Exercise 76.1.** A replica sustains 250 requests per second at the latency target. The peak is 40,000 per second and the planned use is 65%. The replicas stand in ten equal fault domains, and two of them may fail at the same time. How many replicas are needed?

*Solution.* The load needs $40{,}000/(250\times0.65)=246.2$, so 247 replicas. They must fit into the eight domains that remain: $247/8=30.9$, so 31 in each domain. With ten domains this makes 310.

**Exercise 76.2.** How many requests per group does a canary need to detect an error rate that rises from 1% to 1.2%, with 5% false alarms (one-sided) and 80% power? Both groups are measured.

*Solution.* The comparison group is noisy too, so the variances of both groups are added. If nothing is wrong, both have the rate $\bar p=0.011$, and the first root is $\sqrt{2\times0.011\times0.989}\approx0.1475$. If the release is bad, it is $\sqrt{0.01\times0.99+0.012\times0.988}\approx0.1475$. Then

```math
n\approx\Big(\frac{1.645\times0.1475+0.842\times0.1475}{0.002}\Big)^2\approx183.4^2\approx33{,}640 .
```

The function in the laboratory returns 33,629, because it does not round the intermediate values. The base rate is ten times higher than in the chapter's example, but the relative change is only 20%, so more requests are needed.

**Exercise 76.3.** A model of 100 GB is sent to 500 machines from one store that delivers 20 GB per second. How long does this take, and how can it be made faster?

*Solution.* The total is 50,000 GB, which takes 2,500 seconds, about 42 minutes. If machines pass the file on, the number of copies doubles in each round, and nine rounds are enough, because $2^9=512$. At 10 GB per second between machines a round takes 10 seconds, so about 90 seconds in total. Copying the files before the release removes even this time from the release.

**Exercise 76.4.** A cascade answers 80% of the requests with a small model that costs 1 unit. The other 20% also go to a large model that costs 10. What is the mean cost, compared with always using the large model?

*Solution.* All requests pay 1, and 20% pay 10 more: $1+0.2\times10=3$ units instead of 10. This saves 70%, if the quality of the 80% is good enough.

**Exercise 76.5.** The traffic is 2,000 requests per second and grows by 30 per second every minute. New replicas need 8 minutes. What is the highest target utilization without overload?

*Solution.* During the delay the traffic grows by $30\times8=240$. So $u\le2000/2240\approx0.89$. This is the hardest moment, because the same 240 are a smaller share of a larger traffic later. Leave extra room for random bursts.

**Exercise 76.6.** A canary needs 6,000 requests to find a fault. The traffic is 20,000 requests per minute, the monitoring reacts after 5 minutes, and the rollback takes 3. Compare canaries of 10% and 2%.

*Solution.* The 10% canary receives 2,000 per minute. It finds the fault after 3 minutes and is gone after 11. It has answered $6{,}000+2{,}000\times8=22{,}000$ requests. The 2% canary receives 400 per minute. It needs $15+8=23$ minutes and answers $6{,}000+400\times8=9{,}200$ requests. The smaller one harms fewer users, and twice the time is the price.

## Supplementary cases from the first-edition handbook

This section collects short answers to questions that interviewers often add. The figures are assumptions made for the example.

**"Which resource limits this service?"** Every service has several limits: computing speed, memory, network, and the services it depends on. Its capacity is the smallest of them. Suppose a GPU could compute answers for 300 conversations at the wanted speed, but the KV cache holds only 150. Then the capacity is 150, and a faster processor changes nothing. If the memory holds 300 and the processor manages 80, the memory is not the problem. Find the smallest limit first.

**"Then use more GPUs per model."** Suppose a model fits on two GPUs and somebody proposes eight. Each GPU then does less arithmetic, but after every layer all eight must exchange results, and for a language model this happens for every single token. At some point the exchange costs more than is saved. Eight GPUs as four independent replicas of two often serve more users. More replicas and more GPUs per replica are two different decisions.

**"Size a language-model fleet."** Requests per second are not enough. Take 20 requests per second with 4,000 prompt tokens and 500 answer tokens on average. This makes 80,000 prompt tokens and 10,000 answer tokens per second. A replica that does only prefill manages 10,000 prompt tokens per second within the target, and one that does only decode manages 1,500 answer tokens. With separate groups we need $80{,}000/10{,}000=8$ prefill replicas and $10{,}000/1{,}500\approx6.7$, so 7 decode replicas.

If every replica does both, 8 are certainly not enough, because prefill alone uses them completely. If the two kinds of work take turns and do not overlap, they need $8+6.67=14.67$ replicas, so 15. When both run in the same batch, the numbers can change in either direction, so test the real mixture. This is the minimum before the reserve for peaks and failures. Check the memory as well: the number of active conversations times the memory of each must fit.

**"Design inference for a model with 100 billion parameters."** Start with the memory. With 2 bytes per weight, the weights need 200 GB, so a GPU with 80 GB is not enough. Three would hold the weights with 40 GB left over, but the usual group sizes are powers of two, and the KV cache needs space. Four GPUs with a fast connection leave 120 GB. Then treat prefill and decode separately, use continuous batching with paged memory, plan with tokens and memory, and limit the length of requests so that a few huge prompts cannot fill the fleet. Watch the time to first token, the time per token, the use of the cache, and the length of the queue.

**"Is a mixture-of-experts model cheaper to serve?"** Such a model uses only a few of its parts, the experts, for each token, so it needs less arithmetic than its size suggests. But all experts must be in memory, and if they are on different GPUs, tokens have to be sent back and forth. Some experts can also be more popular than others and become a bottleneck. So the saving in practice is smaller than the saving in arithmetic.

**"One part of the embedding table is overloaded."** A table with billions of rows is divided among many servers by the ID. If a famous product is requested all the time, its server is overloaded while the others are idle. Keep copies of the hot rows on several servers or directly in the memory of the model servers. Moving the rows helps less, because one very hot row still sits on one server.

**"Fetch the features in parallel."** Three groups of features take 8, 12 and 10 ms. One after another this is 30 ms, in parallel about 12 ms. The price is a higher risk of a slow answer. If each group is late in 1% of the cases, independently, at least one is late in $1-0.99^3\approx3$%.

**"We want to combine three models. What does it cost?"** Such a combination is called an **ensemble**. Suppose the models need 8, 12 and 20 ms. One after another they take 40 ms. In parallel they take about 20 ms, the time of the slowest, but all three must have machines, so the computing cost is still the sum. One slow model now delays every answer. A common alternative is **distillation**: train one small model to imitate the combined predictions, and serve only that one (Chapter 45).

**"A replica runs out of GPU memory. What should happen?"** Prevent it first. Stop accepting new work when the use passes a limit, for example 90%, and start again only below 80%. Two different limits avoid constant switching. If the memory does run out, fail only the requests of the present batch, free their memory, and try them again once in smaller batches. If this fails too, mark the replica as not ready and restart it. Report how often this happens, because a restart that hides the problem will hide it every day.

**"Put the features on the model server."** If the important features are in the local memory, the network call disappears. Then each replica needs a copy, and all copies must be kept up to date. This pays when the traffic is very high and the data are small or change slowly.

**"Should each step be a separate service?"** Separate services can be scaled and released separately, and different teams can own them. But each call adds a network trip, a conversion of the data and a new way to fail. Keep steps that always run together in one process, and separate those that need different hardware or have different owners.

**"Where do safety filters go?"** A generative product may check the input, the output, or both. Each check takes time, which belongs in the latency plan. An input check can run at the same time as the start of the generation, and its result is awaited before anything is shown. An output check of a streamed text has to hold back a few tokens or work on short pieces (Chapter 89).

**"What do large business customers ask for?"** Separate data, a fixed retention time, an audit log, encryption, a certain region, predictable latency and a model version that does not change without notice. A shared public service may not offer this, so some customers get their own group of machines.

**"What changes when only the model architecture changes a little?"** Perhaps the new model needs 30% more KV cache, or it writes longer answers. With 45 conversations per replica before, only $45/1.3\approx34$ fit now, and the fleet must grow by about a third. Measure the capacity again for each release, not only the quality.

**"What is the best batch size?"** Larger batches also use less energy per prediction. The best batch is usually the largest that still meets the latency target and fits into memory.

**"What do weak and strong answers sound like?"** A weak answer says, "I would deploy it on Kubernetes with GPUs and autoscaling." It leaves every question open: why GPUs, how many, what triggers the scaling, and what happens if one fails? A strong answer gives a number and its reason: "At the 100 ms target, one replica handles 2,000 requests per second. I plan with 60%, so 100,000 per second need 84 replicas, and 126 in three zones if one may fail. I use dynamic batching with at most 5 ms of waiting, because larger batches would break the target at low traffic."

### What happens when a generation request is cancelled?

A user closes the page after the first word of an answer. The connection can be closed at once, but the request may be part of a batch that the GPU is computing at this moment.

Mark the request as cancelled, so that it is not included in the next step. Do not free its cache pages while the running step still reads them. When the step has ended, give up the request's claim on its pages. A page that no other request uses goes back to the pool of free pages. A page with a shared beginning stays, as long as another request needs it. A second cancellation of the same request must have no effect.

To test this, start two requests with the same beginning and cancel one of them in the middle of a step. The other must continue and give the same numbers as without the cancellation. Then check that the private pages of the cancelled request are free again, and that the shared pages disappear only when the second request ends. Measure how long it takes until the memory is free. Pages that are never returned reduce the capacity slowly, while all the usual latency charts still look normal.

## Graded practice: from one server to a safe release

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes appear often in published preparation guides, but no company is named because we have not confirmed where a given question was asked. For the design questions, say your answer aloud before reading the solution.

### Warm-up

**Exercise 76.7.** A server collects at most 3 requests and lets the first one wait at most 4 ms. A batch of $b$ requests takes $6+2b$ ms. Requests arrive at 0, 1, 7, 8 and 9 ms. When does each one end? The server computes one batch at a time.

*Solution.* The first request may wait until 4, and the one from time 1 joins it. This batch of 2 starts at 4, takes 10 ms and ends at 14. The next three arrive at 7, 8 and 9. The batch is full at 9, but the server is busy until 14. It starts then, takes 12 ms and ends at 26. The latencies are 14, 13, 19, 18 and 17 ms.

**Exercise 76.8.** Batch predictions cost 0.40 euros per million and online ones 1.60. There are 60 million items, and 10 million requests per day. Which is cheaper? From how many requests does the answer change?

*Solution.* Batch costs $60\times0.40=24$ euros per day and online $10\times1.60=16$. Online is cheaper, although each prediction costs four times as much. The costs are equal at $24/1.60=15$ million requests per day. Computing only the popular items in batch and the rest on request may beat both.

**Exercise 76.9.** A service completes 800 requests per second. The traffic jumps from 700 to 1,000, and additional replicas with 400 per second arrive after 2 minutes. How long is the queue then, and when is it empty?

*Solution.* During 120 seconds, 200 requests per second are left over, so 24,000 wait. Then the capacity is 1,200, and 200 per second are free to empty the queue. This takes another 120 seconds. A 2-minute delay causes 4 minutes of trouble.

**Exercise 76.10.** Store the weights 0.8, −0.35 and 0.004 in 8-bit integers with one scale, using the values −127 to 127. What is read back, and which weight suffers?

*Solution.* The scale is $0.8/127\approx0.0063$. Dividing and rounding gives 127, −56 and 1. Read back: 0.8, −0.3528 and 0.0063. The error of the last weight is only 0.0023 in absolute terms, but 57% of its value. If all weights of its channel are so small, give the channel its own scale.

**Exercise 76.11.** A sequential test compares error rates of 1% and 3%, with $\alpha=0.05$ and $\beta=0.1$. How many errors in direct succession stop the release? After how many successes without an error is it accepted?

*Solution.* An error adds $\ln3\approx1.099$, and a success adds $\ln(0.97/0.99)\approx-0.0204$. The upper limit is $\ln(0.9/0.05)=\ln18\approx2.890$, so three errors in a row are enough: $3.296$. The lower limit is $\ln(0.1/0.95)\approx-2.251$, which is reached after $2.251/0.0204\approx110.3$, so 111 successes.

**Exercise 76.12.** Two tenants share a server with deficit round robin and a quantum of 50. A has requests with the costs 30, 30, 30 and 30. B has requests with the costs 80 and 20. In which order are they served?

*Solution.* Round 1: A gets 50, serves 30 and keeps 20. B gets 50, cannot pay 80, and keeps 50. Round 2: A has 70, serves two requests and keeps 10. B has 100, serves 80, then also 20, and its queue is empty. Round 3: A has 60 and serves its last request. The order is A, A, A, B80, B20, A.

**Exercise 76.13.** A cache answers 75% of 20,000 requests per second. The model fleet can handle 8,000. What happens if the cache is emptied?

*Solution.* Normally the models see 5,000 per second. With an empty cache they see 20,000, which is 2.5 times their capacity. Requests wait and expire. If results are stored only after the caller has been answered in time, the cache may never fill again, and the service cannot recover by itself. Refuse requests above 8,000 per second, so that the others fill the cache, or start with a warmed copy of the cache.

### Interview level

**Exercise 76.14 (coding).** Write the core of a dynamic batcher. Input: arrival times, the largest batch, the longest wait, and a function for the computing time of a batch. Output: the end time of each request.

*Solution.* Take the first request that is not yet served. Its batch starts at the earliest time at which the server is free **and** the batch is either full or out of waiting time. All requests that have arrived by then can join, up to the limit. The detail that is often forgotten is the busy server: while it computes, more requests arrive, and they should join the next batch although the wait of the first one is over. The checks use the example from the text and Exercise 76.7.

```python
import hashlib, math, random, threading, time
from collections import Counter, OrderedDict, deque

def g76_batches(arrivals, max_size, max_wait, cost):
    ends, sizes, free, i = [], [], 0.0, 0
    while i < len(arrivals):
        deadline = arrivals[i] + max_wait
        full_at = arrivals[i + max_size - 1] if i + max_size <= len(arrivals) else math.inf
        start = max(free, min(deadline, full_at))
        size = 0
        while size < max_size and i + size < len(arrivals) and arrivals[i + size] <= start:
            size += 1
        free = start + cost(size)
        ends += [free] * size
        sizes.append(size)
        i += size
    return ends, sizes

assert g76_batches([0, 1, 2, 3, 20, 23], 4, 5, lambda b: 4 + b)[0] == [11, 11, 11, 11, 31, 31]
assert g76_batches([0, 1, 7, 8, 9], 3, 4, lambda b: 6 + 2 * b)[0] == [14, 14, 26, 26, 26]
_g76rng = random.Random(76)
g76_times, t = [], 0.0
for _ in range(20_000):
    t += _g76rng.expovariate(0.4)                       # 400 requests per second, times in ms
    g76_times.append(t)
for size, wait in [(2, 5), (4, 5), (16, 5), (16, 0)]:
    ends, sizes = g76_batches(g76_times, size, wait, lambda b: 4 + b)
    lat = sorted(e - a for e, a in zip(ends, g76_times))
    print(f"max size {size:2d}, wait {wait} ms: mean batch {sum(sizes) / len(sizes):4.1f}, p99 {lat[19_800]:8.1f} ms")
```

The largest batch of 2 is too small for this load, as the formula $b\ge2.67$ in the text predicts, and the queue grows without limit. With a limit of 16 and no waiting at all, batches still form by themselves, because requests collect while the server is busy.

**Exercise 76.15 (coding).** Implement deficit round robin for requests of different cost.

*Solution.* Keep a queue and an account for each tenant, and a round-trip list of the tenants that have work. On each visit, pay in the quantum and serve while the account covers the first request. If the queue is empty afterwards, set the account to zero and take the tenant off the list. Otherwise put it at the end. The check floods the server with one tenant and compares the amounts of work, not the numbers of requests.

```python
class g76_DRR:
    def __init__(self, quantum):
        self.quantum, self.queue, self.account, self.active = quantum, {}, {}, deque()

    def add(self, tenant, cost):
        q = self.queue.setdefault(tenant, deque())
        if not q:
            self.active.append(tenant)
            self.account[tenant] = 0
        q.append(cost)

    def visit(self):                      # one visit to the next tenant with work
        if not self.active:
            return []
        tenant = self.active.popleft()
        q, served = self.queue[tenant], []
        self.account[tenant] += self.quantum
        while q and q[0] <= self.account[tenant]:
            self.account[tenant] -= q[0]
            served.append((tenant, q.popleft()))
        if q:
            self.active.append(tenant)
        else:
            self.account[tenant] = 0
        return served

s = g76_DRR(50)
for c in (30, 30, 30, 30): s.add("A", c)
for c in (80, 20): s.add("B", c)
order = []
while s.active: order += s.visit()
assert order == [("A", 30)] * 3 + [("B", 80), ("B", 20), ("A", 30)]

s, g76_work, g76_count = g76_DRR(300), Counter(), Counter()
for _ in range(4000):
    s.add("small", _g76rng.randint(1, 20)); s.add("large", _g76rng.randint(100, 300))
while g76_work["small"] + g76_work["large"] < 50_000:
    for who, c in s.visit():
        g76_work[who] += c; g76_count[who] += 1
assert abs(g76_work["small"] - g76_work["large"]) <= 2 * 300
print("work:", dict(g76_work), "requests:", dict(g76_count))
```

**Exercise 76.16 (coding).** Many threads ask for the same missing cache entry at the same time. Make sure that the model computes it only once. What must happen if the computation fails?

*Solution.* Keep a dictionary of computations in progress. The first thread enters its key, and later threads with the same key wait for its result. A lock protects the dictionary, but it is **not** held during the computation. Otherwise different keys would block each other. If the computation fails, all waiting threads must be told, and the key must be removed so that the next request can try again. Forgetting the second part blocks a key forever after one error. The version of the model belongs in the key.

```python
class g76_Coalescer:
    def __init__(self, compute):
        self.compute, self.lock, self.done, self.running = compute, threading.Lock(), {}, {}

    def get(self, key):
        with self.lock:
            if key in self.done:
                return self.done[key]
            job, leader = self.running.get(key), False
            if job is None:
                job = self.running[key] = {"ready": threading.Event(), "error": None, "value": None}
                leader = True
        if not leader:
            job["ready"].wait()
        else:
            try:
                job["value"] = self.compute(key)
            except Exception as error:
                job["error"] = error
            with self.lock:
                if job["error"] is None:
                    self.done[key] = job["value"]
                del self.running[key]
            job["ready"].set()
        if job["error"] is not None:
            raise RuntimeError("computation failed") from job["error"]
        return job["value"]

g76_calls, g76_out = Counter(), []
def g76_slow(key):
    g76_calls[key] += 1
    time.sleep(0.05)
    if key == ("v1", "bad") and g76_calls[key] == 1:
        raise ValueError("first try fails")
    return key[1] + "!"
def g76_ask(cache, key):
    try: g76_out.append(cache.get(key))
    except RuntimeError: g76_out.append("error")

cache = g76_Coalescer(g76_slow)
for key in [("v1", "shoe"), ("v2", "shoe"), ("v1", "bad")]:
    threads = [threading.Thread(target=g76_ask, args=(cache, key)) for _ in range(20)]
    for th in threads: th.start()
    for th in threads: th.join()
assert g76_calls[("v1", "shoe")] == g76_calls[("v2", "shoe")] == 1 and g76_out.count("shoe!") == 40
assert "error" in g76_out and cache.get(("v1", "bad")) == "bad!"
print("one computation per key and version")
```

A production version also needs a limit on the waiting time, a time to live and a size limit.

**Exercise 76.17 (coding).** Assign users to a canary. The same user must always get the same version, and when the share grows from 1% to 5%, nobody may move back to the old version.

*Solution.* Turn the user identifier and the name of the release into a number between 0 and 1 with a hash function. The user is in the canary if this number is below the share. When the share grows, everyone who was below the old limit is also below the new one. The name of the release belongs in the hash. Without it, the same 1% of the users would test every release, and their experience would differ from that of others for reasons unrelated to the present one. Python's built-in `hash` for text changes with each start of the program, so use a fixed function.

```python
def g76_in_canary(user, release, share):
    digest = hashlib.sha256(f"{release}:{user}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64 < share

users = range(100_000)
one, five = ({u for u in users if g76_in_canary(u, "r7", f)} for f in (0.01, 0.05))
other = {u for u in users if g76_in_canary(u, "r8", 0.05)}
assert one <= five and abs(len(five) - 5000) < 300
print(f"5% canary: {len(five)} users; also in the next canary: {len(five & other)}")
```

About 5% of 5%, or 250 users, are in both canaries by chance.

**Exercise 76.18 (coding).** Write a monitor that receives the canary's results one by one and answers "continue", "stop" or "accept". Estimate its two error rates.

*Solution.* Add the logarithm of the probability ratio after every request, as derived in the chapter. Once a decision has been made, keep it. The simulation should give rates below the bounds $\alpha/(1-\beta)=0.0625$ and $\beta/(1-\alpha)\approx0.21$, apart from the simulation error.

```python
class g76_Monitor:
    def __init__(self, p0, p1, alpha=0.05, beta=0.2):
        self.fail, self.ok = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
        self.high, self.low = math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))
        self.total, self.answer = 0.0, "continue"

    def add(self, failed):
        if self.answer == "continue":
            self.total += self.fail if failed else self.ok
            if self.total >= self.high: self.answer = "stop"
            elif self.total <= self.low: self.answer = "accept"
        return self.answer

def g76_trial(rate):
    m = g76_Monitor(0.01, 0.02)
    while m.answer == "continue":
        m.add(_g76rng.random() < rate)
    return m.answer

g76_false = sum(g76_trial(0.01) == "stop" for _ in range(2000)) / 2000
g76_missed = sum(g76_trial(0.02) == "accept" for _ in range(2000)) / 2000
assert g76_false < 0.0625 + 0.015 and g76_missed < 0.2106 + 0.03
print(f"false alarms {g76_false:.3f}, missed faults {g76_missed:.3f}")
```

**Exercise 76.19 (coding).** A server has a fixed amount of memory and holds many models of different sizes. Load a model when it is needed and remove those that have not been used for the longest time. A model that is computing at this moment must not be removed.

*Solution.* Keep the loaded models ordered by their last use, and count the running requests of each. To make room, go through the models from the oldest and select those without running requests. Check first whether enough memory can be freed. If not, refuse the request and remove nothing. Removing two models and then failing anyway would only slow down later requests.

```python
class g76_ModelPool:
    def __init__(self, capacity, sizes):
        self.capacity, self.sizes = capacity, sizes
        self.loaded, self.loads = OrderedDict(), 0        # name -> number of running requests

    def acquire(self, name):
        if name not in self.loaded:
            missing = sum(self.sizes[m] for m in self.loaded) + self.sizes[name] - self.capacity
            victims = []
            for m, running in self.loaded.items():
                if missing <= 0: break
                if running == 0:
                    victims.append(m)
                    missing -= self.sizes[m]
            if missing > 0:
                return False
            for m in victims: del self.loaded[m]
            self.loaded[name] = 0
            self.loads += 1
        self.loaded[name] += 1
        self.loaded.move_to_end(name)
        return True

    def release(self, name):
        assert self.loaded[name] > 0
        self.loaded[name] -= 1

pool = g76_ModelPool(10, {"a": 4, "b": 4, "c": 7, "d": 11})
assert pool.acquire("a") and pool.acquire("b")
pool.release("b")
assert not pool.acquire("c") and list(pool.loaded) == ["a", "b"]    # freeing b would not be enough
pool.release("a")
assert pool.acquire("c") and not pool.acquire("d")
print("pool confirmed, loads:", pool.loads)
```

**Exercise 76.20 (debugging).** The service below is correct on a laptop with one user. Under load it is slow, runs out of memory, and gives slightly different answers from the evaluation. Find the faults.

```python
# fragment
@app.post("/predict")
async def predict(request):
    model = Net()
    model.load_state_dict(torch.load("model.pt"))
    image = Image.open(await request.file()).resize((224, 224))
    x = to_tensor(image).unsqueeze(0)
    y = model(x)
    history.append(y)
    return {"label": int(y.argmax())}
```

*Solution.* The model is loaded for each request; load it once at the start. `model.eval()` is missing, so dropout stays active and batch normalization uses the statistics of the single image. This explains the different answers. Gradients are recorded because `torch.inference_mode()` is missing, and `history` stores each output together with everything needed for its gradient, so the memory grows without limit. The computation blocks the event loop of the `async` function: while one image is computed, no other request can even be accepted. Move the computation to a worker with a queue, where dynamic batching can be done too.

Smaller faults follow. The method of resizing and the scaling of the pixels must be the same as in training. The image is not converted to three colour channels, so a grey or transparent picture fails. Nothing limits the size of the uploaded file. `torch.load` on an untrusted file could execute code in older versions; load only trusted files or use a format that holds only numbers. Finally, the answer contains no model version.

**Exercise 76.21 (incident).** A new ranking model was released. After an hour the sales fell, and the team went back to the old model. The sales did not recover. What could be the reason?

*Solution.* First check that the rollback really happened: do the logs show the old version on all replicas and in all regions? Then look for things that the new version left behind. The cache may still hold its results if the key has no version. The feature store may contain values in the new format. The index may have been built with the new encoder and was not switched back. A counter or an online-learned parameter may have been updated by the new version. The last possibility is that the model was never the cause: compare with a group that did not receive the release, and look for a change in prices, stock, or the page itself at the same time. Afterwards, bind all parts into one bundle and practise the rollback.

**Exercise 76.22 (incident).** A database was slow for two minutes. The database is healthy again, but the service in front of it has been failing for half an hour. Why, and what do you do?

*Solution.* The original fault is gone, but the system keeps itself overloaded. During the two minutes many calls failed and were repeated. If each user request now causes three calls, the load stays three times as high, calls continue to time out, and the timeouts cause more repetitions. Reduce the load below the capacity: refuse a large part of the requests at the entrance, or switch off retries. When the queues are empty and calls succeed again, let the traffic back in slowly. For the future, limit retries to 10% of the traffic, pass on deadlines so that expired work is dropped, and add a circuit breaker.

**Exercise 76.23 (design).** *Design the serving of an image safety model. New uploads: 2,000 per second at the peak, and the picture may appear only after the check. Target: p99 below 500 ms. In addition, 3 billion old pictures must be checked again with each new model, within 14 days.*

*Solution.* **Two kinds of work.** The uploads need an online path. The old pictures are a batch job. The same model and the same preprocessing code are used for both.

**Online size.** Suppose a GPU replica handles 300 pictures per second within the target. At 60% use, $2{,}000/180=11.1$, so 12 replicas. In three zones with one allowed to fail, each zone needs 6, together 18. The batcher may wait 10 ms, which is small compared with 500 ms. Decoding the pictures needs a lot of CPU time. Suppose it takes 20 ms on one core. Then the peak keeps $2{,}000\times0.02=40$ cores busy, so measure whether the GPUs wait for the CPUs.

**Batch size.** $3\times10^9$ pictures in 14 days, which are 1,209,600 seconds, are about 2,480 per second. This is more than the online traffic. In batch, a replica can use large batches and no reserve; suppose it reaches 500 per second. Then 5 replicas are enough by arithmetic, and 7 leave room for failures. They can be cheap interruptible machines. At night, free online replicas can help, but online requests always go first. Reading $3\times10^9$ pictures of 200 KB means 600 TB, about 0.5 GB per second, so store small versions of the pictures.

**Failure.** If the check does not answer, the picture must not appear unchecked. Show it to its owner as "being processed", and put it into a queue. This is a product decision and must be agreed on. A decision near the threshold goes to a person.

**Release.** Run the new model in shadow on uploads and compare the decisions by country and type of picture. Check rare but serious categories with a fixed test set, because a canary sees too few of them. Write the batch results under the new version, compare, and switch over at once. Store the version and the score with each picture, so that a new threshold does not require a new computation.

**Follow-up.** *"Can you save half of the GPUs?"* Remove exact copies with a hash of the file before anything is computed. Use a small model first and send only uncertain pictures to the large one. But for a safety system, set the limit of the small model by the number of missed dangerous pictures, not by its average accuracy.

**Exercise 76.24 (design).** *Your company has 300 models from 40 teams. Each team has built its own server. Design a common platform.*

*Solution.* **Start with the needs.** Ask how much traffic each model has, which frameworks are used, and which latency is needed. Usually a few models have most of the traffic. Suppose 20 of the 300 receive 95%.

**What the platform offers.** A team hands over a bundle with the model, the preprocessing, an example input with the expected output, a latency target and an owner. The platform checks it, measures its capacity, and provides the endpoint, batching, scaling, logs, dashboards, shadow, canary and rollback. The interface is the same for all models.

**Placement.** The 20 large models get their own replicas, sized with the formula of this chapter. The other 280 share servers that load models when needed. If one of them has a strict target, it stays loaded permanently, and its team pays for this memory.

**Protection.** Each team has a quota, counted in computing time. Fair queues protect the others from a flood. Models from different teams run in separate processes, because a crash or a memory leak in one must not stop another. Sensitive models get their own machines.

**Cost.** Report the cost of each model to its owner every month, and the date of its last use. Models without traffic for 90 days are switched off after a warning. Such a list often frees more machines than any technical optimization, but this should be measured.

**Introduction.** Do not move all teams at once. Begin with two or three teams, and offer something they lack, such as the automatic canary. Keep an exit for special cases, for example a language model that needs its own engine.

**Trade-off.** A common platform saves work and makes releases safer, but it can be the single point where everything fails. Release the platform itself with canaries and region by region.

### Check the small examples

```python
def g76_check_examples():
    from math import ceil, log, sqrt, exp
    near = lambda a, b, tol=6e-3: abs(a - b) <= tol * max(1, abs(b))
    # batch or online, batch job
    assert 100 * .5 == 50 and 40 * 2 == 80 and 25 * .5 == 12.5 and near(25e6 / 2000 / 7200, 1.74) and near(25e6 / 2000 / 4 / 60, 52)
    # server stages, batching, CPU and GPU
    assert 1 + 40 + 6 + 4 + 8 + 1 == 60 and near(1.6 / .6, 2.67) and 2 / 6 < .4 <= 3 / 7 and 2.5 / .4 * 100 == 625
    # quantization
    assert [round(w / .01) for w in (.52, -1.27, .03)] == [52, -127, 3] and round(.032 / .01) == 3
    assert round(.032 / (.04 / 127)) == 102 and near(102 * .04 / 127, .03213, 1e-5) and near((.03213 - .032) / .032, .004, .001)
    # replicas, autoscaler, cold start
    assert 12_000 / (250 * .6) == 80 and ceil(10 * .9 / .6 - 1e-9) == 15 and 500 * 300 == 150_000 and 150_000 / 500 == 300
    assert near(1 / 1.4, .714) and near(1000 / 1200, .833) and near(1 - (1000 / 1400) / (1000 / 1200), 1 / 7, 1e-9)
    assert near(.999 ** 8, .992) and near(.6 * 2 + .4 * 50, 21.2) and 3 ** 3 == 27
    # releases
    assert 400 * 1000 / 100 == 4000 and 2 ** 10 >= 1000 and near(100 / 9500, .0105)
    pb = 58 / 40_000; se = sqrt(pb * (1 - pb) * 2 / 20_000)
    assert near(se, .000381, 1e-6) and near(.0009 / se, 2.37) and near(.5 * math.erfc(.0009 / se / sqrt(2)), .009, 3e-4)
    num = 1.645 * sqrt(.001 * .999) + .842 * sqrt(.002 * .998)
    assert near(num, .0896, 1e-4) and near((num / .001) ** 2, 8030, .002)
    up, down = log(2), log(.998 / .999)
    assert near(log(16), 2.773) and near(log(.2 / .95), -1.558) and near(-1.558 / down, 1560, .01)
    assert 5 * up + 691 * down >= log(16) and near(.05 / .8, .0625, 1e-9) and near(.2 / .95, .21)
    for f, bad, minutes in [(1, 155_401, 15.5), (.25, 42_901, 17.2), (.05, 12_901, 25.8), (.01, 6901, 69.0)]:
        assert near(5401 + f * 150_000, bad, 1e-6) and near(5401 / (f * 10_000) + 15, minutes, 3e-3)
    # sharing
    assert 30 + 35 + 35 == 100 and 5 * 60 == 300 and 2 * 4096 * 16 == 131_072 and 131_072 / 4096 ** 2 < .01
    s = g76_DRR(100)
    for _ in range(9): s.add("A", 60)
    for _ in range(3): s.add("B", 300)
    assert [len(s.visit()) for _ in range(6)] == [1, 0, 2, 0, 2, 1]
    # cascade, sampling, KV cache
    assert 1 + .2 * 10 == 3 and 776 + 170 == 946 and 784 + 170 == 954 and near((400 + 500) / 1e5, .009, 1e-6)
    assert (0.1 + 0.2) + 0.3 != 0.1 + (0.2 + 0.3) and 2 * 80 * 8 * 128 * 2 == 327_680 and int(60e9 / (327_680 * 4000)) == 45
    # interview answers
    assert ceil(1e5 / 240) == 417 and 3 * 210 == 630 and near(1 - 3550 / 64_000, .94) and near(1 / .85 - 1, .18)
    assert 80 / 10 == 8 and near(8 + 10 / 1.5, 14.67) and int(45 / 1.3) == 34 and ceil(1e5 / 1200) == 84 and near(1 - .99 ** 3, .03)
    # exercises
    assert ceil(40_000 / 162.5) == 247 and ceil(247 / 8) * 10 == 310 and near(2000 / 2240, .89)
    r0, r1 = sqrt(2 * .011 * .989), sqrt(.0099 + .012 * .988)
    assert near(r0, .1475, 1e-4) and near(r1, .1475, 1e-4) and near(((1.645 * r0 + .842 * r1) / .002) ** 2, 33_640, .002)
    assert 24 / 1.6 == 15 and [round(w / (.8 / 127)) for w in (.8, -.35, .004)] == [127, -56, 1]
    assert near(-56 * .8 / 127, -.3528, 1e-4) and near((.8 / 127 - .004) / .004, .57)
    assert 2 * log(3) < log(18) < 3 * log(3) and ceil(log(.1 / .95) / log(.97 / .99)) == 111
    assert ceil(2000 / 180) == 12 and near(3e9 / 1_209_600, 2480) and near(3e9 * 2e5 / 1_209_600 / 1e9, .5, .01)
    return "small examples confirmed"

print(g76_check_examples())
```

## Fundamentals and follow-up

### Deployment and canaries

**Fundamentals.** A canary receives 5% of 20,000 incoming requests during a window. How many requests does it receive on average?

**Follow-up.** A canary is slower, but only after a sudden rise in long requests. How do you find out whether the new version or the different traffic is the reason?

### Worked solutions

**Fundamentals.** If each request goes to the canary with probability 0.05, the mean number is $0.05\cdot20000=1000$. The actual number varies around it with a standard deviation of $\sqrt{20000\cdot0.05\cdot0.95}\approx31$.

**Follow-up.** Compare the canary with the old version among requests of similar length and at similar load. If the difference disappears within these groups, the traffic was the reason. Then divide the latency into waiting, preprocessing and model computation, to see where a remaining difference arises. The cleanest test records a sample of requests and sends the same sample to both versions on the same number of machines. Do not increase the share of the canary until the latency of the long requests is explained.

## Further reading

Daniel Crankshaw et al., "Clipper: a low-latency online prediction serving system" (NSDI 2017), and Christopher Olston et al., "TensorFlow-Serving" (2017), describe general model-serving architectures. Woosuk Kwon et al., "Efficient memory management for large language model serving with PagedAttention" (SOSP 2023), introduces paged KV memory, and Gyeong-In Yu et al., "Orca" (OSDI 2022), iteration-level scheduling. Ying Sheng et al., "S-LoRA: serving thousands of concurrent LoRA adapters" (2023), covers adapter serving. Ron Kohavi, Diane Tang and Ya Xu, *Trustworthy Online Controlled Experiments* (Cambridge, 2020), covers experiments and canary analysis; Olivier Chapelle et al., "Large-scale validation and analysis of interleaved search evaluation" (TOIS 2012), covers interleaving. Betsy Beyer et al., *Site Reliability Engineering* (2016), covers release engineering and load shedding. Chapter 44 derives the inference performance model, Chapter 45 compression, and Chapter 89 the language-model serving platform. For the theory added in this edition: Abraham Wald, *Sequential Analysis* (1947); Ramesh Johari et al., "Always valid inference" ([arXiv:1512.04922](https://arxiv.org/abs/1512.04922)); M. Shreedhar and George Varghese, "Efficient fair queuing using deficit round robin" (SIGCOMM 1995, IEEE/ACM Transactions on Networking 1996); and Ruiqi Lai et al., "TokenScale" ([arXiv:2512.03416](https://arxiv.org/abs/2512.03416)).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D06: Production ML engineering: technical debt and readiness](source:D06); [D11: Large-model inference and serving systems](source:D11).
