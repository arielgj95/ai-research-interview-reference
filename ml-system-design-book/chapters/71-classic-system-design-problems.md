# Classic system design problems, solved for machine-learning engineers

“Design a rate limiter.” Anybody can draw a plausible picture for this in a minute: some servers, a database, a counter. Then the interviewer asks: “What happens if a hundred requests come one second before the counter is reset, and a hundred more one second after?” Or: “Two servers look at the same counter at the same moment. Both see that one request is left. What now?” The picture does not help here. One must follow single requests through the system, with times and numbers.

This chapter does that for the problems that are asked again and again: limiting requests, crawling the web, building a feed, sending messages, selling seats, moving money, sharing a cluster of accelerators, and others. They are called classic because every engineer is expected to know them. Engineers for machine learning are asked them too, for a good reason. A feed is where a recommender lives. A crawler collects the texts for a language model. A rate limiter protects the accelerators. And a scheduler decides whose training runs tonight.

For each problem we go the same way. What does the user want, in one or two sentences? Which numbers follow from it? What is the simplest solution, and which event breaks it? How is it repaired, and what does the repair cost? Where a formula decides something, we derive it. And where a short program makes the idea precise, we write it, because interviews often move from the drawing to the code. The building blocks, such as replication, logs and caches, are explained in Chapter 70, and the general conduct of a design interview in Chapter 68.

## A method that works for all of them

Before the single problems, here is the pattern behind all solutions.

**Begin with a promise and not with a component.** “A customer never gets more than 100 requests per minute” is a promise. “We use Redis” is a component. A promise can be tested. One can ask what happens to it when a machine fails, when a message arrives twice, or when two people act at the same time. Most follow-up questions in interviews are exactly these three.

**Calculate only what decides something.** A day has 86,400 seconds, and for estimates 100,000 is good enough. One million events per day are therefore about 10 per second, which any single machine can handle. A billion are 10,000 per second, and one begins to think about several machines. The peak is often two to three times the average. Then ask which resource is used up first: memory, disk, network or accelerators. The others need no discussion.

**Follow one request, and then break something.** Tell the story of a single request from the click to the answer. After that, repeat the story with one accident in the middle. The answer is lost. The worker dies after the work and before the note “done”. A very popular object is asked for by everybody. If the promise survives these stories, the design is good.

**Say what you give up.** Every solution in this chapter buys something with something else: exactness for memory, freshness for speed, fairness for use of the machines. An answer that names the price sounds more experienced than one that has only advantages.

## Rate limiter

### The task and the first attempt

A service is used by many customers. No customer should be able to use so much that nothing is left for the others, whether on purpose or because of a mistake in their program. So each may send, for example, 100 requests per minute. Whoever sends more gets the answer 429, “too many requests”, together with the number of seconds after which it makes sense to try again. The check must take hardly any time, because it stands before every request.

The first idea is a **fixed window**. For each customer, count the requests since the last full minute, and refuse from the 101st on. At the next full minute, the counter begins at zero. This needs one number per customer. But look at the border. A customer sends 100 requests at 11:59:59 and 100 more at 12:00:01. Both groups are allowed, because they lie in different minutes. So within two seconds the service has received 200 requests, twice the limit.

One can repair this exactly with a **log**: store the time of each request and count those of the last 60 seconds. This is right at every moment, and it needs up to 100 stored times per customer instead of one number. The **sliding window counter** is a compromise. It keeps the counts of the present and the previous minute and assumes that the requests of the previous minute were spread evenly. If 30 percent of the present minute have passed, 70 percent of the previous minute still lie in the last 60 seconds. With 80 requests in the previous minute and 40 in the present one, the estimate is $40+0.7\cdot80=96$, so four more are allowed. If the previous minute was not even, the estimate is somewhat wrong.

### The token bucket

The solution that is used most is a picture from daily life. Each customer has a bucket that can hold $B$ tokens. Every request takes one token out. If the bucket is empty, the request is refused. And tokens drip into the bucket all the time, $r$ per second, until it is full.

A customer who was quiet for a while has a full bucket and may send a short burst of $B$ requests. In the long run nobody gets more than $r$ per second. This is just what one wants, because the requests of real programs come in bursts.

Must a program run all the time and fill millions of buckets? No. When a request comes, we can calculate how much has dripped in since the last one. So two numbers are enough for each customer, the tokens $k$ at the last visit and the time $t_{\text{last}}$ of this visit:

```math
k\leftarrow\min\big(B,\ k+r\thinspace(t-t_{\text{last}})\big).
```

(A relative with a similar name, the **leaky bucket**, works the other way round. Requests go into a queue, and the queue is emptied at a constant rate, like water that drips from a hole. It smooths every burst, but the requests have to wait. It fits when the machine behind it cannot bear any burst at all.)

With $B=3$ and $r=10$ per second, five requests at the same moment give three times “yes” and two times “no”. After 0.1 seconds, one new token has arrived, and the next request is allowed. If too few tokens are there, the same numbers tell how long to wait: the missing tokens divided by $r$. This is the number for the refusal.

The next program compares the token bucket with the sliding window on traffic with two sudden bursts. The limit is 10 requests per second.

```python
import numpy as np, hashlib, heapq, re
rng = np.random.default_rng(3)

# 1. Rate limiters on a bursty arrival stream: token bucket vs sliding-window counter.
class TokenBucket:
    def __init__(self, rate, burst):
        self.rate, self.burst, self.tokens, self.t = rate, burst, burst, 0.0
    def allow(self, t, cost=1.0):
        self.tokens = min(self.burst, self.tokens + self.rate * (t - self.t)); self.t = t
        if self.tokens >= cost:
            self.tokens -= cost; return True
        return False

class SlidingWindowCounter:
    def __init__(self, limit, window):
        self.limit, self.w, self.cur, self.prev, self.start = limit, window, 0, 0, 0.0
    def allow(self, t):
        while t >= self.start + self.w:
            self.prev, self.cur, self.start = self.cur, 0, self.start + self.w
        estimate = self.cur + self.prev * (1 - (t - self.start) / self.w)
        if estimate < self.limit:
            self.cur += 1; return True
        return False

# 60 seconds of traffic at 8 req/s with two 1-second bursts of 50 requests; limit 10 req/s.
times = np.sort(np.concatenate([rng.uniform(0, 60, 480), rng.uniform(10, 11, 50), rng.uniform(40, 41, 50)]))
tb, sw = TokenBucket(rate=10, burst=20), SlidingWindowCounter(limit=10, window=1.0)
a_tb = np.array([tb.allow(t) for t in times]); a_sw = np.array([sw.allow(t) for t in times])
def max_in_any_second(ts):
    return max(np.sum((ts >= s) & (ts < s + 1)) for s in np.arange(0, 60, 0.05))
print(f"admitted: token bucket {a_tb.sum()}, sliding window {a_sw.sum()} of {len(times)}")
print(f"max admitted in any 1 s: token bucket {max_in_any_second(times[a_tb])}, "
      f"sliding window {max_in_any_second(times[a_sw])}")
assert a_tb.sum() <= 10 * 60 + 20
```

In any single second, the bucket admits up to 29 requests, almost its capacity of 20 plus the 10 of one second. The sliding window admits up to 14. It should admit only 10, but its assumption of even traffic is wrong during a burst. So the choice depends on the purpose: if short bursts are harmless, take the bucket. If a contract limits each single second, take the window or the log.

### What a token bucket guarantees

A guarantee is only useful if it can be written down. Take any interval of length $\tau$. At its beginning, the bucket holds at most $B$ tokens. During it, at most $r\tau$ drip in. Every admitted request needs a token, so the number of admitted requests is

```math
A(\tau)\le B+r\tau .
```

In the theory of networks, such an upper bound for every interval is called an **arrival curve**. It holds whatever the customer does. It is what makes a limit useful for planning. Suppose that many customers with the buckets $(B_i,r_i)$ use one machine that begins to work after a delay of at most $T$ and then handles $R$ requests per second. How long can its queue become?

Look at some moment $t$, and let $s$ be the last moment before it at which the queue was empty. Since $s$, at most $\sum_iB_i+\sum_ir_i\thinspace(t-s)$ requests have been admitted. In the same time, the machine has handled at least $R\thinspace(t-s-T)$. The difference is waiting. If the rates of all customers together are at most $R$, the difference is largest at $t-s=T$, and

```math
\text{queue}\le\sum_iB_i+T\sum_ir_i,\qquad\text{waiting time}\le T+\frac{\sum_iB_i}R .
```

(The second follows because the last request of the queue waits for the start, $T$, and for all the bursts before it.) An example: 50 customers with $B=20$ and $r=10$, and a machine with $R=500$ and $T=0.01$. At worst, 1,005 requests wait, and nobody waits longer than $0.01+1000/500=2.01$ seconds. The long time comes from the *bursts* and not from the rates. So if answers must be quick, make the buckets smaller and not only the rates.

There is an even smaller form of the same idea, the **generic cell rate algorithm** from telephone networks. It stores only one time for each customer, the moment at which the bucket would be full again. Call it $F$, and let $I=1/r$ be the time in which one token drips in. If the bucket is full, $F$ lies in the past or is now. Every request moves $F$ by $I$ into the future. A request is allowed if at least one token is there, which means that the missing part is at most $B-1$ tokens: $F\le t+(B-1)I$. Then set $F$ to $\max(F,t)+I$. With $B=3$, three requests at time 0 move $F$ to $I$, $2I$ and $3I$. The fourth finds $F=3I$, which is more than $2I$, and it is refused. This gives the same decisions as the bucket with half the memory.

### Many servers, one limit

Now the service runs on 40 servers, and the requests of one customer reach all of them. If each server had its own bucket with the full limit, the customer would get 40 times the limit. If each had one fortieth, a customer whose requests all land on three servers would be refused much too early.

So the bucket is kept in a common store in memory, such as Redis. Now the second question of the introduction appears. Server 1 reads “one token left”. Server 2 reads “one token left”. Both allow their request and both write “zero”. Two requests have passed with one token. This is a **race**. Reading, deciding and writing must happen as *one* step that nobody can interrupt. In Redis one sends a small script that the store executes as a whole.

This costs a trip through the network for each request, about a millisecond. If this is too much, the servers can count for themselves and exchange their counts from time to time, for example every 100 milliseconds. Between two exchanges, each server knows only an old total. How much too much can get through? At worst, everything that arrives between two exchanges. With $\lambda$ requests per second and an exchange every $\Delta$ seconds, this is about $\lambda\Delta$. Note that the number of servers does not appear in the formula.

```python
import numpy as np, math
# (1) A token bucket (rate r, burst B) admits at most B + r*tau requests in any window of length tau.
rl_rng = np.random.default_rng(7101)
def rl_bucket(times, r, B):
    tokens, last, ok = B, 0.0, []
    for t in times:
        tokens = min(B, tokens + r * (t - last)); last = t
        ok.append(tokens >= 1)
        if ok[-1]: tokens -= 1
    return np.array(ok)
r, B = 10.0, 20.0
times = np.sort(np.concatenate([rl_rng.uniform(0, 100, 900), rl_rng.uniform(30, 31, 200), rl_rng.uniform(70, 72, 300)]))
adm = times[rl_bucket(times, r, B)]
for tau in [0.5, 1.0, 5.0, 20.0]:
    worst = max(np.searchsorted(adm, s + tau, 'left') - i for i, s in enumerate(adm))
    print(f"window {tau:4.1f} s: most admitted {worst:3d}, bound B + r*tau = {B + r * tau:.0f}")
# (2) A global limit of L requests per 1 s window enforced by m servers that share counts every delta s.
def rl_distributed(m, delta, L=1000, rate=3000.0, T=50):
    over = []
    for w in range(T):
        arrivals = np.sort(rl_rng.uniform(0, 1, rl_rng.poisson(rate)))
        server = rl_rng.integers(0, m, len(arrivals))
        known, local, admitted, next_sync = 0, np.zeros(m, int), 0, delta
        for t, s in zip(arrivals, server):
            while t >= next_sync:                      # every server learns the global count
                known += local.sum(); local[:] = 0; next_sync += delta
            if known + local[s] < L:
                local[s] += 1; admitted += 1
        over.append(admitted / L - 1)
    return np.mean(over), np.max(over)
for m, delta in [(1, 0.1), (10, 0.01), (10, 0.1), (50, 0.1)]:
    mean_o, max_o = rl_distributed(m, delta)
    print(f"{m:2d} servers, sync every {delta*1000:4.0f} ms: mean overshoot {mean_o:6.1%}, worst {max_o:6.1%}")
```

The first part of the output confirms the guarantee: in windows of 0.5, 1, 5 and 20 seconds, at most 24, 29, 66 and 210 requests are admitted, just below the bounds of 25, 30, 70 and 220. In the second part, a limit of 1,000 per second meets 3,000 arrivals.

| Servers | Exchange every | Too many, on average | Too many, at worst | $`\lambda\Delta`$ divided by the limit |
|---|---|---|---|---|
| 1 | does not matter | 0 % | 0 % | |
| 10 | 10 ms | 1.3 % | 3.0 % | 3 % |
| 10 | 100 ms | 20.6 % | 30.5 % | 30 % |
| 50 | 100 ms | 21.4 % | 29.1 % | 30 % |

(The number of arrivals varies by chance, so the worst case can lie slightly above $\lambda\Delta$.) There is also a way without any excess. The common store hands out tokens in small packets, for example 10 at a time, and a server uses up its packet before it asks again. Then the total is exact, because a token is given out only once. The price is that some tokens lie unused on quiet servers.

**What if the store fails?** Then one can let everything through (**fail open**) or refuse everything (**fail closed**). If the limit only protects against rude customers, let the requests through, with a rough limit in each server. If it protects accelerators that would collapse, or money, refuse.

### Limits for a language model

A service with a language model limits not only requests but also *tokens* per minute, because one request with 100,000 tokens costs more than a thousand short ones. Here is a new difficulty. When the request arrives, nobody knows how long the answer will be.

The usual solution works like a deposit in a hotel. At the start, reserve the length of the prompt plus the largest answer that the customer has allowed. At the end, give back what was not used. This has a pleasant side effect: a customer who always allows 30,000 tokens although 500 would be enough blocks their own budget and has a reason to state honest numbers.

The program below contains the bucket with a waiting time and this reservation. Pay attention to three details. If the token bucket refuses, the request that was already taken from the other bucket is given back. A second message “finished” for the same request changes nothing. And a request that is larger than the whole bucket gets the answer “larger than the limit” instead of a waiting time, because waiting would never help.

```python
class TokenBucket:                                              # two numbers per customer: tokens left, and when we last looked
    def __init__(self, rate, size): self.rate, self.size, self.tokens, self.seen = rate, size, size, 0.0
    def _refill(self, now): self.tokens = min(self.size, self.tokens + self.rate * (now - self.seen)); self.seen = now
    def take(self, amount, now):
        """0 if allowed; otherwise the seconds until it would be; None if it can never be."""
        self._refill(now)
        if amount > self.size: return None
        if self.tokens >= amount: self.tokens -= amount; return 0.0
        return (amount - self.tokens) / self.rate
    def give_back(self, amount, now): self._refill(now); self.tokens = min(self.size, self.tokens + amount)

class LanguageModelLimit:                                        # requests AND tokens per minute; the length of the answer is unknown at the start
    def __init__(self, requests_per_minute, tokens_per_minute):
        self.requests = TokenBucket(requests_per_minute / 60, requests_per_minute); self.tokens = TokenBucket(tokens_per_minute / 60, tokens_per_minute); self.open = {}
    def start(self, number, prompt, most_output, now):
        if number in self.open: return "already running"
        wait_r = self.requests.take(1, now)
        if wait_r: return f"wait {wait_r:.0f} s (requests)"
        wait_t = self.tokens.take(prompt + most_output, now)
        if wait_t != 0: self.requests.give_back(1, now); return "larger than the limit" if wait_t is None else f"wait {wait_t:.0f} s (tokens)"
        self.open[number] = prompt + most_output; return "allowed"
    def finish(self, number, used, now):
        reserved = self.open.pop(number, None)                   # a second "finished" message changes nothing
        if reserved is not None: self.tokens.give_back(reserved - used, now)

b = TokenBucket(rate=10, size=3); print("burst of five at once:", [b.take(1, 0.0) for _ in range(5)], "| 0.1 s later:", b.take(1, 0.1))
limit = LanguageModelLimit(requests_per_minute=60, tokens_per_minute=60_000)
print("A:", limit.start("A", prompt=2_000, most_output=30_000, now=0)); print("B:", limit.start("B", prompt=2_000, most_output=30_000, now=0))
limit.finish("A", used=2_500, now=5); limit.finish("A", used=2_500, now=5); print("A used only 2,500 tokens. B again:", limit.start("B", 2_000, 30_000, now=5))
print("C:", limit.start("C", 1_000, 90_000, now=6)); assert limit.requests.tokens > 57
```

Request A reserves 32,000 tokens and really uses 2,500. While it runs, B must wait. After A is finished, B is allowed at once.

## A gateway for several language models

### The task

The following design is reported from an interview at Harvey *(PracHub, 2026, in our wording)*. Several products of a company use language models of several providers. Each provider limits the requests and the tokens per minute. Build a gateway between them. The important products must never be slowed down because of the others, and still as much of the paid capacity as possible should be used. It must work for answers that are streamed word by word.

### Why priority alone is not enough

The first idea is a queue for each class of importance, and the gateway always serves the most important class first. This seems to solve the problem. It does not, and the reason is time. The limit counts the tokens of the last 60 seconds. Suppose that at 2:00:00 no important request is waiting, and a nightly job hands over 400 requests. They use up the complete budget of the minute at once. At 2:00:05 an important request arrives. It is first in the queue, and still it must wait almost a minute, because the budget of this minute is gone. Priority decides who is next. It cannot take back what has been given away.

The remedy is **headroom**: the less important classes may only use a part of the budget. In the next program, class 1 must leave 20 percent free and class 2 must leave 50.

```python
from collections import deque
class Gateway:
    """Three classes share a provider's budget of tokens per minute. Class 0 may use all of it; the others must leave headroom for those above."""
    def __init__(self, tokens_per_minute, headroom=(0.0, 0.2, 0.5), longest_queue=(200, 200, 1000)):
        self.budget, self.headroom, self.longest = tokens_per_minute, headroom, longest_queue
        self.queues, self.used, self.recent, self.done = [deque() for _ in headroom], 0, deque(), {}
    def _forget(self, now):                                       # what was started more than 60 seconds ago no longer counts
        while self.recent and self.recent[0][0] <= now - 60: self.used -= self.recent.popleft()[1]
    def arrive(self, cls, tokens, now, patience):
        if len(self.queues[cls]) >= self.longest[cls]: return self._note(cls, "refused at once")
        self.queues[cls].append((now, tokens, now + patience))
    def _note(self, cls, what, wait=0): self.done.setdefault((cls, what), []).append(wait)
    def run(self, now):
        self._forget(now)
        for cls, q in enumerate(self.queues):                     # the most important class first
            while q:
                since, tokens, until = q[0]
                if now > until: q.popleft(); self._note(cls, "waited too long"); continue
                if self.used + tokens > self.budget * (1 - self.headroom[cls]): break
                q.popleft(); self.used += tokens; self.recent.append((now, tokens)); self._note(cls, "served", now - since)
def day(headroom):
    g = Gateway(600_000, headroom)                                # each request needs 2,000 tokens, so the provider allows 300 per minute
    for t in range(1800):                                         # half an hour, second by second
        for _ in range(3 if 600 <= t < 720 else 1): g.arrive(0, 2_000, t, patience=5)         # people who wait; three times as many in minutes 10 to 12
        if t % 2 == 0: g.arrive(1, 2_000, t, patience=60)                                     # a background feature
        if t % 300 == 0:
            for _ in range(400): g.arrive(2, 2_000, t, patience=1200)                         # every five minutes a nightly job sends 400 at once
        g.run(t)
    return g.done
for name, h in (("no headroom", (0, 0, 0)), ("headroom 0, 20 and 50 percent", (0, .2, .5))):
    d = day(h); print(name)
    for cls in range(3):
        n = {w: len(d.get((cls, w), [])) for w in ("served", "waited too long", "refused at once")}; total = sum(n.values()); w = sorted(d.get((cls, "served"), [0]))
        print(f"   class {cls}: served {n['served'] / total:4.0%} of {total}, half of them within {w[len(w) // 2]:3d} s, gave up {n['waited too long']}, refused {n['refused at once']}")
```

| | Urgent requests served | Nightly job |
|---|---|---|
| No headroom | 90 % (202 gave up) | All, at once |
| Headroom of 0, 20 and 50 percent | 100 % | Half of them wait more than 5 minutes; some still wait at the end |

The price is visible in the second column. The nightly job gets less, although the reserve is sometimes not needed. Good systems adapt the headroom: small at night, when nobody is awake, and larger in the morning.

### The rest of the design

**Choosing a provider.** For each provider, the gateway knows the free part of its limits, the recent time to the first word, the error rate and the price. It removes those that are not allowed for this product, for example because of the place where the data are stored. Among the others, it takes the one with the most free capacity, or the cheapest one that is fast enough.

**When a provider refuses or fails.** If the answer is “too many requests”, our own counter was wrong, perhaps because another system uses the same account. So believe the provider: stop for as long as it says, and correct the counter. If it fails, send the request to another provider. For a streamed answer there is a sharp line. Before the first word has reached the user, a change is invisible. After it, another model would continue in another way, so one either starts again visibly or ends with an error.

**What a stream costs.** A long answer holds a place for a minute. So count also the running streams, and not only the requests per minute. If the user closes the window, cancel the request at the provider. Otherwise one pays for words that nobody reads.

**Several copies of the gateway** share the limits of the provider, which is the problem of the last section. Tokens are handed out to the copies in small packets, and first to those with urgent requests.

**If everything together is not enough**, for example because all urgent products have a peak at the same time, no scheduler helps. Then the promise “never slowed down” is impossible, and one should say this to the interviewer. What remains is a decision: smaller models for some requests, shorter answers, or more paid capacity.

## Unique ID generation

### Numbers without asking anybody

Every event, order and request needs a number that nobody else has. The simplest source is one database that counts: 1, 2, 3. All machines would have to ask it, so it limits the speed of everything and stops everything if it fails. In addition, consecutive numbers tell a competitor how many orders we have per day.

Can many machines produce numbers without asking each other? The layout that Twitter published under the name **Snowflake** divides 64 bits into parts. 41 bits contain the milliseconds since some fixed date, 10 bits the number of the machine, and 12 bits a counter within the millisecond. (One bit stays zero, so that the number is positive.) Two machines never produce the same number, because the middle part differs. One machine never repeats itself, because either the time or the counter has moved on.

What do the sizes allow? $2^{41}$ milliseconds are 69.7 years. $2^{10}=1{,}024$ machines can take part. Each can produce $2^{12}=4{,}096$ numbers per millisecond, about 4 million per second. And since the time stands at the front, larger numbers are younger. This is practical for databases, which can append new rows at the end.

The weak point is the clock. If the clock of a machine is set back by 5 milliseconds, the machine could produce numbers that it has already given out. So it must remember the last time it used, and wait until the clock has passed it. And the machine numbers must be distributed by a service that never gives the same number to two living machines (Chapter 70, leases). Between machines, the order is only as good as the clocks agree.

### Random numbers and the birthday problem

Would it not be simpler to take a random number? Then nobody needs a clock or a machine number. But two machines could draw the same one. How likely is this?

There are $2^b$ possible numbers. The second draw differs from the first with probability $1-1/2^b$. The third differs from both with $1-2/2^b$, and so on. All $n$ numbers are different with the probability $\prod_{i=1}^{n-1}(1-i/2^b)$. For small $x$, $1-x$ is almost $e^{-x}$, and in a product the exponents add up. The sum $1+2+\dots+(n-1)$ is $n(n-1)/2$, which is almost $n^2/2$. So

```math
P(\text{at least two are equal})\approx1-e^{-n^2/2^{b+1}} .
```

The probability grows with the *square* of $n$, because every pair is a chance for an accident. This is known as the birthday problem: among only 23 people, two have the same birthday with probability one half. As a rule, accidents become likely when $n$ reaches about $2^{b/2}$.

```python
# Birthday bound: n random b-bit identifiers collide with probability about 1 - exp(-n^2 / 2^(b+1)).
id_rng = np.random.default_rng(7102)
def id_collision(n, b): return -math.expm1(-n * n / 2 ** (b + 1))
for n, b in [(10**9, 64), (10**10, 64), (10**12, 122)]:
    print(f"{n:.0e} random {b}-bit ids: P(collision) = {id_collision(n, b):.2e}")
trials, n, b = 3000, 20_000, 28
sim = np.mean([len(np.unique(id_rng.integers(0, 2**b, n, dtype=np.uint64))) < n for _ in range(trials)])
print(f"check with {n} ids of {b} bits: formula {id_collision(n, b):.3f}, simulated {sim:.3f}")
```

With 64 random bits, one billion numbers contain a pair with probability 2.7 percent, and ten billion with 93 percent. So 64 random bits are too few for the events of a large company. The usual **UUID** has 122 random bits. A thousand billion of them collide with probability $9\cdot10^{-14}$, which one may ignore. A newer form, UUIDv7, puts the time in front and 74 random bits behind it, and so joins both ideas.

For machine learning, one rule about numbers is more important than their format. Give the number *at the source*, once, and carry it through all systems. The number of an event makes it possible to ignore repetitions. The number of a request joins the prediction with the click that comes an hour later (Chapter 72).

## URL shortener

Somebody has a very long address and wants a short one that leads to the same page. Creating is rare, and following is frequent, perhaps a hundred times as often.

**Numbers.** With 100 million new addresses per month, there are $10^8/(30\cdot86{,}400)\approx40$ per second, and 4,000 visits per second. In five years, 6 billion entries of 500 bytes are collected, or 3 TB. How long must the short name be? With 26 small letters, 26 capitals and 10 digits, there are 62 signs. Seven of them give $62^7=3.5\cdot10^{12}$ names, almost 600 times as many as we need. Six would give 57 billion, also enough.

**Creating names.** One way takes a unique number and writes it in the number system with 62 signs, as we write numbers with 10. For example, $125=2\cdot62+1$, so it becomes “21”. This never collides. But the names are then consecutive, and a curious person can try the next one and see what others have shortened. So mix the number first with a function that can be reversed, or draw seven random signs. In the second case the store must insert the name only if it does not exist yet, as one indivisible step. With 6 billion of 3,500 billion names used, a random name is taken with probability 0.17 percent, so a second attempt is rarely needed.

**Following a name** is a lookup by key: a cache for the popular ones, and behind it a store that is divided by the name. The answer to the browser is a redirect, and here is a small question with consequences. The code 301 means “moved for ever”. The browser remembers it and next time goes directly to the target, which saves us work, but we never learn of the second visit. The code 302 means “for now”, so each visit reaches us and can be counted. Whoever wants statistics takes 302.

**What is really hard** is abuse. Short names hide where a link leads, so they are popular for fraud. A model judges new addresses (Chapter 81), and each name must be blockable within seconds, also in the caches.

## Distributed key–value store

The task sounds simple: `put(key, value)` and `get(key)`, but for more data than one machine can hold, and without a break when machines fail. All parts of the answer are explained in Chapter 70, so here we only put them together, in the order of the questions that arise.

*Where does a key live?* Machines and keys are placed on a ring by a hash, and a key belongs to the next machines clockwise. If a machine is added, only its neighbours give something away (consistent hashing). *What if a machine fails?* Each key is stored on $n$ machines, for example three. *When is a write finished?* When $w$ of them have confirmed. *How many are asked when reading?* $r$ of them. If $r+w>n$, for example with 2, 2 and 3, the machines of a read and those of an earlier write have at least one in common, so the read meets the newest finished value. *What happens on each machine?* A write goes into a log and into a sorted table in memory, which is written to disk from time to time (an LSM tree).

*What if one of the three machines is away for a minute?* A neighbour accepts its writes and hands them over later (**hinted handoff**). *What if copies differ nevertheless?* They compare trees of checksums (**Merkle trees**) and exchange only the parts that differ. *What if two people change the same key at the same time on different machines?* Version vectors show that neither change knew of the other. Then either the application joins the two, as with shopping carts, or the later one wins, and the other is lost.

The interesting part of the interview is the choice of the numbers. A store for features (Chapter 73) wants quick reads and can live with a value that is a second old: $n=3$, $w=2$, $r=1$. A store for the permissions of users wants the newest value: $w=2$, $r=2$. If the machines are divided into two halves that cannot reach each other, the first can go on answering on both sides, and the second must refuse on one side.

And there is the question of the very popular key. All the hashing in the world puts one key on three machines. If a million people ask for the same key, use caches in front, or store it under ten names, such as “key#0” to “key#9”, and let each reader choose one at random.

## Web crawler

### The task and its size

A crawler starts with some known pages, downloads them, finds the links on them, and goes on with the new pages. The result feeds a search engine or becomes text for training a language model. The idea fits into one sentence. The difficulties come from the web itself: it is huge, it changes, it contains traps, and its servers belong to other people.

One billion pages per month are about 400 per second. With 500 KB per page, pictures included, these are 200 MB per second and 500 TB per month. A single download takes perhaps half a second, most of it waiting for a far server. So 400 pages per second need about $400\cdot0.5=200$ downloads at the same time. This is not much for a few machines. The network and the disks are the larger items.

### The frontier: which page is next?

The heart of a crawler is the list of pages that are known and not yet visited, the **frontier**. A simple queue would work badly. If a page of a shop contains 500 links to the same shop, a queue would send 500 requests to its server at once. This is rude, and it can bring a small server down. So there are two questions, and they should be answered separately. *Which page is worth the most?* And *which server may be asked now?*

The solution of the crawler Mercator (1999) keeps one queue for each server, in the order of importance, and in addition a list of servers sorted by the time at which each may be asked again. A worker takes the first server of this list. If its time has come, the worker downloads the best page of its queue and enters the server again with “now plus two seconds”. If the time has not come, the worker waits, and then no other server is ready either.

Before a page enters the frontier, its address is brought into a normal form. `http://B.org/x?utm_source=a` and `http://b.org/x` are the same page. Capital letters in the server name, a slash at the end, the part after “#” and session numbers are removed. Then the crawler checks whether the address has been seen. For billions of addresses, this can be a Bloom filter (Chapter 70), which needs little memory and sometimes says “seen” by mistake, so that a few pages are lost.

**Traps** are pages that produce new pages without end. A calendar with a link “next day” leads to the year 9999. Nobody needs to intend harm. So limit the depth, the length of an address, and the number of pages per server.

```python
import heapq
from urllib.parse import urljoin, urlsplit, urlunsplit, parse_qsl, urlencode

def normal(base, link):                                          # one page, one name
    u = urlsplit(urljoin(base, link)); host = (u.hostname or "").lower()
    query = urlencode(sorted((k, v) for k, v in parse_qsl(u.query) if k not in {"session", "utm_source"}))
    return urlunsplit((u.scheme.lower(), host, u.path.rstrip("/") or "/", query, "")) if u.scheme in ("http", "https") and host else None

class Frontier:                                                  # per host: a queue of pages and the time of the next permitted visit
    def __init__(self, pause=2.0, per_host=1000, depth=5): self.pause, self.per_host, self.depth = pause, per_host, depth; self.seen, self.queues, self.ready, self.count = set(), {}, [], {}
    def add(self, url, depth, importance, now):
        host = urlsplit(url).hostname
        if url in self.seen or depth > self.depth or self.count.get(host, 0) >= self.per_host: return
        self.seen.add(url); self.count[host] = self.count.get(host, 0) + 1
        if host not in self.queues: self.queues[host] = []; heapq.heappush(self.ready, (now, host))
        heapq.heappush(self.queues[host], (-importance, depth, url))
    def next(self, now):                                         # (page, depth), or the time to wait for, or None if nothing is left
        while self.ready:
            t, host = self.ready[0]
            if t > now: return t
            heapq.heappop(self.ready)
            if not self.queues[host]: del self.queues[host]; continue
            _, depth, url = heapq.heappop(self.queues[host]); heapq.heappush(self.ready, (now + self.pause, host)); return url, depth

WEB = {"http://a.org/": ["/news", "/news/", "http://B.org/x?utm_source=a", "/cal?day=1"], "http://a.org/news": ["/", "http://c.org/"], "http://b.org/x": ["http://a.org/#top"], "http://c.org/": ["mailto:me@c.org"]}
def links(url):                                                  # stands for downloading and reading a page; the calendar never ends
    u = urlsplit(url); return [f"/cal?day={int(dict(parse_qsl(u.query))['day']) + 1}"] if u.path == "/cal" else WEB.get(url, [])
f, now, visits = Frontier(pause=2.0, per_host=6), 0.0, []; f.add("http://a.org/", 0, 1.0, now)
while (step := f.next(now)) is not None:
    if isinstance(step, float): now = step; continue             # nothing is permitted yet: wait
    url, depth = step; visits.append((now, url))
    for l in links(url):
        n = normal(url, l)
        if n: f.add(n, depth + 1, 1 / (depth + 1), now)
    now += 0.1                                                   # time of one download
for t, u in visits: print(f"{t:5.1f} s  {u}")
by_host = {}
for t, u in visits: by_host.setdefault(urlsplit(u).hostname, []).append(t)
assert all(y - x >= 2 for ts in by_host.values() for x, y in zip(ts, ts[1:])) and len({u for _, u in visits}) == len(visits)
```

Follow the output. The crawler visits `a.org` at time 0 and then goes to `b.org`, because `a.org` must rest for two seconds. The address with the advertising part is recognized as the same page. The endless calendar stops at the allowed depth. The two assertions at the end check the promises: between two visits of a server there are at least two seconds, and no page is visited twice.

Every server can state in a file `robots.txt` what a crawler may read. This file is read before the first page and remembered for a day. For texts that train models, more has to be recorded: from where each text comes, when, and which rules were valid then, so that it can be removed later (Chapter 90).

One small thing often becomes the bottleneck. Before each download, the name of the server must be translated into a network address by the **DNS**, the telephone book of the internet. This can take longer than a download. So the crawler remembers the answers in a store of its own for some hours.

If one machine is not enough, the servers of the web are divided over our machines by a hash of the server name. Then everything about one server, its queue and its time, lies on one machine, and no coordination is needed.

### The same task with threads

A smaller version of this problem is reported from Anthropic as a programming round *(PracHub, 2026, in our wording)*: “Here is a function that returns the links of a page. Visit all pages of the same server. First with one thread, then make it fast.” The politeness is usually left out, and the subject is correct work with several threads.

Three questions decide. *Who may change the list of seen pages?* If all threads do, each check “not seen, so add it” must be protected, because two threads could both find a page “not seen”. The simplest solution lets only the *main* thread touch the list, while the others only download. *When are we finished?* Not when the queue is empty, because a running download may bring new links. We are finished when nothing is queued *and* nothing is running. *What if a page fails?* It is noted, and the others go on.

```python
import threading, time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
def crawl(start, get_links, workers=8, limit=10_000):
    """All pages of the start page's host. Only the main thread touches `seen`, so no lock is needed; the workers only download."""
    host = lambda u: u.split("/")[2]; seen, order, failed = {start}, [], []
    with ThreadPoolExecutor(workers) as pool:
        running = {pool.submit(get_links, start): start}
        while running:                                            # finished exactly when nothing runs, because only running work can create new work
            ready, _ = wait(running, return_when=FIRST_COMPLETED)
            for job in ready:
                url = running.pop(job)
                try: found = job.result()
                except Exception: failed.append(url); continue    # one broken page must not stop the crawl
                order.append(url)
                for link in found:
                    link = link.split("#")[0]
                    if link not in seen and host(link) == host(start) and len(seen) < limit: seen.add(link); running[pool.submit(get_links, link)] = link
    return order, failed
calls, lock = {}, threading.Lock()
def fake_download(url):                                           # a tree of pages with links back; each download takes 10 ms
    with lock: calls[url] = calls.get(url, 0) + 1
    time.sleep(.01); n = int(url.rsplit("/", 1)[1])
    if n == 13: raise OSError("server error")
    return [f"http://site.org/{m}#part" for m in (2 * n + 1, 2 * n + 2, 0) if m < 300] + ["http://other.org/1"]
times = {}
for workers in (1, 8, 32):
    calls.clear(); t = time.time(); order, failed = crawl("http://site.org/0", fake_download, workers); times[workers] = time.time() - t
    assert max(calls.values()) == 1 and failed == ["http://site.org/13"]; print(f"{workers:2d} workers: {len(order)} pages, {len(failed)} failed, no page twice")
assert times[1] > 3 * times[8]; print("8 workers are more than 3 times as fast as one")
```

Downloading is waiting, so many threads help although Python executes only one of them at a time. While one waits for the network, another can work. If each page needed a long *calculation*, one would use several processes. With 32 workers, the program is not four times faster than with 8, because in the beginning only a few pages are known.

### Finding copies

A large part of the web is copies: mirrors, the same news on a hundred sites, the same manual with another header. Exact copies are found by a hash of the text. But one changed word gives a completely different hash. How do we find *almost* equal texts among billions, without comparing all pairs?

First we need a measure. Cut each text into all sequences of five words, called **shingles**. The **Jaccard similarity** of two texts is the number of common shingles divided by the number of different shingles in both. Equal texts have 1 and unrelated ones almost 0.

Now comes a beautiful trick, **MinHash** (Broder, 1997). Take a hash function, apply it to all shingles of a text, and keep only the *smallest* value. What is the probability that two texts have the same smallest value? Think of all different shingles of both texts together. The hash puts them into a random order, and each of them is equally likely to be the first. The two smallest values agree exactly if this first shingle belongs to both texts. So the probability is the number of common shingles divided by the number of all, which is the Jaccard similarity:

```math
P\big(\min h(A)=\min h(B)\big)=\frac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}=J(A,B).
```

With 128 different hash functions, the share of equal minimums estimates the similarity. A text of any length is now represented by 128 numbers.

We still cannot compare all pairs. So divide the 128 numbers into $b$ bands of $r$ numbers each. Two texts become **candidates** if at least one band is completely equal. For the similarity $s$, one band is equal with probability $s^r$. No band is equal with probability $(1-s^r)^b$. So

```math
P(\text{candidate})=1-(1-s^r)^b .
```

With 16 bands of 8 numbers, a pair with similarity 0.5 becomes a candidate in 6 percent of the cases, with 0.7 in 61 and with 0.9 practically always. The curve has the form of an S, and $b$ and $r$ decide where it rises. Since equal bands can be found by sorting or by a table, the work grows with the number of texts and not with the number of pairs.

**SimHash** is an alternative with only 64 bits per text. Each shingle votes on each of the 64 bits according to its own hash, and the majority decides. Similar texts have mostly the same voters, so few bits differ. In a study of 8 billion pages, texts with at most 3 different bits were treated as copies (Manku et al., 2007).

```python
# 2. Near-duplicate detection: SimHash Hamming distance and MinHash Jaccard estimates.
def shingles(text, k=5):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}

def h64(s, salt=""):
    return int.from_bytes(hashlib.blake2b((salt + s).encode(), digest_size=8).digest(), "big")

def simhash(features):
    v = np.zeros(64)
    for f in features:
        bits = h64(f)
        v += np.array([1 if bits >> i & 1 else -1 for i in range(64)])
    return sum(1 << i for i in range(64) if v[i] > 0)

def minhash(features, n=128):
    return np.array([min(h64(f, str(i)) for f in features) for i in range(n)])

vocab = [f"w{i}" for i in range(2000)]
base = " ".join(rng.choice(vocab, 400))
words = base.split()
near = " ".join(w if rng.random() > 0.03 else rng.choice(vocab) for w in words)   # 3% words changed
other = " ".join(rng.choice(vocab, 400))
S = {name: shingles(t) for name, t in [("base", base), ("near", near), ("other", other)]}
for name in ["near", "other"]:
    jac = len(S["base"] & S[name]) / len(S["base"] | S[name])
    est = np.mean(minhash(S["base"]) == minhash(S[name]))
    ham = bin(simhash(S["base"]) ^ simhash(S[name])).count("1")
    print(f"{name:5s}: Jaccard {jac:.3f}, MinHash estimate {est:.3f}, SimHash Hamming distance {ham}")

# LSH banding: probability that a pair with similarity s becomes a candidate.
b, r = 16, 8
for s in [0.3, 0.5, 0.7, 0.8, 0.9]:
    print(f"s={s:.1f}: P(candidate) = {1 - (1 - s**r)**b:.3f}")
```

In the text with 3 percent changed words, about 18 percent of the shingles are lost, because each word belongs to five of them. The similarity is 0.82, and MinHash estimates 0.81. The SimHash values differ in 7 of 64 bits, and for an unrelated text in 30, close to the 32 that chance would give.

### How often should a page be visited again?

A stored copy becomes old. Suppose that we can make 1,000 visits per day for 1,000 pages. Some pages change every hour, others once per year. It seems natural to visit pages in proportion to how often they change. Let us check this.

Suppose that a page changes at random moments, $\lambda$ times per day on average. If we have just copied it, the copy is still right after the time $t$ with probability $e^{-\lambda t}$. We come again after the interval $I=1/f$, where $f$ is the number of visits per day. The average share of time in which the copy is right is the mean of this function over the interval:

```math
F(\lambda,f)=\frac1I\int_0^Ie^{-\lambda t}\thinspace dt=\frac{1-e^{-\lambda I}}{\lambda I}=\frac f\lambda\Big(1-e^{-\lambda/f}\Big).
```

For a page that changes once per day and is visited once per day, this is $1-e^{-1}=63$ percent. A page that changes 100 times per day is right for only 1 percent of the time with one visit, and with two visits for 2 percent. Each additional visit to it brings almost nothing.

How should the budget be divided so that the sum of all $F$ is as large as possible? Suppose that an additional visit is worth more on page A than on page B. Then we move a visit from B to A and gain. So at the best division, one more visit is worth the *same* on every visited page. The value of one more visit is the derivative. With $x=\lambda/f$,

```math
\frac{\partial F}{\partial f}=\frac{1-e^{-x}-x\thinspace e^{-x}}\lambda .
```

This value is largest at the very first visits. For $f\to0$, $x$ becomes large and the value approaches $1/\lambda$. So for a page that changes very often, even the first visit is worth little. If the common value for all pages is $\mu$, then pages with $1/\lambda<\mu$ get *no* visit at all. This result of Cho and Garcia-Molina (2003) surprises everybody at first.

```python
# Crawl budget: page i changes as a Poisson process with rate lam_i and is revisited every 1/f_i days.
# Its expected freshness is F(lam, f) = (f/lam) * (1 - exp(-lam/f)). Maximize sum F subject to sum f = budget.
cr_rng = np.random.default_rng(7103)
cr_lam = np.exp(cr_rng.uniform(np.log(0.01), np.log(10.0), 1000))   # changes per day, log-uniform
cr_budget = 1000.0                                                   # page visits per day
def cr_fresh(lam, f):
    f = np.maximum(f, 1e-12)
    return f / lam * -np.expm1(-lam / f)
def cr_dF(lam, f):                                                   # derivative of F with respect to f
    x = lam / f
    return (-np.expm1(-x) - x * np.exp(-x)) / lam
def cr_optimal(lam, budget):
    def alloc(mu):                         # f_i with dF/df = mu; dF/df falls from 1/lam (f -> 0) to 0, so
        lo = np.full_like(lam, 1e-9)       # pages with 1/lam <= mu get no visits at all
        hi = np.full_like(lam, 1e6)
        for _ in range(100):
            mid = np.sqrt(lo * hi); up = cr_dF(lam, mid) > mu
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return np.where(1 / lam <= mu, 0.0, lo)
    lo, hi = 1e-8, 1e3
    for _ in range(60):                    # bisect on the Lagrange multiplier mu
        mu = math.sqrt(lo * hi)
        lo, hi = (mu, hi) if alloc(mu).sum() > budget else (lo, mu)
    return alloc(hi)
uniform = np.full_like(cr_lam, cr_budget / len(cr_lam))
proportional = cr_budget * cr_lam / cr_lam.sum()
optimal = cr_optimal(cr_lam, cr_budget)
for name, f in [("uniform", uniform), ("proportional to change rate", proportional), ("optimal (Lagrange)", optimal)]:
    print(f"{name:28s}: mean freshness {cr_fresh(cr_lam, f).mean():.3f}, visits {f.sum():.0f}")
fast = cr_lam > np.quantile(cr_lam, 0.9)
print(f"optimal policy: share of budget to the 10% fastest-changing pages {optimal[fast].sum() / cr_budget:.3f}; "
      f"pages never revisited {np.mean(optimal == 0):.3f} (all with change rate above {cr_lam[optimal == 0].min():.2f}/day)")
```

| Division of the visits | Copies that are right, on average |
|---|---|
| Equally | 71.9 % |
| In proportion to the changes | 54.2 % |
| Best division | 75.6 % |

The natural idea is the worst of the three. It spends most visits on pages that are outdated again a few minutes later. The best division never visits the 4 percent of the pages that change more than 7.3 times per day. (In the calculation all pages are equally important. In reality, multiply $F$ by an importance. And a front page of a newspaper is visited for another purpose: to find new links quickly.)

One practical difficulty remains. We do not know $\lambda$. A visit only shows *whether* the page has changed, and not how often. A page that was different in each of ten daily visits may change once or fifty times per day. So the simple estimate “changes seen per visit” is too low for quick pages.

## News feed

### Two ways to fill a feed

Ann follows 300 people. When she opens the application, she wants to see their newest posts, the best first, within 200 milliseconds. There are 500 million users per day who open their feed 10 times. That makes $5\cdot10^9/86{,}400\approx58{,}000$ feeds per second.

There are two opposite solutions. In the first, a post is copied into the **inbox** of each follower at the moment when it is written. Reading is then very quick, because the feed is ready. This is **fan-out on write**, or push. In the second, nothing is copied. When Ann opens the feed, the system fetches the newest posts of her 300 people and joins them. This is **fan-out on read**, or pull.

With 100 million posts per day and 300 followers on average, push needs $3\cdot10^{10}$ entries per day, or 350,000 per second. That is possible. But one person has 200 million followers. If the system can write a million entries per second, a single post of this person needs 200 seconds, and all other posts wait behind it. And most of these entries are never read, because many followers do not come today.

So one mixes the two. Posts of ordinary people are pushed. Posts of the few very large accounts are not copied. They are fetched when a feed is read, and joined with the inbox. A small program shows how little is needed for this.

```python
import heapq, itertools
class Feed:
    """Posts of ordinary authors are copied into the inboxes of the followers; posts of very large accounts are fetched when somebody reads."""
    def __init__(self, large=3, keep=100): self.large, self.keep = large, keep; self.followers, self.follows, self.posts, self.inbox, self.gone = {}, {}, {}, {}, set(); self.number = itertools.count(1); self.writes = 0
    def follow(self, who, author): self.followers.setdefault(author, set()).add(who); self.follows.setdefault(who, set()).add(author)
    def is_large(self, author): return len(self.followers.get(author, ())) >= self.large
    def post(self, author):
        n = next(self.number); self.posts.setdefault(author, []).append(n)
        if not self.is_large(author):
            for w in self.followers.get(author, ()): self.inbox.setdefault(w, []).append((n, author)); del self.inbox[w][:-self.keep]; self.writes += 1
        return n
    def delete(self, n): self.gone.add(n)                        # one mark instead of a search through all inboxes
    def newest(self, author): return ((n, author) for n in reversed(self.posts.get(author, [])))
    def read(self, who, k=5):
        mine = self.follows.get(who, set()); lists = [reversed(self.inbox.get(who, []))] + [self.newest(a) for a in mine if self.is_large(a)]
        out, last = [], None
        for n, a in heapq.merge(*lists, reverse=True):           # each list runs from new to old; the merge touches only what is needed
            if n == last or n in self.gone or a not in mine: continue      # seen twice, deleted, or no longer followed
            out.append((n, a)); last = n
            if len(out) == k: break
        return out
f = Feed()
for w in ("ann", "bob", "cem", "dia"): f.follow(w, "star")
f.follow("ann", "bob"); f.follow("cem", "bob")
a, b, c, d = f.post("star"), f.post("bob"), f.post("star"), f.post("bob")
print("ann reads", f.read("ann"), "after", f.writes, "inbox writes (copying everything would need", 2 * 4 + 2 * 2, ")")
f.delete(d); f.follows["cem"].discard("bob"); print("after a deletion, ann reads", f.read("ann")); print("cem no longer follows bob:", f.read("cem"))
```

`read` joins several lists that are each sorted from new to old. The function `heapq.merge` takes one element after the other and stops as soon as five posts are found, so it does not matter how long the lists are. Look also at the two cases in the last lines. A deleted post gets *one* mark, which is checked when somebody reads. Searching through millions of inboxes would take minutes. And when Cem no longer follows Bob, the old copies in his inbox are ignored in the same way. An inbox contains only numbers of posts. The text and the pictures are fetched afterwards from a cache, so that a corrected text is right for everybody.

### Where the hybrid threshold comes from

“From how many followers on is an account large?” The usual explanation is that push becomes too expensive for many followers. Let us check whether this is true.

An author writes $p$ posts per day and has $f$ followers. The share $\alpha$ of them is active and opens the feed $R$ times per day. Writing one entry costs $c_w$, and looking up one author costs $c_r$. Push costs $p\thinspace f\thinspace c_w$ per day. Pull costs $\alpha\thinspace f\thinspace R\thinspace c_r$ per day, because each active follower looks up this author at each visit. Push is cheaper if

```math
p\thinspace f\thinspace c_w<\alpha\thinspace f\thinspace R\thinspace c_r\quad\Longleftrightarrow\quad p\thinspace c_w<\alpha\thinspace R\thinspace c_r .
```

The number of followers has cancelled! The *total cost* does not depend on it. With equal costs, $\alpha=0.3$ and $R=10$, push is cheaper for everybody who writes fewer than 3 posts per day, whether they have ten followers or ten million.

What does depend on $f$ is the *time* until the last follower has the post, $f/W$ with $W$ entries per second, and the size of the wave that hits the system. So the limit comes from the promise “a post appears within 5 seconds”: with $W$ of one million per second, accounts above $W\cdot5$, or five million followers, must be pulled.

```python
# Feed fan-out. Push costs one inbox write per follower per post; pull costs one read of the author's
# recent posts per active follower per feed load. Push is cheaper for an author exactly when
# posts_per_day * c_write < active_share * loads_per_day * c_read, whatever the follower count; the follower
# count instead sets how long one post takes to deliver and how large a write burst it causes.
ff_rng = np.random.default_rng(7104)
ordinary = np.minimum((ff_rng.pareto(1.1, 1_000_000) + 1) * 30, 1e7)        # 1M ordinary authors
celebs = np.exp(ff_rng.uniform(np.log(1e7), np.log(2e8), 100))              # 100 very large accounts
ff_followers = np.concatenate([ordinary, celebs]).astype(np.int64)
ff_posts = np.concatenate([ff_rng.gamma(0.5, 2.0, ordinary.size), np.full(100, 5.0)])   # posts per day
writes_per_day = (ff_followers * ff_posts).sum()
print(f"authors {ff_followers.size:,}; median followers {np.median(ff_followers):.0f}, mean {ff_followers.mean():.0f}, "
      f"largest {ff_followers.max():,}; pure push: {writes_per_day / 86400:,.0f} inbox writes/s on average")
W = 1e6                                                    # inbox writes per second the fan-out tier sustains
print(f"one post by the largest account, pushed at {W:.0e} writes/s: {ff_followers.max() / W:.0f} s to deliver")
for cutoff in [1e5, 1e6, 1e7]:
    big = ff_followers >= cutoff
    share = (ff_followers[big] * ff_posts[big]).sum() / writes_per_day
    print(f"pull for authors with >= {cutoff:.0e} followers: {big.sum():5d} authors ({big.mean():.4%}), {share:5.1%} of push "
          f"writes removed, slowest remaining push {ff_followers[~big].max() / W:5.2f} s")
```

The program invents a million ordinary authors and 100 very large accounts. Push for all needs 376,000 entries per second. If only the 100 largest are pulled, 99.3 percent of these entries disappear, since those few accounts cause nearly all of them. The slowest remaining post is delivered in 6 seconds. With a limit at 100,000 followers, 225 authors are pulled, and the slowest takes 0.1 seconds.

### Then comes the ranking

A modern feed is not sorted by time. The joined posts are only the *candidates*. Often posts of people whom Ann does not follow are added. A model predicts for each what she will do with it, and the list is sorted by the expected value (Chapter 78). So the whole classic design becomes the first step of a recommender. This is a good moment in an interview to show the connection.

For this reason, the next page is not simply “posts 11 to 20”. In the meantime new posts have arrived, and the order has changed. So the ranked list of a visit is stored for some minutes under a number, and the next page continues in this list.

## Chat and messaging

### The way of one message

Ann writes “Are you coming?” to Bob. The message should reach his telephone within a fraction of a second if he is online, and later if he is not. No message may be lost, none should appear twice, and both should see the same order.

A normal web page asks the server and gets an answer. Here the *server* must speak first, when a message arrives. So each telephone keeps a connection open all the time (a **WebSocket**). One server can hold perhaps 100,000 such connections, most of them silent. For 100 million people online, 1,000 servers are needed. We call them **gateways**. A table says which person is connected to which gateway. With 50 billion messages per day of 200 bytes, the storage grows by 10 TB per day.

Follow the message. Ann's telephone gives it a random number, say m77, and sends it. Her gateway passes it on to the **chat service** that is responsible for this conversation. This service gives the message the next number *in this conversation*, 418, writes it durably on several disks, and only then confirms to Ann, who sees one tick. It looks up Bob's gateway and sends the message there. Bob's telephone confirms, and Ann sees the second tick.

Now accidents. *The confirmation to Ann is lost.* Her telephone sends m77 again. The service sees that m77 is already stored as 418 and only repeats the confirmation. *Bob is in a tunnel.* The message is stored, so nothing is lost. When his telephone comes back, it says “I have everything up to 415”, and the service sends 416 to 418. *Bob gets 418 before 417*, because they took different ways. His telephone sees the gap, waits a moment and asks for 417. Without the numbers it could not know that something is missing.

### One order for all

In a group, Ann in Rome and Cem in Tokyo write at the same moment. Who was first? The clocks of telephones are wrong by seconds, so their times cannot decide. But is the question important? Everybody only has to see the *same* order. So one place decides: the service that is responsible for this conversation gives the numbers in the order in which the messages reach it. All messages of a conversation go to the same machine, chosen by the number of the conversation. If this machine fails, another takes over, and it must first read the last number that was given out.

The price is distance. If the machine stands in Europe, Cem's message travels there and back before it is confirmed. His telephone shows it at once in grey and turns it black afterwards.

**Large groups** bring back the question of the feed. For 200 members, send the message to each. For a channel with a million members, store it once and let the members fetch it.

**Who is online?** Each telephone sends a sign of life every 30 seconds. If two are missing, the person counts as away. Telling every change to all friends at once would be more traffic than the messages themselves. So the state is asked for only when somebody opens a conversation. Nobody minds if it is a minute old.

If the messages are encrypted from telephone to telephone, the server sees only nonsense. Then it cannot search or detect abuse, and models for these purposes must run on the telephone.

### When the partner is a language model

A chat with an assistant uses most of these parts, with three differences. The answer arrives word by word, for perhaps 30 seconds. So the connection must survive for this time, or better, the answer must survive the connection. The service writes the words into a small log for each answer, numbered. If the telephone loses the connection after word 212, it asks for the rest from 213 on, and the model need not begin again. Second, the button “stop” must really reach the accelerator, because each further word costs money. Third, the whole conversation is sent to the model again with each question. So it is worth sending the user to the same machine, where the beginning of the conversation is still in the cache (Chapter 89).

## Notification system

### Sending exactly what is wanted

Events in a company cause messages to customers: a code for the login, “your parcel arrives today”, an offer. They go out as push messages, mails or SMS through external companies. The customer has wishes: no offers, nothing at night, not too many. And nothing should arrive twice.

The way of a message has five steps. A program writes a request into a log, with a unique key such as “parcel 7711, arrives today”. The notification service checks whether this key has already been treated. It looks up the wishes, the quiet hours *in the time zone of the customer*, and the number of messages of today. It chooses the way and puts the message into a queue for this way. Workers take it from there and call the external company.

Here is the most frequent follow-up question: “Can you guarantee that a message arrives exactly once?” No. The worker calls the external company, and the connection breaks before the answer. Perhaps the message was sent, and perhaps not. If the worker tries again, it may arrive twice. If not, it may never arrive. If the external company accepts a key and ignores repetitions, the problem is solved there. Otherwise one must choose. For a login code, repeat, because two codes are better than none. For an offer, do not.

**Separate the urgent from the many.** A campaign to 10 million customers fills a queue for half an hour. If a login code stands behind it, nobody can log in. So urgent messages have a queue and workers of their own, and a part of the allowed speed at the external company is reserved for them. This is the headroom from the gateway for language models again.

### The more important question: should we send it at all?

For a machine-learning engineer, the interesting part comes before the sending. There are five possible messages for Ann today, and each costs a little of her patience. If a message is opened with probability 8 percent and brings 0.50 euros then, it is worth 0.04. If it raises by 0.05 percent the probability that she turns off all messages, and her permission is worth 60 euros in the long run, it costs 0.03. A second one on the same day may raise it by 0.1 percent and costs 0.06. So the first is worth sending and the second is not.

The first number can be learned within a day, and the second only over months. A test over one week always says “send more”. So keep a small group for a long time with fewer messages, and compare (Chapter 96).

## Search autocomplete

Ann types “run”, and below the field appears “running shoes”, “running jacket” and “rune stones”. The suggestions must come within about 50 milliseconds after each letter, or they are useless, because she has already typed the next one.

**Preparing the answers.** The suggestions are popular searches of the past. Count each search over the last weeks, with less weight for older ones. Then build a tree in which each step down adds one letter, a **trie**. The node “r–u–n” stands for the beginning “run”. Searching the whole part below it for the most popular entries would take too long for short beginnings, because half a million searches may begin with “r”. So store in each node its best ten in advance. Then an answer is a walk of three steps and the reading of a list.

This can be built quickly from below: the best ten of a node are the best ten among the lists of its children and the node itself. The memory is moderate. With 100 million different searches of 20 letters, there are at most 2 billion nodes, in practice far fewer, because beginnings are shared. One leaves out searches that occurred only once, and this also protects privacy. A search that only one person ever typed may contain a name or an address.

**Keeping it fresh.** The tree is built again every few hours. If something happens in the world, people search for a new word within minutes. So a second, small tree is made from the searches of the last ten minutes, and the two lists are mixed.

**Fewer requests.** The telephone waits until no letter has been typed for about 50 milliseconds, and it remembers answers. If the answer for “run” is complete, with fewer than ten entries, the answer for “runn” follows from it without asking. And an answer to “ru” that arrives after that to “run” must be thrown away, so each request carries a number.

**What must not appear.** Suggestions are statements of the company. Insults to persons and dangerous instructions are removed by rules that stand after the counting, because popularity does not know them.

**The model.** The tree delivers perhaps 50 candidates. A small model sorts them by the beginning, the language, the place and the last searches of the person. It learns from which suggestion was chosen. A good measure is the number of letters that people did not have to type. One trap is known from Chapter 72: a suggestion in the first place is chosen more often *because* it stands there.

## Top-K and trending items

### Counting with little memory

Which hundred words are searched most in the last hour? For a small shop, count all words in a table and sort. But a large search engine sees hundreds of millions of *different* words, most of them only once, and the table becomes enormous, only to learn which few are at the top. Can we find the top without counting everything?

A method by **Misra and Gries** (1982) needs only $k$ counters, and one understands it best as a fight. Every word that arrives and has a counter raises it by one. If it has none and a counter is free, it takes the free one. If all are taken, *every* counter is lowered by one, and counters that reach zero become free. So the new word and one piece of each of the $k$ others destroy each other.

How wrong can a counter be? Each such fight destroys $k+1$ arrivals at once: one of each of the $k$ counted words and the new one. If $N$ words arrive in total, there can be at most $N/(k+1)$ fights, because more than $N$ arrivals cannot be destroyed. A word loses at most one per fight. So

```math
\text{true count}-\frac N{k+1}\le\text{counter}\le\text{true count}.
```

Every word that occurs more often than $N/(k+1)$ must therefore still have a counter at the end. With $k=99$ counters, every word with more than 1 percent of all arrivals is found, whatever the order. A tiny example with $k=2$ and the stream a, b, a, c, a: after three arrivals we have a: 2 and b: 1. The c finds no free counter, so all are lowered: a: 1, and b is gone. The last a gives 2. The true count of a is 3, and the error of 1 is below $5/3$.

**SpaceSaving** (2005) goes the other way. If all counters are taken, the new word takes over the *smallest* counter with its value and adds one. So it inherits counts that do not belong to it, and the counters are too high instead of too low. By how much? The $k$ counters always add up to the number of arrivals $N$, because each arrival raises exactly one of them. So the smallest is at most the average, $N/k$. This is the largest possible error.

A third way is the Count-Min sketch from Chapter 70, a small table of counters in which words share places. It can also answer questions about words that nobody has named in advance.

```python
# Heavy hitters with k counters: Misra-Gries (undercounts by at most N/(k+1)) and SpaceSaving
# (overcounts by at most N/k), against a Count-Min sketch using the same number of counters.
hh_rng = np.random.default_rng(7105)
hh_stream = (hh_rng.zipf(1.1, 200_000) - 1) % 100_000
hh_N, hh_k = len(hh_stream), 200
hh_true = np.bincount(hh_stream, minlength=100_000)
def misra_gries(stream, k):
    c = {}
    for x in stream:
        if x in c: c[x] += 1
        elif len(c) < k: c[x] = 1
        else:
            for y in list(c):
                c[y] -= 1
                if c[y] == 0: del c[y]
    return c
def space_saving(stream, k):
    c = {}
    for x in stream:
        if x in c: c[x] += 1
        elif len(c) < k: c[x] = 1
        else:
            y = min(c, key=c.get); c[x] = c.pop(y) + 1
    return c
mg, ss = misra_gries(hh_stream, hh_k), space_saving(hh_stream, hh_k)
d, w = 4, hh_k // 4
salts = hh_rng.integers(1, 2**31 - 1, (d, 2))
cm = np.zeros((d, w), np.int64)
for row, (a, b) in enumerate(salts):
    np.add.at(cm[row], (a * hh_stream + b) % 2147483647 % w, 1)
top = np.argsort(-hh_true)[:20]
cm_est = np.array([min(cm[r, (a * x + b) % 2147483647 % w] for r, (a, b) in enumerate(salts)) for x in top])
mg_err = np.array([hh_true[x] - mg.get(x, 0) for x in top]); ss_err = np.array([ss.get(x, 0) - hh_true[x] for x in top])
print(f"N={hh_N}, k={hh_k} counters; top-20 items: Misra-Gries undercount max {mg_err.max()} (bound N/(k+1) = {hh_N // (hh_k + 1)}), "
      f"SpaceSaving overcount max {ss_err.max()} (bound N/k = {hh_N // hh_k}), Count-Min {d}x{w} overcount max {(cm_est - hh_true[top]).max()}")
heavy = set(np.flatnonzero(hh_true > hh_N / hh_k))
print(f"items above N/k: {len(heavy)}; all kept by SpaceSaving: {heavy <= set(ss)}; by Misra-Gries: {heavy <= set(mg)}")
```

The program uses 200 counters for 200,000 arrivals with a few very frequent words. For the 20 most frequent words, Misra–Gries is too low by at most 768 (allowed are 995), SpaceSaving is too high by at most 18 (allowed are 1,000), and a Count-Min sketch of the same size is too high by up to 2,626. SpaceSaving is so good here because the frequent words come early and are never thrown out afterwards.

```python
# 3. Streaming top-K with a Count-Min sketch and a bounded candidate set.
def topk_stream(stream, k=10, width=2000, depth=4):
    table = np.zeros((depth, width), dtype=np.int64)
    salts = [str(i) for i in range(depth)]
    candidates = {}
    for x in stream:
        cols = [h64(str(x), s) % width for s in salts]
        for row, c in enumerate(cols): table[row, c] += 1
        est = min(table[row, c] for row, c in enumerate(cols))
        if x in candidates or len(candidates) < 4 * k:
            candidates[x] = est
        else:
            weakest = min(candidates, key=candidates.get)
            if est > candidates[weakest]:
                del candidates[weakest]; candidates[x] = est
    return heapq.nlargest(k, candidates.items(), key=lambda kv: kv[1])

stream = (rng.zipf(1.2, 100_000) % 100_000).tolist()
approx = [x for x, _ in topk_stream(stream)]
exact = [x for x, _ in sorted(zip(*np.unique(stream, return_counts=True)), key=lambda kv: -kv[1])[:10]]
print("top-10 overlap with exact:", len(set(approx) & set(exact)), "of 10")
assert len(set(approx) & set(exact)) >= 8

# 4. Geohash encoding: interleave longitude and latitude bits, base-32 encode.
BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
def geohash(lat, lon, precision=6):
    lat_r, lon_r, bits, even, out = [-90.0, 90.0], [-180.0, 180.0], [], True, ""
    while len(out) < precision:
        rng_ = lon_r if even else lat_r; val = lon if even else lat
        mid = (rng_[0] + rng_[1]) / 2
        if val >= mid: bits.append(1); rng_[0] = mid
        else: bits.append(0); rng_[1] = mid
        even = not even
        if len(bits) == 5:
            out += BASE32[int("".join(map(str, bits)), 2)]; bits = []
    return out
print("Genoa", geohash(44.4056, 8.9463), "| nearby", geohash(44.4070, 8.9440), "| Milan", geohash(45.4642, 9.19))
assert geohash(57.64911, 10.40744, 11) == "u4pruydqqvj"      # standard test vector
```

The second program combines a larger sketch with a short list of candidates and finds the ten best words exactly. It also contains the code for places on a map that we need below.

### Several machines and a moving hour

If ten machines count, each a part of the stream, can we add their results? If each reports only its own top ten, we may be wrong. A word can be on place eleven everywhere and still be first in total. So either send each word always to the same machine, chosen by a hash. Or let each machine report the whole small table. Tables of the kinds above can be added, and the guarantees remain.

For “the last hour”, keep one table for each minute and add the last 60. When a new minute begins, the oldest table is dropped.

### Frequent is not trending

The word “weather” is always at the top. Nobody wants to see it under “trending now”. *Trending* means more than usual. So compare the count of the last hour with what is normal for this word at this time of the week. A simple score divides both, with something added to each, so that small numbers do not win: $(\text{now}+10)/(\text{normal}+10)$. A word with 3 searches instead of 0 gets 1.3. A word with 900 instead of 200 gets 4.3. The added 10 works like the invented views in Chapter 73.

Such a list is an invitation to cheat. A thousand invented accounts can push a word. So count different *people* and not searches, give new accounts little weight, and let a person look at a list that millions will see.

## Distributed job scheduler for an accelerator cluster

### Why an ordinary queue is not enough

Many teams share a thousand accelerators. They hand in jobs: a training run that needs 64 of them for a week, a test that needs one for ten minutes. Who gets what, and when?

Three things make this different from a queue at the baker's. First, a large training run needs *all* its accelerators at the same time. If it gets 40 of 64, the 40 wait for the others and calculate nothing. Two such jobs, each holding half of what it needs, can block each other for ever. So a job starts completely or not at all. This is **gang scheduling**. Second, the place matters. The accelerators of one job exchange data all the time, so they should stand in the same machine or at least near each other (Chapter 98). Third, machines break. A job of a week must save its state regularly and continue after a failure, and the scheduler must notice the failure and start it again.

### Small jobs in the gaps

Four accelerators are free, and the first job in the queue needs eight. Behind it stand small jobs that would fit. If we stay strict, four accelerators do nothing. If we always start what fits, the large job may wait for ever, because four are never enough and small jobs take each gap.

The way out is a **reservation**. Calculate when the large job can start at the latest, from the *promised maximum* times of the running jobs. Then let a small job go first only if it is finished by then. This is **backfilling**. The next program compares the three rules on one machine with eight accelerators. A job with four accelerators runs for an hour. A large one needs all eight. And every ten minutes a small job with four arrives, alternately short and long.

```python
import heapq
def simulate(jobs, machines=8, backfill="safe"):
    """jobs: (name, arrival, accelerators, real run time, promised maximum). Larger jobs may not be overtaken for ever."""
    now, free, waiting, running, started = 0, machines, [], [], {}; arrivals = sorted(jobs, key=lambda j: j[1]); busy = 0
    def start(j): nonlocal free, busy; free -= j[2]; busy += j[2] * j[3]; started[j[0]] = now; heapq.heappush(running, (now + j[3], now + j[4], j[2], j[0]))
    while arrivals or waiting or running:
        while arrivals and arrivals[0][1] <= now: waiting.append(arrivals.pop(0))
        while waiting and waiting[0][2] <= free: start(waiting.pop(0))      # first come, first served
        if waiting and backfill != "none":
            need, room, begin = waiting[0][2], free, now                    # when can the first one start at the latest? use the PROMISED ends
            for _, end, n, _ in sorted(running, key=lambda r: r[1]):
                if room >= need: break
                room += n; begin = end
            spare = room - need                                             # accelerators that stay free even when the first one starts
            for j in list(waiting[1:]):
                if j[2] <= free and (backfill == "always" or now + j[4] <= begin or j[2] <= spare):
                    if now + j[4] > begin: spare -= j[2]
                    waiting.remove(j); start(j)
        times = ([arrivals[0][1]] if arrivals else []) + ([running[0][0]] if running else [])
        if not times: break
        now = min(times)
        while running and running[0][0] <= now: free += heapq.heappop(running)[2]
    end = max(started[j[0]] + j[3] for j in jobs); return started, end, busy / (machines * end)
jobs = [("first", 0, 4, 60, 60), ("BIG", 1, 8, 100, 120)]
for k in range(30): jobs.append((f"small{k}", 2 + 10 * k, 4, *((50, 58) if k % 2 else (8, 10))))      # every second small job is very short
for how in ("none", "always", "safe"):
    s, end, use = simulate(jobs, backfill=how); w = sum(s[j[0]] - j[1] for j in jobs if j[0] != "BIG") / (len(jobs) - 1)
    print(f"backfill {how:6s}: BIG waits {s['BIG'] - 1:4d} minutes, small jobs {w:4.0f} on average, all finished after {end}, accelerators in use {use:.0%}")
```

| Rule | The large job waits | Small jobs wait, on average | In use |
|---|---|---|---|
| Strict order | 59 minutes | 200 | 92 % |
| Always start what fits | 473 minutes | 74 | 98 % |
| Only if the reservation is kept | 59 minutes | 174 | 93 % |

The second row has the best use of the machines and is terrible for the large job. It would wait still longer if more small ones came. This is **starvation**. The first row shows the opposite disease, **head-of-line blocking**: the first in the queue cannot start and stops all others behind it. The third row helps the short jobs without costing the large one a single minute. In a real cluster with many machines and different sizes, there are more gaps, and backfilling gains more. It works only if people state honest maximum times. A job that exceeds its time is stopped, and so everybody has a reason to save the state in time.

### Fit a small job before a reserved start

**Interview prompt.** One machine has eight accelerators. Four are busy until 10:20 and four are idle at 10:00. An important training job needs all eight and has the slot at 10:20 reserved. Three other jobs are waiting. Can any of them run now?

| Job | Accelerators needed | Maximum run time | Time to release them | Released if started at 10:00 |
| --- | ---: | ---: | ---: | --- |
| A | 4 | 17 min | 2 min | 10:19 |
| B | 4 | 19 min | 2 min | 10:21 |
| C | 5 | 7 min | 2 min | 10:09 |

Two questions must both be answered with yes: does the job fit into the free accelerators *now*, and has it released them *in time*? A fits and is finished at 10:19. B fits and would still hold its accelerators at 10:20. C would be finished early but needs five, and only four are free. So only A may start.

```python
def fits_before_reservation(free, requested, runtime, release, minutes_until_start):
    return requested <= free and runtime + release <= minutes_until_start

assert fits_before_reservation(4, 4, 17, 2, 20)
assert not fits_before_reservation(4, 4, 19, 2, 20)
assert not fits_before_reservation(4, 5, 7, 2, 20)
assert fits_before_reservation(4, 4, 18, 2, 20)
```

**Follow-up.** What if the 17 minutes of job A are only an estimate? An average gives no guarantee, because half of the jobs take longer. So use a time limit that is enforced. The job must begin to save its state and to release the machine at 10:18, and with one minute of reserve at 10:17. If the release can hang, for example because a process does not end, the scheduler needs a way to detect this and to end it by force. ([Documentation of backfilling in Slurm](https://slurm.schedmd.com/sched_config.html))

### Many small holes

A cluster has 100 machines with 8 accelerators each. 200 small jobs with one accelerator are distributed evenly, two on each machine. So 600 accelerators are free, and yet a job that needs 8 *in one machine* finds no place. This is **fragmentation**. If the small jobs had been packed together, they would fill 25 machines, and 75 would be completely free. So put small jobs where the smallest sufficient gap is, and keep some machines empty for large ones. If the holes exist already, move small jobs that can save their state. The second kind of hole comes from the network. A job on 16 machines works badly if they stand in ten different racks, so the scheduler also looks for places that lie near each other (**topology-aware** placement).

### What is a fair share?

Two users share a cluster. If there were only accelerators, each would get half. But jobs need several things: accelerators, processors and memory. User A runs tasks that need 1 processor and 4 GB. User B runs tasks with 3 processors and 1 GB. The cluster has 9 processors and 18 GB. What does “half” mean now?

**Dominant resource fairness** (Ghodsi et al., 2011) looks for each user at the resource of which they use the largest *share*. A task of A uses $1/9=11$ percent of the processors and $4/18=22$ percent of the memory, so memory is A's dominant resource. A task of B uses $3/9=33$ percent of the processors and 6 percent of the memory, so for B it is the processors. The rule makes the dominant shares equal. It does so by filling step by step: always give the next task to the user whose dominant share is the smallest.

Let us do it. Both are at 0. A gets a task and is at 22 percent. B is at 0, gets one and is at 33. A is smaller, gets one and is at 44. B is smaller, gets one and is at 67. A gets one and is at 67. Now A has three tasks and B two. Together they use $3+6=9$ processors, all of them, so nothing more fits. Each has two thirds of their dominant resource, more than the half that a division of the cluster into two parts would give.

The authors proved that this rule has good properties. Nobody is worse off than with a fixed equal part. Nobody prefers what another has got. Nobody can gain by lying about what they need. And nothing useful remains unused that somebody could take without harming another.

```python
# Dominant resource fairness by progressive filling: repeatedly give one task to the user whose
# dominant share (largest share of any resource) is smallest, while the task still fits.
def drf(capacity, demands):
    capacity = np.array(capacity, float); used = np.zeros_like(capacity)
    tasks = {u: 0 for u in demands}; active = set(demands)
    while active:
        share = {u: max(tasks[u] * np.array(demands[u]) / capacity) for u in active}
        u = min(share, key=share.get)
        if np.all(used + demands[u] <= capacity + 1e-9):
            used += demands[u]; tasks[u] += 1
        else:
            active.discard(u)
    return tasks, used / capacity
tasks, util = drf([9, 18], {'A': [1, 4], 'B': [3, 1]})             # CPUs, GB: the example of Ghodsi et al.
print("CPU/memory example:", tasks, "utilization", np.round(util, 3))
tasks, util = drf([64, 512, 4096], {'train': [8, 32, 512], 'eval': [1, 16, 64], 'etl': [0, 64, 256]})
print("GPU/CPU/memory cluster:", tasks, "utilization", np.round(util, 3))
```

The second example of the program is a warning. Training, tests and data preparation share 64 accelerators, 512 processors and 4 TB of memory. The rule is fair, and yet only 59 percent of the accelerators are used, because the processors run out first. Fairness does not guarantee that the *expensive* resource is busy. So one limits how many processors a job may take per accelerator, or puts data preparation on other machines.

### Quotas, and the meaning of “95 percent busy”

In practice each team has a **quota**, a number of accelerators that belong to it. If a team does not use them, others may borrow them. When the owner needs them back, the borrowed jobs are stopped, with some minutes to save their state. This is **preemption**. It works only for jobs that can continue from a stored state.

And be careful with the display that says “95 percent in use”. It means that the accelerators are *assigned*. A job that waits for data, or that hangs since midnight, also holds its accelerators. So measure in addition how much is really calculated, and show it to each team (Chapter 99).

## Metrics, logging, and monitoring system

### Numbers about everything

Every machine and every service reports numbers: requests per second, errors, temperature. The system must store them, draw curves and ring an alarm. (What to measure and when to ring is the subject of Chapter 77. Here we build the store.)

A sequence of values of one quantity is a **time series**, for example the errors of service “search” on machine 17. Ten million of them with one value every 10 seconds make a million values per second. A value has a time and a number of 8 bytes each. That would be 16 MB per second, or 1.4 TB per day.

But the values are very regular. The times are 10, 20, 30 seconds. The differences are 10, 10, and the *differences of the differences* are 0. A zero can be stored in a single bit. The numbers often change little, so the new one is compared with the old one bit by bit, and only the bits that differ are stored. With both tricks, the system Gorilla (2015) needed 1.4 bytes per value instead of 16. So a day has 120 GB, and the values of the last day fit into the memory of a few machines.

After some days nobody asks for single seconds. Then one stores only one entry per minute and later per hour: number, sum, smallest and largest value. This is **downsampling**.

**The great danger** is a label with many values, called high **cardinality**. If somebody adds the number of the *customer* to the errors, the 10 series become 10 million, and the system collapses. So check labels at the entrance and refuse such ones. For single customers there are logs.

**Logs** are texts, and they are searched by words. So they need an index of words like a search engine, which is as large as the texts themselves. Therefore keep them for a short time, and store only a part of the uninteresting ones.

### Percentiles that can be added

A service runs on four machines, and each reports its own 99th percentile of the answer time. What is the 99th percentile of all? One cannot calculate it from the four numbers. Three machines may have 32 milliseconds and the fourth, slow one 129. The average is 56, while the true value for all requests together is 82.

But *counts* can be added. So each machine counts how many answers fell into which class of time, and the classes are chosen so that the error is always small in proportion. Let each class be larger than the last by the factor $\gamma$, for example 1.02. A value $x$ belongs to the class $i=\lceil\log_\gamma x\rceil$, so it lies between $\gamma^{i-1}$ and $\gamma^i$. For the whole class we report one number in between, $\hat x=2\gamma^i/(\gamma+1)$. How wrong can this be? At the upper end, $x=\gamma^i$, the ratio $\hat x/x$ is $2/(\gamma+1)$, so the relative error is

```math
1-\frac2{\gamma+1}=\frac{\gamma-1}{\gamma+1}.
```

At the lower end, $x=\gamma^{i-1}$, the ratio is $2\gamma/(\gamma+1)$, and the error is $2\gamma/(\gamma+1)-1=(\gamma-1)/(\gamma+1)$, the same. In between it is smaller. If we want at most the error $\alpha$, we solve $(\gamma-1)/(\gamma+1)=\alpha$ and get $\gamma=(1+\alpha)/(1-\alpha)$. For 1 percent this is 1.0202. The method is called **DDSketch** (2019).

To find a percentile, add up the counts of the classes from below until the wanted share is reached. To join the machines, add their counts class by class. The number of classes grows only with the logarithm of the range: from 0.1 milliseconds to 100 seconds there are $\ln(10^6)/\ln1.0202=691$.

```python
# A relative-error quantile sketch (DDSketch): value x > 0 goes to bucket ceil(log_g x) with
# g = (1 + a) / (1 - a); a bucket is reported as 2 g^i / (g + 1), within relative error a of every value in it.
qs_rng = np.random.default_rng(7106)
class DDSketch:
    def __init__(self, a=0.01):
        self.g = (1 + a) / (1 - a); self.counts = {}; self.n = 0
    def add(self, xs):
        idx, cnt = np.unique(np.ceil(np.log(xs) / np.log(self.g)).astype(int), return_counts=True)
        for i, c in zip(idx, cnt): self.counts[i] = self.counts.get(i, 0) + c
        self.n += len(xs)
    def merge(self, other):
        for i, c in other.counts.items(): self.counts[i] = self.counts.get(i, 0) + c
        self.n += other.n
    def quantile(self, q):
        rank, acc = q * (self.n - 1), 0
        for i in sorted(self.counts):
            acc += self.counts[i]
            if acc > rank: return 2 * self.g ** i / (self.g + 1)
hosts = [qs_rng.lognormal(np.log(m), 0.8, 100_000) for m in (5, 5, 5, 20)]     # one slow host
sketches = [DDSketch(0.01) for _ in hosts]
for s, h in zip(sketches, hosts): s.add(h)
merged = DDSketch(0.01)
for s in sketches: merged.merge(s)
allv = np.concatenate(hosts)
for q in [0.5, 0.99, 0.999]:
    exact, est = np.quantile(allv, q), merged.quantile(q)
    print(f"q={q}: exact {exact:7.2f}, merged sketch {est:7.2f}, relative error {abs(est / exact - 1):.4f} (guarantee 0.01)")
print(f"buckets used for 400,000 values: {len(merged.counts)}; mean of per-host p99s "
      f"{np.mean([np.quantile(h, 0.99) for h in hosts]):.1f} vs fleet p99 {np.quantile(allv, 0.99):.1f}")
```

For 400,000 values on four machines, the errors at the median, the 99th and the 99.9th percentile are 0.6, 0.4 and 0.9 percent, all below the promised 1 percent, with 392 classes. (Other summaries, such as **t-digest** and **KLL**, promise something else: the reported value is at most 1 percent away in *rank*. At the 99.9th percentile this can mean a completely different time, so for slow answers the promise in proportion to the value is more useful.)

## File storage and synchronization

A file lies on the laptop, on the telephone and in the cloud, and a change on one device appears on the others. Think of a presentation of 200 MB in which Ann corrects one word.

Sending 200 MB for one word would be absurd. So files are cut into **pieces** of a few megabytes, and each piece gets a name that is the hash of its content. The new version consists of 50 pieces, of which 49 have the same names as before. The laptop asks the server “which of these 50 do you not have?”, and sends one. If a colleague stores the same presentation, the server has all pieces already, and nothing is sent at all.

Where should one cut? If the cuts are at fixed distances and somebody inserts one letter at the beginning, *all* pieces shift and all hashes change. So one cuts where the content has a certain pattern, for example where a hash of the last 48 bytes ends with 22 zeros, which happens every 4 MB on average. Then an inserted letter changes only the piece in which it lies, because the next cut is found at the same place of the content as before.

The pieces lie in an object store. A small database with transactions contains the rest: which file has which versions, which pieces in which order, and who may read it. A new version becomes visible in one step, *after* all its pieces have arrived. So nobody ever sees half a file.

The other devices are informed through an open connection, or they ask from time to time. *What if Ann changes the file on the train without a connection, and Bob changes it in the office?* Both began with version 7. Bob's version becomes 8. When Ann's laptop sends its version with the remark “based on 7”, the server sees that 7 is no longer the newest. It cannot join two presentations, so it keeps both, one of them as “conflicted copy”. This is not elegant, but nothing is lost.

**How are the pieces protected against broken disks?** Three copies cost three times the space. **Erasure coding** is cheaper: from 6 pieces, calculate 3 additional ones such that any 6 of the 9 are enough to calculate all others. Then three disks may fail, with 1.5 times the space. For one lost piece, however, six others must be read, so copies are better for data that are used often (Chapter 70).

## Collaborative editing

When several people write in the same document at the same moment, a “conflicted copy” is not acceptable. Everybody should see each letter at once, and in the end all must see the same text.

Look at the difficulty with the word “cat”. Ann inserts “s” at the end, at place 3, and gets “cats”. At the same moment, Bob inserts “a ” at the beginning, at place 0, and gets “a cat”. Now each receives the change of the other. Bob applies “insert s at place 3” to “a cat” and gets “a csat”. The places have moved.

There are two solutions. **Operational transformation** adjusts a change before it is applied. Bob's program knows that he has inserted two letters before place 3, so it turns the 3 into 5. Usually a server puts all changes into one order, and every program adjusts to this order. Google Docs works like this. The other solution gives every *letter* a name of its own that never changes. Ann's change then says “insert s behind the letter t with the name bob-17”, and this is right wherever the t has moved. If two people insert at the same place, the names decide the order, so all devices choose the same one. Such structures are called **conflict-free replicated data types** (CRDT, Chapter 70). They need no server that decides, and they work after hours without a connection. The price is the memory for the names.

Agents that write in the same document as people make this topic current again. An agent that has read the text a minute ago must not replace the whole text by its version. It should send small changes, as a person does.

## Video upload and streaming

Ann uploads a film of 2 GB from her telephone, and a million people watch it on all kinds of devices.

**Uploading.** After 90 percent, the connection breaks. Nobody wants to begin again. So the film is sent in pieces of some megabytes, and the telephone asks which ones have arrived.

**Preparing.** The film is translated into several sizes and formats, because a small telephone in a bad network needs another version than a large television. This is the most expensive calculation. It can be done in parallel, because the film is cut into parts of a few seconds. With 600 parts and 200 machines, it takes three rounds. In the same step, pictures for the preview are made, the spoken words are turned into text (Chapter 86), and models look for forbidden content (Chapter 85). These steps depend on each other in part, so they form a graph, and each finished step is stored. If a machine fails, only its part is repeated.

**Watching.** The player loads a list of the parts in all versions, and then one part after the other. It measures how quickly each part arrives. If a part of 4 seconds needs 5 seconds to load, the store of loaded parts shrinks, and the player takes a smaller version for the next. This is **adaptive streaming**. The parts lie on servers near the viewers, in a **content delivery network**. If a million people watch 5 Mbit per second at the same time, this is 5 Tbit per second. No single place can deliver that. The new and popular films are copied everywhere, and the rare ones come from the central store.

**For machine learning**, the preparation is the place where a film gets its features: a vector for the recommender, a text for the search. If the model for the vectors is replaced, all old films must be calculated again, so plan this work from the beginning (Chapter 73).

## Selling seats without selling one twice

### The task

A concert hall has 5,000 seats, and at 10 o'clock 200,000 people want one. The same pattern occurs with hotel rooms, flights and appointments. The promise is hard: no seat is sold twice. And a customer who is typing the number of their card should not lose the seat in this minute.

Where does the simple solution break? The program reads “seat 12 is free”, the customer pays, and the program writes “sold”. Between reading and writing, a second customer has read “free” too. This is the race of the rate limiter again. And the time between the two steps is not a millisecond but some minutes.

So there are two steps with a time limit. First the customer **holds** the seat, for ten minutes. If they do not pay in this time, the hold ends by itself. No cleaning program is needed: whoever wants the seat next simply sees that the time is over. Then comes the purchase, which works only if the hold is still valid.

```python
import sqlite3
def shop(seats):
    db = sqlite3.connect(":memory:", isolation_level=None)
    db.executescript("""CREATE TABLE seat(id INTEGER PRIMARY KEY, holder TEXT, until REAL, sold_to TEXT);
                        CREATE TABLE payment(key TEXT PRIMARY KEY, seat INTEGER, customer TEXT, state TEXT);"""); db.executemany("INSERT INTO seat(id) VALUES (?)", [(i,) for i in range(1, seats + 1)]); return db
def hold(db, seat, who, now, minutes=10):                        # ONE statement checks and changes, so two customers cannot both succeed
    return db.execute("UPDATE seat SET holder=?, until=? WHERE id=? AND sold_to IS NULL AND (holder IS NULL OR until<=? OR holder=?)", (who, now + minutes, seat, now, who)).rowcount == 1
def buy(db, seat, who, key, now):
    db.execute("BEGIN IMMEDIATE")
    try:
        old = db.execute("SELECT state FROM payment WHERE key=? AND seat=? AND customer=?", (key, seat, who)).fetchone()
        if old: result = old[0]                                   # the same request again: same answer, nothing happens twice
        else:
            ok = db.execute("UPDATE seat SET sold_to=? WHERE id=? AND holder=? AND until>? AND sold_to IS NULL", (who, seat, who, now)).rowcount == 1
            result = "sold" if ok else "hold has expired"; db.execute("INSERT INTO payment VALUES (?,?,?,?)", (key, seat, who, result))
        db.execute("COMMIT"); return result
    except Exception: db.execute("ROLLBACK"); raise
db = shop(2)
print("Ann holds seat 1:", hold(db, 1, "ann", now=0), "| Bob wants it too:", hold(db, 1, "bob", now=1))
print("Ann buys:", buy(db, 1, "ann", "k1", now=5), "| the answer was lost, she asks again:", buy(db, 1, "ann", "k1", now=6))
print("Bob holds seat 2:", hold(db, 2, "bob", now=0), "| Cem after 11 minutes:", hold(db, 2, "cem", now=11), "| Bob pays too late:", buy(db, 2, "bob", "k2", now=12))
assert db.execute("SELECT id, sold_to FROM seat").fetchall() == [(1, "ann"), (2, None)]
```

Look at the statement in `hold`. It says “write my name into the seat, *if* it is free or the old hold is over”. The database executes the check and the change as one step and reports whether a row was changed. So two customers can never both succeed. The purchase uses a transaction, and it stores the key of the request. When the answer to Ann was lost and she asks again, she gets the same answer, and nothing happens a second time. Bob pays after his hold has ended, and in the meantime Cem has the seat. Bob gets a clear refusal *before* his money is taken.

What about the order of payment and sale? The bank is a foreign system, so both cannot happen in one transaction. A safe order is this: extend the hold, ask the bank to *reserve* the money, sell the seat, and then ask the bank to take the reserved money. If the sale fails, the reservation is cancelled. The next section treats this in detail.

### 200,000 people at 10 o'clock

The database can perhaps make 5,000 such changes per second, so all seats could be sold in a second. The problem is the crowd that asks again and again. So put a **waiting room** in front. Everybody gets a random place in the queue, and 500 people per minute are let in. The plan of the seats comes from a cache that is a few seconds old. It may show a seat that has just been taken. This does no harm, because the hold decides.

For hotels one often sells *kinds* of rooms: “12 double rooms on 3 May”. Then a counter for each kind and night is enough, lowered with the condition “if it is above zero”. A stay of three nights must lower three counters in one transaction, or none. Some hotels sell more rooms than they have, because usually some guests do not come. How many more is a prediction with a cost on both sides, a nice small task for a model.

## Leaderboard

A game has 50 million players. Each sees the ten best and their own place, and points change all the time.

The ten best are easy. A sorted structure in memory, such as a sorted set in Redis, does this for some million players: changing a score and asking for the place take about $\log_2(5\cdot10^7)\approx26$ steps. If the players no longer fit on one machine, divide them *by score* and not by player: machine 1 has the scores above 9,000, machine 2 those from 8,000 to 9,000, and so on. Then the place of a player is the number of players on the better machines plus the place on their own.

Does player 31,204,511 need the exact place? “You are among the best 63 percent” is enough. Then one counts only how many players have each score, in classes, and a place costs one sum over the classes. Asking “how exact must it be?” saves a whole system here.

## Payments and ledger

### Money must neither appear nor disappear

A customer pays 40 euros for shoes. The company for card payments takes the money, our shop keeps 3 percent, and the seller gets the rest. Millions of such movements happen, computers fail in the middle, and in the end the accounts must be right to the cent. Here correctness is more important than speed.

Bookkeepers solved the first half of this problem centuries ago. Every movement is written down **twice**, at the account where the money comes from and at the one where it goes. The numbers of one entry always add up to zero. For the shoes: the card company owes us $+40.00$, we owe the seller $-38.80$, and our fee is $-1.20$. If money appears from nowhere, a sum is not zero, and the program stops. Old entries are never changed. A mistake is corrected by a new entry. So the **balance** of an account is not a number that somebody stores and changes. It is the sum of its entries, and it can be calculated again at any time.

(One detail that interviewers like: do not calculate money with floating-point numbers. In them, $0.1+0.2$ is not exactly $0.3$. Use whole cents or decimal numbers.)

### A question without an answer

The second half is newer. Our program asks the card company “take 40 euros”, and the connection breaks. Was the money taken? Nobody knows. If we assume “no” and ask again, the customer may pay twice. If we assume “yes”, the shoes may leave without payment.

The honest state is **unknown**, and it must exist in the program. A payment therefore moves through states: created, authorized (the money is reserved), captured (it is taken), refunded, failed, and unknown. Only certain steps are allowed. From “unknown” the way out is to *ask*: the company can be asked about the payment by its number, or it sends a message later. In addition, each request to the company carries the same key at every attempt, the **idempotency key**, so that a repetition does not become a second payment.

```python
from decimal import Decimal
class Ledger:
    MOVES = {"created": {"authorized", "failed", "unknown"}, "unknown": {"authorized", "failed"}, "authorized": {"captured", "cancelled"}, "captured": {"refunded"}}
    def __init__(self): self.entries, self.payments = [], {}
    def book(self, number, *lines):                                # lines: (account, amount); plus and minus must cancel
        assert sum(a for _, a in lines) == 0, "money appears or disappears"
        self.entries.append((number, lines))                       # old entries are never changed
    def balance(self, account): return sum((a for _, ls in self.entries for acc, a in ls if acc == account), Decimal(0))
    def pay(self, key, amount, card_company):
        if key in self.payments:
            assert self.payments[key]["amount"] == amount, "same key, other request"; return self.payments[key]["state"]
        self.payments[key] = {"amount": amount, "state": "created"}
        try: answer = card_company(key, amount)
        except TimeoutError: answer = "unknown"                    # no answer is not the same as "no"
        return self.move(key, answer)
    def move(self, key, state):
        p = self.payments[key]
        if state == p["state"]: return state                       # the same message a second time
        assert state in self.MOVES.get(p["state"], ()), f"{p['state']} -> {state} is not allowed"
        p["state"] = state; a = p["amount"]
        if state == "captured": self.book(key, ("card company owes us", a), ("we owe the seller", -a * Decimal("0.97")), ("our fee", -a * Decimal("0.03")))
        if state == "refunded": self.book(key, ("card company owes us", -a), ("we owe the seller", a * Decimal("0.97")), ("our fee", a * Decimal("0.03")))
        return state
def slow_company(key, amount): raise TimeoutError
L = Ledger(); print("first try:", L.pay("order-1", Decimal("40.00"), slow_company), "| impatient customer clicks again:", L.pay("order-1", Decimal("40.00"), slow_company))
print("the company's own message arrives:", L.move("order-1", "authorized")); L.move("order-1", "captured"); L.move("order-1", "captured")
report = {"order-1": Decimal("40.00"), "order-2": Decimal("15.00")}   # the file of the card company for this day
ours = {k: p["amount"] for k, p in L.payments.items() if p["state"] == "captured"}
print("seller gets", -L.balance("we owe the seller"), "| fee", -L.balance("our fee"), "| only in one of the two books:", {k for k in report.keys() | ours.keys() if report.get(k) != ours.get(k)})
assert sum(a for _, ls in L.entries for _, a in ls) == 0
```

Follow the output. The first attempt ends without an answer. The impatient customer clicks again and gets the same state, and no second request is sent. Then the message of the company arrives, and the payment goes on. The message “captured” arrives twice, and the second one changes nothing. The seller gets 38.80 and the fee is 1.20.

The last comparison is called **reconciliation**. Every night, the file of the card company is compared with our own books. Order 2 is in the file and not in ours. Perhaps our program crashed after the payment. Without this comparison, nobody would ever learn of it. So the three promises are: the sums are always zero, each wish of the customer has at most one effect, and every difference to the outside world is found within a day.

**For machine learning**, the check for fraud stands before the authorization and has perhaps 50 milliseconds (Chapter 81). Its decision, with the version of the model and the inputs, is stored *with the payment*. Two months later, when the complaint arrives, decision and truth can be joined (Chapter 72).

## Proximity service and location matching

### Who is near?

A customer wants a car, and we look for the drivers within two kilometres. One million drivers report their position every 4 seconds, which makes 250,000 reports per second. The positions of all drivers, some tens of bytes each, fit into the memory of one machine. Not the storage is the problem, but the search: comparing with a million drivers for each request is too slow.

An index of a database sorts by one number, but a place has two. An index by latitude finds all drivers in a strip around the whole earth. So we need *one* number for a place such that near places have similar numbers.

A **geohash** does this by halving. Is the place in the western or the eastern half of the world? Write 0 or 1. Is it in the southern or the northern half? Write 0 or 1. Then halve again, first east–west, then south–north, and go on. The bits, five at a time, are written as letters. Every further letter makes the cell smaller. With six letters, a cell has about 1.2 by 0.6 kilometres at the equator. Genoa has the code “spykee”, and a point 200 metres away has “spykes”. They share the first five letters, so all places near Genoa lie next to each other in a sorted list.

There is a trap. Two houses on opposite sides of a street can lie on opposite sides of a cell border, and their codes may differ from the first letter on. So one always searches the own cell *and* its eight neighbours, and then calculates the exact distances. If the cell is at least as large as the wanted radius, nothing can be missed.

In a city there are a thousand drivers in one cell, and in the country none in fifty cells. A **quadtree** adjusts to this. It divides a cell into four only if it contains more than, say, 100 entries. The library **S2** of Google uses cells on the sphere and numbers them along a curve that runs through all cells without jumps, so that near cells mostly have near numbers.

For restaurants, build the index once per day and copy it. For drivers, keep it in memory, divided by region. If a driver does not report for 30 seconds, the entry vanishes by itself. If a machine fails, no backup is needed, because after 4 seconds all drivers have reported again. This is a good example of data that need no durability.

### From near to right

The nearest driver is not always the right one. There may be a river between. So the near drivers are only candidates, and a model predicts the *time* until arrival (Chapter 84). And giving each customer the best driver at once can be bad for all. Customer 1 is 2 minutes from driver A and 3 from B. Customer 2, who asks ten seconds later, is 3 minutes from A and 12 from B. If customer 1 gets A at once, the two wait $2+12=14$ minutes. If we wait ten seconds and decide for both together, customer 1 gets B and customer 2 gets A, which makes $3+3=6$. So requests are collected for a few seconds and assigned together. This is the assignment problem of Chapter 84.

## Bringing one large file to thousands of machines

A model with 10 GB of weights must reach 5,000 machines, and the source can send 10 Gbit per second. *(A question of this form is listed for Anthropic in an interview guide, 2026.)*

**From the source to each machine.** 10 GB are 80 Gbit, so one transfer takes 8 seconds. For 5,000 machines, one after the other or all at once with a five-thousandth of the speed, it takes $5000\cdot8$ seconds, or 11 hours.

**Every machine helps.** A machine that has the file can send it on. In the first 8 seconds, one machine gets it. Then the source and this machine each send to another one. The number of those who have it doubles in each round: 1, 2, 4, 8. After $k$ rounds there are $2^k$, the source included. For 5,001 we need 13 rounds, because $2^{13}=8{,}192$. This takes $13\cdot8=104$ seconds.

**Do not wait for the complete file.** Cut it into 1,000 pieces of 10 MB, which take 8 milliseconds each. A machine sends the first piece on as soon as it has it, while it is still receiving the others. Let the machines stand in a long row, each passing on to the next. The last piece leaves the source after 8 seconds and must then pass 5,000 machines, 8 milliseconds each, which is 40 more seconds. In a tree with 13 levels, in which each machine serves two others, each piece must be sent twice, so the source needs 16 seconds for all pieces, and the last one needs about 0.2 seconds more to reach the bottom. If different pieces take different ways, as in **BitTorrent**, one comes close to the limit of 8 seconds, because then every machine uses its whole speed for sending.

In reality, the network decides about the form. Machines in one rack exchange data quickly, and the lines between the racks are shared. So each piece should cross the border of a rack only once. Every piece is checked by its hash, and a machine that has fallen out asks any other for the missing pieces. Chapter 91 uses the same idea for the weights of a model that is still being trained.

## Research state, 2024–2026

**Schedulers for language models** are an active subject. A request with a long prompt and one with a long answer load a machine in different ways, and the length of the answer is unknown at the start. Work on fair sharing counts the tokens that each customer has received, instead of the requests (Chapter 89).

**Crawling has become a question of rights.** More and more websites say in their `robots.txt` that programs collecting training data are not welcome, or they block them. How such wishes should be expressed and enforced is still being negotiated. A crawler that is designed today must store under which rules each text was collected.

**Summaries with guarantees**, such as DDSketch and its relatives, have become part of common monitoring tools. The question of how to add them up over machines with very different loads is solved. How to choose automatically which of a million series deserve them is not.

**Agents as users.** An agent sends requests faster than a person and repeats failed ones without getting tired. Limits, keys against repetitions and prices per request, all from this chapter, become more important for this reason.

## Implementation laboratory

The programs of this chapter stand where their ideas were explained. If you want to practise, write these five from an empty file, in this order: the token bucket, the crawler with threads, the hold on a seat, backfilling, and the ledger. Each needs fewer than 40 lines. Then break each one on purpose, and see whether your tests notice it. Move the check in `hold` out of the statement. Let the crawler end when its queue is empty. Treat a missing answer as “failed” in the ledger. A test that does not notice such a change is not yet a test.

## Interview questions with model answers

**“Token bucket or sliding window?”** A token bucket if short bursts are harmless: it needs two numbers per customer and limits the long-run rate. A sliding window if every single interval must stay below the limit.

**“How do you design the feed for an account with 100 million followers?”** I do not copy its posts into the inboxes. They are fetched when a follower opens the feed and joined with the inbox of the ordinary posts. Then the ranking begins.

**“How does a crawler stay polite at scale?”** Each server of the web belongs to exactly one of my machines. This machine keeps its queue and the time of the next allowed visit. I respect the file `robots.txt`, and after errors I wait longer.

**“How do you guarantee that a payment is not charged twice when the client retries?”** Each payment has a key that stays the same at every attempt. It is stored together with the state. A repetition finds the state and returns it. If the bank gives no answer, the state is “unknown”, and I ask instead of paying again.

**“How do you find near-duplicate documents in a billion-document corpus?”** Exact copies by a hash. For the others, I calculate 128 MinHash values per text and divide them into bands. Texts with an equal band are candidates, and only these are compared exactly.

**“Why does a cluster scheduler need gang scheduling?”** A distributed training run works only when all its parts run. If it gets a part, the accelerators wait for nothing. Two such jobs can even block each other for ever.

**“How do you avoid selling a seat twice?”** The check and the change are one statement in the database: “set my name if the seat is free or the old hold is over”. Only one customer can succeed.

**“Can you deliver a message exactly once?”** Not across a border that I do not control. I deliver at least once and give each message a key, so that the receiver can ignore repetitions. If the receiver cannot, I choose which mistake is less harmful.

**“How do you find drivers near a customer?”** I divide the map into cells and keep the drivers of each cell in memory. I search the cell of the customer and its eight neighbours, calculate exact distances, and let a model estimate the time.

## Hard interview questions with worked answers

**Q1 (limits for a language model). “Design rate limiting for a language-model API that bills per token and must protect GPU capacity.”** Two buckets per customer, one for requests and one for tokens, in a common store with indivisible changes. At the start I reserve the prompt plus the largest allowed answer, and at the end I give back the rest. This protects the customers from each other. It does *not* protect the machines: if all customers use their full limit at the same time, the sum may be too much. So there is a second control that looks at the length of the queue and the free memory for running conversations (Chapter 89). When these get tight, it refuses the less important requests, even of customers who are below their limit. The refusal says after how many seconds to come back, with some chance added, so that not all return together.

**Q2 (visits of a crawler). “Your crawl budget is fixed. Pages change at different rates. Should you revisit each page in proportion to its change rate?”** No, this is the worst of the simple rules. A page that changes a hundred times per day is outdated minutes after each visit, so visits to it are wasted. I want one more visit to be worth the same on every page. This gives more visits to pages with a medium rate, and none to those that change extremely often. In our example, equal visits keep 72 percent of the copies right, proportional ones 54, and the best division 76. In practice I multiply by the importance of a page.

**Q3 (order in a chat). “Two members of a group send messages at the same time from different continents. How do all members see the same order?”** One place decides. The machine that is responsible for this conversation numbers the messages as they arrive. All telephones sort by this number and notice gaps. Clocks of telephones are useless for this. The price is the way to this machine, so I place it where most members are, and the sender sees the message at once in grey.

**Q4 (cluster). “Your training cluster reports 95 percent allocation but the accelerators do useful work only 30 percent of the time. Where do you look?”** “Allocated” means given away and not used. I take the ten largest jobs and divide their time: waiting for data, waiting for other machines, saving the state, repeating work after failures, and doing nothing, for example a notebook that somebody left open. Each has its own remedy: a faster way for the data, better placement, saving in the background, saving more often, and a limit for idle jobs. Then I show each team its own number, because what nobody sees nobody repairs.

**Q5 (distributed limits). “Our limit of 1,000 requests per second is enforced by 40 gateways that exchange their counts every 200 ms. A customer reports that 1,400 requests were let through and charged in one second. Is that a bug?”** It is what this design does. Between two exchanges, everything that arrives can pass. At 2,000 requests per second and 0.2 seconds, this is 400. The number of gateways does not matter. If the limit only protects machines, 40 percent more for a moment may be acceptable. If the customer pays for it, it is not. Then I give out the limit in small packets from the common store, so that the total is exact.

**Q6 (news pages). “Would you revisit news front pages that change every few minutes as often as possible?”** This depends on the purpose. For keeping a correct copy, no. For *finding new articles*, yes, because then the front page is a source of links and not a text to store. The measure is then the time between the appearance of an article and our discovery. I would first look for a feed or a list of new pages that the site offers, because one request to it replaces many visits.

**Q7 (gateway). “Design a gateway between several product teams and several model providers. High-priority products must never be throttled.”** *(Reported: Harvey, PracHub, 2026.)* The section of this chapter contains the full design. The points that I would say first: priority in the queue is not enough, because the limit looks back over 60 seconds, so lower classes must leave headroom. A request reserves its largest possible number of tokens. A refusal by the provider corrects our own counter. After the first word of a stream, there is no silent change to another provider. And “never” cannot be promised if the urgent requests alone exceed everything that we have bought.

**Q8 (crawler with threads). “Visit all pages of a website with a given function that returns the links of a page. Make it fast.”** *(Reported: Anthropic, PracHub, 2026.)* First I write the simple version with a queue and a set of seen pages, because it shows whether I have understood which pages belong to the site and what to do with “#”. Then I use a pool of threads for the downloads and keep the set in the main thread. The end is reached when nothing is running and nothing is waiting. I test with an invented site that contains loops, a page that fails, and links to other sites, and I check that no page is loaded twice. If the interviewer asks about 10,000 threads, I change to asynchronous input and output, because each thread costs memory.

**Q9 (sale at 10 o'clock). “200,000 people want 5,000 tickets at the same moment. What fails first, and what do you do?”** Not the sale itself, since 5,000 changes are little. The crowd fails us: everybody loads the plan again and again. So the plan comes from a cache, and a waiting room lets in as many as the system can serve. The place in the queue is random among those who came before the start, so that nobody gains by clicking faster. The hold in the database is the only place that decides. I also expect programs that buy hundreds of tickets, so I limit per account and per card.

**Q10 (file). “Bring a file of 10 GB to 5,000 machines. The source can send 10 Gbit per second.”** *(Listed for Anthropic in an interview guide, 2026.)* From the source alone it takes 11 hours. If every machine that has the file passes it on, the number doubles every 8 seconds, and it takes 104 seconds. If the file is cut into pieces and each piece is passed on at once, the time comes close to the 8 seconds of a single transfer. Then I speak about the network between the racks, the check of each piece by its hash, machines that fail in the middle, and how the machines change to the new file at the same time.

## Exercises

**Exercise 71.1.** A fixed-window limiter allows 100 requests per minute. What is the largest number of requests it can admit in any 60-second interval?

*Solution.* 200: 100 at the end of one window and 100 at the beginning of the next.

**Exercise 71.2.** How many years does a 41-bit millisecond timestamp cover, and how many identifiers per second can 1,024 Snowflake generators produce?

*Solution.* $2^{41}=2.2\cdot10^{12}$ milliseconds are 69.7 years. Each generator produces up to $4{,}096\cdot1{,}000=4.1$ million per second, so all together $4.2\cdot10^9$.

**Exercise 71.3.** With MinHash LSH using $b=20$ bands of $r=5$ rows, what is the probability that a pair with Jaccard similarity 0.6 becomes a candidate? With similarity 0.3?

*Solution.* One band is equal with $0.6^5=0.078$. So the probability is $1-(1-0.078)^{20}=0.80$. For 0.3 it is $1-(1-0.0024)^{20}=0.047$.

**Exercise 71.4.** A feed service uses fan-out on write. An average post goes to 300 followers, and 100 million posts are created per day. How many inbox writes per second, and what happens if 1% of posts come from accounts with 10 million followers?

*Solution.* $3\cdot10^{10}$ per day are about 350,000 per second. One percent are a million posts with $10^7$ entries each, or $10^{13}$ per day. This is more than 300 times as much as all others together. So these accounts are fetched when somebody reads.

**Exercise 71.5.** Erasure coding with $k=10$ data and $m=4$ parity fragments: what is the storage overhead, and how many fragment losses are tolerated?

*Solution.* $14/10=1.4$ times the data, and any 4 fragments may be lost. Three full copies need 3 times the space and survive the loss of 2.

**Exercise 71.6.** How many random 96-bit identifiers can be generated before the collision probability reaches $10^{-9}$?

*Solution.* For small values, the probability is about $n^2/2^{97}$. So $n=\sqrt{10^{-9}\cdot2^{97}}=1.26\cdot10^{10}$, or 12.6 billion.

**Exercise 71.7.** With DDSketch at relative accuracy 1%, how many buckets cover latencies from 0.1 ms to 100 s?

*Solution.* $\gamma=1.01/0.99=1.0202$. The range is a factor of $10^6$, so $\ln(10^6)/\ln1.0202=13.8/0.0200=691$ classes, some kilobytes.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview reports or guides name.

**Exercise 71.8 (easy).** A bucket holds 5 tokens and gets 2 per second. It is full at time 0. Requests arrive at 0, 0, 0, 0, 0, 0 and 1.2 seconds. Which are allowed? How long must the refused one wait?

*Solution.* The first five are allowed and the sixth is refused. It must wait for one token, 0.5 seconds. At 1.2 seconds, 2.4 tokens have arrived, so the seventh is allowed.

**Exercise 71.9 (easy).** How many requests per second are 5 million requests per day, on average and at a peak of three times the average? Does one machine suffice if it handles 500 per second?

*Solution.* $5\cdot10^6/86{,}400=58$ on average and 174 at the peak. One machine is enough for the load. Take two, so that one may fail.

**Exercise 71.10 (easy).** The sliding window counter has 60 requests in the previous minute and 30 in the present one, of which 15 seconds have passed. What is its estimate? In which case is it far too low?

*Solution.* 75 percent of the previous minute still count: $30+0.75\cdot60=75$. If all 60 requests came in the last seconds of the previous minute, the true number is 90.

**Exercise 71.11 (easy).** Write the number 1,000,000 with the 62 signs 0–9, a–z, A–Z, in this order.

*Solution.* $62^3=238{,}328$. It fits 4 times, and 46,688 remain. $62^2=3{,}844$ fits 12 times, and 560 remain. 62 fits 9 times, and 2 remain. The digits are 4, 12, 9 and 2, so “4c92”.

**Exercise 71.12 (easy).** Which of these data need durable storage: positions of drivers, entries of a ledger, the state “online”, messages, the best ten of each node of the suggestion tree?

*Solution.* The ledger and the messages, because nobody can produce them again. Positions and the state “online” renew themselves within seconds. The tree can be built again from the counts.

**Exercise 71.13 (easy).** Count with Misra–Gries and two counters: x, y, x, z, z, x, z. What remains? What are the true counts?

*Solution.* x: 1. y: 1. x: 2. The z finds nothing free, so x: 1 and y disappears. z: 1. x: 2. z: 2. True are x: 3, z: 3 and y: 1. Both errors are 1, and allowed are $7/3$.

**Exercise 71.14 (medium).** Do the same with SpaceSaving and two counters. Which error is possible, and which occurs?

*Solution.* x: 1, y: 1, x: 2. The z takes over y: z: 2. Then z: 3, x: 3 and z: 4. The sum is 7, the number of arrivals. True are 3 and 3, so z is too high by 1. Allowed are $7/2$.

**Exercise 71.15 (medium).** A page changes twice per day on average. Which share of the time is the copy right with one visit per day, and which with four?

*Solution.* $F=\frac f\lambda(1-e^{-\lambda/f})$. For $f=1$ it is $0.5\cdot(1-e^{-2})=0.43$. For $f=4$ it is $2\cdot(1-e^{-0.5})=0.79$. Four times the visits do not even bring twice the freshness.

**Exercise 71.16 (medium).** An author writes 20 posts per day. 10 percent of the followers are active and open the feed 15 times per day. Writing an entry and looking up an author cost the same. Is copying cheaper? What if 40 percent are active?

*Solution.* Copying costs 20 per follower and day. Looking up costs $0.1\cdot15=1.5$, so do not copy. With 40 percent it is 6, still less than 20. For an author with 2 posts per day, copying would win in the second case (2 against 6) and lose in the first (2 against 1.5).

**Exercise 71.17 (medium).** A cluster of 16 accelerators has 10 in use. 6 of these are released in 30 minutes at the latest and 4 in 90. The first job in the queue needs 12. When can it start at the latest? A small job needs 4 for 60 minutes. May it start now?

*Solution.* 6 are free. After 30 minutes there are 12, so the large job can start then. The small job would still hold 4 of them at that time, and the reservation needs all 12. So it must wait, or save its state and stop after 30 minutes.

**Exercise 71.18 (medium).** Divide 12 processors and 24 GB between A (2 processors and 2 GB per task) and B (1 processor and 6 GB per task) by dominant resource fairness.

*Solution.* A's share per task is $2/12=17$ percent of the processors. B's is $6/24=25$ percent of the memory. In turns: A 17, B 25, A 33, B 50, A 50. Now they use $6+2=8$ processors and $6+12=18$ GB. The shares are equal. One more for A gives 67 percent, with 10 processors and 20 GB. B's next task needs 6 GB, and only 4 are left. Another one for A fits: 12 processors and 22 GB. So A has 5 tasks and B 2.

**Exercise 71.19 (medium).** Four machines report 99th percentiles of 20, 22, 25 and 400 milliseconds. Each has a quarter of the requests. What can you say about the common 99th percentile?

*Solution.* It lies between the smallest and the largest, 20 and 400, and more cannot be said. For example, the fourth machine has 1 percent of its requests above 400, which is 0.25 percent of all. If a tenth of its requests need more than 300, this is 2.5 percent of all, and the common value is above 300. So report counts in classes.

**Exercise 71.20 (medium).** A file has 50 pieces of 4 MB. Ann inserts one sentence near the beginning. How much is sent with cuts at fixed distances, and how much with cuts that depend on the content?

*Solution.* With fixed distances, almost all pieces from there on have a new content: about 200 MB. With the other method, one piece changes, sometimes two, if a cut was destroyed or created: 4 to 8 MB.

**Exercise 71.21 (medium).** Bob applies Ann's change “delete the letter at place 4” after he has inserted three letters at place 1. What must operational transformation make of it? What if he has inserted them at place 6?

*Solution.* The insertion at place 1 lies before place 4 and moves the letter by 3, so “delete at place 7”. An insertion at place 6 lies behind and changes nothing.

**Exercise 71.22 (medium).** A notification brings 0.30 euros if it is opened, with probability 5 percent. It raises the probability that the customer turns off all notifications by 0.02 percent. The permission is worth 40 euros. Should it be sent? From which value on not?

*Solution.* The use is $0.05\cdot0.30=0.015$ euros, and the cost is $0.0002\cdot40=0.008$. So send it. At 0.0375 percent, both are equal.

**Exercise 71.23 (medium).** The chat service crashes after it has stored a message and before it has confirmed it. What happens then, and what does the sender see?

*Solution.* The telephone gets no confirmation and sends again with the same number. The new machine finds this number in the store and confirms with the old place in the conversation. The sender sees the tick a little later. Bob gets the message once, because it is delivered from the store.

**Exercise 71.24 (hard).** Prove that a token bucket with capacity $B$ and rate $r$ and the algorithm with a single time $F$ always decide in the same way.

*Solution.* Let the bucket hold $k$ tokens at time $t$. The missing $B-k$ tokens need $(B-k)/r$ seconds. So define $F=t+(B-k)/r$. If nothing is taken, $k$ grows by $r$ per second, and $F$ stays the same until the bucket is full. Then $F=t$, so in general $\max(F,t)$ is the right value. A request takes one token, and $B-k$ grows by 1, so $F$ grows by $1/r=I$. The bucket allows if $k\ge1$, which means $B-k\le B-1$, and this is $\max(F,t)-t\le(B-1)I$. For $F\le t$ it is always fulfilled, so the condition is $F\le t+(B-1)I$.

**Exercise 71.25 (hard).** Show that the best division of the crawler's visits gives no visit to a page with $1/\lambda\le\mu$. What changes if the pages have the importances $w_i$?

*Solution.* The value of one more visit is $(1-e^{-x}-xe^{-x})/\lambda$ with $x=\lambda/f$. Its numerator lies between 0 and 1, so the value is always below $1/\lambda$. If $1/\lambda\le\mu$, the visit is worth less here than on the other pages, for every $f>0$. So each visit to this page would be better used elsewhere. With importances, the value is multiplied by $w_i$, and the condition becomes $w_i/\lambda_i\le\mu$. An important page may change often and is still visited.

**Exercise 71.26 (hard).** 40 servers get tokens in packets of 25 from a common store, which gives out 1,000 per second in total. Can more than 1,000 requests be admitted in one second? How many tokens can lie unused?

*Solution.* Yes, somewhat. The store never gives out more than 1,000 *per second*, but servers can use packets that they got in the second before. At most $40\cdot25=1{,}000$ old tokens may lie with them. So in the worst case, 2,000 requests pass in one second, and never more than 1,000 per second in the long run. To limit this, a packet expires after, for example, 100 milliseconds. At most 1,000 tokens lie unused at any time.

**Exercise 71.27 (hard, interview topic).** Design a scheduler for periodic jobs, such as “every day at 2:00”, for a million jobs. No job may be forgotten, and none should run twice.

*Solution.* A table contains for each job the next time, its state and its rule. The table is divided by the number of the job, and each part belongs to one worker with a lease. The worker reads every few seconds the jobs whose time has come, sorted by an index on the time. For each, it writes *in one transaction* the run “job 17, 25 December 2:00” with this name as a unique key, and the next time. Then the run goes into a queue. If the worker fails before the transaction, its successor finds the job still due. If it fails after it, the run exists already, and a second one with the same key is refused. The runs themselves are executed at least once, so they must bear a repetition. Further questions: what happens with runs that were missed during a failure of an hour (all, only the last, none)? What if a run is not finished when the next is due? What about the hour that exists twice in autumn? And at 2:00 a hundred thousand jobs are due at once, so spread them over some minutes.

**Exercise 71.28 (hard, programming, interview topic).** Extend the hold on a seat so that a customer can hold three seats next to each other, all or none. What can go wrong when two customers want overlapping groups?

*Solution.* In one transaction, execute the statement for each seat. If one changes no row, cancel the whole transaction. If customer 1 locks seat 5 and then wants 6, while customer 2 has locked 6 and wants 5, both wait for each other for ever, a **deadlock**. So all lock the seats in the same order, by number. Then the second one waits at the first common seat and cannot hold anything that the other needs. Test with many random groups at the same time: afterwards, each seat has at most one holder, and nobody holds only a part of a group.

**Exercise 71.29 (hard, design).** An assistant for programmers sends a request to a language model at every pause while typing. Most answers are thrown away because the person goes on typing. Design the limits and the way through the system.

*Solution.* The telephone problem of the suggestions returns, but each request is expensive. The program waits for a short pause and cancels the running request at the next letter, and the cancellation must reach the accelerator. The gateway keeps at most one running request per person. A new one replaces the old. The limit counts tokens that were really calculated, so that cancelled requests cost little. Answers for the same beginning are cached. Requests of this kind get a class of their own with a strict time limit: what has waited longer than 300 milliseconds is thrown away without calculation. We measure the share of shown suggestions that are accepted, per euro.

**Exercise 71.30 (hard).** Your ledger and the file of the card company differ on 0.02 percent of the payments every day. A manager says that this is little. What do you answer, and how do you proceed?

*Solution.* With a million payments per day, these are 200 customers *per day*, each of whom has paid without getting something or the other way round. And a constant share points to a systematic cause. I sort the differences into kinds: only in our books, only in theirs, in both with different amounts, or on different days. The last kind is often harmless, a payment at midnight. For the others I follow single payments through their states. “Only in theirs” usually means that an answer was lost and was treated as a failure. I repair the cause and correct each case by a new entry, never by changing an old one. Every difference older than two days gets a person who is responsible.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
near = lambda x, y, tol=6e-3: np.allclose(x, y, atol=tol, rtol=0); e = math.exp; ln = math.log
assert near([40 + .7 * 80, 30 + .75 * 60, 50 * 20 + .01 * 500, .01 + 1000 / 500], [96, 75, 1005, 2.01]) and near([2 ** 41 / 1000 / 86400 / 365.25, 2 ** 12 * 1000 * 1024 / 1e9], [69.7, 4.19], .02)
assert near([62 ** 7 / 1e12, 62 ** 6 / 1e9, 6e9 / 62 ** 7, 1e8 / 30 / 86400], [3.52, 56.8, .0017, 38.6], .06) and divmod(125, 62) == (2, 1)
def code(n, signs="0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"): return (code(n // 62) if n >= 62 else "") + signs[n % 62]
assert code(125) == "21" and code(10 ** 6) == "4c92" and near([23 * 22 / 2 / 365, 1 - math.prod(1 - i / 365 for i in range(23))], [.693, .507])
# Crawler: freshness, value of one more visit, candidates.
F = lambda l, f: f / l * (1 - e(-l / f)); D = lambda l, f: (1 - e(-l / f) - l / f * e(-l / f)) / l
assert near([F(1, 1), F(100, 1), F(100, 2), F(2, 1), F(2, 4)], [.632, .01, .02, .432, .787], 1e-3) and near((F(2, 1 + 1e-6) - F(2, 1 - 1e-6)) / 2e-6, D(2, 1), 1e-6) and D(2, 1e-3) <= .5
band = lambda s, b, r: 1 - (1 - s ** r) ** b; assert near([band(.5, 16, 8), band(.7, 16, 8), band(.6, 20, 5), band(.3, 20, 5)], [.061, .613, .80, .047], 5e-3) and near(400 * .5, 200)
# Feed, notifications, trending, counters.
assert near([1e8 * 300 / 86400 / 1e3, 5e9 / 86400 / 1e3, 1e13 / 3e10], [347, 57.9, 333], .5) and near([.08 * .5, .0005 * 60, .001 * 60, 13 / 10, 910 / 210, .05 * .3, .0002 * 40, .015 / 40], [.04, .03, .06, 1.3, 4.33, .015, .008, .000375])
def misra(xs, k):
    c = {}
    for x in xs:
        if x in c or len(c) < k: c[x] = c.get(x, 0) + 1
        else: c = {y: v - 1 for y, v in c.items() if v > 1}
    return c
def space(xs, k):
    c = {}
    for x in xs:
        if x in c or len(c) < k: c[x] = c.get(x, 0) + 1
        else: y = min(c, key=c.get); c[x] = c.pop(y) + 1
    return c
assert misra("abaca", 2) == {"a": 2} and misra("xyxzzxz", 2) == {"x": 2, "z": 2} and space("xyxzzxz", 2) == {"x": 3, "z": 4}
# Fair shares step by step, percentiles, sketch classes, codes for lost disks.
def fair(cap, need):
    n, used, order = {u: 0 for u in need}, np.zeros(2), ""; live = sorted(need)
    while live:
        u = min(live, key=lambda v: max(n[v] * np.array(need[v]) / cap))
        if (used + need[u] <= cap).all(): used += need[u]; n[u] += 1; order += u
        else: live.remove(u)
    return n, order
assert fair(np.array([9, 18.]), {"A": [1, 4], "B": [3, 1]}) == ({"A": 3, "B": 2}, "ABABA") and fair(np.array([12, 24.]), {"A": [2, 2], "B": [1, 6]})[0] == {"A": 5, "B": 2}
p99 = lambda m: m * e(.8 * 2.3263); assert near([p99(5), p99(20), (3 * p99(5) + p99(20)) / 4], [32.2, 128.6, 56.3], .1) and near([ln(1e6) / ln(1.01 / .99), 9 / 6, 14 / 10, 2 ** 22 / 1e6, 1e6 * 1.4 * 86400 / 1e9, 1e6 * 16 * 86400 / 1e12], [690.8, 1.5, 1.4, 4.19, 121, 1.38], .06)
g = 1.01 / .99; assert near([1 - 2 / (g + 1), 2 * g / (g + 1) - 1], [.01, .01], 1e-9)
# One bucket, two ways to store it: the same decisions for random requests.
r = np.random.default_rng(1); B, rate = 5, 2.0; k, seen, full = B, 0.0, 0.0
for t in np.sort(r.uniform(0, 200, 700)):
    k = min(B, k + rate * (t - seen)); seen = t; a = k >= 1 - 1e-9; b = full <= t + (B - 1) / rate + 1e-9; assert a == b
    if a: k -= 1; full = max(full, t) + 1 / rate
# File distribution, money, matching, waiting.
assert near([5000 * 8 / 3600, math.ceil(math.log2(5001)) * 8, 8 + 5000 * .008, 1.2 * 1, 40 * .03], [11.1, 104, 48, 1.2, 1.2], .02) and (2 + 12, 3 + 3) == (14, 6) and near(math.log2(5e7), 25.6, .05) and near([5e6 / 86400, 2 * 1.2], [57.9, 2.4], .05)
assert (200 // 8, 100 - 25, 100 * 8 - 200) == (25, 75, 600)
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Designing bounded fan-out

**Fundamentals.** A client request starts ten calls in parallel. Each eventually replies. What determines how soon the client can combine all ten results?

**Follow-up.** Each call independently meets its deadline with probability 0.99. Find the all-success probability and propose a change for optional sources.

### Worked solutions

**Fundamentals.** The slowest answer. The client can combine the results only when the last one has arrived. Joining them and sending them back come on top.

**Follow-up.** All ten are in time with probability $0.99^{10}=0.904$, if they are independent. So almost every tenth request has at least one late part. Decide which sources are really necessary. For the others, set a shorter time limit and return the answer without them, with a note which source is missing. Measure both, the time and the share of incomplete answers. In reality the calls often use the same network or the same store, so several are late together. Then the probability is different, and a second request to the same store does not help.

## Further reading

Alex Xu, *System Design Interview: An Insider's Guide* (volumes 1 and 2, 2020 and 2022), solves many of these problems in interview format. Allan Heydon and Marc Najork, "Mercator: a scalable, extensible web crawler" (WWW 1999), introduced the frontier design. Gurmeet Singh Manku, Arvind Jain and Anish Das Sarma, "Detecting near-duplicates for web crawling" (WWW 2007), and Andrei Broder, "On the resemblance and containment of documents" (1997), define SimHash-based and MinHash-based detection. Junghoo Cho and Hector Garcia-Molina, "Effective page refresh policies for web crawlers" (ACM TODS 2003), analyse recrawl allocation. Tuomas Pelkonen et al., "Gorilla: a fast, scalable, in-memory time series database" (VLDB 2015), describes metric compression. Ali Ghodsi et al., "Dominant resource fairness" (NSDI 2011), and the Borg paper by Abhishek Verma et al., "Large-scale cluster management at Google with Borg" (EuroSys 2015), cover cluster scheduling. Rajesh Nishtala et al., "Scaling Memcache at Facebook" (NSDI 2013), is a detailed account of caching at scale. For the theory added in this edition: Jean-Yves Le Boudec and Patrick Thiran, *Network Calculus* (Springer, 2001); Junghoo Cho and Hector Garcia-Molina, "Effective page refresh policies for web crawlers" (TODS 2003); Jayadev Misra and David Gries, "Finding repeated elements" (1982), and Ahmed Metwally, Divyakant Agrawal and Amr El Abbadi, SpaceSaving (ICDT 2005); Charles Masson, Jee Rim and Homin Lee, DDSketch ([arXiv:1908.10693](https://arxiv.org/abs/1908.10693)); Zohar Karnin, Kevin Lang and Edo Liberty, KLL ([arXiv:1603.05346](https://arxiv.org/abs/1603.05346)); Ted Dunning, t-digest ([arXiv:1902.04023](https://arxiv.org/abs/1902.04023)); and Ali Ghodsi et al., "Dominant resource fairness" (NSDI 2011). The laboratory checks the stated guarantees.

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D07: Distributed-systems foundations: MapReduce, Dynamo, Spanner, Raft](source:D07).

*Added in December 2026.* The questions marked as reported come from PracHub: [gateway for language models](https://prachub.com/interview-questions/design-a-priority-aware-llm-gateway-across-multiple-model-providers) (Harvey) and [concurrent crawler](https://prachub.com/interview-experiences/anthropic-software-engineer-interview-experience-concurrent-web-crawler-single-threaded-then-multi-threaded) (Anthropic, read as a search extract). The distribution of a large file is listed in an [interview guide by Aced](https://www.aced.io/blog/anthropic-system-design-interview), which names no candidates. The origin of these questions was not verified, and the wording here is ours. The numbers in the designs are assumptions unless a source is named.

