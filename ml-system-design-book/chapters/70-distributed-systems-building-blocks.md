# Distributed-systems building blocks for machine-learning engineers

A customer opens the page of an online shop, and the shop wants to show her twenty products that she may like. The program that sorts the products needs some facts about her and about two hundred candidates. These facts lie on several machines, because one machine could neither hold them nor answer quickly enough. Nineteen of these machines answer after three milliseconds. The twentieth does not answer. Is it slow? Has it failed? Did the question get lost, or the answer? The program cannot know. All that it sees is silence, and the customer is waiting.

In the same company, an engineer presses the button “train the new model”. After thirty seconds, her screen says “no answer”. Has the training begun? If she presses again, she may start the expensive job twice. If she does not, perhaps nothing happens at all.

Both situations have the same root. As soon as several machines work together, some of them can fail while the others continue, and nobody has a complete view. This chapter explains the parts from which people build reliable services although this is so: load balancers, storage, copies, caches, queues, agreement between machines, and rules for repeating a call. For each part we ask three questions. Which problem does it solve? What exactly does it promise? And with which accident does the promise end?

## From one machine to many

### The shop on a single computer

Let us begin with the smallest possible shop. One computer runs one program, and the program has a database on its own disk. This is a good design. Everything is in one place, every read sees the last write, and there is one clock. For a small shop, nothing more is needed, and an interview answer that begins with “one machine is enough up to this point” is a strong one.

Three things push us away from it. The first is **load**. We assume the following numbers for our shop and will use them through the whole chapter: 50 million customers, 2 million products, and 10,000 pages per second in the busiest hour. If one page needs 5 milliseconds of a processor core, then 10,000 pages need 50 seconds of work in every second, so 50 cores must be busy all the time. The second is **size**. With 2 KB of facts per customer, the customers alone need $50\cdot10^6\cdot2$ KB = 100 GB. That still fits on one disk, but the record of everything that was shown and clicked, almost 900 GB per day as we will calculate later, does not fit for long. The third is **failure**. If the machine works 99 percent of the time, the shop is closed for 3.65 days per year.

### What becomes possible, and what becomes hard

Two machines can do what one cannot. Suppose that each fails independently and is unavailable 1 percent of the time. Then both are unavailable together only $0.01\cdot0.01=0.0001$ of the time, 53 minutes per year instead of 3.65 days. The word “independently” carries the calculation. If both hang on the same power supply, the second machine gives nothing during a power cut. We will come back to this several times. (Chapter 69 calculates availability in more detail.)

The opposite happens when one page needs *all* of several machines. If a page needs 20 machines and each is available 99.9 percent of the time, then the page is available $0.999^{20}=98.0$ percent of the time. So copies make a system safer, and dependencies make it weaker. Much of this chapter is about turning dependencies into copies, or into something that we can do without for a moment.

A few words will be used all the time. A **server** is a program that answers requests, and a **client** is a program that sends them. The same program is often both: our ranking service is a server for the web page and a client of the database. A **node** is one machine, or one such program on it. A **replica** is one of several equal copies, of a program or of data. The **state** of a program is what it must remember from one request to the next. The **latency** is the time from the question to the answer, and the **throughput** is the number of requests handled per second.

Three facts make many machines harder than one, and they are the reason for almost everything below.

**A missing answer has no meaning.** When a client hears nothing, four things are possible: the request was lost, the server is dead, the server is slow, or the work was done and the answer was lost. From outside, the four look the same. The client can only wait for a certain time, the **timeout**, and then decide without knowing.

**There is no common clock.** Every machine has its own, and they differ by some milliseconds, sometimes by much more. “The newest value” is therefore not simply the one with the largest time.

**A program can stop at any point and continue later.** The operating system may pause it, or a cleaning of the memory may take seconds. When it wakes up, it believes that no time has passed. Meanwhile, others may have taken over its work.

The table shows where the chapter is going. Each row is a problem that appears because of these facts or because of the size.

| Problem | Building block | Price or remaining danger |
|---|---|---|
| Too many requests for one server | Several replicas behind a load balancer | State must live somewhere else |
| Too much data for one machine | Partitioning | Very popular keys, questions that touch all parts |
| A machine with data fails | Replication | Copies differ for a while |
| Copies must not differ | Consensus | One more trip through the network, no progress without a majority |
| The same work is repeated for every request | Cache | Old values |
| Work arrives faster than it can be done | Queue or log | Delay, and the same message twice |
| A call gets no answer | Timeout, retry, idempotency key | Retries can make an overload worse |

## Service interfaces and the request path

### The way of one click

Let us follow the customer's click (Figure 70.1). Her browser knows only a name, such as `shop.example`. Computers find each other by numbers, the IP addresses. The **domain name system (DNS)** is the telephone book that translates the one into the other. The shop can give different answers to different customers, for example the address of the data center that is nearest. The answer may be kept for some minutes, so a change in this telephone book takes effect slowly.

Pictures and other files that are equal for everybody need not come from the shop itself. A **content delivery network (CDN)** has machines in hundreds of cities and keeps copies there. If a photograph lies 10 milliseconds away and not 100, the page appears faster, and the shop's own servers have less to do. A CDN can also keep answers of programs for a short time, if they are the same for all customers.

The request for the personal recommendations goes to the shop's data center. There it first meets a **load balancer**, a program that knows all replicas of a service and passes each request to one of them. There are two kinds. A balancer at **layer 4** looks only at the addresses and the connection. It is fast, and it sends everything that belongs to one connection to the same replica. A balancer at **layer 7** understands the protocol, for example HTTP. It can send `/search` to one service and `/recommend` to another, distribute the single requests of one connection, end the encryption (TLS), and repeat a failed request elsewhere. For this it must read every request, which costs more. The names come from a model that describes a network as seven layers (Chapter 145).

Behind it often stands an **API gateway**. It does the work that every service would otherwise have to do for itself. Who is the caller? Is this call allowed? Does the request have the right form? Has this caller sent too many? For the last question, one gives every customer a number of tokens that grows again with time, for example 10 per second and never more than 20. Every request costs one token. Without a token, the answer is “too many requests”. This is **rate limiting**, and Chapter 71 works it out with all its difficulties.

Then the request reaches the ranking service. It has no list of the addresses of the other services written into it, because these change several times a day. It asks a **service discovery**, a directory in which every living replica is entered. This may be a special database, the internal DNS, or a **service mesh**, a set of small helper programs beside every service that do the finding, the encrypting and the repeating.

The services speak to each other through **remote procedure calls (RPC)**. The program calls a function, and the function runs on another machine. Inside a company, gRPC with Protocol Buffers is common. The messages are described in a file, are short binary data on the wire, and the code of the client is generated from the description. For the outside world one usually takes HTTP with JSON (“REST”), which is longer but readable for everybody. The danger of a remote call is that it *looks* like a local one. A local function returns or fails. A remote one can also remain silent.

![Figure 70.1. Common building blocks of an online service with its data plane. Stateless services scale by replication behind load balancers; state lives in caches, replicated databases, partitioned logs, and object storage; stream and batch processors derive new state from the log.](../diagrams/sd-building-blocks.svg)

In the figure, the services in the middle keep nothing between two requests. Such a service is called **stateless**. Any replica can answer any request, a dead one can be replaced by a new one, and more load needs only more replicas. The state has not disappeared, of course. It has moved into the caches, databases and logs behind the services, and there the difficult questions begin.

What about messages that the server wants to send without being asked, such as “your parcel has left”? One possibility is that the browser asks again every few seconds, which is simple and wasteful. The others keep a connection open: with **server-sent events** the server can send, and with a **WebSocket** both sides can. An open connection is state, because the next message must go through exactly the machine that holds it. The machines therefore need a common table that says which customer hangs on which machine.

### How the load balancer chooses

How many replicas does our ranking service need, and which one gets the next request? One replica shall handle 100 requests per second when it is fully busy, 10 milliseconds each. For 10,000 requests per second, 100 replicas would then be busy without a pause, and the queues in front of them would grow without end. Chapter 69 derives why waiting explodes near full load. In its simplest model, a request that needs 10 ms spends $10/(1-\rho)$ ms in the system on average, where $\rho$ is the busy share. With $\rho=0.7$ this is 33 ms. So we take $10{,}000/(100\cdot0.7)=143$ replicas, and some more for failures.

The simplest rule for the balancer is **round robin**: one after the other, in a circle. It gives every replica the same *number* of requests. This is not the same as the same *load*. Imagine that one of ten replicas is ill. Its disk is half broken, or a neighbour takes away its processor, and it needs 30 ms per request instead of 10. With 700 requests per second in total, each replica gets 70 per second. The healthy ones can do 100. The ill one can do 33, so its queue grows by 37 requests every second, for ever.

A better rule is **fewest open requests**: the balancer counts the requests that it has sent to each replica and that are not yet answered. The ill replica answers slowly, its count stays high, and it gets less. The balancer need not know why. With many balancers, each knows only its own counts, and all may choose the same empty replica at the same moment. The compromise is called **power of two choices**: draw two replicas at random and take the one with fewer open requests. Chapter 69 derives how much this gains compared with one random choice.

The program compares the three rules with one ill replica among ten.

```python
import numpy as np, heapq
# Three ways to distribute requests over 10 replicas. Times are in milliseconds.
# Nine replicas need 10 ms per request on average, the tenth is ill and needs 30 ms.
def balance(policy, n=60_000, seed=70):
    g = np.random.default_rng(seed)
    mean = np.array([10.0] * 9 + [30.0])
    free = np.zeros(10)
    # leaving[s]: the finishing times of the requests that are open at replica s
    leaving = [[] for _ in range(10)]
    t = 0.0
    times, to_ill = [], 0
    for i in range(n):
        # 700 requests arrive per second
        t += g.exponential(1000 / 700)
        for q in leaving:
            while q and q[0] <= t:
                heapq.heappop(q)
        if policy == 'round robin':
            s = i % 10
        elif policy == 'two choices':
            a, b = g.choice(10, 2, replace=False)
            s = a if len(leaving[a]) <= len(leaving[b]) else b
        else:
            s = min(range(10), key=lambda k: len(leaving[k]))
        done = max(t, free[s]) + g.exponential(mean[s])
        free[s] = done
        heapq.heappush(leaving[s], done)
        times.append(done - t)
        to_ill += s == 9
    return np.median(times), np.percentile(times, 99), to_ill / n
for policy in ['round robin', 'two choices', 'fewest open requests']:
    med, p99, ill = balance(policy)
    print(f"{policy:20s}: median {med:4.1f} ms, 99th percentile {p99:7.1f} ms, "
          f"to the ill replica {ill:.3f}")
```

| Rule | Median | 99th percentile | Share for the ill replica |
|---|---|---|---|
| Round robin | 16.5 ms | 83,779 ms | 0.100 |
| Two choices | 14.9 ms | 114.5 ms | 0.046 |
| Fewest open requests | 9.0 ms | 62.4 ms | 0.031 |

Look at the third column. (The 99th percentile is the time that 99 percent of the requests do not exceed.) With round robin, the slowest percent of the customers would wait for more than a minute, and the number would grow if we simulated a longer time. The other two rules find the ill replica without being told.

There is one trap. A replica that is broken in such a way that it answers *immediately* with an error has always few open requests. It then attracts more and more traffic and destroys it. Therefore the balancer must also count errors, and it must ask each replica regularly whether it is able to work. We return to these **health checks** later.

### Retrying a request that creates state

Now to the engineer and her training job. She submits it, the server creates it and sends back the number 1, and this answer is lost. A timeout tells her program that no result has come. It cannot tell whether the job exists. If the program simply sends the request again, the server sees a second wish for a training and creates job 2.

For reading, repeating is harmless. If I ask for the price of a tent twice, nothing has changed. An operation with this property, that doing it twice has the same effect as doing it once, is called **idempotent**. “Set the price to 80” is idempotent. “Reduce the price by 10” is not, and “create a job” is not either.

We can make it so. The program invents a random name for the *wish*, for example `k1`, before the first attempt, and sends it along with every attempt. This name is the **idempotency key**. The server keeps a table of the keys that it has seen, with the result. When `k1` comes again, it does not create anything and returns the number that is noted there. A new wish needs a new key, even if its content is the same, because the engineer may really want to train twice.

Some details decide whether this works. The key belongs to a caller and an operation, since two customers might invent the same one. The server also stores the content of the request, or a short fingerprint of it. If the same key comes with *another* content, something is wrong in the client, and the server answers with an error instead of guessing. And keys cannot be kept for ever. As an example from practice, the payment company Stripe writes in its documentation (for version 1 of its interface) that its keys may be removed once they are at least 24 hours old, and that a request with a reused key is then treated as new. It also compares the parameters and reports an error if they differ. The time for which a key is kept is thus part of the contract with the client.

The most common mistake is to write this as two steps: “look whether the key exists; if not, create the job”. Two attempts can arrive at the same moment at two replicas. Both look, both see nothing, and both create a job. The check and the creation must be *one* step. A database offers exactly this. A column can be declared **unique**, and then the database itself refuses the second row with the same key, whoever comes first. And several writes can be put into one **transaction**, which means that either all of them happen or none.

What if the job must then be sent to a queue for the training machines? The database and the queue are two systems. If the server dies between writing to the one and sending to the other, a job exists that nobody will ever start. So we write the *intention to send* into the same transaction, as a row in a table called **outbox**. A separate small program reads this table, sends every open message, and notes that it was sent. If it dies between the sending and the note, it will send the message again. So the message can come twice, and the training machine must check the job number before it starts. Nothing is lost, and nothing is done twice.

```python
import sqlite3
# Submitting a job with an idempotency key and an outbox.
# One transaction writes the job, the key and the message.
shop_db = sqlite3.connect(":memory:")
shop_db.executescript("""
CREATE TABLE jobs (id INTEGER PRIMARY KEY, payload TEXT);
CREATE TABLE keys (caller TEXT, key TEXT, payload TEXT, job INTEGER,
                   PRIMARY KEY (caller, key));
CREATE TABLE outbox (id INTEGER PRIMARY KEY, job INTEGER, sent INTEGER DEFAULT 0);
""")
def submit(caller, key, payload, crash=False):
    run = shop_db.execute
    try:
        # "with" commits at the end, or undoes everything after an error
        with shop_db:
            job = run("INSERT INTO jobs (payload) VALUES (?)", (payload,)).lastrowid
            run("INSERT INTO keys VALUES (?, ?, ?, ?)", (caller, key, payload, job))
            run("INSERT INTO outbox (job) VALUES (?)", (job,))
            if crash:
                raise RuntimeError("server died before the commit")
        return job
    except sqlite3.IntegrityError:
        # The key exists already, so the job row above was undone.
        find = "SELECT payload, job FROM keys WHERE caller = ? AND key = ?"
        old, job = run(find, (caller, key)).fetchone()
        return job if old == payload else "conflict"
def publish(queue, crash_before_note=False):
    waiting = shop_db.execute("SELECT id, job FROM outbox WHERE sent = 0")
    for row, job in waiting.fetchall():
        # Step 1: send. Step 2: note that it was sent.
        queue.append(job)
        if crash_before_note:
            return
        with shop_db:
            shop_db.execute("UPDATE outbox SET sent = 1 WHERE id = ?", (row,))
def count(table):
    return shop_db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
try:
    submit("ann", "k1", "train ranker", crash=True)
except RuntimeError:
    print("crash before the commit:", count("jobs"), "jobs,",
          count("outbox"), "messages")
print("first try: job", submit("ann", "k1", "train ranker"))
print("repetition: job", submit("ann", "k1", "train ranker"))
print("same key, other content:", submit("ann", "k1", "train search"))
print("new key: job", submit("ann", "k2", "train ranker"))
job_queue = []
publish(job_queue, crash_before_note=True)
publish(job_queue)
# The worker starts each job number only once.
started = sorted(set(job_queue))
print("messages:", job_queue, "| started:", started, "| stored:", count("jobs"))
```

Go through the output line by line. The server that died before the commit has left nothing behind, neither a job nor a message. The first attempt creates job 1, and the repetition gets the same number. The same key with another content is a conflict, and a new key gives job 2. Then the publisher dies after sending message 1 and before the note. So the queue contains 1, 1 and 2, and the worker still starts only two jobs.

**Quick exercise.** Two replicas process the same submission key concurrently. Replica A commits the job and then crashes before replying. Replica B sees the committed key. What should B return? What if B sees the key with a different payload?

**Solution.** B compares the content. If it is the same, B returns the number of the job that A has created. The crash of A does no harm, because the job, the key and the open message were written in one transaction, and the publisher will send the message. If the content is different, B answers with a conflict. All of this holds only as long as the key is stored.

### Pagination and schema changes

Two smaller questions about interfaces come up often. The first is how to return a long list. Our engineer looks at her jobs, newest first, 3 per page. The obvious request for the second page is “skip 3, give me 3”. This has two weaknesses. To skip the first million entries, the database must run over them. And look what happens if a new job arrives between the two requests. The list was 9, 8, 7, 6, 5, 4. She has seen 9, 8, 7. Now job 10 appears at the top. “Skip 3” now skips 10, 9, 8, and page two begins with 7, which she has already seen.

With a **cursor**, the client says instead: “give me 3 after job 7”. The next page is 6, 5, 4, whatever has been added at the top. The order must be unique. If we sort by the time of creation and two jobs have the same time, we add the number of the job as a second criterion, `(created_at, id)`. An index makes the jump to this position fast. The cursor does not freeze the list. If an old job is deleted or changes its place, she may still miss something. Whoever needs an exact picture of one moment must ask for a **snapshot**, a fixed view of the data as of that moment.

The second question is how to change the format of the messages. The new version of a service is never installed on all machines at the same moment. For some minutes or days, old and new versions talk to each other. So a new reader must understand old messages, and an old reader must survive new ones. The usual rule is to add only fields that may be missing, with a documented value for this case, and never to change the meaning of an existing field.

In Protocol Buffers, the wire carries no names but numbers: field 3 has the value 80. Suppose field 3 was the price in dollars. Somebody deletes it, and a year later somebody else uses the free number 3 for the weight in grams. An old program that is still running now reads a weight of 2,000 as a price. The documentation therefore says that field numbers should never be reused, and the language has a word, `reserved`, with which one locks the number of a deleted field.

## Storage engines

### Why the disk decides the design

A database must do two things: keep data safe, and find them again. Both depend on the physical disk, so we need two facts about it. First, a disk reads and writes in blocks, often of 4 KB, and not in single bytes. Second, writing one long piece is much faster than writing many small pieces at different places. On an old rotating disk, the arm must move for each place, which takes about 10 milliseconds, so about 100 small writes per second are possible. On a solid-state disk the difference is smaller, but it exists.

What is the fastest way to write? To append everything at the end of a file. What is the slowest way to read? To search this file from the beginning. A **storage engine** is the part of a database that finds a compromise between the two, and there are two famous ones.

Both use the same trick against crashes. Before anything is changed, the change is written at the end of a file, the **write-ahead log**, and the operating system is asked to really bring it to the disk. Only then does the customer hear “saved”. If the machine now fails, the database reads this file after the restart and does again what was not finished. The log is written from left to right, so it is fast.

A **B-tree** keeps all keys sorted, in pages of a fixed size, for example 4 KB or 8 KB. The pages form a tree. The top page says “keys from A to C are down there, from D to F over there”, and so on until the page with the data. If a page can hold 500 such directions, then two levels distinguish 250,000 pages, three levels 125 million, and four levels 62 billion. So among a billion records, three or four steps are enough, and the upper pages usually lie in memory. A change is made in place: read the page, change the 100 bytes, write the page back. Reading is fast and predictable, and neighbouring keys lie together, so that “all orders from March” is one run. This is why most relational databases use B-trees. The weak side is writing. Each small change writes a complete page, and the pages lie all over the disk.

A **log-structured merge tree (LSM tree)** goes the other way. New values are first collected in memory in a sorted table, the **memtable** (and in the write-ahead log, for safety). When it is full, it is written to the disk in one long piece as a sorted file that is never changed again. Such a file is called an **SSTable**, or a run. If the price of the tent changes, the new value stands in a new file, and the old one is still in the old file. So a reader must look into the newest file first and then into older ones. To delete something, one writes a mark, the **tombstone**, that says “gone”. From time to time, a **compaction** merges several files into one and throws away what is out of date.

The large key–value and wide-column stores, such as Bigtable, Cassandra and HBase, work in this way, and so does RocksDB, a storage engine that is built into many other systems. Writing is very fast, and reading is harder. For a key that does not exist, one would have to open *every* file. A small helper for each file, the Bloom filter, answers “certainly not here” in most cases without opening it. We will build one later in this chapter.

Here is a complete small LSM tree for the stock of our shop. The memory holds only four keys, so that something happens.

```python
# A small LSM tree. Memory holds up to 4 keys.
# A full memory becomes a sorted file that is never changed (a "run").
class SmallLSM:
    def __init__(self, size=4):
        self.size = size
        self.mem = {}
        # newest run first
        self.runs = []
    def put(self, k, v):
        self.mem[k] = v
        if len(self.mem) == self.size:
            self.runs.insert(0, dict(sorted(self.mem.items())))
            self.mem = {}
    def delete(self, k):
        # None is the tombstone
        self.put(k, None)
    def get(self, k):
        # returns the value and the number of files that were opened
        for opened, part in enumerate([self.mem] + self.runs):
            if k in part:
                return part[k], opened
        return None, len(self.runs)
    def compact(self):
        merged = {}
        for run in reversed(self.runs):
            # newer values overwrite older ones
            merged.update(run)
        self.runs = [{k: v for k, v in sorted(merged.items()) if v is not None}]
stock = SmallLSM()
for k, v in [("tent", 5), ("rope", 9), ("lamp", 2), ("boot", 7),
             ("tent", 4), ("cup", 1), ("map", 3), ("pan", 8)]:
    stock.put(k, v)
stock.delete("lamp")
print("files", len(stock.runs), "| (value, files opened):", "tent", stock.get("tent"),
      "boot", stock.get("boot"), "lamp", stock.get("lamp"), "ski", stock.get("ski"))
for k in ["axe", "hat", "bag"]:
    stock.put(k, 6)
stock.compact()
print("files", len(stock.runs), "| (value, files opened):", "tent", stock.get("tent"),
      "boot", stock.get("boot"), "lamp", stock.get("lamp"), "ski", stock.get("ski"))
# Now count the rewriting. The unit is one full memory, and all keys are new.
def levelled(flushes, T=10):
    # level[i] is the size of the only run of level i
    level = [0] * 6
    written = 0
    for _ in range(flushes):
        moved = 1
        for i in range(6):
            level[i] += moved
            written += level[i]
            if level[i] < T ** (i + 1):
                break
            moved = level[i]
            level[i] = 0
    return written / flushes
def tiered(flushes, T=10):
    # runs[i] is the number of runs of level i, each of size T**i
    runs = [0] * 6
    written = 0
    for _ in range(flushes):
        for i in range(6):
            runs[i] += 1
            written += T ** i
            if runs[i] < T:
                break
            runs[i] = 0
    return written / flushes
for n in [100, 1_000, 10_000]:
    print(f"{n:6d} memories: every byte written {levelled(n):5.1f} times (levelled), "
          f"{tiered(n):3.1f} times (tiered)")
```

The first line shows the state before the merging. The tent has the new value 4, found in the first file. The boots are in the second file. The lamp was deleted, and the answer comes from the tombstone in memory. For skis, which never existed, both files had to be opened. After the compaction there is one file, the old value of the tent is gone, and so is the lamp together with its tombstone.

### Amplification, quantified

The second part of the program counts how often a byte is written. This leads to the way in which engineers compare storage engines. Three numbers matter. **Write amplification** is how many bytes go to the disk for each byte of the user. **Read amplification** is how many places one must look at for one question. **Space amplification** is how much larger the data are on the disk than the data that are still valid.

Let the memory hold $B$ bytes and the whole database $N$ bytes. The files are arranged in levels, and each level may be $T$ times larger than the one above it. $T$ is the **size ratio**, often 10. Level 1 holds up to $TB$ bytes, level 2 up to $T^2B$, and so on. All data must fit, so the number of levels $L$ satisfies $T^LB\approx N$, or

```math
L\approx\log_T\frac NB .
```

With 1 GB of memory, 1,000 GB of data and $T=10$, this gives $L=3$.

There are two ways to merge. In the **tiered** (or size-tiered) way, a level collects $T$ files. When the tenth is there, all ten are merged into one file of the next level. So each byte is written once per level, and the write amplification is about $L$. But a reader may have to look into up to $T$ files on every level, $TL$ in total. And if the same few keys are changed again and again, up to $T$ copies of them may lie around.

In the **levelled** way, each level consists of a single sorted run. When new data come into a level, they are merged with what is there, and the whole run is written again. How often is a byte rewritten in one level? The level begins empty. The first portion causes a writing of 1 portion, the second of 2, and the tenth of 10. For ten portions of data, $1+2+\dots+10=55$ portions are written, which is 5.5 per portion, or in general

```math
\frac{1+2+\dots+T}{T}=\frac{T+1}{2}.
```

So levelled merging writes about $L(T+1)/2$ times, which one usually states as “of the order $TL$”. (In the usual estimate, a level is nearly full most of the time, and each portion then costs up to $T$.) In return, a reader finds at most one run per level.

| Written in total (memories) | Levelled, measured | Tiered, measured |
|---|---|---|
| 100 | 12.0 | 3.0 |
| 1,000 | 17.5 | 4.0 |
| 10,000 | 23.0 | 5.0 |

The numbers grow by exactly 5.5 and by exactly 1 whenever the data become ten times larger. That is the formula with one additional write for the data that just arrive in the last level.

How many disk reads does a question cost? Suppose that each file has a Bloom filter that says “perhaps” wrongly with probability $\varepsilon$. If the key lies in one of $R$ runs, we open this one and, on average, less than $\varepsilon R$ others. So the expected number is at most about $1+R\varepsilon$. With $R=30$ and $\varepsilon=0.01$ this is 1.3 instead of up to 30. This is why LSM trees are usable at all for reading single keys. For a range (“all keys from A to C”), a Bloom filter does not help, and every run must be opened.

Space is the third number. In the levelled way, the last level holds most of the data. The levels above it are together about $1/T$ of its size, and only they can contain newer versions of the same keys. So at most about $1+1/T=1.1$ times the necessary space is used. In the tiered way it can be up to about $T$ times, if the same keys are written again and again.

And the B-tree? Its height is $\log_bN$, where $N$ is now the number of records and $b$ the number of directions in one page, so 3 or 4 pages are read. For a change of 100 bytes it writes a page of 4 KB, which is a factor of about 40, plus the log.

| Engine ($N/B=1{,}000$, $T=10$, $L=3$) | A byte is written about | Runs or pages per question | Space |
|---|---|---|---|
| LSM, levelled | 16 to 30 times | up to 3 runs | 1.1 times |
| LSM, tiered | 3 times | up to 30 runs | up to about 10 times |
| B-tree, 4 KB pages, 100-byte records | 40 times, plus log | 3 or 4 pages | pages are partly empty |

These are countings and not measurements of real products. Real engines merge only parts of a level, or use the tiered way above and the levelled way below. The direction remains. Whoever wants to write less must read more or use more space. Athanassoulis and others (2016) have turned this into the **RUM conjecture** (read, update, memory): an access method that sets an upper bound for two of the three costs thereby also sets a lower bound for the third. It is a conjecture, and no theorem.

For machine learning this gives a simple guide. Clicks and counters, which are written all the time, belong in an LSM tree. Features that are looked up by key want a levelled LSM tree with Bloom filters, or a B-tree, and in both cases a lot of memory in front. For training, something else is best.

### Storage by columns

A training job reads millions of clicks, but from each only four of fifty columns. In a normal table, the fifty values of one click lie side by side. To get four of them, the disk must deliver all fifty. **Columnar storage** turns the table by 90 degrees. All values of the first column lie together, then all values of the second.

Let us calculate. A hundred million clicks with 50 columns of 8 bytes are 40 GB. By rows, the job reads all 40 GB. By columns, it reads $4/50$ of this, 3.2 GB. And the values of one column resemble each other, so they can be written more briefly. The column “country” may be `DE DE DE DE FR FR IT`. With a small table (0 = DE, 1 = FR, 2 = IT) each entry needs only a few bits. This is **dictionary encoding**. Then one writes “4 times 0, 2 times 1, once 2”, which is **run-length encoding**. For times one stores only the differences from one to the next, which is **delta encoding**.

Files in the formats Parquet and ORC are cut into **row groups**, for example of a million rows, and inside each group the columns lie separately. For each piece, the file notes the smallest and the largest value. If we ask for clicks after 1 March and the largest date of a piece is 27 February, the piece is skipped without being read. This works well if the rows are roughly sorted by date and badly if the dates are mixed.

The price is that one single row is spread over fifty places, and changing it means rewriting a whole piece. So columnar files are right for training tables and wrong for the question “give me the features of customer 17 within three milliseconds”. That is why most companies hold the features twice, in columnar tables for training and in a key–value store for serving. Keeping the two equal is a central problem of feature platforms, and Chapter 73 is about it.

## Kinds of databases and when machine-learning systems use them

### A short tour

The storage engine decides how bytes reach the disk. What the user sees is the **data model**: which questions may be asked, and what is promised for the answers. There are many products, but only a few kinds. We go through them with the shop in mind.

A **relational database** (PostgreSQL, MySQL, and, spread over many machines, Spanner or CockroachDB) holds tables with fixed columns. It can connect tables (“all jobs of the engineers in team A”), it can look up by columns other than the main key with the help of additional indexes, and it knows transactions. In the shop, the orders live here. In machine learning, it is the place for everything of which there is little but which must be right: the register of models, the list of experiments, the state of jobs, the budgets.

A **key–value store** (Redis, Memcached, DynamoDB) is a giant dictionary. One gives a key and gets a value, often in about a millisecond or less if it lies in memory. It cannot answer “which customers like tents?”, because it knows nothing about the inside of the values. In exchange, it can be spread over many machines very easily. Here live the features for serving, the user sessions, stored vectors, and caches.

A **wide-column store** (Bigtable, Cassandra, HBase) lies between the two. A row has a key and may have thousands of columns, often with a time for each value, and the rows are sorted. The history of one customer is then one row, or a run of neighbouring rows, with one entry per click. These systems are built for very many writes.

A **document store** (MongoDB, Firestore) keeps nested objects, such as a product with its sizes, colours and texts, without a fixed form. This is comfortable for a catalogue in which a tent has other properties than a rope.

**Object storage** (Amazon S3, Google Cloud Storage, Azure Blob) keeps whole files under a name, as many as one likes and at a low price. Amazon writes in its documentation that S3 is designed for a durability of 99.999999999 percent per year (the “eleven nines”). We will calculate later what is behind such a number. One request often takes tens of milliseconds, so it is no place for features during serving, but many requests at once give an enormous throughput. Raw events, training data, checkpoints and finished models lie here.

An object store is not a file system. An object is normally written as a whole (one special S3 storage class allows adding data at the end), and one does not change a few bytes in the middle. Listing millions of names takes long. In the usual kind there is no renaming either: it is a copy followed by a deletion. This matters for checkpoints. The trick “write under a temporary name, then rename” is not a single step here, so one writes all parts first and at the very end a small file that says “complete” (Chapter 90). Two things that were true for years are no longer true. S3 now promises that after a successful write, every later read of this object sees it. And it offers **conditional writes**: “write only if this name does not exist yet”, or “only if the object is still the version that I have read”. With the second, one can build a safe pointer to the live model, as we will see.

A **data warehouse** (BigQuery, Snowflake, Redshift) is a database with columnar storage for large analyses in SQL. A **data lake** is simpler: Parquet files in an object store. Files alone know no transactions. If a job is replacing 200 files and somebody reads in the middle, he gets a mixture of old and new. **Table formats** such as Apache Iceberg, Delta Lake and Apache Hudi repair this. A small metadata file lists all the data files that belong to the table at this moment, and a change writes new files and then exchanges the pointer to the metadata in one atomic step. A reader holds one version of the list and sees a consistent table. The combination is called a **lakehouse**. The old lists remain, and this gives **time travel**: one can read the table as it was last Tuesday. For machine learning this is precious. Write down the number of the snapshot with the model, and the training data can be recovered exactly, as long as the old snapshots are not deleted.

Finally, there are specialists. **Search engines** (Elasticsearch, OpenSearch, Vespa) hold for each word the list of documents in which it occurs (Chapter 79). **Vector databases** find the nearest neighbours of a vector, often with conditions on other fields (Chapter 82). **Graph databases** follow connections from node to node. For very large graphs in machine learning, one more often uses lists of neighbours in key–value stores or files (Chapter 83). **Time-series databases** store measurements such as latency per second and compress the similar neighbours.

| Data of the shop | Question that must be fast | Kind of store |
|---|---|---|
| Orders, budgets, state of training jobs | Change several things together, or none | Relational |
| Features of a customer | All facts for key 17, now | Key–value |
| History of clicks per customer | The last 100 entries of customer 17 | Wide-column |
| Raw events, models, checkpoints | Read very much at once | Object storage |
| Training table | 4 of 50 columns for a month | Columnar files with a table format |
| “warm jacket for children” | Texts with these words, or similar vectors | Search engine, vector database |

In an interview, do not choose by brand. Say which question must be answered, how often, how fast, and what may go wrong if the answer is old. The kind of store follows.

### What a transaction promises

A transaction puts several reads and writes into one unit. The usual promises are called **ACID**. **Atomicity**: all of it happens or none. **Consistency**: rules that the database knows, such as “no order without a customer”, hold afterwards. **Isolation**: transactions that run at the same time do not disturb each other. **Durability**: what was confirmed survives a crash. (This “consistency” has nothing to do with the consistency between copies that we discuss later. The same word is used for two things.)

Isolation is the one that surprises people. One tent is left. Two customers buy at the same moment. Both programs read “1 left”, both calculate $1-1=0$, and both write 0. The database is in order, and two people own the same tent. This is a **lost update**. There are three remedies, and it is good to know all of them. One can **lock**: whoever reads the row with the intention to change it makes the others wait. One can put the condition into the write: “reduce by 1 *where* the stock is at least 1”. The database runs the two one after the other, and the second changes zero rows. Or one works **optimistically**: read the stock and a version number, and write only if the version is still the same, else begin again. Locks are good if conflicts are frequent, and the optimistic way is good if they are rare. The last form is often called **compare-and-set**.

Chapter 65 explains the levels of isolation and what each still allows. Here we only need the two atomic tools, the unique key and the conditional write. They will solve more problems than one expects.

## Partitioning

### Two simple ways to divide

Our 50 million customers with 2 KB each fit on one machine, but the 10,000 pages per second need features of 200 candidates each, two million values per second. Assume that one machine of the store can deliver 100,000 values per second. Then we need at least 20 machines, and the data are divided among them. This is called **partitioning** or **sharding**. Each key belongs to exactly one part, and each part lies on one machine (or on several copies, which is the subject of the next section).

**Range partitioning** divides like an encyclopaedia: keys from A to C in the first volume, D to F in the second. Neighbours stay together, so “all clicks of customer 17 in March” is answered by one machine. The danger lies in the choice of the key. If the key begins with the time, all writes of today go to the last volume, and nineteen machines sleep while one drowns. Systems of this kind split a part when it becomes too large or too busy. A key that begins with the customer and then has the time avoids the problem.

**Hash partitioning** uses a **hash function** $h$, a rule that turns every key into a large number that looks random but is always the same for the same key. Key $k$ goes to machine $h(k)\bmod n$, the remainder of the division by the number of machines $n$. The keys are spread evenly, whatever they look like. In return, neighbours are torn apart, and a question about a range must go to all machines.

The second weakness appears when a machine is added. With $n=4$, a key with $h(k)=22$ lies on machine 2, since $22=5\cdot4+2$. With $n=5$ it belongs to machine 2 again, since $22=4\cdot5+2$. That was luck. The key 23 moves from 3 to 3, the key 24 from 0 to 4, and the key 25 from 1 to 0. For which numbers is the remainder the same? The pattern repeats every $n(n+1)$ numbers. Within the first $n(n+1)$ numbers the two remainders agree exactly for $0,1,\dots,n-1$. (To have the same remainder $r$ for both divisors, the number minus $r$ must be divisible by $n$ and by $n+1$, which have no common factor, so by their product.) So $n$ of $n(n+1)$ keys stay, a share of $1/(n+1)$. From 20 to 21 machines, only 4.8 percent stay, and 95.2 percent of all data travel through the network. For a cache, this means that it is suddenly empty.

### Consistent hashing

**Consistent hashing** avoids this. Imagine the numbers of the hash function as a clock face, a circle on which the largest number is followed by zero. Both the machines and the keys get a place on this circle through their hash. A key belongs to the first machine that one meets clockwise from it.

Take a circle from 0 to 99 with the machines A at 10, B at 40 and C at 80. The key at 25 belongs to B, the key at 60 to C, and the key at 90 goes over the top to A. A owns the arc from 80 to 10, which is 30 numbers, B owns 30, and C owns 40. Now machine D comes and gets the place 60. It takes from C the keys between 40 and 60. Everything else stays where it was. If B fails, its keys go to the next machine clockwise, and nobody else moves. On average, a new machine takes over its fair share, $1/(n+1)$ of the keys, and only these keys travel.

There are two flaws. The arcs have very different lengths, because random points are not evenly spaced. And when a machine fails, its *whole* load falls on a single neighbour. The remedy for both is to give each machine not one but $V$ points on the circle, for example 100. These are called **virtual nodes**. A machine then owns 100 small arcs. Long and short ones cancel out. When it fails, its arcs go to many different neighbours. And a machine that is twice as large can get twice as many points.

```python
import numpy as np, hashlib, bisect
rng = np.random.default_rng(2)

def h(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'big')

# 1. Consistent hashing: load imbalance and keys moved when a server is added.
def ring(servers, vnodes):
    points = sorted((h(f"{s}#{v}"), s) for s in servers for v in range(vnodes))
    return [p for p, _ in points], [s for _, s in points]

def owner(r, key_hash):
    pts, owners = r
    i = bisect.bisect(pts, key_hash) % len(pts)
    return owners[i]

keys = [h(f"key{i}") for i in range(200_000)]
servers = [f"s{i}" for i in range(20)]
for v in [1, 10, 100, 500]:
    r = ring(servers, v)
    counts = np.bincount([int(owner(r, k)[1:]) for k in keys], minlength=20)
    r2 = ring(servers + ["s20"], v)
    moved = np.mean([owner(r, k) != owner(r2, k) for k in keys[:50_000]])
    print(f"vnodes={v:4d}: max/mean load {counts.max()/counts.mean():.2f}, "
          f"cv {counts.std()/counts.mean():.3f}, keys moved on adding a server {moved:.3f}")
# Modulo hashing for comparison: fraction of keys that move from 20 to 21 servers.
print("modulo hashing, keys moved 20->21:", np.mean([k % 20 != k % 21 for k in keys]))
```

| Points per machine | Largest load / average | Variation (standard deviation / mean) | Keys moved, 20 to 21 machines |
|---|---|---|---|
| 1 | 3.27 | 0.859 | 0.044 |
| 10 | 1.67 | 0.301 | 0.062 |
| 100 | 1.15 | 0.086 | 0.043 |
| 500 | 1.10 | 0.045 | 0.047 |
| Remainder of the division | | | 0.952 |

With one point per machine, the busiest of 20 machines has more than three times the average. With 500 points, it has 10 percent more. The number of moved keys is always near $1/21=0.048$, and the scatter comes from the random place of the new machine.

### Arc lengths, jump and rendezvous hashing, and bounded loads

**Why is the largest arc so large?** Let $n$ points be placed at random on a circle of length 1. The mean arc is $1/n$. For the largest, there is a beautiful argument. Take $n$ alarm clocks. Each rings after a random waiting time that is exponentially distributed with mean 1. Let the times be $E_1,\dots,E_n$ and their sum $S$. It is a known fact that the $n$ arcs of random points are distributed exactly like $E_1/S,\dots,E_n/S$, and that these fractions are independent of $S$. (The reason: the points of a random process with constant rate, seen between two of its events, are spread evenly.) So we need the largest clock. When will the last clock have rung? As long as $n$ clocks are running, the first ring comes after $1/n$ on average. Then $n-1$ are running, and the next comes after $1/(n-1)$ more, because the exponential distribution has no memory. The last one needs 1 more. In total,

```math
\mathbb E[\max_iE_i]=\frac1n+\frac1{n-1}+\dots+\frac11=H_n .
```

$H_n$ is called the **harmonic number**, and for large $n$ it is close to $\ln n+0.577$. Because the fractions are independent of $S$ and $\mathbb E[S]=n$, the largest arc has the expected length $H_n/n$, which is $H_n$ times the average. For 20 machines, $H_{20}=3.60$. The program measured 3.27 for one arrangement, which fits.

**Why do virtual nodes help?** With $V$ points, the share of a machine is a sum of $V$ arcs. In units of the mean arc, each has mean 1 and variance 1 (the numbers of the exponential distribution), and they are nearly independent. So the sum has the mean $V$ and the standard deviation $\sqrt V$. The relative scatter is $\sqrt V/V=1/\sqrt V$: 10 percent for 100 points, 5 percent for 400 and 4.5 percent for 500. The measured 0.086 and 0.045 agree.

**Rendezvous hashing**, also called highest random weight, needs no circle. For a key $k$, calculate a number $h(k,s)$ for every machine $s$ and give the key to the machine with the largest. This is as if every key let the machines draw lots. Suppose the key “tent” gives A 31, B 77 and C 52. It belongs to B. If B disappears, the lots of A and C have not changed, and the key goes to C, the second. If a new machine D draws 60, nothing changes, and if it draws 90, the key moves to D. So a new machine receives exactly the keys for which it draws the largest lot, on average $1/(n+1)$ of them, and no key moves between old machines. The price is $n$ calculations per question. For some tens of machines this is nothing, and for thousands one first chooses a group and then a machine inside it.

**Jump consistent hashing** (Lamping and Veach, 2014) needs no table and only about $\ln n$ steps. Think of the machines being added one after the other. With one machine, every key lies on machine 0. When the number grows from $n$ to $n+1$, each key throws a loaded coin and *jumps* to the new machine with probability $1/(n+1)$. Then the keys remain evenly divided: an old machine keeps $\frac1n\cdot\frac n{n+1}=\frac1{n+1}$. The coin of a key is a pseudo-random number that depends only on the key, so everybody calculates the same way. How often does a key jump until there are $n$ machines? On average $\frac12+\frac13+\dots+\frac1n$, about $\ln n$ times. The algorithm does not throw every coin. It calculates directly at which number of machines the next jump happens. If the key is now on machine $b$, it has jumped when machine $b$ was added. The probability that it is still there when there are $j$ machines is the product of all the coins that said “stay”:

```math
\frac{b+1}{b+2}\cdot\frac{b+2}{b+3}\cdots\frac{j-1}{j}=\frac{b+1}{j}.
```

So draw one random number $u$ between 0 and 1 and let the key stay as long as $u< (b+1)/j$, which happens with just this probability. Then it jumps as soon as $j$ exceeds $(b+1)/u$, and its new home is machine number $\lfloor(b+1)/u\rfloor$ (the machines are counted from 0). This is the line with `j = ...` in the program below. The authors name the limit themselves: the machines must be numbered one after the other. One can add and remove only at the end. This suits the parts of a database and does not suit a cache whose machine number 7 suddenly dies.

**Many keys or much load?** All these methods divide the *keys* evenly. But one key may be asked for a thousand times more often than another. If a famous influencer shows a tent, the machine that owns this tent gets all the questions about it, whatever hash we use. **Consistent hashing with bounded loads** (Mirrokni, Thorup and Zadimoghaddam, 2016) gives every machine a limit. If $m$ requests are open and there are $n$ machines, none may have more than $\lceil cm/n\rceil$, where $c=1+\epsilon$ is a little more than 1. If the home of a key is full, the request goes to the next machine clockwise that has room. With 100 requests, 20 machines and $c=1.25$, the limit is $\lceil6.25\rceil=7$. No machine can exceed it, and there is always a free place, since the limits together are at least $cm$, more than $m$. The authors prove that adding or removing a machine moves, for $\epsilon\le1$, only a factor of the order $1/\epsilon^2$ more than without the limit. The price is that requests land on machines that do not have the value in their cache.

The next program measures all of this with 30,000 keys and 20 machines. For the last part, the popularity of the keys follows a **Zipf distribution**: the key at place $i$ of the ranking is asked for with a frequency proportional to $1/i^s$, here with the exponent $s=1.3$. The first few keys then make up a large part of everything.

```python
import numpy as np, hashlib
# Placement schemes for keys on servers: ring with virtual nodes, rendezvous hashing and jump hashing,
# then consistent hashing with bounded loads under a skewed (Zipf) key popularity.
ph_rng = np.random.default_rng(7006)
def ph_h(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'big')
ph_keys = [ph_h(f"k{i}") for i in range(30_000)]
def ph_jump(key, n):                                 # Lamping and Veach (2014)
    b, j = -1, 0
    while j < n:
        b = j
        key = (key * 2862933555777941757 + 1) % (1 << 64)
        j = int((b + 1) * ((1 << 31) / ((key >> 33) + 1)))
    return b
def ph_rendezvous(key, n):
    return max(range(n), key=lambda s: ph_h(f"{key}/{s}"))
for name, f in [("jump", ph_jump), ("rendezvous", ph_rendezvous)]:
    a = np.array([f(k, 20) for k in ph_keys]); b = np.array([f(k, 21) for k in ph_keys])
    load = np.bincount(a, minlength=20)
    print(f"{name:10s}: max/mean load {load.max()/load.mean():.3f}, keys moved 20->21 {np.mean(a != b):.4f} "
          f"(minimum 1/21 = {1/21:.4f}), moved keys all go to the new server: {bool(np.all(b[a != b] == 20))}")
print(f"ring with one point per server: expected largest arc / mean arc = H_20 = {sum(1/i for i in range(1, 21)):.2f}")
# Bounded loads (Mirrokni et al.): requests arrive one by one with Zipf-distributed keys; each goes to the
# first server clockwise whose request count is below c times the current average.
pts = sorted((ph_h(f"s{s}#{v}"), s) for s in range(20) for v in range(100))
ring_pts = np.array([p for p, _ in pts], dtype=np.uint64); ring_srv = np.array([s for _, s in pts])
req_keys = (ph_rng.zipf(1.3, 100_000) - 1) % len(ph_keys)
home = np.searchsorted(ring_pts, np.array(ph_keys, dtype=np.uint64)) % len(ring_srv)
for c in [None, 1.25, 1.1]:
    load = np.zeros(20); away = 0
    for placed, kidx in enumerate(req_keys):
        j = home[kidx]
        if c is not None:
            cap = np.ceil(c * (placed + 1) / 20)
            while load[ring_srv[j]] + 1 > cap:
                j = (j + 1) % len(ring_srv)
        load[ring_srv[j]] += 1; away += ring_srv[j] != ring_srv[home[kidx]]
    print(f"ring with 100 vnodes, Zipf(1.3) requests, bound c={c}: max/mean load {load.max()/load.mean():.2f}, "
          f"requests served away from their home server {away / len(req_keys):.3f}")
```

| Method | Largest load / average | Keys moved, 20 to 21 | Requests away from home |
|---|---|---|---|
| Jump hashing, equal keys | 1.061 | 4.65 percent | |
| Rendezvous hashing, equal keys | 1.042 | 4.71 percent | |
| Ring with 100 points, popular keys, no limit | 5.74 | | 0 |
| The same with $c=1.25$ | 1.25 | | 38.7 percent |
| The same with $c=1.1$ | 1.10 | | 44.8 percent |

The smallest possible number of moves is $1/21=4.76$ percent on average, and in both methods every moved key went to the new machine. In the last three rows, one machine has almost six times the average load, although the *keys* are divided well. The limit cures this, and more than a third of the requests lose their home.

### Hot keys

A **hot key** defeats every way of dividing, because one key cannot be cut into two by dividing keys. In shops, feeds and advertising this is the normal case, since popularity is always unequal.

For *reading*, one makes copies. If the tent is read 300,000 times per second and one machine can do 100,000, put it on 4 machines and let every reader choose one at random. Even simpler: each of our 143 ranking replicas keeps the 1,000 most popular products in its own memory for one second. Then each asks for the tent at most once per second, and the store sees 143 questions instead of 300,000. The price is that the value may be one second old.

For *writing*, for example counting the views of the tent, copies make it worse, because each copy would have to be changed. Here one splits the key. The writers choose a random number from 0 to 9 and count under `tent#0` to `tent#9`. Each part gets a tenth of the writes. A reader must fetch ten numbers and add them. This works for sums, and it does not work if the order of the events is important.

How does one know which keys are hot? One counts, with a structure that needs little memory, the Count-Min sketch, which comes later in this chapter.

### Searching by something other than the key

The orders are divided by customer number. Now somebody asks for all orders of the tent. Without help, all machines must search everything. An additional index from product to orders is needed, a **secondary index**, and there are two places for it.

With a **local** index, each machine has an index of its own orders. A new order changes only one machine, which is good for writing. The question “all orders of the tent” must go to all 20 machines, and the answer waits for the slowest. This is called **scatter–gather**.

With a **global** index, the index itself is divided by product. The question then goes to a single machine. But a new order now changes two machines, the one with the order and the one with the index entry. Usually the second change follows a little later, so the index may miss the newest orders. As an example, DynamoDB documents that reads from its global secondary indexes are always eventually consistent, whereas its local indexes can also be read consistently.

### Moving data while the shop is open

At some time, 20 machines are not enough. How does one move a part to a new machine without closing? The order of the steps is always similar. The new machine first gets a copy of a snapshot. Meanwhile, changes go on, and they are written into a log. The new machine then plays the log until it is only a moment behind. Now, for a very short time, writes to this part wait, the last entries are transferred, and the table that says who owns which part is changed, together with a version number. A client with an old table asks the old machine, gets the answer “not mine any more, look at version 8”, and reads the table again.

Two rules help. Create many more parts than machines from the beginning, for example 1,000 parts for 20 machines. Then a move means giving away whole parts, and no part has to be cut. And limit the speed of the copying, because the machines that must give away data are usually the ones that have too much to do already. A part of 100 GB, copied at 200 MB per second, takes 500 seconds.

Who knows the table? Either every client has it (fast, but all clients must learn about changes), or a router in between has it (simple clients, one more step), or any storage machine accepts a question and passes it on.

## Replication

### One leader, several followers

Our 20 machines each hold a twentieth of the customers. If one dies, 2.5 million customers have no features, and if its disk is broken, the data are gone. So every part is kept several times. **Replication** has three aims: nothing is lost, somebody can always answer, and more machines can answer reading questions.

Copies would be trivial if the data never changed. The whole difficulty is in the writes. In which order do they arrive at each copy, and what does a reader see in between?

With **single-leader replication**, one copy is the **leader**. All writes go to it, it brings them into an order, and it sends them in this order to the **followers**, usually as a stream of its log. Every follower applies the same changes in the same order and so goes through the same states, only a little later. One may read from the leader and get the newest, or from a follower and perhaps get something old.

When does the customer hear “saved”? With **synchronous** replication, the leader waits until a follower has confirmed. If the leader's disk burns, nothing is lost. But each write takes longer, and if the follower is silent, writing stops. With **asynchronous** replication, the leader confirms at once. That is fast, and writes of the last moment can be lost with the leader, although the customer was told that they are safe. A common compromise is to have several followers and to wait for one of them, whichever is first. Suppose the confirmations need 1, 3 and 40 milliseconds. Waiting for the first costs 1 ms, for two of them 3 ms, and for all 40 ms. Waiting for “some” instead of “all” protects us from the slow one.

The distance between leader and follower is called **replication lag**. It is usually some milliseconds, and it can become minutes if the follower is overloaded. It leads to three strange experiences. A customer changes her address, the page loads again, and the old address is back, because the reading went to a follower that did not have the change yet. Or she reads twice. The first follower has the change and the second does not, so that time seems to run backwards. Or somebody sees an answer before the question, because the two lie on different parts with different lags.

The first is cured by a promise called **read-your-writes**: after her own write, a customer sees at least this write. The simple way is to send her reading to the leader for one minute after each change. The better way uses a number. Every write has a position in the log, for example 5,812. The answer to the write contains this position, the browser sends it with the next request, and a follower may answer only if it has reached 5,812. The second is cured by **monotonic reads**: always send the same customer to the same follower, or let her carry the position of the newest state that she has seen.

The program compares three ways for a leader with two followers whose lag is 80 ms on average. The customer reads 50 ms after her write, and again 50 ms later.

```python
import numpy as np
# One leader and two followers. The followers receive every write after a random delay
# (mean 80 ms). A customer writes to the leader and reads 50 ms later, and once more
# another 50 ms later. How often does she miss her own write?
rl_g = np.random.default_rng(7010)
trials = 200_000
lag = rl_g.exponential(80, (trials, 2))
def misses(policy):
    first = rl_g.integers(0, 2, trials)
    second = rl_g.integers(0, 2, trials)
    if policy == 'same follower':
        second = first
    row = np.arange(trials)
    saw1 = lag[row, first] <= 50
    saw2 = lag[row, second] <= 100
    if policy == 'version token':
        # ask the first follower, then the other one, then the leader
        to_leader = lag.min(axis=1) > 50
        return 0.0, 0.0, to_leader.mean()
    return np.mean(~saw1), np.mean(saw1 & ~saw2), 0.0
for policy in ['any follower', 'same follower', 'version token']:
    own, back, leader = misses(policy)
    print(f"{policy:14s}: own write missing {own:.3f}, seen and gone again {back:.3f}, "
          f"first read by the leader {leader:.3f}")
```

| Rule for reading | Own write missing | Seen, then gone | First read by the leader |
|---|---|---|---|
| Any follower | 0.533 | 0.067 | 0 |
| Always the same follower | 0.534 | 0 | 0 |
| Position in the log is sent along | 0 | 0 | 0.286 |

We can check the numbers by hand. With an exponential lag of mean 80 ms, a follower does not have the write after 50 ms with the probability $e^{-50/80}=0.535$. Both followers lack it with the probability $0.535^2=0.286$, and only then must the leader answer. For “seen, then gone”, the first follower must have it ($0.465$), the second read must go to the other one ($0.5$), and that one must still lack it after 100 ms ($e^{-100/80}=0.287$): together 0.067. Note that “always the same follower” cures the running backwards and does nothing for one's own write.

### When the leader dies

If the leader is silent, one of the followers must take over. This is called **failover**. It sounds simple, and it is the most dangerous moment of the whole system. Silence may mean that the leader is dead, or that only the connection is broken. If we wait long, nobody can write during this time. If we act quickly, the old leader may still be alive and continue to accept writes. Then there are two leaders, which is called **split brain**, and their data drift apart.

Three things must be right. The new leader should be a follower that has all confirmed writes. With asynchronous replication there may be none, and then writes are lost. All must agree who the new leader is, and that needs a majority, as we will see in the section on consensus. And the old leader must be *prevented* from writing when it comes back, and not only be asked to stop. The tool for this is a number that grows with each leader, the fencing token, also explained there.

How long is the interruption? If a heartbeat, a small sign of life, is sent every second and three missing ones count as dead, it takes about 3 seconds to notice. Add the election and the time until the clients know the new address, for example 2 seconds and 5 seconds. That makes 10 seconds without writes. With one failover per month this is $10/2{,}592{,}000=0.0004$ percent of the time, which is harmless. False alarms are worse, because an overloaded leader that is declared dead hands its load to a new leader that is also overloaded.

### Who is alive?

With 20 machines, one supervisor can ask everyone. With 10,000 machines and one question per second it would get 10,000 answers per second, and if the supervisor is dead, nobody knows anything. **Gossip** is a way without a supervisor. Every second, each machine tells one other machine, chosen at random, what it knows: “I heard from machine 17 two seconds ago”. The news spreads like a rumour. As long as few know it, the number of those who know it doubles in every round. After $\log_2n$ rounds about half know it, and some further rounds are needed for the last ones who were never chosen by chance.

Gossip has a companion for finding differences between two copies. Two replicas hold 65,536 keys, and perhaps two of them differ. Must they send each other everything? No. A **Merkle tree** calculates a fingerprint (a hash) of each value, then a fingerprint of each pair of fingerprints, and so on until a single one at the top. If the top is equal, everything is equal. If it differs, compare the two below, and go down only where there is a difference.

```python
import hashlib, random
# (1) Gossip: in every round, each machine that knows the news tells one random machine.
gossip_g = random.Random(71)
def gossip_rounds(n):
    knows = {0}
    rounds = 0
    while len(knows) < n:
        knows |= {gossip_g.randrange(n) for _ in knows}
        rounds += 1
    return rounds
for n in [10, 100, 1_000, 10_000]:
    mean = sum(gossip_rounds(n) for _ in range(20)) / 20
    print(f"gossip among {n:6d} machines: {mean:4.1f} rounds until all know")
# (2) A Merkle tree finds the differing keys of two replicas with few comparisons.
def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()
def merkle(values):
    # levels[0] holds the leaves, the last level the root
    levels = [[digest(v) for v in values]]
    while len(levels[-1]) > 1:
        low = levels[-1]
        pairs = range(0, len(low), 2)
        levels.append([digest(low[i] + low[i + 1]) for i in pairs])
    return levels
def differing(a, b):
    compared = 0
    suspects = [0]
    for level in range(len(a) - 1, -1, -1):
        compared += len(suspects)
        bad = [i for i in suspects if a[level][i] != b[level][i]]
        suspects = [c for i in bad for c in (2 * i, 2 * i + 1)] if level else bad
    return suspects, compared
left = [f"key{i}=1" for i in range(65_536)]
right = list(left)
right[5], right[40_000] = "key5=0", "key40000=0"
found, compared = differing(merkle(left), merkle(right))
print(f"differing keys {found} found with {compared} comparisons, "
      f"not {len(left)}")
```

| Machines | 10 | 100 | 1,000 | 10,000 |
|---|---|---|---|---|
| Rounds until all know | 6.3 | 12.5 | 18.4 | 23.8 |

Ten times more machines cost about six more rounds. And two replicas with 65,536 keys have found their two differing keys with 63 comparisons. By hand: one comparison at the top, two on the level below, and then at most four on each of the remaining 15 levels, which gives at most $1+2+4\cdot15=63$.

### Several leaders

If the shop has data centers in Europe and in America, a write from Tokyo or Paris to a single leader in America takes a long way. With **multi-leader replication**, each region has a leader that accepts writes at once, and the leaders exchange them afterwards. Writing is fast everywhere, and a region can go on working when the others are cut off.

The price is **conflicts**. Two employees change the description of the tent at the same moment, one in Paris and one in New York. Both changes were confirmed. What now? The simplest rule is **last writer wins**: keep the one with the larger time. It is simple, and it throws away a confirmed write without telling anybody. We will calculate how often. The second way is to keep both and let the application decide. A shopping basket, for example, can be united: whatever is in one of the two is in the result. The disadvantage is that an article that was removed in one region returns. The third way is to use data types that can be merged by their construction.

### Why conflict-free replicated data types converge

Let us count the “likes” of a product. Three replicas accept likes, and they send each other their state from time to time. Messages can be late, come in another order, or arrive twice. The naive way fails at once. If replica 1 says “I have 5” and replica 2 has 3, is the truth 5, 8, or something between? It depends on which likes each has already heard of.

The solution is to keep *three* numbers at each replica, one for each place where likes can arrive. Replica 1 increases only the first number. A state is then a vector such as $(4,2,1)$: “I know of 4 likes from replica 1, 2 from replica 2 and 1 from replica 3”. When a message with $(3,5,1)$ arrives, take the larger number in every place, $(4,5,1)$. The total is the sum, 10. This is a **grow-only counter**.

Why does it work in spite of all accidents? Because the maximum has three properties. The order does not matter: $\max(x,y)=\max(y,x)$. The grouping does not matter: $\max(\max(x,y),z)=\max(x,\max(y,z))$. And repetition does not matter: $\max(x,x)=x$. Now let a replica receive any messages in any order, some of them several times. Its state is the maximum over everything that it has received. Rearranging and leaving out repetitions does not change a maximum. So two replicas that have received the same set of updates have the same state. That is the whole proof.

The general form is as follows. The possible states are ordered, and any two states $x$ and $y$ have a smallest state that is above both, written $x\sqcup y$. Such a structure is called a **join-semilattice**. Every change moves the state upward, and replicas merge with $\sqcup$, which is commutative, associative and idempotent. A type with this construction is a **conflict-free replicated data type (CRDT)**, and the property that replicas with the same updates are in the same state is **strong eventual consistency** (Shapiro and others, 2011). A set to which one can only add, with the union as merge, is another example. For a counter that can also go down, take two grow-only counters, one for plus and one for minus. For a set with removals, one gives each adding its own number, and a removal removes only the numbers that it has seen (**observed-remove set**).

```python
import random
# Likes for one product, counted at three replicas. Now and then, a replica sends its
# state to another one. Some of these messages arrive twice.
crdt_g = random.Random(70)
def join(a, b):
    return tuple(max(x, y) for x, y in zip(a, b))
vectors = [(0, 0, 0)] * 3
plain = [0, 0, 0]
likes = [0, 0, 0]
for step in range(600):
    r = crdt_g.randrange(3)
    # a like arrives at replica r, which increases only its own entry
    likes[r] += 1
    plain[r] += 1
    vectors[r] = tuple(v + (i == r) for i, v in enumerate(vectors[r]))
    if crdt_g.random() < 0.1:
        to = crdt_g.randrange(3)
        for _ in range(crdt_g.choice([1, 2])):
            vectors[to] = join(vectors[to], vectors[r])
            # the naive rule for one plain number: last message wins
            plain[to] = plain[r]
for to in range(3):
    for r in range(3):
        vectors[to] = join(vectors[to], vectors[r])
        plain[to] = max(plain[to], plain[r])
print("likes at the replicas", likes, "sum", sum(likes))
print("vectors at the end   ", vectors, "sum", sum(vectors[0]))
print("plain numbers        ", plain)
```

The three vectors are equal at the end and contain all 600 likes, although the replicas talked to each other rarely and many messages came twice. The naive number says 229.

CRDTs have a clear limit. Suppose one tent is left. The replica in Paris sells it and the one in New York too. Each did something allowed, and each state is allowed. But the merged state has sold two. The rule “never less than zero” holds in each part and not after the merging. Bailis and others (2014) have made this into an exact criterion, **invariant confluence**: a rule can be kept without talking to each other if and only if merging two allowed states always gives an allowed state again. (They define precisely which states and operations are meant.) So this is the test for the interview question “which data can live in an eventually consistent store?”. Counters, sets of products already seen, and sums for features pass it. Budgets, stocks and unique numbers do not.

There is a middle way for stocks. Give each region a part of the stock in advance, 60 tents for Paris and 40 for New York. Each region can now sell its part without asking, and it must talk only when its part is nearly empty.

### No leader at all: quorums

In **leaderless replication**, made known by Amazon's Dynamo, the client (or a helper) sends a write to all $n$ replicas and is satisfied when $w$ of them have confirmed. To read, it asks and waits for $r$ answers and takes the one with the highest version. If a replica is dead or slow, nobody waits for it, and no failover is needed.

How large must $r$ and $w$ be so that a reader surely meets the last write? Think of three boxes. If I put a ball into two of them and you open two, then you find a ball, because with only three boxes our choices must overlap. In general, if the two groups had nothing in common, there would be at least $r+w$ different replicas. So if

```math
r+w>n,
```

the groups share at least one replica, more exactly at least $r+w-n$. This group is called a **quorum**. The usual choice is $n=3$ and $w=r=2$. One replica may then fail, and both reading and writing continue.

| $n=3$ | Overlap guaranteed? | Writing survives | Reading survives |
|---|---|---|---|
| $w=3$, $r=1$ | Yes | no failure | 2 failures |
| $w=2$, $r=2$ | Yes | 1 failure | 1 failure |
| $w=1$, $r=1$ | No | 2 failures | 2 failures |

A replica that was away has old values. They are repaired in three ways. In a **read repair**, the reader notices that one of the answers was old and writes the new value back to that replica. With **hinted handoff**, another machine keeps the writes for the absent one and delivers them when it returns. And **anti-entropy** compares the copies in the background with Merkle trees and also finds keys that nobody reads.

There is a variant in which the promise is given up silently. With a **sloppy quorum**, a write is accepted when *any* $w$ healthy machines have it, even if they are not among the $n$ homes of the key. This keeps the shop open when many homes are cut off. But a reader who asks the homes may find nothing new. The overlap argument needs *the same* $n$ machines for both.

Does $r+w>n$ mean that the store behaves like a single machine? No, and this is one of the most popular questions of all. For the answer, we need exact words for what a reader may see.

## Consistency models, CAP, and PACELC

### What may a reader see?

A **consistency model** is a contract: it says which answers are allowed when several people read and write at the same time and there are copies. Take an example. The stock of a tent is 1. At 10:00:00, Anna's purchase sets it to 0, and at 10:00:01 her write is confirmed. What may others read afterwards?

The strongest contract is **linearizability**, often simply called strong consistency. The system behaves as if there were a single copy, and as if every operation happened at one instant between its beginning and its end. After 10:00:01, everybody reads 0. During the write, between 10:00:00 and 10:00:01, both 1 and 0 are allowed. But as soon as somebody has read 0, nobody who begins later may read 1.

**Sequential consistency** drops the clock. There must be one order of all operations that everybody agrees on, and the order of each single person must be kept. But this common order may lag behind the real time. Bob may read 1 at 10:00:05, as if his reading had happened before Anna's purchase. What he may not do is read first 0 and then 1.

**Causal consistency** orders only what depends on each other. If Bob reads Anna's question and writes an answer, then everybody who sees the answer must also be able to see the question. Two messages that know nothing of each other may appear in different orders to different people.

**Eventual consistency** says only: if nobody writes any more, all copies become equal at some time. It says nothing about when, and nothing about what is seen in between.

Between the last two lie the **session guarantees** from the section about lag: read-your-writes, monotonic reads, and *writes follow reads* (my answer is placed after the message that I have read). They promise nothing about other people, but each single person gets a sensible picture, and they are cheap.

| Model | Anna's write is confirmed. Bob reads 1 second later. | Typical use |
|---|---|---|
| Linearizable | Must be new | Locks, stock, live-model pointer |
| Sequential | May be old, but the order is the same for all | Replicated logs read from a follower |
| Causal | May be old, but never an effect without its cause | Comments, chats |
| Session guarantees | Anna sees it, Bob perhaps not | Profile pages, settings |
| Eventual | May be old | Counters, features, popularity |

### The CAP theorem

Now cut the cable between two data centers. This is a **network partition**: both sides live, and they cannot talk to each other. (It has nothing to do with the partitioning of data.) Anna writes 0 on the left side. Then Bob asks the right side.

The right side has two possibilities. It can answer. All it knows is the old value 1, so the answer is wrong in the sense of linearizability. Or it can refuse, “I cannot answer now”. Then it is not available. A third possibility does not exist, because the right side has no way to know what happened on the left. This small story is the whole proof of the **CAP theorem**: if the network is partitioned (P), a system cannot be both linearizable (C) and available (A), where available means that every machine that is alive answers every request.

The theorem is often quoted as “choose two of three”. This is misleading. Nobody can choose that cables do not break. It says: *when* a partition happens, you must give up one of the two for the time being. A system with a majority rule lets the larger side continue and closes the smaller one. And one can choose differently for different data. During the partition, the shop continues to show recommendations and does not sell the last tent.

A partition is rare. What happens in the other 99.9 percent of the time is described by the addition **PACELC**: if there is a Partition, choose between Availability and Consistency; Else, choose between Latency and Consistency. Even with a healthy network, linearizability needs a conversation between the copies before the answer. Within a building this costs less than a millisecond. Between Paris and New York, one trip there and back takes about 80 milliseconds in our example, and no money can buy a faster speed of light.

### Which data need which promise?

For machine learning, this is the practical question. For each piece of data, ask: what happens if somebody acts on a value that is ten seconds old?

If the counter of views says 1,204 instead of 1,206, the prediction does not change noticeably. The same holds for vectors of products, popularity and stored predictions. Eventual consistency is right for them, and it is fast and cheap.

It is different for a second group. A document was withdrawn from a user, and the assistant still shows it to him. The budget of an advertiser is used up, and ads are still sold. A customer has demanded that her data be deleted, and tonight's training reads them again. Two trainings of the same job run. The pointer says version 8 in Paris and the withdrawn version 7 in New York. Here acting on an old value does harm that cannot be taken back, so permissions, budgets, stock, idempotency keys, deletion requests, pointers to the live model and assignments to an experiment belong in a store with strong promises, or need a careful check at the moment of the action. The second group is small. That is lucky, because strong consistency is expensive only when one demands it for everything.

### Linearizability, precisely, and why a quorum needs a write-back

Back to the open question. We need an exact definition. Write down for every operation when it began, when it ended, and what it returned. This list is called a **history**. A history of reads and writes of one value is **linearizable** (Herlihy and Wing, 1990) if all operations can be put into one order such that two conditions hold. First, the order respects real time: if operation $a$ ended before operation $b$ began, then $a$ comes before $b$. Second, every read returns the value of the last write before it.

Operations that overlap in time may be ordered freely, and this freedom is the reason why checking is not trivial. An example with one write of 1 (the value was 0 before) that lasts from time 0 to 10. A read from 1 to 2 returns 1, and a read from 3 to 4 returns 0. Can we order them? The first read returned 1, so the write must stand before it. The second read began after the first had ended, so it stands behind it. The order is write, first read, second read, and then the second read had to return 1. It returned 0. So this history is not linearizable.

And this is just what a quorum store can produce. Take three replicas and $w=r=2$. Anna's write has reached replica 0 and is still on the way to the others. Bob asks replicas 0 and 1, gets the new value and the old one, and takes the new one. He is done. Now Carla begins, asks replicas 1 and 2, and gets the old value twice. Both read a proper quorum. Anna's write was not finished, so the overlap argument promises nothing. And yet the new value was seen and then disappeared. If the value is the live-model pointer and Bob has already told Carla “version 8 is live”, she will be confused.

The repair was found by Attiya, Bar-Noy and Dolev (1995) and is called **ABD**. The reader must not keep his knowledge for himself. Before he returns the new value, he writes it to a majority. Then Bob's value lies on at least two of three replicas before he finishes, and Carla, who asks two, must meet it.

Let us make sure that this always works when there is a single writer, who numbers his writes 1, 2, 3 and so on. A replica never replaces a number by a smaller one. If a read or a write with the number $t$ has ended, then a majority holds numbers of at least $t$. An operation that begins later asks a majority, meets at least one of these replicas, and so it finds at least $t$. Therefore numbers never go backwards in real time. Now order all operations by their number, and with equal numbers put the write first and then the reads in the order of their beginnings. Both conditions of the definition hold. With several writers, each writer first asks a majority for the largest number and takes a larger one, with his name to decide ties. The price of ABD is a second trip through the network for reading.

Two further facts are useful. Linearizability is **local**: if each single object behaves in this way, then all together do, so one can check object by object. And it can be checked by a program. The method of Wing and Gong (1993) tries to build the order step by step. As the next operation it may take any one that began before the first of the remaining ones ended. If a read does not fit, it goes back and tries another. Tools such as Jepsen and Porcupine use this idea on histories that were recorded from real databases while cables were being cut.

The program simulates three replicas with random delays, one writer and two readers, and checks 2,000 random histories, each with twelve operations.

```python
import numpy as np, heapq
from functools import lru_cache
# A three-replica register. One writer and two readers issue operations back to back; every message has
# an exponential delay. A read queries all replicas and returns the newest of the first two replies.
# With write_back=True (the ABD algorithm), the reader first writes that value back to two replicas.
lz_rng = np.random.default_rng(7001)
def lz_history(write_back, n_writes=4, reads_each=4):
    reps = [(0, 0)] * 3                                  # (timestamp, value) per replica
    ev = []; seq = [0]; hist = []; ops = {}
    def push(t, *a):
        seq[0] += 1; heapq.heappush(ev, (t, seq[0]) + a)
    def start(client, t):
        k = ops_left[client]
        if k == 0: return
        ops_left[client] -= 1
        oid = len(ops); kind = 'w' if client == 'W' else 'r'
        ops[oid] = dict(client=client, kind=kind, inv=t, phase=1, replies=[], val=None)
        if kind == 'w':
            ops[oid]['val'] = ops[oid]['ts'] = n_writes - k + 1
            for r in range(3): push(t + lz_rng.exponential(1), 'store', r, oid)
        else:
            for r in range(3): push(t + lz_rng.exponential(1), 'query', r, oid)
    ops_left = {'W': n_writes, 'R1': reads_each, 'R2': reads_each}
    for c in ops_left: start(c, lz_rng.exponential(1))
    while ev:
        t, _, kind, r, oid = heapq.heappop(ev); op = ops[oid]
        if kind == 'store':                               # replica applies a newer timestamp
            if op['ts'] > reps[r][0]: reps[r] = (op['ts'], op['val'])
            push(t + lz_rng.exponential(1), 'ack', r, oid)
        elif kind == 'query':
            push(t + lz_rng.exponential(1), 'reply', r, oid, ) ; op.setdefault('seen', {})[r] = reps[r]
        elif kind in ('ack', 'reply'):
            op['replies'].append(r)
            if len(op['replies']) != 2: continue          # act on the second reply only
            if op['kind'] == 'r' and op['phase'] == 1:
                ts, val = max(op['seen'][x] for x in op['replies'])
                op['val'] = val
                if write_back:
                    op.update(phase=2, replies=[], ts=ts)
                    for x in range(3): push(t + lz_rng.exponential(1), 'store', x, oid)
                    continue
            hist.append((op['inv'], t, op['kind'], op['val']))
            start(op['client'], t + lz_rng.exponential(0.5))
    return hist
def lz_linearizable(hist):
    """Wing-Gong search: some total order consistent with real time in which each read sees the last write."""
    hist = tuple(sorted(hist))
    @lru_cache(maxsize=None)
    def ok(remaining, value):
        if not remaining: return True
        first_resp = min(hist[i][1] for i in remaining)
        for i in remaining:
            inv, resp, kind, val = hist[i]
            if inv > first_resp: continue                 # some other op finished before this one began
            if kind == 'r' and val != value: continue
            if ok(remaining - {i}, val if kind == 'w' else value): return True
        return False
    return ok(frozenset(range(len(hist))), 0)
for wb in [False, True]:
    bad = sum(not lz_linearizable(lz_history(wb)) for _ in range(2000))
    print(f"quorum reads {'with' if wb else 'without'} write-back: {bad} of 2000 random histories not linearizable")
# The classic violation, built by hand: write(1) has reached replica 0 only; R1 reads {0,1} -> 1,
# then R2 starts after R1 returned and reads {1,2} -> 0.
print("hand-built new-then-old history linearizable?",
      lz_linearizable([(0.0, 10.0, 'w', 1), (1.0, 2.0, 'r', 1), (3.0, 4.0, 'r', 0)]))
```

Without the write-back, 26 of 2,000 histories are not linearizable. With it, none is. (That proves nothing for all possible histories. For this, we have the argument above.) The last line shows that the checker rejects our example with Bob and Carla. The number 26 is small, and it teaches something, too: tests with few operations would easily have missed this error.

### How stale is a partial quorum?

Many stores allow the setting $n=3$ and $w=r=1$. It is popular because the fastest replica decides about the waiting time. This is a **partial quorum**, $r+w\le n$, and a reader may miss the last write. How often?

Take the worst moment, directly after the confirmation. Exactly $w$ replicas have the new value, chosen at random, and $n-w$ do not. The reader asks $r$ replicas at random. There are $\binom nr$ possible choices, and $\binom{n-w}r$ of them consist only of replicas without the new value. So

```math
P(\text{miss})=\binom{n-w}{r}\Big/\binom{n}{r}.
```

For $n=3$ and $w=r=1$ this is $2/3$. For $n=5$ and $w=r=2$, there are 10 pairs, 3 of them bad, so 0.3. If the last $k$ writes went to independently chosen replicas, the reader misses all of them with the probability $P^k$. This is called **k-staleness**. For $k=3$ in the first case it is $(2/3)^3=0.296$. The idea comes from Bailis and others (2012), who call it **probabilistically bounded staleness**.

```python
from math import comb
# PBS k-staleness: each of the last k writes was acknowledged by exactly w random replicas and has not
# propagated further; a read of r random replicas misses all of them with probability (C(n-w,r)/C(n,r))^k.
pb_rng = np.random.default_rng(7002)
for n, w, r in [(3, 1, 1), (3, 1, 2), (5, 2, 2), (5, 1, 3)]:
    p1 = comb(n - w, r) / comb(n, r)
    for k in [1, 3]:
        trials = 100_000
        miss = np.ones(trials, bool)
        reads = np.argsort(pb_rng.random((trials, n)), axis=1)[:, :r]
        for _ in range(k):
            writes = np.argsort(pb_rng.random((trials, n)), axis=1)[:, :w]
            hit = (reads[:, :, None] == writes[:, None, :]).any(axis=(1, 2))
            miss &= ~hit
        print(f"n={n} w={w} r={r} k={k}: P(read older than all last {k} writes) = {p1 ** k:.4f}, simulated {miss.mean():.4f}")
```

| $n,w,r$ | Misses the last write: formula, simulated | Older than the last three: formula, simulated |
|---|---|---|
| 3, 1, 1 | 0.6667, 0.6627 | 0.2963, 0.2968 |
| 3, 1, 2 | 0.3333, 0.3323 | 0.0370, 0.0375 |
| 5, 2, 2 | 0.3000, 0.2999 | 0.0270, 0.0270 |
| 5, 1, 3 | 0.4000, 0.4029 | 0.0640, 0.0657 |

Two thirds sounds terrible. But the write is on its way to the other replicas, and after a few milliseconds most have it. The next program lets the write reach each replica after a random time with mean 1 and lets the reading begin at a random moment up to one such unit after the confirmation.

```python
# 4. Quorum reads: probability that a read misses the latest write when replicas apply
# writes with random delays, for different (n, w, r).
def stale_read_probability(n, w, r, trials=50_000, read_delay=1.0):
    # each replica receives the write after an exponential delay (mean 1); the write is
    # acknowledged when w replicas have it; a read starts read_delay after the acknowledgement
    # and queries r random replicas.
    delays = rng.exponential(1.0, (trials, n))
    ack = np.sort(delays, axis=1)[:, w - 1]
    read_time = ack + read_delay * rng.random(trials)
    chosen = np.argsort(rng.random((trials, n)), axis=1)[:, :r]
    has = np.take_along_axis(delays, chosen, axis=1) <= read_time[:, None]
    return 1 - has.any(axis=1).mean()

for n, w, r in [(3, 1, 1), (3, 2, 1), (3, 2, 2), (3, 3, 1), (5, 3, 3)]:
    print(f"n={n} w={w} r={r} (r+w>n: {r + w > n}): stale-read probability {stale_read_probability(n, w, r):.4f}")
    if r + w > n:
        assert stale_read_probability(n, w, r) == 0.0
```

| $n,w,r$ | $r+w>n$? | Old value read |
|---|---|---|
| 3, 1, 1 | no | 0.4246 |
| 3, 2, 1 | no | 0.2102 |
| 3, 2, 2 | yes | 0 |
| 3, 3, 1 | yes | 0 |
| 5, 3, 3 | yes | 0 |

If the unit is 5 milliseconds, then a reader who comes a tenth of a second later practically always sees the new value. The abstract of the paper says the same about real systems: they often return consistent data within tens of milliseconds and answer clearly faster. So for features, $w=r=1$ can be a reasonable choice. Know the number, and do not use it for the stock of the last tent.

## Consensus and coordination

### Several machines, one decision

Which copy is the leader? Which version of the model is live? Who owns training job 1? For such questions, “most replicas think so” is not good enough. All must come to the same answer, and the answer must survive the failure of some machines. The task of agreeing on one value is called **consensus**.

One machine alone could decide, but it can die. Two machines are worse than one might think. If they cannot hear each other, each must assume that the other is dead, and both would decide. The way out is the **majority**. With five machines, any three form a majority. Two majorities always share at least one machine, since $3+3>5$. So there cannot be two different decisions at the same moment, and the shared machine carries the memory of the old decision into the new one. A cluster of $2f+1$ machines survives the loss of $f$. With five, two may fail. With four it is still only one, because three of four are needed. This is why one takes odd numbers.

A single decision is rarely enough. Usually a group of machines agrees on a *list* of commands: first “version 7 is live”, then “job 1 belongs to worker B”, then “version 8 is live”. If every machine starts from the same state and executes the same list in the same order, all have the same state. This idea is called the **replicated log**, or state machine replication. Coordination services such as etcd and ZooKeeper are such logs with a small key–value store on top. They are made for little but important data: who is the leader, which machines are alive, which configuration is valid. They are not made for the 200,000 events per second of our shop.

### Why consensus is hard, and why Raft is safe

**The impossibility result.** Fischer, Lynch and Paterson proved in 1985 that a perfect protocol cannot exist. Assume that messages can take arbitrarily long, that no machine can measure whether another is dead or slow, and that one machine may crash. Then every protocol that never decides wrongly has at least one course of events in which it never decides.

The idea of the proof can be told in a few sentences. Call a situation *open* if both decisions, 0 and 1, are still possible. First, there is an open beginning. If all machines propose 0, the result is 0, and if all propose 1, it is 1. Change the proposals one machine at a time from the first case to the second. Somewhere two neighbouring beginnings differ in a single machine $p$ and lead to different results, unless one of them is open. But if $p$ crashes before its first message, nobody can tell the two beginnings apart, so the result must be the same. Hence one of them is open. The second part shows that from an open situation, one can always deliver the oldest waiting message at a well-chosen moment and be in an open situation again. If this were impossible, there would be a single message to a single machine that makes the decision, and if this machine crashed just then, nobody could find out what it had decided. So the system can stay open for ever.

The theorem does not say that it happens often. It says what one must give up. Every practical protocol therefore separates two promises. **Safety**: no two machines ever decide differently, and nothing that was confirmed gets lost, whatever the network does. **Liveness**: a decision is reached at some time. Safety is kept always. Liveness is promised only if the network behaves well for long enough, that is, if messages arrive within some bound (the model of partial synchrony of Dwork, Lynch and Stockmeyer, 1988). So a consensus cluster may stand still during a network storm, but it must not become wrong.

**Paxos, step by step.** The oldest famous protocol is Paxos by Lamport. Let us watch it decide one value with three machines A, B and C, which are called acceptors. Anybody who wants to propose something works in two phases, and with a number, the **ballot**, that nobody has used before.

In phase 1, the proposer asks a majority: “My ballot is 1. Will you promise to ignore smaller ballots? And have you already accepted something?” In phase 2, he asks a majority to accept his value. The important rule is this: if some acceptor reported in phase 1 that it has accepted something, the proposer must *not* propose his own value. He must take the reported value with the highest ballot. A value is **chosen** when a majority has accepted it.

| Step | A | B | C |
|---|---|---|---|
| Anna, ballot 1, phase 1 at A and B | promises 1 | promises 1 | |
| Anna asks to accept “version 7”. Only A hears it | accepted (1, version 7) | | |
| Bob, ballot 2, phase 1 at B and C. Both report nothing | | promises 2 | promises 2 |
| Bob asks B and C to accept “version 8” | | accepted (2, version 8) | accepted (2, version 8) |
| Now “version 8” is chosen. Anna's request reaches B at last | | refuses, 1 is less than 2 | |
| Anna, ballot 3, phase 1 at A and B | reports (1, version 7) | reports (2, version 8) | |
| Anna must propose “version 8” | accepts (3, version 8) | accepts (3, version 8) | |

In the last step, the rule prevents the disaster. Anna still wants version 7, but she learns that something else may already be chosen, and she helps to finish it.

Why does this always work? Let the value $v$ be chosen with ballot $b$, so a majority $M$ has accepted it. Look at the *next* higher ballot for which somebody sends a value. Its proposer has asked a majority, and this shares an acceptor with $M$. That acceptor reported $(b,v)$. (It had accepted it before it made the new promise. After the promise it would have refused.) No reported ballot can be larger, because we look at the first ballot after $b$. So the proposer takes $v$. Now continue. For each later ballot, some acceptor of $M$ reports ballot $b$ or a later one, and all of these carry $v$ by the previous steps. So every later proposal is $v$. This is an induction over the ballots.

For a list of commands, one would need two phases for each entry. **Multi-Paxos** saves the first one: a proposer that has won phase 1 remains in office and needs only phase 2 for each further entry. Such a lasting proposer is simply a leader.

**Raft** (Ongaro and Ousterhout, 2014) begins with the leader and is easier to follow. Time is divided into **terms**, numbered 1, 2, 3 and so on, and each term has at most one leader. The leader sends signs of life all the time. If a follower hears nothing for a while, it increases the term, votes for itself and asks the others for their votes. Each machine gives one vote per term, and whoever has a majority is the leader. If two begin at the same moment, the votes may be split, so each waits a random time before it begins. The paper gives 150 to 300 milliseconds as an example.

The leader writes each command into its log, together with its term, and sends it to the followers. When a majority has stored it, it is **committed** (with one restriction that follows below): it will not disappear any more, and all execute it in order. How long does a write take? If the four followers answer after 1, 2, 30 and 40 milliseconds, the leader needs two of them besides itself and is done after 2 ms. The slow ones do not matter. With each message, the leader also sends the number and the term of the entry before the new one. A follower that has something else at this place refuses. Then the leader goes back until both agree and overwrites the rest. From this follows the **log matching** rule: if two logs have an entry with the same number and the same term, they are equal up to this point.

**What Raft counts as committed.** One detail is a classic of interviews. A new leader finds an old entry from an earlier term in its log and copies it to a majority. Is it now safe? No! The reason lies in the election. A machine gives its vote only to a candidate whose log is at least as up to date as its own. To compare two logs, first look at the *term* of the last entry, where the later one wins, and only if they are equal at the length.

In the program, S1 wrote an entry in term 2 and reached only S2. S5 wrote another in term 3 and reached nobody. Then S1 becomes the leader of term 4 and copies its old entry to S3. The program asks after each step who could still win an election.

```python
# When is a Raft entry safe? A log is a list of the terms of its entries.
def grants(voter, candidate):
    # the election rule: later last term wins, equal terms are decided by the length
    v_last = voter[-1] if voter else 0
    c_last = candidate[-1] if candidate else 0
    return (c_last, len(candidate)) >= (v_last, len(voter))
def can_win(s, logs):
    votes = sum(grants(logs[v], logs[s]) for v in logs)
    return votes > len(logs) / 2
# Every log begins with one old entry of term 1. S1 wrote the entry of term 2 and
# reached only S2. S5 wrote an entry of term 3 and reached nobody. Now S1 leads term 4.
logs = {"S1": [1, 2], "S2": [1, 2], "S3": [1], "S4": [1], "S5": [1, 3]}
def report(text):
    copies = sum(log[1:2] == [2] for log in logs.values())
    winners = [s for s in logs if can_win(s, logs)]
    print(f"{text}: entry of term 2 on {copies} of 5, possible leaders {winners}")
report("start of term 4               ")
logs["S3"] = [1, 2]
report("old entry copied to S3        ")
for s in ["S1", "S2", "S3"]:
    logs[s] = [1, 2, 4]
report("entry of term 4 on a majority ")
```

After the copying, the entry of term 2 lies on three of five machines. Still, S5 can win. Its last entry has term 3, which beats term 2, so S2, S3 and S4 would vote for it. As the leader, it would then overwrite the entry everywhere. So “on a majority” was not enough. Once S1 has also placed an entry of its *own* term 4 on a majority, S5 cannot win any more, and the old entry below the new one is safe as well. Raft's rule is therefore: a leader counts copies only for entries of its own term. The earlier ones are then committed with them. This is the story of Figure 8 in the Raft paper.

Why is an entry of the current term really safe? Suppose the leader of term $t$ has placed entry $e$ of term $t$ on a majority. Assume that some later leader does not have it, and take the *first* such leader, called $U$. $U$ was elected by a majority, and it shares a machine $V$ with the majority that stored $e$. $V$ stored $e$ before it voted. (Otherwise it would have known the higher term of $U$ and refused the old leader.) $V$ still had $e$ when it voted, since all leaders in between had $e$ and do not delete it. And $V$ found the log of $U$ at least as up to date as its own. There are two cases. If the last terms are equal, the log of $U$ is at least as long, and by log matching it contains everything that $V$ has, also $e$. If the last term of $U$ is larger, this last entry was made by a leader between $t$ and $U$. That leader had $e$ in its log, so by log matching everything before the last entry is equal in $U$'s log, and $U$ has $e$. Both cases contradict the assumption. (The proof follows Section 5.4 of the [Raft paper](https://raft.github.io/raft.pdf).)

**Reads.** May the leader answer a question from its memory? It looks safe, but the leader may have been removed without noticing, for example because it was cut off. The others have a new leader that has already written new values. So before a linearizable read, the leader does three things. It commits an (empty) entry of its own term, once at the beginning, so that it knows which entries are committed. It sends a sign of life to all and waits until a majority has answered, so that it knows that it is still the leader. And it executes all entries up to the position that was committed when the question came. The second step costs a trip through the network. One can save it with a **lease**: the followers promise not to elect anybody else for, say, 200 ms. This works only if the clocks of the machines run at about the same speed. How to do this correctly is still a topic of research. LeaseGuard (2025), for example, describes such leases for Raft precisely, because, according to its authors, most systems implement them wrongly or not at all.

**Paxos or Raft?** Howard and Mortier (2020) describe both with the same words and find that they differ only in the election of the leader. In Raft, only a machine with an up-to-date log can win. In Paxos anyone can, and it then has to fetch the missing entries. For an interview, the practical difference is that Raft is described completely enough to be implemented, and good implementations exist. Nobody should write his own for a product.

### A worker wakes up after losing its lease

**Interview prompt.** A background worker acquires a lease to publish a model. It pauses long enough for the lease to expire. Another worker takes over and publishes version 8. The first worker wakes up and sends its delayed request to publish version 7. Where do you stop the stale write?

First the words. A **lock** gives one worker the sole right to do something. If the worker dies, the lock would be closed for ever. A **lease** is a lock with an end: it is valid for, say, 30 seconds, and the worker must extend it in time.

Now look at the story second by second. At 0, worker A gets the lease until 30. At 5, it reads version 7 and is about to publish. Then its machine stops, for example to clean up its memory. At 30 the lease ends. At 31, worker B gets it and publishes version 8 at 33. At 40, A wakes up. For A, no time has passed. It sends “publish version 7”.

Could A check the lease once more before it sends? That makes the gap smaller and does not close it. A can fall asleep *after* the check, or the message can travel for ten seconds. No check on A's side helps. The decision must fall where the write arrives.

So with every lease, the lock service hands out a number that only grows, the **fencing token**. A got 41 and B gets 42. Every write carries its token, and the store that holds the pointer accepts only the current token. When A's message with 41 arrives, it is refused, however late it comes.

The checking and the writing must be one atomic step in the *same* store. If one reads the token in one database and then writes the pointer in another, the gap is open again. And when does the store learn about 42? If it only remembers the highest token that it has *seen*, a late message with 41 would still be accepted as long as B has not written anything. If this matters, the new token is entered in the store when the lease is handed over, before B begins. The program does it in this way.

```python
import sqlite3

with sqlite3.connect(":memory:") as pointer_db:
    pointer_db.execute("CREATE TABLE pointer (name TEXT PRIMARY KEY, token INTEGER, version INTEGER)")
    pointer_db.execute("INSERT INTO pointer VALUES ('search', 41, 6)")
    transfer = pointer_db.execute(
        "UPDATE pointer SET token = ? WHERE name = ? AND token < ?", (42, "search", 42)
    )
    assert transfer.rowcount == 1

    def publish(token, version):
        result = pointer_db.execute(
            "UPDATE pointer SET version = ? WHERE name = ? AND token = ?",
            (version, "search", token),
        )
        return result.rowcount == 1

    assert publish(42, 8)
    assert not publish(41, 7)
    assert pointer_db.execute("SELECT token, version FROM pointer").fetchone() == (42, 8)
    assert publish(42, 6)  # The current owner can deliberately roll back.
```

The number of the model and the number of the owner are two different things. In the last line, the present owner goes back to version 6 on purpose, because version 8 was bad. That is allowed. If the rule were “the model number must grow”, such a rollback would be impossible.

If one owner can send several writes that overtake each other, they need an order of their own within the token. And the record in the store must of course be durable. The idea is old. Google's lock service Chubby gives the holder of a lock a “sequencer” that contains a generation number, and the servers check it ([Burrows, 2006, Section 2.4](https://www.usenix.org/legacy/events/osdi06/tech/full_papers/burrows/burrows_html/)). The documentation of Redis also advises fencing tokens for its **distributed locks and leases**.

**The same mistake in the real world.** On 19 and 20 October 2025, new connections to DynamoDB failed for almost three hours in the region Northern Virginia of Amazon's cloud, and other services had trouble for much longer. Amazon's report describes the cause. Several independent programs write new “plans” into the DNS, the telephone book from the beginning of this chapter. Each checks once, at the beginning, whether its plan is newer than the last one. One of the programs was delayed for an unusually long time. Meanwhile another wrote a newer plan and began to clean up old ones. Then the delayed program overwrote the new plan with its old one, since its check was long out of date. The cleaning then deleted this old plan, and the entry in the telephone book was empty. It is exactly the story of worker A. A check at the beginning says nothing about the moment of writing.

### Availability of a quorum

How often does a cluster of $n=2f+1$ machines have no majority? This happens if at least $f+1$ are down. If each is down with probability $p$, independently of the others, the binomial distribution gives

```math
P(\text{quorum unavailable})=\sum_{j=f+1}^{n}\binom{n}{j}p^j(1-p)^{n-j}\approx\binom{n}{f+1}p^{f+1}.
```

The approximation keeps only the first term, since each further one is smaller by a factor of about $p$. With $n=3$ and $p=0.01$, it gives $3\cdot0.0001=3\cdot10^{-4}$, about 2.6 hours per year.

But the machines stand in buildings, and a building can lose its power as a whole. A cloud provider calls such a unit of common failure a **zone**. Suppose a zone fails with the probability 0.001, in addition to the single machines. Five machines can be placed as 2, 2 and 1 in three zones, or as 3 and 2 in two zones. With three machines in one zone, the failure of this zone takes away the majority.

```python
from math import comb
# Availability of a majority quorum: 2f+1 nodes, each down independently with probability p,
# plus zone outages (probability z per zone) that take down every node in the zone.
ca_rng = np.random.default_rng(7003)
def ca_quorum_up(layout, p, z, trials=400_000):
    n = sum(layout); need = n // 2 + 1
    zone_down = ca_rng.random((trials, len(layout))) < z
    up = np.zeros(trials, dtype=np.int64)
    for zi, k in enumerate(layout):
        node_up = (ca_rng.random((trials, k)) >= p).sum(axis=1)
        up += np.where(zone_down[:, zi], 0, node_up)
    return np.mean(up >= need)
p, z = 0.01, 0.001
for n in [3, 5, 7]:
    analytic = sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(n // 2 + 1))
    print(f"{n} nodes, independent failures only: quorum unavailable {1 - analytic:.2e}")
for name, layout in [("3 nodes in 3 zones", (1, 1, 1)), ("5 nodes in 3 zones (2,2,1)", (2, 2, 1)),
                     ("5 nodes in 2 zones (3,2)", (3, 2)), ("5 nodes in 1 zone", (5,))]:
    print(f"{name:28s}: quorum unavailable {1 - ca_quorum_up(layout, p, z):.2e} (zone outage probability {z})")
```

| Placement | Without majority, simulated | Exact |
|---|---|---|
| 3 machines, single failures only | | 0.000298 |
| 5 machines, single failures only | | 0.0000099 |
| 7 machines, single failures only | | 0.00000034 |
| 3 machines in 3 zones | 0.000390 | 0.000360 |
| 5 machines in 3 zones (2, 2, 1) | 0.000075 | 0.000073 |
| 5 machines in 2 zones (3, 2) | 0.00108 | 0.00104 |
| 5 machines in 1 zone | 0.00098 | 0.00101 |

Going from three to five machines helps by a factor of 30 if the machines fail alone. If the five stand in two zones, they are worse than three in three zones, and even slightly worse than all five in one zone, because now there are two zones whose failure can hurt. So the rule is: no zone may hold a majority. This needs at least three zones. (The simulation with 400,000 trials is not exact in the last digits, as the comparison shows.)

### Clocks, causality and commit wait

Every machine has a clock with a small quartz, and it runs a little too fast or too slow. The machines ask time servers and correct themselves, but some milliseconds of difference remain, and after an error it can be seconds. Therefore a **physical clock** must not decide which of two writes on two machines was later.

**Last writer wins loses data.** Let us calculate the damage. Two machines A and B write the same key at random moments, each with the rate $\lambda$ per second. The clock of B is behind by $\delta$. Every write carries the time of its machine, and a replica keeps the one with the larger time. If B writes at the true time $t$, the stamp is $t-\delta$. If A has written between $t-\delta$ and $t$, A's stamp is larger, and B's *newer* write is thrown away. The number of A's writes in an interval of length $\delta$ is random with the mean $\lambda\delta$, and it is zero with the probability $e^{-\lambda\delta}$ (Poisson distribution). So the write of B is lost with the probability $1-e^{-\lambda\delta}$. Writes of A are never lost. Since half of all writes come from B, the lost share is

```math
\tfrac12\big(1-e^{-\lambda\delta}\big).
```

```python
# Last-writer-wins with clock skew. Nodes A and B write the same key at Poisson times (rate lam each,
# per second); B's clock runs delta seconds behind. A write is silently discarded when the stored
# timestamp is already larger than its own.
lw_rng = np.random.default_rng(7004)
lam = 1.0
for delta in [0.001, 0.01, 0.1, 1.0]:
    n = 200_000
    tA = np.cumsum(lw_rng.exponential(1 / lam, n)); tB = np.cumsum(lw_rng.exponential(1 / lam, n))
    times = np.concatenate([tA, tB]); stamps = np.concatenate([tA, tB - delta])
    order = np.argsort(times); stamps = stamps[order]
    lost = stamps < np.maximum.accumulate(np.concatenate([[-np.inf], stamps[:-1]]))
    theory = 0.5 * (1 - np.exp(-lam * delta))
    print(f"skew {delta*1000:6.0f} ms: lost writes {lost.mean():.4f} (theory {theory:.4f})")
```

| Clock of B is behind by | Lost, simulated | Formula |
|---|---|---|
| 1 ms | 0.0006 | 0.0005 |
| 10 ms | 0.0050 | 0.0050 |
| 100 ms | 0.0476 | 0.0476 |
| 1 s | 0.3162 | 0.3161 |

With one write per second at each machine and a clock that is wrong by 100 ms, almost 5 percent of all writes disappear. No error is reported. Feature pipelines that join events of several machines by “the latest time” have exactly this problem, and Chapter 72 shows how such joins must be built.

**Order without clocks.** Often we do not need the time but only the order of cause and effect. Lamport (1978) defined it with three rules. Event $a$ **happened before** event $b$, written $a\to b$, if both are on the same machine and $a$ came first, or if $a$ is the sending of a message and $b$ its arrival, or if there is a chain of such steps. If neither $a\to b$ nor $b\to a$, the two are **concurrent**: neither can have influenced the other.

A **Lamport clock** is a counter on each machine. At every event it grows by 1. With each message, the counter is sent along, and the receiver first takes the larger of both. Then $a\to b$ always gives $L(a)< L(b)$, because the counter grows along each step of the chain. The other direction is false. A smaller number does not mean “before”.

A **vector clock** keeps one counter for every machine. A machine increases its own, sends the whole list along, and the receiver takes the maximum in every place, just as in our counter of likes. The number in place $i$ says how many events of machine $i$ are known here. Now both directions hold: $a\to b$ if and only if $V(a)$ is less than or equal to $V(b)$ in every place and smaller in at least one. (If $b$ knows the event $a$, there must have been a chain of messages from $a$ to $b$, since knowledge travels in no other way.) If neither vector is below the other, the events are concurrent.

```python
# Three machines with a Lamport clock (one number) and a vector clock (three numbers).
# Events: (machine, None) is a local step, (machine, name) receives the message "name",
# and the third entry gives the name of a message that is sent at this event.
script = [("A", None, "m1"), ("B", None, None), ("B", "m1", "m2"),
          ("C", None, None), ("A", None, None), ("C", "m2", None)]
names = "ABC"
lam_now = dict.fromkeys(names, 0)
vec_now = {m: [0, 0, 0] for m in names}
mail, events = {}, []
for machine, got, sends in script:
    if got:
        lam_in, vec_in = mail[got]
        lam_now[machine] = max(lam_now[machine], lam_in)
        vec_now[machine] = [max(x, y) for x, y in zip(vec_now[machine], vec_in)]
    lam_now[machine] += 1
    vec_now[machine][names.index(machine)] += 1
    stamp = (lam_now[machine], tuple(vec_now[machine]))
    if sends:
        mail[sends] = stamp
    events.append((f"{machine}{vec_now[machine][names.index(machine)]}", *stamp))
def before(v, w):
    return v != w and all(x <= y for x, y in zip(v, w))
for name, lamport, vector in events:
    print(name, "Lamport", lamport, "vector", vector)
pairs = [(a, b) for i, a in enumerate(events) for b in events[i + 1:]]
free = [a[0] + "-" + b[0] for a, b in pairs
        if not before(a[2], b[2]) and not before(b[2], a[2])]
print("concurrent pairs:", free)
```

| Event | Lamport | Vector (A, B, C) |
|---|---|---|
| A1: A sends message m1 | 1 | (1, 0, 0) |
| B1: B works alone | 1 | (0, 1, 0) |
| B2: B receives m1 and sends m2 | 2 | (1, 2, 0) |
| C1: C works alone | 1 | (0, 0, 1) |
| A2: A works alone | 2 | (2, 0, 0) |
| C2: C receives m2 | 3 | (1, 2, 2) |

Look at A2 and C2. The Lamport numbers are 2 and 3, as if A2 were earlier. The vectors $(2,0,0)$ and $(1,2,2)$ show the truth: they are concurrent. C2 knows only one event of A.

This is how a store in the style of Dynamo recognizes a conflict. If one version's vector is above the other's, it replaces it. If not, both are kept as **siblings**, and the application must unite them. Nothing is lost silently. The price is a vector that grows with the number of writers.

**Hybrid logical clocks** (Kulkarni and others, 2014) join the two worlds. A stamp consists of a physical time and a small counter for ties. The physical part is the largest time that this machine has seen, on its own clock or in a message. So $a\to b$ gives $\mathrm{HLC}(a)< \mathrm{HLC}(b)$, the stamp stays close to the real time, and it fits into 64 bits. One can ask for “the state at 10:00” and get a consistent picture.

**Commit wait.** Google's database Spanner (Corbett and others, 2012) goes another way: it makes the error of the clock visible. The interface TrueTime does not say “it is 10:00:00.000”. It says “the true time lies between *earliest* and *latest*”. Half of the width is called $\varepsilon$, and the paper reports that it went up and down between about 1 and 7 milliseconds, 4 most of the time, thanks to GPS receivers and atomic clocks in the data centers.

A transaction takes the stamp $s=$ *latest*. Then it waits until *earliest* is larger than $s$, and only then does it make its writes visible. After this waiting, the true time is certainly later than $s$. Every transaction that begins afterwards gets a stamp that is at least its own *latest*, which is not smaller than the true time and so larger than $s$. Hence the order of the stamps agrees with the order in real time. Spanner calls this **external consistency**, which is linearizability for whole transactions. How long is the wait? At the beginning, *latest* is about $t+\varepsilon$. It ends when *earliest*, about $t'-\varepsilon$, exceeds this, so for $t'-t\approx2\varepsilon$. With $\varepsilon=4$ ms, this is 8 ms per writing transaction. (Part of it can run in parallel with the agreement between the copies.) Better clocks make the writes of this database faster, which is a rather surprising use of an atomic clock.

## Transactions across services

### Two databases, one purchase

An order in the shop touches three services: the stock goes down by one, the payment is made, and the parcel is ordered. Each service has its own database, so no single transaction covers all of them. If the payment fails after the stock was reduced, a tent has disappeared that nobody has bought.

**Two-phase commit (2PC)** extends the transaction over several databases. A coordinator first asks everyone: “can you do your part for certain?” Each participant writes everything down so that it could finish even after a crash, keeps the rows locked, and answers yes or no. If all say yes, the coordinator writes down the decision “commit” and tells everybody. If one says no, all undo.

The weak point is the time between the yes and the decision. A participant that has said yes may not change its mind, because the others may already have finished. If the coordinator dies in this moment, the participant sits there with locked rows and has to wait. Also, everything must be up at the same time. With three participants and a coordinator, each available 99.9 percent of the time, it works only $0.999^4=99.6$ percent of the time. The first weakness can be removed by keeping the state of the coordinator in a consensus group, so that a successor knows the decision. Distributed databases such as Spanner do this. Between companies, or with a payment provider, 2PC is usually not possible at all.

A **saga** gives up the common transaction. Each service makes its own local transaction, one after the other, and for each step there is a counter-step, a **compensation**. Reserve the tent, or else cancel the reservation. Take the money, or else pay it back. Order the parcel. If the third step fails, the compensations of the second and the first are executed. Nothing is locked for long, and the services need not all be up at the same time.

| Step | Stock | Payment | Parcel | What a customer could see |
|---|---|---|---|---|
| 1 | reserved | | | One tent fewer |
| 2 | reserved | paid | | Money gone, no parcel yet |
| 3 fails | reserved | paid | refused | The same |
| Compensation of 2 | reserved | paid back | | Two entries on her account |
| Compensation of 1 | free | | | As before, except for these entries |

The table shows the price. The intermediate states are visible to all, so there is atomicity in the end but no isolation. And “paid back” is not the same as “never paid”. An e-mail that was sent cannot be unsent, so such steps belong at the end. The compensations themselves can fail, and therefore they must be repeatable, and the state of the saga must be written down after each step.

The **transactional outbox** solves the smaller problem that appears inside all of these: change one database *and* send one message. We used it for the training job. Write the message into a table in the same local transaction, and let a separate program send it, repeatedly if necessary. A relative reads the write-ahead log of the database and turns every change into a message. This is called **change data capture (CDC)**. In both cases the receiver may get a message twice.

## Logs, queues, and delivery semantics

### Why not simply call?

When a customer clicks on the tent, several parts of the company want to know: the counters for the features, the training data, the fraud detection, the bill for the advertiser. If the web server called all four, the click would be as slow as the slowest of them and would fail whenever one of them fails. Instead, the web server writes “customer 17 clicked on the tent” into one place and is done. The others read it when they have time. Something between the sender and the receiver that keeps messages separates the two in time and in speed.

There are two kinds, and they differ in what happens after the reading.

A **message queue** (RabbitMQ, Amazon SQS) is like a pile of work. Each message goes to *one* worker. While he works, the message is invisible for the others. When he says “done”, it is deleted. If he says nothing for a certain time, it becomes visible again, and another worker gets it. This fits tasks: resize this picture, run this evaluation. How long should the invisibility last? If a task usually takes 20 seconds and sometimes 90, a limit of 60 seconds would give the slow tasks to two workers. So take a longer limit, or let the worker extend it while he works. This is a lease again.

A **partitioned log** (Apache Kafka, Pulsar, Kinesis) is like a diary. Messages are only appended, and reading does not delete them. They are kept for a time that one chooses, say 7 days. Each reader remembers how far it has read. This position is called the **offset**. So four groups of readers can read the same messages independently, and whoever has made a mistake can go back to yesterday's offset and read again. After an error in the calculation of a feature, that is worth gold.

The log is divided into **partitions**, since one machine would be too slow for all. Inside a partition the order is guaranteed, and between partitions it is not. So events that must stay in order get the same key and hence the same partition. With the customer number as the key, “put into the basket” always comes before “bought”. Within a **consumer group**, each partition is read by exactly one member. Therefore a group cannot have more working members than partitions.

A calculation for our shop. At the peak there are 10,000 pages per second with 20 products each, which gives 200,000 events per second. An event has 100 bytes, so 20 MB per second come in. If the average is half of the peak, then $100{,}000\cdot100\cdot86{,}400=864$ GB are written per day, about 6 TB for 7 days, and 18 TB with three copies. One consumer can handle 5,000 events per second, we assume. So at least 40 consumers and 40 partitions are needed, and one would take perhaps 60, to have room for growth and for catching up. Changing the number later is unpleasant, because the hash of the key then leads to other partitions, and the order of one customer's events is torn at this point.

With **log compaction**, the log keeps only the last message for each key instead of the last 7 days. “The price of the tent is 80, 75, 79” becomes “79”. Then the log contains the present state of a table, and a new reader can build the table from it.

The border between the two kinds is becoming less sharp. Kafka 4.0 (March 2025) was the first large release that runs entirely without ZooKeeper and keeps its own state in a Raft log. And since version 4.2 (February 2026), its **share groups** are considered ready for production. With them, several consumers read the same partition, and every message is confirmed singly and counted, as in a queue. One then gives up the order within the partition.

### At most once, at least once

A consumer reads a message, does its work, and notes its new offset. It can crash between any two of these steps. What happens depends only on the order of the last two.

If it first notes the offset and then does the work, a crash in between loses the message. After the restart, the offset says “done”, and it was not done. This is **at-most-once** delivery. If it first does the work and then notes the offset, the message is read again after a crash, and the work is done twice. This is **at-least-once**. In most cases one prefers it, because one can do something against doubles and nothing against a loss.

What everybody would like is **exactly-once**. As a promise about *delivery*, it cannot be had. The sender that hears nothing must either send again (perhaps double) or not (perhaps lost). As a promise about the *effect*, it can: messages may come twice, but the state changes only once. This is sometimes called **effectively-once**.

A message can also be broken, so that the consumer crashes every time. Then the whole partition stands still behind it. After some attempts, for example five, one puts it aside into a **dead-letter queue**, raises an alarm and goes on. Somebody must look into this queue, or it is just a slow way of losing data. And if the order of a customer's events matters, putting one aside changes the order of the rest.

### Exactly-once, precisely

There are three ways to reach exactly-once effects, and each rests on one simple idea.

**Idempotent effects.** Make the work repeatable. “The status of order 5 is *paid*” may be written ten times. “Add 1 to the number of clicks” may not. To make it repeatable, every event gets a unique number at its *source*, and the consumer keeps a table of the numbers that it has already counted. In one transaction it inserts the number and adds 1. If the number is already there, it does neither. The two writes must be in the same transaction, since a crash between them would again lose or double something. The table must remember the numbers for as long as a repetition can arrive.

**Atomic offset and state.** Store the offset not in the log system but in the same database as the result, in the same transaction. Then the result and the position always fit together. After a crash, the consumer asks the database: “how far does this total go?”, and continues from there. No table of numbers is needed.

Kafka offers this within itself. A consumer that writes its results into Kafka again can commit the results and its offsets in one Kafka transaction. Kafka also removes doubles on the way in: every producer gets an identity, numbers its messages, and the server ignores a number that it already has. This is the **idempotent producer**.

The stream processor Flink does it for whole networks of calculations. The difficulty there is that fifty machines each hold a part of the state, and all parts must be from “the same moment”, although there is no common clock. Flink's solution is a **consistent snapshot**. From time to time, the sources put a mark, a **barrier**, into the stream. The barrier flows with the messages. When a machine has received the barrier from all its inputs, it has processed exactly the messages before the barrier and none after it. Now it saves its state. All these partial states together with the offsets at the sources describe one consistent moment, although they were saved at different times. After a crash, everything is loaded again and the sources go back to these offsets. The idea is from Chandy and Lamport (1985).

**Where it ends.** All of this holds inside one system. If the consumer sends an e-mail, moves money, or calls a language model that costs money per call, no transaction can take that back. Then the receiver must help, for example by accepting an idempotency key. If he does not, one must decide what is worse, never or twice, and choose the order of the steps accordingly.

The program lets a consumer add 100,000 purchases while it crashes in one of 1,000 steps.

```python
# Exactly-once effects from at-least-once delivery. A consumer reads a partitioned log of 100,000 purchase
# events (each worth 1) and adds them to a running total in a database. It crashes with probability 1e-3
# after each step; on restart it resumes from the last committed offset.
ex_rng = np.random.default_rng(7005)
def ex_consume(design, n=100_000, p_crash=1e-3):
    total, committed, applied_ids = 0, 0, set()
    db_offset = 0                                     # offset stored in the database (design 'atomic')
    pos = committed
    while pos < n:
        crash = ex_rng.random(3) < p_crash            # crash points: after read, after apply, after commit
        if design == 'commit-then-apply':             # at-most-once
            committed = pos + 1
            if crash[0]: pos = committed; continue    # event lost
            total += 1
        elif design == 'apply-then-commit':           # at-least-once
            total += 1
            if crash[1]: pos = committed; continue    # event will be applied again
            committed = pos + 1
        elif design == 'idempotent':                  # dedup table in the same database as the total
            if pos not in applied_ids:                # (insert id and add amount in one transaction)
                applied_ids.add(pos); total += 1
            if crash[1]: pos = committed; continue
            committed = pos + 1
        elif design == 'atomic':                      # offset stored with the total, one transaction
            total += 1; db_offset = pos + 1
            if crash[1]: pos = db_offset; continue    # restart reads the offset from the database
        pos += 1
    return total - n
for design in ['commit-then-apply', 'apply-then-commit', 'idempotent', 'atomic']:
    errs = [ex_consume(design) for _ in range(5)]
    print(f"{design:18s}: error in the final total over 5 runs {errs}")
```

| Design | Error of the total in five runs |
|---|---|
| Note the offset, then work | −95, −105, −97, −127, −111 |
| Work, then note the offset | +103, +91, +82, +112, +119 |
| Table of numbers in the same transaction | 0, 0, 0, 0, 0 |
| Offset in the same transaction as the total | 0, 0, 0, 0, 0 |

We expect about 100 crashes at the dangerous place in 100,000 steps with a probability of 0.001, and this is what we see. In real systems, retries come in waves. If a count in the training data differs from the numbers of the finance department by 3 percent, look at the repeated deliveries first.

### Backpressure

What if messages come faster than they can be processed? Suppose 200,000 arrive per second, and the consumers handle 180,000. The distance between the newest message and the position of the consumer is called **lag**. It grows by 20,000 per second. After 30 minutes it is 36 million messages, and the last one waits $36\cdot10^6/180{,}000=200$ seconds. If then the arrivals fall to 130,000 per second, 50,000 per second are left for catching up, and this takes $36\cdot10^6/50{,}000=720$ seconds, 12 minutes.

A log on disk can bear this. A queue in the memory of a service cannot. It grows until the memory is full, and then everything is lost at once. So every queue needs a limit and an answer to the question of what happens when it is reached. The producer may have to wait, and then the producer of the producer. This handing back of slowness is called **backpressure**. Or one refuses new messages, or throws away the unimportant ones. A web server must not wait because the statistics are slow, so it drops statistics. A payment must not be dropped.

Lag is the most useful single measurement of such a pipeline. It should be shown per partition, since one stuck partition disappears in an average, and in seconds, because “36 million” says nothing to anybody.

### Practice with a lost acknowledgement

An evaluation service processes a result identified by $(\text{run ID},\text{example ID})$. A worker commits the result, but the acknowledgement is lost and the queue delivers it again. The aggregate number of completed examples must increase once. Later, the team needs to build a new read model while the old one is serving.

For the first part, the pair of run and example is the unique key. In one transaction, insert the result and, only if the insertion succeeded, add 1 to the total. Now go through the crashes. If the worker dies before the commit, neither write has happened, and the repetition does both. If it dies after the commit, the repetition finds the key and does nothing. This assumes that the same key always means the same evaluation. Whoever wants to evaluate again needs a new run number. If the total lives in another service, put a message into an outbox in the same transaction, and let the other service remember the numbers of the messages.

For the second part, a **read model** is a table that is built from the events and arranged for certain questions. The new one is built from the same log as the old one. It begins at a known offset with a copy of the history and then reads until it has caught up. Compare both at the *same* offset, first the numbers of entries and then a sample of single entries. If the new rules give a different result on purpose, write down the expected difference, so that it does not hide an error. Only then switch over the readers. What does not work well is a service that writes every result into the old *and* the new table by itself. After a crash between the two writes, they differ for ever, and nobody knows where.

## Stream and batch processing

### Large calculations over stored data

At night, the shop wants to know for each product how often it was clicked last month. This is a **batch** calculation: the data are complete and lie still. If one of a hundred shown products is clicked, there are $100{,}000\cdot0.01\cdot86{,}400\cdot30=2.6$ billion clicks. One machine would need hours, so 100 machines work together.

The pattern is called **MapReduce**, and newer systems such as Spark or Beam generalize it. Take two machines and six clicks. Machine 1 has tent, rope, tent. Machine 2 has rope, tent, lamp. In the first step (**map**), each counts alone: tent 2, rope 1 on the first machine, and rope 1, tent 1, lamp 1 on the second. In the second step, all partial results of the same product must meet. A rule, for example the hash of the name, says that tent and lamp go to machine 1 and rope to machine 2. This sorting through the network is the **shuffle**. In the third step (**reduce**), each adds what it has received: tent 3, lamp 1 and rope 2.

The shuffle is the expensive part, since it moves data through the network. That is why each machine first adds up its own share, which makes “tent 2” out of two messages. The other enemy is **skew**. If one product has 40 percent of all clicks and the single clicks are sent through the network, then one machine gets 40 percent of the work, and 99 others wait. Common causes are a program that clicks without pause, a missing customer number that all share, or simply a very popular product.

The remedies depend on the task. For sums, add up before the shuffle, or split the key with random numbers and add in two stages, which is called **salting**. When two tables are connected and one is small, send the complete small one to all machines (**broadcast**), and the large one need not move at all. And clicks of robots should be removed before anything else.

A real pipeline has many such steps, and some need the results of others. It is drawn as a graph without circles, and a program such as Airflow, Dagster or Argo starts each step when its inputs are ready, repeats failed ones, and can calculate past days again (**backfill**). Chapter 75 shows such a pipeline for training.

### Calculations over data that never end

For the recommendations, last month is too old. What has this customer looked at in the last ten minutes? **Stream processing** (Flink, Kafka Streams, Spark Structured Streaming, Dataflow) calculates while the events arrive. It has a problem that batch does not have: when is a result finished?

Each event has two times. The **event time** is when the click happened. The **processing time** is when we see it. Between the two may lie a second, or an hour if the telephone was in a tunnel. If we want “clicks between 10:00 and 10:01”, we mean the event time. A click from 10:00:50 may arrive at 10:01:30, when we would like to have the answer already.

The grouping by time is called a **window**. **Tumbling windows** follow each other without overlap: 10:00 to 10:01, 10:01 to 10:02. **Sliding windows** overlap: the last ten minutes, calculated anew every minute. **Session windows** end when a customer has done nothing for, say, 30 minutes.

When may the window be closed? The system uses a **watermark**, a statement of the form “I do not expect any more events with a time before 10:01”. A simple rule is: the watermark is the largest event time seen so far, minus 10 seconds. When the watermark passes the end of a window, the result is sent out. An event that comes still later is **late**. One can drop it, correct the result afterwards, or put it aside for a later batch job. A watermark is an assumption and no certainty. If it waits long, few events are late and the result is old. If it is hasty, the result is fresh and incomplete.

The first part of the program measures skew and salting. The second counts late events, if one of ten telephones is slow.

```python
import numpy as np
stream_g = np.random.default_rng(7011)
# (1) Skew. One product receives 40 percent of a million clicks, and the others share
# the rest. 100 tasks add up the clicks of their products.
# Salting splits the hot product.
clicks = np.where(stream_g.random(1_000_000) < 0.4, 0,
                  stream_g.integers(1, 50_000, 1_000_000))
def biggest_task(salts):
    salt = np.where(clicks == 0, stream_g.integers(0, salts, len(clicks)), 0)
    task = (clicks * 7919 + salt * 104_729) % 100
    return np.bincount(task, minlength=100).max()
for salts in [1, 10, 50]:
    print(f"hot key split into {salts:2d} parts: the largest task has "
          f"{biggest_task(salts):7d} records (mean 10000)")
# (2) Watermarks. Events happen evenly over an hour. 90 percent arrive after about 2 s
# and 10 percent (phones without a connection) after about 60 s.
# Windows last one minute.
happened = np.sort(stream_g.uniform(0, 3600, 200_000))
slow = stream_g.random(len(happened)) < 0.1
arrived = happened + stream_g.exponential(np.where(slow, 60, 2))
window_end = (happened // 60 + 1) * 60
for wait in [0, 10, 60, 300]:
    # the window closes when the watermark (now minus "wait") passes its end
    late = arrived > window_end + wait
    print(f"wait {wait:3d} s after the window: "
          f"{late.mean():6.2%} of the events are late")
```

| Parts of the hot key | 1 | 10 | 50 |
|---|---|---|---|
| Records in the largest of 100 tasks | 406,271 | 46,565 | 14,324 |

| Waiting after the end of the window | 0 s | 10 s | 60 s | 300 s |
|---|---|---|---|---|
| Late events | 9.29 percent | 5.40 percent | 2.33 percent | 0.04 percent |

With ten parts, each gets 40,000 of the hot records and in addition the usual 6,000. The average task has 10,000 records, and with 50 parts the largest is near this. In the second table, ten seconds of waiting are enough for nearly all fast telephones. The rest needs minutes. For a feature “clicks in the last ten minutes”, 5 percent of missing events may be harmless. For a bill, nothing may be missing, so one corrects the result later.

A stream processor must also remember things: the counters of the open windows, or the clicks that wait for their purchase. This **state** lies on the machine that calculates, and it is saved regularly together with the offsets, as described above, so that a crash changes nothing in the result.

### Two ways to combine them

Batch is complete and slow, and stream is fast and perhaps incomplete. The **lambda architecture** runs both. Every night, the batch job calculates everything correctly, and the stream adds the events since then. A question reads both and adds. The disadvantage is that the same calculation exists twice, in two programs, and they will differ at some point.

The **kappa architecture** has only the stream. If the calculation changes, one starts the new version beside the old, lets it read the log from the beginning, and switches over when it has caught up. This presupposes that the log goes back far enough and that the replay is quick enough. A year of our events is $365\cdot864$ GB, about 315 TB. If the processing handles 2 GB per second, the replay takes 158,000 seconds, almost two days.

For machine learning, a mixture is common. “Purchases in the last year” comes from the nightly batch, “clicks in the last ten minutes” from the stream, and the model gets both. For the training one must then rebuild what the model *would have seen* at that time, including the delay of both paths, and not what we know today. Chapter 73 is about this.

## Caching

### Why a small memory helps so much

Ten thousand customers per second look at pages, and most of them see the same few hundred products. It would be a waste to ask the database for the same tent a thousand times per second. A **cache** keeps the results of expensive questions in a fast place, usually in memory. If the value is there, it is a **hit**, otherwise a **miss**.

Let $h$ be the share of hits, the **hit rate**. A hit takes the time $T_{\text{hit}}$ and a miss $T_{\text{miss}}$. The average is

```math
\mathbb E[T]=h\thinspace T_{\text{hit}}+(1-h)\thinspace T_{\text{miss}}.
```

With 1 ms for a hit, 50 ms for a miss and a hit rate of 90 percent, this is $0.9+5=5.9$ ms. Look at the second effect as well: the database gets only a tenth of the questions. This is often the more important one. And it has a dangerous side. If the hit rate falls from 90 to 80 percent, the average time rises moderately, to 10.8 ms, but the load of the database *doubles*. And the 99th percentile is not improved at all, since more than 1 percent of the requests are misses.

How can a small cache reach a high hit rate? Because popularity is unequal. Suppose that the product at place $i$ of the ranking is asked for with a frequency proportional to $1/i^s$ (the Zipf distribution from above). If the cache holds the $C$ most popular of $N$ products, its hit rate is

```math
\frac{H_{C,s}}{H_{N,s}},\qquad H_{n,s}=\sum_{i=1}^n\frac1{i^s}.
```

For $s=1$ this is the harmonic number, about $\ln n+0.577$. For a million products and a cache for 1 percent of them, the hit rate is $(\ln10^4+0.577)/(\ln10^6+0.577)=9.79/14.39=0.68$. With 10 percent it is $12.09/14.39=0.84$. So the first percent brings 68 points and the next nine only 16 more. A cache is excellent for popular things and nearly useless for the long tail of rare ones.

### Who writes into the cache?

With **cache-aside**, the most common way, the application does it. It asks the cache. On a miss it asks the database and puts the answer into the cache. Only what is needed gets in, and if the cache fails, everything still works, slowly.

With **write-through**, every change goes into the cache and the database, one after the other, before the customer hears “saved”. Reading is then always fast, and writing takes longer. With **write-back**, the change goes only into the cache and later, collected with others, into the database. That is very fast, and if the cache dies before, the change is lost. It fits counters of views and does not fit orders. With **write-around**, changes go only into the database, and the cache learns of them at the next miss.

The hard part is to remove what is out of date, the **invalidation**. There are three ways. An entry can carry an end, a **time to live (TTL)**, for example 60 seconds. This is simple, and nobody ever sees something older than 60 seconds. Or whoever changes the database deletes the entry in the cache. This is faster, and every writer must know about the cache, or a stream of changes from the database (CDC) does the deleting. Or the version is a part of the name: `tent:v7`. After a change one asks for `tent:v8`, and the old entry simply dies out.

Why *delete* the entry and not write the new value into it? Suppose two writers change the price to 80 and then to 75. In the database, 80 comes before 75. But the two messages to the cache may arrive in the other order, and then the cache says 80 for ever. Deleting twice does no harm.

Even with deleting, a small gap remains, and good interviewers ask for it. Reader R misses and reads the old price 80 from the database. Then writer W changes it to 75 and deletes the entry (there is none). Now R puts his 80 into the cache. The old value stays until its TTL ends. This needs an unlucky order of events, so it is rare, and with a million changes per day it happens. Therefore one always sets a TTL as well, or the cache accepts a value only if its version is not older than the last deletion.

### What to throw away

When the cache is full, something must go. **Least recently used (LRU)** throws away what has not been asked for longest. It adapts quickly. Its weakness is a program that reads every product once, such as a crawler: it fills the cache with things that nobody needs again. **Least frequently used (LFU)** throws away what has been asked for least often. It is good if popularity is stable, and it holds on to the stars of yesterday.

Newer rules combine both. ARC keeps two lists, for new and for repeatedly used entries, and shifts the border between them. TinyLFU (2015) asks at the door: is the newcomer more popular than the one that would have to go? For this it remembers approximate counts of many recent requests in little memory. **SIEVE** (2024) is surprisingly simple. The entries stand in the order of their arrival. A hit only sets a mark. When room is needed, a hand moves from the old entries to the new ones. It removes marks as it passes and throws out the first entry without a mark. Since a hit moves nothing, no lock is needed. In the authors' tests with 1,559 recorded request sequences, SIEVE had fewer misses than nine other known methods on more than 45 percent of them.

```python
import numpy as np
from collections import OrderedDict, Counter
# Hit rates of three eviction rules with room for 500 of 20,000 products.
cache_g = np.random.default_rng(7012)
def lru(requests, room):
    cache, hits = OrderedDict(), 0
    for x in requests:
        if x in cache:
            hits += 1
            cache.move_to_end(x)
        else:
            if len(cache) == room:
                cache.popitem(last=False)
            cache[x] = True
    return hits / len(requests)
def lfu(requests, room):
    # the counts are never forgotten, also not after an eviction
    cache, seen, hits = set(), Counter(), 0
    for x in requests:
        seen[x] += 1
        if x in cache:
            hits += 1
        elif len(cache) < room:
            cache.add(x)
        else:
            weakest = min(cache, key=seen.__getitem__)
            if seen[x] >= seen[weakest]:
                cache.remove(weakest)
                cache.add(x)
    return hits / len(requests)
def sieve(requests, room):
    # order[0] is the oldest entry; the hand moves from old to new
    # and spares the entries that were visited since its last round
    order, visited, hand, hits = [], {}, 0, 0
    for x in requests:
        if x in visited:
            hits += 1
            visited[x] = True
            continue
        if len(order) == room:
            hand %= room
            while visited[order[hand]]:
                visited[order[hand]] = False
                hand = (hand + 1) % room
            del visited[order.pop(hand)]
            # after the newest entry, the hand starts again at the oldest
            hand %= room - 1
        order.append(x)
        visited[x] = False
    return hits / len(requests)
weights = 1 / np.arange(1, 20_001)
weights /= weights.sum()
steady = cache_g.choice(20_000, 40_000, p=weights)
# in the second half, other products become popular
shifted = np.where(np.arange(40_000) < 20_000, steady, (steady + 9_000) % 20_000)
# a crawler reads 1 new page after every 2 normal requests
crawled = np.where(np.arange(40_000) % 3 == 2, 100_000 + np.arange(40_000), steady)
for name, reqs in [("steady", steady), ("shifted", shifted), ("with crawler", crawled)]:
    reqs = reqs.tolist()
    print(f"{name:12s}: LRU {lru(reqs, 500):.3f}  LFU {lfu(reqs, 500):.3f}  "
          f"SIEVE {sieve(reqs, 500):.3f}  500 most popular {weights[:500].sum():.3f}")
```

| Requests | LRU | LFU | SIEVE |
|---|---|---|---|
| Steady popularity | 0.527 | 0.618 | 0.601 |
| Other products popular in the second half | 0.525 | 0.554 | 0.520 |
| Every third request from a crawler | 0.307 | 0.404 | 0.383 |

With room for 500 of 20,000 products, the best possible cache for the steady case, one that knows the 500 most popular, would reach 0.648. (The formula says $H_{500}/H_{20000}=6.79/10.48$.) In the third row, a third of the requests can never be a hit, so the numbers should be compared with $\frac23\cdot0.648=0.432$. Here LRU loses most, because the crawler pushes good entries out. In the second row, LFU loses its advantage, since the old counts hinder the new products. This is one small artificial experiment. For a real decision, record a day of your own requests and replay it.

### How caches cause failures

**The stampede.** The entry of the most popular tent expires. It is asked for 500 times per second, and calculating the new value takes 0.4 seconds. During these 0.4 seconds, 200 requests find nothing, and all 200 start the same calculation. The database becomes slower, the calculation takes longer, and still more requests join. This is a **cache stampede** or thundering herd. There are four remedies, and they can be combined. Let only the first request calculate, while the others wait for its result (**request coalescing**). Renew popular entries a little before the end. Show the old value while one request calculates the new one. And do not let many entries end at the same second: add some random time to each TTL, which is called **jitter**.

**The cold cache.** After a restart, the cache is empty, the hit rate is zero, and the database gets ten times its usual load. It may break down under this, and then the cache cannot fill either. So start new cache machines one at a time, fill them beforehand with the popular keys, and let only a small part of the traffic in at the beginning. The rule behind it is unpleasant. A system that can live only *with* its cache has made the cache a necessary part. Test regularly whether it survives without.

**The hot key.** One entry may be asked for so often that the single cache machine that owns it is overloaded. We have seen the cure: several copies, or a tiny cache inside every application process.

### Caches in machine-learning systems

They are everywhere: features in front of the feature store, vectors of popular products, results of popular searches, the internal state of a language model for common beginnings of prompts (Chapter 89), and the results of evaluations (Chapter 95).

For answers of a language model one can use the exact text of the question as the key. That is safe and rarely hits. A **semantic cache** also answers if the question is *similar* to an earlier one. Here lies a trap. “Can I return the tent within 30 days?” and “Can I return the tent after 30 days?” are very similar, and the answers are opposite. So the threshold must be tested with such pairs, and answers that depend on the person must not go into a common cache at all.

And one rule holds for every cache whose content was calculated by a model: the version of the model belongs in the key. Otherwise the new model goes live and the customers see the answers of the old one for hours. Even worse, the experiment that compares the two measures a mixture. The same holds for the version of the features and for the language or the rights of the user, if the answer depends on them.

## Probabilistic data structures

Some questions are expensive to answer exactly and cheap to answer nearly. Has this customer seen this product before? How often was the tent clicked? How many different customers were here this week? For each, there is a small structure, a **sketch**, with a known error. All three have a second useful property. Sketches of different machines can be united into the sketch of everything, which makes them ideal for streams.

### Bloom filter: have I seen this?

A **Bloom filter** is a row of $m$ bits, all 0 at the beginning, with $k$ hash functions. To insert something, calculate its $k$ positions and set these bits to 1. To ask, look at the $k$ positions. If one of them is 0, the thing was *certainly* never inserted, since otherwise the bit would be 1. If all are 1, it was *probably* inserted. The bits may also have been set by others.

A small example has 10 bits and 2 functions. “Tent” gives the positions 2 and 7, and “rope” gives 4 and 7. Now the bits 2, 4 and 7 are 1. “Lamp” gives 3 and 7: bit 3 is 0, so the lamp is certainly new. “Boot” gives 2 and 4: both are 1, and the filter says “seen”, wrongly. This is a **false positive**.

How often does this happen? After $n$ insertions, $kn$ positions have been drawn. One drawing misses a certain bit with the probability $1-1/m$, so the bit is still 0 with the probability $(1-1/m)^{kn}\approx e^{-kn/m}$. A new thing is taken for a known one if all its $k$ bits are 1:

```math
\varepsilon\approx\left(1-e^{-kn/m}\right)^k.
```

(This treats the $k$ bits as independent, which is nearly right for large $m$.) How many functions are best? With few, each question tests too little. With many, the row fills up. Let $q=e^{-kn/m}$ be the share of zeros, so $k=-\frac mn\ln q$. Then

```math
\ln\varepsilon=k\ln(1-q)=-\frac mn\thinspace\ln q\thinspace\ln(1-q).
```

The product $\ln q\ln(1-q)$ does not change if $q$ and $1-q$ are exchanged, and it is largest in the middle, at $q=\frac12$. (It is 0.24 for $q=0.1$ and 0.48 for $q=0.5$.) So the best filter is half full. Then $k=\frac mn\ln2$ and

```math
\varepsilon\approx\left(\tfrac12\right)^k=e^{-(\ln2)^2m/n}\approx0.6185^{m/n}.
```

For an error of 1 percent we need $m/n=\ln(0.01)/\ln(0.6185)=9.6$ bits per element and $k=9.6\cdot0.693\approx7$ functions. It does not matter whether the elements are short numbers or long texts, since only bits are stored. Our 2 million products would need 2.4 MB.

An LSM tree uses such a filter to skip files, a crawler to skip known pages, and a recommender to skip products that the customer has already seen. In the last case, think about the direction of the error. A false positive hides a product that she has never seen, in 1 of 100 cases, which is harmless. In a filter for blocked accounts, the same error would lock out an innocent person, so there one uses the filter only as a first step and checks the hits exactly. In the simple form, nothing can be deleted again, since the bit may belong to somebody else as well.

### Count-Min sketch: how often?

A **Count-Min sketch** has $d$ rows with $w$ counters each, and one hash function per row. When a product is clicked, one counter in each row grows by 1. To ask for its number, look at its $d$ counters and take the *smallest*.

Why the smallest? A counter contains the clicks of our product and those of all others that happen to share it. So every counter is at least as large as the truth, and the smallest has the least dirt in it. The estimate is never too small.

How much too large can it be? Let $N$ be the number of all clicks. In one row, the others are spread over $w$ places, so our counter contains at most $N/w$ foreign clicks on average. Choose $w=\lceil e/\epsilon\rceil$. Then the average is at most $\epsilon N/e$. By Markov's inequality, a quantity that is never negative exceeds $e$ times its mean with a probability of at most $1/e$. So one row is wrong by more than $\epsilon N$ with a probability of at most $1/e$. The smallest of $d$ independent rows is wrong only if all are, with a probability of at most $e^{-d}$. With $d=\lceil\ln(1/\delta)\rceil$ this is at most $\delta$. In short, the overestimate is at most $\epsilon N$ with a probability of at least $1-\delta$.

With $\epsilon=0.002$ and $\delta=0.01$, we need $1{,}360$ counters in each of 5 rows, however many products there are. Note that the error is measured against *all* clicks. For the most popular products this is little, and for a rare product the estimate may be pure dirt. So the sketch finds hot keys, popular searches and attacking addresses, and is no good for counting rare things. Two sketches of the same size and with the same functions are united by adding them.

The program tests both structures against their formulas.

```python
# 2. Bloom filter: measured false-positive rate against (1 - exp(-kn/m))^k.
class Bloom:
    def __init__(self, m, k):
        self.m, self.k, self.bits = m, k, np.zeros(m, dtype=bool)
    def _idx(self, x):
        a, b = h(x), h(x + "#salt") | 1        # double hashing: g_i = a + i*b
        return [(a + i * b) % self.m for i in range(self.k)]
    def add(self, x):
        self.bits[self._idx(x)] = True
    def __contains__(self, x):
        return bool(self.bits[self._idx(x)].all())

n = 20_000
for bits_per_item in [5, 10]:
    m = n * bits_per_item; k = max(1, round(bits_per_item * np.log(2)))
    bf = Bloom(m, k)
    for i in range(n): bf.add(f"in{i}")
    assert all(f"in{i}" in bf for i in range(0, n, 97))       # no false negatives
    fp = np.mean([f"out{i}" in bf for i in range(50_000)])
    theory = (1 - np.exp(-k * n / m)) ** k
    print(f"{bits_per_item} bits/item, k={k}: false positives {fp:.4f}, theory {theory:.4f}")
    assert abs(fp - theory) < 0.25 * theory + 0.002

# 3. Count-Min sketch on a Zipf stream: estimates never undercount, error within eps*N.
stream = rng.zipf(1.3, 300_000) % 50_000
eps, delta = 0.002, 0.01
w, d = int(np.ceil(np.e / eps)), int(np.ceil(np.log(1 / delta)))
table = np.zeros((d, w), dtype=np.int64)
salts = rng.integers(1, 2**61 - 1, size=(d, 2))
def cols(x):
    return [((a * int(x) + b) % (2**61 - 1)) % w for a, b in salts]
for x in stream:
    for row, c in enumerate(cols(x)): table[row, c] += 1
true = np.bincount(stream, minlength=50_000)
items = np.argsort(-true)[:200].tolist() + rng.integers(0, 50_000, 300).tolist()
err = np.array([min(table[r, c] for r, c in enumerate(cols(x))) - true[x] for x in items])
print(f"Count-Min {d}x{w}: min error {err.min()}, max error {err.max()}, bound eps*N = {eps*len(stream):.0f}")
assert err.min() >= 0 and np.mean(err <= eps * len(stream)) >= 1 - delta - 0.01
```

| Structure | Measured | Theory |
|---|---|---|
| Bloom filter, 5 bits per element, $k=3$ | 0.0907 false positives | 0.0918 |
| Bloom filter, 10 bits per element, $k=7$ | 0.0082 | 0.0082 |
| Count-Min, 5 rows of 1,360, 300,000 clicks | too large by 6 to 47 | at most 600, with probability 0.99 |

The Count-Min sketch is much better here than its guarantee, since the guarantee must hold for every possible distribution.

### HyperLogLog: how many different ones?

How many *different* customers clicked this week? One could keep a set of all customer numbers. For 50 million customers with 8 bytes each, this is 400 MB, for each product and each week. **HyperLogLog** does it with a few kilobytes.

The idea is a game with coins. Suppose people throw a coin until heads comes, and I tell you only the *longest* series of tails among all of them. If the longest is 2, there were probably few people. If it is 20, about a million must have played, since such a series has a probability of $2^{-20}$. A hash function gives each customer such a series: the number of zeros at the beginning of his hash. The same customer always gives the same hash, so coming back does not change the maximum. This is why different customers are counted and not visits.

One maximum alone is a very rough estimate, because a single lucky customer spoils it. So the first bits of the hash choose one of $m$ boxes (**registers**), and each keeps its own maximum of the position of the first 1. With the values $M_1,\dots,M_m$, each box has seen about $2^{M_j}$ customers, up to a constant factor. The averages are taken in a way that does not react strongly to a few large values, the harmonic mean:

```math
\hat n=\alpha_m\thinspace\frac{m^2}{\sum_{j=1}^{m}2^{-M_j}},\qquad\alpha_m\approx\frac{0.7213}{1+1.079/m}\ \text{ for }m\ge128 .
```

The constant $\alpha_m$ corrects the average error of this estimate. The authors (Flajolet and others, 2007) show that the relative standard error is about $1.04/\sqrt m$. With 16,384 boxes of 6 bits, which is 12 KB, this is 0.8 percent, whether there are a million customers or a billion. (When there are fewer customers than about $2.5\thinspace m$, many boxes are empty, and one uses another formula.)

To unite Monday and Tuesday, take the larger value in each box. Customers who came on both days are counted once, which would be impossible with two plain numbers.

```python
import hashlib
import numpy as np
# HyperLogLog with 2**b registers of 6 bits each.
def hll_sketch(items, b=10):
    registers = np.zeros(2 ** b, dtype=int)
    for x in items:
        code = hashlib.blake2b(str(x).encode(), digest_size=8).digest()
        bits = int.from_bytes(code, "big")
        # the first b bits choose the register, the rest gives the run of zeros
        box = bits >> (64 - b)
        rest = bits & ((1 << (64 - b)) - 1)
        rank = (64 - b) - rest.bit_length() + 1
        registers[box] = max(registers[box], rank)
    return registers
def hll_count(registers):
    m = len(registers)
    alpha = 0.7213 / (1 + 1.079 / m)
    return alpha * m * m / np.sum(2.0 ** -registers)
monday = hll_sketch(range(0, 60_000))
tuesday = hll_sketch(range(40_000, 100_000))
both = np.maximum(monday, tuesday)
rows = [("Monday", monday, 60_000), ("Tuesday", tuesday, 60_000),
        ("both days", both, 100_000)]
for name, sketch, truth in rows:
    guess = hll_count(sketch)
    print(f"{name:9s}: true {truth:6d}, estimate {guess:7.0f}, "
          f"error {guess / truth - 1:+.2%}")
errors = []
for trial in range(100):
    sketch = hll_sketch((f"{trial}-{i}" for i in range(20_000)), b=8)
    errors.append(hll_count(sketch) / 20_000 - 1)
print(f"256 registers, 100 trials: spread {np.std(errors):.3f}, "
      f"formula {1.04 / 16:.3f}")
```

| Data | True | Estimate with 1,024 boxes |
|---|---|---|
| Monday | 60,000 | 59,903 |
| Tuesday | 60,000 | 61,047 |
| Both days, 20,000 came twice | 100,000 | 100,103 |

The formula promises 3.3 percent for 1,024 boxes. In 100 repetitions with 256 boxes, the measured scatter was 0.062, and the formula says 0.065. In the shop, one counts in this way the visitors of a product, or the devices of an account, which is a useful feature against fraud.

A warning for machine learning: the errors depend on the amount of data. If a feature from a Count-Min sketch is calculated for the training from a sample of 1 percent and in service from everything, the dirt has a different size, and the model sees a different feature. So use the same structure with the same settings on the same stream in both places.

## Reliability patterns

In a single program, a function either works or fails. In a network there is a third case, and it is the worst: it is *slow*. Whoever waits for something slow becomes slow himself, and so the illness travels upward. The following rules keep it small.

### Timeouts and deadlines

Every call to another machine needs a **timeout**, the longest time that one is willing to wait. How long should it be? Too short, and we give up on answers that were just about to come. Too long, and we wait for the dead. A good start is to look at the measured latencies. If 99.9 percent of the good answers come within 30 ms, then a limit of 30 ms gives up on one healthy call in a thousand.

It is better to think in **deadlines**. The page shall be ready in 200 ms. The ranking service gets the request together with this end point. If 150 ms are already gone when it wants to call the feature store, it must not wait for 100 ms more, because nobody will need the result. So it passes on “50 ms left”. gRPC, for example, has deadlines built in. When the time is over, the service uses what it has: yesterday's popular products, or default values for the missing features. Such a **fallback** must be planned and tested, and one must count how often it is used. Otherwise nobody notices that the clever model has not been asked for three weeks.

### Retries with backoff and jitter

A failed call may succeed at the second attempt, on another replica. If a call fails in 1 of 100 cases at random, then with one repetition both fail in only 1 of 10,000. That is why everybody repeats.

But the failures are often not random. The server is overloaded, and every repetition makes this worse. So one waits before repeating, and each time twice as long: 1, 2, 4, 8 seconds up to a limit. This is **exponential backoff**. If a thousand clients have failed at the same moment, they will also come back at the same moments. Therefore each waits a *random* time between 0 and the calculated one. This is **jitter** again.

```python
import numpy as np
# 1,000 clients fail together at time 0 and retry. How many retries hit the same 100 ms?
retry_g = np.random.default_rng(7013)
def busiest(jitter, tries=4, base=1.0, cap=10.0):
    t = np.zeros(1000)
    calls = []
    for k in range(tries):
        backoff = min(cap, base * 2 ** k)
        t = t + (retry_g.uniform(0, backoff, 1000) if jitter else backoff)
        calls.append(t)
    slots = np.floor(np.concatenate(calls) / 0.1 + 1e-9).astype(int)
    return np.bincount(slots).max()
for jitter in [False, True]:
    print(f"jitter {jitter!s:5s}: at most {busiest(jitter)} calls within 100 ms")
```

Without the random part, all 1,000 clients come back within the same tenth of a second. With it, the busiest tenth of a second has 160 calls.

Next, count the layers. The web page calls the ranking service, this calls the feature service, and this calls the store. If each layer tries three times and the store is down, one click causes $3\cdot3\cdot3=27$ calls at the store. So repeat in *one* layer only. Amazon's engineers recommend the same for their services. And set a **retry budget**: the repetitions may be at most, for example, 10 percent of the normal calls. When single calls fail, this is enough. When everything fails, it prevents the flood.

Finally, only what is idempotent may be repeated without thought. For everything else one needs a key, as with the training job.

### Retry amplification and metastable failure

Retries can do something worse than making an overload larger. They can make it *permanent*. A small model shows how.

Fresh requests arrive with the rate $\lambda$, and the server can handle $\mu$ per second, with $\mu>\lambda$. A client gives up after the time $\tau$ and tries again, up to $r$ times. In the good state, the queue is short, all answers come in time, and the server sees the load $\lambda$. Now imagine a state in which the queue is longer than $\tau$. Then every answer comes too late. Every client gives up and tries again, and each request becomes $1+r$ attempts. The server sees the load $\lambda(1+r)$. And it works hard: it answers questions whose askers have left long ago. If

```math
\lambda< \mu< \lambda(1+r),
```

then both states keep themselves alive. In the good state the load is below the capacity, so the queue stays short. In the bad state the load is above it, so the queue stays long. With $\lambda=800$, $\mu=1{,}000$ and $r=3$, the bad state has a load of 3,200. A short rush of visitors is enough to push the system from the first state into the second. When the rush is over, nothing gets better.

Bronson and others (2021) called this a **metastable failure**. A trigger brings the system into a bad state, and a feedback keeps it there when the trigger has gone. Retries are only one kind of feedback. An empty cache is another: the database is too slow to fill the cache, and it is so slow because the cache is empty. A study of public reports (Huang and others, 2022) describes 22 such failures from 11 organizations.

It is useless to look for the trigger. One must cut the feedback. A **retry budget** limits the load to $\lambda(1+b)$ with, for example, $b=0.1$. If this is less than $\mu$, the bad state cannot survive. If the server gets the deadline with each request, it can **drop expired work**, and then it works only for people who are still there. It can also serve the newest request first when it is overloaded (**LIFO**, last in, first out), because the newest still has a chance. And it can refuse requests at the door when the queue is long.

The program simulates one server with the numbers above. For ten seconds, 1,500 requests per second arrive instead of 800.

```python
import heapq
# Retries and metastable failure. One FIFO server (1,000 requests/s of capacity, exponential service)
# receives fresh requests at 800/s, with a 10-second surge to 1,500/s at t = 20 s. A client gives up after
# 0.5 s and retries immediately, up to r times; the server still processes abandoned requests unless it
# drops those whose deadline has passed. Goodput = requests answered within 0.5 s of their attempt.
ms_rng = np.random.default_rng(7008)
def ms_run(retries, drop_expired=False, budget=None, T=150.0, mu=1000.0, timeout=0.5):
    ev = []; t = 0.0
    while t < T:
        rate = 1500.0 if 20 <= t < 30 else 800.0
        t += ms_rng.exponential(1 / rate); heapq.heappush(ev, (t, 0))
    free = 0.0; good = np.zeros(int(T)); sent = np.zeros(int(T)); fresh = 0; retried = 0
    while ev:
        t, attempt = heapq.heappop(ev)
        if t >= T: continue
        sent[int(t)] += 1
        if attempt == 0: fresh += 1
        start = max(t, free)
        if drop_expired and start - t > timeout:      # deadline already passed: skip the work
            done = None
        else:
            free = start + ms_rng.exponential(1 / mu); done = free
        if done is not None and done - t <= timeout:
            good[int(t)] += 1
        elif attempt < retries and (budget is None or retried < budget * fresh):
            retried += 1; heapq.heappush(ev, (t + timeout, attempt + 1))
    ok = [s for s in range(30, int(T) - 5) if (good[s:s + 5] > 0.9 * 800).all()]
    recovery = f"{ok[0] - 30:3d} s" if ok else "never"
    return good[10:20].mean(), recovery, good[130:150].mean(), sent[130:150].mean()
for name, kw in [("no retries", dict(retries=0)), ("3 retries", dict(retries=3)),
                 ("3 retries, retry budget 10%", dict(retries=3, budget=0.1)),
                 ("3 retries, drop expired work", dict(retries=3, drop_expired=True))]:
    g0, rec, g1, s1 = ms_run(**kw)
    print(f"{name:30s}: goodput before the surge {g0:4.0f}/s; recovery after the surge ends {rec}; "
          f"at 100-120 s after it goodput {g1:4.0f}/s with {s1:5.0f}/s offered")
```

| Clients and server | Recovery after the rush | Useful answers per second, 100 to 120 s later | Load per second at that time |
|---|---|---|---|
| No retries | 23 s | 809 | 809 |
| Up to 3 retries | never | 0 | 3,206 |
| Up to 3 retries, budget of 10 percent | 63 s | 807 | 807 |
| Up to 3 retries, server drops expired work | 12 s | 800 | 800 |

Look at the second row. The rush ended about 110 seconds ago. The load of fresh requests is as it always was, the server is busy all the time, and not one customer gets an answer. An engineer who looks only at “requests per second” and “processor use” would call this server very successful.

We can check the first row by hand. The rush leaves $10\cdot(1500-1000)=5{,}000$ waiting requests. Afterwards, the queue shrinks by $1000-800=200$ per second, so it is gone after 25 seconds, and answers come in time a little earlier, when fewer than 500 are waiting: after 22.5 seconds. The program says 23.

### Circuit breakers

If a service has failed the last twenty times, it is not sensible to ask it a twenty-first time and wait again for the timeout. A **circuit breaker** is a small counter in the client. Normally it is *closed* and lets calls through, like the fuse in a house. When too many calls fail, it *opens*. Now all calls fail at once, without waiting, and the fallback is used. After some time it is *half open* and lets one trial call through. If this succeeds, it closes, and otherwise it stays open.

This helps both sides. The client does not waste time, and the sick service gets rest. It has a disadvantage, which Amazon's engineers also mention. The system now has two ways of behaving, and the second is rarely tested. A breaker that opens because *one* of twenty partitions is ill cuts off the nineteen healthy ones. So use one breaker per partition or per replica.

### Bulkheads and isolation

A ship is divided by walls, so that a hole floods one room and not the whole ship. These walls are called **bulkheads**. Our ranking service has 100 worker threads and calls two services: features and reviews. Normally, a call for reviews takes 20 ms and there are 500 per second. By Little's law (Chapter 69), the number of calls in progress is the rate times the duration, $500\cdot0.02=10$. So 10 threads are busy with reviews. One day the review service needs 2 seconds. Now $500\cdot2=1{,}000$ threads would be needed. After $100/500=0.2$ seconds, all 100 threads hang in calls for reviews. The page shows no recommendations either, although the feature service is healthy.

With a bulkhead, at most 20 threads may be used for reviews. If they are taken, the next call fails at once, and the page appears without reviews. In the same way, a platform protects its teams from each other by giving each a limit (Chapter 99).

### Load shedding and admission control

What if there are simply too many requests? If a server can answer 1,000 per second and 1,500 arrive, somebody will not get an answer. If all are accepted, the queue grows and *all* answers come too late, as we saw. If 500 are refused immediately, 1,000 people are served in the normal time. This is **load shedding**. It should happen as early as possible, before work has been spent, and with a plan: paying orders before recommendations, and recommendations before statistics. **Admission control** makes the same decision at the door, from the length of the queue or the number of requests in progress.

### Health checks and graceful shutdown

The load balancer must know which replicas work. It asks each of them every few seconds. A process can answer “I am alive” long before it is able to work, because the model with its several gigabytes is still being loaded. So there are two questions. “Are you alive?” decides about a restart (**liveness**), and “can you take requests?” decides about traffic (**readiness**: model loaded, caches filled).

Should the readiness check also test the database? If it does and the database fails for a moment, *all* replicas report “not ready”, the balancer takes all out, and a small problem has become a total failure. It is better to check only what this single replica can be guilty of. Many balancers also have an emergency rule: if most of the replicas seem ill, the check is probably wrong, so send traffic to all.

When a replica is to be stopped, it first says “not ready”. Then it waits until the balancers have noticed, finishes the open requests, and ends. This is a **graceful shutdown**. Without it, each new version costs some failed requests.

### Observability

When something is slow, one must find out where. Three kinds of records help. **Metrics** are numbers over time: requests per second, share of errors, latency percentiles. They are cheap and say *that* something is wrong. **Logs** are single events with details, and they say *what* happened. **Distributed traces** follow one request through all services. The first service gives the request a number, everybody passes it on, and at the end one sees a time line: 3 ms gateway, 140 ms features, 9 ms model. They say *where* the time went.

A machine-learning service needs more, since it can give wrong answers quickly and without any error. So one also records the distributions of the features and of the predictions, the share of the fallbacks, and with every answer the versions of the model and the features (Chapter 77).

## Deployment, regions, and disaster recovery

### Who starts the replicas?

Our 143 ranking replicas are not started by hand. Each runs in a **container**, a package that holds the program with everything it needs. An **orchestrator** such as Kubernetes gets the wish “143 copies, each with 4 cores and 8 GB”. It finds machines with enough room, starts the copies, replaces dead ones, and exchanges old versions for new ones step by step. It can also change the number with the load (**horizontal autoscaling**), for example by the use of the processors, the length of the queue or the latency.

For models on accelerators, this works less smoothly. A replica that must load a model of 100 GB at 2 GB per second is ready after 50 seconds at the earliest, plus the time to find a free machine. If the visitors double within 30 seconds, it is too late. So one keeps a reserve, or starts early because the daily rhythm is known. Accelerators are also scarce, and the replicas of one large model must stand close to each other (Chapter 98).

### More than one region

A fire or a wrong command can stop a complete region. Whoever must survive this runs the shop in at least two.

With **active–passive**, one region works and the other waits with a copy of the data. This is easy to understand. But the second region costs money and does nothing, the switching takes minutes, and a region that is never used is usually broken in some small way when it is needed.

With **active–active**, all regions serve customers, each the nearest ones. If one fails, the others take over its customers, and they must have room for them. How much? With two regions, each normally has 5,000 pages per second and must be able to do 10,000, so half of everything is reserve. With three regions, each has 3,333. If one fails, the other two get 5,000 each. So each needs 1.5 times its normal capacity, and the reserve is a third of the whole. More regions make the reserve cheaper. The difficulty is in the data: for each kind one must decide whether a region may write alone, as in the section on several leaders.

Two numbers describe what one wants from the emergency. The **recovery point objective (RPO)** says how much of the last data may be lost, and the **recovery time objective (RTO)** says how long the interruption may be. Suppose the data are copied asynchronously to the second region with a lag of 5 seconds, and there are 200 orders per second. If the first region disappears, up to 1,000 orders are lost, so the RPO is 5 seconds. An RPO of zero needs synchronous copying, and then every order waits for the trip to the other region, 80 ms in our example. For orders this may be right, and for clicks it is not.

A copy in another region does not replace a **backup**. If a faulty program deletes all prices, the deletion is copied faithfully within seconds. Only an older state helps, and only if somebody has tried to restore it.

And do not forget the models. If a release consists of 200 GB of weights and indexes, then the files must already be in all regions before the pointer is changed. At 1 GB per second this takes 200 seconds per region.

### Durability of replication and erasure coding

How does one get to eleven nines? Not by better disks but by arithmetic. We calculate how long a piece of data survives if it is stored on several disks and lost copies are replaced quickly.

First the ways of storing. With three replicas, three disks hold the same data. Two may fail. The price is three times the space. An **erasure code** is more clever. The simplest one has two data pieces and a third that contains their sum: from 5 and 3 we also store 8. If any one of the three is lost, it can be calculated from the other two. This costs 1.5 times the space and survives one failure. A **Reed–Solomon code** RS($k$, $m$) generalizes this. It has $k$ data pieces and $m$ check pieces, and any $k$ of the $k+m$ pieces are enough to get everything back. RS(6, 3) also needs 1.5 times the space and survives *three* failures. The price is work: to rebuild one lost piece, one must read six others.

Now the model. A piece of data lies on $N$ disks, and up to $m$ of them may be lost. So $N=3$, $m=2$ for three replicas, and $N=9$, $m=3$ for RS(6, 3). Each disk fails with the rate $\lambda$, once in four years on average. A lost piece is rebuilt with the rate $\mu$, here within 12 hours on average, one after the other. Let $i$ be the number of pieces that are missing right now. If $i$ are missing, $N-i$ disks can still fail, so $i$ grows by 1 with the rate $(N-i)\lambda$ and falls by 1 with the rate $\mu$. When it reaches $m+1$, the data are lost.

How long does that take on average? Let $t_i$ be the mean remaining time if $i$ pieces are missing. In state $i$, something happens after a mean time of $1/((N-i)\lambda+\mu)$, and then we are in $i+1$ or in $i-1$. This gives one linear equation for each $i$, and a computer solves them exactly.

For understanding, an approximation is better. Repair is much faster than failure: 12 hours against 35,000. So almost always, nothing is missing. A first loss happens with the rate $N\lambda$. It becomes dangerous only if a second disk fails before the repair, and the chance of this is about $(N-1)\lambda/\mu$, the rate of the failure divided by the rate of the repair. Then a third must fail before the second repair, with the chance $(N-2)\lambda/\mu$, and so on, $m$ times. The rate of losing data is the product of all this:

```math
\text{rate}\approx N\lambda\cdot\frac{(N-1)\lambda}{\mu}\cdots\frac{(N-m)\lambda}{\mu},\qquad
\mathrm{MTTDL}\approx\frac{\mu^m}{\lambda^{m+1}\prod_{i=0}^{m}(N-i)} .
```

The **mean time to data loss (MTTDL)** is one divided by this rate. For three replicas, count in hours: $1/\lambda=35{,}040$ and $1/\mu=12$. The time is $35{,}040^3/(12^2\cdot3\cdot2\cdot1)=4.98\cdot10^{10}$ hours, or 5.7 million years.

```python
# Durability as an absorbing Markov chain. A data group of N fragments survives while at most m are lost;
# each surviving fragment fails at rate lam, and one lost fragment is rebuilt at a time at rate mu.
# Expected time to data loss (MTTDL) solves (Q t = -1) on the transient states.
def du_mttdl(N, m, lam, mu):
    Q = np.zeros((m + 1, m + 1))                      # states: 0..m fragments lost
    for i in range(m + 1):
        fail = (N - i) * lam
        Q[i, i] -= fail
        if i + 1 <= m: Q[i, i + 1] += fail           # to state m+1 (loss) otherwise
        if i > 0: Q[i, i - 1] += mu; Q[i, i] -= mu
    return np.linalg.solve(Q, -np.ones(m + 1))[0]
lam = 1 / (4 * 365 * 24.0)                          # a disk fails every four years on average (per hour)
mu = 1 / 12.0                                       # twelve hours to re-replicate one fragment
for name, N, m, overhead in [("3 replicas", 3, 2, 3.0), ("RS(6,3)", 9, 3, 1.5), ("RS(10,4)", 14, 4, 1.4)]:
    t = du_mttdl(N, m, lam, mu)
    approx = mu ** m / (np.prod([N - i for i in range(m + 1)]) * lam ** (m + 1))
    print(f"{name:10s}: storage overhead {overhead:.1f}x, MTTDL {t / 8766:.3g} years (approximation {approx / 8766:.3g}); "
          f"P(loss in a year) for 1e6 groups {1 - np.exp(-1e6 * 8766 / t):.2e}")
```

| Way of storing | Space | Mean time to loss (years) | A loss among a million pieces within a year |
|---|---|---|---|
| 3 replicas | 3.0 times | $5.69\cdot10^6$ | 16 percent |
| RS(6, 3) | 1.5 times | $3.31\cdot10^7$ | 3.0 percent |
| RS(10, 4) | 1.4 times | $1.22\cdot10^9$ | 0.08 percent |

Millions of years sound absurdly safe. But a large store has millions of such pieces, and then the first loss may come within a few years. For the last column, a million independent pieces together have a loss rate that is a million times larger, and the probability of at least one loss in a year is $1-e^{-10^6/\mathrm{MTTDL}}$.

Now we can also read the “eleven nines” from the beginning. For RS(10, 4), one certain piece is lost within a year with the probability $1/(1.22\cdot10^9)=8\cdot10^{-10}$, which is about nine nines. If the repair took 3 hours instead of 12, the mean time would grow by $4^4=256$, the probability would be about $3\cdot10^{-12}$, and we would have eleven.

The formula shows the two levers. Each additional failure that is tolerated multiplies the time by a factor of about $\mu/(N\lambda)$, here around a thousand or several hundred. And with twice as fast a repair, the time grows by $2^m$. That is why large stores spread the pieces of one broken disk over hundreds of others: all of them can then rebuild at the same time.

The weak point of the calculation is, once more, the word “independent”. In truth, disks of the same production series fail together, a rack loses its power, or a program deletes the wrong files. Such common causes are responsible for most of the danger. So the pieces must lie in different racks and zones, and the number of nines is a statement about disks and not about people.

## What this means for machine-learning designs

### The whole shop in one picture

Now we can put the parts together and give a reason for each.

The customer's click arrives through the load balancer at one of about 150 stateless replicas of the ranking service. It has a deadline of 200 ms. The service needs the features of one customer and 200 products. The product features come mostly from a small cache in its own memory that is one second to one minute old. The rest is read, as one combined request per machine, from the key–value store. This has 20 machines in 3 zones, about 1,000 parts and three copies. The features may be some seconds old, so one copy is enough for reading. If a part does not answer within 30 ms, default values are used, and this is counted. The model sorts, and the answer goes out.

What the customer has *seen* and what she has *clicked* goes into a log with 60 partitions and the customer number as the key. This is important, since the events of one customer then stay in order. Three groups read the log. The stream processor counts clicks in windows of ten minutes and writes them into the key–value store. A second job writes the events as columnar files into the lake. A third watches for robots. All three can meet an event twice, so each event has a number from its source.

At night, a batch job builds the training table from a *named* snapshot of the lake. The engineer's job request carries a key, so that it is not started twice. The finished model goes to the object store under a new name that is never used again. After the tests, one single value is changed: the pointer to the live model. It lies in a small store with consensus and is changed only with the current token. Before that, the files have been copied to all regions. All caches of predictions have the model version in their key.

| Data | Promise that we need | Where it lives |
|---|---|---|
| Features for serving | Some seconds old is fine | Key–value store, 3 copies, cache in front |
| Events | Never lost once confirmed, order per customer | Partitioned log, then columnar files |
| Job requests | At most one job per key | Relational database, unique key, outbox |
| Pointer to the live model | One value for all, old writers refused | Consensus store, token |
| Orders and stock | Never sell twice | Relational database, transaction |
| Permissions, deletion requests | Effective at once | Consistent store, checked at the moment of use |

And then go through the accidents. A ranking replica dies: the balancer notices, and the client repeats once within its budget. A feature machine dies: other copies answer. A whole zone fails: two copies of everything remain, and the ranking replicas in the other two zones must bear 1.5 times their load. The stream processor crashes: it starts again from its last snapshot. The nightly job is delayed by three hours: the old model continues, because nothing has touched the pointer. The rush of visitors after a television show: the budget for retries and the refusal at the door keep the service in its good state. A good design answer consists of such sentences more than of boxes.

### Research on consistency and failure

Four lines of newer work are useful for interviews.

The first is about *measuring* consistency instead of only naming it. Probabilistically bounded staleness (Bailis and others, 2012) turns “eventually” into a number, as we have calculated. Invariant confluence (Bailis and others, 2014) says exactly for which rules one can do without coordination. In the authors' prototype, avoiding unnecessary coordination gave 25 times the previous best result of a well-known order-entry benchmark on 200 servers.

The second is about *cheap reading* from consensus systems. LeaseGuard (2025) gives a precise lease for Raft that needs no trip through the network for a read, and lets a new leader answer most reads at once. Bodega (OSDI 2026) lets chosen replicas in any place answer linearizable reads locally, even while others write. Its key is that all replicas agree, by leases, on *who* may answer in this way.

The third moves the log onto *object storage*. Such stores are already replicated over zones, cheap and nearly unlimited, so why should every log do its own replication? The difficulty is the order and the many small pieces of metadata. Conflux (OSDI 2026), used by the company Confluent, separates the two tasks. A simple layer on top of cloud storage gives durability, and another gives the order.

The fourth is *metastable failure*. After the description by Bronson and others (2021) and the collection of cases by Huang and others (2022), the models became mathematical. Habibi and others (2023) use queues to predict such failures in replicated stores. Alvaro and others (2025) build Markov chains and derive the time to recovery from their eigenvalues. Farahbakhsh and others (2026) see the origin in circles of interaction between parts that are each stable alone, and they point out that not every such failure is an overload. A study of 200 open-source projects in Python (2026) found logic for retries in only about a tenth of them. Of 113 settings that were checked by hand there, exactly one used a random delay. So the old advice about jitter is still worth giving.

## Implementation laboratory

### A small replicated store

At the end we build the core of a store in the style of Dynamo in about 75 lines. It uses almost everything from this chapter: a ring with virtual nodes, three copies on the next three different machines, $w=r=2$, versions, notes for absent machines, and repair while reading. All machines live in one process, so the network is only pretended. What we want to see is the logic.

Before you read the output, try to answer a question. Two of the three homes of a key are down, and a write reaches only one machine. The client gets “failed”. Is the write gone?

```python
import hashlib
from bisect import bisect
# A replicated key-value store in one file: a ring with virtual nodes, N = 3 copies,
# W = R = 2, versions, hints for machines that are down, and repair during reads.
def spot(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
class MiniStore:
    def __init__(self, machines, copies=3, w=2, r=2, points=50):
        self.copies, self.w, self.r = copies, w, r
        self.ring = sorted((spot(f"{m}/{v}"), m)
                           for m in machines for v in range(points))
        self.disk = {m: {} for m in machines}
        self.hints = {m: [] for m in machines}
        self.down = set()
    def homes(self, key):
        # walk clockwise and collect different machines
        found = []
        i = bisect(self.ring, (spot(key), ""))
        while len(found) < self.copies:
            machine = self.ring[i % len(self.ring)][1]
            if machine not in found:
                found.append(machine)
            i += 1
        return found
    def keep(self, machine, key, new):
        # the higher version wins
        old = self.disk[machine].get(key, (0, ""))
        self.disk[machine][key] = max(old, new)
    def put(self, key, value, version):
        homes = self.homes(key)
        alive = [m for m in homes if m not in self.down]
        for m in alive:
            self.keep(m, key, (version, value))
        if len(alive) < self.w:
            return f"failed ({len(alive)} of {self.w} confirmations)"
        for m in homes:
            if m in self.down:
                # the first living home keeps a note for the missing one
                self.hints[alive[0]].append((m, key, version, value))
        return "ok"
    def get(self, key, only=None):
        asked = [m for m in only or self.homes(key) if m not in self.down][:self.r]
        if len(asked) < self.r:
            return "failed"
        answers = {m: self.disk[m].get(key, (0, "")) for m in asked}
        newest = max(answers.values())
        for m in asked:
            # read repair
            self.disk[m][key] = newest
        return newest
    def back(self, machine, deliver_hints=True):
        self.down.discard(machine)
        for notes in self.hints.values():
            for note in [x for x in notes if x[0] == machine]:
                if deliver_hints:
                    self.keep(machine, note[1], (note[2], note[3]))
                notes.remove(note)
store = MiniStore([f"m{i}" for i in range(6)])
a, b, c = store.homes("user:17")
print("homes of user:17:", a, b, c)
print("write 1:", store.put("user:17", "likes tents", 1))
store.down = {c}
print(f"{c} is down, write 2:", store.put("user:17", "likes boats", 2))
store.back(c, deliver_hints=False)
print(f"{c} returns without its notes and has", store.disk[c]["user:17"])
print(f"a read of {b} and {c} gives", store.get("user:17", only=[b, c]))
print(f"after the read, {c} has", store.disk[c]["user:17"])
store.down = {a, b}
print(f"{a} and {b} are down, write 3:", store.put("user:17", "likes ropes", 3))
print("read:", store.get("user:17"))
store.down = set()
print("both return. A read of the first two:", store.get("user:17", only=[a, b]))
print("a read of the last two:", store.get("user:17", only=[b, c]))
```

Follow the output. While m5 is down, the second write is still accepted, because two confirmations are enough. We let m5 come back without its notes, as if the machine with the notes had also lost them. It has the old value. The next read asks m4 and m5, sees both versions, returns the newer one, and repairs m5 in passing.

Then m1 and m4 are down, and the third write reaches only m5. The client hears “failed”, and reading fails as well. When both return, a read of the first two homes gives “likes boats”. Another read, which includes m5, gives “likes ropes”, the value whose write had *failed*. So “failed” does not mean “did not happen”. It means “not confirmed”. The write remained on one machine, and the next read that touched it spread it to others. A client that receives an error from a quorum store is in the same situation as our engineer with her training job: she does not know. She must read again, or repeat the write with the same version.

What is missing for a real store? Durable disks, a real network with timeouts, a rule for who assigns the version (two clients could use the same number, and here the alphabet would decide between them), the comparison with Merkle trees in the background, and the moving of parts when a machine is added. Each is a good exercise.

You can change some things and see what happens. Set `w=1` and find a sequence of steps after which a read misses a confirmed write. Set `points=1` and count how many keys each machine owns. Deliver the notes in `back` and check that the read repair has nothing left to do.

## Interview questions with model answers

**“How would you store online features for a ranking model?”** In a key–value store, divided by customer or product number, with three copies in three zones. Each request reads many keys at once, one combined call per machine. A stream processor writes the fresh features and a batch job the long-term ones. Old values by some seconds are fine, so I read from the nearest copy. Popular products go into a cache inside each process. Every read has a timeout and default values, and I count how often they are used.

**“Explain consistent hashing and why virtual nodes are used.”** Machines and keys get places on a circle, and a key belongs to the next machine clockwise. A new machine takes over only about $1/(n+1)$ of the keys, while with the remainder of a division nearly all keys would move. With one point per machine, the arcs are very unequal: the largest of 20 is about 3.6 times the average. With 100 points each, the scatter is about 10 percent, and the load of a dead machine is spread over many others.

**“What does $R+W>N$ guarantee?”** Every group that is read shares at least one replica with every group that was written, so the reader meets the last *confirmed* write. It is no linearizability. While a write is on its way, one reader can see it and a later one not. And with sloppy quorums, the write may lie on machines that nobody asks.

**“Your consumer processes Kafka messages and writes to a database. How do you avoid double counting?”** The delivery is at least once, so I make the effect repeatable. Either the event has a unique number from its source, and I insert it in the same transaction that changes the total. Or I store the offset in that transaction and start from there after a crash. Messages that fail again and again go into a dead-letter queue, and I watch the lag.

**“When is eventual consistency acceptable in an ML system?”** When an old value changes the decision only a little: counters, popularity, vectors, stored predictions. Not for permissions, budgets, stock, deletion requests, idempotency keys and the pointer to the live model. There, an old value causes something that cannot be taken back.

**“How do you prevent a cache stampede?”** Only the first request calculates and the others wait for it. I renew popular entries before they end, serve the old value in the meantime, and add a random time to every TTL.

**“Implement a cache with a fixed size, and then explain the CAP theorem for it if it has replicas.”** *(Reported: Apple, PracHub, 2026, in our wording.)* For LRU, I combine a hash table and a doubly linked list, so that reading, moving to the front and removing the last need constant time. With replicas: if the connection between them breaks, a replica can either answer with a value that may be old, or refuse. It cannot do better, because it does not know what the other side has written. For a cache, I choose the answer and limit the age with a TTL.

**“Compare Paxos and Raft.”** *(Reported: Uber, PracHub, 2025, in our wording.)* Both let a majority agree on a list of commands, with a leader and with numbered periods of office. The main difference is the election. In Raft, only a machine with an up-to-date log can win, so nothing needs to be fetched afterwards. In Paxos, anybody can win and then collects what is missing. For a new service I would use an existing Raft implementation, since it is described completely and easier to debug.

**“Is a queue with exactly-once delivery possible?”** Not as delivery. If the confirmation gets lost, the sender must either repeat or give up. Exactly-once *effects* are possible: repeat until it is confirmed, and let the receiver recognize repetitions, in the same transaction as the effect.

**“B-tree or LSM tree?”** B-tree if reading dominates and I need ranges with predictable times. LSM tree if there are very many writes, because it writes in long pieces. The price is that the data are rewritten in the background and that a read may touch several files. Bloom filters help for single keys, not for ranges.

## Hard interview questions with worked answers

**Q1 (partitioning). “User events are written to a log partitioned by user ID and consumed by a feature job. One partition's lag grows without bound while others are fine. Diagnose and fix.”** One partition is read by one consumer, so more consumers do not help. I first compare the arrivals per partition. If this one gets many more events, some key is hot: a robot, a test account, a missing user number that all share, or a very active real account. A Count-Min sketch over the partition shows which. If the arrivals are normal, the consumer is slow: a sick machine, or a broken message that is tried again and again. Then I move the partition or put the message aside. For a hot key, I filter robots and missing numbers at the source. For a real account, I split the key with random numbers if I only need sums, and add the parts later. If the order matters, splitting is not allowed. Then this account gets its own path, or the events carry running numbers and are sorted again later. At the end I calculate how long the catching up will take.

**Q2 (consistency). “An enterprise assistant retrieves documents from an index replicated across regions. A user's access to a document is revoked. How do you ensure the assistant stops showing it immediately?”** The search index will always be a little behind, so it must not decide about rights. I let it only propose documents. Before any text goes to the model, I ask a consistent permission service whether this user may see each of them. If the service does not answer, the document is left out. Stored answers are a second leak, so the cache key contains the user or his group and a version of the rights that changes with every revocation. The revocation is also sent to the index, but this is only for tidiness. An answer that is already on the screen cannot be taken back, and I would say so (Chapter 88).

**Q3 (delivery semantics). “A training pipeline counts purchases per item from an at-least-once event stream and the counts are 3% higher than the finance system's. Explain and fix.”** I suspect double deliveries, since a loss would make the numbers smaller. Producers send again after a lost confirmation, and consumers read again after a crash. To check, I count events with equal numbers. If there is no number from the source, I look for equal customer, product and time. Other causes are possible, and I test them too: cancelled orders that finance subtracts, another time zone for the end of the day, or test orders. The repair is a unique number that is given at the *purchase* and not by the sender at each attempt, and a counter that stores it in the same transaction. Then I calculate the affected days again from the log and compare with finance every day, with an alarm.

**Q4 (coordination). “Two instances of a model-publication job run concurrently after a failover, and an older checkpoint overwrites the newer one in production. Prevent this.”** The old job was paused and still believed that it had the lease. No check inside the job closes this gap, because it can be paused after the check. Each owner gets a growing number, and the store with the pointer accepts a change only with the current number, in one atomic step. If the store has no such numbers, a conditional write (“only if the pointer is still what I have read”) is a good substitute, since the old job has read an older value. The files themselves are never overwritten. Each version has its own name. I also write down which job with which number has published what.

**Q5 (linearizability). “Our feature store uses three replicas with W=2 and R=2. A colleague says that makes reads strongly consistent. Is that right?”** Not quite. It guarantees that a reader meets the last confirmed write. But suppose a write has reached only replica 0 so far. Reader A asks 0 and 1 and returns the new value. After that, reader B asks 1 and 2 and returns the old one. No single copy would behave like that. To cure it, reader A must first write the new value to two replicas (ABD), or all goes through a leader with a replicated log. In addition, two writers may choose the same version, and sloppy quorums break the overlap. For features I would leave it as it is, because the second trip costs time and the harm is small. For permissions or the live pointer I would use another store.

**Q6 (metastability). “After a ten-minute database brownout, our ranking service stayed at zero goodput for an hour even though the database recovered. Explain and fix.”** (A brownout is a time of reduced power.) This is a metastable failure. During the ten minutes, requests waited longer than the timeout, the clients repeated, and the load became several times larger. Since then the servers have been working on questions whose askers are gone, and the repetitions keep the queue full. First aid: reduce the traffic strongly or empty the queues, and then let the load rise slowly. As a cure I cut the feedback. Clients get a retry budget with waiting and jitter, only one layer repeats, the deadline travels with the request, and the server throws away what is too old and refuses new work when the queue is long. An empty cache may have the same effect, so I look at that, too. Then I test it: slow the database down for ten minutes in the test environment and see whether the service comes back alone.

**Q7 (cache at scale). “Your LRU cache runs on one machine. Make it a distributed cache for a million requests per second.”** *(Reported: DoorDash, PracHub, 2025, in our wording.)* I calculate first. If a machine handles 200,000 requests per second and shall be at most 60 percent busy, I need $10^6/120{,}000=8.3$, so 9 machines, and 12 in three zones to survive one of them. ($12\cdot\frac23=8$ remain, each with 125,000, which is acceptable for a short time.) The keys are divided by consistent hashing with virtual nodes, in a library in the client, which saves one step. A new machine starts empty and gets its keys one after the other. A dead one is found by missing signs of life, and its keys go to many others. Losing entries is allowed, so I write one additional copy at most, without waiting for it. Hot keys get a tiny cache in each client. Misses for the same key are joined. Every entry has a TTL with jitter. I watch the hit rate, the 99th percentile and the load per machine, and I test what the database does if a third of the cache disappears.

**Q8 (databases). “You are on call. The replicas of a distributed database show different versions of the same rows, and some writes are missing. What do you do?”** *(Reported: Google, PracHub, 2025, in our wording.)* First I limit the damage: critical reads go to the leader, automatic repairs and the deletion of old logs are stopped, and nobody restarts machines before a copy of the evidence exists. Then I ask what kind of system it is. With a leader: do two machines believe that they lead? Compare terms and positions in the log. Is it only lag? Then the versions will agree soon, and nothing is lost. Was there a failover with asynchronous copying? Then the last writes of the old leader are missing on the new one. Without a leader: which $r$ and $w$ do the clients really use, do the clocks differ (then last-writer-wins has thrown away writes), and is the background repair running? I take one damaged key and follow it through all logs with times. For the repair, I collect the lost writes from the old leader or from the events and write them again with new versions. Afterwards: tokens against old leaders, an alarm on lag and clock error, and a job that compares the copies regularly.

**Q9 (queue). “Build a queue in which every task is delivered at least once, with timeouts, retries and a dead-letter queue. A worker reports success after its time has run out. What do you do?”** *(Reported: OpenAI, PracHub, 2026, in our wording.)* Each task has a state: waiting, reserved, done or dead. A reservation gets an end time and a *new number*. A heap with the end times tells me quickly which reservations have run out. Entries in the heap that belong to an old number are ignored. When a reservation runs out or the worker reports a failure, I count the attempt and put the task back, or into the dead-letter queue after the last one. The late worker reports success with the old number. If the task is meanwhile reserved by somebody else, I refuse the report, because otherwise it would end the reservation of the second worker. The work may then be done twice, which “at least once” allows, so the tasks must be repeatable. To survive a restart, each change of state is written to a log before it is confirmed.

**Q10 (store from the bottom). “Design a key–value store, beginning with one machine and ending with replication.”** *(Reported: NVIDIA, PracHub, 2026, and similar questions at LinkedIn and Microsoft, in our wording.)* I ask for sizes, the share of writes, ranges, and what a reader may see. On one machine: a write-ahead log, a sorted table in memory, sorted files, compaction, a Bloom filter per file, and tombstones for deletions. The write is confirmed after the log is on the disk, and several writes share one flush. Then I divide the keys into many more parts than machines, by hash, or by range if ranges are needed. Each part has three copies in three zones. If “read after write” is required, each part gets a leader and a small Raft group. A write costs one trip to the faster follower. If availability is more important, I take quorums with $n=3$ and $w=r=2$ and explain how conflicts are solved. Then I go through the accidents: a crash during the compaction (the old files are deleted only after the new one is complete), a dead machine, a new machine, a hot key. A tombstone must live longer than the longest absence of a replica. Otherwise the returning replica brings deleted data back.

**Q11 (deadlines). “A page calls five services in parallel and has 200 ms. One of them is slow in 2 percent of the calls. How do you keep the page fast?”** If the five are independent and each is slow in 2 percent, then $1-0.98^5=9.6$ percent of the pages would be slow. Here only one is slow, so it is 2 percent, which still ruins the 99th percentile. I pass on the deadline and give the service a limit of, say, 100 ms. If it is optional, the page appears without it. If it is necessary, I send a second request to another replica when the first has not answered after the time that 95 percent need. This costs about 5 percent more load, and I stop it when the service is overloaded (Chapter 69 calculates this). Its own pool of threads prevents it from blocking the other four. And I look for the reason of the slowness, because all this only hides it.

## Exercises

**Exercise 70.1.** Size a Bloom filter for one billion URLs with a 0.1% false-positive rate.

*Solution.* From $\varepsilon=0.6185^{m/n}$ we get $m/n=\ln(0.001)/\ln(0.6185)=14.4$ bits per URL. For a billion, this is $1.44\cdot10^{10}$ bits, or 1.8 GB. The number of functions is $14.4\cdot\ln2=10$. The length of the URLs plays no role.

**Exercise 70.2.** A cache in front of a 40 ms database has 0.5 ms latency. What hit rate gives an average latency of 5 ms? By how much does it reduce database load?

*Solution.* We need $0.5h+40(1-h)=5$, so $39.5h=35$ and $h=0.886$. The database gets 11.4 percent of the requests, a factor of 8.8 less.

**Exercise 70.3.** A Raft cluster must tolerate two simultaneous node failures. How many nodes are needed, and how many must acknowledge each committed entry?

*Solution.* $2\cdot2+1=5$ nodes. An entry must be stored on 3 of them, where the leader counts as one.

**Exercise 70.4.** Under a Zipf distribution with $s=1$ over $10^7$ items, estimate the hit rate of a cache holding the top $10^5$ items.

*Solution.* $(\ln10^5+0.577)/(\ln10^7+0.577)=12.09/16.70=0.72$.

**Exercise 70.5.** Three service layers each retry failed calls twice (three attempts in total). The leaf service starts failing every call. How many leaf calls does one user request generate?

*Solution.* $3\cdot3\cdot3=27$. If only one layer repeats, there are 3. A retry budget limits the sum over all requests.

**Exercise 70.6.** Design the storage for a model registry. Which data needs strong consistency?

*Solution.* The files (weights, tokenizer, configuration) go into an object store under names that are never used twice, for example a fingerprint of the content. The descriptions (version, training data, test results, who has approved) go into a relational database. A version may be marked as “complete” only after all files have been written and checked. The pointer “version 8 is live in region Europe” needs strong consistency and is changed only by a conditional write or with a token. Every change is noted in a list that nobody can edit, so that one can go back.

**Exercise 70.7.** A five-node Raft cluster is placed with three nodes in zone A and two in zone B. Which single zone failure stops the cluster, and how would you place it instead?

*Solution.* If zone A fails, two of five remain, which is no majority, and the cluster stands still. If B fails, three remain, and it continues. With three zones and the placement 2, 2, 1, at least three nodes remain after the failure of any zone.

**Exercise 70.8.** A write has just been acknowledged by one of five replicas, and the other four have yet to receive it. A read contacts two distinct replicas chosen uniformly at random. What is the probability it misses the new copy? How many replicas must it contact to guarantee an intersection with the acknowledging set?

*Solution.* There are 10 pairs, and 6 of them come from the four old replicas, so the probability is 0.6. (Or: the first is old with probability $4/5$ and the second with $3/4$.) To be certain, it must ask all five, since $r+1>5$. And even then it needs version numbers to know which answer is the newest, and nothing is promised about writes that are still on their way.

### More practice, from easy to hard

The following questions, numbers and solutions are ours.

**Exercise 70.9 (easy).** Which of these operations are idempotent: “set the status to paid”, “add 5 to the stock”, “delete order 7”, “append a line to the file”, “take the maximum of the old value and 9”?

*Solution.* Setting, deleting and the maximum. After a second “delete order 7”, the order is still gone. (The answer to the client may differ, “not found” instead of “deleted”, but the state is the same.) Adding and appending are not.

**Exercise 70.10 (easy).** One machine is available 99.5 percent of the time. How often are two independent ones both unavailable? How often is a chain of six such machines available, if all are needed?

*Solution.* $0.005^2=0.000025$, about 13 minutes per year. The chain: $0.995^6=0.970$, so it is down for 11 days per year.

**Exercise 70.11 (easy).** On a circle from 0 to 99, the machines are at 5, 30 and 70. Who owns the keys 4, 29, 31, 70 and 95? What changes if a machine at 50 is added?

*Solution.* Key 4 belongs to the machine at 5, and 29 to the one at 30. The keys 31 and 70 belong to the one at 70 (we count a hit on the point itself as belonging to it). Key 95 goes over the top to 5. With the new machine at 50, only the keys from 31 to 50 move, so here only key 31.

**Exercise 70.12 (easy).** Give all pairs $(w,r)$ for $n=5$ with $r+w>n$ that survive two failures for both reading and writing.

*Solution.* Surviving two failures needs $w\le3$ and $r\le3$. With $r+w\ge6$, only $w=r=3$ remains.

**Exercise 70.13 (easy).** A customer changes her password on the website and cannot log in with it one second later. After ten seconds it works. What happened, and how do you repair it?

*Solution.* The change went to the leader, and the login read from a follower that was behind. For passwords, read from the leader, or send the position of the write along and use only a follower that has reached it. The old password must also stop working at once, so this is a security question as well.

**Exercise 70.14 (easy).** A topic has 12 partitions, and a consumer group has 15 members. How many work? One consumer handles 2,000 messages per second. Up to which rate does the group keep up?

*Solution.* 12 work, and 3 are idle (they are a reserve). $12\cdot2{,}000=24{,}000$ messages per second, if the keys are evenly spread. With one hot partition it is less.

**Exercise 70.15 (easy).** A table of 200 columns and 50 million rows has 4 bytes per value. A training needs 10 columns. How much is read by rows and by columns? How long does it take at 2 GB per second?

*Solution.* By rows, $200\cdot50\cdot10^6\cdot4=40$ GB in 20 seconds. By columns, a twentieth, 2 GB in 1 second.

**Exercise 70.16 (easy).** A colleague proposes to let a cache with a TTL of 24 hours hold the rights of the users. What do you say?

*Solution.* A right that is withdrawn would work for up to a day. Give it a very short TTL, or delete the entry at the withdrawal, or put a version into the key. For dangerous actions, ask the source directly.

**Exercise 70.17 (easy).** Which kind of store do you choose for (a) the click history of 50 million customers with “the last 100 of customer 17”, (b) invoices, (c) pictures of products, (d) the number of open requests per server, once per second?

*Solution.* (a) A wide-column store with the customer and the time as the key. (b) A relational database. (c) An object store with a CDN in front. (d) A time-series database.

**Exercise 70.18 (medium).** An LSM tree has 4 GB of memory for new data and 4 TB of data in total, with $T=10$. How many levels are there? How often is a byte written with levelled merging, using $(T+1)/2$ per level? The users write 20 MB per second. What must the disk write?

*Solution.* $N/B=1{,}000$, so three levels. $3\cdot5.5=16.5$ times, so 330 MB per second, plus the log with another 20. If each level costs up to $T$, it would be 600. With tiered merging it is about 60 MB per second, but a read has to consider up to 30 files.

**Exercise 70.19 (medium).** Three replicas count likes with vectors. Their states are $(5,2,0)$, $(3,4,1)$ and $(5,0,2)$. What is the merged state and the total? Could replica 1 have been at $(6,\cdot,\cdot)$ at some time?

*Solution.* $(5,4,2)$, so 11 likes. No. Replica 1 is the only one that increases the first number. Its own entry is therefore always the largest, and nobody knows more than 5.

**Exercise 70.20 (medium).** Which of the following orders of events are allowed for a linearizable register with the initial value 0? (a) Write 1 from time 0 to 5, a read from 1 to 2 returns 0, a read from 3 to 4 returns 1. (b) Write 1 from 0 to 2, a read from 3 to 4 returns 0. (c) Write 1 from 0 to 5, write 2 from 1 to 6, a read from 7 to 8 returns 1, a read from 9 to 10 returns 1.

*Solution.* (a) Allowed: first read, write, second read. (b) Not allowed, because the write had ended before the read began. (c) Allowed: write 2, write 1, then both reads. The two writes overlap, so their order is free.

**Exercise 70.21 (medium).** Machine A has the events a1, a2 (sends m), a3. Machine B has b1, b2 (receives m), b3. Give the vector clocks of all six. Which events are concurrent with a3?

*Solution.* a1 (1, 0), a2 (2, 0), a3 (3, 0), b1 (0, 1), b2 (2, 2), b3 (2, 3). Concurrent with a3 are b1, b2 and b3, since B never heard of a3 and A heard nothing from B.

**Exercise 70.22 (medium).** The clocks of two machines differ by 20 ms. Each writes the same key 5 times per second at random moments, and the last writer wins. How large is the share of lost writes? How many per day?

*Solution.* $\lambda\delta=5\cdot0.02=0.1$, and $\frac12(1-e^{-0.1})=0.0476$. Of $10\cdot86{,}400=864{,}000$ writes per day, about 41,000 are lost.

**Exercise 70.23 (medium).** A queue receives 3,000 messages per second for 20 minutes, and 1,500 per second otherwise. The consumers handle 2,000 per second. How large does the lag become, how long does the last message wait, and when has the queue caught up?

*Solution.* The lag grows by 1,000 per second to $1.2$ million. The last one waits $1.2\cdot10^6/2{,}000=600$ seconds. Then it shrinks by 500 per second, so after $2{,}400$ seconds, 40 minutes, it is gone.

**Exercise 70.24 (medium).** A cache is asked for one entry 800 times per second. A calculation takes 250 ms. The TTL is 60 seconds. How many calculations does an expiry cause without protection, and which share of the time does the database work on them with request coalescing?

*Solution.* About $800\cdot0.25=200$ at the same time. With coalescing it is one per 60 seconds, so $0.25/60=0.4$ percent.

**Exercise 70.25 (medium).** A service has 200 threads and calls a payment service 400 times per second, normally for 50 ms. How many threads does this need? The payment service slows down to 3 seconds. After which time are all threads blocked, and which timeout keeps it at 80 threads?

*Solution.* $400\cdot0.05=20$ threads. With 3 seconds, 1,200 would be needed, so the 200 are blocked after $200/400=0.5$ seconds. For 80 threads, the duration must be at most $80/400=0.2$ seconds. A limit of 80 threads for this call gives the same protection without cutting off slow but successful payments.

**Exercise 70.26 (medium).** Clicks have the event times 10:00:05, 10:00:40, 10:01:10, 10:00:55 and 10:01:30, in the order of their arrival. The watermark is the largest event time seen minus 20 seconds, and windows last one minute. When does the window from 10:00 to 10:01 close, and which clicks does it contain? What changes with 5 seconds?

*Solution.* After the click of 10:01:10, the watermark is 10:00:50, so the window is still open, and 10:00:55 gets in. With the click of 10:01:30, the watermark becomes 10:01:10, and the window closes with three clicks. With 5 seconds, the watermark reaches 10:01:05 already at the third arrival. The window closes with two clicks, and 10:00:55 is late.

**Exercise 70.27 (medium).** Data are stored with RS(4, 2). How much space is needed, and how many failures are survived? Compute the approximate mean time to data loss if a disk fails every 4 years and the rebuilding takes 12 hours.

*Solution.* 1.5 times the space, and two failures. $N=6$, $m=2$: the product is $6\cdot5\cdot4=120$ instead of 6 for three replicas. So the time is 20 times shorter, $5.7\cdot10^6/20=2.8\cdot10^5$ years, at half the space.

**Exercise 70.28 (medium).** You have 6 machines for a consensus group. Is it better to use 5 or 6? What if somebody proposes 2?

*Solution.* Six need a majority of 4 and survive two failures, exactly as many as five. The sixth only adds work and one more machine that can fail. So take 5. Two need both for a majority, so the failure of either stops everything. This is worse than one machine.

**Exercise 70.29 (hard).** Prove that a write quorum of $w$ alone needs $2w>n$ if two writers must never both succeed with the same version number for different values. Give the smallest $w$ and $r$ for $n=5$ that also give overlap for reading.

*Solution.* Suppose a replica accepts each version number only once. If $2w>n$, two groups of size $w$ share a replica, which accepts only one of the two, so not both writers can get $w$ confirmations. If $2w\le n$, the two groups can be disjoint, and both succeed. For $n=5$: $w=3$ and, from $r+3>5$, $r=3$.

**Exercise 70.30 (hard).** A lock service gives leases of 10 seconds. The clocks may run up to 1 percent faster or slower than the true time. For how long, by its own clock, may a worker safely believe that it holds the lease? Does this make tokens unnecessary?

*Solution.* The service may be fast and end the lease after $10/1.01=9.90$ true seconds. The worker's clock may be slow and shows only $0.99\cdot9.90=9.80$ seconds by then. Also, the worker must count from the moment when it *asked*, since the answer took time. So at most 9.8 seconds from the request. Tokens are still necessary. The worker can be paused directly after looking at its clock, and its message can be under way for a long time.

**Exercise 70.31 (hard).** A server has a capacity of 1,000 requests per second. The clients repeat up to twice. Up to which fresh load is a metastable failure impossible in the simple model? How large may the load be with a retry budget of 20 percent? What does the first number mean for the planning?

*Solution.* The bad state needs $3\lambda>1{,}000$, so it is impossible for $\lambda\le333$. With the budget, $1.2\lambda\le1{,}000$, so $\lambda\le833$. Without a budget one would have to leave two thirds of the machines unused to be safe. A few lines of code replace them.

**Exercise 70.32 (hard).** A saga reserves a seat, takes the money and sends the ticket. The program that leads the saga crashes after the payment was made and before this was written down. After the restart it does not know whether the money was taken. Describe the necessary parts so that nothing goes wrong.

*Solution.* Before each step, write down “I am about to do step 2 with key K”. After the restart, the program finds this note without a result and calls the payment service again *with the same key*. The service returns the result of the first attempt instead of taking the money twice. If the service knows no keys, ask it for payments with our order number before repeating. If the payment has failed for good, run the compensation of step 1, also with a key. The ticket is sent last, because it cannot be taken back.

**Exercise 70.33 (hard).** In the small store of the laboratory, a client writes version 3 and gets “failed”, although one machine has stored it. A second client reads version 2 from the other two machines, calculates something new, and writes it as version 3. What can happen, and how do real systems avoid it?

*Solution.* Now two different values have the number 3. In our store the larger text wins, so the confirmed write of the second client can disappear behind the failed one of the first. One needs unique versions, for example a pair of counter and client name, and the second client must read from a quorum and take a number above everything that it has *seen*. That still leaves two versions $(3,\text{Anna})$ and $(3,\text{Bob})$, and one of them loses silently. With vector clocks, the store recognizes them as concurrent and keeps both. With consensus, there is only one order from the beginning.

**Exercise 70.34 (hard).** Derive the expected number of machines that a key visits in jump hashing until there are $n$ machines, and calculate it for $n=1{,}000$.

*Solution.* When machine number $i$ is added, the key jumps with probability $1/i$. The expected number of jumps is $\frac12+\frac13+\dots+\frac1n=H_n-1$. For 1,000 this is $7.49-1=6.49$. So the loop in the program runs about $H_n=7.5$ times, including its first round, which places the key on machine 0.

### Check the small calculations of this chapter

The next program repeats the calculations that were done by hand in the text and in the exercises.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from math import comb, exp, log
def near(x, y, tol=0.005):
    # relative comparison of a number or of a list
    return np.allclose(x, y, rtol=tol, atol=1e-12)
def harmonic(n):
    return sum(1 / i for i in range(1, n + 1))
year = 365 * 24
# One machine and many.
assert near([50e6 * 2e3 / 1e9, 0.01 * 365, 1e-4 * year * 60], [100, 3.65, 53], 0.01)
assert near([0.999 ** 20, 10 / 0.3, 10_000 / 70], [0.980, 33.3, 143])
# Storage engines.
assert 500 ** 2 == 250_000 and 500 ** 3 == 125_000_000 and near(500 ** 4, 62e9, 0.01)
assert sum(range(1, 11)) == 55 and near([log(1000, 10), 1 + 30 * 0.01], [3, 1.3])
assert 100e6 * 50 * 8 / 1e9 == 40 and near(40 * 4 / 50, 3.2) and 4096 // 100 == 40
# Partitioning: remainders, circle, arcs, bounded loads, moving a part.
assert [k % 4 for k in (22, 23, 24, 25)] == [2, 3, 0, 1]
assert [k % 5 for k in (22, 23, 24, 25)] == [2, 3, 4, 0]
assert near([harmonic(20), 1 / 21, 20 / 21], [3.60, 0.0476, 0.952])
assert near([1 / math.sqrt(v) for v in (100, 400, 500)], [0.1, 0.05, 0.0447])
assert math.ceil(1.25 * 100 / 20) == 7 and 100e9 / 200e6 == 500
# Replication: lag, failover, Merkle tree, quorums.
late1, late2 = exp(-50 / 80), exp(-100 / 80)
assert near([late1, late1 ** 2, (1 - late1) * late2 / 2], [0.535, 0.286, 0.067], 0.01)
assert near(100 * 10 / (30 * 86_400), 0.0004, 0.05) and 1 + 2 + 4 * 15 == 63
assert near([comb(2, 1) / comb(3, 1), comb(3, 2) / comb(5, 2), (2 / 3) ** 3],
            [0.667, 0.3, 0.296])
# Consensus: placement of five machines, exact values with p = 0.01 and z = 0.001.
def no_majority(layout, p=0.01, z=0.001):
    total = 0
    for state in range(2 ** len(layout)):
        out = [state >> i & 1 for i in range(len(layout))]
        chance = math.prod(z if x else 1 - z for x in out)
        alive = sum(size for size, x in zip(layout, out) if not x)
        need = sum(layout) // 2 + 1
        few = sum(comb(alive, k) * (1 - p) ** k * p ** (alive - k)
                  for k in range(min(need, alive + 1)))
        total += chance * few
    return total
assert near([no_majority(x) for x in [(1, 1, 1), (2, 2, 1), (3, 2), (5,)]],
            [0.000360, 0.000073, 0.00104, 0.00101], 0.01)
assert near(3e-4 * year, 2.6, 0.02) and near(0.999 ** 4, 0.996)
# Logs and streams.
assert near([200e3 * 100 / 1e6, 100e3 * 100 * 86_400 / 1e9, 864 * 7 * 3 / 1e3],
            [20, 864, 18], 0.01)
assert 20_000 * 1800 == 36_000_000 and 36e6 / 180e3 == 200 and 36e6 / 50e3 == 720
assert near([0.4e6 / 10 + 0.6e4, 365 * 864e9 / 2e9], [46_000, 158_000])
assert near([1e5 * 0.01 * 86_400 * 30, 365 * 864e9], [2.6e9, 315e12])
assert near([log(0.1) * log(0.9), log(0.5) ** 2], [0.243, 0.480])
# Caches and sketches.
assert near([0.9 + 5, 0.8 + 10, 500 * 0.4], [5.9, 10.8, 200])
assert near([harmonic(10 ** k) / harmonic(10 ** 6) for k in (4, 5)], [0.68, 0.84])
assert near([harmonic(500) / harmonic(20_000), 2 / 3 * 0.648], [0.648, 0.432])
bits = log(0.01) / log(0.6185)
assert near([bits, bits * log(2), 2e6 * 9.6 / 8 / 1e6], [9.6, 6.65, 2.4])
assert near([exp(-log(2) ** 2), math.ceil(math.e / 0.002)], [0.6185, 1360])
assert math.ceil(log(100)) == 5 and 16_384 * 6 / 8 / 1024 == 12
assert near([1.04 / 128, 1.04 / 32], [0.0081, 0.0325])
# Reliability, regions, durability (in hours).
assert 3 ** 3 == 27 and 500 * 0.02 == 10 and 500 * 2 == 1000 and 100 / 500 == 0.2
assert 10 * (1500 - 1000) / (1000 - 800) == 25 and (5000 - 500) / 200 == 22.5
assert near([10_000 / 3, 5000 / (10_000 / 3)], [3333, 1.5]) and 5 * 200 == 1000
hours = 35_040 ** 3 / (12 ** 2 * 6)
assert near([hours, hours / year], [4.98e10, 5.7e6], 0.01)
assert near([1 / 1.22e9, 1 / 1.22e9 / 4 ** 4], [8.2e-10, 3.2e-12])
# Interview questions.
assert near([1e6 / 120e3, 1e6 / 8, 1 - 0.98 ** 5], [8.33, 125_000, 0.096])
# Exercises.
bits = log(0.001) / log(0.6185)
assert near([bits, bits * 1e9 / 8 / 1e9, bits * log(2)], [14.4, 1.8, 10])
assert near([35 / 39.5, 39.5 / 4.5, 12.09 / 16.70], [0.886, 8.8, 0.724])
assert comb(4, 2) / comb(5, 2) == 0.6 and near(0.995 ** 6, 0.970)
assert near([0.005 ** 2 * year * 60, (1 - 0.995 ** 6) * 365], [13.1, 10.8])
assert 200 * 50e6 * 4 / 1e9 == 40 and 3 * 5.5 * 20 == 330
assert near([(1 - exp(-0.1)) / 2, 864_000 * 0.0476], [0.0476, 41_000], 0.01)
assert 1000 * 1200 / 2000 == 600 and 1000 * 1200 / 500 == 2400
assert 800 * 0.25 == 200 and near(0.25 / 60, 0.0042, 0.02) and 400 * 0.05 == 20
assert near([hours / year / 20, 10 / 1.01, 0.99 * 10 / 1.01], [2.8e5, 9.90, 9.80], 0.02)
assert near([1000 / 3, 1000 / 1.2, harmonic(1000) - 1], [333, 833, 6.49])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Replication and read consistency

**Fundamentals.** A value is written to a primary and asynchronously copied to a replica. A read immediately hits that replica. Which value can the read return?

**Follow-up.** Design a read-your-writes path on this system without routing every read to the primary.

### Worked solutions

**Fundamentals.** The old one or the new one. The confirmation of the leader says nothing about the follower, which may be milliseconds or minutes behind. If the reader is not told how old the answer is, he cannot see the difference.

**Follow-up.** The confirmation of the write contains its position in the log, say 5,812. The browser sends this number with the next requests. A follower that has reached 5,812 may answer. A follower that has not may wait a short time or pass the question on, first to another follower and in the end to the leader. This needs three things. Every follower must know its position. The positions must be comparable, so if the data are divided into parts, one needs one number per part. And after a change of the leader, the confirmed writes must still be there, because otherwise the number points to something that no longer exists. If she uses her telephone after the laptop, the number is missing there. Then store it on the side of the server with her account, or accept that the promise holds only per device.

## Further reading

Martin Kleppmann, *Designing Data-Intensive Applications* (O'Reilly, 2017), is the standard book-length treatment of the topics of this chapter. Giuseppe DeCandia et al., "Dynamo: Amazon's highly available key-value store" (SOSP 2007), introduced the leaderless design with quorums, consistent hashing and vector clocks. Fay Chang et al., "Bigtable" (OSDI 2006), and James Corbett et al., "Spanner" (OSDI 2012), describe the wide-column and globally consistent designs. Diego Ongaro and John Ousterhout, "In search of an understandable consensus algorithm" (USENIX ATC 2014), presents Raft. Jay Kreps, "The log: what every software engineer should know about real-time data's unifying abstraction" (2013), and Tyler Akidau et al., "The dataflow model" (VLDB 2015), explain logs and event-time processing. Graham Cormode and S. Muthukrishnan, "An improved data stream summary: the count-min sketch and its applications" (2005), and Philippe Flajolet et al., "HyperLogLog" (2007), define the sketches. The MIT 6.5840 distributed systems course materials in Appendix E cover consensus and replication in depth. For the theory added in this edition: Maurice Herlihy and Jeannette Wing, "Linearizability" (TOPLAS 1990), and Jeannette Wing and Chun Gong, "Testing and verifying concurrent objects" (JPDC 1993); Hagit Attiya, Amotz Bar-Noy and Danny Dolev, "Sharing memory robustly in message-passing systems" (JACM 1995); Michael Fischer, Nancy Lynch and Michael Paterson, "Impossibility of distributed consensus with one faulty process" (JACM 1985); Leslie Lamport, "Time, clocks, and the ordering of events" (CACM 1978) and "Paxos made simple" (2001); Sandeep Kulkarni et al., hybrid logical clocks (2014); K. Mani Chandy and Leslie Lamport, distributed snapshots (TOCS 1985); Marc Shapiro et al., conflict-free replicated data types (2011); Peter Bailis et al., "Probabilistically bounded staleness" ([arXiv:1204.6082](https://arxiv.org/abs/1204.6082)) and "Coordination avoidance in database systems" (VLDB 2014); Heidi Howard and Richard Mortier, "Paxos vs Raft" ([arXiv:2004.05074](https://arxiv.org/abs/2004.05074)); John Lamping and Eric Veach, jump consistent hash ([arXiv:1406.2294](https://arxiv.org/abs/1406.2294)); Vahab Mirrokni, Mikkel Thorup and Morteza Zadimoghaddam, "Consistent hashing with bounded loads" ([arXiv:1608.01350](https://arxiv.org/abs/1608.01350)); Manos Athanassoulis et al., the RUM conjecture (EDBT 2016); Nathan Bronson et al., "Metastable failures in distributed systems" (HotOS 2021), and Lexiang Huang et al., "Metastable failures in the wild" (OSDI 2022); and the 2023–2026 models of metastability by Habibi et al. ([arXiv:2309.16181](https://arxiv.org/abs/2309.16181)), Alvaro et al. ([arXiv:2510.03551](https://arxiv.org/abs/2510.03551)) and Farahbakhsh et al. ([arXiv:2606.00942](https://arxiv.org/abs/2606.00942)).

*Added in December 2026.* For this edition, the abstracts of the following papers were read: [probabilistically bounded staleness](https://arxiv.org/abs/1204.6082), [coordination avoidance](https://arxiv.org/abs/1402.2237), [Paxos vs Raft](https://arxiv.org/abs/2004.05074), [jump consistent hashing](https://arxiv.org/abs/1406.2294), [consistent hashing with bounded loads](https://arxiv.org/abs/1608.01350), [TinyLFU](https://arxiv.org/abs/1512.00727), [MSF-Model](https://arxiv.org/abs/2309.16181), [the formal analysis of metastable failures](https://arxiv.org/abs/2510.03551), [metastable faults and failures](https://arxiv.org/abs/2606.00942), [LeaseGuard](https://arxiv.org/abs/2512.15659) and [retry amplification](https://arxiv.org/abs/2608.25403). The pages of the conferences were read for [SIEVE](https://www.usenix.org/conference/nsdi24/presentation/zhang-yazhuo), [metastable failures in the wild](https://www.usenix.org/conference/osdi22/presentation/huang-lexiang), [Bodega](https://www.usenix.org/conference/osdi26/presentation/hu-guanzhou) and [Conflux and the LogDrive](https://www.usenix.org/conference/osdi26/presentation/vickers). The first pages, and the places used here, were read in the articles about [the RUM conjecture](https://openproceedings.org/2016/conf/edbt/paper-12.pdf), [metastable failures](https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s11-bronson.pdf), [Dynamo](https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf), [Spanner](https://www.usenix.org/system/files/conference/osdi12/osdi12-final-16.pdf), [Raft](https://raft.github.io/raft.pdf), [Chubby](https://research.google.com/archive/chubby-osdi06.pdf), [hybrid logical clocks](https://cse.buffalo.edu/tech-reports/2014-04.pdf), [conflict-free replicated data types](https://inria.hal.science/inria-00609399v1/document), [HyperLogLog](https://algo.inria.fr/flajolet/Publications/FlFuGaMe07.pdf), linearizability, the ABD algorithm, the impossibility of consensus and the dataflow model. The other works in this list are named as standard references and were not opened again. Among them are the articles about Bigtable, the Count-Min sketch, Paxos, Lamport clocks, distributed snapshots, partial synchrony and the test of Wing and Gong.

The statements about products follow official pages: Amazon's [report on the DynamoDB disruption of October 2025](https://aws.amazon.com/message/101925/), the S3 pages on [durability](https://docs.aws.amazon.com/AmazonS3/latest/userguide/DataDurability.html), [consistency](https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html) and [conditional writes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html), [read consistency in DynamoDB](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/HowItWorks.ReadConsistency.html), [timeouts, retries and jitter at Amazon](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/), [Kafka 4.0](https://kafka.apache.org/blog/2025/03/18/apache-kafka-4.0.0-release-announcement/), [Kafka 4.2](https://kafka.apache.org/blog/2026/02/17/apache-kafka-4.2.0-release-announcement/), [the design of Kafka](https://kafka.apache.org/42/design/design/), [snapshots in Flink](https://nightlies.apache.org/flink/flink-docs-stable/docs/learn-flink/fault_tolerance/), [the reliability of Iceberg](https://iceberg.apache.org/docs/latest/reliability/), [Protocol Buffers](https://protobuf.dev/programming-guides/proto3/), [deadlines in gRPC](https://grpc.io/docs/guides/deadlines/), [idempotent requests at Stripe](https://docs.stripe.com/api/idempotent_requests) and [locks in Redis](https://redis.io/docs/latest/develop/clients/patterns/distributed-locks/). Only the relevant passages of these pages were read. The short characterizations of the other products are general knowledge and were not checked one by one.

The questions marked as reported come from PracHub: [LRU cache and CAP](https://prachub.com/interview-questions/implement-an-lru-cache-then-approach-lfu-eviction-and-the-cap-theorem) (Apple), [Paxos and Raft](https://prachub.com/interview-questions/compare-paxos-and-raft) (Uber), [distributed cache](https://prachub.com/interview-questions/scale-the-cache-to-a-distributed-system) (DoorDash), [inconsistent replicas](https://prachub.com/interview-questions/diagnose-distributed-database-inconsistency) (Google), [queue with timeouts](https://prachub.com/interview-questions/at-least-once-job-queue-with-timeouts-retries-a-dead-letter-queue-and-dependencies) (OpenAI), and key–value stores at [NVIDIA](https://prachub.com/interview-questions/design-a-key-value-store-from-the-single-node-storage-engine-to-replication), [LinkedIn](https://prachub.com/interview-questions/design-a-distributed-key-value-store) and [Microsoft](https://prachub.com/interview-questions/design-a-replicated-key-value-store-with-quorums). The pages were read as summaries. Their origin was not verified, and the wording here is ours.

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D07: Distributed-systems foundations: MapReduce, Dynamo, Spanner, Raft](source:D07).
