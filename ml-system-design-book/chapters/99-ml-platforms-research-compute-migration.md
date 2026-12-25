# Shared ML platforms, research compute, and zero-downtime migration

An online shop has five teams that work with models. One improves the search, one recommends products, one places advertisements, one stops fraud, and one plans the stock in the warehouses. Each team began with one good engineer and one computer under a desk. Now there are 40 models, and they need 128 expensive graphics processors (GPUs) that nobody can buy five times. So the teams must share. A sixth group, research, would like to have all 128 of them for itself, for three weeks, starting tomorrow.

At the same time something old must go. The recommendations read their input numbers from a store that was written six years ago. Its author has left, and it can no longer grow. A new store is ready. The team copies all data, and the copy is finished at noon. But during the copying, customers went on clicking, prices were corrected, and some people had their data deleted. Is the new store now equal to the old one? And if it is not, how would anybody notice before the customers do?

This chapter is about these two tasks, and they have more in common than it seems. In both, many people depend on something that must never stop. In both, most accidents happen at a place where one side *believes* something about the other. “The machine is free.” “The copy is complete.” “Nobody uses this any more.” The cure is also the same. Write down the state, say who owns it, and connect each step to a condition that can be checked.

We begin with the shared platform: what it is, when it is worth building, and what it must offer. Then we share the GPUs. We derive how expensive it is to make room for a large job, and what “fair” means if people need different things. After that we follow an experiment on its way to the customers. In the second half we replace the old store while the shop is open, step by step, and calculate how many comparisons are needed before one may say that both are equal. At the end there are complete designs, two disasters that really happened, and many exercises.

The company, its teams and its numbers are invented. Where a number comes from a real source, the source is named.

## Designing a shared ML platform

### From a computer under the desk to a shared house

First we need some words. A **data centre** is a building full of computers, with strong electricity, cooling and network. One computer in it is called a **node**, or simply a machine. In our shop, a machine has 8 GPUs, 128 processor cores and 1 terabyte of ordinary memory. Many machines that are managed together form a **cluster**. Ours has 16 machines, so it has 128 GPUs.

Nobody walks into the building to start a program. One hands in a **job**, a description that says: run this program, with these data, on so many GPUs, for at most so many hours. A program called the **scheduler** decides when the job runs and on which machines. A group that uses the shared house is called a **tenant**, as in a block of flats. Usually a tenant is a team. The house itself, with its rules, its programs and the people who keep it running, is the **platform**.

What does a team want from it? Take Ann from the recommendations. She has an idea for a better ranking. She needs the clicks of the last year, and she must be allowed to read them. She needs 8 GPUs tonight. Tomorrow she wants to compare the result with last week's, without having written anything down herself. If it is better, it should reach 1 percent of the customers, and somebody must be warned if something goes wrong. Without a platform, Ann solves each of these problems by herself, and so does everybody else, each in a different way. A platform is the sum of the things that nobody should have to solve twice.

### When not to build one

A platform is a product for people inside the company, and it can fail like every other product. The most common failure is to build it too early. So calculate first.

Suppose that each team spends $a$ months of work per year on its own solution, for starting jobs, storing models and watching them. A platform costs $F$ months per year to build and run, no matter how many use it, and each team still needs $b$ months to connect itself and to keep up with changes. With $n$ teams, the platform pays if

```math
n\thinspace a>F+n\thinspace b\qquad\Longleftrightarrow\qquad n>\frac F{a-b}.
```

With $a=6$, $b=1$ and three full-time people, $F=36$, we need $n>36/5=7.2$, that is, at least 8 teams. With our six groups, the large platform loses: $6\cdot6=36$ months against $36+6=42$. A small one with $F=12$ pays from $n>12/5=2.4$, so already for three teams. It might only start jobs and store models.

The calculation is rough, because it leaves out what is hardest to count. A common place for models makes it possible to answer an auditor in one hour. A common scheduler lets one team use what another leaves idle. But the calculation protects against a typical mistake: a group builds for two years for users whom it has never asked. Three signs speak against building something yourself. There are only one or two teams. The needs are so different that hardly anything is common. Or a finished product, or a rented service, already does what is needed. In the last case, the platform team connects finished parts and does not write a scheduler of its own.

A good beginning is therefore not a plan with ten layers. Choose one painful step that several teams have in common, solve it for two real teams, and let the third one ask for it.

### Who uses it, and for what

The users of a platform differ more than one expects, and so do their needs.

| Who | What they run | What they need most |
|---|---|---|
| Applied scientists | Notebooks, many small experiments | A start within minutes, easy comparison |
| Engineers of a product | Services that answer customers, nightly jobs | Stability, isolation, a way back |
| Data engineers | Large calculations over tables and streams | Processors, memory, plans by the clock |
| Analysts | Questions to tables, reports | Trustworthy definitions |
| Researchers | A few very large trainings, many variants | Many GPUs at once, freedom to change everything |

These wishes contradict each other. A service that answers customers within 50 milliseconds needs reserved machines that are partly idle, because traffic has peaks. Research wants to fill every idle GPU, and it does not mind if a job is stopped. A nightly job must run in the same way for years. Someone who puts all three into one queue makes all three unhappy.

The usual way out is to divide the platform into two parts. The **control plane** knows and decides: who are you, what may you read, which job runs next, which version is active, who must be informed? It handles names, permissions and descriptions, and it moves little data. The **execution planes**, also called data planes, do the heavy work, and there are several of them: one for services, one for batch calculations, one for training. The control plane should be common to all. The execution planes may differ. If somebody asks what a platform should standardize, this is the short answer: the names, the rules and the records, and not the way in which people calculate.

### The layers

The parts of a platform follow the life of a model, and most of them have their own chapter in this book.

| Layer | What it offers | Explained in |
|---|---|---|
| Events and tables | Logs, forms of the data, quality checks | Chapter 72 |
| Features | One definition for training and for serving | Chapter 73 |
| Training | Running jobs, saving states, tuning | Chapter 75 |
| Scheduling | Who gets which machines and when | This chapter |
| Evaluation | Fixed tests with versions | Chapter 95 |
| Registry | All models and what they were made from | This chapter |
| Serving | Answers for customers, releases | Chapters 76 and 89 |
| Monitoring | Warnings, search for causes | Chapter 77 |
| Experiments | Tests with real customers | Chapter 96 |

The word **feature** in the table means an input number of a model, for example the clicks of a customer in the last seven days. A **feature store** keeps such numbers. It has two halves. The offline half holds the past, for training. The online half holds the newest value and answers within milliseconds, for the service.

Each layer must be usable alone. The fraud team has an unusual model and its own training program. It should still be able to use the registry, the serving and the monitoring. If the layers can only be taken all together, every special wish becomes a reason to leave the platform completely.

### One language for all layers: objects and where they come from

How do the layers fit together if ten teams write them? They agree on a small number of objects. A **project** owns things. It has members, permissions and a bill. A **dataset** is a list of files that never change, together with their form and origin. Such a list is called a **manifest**, like the freight list of a ship. A new version of the data is a new list, and most of the files in it are the same. So a version costs almost nothing, and yet it can be rebuilt exactly. A **feature** is a definition with an owner, a version and a permitted age. A **job** describes the program, the machines, the inputs and the settings. An **artifact** is something that a job has produced, for example the weights of a model. An **evaluation** connects an artifact to results on a named test. A **release** is a bundle of artifacts that fit together, with the names of the people who approved it.

The trick that makes this useful is the name. We calculate the name of an object from its *content*, with a **hash function**. This is a function that turns any text into a short string that looks random. The same content always gives the same string, and two different contents practically never do. Objects with such names are called **content-addressed**. A name then promises something. Whoever has the name `9f3a` has exactly this program, and nobody can change it behind our back, because a change would give another name.

If in addition every object remembers what it was made from, two questions that usually take days are answered by a small program.

```python
import hashlib
import json

def name_of(content):
    # The same content always gets the same name, whatever the order of its fields.
    text = json.dumps(content, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:8]

class Registry:
    """Objects that never change. Each one knows the objects it was made from."""
    def __init__(self):
        self.objects = {}

    def put(self, kind, made_from=(), **facts):
        content = {"kind": kind, "made_from": list(made_from), **facts}
        name = name_of(content)
        self.objects[name] = content
        return name

    def origins(self, name):
        found = {name}
        for parent in self.objects[name]["made_from"]:
            found |= self.origins(parent)
        return found

    def built_on(self, source, kind):
        return sorted(o["title"] for n, o in self.objects.items()
                      if o["kind"] == kind and source in self.origins(n))

reg = Registry()
clicks = reg.put("dataset", title="clicks", files=["c1", "c2"], rows=1000)
orders = reg.put("dataset", title="orders", files=["o1"], rows=80)
feature = reg.put("feature", [clicks], title="clicks_7d", owner="recommendations")
job_a = reg.put("job", [feature, orders], title="train ranker", code="9f3a", seed=1)
job_b = reg.put("job", [orders], title="train forecast", code="77c0", seed=1)
model_a = reg.put("artifact", [job_a], title="ranker 12", size=400)
model_b = reg.put("artifact", [job_b], title="forecast 3", size=20)
reg.put("release", [model_a], title="shop page R42", approved_by="Ann")
reg.put("release", [model_b], title="stock plan R7", approved_by="Bo")
print("releases that rest on the clicks:", reg.built_on(clicks, "release"))
print("releases that rest on the orders:", reg.built_on(orders, "release"))
again = reg.put("job", [feature, orders], title="train ranker", seed=1, code="9f3a")
other = reg.put("job", [feature, orders], title="train ranker", seed=2, code="9f3a")
print("same job again:", again == job_a, "| another seed:", other == job_a)
```

| Question | Answer of the program |
|---|---|
| Which releases rest on the clicks? | The shop page R42 |
| Which releases rest on the orders? | The shop page R42 and the stock plan R7 |
| Is the same job, described in another order, the same object? | Yes |
| And with another random seed? | No |

The first question is asked when it turns out that the clicks of March were counted twice, or when a customer demands deletion (Chapter 97). The third is worth money. If somebody hands in exactly the same job again, the platform can offer the finished result instead of calculating for a night. This chain of origins is called **lineage**. It works only if there is no way around it. One model that was copied by hand from a laptop into the service breaks the chain.

### The paved road

How does one persuade people to use a platform? Orders help little. A picture that many companies use is the **paved road**, sometimes called golden path. The platform offers one way that is so comfortable that almost everybody chooses it. Whoever wants to leave it may do so, but then carries more of the work alone.

For Ann, the paved road is one command, for example `run train.py --gpus 8 --data clicks@v41`. Behind it, the platform finds the machines, notes the version of the program and of the data, collects the output, and sends a message at the end. She did not have to open a ticket or ask anybody. This is **self-service**, and it is the largest difference between a platform and a department that carries out orders.

A good road has several levels. On the first, one gives a program and a number of GPUs. On the second, one writes the complete description of the job, with a wish for the place of the machines. On the third, one brings a finished container, which is a packed file with the program and everything that it needs, and uses only the scheduler. Each level is honest about what is lost. With an own container, for example, the platform cannot promise that a new version of a library reaches the job.

Between the levels and the teams stand **interfaces**. An interface is a promise about form and behaviour that stays the same while everything behind it may change. A promise that is kept is worth more than a rich one. If a command changes every month, people copy the old version and stay there. So each interface has a version, a notice period for changes, for example six months, and a number that says how many jobs still use the old form. We will need this number in the second half of the chapter.

Whether the road is good can be measured. How long does a new employee need until the first successful job? How long does a job wait? How many questions reach the platform team per 100 jobs? How many jobs avoid the road, and why? The last question is the most valuable one. The people who left the road know what is missing.

### Who is called at night?

A shared thing without an owner decays. So each object has exactly one owning team, and for each kind of failure it is written down in advance who acts.

| What has happened | Who acts | What the other side does |
|---|---|---|
| A machine is broken | Platform | The job continues elsewhere by itself |
| The scheduler stands still | Platform, at once, day and night | Running jobs and services must go on |
| A program ends with an error | The team that wrote it | The platform shows the first error clearly |
| A model gives poor answers | The team that owns the model | The platform offers the way back |
| A table arrives late | The team that produces it | Everybody who reads it is informed automatically |

The second row contains a rule for the design. If the control plane fails, nobody can start anything new, and that is bad enough. But what already runs must not depend on it. So the services keep a copy of their last instructions and continue. Chapter 70 explains how the control plane itself survives the failure of a machine.

### Four walls

In a block of flats, one wants walls. “Isolation” means four different things, and in interviews many people think only of the first.

The wall of **security**. A job may read only what its project may read. It does not carry a password in its program. The platform gives it a proof of identity that is valid for one hour (Chapter 97). One hole is often forgotten: a common cache. If the job of the advertising team has loaded the table of the fraud team into a shared memory, the next job must not simply find it there. So the cache asks for the permission too.

The wall of **performance**. A training of the research group reads 20 gigabytes per second from the common storage, and suddenly the search is slow, although it has its own GPUs. Such a **noisy neighbour** is kept in check by limits for *every* shared resource, also for the network and the storage, by separate machines for services, and by priorities.

The wall of **failures**. A job that writes a billion log lines must not fill the disk of all others. A faulty release of one team must not stop the common gateway. Each tenant gets an own limit, like the separate chambers in the hull of a ship, so that one leak does not sink the whole (Chapter 70).

The wall of **costs**. Each used hour belongs to a project. Without this wall, everybody orders the largest machine.

### Rules that are built in

Each team could check for itself whether it may use an address for advertising. Then there would be forty implementations of the law, and some would be wrong. A platform can attach the rule to the data. The table carries a label, for example “personal, only for delivery, stays in Europe”. The label is passed on to every feature and every model that is made from it, because the platform knows the lineage. The scheduler refuses to run such a job in another region, and the registry refuses the release.

The same place offers what auditors ask for: who approved this release, who has read this table, and which evaluations existed? Approval is needed for few things, mainly for the step to the customers. If every experiment needs a signature, people sign without reading.

### Who pays?

A GPU costs money even when it does nothing. Suppose that one GPU costs 2.50 dollars per hour, with everything around it. (This is an assumption for our calculation.) Our 128 GPUs then cost, in a month of 720 hours, $128\cdot720\cdot2.50=230{,}400$ dollars. How is this divided?

The simplest way is to show each team its use without demanding money. This is called **showback**. If the amount is taken from the budget of the team, it is **chargeback**. The second has more effect, and it needs a rule that does not lead people astray.

Let us try the obvious one: divide the cost by the hours that were used. If 70 percent of the GPU-hours are used, one used hour costs $2.50/0.7=3.57$ dollars. The advertising team finds this expensive and rents machines elsewhere. Now 56 percent are used, and an hour costs $2.50/0.56=4.46$ dollars. So the next team leaves. The rule punishes those who stay for the idle time, and the cluster dies slowly.

A better rule charges for the *promise*. Each team has a **quota**, a number of GPUs that it can have whenever it wants. For this it pays the full price, used or not, because the machines were bought for this promise. Hours that a team borrows beyond its quota are cheap, because they would otherwise be lost, and in return such a job can be stopped at any time. Suppose for simplicity that only three teams share the cluster: research has 64, search 32 and fraud 32. Research pays $64\cdot720\cdot2.50=115{,}200$ dollars, and the others 57,600 each. Together this is exactly the bill. Now each team has a reason to give back quota that it does not need, and to use idle machines for work that can wait.

If the machines differ, one counts in a common unit. An hour on a new GPU that is twice as fast counts as two hours of the old type. Next to the bill stands the share of the hours that was really useful. We will define it soon. Otherwise a team with an expensive, badly written program looks simply like an important team.

### When nobody dares to touch it any more

Platforms and models age in a special way. The program still works, but every change takes three weeks, because nobody knows what depends on what. This is called **technical debt**: we saved time in the past by a shortcut, and we pay interest with each later change. A much cited paper from Google (Sculley and others, 2015) described why systems with models collect more of it than other programs. Two of its reasons are easy to see in our shop.

*Everything is mixed.* A model combines all inputs. If one input changes, the best weights of all others change too. So there is no such thing as a small change to one feature. The authors call this **entanglement**.

*There are readers of whom nobody knows.* The recommendations write their score into a table. Two years later the stock planning secretly uses it, because it was there. Now a better recommendation model makes the stock plan worse, and nobody understands why. These are **undeclared consumers**. The cure is the same as above: access only with a name, so that one can ask who reads what.

A typical interview question describes a system whose cost has doubled within six months, while nobody can say which part is still needed (Chapter 141 treats it as a complete mock interview). The answer is an experiment. Make a list of the parts with cost and owner. Then remove one part at a time, first in old data and then for 1 percent of the traffic, and measure what is lost. Such a test is an **ablation**. If a feature costs 9,000 dollars a month and its removal changes the quality by less than the smallest difference that we would care about, it goes.

One caution is necessary. If two features contain the same information, each of them can be removed without loss, but not both. So remove them one after the other, and measure again after each removal. And make removal a habit. For example, every feature needs a new confirmation by its owner once a year. What nobody confirms is switched off, first for one day, so that a forgotten reader can still complain.

## The research-compute platform

### What a job tells the scheduler

Now to the 128 GPUs. The same questions arise in a research laboratory with tens of thousands of them, where jobs reach from one GPU for ten minutes to several thousand for months (Chapter 90). Only the prices of the mistakes are higher.

A scheduler can decide well only if it knows what it is dealing with. So a job is described completely before it starts.

| Field | Example | What it is needed for |
|---|---|---|
| Resources | 8 machines with 8 GPUs, 128 processor cores, 1 TB each | Finding a place |
| Position | All machines on one network switch | Fast exchange of data |
| Priority | “Research, normal” | The order of the queue |
| May it be stopped? | Yes, after a warning of 2 minutes | Borrowing and making room |
| Maximum time | 20 hours | Filling gaps, planning |
| Saving | Every 30 minutes, and after a warning | Continuing after a stop |
| Inputs | `clicks@v41` | Reproducing the result |
| Environment | Container, version of the program, settings | Reproducing the result |

The last two rows are the identity of the job, as in the program with the content-addressed names. The state that a job saves in order to continue later is called a **checkpoint**. Chapter 75 explains what belongs into it.

### Why one large pool waits less than five small ones

Should the shop not simply give 8 GPUs to each of five teams, and avoid the whole scheduler? Let us see what is lost. Suppose that each team hands in jobs that need one GPU for one hour on average. They come at random moments, and their lengths vary at random too.

The jobs of team A come in bursts. On Monday, twelve jobs arrive at the same time, and four of them wait, while three GPUs of team B do nothing. In a common pool, these four would run at once. Bursts of different teams rarely come at the same moment, so they balance each other. The program compares five separate queues with one common queue for 40 GPUs. The work is the same.

```python
import heapq
import numpy as np

pool_rng = np.random.default_rng(9931)

def mean_wait(arrivals, lengths, gpus):
    """First come, first served; each job needs one GPU. Returns the mean wait."""
    free_at = [0.0] * gpus
    heapq.heapify(free_at)
    waits = []
    for t, length in zip(arrivals, lengths):
        start = max(t, heapq.heappop(free_at))
        waits.append(start - t)
        heapq.heappush(free_at, start + length)
    return np.mean(waits)

TEAMS, GPUS, JOBS = 5, 8, 60_000
print("load   own 8 GPUs each   40 GPUs shared")
for load in (0.6, 0.8, 0.9, 0.95):
    times, lengths, own = [], [], []
    for _ in range(TEAMS):
        # jobs of one hour on average; `load` is the busy share of the GPUs
        t = np.cumsum(pool_rng.exponential(1 / (load * GPUS), JOBS))
        s = pool_rng.exponential(1.0, JOBS)
        own.append(mean_wait(t, s, GPUS))
        times.append(t)
        lengths.append(s)
    t, s = np.concatenate(times), np.concatenate(lengths)
    order = np.argsort(t)
    together = mean_wait(t[order], s[order], TEAMS * GPUS)
    print(f"{load:.0%}   {60 * np.mean(own):8.1f} minutes   "
          f"{60 * together:8.1f} minutes")
```

| Share of the time in which GPUs are busy | Wait with 8 own GPUs | Wait with 40 common GPUs |
|---|---|---|
| 60 % | 2.6 minutes | 0.0 |
| 80 % | 16.8 | 0.8 |
| 90 % | 57.5 | 6.6 |
| 95 % | 114.2 | 18.6 |

Read the table in two directions. In each row, the pool waits much less. Now fix the wait instead. With own GPUs, a wait of about 17 minutes allows 80 percent use. With the pool, about the same wait allows 95 percent. So sharing is worth 15 percent of all GPUs here. This is the strongest argument for a common cluster, and it is an argument about *variation*. If all jobs came evenly, there would be nothing to balance.

Read each column from top to bottom, too. From 80 to 95 percent the wait becomes many times longer. Chapter 77 derives why: for one server, the time grows like $1/(1-\rho)$, where $\rho$ is the busy share. So “100 percent used” is no sensible goal. At 100 percent, the queue grows without end.

The table assumes jobs with one GPU, which fit into every gap. Large jobs make everything harder, and to them we turn now.

### All or nothing

A training on 64 GPUs calculates in steps, and in each step all 64 must exchange their results. If one is missing, 63 wait. So the job needs all of them at the same moment.

What happens if the scheduler hands out GPUs one by one, as they become free? Take two jobs that need 80 GPUs each. Job 1 has collected 70 GPUs, and job 2 the other 58. Nobody can start, nobody gives anything back, and 128 expensive GPUs do nothing until a person notices. This is a **deadlock**. The rule against it is **gang scheduling**: a job gets its complete set in one step or nothing at all.

The large open cluster manager Kubernetes was built for services, whose copies can start one after the other. So it placed each copy alone, and people added gang scheduling with extensions such as Kueue and Volcano. In the documentation that we read in December 2026, gang scheduling within Kubernetes itself is a beta feature, not yet declared finished, and it is switched off by default. In Slurm, which comes from scientific computing, a job gets all its machines together when it starts.

### Holes

Forty percent of our GPUs are free, about 50. A job needs 8 GPUs *in one machine*, because within a machine they exchange data much faster than through the network (Chapter 98). Will it find a place? This depends on how the free ones are distributed. If each of the 16 machines has three or four free GPUs, there is no place at all. This is **fragmentation**: enough is free, and nothing fits.

Who creates the holes? The scheduler itself, by the way it places small jobs. Three rules are natural. *Spread* puts each small job on the emptiest machine. This is friendly for services, because the failure of one machine hits few copies. *Random* takes any machine where the job fits. *Pack* chooses the smallest gap that is large enough, like somebody who loads a car. The program lets small jobs with 1, 2 or 4 GPUs come and go, so that about 60 percent of the cluster is busy, and counts the machines that are completely free.

```python
import numpy as np

frag_rng = np.random.default_rng(9932)
MACHINES, PER = 16, 8

def place(free, need, how):
    fits = [m for m in range(MACHINES) if free[m] >= need]
    if not fits:
        return None
    if how == "spread":
        # the emptiest machine first
        return max(fits, key=lambda m: free[m])
    if how == "random":
        return int(frag_rng.choice(fits))
    # "pack": the smallest gap that is large enough
    return min(fits, key=lambda m: free[m])

def run(how, steps=60_000, load=0.6):
    free, running = [PER] * MACHINES, []
    whole = scattered = 0
    for step in range(steps):
        # each step, some jobs end; new small ones come until the target load
        for job in [j for j in running if frag_rng.random() < 0.02]:
            running.remove(job)
            free[job[0]] += job[1]
        while sum(free) > (1 - load) * MACHINES * PER:
            need = int(frag_rng.choice([1, 2, 4], p=[0.6, 0.25, 0.15]))
            m = place(free, need, how)
            if m is None:
                break
            free[m] -= need
            running.append((m, need))
        whole += sum(f == PER for f in free)
        scattered += sum(free)
    return scattered / steps, whole / steps

for how in ("spread", "random", "pack"):
    total, machines = run(how, steps=5000)
    print(f"{how:7s}: {total:4.1f} GPUs free on average, "
          f"{machines:4.1f} machines completely free")
```

| Rule | Free GPUs, on average | Completely free machines |
|---|---|---|
| Spread | 50.3 | 0.0 |
| Random | 50.3 | 0.4 |
| Pack | 50.3 | 4.9 |

In all three rows the same number of GPUs is free. Only with packing do they form whole machines. Even then it is 4.9 machines and not $50.3/8=6.3$, because small jobs end at random moments and leave holes behind. More can be gained if some machines are reserved for large jobs, or if small jobs that can save their state are moved together at night, like the files on an old hard disk.

The same thought continues on a larger scale. A job on 8 machines should have them on one network switch, or at least on few. This is **topology-aware** placement. A user can demand the place or only wish for it. Kueue, for example, offers both forms, “required” and “preferred”. A demand can make the wait very long. So one should measure what a poor place really costs. If a job runs 10 percent slower on scattered machines, it needs $1/0.9=1.11$ times as long, so 22 instead of 20 hours. Waiting six hours for the perfect place is then a bad deal.

### Small jobs in front of a large one

A large job stands at the head of the queue and cannot start, because not enough machines are free. May the small ones behind it go first? If never, machines stand idle. If always, the large one waits for ever, because small jobs take every gap. The solution is to calculate a time at which the large job starts at the latest, its **reservation**, and to let others go first only if they do not move it. This is **backfilling**. Chapter 71 develops the idea with a program. Here we look at the exact rule, because interviewers ask for its second half.

A cluster has 8 machines. One running job holds 5 of them and has promised to end in 2 hours. So 3 are free. BIG needs 6. When the running job ends, $3+5=8$ machines are free, so BIG can start in 2 hours. At that moment, $8-6=2$ machines are left over. Call them the *spare* ones. Three jobs are waiting behind BIG.

| Job | Machines | Promised time | Ends before BIG starts? | Needs at most the spare machines? | May it start? |
|---|---|---|---|---|---|
| S1 | 3 | 2 h | Yes | No | Yes |
| S2 | 2 | 10 h | No | Yes | Yes |
| S3 | 3 | 3 h | No | No | No |

S2 is the interesting one. It runs far beyond the reservation and still does not disturb BIG, because BIG does not need its machines. So one of the two conditions is enough. This rule, with a reservation only for the *first* job in the queue, is known as EASY backfilling. A stricter form gives every waiting job a reservation. Then each has a promised start, but fewer jobs can slip in between.

If S1 starts, no machine is free for S2, although each alone was allowed. The scheduler checks again after every start.

All of this rests on the promised times. If they are wrong, two things happen. If people promise too *little*, their job is ended at the limit, or it moves the reservation. If they promise too *much*, small jobs look long and do not fit into gaps. Slurm writes in its documentation that reasonably accurate limits are important for backfilling to work well. By default it looks one day ahead. Programs can also predict the time from earlier jobs of the same person. A study from 2026 (TARE, by Xiao and others) shows a trap. Judged by an average over jobs, a learned model and the statement of the user looked similar. For the top tenth of the jobs, the statement of the user was the most accurate and was too short least often. So the authors used the model for most jobs and the user's statement for the predicted heaviest tenth.

### The order of the queue

“First come, first served” is only one possible order. Most schedulers calculate a number for each waiting job and take the largest. In Slurm it is a sum of several terms, each with a weight that the operator chooses. Some of them are important everywhere.

The **priority class** says how important the kind of work is, for example release, normal, or “only if nothing else runs”. The **fair share** lowers the number of teams that have used much recently. Old use counts less and less. With a half-life of 7 days, the value that Slurm uses if nothing else is set, 1,000 GPU-hours of last week count like 500 today. And the **age** makes the number grow with the waiting time.

Why is the age needed? Suppose that release jobs always go first, and they arrive without a pause. A normal job then waits for ever. This is **starvation**. If its number grows by 1 point per hour and the release class has a lead of 24 points, it will overtake new release jobs after 24 hours. So “ageing” turns a strict priority into a lead of one day. A small team should do this calculation before it chooses weights, because otherwise nobody knows what “priority 7” means in hours.

### Reservations by calendar

The training for three weeks on all 128 GPUs is not a matter for the queue at all. It is planned like the closing of a road, with a date. Until then the machines are prepared. Each one is tested, defective ones are repaired, and the network between them is measured. Short jobs with a guaranteed end fill the time before. We calculate the price of making room in the next section.

### Working interactively

Much research does not consist of jobs. Somebody opens a **notebook**, a document in which one can execute pieces of a program, and thinks. During this time the GPU waits. In the statistics it looks busy, because it is assigned. Three measures help. Interactive sessions get a small share of the cluster, for example a part of one GPU. A session in which nothing was calculated for 60 minutes is ended after a warning, and its files are kept. And with one click, a notebook becomes a job with a complete description, so that nobody has to leave a session open overnight.

The same rule meets **hoarding**, which means holding machines “just in case”. Whoever holds something without using it loses it. This is accepted if getting it back is quick. So a short wait is the best medicine against hoarding.

### Broken machines and the first error

In a cluster with thousands of GPUs, something breaks every day. A platform should find a bad machine before a job does. Before a machine is given to a job, it runs a **pre-flight check** of a minute or two: does each GPU calculate correctly, does the memory report errors, is the network as fast as it should be? For a large job, the exchange among *exactly these* machines is tested as well. Between the jobs, a health service collects warnings, for example corrected memory errors. A machine with a growing number gets no new jobs and is repaired after its present ones end. This is called **draining** a node.

When a job fails, the platform must decide between three cases. A list of such cases with their treatment is called a **failure taxonomy**. If the program has an error, a new attempt fails in the same way, so the user is informed. If the infrastructure failed, the job starts again on *other* machines. If the job was stopped to make room, it simply returns to the queue. The difficulty is to tell the cases apart. If one of 64 processes runs out of memory, the other 63 wait for it and then report a network error. So 63 of 64 reports blame the network.

The search is for the **first** error, and not for the most frequent one. But “first” needs a common clock. Look at the four processes in the program. By their own clocks, process 3 was the first to complain. Its clock is 8 seconds slow, however. The platform knows this, because it measures the clocks regularly.

```python
import re

# The last lines of four ranks. Each computer has its own clock; the scheduler
# has measured by how many seconds each clock is ahead of its own.
logs = {
    0: ["12:00:41 ERROR all_reduce timed out", "12:00:42 ERROR exit code 1"],
    1: ["12:00:39 ERROR all_reduce timed out"],
    2: ["12:00:12 INFO step 8100", "12:00:15 ERROR CUDA out of memory",
        "12:00:15 ERROR exit code 1"],
    3: ["12:00:10 ERROR connection reset by rank 2"],
}
clock_ahead = {0: 0, 1: 0, 2: 0, 3: -8}
KINDS = [("user", r"out of memory|KeyError|shape"),
         ("infrastructure", r"ECC|link down|disk"),
         ("consequence", r"timed out|connection reset|exit code")]

def kind(line):
    return next((k for k, pattern in KINDS if re.search(pattern, line)), "unknown")

def errors(logs, clock_ahead):
    found = []
    for rank, lines in logs.items():
        for place, line in enumerate(lines):
            h, m, s = map(int, line[:8].split(":"))
            if "ERROR" in line:
                t = 3600 * h + 60 * m + s - clock_ahead[rank]
                found.append((t, rank, place, kind(line), line[15:]))
    return [e[1:2] + e[3:] for e in sorted(found)]

ranked = errors(logs, clock_ahead)
print("first by the local clocks:", errors(logs, dict.fromkeys(logs, 0))[0])
print("first by the true time:   ", ranked[0])
cause = next(e for e in ranked if e[1] != "consequence")
print("retry on other machines" if cause[1] == "infrastructure" else
      "stop and tell the user:", cause[2], "on rank", cause[0])
```

With the correct times, process 2 is the first, with “out of memory”. This is an error of the program, so nothing is started again, and the user gets one sentence and not four log files. Note the second safeguard. Lines like “timed out” or “connection reset” are marked as consequences, and a consequence is never accepted as a cause. The list of patterns is primitive, and it grows with each new case. For lines that no pattern knows, a language model can read the logs. One study of the development of language models in a data centre (Hu and others, 2024) describes such a diagnosis as part of an automatic recovery.

### The minutes before the first step

A job that has got its machines does not calculate yet. The container must be loaded, the data must arrive, and some programs are first translated for the GPU. If this takes 12 minutes on 64 GPUs, it costs $64\cdot12/60=12.8$ GPU-hours at every start. A job that is stopped and started five times a day loses an hour per day only by starting. So containers are kept on the machines, translated programs are stored under a name that contains the model and the shapes of the data, and jobs are placed near their data.

### What was the time used for?

At the end of the month, the display says that 92 percent of the GPUs were in use. Is this good? “In use” means *assigned*. We want to know which part of the time has produced something that remains. This is the **goodput**. It is easiest to understand as a product of shares.

```math
0.92\times0.85\times0.90=0.70 .
```

The first number says that 92 percent of the hours were assigned to a job. The second says that in 85 percent of these the job was in its normal steps, and not starting, waiting for data or saving. The third says that 90 percent of these steps survived, and the rest was lost by failures and stops. Together 70 percent remain. (The numbers are invented.) The product also shows where to begin. If the second factor rises from 0.85 to 0.95, the result rises to 0.79. No scheduler can win as much by lifting 0.92 to 0.95.

One more question lies behind this: how fast are the steps themselves compared with what the hardware could do? That is the subject of Chapter 98. Google has published a measure for its own large collection of machines, the “ML productivity goodput” (Wongpanich and others, 2025), and the authors state clearly why they needed it: the usual measures of utilization were not sufficient.

Three more figures belong on the first page of every research cluster: the waiting time by size of the job, the share of jobs that end with an error of the infrastructure, and the time from the wish for a large training to its start. The last one leads to our next question.

## The cost of making room for a large job

Research wants to start its training on 64 of the machines of a larger cluster, 512 GPUs. All machines are busy. There are two ways to make room. We can **drain** the machines: they get no new jobs, and we wait until the present ones have ended. Or we can stop the running jobs and let them continue later. This is **preemption**. Which way is cheaper? Most people guess wrongly how long draining takes, so let us calculate it.

### How long does a running job still need?

Suppose that there are only two kinds of jobs. Half of them need 1 hour and half need 9 hours, so the mean is 5 hours. We look at a machine at a random moment. How long will its present job still need? “On average half of 5 hours” is the first idea, and it is wrong.

A machine that alternates between both kinds spends 1 hour of 10 with a short job and 9 hours of 10 with a long one. So at a random moment, we meet a long job with probability 0.9, although only half of the jobs are long. If we meet a job of length $t$, our moment lies anywhere in it with equal probability, so on average half of it remains. Together:

```math
0.1\cdot\frac12+0.9\cdot\frac92=0.05+4.05=4.1\text{ hours}.
```

This effect is known as the **inspection paradox**. Everybody knows it from the bus stop. If buses come irregularly, one arrives more often in a long gap than in a short one, simply because long gaps last longer.

Now the same with any distribution. Let $T$ be the length of a job and $\mathbb E[\cdot]$ the mean. The probability to meet a job of length $t$ is proportional to how frequent such jobs are *and* to $t$ itself. To turn this into probabilities, we divide by the sum of all these weights, which is $\mathbb E[T]$. A job of length $t$ has the mean remaining time $t/2$. So the mean of the remaining time $R$ is

```math
\mathbb E[R]=\frac{\mathbb E\big[T\cdot\tfrac T2\big]}{\mathbb E[T]}=\frac{\mathbb E[T^2]}{2\thinspace\mathbb E[T]} .
```

Check it: $\mathbb E[T^2]=(1^2+9^2)/2=41$, and $41/(2\cdot5)=4.1$. With $\mathbb E[T^2]=\mathrm{Var}(T)+\mathbb E[T]^2$ we can also see what makes it large:

```math
\mathbb E[R]=\frac{\mathbb E[T]}2+\frac{\mathrm{Var}(T)}{2\thinspace\mathbb E[T]} .
```

If all jobs have the same length, the variance is zero, and half of the length remains, as expected. The more the lengths vary, the longer is the rest. If the variance is larger than $\mathbb E[T]^2$, a job that is already running needs, on average, *more* time than a new one.

The formula needs a moment that has nothing to do with the jobs. If the scheduler looks for jobs that have just started, or for those that are almost finished, it meets another mixture.

### Waiting for the last one

The large training can start only when the *last* of the jobs has ended. The others finish earlier, and their machines stand idle until then. If $m$ jobs with $g$ GPUs each have the remaining times $R_1,\dots,R_m$, the start is at $\max_iR_i$, and the idle GPU-hours are

```math
g\sum_{j=1}^m\big(\max_iR_i-R_j\big).
```

Take four jobs with 8 GPUs each and the remaining times 1, 2, 3 and 10 hours. The start is after 10 hours, and the idle time is $8\cdot(9+8+7+0)=192$ GPU-hours. One slow job costs more than all others together.

How large is the maximum in general? For one important case we can calculate it by hand. If the remaining times are random with an exponential distribution and mean $\mu$, then the chance that a job ends in the next minute does not depend on how long it has been running. With $m$ jobs running, the first ends after $\mu/m$ on average, because $m$ independent chances are at work. Then $m-1$ are left, and the next end comes after another $\mu/(m-1)$, and so on. Adding all steps gives

```math
\mathbb E\Big[\max_iR_i\Big]=\mu\Big(1+\frac12+\frac13+\dots+\frac1m\Big).
```

For four jobs with $\mu=10$ hours this is $10\cdot2.083=20.8$ hours, twice the mean. For 64 jobs it is 4.7 times the mean. Real job lengths vary even more than the exponential distribution. Then the last job often comes close to the maximum time that the cluster allows. This is why clusters *have* a maximum time.

The next program calculates a realistic case. The lengths have a median of 6 hours and a long tail, and at most 72 hours are allowed. In 64 machines with 8 GPUs, jobs are found running at a random moment.

```python
import numpy as np

# Lab 99.A: freeing 512 GPUs for a large job in a busy cluster: drain or preempt with checkpoints.
r99a_rng = np.random.default_rng(9901)
R99A_JOBS, R99A_G = 64, 8                         # jobs occupying the 512 GPUs to be freed, 8 GPUs each
r99a_T = np.minimum(r99a_rng.lognormal(np.log(6.0), 1.2, 400_000), 72.0)   # runtimes (h), median 6 h, 72 h limit
r99a_p = r99a_T/r99a_T.sum()                       # a running job is found with probability proportional to its length
print(f"mean runtime {r99a_T.mean():.2f} h; mean residual of a running job E[T^2]/(2E[T]) = "
      f"{np.mean(r99a_T**2)/(2*r99a_T.mean()):.2f} h")
R = r99a_rng.choice(r99a_T, size=(2000, R99A_JOBS), p=r99a_p)*r99a_rng.random((2000, R99A_JOBS))   # residual runtimes
r99a_start = R.max(axis=1)                         # the reservation starts when the last job finishes
r99a_idle = R99A_G*np.sum(r99a_start[:, None] - R, axis=1)   # GPU-hours left idle while waiting
print(f"drain: reservation starts after {r99a_start.mean():.1f} h on average (p90 {np.quantile(r99a_start, .9):.1f} h); "
      f"{r99a_idle.mean():.0f} GPU-hours idle unless backfilled")
for r99a_ckpt in (0.5, 2.0):
    r99a_lost = R99A_JOBS*R99A_G*(r99a_ckpt/2 + 1/6)    # half an interval of work plus 10 min to stop and restart
    print(f"preempt with checkpoints every {r99a_ckpt} h: starts within minutes, {r99a_lost:.0f} GPU-hours of work lost")
```

| Way | The large job starts after | Lost GPU-hours |
|---|---|---|
| Wait for all | 64.5 hours on average (in one of ten cases more than 71) | 25,429 idle |
| Stop, jobs save every 2 hours | A few minutes | 597 |
| Stop, jobs save every 30 minutes | A few minutes | 213 |

The mean length of a job is 11.33 hours, but a *running* job still needs 14.88 on average, and the last of 64 needs almost the allowed 72. At 2.50 dollars per GPU-hour, the idle time costs $25{,}429\cdot2.50\approx63{,}600$ dollars, just for waiting.

### Draining with a better choice

The first row can be improved, and an interviewer will ask how. In a cluster of 256 machines, nobody forces us to take 64 *particular* ones. Take those that will be free first. The scheduler does not know the true rest, but it knows the promised limit of each job. In addition, it can fill the gaps with short jobs, which is backfilling again. The program assumes that people ask for 1.2 to 3 times the time that they need.

```python
import numpy as np

drain_rng = np.random.default_rng(9933)
RUNS, MACHINES, NEED = 2000, 256, 64

def running_jobs(shape):
    """Remaining time and remaining allowed time of jobs that are found running."""
    lengths = np.minimum(drain_rng.lognormal(np.log(6.0), 1.2, 200_000), 72.0)
    found = drain_rng.choice(lengths, size=shape, p=lengths / lengths.sum())
    done = found * drain_rng.random(shape)
    # people ask for 1.2 to 3 times the time they need, at most 72 hours
    limit = np.minimum(found * drain_rng.uniform(1.2, 3.0, shape), 72.0)
    return found - done, limit - done

left, allowed = running_jobs((RUNS, MACHINES))
some = np.tile(np.arange(NEED), (RUNS, 1))
by_limit = np.argsort(allowed, axis=1)[:, :NEED]
by_truth = np.argsort(left, axis=1)[:, :NEED]
SHORT = 2.0
print("machines chosen                 start after   idle GPU-hours   after filling")
for name, chosen in (("the first 64", some), ("smallest remaining limit", by_limit),
                     ("smallest true rest (oracle)", by_truth)):
    rest = np.take_along_axis(left, chosen, axis=1)
    start = rest.max(axis=1, keepdims=True)
    gap = start - rest
    # short jobs of two hours run in each gap as often as they fit
    unused = gap - SHORT * np.floor(gap / SHORT)
    print(f"{name:28s} {start.mean():10.1f} h {8 * gap.sum(1).mean():14,.0f}"
          f" {8 * unused.sum(1).mean():15,.0f}")
```

| Chosen machines | Start after | Idle GPU-hours | After filling with 2-hour jobs |
|---|---|---|---|
| Any 64 | 64.4 hours | 25,399 | 504 |
| Those with the smallest promised rest | 11.2 | 4,290 | 501 |
| Those with the smallest true rest (nobody knows it) | 3.3 | 886 | 449 |

The promised limits alone shorten the wait from 64 to 11 hours, although they are poor estimates. Better estimates would win a few hours more. The last column shows that filling removes almost all idle time, *if* there are enough short jobs and if they really end in time. But it does not shorten the wait. So the honest summary is: a clever drain costs few GPU-hours and much waiting, and preemption costs almost no waiting. If the machines must also stand close together in the network, the choice is smaller, and the wait lies between the first two rows.

### What a stop costs: two different agreements

How much is lost when a job is stopped? This depends on an agreement between the platform and the job, the **checkpoint contract**. There are two forms, and they should not be mixed up.

In the first, the job saves its state regularly, every $\tau$ hours, and may be stopped at any moment without notice. The stop comes at a random point of an interval, so on average $\tau/2$ hours of work are lost, plus the time $R_0$ for the restart. With $G$ GPUs, one stop costs $G(\tau/2+R_0)$ GPU-hours. For 512 GPUs, $\tau=0.5$ and 10 minutes for the rest, this is $512\cdot(0.25+0.167)=213$, the value in the table.

In the second, the platform sends a **warning** and then waits, for example two minutes. The job saves at once. Now no work is lost at all. The price is only the saving and the restart. With the same 10 minutes this is $512/6=85$ GPU-hours. In Slurm, this waiting time is called grace time. The job gets a signal at the beginning (SIGTERM, which a program can catch) and is ended by force when the time is over.

The second form is better, but it can fail. If the saving takes three minutes and the warning comes two minutes before the end, everything since the last regular checkpoint is lost. And a machine that breaks sends no warning. So a job uses both: regular saving against failures, and a saving after the warning against stops. A platform should test the contract. In the first hour of a job it sends a warning and looks whether a complete checkpoint appears. A job that does not pass is not allowed to borrow machines.

What if a job cannot save at all? Then a stop destroys everything since its start. By symmetry, this is on average as much as what still remains, here 14.88 hours. For 512 GPUs it is 7,600 GPU-hours. This is less than the 25,429 of the thoughtless drain and more than the 4,290 of the clever one. But the bill is paid by others, who had been promised that their jobs would run. So such jobs are drained, and only the others are stopped.

### How often should a job save?

Chapter 75 derives the best interval for failures. We now have two sources of trouble, and the calculation shows what a warning is worth.

Let saving stop the job for $\delta$ hours. Saving every $\tau$ hours costs the share $\delta/\tau$. Let the job be stopped without warning once in $P$ hours on average, and let it fail once in $M$ hours. Both destroy $\tau/2$ on average. Rates add, so trouble comes at the rate $\Lambda=1/P+1/M$ per hour. The share of lost time that depends on $\tau$ is

```math
f(\tau)=\frac\delta\tau+\Lambda\frac\tau2,\qquad f'(\tau)=-\frac\delta{\tau^2}+\frac\Lambda2=0\quad\Longrightarrow\quad\tau^\star=\sqrt{\frac{2\delta}\Lambda} .
```

An example: saving takes 1 minute, a stop comes every 6 hours, and a failure every 48. In minutes, $\Lambda=1/360+1/2880=0.003125$, so $\tau^\star=\sqrt{2/0.003125}=25$ minutes. With a warning, a stop no longer destroys work, and only the failures remain in the formula: $\tau^\star=\sqrt{2\cdot2880}=76$ minutes. So the warning makes stops harmless and in addition allows the job to save three times less often. The program simulates both, with 5 minutes for each restart.

```python
import numpy as np

stop_rng = np.random.default_rng(9934)
SAVE, RESTART = 60.0, 300.0
HOUR = 3600.0

def lost_share(interval, preempt_every, fail_every, warned, work=4e6):
    """Share of the time that is not useful. A warning lets the job save first."""
    t = done = saved = 0.0
    next_stop = t + stop_rng.exponential(preempt_every)
    next_fail = t + stop_rng.exponential(fail_every)
    while done < work:
        end = t + interval + SAVE
        event = min(next_stop, next_fail)
        if end <= event:
            t, done = end, done + interval
            saved = done
            continue
        if warned and next_stop < next_fail:
            # keep what was calculated until the warning, then save it
            done += min(max(event - t, 0.0), interval)
            saved = done
            event += SAVE
        done = saved
        t = event + RESTART
        next_stop = t + stop_rng.exponential(preempt_every)
        next_fail = t + stop_rng.exponential(fail_every)
    return 1 - done / t

P, M = 6 * HOUR, 48 * HOUR
print("save every   no warning   with warning")
for minutes in (10, 25, 60, 76, 180):
    a = [np.mean([lost_share(60 * minutes, P, M, w) for _ in range(12)])
         for w in (False, True)]
    print(f"{minutes:6d} min   {a[0]:9.1%}   {a[1]:11.1%}")
rate = 1 / P + 1 / M
print(f"best without warning {np.sqrt(2 * SAVE / rate) / 60:.0f} min, "
      f"with warning {np.sqrt(2 * SAVE * M) / 60:.0f} min")
```

| Saving every | Lost time without warning | With warning |
|---|---|---|
| 10 minutes | 12.0 % | 10.7 % |
| 25 | 9.4 | 5.9 |
| 60 | 12.2 | 4.3 |
| 76 | 13.9 | 4.2 |
| 180 | 26.1 | 5.1 |

The smallest values lie at the calculated intervals. The curve is flat around them, so a rough estimate is enough. Check one value by hand. Without warning at 25 minutes, saving costs $1/25=4.0$ percent, repeated work $0.003125\cdot12.5=3.9$ percent, and restarts $5\cdot0.003125=1.6$ percent, together 9.5.

### When everybody saves at once

The warning goes to 64 jobs in the same second. Each wants to write 84 gigabytes, the state of a model with 7 billion parameters (Chapter 75). Together these are 5.4 terabytes. If the common storage takes 20 gigabytes per second, this needs $64\cdot84/20=269$ seconds. The warning was 120 seconds long. So almost nobody finishes, *because* all obey. This is a **checkpoint storm**, and it slows down every other team that uses the storage.

The solution is to stop the jobs in groups. In 120 seconds the storage can take $120\cdot20=2{,}400$ gigabytes, that is, 28 jobs. With some reserve, use groups of 22. Each group needs 92 seconds, and three groups are finished after less than five minutes. It is also possible to write first to a disk inside the machine and then to copy slowly. But then the machine must not be given away before the copy is complete.

### Whom should one stop?

If several jobs could be stopped, choose the one with the smallest loss, that is, GPUs times hours since the last checkpoint. A job with 16 GPUs that saved 6 minutes ago loses 1.6 GPU-hours, and one with 8 GPUs that saved 2 hours ago loses 16. The smaller job is the more expensive victim.

If only the loss counts, however, the same job may be hit again and again. After five stops in one day its owner does not trust the platform any more. So there are limits: a minimum time in which a job is left in peace, and a maximum number of stops per day. Slurm has a setting for the first, `PreemptExemptTime`. Only the scheduler knows how often a job was hit, so only it can keep this promise.

## Fair sharing of several resources

### Fair with one resource: filling glasses

Four teams would like to have GPUs on Monday morning: fraud 16, forecast 24, search 60 and research 100. Together these are 200, and there are 128. What is fair?

Equal parts would be 32 for each. But fraud needs only 16, and forecast only 24. So $16+8=24$ GPUs are left over, and search and research still want more. We share the rest again: 12 for each, and both have 44. Everybody has either what they wanted or the same as the others who are not satisfied.

Think of four glasses of different size into which water flows at the same speed. When a glass is full, its water goes to the others. The result is called **max-min fairness**, because it makes the smallest amount as large as possible, then the second smallest, and so on. Two properties make it popular. Nobody can get more without taking from somebody who has as much or less. And a team that asks for more than it needs gains nothing that it could use.

If research has paid for twice as much, its glass fills twice as fast. After fraud and forecast are full, $128-16-24=88$ GPUs remain for search with weight 1 and research with weight 2. So search gets 29.33 and research 58.67. This is **weighted** max-min fairness.

### Several resources: whose share is larger?

Now the difficulty. The recommendations need many processor cores to prepare data and hardly any GPUs. The training needs the opposite. If each gets half of the GPUs and half of the cores, both halves are partly wasted. And if we compare, who has more, the one with 40 GPUs or the one with 900 cores?

A well-known answer is **dominant resource fairness** (DRF), from a paper by Ghodsi and others (2011). For each user, look at the share of every resource that they hold. The largest one is the user's **dominant share**. Then do max-min fairness with the dominant shares.

We use the example of the paper. The cluster has 9 processor cores and 18 GB of memory. One task of A needs 1 core and 4 GB, and one task of B needs 3 cores and 1 GB. A task of A takes $1/9$ of the cores and $4/18=2/9$ of the memory, so its dominant share is $2/9$ (memory). A task of B takes $3/9=1/3$ of the cores and $1/18$ of the memory, so its dominant share is $1/3$ (cores).

Let A have $x$ tasks and B have $y$. The dominant shares are equal if $\frac29x=\frac13y$, so $x=\frac32y$. How far can we go? For the cores, $x+3y=\frac92y\le9$, so $y\le2$. For the memory, $4x+y=7y\le18$, so $y\le2.57$. The cores are the tighter limit. The result is $y=2$ and $x=3$, and both have a dominant share of $2/3$.

This can be written as one formula. Let $s$ be the common dominant share, $d_{ur}$ what a task of user $u$ needs of resource $r$, as a share of the whole cluster, and $d_u=\max_rd_{ur}$. The user $u$ has $s/d_u$ tasks, and these use the share $s\thinspace d_{ur}/d_u$ of resource $r$. No resource may be used by more than 100 percent, so

```math
s=\frac1{\max_r\sum_ud_{ur}/d_u} .
```

For the cores the sum is $\frac{1/9}{2/9}+\frac{1/3}{1/3}=\frac12+1=\frac32$, and for the memory $1+\frac{1/18}{1/3}=\frac76$. The larger one is $\frac32$, so $s=\frac23$, as before.

The program contains both ideas, the glasses and this formula. It assumes tasks that can be cut into pieces of any size.

```python
def max_min(capacity, wishes, weights=None):
    """Fill all glasses at the same speed (times the weight) until each is full."""
    weights = weights or {u: 1 for u in wishes}
    given = dict.fromkeys(wishes, 0.0)
    thirsty = set(wishes)
    while thirsty and capacity > 1e-12:
        level = capacity / sum(weights[u] for u in thirsty)
        # how much more, per unit of weight, until the first glass is full?
        step = min([level] + [(wishes[u] - given[u]) / weights[u] for u in thirsty])
        for u in thirsty:
            given[u] += step * weights[u]
            capacity -= step * weights[u]
        thirsty = {u for u in thirsty if wishes[u] - given[u] > 1e-12}
    return {u: round(g, 2) for u, g in given.items()}

wishes = {"fraud": 16, "forecast": 24, "search": 60, "research": 100}
print("equal:   ", max_min(128, wishes))
print("weighted:", max_min(128, wishes, {"fraud": 1, "forecast": 1,
                                         "search": 1, "research": 2}))

def drf_level(capacity, needs):
    """Common dominant share when tasks can be cut into pieces of any size."""
    top = {u: max(d / c for d, c in zip(need, capacity)) for u, need in needs.items()}
    use = [sum(needs[u][r] / capacity[r] / top[u] for u in needs)
           for r in range(len(capacity))]
    share = 1 / max(use)
    return share, {u: share / top[u] for u in needs}

capacity = (9, 18)
truth = {"A": (1, 4), "B": (3, 1)}
share, tasks = drf_level(capacity, truth)
print("share", round(share, 3), "tasks", {u: round(x, 2) for u, x in tasks.items()})
# B lies: asks for more than it needs. Useful tasks are limited by the true needs.
for lie in ((3, 4), (4, 1), (3, 6)):
    _, got = drf_level(capacity, {"A": (1, 4), "B": lie})
    useful = min(got["B"] * l / t for l, t in zip(lie, truth["B"]))
    print("B claims", lie, "-> useful tasks", round(useful, 2))
```

The first lines confirm our glasses: 16, 24, 44, 44, and with weights 16, 24, 29.33, 58.67. Then B tries to cheat. It pretends that a task needs 4 GB instead of 1, or 4 cores instead of 3. The scheduler gives it machines according to the lie, but B can only use what its true tasks need. Instead of 2 useful tasks it gets 1.8, 1.5 and 1.5.

### The same, task by task

Real jobs cannot be cut. A job gets 8 GPUs or none. So schedulers approximate the formula by **progressive filling**: always give the next task to the user whose dominant share is the smallest, as long as it fits. The program does this for the example of the paper and for a cluster of three teams with 64 GPUs, 1,024 cores and 8 TB of memory.

```python
# Lab 99.B: dominant resource fairness by progressive filling, and why per-resource fairness is not enough.
def r99b_drf(capacity, demands, max_tasks=10_000):
    """Repeatedly give one task to the user with the smallest dominant share whose next task still fits."""
    cap = np.array(capacity, float); used = np.zeros_like(cap)
    tasks = {u: 0 for u in demands}
    for _ in range(max_tasks):
        shares = {u: max(tasks[u]*np.array(d)/cap) for u, d in demands.items()}
        fits = [u for u, d in demands.items() if np.all(used + np.array(d) <= cap + 1e-9)]
        if not fits:
            break
        u = min(fits, key=lambda v: shares[v])
        tasks[u] += 1; used += np.array(demands[u])
    return tasks, used/cap

# The example of Ghodsi et al.: 9 CPUs and 18 GB; A needs <1 CPU, 4 GB> per task, B needs <3 CPU, 1 GB>.
r99b_t, r99b_util = r99b_drf([9, 18], {'A': [1, 4], 'B': [3, 1]})
print(f"DRF on <9 CPU, 18 GB>: tasks {r99b_t}, utilization {np.round(r99b_util, 2).tolist()}")
# A cluster of 64 GPUs, 1,024 CPU cores and 8 TB of host memory shared by three teams.
r99b_cap = [64, 1024, 8192]
r99b_dem = {'training (8 GPU, 64 CPU, 512 GB)': [8, 64, 512], 'preprocessing (0 GPU, 32 CPU, 64 GB)': [0, 32, 64],
            'serving (1 GPU, 8 CPU, 256 GB)': [1, 8, 256]}
r99b_t, r99b_util = r99b_drf(r99b_cap, r99b_dem)
for u, n in r99b_t.items():
    d = np.array(r99b_dem[u])*n/np.array(r99b_cap)
    print(f"  {u:38s} {n:3d} tasks, shares GPU {d[0]:.2f} CPU {d[1]:.2f} memory {d[2]:.2f} (dominant {d.max():.2f})")
print(f"  utilization GPU {r99b_util[0]:.2f}, CPU {r99b_util[1]:.2f}, memory {r99b_util[2]:.2f}")
# Strategy-proofness: serving inflates its CPU demand to 64 per task. Does it gain tasks?
r99b_lie = dict(r99b_dem); r99b_lie['serving (1 GPU, 8 CPU, 256 GB)'] = [1, 64, 256]
print(f"  serving claims 64 CPU per task: {r99b_drf(r99b_cap, r99b_lie)[0]['serving (1 GPU, 8 CPU, 256 GB)']} tasks "
      f"(truthful: {r99b_t['serving (1 GPU, 8 CPU, 256 GB)']})")
```

| Team | Tasks | GPUs | Cores | Memory | Dominant share |
|---|---|---|---|---|---|
| Training | 5 | 0.62 | 0.31 | 0.31 | 0.62 (GPUs) |
| Preparation of data | 17 | 0 | 0.53 | 0.13 | 0.53 (cores) |
| Serving | 17 | 0.27 | 0.13 | 0.53 | 0.53 (memory) |

Why does the training have more than the others? At some point, cores and memory are almost used up. No task of the other two fits any more, but one of the training still does. Giving it takes nothing away from anybody, so it would be waste to refuse. At the end, 89 percent of the GPUs and 98 percent of the cores and the memory are used. When the serving claims 64 cores per task instead of 8, it gets 6 tasks instead of 17.

This program skips a user whose task does not fit and continues with the others. Some descriptions stop at the first task that does not fit. If somebody asks you to write the function, ask which one is meant.

### Why this rule and not another?

The paper names four properties that one would like to have, and shows that DRF has all of them. We go through them with short reasons. In all of them, tasks can be cut, each user needs something of every resource, and more tasks are always better.

**Nobody loses by sharing** (sharing incentive). With $n$ users, each could instead get an own cluster with $1/n$ of everything. There, a dominant share of $1/n$ is reached. Under DRF, $s\ge1/n$. In our formula, each term $d_{ur}/d_u$ is at most 1, because $d_u$ is the largest of the $d_{ur}$. So the sum over $n$ users is at most $n$, and $s$ is at least $1/n$.

**Nobody envies another** (envy-freeness). Suppose that I would rather have your allocation. Then it contains more of *every* resource that I need than mine, and in particular more of my dominant resource. So your share of this resource is above $s$. But all your shares are at most your dominant share, which is $s$. This is a contradiction.

**Nothing useful is left over** (Pareto efficiency). At the end, some resource is completely used, and everybody needs something of it. So nobody can grow without another shrinking.

**Lying does not help** (strategy-proofness). We only show the idea. To get more useful tasks, I need more of my dominant resource than the share $s$. If a lie gives me this, my claimed dominant share is higher than $s$, and since all are equal, all others have more than before too. But one resource was already completely used, and every user, including me, now holds more of what they need of it. That is impossible.

Other rules fail at least one of these. The simplest alternative adds up the shares of all resources and makes the sums equal (**asset fairness**). The paper gives an example. There are 30 units of each of two resources. User 1 needs $(1,3)$ per task, and user 2 needs $(1,1)$. Equal sums give user 1 six tasks, which use $(6,18)$, and user 2 twelve tasks, which use $(12,12)$. Both have a sum of 24, and the second resource is full. But user 2 now has 12 of each, while the own half of the cluster would have been 15 of each. So user 2 loses by sharing.

DRF has a weakness as well. If new machines are added to the cluster, the allocation of somebody may shrink. The authors show that no rule can avoid this and at the same time keep the first and the third property.

### Where the clean theory ends

With large jobs, equality is only approximate. If a job needs 8 GPUs, shares move in jumps of 8. DRF also says nothing about *time*. Research used nothing for a week and now wants much, and at this moment, DRF treats it like somebody who took everything during that week. If the demands change over time, the allocation can become very uneven over long periods, as Fikioris and others (2021) discuss for exactly this case. They describe a version that looks at everything that was given in the past. The half-life of Slurm is a simple practical form of the same idea.

GPUs are not equal either. Suppose that a new GPU is 3 times as fast for language models and 1.2 times as fast for the recommendations. If both teams get half of the old and half of the new ones, both are worse off than necessary. Better give the new ones to the language models, and more old ones to the recommendations. For this, one measures in *effective* speed. The scheduler Gavel (Narayanan and others, 2020) formulates known rules in this way as optimization problems. Its authors report improvements of up to 3.5 times in average completion time and similar measures.

And a training with twice as many GPUs is not twice as fast. Pollux (Qiao and others, 2020) therefore chooses the number of GPUs and the settings of the training together, and optimizes the goodput, which for them combines the speed with how much is learned per example. Themis (Mahajan and others, 2019) asks yet another question: how much later is my job finished compared with an own share of the cluster? It tries to make this ratio equal for all.

And fairness is not importance. If the fraud model must be repaired tonight, nobody wants to hear about equal shares. So all real systems put priority classes and reservations *above* the fair rule, and they limit who may use them.

### Quotas and borrowing

In daily life, teams do not think in dominant shares. They think: “We have 32.” This is a quota. A pure quota wastes machines, because what search does not use stands idle. So idle quota is lent, with one condition: the owner gets it back at once when it is needed.

The rule for a new job has three steps. If enough is free, the job starts. If it lies above the team's quota, it is marked as borrowed. If nothing is free and the job lies *within* the quota of its team, jobs of teams above their quota are stopped, the cheapest first. If nothing is free and the job lies above the quota, it waits.

```python
class Cluster:
    """Quotas with borrowing. Jobs: (name, team, GPUs, hours since the last save)."""
    def __init__(self, total, quota):
        assert sum(quota.values()) <= total
        self.total, self.quota, self.jobs = total, quota, []

    def used(self, team=None):
        return sum(j[2] for j in self.jobs if team in (None, j[1]))

    def over(self, team):
        return self.used(team) - self.quota[team]

    def victims(self, need):
        """Cheapest stops first, and only in teams that use more than their quota."""
        stopped, freed = [], self.total - self.used()
        while freed < need:
            taken = {t: sum(j[2] for j in stopped if j[1] == t) for t in self.quota}
            possible = [j for j in self.jobs if j not in stopped
                        and self.over(j[1]) - taken[j[1]] > 0]
            if not possible:
                return None
            job = min(possible, key=lambda j: j[2] * j[3])
            stopped.append(job)
            freed += job[2]
        return stopped

    def submit(self, name, team, gpus, unsaved=0.0):
        free = self.total - self.used()
        entitled = self.used(team) + gpus <= self.quota[team]
        if gpus <= free:
            self.jobs.append((name, team, gpus, unsaved))
            return "starts" + ("" if entitled else " on borrowed GPUs")
        if not entitled:
            return "waits (above its quota, nothing free)"
        stopped = self.victims(gpus)
        if stopped is None:
            return "waits"
        self.jobs = [j for j in self.jobs if j not in stopped]
        self.jobs.append((name, team, gpus, unsaved))
        lost = sum(j[2] * j[3] for j in stopped)
        names = [j[0] for j in stopped]
        return f"starts after stopping {names}, {lost:.0f} GPU-hours lost"

c = Cluster(128, {"research": 64, "search": 32, "fraud": 32})
for job in (("pretrain", "research", 64, 1.0), ("sweep1", "research", 16, 0.5),
            ("sweep2", "research", 16, 0.1), ("rank", "search", 24, 0.2),
            ("sweep3", "research", 16, 0.0), ("score", "fraud", 24, 0.0),
            ("index", "search", 16, 0.0)):
    print(f"{job[0]:9s} {job[1]:9s} {job[2]:3d} GPUs:", c.submit(*job))
print("in use:", {t: c.used(t) for t in c.quota}, "of", c.total)
```

Follow the output with a pencil. Research has a quota of 64 and uses it for `pretrain`. The two sweeps, which are series of runs with different settings, take 32 borrowed GPUs. Search uses 24 of its 32. Now 120 are in use and 8 are free. The third sweep needs 16 and would be borrowed, so it waits. Then fraud needs 24 of its own 32. Only 8 are free, so 16 must be given back. Both sweeps have 16. `sweep2` saved 6 minutes ago and loses 1.6 GPU-hours, `sweep1` would lose 8. So `sweep2` is stopped. At the end, search wants 16 more. This would be $24+16=40$, above its quota of 32, so it must wait, although it has 8 GPUs of its quota left.

The last case leads to many discussions with users. A job is all or nothing, so a team can be below its quota and still have to wait. The program leaves out something else: it only counts GPUs and ignores in which machines they are. In a real cluster, “16 are free” is not enough.

Real systems have the same few controls. In Kueue, a queue has a `nominalQuota`, the own part. A `borrowingLimit` says how much it may borrow at most, and a `lendingLimit` how much it lends at most. Queues that lend to each other form a cohort. An important detail in its documentation: stopping borrowed jobs to get the own part back (`reclaimWithinCohort`) is switched off by default. Then a team may wait for its own quota until the borrowers have finished. Whoever promises a guaranteed quota must switch it on.

Quotas invite tricks. A team keeps jobs running that do nothing, so that its use looks high and the quota is not cut. Or it splits one job into fifty. So judge by goodput and not by use, and count GPUs and not jobs. And a quota is a decision for a limited time. Once per quarter, somebody who knows the goals of the company must look at the numbers.

## From an experiment to a result that others can trust

### Running it again

Three weeks after her experiment, Ann is asked: “Your number was 0.412. I get 0.405. Who is right?” To answer, she must be able to run the old experiment again. For this, everything must be recorded that had an influence: the name of the data version, the program version, the container, the settings, the random seeds, and the kind and number of GPUs. In our registry, this is the content of the job, and its hash is the name of the experiment.

The settings contain a trap. People change a value on the command line, or a default value in a library changes with a new version. So the platform stores the *complete* settings that the program really used after everything was combined, and not the file that somebody edited. A program with changes that were never stored in the version control must either be stored completely or be marked as “cannot be repeated”.

What does “the same result” mean? Chapter 75 shows that additions in another order give slightly different numbers, and that thousands of training steps enlarge this. So one distinguishes three promises.

| Promise | What it means | What it costs |
|---|---|---|
| The same bits | Every number is identical | Fixed order of all calculations, usually slower |
| The same result within the usual scatter | A repeated run lies between those with other seeds | Several runs, so that the scatter is known |
| The same conclusion | “B is better than A” is confirmed | An independent repetition |

For daily work, the second is the useful one. If five seeds gave 0.402, 0.409, 0.411, 0.405 and 0.413, then 0.412 and 0.405 are the same result, and nobody is wrong. The first promise is worth its price when one searches for an error, or when somebody else must be able to check the training. A group of researchers has trained a model with a billion parameters so that every single step can be recalculated bit by bit on other, ordinary hardware (Open-1B, Donaghy and others, 2026).

### Tracking experiments

A tool for **experiment tracking** is a notebook that writes itself. Every run gets an entry with settings, curves, results and files, also the failed ones. MLflow is a well-known open tool. It keeps the small facts, such as settings and measured values, in one store, usually a database, and the large files in another. This division is sensible, because one searches in the first and only downloads from the second.

What do people do with it? Three questions come again and again. *What is different?* The tool compares two runs and shows only the settings that are unequal. *Which was the best?* Here the platform should help against self-deception. Whoever tries 200 settings and picks the best on the same test data has found luck too (the winner's curse, Chapter 96). So the tool shows next to the best value how many runs there were, and the final test uses data that nobody has looked at. *Has anybody tried this already?* This works only if failed experiments remain and have a sentence of explanation.

### Store it or calculate it again?

A registry tempts people to keep everything. Take a group that wants to understand a large language model. It would like to store what each of the 80 layers calculates for a billion words or parts of words (tokens). Each layer gives 8,192 numbers of 2 bytes per token. This is $10^9\cdot80\cdot8192\cdot2=1.3\cdot10^{15}$ bytes, or 1,310 terabytes.

Compare two prices, both assumptions. Storing costs 20 dollars per terabyte and month, so everything costs 26,200 dollars per month. Calculating it again needs one run of the model over the billion tokens. If 8 GPUs manage 20,000 tokens per second, it takes 13.9 hours or 111 GPU-hours, about 278 dollars. So storing pays only if the complete data are needed more than $26{,}200/278=94$ times a month. A single layer has 16.4 terabytes and costs 328 dollars a month. It pays from the second use on.

So one stores what is small and used often, here a few layers or a sample of the tokens, and for the rest the *recipe*: model, data, program, each with its hash. This works only if the calculation can really be repeated. What cannot be calculated again, such as the raw events, is never thrown away for this reason. The same comparison decides about old checkpoints, features and indexes. If somebody waits for the result, 13.9 hours are also a price.

If someone wants to publish the result, or give it to the next step, the run becomes an artifact in the registry. From there, the way leads to the customers.

## The release architecture: from checkpoint to production

### What lies between a trained model and a customer

The training is finished, and a checkpoint lies in the storage. It cannot be used yet. It contains things that only the training needs, its numbers are distributed over 64 files because 64 GPUs wrote them, and it knows nothing about prices, languages or forbidden contents. A **release pipeline** is a chain of steps that turns it into something that can answer customers. We follow the new recommendation model.

**Choosing.** Of the last ten checkpoints, the best is chosen on fixed tests (Chapter 95). The last one is not always the best.

**Converting.** The weights are arranged for the machines that will answer, perhaps 2 GPUs instead of 64. Perhaps they are stored with fewer bits, which is called quantization. Everything that belongs to the input is packed with them, for example the word list of a language model and the form of its prompts.

**Testing the converted model.** This is the step that people forget. They test the checkpoint, convert it, and release something that was never tested. But the conversion changes numbers. So all tests that decide run on exactly the files that will be released. A simple first test sends the same 1,000 requests to both forms and compares the answers.

**Safety and rules.** Does the model do something that it must not? Which filters stand before and behind it (Chapter 97)? The filters belong to the release, because a model was tested together with them.

**Machines.** The new model may need more memory or time than the old one. So it is checked in each region whether there is enough room. During the change, both versions run, and therefore one needs more machines than before *and* than after.

**Distribution.** The files are sent to all regions before the change, and each machine checks the hash.

**Steps to the customers.** First the model answers copies of real requests without anybody seeing the answers. This is a **shadow** test. Then it answers 1 percent of the real customers. This is a **canary**, named after the bird that warned miners of gas. Then the share grows. Chapter 76 explains how many requests such steps need.

### One thing, not seven

All parts of a release are recorded in one object: the hash of the weights, the recipe of the conversion, the settings of the server, the filters, the results of the tests, the approvals. A **release pointer** is one small entry that says which release is active in which region. A release changes the pointer, and going back changes it again.

Why so strict? Suppose that the model, the filter and the word list each have an own switch. Then there are $2^3=8$ combinations, and only two of them were ever tested. During a hurried repair at night, somebody will find one of the other six.

A new model also changes things for others. A language model that formulates its calls of tools a little differently breaks programs that read them. So users of the model are informed in advance, they can test the new version early, and for important ones their own tests are part of the gate.

And what if the new model is better on average, but costs more, writes longer and makes a rare grave mistake a little more often? Then a single number does not decide. Before the tests, one writes down limits that must not be crossed, for example the share of grave mistakes and the cost per answer, and compares the quality only among those that respect them. Whoever writes the limits after the results will find reasons for the favourite.

## Zero-downtime migration

### Why replacing is harder than building

Now to the old store. For each product and each customer it keeps numbers that the recommendation model reads: price, clicks in 7 days, last category, and so on, 400 features in total. The new store is faster, cheaper and has an owner. In a **migration**, a running system is replaced by another one. With **zero downtime**, nobody notices.

The new system was tested and works. Why is the change still dangerous? Because nobody knows completely what the old one *does*. Its rules are written in its code, in its data and in six years of small repairs. For a product without a price it returns −1. Nobody wrote this down, but the model has learned it. If the new store returns 0, no program fails. The model simply believes that the product is free.

There are three ways to replace something. In the **big bang**, one closes on Saturday, copies everything and opens on Sunday with the new system. The idea is attractive, since there is only one plan and no double work. But all errors appear at the same time and for all customers, and the way back is often closed after a few hours. In the **piecewise** way, one moves one part after the other, for example one country. And in the **parallel** way, both systems run at the same time on the same inputs, and the customers move slowly. For our store we combine the last two. The following table is the map for the rest of the chapter.

| Step | Who answers the customers? | What happens | What must be true before the next step? |
|---|---|---|---|
| 1. Inventory | Old | Find readers, writers and rules | Every reader has a name and an owner |
| 2. Follow | Old | New store receives all new changes | It lags by seconds, no gaps |
| 3. Copy | Old | The past is filled in | Every key is there or known to be deleted |
| 4. Compare | Old | Both answer, differences are examined | No unexplained difference in any segment |
| 5. Canary | Old, new for 1 % | Real customers, small damage possible | Healthy for a fixed time |
| 6. Cutover | New | All customers, old store still follows | Two weeks without need to go back |
| 7. Removal | New | Old store is switched off | – |

### Take stock first

Who writes into the old store, and who reads it? The documentation names three programs. The log of the accesses, collected for 35 days, shows nine. One of them runs only on the first day of the month, and it would have been missed with a week of logs. This is the inventory: every reader and every writer with owner, frequency, the features that they use and the speed that they need.

The inventory also saves work. Of the 400 features, perhaps 130 have not been read by anybody for months. They are not moved. They are switched off, and this is the cheapest part of the migration.

### Write down what must not change

Then we decide what “equal” means, for each feature: exactly the same value, or within a tolerance? How old may a value be? How fast must the answer come? What happens if a value is missing? These statements are the **invariants** of the migration. Together with the form of question and answer they are a **contract** between the store and its readers, and a contract can be tested automatically.

One rule protects the whole project: *move first, improve later*. While looking at the old rules, one finds nonsense. The feature “clicks in 7 days” counts double clicks twice. It is tempting to repair this in the new store at once. But then the two stores differ on purpose, and nobody can tell an intended difference from a mistake. So the new store counts double clicks twice, too. When the migration is finished, the repair comes as an own change with an own test, and the model is trained again.

### Keep the state of the migration in one place

A migration takes months. People go on holiday, programs start again. So the current state must not live in somebody's head or in a chat. It is an entry in durable storage, and it changes only if all conditions for the next step are true. Such a description with states and permitted transitions is a **state machine**.

```python
import json

STATES = ["built", "following", "copied", "shadow", "canary", "full", "old removed"]
GATES = {"following": ["log_connected"],
         "copied": ["copy_finished", "all_partitions_caught_up"],
         "shadow": ["parity_report_clean"],
         "canary": ["parity_per_segment", "capacity_ready", "way_back_tested"],
         "full": ["canary_healthy", "all_partitions_caught_up"],
         "old removed": ["days_at_full>=14", "no_reader_of_old", "backup_restored"]}

class Migration:
    """The state lives in durable storage, here a text; no program remembers it."""
    def __init__(self, storage):
        self.storage = storage
        storage.setdefault("state", json.dumps({"at": 0, "history": ["built"]}))

    def read(self):
        return json.loads(self.storage["state"])

    def _write(self, at, note):
        s = self.read()
        self.storage["state"] = json.dumps(
            {"at": at, "history": s["history"] + [note]})

    def advance(self, checks):
        at = self.read()["at"] + 1
        missing = [g for g in GATES[STATES[at]] if not checks.get(g)]
        if missing:
            return f"stays in '{STATES[at - 1]}', missing: {', '.join(missing)}"
        self._write(at, STATES[at])
        return f"now '{STATES[at]}'"

    def back(self, to, reason):
        now = self.read()["at"]
        if STATES[now] == "old removed":
            return "no way back: the old store is gone"
        if STATES.index(to) >= now:
            return "that is not a way back"
        self._write(STATES.index(to), f"back to {to} ({reason})")
        return f"back in '{to}'"

disk = {}
m = Migration(disk)
print(m.advance({"log_connected": True}))
print(m.advance({"copy_finished": True, "all_partitions_caught_up": False}))
print(m.advance({"copy_finished": True, "all_partitions_caught_up": True}))
print(m.advance({"parity_report_clean": True}))
print(m.advance({"parity_per_segment": True, "capacity_ready": True}))
m = Migration(disk)
print("a new program reads:", STATES[m.read()["at"]])
everything = {g: True for gates in GATES.values() for g in gates}
print(m.advance(everything), "|", m.back("shadow", "errors in one country"))
for _ in range(3):
    print(m.advance(everything))
print(m.back("full", "too late"))
```

The output tells a small story. The copy is finished, but one part of the log lags behind, so the state does not change. After the comparison, somebody forgot to test the way back, and the canary does not begin. Then the controlling program is started again, reads the state from the storage and continues at the right place. During the canary there are errors in one country, and the migration goes back to the comparison. At the end, after the old store has been removed, there is no way back, and the program says so. Every system has such a point of no return. The important thing is that it is written down, comes as late as possible, and is passed on purpose.

### Writing to both stores, and why it goes wrong

From step 2 on, the new store must receive every change. The obvious way is to extend the application: it writes to the old store and then to the new one. This is a **dual write**. It has two holes.

The first is the crash in between. The program has written the new price 1,299 to the old store. Then its machine dies. The new store keeps the old price, and nobody is informed. The other order of the two writes only exchanges the roles.

The second needs no crash at all. Two servers change the same price almost at the same time.

| Moment | Server 1 writes 1,299 | Server 2 writes 1,499 | Old store | New store |
|---|---|---|---|---|
| 1 | To the old store | | 1,299 | |
| 2 | | To the old store | 1,499 | |
| 3 | | To the new store | 1,499 | 1,499 |
| 4 | To the new store | | 1,499 | 1,299 |

Every single write was successful. The stores differ for ever, or until the price changes again. This is what makes the error so unpleasant. There is no error message, and most of the differences disappear by themselves, so that a small, changing number remains that everybody calls noise.

Could one not make both writes one transaction, all or nothing? If both stores support it, there are protocols for this (Chapter 70). They are slow, and each store then stops the other when it fails, which is the last thing one wants during a migration.

Is there not a clever repair after a crash? The program could start again and look at the old store: what is missing in the new one? A work from 2026 (Andreakis) proves by machine that this is impossible if one looks only at the source. There are two situations after a crash in which the source looks exactly the same. In one, the target has received the entry, and in the other it has not. Any rule that decides by the source alone must do something twice in the first case or lose something in the second. One must ask the *target*, or make it harmless to send twice.

### One log for both

The better way turns the thing around. The application writes to *one* place, and this place produces a **log**, a numbered list of all changes. Both stores read the same log. If one of them stands still for an hour, it reads on afterwards where it stopped. The number of an entry is called its **offset**. The order is the same for both, so the race in the table cannot happen.

Where does the log come from? Sometimes it exists already, because all events of the shop go through a system such as Kafka (Chapter 70). Otherwise there are two ways. With the **outbox**, the application writes its change and an entry “please send this” into the same database in one transaction, and a small program sends the entries. With **change data capture** (CDC), one does not change the application at all. Most databases keep a log of their own, in order to recover after a crash. A tool, for example Debezium, reads this internal log and publishes each change. This is attractive if the old application is six years old and nobody dares to touch it.

Reading the log has one weakness that we must expect. If a reader has applied entry 57 and crashes before it has noted “57 is done”, it will read 57 again. So entries can come twice. The receiver must be **idempotent**: doing it twice must have the same effect as once. “Set the price to 1,299” is harmless when repeated. “Add 1 to the clicks” is not. For this, the store remembers for each partition the last applied offset, in the same transaction as the value, and ignores everything up to it.

```python
import numpy as np

dual_rng = np.random.default_rng(9935)

def dual_write(writes, p_crash, p_swap):
    """The application writes to both stores itself, one after the other."""
    old, new = {}, {}
    k = 0
    while k < len(writes):
        key, value = writes[k]
        old[key] = value
        if k + 1 < len(writes) and dual_rng.random() < p_swap:
            # two servers write at once; their second writes arrive swapped
            key2, value2 = writes[k + 1]
            old[key2] = value2
            new[key2] = value2
            new[key] = value
            k += 2
            continue
        if dual_rng.random() >= p_crash:
            # with probability p_crash the server dies before this line
            new[key] = value
        k += 1
    return old, new

def from_log(writes, p_repeat):
    """Both stores read one numbered log. Entries may be delivered twice."""
    stores = []
    for _ in range(2):
        store, applied = {}, -1
        k = 0
        while k < len(writes):
            if k > applied:
                # an entry that was already applied is ignored
                key, value = writes[k]
                store[key] = value
                applied = k
            # sometimes the reader restarts and sees the last ten entries again
            k = max(k - 10, 0) if dual_rng.random() < p_repeat else k + 1
        stores.append(store)
    return stores

keys = dual_rng.integers(0, 20_000, 200_000)
# busy keys get two writes in a row, as when a customer clicks twice
keys[1::10] = keys[0::10]
writes = [(int(k), v) for v, k in enumerate(keys)]
differ = lambda a, b: sum(a.get(k) != b.get(k) for k in a.keys() | b.keys())
print("dual write, 1 crash in 1,000:      ", differ(*dual_write(writes, 1e-3, 0)))
print("dual write, 1 swapped pair in 1,000:", differ(*dual_write(writes, 0, 1e-3)))
print("one log, repeated deliveries:      ", differ(*from_log(writes, 1e-3)))
```

| Method | Keys that differ at the end, of 20,000 |
|---|---|
| Two writes, 1 of 1,000 with a crash in between | 19 |
| Two writes, 1 pair of 1,000 swapped | 1 |
| One log, with frequent repeated deliveries | 0 |

There were 200,000 writes, so about 200 crashes. Why are only 19 keys wrong? A mistake is repaired by the next write to the same key. Only a crash at the *last* write of a key remains, and with 10 writes per key this is one in ten. The swapped pairs do even less visible harm, because they matter only if both writes concern the same key. So a busy key looks fine, and the errors collect in the quiet ones, where nobody looks. This is worth remembering for the comparison later: do not compare only the popular products.

### Deletions

A customer's data are deleted. In the log stands: “customer 17: deleted”. The store removes the row. Ten minutes later a delayed old entry arrives, “customer 17: clicks = 5”, and the row is back. A deleted customer has risen from the dead.

So deleting must leave a mark, a **tombstone**, with the number of the change. The rule for every write is: an entry is applied only if its number is larger than the number stored with the row *or* with its tombstone. The tombstone may be removed when no older entry can arrive any more, for example after the log has been cleaned. During a migration, a deletion must reach both stores, and all copies made in between. A migration that brings deleted people back is not only a mistake but breaks the law in many places (Chapter 97).

### Filling in the past

The new store now receives all new changes. But a product whose price has not changed since March is missing. The past must be copied. This is a **backfill**. How can one copy a table that changes while it is being copied?

If the database can show a **snapshot**, a frozen picture of one moment, together with the offset of this moment, the answer is short. Copy the picture, and then read the log from exactly this offset. If one starts later, changes are lost. If one starts a little earlier, some entries are applied twice, which is harmless for a store that is idempotent. So in doubt, start earlier.

For a large table, a snapshot that is held open for ten hours is a burden for the source. There is an elegant alternative that Netflix described under the name DBLog (Andreakis and Papapanagiotou, 2020) and that Debezium has adopted. The table is read in small pieces, while the log goes on. The danger is in the piece. Look at one product.

| Moment | Source | What the copier does |
|---|---|---|
| 1 | Price 10 | Notes the position in the log: low mark |
| 2 | Price 10 | Reads the piece, sees 10 |
| 3 | Price changes to 12, entry in the log | |
| 4 | Price 12 | Notes the position: high mark |
| 5 | | Applies the log up to the high mark: 12 |
| 6 | | Writes the piece that it has read: 10 (wrong!) |

The remedy is one line. Before step 6, the copier throws away every row of the piece whose key appears in the log between the two marks. For these keys, the log knows better. The two marks are called **watermarks** here. (The word has a second meaning. In stream processing, a watermark says up to which moment the events have probably arrived, see Chapter 70.)

```python
import random

class Source:
    """A table and its change log. Every change gets the next position in the log."""
    def __init__(self, rows):
        self.rows, self.log = dict(rows), []

    def write(self, key, value):
        # value None means: delete the row
        if value is None:
            self.rows.pop(key, None)
        else:
            self.rows[key] = value
        self.log.append((key, value))

def copy_live(seed, watermark, size=40, chunk=5):
    r = random.Random(seed)
    src = Source({k: ("old", k) for k in range(size)})
    sink, read_to = {}, 0

    def traffic(n):
        for _ in range(n):
            k = r.randrange(size)
            src.write(k, None if r.random() < 0.3 else ("new", len(src.log)))

    def follow_log(upto):
        nonlocal read_to
        for key, value in src.log[read_to:upto]:
            if value is None:
                sink.pop(key, None)
            else:
                sink[key] = value
        read_to = upto

    for start in range(0, size, chunk):
        low = len(src.log)
        traffic(r.randrange(4))
        rows = {k: src.rows[k] for k in range(start, start + chunk) if k in src.rows}
        traffic(r.randrange(4))
        high = len(src.log)
        follow_log(high)
        if watermark:
            # the log knows better about every key that it mentions in between
            touched = {key for key, _ in src.log[low:high]}
            rows = {k: v for k, v in rows.items() if k not in touched}
        sink.update(rows)
    follow_log(len(src.log))
    wrong = sum(sink.get(k) != src.rows.get(k) for k in range(size))
    risen = sum(k in sink and k not in src.rows for k in range(size))
    return wrong, risen

for watermark in (False, True):
    results = [copy_live(s, watermark) for s in range(2000)]
    bad = sum(w > 0 for w, _ in results)
    print(f"watermarks {watermark!s:5s}: {bad} of 2000 copies are wrong, "
          f"{sum(d for _, d in results)} deleted rows have come back")
```

Without the marks, 1,317 of 2,000 small copies end with at least one wrong row, and 658 deleted rows have come back. With them, all 2,000 are right. This is a test and not a proof. The proof exists: in 2026 the correctness of the method was shown with a program that checks proofs, first for the original form (Andreakis, 2026) and then for several variants, among them two modes of Debezium. The condition that is easily violated is hidden in the word “key”. The table needs a unique key that does not change.

Backfills are recalculated often, because the first attempt contains a mistake. So write each day or each piece as a whole and replace it, instead of adding rows. Then the second attempt does not count anything twice.

**How long does it take to catch up?** The copy takes $H$ hours. During this time, $\lambda$ entries per second arrive in the log, so $\lambda H$ are waiting. (If the log is read during the copy, the backlog is smaller.) If the new store can apply $\mu$ entries per second, the backlog shrinks by $\mu-\lambda$ per second, because new ones keep coming. So catching up takes

```math
\frac{\lambda H}{\mu-\lambda} .
```

With $H=10$ hours, 4,000 new entries per second and a speed of 6,000, this is $4000\cdot10/2000=20$ hours, twice as long as the copy. With a speed of 4,400 it would be 100 hours. And the log must keep its entries long enough. The first entry that we need is as old as the copy when we begin to read. While we catch up, the entries that we read become younger, since we read faster than new ones arrive (Exercise 99.25). So the log must keep its entries at least for the duration of the copy, with a reserve for interruptions. If it deletes them after 24 hours and the copy takes 30, there is a gap that nobody can fill, and the copy must begin again.

**Copy the old values or calculate them again?** Prices are simply copied. For “clicks in 7 days” there is a choice. One can copy the old counter, with all its hidden rules, or calculate it again from the raw clicks. The second is cleaner, and it shows whether one has understood the rules. But it must treat time windows, late events and missing values in the same way as before. A third way works for short windows. Let the new store count for 7 days, and it is full by itself. For a window of 90 days, this is too long.

### Check both log partitions before cutover

A large log is divided into **partitions**, separate lists that can be read at the same time. Each has its own offsets. The current feature store has applied partition A through offset 120 and partition B through 45. The new store reports 122 and 43. Is it ready?

Somebody adds the numbers for a display: 165 on both sides. All is green, and it is wrong. In partition B, the new store lacks two entries. Being ahead in A does not help, because these are other products. So the required position is a *pair*, $(120,45)$, and both numbers must be reached.

“Reached” has a precise meaning as well. The reported number says: *everything* up to here is applied. If entry 45 arrives before 44, the store may not report 45. Until 44 has come, it stays at 43, and the gap is noted.

What could be in the two missing entries? Perhaps 44 is a deletion, and 45 is the first price of a new product. A test that counts rows would find the same number on both sides, one too many and one too few. So one compares keys, values, missing values and deletions in this partition, and not only the counts.

One more trap: the new store is at 122 in A, and the old one at 120. If we compare now, they may differ although both are right, because they show different moments. For a fair comparison, both must be read at the same position, for example from a recorded piece of the log. And after the cutover, the old store goes on reading the log. Otherwise it is out of date after an hour, and the way back leads into the past.

```python
required = {"A": 120, "B": 45}

def reached_cutover(applied_through, required_through):
    return all(applied_through.get(partition, -1) >= offset
               for partition, offset in required_through.items())

unready = {"A": 122, "B": 43}
assert sum(unready.values()) == sum(required.values())
assert not reached_cutover(unready, required)
assert not reached_cutover({"A": 122}, required)
assert reached_cutover({"A": 122, "B": 45}, required)
```

The first check shows the equal sums. The others show that a partition that lags and a partition that is not reported at all both stop the cutover.

### Changing the form without breaking the readers

In the new store, prices are kept in dollars and not in cents. If all programs changed at the same second, this would be simple. They never do. So the change is divided into steps, and in each step the old and the new programs both understand everything that is written. This is **expand and contract**. Chapter 76 shows its three steps for a renamed field. Here we add the question of who must be updated first.

| Kind of compatibility | Meaning | Who is updated first |
|---|---|---|
| **Backward** | New readers understand old data | The readers |
| **Forward** | Old readers understand new data | The writers |
| **Full** | Both | Any order |

An added field with a default value is compatible in both directions. Old readers ignore it, and new readers use the default if it is missing. Renaming a field, changing its unit or using its number again for something else is compatible in no direction. So instead of changing the meaning of `price`, one adds `price_dollars`, and `price` lives on in cents until its last reader is gone. A **schema registry**, a service that keeps the forms of all messages, can check this for every change before it is accepted. The registry of Confluent checks the backward direction if nothing else is set.

But a registry checks forms and not meanings. A field “price: number” that contains dollars since yesterday passes every check. Only a comparison of values finds it.

A careful treatment of this subject is the description of F1, the database behind Google's advertising (Rae and others, 2013). Its servers never change to a new form at the same moment. The authors show that many ordinary changes would then damage the data, for example when one server already maintains a new index and another does not know it yet. Their solution is a chain of small steps, chosen so that each two neighbouring versions tolerate each other, and the rule that no server may be more than one step behind. The idea is useful everywhere: do not ask “is the new version right?”, but “are the old and the new one right *together*?”

### Compare in four layers

Both stores are filled and follow the log. Now both are asked, and only the old answer is used. How should one compare?

First **feature by feature**. Numbers that can be counted must be equal. For others there is a tolerance, which we derive in the next section. Pay special attention to missing values, to zero, to rounding, to time zones and to the edges of time windows. These are the places where two honest programs differ.

Then **the complete list of 400 features** for a real request, because a single one may be right and come from the wrong customer.

Then **the predictions**. The same model gets both lists. How far apart are the scores, and how many of the first ten products are the same? This tells us which differences matter. A feature with 2 percent wrong values may change nothing, if the model hardly uses it. The opposite conclusion is not allowed. If the predictions agree although a feature is wrong, two mistakes may cancel today and not tomorrow. So each difference is explained, and the predictions only decide the order of the work.

At last **the behaviour under load**: how long does the answer take, also for the slowest 1 percent?

If two things change at once, for example the store *and* the server of the model, they must be separated. With two parts there are four combinations.

| | Old server | New server |
|---|---|---|
| Old store | 0.0 % differ (the reference) | 0.3 % |
| New store | 2.0 % | 2.3 % |

Here the store causes 2.0 points and the server 0.3, and together they give the sum. If the lower right corner showed 6 percent, the two would disturb each other, and testing them one by one would not have found it. This is a **factorial** design (Chapter 96).

Asking both stores while only the old answer counts is called a **dual read** or **shadow read**. It must not slow down the customer. So the program sends the second question without waiting for the answer, asks only for a sample, and gives up after a short time. Copies of requests must also never *do* anything. A copied “buy” would buy twice. And the copy contains the same personal data as the original, so the new system needs the same protection from the first day.

### Letting customers in, step by step

Now real answers come from the new store, first for 1 percent. How are these customers chosen? If the program draws anew for each request, a customer sees sometimes the one store and sometimes the other. With a share of 25 percent and ten requests per visit, both appear in $1-0.25^{10}-0.75^{10}=94$ percent of the visits. If a price then differs, it jumps back and forth on the screen.

So one calculates a hash of the customer number, which gives a fixed place between 0 and 9,999. At 1 percent, places below 100 use the new store, at 5 percent places below 500. Nobody is sent back when the share grows, and the same customer always gets the same answer.

```python
import hashlib

def uses_new(customer, percent, salt="feature-store-1"):
    """The same customer always lands at the same place between 0 and 9999."""
    digest = hashlib.sha256(f"{salt}:{customer}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 10_000 < 100 * percent

customers = range(100_000)
before = set()
for percent in (1, 5, 25, 100):
    now = {c for c in customers if uses_new(c, percent)}
    print(f"{percent:3d}%: {len(now):6d} customers on the new store, "
          f"{len(before - now)} sent back by the step")
    before = now
one, two = ({c for c in customers if uses_new(c, 5, s)} for s in ("a", "b"))
print("in both of two independent 5% groups:", len(one & two))
for share in (0.05, 0.25):
    both = 1 - share ** 10 - (1 - share) ** 10
    print(f"drawn per request at {share:.0%}: {both:.0%} of visits with "
          "10 requests see both stores")
```

A second migration needs another secret word, called a **salt**, in the hash. Otherwise the same unlucky 1 percent would be the test persons of every project. With two different salts, two groups of 5 percent have about $100{,}000\cdot0.05^2=250$ people in common, as chance wants it. The program finds 240.

Before each step, ask two questions about capacity. Does the new store have enough machines for the next share *and* for the case that a region fails? And are its **caches** warm? A cache is a fast memory for frequent answers. In the old system, 95 percent of the questions are answered from the cache and 5 percent reach the disk. In a new one with an empty, **cold** cache, *all* reach the disk, which is 20 times as many. A disk that was planned for the normal case collapses at the moment of the cutover. So the cache is filled in the shadow phase, and one increases slowly.

The share itself, the state of the **ramp**, is an entry in durable storage, like the state of the migration. If a program starts again and assumes “25 percent” because that is written in its file, while 100 percent are already moved, it sends three quarters of all customers back.

Two kinds of signals stop a step. Hard ones act by themselves, without asking anybody: errors above a limit, answers that are too slow, wrong permissions. For softer ones, such as fewer purchases, one needs time and statistics (Chapter 76).

### Going back, and the state that the new one has written

“We can go back at any time” is easily said. It is true only if the old store has continued to follow the log, if its machines are still there, and if nothing exists that only the new store knows.

The last point is the difficult one. Suppose that after the cutover the new store also accepts writes, and it keeps customer profiles in a new form with 256 numbers instead of 128. The old store cannot read them. If we go back after three days, three days are missing. There are two honest solutions. Either the new store writes both forms until the end of the waiting time, or no new abilities are used before the old store is gone. The third way, “we will convert it if it happens”, should at least have been tried once.

Going back must be practised, in the real system, at a quiet hour, before the canary. A rollback that has never been carried out is a hope.

If only something small is wrong, going forward can be better than going back: repair the new store and leave the customers there. The choice depends on the damage per minute, on how well the cause is understood, and on what would be lost by going back.

### Two special cases: vectors and learning

**Vectors.** The search for similar products uses vectors that a model has calculated, and an index over them (Chapters 73 and 82). Vectors of two models cannot be mixed, as Chapter 73 shows with a small example. So the new index is built completely beside the old one. Products that appear during the construction are written into both, and deletions too. At the end, the index and the model that turns a question into a vector are switched *together*, as one release. For the comparison, one looks at how many of the first 100 products are the same, and also which products only one of the two can find at all.

**Learning.** This is the contamination of the feedback loop. The new system shows other products, people click on other products, and tomorrow's model learns from these clicks. So the migration changes the training data of models that have nothing to do with it (Chapter 72). During the test phase, models are therefore either not trained anew, or trained separately for each group. Each log entry notes which system has answered. And if a product was not shown by the new system, it is not a product that nobody wanted. It must not become a negative example.

### Removing the old one

After the cutover, everybody is tired, and the project is called finished. The old store runs on, costs 40,000 dollars a month (our assumption) and is attacked by every new security hole. Half a migration is worse than none, because now there are two systems to look after. So the removal is a part of the plan from the first day, with a name and a date.

How does one find out that nobody needs it any more? Look at the access log again, for longer than the longest rhythm, so at least a full month plus some days. Then make it unavailable for one hour, at a time when people are at work, and see who complains. This is known as a **scream test**. Then for a day. Then stop writing to it. Then make a last backup, *restore* it once to be sure that it can be read, and give it a date for its deletion. Only then the store is removed, together with its program, its settings and its switches.

**Adapters**, small programs that translate between the old and the new form, are useful during the change. The new store can, for example, return −1 for missing prices as the old one did. Each adapter gets a date on which it ends. If the date is moved, somebody must sign for it. We will see soon what can happen when old code stays where it is.

### When a hundred teams must move

Sometimes the difficulty is not one critical system but a hundred readers in a hundred programs. The first twenty move gladly. The last ten have no time, no owner or a good reason. Three things help. The platform team changes the programs of others by itself, as far as it can, and only asks for a check. It publishes for everybody a list of who has moved. And it changes the default, so that new programs cannot use the old way any more.

Language models have made the first of these cheaper. Engineers at Google describe that they reduce the time for such changes of code noticeably (Nikolov and others, 2025). A report from Bloomberg (Corchero and others, 2026) gives numbers from two campaigns over thousands of code collections: 2,333 proposed changes, of which 729 led to finished migrations. The authors' lesson is that writing the change had become the easier part. The bottleneck was that the owners had to review, test and install it. It went faster where the pipeline could check a change by itself before a person saw it.

### The whole migration in one program

The last program of this section puts everything together in a small form: one log, an old store with prices in cents, and a new one with prices in dollars, tombstones and offsets. While the shop goes on, the past is copied, both are compared, customers move in steps, and the new store fails in the middle. It uses the function `uses_new` from the program before.

```python
import random
from decimal import Decimal

mig = random.Random(9937)
PRODUCTS = 3000

class OldStore:
    """Price in cents; a product without a price gives -1."""
    def __init__(self):
        self.rows, self.applied = {}, 0

    def follow(self, log, upto):
        for product, cents in log[self.applied:upto]:
            self.rows.pop(product, None)
            if cents is not None:
                self.rows[product] = cents
        self.applied = max(self.applied, upto)

    def feature(self, product):
        return self.rows.get(product, -1)

class NewStore:
    """Price in dollars, with the position of the last change of each product."""
    def __init__(self):
        self.rows, self.applied, self.missing, self.broken = {}, 0, 0, False

    def put(self, product, cents, position):
        # an older entry never replaces a newer one; a deletion stays as a mark
        if position > self.rows.get(product, (None, -1))[1]:
            dollars = None if cents is None else Decimal(cents) / 100
            self.rows[product] = (dollars, position)

    def follow(self, log, upto):
        for position in range(self.applied, upto):
            self.put(*log[position], position)
        self.applied = max(self.applied, upto)

    def feature(self, product):
        if self.broken:
            raise TimeoutError
        dollars = self.rows.get(product, (None, -1))[0]
        return self.missing if dollars is None else int(dollars * 100)

def changes(n):
    return [(mig.randrange(PRODUCTS),
             None if mig.random() < 0.05 else mig.randrange(100, 9999))
            for _ in range(n)]

log, old, new = [], OldStore(), NewStore()
log += changes(20_000)
old.follow(log, len(log))
# Copy: a snapshot with its position in the log, then the log from that position.
snapshot, position = dict(old.rows), len(log)
log += changes(500)
for product, cents in snapshot.items():
    new.put(product, cents, position - 1)
new.applied = position

def tick(percent):
    """Some changes and requests. Returns (shadow mismatches, fallbacks, wrong)."""
    log.extend(changes(200))
    old.follow(log, len(log))
    new.follow(log, len(log))
    differ = fallbacks = wrong = 0
    for _ in range(2000):
        customer, product = mig.randrange(100_000), mig.randrange(PRODUCTS)
        truth = answer = old.feature(product)
        try:
            other = new.feature(product)
            differ += other != truth
            if uses_new(customer, percent, "price"):
                answer = other
        except TimeoutError:
            fallbacks += uses_new(customer, percent, "price")
        wrong += answer != truth
    return differ, fallbacks, wrong

steps, stage, seen_wrong = [0, 1, 5, 25, 100, 100, 100], 0, 0
for hour in range(1, 13):
    new.broken = hour == 5
    differ, fallbacks, wrong = tick(steps[stage])
    seen_wrong += wrong
    note = "next step"
    if differ:
        note = "missing price is 0 instead of -1: repaired"
        new.missing = -1
    elif fallbacks:
        note = "new store fails: back to 0%"
    print(f"hour {hour:2d}: {steps[stage]:3d}% new, {differ:3d} differences, "
          f"{fallbacks:3d} answered by the old store, {wrong} wrong | {note}")
    stage = stage if differ else 0 if fallbacks else min(stage + 1, 6)
print("wrong answers that customers saw:", seen_wrong)
```

| Hour | Share of the new store | What happens |
|---|---|---|
| 1 | 0 % | 90 of 2,000 comparisons differ: missing prices are 0 and not −1 |
| 2 | 0 % | The adapter is repaired, no difference |
| 3–4 | 1 %, 5 % | No difference |
| 5 | 25 % | The new store fails, the old one answers 505 requests, back to 0 % |
| 6–9 | 0 %, 1 %, 5 %, 25 % | A second attempt, slowly again |
| 10–12 | 100 % | No difference |

During the twelve hours the customers saw no wrong answer. Look at what made this possible. The mistake with the missing price was found in the shadow, before any customer was concerned. The failure at 25 percent was harmless because the old store still followed the log and could answer at once. And after the failure, the steps began again at zero and not at 25 percent.

The program is a toy. It has one partition, no network, and the old store is right by definition. In reality one first has to find out which of the two is wrong.

## How much shadow traffic proves parity

**Parity** means that both systems behave in the same way. On Friday, the display says: “20,000 comparisons, 0 differences”. May we continue? This is a natural question in an interview about migrations, and the answer needs only a little probability.

### What zero differences tell us

Suppose that a share $p$ of all requests would show a difference. If we compare one random request, we see nothing with probability $1-p$. With $n$ independent requests, we see nothing at all with probability $(1-p)^n$. We now ask: how large could $p$ be, without zero differences being a surprise? As usual, we call a result surprising if its probability is below 5 percent. The limit is where

```math
(1-p)^n=0.05\quad\Longrightarrow\quad n\ln(1-p)=\ln0.05=-3.0 .
```

For small $p$, $\ln(1-p)\approx-p$, so $p\approx3/n$. This is the **rule of three**. After 500 comparisons without a difference, up to $3/500=0.6$ percent of the requests may still be wrong. After 20,000 it is 0.015 percent. Zero differences never prove that there are none. They give an upper limit.

In the other direction, it tells us how many we need. To be able to say “less than 0.1 percent”, we need $3/0.001=3{,}000$ comparisons without a difference. (The exact calculation gives 2,995.) If a difference does appear, the statement is no longer possible, and one looks for the cause instead of drawing more.

### Small groups hide

The limit of 0.015 percent sounds excellent. But it is about *all* requests together. Mistakes are not spread evenly. They sit in one corner: the rounding in one currency, the default value on one kind of telephone, the late events of one country.

Suppose that a corner contains the share $q$ of the traffic, and that a share $m$ of its requests is wrong. Then a random request shows the mistake with probability $qm$, and with $n$ comparisons we find it with probability

```math
1-(1-qm)^n .
```

If we take $n_h$ comparisons *from this corner*, it is $1-(1-m)^{n_h}$, and the small number $q$ has disappeared. This is **stratified sampling**: the traffic is divided into segments, and each segment gets its own number of comparisons.

The program has 40 segments of very different size, for example countries times kinds of devices. In the smallest, 10 percent of the requests are wrong. The second part concerns rounding, and we come to it in a moment.

```python
# Lab 99.C: parity testing for a migration. Detecting a segment-specific bug, and floating-point tolerances.
r99c_rng = np.random.default_rng(9921)
R99C_SEGMENTS = 40                                   # e.g. country x platform cells
r99c_share = 1/np.arange(1, R99C_SEGMENTS + 1)**2; r99c_share /= r99c_share.sum()   # Zipf-like traffic shares
r99c_bad = int(np.argmin(r99c_share))                # the bug hits the smallest segment
R99C_RATE = 0.1                                      # share of that segment's requests whose features differ
R99C_BUDGET = 20_000                                 # shadow comparisons per day
print(f"buggy segment carries {100*r99c_share[r99c_bad]:.3f}% of traffic")
r99c_uniform = 1 - (1 - r99c_share[r99c_bad]*R99C_RATE)**R99C_BUDGET
r99c_strat = 1 - (1 - R99C_RATE)**(R99C_BUDGET//R99C_SEGMENTS)
print(f"P(detect) with uniform sampling {r99c_uniform:.3f}; with {R99C_BUDGET//R99C_SEGMENTS} samples per segment {r99c_strat:.3f}")
r99c_sim = np.mean([np.any(r99c_rng.random(r99c_rng.binomial(R99C_BUDGET, r99c_share[r99c_bad])) < R99C_RATE)
                    for _ in range(4000)])
print(f"simulated uniform detection {r99c_sim:.3f}; zero mismatches in 500 samples of a segment bound its rate below {3/500:.3f}")

# Floating point: the same 4,096-term feature sum computed in two orders in float32.
r99c_x = r99c_rng.lognormal(0, 1, (2000, 4096)).astype(np.float32)
r99c_a = r99c_x.sum(axis=1, dtype=np.float32)
r99c_b = r99c_x[:, ::-1].cumsum(axis=1, dtype=np.float32)[:, -1]          # sequential sum in reverse order
r99c_rel = np.abs(r99c_a - r99c_b)/np.abs(r99c_a)
r99c_u = np.finfo(np.float32).eps/2
r99c_tol = 4096*r99c_u                                # worst-case bound n*u for a recursive sum of positive terms
print(f"reordering: {np.mean(r99c_a != r99c_b):.3f} of features differ bitwise; max relative difference {r99c_rel.max():.2e}; "
      f"bound n*u = {r99c_tol:.2e}")
r99c_bugged = r99c_b*(1 + 1e-3)                       # a real semantic change of 0.1%
print(f"tolerance n*u flags reorderings in {np.mean(r99c_rel > r99c_tol):.3f} of features and the 0.1% change in "
      f"{np.mean(np.abs(r99c_a - r99c_bugged)/np.abs(r99c_a) > r99c_tol):.3f}")
```

| Plan with 20,000 comparisons per day | The mistake is found on this day |
|---|---|
| Drawn from all requests | with probability 0.538 (0.553 in the simulation) |
| 500 from each of the 40 segments | with probability practically 1 |

The smallest segment has 0.039 percent of the traffic. So among 20,000 random requests there are only about 8 from it, and less than one is wrong. The equal division spends the same effort and finds it at once.

What are the segments? Everything along which rules can differ: country, currency, device, language, new and old customers, products with and without price, the time of day. If a segment is so small that a day does not offer 500 requests, one collects for longer, repeats old requests from the log, or builds artificial ones.

### Practice finding a rare migration error

A new feature program differs from the old one in 10 percent of the requests from one region, and this region has 0.1 percent of the traffic. Assume that the compared requests are independent. A request drawn from all traffic shows the difference with probability $0.001\cdot0.10=0.0001$. With 1,000 of them, the chance to see it at least once is $`1-(1-0.0001)^{1000}\approx9.5\%`$. With only 30 requests *from the region itself*, it is $`1-0.9^{30}\approx95.8\%`$.

For another question, equal samples per segment mislead. How large is the share of wrong answers in the whole shop? Suppose that three segments have 90, 9 and 1 percent of the traffic, and that 500 comparisons in each gave 0, 1 and 60 differences. The simple mean of the three rates is $(0+0.2+12)/3=4.07$ percent. But the segment with 12 percent is tiny. Each rate must be weighted with its share of the traffic: $0.9\cdot0+0.09\cdot0.002+0.01\cdot0.12=0.14$ percent. So the plan finds the problem, and the weights say how much it matters for all.

And no sample finds what did not happen in it. A comparison in March says nothing about the end of the year, the change to summer time or the day of the big sale. For these, one replays a recorded old day.

### Ten requests of one customer are not ten comparisons

The formulas assume independent comparisons. Often a mistake belongs to a customer and not to a request, for example a history that was copied incompletely. Then all requests of this customer are wrong, and those of the others are right. If 1 percent of the customers are affected, the number of *customers* counts. The program keeps 500 comparisons and divides them among fewer and fewer customers. It also contains the numbers of the sections before.

```python
import numpy as np
from math import ceil, log

parity_rng = np.random.default_rng(9936)

def needed(rate, miss=0.05):
    """Independent comparisons so that a bug with this rate stays unseen with `miss`."""
    return ceil(log(miss) / log(1 - rate))

print("comparisons needed:", {r: needed(r) for r in (0.1, 0.01, 0.001)})

def seen(customers, each, bad_share, runs=20_000):
    """The bug hits whole customers. How often does the sample contain one of them?"""
    hit = parity_rng.random((runs, customers)) < bad_share
    return hit.any(axis=1).mean()

for customers, each in ((500, 1), (50, 10), (10, 50)):
    print(f"{customers:3d} customers with {each:2d} requests: "
          f"bug in 1% of the customers seen with probability "
          f"{seen(customers, each, 0.01):.2f}")

# Estimate the rate for all traffic from equal samples per segment.
share = np.array([0.90, 0.09, 0.01])
found, sampled = np.array([0, 1, 60]), np.array([500, 500, 500])
rate = found / sampled
print("rate per segment:", rate.tolist())
print(f"plain mean {rate.mean():.2%}, weighted by traffic {share @ rate:.2%}")
```

| Customers | Requests of each | The mistake is found |
|---|---|---|
| 500 | 1 | 0.99 |
| 50 | 10 | 0.40 |
| 10 | 50 | 0.09 |

By hand, the second row is $1-0.99^{50}=0.395$. So take at most one request per customer, or count customers in the formula. The same holds for products and for shops.

### How close is close enough?

Some values are sums of thousands of decimal numbers. Two correct programs add them in a different order, and the results differ in the last digits. How large may this difference be?

A computer rounds after every addition. With 32-bit numbers, the relative error of one rounding is at most $u=2^{-24}\approx6\cdot10^{-8}$. Add $n$ positive numbers one after the other. There are $n-1$ additions. Each one makes an error of at most $u$ times the present partial sum, and no partial sum is larger than the final sum $S$. So the total error is at most about $(n-1)\thinspace u\thinspace S$. (Here we ignore products of two tiny errors.) For 4,096 numbers, this is a relative error of $2.44\cdot10^{-4}$.

This is the distance of *one* computed sum from the true one. We compare two computed sums. In the worst case, one is too large and the other too small by this amount. So a strict limit for their difference is twice as large, $2(n-1)u=4.9\cdot10^{-4}$. In practice, positive and negative rounding errors cancel most of the time, and the difference is far smaller, roughly of the order $\sqrt n\thinspace u$ and not $n\thinspace u$. The program above shows it. It calculates 2,000 sums in two orders. 97.2 percent of the pairs are not identical, the largest relative difference is $3.1\cdot10^{-6}$, and none comes near the single limit.

So a comparison for exact equality would report 97 percent mistakes where there are none. A tolerance at $2.44\cdot10^{-4}$ reports none of the changed orders and all of the wrong values that are 0.1 percent too large. But a real mistake of 0.01 percent would pass, because it is smaller than the tolerance. If such a mistake matters, take a tolerance slightly above the largest difference that was seen between two versions that are known to be right, or calculate a few hundred cases exactly, with integers or 64-bit numbers. Counts, categories and identifiers have no tolerance at all. They are equal or not.

### Why not a significance test?

Somebody proposes to compare the distributions of each feature with a statistical test and to report $p$-values below 0.05. With 400 features and 40 segments, these are 16,000 tests. Even if both stores are identical in distribution, and we compare different samples, about $16{,}000\cdot0.05=800$ alarms appear by chance. Nobody examines them, and the true one is among them.

There is no need for such a test here, because we have something better: both stores answer the *same* question. So we compare answer with answer. Distributions are useful where this is impossible, for example if the two systems saw different customers.

### When the answer is a text

A language model moves from one serving program to another, with the same weights. For the same prompt, the texts differ after some words. Is this a mistake? Not necessarily. Tiny rounding differences can make another word the most probable one, and from there on the texts go separate ways. The comparison of complete texts is therefore almost useless.

Three comparisons help. First, give both systems the *same* fixed text and compare the probabilities that they assign to each next word. Here every position is a fair comparison with a tolerance, since both have the same past. Second, compare the parts that must be exact: is the form valid, are the right tools called, does the text stop where it should? Third, let both answer a large set of test questions, and show that the new one is not worse than the old one by more than a limit that was fixed before. This is a test for non-inferiority, which Chapter 96 explains. The first finds errors in the program, and the last one finds what customers would feel.

## Two migrations that went wrong

### An old switch with a new meaning

On the morning of 1 August 2012, the trading company Knight Capital lost 460 million dollars within about 45 minutes. The order of the American supervisory authority SEC describes how it happened, and it reads like a list of our rules, each of them broken.

The program that sent out orders contained an old function called “Power Peg”. It had not been used since 2003, but nobody had removed it. In 2005, a neighbouring part of the program was changed, the part that counts how much of an order has already been filled. The old function was not tested again after that.

In 2012, the company needed a new function. For switching it on, the programmers used a **flag**, a yes-or-no field in each order, and they took the one that had once switched on Power Peg. The old code was to be deleted at the same time. The new version was installed on the servers one after the other. There were eight, and a technician forgot one. Nobody checked.

When the market opened, seven servers understood the flag in the new way. The eighth still knew the old meaning. It started Power Peg, and since the counting had been moved, it never noticed that an order was filled. For 212 orders of customers, it sent millions. Then the engineers tried to repair it, and removed the *new* version from the seven correct servers. Now the old function was active on all eight. Before the opening, 97 automatic e-mails had mentioned the error. They were not designed as alarms, and nobody acted on them.

| What happened | The rule in this chapter |
|---|---|
| A flag got a new meaning | Never use an old name again, add a new one |
| Dead code stayed for nine years | Removal is a part of the migration, with a date |
| One of eight servers was forgotten | A machine compares all versions before the switch is opened |
| Going back made it worse | A rollback is practised, and its meaning is known in *every* state |
| 97 messages without a reader | A hard signal stops the step by itself |

### One very large step

In April 2018, the British bank TSB moved its customers to a new computer platform. The supervisory authorities fined the bank 48.65 million pounds in December 2022. According to their press release, the data themselves were moved successfully, but the platform immediately had technical failures. All branches and a significant part of the 5.2 million customers were affected at first. It took until December 2018 to return to normal, and the bank paid 32.7 million pounds to customers who had suffered.

The bank published its own view of an independent report. The main step of the migration, with the data of five million customers, was one event. Nine rehearsals and a pilot with more than 1,600 employees had gone before. Two data centres that should have been identical were set up differently in some places, and the tests did not find this. The bank does not agree with all conclusions of the report, and we have read only its summary and not the report.

For us, two things are instructive. Correct data are only half of a migration, as our four layers of comparison say: the fourth was behaviour under load. And a pilot with 1,600 friendly users is a canary with a very particular kind of bird. It has 0.03 percent of the customers, and it does not show what happens when all of them come on Monday morning.

## Research state, 2023–2026

**What clusters are really like.** Three studies describe large shared clusters from their own records. Jeon and others (2019) followed one company for two months and examined three effects: how gang scheduling and the wish for neighbouring machines lengthen the queue, how the place changes the use of the GPUs, and why trainings fail. Hu and others (2024) did the same for six months of language model development and drew two practical conclusions, automatic recovery for the large trainings and a separate treatment of the evaluation jobs. Kokolis and others (2024) used 11 months, 4 million jobs and more than 150 million GPU-hours from two research clusters. Large jobs suffer most from failures, but small ones are the majority and must not be forgotten when one optimizes.

**Scheduling.** After Gavel, Pollux and Themis, which we met above, the questions have become more practical. MAST (Choudhury and others, 2024) schedules trainings over many regions of Meta at once and moves the data together with the jobs. In the abstract, the ratio of demand to supply for important work in the most loaded region falls from 2.63 to 0.98. Kant (2025) describes a system for clusters up to tens of thousands of GPUs and defines measures such as the share of fragmented machines. COMPASS-ABS (2026) measures the fragmentation that the scheduler itself causes and proves a limit for it under conditions on the sizes of the jobs. DeepShare (2026) uses one number, how well a team's guaranteed share is being kept, for borrowing, reclaiming and sharing of GPUs together. OAK (2026) puts the waiting time and the cost of each restart directly into the decision. In its simulations with failures, the time to completion falls by 34 to 58 percent against its own basis. Most of these gains were measured in simulations with recorded jobs or on small clusters.

**Fairness.** Dominant resource fairness is still studied. In November 2026, Blue and others proved how much longer jobs can take under it than under a perfect plan that knows all lengths. For the sum of the completion times, the factor grows like the square root of the number of resource types, and no more. Other works of 2026 look for rules that keep the good properties and use the machines better (Lou and coauthor), or treat users who come and go (Metin).

**Moving data while the source is alive.** This field has received a firm ground only recently. Machine-checked proofs exist now for the watermark method, for repairing a copy with rows that no longer exist in the source, for the limits of dual writes, and for copying without any log (all by Andreakis, 2026). These are works of a single author who also designed the original method, and most are preprints.

**What is open.** How should one share fairly if a result is worth much today and nothing after a deadline? How should one stop jobs whose saving takes many minutes? And how does one show that two systems are equal if they produce texts or actions and not numbers? For the last question, the approach in this chapter is a craft and not a theory.

## Worked design: a shared ML platform for search, recommendations, ads, fraud, and fulfilment

*“Five product groups of a large shop build their own machine-learning systems. Design one platform for them.”*

**Questions first.** I ask what hurts today. How many models are there, and what does each group do twice? How long does a change take from the idea to the customers? What may never fail? Suppose that the answers are as follows. There are 40 models. Search and recommendations rank products for many requests per second and use vectors and indexes. The ads need probabilities that are really right, because prices are calculated from them. Fraud must decide within 100 milliseconds with numbers that are seconds old, and it learns the truth only weeks later. Fulfilment, the group for stock and delivery, forecasts once a night and then solves a planning problem. Today, a new model needs six weeks to reach the customers, and nobody can say which models use the address of a customer.

**What I make common, and what I do not.** The groups have different programs and different times, so I do not force them into one runtime. Common are the names, the rules and the records: projects and permissions, datasets as manifests, definitions of features, jobs, the registry of models, evaluations, releases, and one number for each request that appears in all logs. I say this sentence early in the interview, because it answers the question behind the question.

**The foundations.** All groups write events into one event platform with a registry of the forms. Tables keep their old versions, so a training can be repeated with the data of last month. The feature platform calculates each definition both nightly and from the stream. Its online store has classes of freshness: seconds for fraud, minutes for ads, a day for most others. Fraud pays more for its class, and nobody else has to.

**The execution.**

| Need | Solution | Separated from others? |
|---|---|---|
| Decisions about fraud, prices of ads | Own serving machines, always warm | Yes, completely |
| Ranking for search and recommendations | Common GPU servers with limits per team | By limits and priorities |
| Nightly calculations | Common batch service, lowest priority by day | By quota |
| Trainings | GPU cluster with gang scheduling, quotas, borrowing | By quota |
| Vectors and indexes | One pipeline: large base index plus small one for news | By project |
| Planning of stock | Service for optimization, with a safe old plan if it fails | Own small pool |

**A number for the cluster.** Suppose that the trainings of all groups need 60,000 GPU-hours a month. At 720 hours, this is 83 GPUs without any pause. With 80 percent use, I need 104, so 13 machines with 8 GPUs. With 16 machines there is room for growth and for one or two that are in repair. I would check the 80 percent with the waiting times of the teams.

**Governance.** Labels such as “personal” go from the table to all that is made from it. A deletion follows the same way. The scheduler and the stores refuse a job in a region where its data may not be. Each group may bring its own model code, but every model is registered, released through the common pipeline and reports to the common monitoring. For the ads and fraud I demand in addition a test of the calibration, that is, whether 5 percent predicted really means 5 of 100.

**The order.** I would not build all this at once. In the first three months, I build the registry and the release pipeline, together with search and fraud, because six weeks until the release is the loudest complaint. Then the common definitions of features, where the duplicated work is largest. The common GPU cluster follows when the bills show idle machines. I measure the time from idea to customers, the share of models with a complete lineage, and how many teams come of their own will.

**What can go wrong.** The registry fails: services go on with their last release, and only new releases wait. One group floods the feature store: limits per tenant. The platform team becomes a bottleneck: each layer has an interface, so groups can add their own parts. After a year nobody uses a layer: we remove it.

## Worked design: migrating a live recommender's feature stack

*“A recommender reads 400 features from an old online store, filled by old streaming programs. Move it to the new feature platform without the customers noticing.”*

**What must not change.** I say first that this is a move and not an improvement. The same features, the same rules, also the strange ones. The answer of the service stays within 100 milliseconds for 99 percent of the requests, and it is never unavailable. The model itself stays the same during the whole move.

**Weeks 1 to 3: inventory.** From the access logs I learn that 270 of the 400 features are read and by whom. The other 130 are not moved. For each of the 270, I write down the rule for missing values, the permitted age and the tolerance.

**Weeks 4 to 9: both follow.** I write the features again on the new platform. Both platforms read the same event log. State such as “clicks in 30 days” is filled by a snapshot and the log from its offset, or calculated again from the events of 30 days. The readiness is checked for each partition.

**Weeks 8 to 12: comparing.** Every day there is a report for each feature: the share of unequal values, the distances between the distributions, the treatment of missing values, each divided into 40 segments. I plan 3,000 comparisons for each segment, so 120,000 per day, at most one per customer. With zero differences, each segment then has less than 0.1 percent wrong with 95 percent confidence. Then I compare the predictions of the same model with both lists: the shift of the scores and the common part of the first ten products.

**The time budget.** The question to the new store is sent beside the real one and never waited for. It costs the old path nothing except some network traffic. The double load costs money, so I ask the new store for 10 percent of the traffic at first and for everything during three evenings, to see whether it carries the load.

**Weeks 13 to 16: customers.** 1 percent of the customers, chosen by a hash, then 5, 25 and 100. How long does each step last? Long enough to see the damage that I fear. If a step has 1 percent of 10 million requests per day, this is 100,000 requests, enough for errors and speed within an hour. For sales it needs days, and I look at them only to exclude a large loss. A step back happens automatically if the errors or the times cross their limits.

**The learning.** Until the cutover, all models learn from the logs that were served by the old store, so that the training data are not mixed. Each log entry names the store that has answered. After the cutover, the training data also come from the new platform, and the first model trained on them is tested like a new model.

**Going back and removing.** The old programs run for two more weeks. During this time, no new abilities of the platform are used that the old one lacks. Then a month without readers in the access log, the test with one hour of silence, a last backup, and the removal. I say who signs this step.

**If the interviewer asks what I would drop under pressure:** the comparison by segments and the practice of going back stay. I would rather move only the 100 most important features this quarter and finish them completely.

## An incident: the evening when everybody was right

*This case is invented. Each of its mistakes alone would have been harmless.*

It is a Thursday at 19:40. The new feature store has carried 25 percent of the customers for two days. The migration display is green: the sum of the applied offsets is ahead of the old store, and 60,000 comparisons since noon show zero differences. At 19:42, purchases of recommended products fall by 6 percent. At 19:55, somebody goes back to the old store for all customers. The purchases stay low.

| Time | What was seen | What it seemed to mean |
|---|---|---|
| 19:42 | Purchases −6 %, all customers | The new store is broken |
| 19:55 | Back to the old store, no recovery | So it is not the store? |
| 20:10 | Partition 7 of the event log is 40 minutes behind in *both* stores | The stores are equal, and equally old |
| 20:25 | A training of the research group reads 18 GB/s from the storage of the event log | Here is the beginning |
| 20:31 | The training is stopped with a warning, the lag shrinks | |
| 20:49 | Partition 7 has caught up, purchases normal | |

What had happened? The training had borrowed idle GPUs, which was allowed. It read its data from the same storage on which the event log lives. Nobody had limited this, because the storage was not in the list of shared resources. The log of partition 7 became slow. Both stores follow the same log, so both became old in the same way.

Now look at the three green signals. The *sum* of the offsets was fine, because it was compared with the sum of the old store, which was just as late. Nobody compared with the end of the log. The *comparison* was fine, because it compared two stores that made the same mistake. Parity tells us that the new one is like the old one. It does not tell us that either is right. And the *rollback* did not help, since the cause lay in front of both. It even cost time, because everybody waited for its effect.

The backlog can be calculated. The partition lagged by 40 minutes at 20:31, and it receives as many entries per minute as before. If the reader applies them $k$ times as fast as they arrive, it needs $40/(k-1)$ minutes. It needed 18, so $k$ was about 3.2.

What was changed afterwards? The display shows the *oldest* partition in minutes, and an alarm rings at 5. The age of the features is measured directly: an artificial click is sent every minute, and the time until it is visible is recorded. Jobs with borrowed GPUs have a limit for reading, 2 GB per second. The event log got its own storage. And the instruction for the migration has a new first question: is the *old* system healthy? If not, neither forward nor back is the answer.

## Implementation laboratory

The laboratory contains three short programs: two rules for a queue, the fair division between two teams, and a report on the equality of two stores.

### Two rules for the queue

A cluster has 64 GPUs. Small jobs need 1 to 8 GPUs, and every twentieth job needs all 64. The first rule keeps the order strictly. The second lets small jobs go first if they end before the reservation of the large one. (It is a little stricter than EASY, since it does not use the spare machines, and it knows the exact run times.)

```python
import numpy as np
rng = np.random.default_rng(30)

# 1. Scheduling on 64 GPUs: a stream of small jobs and occasional 64-GPU jobs.
# FIFO blocks small jobs behind a waiting large job; EASY backfilling runs small jobs
# that finish before the large job's reservation.
def make_jobs(n=400):
    jobs, t = [], 0.0
    for i in range(n):
        t += rng.exponential(0.4)
        big = rng.random() < 0.05
        jobs.append(dict(arrive=t, gpus=64 if big else int(rng.choice([1, 2, 4, 8])),
                         runtime=rng.uniform(8, 16) if big else rng.exponential(2.0) + 0.1))
    return jobs
def simulate(jobs, backfill, capacity=64):
    t, queue, running, waits, busy = 0.0, [], [], {"big": [], "small": []}, 0.0
    events = sorted(jobs, key=lambda j: j["arrive"]); i = 0
    while i < len(events) or queue or running:
        next_arrival = events[i]["arrive"] if i < len(events) else np.inf
        next_finish = min((r["end"] for r in running), default=np.inf)
        t_new = min(next_arrival, next_finish)
        busy += sum(r["gpus"] for r in running) * (t_new - t); t = t_new
        if t == next_arrival: queue.append(dict(events[i])); i += 1
        running = [r for r in running if r["end"] > t]
        free = capacity - sum(r["gpus"] for r in running)
        while queue and queue[0]["gpus"] <= free:                       # start jobs in order
            j = queue.pop(0); j["end"] = t + j["runtime"]; running.append(j); free -= j["gpus"]
            waits["big" if j["gpus"] == 64 else "small"].append(t - j["arrive"])
        if backfill and queue:
            head = queue[0]                                             # reservation time for the head job
            ends = sorted(r["end"] for r in running); need = head["gpus"] - free; acc = 0; reserve_at = t
            for r_end, r in sorted(((r["end"], r) for r in running), key=lambda x: x[0]):
                acc += r["gpus"]; reserve_at = r_end
                if acc >= need: break
            for j in list(queue[1:]):
                if j["gpus"] <= free and t + j["runtime"] <= reserve_at:
                    queue.remove(j); j["end"] = t + j["runtime"]; running.append(j); free -= j["gpus"]
                    waits["small"].append(t - j["arrive"])
    return busy / (capacity * t), np.mean(waits["small"]), np.mean(waits["big"])
jobs = make_jobs()
for name, bf in [("FIFO", False), ("EASY backfilling", True)]:
    util, ws, wb = simulate(jobs, bf)
    print(f"{name:17s}: utilization {util:.2f}, mean wait small jobs {ws:6.2f}, big jobs {wb:6.2f}")
```

| Rule | In use | Small jobs wait | Large jobs wait |
|---|---|---|---|
| Strict order | 0.76 | 93.7 h | 92.2 h |
| With backfilling | 0.89 | 29.3 | 68.5 |

The small jobs wait less than a third as long. More surprising is that the large jobs wait less too. Each one is not delayed beyond its reservation, and the queue as a whole moves faster.

But be careful with the absolute numbers. Add up the work that arrives. On average a large job needs $64\cdot12=768$ GPU-hours and a small one about 7.9. With 5 percent large ones, this makes 46 GPU-hours per job, and a job comes every 0.4 hours. So 115 GPUs would be needed, and there are 64. The load is 1.8 times what the cluster can do. The queue grows as long as jobs arrive, and the mean wait depends on how many jobs we simulate. For a decision, one must use a load that the cluster can carry. The next program uses the same functions, lets the jobs arrive more slowly, and repeats everything with 30 seeds.

```python
# The same functions with a load that the cluster can carry, and with several seeds.
work = sum(j["gpus"] * j["runtime"] for j in jobs)
print(f"offered load of the first experiment: "
      f"{work / (64 * jobs[-1]['arrive']):.2f} of the cluster")
first_rng = rng
print("load   rule       in use   small jobs wait   large jobs wait")
for stretch in (3.6, 2.6, 2.1):
    for name, rule in (("in order", False), ("backfill", True)):
        rows = []
        for seed in range(30):
            rng = np.random.default_rng([9938, seed])
            slower = [{**j, "arrive": stretch * j["arrive"]} for j in make_jobs(800)]
            rows.append(simulate(slower, rule))
        util, small, big = np.mean(rows, axis=0)
        print(f"{1.8 / stretch:.0%}    {name}   {util:6.0%} {small:12.1f} h "
              f"{big:15.1f} h")

# give the next program the random numbers of the first one again
rng = first_rng
```

| Load | Rule | In use | Small jobs wait | Large jobs wait |
|---|---|---|---|---|
| 50 % | Strict order | 48 % | 9.4 h | 13.0 h |
| 50 % | Backfilling | 48 | 4.4 | 11.2 |
| 69 % | Strict order | 64 | 30.2 | 33.2 |
| 69 % | Backfilling | 65 | 8.0 | 22.0 |
| 86 % | Strict order | 71 | 65.4 | 65.6 |
| 86 % | Backfilling | 78 | 13.9 | 37.5 |

At 50 and 69 percent, both rules do practically the same work, so “in use” is almost equal. This figure does not show that one rule is better. The waiting times do. At 86 percent, the strict rule cannot keep up any more, and only now does the use of the machines differ. So a cluster operator who looks only at the percentage in use learns of the problem last. (The first line of the output says 1.63 and not 1.8, because this one series happened to contain fewer large jobs than expected.)

### Two teams, two resources

```python
# 2. Dominant resource fairness: two teams, cluster of 64 GPUs and 512 CPUs (progressive filling).
cap = np.array([64.0, 512.0])
demand = {"A (GPU-heavy)": np.array([1.0, 2.0]), "B (CPU-heavy)": np.array([0.25, 16.0])}   # per task
tasks = {k: 0 for k in demand}; used = np.zeros(2)
while True:
    shares = {k: max(tasks[k] * demand[k] / cap) for k in demand}
    k = min(shares, key=shares.get)
    if np.any(used + demand[k] > cap): break
    tasks[k] += 1; used += demand[k]
for k in demand:
    alloc = tasks[k] * demand[k]
    print(f"{k}: {tasks[k]} tasks, {alloc[0]:.0f} GPUs, {alloc[1]:.0f} CPUs, dominant share {max(alloc / cap):.2f}")
```

Team A needs 1 GPU and 2 cores per task, team B a quarter of a GPU and 16 cores. The program ends with 51 tasks for A and 25 for B, and the dominant shares are 0.80 and 0.78. Check it with our formula. For the GPUs, the sum is $1+\frac{0.25/64}{16/512}=1.125$. For the cores it is $\frac{2/512}{1/64}+1=1.25$. So $s=1/1.25=0.8$, and this gives $0.8\cdot64=51.2$ and $0.8\cdot32=25.6$ tasks. The program can only give whole ones.

### A report on two stores

```python
# 3. Migration parity report: old vs new pipeline features for the same 50,000 requests.
n = 50_000
old = {"clicks_7d": rng.poisson(5, n).astype(float), "price": rng.lognormal(3, 0.5, n),
       "last_category": rng.integers(0, 50, n).astype(float), "session_len": rng.exponential(30, n)}
new = {k: v.copy() for k, v in old.items()}
new["price"] = np.round(new["price"], 2)                                   # rounding: within tolerance
missing = rng.random(n) < 0.04
new["last_category"][missing] = -1                                         # null handled as -1 instead of 0
new["session_len"] = old["session_len"] * np.where(rng.random(n) < 0.02, 60, 1)   # minutes vs seconds bug
print(f"{'feature':14s} {'mismatch':>9s} {'within tol':>11s}")
for f in old:
    exact = np.mean(old[f] != new[f])
    tol = np.mean(~np.isclose(old[f], new[f], rtol=1e-3, atol=1e-2))
    print(f"{f:14s} {exact:9.3f} {tol:11.3f}")
w = rng.normal(size=4)
def score(feats): return np.column_stack([np.log1p(np.maximum(feats[k], 0)) for k in old]) @ w
top_old, top_new = np.argsort(-score(old))[:1000], np.argsort(-score(new))[:1000]
print(f"top-1000 overlap of model scores: {len(set(top_old) & set(top_new)) / 1000:.3f}")
```

| Feature | Unequal | Outside the tolerance | What it is |
|---|---|---|---|
| `clicks_7d` | 0 | 0 | Equal |
| `price` | 100 % | 0 | Rounded to cents, harmless |
| `last_category` | 4 % | 4 % | −1 instead of the category |
| `session_len` | 2 % | 2 % | Seconds instead of minutes, factor 60 |

The price looks terrible if one asks for exact equality, and it is the only harmless line. The two real mistakes affect 4 and 2 percent of the rows. And yet, of the 1,000 rows with the highest scores, only 51 percent are the same. Why so few? Values that are 60 times too large move exactly their rows to the top. A mistake that is rare on average is frequent at the place where the decision is made. This is why the average difference is not enough, and why this report must stop the migration.

## Interview questions with model answers

**“What should a shared ML platform standardize, and what should it leave flexible?”** I standardize what others must be able to rely on: identity and permissions, the names and versions of data, features and models, the record of where each thing comes from, the way to a release, and the bill. I leave open how somebody models and trains, because this is where the teams really differ. Between the two stand stable interfaces, so that a team can use the registry and the serving with its own training program.

**“When would you not build a platform?”** If one or two teams need it, or if their needs have little in common. I compare the months that all teams spend today with the months for building, running and connecting. If a rented service covers most of it, I connect it instead. And I begin with one painful step for two real teams, not with a complete architecture.

**“How do you schedule a 2,048-GPU job on a busy cluster?”** Such a job is planned with a date. I choose the machines on few network switches, preferably those whose jobs have the smallest promised rest. Short jobs with an enforced limit fill the time until then. Shortly before the start, jobs that can save their state get a warning and are stopped in groups, and the others I have let run out in time. I test the machines and the network between them, and a few machines more stand ready as a reserve.

**“Our cluster is 95 percent busy. Is that good?”** I do not know yet. It means that 95 percent are assigned. I ask how much of it is spent in real training steps, and how much of these steps survives failures. And I ask how long jobs wait. At a high load, a little more use costs very much waiting. Good would be a high goodput with a wait that the teams accept.

**“What is dominant resource fairness, in two sentences?”** For each user, I look at the resource of which they hold the largest share, and I make these largest shares equal. Then nobody is worse off than with an equal part of every resource, and nobody gains by exaggerating their needs, at least as long as tasks can be divided.

**“How do you make research experiments reproducible?”** The platform records what determines a run: the hash of the container, the version of the program, the complete settings, the manifest of the data and the seeds. The name of the experiment is a hash of all this. I promise a result within the scatter between seeds. The same bits I promise only for tests, on the same hardware, because it costs speed.

**“How do you migrate a feature store without changing model behaviour?”** I move first and improve later. Both stores follow one log, the past is filled from a snapshot with its offset, and then both answer the same requests while only the old answer counts. I compare feature by feature and segment by segment, then the predictions. After that I move customers in fixed groups, with an automatic way back. The old store follows the log until I am sure, and its removal is part of the plan.

**“Why is naive dual writing dangerous?”** Because two writes are not one. After a crash in between, one store lacks the change. With two writers at the same time, the stores can receive the changes in a different order, and then they differ although each write was successful. A single log gives both the same order, and with offsets one can see how far each has come.

**“How do you know that nobody uses the old system any more?”** I do not trust the documentation. I look at the accesses for longer than the longest rhythm, so more than a month. Then I make it unavailable for an hour in the daytime and wait for complaints, and then for a day. Before the final removal I restore the last backup once.

## Hard interview questions with worked answers

**Q1 (goodput). “The research cluster reports 92% allocation, yet researchers complain about slow progress. What do you measure and change?”** Assigned is not useful. I divide the assigned hours into starting, waiting for data, saving, normal steps, and steps that were lost later. I also look at the waiting time by the size of the job, and at the number of machines that are completely free. Then I repair the largest part. Idle interactive sessions: end them after an hour without use. Large jobs that wait: packing, reservations, backfilling. Many failures: tests before the start, and remove machines with growing errors. Slow starts: keep containers and translated programs on the machines. I report the goodput for each team next to its hours, because what is visible gets repaired.

**Q2 (migration rollback). “Halfway through a migration, the new serving stack started writing user embeddings in a new format, and now you need to roll back.”** First I ask what the old system would do with these users. If it finds old vectors, it will work with a state from before the change, and perhaps this is acceptable for a few hours. If it tries to read the new form, it may crash or, worse, calculate nonsense, so I must prevent that by separate names. To repair it, I calculate the old vectors again from the event log for all users since the switch, the active ones first. A converter from the new vectors to the old ones is possible only if it was tested before. Then I send the customers back. I mark the days in between in the log, so that no model is trained on a mixture without knowing it. Next time, both forms are written until the waiting time is over.

**Q3 (fairness versus priority). “A team uses its quota to run long, low-value sweeps while a critical evaluation waits. What policy fixes this?”** Whose evaluation is it? If it belongs to the *same* team, the solution is a priority within the quota: the evaluation goes first, and the sweeps can be stopped. If it belongs to another team that is below its quota, the sweeps are probably running on borrowed machines and are stopped. If both are right by the rules, and the evaluation is important for the whole company, there is a small class “release” above all quotas. Few people may use it, and each use is recorded, because otherwise everything is critical after three months. I also ask why the team sees no price for its sweeps.

**Q4 (reservations). “A 512-GPU run needs to start tomorrow on a full cluster. Drain or preempt?”** Until tomorrow, draining alone will not work. A running job is a long one more often than not, its mean rest is $\mathbb E[T^2]/(2\mathbb E[T])$, and I must wait for the *last* of 64. In our example with a limit of 72 hours, this takes 64 hours and leaves 25,000 GPU-hours idle, if nothing fills them. If I choose the machines with the smallest promised rest in a cluster four times as large, it takes 11 hours. Stopping jobs that save every half hour costs about 213 GPU-hours, and with a warning less than 100. So I start today, take machines that will be free soon, stop the jobs that can be stopped, in groups because of the storage, and let only the others finish. I would also ask who decides that this run is worth the disturbance.

**Q5 (fairness). “Team A uses few GPUs but huge CPU preprocessing; team B the opposite. How do you share the cluster fairly?”** I compare their dominant shares: A's share of the cores with B's share of the GPUs, and I make these equal. Because their needs differ, each can get more than half of the resource that matters to it. Exaggerating does not help: in our example, a team that claimed eight times the cores got 6 tasks instead of 17. Then I say what the rule leaves open. Jobs come in blocks of 8 GPUs, so equality is approximate. Old and new GPUs must be counted by their real speed. It has no memory, so I add a history with a half-life. And if the cores run out while GPUs stand idle, I limit the cores per GPU or buy machines only for preparing data.

**Q6 (parity). “The shadow comparison found zero mismatches in 20,000 requests. Can we cut over?”** Not from this number alone. It says that less than about 0.015 percent of *all* requests differ. A mistake in a segment with 0.04 percent of the traffic and 10 percent wrong answers would have been missed in almost half of all such tests. So I ask how the requests were drawn, how many different customers they came from, and which segments exist. I want about 3,000 clean comparisons in each segment if 0.1 percent is my limit. I also ask whether the comparison itself works: I plant a mistake on purpose and see whether it is reported. Then there are the things that no comparison of answers shows, namely speed under full load, and what happens after writing.

**Q7 (scheduler). “You have machines with eight GPUs. Some jobs need one GPU and some need all eight. Design a fair scheduler.”** *(Reported: Anthropic, PracHub, 2026, in our wording.)* I begin with the two failures that I must avoid. If small jobs always take the free place, an eight-GPU job never starts. If I keep the order strictly, machines are idle. I pack small jobs on as few machines as possible. The assignment of eight GPUs is one step: all or nothing, written in one transaction, so that two schedulers cannot give away the same machine.

If an eight-GPU job is at the head and no machine is free, I choose the machine that will be free first, judged by the promised limits, and mark it: no new jobs except those that end before that time. This gives a guarantee. If the limit of small jobs is two hours, the large job waits at most two hours once it has a marked machine. Then I must limit how many machines are marked at the same time, or a user with many large jobs empties the cluster. Fairness I count in GPU-hours and not in jobs: one large job for an hour is eight units. If the limits are not enforced, my guarantee is worth nothing, so the scheduler ends jobs at the limit. With several machines per job, I would add the distance in the network.

**Q8 (shared cluster). “Design a job scheduler for ML training and batch inference on a shared GPU cluster. Would you build it or use an existing one?”** *(Reported: Netflix, PracHub, 2026, in our wording.)* I would use an existing one for placing and starting containers, and add only the rules that are special for us. Placing, restarting and isolating are solved, and they take years to become reliable. A reason for building my own would be a size or a kind of machine that the existing ones cannot handle, and I would want to see this in a measurement.

The two kinds of work fit together well. A training needs many GPUs at the same time for long. Batch inference, for example calculating vectors for all products, consists of thousands of small independent pieces. So trainings get reservations and gangs, and the small pieces fill the holes and can be stopped after each piece without losing anything. Each job goes through the states waiting, assigned, running, finished or failed, and each change is written before it is carried out. A machine that does not report for a minute loses its lease, a permission with an end, and its job starts again elsewhere. The old copy could still be alive, so results are accepted only with the newest attempt number. For a pipeline in which a training waits for data, I start it when the *data version* appears and not at a time on the clock.

**Q9 (credits). “Organizations buy GPU credits, and jobs consume them. Nobody may spend more than they have. Design it.”** *(Reported: OpenAI, PracHub, 2025, in our wording.)* The danger lies between checking and paying. Two jobs check at the same time, both see 100 credits, and both start. So the start *reserves* credits in one transaction: available 100, the job needs at most 60, now 40 available and 60 reserved. A second job with 60 is refused. At the end, the true use is booked, say 45, and 15 are given back.

A job of unknown length reserves for one hour and extends in advance. If the account is empty, it gets a warning, saves and stops. All movements stand in a ledger, a list to which one only adds. The balance is the sum, so every number can be explained. Each entry has a unique key, for example the job and the hour, so that a repeated message does not count twice. If the ledger cannot be reached, running jobs may go on for as long as they have reserved, so the possible overspending is limited by one hour per job. The price is written into the reservation, so a change of prices does not touch running jobs. I would test it with a thousand simultaneous starts and check that available, reserved and spent always add up to what was bought.

**Q10 (live database). “Move a live database to another system. Halfway through the cutover, the errors rise. What do you do?”** *(Reported: Microsoft, PracHub, 2026, in our wording.)* I separate moving the data from moving the traffic, and this separation helps me now. If errors rise while the traffic moves, I send the traffic back first and search afterwards. This works if the old database has received every write since the beginning. So before the cutover, changes must also flow from the new one back to the old one, or both must follow one log.

The dangerous moment is the change of the *writer*. If some programs write to the old one and some to the new one at the same time, there are two truths. So the change happens in one step with a number, called an epoch: the old database refuses writes with an old number, for a second or two all writes wait, the last entries are transferred, and the new one accepts. For programs that connect directly and cannot be changed quickly, I put a small intermediary with the old address in front, which passes everything on. Then I would tell the leadership one honest number, how many seconds of waiting the switch costs, and that the migration without this would cost a night.

**Q11 (regulated migration). “Plan the move of an old payroll system to a new platform. How do you know that it is right?”** *(Reported: Google, PracHub, 2025, in our wording.)* Payroll has a natural rhythm, so I run both systems for two or three months and pay only with the old one. For each person, I compare the gross amount, each deduction and the net amount, to the cent. The permitted difference is zero, but differences are divided into explained and unexplained ones. The old system may round differently, or even have calculated something wrongly for years. This is a decision for the lawyers and not for the program.

I choose the segments by rules and not by size: part-time, parental leave, two jobs, a change of country, a new start in the middle of the month. For rare cases I build artificial persons. I move small groups first, but never in December, because the end of the year is a special case. I stop if one unexplained difference remains in a net amount, or if the correction of a wrong payment within one day has not been practised. The old system stays readable for as long as the law demands records.

**Q12 (removing a dependency). “Your team owns a service that 60 teams use. You want to remove its old interface within a year. 12 teams do not react. What do you do?”** I look at what the 12 do with it, since their calls are in my log. Usually there are three cases. Some do not know that they use it, because a library does it for them, so I repair the library. For some I can write the change myself and only ask for a check. And a few have a real reason, for example a function that the new interface lacks. That is my homework and not theirs.

Then I make the old way slowly more uncomfortable and more visible. New users are refused from the first day. Each answer carries a warning with a date. Six weeks before the end there is a silence of ten minutes, announced, then one of an hour. The leadership has agreed on the date before, together with who may grant an extension. An extension has an end and costs the team something: from then on, it runs the old interface itself. What I would not do is switch it off without a rehearsal. The team that does not answer could be the one that nobody remembers and that sends the invoices.

**Q13 (order of a chain). “Feature store, embedding model, index, ranking model and serving are all to be replaced. In which order?”** I draw who depends on whom, and I look for things that must move together. The model for the vectors and the index are one unit, since vectors of two models cannot be compared. Everything else can move alone if an adapter stands at its edge.

I begin with the parts that should not change any result: the serving, with the same model in the old and the new program, then the feature store with the same definitions. Each of them has a clear test, “equal”. After that I have a ground that I trust. Only then come the parts that should change something: vectors with their index, then the ranking model, each with an experiment with customers. If I began with the new model, a fall in sales could have five causes. The price of my order is that some adapters are built and thrown away. I would pay it. The exception is an old part that cannot be moved at all. Then I replace it directly and treat the change as a new product.

## Exercises

**Exercise 99.1.** Team A's tasks need 2 GPUs and 4 CPUs; team B's need 1 GPU and 32 CPUs, on a cluster with 100 GPUs and 800 CPUs. What are their dominant resources, and what equal dominant share fills the cluster?

*Solution.* A task of A takes 2 percent of the GPUs and 0.5 percent of the CPUs, so for A the GPUs are dominant. A task of B takes 1 percent and 4 percent, so for B it is the CPUs. Let A have $x$ tasks and B have $y$. Equal shares mean $0.02x=0.04y$, so $x=2y$. The GPUs allow $2x+y=5y\le100$, and the CPUs $4x+32y=40y\le800$. Both give $y=20$, so $x=40$. The dominant share of both is 80 percent, and here both resources are used completely.

**Exercise 99.2.** A job's checkpoint takes 30 s; it is preempted on average every 4 hours with a 60 s warning. What does preemption cost if the job checkpoints on warning versus every hour without warning handling?

*Solution.* With the warning, a stop costs 30 seconds for saving and the restart, because 30 is less than 60. Without it, half an hour of work is lost on average, plus the restart. Without the restart, this is $1800/30=60$ times as much. In addition, the job without warning saves every hour, which costs 30 seconds each, or 0.8 percent of the time. A job with a warning still needs some regular saving, against failures.

**Exercise 99.3.** List four sources of feature mismatch between two pipelines that implement the same definition.

*Solution.* A missing value becomes 0 in one and −1 in the other. A time window includes its first moment in one and excludes it in the other, or late events are counted differently. Units and rounding differ. Repeated events are removed in one only. Further candidates are time zones, and what a join of two tables does if a customer exists in only one of them.

**Exercise 99.4.** Job runtimes are exponential with mean 10 hours. What is the mean residual runtime of a job found running, and why?

*Solution.* For the exponential distribution, $\mathbb E[T^2]=2\cdot10^2=200$, so the rest is $200/(2\cdot10)=10$ hours, as long as a new job. Two effects cancel exactly. We meet long jobs more often, and a part of the job is already over. In general, with $\mathbb E[T^2]=\mathrm{Var}(T)+\mathbb E[T]^2$, the rest is longer than the mean of a new job if the variance is larger than $\mathbb E[T]^2$. This holds for a random moment. A scheduler that chooses jobs by age, deadline or priority meets another mixture and must use the remaining time of exactly these jobs.

**Exercise 99.5.** A cluster has 12 GPUs and 96 CPUs. User A's tasks need ⟨2 GPU, 4 CPU⟩ and B's ⟨0 GPU, 12 CPU⟩. Find the DRF allocation.

*Solution.* A task of A takes $1/6$ of the GPUs, and a task of B $1/8$ of the CPUs. We always give to the smaller share. After some steps, A has 4 tasks (share $2/3$) and B has 6 ($3/4$). Now A is smaller and gets the fifth ($5/6$). Then B is smaller, but a seventh task would need $20+84=104$ CPUs in total, and there are 96. So A gets the sixth. At the end A has 6 tasks with all 12 GPUs and 24 CPUs, and B has 6 tasks with 72 CPUs. Everything is used. The shares are 1 and $0.75$. They are not equal, but nothing of A could help B: A's GPUs are useless for B, and one task less for A would free only 4 CPUs.

**Exercise 99.6.** How many comparisons per segment bound a segment's mismatch rate below 0.1% at 95% confidence if none are observed?

*Solution.* About $3/0.001=3{,}000$. The exact value is the smallest $n$ with $0.999^n\le0.05$, which is 2,995.

### More practice, from easy to hard

**Exercise 99.7.** Explain to a friend the words node, cluster, job, tenant and scheduler, with a block of flats or a laundry as a picture.

*Solution.* In a common laundry, each washing machine is a node, and all of them are the cluster. A load of washing with the note “60 degrees, two hours” is a job. Each family in the house is a tenant. The caretaker who decides who may wash next, and on which machine, is the scheduler. The picture fails at one point: a large computer job needs several machines at the same moment.

**Exercise 99.8.** Each of 5 teams spends 4 months a year on its own tools. A platform needs 10 months a year, and each team half a month to stay connected. Is it worth it? From how many teams on?

*Solution.* Today it is 20 months, with the platform $10+5\cdot0.5=12.5$. It is worth it. The limit is $10/(4-0.5)=2.9$, so from 3 teams on.

**Exercise 99.9.** A cluster costs 100,000 dollars a month. Teams use 80, 60 or 40 percent of its 50,000 GPU-hours. What does a used hour cost in each case, if the bill is divided by use? What is the danger?

*Solution.* At 80 percent, 40,000 hours, it is 2.50 dollars. At 60 percent it is 3.33, and at 40 percent 5.00. The price rises because others leave, so more leave. Charge for the promised quota instead, and sell idle hours cheaply.

**Exercise 99.10.** Which of the four walls was missing? (a) A job of team X fills the common disk with logs, and the search stops. (b) A notebook shows a table of another project that was still in the cache. (c) Nobody knows who has used 9,000 GPU-hours. (d) A training reads so much that a service becomes slow.

*Solution.* (a) Failures, and the disk needs a limit for each tenant. (b) Security. (c) Costs. (d) Performance, with a limit for reading.

**Exercise 99.11.** Four of 8 GPUs are free in each of 10 machines. How many jobs with 8 GPUs in one machine can start? How many if the same small jobs had been packed?

*Solution.* None, although 40 GPUs are free. Packed, the small jobs fill 5 machines, and 5 jobs can start.

**Exercise 99.12.** A job runs 12 hours with ideal placement and 15 percent slower on scattered machines. The ideal place is free in 3 hours. Start now or wait?

*Solution.* If the speed is 15 percent lower, it needs $12/0.85=14.1$ hours and is finished in 14.1. With waiting it is finished in 15. So start now. The slower job also occupies the machines 2.1 hours longer, however. If others are waiting, this counts too.

**Exercise 99.13.** A cluster has 10 machines. Running jobs hold 4 machines until 11:00 and 3 until 13:00. It is 10:00. BIG needs 6. When can it start, and which of these may start now: X (3 machines, 1 hour), Y (1 machine, 8 hours), Z (2 machines, 4 hours)?

*Solution.* Three machines are free. At 11:00, seven are free, so BIG starts at 11:00, and one machine is spare. X fits and ends at 11:00, so it may start. Y runs longer and needs only the spare machine, so it may start. Z runs beyond 11:00 and needs two, one more than the spare, so it may not. X and Y together need 4 machines, and only 3 are free, so only one of them can start now.

**Exercise 99.14.** Release jobs start with 100 points and normal jobs with 40. Every job gets 5 points per hour of waiting. After how long does a normal job go before a new release job?

*Solution.* It must make up 60 points, so 12 hours. If a release job has itself waited for 2 hours, it has 110 points, and the normal one needs 14 hours.

**Exercise 99.15.** Jobs are of two kinds: 90 percent need 1 hour and 10 percent need 31. What is the mean length? What is the mean rest of a job that is found running?

*Solution.* The mean is $0.9+3.1=4$ hours. $\mathbb E[T^2]=0.9\cdot1+0.1\cdot961=97$. The rest is $97/8=12.1$ hours, three times the mean length. Of all running time, $3.1/4=77.5$ percent belongs to long jobs, and $0.225\cdot0.5+0.775\cdot15.5=12.1$ confirms it.

**Exercise 99.16.** Three machines are drained. Their jobs need 2, 5 and 11 hours, with 8 GPUs each. When can the large job start, and how much is idle? How much remains idle if 3-hour jobs fill the gaps?

*Solution.* After 11 hours. Idle are $8\cdot(9+6+0)=120$ GPU-hours. The gap of 9 hours takes three 3-hour jobs, and that of 6 hours takes two. Nothing remains idle.

**Exercise 99.17.** Five jobs have exponentially distributed remaining times with a mean of 6 hours. How long does it take on average until the first and until the last ends?

*Solution.* The first after $6/5=1.2$ hours. The last after $6\cdot(1+\frac12+\frac13+\frac14+\frac15)=6\cdot2.283=13.7$ hours.

**Exercise 99.18.** Saving takes 2 minutes. A stop without warning comes every 10 hours and a failure every 40. What is the best interval? What is it if every stop is announced?

*Solution.* In minutes, $\Lambda=1/600+1/2400=1/480$. So $\tau^\star=\sqrt{2\cdot2\cdot480}=43.8$ minutes. With warnings, only failures remain: $\sqrt{2\cdot2\cdot2400}=98$ minutes.

**Exercise 99.19.** To free 16 GPUs you can stop job P (16 GPUs, saved 20 minutes ago), or jobs Q and R (8 GPUs each, saved 45 and 5 minutes ago). Which costs less?

*Solution.* P loses $16/3=5.3$ GPU-hours. Q and R lose $8\cdot0.75+8/12=6.7$. So P, and only one owner is disturbed. After a warning with successful saving, the loss is the restart only, and then the number of restarts decides.

**Exercise 99.20.** 40 jobs save 50 GB each after a common warning of 100 seconds. The storage takes 10 GB per second. What happens? Suggest a plan.

*Solution.* They need 200 seconds, so hardly anybody finishes in time. In 100 seconds, 1,000 GB or 20 jobs are possible. Without a reserve, two groups of 20 would do. With one, take three groups of 14, 13 and 13. The largest needs 70 seconds.

**Exercise 99.21.** Share 90 GPUs by max-min fairness among wishes of 10, 25, 40 and 60. Then give the last team weight 2.

*Solution.* An equal part is 22.5. The first gets 10, and 80 remain for three, 26.7 each. The second gets 25, and 55 remain for two: 27.5 each. So 10, 25, 27.5, 27.5. With weight 2 for the last, fill step by step. The first is full at level 10, when the others have 10, 10 and 20, so 50 are used. The remaining 40 rise by 10 per unit of weight, to 20, 20 and 40. The second is not full. So 10, 20, 20, 40.

**Exercise 99.22.** A user pretends to need more memory than they really do, under DRF. When does this change nothing at all for them?

*Solution.* If no share changes that matters: the claimed memory stays below their dominant resource, and the memory is not the resource that runs out, even with the claim. In all other cases the claim costs machines that nobody uses, and the liar ends with the same number of useful tasks or with fewer, as the short proof shows.

**Exercise 99.23.** Quotas are A 40, B 40, C 20 of 100 GPUs. A uses 60, B 30, C 0, and all jobs can be stopped. C hands in a job with 20 GPUs. Then B hands in one with 15. What happens?

*Solution.* 10 are free. C is within its quota, so 10 more are needed, and only A is above its quota. Jobs of A with at least 10 GPUs in total are stopped. Now A has 50, B 30, C 20, and nothing is free. B would have 45, above its quota of 40, and nothing is free. So B waits, although 10 of its own GPUs are missing. With a job of 10 GPUs, B would be entitled, and A would have to give up 10 more.

**Exercise 99.24.** Two runs have the same content-addressed name but different results. Give three possible reasons.

*Solution.* Something that has an influence is missing in the description, for example the kind of GPU or a library that was loaded without a fixed version. Or the calculation is not repeatable bit by bit because of the order of additions. Or the program reads something from outside, such as the current time or the newest version of a table.

**Exercise 99.25.** A copy takes 6 hours. 3,000 changes arrive per second, and the new store applies 5,000. The log keeps entries for 12 hours. Does it work, if the log is read only after the copy?

*Solution.* Catching up takes $3000\cdot6/2000=9$ hours. But is the log long enough? At the end of the copy, the oldest needed entry is 6 hours old. After $t$ hours of catching up, the reader has applied $5000t$ entries (per second times hours), that is, the first $5t/3$ hours of the log. So the entry that is read now is $6+t-\frac53t=6-\frac23t$ hours old. It gets younger all the time and never exceeds 6 hours. So 12 hours are enough. The reader falls behind the limit only if it is slower than the arrivals or if the copy takes longer than 12 hours.

**Exercise 99.26.** Old store: `A` at 500, `B` at 80, `C` at 300. New store: `A` at 510, `B` at 80, `C` at 290. The display shows 880 for both. Ready? What must be checked next?

*Solution.* No, `C` lacks 10 entries. After it has caught up, compare keys, values and deletions in `C`, at a common position, because the old store has moved on in the meantime.

**Exercise 99.27.** Which changes of a message can be made while old and new programs run together? (a) Add an optional field. (b) Rename `price` to `amount`. (c) Change `duration` from seconds to milliseconds. (d) Remove a field that one old program still reads.

*Solution.* (a) Yes, with a documented default. (b) Not in one step: add `amount`, write both, move the readers, then remove `price`. (c) Never in place: add `duration_ms`. A check of forms would not even notice the change. (d) Not before this program is gone, and then its number or name is never used again.

**Exercise 99.28.** A segment has 0.5 percent of the traffic, and a mistake affects 4 percent of its requests. With what probability do 5,000 random comparisons find it? How many comparisons from the segment reach 95 percent?

*Solution.* $qm=0.0002$, and $1-0.9998^{5000}=1-e^{-1.0}=0.63$. From the segment: $n=\ln0.05/\ln0.96=73.4$, so 74.

**Exercise 99.29.** 1,000 comparisons were made with 20 requests from each of 50 customers. The mistake concerns 2 percent of the customers completely. How likely is it to be found? Compare with 1,000 different customers.

*Solution.* $1-0.98^{50}=0.64$. With 1,000 customers it is practically 1.

**Exercise 99.30.** A sum has 1,000 positive numbers in 32-bit arithmetic. What is a safe tolerance for the relative difference between two orders? Does it catch a mistake of 1 cent in 500 dollars?

*Solution.* $2\cdot999\cdot2^{-24}=1.2\cdot10^{-4}$. One cent in 500 dollars is $2\cdot10^{-5}$, which is smaller, so it would pass. Money should be counted in whole cents, with no tolerance.

**Exercise 99.31.** At 5 percent of the traffic, the new store shows an error rate of 0.3 percent, and the old one 0.1 percent. The limit for an automatic step back is 0.2 percent for the new store. There were 40,000 requests to the new store. Is it chance?

*Solution.* If the true rate were 0.1 percent, 40 errors would be expected, with a scatter of about $\sqrt{40}=6.3$. There were 120, more than 12 times the scatter above. It is no chance. Go back and look for the cause, first in the segments.

**Exercise 99.32.** Write a function that returns the partitions that are not ready, with the number of missing entries, instead of only yes or no. A partition that is not reported counts as completely missing.

*Solution.* Return a dictionary, and test the missing partition, the equal case and the one that is ahead.

```python
def missing_entries(applied_through, required_through):
    return {p: need - applied_through.get(p, -1)
            for p, need in required_through.items()
            if applied_through.get(p, -1) < need}

assert missing_entries({"A": 122, "B": 43}, {"A": 120, "B": 45}) == {"B": 2}
assert missing_entries({"A": 122}, {"A": 120, "B": 45}) == {"B": 46}
assert missing_entries({"A": 120, "B": 45}, {"A": 120, "B": 45}) == {}
```

Offsets begin at 0, so an empty partition stands at −1, and 46 entries, 0 to 45, are missing.

**Exercise 99.33.** Your new authorization service disagrees with the old one in 0.02 percent of the requests. For features you would accept this. Why not here, and what do you do?

*Solution.* The two directions are not equal. If the new one refuses what was allowed, a customer is annoyed. If it allows what was refused, somebody sees foreign data, and this cannot be taken back. So count both directions separately, and demand zero unexplained cases of the second kind. During the change, access is given only if *both* services allow it. If the new one does not answer, the old one decides, and if neither does, the answer is no.

**Exercise 99.34 (a complete task).** You have 20 minutes. A company with 10 teams, 300 GPUs and no common rules asks for help. The research team occupies 250 GPUs, a serving team cannot get 16, and nobody knows what the GPUs do. Give the first five things that you would do, in order.

*Solution.* First, the serving team gets 16 own GPUs today, by hand, because customers are affected. Second, I measure for one week what runs: which job, whose, how much of it is really calculated. Third, every job must have an owner and a maximum time, and interactive sessions end when they are idle. This frees much without any quarrel. Fourth, quotas from the numbers of this week, decided by the management and not by the platform, with borrowing and a warning before a stop. Fifth, a test of whether the jobs of research can really continue from a checkpoint, before the first of them is stopped. I would not begin with buying GPUs, and not with a new scheduler. A good answer also names the risk: research will feel robbed, so the lent GPUs and the waiting times are shown openly to all.

### Check the small calculations of this chapter

The last program recalculates the numbers that were worked out by hand in the text and in the exercises. It uses the function `max_min` from the section on fair sharing.

```python
# The small hand calculations of this chapter.
from math import ceil, exp, log, sqrt

import numpy as np

def near(x, y, tol=0.006):
    return np.allclose(x, y, rtol=tol, atol=1e-12)

# When a platform pays, and who pays for it.
pays_from = lambda fixed, own, connect: fixed / (own - connect)
assert near([pays_from(36, 6, 1), pays_from(12, 6, 1), pays_from(10, 4, 0.5)],
            [7.2, 2.4, 2.86])
assert 6 * 6 == 36 and 36 + 6 == 42 and 10 + 5 * 0.5 == 12.5
bill = 128 * 720 * 2.5
assert bill == 230_400 and 64 * 720 * 2.5 == 115_200 and 32 * 720 * 2.5 == 57_600
assert near([2.5 / 0.7, 2.5 / 0.56], [3.57, 4.46])
assert near([100_000 / (50_000 * u) for u in (0.8, 0.6, 0.4)], [2.5, 3.33, 5])
# Goodput, starts, places, ageing.
assert near([0.92 * 0.85 * 0.9, 0.92 * 0.95 * 0.9, 0.95 * 0.85 * 0.9],
            [0.70, 0.787, 0.727])
assert near([64 * 12 / 60, 20 / 0.9, 12 / 0.85, 50.3 / 8], [12.8, 22.2, 14.1, 6.29])
assert 60 / 5 == 12 and 1000 * 0.5 ** (7 / 7) == 500
# Remaining times: two kinds of jobs.
def rest(lengths, shares):
    t, p = np.array(lengths, float), np.array(shares)
    return (p @ t ** 2) / (2 * p @ t)
assert near([rest([1, 9], [0.5, 0.5]), rest([1, 31], [0.9, 0.1])], [4.1, 12.1])
assert near(0.225 * 0.5 + 0.775 * 15.5, 12.1) and 2 * 10 ** 2 / (2 * 10) == 10
H = lambda m: sum(1 / k for k in range(1, m + 1))
assert near([10 * H(4), H(64), 6 * H(5), 6 / 5], [20.8, 4.74, 13.7, 1.2])
idle = lambda r, g: g * sum(max(r) - x for x in r)
assert idle([1, 2, 3, 10], 8) == 192 and idle([2, 5, 11], 8) == 120
# Costs of a stop, best intervals, storms.
assert near([512 * (0.25 + 1 / 6), 512 / 6, 512 * 14.88, 25_429 * 2.5],
            [213, 85.3, 7619, 63_573])
best = lambda save, *every: sqrt(2 * save / sum(1 / e for e in every))
assert near([best(1, 360, 2880), best(1, 2880)], [25.3, 75.9])
assert near([best(2, 600, 2400), best(2, 2400)], [43.8, 98])
assert near([1 / 25, 0.003125 * 12.5, 5 * 0.003125], [0.04, 0.039, 0.0156])
assert near([64 * 84 / 20, 64 * 84 / 1000, 120 * 20 / 84, 22 * 84 / 20],
            [268.8, 5.376, 28.6, 92.4])
assert 40 * 50 / 10 == 200 and 100 * 10 / 50 == 20 and 14 * 50 / 10 == 70
assert near([16 / 3, 8 * 45 / 60 + 8 * 5 / 60, 16 * 0.1], [5.33, 6.67, 1.6])
assert near([30 / 3600, 1800 / 30], [0.0083, 60])
# Fair shares.
assert near([88 / 3, 176 / 3, 1 / (1 / 2 + 1), 1 / (1 + 1 / 6)],
            [29.33, 58.67, 2 / 3, 6 / 7])
assert (6 + 18, 12 + 12, 18 + 12) == (24, 24, 30)
assert list(max_min(90, {1: 10, 2: 25, 3: 40, 4: 60}).values()) == [10, 25, 27.5, 27.5]
twice = max_min(90, {1: 10, 2: 25, 3: 40, 4: 60}, {1: 1, 2: 1, 3: 1, 4: 2})
assert list(twice.values()) == [10, 20, 20, 40]
assert 2 * 40 + 20 == 100 and 4 * 40 + 32 * 20 == 800 and 0.02 * 40 == 0.04 * 20
assert near([0.25 / 64 / (16 / 512), 2 / 512 / (1 / 64)], [0.125, 0.25])
# Catching up, cold cache, visits, common groups.
assert 4000 * 10 / 2000 == 20 and 4000 * 10 / 400 == 100 and 3000 * 6 / 2000 == 9
assert 1 / 0.05 == 20 and near(100_000 * 0.05 ** 2, 250) and 200 / 10 == 20
assert near(1 - 0.25 ** 10 - 0.75 ** 10, 0.944)
# Parity.
clean = lambda rate: ceil(log(0.05) / log(1 - rate))
assert (clean(0.001), clean(0.04)) == (2995, 74) and near(log(0.05), -3.0)
assert near([3 / 500, 3 / 20_000, 40 * 3000], [0.006, 0.00015, 120_000])
assert near([1 - 0.9999 ** 1000, 1 - 0.9 ** 30, 1 - 0.99 ** 50, 1 - 0.98 ** 50],
            [0.095, 0.958, 0.395, 0.636])
assert near([1 - 0.9998 ** 5000, 0.09 * 0.002 + 0.01 * 0.12], [0.632, 0.00138])
assert near([(0 + 0.2 + 12) / 3, 20_000 * 0.00039], [4.07, 7.8])
assert near([4095 * 2 ** -24, 2 * 4095 * 2 ** -24, 2 * 999 * 2 ** -24],
            [2.44e-4, 4.88e-4, 1.19e-4])
assert 400 * 40 * 0.05 == 800 and near((120 - 40) / sqrt(40), 12.6)
assert near([1600 / 5.2e6, 18.9 + 29.75], [0.000308, 48.65])
# Designs, incident, laboratory.
assert near([60_000 / 720, 60_000 / 720 / 0.8, 40 / 18 + 1], [83.3, 104.2, 3.22])
per_job = 0.05 * 64 * 12 + 0.95 * 3.75 * 2.1
assert near([3.75 * 2.1, per_job, per_job / 0.4 / 64], [7.875, 45.9, 1.79])
assert 400 - 130 == 270 and 0.01 * 10_000_000 == 100_000
# Store or calculate again.
store_all = 1e9 * 80 * 8192 * 2 / 1e12
again = 1e9 / 20_000 / 3600 * 8 * 2.5
assert near([store_all, 20 * store_all, again], [1310.7, 26_214, 277.8])
assert near([26_200 / 278, store_all / 80, 20 * store_all / 80], [94.2, 16.38, 327.7])
# Special areas.
assert near([4e8 * 768 / 1e9, 1e7 * 384 * 8 / 1e9, 1e7 * 384 * 8 / 2 ** 30],
            [307.2, 30.72, 28.61])
assert near([0.99 ** 100, 0.09 * 0], [0.366, 0])
assert 20 + 80 + 15 + 40 + 100 + 60 + 20 == 335
print("all small calculations of this chapter: passed")
```

## Specialist platform failure contracts

A platform meets special areas sooner or later: vector search, telephones, speech, forecasts, robots. Each of them has its own chapter in this book. Here we ask only what a platform must agree on with such a team. In every area there is one agreement that is forgotten again and again, and whose absence is noticed only when something fails.

### ANN index engineering is a lifecycle problem

A search by meaning turns every product into a vector, a list of numbers, and looks for the vectors nearest to that of the question. Doing this approximately but quickly is called approximate nearest neighbour search, ANN (Chapter 82).

**The size.** With $N$ vectors of $d$ numbers with 4 bytes each, the vectors need $4Nd$ bytes. For 100 million vectors with 768 numbers, this is $4\cdot10^8\cdot768=307.2$ GB. The names of the products, the connections of the index, copies for reliability and working memory come on top. The exact search compares the question with *all* vectors. For a small collection this is right, and for a large one it serves as the reference with which the fast methods are compared. **Product quantization** makes the vectors smaller. It cuts each one into pieces and stores for each piece only the number of the most similar entry in a small table. This loses accuracy, and how much depends on the own data. So it is measured on them.

**The two families.** A graph index such as HNSW connects each vector with some neighbours and walks from one to the next. This needs memory for the connections, and a longer walk finds more. An inverted-file index divides the vectors into cells and searches only the nearest ones. A setting that is often called `nprobe` says how many. More cells cost time and miss less. Neither family is always the better one. The comparison needs the own questions, the own number of results, and besides the hit rate also memory, time for building, cost of changes and the slowest answers under load. A single fast answer with an index that lies completely in memory says little about daily work.

**Filters.** The customer wants only shoes in size 45 that are in stock. If one takes the 100 nearest products and filters afterwards, zero may remain, although thousands of suitable ones exist further back. One can filter during the search, build separate indexes for a stable property, first select and then search exactly, or fetch more if too few remain. Each way has a weak point. An own index per tenant, for example, is tiny for one and too large for a single machine for another. So measure the hit rate *with* the filter, compared with the exact search among the permitted products. And if the filter is a permission, check it again before showing the result, because the index may be some minutes old.

**The agreement.** New products appear every minute, and a large index cannot be built again every minute. So there is a large base that never changes, and a small part for news. A question goes to both. Repeated products are removed, the newest version wins, and tombstones hide what was deleted. From time to time, both are combined into a new base at a fixed offset of the log. The changes since then are added, and the new one is switched on as a whole together with the model that calculates the vectors. The forgotten agreement concerns deletions. If the combining began before a deletion and ends after it, the product is back. So the tombstones are applied once more before the switch.

### On-device inference and federated learning

A model on a telephone (Chapter 87) has no operator who starts it again. So the design begins with the questions: what happens without a network, how much memory is there, how warm does the device become, and how long does the first answer take? Test with the cheapest device that you support, and not with your own. A smaller file is not always a faster program, because the device may calculate some short forms of numbers slowly. Measure accuracy for each kind of device, and also speed after ten minutes, when the telephone has become hot and slows down. If the cloud helps out, this needs a time limit, a rule for private data and a behaviour for the case that it does not answer.

**The agreement about packages.** A package contains the model, the preparation of the input, the word list, a list of the abilities that it needs, a signature and a version. The telephone loads it in parts, checks that it is complete and suitable, and only then makes it active. The old package stays until the new one has proved itself. What is forgotten is the way back of the *local data*. If the new version has changed the stored history, the old one must still be able to read it. And the oldest devices, which are seldom online, receive a mistake last and also its repair.

**Federated learning** trains with data that stay on the devices. The server sends the model to some devices, each one learns a little with its own data, and only the changes come back and are averaged. How should one average? Suppose that one device has 90 examples and its change is 2, and another has 10 examples and its change is 10. Weighted by examples, the result is $(90\cdot2+10\cdot10)/100=2.8$. If each device counts the same, it is 6. The first answers “what is good for the average example”, the second “what is good for the average device”. So the goal must be stated. And whoever takes part has a charger and a good network in the evening. This is not the average customer. Devices that drop out and very different data can pull the result to one side.

**The agreement about privacy.** That the data stay on the device is no complete protection, because a change can betray what was in the data. **Secure aggregation** is a protocol by which the server sees only the sum of all changes. **Differential privacy** limits how much one person can influence the result at all, by cutting large changes and adding noise (Chapter 97). These are two different things. The first hides the single message, and the second protects against what the result itself betrays. A promise must also say who is protected, a single example or a complete person. The price of hiding is that one can no longer look for a poisoned change, and errors are harder to find. So measure for each kind of device how many could take part, did take part and dropped out, and do not report only those that finished.

### Real-time speech, audio, and perception

For a speech assistant (Chapter 86), only one time counts: from the end of my sentence to the first useful sound. It is the sum of many small ones. Assume 20 milliseconds for recording, 80 that the recognizer waits to hear what follows, 15 for encoding, 40 for the network, 100 until the first words of the answer, 60 for the voice and 20 for the buffer of the loudspeaker. Together these are 335 milliseconds, if one follows the other. Working in a stream lets later parts overlap. But the 80 milliseconds of listening ahead remain, because nobody can hear the future. And before all this, the system must notice that I have finished. A pause of 700 milliseconds as a sign would be longer than everything else together.

**The agreement about preliminary words.** The recognizer reports words at once and corrects them later. A text on the screen may change. An action may not. “Transfer 50...” can still become “15”. So each part of the text is marked as preliminary or final, and actions wait for the final one and, if they are important, for a confirmation.

**The agreement about interruption.** The customer speaks in the middle of the answer. This is called **barge-in**. The voice must stop, the prepared sound must be deleted, and the model should stop calculating. The difficulty is what comes *later*. A piece of sound that was already on its way arrives after the stop. So every turn has a number, called the epoch. An interruption raises it, and pieces with an old number are thrown away. The same helps if the connection breaks and is built up again. Stopping the local program does not stop a request on another computer, so it must be cancelled there too, and one must know what has already been done.

If the computer is too slow, it must be fixed in advance what is given up: old pieces, quality, or new customers. Simply leaving out some pieces of sound can confuse a recognizer that remembers the past. Then it must begin anew at a clean point. If sound and picture belong together, compare the times of *recording* and not of arrival, since clocks drift and the network delays. The test includes noise, accents, silence, interruptions and long conversations. A test with complete recordings, in which the system may listen to the end, says nothing about a live conversation.

### Forecasting coupled to optimization

How many winter coats should the shop order (Chapter 84)? A forecast says “100 on average”. That is not yet an answer. Let $q$ be the ordered number and $D$ the unknown demand. Each coat too many costs $C_o$ (overage), and each missing coat costs $C_u$ (underage). The cost is

```math
C_o\max(q-D,0)+C_u\max(D-q,0).
```

Look at one more coat. With probability $F(q)$, the demand is at most $q$, and the additional coat remains and costs $C_o$. With probability $1-F(q)$ it is sold and saves $C_u$. It is worth ordering more as long as the expected saving is larger. The best point is where both are equal:

```math
C_oF(q)=C_u\big(1-F(q)\big)\quad\Longrightarrow\quad F(q)=\frac{C_u}{C_o+C_u} .
```

If a missing coat costs 9 and one too many costs 1, this is $9/10$. So order as many as are enough in 90 of 100 cases, and not the mean. This task is called the **newsvendor problem**. With whole numbers, take the smallest $q$ at which $F$ reaches this value. Limited space, several products or several weeks need a larger calculation.

**The agreement about the data.** If coats were sold out in December, the sales show less than the demand. This is called censoring. Prices, advertising and the old rule for ordering have an influence too. So “sold” is not “wanted”. A test uses only what was known at the time of the forecast, and not the corrected values that arrived later. If there are forecasts for each shop and for the country, the parts should add up to the whole. This can be enforced by **reconciliation**, which changes all forecasts a little until the sums are right. It uses estimates of how the errors are related, and poor estimates can spoil the gain.

**The agreement about failure.** The planning program receives an old or missing forecast, or it does not finish in time. What then? The last valid plan must be there, a largest permitted change per day, and an independent check whether the plan is possible at all. A perfect forecast that leads to 40 trucks where there are 30 is worthless.

### Dynamic graphs, robotics, and scientific ML

**Graphs.** A network of customers, payments and devices (Chapter 49) needs clear meanings: what is a node, what is an edge, in which direction does it go, and since when does it exist? For a test, take the network as it was at the time of the decision. If one hides random edges instead, the training sees the future. In the service, a request that asks for the neighbours, their neighbours and so on can take far longer than the model itself. A node with a million neighbours is enough. So vectors are calculated in advance, their age is limited, and there is a rule for completely new nodes.

**Robots.** A robot acts on what it sees, and what it does changes what it sees next (Chapter 94). A policy that imitates a teacher well in single steps can still fail as a whole. A small mistake leads to a position that the teacher never showed, there the next mistake is larger, and so on. So the test is a complete run and not the error per step. The agreement concerns numbers and times: which coordinates, which units, how old may a picture be, and what does the robot do if none comes? A formal model with hidden states (a POMDP, Chapter 27) describes that the robot does not know everything. It does not replace the program that estimates the hidden part. Simulators allow thousands of dangerous trials. But friction, light and sensors are different there, and tasks for training must not be used again for the final test. Beside the learned policy stands a simple, fast supervisor. It must be fixed what it can recognize, what it may stop, and what happens if it loses the connection. Everything is recorded with a common clock, also each intervention of a human. And demonstrations by remote control have their own delay and their own selection.

**Science.** Where each experiment is expensive, a model suggests the next one (Chapter 56). A suggestion with a high expected gain can still be wrong if the model is too sure of itself, or if it ignores the price of the experiment. Results of a coarse and of a fine simulator are not the same kind of truth. So the version of the simulator, its accuracy, the boundary conditions and the units belong to every number, exactly as in our registry. If a measurement contradicts the prediction, the fault may lie in the simulator, the model, the measuring device or the goal. An experiment with a known result, repeated regularly, tells them apart.

### Multi-tenant research compute and safe migration

The two halves of this chapter fit into a few sentences each. For the shared cluster: the control plane decides, and the data plane works. “Eight GPUs with a fast connection” is one wish for one place, and not eight single wishes. A user's dominant share is $\max_jr_{ij}/C_j$, where $r_{ij}$ is what user $i$ holds of resource $j$ and $C_j$ is all there is. Fairness in these shares does not remove holes. A job starts completely or not at all. A stop needs a warning, a tested checkpoint and an honest account of the lost work. A job that has filled the memory and hangs looks fully busy in the display. A training started by one user may not reach the data of another through a common cache. And who wants to repeat a result needs program, data, order of the data, hardware and the way of testing. The same bits on another kind of hardware are a much stronger demand than the same conclusion.

![A migration prepares and catches up state before shifting traffic, while keeping a compatible rollback path.](../../ml-interview-book/diagrams/integrated-migration.svg)

For the migration, the picture shows the order: copy, catch up, ready, canary, all. “Ready” is not one lamp but five that must all be green: the past is copied, the log is caught up, the forms fit, the comparison is clean, and the way back works. Traffic is switched by one pointer to a complete release, and not by one switch for each part. Chapter 68 explains the release as one bundle, and Chapters 102 and 142 contain interviews about it.

### Implementation laboratory

The program recalculates the numbers of this section: the size of the index, the time of the speech assistant, dominant shares, the two averages and the coats. Its last part is the five lamps. It is a check of arithmetic and no test of an index or a scheduler. The small table of the demand has only four values, so the best order can be found by trying them all.

```python
from dataclasses import dataclass
from math import isclose

assert 100_000_000 * 768 * 4 == 307_200_000_000
latency_ms = sum([20, 80, 15, 40, 100, 60, 20])
assert latency_ms == 335
def dominant_share(request, capacity):
    if len(request) != len(capacity) or any(c <= 0 for c in capacity):
        raise ValueError('matching resource vectors and positive capacities required')
    return max(r/c for r, c in zip(request, capacity))
assert isclose(dominant_share([8, 40], [80, 100]), .4)
assert isclose(dominant_share([16, 10], [80, 100]), .2)
updates, counts = [2., 10.], [90, 10]
assert isclose(sum(u*n for u,n in zip(updates,counts))/sum(counts), 2.8)
assert sum(updates)/len(updates) == 6.

demand = [(0,.1),(1,.2),(2,.3),(3,.4)]
def inventory_loss(q, overage=1, underage=9):
    return sum(p*(overage*max(q-d,0)+underage*max(d-q,0)) for d,p in demand)
assert min(range(5), key=inventory_loss) == 3

@dataclass(frozen=True)
class MigrationState:
    backfill_done: bool
    source_offset: int
    target_offset: int
    compatible: bool
    shadow_passed: bool
    rollback_ready: bool

def ready_to_canary(s):
    return (s.backfill_done and s.target_offset >= s.source_offset
            and s.compatible and s.shadow_passed and s.rollback_ready)

assert ready_to_canary(MigrationState(True,100,100,True,True,True))
assert not ready_to_canary(MigrationState(True,100,99,True,True,True))
assert not ready_to_canary(MigrationState(True,100,100,False,True,True))
assert not ready_to_canary(MigrationState(True,100,100,True,True,False))
print('Index bytes, audio budget, shares, federated weighting, inventory, migration: pass')
```

The demand is at most 2 with probability 0.6 and at most 3 with probability 1. The value 0.9 is reached only at 3, and trying all orders gives 3 as well. Note one weakness of the lamps. They compare a single offset. With several partitions, each one must be checked, as we saw. And `>=` is right for readiness but not for the comparison of values, for which both must be read at the same position.

### Exercises with solutions

**Exercise 99.R1 (index memory).** Ten million 384-dimensional float32 vectors have two replicas. Estimate vector storage only. **Solution.** $10^7\cdot384\cdot4\cdot2=30.72$ GB. The replicas are counted as two complete copies here. Connections, names, news, tombstones and a reserve for the change to a new index come on top. In binary units these are 28.61 GiB, the same amount with another unit.

**Exercise 99.R2 (post-filtering).** Only 1% of items are eligible and retrieval returns 100 unfiltered items. Is one eligible result guaranteed? **Solution.** No. If the suitable ones were spread by chance, one would be expected, and the probability of none would be $0.99^{100}=0.366$. In reality it can be much worse, if the suitable products are far away from the question. So filter during the search or fetch more, and measure the hit rate with the filter.

**Exercise 99.R3 (privacy distinction).** A team adds secure aggregation and advertises user-level differential privacy. What is missing? **Solution.** Nearly everything. It must be stated what “one user more or less” means. The influence of each user must be limited, noise must be added, and the losses of all rounds must be added up to one number. Secure aggregation only hides the single messages from the server. The sum can still betray somebody.

**Exercise 99.R4 (client objective).** Clients have 90 and 10 examples and updates 2 and 10. Compare example- and client-weighted means. **Solution.** By examples it is $(180+100)/100=2.8$, and by clients $(2+10)/2=6$. Both are right for different goals. In addition, only clients that take part are counted, and they are not a random selection.

**Exercise 99.R5 (interruption).** A speech assistant is cancelled but a late synthesis chunk arrives. What state prevents it from playing? **Solution.** The number of the turn. Each piece of sound carries it, the interruption raises the current number, the buffer is emptied, and pieces with a smaller number are thrown away. The calculation on the other computers is cancelled as well. If something was already carried out, such as an order, the assistant must say so.

**Exercise 99.R6 (decision quantile).** Overage costs 4 and underage costs 6. Which demand quantile minimizes the simple newsvendor loss? **Solution.** $6/(4+6)=0.6$, the 60th percentile. For several products that share a truck, or for several weeks, this rule alone is not enough.

**Exercise 99.R7 (fairness and placement).** A tenant is below quota but cannot start an eight-GPU job. Is the scheduler necessarily unfair? **Solution.** No. Perhaps eight are free, but not in one machine, or of the wrong kind. A quota is a right to a number and not to a certain form. The platform should show the reason and the expected start, and it can reserve a machine or stop borrowed jobs.

**Exercise 99.R8 (physical evaluation).** A robot's imitation loss improves, but closed-loop collisions increase. Give a coherent explanation and test. **Solution.** The loss was measured in positions that the teacher visited. The robot itself reaches others, and there its errors add up. Test complete runs from the same starting positions, with the real delay, and count collisions and interventions. Also check units, coordinates and the difference between simulator and reality.

## Fundamentals and follow-up

### Migration and version parity

**Fundamentals.** During a migration, the old and new stack process identical requests but only the old response is served. What can this detect?

**Follow-up.** A shadow comparison is clean, but the new after-write reads have different consistency semantics. How would you extend the migration check?

### Worked solutions

**Fundamentals.** The old and the new system see the same real requests, but only one of them speaks to the customer. So one can compare their answers, how long they need and how often they fail, with all the strange inputs that nobody would have invented for a test, and no customer is harmed by a mistake. What one does not see is how customers react to the new answers, and whether the new system would carry the whole load alone.

**Follow-up.** A single request is no longer enough, because the difference lies *between* two requests. I write a value and read it directly afterwards. The old store always shows the new value, and the new one perhaps only after a second. So I replay sequences in a test system: write and read, write twice and read, delete and read, each also with a lost answer and a repetition. Then I check statements that must always hold, for example “after a confirmed write, nobody sees an older version”. In the canary, each write returns a version number, and the next read of the same customer reports which version it has seen. Older ones are counted. If the new store is weaker by design, I either ask the main copy for a few seconds after a write, or the owner of the product accepts the delay in writing. The way back is tested with writes too, not only with reads.

## Further reading

Abhishek Verma et al., "Large-scale cluster management at Google with Borg" (EuroSys 2015). Ali Ghodsi et al., "Dominant resource fairness" (NSDI 2011). Ahuva Mu'alem and Dror Feitelson, "Utilization, predictability, workloads, and user runtime estimates in scheduling the IBM SP2 with backfilling" (EASY backfilling, 2001). Myeongjae Jeon et al., "Analysis of large-scale multi-tenant GPU clusters for DNN training workloads" (USENIX ATC 2019). Jeremy Hermann and Mike Del Balso, "Meet Michelangelo: Uber's machine learning platform" (2017). Martin Kleppmann, *Designing Data-Intensive Applications* (2017), on change data capture and schema evolution. Pramod Sadalage and Scott Ambler on expand–contract database refactoring. Chapters 70–77 provide the components that platforms assemble.

*Added for the theory sections (November 2026):* Ghodsi et al., "Dominant resource fairness: fair allocation of multiple resource types" (NSDI 2011); Mu'alem and Feitelson, "Utilization, predictability, workloads, and user runtime estimates in scheduling the IBM SP2 with backfilling" (IEEE TPDS 2001); Narayanan et al., "Heterogeneity-aware cluster scheduling policies for deep learning workloads" (OSDI 2020, arXiv:2008.09213); Qiao et al., "Pollux" (OSDI 2021, arXiv:2008.12260); Jeon et al., "Analysis of large-scale multi-tenant GPU clusters for DNN training workloads" (USENIX ATC 2019, arXiv:1901.05758); Hu et al., "Characterization of large language model development in the datacenter" (NSDI 2024, arXiv:2403.07648); Kokolis et al. (2024, arXiv:2410.21680); Choudhury et al., "MAST: global scheduling of ML training across geo-distributed datacenters at hyperscale" (OSDI 2024); Higham, *Accuracy and Stability of Numerical Algorithms* (2nd edition, 2002); Ross, *Stochastic Processes* (1996), the inspection paradox.

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02); [D06: Production ML engineering: technical debt and readiness](source:D06); [D07: Distributed-systems foundations: MapReduce, Dynamo, Spanner, Raft](source:D07).

*Added in December 2026.* What was read for this edition, and how far. Links to arXiv lead to the abstract, and each abstract was compared with the sentences of this chapter that use it. We did not repeat the experiments. The numbers come from the authors, and many works of 2026 are preprints.

**Clusters and schedulers.** Abstracts: Myeongjae Jeon et al., ["Analysis of large-scale multi-tenant GPU clusters for DNN training workloads"](https://arxiv.org/abs/1901.05758) (2019); Qinghao Hu et al., ["Characterization of large language model development in the datacenter"](https://arxiv.org/abs/2403.07648) (2024); Apostolos Kokolis et al., ["Revisiting reliability in large-scale machine learning research clusters"](https://arxiv.org/abs/2410.21680) (2024); Arissa Wongpanich et al., ["Machine learning fleet efficiency"](https://arxiv.org/abs/2502.06982) (2025); Deepak Narayanan et al., ["Heterogeneity-aware cluster scheduling policies for deep learning workloads"](https://arxiv.org/abs/2008.09213) (Gavel, 2020); Aurick Qiao et al., ["Pollux"](https://arxiv.org/abs/2008.12260) (2020); Kshiteej Mahajan et al., ["Themis"](https://arxiv.org/abs/1907.01484) (2019); Arnab Choudhury et al., ["MAST"](https://www.usenix.org/conference/osdi24/presentation/choudhury) (2024); Lingling Zeng et al., ["Kant"](https://arxiv.org/abs/2510.01256) (2025); Yukai Zhou and coauthor, ["COMPASS-ABS"](https://arxiv.org/abs/2609.18519) (2026); Jinghao Wang et al., ["DeepShare"](https://arxiv.org/abs/2609.16682) (2026); Khaled Aljbab and coauthor, ["OAK"](https://arxiv.org/abs/2609.19024) (2026); Haili Xiao et al., ["TARE"](https://arxiv.org/abs/2607.04935) (2026). The [page on Borg](https://research.google/pubs/large-scale-cluster-management-at-google-with-borg/) was seen in summary.

**Fair sharing.** In the paper of Ghodsi et al., ["Dominant resource fairness"](https://www.usenix.org/legacy/event/nsdi11/tech/full_papers/Ghodsi.pdf) (2011), we read the sections on the properties, the examples and the comparison with other rules. The short proofs in this chapter are our own versions. Abstracts: Giannis Fikioris et al., ["Incentives in dominant resource fair allocation under dynamic demands"](https://arxiv.org/abs/2109.12401) (2021); Mugen Blue et al., ["Tight worst-case completion-time bounds for dominant resource fairness"](https://arxiv.org/abs/2611.07905) (2026); Yunpeng Lou and coauthor, ["The price of strategyproofness in fair multi-resource allocation for cloud computing"](https://arxiv.org/abs/2609.38034) (2026); Serdar Metin, ["The dynamic DRF family"](https://arxiv.org/abs/2612.10904) (2026).

**Moving data.** Abstracts: Andreas Andreakis and Ioannis Papapanagiotou, ["DBLog"](https://arxiv.org/abs/2010.12597) (2020); by Andreas Andreakis alone, all 2026: ["A theoretical study of DBLog"](https://arxiv.org/abs/2605.31475), ["Generalized DBLog"](https://arxiv.org/abs/2609.08160), ["Extending DBLog-based incremental snapshots to handle orphan rows in CDC pipelines"](https://arxiv.org/abs/2611.10810), ["Machine-checked dual-write recovery from a commit log"](https://arxiv.org/abs/2608.00501) and ["Foundations of state replication without a change log"](https://arxiv.org/abs/2612.25885). In summary: Ian Rae et al., ["Online, asynchronous schema change in F1"](https://research.google/pubs/online-asynchronous-schema-change-in-f1/) (2013), and a [report by Stripe](https://stripe.com/blog/online-migrations) on a migration in four steps, which is good further reading.

**Programs that change programs, repeatability, debt.** Abstracts: Stoyan Nikolov et al., ["How is Google using AI for internal code migrations?"](https://arxiv.org/abs/2501.06972) (2025); Mario Corchero et al., ["Hybrid LLM-deterministic pipelines for enterprise-scale code migration at Bloomberg"](https://arxiv.org/abs/2611.05457) (2026); John Donaghy et al., ["OPEN-1B: a fully auditable training run"](https://arxiv.org/abs/2609.17380) (2026); in summary, D. Sculley et al., ["Hidden technical debt in machine learning systems"](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) (2015).

**Documentation.** Read through a tool that summarizes pages, on 25 December 2026: Slurm on [backfilling](https://slurm.schedmd.com/sched_config.html), [preemption](https://slurm.schedmd.com/preempt.html) and [priorities](https://slurm.schedmd.com/priority_multifactor.html); Kubernetes on [gang scheduling](https://kubernetes.io/docs/concepts/scheduling-eviction/gang-scheduling/) (beta since version 1.37 and switched off by default); Kueue on [quotas](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/) and [topology](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/); [Debezium for PostgreSQL](https://debezium.io/documentation/reference/stable/connectors/postgresql.html), of which only the first third was read; [MLflow](https://mlflow.org/docs/latest/ml/tracking/); and Confluent on [schema evolution](https://docs.confluent.io/platform/current/schema-registry/fundamentals/schema-evolution.html). Such details change, so look them up before you rely on them.

**The two failures.** We read the relevant paragraphs of the [order of the SEC against Knight Capital](https://www.sec.gov/files/litigation/admin/2013/34-70694.pdf) (2013). The [press release of the FCA](https://www.fca.org.uk/news/press-releases/tsb-fined-48m-operational-resilience-failings) on TSB (2022) and the [statement of the bank](https://www.tsb.co.uk/news-releases/slaughter-and-may/) on the independent report (2019) were read in summary, and the report itself was not read. The bank speaks there about its own case.

The questions marked as reported come from PracHub: [one-GPU and eight-GPU jobs](https://prachub.com/interview-questions/schedule-one-gpu-and-eight-gpu-model-jobs) (Anthropic, 2026), [scheduler for training and batch inference](https://prachub.com/interview-questions/design-a-job-scheduler-for-ml-training-and-batch-inference-on-a-shared-cluster) (Netflix, 2026), [GPU credits](https://prachub.com/interview-questions/design-a-gpu-credit-system-and-scheduler) (OpenAI, 2025), [moving a live database](https://prachub.com/interview-questions/zero-downtime-playbook-for-changing-or-moving-a-live-production-database) (Microsoft, 2026, for product managers) and [payroll](https://prachub.com/interview-questions/legacy-payroll-system-migration-plan) (Google, 2025, for product managers). We saw them as summaries of the pages. The wording and the answers are ours. Whether these questions were really asked at these companies was not verified.
