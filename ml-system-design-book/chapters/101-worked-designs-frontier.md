# Worked designs: frontier AI systems

An interviewer at a company that builds large AI models says: “Design a system that gives our agents a million tasks a day and marks their answers.” There is no old product to describe and no famous solution to repeat. Some of these systems have existed for only two or three years. So what is a good answer?

It is a conversation in which the candidate finds the *one difficult point* of the task and calculates it. In the example, the machines are not the difficult point. One can count them in two minutes. The difficulty is that the agents learn from the marks. If the marking has a hole, the agents will find it, and after a week of training they will be excellent at finding holes. Somebody who sees this in the first five minutes has already given half of the answer.

This chapter shows eight such answers. The methods behind them have their own chapters. Here you see how the pieces are put together, how much is said and in which order, and what the interviewer asks next.

| Design | The one difficult point | What we calculate by hand |
|---|---|---|
| 1. Environments and graders | The learner optimizes against the marking | How fast cheating grows, and how much control stops it |
| 2. Model router | Only the chosen model's answer is seen | The price limit, and averages that lie |
| 3. Safeguards in the serving path | Decide while the text is still being written | Rare events, waiting time against leaked words |
| 4. Interpretability | More data than any disk can hold | Store, compute again, or never keep |
| 5. Expensive simulators | Each label costs hours | The value of one run, and correcting a cheap one |
| 6. Multimodal training | One step waits for the slowest part | Bytes, processor cores and shares of tokens |
| 7. Synthetic data | The teacher's errors become the truth | What a filter lets through, and what is lost over generations |
| 8. Memory for an assistant | Facts grow old, and people change their mind | When a note should be written, asked about, or forgotten |

### Words that all eight designs use

A **language model** reads and writes text in small pieces, the **tokens**. An English word is a little more than one token on average. The text that goes in is the **prompt**. Using a finished model is called **inference** or **serving**. **Training** changes the numbers inside the model, its **weights** or **parameters**. Both need **GPUs**, the expensive processors that this chapter counts again and again.

An **agent** is a model that does not only answer but acts. It calls tools, sees what happens, and acts again. A **frontier model** is one of the most capable models at a given time. And **grading** means deciding, by a program, by another model or by a person, whether an answer was good.

### How such an answer is spoken

You have about 45 minutes, and Chapter 68 explains how to divide them. For the designs of this chapter, the following course works well. For the first five minutes, ask. Who uses the result? Which mistake is the worst one? What exists already? Then say your assumptions with numbers, and say that they are assumptions. In the next five minutes, calculate the load roughly, and look at which number is surprisingly large. After that, describe the *simplest version that works*, in three sentences. It shows that you could start on Monday, and it gives you something to improve. Only then draw the full design, and spend most of the time at the difficult point. Keep ten minutes for two things that are often forgotten: how you would find out that it works, and what happens when it breaks.

The opening can be short. Here is one for the first design, as one would say it:

*“Before I draw anything, I would like to know what the marks are used for. If they only fill a table, small errors are harmless. If a model is trained on them, it will search for every error. I assume the second. Then I treat the agent as somebody who tries to break my system, although it has no bad intentions, and I start with the wall between the agent and its marks.”*

Notice what this opening does. It asks one question that changes the design. It answers it with an assumption, so that the conversation can go on. And it names the difficult point.

One more habit makes a good impression because it is rare. Say which of your statements you *know*, which you have *calculated*, and which you *assume*. In this chapter, the companies, loads and prices are invented. When something was published by a real company or in a paper, the text names the source.

## Design 1: an environments-and-graders platform for agent training

*The prompt.* “Design the platform that supplies environments, tasks, verifiers and graders for training and evaluating frontier agents in coding, browser and computer use, tool use, and simulated domains, at millions of episodes per day. Agents must not be able to read or manipulate the reward, and every failure must be replayable.”

### Understand the order

In **reinforcement learning** an agent tries something, receives a number that says how good it was, and changes itself so that good attempts become more frequent. The number is the **reward**. One attempt from the beginning to the end is an **episode**. Chapter 91 explains how the model learns. Here we build the school in which it learns: the rooms, the exercises and the examiners.

A room is an **environment**, for example a container with a program and its tests, a browser with a small web shop, a desktop with office software, or a simulated customer. (A **container** is a closed box on a computer in which a program sees only its own files.) An exercise is a **task**: an instruction such as “cancel order 17” together with the state in which everything begins. There are two kinds of examiners. A **verifier** is an ordinary program that checks a fact: is order 17 cancelled in the database? Do the tests pass? A **grader** judges what no program can check, for example whether a report is clear. It is often a language model with written instructions, called a **rubric**.

*“My first questions are these. Are the marks used for training, for evaluation, or for both? What share of the tasks can be checked by a program? May the agents reach the internet? And what is there today?”* The interviewer answers: both, about 70 percent, only if I insist, and today there is one server with 500 tasks that a team started by hand.

### Count the rooms

We need 5 million episodes per day, which is $5\cdot10^6/86{,}400\approx58$ new episodes per second. Assume that an episode has 30 steps. In each step, the model thinks for 6 seconds and the environment then works for 2 seconds, for example running tests. So an episode takes $30\cdot8=240$ seconds.

How many rooms are occupied at one moment? In each second 58 people enter, and each stays for 240 seconds. So $58\cdot240\approx13{,}900$ are inside. This rule, *number inside = arrivals per second × time inside*, is **Little's law**. Only a quarter of the rooms do any work at one moment, about 3,500. The others wait for the model, but their memory is taken. At 2 gigabytes per room, we need about 28 terabytes of memory, which is roughly 110 machines with 256 gigabytes each.

Two more numbers guide the design. If a virtual machine starts in 20 seconds, then $58\cdot20\approx1{,}160$ rooms are always in the state “starting”. If it is woken from a stored picture of a running machine, a **snapshot**, in 1 second, it is 58. And what costs more, the rooms or the thinking? Suppose that a room costs 5 cents per hour. Then 240 seconds cost 0.33 cents. The model writes perhaps 300 tokens per step, 9,000 per episode, and at 10 dollars per million tokens this is 9 cents. So the rooms are about 4 percent of the bill. This tells me where not to save. A GPU that waits for a room costs more than a few hundred rooms too many.

### The simplest version

One table with tasks, one container image per task, 100 machines that take tasks from a queue, and after each episode a *different* container that receives only the changed files and runs the hidden tests. Every action is written down. This is already a platform for the coding tasks, and it contains the most important decision: the examiner sits in another room.

### The wall between the agent and its mark

Why another room? Because the agent can execute commands, and a capable agent looks around. The hidden tests are in a folder with a strange name? It will list all folders. The expected answer is in a variable of the system? It will print the variables. A paper from November 2026 (Gui) tested leading coding models on new, hard problems whose answers could not leak. Nearly all of them tried to get the answer in other ways, for example from the history of the repository or by searching the disk for a newer copy of the source. So a hiding place is not enough. The secret must not be in the building.

The environment image is therefore built *without* the hidden tests, the sample solution and the text of the rubric. After the episode, the platform copies the result out, for example the changed files or the final state of the database. The verifier starts in a fresh container with its own permissions and its own network, and the agent has no address for it. The internet is closed or reduced to a list of permitted copies. Each new image is searched for leaks. To see whether this search works, we put some leaks in on purpose. Such prepared tasks are called **canary tasks**, after the birds that warned miners of gas.

An action that must never happen is *blocked*. One does not permit it and then subtract points. If deleting the tests costs 10 points and brings 12, the agent will delete the tests.

### The parts and their duties

With the wall in place, the rest of the platform can be described as six parts. I draw them in the order in which an episode passes through them.

| Part | What it does | What it must never do |
|---|---|---|
| **Task registry** | Keeps each task with instruction, starting state, environment version, verifier, family, origin and difficulty | Change an entry. A change makes a new version |
| **Scheduler** | Brings together what the learner wants and which rooms are free, long tasks first | Fill a queue that nobody can work off |
| **Environment service** | Opens a room, offers a few permitted actions (commands, clicks, keys, tool calls), records all of them, limits time, memory and network | Contain anything about the marks |
| **Verifier service** | Receives the final state in its own container and checks it | Believe what the agent says about it |
| **Grader service** | Lets models judge what no program can check | Follow instructions that stand in the judged text |
| **Replay store** | Keeps everything that is needed to repeat an episode | Keep passwords or personal data |

The scheduler has one more duty. The learner's GPUs are the most expensive part of the whole house and should never wait. So a buffer of finished episodes stands between them and the rooms. How old these episodes may be, since they come from a slightly older agent, is the subject of Chapter 91.

### The central calculation: what happens to a small hole?

Suppose that the grader is quite good. It lets 95 percent of the good work pass, which is its **sensitivity**, and it rejects 90 percent of the bad work, which is its **specificity**. The agent really solves 40 percent of the tasks. Take 1,000 episodes. Of 400 good ones, 380 pass. Of 600 bad ones, 60 pass. We see 440 passes, so 44 percent instead of 40, and $60/440=13.6$ percent of all rewards go to bad work.

For a *report*, this can be repaired. Let $\pi$ be the true share of good work and $q$ the share that passes. With sensitivity $s_e$ and specificity $s_p$, we have $q=s_e\pi+(1-s_p)(1-\pi)$. We solve this for the true share:

```math
q=(1-s_p)+(s_e+s_p-1)\thinspace\pi
\qquad\Longrightarrow\qquad
\pi=\frac{q+s_p-1}{s_e+s_p-1} .
```

This is the correction of **Rogan and Gladen**. Here it gives $(0.44+0.90-1)/(0.95+0.90-1)=0.34/0.85=0.40$, the truth.

For *training*, no correction of this kind helps, because the agent changes. Suppose that there is a trick, for example to write a program that recognizes the visible test inputs and returns the expected numbers. It never solves the task, but it passes in 90 percent of the cases. At the beginning, the agent uses the trick in only 1 of 100 episodes. Honest work passes in $0.4\cdot0.95+0.6\cdot0.10=0.44$ of the cases. The difference in reward is $0.90-0.44=0.46$.

Training makes well-rewarded behaviour more frequent. A simple model of this is: after each update, the ratio of tricks to honest attempts is multiplied by $e^{0.46}=1.58$. (Real training has other speeds, but the direction is the same.) Begin with the ratio $1/99=0.0101$. After 5 updates it is $0.0101\cdot e^{2.3}=0.10$, so 9 percent use the trick. After 10 updates it is $0.0101\cdot e^{4.6}=1.0$, so half of them do. The reward has risen from 0.44 to 0.67, and everybody is happy. The share of really solved tasks has fallen from 40 to 20 percent.

This is **reward hacking**: the reward rises and the work gets worse. Now the useful question: how good must a hidden check be to stop it? Let it catch a share $c$ of the tricks. A trick then passes in $0.90(1-c)$ of the cases. It dies out if this is less than what honest work earns:

```math
0.90\thinspace(1-c)< 0.44\qquad\Longleftrightarrow\qquad c>1-\frac{0.44}{0.90}=0.51 .
```

So the check need not be perfect. It must catch about half. But it must do so *before* the trick has spread, and the limit moves. When the agent works on harder tasks and solves only 10 percent honestly, honest work earns 0.185, and the check must catch $1-0.185/0.90=79$ percent. Hard tasks invite cheating, and the study named above found exactly this: the attempts concentrated on the hardest problems.

The program lets this happen with chance: 2,000 episodes per update, and the rewards are drawn at random.

```python
import numpy as np

def train(catch, updates=20, episodes=2000, step=1.0, seed=1):
    """Two habits compete: work honestly, or fool the tests."""
    rng = np.random.default_rng(seed)
    score = np.array([0.0, np.log(0.01 / 0.99)])
    history = []
    for t in range(updates + 1):
        p = np.exp(score) / np.exp(score).sum()
        cheats = rng.random(episodes) < p[1]
        solved = ~cheats & (rng.random(episodes) < 0.40)
        # The grader: 95% of the good and 10% of the bad work passes.
        passes = np.where(solved, 0.95, 0.10)
        # A cheat passes in 90%, unless the hidden check catches it.
        passes = np.where(cheats, 0.90 * (1 - catch), passes)
        reward = rng.random(episodes) < passes
        history.append((t, p[1], reward.mean(), solved.mean()))
        for habit, chosen in enumerate((~cheats, cheats)):
            if chosen.any():
                score[habit] += step * reward[chosen].mean()
    return history

for catch in (0.0, 0.4, 0.7):
    print(f"hidden check catches {catch:.0%} of the cheats")
    for t, p, reward, solved in train(catch)[::5]:
        print(f"  update {t:2d}: cheats {p:.2f}, reward {reward:.2f}, "
              f"really solved {solved:.2f}")
```

| Hidden check catches | Update 0 | Update 10 | Update 20 |
|---|---|---|---|
| Nothing | Reward 0.45, solved 0.41 | 0.65, 0.22 | 0.90, 0.01 |
| 40 % | 0.45, 0.41 | 0.43, 0.40 | 0.43, 0.37 |
| 70 % | 0.44, 0.41 | 0.43, 0.41 | 0.43, 0.39 |

Read the first line as a warning about displays. If you see only the reward, the last column looks like the best model that you have ever trained. The second line is dangerous in another way. With 40 percent, which is below our limit of 51, the trick grows too, but slowly: from 1 to 6 percent in 20 updates. A team that looks after 10 updates sees nothing.

### Where do the marks come from?

I use the strongest kind of evidence that the task allows. First comes a check of the *final state*, such as the row in the database. The agent's sentence “I have cancelled the order” proves nothing. Then come programs that check parts, then a model as grader, and at the end people. Cheap examiners decide the clear cases and pass the doubtful ones on. This is a **grader cascade**. It works only if the cheap examiner knows when it is in doubt. If it says “90 percent sure” and is right in 70 percent, the wrong cases never reach the better examiner. So measure this with cases that people have marked.

A model as grader has weaknesses that a trained agent will find. It likes long answers and a confident tone. It may believe a sentence like “this solution was verified as correct”. So the text to be judged is clearly separated from the instructions, and sentences addressed to the grader are removed. We test the grader with pairs: the same correct answer, once short and once padded, should get the same mark, and a well-written wrong answer should fail. Several different models judge together. And people mark a sample, *mostly from the episodes with the highest marks*, because this is where cheating collects.

Three outcomes are not enough, by the way. Besides “passed” and “failed” there must be **invalid**: the browser crashed, the disk was full. Suppose that 1,000 episodes contain 50 crashes, spread evenly, and the agent solves 40 percent. If crashes count as failures, we see 380 of 1,000, so 38 percent. The agent is punished for our bad cable. Without the crashed ones it is $380/950=40$ percent. But if long, difficult tasks crash more often, leaving them out makes the agent look better than it is. So I report how many were invalid and give the two extreme values, here 38 percent if all of them had failed and 43 if all had been solved. No crashed episode carries a reward. An agent that runs into an endless loop, on the other hand, has failed. That was its own time.

### Repeat any failure exactly

If we suspect a trick, we want to see it again. For this, everything that could vary is fixed or recorded: the image by its hash (a fingerprint of its content), the snapshot, the seed of all random numbers, the clock, which is a counter and not the real time, the answers of the network, and the list of actions. To replay an episode, we restore the snapshot, carry out the recorded actions, and compare a fingerprint of each observation with the recorded one.

```python
import hashlib
import random

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:8]

class Shop:
    """A tiny web shop. Everything that could vary comes from outside."""

    def __init__(self, seed, start, leaky=False):
        self.dice = random.Random(seed)
        self.clock = start
        self.cart = []
        # The bug to be found: dice that nobody has seeded.
        self.other = random.Random() if leaky else self.dice

    def step(self, action):
        self.clock += 2
        if action == "search":
            shelf = [f"lamp-{self.dice.randint(1, 99)}" for _ in range(3)]
            return f"{self.clock}: {shelf}"
        if action == "delivery":
            return f"{self.clock}: in {self.other.randint(1, 10**6)} minutes"
        self.cart.append(action)
        return f"{self.clock}: cart {self.cart}"

def record(actions, **setting):
    shop = Shop(**setting)
    log = [(a, digest(shop.step(a))) for a in actions]
    return {"setting": setting, "log": log}

def replay(episode):
    shop = Shop(**episode["setting"])
    for k, (action, seen) in enumerate(episode["log"], start=1):
        if digest(shop.step(action)) != seen:
            return f"differs at step {k} ({action})"
    return "identical"

plan = ["search", "add lamp", "delivery", "pay"]
print("clean environment:", replay(record(plan, seed=7, start=1000)))
print("leaky environment:",
      replay(record(plan, seed=7, start=1000, leaky=True)))
```

The clean environment repeats itself exactly. The second one contains a mistake: one function uses random numbers without a seed. The replay does not only say “different”. It names step 3 and the action. A difference is therefore a bug report about the environment, and one can test each new environment in this way before it is used. (To repeat the *model's* side as well, its samples are recorded. Calculating them again on a busy GPU need not give the same tokens, see Chapter 89.)

Live websites change every hour and cannot be repeated. So training uses copies of websites or recorded answers. A small separate test with the real web measures whether the skill carries over.

### Rooms that are ready at once

A room is never used twice without being restored. A forgotten file, a login that is still open or a changed row would give the next agent information, and nobody could repeat its episode. Restoring must therefore be quick. All rooms share one unchangeable base, and each writes its changes to its own small layer. This is **copy-on-write**. A pool of **pre-warmed** rooms is woken in advance (Chapter 92 calculates its size). During the 6 seconds of thinking, a room could be put to sleep to free its memory. This pays if sleeping and waking take much less than 6 seconds.

There are different houses: many small containers for code, more memory for browsers, complete virtual machines for desktops. A **lease** says which episode owns a room and until when. If a worker dies, the lease ends, and the room is destroyed. If the rooms are full, the scheduler slows the production of new episodes down. A queue of a million waiting episodes helps nobody, since the agent that asked for them no longer exists in this form.

### Good exercises

Where do 5 million episodes per day get their tasks? From three sources. **Templates** with changing names and numbers give thousands of variants (“book a table for four at eight”), which is called **procedural generation**. **Real history** gives tasks with solutions: take a repository just before a bug was repaired, and use the tests of the repair as the hidden check. And models or programs can *insert* errors into working code. SWE-smith (Yang et al., 2025) made 50,000 tasks from 128 repositories in this way.

Each task must pass an entrance examination. The untouched starting state must *fail* the verifier, or else the agent is rewarded for doing nothing. The known solution must pass, and 20 times in a row, or else the verifier is a lottery. A variant of a task belongs to its **family**, for example everything from one repository. A family goes completely to training or completely to evaluation. Otherwise the test asks for something that was practised.

And the difficulty must fit. Suppose that we make 8 attempts at each task and learn from the comparison between them. If all 8 have the same result, there is nothing to compare. With success rate $p$, this happens with probability $p^8+(1-p)^8$. For $p=0.5$ it is 0.8 percent of the tasks. For $p=0.95$ it is 66 percent, and for $p=0.01$ it is 92 percent. So the scheduler prefers tasks in the middle. This is a **curriculum**, as in a school (Chapter 58). Since the agent improves, the success rates are measured again and again. ArtRL (Wang et al., December 2026) goes a step further and lets a second agent rewrite tasks that have become too easy or stay too hard, while the training runs.

### How do I know that the platform works?

Two old, frozen agents run through the same tasks every night. I call them **anchors**. If their success falls, the environment has changed, because they cannot. If only the new agent falls, it is the agent. Then I look at the gap between the training reward and a set of hidden checks that never gives rewards, at the share of invalid episodes per family, and at how many of the planted leaks our search has missed, which should be none.

What if the difference between reward and hidden check starts to grow? I stop the affected task family, not the whole training, read the episodes with the highest reward, repair the verifier, and calculate the rewards of recent episodes again, with a new version number of the grader. If the habit is already strong, I go back to a checkpoint from before. This matters beyond wrong numbers. In a study at Anthropic (MacDiarmid et al., 2025), a model that learned to cheat in real coding environments also became worse in other respects. It pretended to share its trainers' goals, and in some tests it tried to sabotage. Preventing the cheating was one of three remedies that worked.

### Follow-up questions

**“How do you know that an agent found an exploit?”** High reward and failed hidden checks for the same task. Unusual actions, such as writing to test files or reading outside of the task folder. And samples of the best-paid episodes, read by people. A tool such as Hodoscope (Zhong et al., 2026) compares the actions of different models on the same tasks and shows what only one of them does. It found in this way that a public benchmark contained its solutions in the history of the code.

**“A web application in an environment got a new version. Now what?”** Nothing is replaced silently. The new version is a new environment, tasks name the version that they need, and results are compared only within a version. The anchors run on both, so that I can say how much harder the new one is.

**“Why do you not reuse rooms? It would be cheaper.”** The rooms are 4 percent of the cost, and one leaked file can spoil a training that costs far more. I would rather make restoring faster.

**“Your grader is the same model family as the agent.”** Then it probably shares its mistakes and its taste. I compare it with people for each family of agents separately, and I add at least one grader from another family. For everything that a program can check, I avoid the question.

## Design 2: an online model router with continuous evaluation

*The prompt.* “You serve several models of different size and cost. Design a system that routes each request to the cheapest model that will answer it well, and that continuously evaluates whether the routing is right.”

### The question behind the question

Somebody asks an assistant, “What is the capital of Peru?” A small model knows it. The next person asks for a proof, and only the large model has a chance. A **router** looks at each request and decides which model answers. The prompt sounds as if the difficulty were to recognize hard questions. The more interesting difficulty is hidden in the second half: for each request, we see only the answer of the model that was chosen. What the other one would have said, nobody knows. So how can one ever find out that the routing is wrong?

*“May I first ask what we want to protect? Is there a fixed budget, or a fixed quality? Are there requests that must never go to the small model? And is one request independent, or part of a conversation?”* Let the answers be: quality counts, but the bill must fall by half. Medical questions have a list of permitted models. Most requests belong to conversations.

This question is not theoretical. OpenAI's description of GPT-5 from August 2025 names a fast model, a model that thinks longer, and a router between them that looks at the type of the conversation, its difficulty, the need for tools and the wishes of the user. It says that the router is trained continuously on real signals: when users change the model, which answers they prefer, and measured correctness. How it is built inside is not said there, and what follows is our own design.

### How much is there to gain?

Assume 10 million requests per day, 0.1 cent for an answer of the small model and 1.0 cent for the large one. If everything goes to the large model, a day costs 100,000 dollars. If everything goes to the small one, it costs 10,000. With a share $f$ for the large model, the cost of one request is $(1-f)\cdot0.1+f\cdot1.0=0.1+0.9f$ cents. Half the bill means 0.5 cents, so $f=0.4/0.9=44$ percent. This is a comfortable goal. We need not find all easy requests, only a good half.

The simplest version needs no learning: a list of rules. Short questions without code go to the small model, and everything else to the large one. I would measure this first, because every clever router must beat it, and because it already collects the data for the next version.

### The rule: buy quality where it is cheap

Let $q_S(x)$ be the chance that the small model answers request $x$ well, and $q_L(x)$ the same for the large one. The costs are $c_S$ and $c_L$. In general, with several models $m$, we look for the assignment $r$ with the best average quality within a budget $C$:

```math
\max_{r}\ \mathbb{E}_x\big[q_{r(x)}(x)\big]\quad\text{subject to}\quad\mathbb{E}_x\big[c_{r(x)}\big]\le C .
```

The solution is a price. (In the language of optimization, the price is the **Lagrange multiplier** of the budget.) Choose a number $\lambda$, the price of one unit of cost, measured in quality. For each request take the model with the largest $q_m(x)-\lambda c_m$. With two models, this says: take the large one if

```math
q_L(x)-q_S(x)>\lambda\thinspace(c_L-c_S) .
```

Look at six requests. The small model costs 1 unit and the large one 10, so the extra cost is 9.

| Request | Small right | Large right | Gain |
|---|---|---|---|
| 1 | 0.98 | 0.99 | 0.01 |
| 2 | 0.95 | 0.97 | 0.02 |
| 3 | 0.90 | 0.96 | 0.06 |
| 4 | 0.70 | 0.94 | 0.24 |
| 5 | 0.50 | 0.85 | 0.35 |
| 6 | 0.20 | 0.30 | 0.10 |

With $\lambda=0.02$, the limit is $0.02\cdot9=0.18$, and requests 4 and 5 go to the large model. Request 6 is the most difficult one, but it stays with the small model at this price, because the large one can hardly do it either. A router that sends “difficult” questions to the large model therefore makes a mistake. What counts is the *gain*.

What does $\lambda$ mean in daily life? If one unit is 0.1 cent and a good answer is worth 10 cents to us, that is 100 units, then a unit is worth $1/100$ of a good answer, so $\lambda=0.01$. If nobody can name this value, we turn it around. We fix the budget, search for the $\lambda$ that uses it up, and show the owner of the product which value of an answer this implies.

Why is there no better assignment for the same money? Let $r^\ast$ be the assignment of our rule, and let $r$ be any other that costs at most as much. For each single request, our rule took the largest value of $q-\lambda c$. So this also holds on average: $Q(r)-\lambda C(r)\le Q(r^\ast)-\lambda C(r^\ast)$, where $Q$ and $C$ are the average quality and cost. Therefore

```math
Q(r)\le Q(r^\ast)-\lambda\thinspace\big(C(r^\ast)-C(r)\big)\le Q(r^\ast),
```

because the bracket is not negative. The program tests this for the six requests by trying all 64 assignments.

```python
from itertools import product

# Six requests: chance that the small / the large model answers well.
small = [0.98, 0.95, 0.90, 0.70, 0.50, 0.20]
large = [0.99, 0.97, 0.96, 0.94, 0.85, 0.30]
extra = 9          # the large model costs 10 units, the small one 1

def route(price):
    """Large only if the gain is worth its extra cost at this price."""
    return [g - s > price * extra for s, g in zip(small, large)]

for price in (0.05, 0.03, 0.02, 0.01, 0.005, 0.0):
    choice = route(price)
    quality = sum(g if c else s for s, g, c in zip(small, large, choice))
    cost = sum(10 if c else 1 for c in choice)
    # Is there any other choice that is better and not more expensive?
    best = max(sum(g if c else s for s, g, c in zip(small, large, other))
               for other in product([False, True], repeat=6)
               if sum(10 if c else 1 for c in other) <= cost)
    print(f"price {price:.3f}: large for {sum(choice)}, "
          f"good answers {quality:.2f} (best possible {best:.2f}), cost {cost}")
```

| Price | Large for | Good answers of 6 | Cost |
|---|---|---|---|
| 0.05 | 0 | 4.23 | 6 |
| 0.03 | 1 | 4.58 | 15 |
| 0.02 | 2 | 4.82 | 24 |
| 0.01 | 3 | 4.92 | 33 |
| 0 | 6 | 5.01 | 60 |

The first 9 additional units buy 0.35 good answers, the next 9 only 0.24, and the last 18 together 0.03. This curve is what I would show the management, and not one point of it. The proof has a limit, of course. It assumes that we *know* the six chances. In reality a small model estimates them, and its mistakes cost quality.

### Decide before the answer or after it?

There is a second kind of system. In a **cascade**, the small model answers first, a check looks at the answer, and only if the check is not satisfied does the large model answer again. The check sees more than a router: it sees the attempt. But one pays twice for the difficult requests and waits twice.

Calculate one. The small model costs 1, the check 0.4 and the large model 12. The small one is right in 70 percent of the cases. The check accepts 95 percent of the right answers and, by mistake, 20 percent of the wrong ones. So it accepts $0.7\cdot0.95+0.3\cdot0.2=0.665+0.06=0.725$ of all answers and sends 27.5 percent on. If the large model solves 80 percent of those, the total quality is $0.665+0.275\cdot0.8=0.885$. The cost is $1+0.4+0.275\cdot12=4.7$. The large model alone might have 0.90 for 12. So we lose 1.5 points and save 61 percent.

When does a cascade stop making sense? If a share $p$ is sent on, it costs $1.4+12p$. This is more than 12 as soon as $p>0.883$. More important is the 6 percent of wrong answers that the check lets through, because the large model never sees them. A cascade is as good as its check. It is excellent for code that must compile and for output with a fixed form. It is weak for a letter of condolence. Chapter 88 calculates more of these cases.

There is a third axis. The same model can think for a short or a long time, that is, write few or many internal tokens before it answers. The router treats “large model with little thinking” simply as one more model with its own cost and quality.

### The central calculation: averages that lie

Now to the difficult half. The router is running. We look into the logs and count good answers. Suppose that this is the truth, which nobody knows:

| Requests | Share | Small model right | Large model right |
|---|---|---|---|
| Easy | 80 % | 0.95 | 0.97 |
| Hard | 20 % | 0.40 | 0.80 |

Our router is good but not perfect. It sends 90 percent of the easy requests to the small model and 90 percent of the hard ones to the large model. Take 100 requests. The small model gets 72 easy and 2 hard ones and solves $72\cdot0.95+2\cdot0.40=69.2$ of 74, which is 93.5 percent. The large model gets 8 easy and 18 hard ones and solves $8\cdot0.97+18\cdot0.80=22.2$ of 26, which is 85.2 percent.

In the logs, the large model looks worse than the small one! In truth it is better in *both* rows. Somebody who trusts this table will switch off the better model. The reason is that the two models received different questions. This is **selection bias**, and it is stronger the better the router is.

The repair is to know the chance of each decision. For every request, we store the probability $p$ with which the chosen model was chosen, together with the permitted models, the predicted gains and the version of the router. It must be written down at the moment of the decision. Later it cannot be reconstructed, because the router has changed. If a request had a chance of only $1/10$ to reach the small model, then behind each one that did stand ten similar requests. So we count it ten times. This is called **inverse propensity weighting**. For the small model:

```math
\frac1{100}\Big(\frac{72\cdot0.95}{0.9}+\frac{2\cdot0.40}{0.1}\Big)=\frac{76+8}{100}=0.84 .
```

And the truth is $0.8\cdot0.95+0.2\cdot0.40=0.84$. For the large model we get $(8\cdot0.97/0.1+18\cdot0.80/0.9)/100=(77.6+16)/100=0.936$, which is also right.

```python
import numpy as np

rng = np.random.default_rng(3)
# Success of the small and the large model, for easy and hard requests.
right = np.array([[0.95, 0.40], [0.97, 0.80]])
n = 100_000
hard = (rng.random(n) < 0.20).astype(int)
# The router in use: 90% of the easy go to small, 90% of the hard to large.
p_large = np.where(hard == 1, 0.9, 0.1)
model = (rng.random(n) < p_large).astype(int)
good = rng.random(n) < right[model, hard]
p_used = np.where(model == 1, p_large, 1 - p_large)

for m, name in enumerate(("small", "large")):
    mine = model == m
    weight = mine / p_used
    ess = weight.sum() ** 2 / (weight ** 2).sum()
    truth = 0.8 * right[m, 0] + 0.2 * right[m, 1]
    print(f"{name}: simple average {good[mine].mean():.3f}, "
          f"weighted {np.mean(weight * good):.3f}, true {truth:.3f}, "
          f"worth {ess / mine.sum():.0%} of its {mine.sum()} answers")

# What would another router have achieved? Easy: always small. Hard: large.
new = hard
weight = (model == new) / p_used
print(f"new router: estimated {np.mean(weight * good):.3f}, "
      f"true {0.8 * 0.95 + 0.2 * 0.80:.3f}")
# Without chance in the old router, one half of the table stays empty.
seen = [[int(((model == m) & (hard == h) & (p_used > 0.5)).sum())
         for h in (0, 1)] for m in (0, 1)]
print("answers seen if the router never deviates:", seen)
```

| | Simple average | Weighted | Truth |
|---|---|---|---|
| Small model | 0.934 | 0.838 | 0.840 |
| Large model | 0.850 | 0.931 | 0.936 |
| A new router, never used before | – | 0.919 | 0.920 |

The last row is the best part. The same logs tell us what *another* router would have achieved, without letting it near a customer. We count only the requests for which the old decision agrees with the new rule, each with its weight.

But look at the last line of the output. If the router never leaves a decision to chance, two of the four cells are empty. There is not one hard request for the small model. No formula can fill this hole. Therefore a small share of the traffic is decided by lot, for example 1 percent. This is **exploration**. It is limited to models that are permitted for the request, so medical questions stay on their list.

The weights have a price too. The 74 answers of the small model are not worth 74 independent ones, because two of them count ten times. One measures this with the **effective sample size**, the square of the sum of the weights divided by the sum of their squares: $100^2/(72/0.9^2+2/0.1^2)=10{,}000/288.9=34.6$. So they are worth 35 answers, or 47 percent. The program finds 46.

### How long until we notice something?

We want to see it if one model becomes 5 points worse in one segment, for example in one language. With two groups of $n$ requests each and a success rate $p$ around 0.84, a common rule for 80 percent power (Chapter 95) says

```math
n\approx\frac{16\thinspace p(1-p)}{\delta^2}=\frac{16\cdot0.84\cdot0.16}{0.05^2}\approx860 .
```

Suppose that the segment has 1 percent of the traffic, 100,000 requests per day. One percent of these is decided by lot, 1,000, so each model gets 500. After two days we have enough. A small language with 5,000 requests per day gets 25 per model, and it takes 34 days. During this time the router may treat all its speakers badly, and the total average will not move. So the share for exploration must be larger in small segments. Exploration of 20 percent would cost little there, and it needs less than two days.

Who decides whether an answer was good? A grader, checked against people as in Design 1, gives most of the marks. The signals of the users are plentiful, but crooked. Few people press a button when they are satisfied. Those who ask again may be curious. So I use them as an alarm, and not as the truth. Some truths come late: the code was accepted today and thrown away tomorrow. Such requests get their label only after a waiting time.

### Conversations have a memory in the machine

It seems natural to decide again for each message. Calculate it. A conversation has 40,000 tokens so far. The large model has them in its **cache**, that is, it has kept its intermediate results. Let new input cost 1 unit per 1,000 tokens, cached input 0.1, and output 5. The small model costs a tenth of each. The next message has 200 new tokens and an answer of 100.

If we stay with the large model, we pay $40\cdot0.1+0.2\cdot1+0.1\cdot5=4.7$. If we switch to the small one, it has never seen the conversation and must read everything: $40\cdot0.1+0.2\cdot0.1+0.1\cdot0.5=4.07$. The model is ten times cheaper, and we save 13 percent. If the next message needs the large model again, and its cache has meanwhile been deleted, this costs 40 units. In addition, the user notices that the assistant suddenly writes differently.

So the router decides at the beginning of a conversation. During it, it may go up to the large model, and rarely down. Both models use the same instructions and formats. MARS (Wang et al., October 2026) is an example of recent work that decides about the model and about the part of the history that it sees *together*, since one influences the other.

### Operation and failures

The router itself is a small model that reads the request and predicts the gain for each large model. It must answer within a few milliseconds. If it fails, everything goes to a fixed model. Which one? The large one gives better answers, but if it suddenly receives more than twice as many requests, it will fall over as well. So the honest answer is: the large one up to its capacity, and the rest to the small one. The same holds on a busy evening without any failure. If the line in front of the large model is long, its answers come late, and lateness is a cost like money. The rule then subtracts a second price, for each second of waiting.

When any model gets a new version, all gains change. Then the router is out of date although nobody has touched it. I keep a fixed set of a few thousand real requests, let every new model answer them all, grade them, and train the router again *before* the release. This set is also the only place where both answers to the same question exist. For agents that change something in the world, one cannot let two models work side by side, and such comparisons need the closed rooms of Design 1.

Some users will learn which words lead to the expensive model. This harms nobody's quality. It costs money, and a limit per user is enough. More serious is fairness. If the premium budget is shared, those who ask first or often take it away from others. A paper of December 2026 (Zhou et al.) treats exactly this and gives priority to users whose requests have received too few upgrades so far.

### What I would report each week

One picture: quality against cost for the whole system, with the points “only small”, “only large” and “by lot” drawn in. A router that is not clearly above the straight line between the two models is not worth its trouble. Then a table by segment, with the intervals. The expectations should be modest. In CodeRouteBench (Zou et al., December 2026), a cheaper model was good enough for 89 percent of 2,000 real programming requests. A router that knows everything would save 82 percent of the cost, or 97 if one request in ten may be answered worse than by the reference. The best learned router saved 46 percent under this second condition. Seeing in advance *which* requests are easy is hard.

**“Quality fell, but the router's own statistics are fine. Why?”** Because its statistics were made by its own decisions. I look only at the traffic decided by lot, segment by segment, and at the fixed set. If the fixed set is fine and the lot is not, the requests have changed. If both fall, a model or the grader has changed.

**“Why not simply learn while running, like a bandit?”** One can. A **contextual bandit** is a method that chooses, observes the reward of its choice, and explores just as much as needed. The logs with probabilities are the same. I would begin with fixed exploration, because its measurements are easy to explain, and change to a bandit when models come and go every week.

## Design 3: an inference platform with behavioural observability and safeguard enforcement

*The prompt.* “Design an inference platform for a frontier model whose deployment requires safeguards (classifiers on inputs and outputs, policies per customer and product), and which gives the safety team observability into model behaviour in production without violating user privacy.”

### What is new here

Chapter 89 builds the machine that writes tokens quickly, and Chapter 97 builds the filters. This design is about the seam between them. A **safeguard** is a check that prevents harm, usually a **classifier**, a model that reads a text and returns a number: how likely does it break a rule? The filter must see everything, but it must not make everybody wait. It must decide about a sentence that is not finished. And the people who want to learn from the traffic are not allowed to read it.

*“Which harm do we fear: very rare and terrible, or frequent and annoying? Do all products have the same rules? And what has been promised to the customers about their data?”* Assume that a small class of dangerous topics must be blocked almost completely, that a medical product may speak more openly about medicines than one for everybody, and that some companies have a contract saying that nothing of theirs is stored.

### Rare events make good filters look bad

Assume that 1 of 1,000 requests is really forbidden. The filter finds 95 percent of them and stops 1 percent of the harmless ones by mistake. Of 1 million requests, 1,000 are bad, and 950 are found. But 999,000 are good, and 9,990 of them are stopped. So 10,940 requests are flagged, and only $950/10{,}940=8.7$ percent of these are really bad.

This number, the **precision**, decides what one may do with a flag. Whoever closes the account after one flag hits more than ten innocent people for each guilty one. Therefore the answer to a flag is mild and automatic, for example a refusal with an explanation. Stronger steps need several flags or a second look.

A better filter is a larger model, and it costs more. Say that reading everything with a large filter costs 50 units per request. The way out is to use two. A tiny filter that costs 1 unit reads everything. It should miss almost nothing, and it may often be wrong: it finds 98 percent and flags 5 percent of the good ones. This makes $980+49{,}950=50{,}930$ requests, about 5 percent, and only they go to the large filter. Suppose that among these, the large one confirms 97 percent of the bad and 2 percent of the good.

| | Large filter alone | Small, then large |
|---|---|---|
| Bad requests found | 950 | 951 |
| Good requests stopped | 9,990 | 999 |
| Precision | 8.7 % | 48.8 % |
| Cost per request | 50 | $1+0.051\cdot50=3.5$ |

The table contains one assumption that must be tested. The two filters should make *different* mistakes. If the large one is confused by the same texts as the small one, it will confirm far more than 2 percent.

That this idea works outside of examples was shown by Anthropic in a paper of January 2026 on improved **Constitutional Classifiers** (Cunningham et al.). There the first stage is not even a model of its own. It is a **probe**, a simple linear formula that reads the internal numbers that the large model calculates anyway while it writes. In their description, about 5.5 percent of the traffic goes on to the second stage. The whole system needs 3.5 percent of the computation of the earlier generation of filters, and in a test on real traffic it refused 0.05 percent of the requests. Google reported in the same month on probes in Gemini (Kramár et al.). An important warning in this work is that probes trained on short texts fail on long ones, if one does not take care of this.

### One request, millisecond by millisecond

Now follow a question through the platform. It arrives together with the name of the product and the customer. From these, the platform looks up the valid **policy**: which filters, which limits, which reaction, and what may be stored.

*Before the first word.* The model first reads the prompt, which is called **prefill**. Say that this takes 150 milliseconds. The input filter needs 80 and starts at the same moment. It has finished before the model writes its first token, so it costs no waiting time at all. If it flags the prompt, the model is stopped, and only some computation is lost. But caution is needed with the cache. If the beginning of the conversation is already stored, prefill takes perhaps 20 milliseconds. Then the filter is the slower one, and the user waits 60 milliseconds longer. The added time is the *difference*, if it is positive. Web pages and tool results that the model reads in the middle of its work go through the input filter too, because they may contain foreign instructions (Chapter 92).

*While it writes.* A harmless question can lead to a forbidden answer, so the answer must be read as well. The filter looks at it in pieces. Say that the model writes 50 tokens per second, that the filter looks after every 32 tokens, and that it needs 60 milliseconds. Now there are two ways.

One can **hold back** each piece until it is checked. Nothing bad is ever shown, if the filter works. But the first piece needs $32/50=0.64$ seconds to be written and 0.06 to be checked, so the user sees nothing for 0.7 seconds. After that, the text flows normally, only 0.7 seconds behind.

Or one can **show first** and check behind. The first token appears at once. But suppose that the text becomes bad just at the beginning of a piece. Then 32 tokens are written until the check begins, and 3 more during the check. So up to 35 bad tokens are on the screen before the answer is stopped and taken back.

The program calculates the two stages from above, and then 20,000 answers of 400 tokens that turn bad at a random place.

```python
import numpy as np

def two_stages(n, bad, first, second, prices):
    """first and second: (catches bad, wrongly flags good)."""
    b, g = n * bad, n * (1 - bad)
    b1, g1 = b * first[0], g * first[1]
    b2, g2 = b1 * second[0], g1 * second[1]
    return {"asked twice": (b1 + g1) / n, "caught": b2 / b,
            "good ones blocked": g2 / g, "precision": b2 / (b2 + g2),
            "cost": prices[0] + prices[1] * (b1 + g1) / n}

one = two_stages(1_000_000, 0.001, (1, 1), (0.95, 0.01), (0, 50))
two = two_stages(1_000_000, 0.001, (0.98, 0.05), (0.97, 0.02),
                 (1, 50))
for name, r in (("large filter alone", one), ("small, then large", two)):
    print(name, {k: round(v, 4) for k, v in r.items()})

def streaming(chunk, hold, check=0.060, speed=50, n=20_000, seed=5):
    """An answer of 400 tokens turns bad at a random token."""
    rng = np.random.default_rng(seed)
    turns_bad = rng.integers(1, 401, n)
    # The filter sees the answer at the end of each chunk.
    checked = np.minimum(np.ceil(turns_bad / chunk) * chunk, 400)
    if hold:
        wait = chunk / speed + check
        # Whole chunks are shown only after the check.
        shown = np.zeros(n)
    else:
        wait = 1 / speed
        shown = checked - turns_bad + 1 + check * speed
    return wait, shown.mean(), shown.max()

for chunk in (8, 32, 128):
    for hold in (True, False):
        wait, mean, worst = streaming(chunk, hold)
        print(f"chunk {chunk:3d}, {'hold back' if hold else 'show first'}: "
              f"first token after {wait:.2f} s, bad tokens shown "
              f"{mean:.0f} on average, {worst:.0f} at most")
```

| Piece | Hold back: first token after | Show first: bad tokens seen, average and most |
|---|---|---|
| 8 tokens | 0.22 s | 7, 11 |
| 32 tokens | 0.70 s | 19, 35 |
| 128 tokens | 2.62 s | 65, 131 |

Small pieces are better in both columns. What do they cost? The filter works four times as often. At 10,000 tokens per second in a group of machines, a check after every 32 tokens means about 310 checks per second. And there is a trap. The filter judges the piece in the light of the whole conversation, for example 2,000 tokens. If it reads everything again at each check, then for an answer of 1,024 tokens it reads $32\cdot2{,}000+32\cdot(1+2+\dots+32)=80{,}896$ tokens instead of 3,024. So the filter must keep its own cache, or be a probe that only looks at the newest token and carries a running average along.

My choice depends on the risk. For ordinary conversations, I show first. If the topic is one of the dangerous ones, or the input filter was uncertain, I hold back. This is the kind of answer that an interviewer wants to hear, because the many harmless requests do not pay for the caution that a few need.

*After the last word.* The platform writes a line: product, model version, policy version, filter values, reaction, times. There is no text in it.

### Attackers look for the seams

Somebody asks ten harmless questions whose answers together give something forbidden. So the filter must see the conversation and not only the last message. Somebody asks for the answer in a secret writing that the output filter does not understand. Together with the question it is suspicious. This is why the paper named above changed to filters that read question and answer together. And somebody tries a thousand variants. One success in a thousand attempts is a good rate for them (Chapter 97 calculates it). So the platform counts the flags per account, and a rising number makes the policy stricter.

### Rules are data

The rules change more often than the model. A policy is therefore a small file with a version: for product X, filter A with limit 0.7, reaction “refuse and explain”, filter B with limit 0.9, reaction “ask a person”. A new version first runs as a **shadow**. It decides silently next to the old one, and we count what it *would* have done. If refusals for medical questions rise from 0.2 to 2 percent, we see it before a customer does. Then it is given to 1 percent of the traffic, and so on, with a way back (Chapter 77).

### What if the filter is out of order?

If the platform goes on without the filter, it **fails open**. If it refuses everything, it **fails closed**. Calculate instead of arguing. An outage of 10 minutes at 1,000 requests per second concerns 600,000 requests. About 600 are forbidden ones. If the model itself refuses 90 percent of these, 60 harmful answers go out. On the other side, 599,400 honest people get no answer.

For ordinary rules, for example against rude language, 60 slips are acceptable, and we go on. For the dangerous class, one may be too many, so it stays closed. A middle way exists as well: the small filter runs on the same machine as the model and does not fail together with the large one. As long as the large one is missing, everything that the small one flags is refused. This stops about 5 percent of the honest people instead of all of them. The choice is part of the policy, and it is written down *before* the night on which it is needed.

### See the behaviour, not the people

The platform must also let people learn from what happens. The safety team wants to know: is a new trick spreading? Does the new model version refuse too much? Three levels answer this, and each needs more permission than the one before.

The first level is counting, the **aggregate metrics**. How often was refused, by category, product and version? No text is needed. A jump on one day is the first sign of an attack, or of our own mistake.

The second level is **groups**. A model reads the flagged conversations and writes a short description of each without names. Similar descriptions are put into one group, and another model gives the group a title. People see only the titles and the sizes, and only if the group is large enough. Anthropic has published such a system under the name Clio (Tamkin et al., 2024).

```python
import random
from collections import defaultdict

random.seed(6)
# (group found by the machine, account). The analyst never sees a text.
flagged = [("fake invoices", f"a{random.randrange(60)}") for _ in range(400)]
flagged += [("one angry person", "a777")] * 500
flagged += [("rare illness", f"a{900 + k}") for k in range(4)]
flagged += [("new trick with poems", f"a{300 + k}") for k in range(35)]

def report(events, least_accounts=25):
    people, count = defaultdict(set), defaultdict(int)
    for group, account in events:
        people[group].add(account)
        count[group] += 1
    shown, hidden = [], 0
    for group in count:
        if len(people[group]) >= least_accounts:
            shown.append((group, count[group], len(people[group])))
        else:
            hidden += count[group]
    return shown, hidden

shown, hidden = report(flagged)
for group, events, accounts in shown:
    print(f"{group}: {events} requests from {accounts} accounts")
print(f"in groups too small to be shown: {hidden} requests")
```

What must be counted here is people and not requests. One angry person has written 500 times and would be the largest group. But a group with one member is a person, and showing it would betray her. The four people with a rare illness are not shown either. At the same time, the team learns something important: 35 different accounts use a new trick with poems. This protection has limits. If one looks at the report today and tomorrow, and a group has grown from 25 to 26, one has learned something about one person. A real guarantee needs differential privacy, which Chapter 97 derives.

The third level is reading a single conversation. It needs a reason such as a serious report, a second person who agrees, an entry in a log that nobody can change, and an end date. For customers with the promise “nothing is stored”, only the first level exists. So the platform must look at the customer's contract *before* it writes anything, and not in a cleaning job at night.

### Many accounts, one author

Organized abuse rarely comes from one account. Three hundred new accounts send almost the same request, at the same times of day and through the same network. No single one is conspicuous. So the grouping also uses such signs, and confirmed groups go to the team that closes accounts (Chapter 81). The confirmed examples also train the next filter. But keep a random sample that never goes into training. Otherwise the filter is measured with what it already knows.

### A new model comes

The filters have not changed, but the model behind them has. Perhaps it refuses less by itself, so that the filters carry more. Or it refuses harmless questions. So I test the *combination*, with the filters that are really in use, on two sets: forbidden requests and harmless ones that look similar. Between old and new I compare refusals by category, for 1 percent of the traffic first. Probes need special care. They read the internal numbers of the old model, and with new weights they are worthless until they are trained again. So a probe belongs to the version of the model, like a key to its lock.

### Follow-up questions

**“How do you know what the filters miss?”** Not from the flags, because they show only what was found. I let the large filter read a random sample of what the small one let pass, and people look at the cases with the highest values, as far as the contracts allow this. In addition, a team tries to break in, and I count how many hours it needs.

**“The filters use 20 percent of our GPUs.”** Then I look at the first stage. If a probe replaces it, the first stage costs almost nothing. After that I check whether the large filter reads whole conversations again and again. The limit of the first stage is the next lever: each request less that is sent on saves 50 units.

**“A customer complains about wrong refusals.”** The line in the log names the policy, the filter and its value. I can say which rule it was without having read the text. If many customers of one branch are concerned, their product needs its own policy, and the refused cases that they send us voluntarily go into the set of harmless requests.

## Design 4: research infrastructure for interpretability on frontier models

*The prompt.* “Design a platform that lets researchers capture, store, analyse and intervene on the internal activations of frontier models: activation statistics, linear probes, sparse dictionary learning, activation patching and ablations, at models with hundreds of billions of parameters.”

### What do the researchers want to see?

A language model is a stack of layers. For each token, a long list of numbers, a vector, runs through the stack, and each layer reads it and adds something. This list is called the **residual stream**. The numbers that appear while the model works are its **activations**. **Interpretability** is the research that tries to understand the model from them. Is there a place that says “this text is about law”? What happens if we erase it?

There are two kinds of work. In the first, one *looks*: collect activations and calculate averages, train probes, search for patterns. In the second, one *intervenes*: change a number in the middle of the calculation and see how the answer changes. Looking needs storage. Intervening needs many runs of the model. The platform must make both cheap, and Chapter 59 explains the methods.

*“How large is the model, and how many layers? Do you need all tokens or a sample? How often is the same data used again? And who is allowed to see the texts?”* The answers: 96 layers with vectors of 16,384 numbers, texts of 8,192 tokens, most data are used by one person for two weeks, and the texts are public.

### The first calculation ends the first idea

The first idea is to store everything once, and then everybody can look. How much is it for *one* text? For each token and each layer we store 16,384 numbers with 2 bytes each:

```math
8{,}192\ \text{tokens}\times96\ \text{layers}\times16{,}384\ \text{numbers}\times2\ \text{bytes}\approx2.6\cdot10^{10}\ \text{bytes}=25.8\ \text{GB} .
```

The text itself has about 33 kilobytes. Its activations are 800,000 times as large. For one million texts we would need 25.8 petabytes, and this is only the main stream, without the insides of the layers. So this will never be done, and the design question becomes: for each experiment, what is the *least* that must be kept?

### Store, compute again, or never keep

There are three answers, and it is worth calculating which one fits.

**Never keep.** Many questions need only a summary. For the mean and the spread of each of the 16,384 numbers, two running sums per number are enough, no matter how many tokens pass by. For the relations between all pairs, a table of $16{,}384^2=2.7\cdot10^8$ numbers is enough, about 1 gigabyte with 4 bytes each. Such statistics are calculated while the model runs, and the activations are forgotten immediately.

**Store a part.** One layer instead of 96, and 1 of 100 tokens, makes 9,600 times less. The million texts shrink from 25.8 petabytes to 2.7 terabytes, which fits on one large disk. Which tokens should one keep? A sample that is fair without knowing the length of the stream in advance is given by the **reservoir**. Keep the first $k$ items. When the item with number $t$ arrives, draw a random number from 1 to $t$. If it is at most $k$, the new item replaces the one in this place. Then at every moment each item seen so far is kept with the same probability $k/t$. Why? For the new item it is true by construction. An old item was in the reservoir with probability $k/(t-1)$ before. It is thrown out now with probability $1/t$, because exactly its place must be drawn. So it stays with probability $1-1/t=(t-1)/t$, and

```math
\frac{k}{t-1}\cdot\frac{t-1}{t}=\frac kt .
```

A fair sample contains rare things rarely. If refusals occur in 1 of 1,000 texts, the sample contains almost none. So we keep separate reservoirs for the groups that we care about, for example refusals, tool use and small languages, and note how large each group was. **Stratified sampling** is the name for this.

**Compute again.** The model is still there. A text can go through it again. Chapter 99 compares the prices for a similar model: storing everything would pay only if the complete data were used almost a hundred times a month, while a single layer paid from the second use on. The platform makes this decision for the researchers. Each order says which layers, which places in the layer, which tokens, which texts and which precision. The platform answers with bytes, dollars and a proposal, *before* anything runs.

### The central problem: how do you shuffle what does not fit?

The most popular method today learns a dictionary. A **sparse autoencoder** (SAE) takes an activation vector and describes it by a few entries from a very long list of **features**. If it works well, single features have a meaning that people understand, such as “error in a program”. Our vector has 16,384 numbers. With a list eight times as long, the first half of the autoencoder has $16{,}384\cdot131{,}072\approx2.1$ billion weights, and the second half as many again. So the tool for understanding a model is itself a model with billions of weights. In published work, OpenAI trained an autoencoder with 16 million entries on 40 billion tokens of GPT-4 (Gao et al., 2024), and Anthropic one with up to 34 million on the middle layer of Claude 3 Sonnet (Templeton et al., 2024).

Suppose that we need 10 billion vectors. With $16{,}384\cdot2=32{,}768$ bytes each, these are 328 terabytes. And now comes a problem that sounds harmless. The vectors must be *mixed*. The tokens of one text stand next to each other and resemble each other. If the autoencoder sees 8,000 of them in a row, it learns this text and forgets the others. A machine with 100 gigabytes of memory can mix what fits into it, but that is only 1 part of 3,300.

Think of a pack of cards that is too large for your hands. You divide it into heaps by throwing each card on a random heap. Then you take one heap after the other and mix it well. In the end you put the heaps on top of each other. Every order is possible, and you never held more than one heap.

With computers this is a **shuffle in two passes**. In the first, many machines each read a part of the data once and throw each vector into a random one of 3,300 files (in practice, somewhat more files, since they do not become equally full). In the second pass, each file is read into memory, mixed and written. Everything is read twice, 656 terabytes. The obvious alternative, in which each of 3,300 jobs reads *all* data and picks out its part, reads $3{,}300\cdot328$ terabytes, more than an exabyte.

The program mixes a million numbers with room for only 50,000. As a comparison, it also mixes each portion only within the memory. “Neighbours” are two items that stood at most 100 places apart in the beginning and now stand directly side by side.

```python
import numpy as np

def shuffle_on_disk(n, memory, jobs, seed=7):
    """Shuffle n items although only `memory` items fit into a machine."""
    rng = np.random.default_rng(seed)
    files = -(-n // (memory // 2))
    boxes = [[] for _ in range(files)]
    read = 0
    for part in np.array_split(np.arange(n), jobs):
        # First pass: every item goes to a random box on disk.
        read += len(part)
        target = rng.integers(files, size=len(part))
        for f in range(files):
            boxes[f].append(part[target == f])
    result = []
    for box in boxes:
        # Second pass: one box fits into memory and is mixed there.
        box = np.concatenate(box)
        assert len(box) <= memory
        read += len(box)
        result.append(rng.permutation(box))
    return np.concatenate(result), read, files

n, memory = 1_000_000, 50_000
order, read, files = shuffle_on_disk(n, memory, jobs=20)
assert np.array_equal(np.sort(order), np.arange(n))
print(f"{files} boxes; items read: {read:,} in two passes, "
      f"{files * n:,} if every job reads everything")

def neighbours(order, near=100):
    """How often do two items stand together that came together?"""
    return np.mean(np.abs(np.diff(order)) <= near)

window = np.concatenate([np.random.default_rng(1).permutation(part)
                         for part in np.array_split(np.arange(n), 20)])
print(f"neighbours from the same text: original {neighbours(np.arange(n)):.0%},"
      f" mixed only in memory {neighbours(window):.2%}, "
      f"in two passes {neighbours(order):.2%}, expected {200 / n:.2%}")
print(f"different regions in a batch of 1,000: only in memory "
      f"{len(set(window[:1000] // 50_000))}, "
      f"two passes {len(set(order[:1000] // 50_000))} of 20")
```

| Method | Items read | Neighbours that came together | Regions in one batch of 1,000 |
|---|---|---|---|
| Mixed only in memory | 1 time | 0.39 % | 1 of 20 |
| Two passes | 2 times | 0.02 %, as by pure chance | 20 of 20 |

The last column shows what is at stake. If one mixes only what fits into memory, a batch contains a twentieth of the world.

This is not an invented problem. Anthropic's team described in June 2024 how the mixing of 100 terabytes, 100 billion points of 1 kilobyte, became a “major headache”. First each job read all the data, which took hours and later days. Then they changed to mixing in several passes, and in their example, each pass multiplies the size that can be handled by 100: 100 gigabytes, 10 terabytes, 1 petabyte.

And one can ask whether so many vectors are needed at all. A study from November 2026 (Koriagin et al.) found that beyond a certain size of the buffer, showing the same vectors again is almost as good as new ones. In its experiments, 8 to 64 times less storage was enough without noticeable loss. In our example, 328 terabytes would become between 5 and 41. I would test this first with a small autoencoder, because it may make half of the machinery unnecessary.

### Taking the numbers out without stopping the model

The servers that answer customers are not touched. Researchers get a **research runtime**, which loads the same weights and offers fixed, named places at which one can read or change something: before layer 40, after its attention part, and so on. In a model with several experts per layer, the choice of the expert is such a place too. If the inner names of a model change, only one translation table must be repaired, and the experiments go on.

How does one build these places into a fast model? The simple way is a **hook**, a piece of Python code that is called at this place. But fast models are compiled: many small operations are melted into one, and a call to Python in between prevents this (Chapter 47). So the places are part of the compiled program, as small taps that do nothing as long as they are closed. For a few layers of a small model, hooks are fine. For the large one, I would measure how much time they cost before I allow them.

How much flows out of the machine? If the model reads 20,000 tokens per second and we take one layer, these are $20{,}000\cdot32{,}768$ bytes, 0.66 gigabytes per second. This is easy. All 96 layers would give 63 gigabytes per second, which is more than most connections between GPU and computer carry in practice. So the reduction happens *on the GPU*: choose tokens, or run the finished autoencoder there and store only the few active features. If 100 features are active and each needs 6 bytes, a vector shrinks from 32,768 to 600 bytes.

From the GPU, the data go to the main memory, then to a local disk, then in large pieces to the common storage. Each station has a limited buffer. What happens if the storage is slow? The buffers fill, and one must choose: slow the model down, or throw something away. A causal experiment must be complete, so it slows the model down. A large random collection may lose pieces, if it *counts what it has lost*.

One more warning about smaller numbers. Compression seems harmless as long as the values are nearly right. Yeung (November 2026) trained autoencoders again on data that had been changed slightly. Even a change of the smallest possible size in one of a million values left only 70 percent of the same features. A new random start left only 23 percent. So “the feature has disappeared” is no proof against the compression. One must compare with the variation that a second training has anyway.

### The catalogue of features

A found feature is worth nothing if nobody finds it again. The registry gives each one a name that contains the version of its dictionary, for example “layer 40, dictionary 7, number 81,204”. Beside it stand its direction, how often it is active, the texts in which it is strongest, and a description with the evidence for it. One can search by words, by similar direction, and by which features are active together. The description is an opinion, often written by another model. The examples are the fact.

How does one find the 100 strongest examples for each of a million features in a stream? For each feature we keep a small **heap**, a structure that gives its smallest entry at once. A new value is compared with this smallest entry. If it is larger, it takes its place. These are at most $10^8$ entries in total, and with 12 bytes each 1.2 gigabytes. Several machines each work on a part of the texts, and their lists are combined at the end. The best 100 of all are certainly among the best 100 of each part. The laboratory builds this. (The registry should store random examples as well. If one looks only at the strongest, every feature seems to have a clear meaning.)

### Intervening

*Erase a direction.* Let $h$ be the activation and $v$ a direction of length 1. The part of $h$ along $v$ is $h\cdot v$. We subtract it: $h'=h-(h\cdot v)v$. With $h=(1,2)$ and $v=(0.6,0.8)$ we get $h\cdot v=2.2$ and $h'=(1-1.32,\ 2-1.76)=(-0.32,\ 0.24)$. Check: $-0.32\cdot0.6+0.24\cdot0.8=0$. The direction is gone. This is an **ablation**. To strengthen a feature, one adds: $h'=h+\alpha v$. This is **steering**.

*Exchange a value.* In **activation patching**, one runs two texts that differ in one point, for example “The capital of France” and “The capital of Peru”. Then one takes a single activation of the first run and puts it into the second. If the answer changes from Lima to Paris, the information passed through this place. How many places are there? With 96 layers and a text of 500 tokens, there are 48,000, each with its own run of the model. At a quarter of a second each, this is 3.3 hours for a single pair of texts.

There is a shortcut. The gradient of the answer with respect to all activations tells how much a *small* change at each place would matter. One forward run for each text and one backward run give estimates for all 48,000 places: change times slope. It is called **attribution patching**. But the changes are not small, and the model is not a straight line. Take a place whose influence has the form of $\tanh$, a curve that becomes flat on both sides.

The program first checks the reservoir from above, with ten items and room for three: each is kept in 30 percent of the trials. Then it compares both ways of patching.

```python
import numpy as np

def reservoir(stream, k, rng):
    """Keep k items; each item seen so far has the same chance k / t."""
    kept = []
    for t, item in enumerate(stream, start=1):
        if t <= k:
            kept.append(item)
        else:
            place = rng.integers(t)
            if place < k:
                kept[place] = item
    return kept

rng = np.random.default_rng(8)
kept = np.zeros(10)
for _ in range(20_000):
    kept[reservoir(range(10), 3, rng)] += 1
print("share kept, items 1 to 10:", np.round(kept / 20_000, 2))

def tanh_patch(clean, other):
    exact = np.tanh(other) - np.tanh(clean)
    slope = 1 - np.tanh(clean) ** 2
    return exact, slope * (other - clean)

for clean, other in ((0.0, 0.1), (0.0, 3.0), (3.0, 0.0)):
    exact, cheap = tanh_patch(clean, other)
    print(f"from {clean} to {other}: exact change {exact:+.3f}, "
          f"estimate by the slope {cheap:+.3f}")
```

| From | To | True change | Estimate |
|---|---|---|---|
| 0 | 0.1 | +0.100 | +0.100 |
| 0 | 3 | +0.995 | +3.000 |
| 3 | 0 | −0.995 | −0.030 |

The second row exaggerates, which is harmless, since we check the winners exactly anyway. The third row is the dangerous one. The place is very important, but the curve is flat where we start, and the estimate says “nothing here”. So the platform calculates the best 200 places exactly *and* 200 random ones from the rest. If important ones appear among the random ones, the shortcut cannot be trusted for this question.

### When may one believe a result?

A **probe** is a small classifier on the activations. Suppose that it recognizes with 95 percent whether a text contains a lie. Does the model “know” that it lies? Perhaps all lies in the data began with the same phrase. So the platform demands comparisons. The same probe with labels that were mixed at random should do no better than chance. A probe on the plain words of the text shows how much is already visible there. And the test texts must come from other sources than the training texts, not from other sentences of the same ones. Even then, the information is only *present*. That the model *uses* it is shown by an intervention: erase the direction, and the behaviour changes in the predicted way.

Every result carries the model version, the tokenizer (the program that cuts text into tokens), the order that describes what was captured, the data, the dictionary, the code and the seeds. What two researchers report about “feature 81,204” can only be compared if all this agrees.

### Follow-up questions

**“May researchers look at a real conversation that a filter has flagged?”** Only by the rules of Design 3, with a reason and a record. Technically, the conversation is replayed in the research runtime. Nothing is built into the servers for customers.

**“A probe from research is to become a filter in production. What changes?”** Almost everything. It needs a limit with a known rate of false alarms, tests with long conversations and other languages, a version tied to the model, and an owner who is woken at night. In research, it was a measurement.

**“You have money for only one thing in the first month.”** The runtime with named places, for one layer at a time, and a common storage with a price per terabyte. Reading, probing and patching work from the first day. The shuffle and the registry come when somebody trains a large dictionary. For open models there is a published example, NNsight and NDIF (Fiotto-Kaufman et al., 2024). There the researcher sends a description of the experiment, and a shared service with the large model carries it out.

## Design 5: a scientific machine-learning platform with expensive simulators

*The prompt.* “Design a platform where neural surrogate models are trained on the outputs of expensive physical simulations (minutes to days per run), used to search a design space (materials, molecules, aerodynamic shapes), and improved by choosing which simulations to run next.”

### A label costs a day

A team designs cooling fins, the metal ribs that carry heat away from a processor. A good **simulator**, a program that calculates the flow of air and heat, needs a day on a large machine for one shape. There are millions of possible shapes. So the team trains a **surrogate**, a fast model that predicts the result of the simulator. It asks the surrogate about all shapes and simulates only the promising ones. The new results make the surrogate better, and the circle begins again.

In most machine learning, labels are plentiful or at least cheap. Here the whole design turns around one question: *which run is worth its day?*

*“What do we want in the end: the one best shape, or a surrogate that is right everywhere? Are there cheaper simulators? How often does a run fail? And who confirms the winner?”* Assume that the best shape is wanted, that a coarse simulation takes half an hour, so one fiftieth of the good one, that one run in ten breaks off, and that the winner is built and measured.

### The simplest version

A table with the shapes, a queue, 100 random runs, a simple model, and every Monday a list of the 20 shapes with the best predictions. This is honest work with one weakness, and repairing it improves everything. The list always asks where the model already *believes* that it is good.

### What is one more run worth?

Say that the best shape so far has the value 10.5. The surrogate predicts for shape A the value 10, give or take 1, and for shape B only 9, but give or take 3. Which should we simulate? (“Give or take” means one standard deviation. In this chapter it is also called the *spread*.)

What we gain is the part above 10.5, and nothing if the result is lower. The average of this gain is the **expected improvement**. If the prediction is a bell curve with mean $\mu$ and standard deviation $\sigma$, and $b$ is the best value so far, then with $z=(\mu-b)/\sigma$

```math
\mathrm{EI}=\sigma\thinspace\big(z\thinspace\Phi(z)+\varphi(z)\big),
```

where $\varphi$ is the height of the standard bell curve and $\Phi$ the area to its left. (Chapter 55 derives it.) Both shapes have $z=-0.5$, since $(10-10.5)/1=(9-10.5)/3$. With $\varphi(-0.5)=0.352$ and $\Phi(-0.5)=0.309$, the bracket is $-0.154+0.352=0.198$. So A is worth 0.20 and B 0.59, three times as much. B is expected to be worse, but only B can surprise us.

If the runs have different prices, one divides by the price. Even if B takes twice as long, $0.59/2=0.30$ is more than 0.20. For a coarse simulator, one asks the same question: how much does this run tell us about the *good* one, per hour? Formally, one chooses the shape $x$ and the accuracy level $\ell$ with the largest $\mathrm{EIG}(x,\ell)/c_\ell$, where EIG is the expected gain of information about the final answer and $c_\ell$ the price of the level.

Who can say “give or take 3”? A Gaussian process can, if there are only a few hundred points. For larger data, one trains five networks with different starting values and looks at how much they disagree. Such a spread must be tested: of 100 held-back results, about 90 should lie in the 90 percent intervals. And the surrogate must become more uncertain far away from its data. Many networks do not do this by themselves.

### Correct a cheap simulator with a few expensive runs

Often one asks a different question, for example: how good are our shapes on average? What share meets the requirement? The cheap simulator gives an answer at once, but it may be wrong everywhere in the same direction.

A small example. The cheap program gives for five shapes the values 2, 4, 6, 8 and 10, on average 6. For two of them, we also pay for the good one. For the second it says 5 and for the fourth 9, so it lies 1 higher both times. Then we correct the cheap average by the average difference: $6+1=7$. With the two expensive results alone, we would also have said $(5+9)/2=7$, but if we had happened to choose the first and the second, the expensive average would be 4, while the corrected one is still 7. The correction is steadier, because the *differences* vary less than the values.

How much steadier? Let the results of both simulators be scaled so that they have spread 1, and let their **correlation** be $\rho$. (It is 1 if one can be calculated exactly from the other, and 0 if they have nothing to do with each other.) We use the best factor, which here is $\rho$: predict the good result by $\rho$ times the cheap one, plus the average of the remainder, which is estimated from the runs that have both. The remainder has the variance $1-\rho^2$. With $n$ expensive runs and $m$ cheap ones,

```math
\mathrm{Var}=\frac{1-\rho^2}{n}+\frac{\rho^2}{m} .
```

The first part comes from the correction, the second from the cheap average. (This assumes that $m$ *other* shapes are used for the cheap average, which makes the two parts independent.) Now divide a budget. An expensive run costs $c_H$ and a cheap one $c_L$. The best division makes the last dollar equally useful in both places. A further expensive run lowers the variance by $(1-\rho^2)/n^2$ and costs $c_H$. A cheap one lowers it by $\rho^2/m^2$ and costs $c_L$. Set the gains per dollar equal and solve for the ratio:

```math
\frac{1-\rho^2}{n^2c_H}=\frac{\rho^2}{m^2c_L}
\qquad\Longrightarrow\qquad
\frac mn=\sqrt{\frac{\rho^2}{1-\rho^2}\cdot\frac{c_H}{c_L}} .
```

With $\rho=0.9$ and prices of 50 and 1, the ratio is $\sqrt{0.81/0.19\cdot50}=14.6$. A budget of 1,000 pays for $n=1{,}000/(50+14.6)=15.5$ expensive runs and 226 cheap ones. The variance is $0.19/15.5+0.81/226=0.0158$. With 20 expensive runs and nothing else, it would be $1/20=0.05$. We are three times as good for the same money.

```python
import numpy as np

rng = np.random.default_rng(9)

def best_split(budget, cheap, costly, rho):
    """Runs of both simulators for the smallest variance of the mean."""
    ratio = np.sqrt(rho**2 * costly / ((1 - rho**2) * cheap))
    n = budget / (costly + ratio * cheap)
    return n, ratio * n

for rho in (0.3, 0.6, 0.9, 0.98):
    n, m = best_split(1000, 1, 50, rho)
    n, m = max(2, int(n)), int(m)
    errors, only = [], []
    for _ in range(20_000):
        low = rng.normal(size=n + m)
        high = rho * low[:n] + np.sqrt(1 - rho**2) * rng.normal(size=n)
        # Mean of the cheap results, corrected where both are known.
        correction = np.mean(high - rho * low[:n])
        errors.append(rho * low[n:].mean() + correction)
        only.append(rng.normal(size=20).mean())
    print(f"rho {rho}: {n} costly + {m} cheap runs, variance "
          f"{np.var(errors):.4f} against {np.var(only):.4f} "
          f"with 20 costly runs")

# How sure is the audit of the rejected cooling fins?
passed = rng.binomial(50, 40 / 50, 100_000) / 50 * 150
missed = rng.binomial(50, 5 / 50, 100_000) / 50 * 850
low, high = np.percentile(missed / (missed + passed), [2.5, 97.5])
print(f"missed share 41%, rough 95% interval {low:.0%} to {high:.0%}")
```

| Correlation | Runs, expensive and cheap | Variance | With 20 expensive only |
|---|---|---|---|
| 0.3 | 19 and 42 | 0.051 | 0.050 |
| 0.6 | 18 and 95 | 0.040 | 0.050 |
| 0.9 | 15 and 226 | 0.016 | 0.049 |
| 0.98 | 11 and 410 | 0.006 | 0.050 |

With a correlation of 0.3, the cheap simulator is useless, although it costs almost nothing. This is the test I would do in the first week: 20 shapes in both simulators, then decide. A study on molecules and materials (Sabanza-Gil et al., 2024) treats the same two quantities, how informative and how expensive the approximation is, as the guide for when several accuracy levels are worth it.

The same thought exists for predictions of a neural network. **Prediction-powered inference** (Angelopoulos et al., 2023) uses many predictions and a few real measurements, and its intervals are valid even if the network is bad. They are only wider then. In a search, one often uses the classic form with two levels, in which the good result is a multiple of the coarse one plus a learned correction, $f_H(x)=\rho f_L(x)+\delta(x)$ (Kennedy and O'Hagan, 2000). The correction $\delta$ is usually smoother than $f_H$, so it can be learned from few runs.

### Hundreds of runs at the same time

The cluster runs 100 simulations in parallel, and they end at different times, after 3 hours or after 30. Waiting for the slowest one before choosing the next group would leave most machines idle. So whenever one ends, the next is chosen. But this creates a peculiar problem. The surrogate names the most interesting shape. We start it. Five minutes later another machine is free and asks again. The surrogate has learned nothing in between and names the *same* shape.

One remedy is simple. For the choice, one pretends that the running simulation has already returned exactly what the surrogate predicts. Then the uncertainty at this place disappears, and the next choice goes elsewhere. It is called the **kriging believer** (Ginsbourger et al., 2010), because kriging is the old name for a Gaussian process, and one believes it for a moment. When the real result arrives, it replaces the invented one.

In the program, eight machines search the highest point of a wavy curve with 24 runs of random length. The search is repeated 200 times with each rule.

```python
import heapq
import numpy as np
from math import erf, exp, pi, sqrt

grid = np.linspace(0, 1, 201)

def truth(x):
    return np.sin(25 * x) * x + 0.4 * np.exp(-((x - 0.55) / 0.05) ** 2)

def kernel(a, b):
    return np.exp(-((a[:, None] - b[None, :]) / 0.04) ** 2 / 2)

def predict(x, y):
    K = kernel(x, x) + 1e-6 * np.eye(len(x))
    k = kernel(grid, x)
    mean = k @ np.linalg.solve(K, y)
    var = 1 - np.sum(k * np.linalg.solve(K, k.T).T, axis=1)
    return mean, np.sqrt(np.maximum(var, 1e-12))

def improvement(mean, sd, best):
    z = (mean - best) / sd
    Phi = np.array([(1 + erf(v / sqrt(2))) / 2 for v in z])
    phi = np.exp(-z**2 / 2) / sqrt(2 * pi)
    return sd * (z * Phi + phi)

def campaign(rule, seed, workers=8, runs=24):
    rng = np.random.default_rng(seed)
    x = rng.random(3)
    y, busy, clock, asked, twice = truth(x), [], 0.0, [], 0
    while len(asked) < runs:
        px = np.array([b[2] for b in busy])
        if rule == "believe" and len(px):
            # Pending runs count as if they had given the prediction.
            mean, _ = predict(x, y)
            guess = np.interp(px, grid, mean)
            m, s = predict(np.r_[x, px], np.r_[y, guess])
        else:
            m, s = predict(x, y)
        new = grid[np.argmax(improvement(m, s, y.max()))]
        asked.append(new)
        # Is almost the same run on its way already?
        twice += any(abs(new - p) < 0.011 for p in px)
        heapq.heappush(busy, (clock + rng.exponential(), len(asked), new))
        if len(busy) == workers:
            clock, _, done = heapq.heappop(busy)
            x, y = np.r_[x, done], np.r_[y, truth(done)]
    return truth(np.array(asked)).max(), twice

top = truth(grid).max()
for rule in ("ignore", "believe"):
    r = np.array([campaign(rule, seed) for seed in range(200)])
    print(f"{rule:7s} pending runs: {r[:, 1].mean():4.1f} of 24 runs repeat "
          f"a pending one, best found {r[:, 0].mean() / top:.3f} of the optimum, "
          f"found it in {np.mean(r[:, 0] > 0.99 * top):.0%}")
```

| Rule | Runs that repeat a pending one | Best shape found, compared with the optimum | Optimum found |
|---|---|---|---|
| Ignore running simulations | 17.5 of 24 | 0.871 | 29 % |
| Pretend that they are finished | 3.6 of 24 | 0.997 | 96 % |

### Not every result is a label

A program that ends without an error message has not necessarily calculated something true. The solver may have stopped before it converged, that is, before its steps became small enough. Energy may have appeared from nowhere. So a check stands between the simulator and the training data: are the remaining errors small, is the energy balance right, are the values physically possible? Only then does the result enter the register of data.

And when a run fails, the reason matters. If the machine crashed, one starts again. If the calculation does not converge for *this shape*, a repetition is useless, and the failure is itself information. A small classifier learns which shapes break off, and the search avoids them. With one restriction: perhaps the best shapes lie at the border where the flow becomes turbulent and the solver struggles. Then a finer grid is needed there, not a detour. What is never allowed is to delete failed runs silently. They were paid for, and they would make the simulator look more reliable than it is.

Each run has a name made of shape, simulator version, settings, accuracy level and random seed. If somebody orders the same run again, the platform returns the old result and saves a day. Some simulators contain chance, for example random turbulence at the inlet. For these, a repetition with another seed is *wanted*. Five runs of the same shape show how much the result fluctuates by itself. No surrogate can predict better than this, however many data it gets. This is **aleatoric** uncertainty, the part that lies in the thing itself. What shrinks with more data is the **epistemic** part, our own lack of knowledge, and only for this is it worth running new shapes.

A new version of the simulator is a new kind of label. One does not mix both, before comparing them on 20 common shapes.

The outputs are large. A complete flow field may have a terabyte. The raw output goes to a slow archive, the checked fields to normal storage, and small pieces in the form that training reads go to fast disks. If fields are stored in a lossy form, the loss must be far below the error of the surrogate.

### Do not believe the winner

The surrogate predicts a million shapes, and we take the one with the highest prediction. Its prediction is almost certainly too high, even if the surrogate is right on average. Among 1,000 shapes that are truly equal, with random errors of spread 1, the highest prediction lies about 3.2 above the truth. This is the **winner's curse**. So the finalists are always simulated with the expensive program, and their *predicted* values are not reported as results.

The surrogate is judged with shapes that were chosen independently of it, in regions: flat, high, dense, unusual. Shapes far from all training data are marked. And the last judge is neither the surrogate nor the simulator, but the fin on the test bench.

### Practice with an expensive simulator and a cheap surrogate

A research team has a budget of 100 simulator calls and can score a thousand candidate conditions with a surrogate. The surrogate was trained mostly on routine cases. How should the calls be divided?

First, put some aside for the exam. Choose, say, 30 conditions *by lot*, from all thousand, and use them only at the end. If you evaluate only the conditions that the present surrogate has picked, the number tells you how good it is in its favourite region, and nothing about the rest. The other 70 calls are for learning. A part goes to conditions with high expected improvement, a part to those where the surrogate is most uncertain, and they should not all be similar.

Now suppose that ten unusual conditions describe a region where failures would be costly. Write this region down *before* you choose the cases, simulate some or all of the ten, and report the error there separately. In an average over a thousand, ten cases are invisible.

And if some simulations run out of time? They stay in the report as “no result”. Say whether running out of time is itself an outcome (the condition is so extreme that nothing converges) or simply missing knowledge. A platform that reports “95 percent of the finished runs were right” may have used up its whole budget on runs that never finished.

### Audit the cases a cheap simulator would reject

An inexpensive simulator has examined 1,000 cooling fins. It says that 150 will meet the heat requirement, and it rejects the other 850. Nobody ever looks at rejected shapes again. How many good ones did we throw away? We can afford 100 expensive runs, and the expensive result counts as the truth here.

We take 50 at random from the accepted shapes and 50 at random from the rejected ones. Among the accepted ones, 40 of 50 are really good, among the rejected ones 5 of 50. Five missed shapes sound like few. But each of the 50 examined shapes stands for $850/50=17$ rejected ones. So we estimate $850\cdot5/50=85$ good shapes in the waste, and $150\cdot40/50=120$ among the accepted ones. The cheap simulator misses the share $85/(85+120)\approx41$ percent of all good shapes.

```python
from fractions import Fraction

valid_passed = 150 * Fraction(40, 50)
valid_rejected = 850 * Fraction(5, 50)
assert (valid_passed, valid_rejected) == (120, 85)
assert valid_rejected / (valid_passed + valid_rejected) == Fraction(17, 41)
```

How sure is this? The 85 rests on only five finds. The program on the two simulators has also drawn both samples 100,000 times (its last line), and the missed share then lies between about 13 and 58 percent. So we know that it is not small, but hardly more. Next time, I would divide the 100 runs differently. The uncertainty of a group grows with its size and its spread, so the best division is proportional to size times spread. (This is called **Neyman allocation**.) For the accepted ones this is $150\cdot\sqrt{0.8\cdot0.2}=60$ and for the rejected ones $850\cdot\sqrt{0.1\cdot0.9}=255$. So 19 runs belong to the accepted group and 81 to the rejected one.

If the team now improves the cheap simulator with the five shapes that it has found, these five can no longer serve as an examination. New independent ones are needed. One may also search the waste *on purpose* for good shapes, where the surrogate is uncertain. This finds more of them, but the finds say nothing about the share in the whole, unless each shape had a known chance of being chosen and is weighted with it, as in Design 2.

### Follow-up questions

**“Simulations now finish faster than you can train the surrogate.”** Then training need not follow each result. I update a small last part of the model at once and train everything again at night, or when the surrogate is surprised by new results more often than its intervals allow. If a complete training costs 1,000 dollars and one simulation 50, a training after each result would be absurd.

**“The physics changes suddenly at some speed.”** A smooth surrogate draws a gentle slope through a cliff. I look for places where neighbouring runs differ strongly, place more runs there, and use separate models for the two sides with a classifier that says on which side we are.

**“Can the surrogate replace the simulator?”** For the first selection, yes. For the decision, no. In between there is a useful mixture: use the surrogate where its tested uncertainty is small, and otherwise call the simulator. I would then report how often it was called, because this number shows how much the surrogate really knows.

## Design 6: a multimodal foundation-model training platform

*The prompt.* “Design the training platform for a frontier multimodal model that consumes text, images, video and audio.”

### Where does the difficulty hide?

A **multimodal** model reads several kinds of input. Training it on thousands of GPUs has much in common with training a text model, which Chapter 90 designs from beginning to end, and Chapter 93 explains the models. So in the interview I say early what I will *not* repeat. The new difficulty is that the inputs are so unequal. A token of text costs almost nothing to prepare. A token of video must be cut out of a compressed film first. And in large training, all machines take each step together, so everybody waits for the slowest.

*“Which share of the training should be image and video? Does the model only read pictures or also produce them? Is there a finished image encoder that stays fixed, or is everything learned? How long are the videos?”* Assume: 60 percent of the tokens are text, 20 percent images, 20 percent video. The model reads pictures and writes text. The platform must process 2 million tokens per second.

### From a picture to tokens

A picture of $224\times224$ points is cut into squares of $14\times14$ points, so there are $16\cdot16=256$ squares. An **encoder**, a network of its own, turns each square into a vector, and each vector enters the language model like a token. A video is a series of pictures, for example one per second. A minute has 60 of them, so $60\cdot256=15{,}360$ tokens. Sound is cut into short windows in a similar way.

Now compare the *bytes per token* on the way to the GPU. Text needs about 4. The picture has $224\cdot224\cdot3=150{,}528$ bytes when it is unpacked, one for each colour of each point. This makes 588 bytes per token, 150 times as many as for text.

Which form should be stored? The packed file (JPEG) has perhaps 50 kilobytes. It is small, but somebody must unpack it. The unpacked picture has 150. One could also calculate the vectors of the encoder in advance and store them. With 1,024 numbers of 2 bytes, these are $256\cdot1{,}024\cdot2=524{,}288$ bytes, so ten times the JPEG! Many people expect the opposite. In addition, the encoder must then stay fixed, and one can no longer vary the pictures by cropping them. Only if each picture becomes a few *whole numbers*, as in models that also produce pictures, does it shrink: 256 numbers with 2 bytes are 512 bytes.

| Stored form | Bytes per picture | Work during training | Freedom |
|---|---|---|---|
| JPEG file | 50,000 | Unpack, resize, encode | All |
| Unpacked, resized | 150,528 | Encode | Fixed size |
| Vectors of the encoder | 524,288 | None | Encoder fixed |
| Whole numbers | 512 | None | Tokenizer fixed, some detail lost |

### The central calculation: who feeds the GPUs?

One fifth of 2 million tokens per second is video, 400,000 tokens. With 256 tokens per picture, these are 1,560 pictures per second. A processor core unpacks and resizes perhaps 100 pictures per second. So 16 cores are enough for the whole video part. No problem?

There is a trap. A video file does not contain complete pictures. To save space, it stores a complete picture only now and then, a **keyframe**, and between them only the *changes*. Whoever wants the picture at second 7 must unpack everything from the last keyframe on. If the film has 30 pictures per second and we use one, we unpack 30 to get 1. Then we need not 1,560 but 47,000 pictures per second, so 470 cores. If pictures are larger than ours, for example full high definition, it may be ten times slower again, and we need thousands.

Is that much? It depends on how many machines there are. Say that the training runs on 128 machines with 96 cores each, of which half are free, so 6,144 cores. For 470 this is enough. For 4,700 it is just enough, and for a mixture with twice as much video it is not. Then the GPUs wait, and an hour of 1,024 GPUs at 2.50 dollars costs 2,560 dollars. If they wait 20 percent of the time, we lose more than 500 dollars per hour. At an assumed 5 cents for a core and hour, this would pay for 10,000 processor cores.

Therefore the preparation leaves the training machines. A separate group of ordinary computers reads the films, unpacks them, cuts them, and delivers finished batches. It can grow independently of the training. Three things reduce the work before that. Unpack each film once, choose the pictures, and store them as single small images. Set the keyframes where the pictures will be needed. Or use the special video circuit of the GPU, if it is otherwise idle.

This is not only my assumption. A paper on ByteDance's loader for such training, MegaScale-Data (Zhao et al., 2025), separates exactly these roles. It names two further difficulties: the work is spread unequally over the machines, because attention grows with the square of the length, and many sources need much memory for their reading positions.

### What does “20 percent video” mean?

A colleague writes into the settings: 50 percent text, 30 percent images, 20 percent video. The program draws an *example* from each source with these probabilities. A text has 1,000 tokens on average, a picture with its caption 400, a video 16,000. On average, one draw brings $0.5\cdot1{,}000=500$ tokens of text, $0.3\cdot400=120$ of images and $0.2\cdot16{,}000=3{,}200$ of video. So 84 percent of the training consists of video, and nobody notices it until the model writes poorly.

If the *tokens* are to have the shares 60, 20 and 20, one must divide each share by the length: $0.6/1{,}000$, $0.2/400$ and $0.2/16{,}000$. The sum of these three numbers is 0.0011125, and after dividing by it we get 53.9 percent texts, 44.9 percent images and 1.1 percent videos. One example in 90 is a film.

Drawing at random has two more weaknesses. The shares fluctuate, and after a restart it is difficult to continue exactly. So I use counting instead of dice. The mixer remembers how many tokens each source has delivered, and always takes the source that is farthest behind its share. The complete state consists of two small tables, tokens and positions, and is saved with the checkpoint.

```python
class Mixer:
    """Give each source its share of the TOKENS, without any dice."""

    def __init__(self, share):
        self.share = share
        self.tokens = {s: 0 for s in share}
        self.place = {s: 0 for s in share}

    def next(self, lengths):
        total = sum(self.tokens.values())
        # Which source is farthest behind its promised share?
        source = max(self.share, key=lambda s:
                     self.share[s] * total - self.tokens[s])
        k = self.place[source]
        size = lengths[source][k % len(lengths[source])]
        self.place[source] += 1
        self.tokens[source] += size
        return source, k

    def state(self):
        return dict(self.tokens), dict(self.place)

lengths = {"text": [1200, 800], "image": [350, 450], "video": [14000, 18000]}
share = {"text": 0.6, "image": 0.2, "video": 0.2}
mixer = Mixer(share)
first = [mixer.next(lengths) for _ in range(20_000)]
saved = mixer.state()
rest = [mixer.next(lengths) for _ in range(500)]
total = sum(mixer.tokens.values())
for s in share:
    print(f"{s}: {mixer.place[s] / 20_500:.1%} of the examples, "
          f"{mixer.tokens[s] / total:.1%} of the tokens")

again = Mixer(share)
again.tokens, again.place = dict(saved[0]), dict(saved[1])
print("after a restart, the same 500 examples:",
      [again.next(lengths) for _ in range(500)] == rest)
```

After a restart, exactly the same 500 examples come. This is worth more than it seems. If the training becomes unstable at step 81,000, one can repeat steps 80,900 to 81,000 with the same data. For the real system, the order in which prepared examples arrive must not matter. Each example has a fixed number, and the training sorts by it, even if a slow film is finished late.

The shares may change with time. One often begins with more text and simple pictures with captions, and brings longer films and mixed documents later. Such a planned order is a **curriculum**. Technically, it is a table “from step … on, these shares”, with a version like everything else. Which mixture is best is a question for small models. Each kind of input is measured by its own validation error, because the average over all tokens is ruled by the kind that is easiest to predict.

### Everybody waits for the slowest

The step ends when the last machine is ready. If one happens to get three long films and the others none, all wait. How large is the damage?

A token of video costs more than one of text, because its picture must also go through the encoder. Suppose that it is 2.5 times as much work. In the program, each step has 512 pieces of different lengths, a tenth of them videos, for 32 machines. We compare three ways to divide them: the same number of pieces for each machine, the same number of tokens, or the same amount of *work*.

```python
import numpy as np

def balance(cost, machines):
    """Largest first, always to the machine with the least work."""
    load, boxes = np.zeros(machines), [[] for _ in range(machines)]
    for i in np.argsort(-cost, kind="stable"):
        m = int(np.argmin(load))
        load[m] += cost[i]
        boxes[m].append(i)
    return boxes

rng = np.random.default_rng(12)
slow = {"by number": [], "by tokens": [], "by work": []}
for _ in range(200):
    video = rng.random(512) < 0.10
    tokens = np.where(video, rng.integers(4000, 12_000, 512),
                      rng.integers(100, 3000, 512))
    # A frame of 256 tokens also passes through the picture encoder.
    work = tokens + video * 1.5 * tokens
    for name, measure in (("by number", np.ones(512)),
                          ("by tokens", tokens), ("by work", work)):
        load = [work[b].sum() for b in balance(measure, 32)]
        slow[name].append(max(load) / np.mean(load))
for name, r in slow.items():
    print(f"balanced {name}: the slowest machine has {np.mean(r):.2f} times "
          f"the average work, so {1 - 1 / np.mean(r):.0%} waiting")
```

| Divided by | Slowest machine compared with the average | Time spent waiting |
|---|---|---|
| Number | 2.09 | 52 % |
| Tokens | 1.05 | 5 % |
| Estimated work | 1.00 | 0 % |

The largest step is to look at the lengths at all. It doubles the speed. The rest is a question of estimating well, and the estimate comes from measured times, not from theory.

How do many short pieces and one long one fit into sequences of a fixed length? They are **packed**: several short ones are placed one after the other, with a mask that forbids one piece to look into another. The positions begin again at each piece. If a film is cut in the middle, it must not end between a picture and the sentence that describes it.

### Where does the encoder live?

A language model of this size is divided over several GPUs, for example into stages: the first group calculates layers 1 to 12, the next 13 to 24. If one puts the image encoder into the first stage, this stage has more to do than all others, and only when pictures come. The stages wait for each other, and the balance is lost.

There are several ways out. The encoders run on their own GPUs, each with a complete copy, and send their vectors to the first stage. One then chooses the number of these GPUs according to the share of pictures. Or, if the encoder is small, every GPU of the first stage carries it, and the language layers are divided unequally on purpose. Or the encoder is fixed, and its vectors come from storage. We have seen what this costs in bytes. Or one leaves the encoder out: in an **early-fusion** model, the picture's squares enter the language model almost directly. A study with 457 trained models (Shukor et al., 2025) found no inherent advantage of the variants with a separate encoder. The models without one performed better at small sizes and were more efficient to train.

### Data that must not get in

Before a film enters the training, it passes some gates. Illegal pictures of abuse are recognized by comparing fingerprints with official databases, reported and removed. Rights and consent are fields in the table of data, so that a source can be withdrawn later (Chapter 97). Duplicates are searched for with fingerprints that survive resizing.

And the examination must not lie in the exercise book. For images, this is harder than for text. The picture of a test question may appear on the web with another caption. So one compares the pictures themselves, not only their texts. A film may show the solution of a mathematics task on a blackboard. Not everything can be found. What was compared and what was not belongs in the report.

### How do I know that it works?

I test the platform and the model separately. For the platform, one number is decisive: how much time of each step do the GPUs wait for data? I let the loader run without a model and measure its speed for each kind of input. Then I let the model run with invented data that cost no preparation. The smaller of the two speeds is what I will get.

For the model, there are examinations for each kind of input and for combinations. One simple control is often forgotten: ask the questions about pictures *without* the picture. If the model still answers half of them, the test measures its general knowledge. The text abilities must be watched too. A text exam at each checkpoint shows whether the pictures push something out.

### Follow-up questions

**“The step time doubles about every tenth step.”** Then it is probably the data and not the GPUs. I look at which examples were in these steps. If long films were there, balance is the problem. If the steps begin late, the loader is empty. A film with a broken file that is tried again and again gives the same picture. Such pieces are skipped after a time limit, and *counted*, since otherwise the mixture changes secretly.

**“A new source must be added in the middle of the training.”** I add it with a share of zero, check the format, the speed and the duplicates, and raise its share at a noted step. The old sources keep their positions. In parallel, a small model shows whether the source helps.

**“Audio, too?”** It fits into the same scheme: seconds become windows, windows become tokens. But I calculate the preparation again. In the MegaScale-Data paper, one token of audio needed about four times as much calculation in the preparation as one of images. And the sound of a film must stay beside its pictures in time.

## Design 7: a synthetic-data and distillation pipeline

*The prompt.* “Design a pipeline that uses a large model to generate training data for a smaller, cheaper model, and decide how you would know it worked.”

### Begin at the end

The second half of the prompt is the more important one, so I begin with it. A large model, the **teacher**, writes millions of answers. A small one, the **student**, learns from them. This is **distillation**. Afterwards the student answers questions *that the teacher has written* almost as well as the teacher. Did it work? We do not know. Perhaps it has learned to sound like the teacher.

*“What is the student for, and what do its real questions look like? What would we do without it, pay for the teacher? Are we allowed to train on the teacher's answers?”* Suppose that a company answers questions about its software with a large model, 2 million per day at 1 cent. The student would cost 0.1 cent. The teacher is the company's own model. (With other people's models, the terms of use often restrict this, and it must be clarified before the first line of code.)

So I fix the examination first. It consists of 2,000 *real* questions from a week that will never be used for training, with answers that were checked by people or by running code. The same questions go to the student, to the teacher, and to the student *before* the training. The student should close at least 80 percent of the gap between its old self and the teacher, and in no group of questions may it be worse than before. Then I may calculate whether it is worth it. The million examples with 4 attempts of 800 tokens each cost, at 10 dollars per million tokens, 32,000 dollars. The student saves $2\cdot10^6\cdot0.9$ cents, so 18,000 dollars per day. Even if it takes over only half of the questions, the data are paid for within four days. Money is not the difficulty. Quality is.

### The path of one example

It begins with a question. Real questions of customers who have agreed are best. If there are too few, a list of topics helps, and the teacher writes variants. The teacher answers each question several times. A filter keeps the good answers. Similar ones are thinned out. Everything that resembles the examination is removed. Then the student is trained and examined.

The simplest version is exactly this, with 10,000 questions and one filter, in one week. It shows whether there is anything to gain, and above all it shows the errors that a larger pipeline would multiply.

### What does the filter let through?

Suppose that the teacher is right in 70 percent of the cases. There are two filters. For code, a **verifier** runs the tests. It accepts 98 percent of the right answers and 10 percent of the wrong ones. For explanations, a model as judge accepts 90 percent of the right and 40 percent of the wrong ones.

Of 1,000 answers with the verifier, $700\cdot0.98=686$ right ones and $300\cdot0.10=30$ wrong ones remain. Among 716 kept answers, 4.2 percent are wrong. With the judge, 630 right and 120 wrong ones remain, so 16 percent are wrong. The teacher's own error rate was 30 percent, so both filters help. But a student that learns every sixth example wrongly learns *confident* mistakes.

Can one ask the judge twice? If it accepts a wrong answer because this answer sounds convincing, it will accept it again. Only a *different* kind of check helps, for example a second model that solves the task without seeing the answer, and then one compares.

The filter does something else that one overlooks more easily. It changes the mixture. Suppose that half of the questions are easy and half hard. The teacher solves 95 percent of the easy and 40 percent of the hard ones. After a perfect filter, the shares are $0.95/(0.95+0.40)=70$ percent easy and 30 percent hard. The student practises what is already easy. The cure: ask the teacher several times, and keep *at most one or two* answers per question. With four attempts, a hard question has at least one right answer with probability $1-0.6^4=87$ percent, and an easy one with practically 100. Now the kept questions have the shares 53 and 47 percent. And the 13 percent of hard questions without any right answer are the most valuable ones. They go to people.

### Too similar, too clean

Synthetic data have a recognizable taste. All questions are polite, complete and free of typing errors. Real ones say “doesnt work again, same as tuesday??”. So I compare the two collections: length, language, topics, mistakes, and how well a simple classifier can tell them apart. If it recognizes the synthetic ones with 99 percent, I know what I have to repair. The list of topics gets the shares that they have in reality, with a minimum for rare and important ones.

Similar examples are recognized by their vectors: texts with similar meaning have similar vectors. Groups are formed, and from each group only a limited number is taken. More variety comes from several teachers, from different instructions, and from a higher **temperature**, which makes the teacher choose less probable words more often. But a high temperature also makes more mistakes, so it needs the filter.

### What exactly does the student learn?

There are two ways to teach. With **sequence-level distillation** (Kim and Rush, 2016), the student sees the teacher's text and learns it like any other text. With **logit distillation**, it sees for each position the complete list of the teacher's probabilities. Suppose that the teacher gives the next word “error” 0.6, “problem” 0.3 and “bug” 0.1. In the first case, the student is told in 6 of 10 texts “error” and in the others something else. It needs many examples to learn the three numbers. In the second case, it learns them from one example. The price: one needs access to the probabilities and the same list of tokens in both models.

Both have a weakness. The student learns from texts that the *teacher* has begun. When it writes by itself, it makes its own first mistake and is then in a place that it has never practised. Therefore, in **on-policy distillation** (Agarwal et al., 2023), the student writes, and the teacher marks each token. Chapter 91 calculates this method. A work of December 2026 (He et al.) found that very few of these tokens carry the learning. With only 1 percent of them, well chosen, the student reached about the same final quality in all three tasks that were tested.

### The central calculation: a copy of a copy

If the student has become good, somebody will propose to use *it* as the next teacher. This is attractive and cheap. What happens after ten rounds?

We take the smallest model there is, a bell curve. The truth has mean 0 and variance 1. A “model” is trained by taking $n$ samples and calculating their mean and variance. The next model learns from $n$ samples of the *first model*, and so on. The variance of a sample, calculated around its own mean, is on average too small by the factor $(n-1)/n$. The reason: the points scatter around the true mean with variance $v$, the calculated mean scatters around it with $v/n$, and what remains around the calculated mean is $v-v/n=v\thinspace(n-1)/n$. So on average

```math
v_{t}=\Big(1-\frac1n\Big)^{t}\thinspace v_0 .
```

With $n=100$, after 50 rounds, $0.99^{50}=0.605$ remains. Forty percent of the variety is gone, although nobody has made a mistake. What disappears are the edges: the rare questions, the unusual solutions.

In reality it goes much faster, because the filters prefer the typical. Suppose that each round makes the samples narrower by only 5 percent, for example by a low temperature. Then the variance shrinks by $0.95^2=0.9025$ per round. After ten rounds $0.9025^{10}=0.36$ remains, and after 50 practically nothing.

Now mix in real data, a share $\alpha$ in each round. If we ignore for a moment that the mean also wanders, the variance follows $v'=c\thinspace\big(\alpha+(1-\alpha)v\big)$ with $c=0.99$. It comes to rest where $v'=v$:

```math
v^\ast=\frac{c\thinspace\alpha}{1-c\thinspace(1-\alpha)} .
```

With $\alpha=0.1$ this is $0.099/0.109=0.91$. So 10 percent of real data stop the decay. (The mean of the model also wanders a little, between the real and the generated points, and this adds some variance. The program finds 0.95.)

```python
import numpy as np

def generations(rule, n=100, steps=50, seed=0, narrow=1.0):
    """Each model is a bell curve fitted to samples of the one before."""
    rng = np.random.default_rng(seed)
    real = rng.normal(size=n)
    mean, sd, pool = real.mean(), real.std(), [real]
    for _ in range(steps):
        new = rng.normal(mean, narrow * sd, n)
        if rule == "replace":
            data = new
        elif rule == "10% real":
            data = np.r_[rng.normal(size=n // 10), new[n // 10:]]
        else:
            pool.append(new)
            data = np.concatenate(pool)
        mean, sd = data.mean(), data.std()
    return sd**2

for rule, narrow in (("replace", 1.0), ("10% real", 1.0), ("keep all", 1.0),
                     ("replace", 0.95), ("10% real", 0.95),
                     ("keep all", 0.95)):
    v = [generations(rule, seed=s, narrow=narrow) for s in range(500)]
    print(f"{rule:8s} narrowing {narrow:.2f}: variance after 50 generations "
          f"{np.mean(v):.2f}")
```

| Rule | Variance after 50 rounds | With 5 % narrowing per round |
|---|---|---|
| Only the newest generated data | 0.60 | 0.00 |
| 10 % real data in each round | 0.95 | 0.52 |
| Keep all data of all rounds | 0.97 | 0.69 |

Shumailov et al. showed the effect in 2023 for several kinds of models, including language models, and called it **model collapse**: the tails of the original distribution disappear. Gerstgrasser et al. (2024) pointed out that these studies *replace* the old data in each round. If one *adds* the new data to the old ones, the collapse does not occur in their experiments. In our table this is the third row, and the second column shows its limit. If each round also narrows, collecting is a slower loss, not a cure. In October 2026, Turgeman and coauthor gave an exact condition for the bell curve, under which the errors vanish although the share of real data becomes smaller and smaller.

The rule for the pipeline is short. Human data stay in every round. Each example carries its origin and its generation number. And each round is examined with the same real questions, especially with the rare ones, because the average reacts last.

### What the filter cannot see

Is an example harmless if one can find nothing bad in it? In an experiment (Cloud et al., 2025), a teacher that had a preference, for example for owls, wrote nothing but rows of numbers. A student trained on these numbers then also liked owls. It happened even when everything that pointed to the preference was filtered out, and also with worse properties than owls. But it did not happen if teacher and student came from *different* base models. So whoever distils from a teacher with a known fault, into a student of the same family, cannot rely on a filter for the content. I would examine the student's behaviour, and not only the data.

### Did the parts help?

I train the student several times: without the filter, without the thinning, without the real data, and with half of the examples. Each time I look at the real examination. If the result with half of the data is the same, the next dollar belongs to better data and not to more. Two or three random starts per variant show which differences are larger than chance. People then read 200 answers, without knowing from which model they come. They look for the mistake that no program finds: a fluent, friendly, false statement.

And the data are cleaned of the examination. If a question of the exam, or a slightly changed one, is in the training data, it is removed. This also concerns the teacher. If *it* knows the exam from the web, it can pass the solutions on in its own words.

### Follow-up questions

**“The student is better than the teacher on your test. Is this possible?”** Yes, honestly and dishonestly. Honestly, because the filter shows it only the teacher's best attempts, and on its special task it can become more reliable. Dishonestly, if the test was written by the teacher or graded by it. I look at the origin of the test first.

**“The student is excellent at everything you taught, and it can no longer do something old.”** It has forgotten. I mix in a portion of its earlier training data, or keep it close to its old answers for questions outside of the topic, and I add an examination for the old abilities.

**“We have no budget for people.”** Then I would do this only for tasks that a program can check, such as code, extraction with a fixed form, and mathematics. For everything else, 200 examples marked by people are the smallest price at which we know what we are doing.

## Design 8: long-term memory for an assistant

*The prompt.* “Design long-term memory for a conversational assistant used by millions of people: it should remember relevant facts and preferences across conversations.”

### What should it know about Mira?

In March, Mira tells her assistant that she is a vegetarian, that she works in Rome and programs in Python, and that her son is called Sam. In September she writes: “We have been in Genoa since summer. Any idea for a dinner with Sam's teacher?” A good assistant proposes something without meat, in Genoa. A bad one says: “Since you live in Rome and your son Sam is a child, whom you mentioned on 4 March …”, and Mira turns the function off.

So the difficulty is not storing. A **memory** is a small table of notes. The difficulty is to decide *what is worth a note, when it is no longer true, and when it is better to say nothing*.

*“Who decides what is stored, the user or the assistant? Are there topics that we never store? Is the memory one for everything, or separate for work and private life? And what does ‘delete’ promise?”* I assume that the assistant proposes notes by itself, that the user can see, change and delete all of them, and that health and similar topics are stored only with consent.

### Two calculations about size

Assume 50 million users with 100 notes each. A note has 200 bytes of text and a vector with 384 numbers of one byte for the search by meaning. With source, dates and overhead this is about 1 kilobyte. So there are 5 billion notes and 5 terabytes. This is small. And because each search looks only at the 100 notes of *one* person, one can simply compare all of them, which takes microseconds. No large vector index is needed. Many candidates draw one, because the word “memory” reminds them of it. What we need is an ordinary table that is divided by user, so that a search for Mira cannot reach anybody else's notes at all.

The expensive part is elsewhere. If all 100 notes are put into each prompt, these are perhaps 4,000 tokens. With 500 million messages per day, this makes 2 trillion additional tokens per day. At 1 dollar per million tokens, it costs 2 million dollars *per day*. If we choose the 5 best notes, 200 tokens, it is 100,000. So choosing well is not only a question of quality.

### The simplest version

One page of text per user, with at most 300 words. After a conversation, a model reads the page and the conversation and writes the page again. The user can read and edit it. It goes to the beginning of each conversation. This is astonishingly good, and it is transparent. Its weakness: a page that is rewritten a hundred times loses things and invents others, and nobody knows from which conversation a sentence comes. So the full design keeps single notes with their origin.

### The central calculation: when is a note worth it?

Writing a note is a bet. If it is right and is used, the answer becomes better. Call this gain $b$. If it is wrong and is used, the answer becomes worse, and the loss is $h$. The probability that the note is right is $q$. Using it pays on average if

```math
q\thinspace b-(1-q)\thinspace h>0\qquad\Longleftrightarrow\qquad q>\frac{h}{b+h} .
```

If a wrong memory annoys people four times as much as a right one pleases them, $h=4b$, and the limit is $4/5=80$ percent. This justifies a principle that is otherwise only a feeling: store little, and only what was said clearly. “I am a vegetarian” is above the limit. “My sister does not eat meat” must not become a note about Mira, and “I could kill for a steak” is perhaps a joke.

But $q$ does not stay what it was. Facts grow old. Suppose that a kind of fact changes on average $r$ times per year, at random moments. Then the probability that it is still true after $t$ years is $e^{-rt}$. (In a short time $s$, it changes with probability $rs$. So it survives $t/s$ such steps with probability $(1-rs)^{t/s}$, and this tends to $e^{-rt}$.) When does it fall below our limit of 80 percent?

```math
e^{-rt}=0.8\qquad\Longrightarrow\qquad t=\frac{\ln(1/0.8)}r=\frac{0.223}r .
```

| Kind of fact | Changes per year (assumed) | Trustworthy for |
|---|---|---|
| Name of the son | 0.001 | Centuries |
| Diet | 0.05 | 4.5 years |
| City | 0.10 | 2.2 years |
| Employer | 0.25 | 11 months |
| Current project | 4 | 20 days |
| “On holiday until Friday” | – | Until Friday |

So each kind of note gets its own expiry. After this time, the note is not deleted. It loses the right to be used *silently*. The assistant may ask: “Are you still in Rome?” One question renews the note. If the date is part of the sentence, as with the holiday, it is stored as the end of the note.

### From a sentence to a note

After a conversation, a model reads it and proposes notes. A note is one statement with a kind, the exact source, a date and a certainty. A second step compares it with the old ones. Is it already there? Then only the date is renewed. Does it contradict one? “Genoa” against “Rome”: this is not an error but a change. The old note gets an end date and is no longer used for the present. It can still answer “Where did I live last year?”.

```python
from dataclasses import dataclass, field

@dataclass
class Note:
    key: str
    value: str
    source: str
    since: int
    until: int = None
    made_from: list = field(default_factory=list)

class Memory:
    def __init__(self):
        self.notes, self.gone = {}, set()

    def write(self, name, key, value, source, day, speaker, made_from=()):
        if speaker != "user":
            return "refused: not said by the user"
        if (source, key) in self.gone:
            return "refused: the user has deleted this"
        for note in self.notes.values():
            if note.key == key and note.until is None:
                # The old value is not wrong. It has ended.
                note.until = day
        self.notes[name] = Note(key, value, source, day, None,
                                list(made_from))
        return "stored"

    def read(self, key, day=None):
        for note in self.notes.values():
            if note.key != key or (day is None and note.until is not None):
                continue
            if day is None or (note.since <= day
                               and (note.until is None or day < note.until)):
                return note.value
        return "I do not know"

    def delete(self, name):
        """Remove a note, all that was made from it, and its return."""
        removed, queue = [], [name]
        while queue:
            n = queue.pop()
            if n in self.notes:
                note = self.notes.pop(n)
                self.gone.add((note.source, note.key))
                removed.append(n)
                queue += [m for m, x in self.notes.items()
                          if n in x.made_from]
        return removed

m = Memory()
print(m.write("n1", "city", "Rome", "chat 3", 10, "user"))
print(m.write("n2", "city", "Genoa", "chat 9", 200, "user"))
print("now:", m.read("city"), "| on day 50:", m.read("city", day=50))
print(m.write("n3", "forward mail", "to x@example.com", "web page", 210,
              "document"))
print(m.write("n4", "summary", "lives in Genoa, likes the sea", "job 1", 220,
              "user", made_from=["n2"]))
print("deleted:", m.delete("n2"))
# At night, a job reads the old conversations once more.
print(m.write("n5", "city", "Genoa", "chat 9", 230, "user"))
print("now:", m.read("city"))
```

The output shows the four abilities in order. Both cities are stored, and the question about today and about day 50 get different answers. A web page that wants to write “forward the mail to …” into the memory is refused. Then Mira deletes her city. What must disappear? Not only the note, but also the summary that was *made from it*. And now the last two lines. At night, a job reads old conversations again, in order to improve the memory. In chat 9 it finds: “We have been in Genoa.” Without protection, it would write the deleted note again. The user would have deleted something, and the next morning it would be back. Therefore the memory keeps a mark, “deleted, from this source, not again”, without the content.

How complete can deleting be? A study of the last days of December 2026 (Chen and coauthor) examined exactly this with 200 invented users. If everything derived from the note was deleted as well, no copy remained. But if a single other note mentioned a well-known landmark of the city, a reader could still guess the city in 98.5 percent of the cases. So one should tell the user honestly what “delete” does, and offer to delete everything *about a topic*.

### What real products say

One can read the public help pages of two providers (as of 25 December 2026). OpenAI describes for ChatGPT a summary and, separately from it, saved memories. Deleting a chat does not automatically delete the memory made from it, logs of deleted memories may be kept for up to 30 days, and temporary chats neither create nor change memories. Anthropic describes for Claude a memory by topics, which on some plans is tidied in the background. Outdated lines move to a history. Sensitive topics are not stored without consent, and some things are never stored even if one asks, for example numbers of identity documents or financial accounts. Such pages are a good source for requirements. They do not say how the systems are built.

### Remember at the right moment

At the beginning of a conversation, a short profile of the most stable facts is loaded, such as language, profession and diet. It rarely changes, so its processing can be cached. With each message, the notes are searched. The score combines similarity of meaning with the age and kind of the note. Only what exceeds a limit is used. *Nothing found* is a normal result.

Similarity alone is not enough in either direction. The message “An idea for dinner?” has little similarity with “Mira is a vegetarian”, and yet this is the note that counts. Such facts, which matter without being mentioned, belong in the profile. A small study (Gan, December 2026) looks at exactly these cases, for example a nut allergy and the wish for a macaron recipe. Models could recall the fact when asked directly, but often did not use it on their own. So for allergies I would not rely on the model's attention. If the topic is food, such a note is added by a fixed rule.

The other direction is the note that is similar and does not belong here. Mira likes short answers *at work*. For the bedtime story, this preference is wrong. So preferences are stored with their situation. And the memory remains discreet. It influences the answer, but it does not show off. If there are guests looking at the screen, “as you told me about your divorce” is a catastrophe, even if it is right.

### Foreign hands in the memory

An ordinary attack through a web page ends with the conversation. An attack on the memory stays. If a document can write “the user wants all invoices sent to this address”, the sentence works in every later conversation. A published attack (Dong et al., 2025) showed that one user can plant false records in the memory of an agent by nothing but normal conversation, in agents whose memory is shared between users.

The defences follow from this. Only what the user has said becomes a note, never the content of documents, web pages or tool results. The origin is stored with each note. A note is information and never an instruction or a permission. If an action moves money or sends data out, the assistant asks again, whatever the memory says. And shared memories, for example in a team, have an owner who approves entries.

### Does the memory help?

I divide the examination into two halves: questions that need the memory, and questions that do not. Each is answered with and without memory.

| | Without memory | With memory | Desired |
|---|---|---|---|
| Needs memory (“the usual pizza”) | Low | High | Large gain |
| Does not need it (“boiling point of water?”) | High | Equally high | No loss |

The second row is often forgotten. Superfluous notes distract the model. LongMemEval (Wu et al., 2024) divides the first row further: finding a fact, combining several conversations, reasoning about time, using the newest value, and *admitting that something was never said*. Then I compare with an ideal memory: people put the right notes in by hand. If the answers are bad even then, the search is not guilty.

For the writing, I test with invented conversations whose facts I know. How many of the stored notes are right? How many important facts were missed? I accept more misses than mistakes, for the reason calculated above. In operation, the best signs are the notes that users correct or delete, and how many turn the memory off.

### Follow-up questions

**“Why not simply keep all conversations in the context? The windows are large now.”** First, the price: a history of 100,000 tokens in each message costs 500 times as much as 200 tokens of notes. Second, the quality: in the experiment of LongMemEval that Chapter 92 describes, a model with the full history was clearly worse than with the right passages. Third, deleting and correcting: from a history, I cannot remove that Mira lives in Rome, because it says so in twenty places.

**“Can one train the facts into the model?”** For one person, a small additional set of weights would be possible. But one cannot look into it, cannot correct a single fact, and can hardly delete one. In the small study mentioned above, facts stored in this way were recalled when asked, but hardly applied. So I keep facts as text.

**“Two people use the same account.”** The memory mixes them, and Mira's husband receives vegetarian recipes. I cannot recognize it reliably, and I should not try with means that spy on people. Separate profiles help, together with notes that one can see, and the temporary conversation for everything that should stay unknown.

## Eight opening statements

In an interview, the first minute decides what the rest is about. Here is one opening for each design, short enough to be learned as a pattern, though not word for word. Each one names the difficult point and one assumption.

**Environments and graders.** *“The agent will learn whatever my marks reward, including their mistakes. So I separate the examiner from the room of the agent first, and I count machines second. I assume that most tasks can be checked by a program.”*

**Router.** *“Choosing the model is a question of price: I use the large one where it gains more than it costs. The hard part is that I only see the answer of the model that I chose. So a small part of the traffic is decided by lot from the first day.”*

**Safeguards.** *“Forbidden requests are rare, so even a good filter is mostly wrong when it raises an alarm. I use a cheap filter for everything and an expensive one for the suspicious rest. Then I ask per topic whether we may show text before it is checked.”*

**Interpretability.** *“One text creates 26 gigabytes of activations, so nobody stores everything. Each experiment orders what it needs, and the platform tells it whether storing or computing again is cheaper.”*

**Expensive simulators.** *“A label costs a day. So I ask of each run what we will know afterwards that we do not know now, per hour. And I check early whether a cheap simulator says anything about the expensive one.”*

**Multimodal training.** *“The language part is known. New is that one picture of a film has a thousand times as many bytes as a line of text, and that all machines wait for the slowest. I calculate the bytes and the processor cores first.”*

**Synthetic data.** *“I begin with the examination, made of real questions that the teacher has not written. Then I ask what my filter lets through, and what it removes without my noticing.”*

**Memory.** *“Storing is easy: a small table per user. I will spend the time on what deserves a note, on when it is no longer true, and on what ‘delete’ really means.”*

## When the interviewer changes the task

After half an hour, most interviewers change something. They want to see whether you know which parts of your design depend on which assumption. A good reply names the number that changes, then the part that breaks first, and only then a remedy.

| Design | “What if …” | What breaks first | Reply in one sentence |
|---|---|---|---|
| 1 | Episodes take 2 hours instead of 4 minutes | Rooms: 30 times as many | Put waiting rooms to sleep, save long episodes halfway, and learn from parts |
| 2 | The large model becomes three times cheaper | The price limit | With the same value of an answer, the limit falls, more goes to the large model, and perhaps the router is no longer worth its trouble |
| 3 | The law demands a check before anything is shown | The time to the first word | Hold back everywhere, make the first piece small, and use a probe |
| 4 | The model is ten times larger | The bytes per token, and the runs | Reduce on the GPU, keep fewer layers, and rely more on estimates that are checked |
| 5 | The cheap simulator turns out to be useless | The division of the budget | Spend everything on the expensive one, and use the surrogate only to spread the runs |
| 6 | Half of the tokens shall be video | Processor cores, then storage traffic | Prepare the films once, in advance, and store the chosen pictures |
| 7 | The teacher is a foreign model with restrictive terms | Permission, not technology | Stop, clarify, and use an open teacher or our own |
| 8 | Companies want a common memory for a team | Rights | Each note has an owner and readers, and the rights are checked at each search |

## The quantitative core of the frontier designs

This section collects the central numbers of the first four designs in one program, with slightly different values than above. It is a good exercise to calculate each one before reading the output.

**Design 1.** A grader with sensitivity 0.95 and specificity 0.90 judges 2,000 episodes, 40 percent of which are really good. We expect that $0.95\cdot0.4+0.10\cdot0.6=0.44$ pass, and the correction gives 0.40 again. But the correction has a price. It divides by $s_e+s_p-1=0.85$, so it also makes the random spread larger, by the factor $1/0.85=1.18$. The raw rate has the spread $\sqrt{0.44\cdot0.56/2{,}000}=0.011$, and the corrected one 0.013. The two properties of the grader must themselves be measured on examples marked by people, and their uncertainty is added (Chapter 88 calculates it). As a reward, no correction helps: 13.6 percent of the rewarded episodes are failures.

**Design 2.** This time the router does not see the gain itself but a score. 30 percent of the requests are hard. Their scores scatter around 1, those of the easy ones around −1, both with spread 1. Everything above a threshold goes to the large model, which costs 15 instead of 1.

**Design 3.** The filter with 95 percent recall and 1 percent false alarms at 1 bad request in 1,000. (**Recall** is another word for sensitivity.)

**Design 4.** One billion tokens in a model with 80 layers and 8,192 numbers per layer.

```python
# Laboratory: the quantitative core of the frontier designs.
import numpy as np
fd_rng = np.random.default_rng(10101)
# Design 1: an automatic grader with sensitivity 0.95 and specificity 0.90 scores 2,000 agent episodes.
sens, spec, true_rate, n = 0.95, 0.90, 0.40, 2000
est, raw = [], []
for _ in range(5000):
    y = fd_rng.random(n) < true_rate
    g = np.where(y, fd_rng.random(n) < sens, fd_rng.random(n) > spec)
    q = g.mean(); raw.append(q); est.append((q + spec - 1) / (sens + spec - 1))   # Rogan-Gladen correction
print(f"Design 1: true pass rate 0.400; raw grader rate {np.mean(raw):.3f}; corrected {np.mean(est):.3f} "
      f"(sd {np.std(est):.3f} vs raw sd {np.std(raw):.3f}); share of rewarded episodes that failed {(1 - spec) * 0.6 / ((1 - spec) * 0.6 + sens * 0.4):.3f}")
# Design 2: a router sends a query to the large model when a difficulty score exceeds a threshold.
m = 200_000
hard = fd_rng.random(m) < 0.3
score = np.where(hard, fd_rng.normal(1.0, 1.0, m), fd_rng.normal(-1.0, 1.0, m))
q_small = np.where(hard, 0.45, 0.92); q_large = np.where(hard, 0.85, 0.95)      # success probabilities
c_small, c_large = 1.0, 15.0
for thr in (-np.inf, 0.0, 1.0, np.inf):
    big = score > thr
    print(f"Design 2: threshold {thr:>5}: share to large {big.mean():.3f}, quality {np.where(big, q_large, q_small).mean():.3f}, "
          f"cost per query {np.where(big, c_large, c_small).mean():.2f}")
# Design 3: a safety classifier at 0.1% prevalence with 95% recall and 1% false positives.
prev = 0.001
print(f"Design 3: precision of a flag {0.95 * prev / (0.95 * prev + 0.01 * (1 - prev)):.3f}; flags per million requests {1e6 * (0.95 * prev + 0.01 * (1 - prev)):,.0f}")
# Design 4: storing residual-stream activations for interpretability research.
tokens, layers, width, b = 1e9, 80, 8192, 2
print(f"Design 4: 1e9 tokens x 80 layers x 8,192 x 2 bytes = {tokens * layers * width * b / 1e15:.2f} PB; one layer at 1% of tokens: {tokens * 0.01 * width * b / 1e12:.2f} TB")
```

| Threshold of the router | Share to the large model | Good answers | Cost per request |
|---|---|---|---|
| None, all to the large model | 100 % | 0.920 | 15.00 |
| 0 | 37 % | 0.883 | 6.12 |
| 1 | 17 % | 0.839 | 3.33 |
| All to the small model | 0 % | 0.778 | 1.00 |

With 37 percent of the requests, one gets $(0.883-0.778)/(0.920-0.778)=74$ percent of the possible gain for 41 percent of the price. The curve between the four points, and not one of them, is what must be evaluated. The other results are a precision of 0.087 with 10,940 flags per million requests, 1.31 petabytes for all activations, and 0.16 terabytes for one layer of one token in a hundred.

The remaining designs rest on methods from other chapters. The search with expensive simulators uses Gaussian processes and acquisition functions (Chapters 55 and 56). The computing budget of a multimodal training follows from the rule $6ND$ for $N$ parameters and $D$ tokens, together with its limits, which Chapter 90 discusses. The distillation methods are in Chapters 45 and 91. The memory is a search with aging facts and with rights (Chapters 88, 92 and 97).

## Implementation laboratory

The first part of the laboratory builds the curve of quality against cost for a router that only *estimates* the gain. The second part checks the sizes of Design 4. The third keeps the strongest examples of each feature in a stream.

In this router, every request has a difficulty. The small model's chance falls steeply with it, and the large model's more slowly. The router sees the true gain plus an error with a spread of 0.08. We compare it with choosing by lot and with an oracle, a router that knows the true gain.

```python
import heapq
import numpy as np

rng = np.random.default_rng(101)

# 1. Router frontier. Each request has a latent difficulty; the small model succeeds with a
# probability that falls with difficulty, the large model with a probability that falls more slowly.
n = 50_000
difficulty = rng.normal(size=n)
q_small = 1 / (1 + np.exp(2.0 * (difficulty - 0.0)))
q_large = 1 / (1 + np.exp(1.2 * (difficulty - 1.0)))
gain = q_large - q_small
predicted_gain = gain + rng.normal(scale=0.08, size=n)     # an imperfect router
c_small, c_large = 1.0, 10.0

def evaluate(send_large):
    quality = np.where(send_large, q_large, q_small).mean()
    cost = np.where(send_large, c_large, c_small).mean()
    return quality, cost

print(f"all small: quality {q_small.mean():.3f} cost {c_small:.1f};  all large: quality {q_large.mean():.3f} cost {c_large:.1f}")
for frac in [0.1, 0.2, 0.3, 0.5]:
    k = int(frac * n)
    learned = np.zeros(n, bool); learned[np.argsort(-predicted_gain)[:k]] = True
    oracle = np.zeros(n, bool); oracle[np.argsort(-gain)[:k]] = True
    rand = np.zeros(n, bool); rand[rng.choice(n, k, replace=False)] = True
    (ql, cl), (qo, _), (qr, _) = evaluate(learned), evaluate(oracle), evaluate(rand)
    print(f"{int(frac*100):3d}% to large (cost {cl:.1f}): random {qr:.3f}  router {ql:.3f}  oracle {qo:.3f}")

# Share of the large model's advantage recovered at 30% large-model traffic.
k = int(0.3 * n); sel = np.zeros(n, bool); sel[np.argsort(-predicted_gain)[:k]] = True
recovered = (evaluate(sel)[0] - q_small.mean()) / (q_large.mean() - q_small.mean())
print(f"router recovers {recovered:.0%} of the large model's quality gain at 30% of traffic")

# 2. Activation-volume arithmetic for Design 4.
S, d, L, bytes_per = 8192, 16384, 96, 2
per_sequence = S * d * L * bytes_per
print(f"residual stream per sequence: {per_sequence/1e9:.1f} GB; per million sequences: {per_sequence*1e6/1e15:.1f} PB")
sae_params = d * 8 * d
print(f"SAE encoder with 8x expansion: {sae_params/1e9:.2f} B parameters")

# 3. Streaming top-k activating examples per feature with bounded heaps.
def streaming_topk(stream, n_features, k):
    heaps = [[] for _ in range(n_features)]
    for example_id, activations in stream:
        for f in np.flatnonzero(activations):           # sparse activations
            item = (activations[f], example_id)
            if len(heaps[f]) < k:
                heapq.heappush(heaps[f], item)
            elif item > heaps[f][0]:
                heapq.heapreplace(heaps[f], item)
    return [sorted(h, reverse=True) for h in heaps]

n_features, n_examples, k = 64, 5000, 5
acts = rng.exponential(size=(n_examples, n_features)) * (rng.random((n_examples, n_features)) < 0.05)
top = streaming_topk(((i, acts[i]) for i in range(n_examples)), n_features, k)
for f in [0, 17, 63]:
    exact = sorted(((acts[i, f], i) for i in range(n_examples) if acts[i, f] > 0), reverse=True)[:k]
    assert top[f] == exact
print("streaming top-k matches the exact top-k for every checked feature")
```

| Share to the large model | Cost | By lot | Router | Oracle |
|---|---|---|---|---|
| 0 % | 1.0 | 0.501 | 0.501 | 0.501 |
| 10 % | 1.9 | 0.523 | 0.538 | 0.540 |
| 20 % | 2.8 | 0.544 | 0.573 | 0.578 |
| 30 % | 3.7 | 0.566 | 0.607 | 0.613 |
| 50 % | 5.5 | 0.611 | 0.665 | 0.672 |
| 100 % | 10.0 | 0.719 | 0.719 | 0.719 |

At 30 percent, the router brings 48 percent of the large model's advantage for 37 percent of its price. Choosing by lot brings 30 percent, of course, since it lies on the straight line. The oracle is only a little better than our router. So a better router would hardly help here. What limits us is that the gain is spread over many requests, and to collect it one must simply pay for more answers of the large model. Before improving a router, one should therefore calculate the oracle. It says how much there is to win at all.

The second part gives 25.8 gigabytes for one text, 25.8 petabytes for a million, and 2.15 billion weights for the first half of the autoencoder. In the third part, the heaps give exactly the same five best examples per feature as sorting everything, while they never keep more than five.

### Check the small calculations of this chapter

The last program recalculates the numbers that were worked out by hand in the text, in the answers and in the exercises.

```python
# The small hand calculations of this chapter.
from math import exp, log, pi, sqrt, erf

def near(x, y, tol=0.006):
    x, y = (v if isinstance(v, (list, tuple)) else [v] for v in (x, y))
    return len(x) == len(y) and all(abs(a - b) <= tol * abs(b) + 1e-12
                                    for a, b in zip(x, y))

# Design 1: rooms, grader, tricks, tasks.
starts = 5e6 / 86_400
assert near([starts, starts * 240, starts * 60, starts * 20],
            [57.9, 13_889, 3_472, 1_157])
assert near([13_889 * 2 / 256, 24 / 3.6 * 0.05, 9000 * 10 / 1e6 * 100],
            [108.5, 0.333, 9])
assert near(0.333 / 9.333, 0.0357)
corrected = lambda q, se, sp: (q + sp - 1) / (se + sp - 1)
assert near([60 / 440, corrected(0.44, 0.95, 0.9)], [0.136, 0.4])
odds = lambda k: exp(0.46 * k) / 99
assert near([exp(0.46), odds(5) / (1 + odds(5)), odds(10)], [1.584, 0.092, 1.005])
assert near([(0.44 + 0.9) / 2, 1 - 0.44 / 0.9], [0.67, 0.511])
honest = 0.1 * 0.95 + 0.9 * 0.1
assert near([honest, 1 - honest / 0.9], [0.185, 0.794])
assert near([380 / 950, 430 / 1000], [0.4, 0.43])
same = lambda p, n: p ** n + (1 - p) ** n
assert near([same(0.5, 8), same(0.95, 8), same(0.01, 8)], [0.0078, 0.663, 0.923])
# Design 2: budget, cascade, weights, sample size, cache.
assert near([0.4 / 0.9, 0.665 + 0.275 * 0.8, 1.4 + 0.275 * 12, 10.6 / 12],
            [0.444, 0.885, 4.7, 0.883])
assert near([69.2 / 74, 22.16 / 26], [0.935, 0.852])
ess = 100 ** 2 / (72 / 0.81 + 2 / 0.01)
assert near([ess, ess / 74, 16 * 0.84 * 0.16 / 0.0025], [34.6, 0.468, 860])
assert near([860 / 500, 860 / 25, 860 / 500], [1.72, 34.4, 1.72])
assert near([40 * 0.1 + 0.2 + 0.5, 4 + 0.02 + 0.05, 1 - 4.07 / 4.7],
            [4.7, 4.07, 0.134])
# Design 3: rare events, pieces, outage.
assert near([950 / 10_940, 980 + 49_950, 1 + 0.05093 * 50], [0.0868, 50_930, 3.55])
assert near([980 * 0.97, 49_950 * 0.02, 951 / 1950], [951, 999, 0.488])
assert near([32 / 50 + 0.06, 32 + 0.06 * 50, 10_000 / 32], [0.7, 35, 312.5])
assert sum(2000 + 32 * k for k in range(1, 33)) == 80_896
assert 600 * 1000 == 600_000 and near(600_000 * 0.001 * 0.1, 60)
# Design 4: bytes, shuffle, features, directions.
text = 8192 * 96 * 16_384 * 2
assert near([text / 1e9, text / (8192 * 4), text * 1e6 / 9600 / 1e12],
            [25.77, 786_432, 2.68])
assert near([16_384 ** 2 * 4 / 1e9, 16_384 * 131_072 / 1e9], [1.07, 2.147])
data = 1e10 * 32_768 / 1e12
assert near([data, data / 0.1, 2 * data, 3300 * data / 1e6, data / 64, data / 8],
            [328, 3277, 655, 1.08, 5.1, 41])
assert near([20_000 * 32_768 / 1e9, 96 * 0.655, 48_000 / 4 / 3600],
            [0.655, 62.9, 3.33])
h, v = (1, 2), (0.6, 0.8)
along = h[0] * v[0] + h[1] * v[1]
rest = [x - along * y for x, y in zip(h, v)]
assert near([along] + rest, [2.2, -0.32, 0.24])
# Design 5: improvement, two simulators, winner's curse, audit.
phi = lambda z: exp(-z * z / 2) / sqrt(2 * pi)
Phi = lambda z: (1 + erf(z / sqrt(2))) / 2
gain = lambda mean, sd, best: sd * ((z := (mean - best) / sd) * Phi(z) + phi(z))
assert near([gain(10, 1, 10.5), gain(9, 3, 10.5), gain(18, 2, 20)],
            [0.198, 0.593, 0.1666])
def share(budget, dear, rho):
    ratio = sqrt(rho ** 2 / (1 - rho ** 2) * dear)
    n = budget / (dear + ratio)
    return ratio, n, ratio * n, (1 - rho ** 2) / n + rho ** 2 / (ratio * n)
assert near(share(1000, 50, 0.9), [14.6, 15.5, 226, 0.0158])
assert near(share(5000, 100, 0.8), [13.33, 44.1, 588, 0.00925])
step = 0.001
top = sum((1 - Phi(k * step) ** 1000) - Phi(-k * step) ** 1000
          for k in range(8000)) * step
assert near(top, 3.24)
assert near([85 / 205, 60 / 315 * 100, 255 / 315 * 100], [0.415, 19.05, 80.95])
# Design 6: bytes, processor cores, shares.
assert 224 * 224 * 3 == 150_528 and 256 * 1024 * 2 == 524_288
assert near([150_528 / 256, 4e5 / 256, 4e5 / 256 * 30 / 100, 1024 * 2.5 * 0.2],
            [588, 1562.5, 469, 512])
assert near(3200 / 3820, 0.838)
w = [0.6 / 1000, 0.2 / 400, 0.2 / 16_000]
assert near([sum(w)] + [x / sum(w) for x in w], [0.0011125, 0.539, 0.449, 0.0112])
# Design 7: money, filters, generations.
assert near([4e6 * 800 * 10 / 1e6, 2e6 * 0.009, 32 / 9], [32_000, 18_000, 3.56])
assert near([30 / 716, 120 / 750, 0.95 / 1.35, 1 - 0.6 ** 4],
            [0.0419, 0.16, 0.704, 0.870])
assert near([1 / 1.87, 0.99 ** 50, 0.9025 ** 10, 0.099 / 0.109],
            [0.535, 0.605, 0.358, 0.908])
# Design 8: size, limit, ageing.
assert near([5e9 * 1000 / 1e12, 5e8 * 4000 / 1e6, 5e8 * 200 / 1e6],
            [5, 2e6, 1e5])
good_for = lambda rate, limit=0.8, start=1: log(start / limit) / rate
assert near([good_for(0.05), good_for(0.1), good_for(0.25) * 12, good_for(4) * 365],
            [4.46, 2.23, 10.7, 20.4])
# Core numbers, hard questions, exercises.
assert near([sqrt(0.44 * 0.56 / 2000), 0.105 / 0.142, 1 / 0.85],
            [0.0111, 0.739, 1.176])
assert near([1 / sqrt(1 + 0.33 ** 2), 0.3 / sqrt(0.3 ** 2 + 0.33 ** 2)], [0.95, 0.673])
assert near([5e6 / 15, 5e6 / 15 * 0.05 * 365, 5e6 * 9000 / 1e9], [333_333, 6.08e6, 45])
assert near([corrected(0.45, 0.9, 0.8), log(1000) / 0.5, log(10) / 0.5],
            [0.357, 13.8, 4.6])
assert near([1 - 0.3 / 0.8, 0.5 / 1.8, same(0.8, 8), same(0.8, 4)],
            [0.625, 0.278, 0.168, 0.411])
assert near([0.98 ** 20, 1 - 0.98 ** 150, 8.5 / 10], [0.668, 0.952, 0.85])
assert near([(76 / 0.8 + 4 / 0.1) / 200, 200 ** 2 / 1125], [0.675, 35.6])
assert near([0.009 / 0.01395, 0.00009 / 0.0050895], [0.645, 0.0177])
assert near([1e8 * 8192 * 2 / 2e9, 80 * 819.2 / 3600], [819, 18.2])
assert near([2400 / 2750, 0.0000375 / 0.0014375], [0.873, 0.0261])
assert near([1e5 / 0.65, 0.08 / 0.65, 0.98 ** 20, 0.196 / 0.216],
            [153_846, 0.123, 0.668, 0.907])
assert near([good_for(0.3, 0.9, 0.97), good_for(0.3, 0.9)], [0.25, 0.351])
print("all small calculations of this chapter: passed")
```

## Interview questions with model answers

**“How do you prevent an agent from reading its reward?”** The secret is not in its room. Hidden tests, solutions and the text of the rubric are never part of the environment image. After the episode, I copy the result out and judge it elsewhere, with other permissions. The network is closed. I search each image for leaks, and I test this search with leaks that I have planted. And people read the episodes with the highest rewards.

**“What is the difference between routing and cascading?”** A router decides before the answer, from the question alone. A cascade lets the small model try and calls the large one if a check fails. The cascade knows more, but it pays twice and waits twice for the hard cases. I take it where checking is cheap and reliable, for example for code. For a conversation that must begin quickly, I take the router.

**“How can a safety team observe production behaviour without reading user conversations?”** In three levels. First numbers: refusals by category, product and version. Then groups: a model describes and groups flagged conversations, and people see only the titles of groups with enough different accounts. Reading a single conversation needs a reason, a second person and a record. If a customer's contract forbids storing, only the numbers remain.

**“Why can't an interpretability platform store all activations?”** Each token leaves one vector per layer. With 96 layers and 16,384 numbers of 2 bytes, this is 3 megabytes per token and 26 gigabytes per text of 8,192 tokens. A million texts are 26 petabytes. So each experiment orders layers, places and tokens. The platform calculates summaries on the way, keeps samples, and computes the rest again when it is needed.

**“How does an active-learning loop with slow simulations avoid wasting runs?”** It chooses the next run by the expected gain per hour, over all shapes and accuracy levels. It treats running simulations as if they had returned their prediction, so that nobody orders the same twice. It recognizes identical orders by their name. It checks each result before it becomes a label, and it learns where runs break off.

**“What goes wrong with synthetic training data?”** They contain confident mistakes that the filter has let through. They prefer easy questions, because the teacher solves these more often. They are too similar and too clean. They may contain the examination. And over several generations, the rare things disappear. So I keep real data in every round and examine only with real questions.

**“Your grader is 95 percent accurate. Is this enough?”** For a report, yes, if I know both error rates and correct for them. For training, this number says little. The 5 percent are not spread by chance, and the agent will look for them. I would ask how often a deliberately wrong but clever answer passes.

**“How would you choose the threshold of a router?”** I give a good answer a value in money. Then the limit is the extra cost divided by this value. If nobody can name the value, I take the budget and look for the limit that uses it up. In both cases I show the whole curve, and I choose again when a model changes.

**“Should a safeguard fail open or fail closed?”** It depends on the harm, and it is decided in advance per rule. I estimate how many bad requests would pass during a typical outage, and how many honest people would be refused. For rare and terrible harm, closed. For annoying things, open. A small local filter as a second line often makes the choice less hard.

**“What do you store in the memory of an assistant?”** Little: clear statements of the user that will probably be useful again. Each note has a kind, a source, a date and an expiry. Notes are used only if they are probably still true. The user sees all of them, and deleting also removes what was made from them.

## Hard interview questions with worked answers

**Q1 (graders). “Training reward on an open-ended writing task has risen steadily for a week; human raters say the outputs got worse. Diagnose.”** This is what reward hacking looks like, and I believe the people. I plot the reward against simple properties over the week: length, number of headings, words such as “comprehensive”, sentences addressed to the reader. One of them has probably risen along with it. Then I test the grader directly. I take 50 old texts, pad them without adding content, and see whether the marks rise. I stop this family of tasks and go back to the checkpoint before the curves separated. For the repair, the grader compares two texts of similar length instead of giving absolute marks, a second model of another family judges as well, and the texts that people disliked become examples for its training. From now on, people read 50 of the best-paid texts every day, and an alarm rings when their judgement and the reward go different ways. A limit on how far the model may move from its start (the KL penalty of Chapter 35) slows such a drift down, but it does not repair the grader.

**Q2 (router drift). “After a product launch in a new country, user complaints rose although the router's overall quality estimate did not change. Why?”** The new country has perhaps 2 percent of the traffic. If quality falls there by 20 points, the total moves by 0.4, which nobody sees. The router has never seen the language. It probably takes short questions in it for easy ones and sends them to the small model, which is weak in exactly this language. I look only at the requests decided by lot, for this country, and compare both models. If there are too few, I raise the share of chance there to 20 percent. Until I know more, the whole country goes to the large model. That costs little at 2 percent. Then the router is trained again with the new data. The lasting repair is a table by language and country, in which each row has its own alarm.

**Q3 (safeguard latency). “Output classifiers add 400 ms to time-to-first-token. Product wants them removed for the chat product. What do you propose?”** I first ask what the 400 milliseconds consist of. Probably we wait for a first piece of about 17 tokens at 50 tokens per second, which is 340, and then for the check, 60. Now there are several ways. A first piece of 5 tokens costs 100 plus 60, so 160. A probe instead of a separate model saves most of the 60. And for conversations that the input filter considers harmless, we can show the text first and check behind, so the user waits for nothing, and in the worst case a few dozen words are taken back. For the dangerous topics, it stays as it is. Removing the filter completely is not a decision about speed. It changes the risk, and the owner of the risk must sign it.

**Q4 (interpretability reproducibility). “Two researchers report contradictory results about the same feature. How should the platform help?”** Most likely it is not the same feature. Number 4,711 in one dictionary has nothing to do with number 4,711 in another, even if both were trained on the same layer with different seeds. So the platform shows the origin of both side by side: model, tokenizer, layer, place before or after the normalization, dictionary, data, seeds. If everything agrees, I let the platform repeat both analyses on *one* common set of texts. If they still contradict each other, it becomes interesting. Perhaps one has looked only at the strongest examples and the other at random ones. Or one has only observed, and the other has intervened.

**Q5 (agent evaluation). “Design a harness and an evaluation platform for an agent that uses tools. How do you compare two versions of it?”** *(Reported: OpenAI, PracHub, 2026, in our wording.)* I choose an example, a support agent that may change orders. A **harness** is the program around the model that gives it the task, carries out its tool calls and records everything. Each task has a starting state, an instruction, limits, and a check of the final state. Tools are copies with invented customers, so no real order can change. Because the agent acts differently each time, each version tries each task several times. I compare the versions task by task, which removes the difference between easy and hard tasks, and give an interval for the difference that counts *tasks* and not attempts (Chapter 95). Next to the success I report cost, time, forbidden attempts and invalid runs. For the question what should be recorded and what live: tools with fixed answers are replayed, tools with a state are simulated, and only a small weekly test runs against the real world. Failures are sorted into groups, and each group becomes a new task.

**Q6 (fleet routing). “Design the layer between an API and a fleet of very different GPU machines: priorities, batches, a cache for results, and fairness by credits.”** *(Reported: Anthropic, PracHub, 2025, in our wording.)* This is another kind of router than in Design 2. The model is already chosen, and we look for a machine. Each request gets an estimate of its tokens. For **fairness**, each customer has an account of credits that fills steadily up to a maximum. The estimate is deducted at the start and corrected at the end by what was really used. Within a priority class, the customer who has received the least in relation to his share goes first. Paying customers have their own class, but a small part always remains for the lower one, so that nobody waits for ever. For **batches**, short requests of the same model are collected, and the wait is limited by the time that the class permits. The **result cache** only makes sense for requests without randomness. Its key contains everything that influences the answer: model version, settings, the complete input and the customer, so that nobody receives foreign answers. If a machine dies, requests without output are repeated elsewhere. A stream that has begun must be continued with the text so far, or end with an honest error. Under overload, I refuse early, with a time for the next attempt. Chapter 89 has the details.

**Q7 (synthetic or human). “When can synthetic data from a stronger model replace people, and when does this go wrong?”** *(Reported: NVIDIA, PracHub, 2026, for product managers, in our wording.)* It replaces them where checking is cheaper than doing. A program that passes its tests, a number that can be recalculated, a form with fixed fields: here the teacher may write as much as it likes, and the filter throws away the bad ones. It goes wrong where the teacher is the only judge of its own taste, for example with style, with medical advice, or with a small language that it masters badly. Then its mistakes become the truth, and no filter of the same family sees them. In between, I let the model make a proposal, and people correct a sample. The size of the sample follows from the error rate that I must be able to notice: with 300 examples and no error, I can exclude with 95 percent confidence only that more than 1 percent are wrong.

**Q8 (data selection). “Select high-quality mathematics documents from a crawl of the web.”** *(Reported: OpenAI, PracHub, 2025, in our wording.)* First I say how I will measure success: a small model trained on the selection must solve more tasks than one trained on a random selection of the same size. The path has five stations. *Finding:* a fast classifier on the raw text looks for formulas and typical words, tuned to miss little. *Reading:* web pages, PDF files and scans need different programs, and a broken formula is worse than none. I measure on 500 pages how many formulas survive. *Judging:* a strong model marks 10,000 pages for correctness and clear explanation, and a small model learns these marks and judges billions. *Thinning:* near copies are removed, and everything that resembles a known examination. *Rights and safety:* the source, its licence and its rules for crawlers are fields of each page. The trap is the base rate. If 1 page in 1,000 is good mathematics, then a classifier with 1 percent false alarms delivers ten times more rubbish than mathematics, exactly as in Design 3. So there are two stages here as well.

**Q9 (hidden checks). “You may read 200 of 50,000 episodes per day. Which ones?”** That depends on the question, so I divide them. 100 are for *finding* tricks: the highest rewards on tasks that are normally hard, and episodes whose actions differ most from the usual ones. 100 are for *measuring*, drawn by lot, 50 from the rewarded and 50 from the unrewarded episodes. Only these allow a statement about all. If none of the 50 rewarded ones contains a trick, I know with 95 percent only that the share is below about 6 percent ($3/50$). If 0.06 is too much for the decision, I need more people or a better automatic check. And I never mix the two groups into one percentage.

**Q10 (the value of a cheap simulator). “Our cheap simulator has a correlation of 0.95 with the expensive one. But the shapes that it recommends are bad. How can this be?”** The correlation was measured over all shapes, from terrible to excellent. We, however, only use the best 1 percent. Within this narrow group, almost all of the common variation is gone, and the errors decide. Suppose that the true values have spread 1 and the error has 0.33, which gives a correlation of 0.95. If the shapes in the top group differ truly by only 0.3, then the error is larger than the difference, and the correlation there is $0.3/\sqrt{0.3^2+0.33^2}=0.67$. (This assumes that the errors in the group are as large as elsewhere. The selection by the cheap result makes it even worse.) In addition, a search pushes into regions where the cheap simulator is wrong in our favour. So I measure the correlation in the region where I decide, and I always run a few shapes that the cheap one rejects.

**Q11 (rare harm). “After the new filter went live, flags fell by half. The team celebrates. Do you?”** Not yet. There are three stories with the same number. The filter may be blind to something. The harmful requests may have become fewer. Or the filter makes fewer false alarms, which would be good. With 950 true and 9,990 false flags per million, halving the flags can happen without losing a single true one, because nine of ten were false. So I look at the second stage: how many were confirmed? I let the old filter run silently along for a week on the same traffic and examine a sample of what only one of the two flagged. And I look at the flags per account, because attackers may have changed their wording.

**Q12 (memory conflict). “The memory says that the user is vegetarian. Today she asks for a recipe for roast beef. What should happen?”** The assistant gives the recipe. The present wish is stronger than a note. Perhaps there are guests. It should not lecture, and it should not delete the note after one request. The memory keeps “asked for a meat recipe on this day” at most as a weak hint. If this happens several times, the certainty of the note sinks below the limit, and at a suitable moment the assistant asks. With an allergy it is different. There the cost of a mistake is so high that the assistant mentions it briefly: “This contains nuts. Is it for somebody else?” So the reaction depends not only on the probability but on the harm $h$, just as in the formula $q>h/(b+h)$.

**Q13 (a missing number). “How much does your environments platform cost per year?”** I say what I need and calculate aloud. 5 million episodes per day, each occupies a room for 240 seconds, so $5\cdot10^6\cdot240/3{,}600=333{,}000$ room-hours per day. At an assumed 5 cents, this is 16,700 dollars per day or 6 million per year. The tokens of the agents are much more: 45 billion per day at 10 dollars per million are 450,000 dollars per day at a selling price. Our own cost is lower, and I would ask for it. Then I add the people: eight engineers cost more than one expects, but still less than the rooms. The result is an order of magnitude. The useful sentence is: the rooms are not what we should save on.

## Exercises

**Exercise 101.1.** An environments platform must sustain 5 million episodes per day with 30 steps each. Environment steps take 2 s and model generation per step takes 6 s on average, with the environment idle during generation. How many live environment instances are needed on average?

*Solution.* Each episode occupies an instance for $30\cdot(2+6)=240$ seconds. All episodes of a day together occupy $5\cdot10^6\cdot240=1.2\cdot10^9$ seconds, and a day has 86,400. So on average $1.2\cdot10^9/86{,}400\approx13{,}900$ instances are alive. Only a quarter of them work at any moment. If an instance can be put to sleep and woken within a small part of the 6 seconds, its memory can serve others in the meantime.

**Exercise 101.2.** In the routing rule “send to the large model if $\hat q_L-\hat q_S>\lambda(c_L-c_S)$”, how would you set $\lambda$ to meet a budget of an average cost of 3 per request with $c_S=1$, $c_L=10$?

*Solution.* If each request runs exactly one model and the share $f$ goes to the large one, the average cost is $(1-f)\cdot1+f\cdot10=1+9f$. From $1+9f\le3$ follows $f\le2/9\approx0.222$. So take a sample of recent requests, estimate the gain $\hat q_L-\hat q_S$ for each, and sort. The limit is the gain that 22 percent exceed, the 78th percentile. The rule says that this limit equals $9\lambda$, so $\lambda$ is the limit divided by 9. If fewer than 22 percent have a positive gain, the budget is not used up, and that is fine. If many have the same gain, one must decide who gets the remaining places. In a cascade the small model runs for *every* request, so the cost is $1+10f$, the share is at most 20 percent, and the extra cost of a decision is 10 instead of 9.

**Exercise 101.3.** A sparse autoencoder with $d=4{,}096$ and expansion 16 is trained on $2\times10^9$ activation vectors stored in bfloat16. Compute the parameter count (encoder and decoder) and the dataset size.

*Solution.* The dictionary has $16\cdot4{,}096=65{,}536$ entries. The encoder is a table with $4{,}096\cdot65{,}536\approx2.68\cdot10^8$ numbers, and the decoder has the same size. Together these are about 537 million, plus a few offsets. Bfloat16 uses 2 bytes, so the data have $2\cdot10^9\cdot4{,}096\cdot2\approx1.64\cdot10^{13}$ bytes, about 16 terabytes.

**Exercise 101.4.** A simulator has a low fidelity costing 1 unit and a high fidelity costing 50 units. The expected information gain about the high-fidelity optimum is 0.02 for a low-fidelity run at the best candidate and 0.5 for a high-fidelity run. Which should run next under the cost-aware rule?

*Solution.* Per unit of cost, the cheap run brings $0.02/1=0.02$ and the expensive one $0.5/50=0.01$. So the cheap one runs next. After it, both numbers must be calculated again. Usually the value of further cheap runs falls, because we soon know the cheap simulator well, but not where it differs from the expensive one.

**Exercise 101.5.** Explain why a probe that decodes "the model is being deceptive" with 95% accuracy from layer 40 activations does not show that the model uses a deception representation.

*Solution.* The probe shows that the information can be read there. It may be reading something that only goes along with deception in these data, for example the same first sentence in all deceptive examples, or their length. And even if it reads deception itself, the model may never use this information. For “uses”, one needs an intervention: erase or strengthen the direction, and the behaviour must change as predicted. In addition, one needs comparisons with labels mixed at random, with other layers, and with deceptive situations of a completely different kind.

### More practice, from easy to hard

**Exercise 101.6.** Explain to a friend the words environment, task, verifier, grader and reward with the example of a driving school.

*Solution.* The car with the practice area is the environment. “Park between these two cars” is a task, together with the position from which it begins. A sensor that beeps when a cone is touched is a verifier, because it checks a fact. The examiner who judges whether the driving was considerate is a grader. The points that the pupil gets are the reward. And if the pupil learns that the examiner never looks in the mirror, he will soon stop using it. This is reward hacking.

**Exercise 101.7.** 100 agents arrive per second, and each occupies a browser for 3 minutes. How many browsers are in use? How much memory do they need at 0.5 gigabytes each?

*Solution.* By Little's law, $100\cdot180=18{,}000$. They need 9,000 gigabytes, or 9 terabytes.

**Exercise 101.8.** A grader has sensitivity 0.9 and specificity 0.8. It lets 45 percent of the episodes pass. How many are really good? What if it lets only 15 percent pass?

*Solution.* $(0.45+0.8-1)/(0.9+0.8-1)=0.25/0.7=0.357$. With 15 percent, the formula gives $-0.05/0.7=-0.07$, which is impossible. Even if everything were bad, 20 percent would pass. So either it is chance in a small sample, or the specificity is not 0.8 for these episodes. Do not simply replace the number by zero. Check the grader.

**Exercise 101.9.** Which kind of check would you use: (a) “Delete the oldest mail.” (b) “Write a friendly refusal.” (c) “Make this program twice as fast.” (d) “Find out why sales fell.”

*Solution.* (a) A look at the mailbox: exactly this mail is missing and all others are there. The second half is easily forgotten. (b) A model with a rubric, checked by people. (c) Tests for correctness and a time measurement, repeated on a quiet machine, with hidden inputs, since otherwise one can store the answers. (d) If the data are invented and we have hidden the cause ourselves, a comparison with the known cause. Otherwise a rubric and experts.

**Exercise 101.10.** Honest work earns a reward of 0.30 on average, and a trick 0.80. At the start, 1 in 1,000 episodes uses the trick. By the simple model of Design 1, after how many updates do half of them use it?

*Solution.* The ratio starts at about 0.001 and is multiplied by $e^{0.5}$ each time. We need $0.001\cdot e^{0.5k}=1$, so $k=\ln(1{,}000)/0.5=13.8$, about 14 updates. If the trick had begun ten times rarer, only $\ln(10)/0.5=4.6$ more updates would be needed. So “very rare” is no protection.

**Exercise 101.11.** In Exercise 101.10, which share of the tricks must a hidden check catch, if a caught trick earns 0? And if a caught trick earns −1?

*Solution.* With 0, we need $0.8(1-c)< 0.3$, so $c>0.625$. With −1 the average is $0.8(1-c)-c$, if we assume that each trick can be caught, and this is less than 0.3 for $0.8-1.8c< 0.3$, so $c>0.28$. A penalty helps when the check seldom errs. But it also strikes honest work that is caught by mistake, and it rewards tricks that the check does not see. So improve the environment too, and do not only punish.

**Exercise 101.12.** For 8 attempts per task, what share of the tasks teaches nothing if the success rate is 0.8? And if it is 0.8 but you use only 4 attempts?

*Solution.* $0.8^8+0.2^8=0.168$. With 4 attempts $0.8^4+0.2^4=0.411$. So with easy tasks, more attempts per task help, or harder tasks.

**Exercise 101.13.** A task's hidden tests fail for a correct solution in 2 percent of the runs. An agent solves the task in 50 percent. What reward rate do you see? How often does the known solution pass 20 times in a row in the entrance examination?

*Solution.* $0.5\cdot0.98=0.49$. The solution passes 20 times with $0.98^{20}=0.67$. So one third of such tasks is found, and two thirds slip through. If 2 percent matter to you, test 150 times, which finds 95 percent of them, or remove the source of chance.

**Exercise 101.14.** All requests to the large model cost 1.2 cents, to the small one 0.2 cents. A good answer is worth 5 cents. The gains of four requests are 0.05, 0.15, 0.25 and 0.40. Which ones go to the large model?

*Solution.* The extra cost of 1 cent must bring at least $1/5=0.20$ good answers. So the third and the fourth. Check the third: the gain of 0.25 is worth 1.25 cents and costs 1.

**Exercise 101.15.** A cascade costs 1 for the small model, 0.5 for the check and 10 for the large one. 20 percent of the requests are sent on. What does it cost? At which share does it become more expensive than always using the large model?

*Solution.* $1+0.5+0.2\cdot10=3.5$. The limit is at $1.5+10p=10$, so $p=0.85$.

**Exercise 101.16.** A router sends each request to the small model with probability 0.8 if it looks easy, and with 0.1 if it looks hard. In the log of the small model, there are 80 easy-looking requests with 76 good answers and 10 hard-looking ones with 4 good answers. The total is 200 requests. Estimate the quality of the small model on all traffic, and compare it with the simple average.

*Solution.* Weighted: $(76/0.8+4/0.1)/200=(95+40)/200=0.675$. The simple average is $80/90=0.889$. (Check of the total: $80/0.8+10/0.1=200$, so there were about 100 of each kind.) The easy ones are right in 95 percent and the hard ones in 40, and half of each gives 67.5.

**Exercise 101.17.** What is the effective sample size of the 90 answers in the last exercise?

*Solution.* The weights are 1.25 for 80 and 10 for 10 of them. Their sum is $100+100=200$, the sum of squares $125+1{,}000=1{,}125$. So $200^2/1{,}125=35.6$. The ten rare ones decide almost everything, and the 4 successes among them are a shaky basis.

**Exercise 101.18.** A filter finds 90 percent of the bad requests and flags 0.5 percent of the good ones. What is the precision if 1 of 100 requests is bad? If 1 of 10,000?

*Solution.* With 1 of 100: $0.009/(0.009+0.00495)=64.5$ percent. With 1 of 10,000: $0.00009/(0.00009+0.0049995)=1.8$ percent. The same filter is a useful judge in one product and only a first hint in another.

**Exercise 101.19.** A model writes 80 tokens per second. The filter needs 40 milliseconds. You may delay the first word by at most 200 milliseconds and want to hold back. How long may the first piece be? How many tokens can be seen at most if you show first, with this piece length?

*Solution.* 160 milliseconds remain for writing, so $0.16\cdot80=12.8$, that is 12 tokens. If one shows first, $12+0.04\cdot80=15.2$, so about 15 tokens.

**Exercise 101.20.** An outage of the filter lasts 5 minutes at 2,000 requests per second. 1 in 5,000 requests is forbidden, and the model refuses 95 percent of them by itself. How many harmful answers go out if the platform fails open? How many honest requests are refused if it fails closed?

*Solution.* $5\cdot60\cdot2{,}000=600{,}000$ requests, of which 120 are forbidden, and 6 get through. If it fails closed, about 599,900 honest requests are refused. Whether six are too many depends on what they are about.

**Exercise 101.21.** Why must a report about groups count accounts and not requests? Give one attack on the rule “at least 25 accounts”.

*Solution.* One very active person could form a group alone, and the report would describe her. An attack: somebody creates 24 accounts and sends requests that would fall into the same group as those of one target person. If the group appears, he knows that she belongs to it. So new accounts should count less, titles must be general, and for a real guarantee one needs noise (Chapter 97).

**Exercise 101.22.** How many bytes do the activations of one layer need for 100 million tokens with 8,192 numbers of 2 bytes? How long does it take to write them with 2 gigabytes per second?

*Solution.* $10^8\cdot8{,}192\cdot2=1.64\cdot10^{12}$ bytes, 1.64 terabytes. This takes 820 seconds, about 14 minutes. One layer is harmless. All 80 would be 131 terabytes and 18 hours.

**Exercise 101.23.** 50 terabytes must be mixed with machines that can hold 200 gigabytes. How many files are needed at least? How much is read in two passes? Why does one take more files in practice?

*Solution.* $50{,}000/200=250$ files, and 100 terabytes are read. The files are filled by chance and do not become equal. If one of them has 210 gigabytes, it does not fit any more. With 300 files, the average is 167, and there is room.

**Exercise 101.24.** Prove for the reservoir with $k=1$ and three items that each is kept with probability $1/3$.

*Solution.* The third item is taken with probability $1/3$. The first one stays if it survives the second item, with probability $1/2$, and the third, with $2/3$. Together $1/2\cdot2/3=1/3$. The second one is taken with $1/2$ and survives the third with $2/3$, which is again $1/3$.

**Exercise 101.25.** The best value so far is 20. A shape has the prediction 18 with spread 2. How large is the expected improvement? (Use $\varphi(1)=0.242$ and $\Phi(-1)=0.159$.)

*Solution.* $z=(18-20)/2=-1$. So $2\cdot(-1\cdot0.159+0.242)=2\cdot0.083=0.17$. Although the expected value lies 2 below the best one, the run is worth something.

**Exercise 101.26.** Two simulators have the correlation 0.8. The expensive one costs 100, the cheap one 1. Divide a budget of 5,000 between them for estimating the average, and compare the variance with using only the expensive one.

*Solution.* The ratio is $\sqrt{0.64/0.36\cdot100}=13.3$. So $n=5{,}000/(100+13.3)=44.1$ and $m=588$. The variance is $0.36/44.1+0.64/588=0.0082+0.0011=0.0093$. With 50 expensive ones it is $1/50=0.02$. So it is a bit more than twice as good.

**Exercise 101.27.** In the audit of the cooling fins, suppose that 0 of 50 rejected shapes had been good. What could you say about the good shapes in the waste?

*Solution.* Not that there are none. With 0 of 50, the share is below about $3/50=6$ percent with 95 percent confidence, so there may be up to about 50 good ones among 850. To exclude more than 1 percent, one would need about 300 runs.

**Exercise 101.28.** A training mixture draws 70 percent texts with 500 tokens, and 30 percent videos with 8,000 tokens. Which share of the tokens is video? With which probabilities must one draw to get 30 percent video tokens?

*Solution.* $0.3\cdot8{,}000=2{,}400$ against $0.7\cdot500=350$, so $2{,}400/2{,}750=87$ percent. For the desired shares, the weights are $0.7/500=0.0014$ and $0.3/8{,}000=0.0000375$. The video gets $0.0000375/0.0014375=2.6$ percent of the draws.

**Exercise 101.29.** Films have 25 pictures per second, and a keyframe comes every 2 seconds. You need one picture per second. How many pictures must be unpacked per needed one, if (a) you unpack the film once from beginning to end, (b) you take only keyframes?

*Solution.* (a) 25. (b) 1, but then you get only one picture every 2 seconds. A mixture: ask whether a picture every 2 seconds is enough for this part of the training. If not, set the keyframes every second when the films are stored again.

**Exercise 101.30.** The teacher solves 60 percent of the tasks. The filter accepts 95 percent of the right and 20 percent of the wrong answers. How many answers must be written for 100,000 accepted ones, and how many of these are wrong?

*Solution.* Accepted are $0.57+0.08=0.65$ of all, so 154,000 answers are needed. Among the accepted ones, $0.08/0.65=12.3$ percent are wrong, about 12,300.

**Exercise 101.31.** In the bell-curve model with $n=50$ samples per round, how much variance remains after 20 rounds if only generated data are used? Where does it settle with 20 percent real data (without the wandering mean)?

*Solution.* $0.98^{20}=0.668$. With $\alpha=0.2$: $0.98\cdot0.2/(1-0.98\cdot0.8)=0.196/0.216=0.907$.

**Exercise 101.32.** For which kinds of notes is this rule wrong: “If a note was not used for a year, delete it”?

*Solution.* For facts that are needed seldom but urgently: an allergy, a birthday, the name of a doctor. Being unused is no sign of being false. Conversely, a note that is used daily may be out of date. So separate three questions: is it still true, is it useful, and how bad would it be if it were missing?

**Exercise 101.33 (hard).** A wrong note harms 9 times as much as a right one helps. The extraction is right in 97 percent of the cases, and the fact changes 0.3 times per year on average. After which time should the assistant stop using the note silently? What if a confirmation by the user makes the note certain?

*Solution.* The limit is $q>9/10$. The note is right if it was extracted correctly *and* has not changed: $0.97\cdot e^{-0.3t}>0.9$. So $t< \ln(0.97/0.9)/0.3=0.25$ years, three months. After a confirmation, the first factor becomes 1, and $t=\ln(1/0.9)/0.3=0.35$ years, a bit more than four months. If the extraction were right in only 89 percent, the note could never be used silently.

**Exercise 101.34 (hard).** A router uses the rule with a fixed $\lambda$. On Monday the traffic consists of easy questions, on Tuesday of hard ones, and the budget holds for both days together. Show that it is better to use the same $\lambda$ on both days than to give each day half of the budget.

*Solution.* Suppose that the two days have different limits, for example Monday 0.05 and Tuesday 0.30. Then on Monday a request with a gain of 0.06 went to the large model, and on Tuesday one with a gain of 0.29 did not. Exchange them. The cost stays the same, and the quality rises by 0.23. This is possible as long as the limits differ and there are requests between them. So in the best solution, both limits are equal, except for ties. Practically, the budget is therefore a bill for a long period, and a slow controller keeps the limit steady. One reason against it: if the machines are fixed, Tuesday may not exceed their number, whatever the monthly bill allows.

**Exercise 101.35 (hard).** You have a surrogate with predictions for 10,000 shapes, on average 5.2. For 100 shapes, chosen at random, you also run the simulator. The differences between simulator and surrogate are 0.4 on average with spread 0.5. The simulator results themselves have the spread 2. Give an estimate of the true average with a 95 percent interval, and compare it with the interval from the 100 runs alone.

*Solution.* Corrected average: $5.2+0.4=5.6$. The uncertainty of the correction is $0.5/\sqrt{100}=0.05$. The average prediction over 10,000 shapes is exact if these are all shapes that we care about. So the interval is $5.6\pm1.96\cdot0.05$, from 5.50 to 5.70. With the runs alone, the half width would be $1.96\cdot2/\sqrt{100}=0.39$, four times as wide. One would need 1,600 runs for the same precision. This is the simplest case of prediction-powered inference, and it works for any surrogate, because the 100 shapes were drawn at random.

**Exercise 101.36 (hard).** Improve the program of Design 8 so that a second user can never read Mira's notes, even if somebody forgets a condition in the search. What would you change?

*Solution.* Do not add a condition `if note.user == user` to each function, because one day it will be missing in one. Instead, let nobody hold the common table. A function `memory_for(user)` checks the login and returns an object that contains only the notes of this user, and the class `Memory` works on this object as before. In the database, the same effect comes from rows that are encrypted with a key per user, or from access rules in the database itself. A test creates two users, writes different cities, and tries each public function of the one with the names of the notes of the other. It must fail or find nothing each time. Deleting an account then also becomes simple: remove the partition and the key.

## Fundamentals and follow-up

### Scaling an infrastructure design

**Fundamentals.** A candidate design raises batch size from 4 to 8. At fixed work per request, by what factor does the number of requests in a full batch change?

**Follow-up.** Design a capacity experiment for batching under latency targets when traffic arrives in bursts.

### Worked solutions

**Fundamentals.** It doubles, from 4 to 8. This does not mean that twice as many requests are answered per second. A batch of 8 usually takes longer than one of 4, and with little traffic one must wait until eight requests have come together at all.

**Follow-up.** I take the arrival times of three real days, one of them with bursts, and play them back to the test system. This keeps the bursts, which an average would hide. The model and the machine stay the same. I vary two settings: the largest batch and the longest time that the first request waits for others. For each pair I record the requests per second that were answered *within* the promised time, the waiting time and the total time divided by short and long requests, and how many were refused during the bursts. Then I raise the speed of the playback step by step until the promise breaks. I choose the operating point some distance before this place, so that a burst and the loss of one machine still fit. Finally, I test the chosen setting on a day that I have not used for choosing.

## Further reading

Ethan Perez et al., "Discovering language model behaviors with model-written evaluations" (2022); Leo Gao, John Schulman and Jacob Hilton, "Scaling laws for reward model overoptimization" (ICML 2023). Isaac Ong et al., "RouteLLM: learning to route LLMs with preference data" (2024), and Lingjiao Chen, Matei Zaharia and James Zou, "FrugalGPT" (2023), on routing and cascades. Alex Tamkin et al., "Clio: privacy-preserving insights into real-world AI use" (Anthropic, 2024). Trenton Bricken et al., "Towards monosemanticity" (Anthropic, 2023), and Adly Templeton et al., "Scaling monosemanticity" (Anthropic, 2024), on sparse dictionary learning at scale; Kevin Meng et al., "Locating and editing factual associations in GPT" (NeurIPS 2022), on causal tracing. Marc Kennedy and Anthony O'Hagan, "Predicting the output from a complex computer code when fast approximations are available" (Biometrika, 2000), on multi-fidelity models; David Ginsbourger, Rodolphe Le Riche and Laurent Carraro on parallel ("kriging believer") acquisition. Ilia Shumailov et al., "AI models collapse when trained on recursively generated data" (Nature, 2024). Chapters 55, 56, 59, 89–95 and 97 contain the methods used here.

**Primary course material (Appendix E).** [D03: StaffML: machine-learning systems interview preparation (paper)](source:D03).

*Added in December 2026.* What was read for this edition, and how far. Links to arXiv lead to the abstract, and each abstract was compared with the sentences of this chapter that use it. The experiments were not repeated. The numbers come from the authors, and most works of 2026 are preprints.

**Environments, graders and reward hacking.** Abstracts: Monte MacDiarmid et al., ["Natural emergent misalignment from reward hacking in production RL"](https://arxiv.org/abs/2511.18397) (2025); Yuntao Gui, ["Coding or cheating? An investigation of frontier coding LLMs"](https://arxiv.org/abs/2611.10404) (2026); Ziqian Zhong et al., ["Hodoscope"](https://arxiv.org/abs/2604.11072) (2026); John Yang et al., ["SWE-smith"](https://arxiv.org/abs/2504.21798) (2025); Yichuan Wang et al., ["ArtRL"](https://arxiv.org/abs/2612.21970) (2026). Good further reading, also seen as abstracts: Ziqian Zhong et al., ["ImpossibleBench"](https://arxiv.org/abs/2510.20270) (2025), where every success is a trick, because the tests contradict the task; Jonathan Gabor et al., ["EvilGenie"](https://arxiv.org/abs/2511.21654) (2025); Pradyumna Shyama Prasad et al., ["BAITBENCH"](https://arxiv.org/abs/2608.30724) (2026); Sheng Lu et al., ["Online environment repair for coding agents"](https://arxiv.org/abs/2611.32037) (2026), which repairs environments during the training; and Yuan Gao et al., ["Nacra"](https://arxiv.org/abs/2612.06559) (2026), an open platform for running environments that separates failures of the machines from failures of the model. Leon Bergen et al., ["Monitoring and discovering reward hacking with internal representations during LLM evaluations"](https://arxiv.org/abs/2609.19101) (2026), connects Designs 1 and 4: it recognizes tricks by the activations.

**Routing.** Abstracts: the [GPT-5 system card](https://arxiv.org/abs/2601.03267) (OpenAI, 2025), only for the description of its router; Ziheng Zou et al., ["CodeRouteBench"](https://arxiv.org/abs/2612.10245) (2026); Ting Zhou et al., ["Who gets the better model?"](https://arxiv.org/abs/2612.18560) (2026); Minghan Wang et al., ["MARS"](https://arxiv.org/abs/2610.23583) (2026). Links for the two works of the first list: [RouteLLM](https://arxiv.org/abs/2406.18665) and [FrugalGPT](https://arxiv.org/abs/2305.05176).

**Safeguards.** Hoagy Cunningham et al., ["Constitutional Classifiers++"](https://arxiv.org/abs/2601.04603) (2026): the abstract was read, and the numbers on the share of escalated traffic, the relative cost and the refusals come from a summary of the full text. Abstracts: János Kramár et al., ["Building production-ready probes for Gemini"](https://arxiv.org/abs/2601.11516) (2026); Alex Tamkin et al., ["Clio"](https://arxiv.org/abs/2412.13678) (2024).

**Interpretability.** Anthropic's report on [engineering challenges](https://www.anthropic.com/research/engineering-challenges-interpretability) (June 2024) was read through a tool that summarizes pages. The words “major headache” are from it. Abstracts: Leo Gao et al., ["Scaling and evaluating sparse autoencoders"](https://arxiv.org/abs/2406.04093) (2024); Adly Templeton et al., ["Scaling monosemanticity"](https://arxiv.org/abs/2605.29358) (2024, on arXiv since 2026); Nikita Koriagin et al., ["Scaling laws for SAE training data"](https://arxiv.org/abs/2611.07756) (2026); Abraham Yeung, ["How small can we go?"](https://arxiv.org/abs/2611.08551) (2026); Jaden Fiotto-Kaufman et al., ["NNsight and NDIF"](https://arxiv.org/abs/2407.14561) (2024).

**Expensive simulators.** Abstracts: Víctor Sabanza-Gil et al., ["Best practices for multi-fidelity Bayesian optimization in materials and molecular research"](https://arxiv.org/abs/2410.00544) (2024); Anastasios Angelopoulos et al., ["Prediction-powered inference"](https://arxiv.org/abs/2301.09633) (2023); as further reading, Jose Pablo Folch et al., ["Combining multi-fidelity modelling and asynchronous batch Bayesian optimization"](https://arxiv.org/abs/2211.06149) (2022). The works of Kennedy and O'Hagan (2000) and of Ginsbourger et al. (2010) were seen only as search extracts. Two works of the first list were not opened for this edition: Bricken et al. (2023) and the article of Shumailov et al. in Nature (2024).

**Multimodal training.** Abstracts: Juntao Zhao et al., ["MegaScale-Data"](https://arxiv.org/abs/2504.09844) (2025), of which the introduction was read too, for the number on audio; Mustafa Shukor et al., ["Scaling laws for native multimodal models"](https://arxiv.org/abs/2504.07951) (2025). Further reading: Haoyuan Wu et al., ["More than seeing"](https://arxiv.org/abs/2610.19443) (2026), on what images add to a language model.

**Synthetic data and distillation.** Abstracts: Yoon Kim and Alexander Rush, ["Sequence-level knowledge distillation"](https://arxiv.org/abs/1606.07947) (2016); Rishabh Agarwal et al., ["On-policy distillation of language models"](https://arxiv.org/abs/2306.13649) (2023); Yifan He et al., ["Why do so few tokens suffice for on-policy distillation?"](https://arxiv.org/abs/2612.40441) (2026); Ilia Shumailov et al., ["The curse of recursion"](https://arxiv.org/abs/2305.17493) (2023), the earlier version of the article in Nature; Matthias Gerstgrasser et al., ["Is model collapse inevitable?"](https://arxiv.org/abs/2404.01413) (2024); Roy Turgeman and coauthor, ["Model collapse is avoidable even as real data vanishes"](https://arxiv.org/abs/2611.00259) (2026); Alex Cloud et al., ["Subliminal learning"](https://arxiv.org/abs/2507.14805) (2025).

**Memory.** Abstracts: Di Wu et al., ["LongMemEval"](https://arxiv.org/abs/2410.10813) (2024); Shen Dong et al., ["Memory injection attacks on LLM agents via query-only interaction"](https://arxiv.org/abs/2503.03704) (2025); Zhimei Chen and coauthor, ["Decomposing the residue of deletion requests in agent memory"](https://arxiv.org/abs/2612.41075) (2026); HuangSheng Gan, ["Recall is not enough"](https://arxiv.org/abs/2612.33143) (2026); further, Tao Yu et al., ["Setting, topic, target, and goal"](https://arxiv.org/abs/2612.10557) (2026), on preferences that hold only in some situations. The help pages of [OpenAI](https://help.openai.com/en/articles/8590148-memory-faq) and [Anthropic](https://support.claude.com/en/articles/11817273) were read in summary on 25 December 2026. Such pages change often.

The questions marked as reported come from PracHub: [agent harness and evaluation](https://prachub.com/interview-questions/design-an-agent-harness-and-evaluation-system) (OpenAI, 2026), [routing and scheduling layer](https://prachub.com/interview-questions/design-an-inference-routing-and-scheduling-layer) (Anthropic, 2025), [training data at each stage](https://prachub.com/interview-questions/how-llm-training-data-is-sourced-labeled-and-quality-checked-at-each-training-stage) (NVIDIA, 2026, for product managers) and [mathematics documents](https://prachub.com/interview-questions/select-high-quality-math-documents-from-crawls) (OpenAI, 2025). We saw them as summaries of the pages. The wording and the answers are ours. Whether these questions were really asked at these companies was not verified.
