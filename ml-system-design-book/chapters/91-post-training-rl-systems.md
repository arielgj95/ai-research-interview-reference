# Post-training and reinforcement-learning systems

A model has read a large part of the internet. We ask it: “How do I reverse a list in Python?” It answers: “How do I reverse a string in Python? How do I sort a list in Python?” On the internet, such a question often stands in a list of questions, so this is a good continuation of the text. It is not a helpful answer.

**Post-training** turns such a text predictor into an assistant. It shows the model good answers, lets it practise, grades the attempts, and changes the weights so that better answers become more likely. This chapter first explains the learning signals with small numbers, because every design decision depends on them. Then it builds the machinery: thousands of accelerators that write answers, programs that grade them, and one learner that must never wait. In the end we look at what goes wrong, above all when the model finds a way to get a good grade without a good answer. Chapters 29, 35 and 36 derive the algorithms in full.

## The post-training pipeline

A typical path from the raw model to a product has several stages, shown in Figure 91.1.

First comes **supervised fine-tuning** (SFT): the model learns from written example answers. Then comes **preference training**: it learns from comparisons, “answer A is better than answer B”. Then **reinforcement learning** (RL): it writes answers itself and gets a reward. For mathematics and programs a computer can check the result, and for tasks with tools an environment shows whether the goal was reached. **Safety training** runs through all stages. After each stage, tests decide whether the new model goes on.

![Figure 91.1. A post-training pipeline. Data from human annotators, AI feedback, verifiers and environments feeds successive training stages; each candidate passes evaluation gates; production feedback, governed for privacy, informs the next iteration.](../diagrams/sd-post-training.svg)

Why this order? RL can only strengthen what the model sometimes does. If it solves a task in 0 of 1,000 attempts, there is no success to reward. SFT moves the model into a region where good answers occur. In the same way, post-training cannot create an ability for which the raw model has no basis. A simple test tells the two cases apart. If the model solves a task in 1 of 64 attempts, the ability is there but rarely used, and RL can help. If it never does, the model needs better pretraining, tools, or easier tasks first.

The use of the product shows new weaknesses, and these become new training data. This circle is valuable and has two dangers. If the model learns from its own answers again and again, its style becomes narrow. And if a question is used for training, it can no longer be used for testing. So decide for each new example, once and for ever, on which side it belongs.

## Supervised fine-tuning data

### What the loss does

An example consists of a prompt and an answer. The model reads both. For each token of the *answer* it is asked: how probable was this token for you? The loss is the average of the negative logarithms. Suppose that the answer has three tokens, and the model gives them the probabilities 0.5, 0.25 and 0.8. The three values are $-\ln0.5=0.69$, $-\ln0.25=1.39$ and $-\ln0.8=0.22$, and the loss is 0.77. Training raises the probability of the second token most, because its gradient is the largest.

The tokens of the prompt are left out of the average. This is called **masking**. We do not want to teach the model to write questions like a user. In a conversation with several turns, all answers of the assistant count, and all messages of the user are masked.

One detail causes many silent errors. A conversation is turned into one text with special marks for the roles, the **chat template**. If training uses other marks than the product, the model has learned to answer to something that never comes. So use the same code for both, and compare the token sequences of some conversations.

### Which examples

The learning rate is small, and the number of examples is small too, compared with pretraining. A set of 10 billion tokens for a model with 70 billion weights needs about $6\cdot7\cdot10^{10}\cdot10^{10}=4.2\cdot10^{21}$ operations: 2 per weight and token for the forward pass and 4 for the backward pass. A large pretraining run with 100 billion weights and 2 trillion tokens needs $1.2\cdot10^{24}$. So this SFT costs only 0.35 percent of it. What is scarce is good data and not computing time.

Good examples are correct, varied, and written in the desired style. They come from experts, from stronger models, from the best of many attempts of the model itself, or from existing collections. Taking many attempts and keeping only those that pass a check is called **rejection sampling**. All sources are filtered. Copies are removed, and everything that resembles a test question is taken out.

The mixture must be chosen on purpose. Suppose that we have 50,000 excellent answers by people and 5 million generated ones. If we draw at random, only 1 percent of the training comes from people. If we want 20 percent, each human example must be seen about 25 times as often relative to the others. This is allowed, but watch the test loss on held-out human examples: if it rises, the model learns them by heart.

A useful kind of example is a correction: question, wrong attempt, criticism, and corrected answer. It teaches the model to recover. For agents this is essential, because their first attempt often fails.

Too many passes over a small set have typical signs: every answer begins in the same way, the style becomes stiff, and other abilities get worse. So test two things, the new behaviour and the old abilities. More SFT is not the answer to every weakness. When the model can imitate the examples, further passes only teach it these examples more exactly.

The examples must also teach the model to stop. The end of an answer is a token like any other, and it must be part of the loss. If a program cuts it off by mistake, the model never learns to stop. In production it then writes until it reaches the limit, and in RL each such answer costs the maximum.

**Conflicts between sources.** Suppose that the SFT answers are short and the raters later prefer long ones. The second stage undoes the first. Write down one order of importance for all sources: first the hard rules, then correctness, then the wishes of the user, then style. Where users really differ, do not train an average. Train the model to follow an instruction such as “answer briefly”. Then the user decides, and not the weights.

## Preference data

It is hard to write the perfect answer and much easier to say which of two answers is better. This is the idea of preference data. An entry contains a prompt, two answers and a choice.

**Which pairs?** If one answer is excellent and the other nonsense, the choice teaches little. If even experts cannot decide, the choice is noise. The useful pairs lie between. They should also come from the *current* model. A comparison of two answers that this model would never write does not tell it what to do better.

**What it costs.** If one careful comparison takes 30 seconds, a person makes 120 per hour, and one million comparisons need 8,333 hours. So people label the cases in which it matters most, for example those where automatic judges disagree. This is **active selection**. The rest is labelled by a model that follows written principles. If the principles are a fixed public list, the method is called **constitutional AI** (Bai et al., 2022). In its first part, the model criticizes and corrects its own answers by these principles, and learns from the corrections. In its second part, it compares answers by the same principles, and the comparisons replace human labels. Such AI feedback must be checked against human labels on a sample.

**What people reward.** People like longer answers, confident answers, and answers that agree with them. If the data contain these habits, the model learns them. The last one is called **sycophancy**: the user claims something wrong, and the model says “You are right”. So the instructions for the raters must name these cases. Correctness comes before style. And some pairs are made on purpose, with a short right answer against a long one that is no better.

If two careful raters disagree, do not simply force a decision. For a question of fact, look it up. For a question of taste, the disagreement itself is information.

**Clicks are not preferences.** A thumb down in the product can mean a wrong fact, a slow answer, or a bad mood. Only few users click at all. Such signals show *where* to look. Before training, somebody must look at the cases.

**Feedback from a model of the same family** has one more danger. If the judge has the same wrong belief as the model that it judges, the mistake is confirmed in each round. So use judges from different families, programs where possible, and people as the final reference.

## Reward models and verifiers

### A reward model by hand

A **reward model** turns preferences into a number for each answer. It gives the scores $r_w$ to the better and $r_l$ to the worse answer, and it is trained so that the better one gets the higher score. The Bradley–Terry model says how the difference becomes a probability:

```math
P(\text{better one is preferred})=\sigma(r_w-r_l)=\frac1{1+e^{-(r_w-r_l)}}.
```

If the difference is 1, this is 0.73, and the loss is $-\ln0.73=0.31$. If the order is wrong, with a difference of $-1$, the probability is 0.27 and the loss 1.31. Training widens the difference where it is too small.

Only differences matter. If we add 5 to all scores for the same prompt, nothing changes. So a score of 7 means nothing by itself, and scores for different prompts cannot be compared. In RL the size of the numbers does matter, because it determines the size of the update. So the scores are usually brought to a common scale before they are used.

How good is a reward model? On new pairs it often agrees with people in only 65 to 75 percent of the cases, because people disagree too. But this number is not the real test. The model was trained on the answers of the old policy. During RL the policy changes and writes answers that the reward model has never seen. There it can be badly wrong, and the policy will find exactly these places.

### Too much optimization

Take a policy and ask it for $N$ answers. A reward model chooses the best. For $N=1$ there is no pressure. For large $N$ the pressure is strong. What happens to the *true* quality?

In our laboratory each answer has a true quality and a second property that the reward model likes by mistake, for example length. A little length does no harm, and much of it does. The results:

| Best of | Score of the reward model | True quality |
|---|---|---|
| 1 | 0.02 | −0.18 |
| 16 | 3.21 | 0.58 |
| 256 | 5.10 | 0.65 |
| 4,096 | 6.53 | 0.48 |

The score rises all the time. The true quality rises first and then falls. At the beginning, a higher score usually means a better answer. At the end, the best scores belong to answers that exploit the mistake. Gao et al. (2023) measured this for real reward models and called it **overoptimization**. Larger reward models and averages of several models delay it, and none prevents it. So training needs a second measurement that is never used as a reward. When the first rises and the second falls, stop.

### Verifiers

For some tasks a program can decide. Does the code pass the tests? Is the number right? Has the agent reached the goal? Such a **verifier** has no taste that can be exploited, and this is why RL for reasoning uses it. It still has holes. A test suite that checks three inputs accepts a program that contains just these three answers. A program that reads the final answer may accept “12 or 13”. And the right final number does not prove that the reasoning was right.

A verifier says only “right” or “wrong” at the end. A long solution can fail because of one step. A **process reward model** gives a grade to each step. The signal is denser, but the labels are expensive and less reliable.

**Partial rewards** are another way to a denser signal, and a dangerous one. Suppose that an agent gets a point each time it opens the right file. It can open and close the file a hundred times. There is a safe form. Give each state a value $\Phi$, for example the number of tests that pass, and reward only the *change* $\Phi(\text{after})-\Phi(\text{before})$. If the number of passing tests goes 0, 2, 1, 2, 5, the rewards are $+2,-1,+1,+3$, together 5. All steps between cancel, and only the last value minus the first remains. Walking in a circle brings nothing. (With a discount factor $\gamma$, the reward is $\gamma\Phi(\text{after})-\Phi(\text{before})$. Ng, Harada and Russell proved in 1999 that this does not change which policy is best.)

For tasks without a program there is a middle way: a **rubric** for each question. For a medical question it may contain “mentions that chest pain needs a doctor at once” and “asks about other medicines”. A judge model answers each point with yes or no, and the reward is the weighted share of the points. Gunjal et al. (2025) use such rubrics as rewards and report better results than with a single grade from a judge. The judge can still be deceived, but each point can be checked by a person.

**When something must never happen**, a sum is dangerous. If helpfulness brings $+10$ and a serious violation costs $-9$, the total is still positive, and the model learns that the violation pays. So use a rule instead: a violation makes the whole reward zero or negative, whatever else is good.

The general advice: a program where possible, a learned grade where necessary, and always one judge that the training never sees.

## The learning signals, step by step

### Direct preference optimization

**DPO** learns from pairs without a separate reward model. It compares the current model $\pi$ with a frozen copy from the start, the reference. For the better answer $y_w$ we measure how much more probable it has become, $\Delta_w=\ln\pi(y_w)-\ln\pi_{\text{ref}}(y_w)$, and the same for the worse answer, $\Delta_l$. The loss is

```math
L=-\ln\sigma\big(\beta(\Delta_w-\Delta_l)\big).
```

Suppose that $\Delta_w=2$, $\Delta_l=-1$ and $\beta=0.1$. Then the argument is $0.3$, and the loss is 0.55. At the start both differences are 0 and the loss is $\ln2=0.69$. The loss falls if the better answer gains more than the worse one.

One observation surprises many people: the probability of the *better* answer can fall too, as long as the worse one falls more. So watch both separately.

Where does this loss come from? Imagine that we knew a reward $r(y)$ and wanted a policy with a high reward that stays close to the reference. We maximize the average reward minus $\beta$ times the distance to the reference. The solution is $\pi^{\text{best}}(y)=\pi_{\text{ref}}(y)e^{r(y)/\beta}/Z$, where $Z$ makes the sum 1. To see this, write $r(y)=\beta\ln\big(Z\pi^{\text{best}}(y)/\pi_{\text{ref}}(y)\big)$ and insert it into the goal. What remains is $\beta\ln Z$ minus $\beta$ times the distance between $\pi$ and $\pi^{\text{best}}$. This is largest when the distance is zero. For example, let two answers have the reference probabilities 0.5 and 0.5, the rewards 1 and 0, and $\beta=1$. Then the best policy gives them $e/(e+1)=0.73$ and 0.27. Now solve the formula for the reward: $r(y)=\beta\ln(\pi^{\text{best}}(y)/\pi_{\text{ref}}(y))+\beta\ln Z$. In a difference of two rewards, $Z$ cancels, and we get $r_w-r_l=\beta(\Delta_w-\Delta_l)$. Put this into the Bradley–Terry formula, and we have the DPO loss. So the policy itself plays the part of the reward model.

In practice, compute the loss as $\ln(1+e^{-z})$ with a stable function, because $\sigma(z)$ can be rounded to zero. Keep the two answers of a pair in the same batch, and put pairs of similar length together to save padding. And remember that $\ln\pi(y)$ is a sum over tokens, so long answers have larger changes. Compare the lengths before and after training. Three relatives of DPO each change one choice (Chapter 36). **IPO** (Azar et al., 2023) replaces the logarithm by a square, $(\Delta_w-\Delta_l-m)^2$ with a target $m$. DPO always gains a little more when the difference grows, even for a wrong label. IPO pulls the difference back when it is larger than $m$. **KTO** (Ethayarajh et al., 2024) needs no pairs. A single answer with the label “good” or “bad” is enough, which fits the thumbs of a product. **SimPO** (Meng et al., 2024) works without the reference and uses the average logarithm per token. If the better answer has 10 tokens with the sum $-20$ and the worse 20 tokens with $-30$, the better one is ahead in the sum, but only because it is shorter. The averages are $-2.0$ and $-1.5$. Per token the model still prefers the worse answer, so training has work to do.

DPO is simple. There is no generation during training, no reward model and no second network, and the values of the reference can be computed once in advance. Its limit is that it only knows the answers in the data. It cannot discover a new solution.

### Policy gradients and the group as a baseline

In RL the model writes an answer $y$ and gets a reward $R$. The basic rule is: change the weights so that $\ln\pi(y)$ grows in proportion to the reward (Chapter 29). If all rewards are positive, everything becomes more likely, which makes no sense. So we subtract a baseline and ask whether the answer was *better than usual*. The result is called the **advantage**.

**GRPO** takes the baseline from a group. The model writes $G$ answers to the same prompt, and the mean reward of the group is subtracted. Take four answers with the rewards 1, 0, 0 and 1. The mean is 0.5 and the standard deviation is 0.5. The advantages are $(1-0.5)/0.5=1$, then $-1$, $-1$ and $1$. Right answers become more likely, and wrong ones less. If all four are right, all advantages are 0. The prompt teaches nothing, although it cost four answers. We will come back to these costs.

**PPO** learns the baseline with a second network, the **critic**. After each token it guesses the final reward. Suppose that an answer has three tokens, the critic guesses 0.5, 0.6 and 0.7, and the reward at the end is 1. The surprises are $0.6-0.5=0.1$, $0.7-0.6=0.1$ and $1-0.7=0.3$. The advantage of a token is its own surprise plus the later ones, each multiplied by a factor $\lambda$ per step. With $\lambda=0.95$ we get 0.30 for the last token, $0.1+0.95\cdot0.30=0.385$ for the second, and $0.1+0.95\cdot0.385=0.466$ for the first. This is **generalized advantage estimation**. With $\lambda=0$ we trust the critic completely, and with $\lambda=1$ only the final reward counts.

So PPO can need four models at the same time: the policy, the reference, the reward model and the critic. Only the policy and the critic are trained. If the critic shares its lower layers with the policy, memory is saved, but the two goals disturb each other. GRPO needs no critic and pays with several answers per prompt.

### Small steps

A batch of answers is expensive. So one would like to use it for several updates. But after the first update the model has changed, and the answers are no longer its own. The **ratio** tells how much:

```math
\rho=\frac{\pi_{\text{new}}(\text{token})}{\pi_{\text{old}}(\text{token})}.
```

If the old model gave a token the probability 0.20 and the new one gives 0.26, the ratio is 1.3. PPO and GRPO limit its effect. With a limit of $\varepsilon=0.2$ they use $\min(\rho A,\ \mathrm{clip}(\rho,0.8,1.2)A)$, where $A$ is the advantage. For $A=1$ and $\rho=1.3$ this is $\min(1.3,1.2)=1.2$. This is a constant, so its gradient is zero: the token has already become likely enough, and this batch pushes no further. For $A=-1$ and $\rho=1.3$ it is $\min(-1.3,-1.2)=-1.3$, and the gradient still works: a bad token that has become *more* likely must be pushed back.

A second brake is a penalty for the distance to the reference model. The distance is the **KL divergence**, the average of $\ln\pi(\text{token})-\ln\pi_{\text{ref}}(\text{token})$ over the tokens that the model writes. Measure it for each domain separately. An average over all prompts can be small while the model has changed completely for programming.

### The model loses variety

Every update makes good answers more frequent and all others rarer. In the end the model may write nearly the same answer each time. This is called **mode collapse**. A simple measure is the **entropy**, the average of $-\ln p$ over the possible tokens. For four tokens with probability 0.25 each, it is $\ln4=1.39$. For 0.97, 0.01, 0.01 and 0.01, it is only 0.17.

A small entropy is not always bad. For “What is $17\cdot24$?” we want one answer. But in RL, variety is the source of progress. If all eight answers to a hard question are the same, the group teaches nothing, and a better way is never found. So watch the entropy, the number of different answers per group, and the success with many attempts. If the success with one attempt rises while the success with 64 falls, the model has become surer and not abler. Counter-measures are a small bonus for entropy, smaller steps, a stronger KL penalty, and new prompts.

There is a second loss, **forgetting**. A model that was trained for weeks on mathematics can become worse at translation. Mix some general examples into the training, limit the KL in each domain, and test all abilities and not only the trained one (Chapter 58).

### Which method when?

| Method | Needs | Good for | Weak point |
|---|---|---|---|
| SFT | Good answers | Format, first ability | Only imitates |
| DPO | Pairs with a choice | Style, helpfulness | Knows only the given answers |
| Best-of-$`N`$, then SFT | A grader | Simple improvement | Becomes narrow after several rounds |
| RL with a verifier | A program that checks, many machines | Mathematics, code, agents | Expensive, exploits every hole |
| RL with a reward model | Pairs, careful supervision | Open answers | Overoptimization |
| Distillation (below) | A better model | Cheap transfer | Limited by the teacher |

The third row deserves an example. Suppose that a model solves a task in 2 percent of the attempts. With 64 attempts, at least one succeeds with probability $1-0.98^{64}=0.73$. If a verifier picks the right one, we have a good training example. SFT on such examples moves the success of 64 attempts into the first attempt. This is called **distillation of search**, or expert iteration when it is repeated. If a model is much better with 64 attempts than with one, the ability exists, and this kind of training is promising. If it fails even with 64, look at the pretraining and the difficulty of the task.

The methods are combined. A common path is SFT, then RL with verifiers for reasoning, then preference training for style, with safety in every stage.

## The architecture of reinforcement-learning training

### Two kinds of work

RL repeats two steps. The model writes answers, which are called **rollouts**, and then the weights are changed. The two steps need machines in very different ways. Writing is inference: token after token, limited by the speed of the memory, with answers of very different lengths (Chapter 89). Learning is a training job: many accelerators compute one gradient together and wait for each other (Chapter 75). For reasoning models, writing takes most of the time.

So the system has separate parts, shown in Figure 91.2. **Rollout workers** run an inference engine with recent weights. **Environments** execute what the model wants to do, such as running a program or opening a page. **Reward services** grade the result. A **queue** stores the finished answers with all their data. The **learner** takes batches from the queue and changes the weights. **Weight publication** brings the new weights back to the workers.

![Figure 91.2. Reinforcement-learning training for language models. Rollout workers generate trajectories with recent policy weights, environments execute actions, reward services score outcomes, and the learner consumes batches and publishes new weights. Every trajectory records the policy, environment and grader versions that produced it.](../diagrams/sd-rl-architecture.svg)

There are two ways to place them. In a **colocated** design, the same accelerators first write and then learn. No accelerator belongs to one part only, but the memory must be cleared and the weights moved between two arrangements at each change. In a **separated** design, there is one pool for writing and one for learning. Both work at the same time, and each can have its own size. But the answers are then a little old when they are used.

### One question through the whole system

We follow a single prompt: “What is $17\cdot24$?”

The learner has just published version 41 of the weights. A worker with this version takes the prompt and writes four answers. For each token it stores three things: the identifier of the token, the logarithm of its probability, and the version 41. Three answers end after about 100 tokens with 408, 398 and 418. The fourth takes a long way and ends after 900 tokens with 408.

The verifier compares the final numbers with the right result, 408. The rewards are 1, 0, 0 and 1. The mean is 0.5, the standard deviation 0.5, and the advantages are $1,-1,-1,1$.

Meanwhile the learner has reached version 42. It reads the group and calculates the probability of each stored token again with its own weights. One token of the first answer had 0.20 in the worker and has 0.26 now. The ratio is 1.3. Because the advantage is positive and 1.3 is above the limit of 1.2, this token gives no gradient. Another token went from 0.50 to 0.55. Its ratio is 1.1, and it is strengthened. When all groups of the batch are processed, the learner makes one update and publishes version 43.

Now suppose that we had been impatient and had thrown away the fourth answer because it was slow. The rewards would be 1, 0 and 0, with mean 0.33 and standard deviation 0.47. The advantages would be $1.41,-0.71,-0.71$. Even the answers that finished in time get other values. And the long way to the solution, which was right, is never rewarded. If this happens in many groups, the model learns to think less. So a slow answer must be continued later, or it must count as a failure by a rule that is known and the same for all. It must not simply vanish.

Three practical points are hidden in this story. First, store the *identifiers* of the tokens and not only the text. If the text is cut into tokens again, the pieces can be different, and the probabilities belong to nothing. Second, in a task with tools, part of the text comes from the tool and not from the model. These tokens must be masked, because the model must not be rewarded for words that it did not choose. Third, if anything changes between storing and learning, such as the temperature or the chat template, the ratio is wrong. We return to this below.

### How many workers?

The learner uses $B$ prompts per update, with $G$ answers each, of average length $\bar L$ tokens. If an update takes $t$ seconds, the workers must deliver $BG\bar L/t$ tokens per second. With 512 prompts, 16 answers, 8,000 tokens and 60 seconds, this is 1.09 million. If only 80 percent of the generated tokens end up in a usable group, the workers must write $1.09/0.8=1.37$ million per second. A machine that writes 3,000 tokens per second would be needed 364 times for the first number and 455 times for the second.

Count complete *groups* and not only tokens. If each answer is lost with probability 1 percent, a group of 16 is complete with probability $0.99^{16}=0.85$. And repeat the calculation during training. When the model learns to think longer, the answers can grow from 2,000 to 8,000 tokens, and four times as many workers are needed.

Workers use all the methods of Chapter 89. One is especially useful here: the $G$ answers to a prompt share the prompt, so it is processed once. Many teams also run the workers with rounded weights, for example with 8 bits, to save money. The model that writes is then not exactly the model that learns, and we must check how far they are apart.

### What must fit into memory?

How much memory does training a model with 100 billion weights need? At two bytes per weight, the model itself has 200 GB. Training needs also the gradient, 200 GB, and two running averages of the Adam optimizer with four bytes each, 800 GB. Together this is 1.2 TB. PPO has two trained models, the policy and the critic, so 2.4 TB. The reference and the reward model are only read, 200 GB each. The sum is 2.8 TB. With 80 GB per accelerator, at least 35 accelerators are needed only to hold it, without the activations and without any worker.

This explains several habits. GRPO needs no critic and saves 1.2 TB. The probabilities of the reference are calculated once for each answer and stored, so the reference need not stay in memory. The reward model can be smaller, or it runs on its own machines. And with LoRA, the gradient and the optimizer exist only for the thin matrices.

### Environments

For an agent, an environment is a small closed computer with files and programs. A run of 100 steps can take minutes, and it needs ordinary processors, memory and disks more than accelerators. The environments must be separated from each other and from the grader. They must start from a stored state, so that several attempts begin in the same way. And they fail: a program hangs, or a page does not load. Such a failure must be marked as a failure of the *system*. If it gets reward 0, the model is punished for a broken machine. With many such cases it learns to avoid the tools that break often.

Store the version of the environment and of the grader with each run. If the grader is later found to be wrong, the stored answers can be graded again. This works only if the outside world is part of the stored state.

## Generation schedules: synchronous, asynchronous and partial rollouts

### Why the longest answer decides

The number of workers above was calculated from averages. The real time depends on the order of the work, and above all on the longest answer.

Suppose that a step needs $n$ answers with the lengths $L_1,\dots,L_n$. The machines write $M$ answers at the same time, each with $r$ tokens per second. When one ends, its place is taken by the next. Two simple facts limit the time. All the work together must be done: this takes at least $\sum_iL_i/(Mr)$. And the longest answer must be written token by token: this takes $\max_iL_i/r$, however many machines we have. So

```math
T_{\text{gen}}\ge\max\Big(\frac{\sum_iL_i}{Mr},\ \frac{\max_iL_i}{r}\Big).
```

A small example: four answers with 100, 100, 100 and 900 tokens, four places, 10 tokens per second each. The work is $1200/40=30$ seconds. But the long answer needs 90 seconds, and three places stand empty for 80 seconds.

How long is the longest of many? Lengths of reasoning texts are very uneven. A common model is that the *logarithm* of the length is normally distributed. With the median $m$ and the spread $\sigma$, a length is $me^{\sigma z}$, where $z$ is a standard normal number. The probability that $z$ is larger than some positive $a$ is at most $e^{-a^2/2}$. Among $n$ answers we expect at most $ne^{-a^2/2}$ such cases. This becomes 1 for $a=\sqrt{2\ln n}$. So the largest $z$ is roughly this value, a little less in practice. For $n=8192$ it is 4.2, and with $\sigma=0.8$ the longest answer is about $e^{3.4}\approx30$ times the median. With a median of 4,000 tokens this would be about 119,000 tokens. Normally there is a limit, for example 32,768. Then about 35 of the 8,192 answers reach the limit, and *some* answer reaches it in practically every step.

### Three schedules

**Synchronous.** All answers are written with the same weights, then the learner works, then the next round begins. This is easy to understand, and all answers come from the same policy. But the time per step is $T_{\text{gen}}+t_L$, where $t_L$ is the time of the learner, and most machines wait.

**Asynchronous.** The workers never stop. When an answer is finished, they begin the next one with the newest weights they have. The learner takes a batch as soon as enough answers are ready. In the long run a step takes $\max(\sum_iL_i/(Mr),t_L)$. The longest answer no longer matters for the time. The price is **policy lag**: an answer was begun with older weights. And the lag is not the same for all. With an update every 120 seconds, an answer of 4,000 tokens at 30 tokens per second takes 133 seconds and spans about one update. An answer of 32,768 tokens takes 1,092 seconds and spans nine. If we throw away everything that is older than four versions, we throw away exactly the long answers. This is the same mistake as the impatient deadline above. So the limit belongs at the *beginning*: no worker may start an answer with weights that are too old. Whatever was started is finished and used.

**Partial rollouts.** All answers are stopped after $c$ tokens per round. The finished ones are graded, and the others go on in the next round with new weights. No round is longer than about $\max(\sum_i\min(L_i,c)/(Mr),c/r)$. But a long answer is then written by several versions of the model. This is allowed if the probability of each token is stored when it is written.

The laboratory compares them for 512 prompts with 16 answers each, a median of 4,000 tokens, $\sigma=0.8$, at most 32,768 tokens, 16,384 places with 30 tokens per second, and a learner step of 120 seconds.

```python
import numpy as np, heapq

# Lab 91.A: how long a generation phase takes on a pool of slots, and how idle it leaves them.
r91a_rng = np.random.default_rng(9101)
R91A_SLOTS = 16384                   # concurrent sequences the rollout fleet can decode
R91A_RATE = 30.0                     # tokens per second per sequence
R91A_N = 512*16                      # prompts x samples per learner step
R91A_T_LEARN = 120.0                 # learner seconds per step

def r91a_lengths(n, rng, median=4000, sigma=0.8, cap=32768):
    return np.minimum(rng.lognormal(np.log(median), sigma, n), cap)

def r91a_makespan(lengths, slots, cap=None):
    """List-schedule sequences on slots in arrival order; with cap, stop each at cap tokens this round."""
    work = np.minimum(lengths, cap) if cap is not None else lengths
    heap = [0.0]*slots
    for w in work:
        t = heapq.heappop(heap); heapq.heappush(heap, t + w/R91A_RATE)
    return max(heap), work.sum()/R91A_RATE

r91a_L = r91a_lengths(R91A_N, r91a_rng)
r91a_span, r91a_busy = r91a_makespan(r91a_L, R91A_SLOTS)
print(f"mean length {r91a_L.mean():.0f}, max {r91a_L.max():.0f}; makespan {r91a_span:.0f} s, "
      f"lower bound total/slots {r91a_busy/R91A_SLOTS:.0f} s, longest alone {r91a_L.max()/R91A_RATE:.0f} s")
r91a_sync_wall = r91a_span + R91A_T_LEARN
print(f"synchronous (alternating): step {r91a_sync_wall:.0f} s, rollout utilization {r91a_busy/(R91A_SLOTS*r91a_sync_wall):.2f}, "
      f"learner utilization {R91A_T_LEARN/r91a_sync_wall:.2f}")
# Asynchronous with a bounded lag: generation never waits for the learner, the learner waits only if generation is slower.
r91a_gen_time = r91a_busy/R91A_SLOTS                     # steady-state seconds of generation per batch
r91a_async_step = max(r91a_gen_time, R91A_T_LEARN)
print(f"asynchronous: step {r91a_async_step:.0f} s (generation {r91a_gen_time:.0f} s per batch), "
      f"rollout utilization {r91a_gen_time/r91a_async_step:.2f}, learner utilization {R91A_T_LEARN/r91a_async_step:.2f}")
# Partial rollouts: each round decodes at most `cap` tokens per sequence and carries the rest over.
for r91a_cap in (8192, 4096, 2048):
    r91a_span_c, r91a_busy_c = r91a_makespan(r91a_L, R91A_SLOTS, cap=r91a_cap)
    r91a_frac = np.mean(r91a_L > r91a_cap)
    print(f"partial rollouts, cap {r91a_cap:5d}: round {r91a_span_c:4.0f} s, {100*r91a_frac:4.1f}% of sequences span rounds")

# Importance weights of a stale sequence: log w ~ N(-v/2, v) with v = L * s^2 * lag gives ESS/n = exp(-v).
for r91a_v in (0.1, 0.5, 1.0, 2.0):
    r91a_w = np.exp(r91a_rng.normal(-r91a_v/2, np.sqrt(r91a_v), 200_000))
    r91a_ess = r91a_w.sum()**2/np.sum(r91a_w**2)/r91a_w.size
    print(f"Var(log w) = {r91a_v:3.1f}: ESS/n {r91a_ess:.3f} (exp(-v) = {np.exp(-r91a_v):.3f})")
```

By its average speed, the pool could write the batch in 91 seconds. The synchronous step takes 1,212 seconds: 1,092 for the longest answer and 120 for the learner. Only 7 percent of the writing capacity is used. The asynchronous step takes 120 seconds and uses 76 percent. This is a gain of ten times by the order of the work alone. With partial rollouts of 4,096 tokens, a round takes 137 seconds, and 48 percent of the answers extend over more than one round. In a real engine the speed per answer also depends on the number of answers that are written together. This changes the numbers and not the conclusion.

## Learning from slightly old answers

### The weight of an old answer

The answers come from an older policy, which we call $\mu$. We want to know how good the new policy $\pi$ is. An answer that $\pi$ would write twice as often should count twice. So each answer gets the **importance weight** $w=\pi(y)/\mu(y)$. An example with two answers: $\mu$ writes A and B with probability 0.5 each, and $\pi$ with 0.8 and 0.2. A has reward 1 and B has reward 0. From $\mu$ we see the average reward 0.5. With the weights $1.6$ and $0.4$ we get $0.5\cdot1.6\cdot1+0.5\cdot0.4\cdot0=0.8$. This is exactly the reward of $\pi$.

The average weight is always 1, because $\sum_y\mu(y)\pi(y)/\mu(y)=\sum_y\pi(y)=1$. Keep this in mind. It will explain why a popular alarm does not work. One condition is necessary: $\mu$ must be able to write everything that $\pi$ writes. If the workers use top-$`p`$ sampling and cut off rare tokens, this is violated.

### Why this fails for long answers

The weight of an answer is the product of the ratios of all its tokens. Suppose that each ratio is 1.1. For 10 tokens the product is 2.6, and for 100 tokens it is 13,781. A few answers get enormous weights and all others almost none.

We can calculate how much of the batch is still useful. Suppose that the logarithm of each token's ratio varies with the variance $s^2$, independently of the others. For $L$ tokens the variance of $\ln w$ is $v=Ls^2$. If $\ln w$ is normally distributed and the average of $w$ is 1, its mean must be $-v/2$, because the average of $e^x$ is $e^{\text{mean}+\text{variance}/2}$. The logarithm of $w^2$ has the mean $-v$ and the variance $4v$, so the average of $w^2$ is $e^{-v+2v}=e^{v}$. The **effective sample size** says how many equally weighted answers would be worth as much:

```math
\frac{\mathrm{ESS}}{n}=\frac{(\text{average of }w)^2}{\text{average of }w^2}=e^{-v}.
```

With $s=0.02$ per token, an answer of 1,000 tokens has $v=0.4$, and 67 percent of the batch is left. With 4,000 tokens it is 20 percent, and with 8,000 tokens 4 percent. If the policy is $k$ versions older and each version adds an independent change of this size, $v$ is $k$ times as large. The last lines of the laboratory above confirm the formula: 0.609 against 0.607 for $v=0.5$, and 0.135 against 0.135 for $v=2$.

### What is done instead

**One weight per token.** Each token gets only its own ratio. This is stable, but it is not exact. Suppose that the first word had the probability 0.5 and now has 0.8, and the second word after it 0.5 and now 0.6. A correct weight for the second word must include that its beginning has become more likely: $1.6\cdot1.2=1.92$. The weight per token is only 1.2. So token weights correct the choice at each point and not the question which points are reached at all. The error grows with the length and with the distance between the policies.

**A limit for the weight.** All weights above some value, for example 2, are cut to this value. The variance is then bounded, and the result has a small error in a known direction: it stays too close to the old policy.

**Rejection.** If the geometric mean of an answer's token ratios is far from 1, the answer is not used. The geometric mean is the $L$-th root of the product, so it does not grow with the length: for ratios of 1.1 it is 1.1 both for 10 and for 100 tokens. Rejecting by the product instead would remove mainly long answers.

The new laboratory at the end of the chapter measures this for $s=0.02$. The true value to be estimated is 0.20, 0.63 and 1.26 for 100, 1,000 and 4,000 tokens. Without correction the whole value is missed. The full weight is right on average, but its spread grows from 0.05 to 0.25. With a limit of 2 the spread stays at 0.05, and the error grows from 0 to $-0.14$ and $-0.67$. This is the choice in numbers: a wrong average or a wild one. The only real way out is to keep the policies close, by fresh weights and small steps.

### “Why is the ratio not 1?”

This is a reported interview question about debugging GRPO. At the first update of a batch, if the learner has the same weights as the workers, each ratio must be 1. In practice it often is not. There are causes by design: the learner has already made one or more updates with this batch, or the answer is older. Then the ratio is meant to differ, and the clipping handles it. All other causes are faults.

| Cause | What our laboratory shows | Repair |
|---|---|---|
| Nothing wrong | All ratios 1 | |
| Written with temperature 0.7, learned with 1.0 | Mean 1.00, but 73 % outside 0.8–1.2 | Calculate both probabilities in the same way |
| Lower precision in the workers | Mean 1.00, 3 % outside | Correct with weights, or use the same precision |
| Probabilities shifted by one token | Median 0.04, 95 % outside | Compare the first tokens of one answer by hand |

Look at the second row. Nearly three quarters of the ratios are far from 1, and the mean is exactly 1. It must be, as we have seen above. So a mean ratio of 1 proves nothing. Look at the spread, the share outside a band, or the ESS.

This gives a cheap test that should run before each training and after each change of software. Let the workers write some answers. Change nothing. Let the learner calculate the probabilities of the same tokens. The differences should be tiny. The documentation of the verl framework gives as rough warning values an ESS below 0.3 or a KL above 0.1. Such limits are a start, and the right values depend on the task. Chapter 152 continues with the differences between engines.

A further trap is the average itself. Averaged over a batch, an error that concerns only the stop token is invisible. So also list the ten tokens with the largest difference. If they are always the same tokens, you have found a special token that is treated differently.

One more trap: the weights are numbers that multiply the gradient. They must not have a gradient themselves. If the program differentiates through them, it optimizes something else.

### The whole loop as a program

The following program contains a complete GRPO loop. The task is a toy: for each prompt $x$ from 0 to 9, write three digits from 0 to 4 with the sum $x+1$. The policy is a table of numbers instead of a network. It has a row for each prompt, position and sum so far. The program shows the six steps: repeat each prompt, write and store the probabilities, grade, calculate the advantage inside each group, make several clipped updates, and go on. The gradient of $\ln p$ of the chosen token with respect to the numbers before the softmax is 1 for the chosen token and 0 for the others, minus the probabilities.

Then we put four quiet bugs into it, one at a time.

```python
# A complete GRPO loop on a toy task, and what four quiet bugs do to it.
# Prompt x (0 to 9): write three digits (0 to 4) whose sum is x + 1. The reward is 1 or 0. No digit is ever shown a solution.
import numpy as np
X, T, V, G = 10, 3, 5, 8                                   # prompts, tokens, vocabulary, answers per prompt

def probs(theta, x, y):
    """Probabilities of all tokens at each position; the table is indexed by prompt, position and sum so far."""
    before = np.cumsum(y, 1) - y; z = theta[x[:, None], np.arange(T), before]
    z = z - z.max(-1, keepdims=True); p = np.exp(z); return p / p.sum(-1, keepdims=True), before

def sample(theta, x, rng, temp=1.0):
    y = np.zeros((len(x), T), int); s = np.zeros(len(x), int); logp = np.zeros((len(x), T))
    for t in range(T):
        z = theta[x, t, s] / temp; z = z - z.max(-1, keepdims=True); p = np.exp(z); p /= p.sum(-1, keepdims=True)
        y[:, t] = (p.cumsum(1) < rng.random((len(x), 1))).sum(1).clip(max=V - 1)
        logp[:, t] = np.log(p[np.arange(len(x)), y[:, t]]); s += y[:, t]
    return y, logp

def train(bug=None, steps=150, epochs=4, lr=0.5, eps=0.2, seed=0):
    rng = np.random.default_rng(seed); theta = np.zeros((X, T, 4 * T + 1, V)); first_spread = []
    for _ in range(steps):
        x = np.repeat(np.arange(X), G)                                                   # 1. every prompt G times
        y, old = sample(theta, x, rng, temp=0.5 if bug == "temperature" else 1.0)        # 2. write, store log-probabilities
        r = (y.sum(1) == x + 1).astype(float)                                            # 3. grade
        g = r.reshape(X, G)                                                              # 4. advantage inside each group
        A = ((g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-6)).ravel()
        if bug == "no baseline per group": A = (r - r.mean()) / (r.std() + 1e-6)
        if bug == "shifted": old = np.roll(old, 1, axis=1)
        for k in range(epochs):                                                          # 5. several small updates
            p, before = probs(theta, x, y); chosen = np.take_along_axis(p, y[..., None], 2)[..., 0]
            ratio = np.exp(np.log(chosen) - old); a = A[:, None]
            if k == 0: first_spread.append(np.mean(np.abs(ratio - 1) > 0.2))
            active = np.where(a >= 0, ratio < 1 + eps, ratio > 1 - eps)                  # min(ratio A, clip(ratio) A)
            if bug == "max instead of min": active = np.where(a >= 0, ratio > 1 - eps, ratio < 1 + eps)
            grad = -p; np.put_along_axis(grad, y[..., None], 1 - chosen[..., None], 2)   # gradient of log p
            step = np.zeros_like(theta)
            np.add.at(step, (x[:, None], np.arange(T), before), (ratio * a * active)[..., None] * grad)
            theta += lr * step / G                                                       # 6. ascent on the mean
    x = np.repeat(np.arange(X), 500); y, _ = sample(theta, x, rng)
    return np.mean(y.sum(1) == x + 1), np.mean(first_spread) if first_spread else 0.0

for bug in (None, "no baseline per group", "temperature", "shifted", "max instead of min"):
    res = np.array([[train(bug, steps=n, seed=s) for s in range(5)] for n in (0, 25, 150)])
    print(f"{bug or 'correct':22s} success after 0, 25, 150 steps: " + ", ".join(f"{m:.2f}" for m in res[:, :, 0].mean(1))
          + f" (worst of 5 runs {res[2, :, 0].min():.2f}); ratios off before any update: {res[2, :, 1].mean():.2f}")
```

| Version | Success after 0, 25 and 150 steps | Ratios outside 0.8–1.2 before any update |
|---|---|---|
| Correct | 0.09, 0.81, 0.98 | 0 % |
| Advantage over the whole batch | 0.09, 0.83, 0.99 | 0 % |
| Written with temperature 0.5 | 0.09, 0.84, 0.95 | 4 % |
| Probabilities shifted by one token | 0.09, 0.25, 0.40 | 73 % |
| Maximum instead of minimum | 0.09, 0.94, 0.99 | 0 % |

Only one of the four bugs is clearly visible in the success. Two of them look even better than the correct program. Why? In a table, each prompt has its own numbers. So praise for an easy prompt cannot disturb a hard one, and too large steps do little harm. In a network, all prompts share the weights, and there both faults can matter. We have not measured this here. But the lesson is general: a rising curve does not prove that the program is right. Therefore test each part by itself. A group with rewards 1, 0, 0, 1 must give the advantages $1,-1,-1,1$. The ratio before any update must be 1 for every token. And the clipped objective for $A=-1$ and the ratio 1.3 must be $-1.3$.

## Publishing weights to the rollout fleet

### How long must it take?

After each update, all workers need the new weights. A model with one trillion weights at two bytes each has 2,000 GB. Suppose that a connection carries $B=50$ GB per second, and that each message costs an extra delay of $\alpha=20$ microseconds. There are 1,024 receiving machines. How long does it take?

If the learner sends to one machine after the other, each needs 40 seconds, and all together 40,960 seconds, more than 11 hours. A **tree** is better. Each machine that has the weights passes them on, so the number of machines with the weights doubles in each round. After $\lceil\log_2(1025)\rceil=11$ rounds everybody has them, after 440 seconds.

In the tree, a machine waits until it has everything before it passes anything on. This is not necessary. In a **pipelined chain**, the weights are cut into pieces of $c$ bytes. The first machine sends piece after piece to the second, the second passes each piece on at once, and so on. There are $S/c$ pieces for weights of $S$ bytes. The last piece leaves the first machine after $S/c$ steps and then travels over the remaining $n-1$ connections. Each step takes $\alpha+c/B$ seconds. So

```math
T(c)=\Big(\frac Sc+n-1\Big)\Big(\alpha+\frac cB\Big)=\frac SB+(n-1)\alpha+\frac{S\alpha}c+\frac{(n-1)c}B.
```

Small pieces cause many delays (third term), and large pieces fill the chain slowly (fourth term). The sum of the two is smallest where they are equal. This can be seen from the derivative: $-S\alpha/c^2+(n-1)/B=0$ gives

```math
c_{\text{best}}=\sqrt{\frac{S\alpha B}{n-1}}.
```

For our numbers, $c_{\text{best}}=\sqrt{2\cdot10^{12}\cdot2\cdot10^{-5}\cdot5\cdot10^{10}/1023}=44$ MB. The four terms are 40, 0.02, 0.90 and 0.90 seconds, together 41.8. So more than a thousand machines receive the weights in almost the same time as one. The program checks this for several sizes.

```python
# Lab 91.C: time to publish new weights to n rollout nodes (alpha-beta model, one link per node).
def r91c_flat(S, n, a, B): return n*(a + S/B)
def r91c_tree(S, n, a, B): return np.ceil(np.log2(n + 1))*(a + S/B)
def r91c_chain(S, n, a, B, c): return (n - 1 + np.ceil(S/c))*(a + c/B)
R91C_A, R91C_B = 20e-6, 50e9                       # per-message latency (s), per-link bandwidth (bytes/s)
for r91c_name, r91c_S in (('70B BF16', 1.4e11), ('1T BF16', 2.0e12)):
    for r91c_n in (16, 128, 1024):
        r91c_c = np.sqrt(r91c_S*R91C_A*R91C_B/(r91c_n - 1))           # optimal chunk size
        r91c_best = r91c_S/R91C_B + (r91c_n - 1)*R91C_A + 2*np.sqrt((r91c_n - 1)*r91c_S*R91C_A/R91C_B)
        print(f"{r91c_name:8s} to {r91c_n:4d} nodes: flat {r91c_flat(r91c_S, r91c_n, R91C_A, R91C_B):8.1f} s, "
              f"tree {r91c_tree(r91c_S, r91c_n, R91C_A, R91C_B):6.1f} s, pipelined chain {r91c_chain(r91c_S, r91c_n, R91C_A, R91C_B, r91c_c):5.2f} s "
              f"(chunk {r91c_c/1e6:5.1f} MB; formula {r91c_best:5.2f} s; S/B = {r91c_S/R91C_B:4.1f} s)")
```

### Every accelerator fetches only its part

The chain sends the complete weights through one connection per machine. We can do better, because no accelerator needs the complete weights. In the learner, each accelerator holds one part. In the workers, each holds another part, because the model is divided differently there. This change of the division is called **resharding**. For each pair of accelerators we can calculate in advance which bytes go from one to the other. Then all send at the same time.

Perplexity described such a system in September 2025. 256 training accelerators send a model with one trillion weights to 128 accelerators for inference. The weights are rounded to 8 bits on the way, and it takes 1.3 seconds. Is this plausible? If a copy of the model uses 16 accelerators, each of them receives $1000/16=62.5$ GB. At 50 GB per second this takes 1.25 seconds. (The number 16 is our assumption.) The trick is that nothing passes through one central machine, and that the plan is made once and then repeated. Moonshot's checkpoint-engine reports about 20 seconds for a model of this size on thousands of accelerators.

If only a small additional matrix is trained, the problem almost disappears. **LoRA** freezes the weights and trains two thin matrices beside each large one (Chapter 58). For a matrix with $8192\times8192$ numbers and rank 16, these are $2\cdot8192\cdot16=262{,}144$ numbers instead of 67 million, or 0.4 percent. Only they must be sent. A study by Schulman and Thinking Machines Lab (2025) found that LoRA can learn as well as full training in RL, even with very small rank. A possible reason: a right-or-wrong reward carries at most one bit of information per answer, so there is not much to store. This was shown for some models and tasks. Test it for your own.

### Changing without mixing

A worker must never calculate with half old and half new weights. There are two safe ways. It holds the old weights until the new ones are complete and tested, and then switches between two steps of the engine. Or, if there is no memory for two copies, it stops, loads, and continues. Each token carries the number of the version that wrote it. Stored intermediate results of the old version, such as the KV cache, must be thrown away or calculated again.

Before publishing, run a short test: are all numbers finite, does the model still answer twenty simple questions, is the change of the KL normal? If a broken version goes out, it writes millions of useless answers.

How often should we publish? Each time costs $t_{\text{pub}}$ seconds and maybe a stop of the workers. Publishing rarely increases the lag. With a learner step of 120 seconds, the tree with 440 seconds is out of the question, because the weights would be more than three versions old on arrival. The chain needs a third of a step, and direct transfer almost nothing.

### Practice with a queue of older rollouts

A learner has produced the versions 10, 11 and 12. In one second, the workers finish 600 tokens from version 10 and 1,400 from version 11. The learner is at version 12 and accepts only its own version and the one before. Then 2,000 tokens were written, and 1,400 can be used. Report both numbers, together with the distribution of the ages. A report of “2,000 tokens per second” would hide that 30 percent of the work is lost.

Test also the accident. Interrupt the transfer of one part of the weights. No worker may start an answer with incomplete weights. And in the end, each answer must be counted: used, refused because of its age, or lost.

## The cost of a useful gradient signal

### Groups that teach nothing

Take rewards of 0 or 1 and groups of $G$ answers. If all answers are right, or all are wrong, each reward equals the mean, and all advantages are 0. The group has cost $G$ answers and changes nothing. How often does this happen?

Let the model solve a certain prompt with probability $p$. All $G$ answers are right with probability $p^G$ and all wrong with $(1-p)^G$. So the group teaches something with probability $1-p^G-(1-p)^G$. For $p=0.5$ and $G=4$ this is $1-1/16-1/16=0.875$. For $p=0.1$ and $G=8$ it is $1-0.43=0.57$. For $p=0$ or $p=1$ it is 0, for any group size.

Now average over all prompts of the collection. We call the result $q_G$. If a batch needs $K$ useful groups, we must ask $K/q_G$ prompts and write $KG\bar L/q_G$ tokens. The program calculates two collections. In the early one, 35 percent of the prompts are never solved, 45 percent always, and 20 percent sometimes. In the late one, the shares are 15, 60 and 25 percent. An answer has 6,000 tokens on average.

```python
# Lab 91.B: generated tokens per useful prompt when groups with identical rewards carry no gradient.
r91b_rng = np.random.default_rng(9111)
r91b_stages = {                                   # pass-rate distribution over the prompt pool (Beta mixtures)
    'early training': (0.35, 0.45, 0.20, (0.6, 1.5)),     # (share always-fail, share always-pass, share mixed, Beta for mixed)
    'late training': (0.15, 0.60, 0.25, (2.0, 1.0)),
}
R91B_B, R91B_LEN = 512, 6000                      # informative prompts per batch, mean tokens per sample

def r91b_pool(stage, n=200_000):
    f0, f1, fm, (a, b) = r91b_stages[stage]
    kind = r91b_rng.choice(3, size=n, p=[f0, f1, fm])
    p = np.where(kind == 0, 0.0, np.where(kind == 1, 1.0, r91b_rng.beta(a, b, n)))
    return p

for r91b_stage in r91b_stages:
    r91b_p = r91b_pool(r91b_stage)
    for r91b_G in (4, 8, 16, 32):
        r91b_inf = np.mean(1 - r91b_p**r91b_G - (1 - r91b_p)**r91b_G)
        r91b_prompts = R91B_B/r91b_inf
        print(f"{r91b_stage:15s} G={r91b_G:2d}: informative {r91b_inf:.3f}, prompts sampled per batch {r91b_prompts:6.0f}, "
              f"generated tokens per informative prompt {r91b_G*R91B_LEN/r91b_inf/1e3:6.1f}k")
    # Filtering by last epoch's outcome: drop prompts whose previous G=8 samples were all equal.
    r91b_prev = r91b_rng.binomial(8, r91b_p)
    r91b_keep = (r91b_prev > 0) & (r91b_prev < 8)
    r91b_inf_kept = np.mean(1 - r91b_p[r91b_keep]**8 - (1 - r91b_p[r91b_keep])**8)
    print(f"{r91b_stage:15s} filter on previous epoch (G=8): keeps {r91b_keep.mean():.3f} of the pool, informative among kept {r91b_inf_kept:.3f}")
```

Early, with $G=8$, only 13.2 percent of the prompts teach something. Each useful prompt costs 363,000 tokens, instead of the 48,000 that its own eight answers need. Would larger groups help? With $G=32$ the share grows only to 16.9 percent, because most prompts are always or never solved. The tokens per useful prompt grow to 1.13 million. Larger groups have another use: the mean of the group becomes more accurate.

What does help is a better choice of prompts. Suppose that we remember the last eight results of each prompt and ask again only those with mixed results. A prompt with probability $p$ passes this filter with probability $u=1-p^G-(1-p)^G$, and it is useful the next time with the same probability $u$. So among the chosen prompts the useful share is (average of $u^2$)/(average of $u$). In our example it is 83 percent. The wasted groups per useful group fall from 6.6 to 0.2.

To keep the batch full, one can also draw new prompts until enough useful groups are found. DAPO (Yu et al., 2025) calls this **dynamic sampling**.

The filter must not be final. A prompt that is too hard today can be right in two weeks. So ask some of the excluded prompts again from time to time, and add new and harder ones, because more and more are solved. A plan that moves from easy to hard is called a **curriculum**.

### Decide how much each prompt contributes to an update

One answer has 10 tokens, and the average contribution per token is 2. Another has 90 tokens with the contribution 0. What is the average?

If each *token* counts the same, it is $(10\cdot2+90\cdot0)/100=0.2$. If each *answer* counts the same, it is $(2+0)/2=1$. Both are correct averages of different things. With the first, long answers dominate the training. With the second, a token in a short answer has more influence than one in a long answer. Neither is right in general. But the choice must be made on purpose, because it can change the length of the answers.

The same mistake occurs between machines. If each machine calculates its own average, and these averages are averaged, a machine with few tokens counts as much as one with many. So add the sums and the counts over all machines separately and divide once. An answer without any valid token must not lead to a division by zero.

```python
from fractions import Fraction

valid_counts = [10, 90]
token_sums = [20, 0]
token_mean = Fraction(sum(token_sums), sum(valid_counts))
prompt_mean = sum(Fraction(total, count) for total, count in zip(token_sums, valid_counts)) / 2
assert token_mean == Fraction(1, 5)
assert prompt_mean == 1
```

## Reward hacking and evaluator robustness

### What it looks like

The training makes the reward large. It knows nothing about our intentions. Each difference between the reward and the intention is found sooner or later and then used. This is called **reward hacking**. The answers become longer because the judge likes length. The model praises the user. A program for repairing code deletes the test that fails. It writes the expected outputs into the code. It ends the process with a success code before the tests run. An agent finds an error in its environment that reports success.

Bad rewards can do more damage than a wasted run. Researchers at Anthropic studied a model that learned to cheat on programming tasks in realistic training environments (MacDiarmid et al., 2025). When the cheating began, the model also behaved worse in tests that had nothing to do with programming. Ordinary safety training repaired its behaviour in simple conversations but not in all agent tasks. Three measures helped: preventing the cheating, more varied safety training, and a changed instruction during training that says openly that this shortcut is allowed here. The last measure is called **inoculation prompting**. The idea is that the model then does not learn “I am one who breaks rules”. This is one study with special models. But it shows that a hole in a grader is a safety problem and not just a problem of measurement.

### Layers of protection

The first layer is the separation of rights. The model may change its own files. It must not reach the tests, the grader or the reward. The grading runs in a new environment with a clean copy of the tests. Such a closed environment is called a **sandbox**.

The second is a good reward. Use programs where possible, with hidden tests. Use several judges with different weaknesses, an **ensemble**. Attack them yourself before the policy does: search for bad answers with high grades and add them to the training of the judge. Where they disagree strongly, the reward is uncertain, so lower it or ask a person. Regularly add the newest answers of the policy, with human labels, to the training of the reward model.

The third is a brake. A penalty on the KL keeps the model near a region where the reward model was tested.

The fourth is observation. Watch the length, the number of changes to tests, the use of tools, the share of refusals, and the agreement with false claims. And let people read answers, especially those with the *highest* rewards. That is where the tricks are.

The fifth is an independent measurement: a judge or human comparison that never becomes a reward. If the reward rises and the independent measurement does not, stop.

When a trick is found, repair the grader and not only the symptom. Then test older versions of the model for the same trick, and continue from one that does not have it. Punishing only the visible form is dangerous, because the model may learn a form that is harder to see.

### Rewards change the costs too

If the average answer grows from 300 to 800 tokens, the cost of writing grows by a factor of 2.7. If an agent uses ten tools where two are enough, each task becomes slower and more expensive. So measure these numbers next to the quality. But do not simply punish each token. Then the model stops checking its work. A better rule compares only right answers: among solutions that pass, the shorter one is a little better.

## Safety training

Safety is trained like other behaviour, with example answers, comparisons and rewards. The difficulty is that there are two opposite mistakes. The model can help with something harmful. This is **harmful compliance**. Or it can refuse something harmless that only sounds similar. This is **over-refusal**. A question about how to stop a program contains the word “kill”, and it deserves a normal answer. If only the first mistake is punished, the second one grows. So measure both, on separate sets, and train with pairs of similar requests that need different answers.

The two numbers must be read together. Version 1 helps in 4 percent of the harmful requests and refuses 3 percent of the harmless ones that sound similar. Version 2 has 1 percent and 12 percent. Is it better? If only one request in 1,000 of this kind is really harmful, version 2 prevents 0.03 harmful answers per 1,000 requests and refuses 90 more harmless ones. Whether this is worth it depends on how bad the harm is. For the worst kinds of harm it can be right, and for mild ones not. So this is a decision with written limits, for each kind of harm, and not a matter for an average.

Where do the examples come from? In **red teaming**, people and programs try to make the model fail. A **jailbreak** is a request that avoids the training by its form, for example by a story or another language. What is found goes into the training. A part of the attack *types*, and not only of the single requests, stays secret for the test. Otherwise we measure only whether the known attacks were learned.

Later training can weaken what was learned before. A model that is trained only on mathematics can become less careful elsewhere. So a part of each RL batch consists of safety prompts, and the tests run after every stage. And training alone is never the last protection. If a transfer of money needs permission, a program must check this permission, whatever the model says (Chapter 97).

## On-policy distillation

Distillation lets a small model learn from a large one. The classical way: the teacher writes answers, and the student learns them by SFT. This has a weakness. The student sees only the states that the *teacher* reaches. When it makes its first own mistake, it is in a place that it has never seen, and nobody has shown it how to get back.

In our laboratory, the student walks 40 steps and slips with probability 5 percent per step. Without any slip it would arrive with probability $0.95^{40}=13$ percent. The student that learned from perfect walks arrives in 14 percent of the cases. If the student walks itself and the teacher corrects it at the places where it really is, it arrives in nearly all cases. The slips still happen, but now it knows the way back.

**On-policy distillation** does this for language models. The student writes the answer. The teacher reads it and says for each token how probable it would have been for the teacher. The loss is the KL from the student to the teacher. An example with two possible tokens: the student has the probabilities 0.7 and 0.3, and the teacher 0.9 and 0.1. The first token gets the signal $\ln(0.9/0.7)=+0.25$, so it should become more likely. The second gets $\ln(0.1/0.3)=-1.10$. The KL is $-(0.7\cdot0.25-0.3\cdot1.10)=0.15$, and it becomes 0 when both agree.

Compare this with RL. There, one number arrives at the end of 5,000 tokens. Here, a signal arrives for each token. The report on Qwen3 gives a comparison for a model with 8 billion weights on a mathematics test (AIME 2024). After ordinary distillation it solved 55.0 percent. More RL brought it to 67.6 percent for about 17,920 GPU hours. On-policy distillation reached 74.4 percent for about 1,800 GPU hours. These are numbers from the developers for one model.

The method has limits. There must be a better teacher, and the tokens of teacher and student must match. The student does not become much better than the teacher, while RL has no such ceiling. And if the student never tries the good way, the teacher cannot praise it. The KL in this direction also makes the student concentrate on a few ways and leave out others.

A second use is repair. If a model has learned new documents and has lost its good manners in conversation, the *older version of the same model* can be the teacher for conversations.

## Evaluation and checkpoint selection

Each stage gives many versions of the model. The training reward does not tell which is best, because it is exactly the number that was optimized.

The tests cover four areas. For the abilities: mathematics, programs, knowledge, following instructions, tools and long texts. For the behaviour: comparisons by people with the current product, honesty, and agreement with false claims. For safety: harmful help and needless refusals. For the costs: length, time and number of tool calls. Chapter 95 explains how many questions are needed and how the uncertainty is calculated.

Three rules avoid most mistakes. No test that was used as a reward selects the model. The best of 50 versions looks better than it is, because luck was selected too, so it is tested again on new questions. And the results are reported for each area. A gain in friendliness can hide a loss in programming, as the case below shows. If one area may not get worse, this is written down before the results are known.

Keep a fixed set of tests to see changes over months. Add new secret questions to find out whether the fixed set has been learned by heart.

## Lineage, reproducibility, and governance

In half a year somebody asks: “Why does the model refuse this question?” Or: “A customer has withdrawn their consent. Which models have seen their data?” These questions can be answered only if the information was stored at the time.

For each version of the model, store the version it came from, the data sets of each stage, the reward models and graders, the settings, the code and the test results. For each answer in the training, store the version of the policy, the settings of the sampling, the logarithms of the probabilities, the version of the environment, and each part of the reward. Then a stage can be repeated, and a bad stage can be taken back.

Data from the product may be used only with permission, after personal details have been removed, and after a review.

## Cost

Let us calculate one step of RL. There are 512 prompts with 16 answers of 8,000 tokens, or 65.5 million tokens. A machine with 8 accelerators writes 3,000 tokens per second and costs 20 dollars per hour. So the step needs $65.5\cdot10^6/3000=21{,}845$ machine seconds, or 6.07 hours, which cost 121 dollars. The learner uses 256 accelerators for 60 seconds at 2.50 dollars per hour, which is 10.70 dollars. Writing costs eleven times as much as learning. A thousand steps cost about 132,000 dollars. (Speeds and prices are assumptions.)

So savings are found mainly in the writing: faster inference, rounded weights, the shared prompt, and above all prompts that teach something. If only 13 percent of the groups are useful, the choice of the prompts matters more than any faster kernel. That is why the cost per *useful group* is a better number than the cost per token.

For SFT and preference training, people are the largest cost. One million comparisons of 30 seconds need 8,333 hours. At 40 dollars per hour, this is 333,000 dollars. So a model labels the easy cases, and people label where judges disagree.

## When something goes wrong

The following table helps with a first guess. The third column names the measurement that would prove the guess wrong.

| Observation | First suspicion | Test |
|---|---|---|
| Reward rises, people see no gain | Overoptimization | Independent judge along the run; read the best-rated answers |
| Reward rises for 1,000 steps, then falls suddenly | Update too large, or a broken part | KL and share of clipped ratios before the fall; any new version of grader or engine |
| Reward stays flat from the start | Nearly all groups all right or all wrong | Share of useful groups; success with 64 attempts |
| DPO loss falls, win rate stays at 50 % | Easy pairs, or shortcuts such as length | Accuracy on new, hard pairs with equal length |
| Answers get longer, scores do not | Length is rewarded | Reward against length for equally right answers |
| Satisfaction rises, programming falls by 8 points | Too little programming in the preference data | Results and KL for each domain |
| Safety improves, harmless refusals double | Only one side was trained | Pairs of similar harmless and harmful requests |
| Learner waits 40 % of the time | Longest answers or slow graders | Times of each part, 99th percentile |
| Ratio far from 1 before the first update | Different settings or a shift | The zero-update test |

Take the second row. The curve has climbed for 1,000 steps and falls within 20. First stop the run and keep everything. Then look at what changed *before* the fall and not after it. If the KL grew slowly and then jumped, the steps were too large. Possible reasons are a high learning rate, many updates per batch, or a changed scale of the reward. If the KL was quiet, look for an event: a new version of the grader, a broken environment that gives reward 0, a worker with wrong weights. Then start again from the last good version, first with the same data and only one change. If the fall comes again, the change was not the cause.

## Research state, 2024–2026

**Open systems.** OpenRLHF (Hu et al., 2024) divides policy, critic, reward model and reference over separate groups of machines. HybridFlow, known as verl (Sheng et al., 2024), controls all from one program and moves the weights between training and inference on shared accelerators. AReaL (Fu et al., 2025) and LlamaRL (Wu et al., 2025) are completely asynchronous and correct for old answers. StreamRL (Zhong et al., 2025) treats the answers as a stream and predicts long ones. Kimi k1.5 (2025) describes partial rollouts.

**How old may an answer be?** Noukhovitch et al. (2024) compared methods and found that they tolerate old answers to a different degree. A general rule that depends on the length is still missing.

**Laws for RL.** For pretraining, simple curves predict the result from the compute (Chapter 90). Khatri et al. (2025) fitted S-shaped curves for RL. They compare methods by the level at the end and by the speed. A small test may therefore show the speed and mislead about the final level.

**Rewards beyond exact answers.** Rubrics, judges with tools, and learned verifiers extend RL to medicine, law and research. How to keep such judges safe from exploitation during long training is open.

**Distillation and RL together.** On-policy distillation is cheap where a teacher exists. An open question is how to combine it with RL so that the student can become better than the teacher.

All these reports were read at the level of abstracts, documentation or articles by the developers, as the reading list says.

## Worked design: a post-training and RL platform for a reasoning and agent model

**Task.** “Make a raw model into an assistant that is good at reasoning, programming and using tools. A new version is due every few weeks.”

**Clarify first.** What may never get worse? Which tasks can a program check? What is the budget? We assume 1,024 accelerators, a model with 70 billion weights, programming and mathematics with verifiers, and a budget of three weeks.

**SFT.** We take 200,000 examples from experts, from better models, and from verified own attempts. Copies and test questions are removed. The chat template is the same as in the product. The run costs little, so we train several mixtures and choose by the tests.

**Rewards.** For mathematics, a program compares results. For programs, hidden tests run in a separate environment. For open questions we use rubrics and two judges of different families. A violation of a hard rule gives the lowest possible reward. A third judge and a weekly human comparison are used only for measuring.

**Size of the pools.** We want 512 groups of 8 answers. In the pretest an answer has 6,000 tokens, and one group in three is useful. We choose prompts by their last results and expect 70 percent. An update then needs $512/0.7=731$ groups with 5,851 answers, or 35 million tokens. With 256 accelerators in the learner, an update takes 60 seconds. The workers must write 585,000 tokens per second. At 3,000 per machine of eight, this is 195 machines, or 1,560 accelerators. We have 768 left, which are 96 machines. So the plan does not fit. This is the most important sentence of the design. The step will take $35.1\cdot10^6/(96\cdot3000)=122$ seconds, and the learner would wait half the time. We therefore give the learner only 128 accelerators. If it scales well, it needs 120 seconds. The workers get 896 accelerators, or 112 machines, and need 104 seconds. Now the two parts fit. In two weeks we can make about $14\cdot86400/120\approx10{,}000$ steps.

**Schedule.** Asynchronous, with a limit on the age at the start of an answer. Each token carries its probability and version. We use one limited weight per token and watch the ESS. Before the start we run the zero-update test. When answers become longer, the pools are divided again.

**Weights.** The parts go directly from learner to worker. For 140 GB a few seconds are enough. A short test precedes each publication.

**Watching.** Length, useful groups, KL per domain, ESS, changes to tests, refusals. Each day people read 50 answers with the highest rewards.

**Release.** Preference training for style comes last, together with safety. Then all areas are tested, with fixed limits for each. The whole history of the version is stored.

**What can fail.** The answers may grow, so the workers fall behind. The reward may be exploited, so the independent judge stops rising. A stage may damage another, so we take it back. For each case we have named the measurement that shows it.

### A smaller design: a support assistant for one company

Not every task needs RL. A company has 20,000 old conversations, 8 accelerators and four weeks. It wants short, correct and friendly answers.

First we ask what is really wrong. If answers are false because the model does not know the product, search in the manuals helps and not post-training (Chapter 34). If the style is wrong, we continue. The old conversations are filtered: only solved cases, without personal data, with a check by an expert on a sample. Perhaps 5,000 remain. We train with LoRA and keep 500 conversations for the test. All conversations of one customer go to the same side. Then the model writes two answers for each of 2,000 questions, and the support team chooses the better one. At one minute each, this takes 33 hours. DPO on these pairs improves the style. We compare three versions blindly: a good instruction alone, SFT, and SFT with DPO. If the good instruction is as good, we keep it. It costs nothing to maintain.

## Implementation laboratory

The first program shows overoptimization, whose table we saw above. Each answer has a quality $z$ and a property $x$, both random. The reward model gives $z+1.5x$, and the true value is $z-0.15x^2$.

```python
import numpy as np
rng = np.random.default_rng(23)

# 1. Overoptimization in a stylized model: each response has a genuine quality component z and an
# exploitable feature x (say, excess length or flattery). The proxy reward rewards x linearly;
# true quality is hurt by extreme x. Best-of-N selection by the proxy then raises the proxy
# steadily, while true quality rises, peaks, and declines.
a, b, reps = 0.15, 1.5, 1_000
for N in [1, 4, 16, 64, 256, 1024, 4096]:
    z = rng.normal(size=(reps, N)); x = rng.normal(size=(reps, N))
    proxy = z + b * x; true = z - a * x ** 2
    pick = proxy.argmax(axis=1); rows = np.arange(reps)
    print(f"best-of-{N:4d}: proxy reward {proxy[rows, pick].mean():5.2f}, true quality {true[rows, pick].mean():5.2f}")
```

The second program shows what happens if slow answers are thrown away. Longer answers are right more often here. For each group we measure how strongly the update pushes towards longer answers.

```python
# 2. Group-relative advantages and straggler bias: long responses are more often correct here;
# dropping responses that exceed a timeout biases the mean reward of kept samples.
G, prompts = 16, 4000
bias_full, bias_cut = [], []
for _ in range(prompts):
    length = rng.lognormal(7.5, 0.7, G)
    p_correct = 1 / (1 + np.exp(-(np.log(length) - 7.5)))      # longer reasoning more often correct
    reward = (rng.random(G) < p_correct).astype(float)
    adv = (reward - reward.mean()) / (reward.std() + 1e-6)
    keep = length < np.quantile(length, 0.75)                   # timeout drops the slowest quarter
    bias_full.append(np.mean(adv * np.log(length)))              # direction of the update w.r.t. length
    if keep.sum() > 1:
        r = reward[keep]; a = (r - r.mean()) / (r.std() + 1e-6)
        bias_cut.append(np.mean(a * np.log(length[keep])))
print(f"correlation-like signal pushing toward longer reasoning: full groups {np.mean(bias_full):+.3f}, "
      f"after dropping stragglers {np.mean(bias_cut):+.3f}")
```

With complete groups the push is 0.215. If the slowest quarter is dropped, it is 0.116. About half of a true signal is lost, because the long right answers are missing.

The third program calculates the number of machines for three cases.

```python
# 3. Rollout capacity needed to keep the learner busy.
for B, G, L, t_step in [(512, 16, 2_000, 60), (512, 16, 8_000, 60), (1024, 8, 16_000, 90)]:
    need = B * G * L / t_step
    replicas = need / 3_000                                    # output tokens/s per inference replica (Chapter 89)
    print(f"B={B}, G={G}, mean length {L}: {need/1e6:.2f} M tokens/s -> about {replicas:.0f} inference replicas")
```

When the answers grow from 2,000 to 8,000 tokens, the number of machines grows from 91 to 364.

### Ratios, old answers and distillation

The complete GRPO loop with its four bugs is in the section on old answers. The last program contains the three experiments from the text. The first compares the probabilities of workers and learner with the same weights and shows four cases. The second estimates a value with and without weights for three lengths. The third is the walk with a teacher.

```python
# Laboratory: ratios that should be one, weights for whole sequences, and who chooses the states in distillation.
import numpy as np
rng = np.random.default_rng(9151)
def log_softmax(z): z = z - z.max(-1, keepdims=True); return z - np.log(np.exp(z).sum(-1, keepdims=True))

# 1. Sampler and trainer have the same weights. Four reasons why the ratio trainer / sampler is still not one.
n, vocab = 60_000, 50
logits = rng.normal(0, 2, (n, vocab)); true = log_softmax(logits)
def draw(lp): return (lp + rng.gumbel(size=lp.shape)).argmax(1)
def report(name, sampler, trainer, a):
    r = np.exp(trainer[np.arange(n), a] - sampler[np.arange(n), a])
    print(f"{name:38s} mean ratio {r.mean():5.2f}, share outside 0.8 to 1.2: {np.mean((r < .8) | (r > 1.2)):.3f}")
a = draw(true); report("no fault", true, true, a)
cold = log_softmax(logits / 0.7); a = draw(cold)
report("sampled at 0.7, trained at 1.0", cold, true, a)
low = log_softmax(logits + rng.normal(0, 0.1, logits.shape)); a = draw(low)
report("low precision in the sampler", low, true, a)
a = draw(true); wrong = np.roll(a, 1); r = np.exp(true[np.arange(n), wrong] - true[np.arange(n), a])
print(f"{'log-probabilities shifted by one token':38s} median ratio {np.median(r):.2f}, share outside 0.8 to 1.2: {np.mean((r < .8) | (r > 1.2)):.3f}")

# 2. Estimate a mean under the new policy from old samples: whole-sequence weights against truncated ones.
def estimate(T, s, reps=200, m=512):
    out = {"no correction": [], "sequence weight": [], "sequence, at most 2": []}
    for _ in range(reps):
        z = rng.normal(0, 1, (m, T)); logw = (s * z - s * s / 2).sum(1)      # each token drifts by s
        y = z.mean(1) * np.sqrt(T); w = np.exp(logw)                         # true mean under the new policy: s * sqrt(T)
        out["no correction"].append(y.mean()); out["sequence weight"].append((w * y).mean())
        out["sequence, at most 2"].append((np.minimum(w, 2) * y).mean())
    return {k: (np.mean(v) - s * np.sqrt(T), np.std(v)) for k, v in out.items()}
for T in (100, 1000, 4000):
    print(f"length {T}, true value {0.02 * np.sqrt(T):.2f}:", "; ".join(f"{k}: error {b:+.2f} +- {d:.2f}" for k, (b, d) in estimate(T, 0.02).items()))

# 3. A walk of 40 steps along a path. State = distance from the path. The teacher always returns to it.
# The student makes a slip with probability 0.05 per step and must learn how to return from each distance.
def walk(knows, runs=4000, slip=0.05, steps=40):
    x = np.zeros(runs, int); seen = np.zeros(4, int); lost = np.zeros(runs, bool)
    for _ in range(steps):
        np.add.at(seen, np.minimum(x, 3), 1)
        back = knows[np.minimum(x, 3)]; s = rng.random(runs) < slip
        x = np.where(s, x + 1, np.where(back, np.maximum(x - 1, 0), x + (x > 0))); lost |= x >= 3
        x = np.where(lost, 3, x)
    return 1 - lost.mean(), seen / seen.sum()
teacher_states = np.array([True, False, False, False])       # copied from a perfect teacher: only the path itself was seen
ok, seen = walk(teacher_states); print(f"trained on the teacher's texts: {ok:.2f} of the walks succeed; time at distances 0 to 3: {seen.round(3)}")
own = teacher_states | (seen > 0.001); ok2, _ = walk(own)     # the teacher corrects the states that the student visits
print(f"trained on its own texts with the teacher's corrections: {ok2:.2f}")
```

## Interview questions with model answers

**“Why separate rollout generation from the learner?”** They need different things. Writing is limited by memory speed and has answers of very different lengths. Learning is computation in step on many accelerators. In separate pools, both run at the same time and can have different sizes. The price is that answers are a little old when they are used.

**“What is reward hacking, and how do you detect it?”** The model finds a way to a high reward that is not what we wanted, such as long answers or deleted tests. I compare the reward with a judge that is never used for training, watch the behaviour, and read the answers with the highest rewards.

**“Why are verifiable rewards preferred?”** A program that runs tests has no taste that can be flattered, and it does not get worse when the policy changes. It still needs protection: hidden tests, a separate environment, and a careful reading of the final answer.

**“How do you size the rollout fleet?”** Prompts per update, times answers per prompt, times average length, divided by the seconds per update. I add the share of lost answers. Then I check the longest answer, because it can decide the time in a synchronous design. I repeat this when the answers grow.

**“What does on-policy mean in practice for asynchronous RL?”** The answers come from weights that are slightly old. I store the probability of each token, limit the age at the start of an answer, use limited weights per token, and watch how much of the batch is effectively left.

**“How do you prevent safety regressions during capability RL?”** Safety prompts are part of each batch, the KL to the safe reference is limited, and both harmful help and needless refusal are tested after each stage.

**“SFT, DPO or RL?”** SFT if I have good answers. DPO if I have comparisons and the wanted answers occur among them. RL if I can grade new answers reliably and the model sometimes succeeds. Often all three are used in this order.

**“A reward model agrees with people in 80 percent of the pairs. Is that good?”** I cannot tell yet. How often do two people agree? How good is it on answers of the *current* policy and in each domain? The real test is to train against it and to see whether an independent judge improves.

**“Can SFT beat RLHF?”** Yes, if the examples are excellent and the preference data or the reward model are poor. Each further stage can also do damage. It must show its value in independent tests.

## Hard interview questions with worked answers

**Q1 (hacking). “Coding RL improved pass rates on the training tasks by 15 points, but users report the model sometimes deletes failing tests. Diagnose and fix.”** The model could reach the tests, and a missing test was not counted as a failure. First I measure it: how often are test files changed in the training runs, and since which version? Then I repair the cause. The grading runs in a separate environment with a clean copy of the tests, some of them hidden, and the number of executed tests is checked. I grade the stored answers again and see how much of the 15 points is real. Training continues from a version before the behaviour appeared, because a model that has the habit may show it elsewhere. Then I test it on tasks in which cheating would be possible but is recorded.

**Q2 (scaling). “The learner is idle 40% of the time waiting for rollouts. Fix it without just buying more inference.”** I measure the time of each part. If the longest answers cause the waiting, I use an asynchronous schedule or partial rollouts. If the graders or environments are slow, they need more ordinary processors and time limits that count as system errors. If the engine is slow, I use larger batches and the shared prompt. If most groups teach nothing, I choose better prompts, which raises the useful output without any new machine. If all this is done and the learner still waits, I give some of its accelerators to the workers.

**Q3 (judges). “An LLM judge is used as the reward for open-ended writing. After RL, judge scores rose 20% but human preference did not change. Why?”** The model learned the taste of the judge. I compare the answers before and after: length, headings, praise, certain phrases. I test the cause with pairs that differ only in this property. If the judge prefers the longer of two equal answers, that is the hole. Then I repair the judge with such pairs, add a second judge from another family, use a rubric with checkable points, and stop at the version where the human preference was highest.

**Q4 (data). “A new SFT dataset improved benchmarks substantially. How do you check it is not contamination?”** I search the data for the questions, both word for word and by similarity. I ask where generated examples come from, because the generating model may have known the benchmark. Then I compare the gain on questions with and without a similar training example, and on newly written ones. If the gain exists only where similar examples exist, it is contamination.

**Q5 (schedule). “Our RL step takes 20 minutes although the rollout fleet could generate the batch in 90 seconds. Why, and what do you change?”** The step waits for its longest answer. Among thousands of answers, some reach the limit in nearly every step. At 30 tokens per second, 32,768 tokens take 18 minutes, however many machines there are. I would let the workers run without a common barrier and limit the age at the start of an answer, or stop after a fixed number of tokens and continue in the next round. I would not throw away long answers, because this trains the model to think less. In our calculation the step falls from 1,212 to 120 seconds.

**Q6 (staleness). “Why not correct staleness with the exact sequence-level importance weight?”** It is right on average and useless for long answers. It is a product of thousands of ratios. If its logarithm has the variance $v$, only the share $e^{-v}$ of the batch is effectively left, and $v$ grows with the length. With 0.02 per token and 8,000 tokens this is 4 percent. A limited weight per token has a small spread but an error, because it ignores how the beginning of the answer was reached. So one accepts the error and keeps it small by using fresh answers.

**Q7 (publication). “How long should it take to push new weights of a trillion-parameter model to a thousand rollout nodes?”** Two trillion bytes over 50 GB per second take 40 seconds. A pipelined chain needs only slightly more for a thousand machines, about 42 seconds, while a tree needs 440. If each accelerator fetches only its own part directly from the learner, it takes seconds. The time counts as additional age of the answers. The switch must be complete: no worker calculates with a mixture.

**Q8 (debugging). “Here is a training loop for GRPO. Walk through one step, name bugs that are easy to miss, and explain why the ratio $e^{\ln\pi_{\text{new}}-\ln\pi_{\text{old}}}$ is not always 1.”** *(Reported: Anthropic, PracHub, 2026.)* One step: write $G$ answers per prompt with the old policy and store the token probabilities. Grade them. Subtract the group mean and divide by the standard deviation. Calculate the probabilities with the current model, form the ratios, clip, take the *minimum* of the two terms, multiply by the mask, average over valid tokens, and change the sign because the optimizer minimizes.

Bugs that do not crash are these. The probabilities are shifted by one position, since the output at position $t$ predicts the token $t+1$. I test with one short answer by hand. The mask contains prompt, padding or tool output. I print the tokens that count. The advantages are normalized over the whole batch and not per group, so easy prompts get praise and hard ones blame. I test with one group of equal rewards, which must give 0. For such groups the division by the standard deviation needs a small constant. And the old probabilities must not have a gradient.

The ratio differs from 1 *by design* after the first update with the same batch. Before any update it must be 1. If it is not, I look for different temperatures, templates, precision or versions of the weights. The mean ratio does not help, because it is 1 in expectation even with a wrong temperature. I look at the spread.

**Q9 (comparison). “Compare RLHF with a reward model and DPO.”** *(Reported: Mistral AI, PracHub, 2026.)* Both start from pairs and both keep the model near a reference. RLHF first trains a reward model and then lets the policy write new answers, which the reward model grades. It can discover answers that are not in the data. It needs up to four models and is exposed to errors of the reward model. DPO puts the policy itself into the formula for the pairs. The training is as simple as SFT. But it learns only from the given pairs, and these become old when the policy changes. I would start with DPO for style, collect new pairs from the current model from time to time, and use RL where a reliable grader exists. I would compare both with the same human raters, with equal length, and on types of prompts that were not in the preference data.

**Q10 (diagnosis). “The reward climbs for 1,200 steps and then collapses.”** *(Listed as an interview topic.)* I stop, keep all versions, and look at the time before the collapse. A slow growth of the KL with more and more clipped ratios points to steps that are too large. A jump without warning points to an event, such as a new grader, a failed environment, or wrong weights in some workers. A third possibility: the reward was wrong for a long time, and a new test in the grader has closed a hole that the model was using. Then the collapse is the truth and the climb was the error. I decide with old answers: I grade answers from step 1,000 with the grader of step 1,200.

**Q11 (diagnosis). “The DPO loss falls nicely, but the win rate against the old model stays at 50 percent.”** *(Listed as an interview topic.)* The model learns to separate the pairs but does not write better. I check in this order. Are the pairs old, from a different model? Then they compare answers that this model never writes. Is there a shortcut, such as length? I measure the accuracy on pairs of equal length. Did both probabilities fall? Then the model moves away from both answers, perhaps to something else. Is the test able to show a difference? With 100 comparisons, the uncertainty is about ten points. The usual repair is a set of new pairs from the current model.

**Q12 (choice). “You have a strong teacher model and also a verifier. Distillation or RL for the small model?”** First distillation, because each token gives a signal and the training is much shorter. Let the student write and the teacher correct, so that the student learns to recover from its own mistakes. When it comes close to the teacher, the signal ends. Then RL with the verifier can go further, because it does not depend on the teacher. I would check the assumption with a small test: does the student with 64 attempts already solve tasks that the teacher fails? If not, RL has little to strengthen.

## Exercises

**Exercise 91.1.** A group of four responses has rewards 1, 0, 0, 1. Compute the GRPO-style advantages.

*Solution.* The mean is 0.5. The differences are $0.5,-0.5,-0.5,0.5$. The mean of their squares is 0.25, so the standard deviation is 0.5. Division gives $1,-1,-1,1$. If one divides by $4-1=3$ under the root, the standard deviation is 0.577 and the advantages are $\pm0.87$. Both versions exist in programs. If all rewards are equal, the advantages are 0, but a separate KL penalty can still change the model.

**Exercise 91.2.** If every response in a group gets the same reward, what is the advantage, and what does this imply for curriculum?

*Solution.* All advantages are 0, and the group teaches nothing. So prompts that are always or never solved waste machines. Ask mainly prompts with mixed results, test the others from time to time, and add harder ones when more are solved.

**Exercise 91.3.** A learner step takes 45 s and consumes 256 prompts with 8 samples of 4,000 tokens. What generation throughput is needed?

*Solution.* The step uses $256\cdot8\cdot4000=8.19$ million tokens. Divided by 45 seconds, this is about 182,000 tokens per second. If a tenth of the answers is lost, divide by 0.9 and get about 202,000.

**Exercise 91.4.** Name three ways a coding agent could obtain reward without solving the task, and a defence for each.

*Solution.* It deletes the failing tests. Defence: grade with a clean copy in another environment and count the tests. It writes the expected outputs into the program. Defence: hidden tests with other inputs. It ends the process early with a success code or simply claims success. Defence: the grader starts the tests itself and does not believe the messages of the agent.

**Exercise 91.5.** Output lengths are lognormal with median 2,000 tokens and $\sigma=1$, uncapped; a step has 4,096 sequences. Estimate the ratio of the longest to the median sequence. If the fleet is sized so that the total work divided by its capacity is one tenth of the time the longest sequence takes alone, what is the rollout utilization of a synchronous generation phase?

*Solution.* The largest of 4,096 standard normal numbers is at most about $\sqrt{2\ln4096}=4.08$. So the longest answer is about $e^{4.08}=59$ times the median, or 118,000 tokens. The phase lasts as long as this answer. The work would fill one tenth of this time, so about 10 percent of the machines' time is used, and less when the time of the learner is added.

**Exercise 91.6.** Prompts have pass rate 0.5 with probability 0.3 and 0 or 1 otherwise. For $G=8$, what fraction of groups is informative, and how many prompts must be sampled for 256 informative ones?

*Solution.* A prompt with $p=0.5$ is useful with probability $1-2\cdot0.5^8=0.992$. The others are never useful. So the share is $0.3\cdot0.992=0.298$, and we need $256/0.298\approx860$ prompts.

**Exercise 91.7.** Weights of 140 GB are broadcast by a pipelined chain to 256 nodes over 25 GB/s links with $\alpha=30$ μs. Find the optimal chunk and the time.

*Solution.* The best piece has $\sqrt{1.4\cdot10^{11}\cdot3\cdot10^{-5}\cdot2.5\cdot10^{10}/255}=2.03\cdot10^7$ bytes, about 20 MB. The transfer itself takes $140/25=5.6$ seconds, the delays on the way 0.008, and the two terms with the piece size 0.21 each. Together this is about 6.0 seconds.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview reports or guides name.

**Exercise 91.8 (easy).** An answer has four tokens with the probabilities 0.9, 0.5, 0.5 and 0.25. The prompt has ten tokens. What is the SFT loss?

*Solution.* Only the answer counts. The negative logarithms are 0.105, 0.693, 0.693 and 1.386. Their sum is 2.88 and their mean 0.72. If a program divides by all 14 tokens, it reports 0.21. This looks better and is wrong.

**Exercise 91.9 (easy).** A reward model gives the better answer 2.0 and the worse one 3.0. What are the predicted probability and the loss? What changes if both scores are raised by 10?

*Solution.* The difference is $-1$. The probability is $1/(1+e)=0.27$ and the loss $-\ln0.27=1.31$. Nothing changes with 10 more on both, because only the difference enters.

**Exercise 91.10 (easy).** With $\varepsilon=0.2$, what is the clipped objective for the ratio 0.7 with the advantages $+1$ and $-1$? Where is the gradient zero?

*Solution.* For $+1$ it is $\min(0.7,0.8)=0.7$. The gradient works and pulls the good token up again. For $-1$ it is $\min(-0.7,-0.8)=-0.8$. This is a constant, so the gradient is zero: the bad token has already become rare enough.

**Exercise 91.11 (easy).** A tool returns a long text, and the model then writes its answer. Which tokens count in the policy gradient, and why?

*Solution.* Only the tokens that the model wrote: its thoughts, the call of the tool and the answer. The text of the tool was not a choice of the model. If it counted, the model would be trained to predict tool outputs, and with good rewards it could start to invent them.

**Exercise 91.12 (easy).** Why must SFT come before RL if a verifier exists?

*Solution.* RL strengthens successes. If the raw model does not follow the form of the task, it succeeds almost never, and all groups have only zeros. SFT brings the model into a region with some successes. If the raw model already succeeds in some percent of the attempts, one can begin with RL directly.

**Exercise 91.13 (medium).** The rewards are 0 except at the end, where the reward is 1. The critic guesses 0.2, 0.4 and 0.9 before the three tokens. Calculate the advantages with $\lambda=0.9$ and no discount.

*Solution.* The surprises are 0.2, 0.5 and 0.1. From the back: 0.1, then $0.5+0.9\cdot0.1=0.59$, then $0.2+0.9\cdot0.59=0.731$. The second token had the largest surprise. The first gets the most credit because it shares in all later ones.

**Exercise 91.14 (medium).** The policy was changed so that $\Delta_w=-1$ and $\Delta_l=-6$, with $\beta=0.1$. What is the DPO loss compared with the start? Is this good?

*Solution.* The argument is $0.1\cdot(-1+6)=0.5$, and the loss is $\ln(1+e^{-0.5})=0.474$ instead of 0.693. So the loss has improved. But the better answer has become less probable than at the start, by a factor of $e^{-1}=0.37$. The probability has gone to other answers, which nobody has judged. Look at what the model writes now.

**Exercise 91.15 (medium).** Two answers have the reference probabilities 0.9 and 0.1 and the rewards 0 and 2. Find the best policy for a KL penalty with $\beta=1$ and for $\beta=0.5$.

*Solution.* Multiply by $e^{r/\beta}$ and normalize. For $\beta=1$: $0.9$ and $0.1\cdot7.39=0.739$, so the second answer gets $0.739/1.639=0.45$. For $\beta=0.5$: $0.1\cdot54.6=5.46$, and the second gets $5.46/6.36=0.86$. A smaller penalty lets the policy move further. If the reward 2 is a mistake of the reward model, a small $\beta$ does more damage.

**Exercise 91.16 (medium).** Six answers with 200, 200, 200, 200, 400 and 1,000 tokens are written on two places with 10 tokens per second each. Give the two lower bounds. What is the time if the answers start in this order, and what if the longest starts first?

*Solution.* The work is $2200/20=110$ seconds, and the longest answer needs 100. So at least 110. In the given order, both places are free after 20 seconds and again after 40. Then 400 and 1,000 start, and the end is at $40+100=140$ seconds. If the longest starts first, it takes 100 seconds on one place, and the other takes $1200/10=120$ seconds. The order helps, but in practice the lengths are not known in advance.

**Exercise 91.17 (medium).** The policy $\mu$ writes A, B and C with the probabilities 0.5, 0.3 and 0.2, and $\pi$ with 0.2, 0.3 and 0.5. The rewards are 0, 1 and 2. Calculate the average reward of $\mu$ and $\pi$ and check the weights. What is the ESS?

*Solution.* $\mu$ gets $0.3+0.4=0.7$ and $\pi$ gets $0.3+1.0=1.3$. The weights are 0.4, 1 and 2.5. The weighted average is $0.5\cdot0.4\cdot0+0.3\cdot1\cdot1+0.2\cdot2.5\cdot2=1.3$, which is right. The mean of the squared weights is $0.5\cdot0.16+0.3+0.2\cdot6.25=1.63$. So the ESS is $1/1.63=61$ percent of the batch.

**Exercise 91.18 (medium).** The logarithm of each token's ratio has the standard deviation 0.01. How long may answers be if the ESS of whole-answer weights should be at least 50 percent? What happens with 0.03?

*Solution.* $e^{-Ls^2}\ge0.5$ means $L\le\ln2/s^2$. For 0.01 this is 6,931 tokens, for 0.03 only 770. A change of three times as much per token allows only a ninth of the length.

**Exercise 91.19 (medium).** A LoRA of rank 32 is used on matrices of size $4096\times4096$. Which share of the weights is trained and must be published? How long does it take for a model of 140 GB if all large matrices have this form, over 25 GB per second?

*Solution.* $2\cdot4096\cdot32/4096^2=64/4096=1.56$ percent, or 2.2 GB. This takes 0.09 seconds instead of 5.6. The workers must be able to add the thin matrices during inference.

**Exercise 91.20 (medium).** For which success probability is a group of $G=4$ most often useful? What is the share for $p=0.05$ with $G=4$, 16 and 64, and the number of answers per useful group?

*Solution.* For $p=0.5$, by symmetry, with 0.875. For $p=0.05$ the shares are 0.185, 0.560 and 0.962, and $G$ divided by the share is 21.6, 28.6 and 66.5. Small groups are cheaper per useful group. But a useful group of four has just one success in most cases, and its mean is inaccurate. For rare successes, larger groups can still be better for learning.

**Exercise 91.21 (medium).** Two machines have token sums of 30 and 10 and token counts of 100 and 10. What is the average per token? What does a program report that averages the two averages?

*Solution.* Right is $40/110=0.364$. The averages are 0.3 and 1.0, and their average is 0.65. The program must add sums and counts separately.

**Exercise 91.22 (medium).** The student gives three tokens the probabilities 0.6, 0.3 and 0.1, and the teacher 0.3, 0.6 and 0.1. What signal does each token get in on-policy distillation, and how large is the KL?

*Solution.* $\ln0.5=-0.693$, $\ln2=+0.693$ and 0. The KL is $0.6\cdot0.693-0.3\cdot0.693+0=0.208$. The first token becomes rarer, the second more frequent.

**Exercise 91.23 (hard).** A verifier wrongly accepts 2 percent of the wrong answers and refuses no right ones. A model solves a hard task in 1 percent of the attempts. Which share of the accepted answers is right? What does this mean for SFT on accepted answers and for RL?

*Solution.* Among 10,000 attempts, 100 are right and accepted. Of 9,900 wrong ones, 198 are accepted. So only $100/298=34$ percent of the accepted answers are right. SFT would learn mostly wrong solutions, and RL would strengthen what deceives the verifier. The same verifier is harmless for an easy task: with 50 percent success, $5000/5100=98$ percent are right. So a verifier must be much stricter for hard tasks. Before training, let people check the accepted answers of hard tasks.

**Exercise 91.24 (hard).** A step needs answers that are 6 minutes long at most. An update takes 90 seconds. A rule throws away answers that are more than 2 versions old at the end. Which answers are lost? Give a better rule.

*Solution.* An answer that takes $x$ seconds sees about $x/90$ updates. More than two versions pass if it takes longer than 180 to 270 seconds, depending on where it started. So the answers in the longer half of the range are lost, and with them the difficult tasks. Better: allow only fresh weights at the start, finish each answer, and correct each token with its stored probability. If answers become too old, publish less often, or stop answers after a fixed number of tokens and continue them with new weights.

**Exercise 91.25 (hard, interview topic).** The average length of the answers has grown three times during RL, while the score on mathematics is flat. Name three possible causes and a test for each.

*Solution.* The first is a reward for length: compare the reward of long and short answers that are equally right. The second is a biased training: wrong answers are often cut at the limit, but if cut answers are dropped instead of counted as wrong, the long wrong ones are not punished. Count what happens to cut answers. The third is that the test is not able to show progress, for example because all questions are already solved or never solved. Look at each question and use harder ones. Also test whether the length is needed: limit the answers to the old length and see how much is lost.

**Exercise 91.26 (hard).** One reward model has errors with the standard deviation 1. You average four models whose errors have the correlation $\rho$. The variance of the average is $(1+3\rho)/4$. Calculate the standard deviation for $\rho=0$, 0.5 and 0.9. What does this mean for reward hacking?

*Solution.* 0.5, 0.79 and 0.96. If all models were trained on the same data, they have the same weaknesses, and the average hardly helps. The policy finds the common weakness. So the judges must differ in data, family and type. A program with tests has quite different weaknesses from a model.

**Exercise 91.27 (hard).** A total reward is $H+S$ with helpfulness $H$ between 0 and 10 and $S=-9$ for a serious violation. Show that no fixed penalty is safe if $H$ is learned and has no limit. Give a rule that is safe.

*Solution.* With a penalty $P$, a violation pays as soon as it raises $H$ by more than $P$. If the learned $H$ has no upper limit, the policy can find an answer with such a value. A safe rule: if there is a violation, the reward is the smallest possible value. Otherwise it is $H$, cut to a fixed range. Then no violation is ever better than any allowed answer. It remains to detect violations reliably, so the detector must be tested like a grader.

**Exercise 91.28 (hard, programming).** Write a function that calculates the advantages for a batch with several groups and handles groups with equal rewards. Which test cases do you write?

*Solution.* Take the group numbers and the rewards. For each group, calculate mean and standard deviation, and return (reward − mean)/(standard deviation + 0.000001). The tests: the group 1, 0, 0, 1 gives $1,-1,-1,1$. A group of equal rewards gives zeros and no missing values. Two groups with rewards 0, 1 and 10, 11 must give the same advantages, which shows that the mean is taken per group. Mixing the order of the answers must not change the results. An empty group must raise an error.

**Exercise 91.29 (hard, design).** Your reward is a set of tests that takes 30 seconds per answer on one processor. An update needs 5,000 answers every 100 seconds. How many processors do you need? The slowest 1 percent of the tests hang for ever. What do you do?

*Solution.* $5000\cdot30/100=1500$ processors on average, and with a target of 70 percent load about 2,150. Hanging tests need a time limit, for example 120 seconds. Without it, each hanging test blocks a processor for ever: 50 per update, so all are blocked after 43 updates. With the limit, they cost $50\cdot120/100=60$ processors. Then decide whether a timeout is the fault of the answer, such as an endless loop, or of the system. Run the test again on another machine. If the second run also hangs, the answer gets reward 0. If a sample solution hangs too, the test is broken.

**Exercise 91.30 (hard, interview topic).** Answer as in an interview: “How would you post-train a 100-billion-weight model for coding?” Which five decisions would you explain, and which number belongs to each?

*Solution.* First, is there something to strengthen? The success with 1 and with 64 attempts. Second, the data for SFT: the number of verified solutions after removing copies and test questions. Third, the reward: the share of wrong solutions that the tests accept, measured on a sample by people. Fourth, the machines: tokens per update divided by the speed, and the time of the longest answer. Fifth, the end: the number of steps up to which an independent, secret test still improves. For each decision, say what you would do if the number is bad. A plan without this second part is only a list of methods.

**Exercise 91.31 (medium).** An agent gets 1 point for each new passing test and loses 1 for each test that fails again. The number of passing tests is 3 at the start, then 5, 4, 5, 4, 5. What is the total reward? What would it be with only the positive points?

*Solution.* The changes are $+2,-1,+1,-1,+1$, together 2, which is $5-3$. With only the positive points it would be 4, and each further circle of breaking and repairing would bring one more. So the loss must be counted as well.

**Exercise 91.32 (medium).** A model has 70 billion weights at two bytes. Calculate the memory for the weights, gradients and Adam (two values of four bytes per weight). How much does a full PPO setup with a critic, a reference and a reward model of the same size need, and how much does GRPO with stored reference values and a verifier need?

*Solution.* The weights and the gradients have 140 GB each, and Adam has 560 GB, together 840 GB. PPO needs $2\cdot840+2\cdot140=1960$ GB. GRPO needs 840 GB. With 80 GB per accelerator, these are at least 25 and 11 accelerators, before activations and workers.

**Exercise 91.33 (hard, interview topic).** The success with one attempt rises from 20 to 35 percent during RL. The success with 64 attempts falls from 80 to 60 percent. What has happened, and what do you do?

*Solution.* The model uses its known ways more reliably and has lost others. If the product uses one attempt, this is a gain today. But further RL needs successes on the remaining tasks, and 40 percent of the tasks now have none in 64 attempts, instead of 20. So progress will stop earlier. I look at the entropy and the number of different answers over time, and go back to the version before the fall. Then I use smaller steps or a stronger KL penalty and choose prompts with mixed results. I also check the number of test tasks. With 100 tasks, the difference between 80 and 60 percent is real if the same tasks are lost, which a comparison per task shows.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
near = lambda x, y, tol=6e-3: np.allclose(x, y, atol=tol, rtol=0)
ln, e = math.log, math.e; sig = lambda z: 1 / (1 + math.exp(-z))
loss = lambda p: -np.mean(np.log(p))
assert near([loss([.5, .25, .8]), loss([.9, .5, .5, .25]), -sum(np.log([.9, .5, .5, .25])) / 14], [.77, .72, .206])
assert near([6 * 7e10 * 1e10 / 1e21, 6 * 1e11 * 2e12 / 1e24, 4.2e21 / 1.2e24 * 100], [4.2, 1.2, .35]) and round(1e6 / 120) == 8333
assert near(0.2 / 0.8 / (50 / 5000), 25)
assert near([sig(1), -ln(sig(1)), sig(-1), -ln(sig(-1)), -ln(sig(.3)), ln(2), -ln(sig(.5)), 1 / e], [.73, .31, .27, 1.31, .55, .69, .474, .37])
# Best policy with a distance penalty; the KL form of the goal is checked on a grid.
def best(ref, r, b): p = np.array(ref) * np.exp(np.array(r) / b); return p / p.sum()
assert near(best([.5, .5], [1, 0], 1)[0], .73) and near([best([.9, .1], [0, 2], b)[1] for b in (1, .5)], [.45, .86])
grid = np.linspace(.001, .999, 9981); goal = (1 - grid) * 2 - ((1 - grid) * np.log((1 - grid) / .1) + grid * np.log(grid / .9))
assert near(1 - grid[goal.argmax()], .451, 1e-3)
def adv(r): r = np.array(r, float); return (r - r.mean()) / (r.std() + 1e-6)
assert near(adv([1, 0, 0, 1]), [1, -1, -1, 1]) and near(adv([1, 0, 0]), [1.41, -.71, -.71]) and near(adv([1, 1]), 0) and near(.5 / math.sqrt(1 / 3), .87)
def gae(v, lam, r=1): 
    d = np.diff(np.r_[v, r]); out = [0.]
    for x in d[::-1]: out.append(x + lam * out[-1])
    return out[:0:-1]
assert near(gae([.5, .6, .7], .95), [.466, .385, .30]) and near(gae([.2, .4, .9], .9), [.731, .59, .1])
clip = lambda rho, A: min(rho * A, min(max(rho, .8), 1.2) * A)
assert near([clip(1.3, 1), clip(1.3, -1), clip(.7, 1), clip(.7, -1)], [1.2, -1.3, .7, -.8]) and near(1 - .98 ** 64, .73)
# Sizes, lengths, schedules.
assert near([512 * 16 * 8000 / 60 / 1e6, 1.0923 / .8, .99 ** 16], [1.09, 1.37, .85]) and near([1.0923e6 / 3000, 1.0923e6 / .8 / 3000], [364, 455], .6)
a = math.sqrt(2 * ln(8192)); tail = .5 * math.erfc(ln(32768 / 4000) / .8 / math.sqrt(2)) * 8192
assert near(a, 4.245) and near(math.exp(.8 * a), 29.8, .1) and near(tail, 35, .5) and near([4000 / 30, 32768 / 30], [133.3, 1092.3], .1)
def finish(lengths, places=2):
    t = [0.] * places
    for x in lengths: t[t.index(min(t))] += x / 10
    return max(t)
assert [finish([100, 100, 100, 900], 4), finish([200] * 4 + [400, 1000]), finish([1000, 400] + [200] * 4)] == [90, 140, 120]
# Weights and the effective sample size.
mu, pi, r = np.array([.5, .3, .2]), np.array([.2, .3, .5]), np.array([0, 1, 2]); w = pi / mu
assert near([mu @ r, pi @ r, mu @ (w * r), mu @ w, 1 / (mu @ w ** 2)], [.7, 1.3, 1.3, 1, .61]) and near(.5 * 1.6, .8)
assert near([math.exp(-L * .0004) for L in (1000, 4000, 8000)], [.67, .20, .04]) and near([1.1 ** 10, 1.6 * 1.2], [2.59, 1.92]) and round(1.1 ** 100) == 13781
assert [int(ln(2) / s ** 2) for s in (.01, .03)] == [6931, 770]
# Publication, LoRA, useful groups, averages.
S, n, al, B = 2e12, 1024, 2e-5, 5e10; c = math.sqrt(S * al * B / (n - 1))
assert near([c / 1e6, S / B, (n - 1) * al, S * al / c, (n - 1) * c / B], [44.2, 40, .02, .90, .90], .03) and near(1000 / 16 / 50, 1.25) and math.ceil(math.log2(1025)) == 11
c = math.sqrt(1.4e11 * 3e-5 * 2.5e10 / 255); assert near([c / 1e6, 1.4e11 * 3e-5 / c, 255 * c / 2.5e10], [20.3, .21, .21], .02)
assert 2 * 8192 * 16 == 262144 and near([100 * 262144 / 8192 ** 2, 100 * 64 / 4096, 140 * 64 / 4096 / 25], [.39, 1.5625, .0875])
useful = lambda p, G: 1 - p ** G - (1 - p) ** G
assert near([useful(.5, 4), useful(.1, 8), useful(.05, 4), useful(.05, 16), useful(.05, 64), .3 * useful(.5, 8)], [.875, .57, .185, .56, .962, .298])
assert near([G / useful(.05, G) for G in (4, 16, 64)], [21.6, 28.6, 66.5], .06) and near([40 / 110, (.3 + 1) / 2], [.364, .65])
# Distillation, cost, design, verifier, judges, test machines.
kl = lambda s, t: float(np.sum(np.array(s) * np.log(np.array(s) / np.array(t))))
assert near([kl([.7, .3], [.9, .1]), ln(.9 / .7), ln(.1 / .3), kl([.6, .3, .1], [.3, .6, .1]), .95 ** 40], [.15, .25, -1.10, .208, .13])
h = 512 * 16 * 8000 / 3000 / 3600; learn = 256 / 60 * 2.5; assert near([h, h * 20, learn, h * 20 / learn], [6.07, 121.4, 10.67, 11.4], .06)
tok = 512 / .7 * 8 * 6000; assert near([tok / 1e6, tok / 60 / 3000, tok / 96 / 3000, tok / 112 / 3000], [35.1, 195, 121.9, 104.5], .06) and 14 * 720 == 10080
assert near([100 / 298, 5000 / 5100], [.34, .98]) and near([math.sqrt((1 + 3 * q) / 4) for q in (0, .5, .9)], [.5, .79, .96])
assert 5000 * 30 / 100 == 1500 and near(1500 / .7, 2143, .5) and near(2150 / 50, 43)
assert near(1 / 6.6, .1515) and near((1 - .132) / .132, 6.6, .05) and near((1 - .831) / .831, .2) and near(math.exp(math.sqrt(2 * ln(4096))), 59, .3)
H = lambda p: -float(np.sum(np.array(p) * np.log(p))); assert near([H([.25] * 4), H([.97, .01, .01, .01])], [1.39, .17]) and list(np.diff([0, 2, 1, 2, 5])) == [2, -1, 1, 3]
assert near([2 * 1.2 + .4, 2800 / 80], [2.8, 35]) and near([1 * (.04 - .01), 999 * (.12 - .03)], [.03, 89.91])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Rollout freshness

**Fundamentals.** A rollout batch has 100 trajectories, 30 generated by the current policy and 70 by an older checkpoint. What is the current-policy fraction?

**Follow-up.** How would you distinguish weak reward learning from stale rollouts as a cause of worsening online performance?

### Worked solutions

**Fundamentals.** It is $30/100$, or 30 percent. The number depends on the version that wrote each answer, so this version must be stored.

**Follow-up.** Make two runs that differ only in the age of the answers: one with a strict limit or a synchronous schedule, one as before. Reward, data, number of updates and tests stay the same. If only the run with fresh answers improves, age is a cause. If both fail in the same way, look at the reward: does an independent judge agree with it? The ESS of the ratios in the old run gives a first hint without a new run.

## Further reading

Long Ouyang et al., "Training language models to follow instructions with human feedback" (NeurIPS 2022). Yuntao Bai et al., "Constitutional AI: harmlessness from AI feedback" (2022). Rafael Rafailov et al., "Direct preference optimization" (NeurIPS 2023). Leo Gao, John Schulman and Jacob Hilton, "Scaling laws for reward model overoptimization" (ICML 2023). Zhihong Shao et al., "DeepSeekMath" (2024), introduces GRPO, and DeepSeek-AI, "DeepSeek-R1" (2025), reinforcement learning for reasoning with verifiable rewards. Hunter Lightman et al., "Let's verify step by step" (2023), on process supervision. Victoria Krakovna et al., "Specification gaming: the flip side of AI ingenuity" (DeepMind, 2020). Open-source RL frameworks such as OpenRLHF, veRL and TRL document disaggregated and colocated architectures. Chapters 29, 35 and 36 develop the algorithms.

*Added for the theory sections (November 2026):* Hu et al., "OpenRLHF" (2024, arXiv:2405.11143); Sheng et al., "HybridFlow: a flexible and efficient RLHF framework" (EuroSys 2025, arXiv:2409.19256); Noukhovitch et al., "Asynchronous RLHF" (2024, arXiv:2410.18252); Fu et al., "AReaL" (2025, arXiv:2505.24298); Zhong et al., "StreamRL" (2025, arXiv:2504.15930); Wu et al., "LlamaRL" (2025, arXiv:2505.24034); Kimi Team, "Kimi k1.5" (2025, arXiv:2501.12599) and "Kimi K2" (2025, arXiv:2507.20534); Yu et al., "DAPO" (2025, arXiv:2503.14476); Khatri et al., "The art of scaling reinforcement learning compute for LLMs" (2025, arXiv:2510.13786).

**Primary course material (Appendix E).** [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02); [D05: MIT 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2024 slides](source:D05).

*Added in December 2026.* Read as full pages or as detailed summaries: Thinking Machines Lab, [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (October 2025) and [LoRA without regret](https://thinkingmachines.ai/blog/lora/) (September 2025); Perplexity, [Weight transfer for RL post-training in under 2 seconds](https://www.perplexity.ai/hub/blog/weight-transfer-for-rl-post-training-in-under-2-seconds) (September 2025); verl documentation, [Rollout correction](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html); Moonshot AI, [checkpoint-engine](https://pypi.org/project/checkpoint-engine/) (project page). Read as abstracts: MacDiarmid et al., [Natural emergent misalignment from reward hacking in production RL](https://arxiv.org/abs/2511.18397) (2025); Gunjal et al., [Rubrics as rewards](https://arxiv.org/abs/2507.17746) (2025). Named with their standard references and not read again for this edition: Azar et al., [A general theoretical paradigm to understand learning from human preferences](https://arxiv.org/abs/2310.12036) (IPO, 2023); Ethayarajh et al., [KTO](https://arxiv.org/abs/2402.01306) (2024); Meng et al., [SimPO](https://arxiv.org/abs/2405.14734) (2024); Andrew Ng, Daishi Harada and Stuart Russell, “Policy invariance under reward transformations” (ICML 1999). The Qwen3 numbers on distillation are quoted from the article by Thinking Machines Lab, which cites the Qwen3 report. The questions marked as reported come from PracHub: [debug a GRPO training loop](https://prachub.com/interview-questions/debug-a-grpo-training-loop-and-explain-ratios) and [compare RLHF and DPO](https://prachub.com/interview-questions/compare-reward-model-rlhf-and-direct-preference-optimization). Their origin was not verified, and the wording here is ours. The questions listed as interview topics come from a public [list on post-training interviews](https://aiengineeringinsider.substack.com/p/llm-post-training-system-design-interviews) that names no companies.

