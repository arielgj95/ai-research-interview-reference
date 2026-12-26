# Probabilistic graphical models, state-space models, and structured prediction

You step into the garden in the morning and the grass is wet. Did it rain? Perhaps, but the sprinkler may have been running. If you learn that the sprinkler was on, rain becomes less likely again, although the sprinkler has no influence on the weather. If the grass was also wet on the last three mornings, rain becomes more likely, because rainy days come in groups.

These small conclusions follow from one table of probabilities. With four unknown things the table has 16 rows. With forty it has a million times a million rows, and nobody can write it down. A **graphical model** is a way to describe such a table by small pieces, together with a drawing that shows which quantities touch each other directly. The drawing is not decoration. It tells us which numbers must be stored, which quantities are independent, and in which order to add the table, so that an answer costs a few multiplications instead of a trillion additions.

The same idea connects a surprising number of methods that interviewers ask about: the forward algorithm and the Viterbi algorithm of hidden Markov models, the Kalman filter, conditional random fields for tagging, topic models, graph cuts, and the filters that force a language model to obey a grammar.

| Part | The question that it answers |
|---|---|
| A wet lawn on paper | What is a joint table, and how do I answer a question with it? |
| Directed models | How do arrows store a table, and which independences do they imply? |
| Undirected models and factor graphs | What if there is no direction, only "these two like to agree"? |
| Exact inference | In which order do I add, and when is that hopeless? |
| Approximate inference | What do loopy messages, mean field and sampling do instead? |
| Exponential families | Why are all these methods versions of one optimization problem? |
| Hidden Markov models | What was the weather, given a week of wet and dry grass? |
| Linear-Gaussian models | The same with a continuous state: the Kalman filter |
| Conditional random fields and structured prediction | How do I predict a whole sequence of labels? |
| Structure, best configurations, topics | How do I learn the graph, find the best state, or find topics? |
| Graphical ideas in current systems | Where do these algorithms work inside modern systems? |

The chapter needs conditional probability, Bayes' rule and Gaussian distributions (Chapter 3) and a little calculus. You need not have seen a graphical model before.

## A wet lawn on paper

### Four variables and one table

We describe one morning with four yes-or-no quantities. **Rain:** did it rain in the night? **Sprinkler:** did the sprinkler run? **Wet:** is the grass wet? **Slippery:** is the stone path next to the grass slippery? Each of them is a **random variable**, a quantity whose value we may not know. We write 1 for yes and 0 for no.

We tell the story in the order in which things happen, and give a small table for each step.

| Step | Probability of "yes" |
|---|---|
| Rain | 0.2 |
| Sprinkler | 0.5 |
| Wet, with rain and sprinkler | 1.0 |
| Wet, with rain only | 0.8 |
| Wet, with sprinkler only | 0.7 |
| Wet, with neither (dew) | 0.1 |
| Slippery, if the grass is wet | 0.8 |
| Slippery, if the grass is dry | 0.2 |

Rain and sprinkler are drawn independently, because this gardener does not look at the weather forecast. Now imagine 100 mornings that behave exactly like these numbers. It rains on 20 of them, and on 10 of these the sprinkler also runs. This gives four kinds of mornings, and the next column counts how many of each kind have wet grass.

| Rain | Sprinkler | Mornings | of these with wet grass |
|---|---|---:|---:|
| yes | yes | 10 | 10 |
| yes | no | 10 | 8 |
| no | yes | 40 | 28 |
| no | no | 40 | 4 |
| Sum | | 100 | 50 |

A list of all combinations of values with their probabilities is the **joint distribution**. Each row of it is a product of numbers from the small tables. For example, no rain, sprinkler on, grass wet and path slippery has the probability 0.8 · 0.5 · 0.7 · 0.8 = 0.224.

### Three kinds of questions

**A marginal.** How often is the grass wet, whatever the reason? We add all rows with wet grass: 50 of 100, so the probability is 0.5. Adding over the quantities that we do not ask about is called **marginalizing** or **summing out**, and the result is a **marginal** probability.

**A conditional.** The grass is wet. How probable is rain? Only 50 mornings remain, and it rained on 18 of them: $18/50=0.36$. What we have seen is called the **evidence**. The rule is always the same: keep the rows that agree with the evidence, add, and divide by their total.

**A best explanation.** The path is slippery. Which complete story is the most probable? We compare rows instead of adding them. The winner is "no rain, sprinkler, wet" with 0.224. Finding the most probable values of all unknown quantities together is called **MAP inference** (maximum a posteriori) or, in this field, the **most probable explanation**.

Almost every algorithm of this chapter answers one of these three questions without writing down the whole table.

### Explaining away

Before we look outside, rain has the probability 0.20. We see wet grass, and it rises to 0.36. Now somebody tells us that the sprinkler was on. Of the 38 mornings with wet grass and sprinkler, 10 had rain: $10/38=0.263$. The probability falls again. If we hear instead that the sprinkler was off, 8 of the 12 remaining mornings had rain, and the probability rises to 0.667.

The sprinkler tells us nothing about rain as long as we do not look at the grass. Once we have seen the common effect, the two causes compete to explain it. This is called **explaining away**. Remember it in this form: *independent causes become dependent when their common effect is observed.* The effect need not be seen directly. If we only know that the path is slippery, rain has the probability 0.296, and with the additional news that the sprinkler was on it is 0.244.

```python
# The lawn: four binary variables, one table with 16 rows, every answer by adding rows.
import itertools
P_RAIN, P_SPRINKLER = 0.2, 0.5
P_WET = {(1, 1): 1.0, (1, 0): 0.8, (0, 1): 0.7, (0, 0): 0.1}    # key: rain, sprinkler
P_SLIPPERY = {1: 0.8, 0: 0.2}                                  # key: wet
NAMES = ("rain", "sprinkler", "wet", "slippery")

def bern(p, value):
    return p if value else 1 - p

joint = {}
for r, s, w, l in itertools.product((0, 1), repeat=4):
    joint[r, s, w, l] = (bern(P_RAIN, r) * bern(P_SPRINKLER, s)
                         * bern(P_WET[r, s], w) * bern(P_SLIPPERY[w], l))

def prob(query, **evidence):
    """P(query | evidence): add the rows that fit, then divide."""
    def total(conditions):
        return sum(p for row, p in joint.items()
                   if all(row[NAMES.index(k)] == v for k, v in conditions.items()))
    return total({**evidence, **query}) / total(evidence)

print("sum of all rows: %.3f" % sum(joint.values()))
for evidence in ({}, {"wet": 1}, {"wet": 1, "sprinkler": 1},
                 {"wet": 1, "sprinkler": 0}, {"slippery": 1},
                 {"slippery": 1, "sprinkler": 1}, {"wet": 1, "slippery": 1}):
    print("P(rain | %s) = %.3f" % (evidence, prob({"rain": 1}, **evidence)))
```

The program repeats all these numbers. Its last line shows something new: once we know that the grass is wet, it does not matter whether the path is slippery. The probability of rain stays at 0.36. The graph will tell us why, without any calculation.

## Directed models

### Factorization

We now draw the story. Each variable is a circle, called a **node**. An arrow, also called an **edge**, goes from each direct cause in the story to its effect: from rain and sprinkler to wet, and from wet to slippery. If there is an arrow from A to B, then A is a **parent** of B and B a **child** of A. All nodes that can be reached along arrows from A are its **descendants**.

![The lawn as a directed model, and the same model as a factor graph with the messages that answer how probable rain is on a slippery path.](../diagrams/lawn-network-and-messages.svg)

In general there are variables $X_1,\ldots,X_n$ with values $x_1,\ldots,x_n$. The arrows must not form a directed cycle, because a story in which A causes B and B causes A has no first step. Such a graph is called a **directed acyclic graph**, or DAG. We can then number the nodes so that every arrow goes from a smaller to a larger number. Let $\mathrm{pa}(i)$ be the set of parents of node $i$. A **Bayesian network** consists of the graph and, for each node, a table with the probabilities of its values for each combination of parent values. The joint distribution is the product:

```math
p(x_1,\ldots,x_n)=\prod_{i=1}^n p\big(x_i\mid x_{\mathrm{pa}(i)}\big).
```

**Every joint distribution can be written like this if we allow enough arrows.** The definition of conditional probability gives $p(x_1,x_2)=p(x_1)\thinspace p(x_2\mid x_1)$. With a third variable we multiply by $p(x_3\mid x_1,x_2)$, and so on. This is the **chain rule**. In it, every variable has all earlier ones as parents. A Bayesian network is the chain rule with some parents left out, and each missing arrow is a statement: "given its parents, this variable does not care about the other earlier ones."

**The product adds up to one.** This has to be checked, because we multiplied tables without asking. Add over the last variable first. It appears only in its own table, since no later node can have it as a parent. For any values of its parents, the entries of its table add up to one. So the last factor disappears. Now the last but one variable is the last, and the argument repeats until nothing is left but 1.

**What do we save?** A joint table over $n$ binary variables has $2^n$ rows and $2^n-1$ free numbers, since the last follows from the sum. In a network, a binary node with $k$ binary parents needs one number for each of the $2^k$ combinations of parent values. For the lawn these are 1 + 1 + 4 + 2 = 8 numbers instead of 15. With 40 nodes and at most 3 parents, at most 320 numbers replace about $10^{12}$.

**When a node has many parents.** A table for 20 possible causes of a symptom would still need a million numbers. The usual remedy is a formula with few parameters. In a **noisy-OR**, each present cause $j$ produces the effect independently with probability $p_j$, and a "leak" $p_0$ covers everything else. The effect is absent only if all of them fail, so $P(\text{absent})=(1-p_0)\prod_j(1-p_j)$, where the product runs over the causes that are present. With a leak of 0.1, rain reaching 0.8 needs $p=7/9$, the sprinkler reaching 0.7 needs $p=2/3$, and both together would give $1-0.9\cdot\frac29\cdot\frac13=0.933$. Our table says 1.0, so it is not exactly a noisy-OR. Logistic regression or a neural network are other choices for such a conditional distribution.

### From the product to independence

Two variables are **independent** if knowing one does not change the probabilities of the other. They are **conditionally independent** given a third if this holds for every fixed value of the third. We write $A\perp C\mid B$.

The product makes a promise of this kind for every node: *given its parents, a node is independent of all other nodes that are not its descendants.* This is the **local Markov property**. For the lawn it says that slippery is independent of rain and sprinkler once we know whether the grass is wet.

*Proof.* Take a node $i$. First sum out all its descendants, the last one first. Each disappears with a factor of one, as above, because a node that is not a descendant cannot have a descendant as parent. What remains is a product in which $x_i$ appears only in its own factor $p(x_i\mid x_{\mathrm{pa}(i)})$. Now fix all other remaining variables. Seen as a function of $x_i$, the product is this factor times a constant. The factor already adds up to one, so it *is* the conditional distribution. It contains only the parents, so the other variables do not matter. $\square$

The reverse is also true. If the promise holds for every node, take the chain rule in the numbering of the graph. In the term $p(x_i\mid x_1,\ldots,x_{i-1})$ none of the earlier variables is a descendant, so all of them except the parents can be dropped. The chain rule becomes the product. Graph, product and local independences are three descriptions of the same thing.

### d-separation

Other independences follow from these. Is the sprinkler independent of the slippery path if we know the grass, or if we know nothing? One can read off all of them with a rule about paths. A path is a connection along edges, in any direction. We look at three nodes in a row. There are only three patterns.

**A chain** $A\to B\to C$, such as rain, wet, slippery. The product is $p(a)\thinspace p(b\mid a)\thinspace p(c\mid b)$. For a fixed $b$ it is a function of $a$ times a function of $c$. So $A$ and $C$ are independent given $B$. Without knowledge of $B$ they are in general dependent.

**A fork** $A\leftarrow B\to C$: a common cause. Suppose that a neighbour takes an umbrella when it has rained. Umbrella and wet grass are then connected through rain. The product is $p(b)\thinspace p(a\mid b)\thinspace p(c\mid b)$, and again a fixed $b$ separates them.

**A collider** $A\to B\leftarrow C$: a common effect, such as rain, wet, sprinkler. The product is $p(a)\thinspace p(c)\thinspace p(b\mid a,c)$. If we sum out $b$, only $p(a)\thinspace p(c)$ remains, so the two are independent as long as nothing is known about $B$. If we observe $B$, or a descendant of $B$, they can become dependent. This is explaining away.

So chains and forks are open until we observe the middle, and colliders are closed until we observe the middle or something below it. A path is **blocked** by a set $Z$ of observed nodes if at least one triple on it is closed. Two nodes are **d-separated** by $Z$ if every path between them is blocked. The letter d stands for "directed".

*Example.* Is the umbrella independent of the sprinkler? The only path is umbrella, rain, wet, sprinkler. Wet is a collider and unobserved, so the path is blocked: independent. Now we learn that the path is slippery. Slippery is a descendant of wet, so the collider opens, and rain is an unobserved fork, so it is open too. They are now dependent: news that the sprinkler ran makes the umbrella less likely. If in addition we know whether it rained, the fork closes and they are independent again.

**The theorem.** If $X$ and $Y$ are d-separated by $Z$, they are conditionally independent given $Z$ in *every* distribution that has the product form of the graph.

*Idea of the proof.* It has three steps. First, throw away all nodes that are neither in $X$, $Y$, $Z$ nor ancestors of them. They can be summed out from the end and leave a factor of one. Second, in what remains, forget the directions, but connect any two parents of a common child, because they appear together in one factor. This is the **moral graph** (the unmarried parents are "married"). Now every factor contains only nodes that are all connected with each other. Third, delete $Z$. If $X$ and $Y$ lie in different parts, no factor contains nodes from both parts. For fixed values of $Z$ the product splits into a function of one part times a function of the other, which means independence. It remains to see that a path in the moral graph that avoids $Z$ exists exactly when there is an unblocked path in the original graph. A step between two married parents corresponds to a collider whose child is in $Z$ or an ancestor of something in $X$, $Y$ or $Z$. If it leads to $Z$, the collider is open. If it leads only to $X$ or $Y$, one can walk down that way instead and avoids the collider. We leave out the bookkeeping of this last step, which is in Lauritzen's and in Koller and Friedman's book. $\square$

**The reverse is weaker.** If two nodes are not d-separated, they are dependent for almost all tables, but not for all. Let $A$ and $C$ be independent fair coins and $B=A\oplus C$ ("exclusive or", which is 1 if exactly one of them is 1). The graph has an arrow $A\to B$. Still, $A$ and $B$ are independent, because $C$ makes $B$ a fair coin whatever $A$ is. And if we observe $B=0$, then $A=C$ with certainty: the collider goes from no dependence to complete dependence. A distribution whose only independences are those of the graph is called **faithful** to it. Methods that learn a graph from data have to assume this.

**Berkson's paradox.** Selection is conditioning. Suppose that two diseases are independent in the population, and each can bring a person into hospital. Among the patients they are negatively correlated, because a patient without the first disease must have another reason to be there. The data set was selected by a collider. Chapter 4 shows more examples.

The search for open paths can be programmed as a walk over the graph that remembers from which side it entered a node. It visits each edge at most twice, so it is fast even for large graphs.

```python
# d-separation as a search for an open walk, checked against numbers.
import itertools
import numpy as np

def d_connected(parents, x, z):
    """All nodes that some open walk reaches from x, given the observed set z."""
    children = {v: [c for c in parents if v in parents[c]] for v in parents}
    # A collider is open if it, or one of its descendants, is observed.
    opened, stack = set(), list(z)
    while stack:
        v = stack.pop()
        if v not in opened:
            opened.add(v)
            stack.extend(parents[v])
    reached, seen = set(), set()
    stack = [(x, "up")]                 # "up": we arrived from a child (or start)
    while stack:
        v, came = stack.pop()
        if (v, came) in seen:
            continue
        seen.add((v, came))
        if v not in z:
            reached.add(v)
            stack.extend((c, "down") for c in children[v])
            if came == "up":            # chain or fork: go on to the parents
                stack.extend((p, "up") for p in parents[v])
        if came == "down" and v in opened:
            stack.extend((p, "up") for p in parents[v])
    return reached - {x}

graph = {"R": [], "S": [], "W": ["R", "S"], "L": ["W"], "U": ["R"]}
order = list(graph)
rng = np.random.default_rng(48)
table = np.ones((2,) * 5)
for i, v in enumerate(order):
    p1 = rng.uniform(0.1, 0.9, (2,) * len(graph[v]))
    for row in itertools.product((0, 1), repeat=5):
        p = p1[tuple(row[order.index(u)] for u in graph[v])]
        table[row] *= p if row[i] else 1 - p

def dependence(a, b, z):
    """Largest |p(a,b|z) - p(a|z) p(b|z)| over all values."""
    keep = [order.index(a), order.index(b)] + [order.index(v) for v in z]
    t = np.moveaxis(table, keep, range(len(keep)))
    t = t.reshape((2, 2) + (2,) * len(z) + (-1,)).sum(-1).reshape(2, 2, -1)
    t = t / t.sum((0, 1))
    return np.abs(t - t.sum(1, keepdims=True) * t.sum(0, keepdims=True)).max()

agree = separated = total = 0
for a, b in itertools.combinations(order, 2):
    rest = [v for v in order if v not in (a, b)]
    for k in range(4):
        for z in itertools.combinations(rest, k):
            sep = b not in d_connected(graph, a, set(z))
            total += 1
            separated += sep
            agree += sep == (dependence(a, b, z) < 1e-12)
print("%d statements, %d separated, graph and numbers agree in %d"
      % (total, separated, agree))
for a, b, z in (("U", "S", ""), ("U", "S", "L"), ("U", "S", "RL"), ("U", "L", "W")):
    print("%s and %s given {%s}: %s" % (a, b, z, "connected"
          if b in d_connected(graph, a, set(z)) else "separated"))
```

The program fills the network of rain, sprinkler, wet, slippery and umbrella with *random* tables. For all 80 statements "A and B are independent given Z" it compares the graph with the numbers. They agree every time: 25 statements hold, and 55 do not. The program checks one random choice of tables, so it illustrates the theorem and does not prove it.

### The Markov blanket

Which variables must be known so that a node is independent of *everything* else? Its parents alone are not enough, because its children also carry information about it. Look at the product again and keep only the factors that contain $x_i$. All others cancel when we normalize over $x_i$:

```math
p(x_i\mid\text{all others})\propto p\big(x_i\mid x_{\mathrm{pa}(i)}\big)\prod_{j:\thinspace i\in\mathrm{pa}(j)}p\big(x_j\mid x_{\mathrm{pa}(j)}\big).
```

The sign $\propto$ means "equal up to a factor that does not depend on $x_i$". The right side contains the parents of $i$, its children, and the other parents of its children. These three groups form the **Markov blanket**. The co-parents are the part that people forget. They belong to it because of explaining away.

*By hand.* The blanket of rain is wet and sprinkler. If the grass is wet and the sprinkler was on, the weights are 0.2 · 1.0 = 0.20 for rain and 0.8 · 0.7 = 0.56 for no rain, and $0.20/0.76=0.263$ as before. Gibbs sampling, which we meet below, consists of nothing but such small calculations.

### What the arrows do not say

**Different graphs can say the same.** The chain $A\to B\to C$, the reversed chain $A\leftarrow B\leftarrow C$ and the fork $A\leftarrow B\to C$ all say exactly one thing: $A\perp C\mid B$. They are called **Markov equivalent**. No amount of observed data can tell them apart. The collider $A\to B\leftarrow C$ says something else. In general, two DAGs are equivalent exactly when they have the same edges without directions (the same **skeleton**) and the same colliders whose two parents are not connected (**v-structures**). This theorem is due to Verma and Pearl. One direction is easy to believe: a pair without an edge can be separated by some set, and a v-structure shows itself because its middle node must *not* be in that set. We do not prove the other direction.

**An arrow is not automatically a cause.** We drew the lawn in causal order because this gives small tables. The network rain ← wet with suitable tables describes the same joint distribution of these two. The causal reading, "if I change this, that will change", is an additional assumption. It gives different answers. *Seeing* wet grass makes rain more probable, 0.36. *Making* the grass wet with a hose does not: rain stays at 0.20. In the graph, an intervention cuts all arrows that lead into the variable that we set. Chapter 4 and Q2 below use this.

### Plates

Many models repeat the same piece. A survey has $N$ people with the same three questions each. Instead of $N$ copies, one draws a single copy inside a box with an $N$ in the corner. The box is called a **plate**: everything inside exists $N$ times, and an arrow from outside goes to every copy. Observed variables are shaded. Variables that are never observed are called **latent** or **hidden**. A mixture model, for example, is a hidden group with an arrow to an observed point in a plate over the points, while the parameters stand outside, because all points share them.

This notation makes a difference visible that is easily overlooked in words. A quantity inside the plate is drawn again for every item. A quantity outside is drawn once. The topic model later in this chapter is mainly a statement about what stands in which plate.

### Parameter learning

**With complete data, learning is counting.** Suppose that we have seen the 100 mornings of the table with all values. The natural estimate for "wet, given rain only" is 8 of 10, or 0.8. This is also the **maximum-likelihood** estimate, the value that makes the data most probable. We now show it for any network.

Take the logarithm of the product and add over all data rows. The logarithm turns the product into a sum, and each term belongs to one node. So every node can be treated alone. For one node and one combination $j$ of parent values, let $N_{jk}$ be the number of rows with child value $k$, and $\theta_k$ the unknown probabilities. We must maximize $\sum_kN_{jk}\log\theta_k$ under the condition $\sum_k\theta_k=1$. A Lagrange multiplier $\lambda$ gives $N_{jk}/\theta_k=\lambda$, so $\theta_k$ is proportional to the count, and because of the condition

```math
\hat\theta_{k}=\frac{N_{jk}}{\sum_{k'}N_{jk'}}.
```

**Zero counts are dangerous.** After ten mornings with rain only, all wet, the estimate for "dry" is 0. The model then calls such a morning impossible, and one contrary observation gives the whole data set the probability zero. Adding a small number of imagined observations to each count repairs this. It is the same as a Dirichlet prior (Chapter 4). With one extra count for each value, 8 of 10 becomes $9/12=0.75$.

**With hidden values, count in expectation.** Suppose that nobody wrote down whether the sprinkler ran. We know all tables except the probability $q$ of the sprinkler, and we have these 100 mornings:

| Rain | Grass | Mornings | P(sprinkler), if $q=0.5$ | Expected sprinkler mornings |
|---|---|---:|---:|---:|
| yes | wet | 18 | 0.556 | 10 |
| yes | dry | 2 | 0 | 0 |
| no | wet | 48 | 0.875 | 42 |
| no | dry | 32 | 0.25 | 8 |

Start with the guess $q=0.5$. For each kind of morning, Bayes' rule gives the probability that the sprinkler ran. For example, for wet grass without rain it is $0.5\cdot0.7/(0.5\cdot0.7+0.5\cdot0.1)=0.875$. Of 48 such mornings we expect 42 with the sprinkler. Altogether we expect 60 of 100, so the new estimate is $q=0.6$. Now repeat with $q=0.6$: the next value is 0.662, and the numbers approach 0.786. This is the **EM algorithm**: an E-step that computes expected counts with the present parameters, and an M-step that treats them as if they were real counts. Chapter 10 proves that the likelihood never goes down. For a network, the E-step needs the probability of every child-and-parents combination given each data row. This is an inference problem, so learning with hidden variables needs inference inside.

**The graph itself can be learned too.** This is harder, both for the computer and for the data. We return to it in the section on structure learning.

## Undirected models and factor graphs

### Three gardens that agree

Sometimes there is no first step in the story. Think of three neighbouring gardens. If one lawn is wet, the next one probably is too, because the same clouds pass over them. Neither lawn causes the other. We only want to say "neighbours tend to agree".

We give every pair of neighbours a small table of positive numbers: 3 if the two lawns are equal, 1 if they differ. Such a number is called a **potential**, written $\psi$. It is not a probability. It says how well two values go together, and only ratios count. The weight of a complete configuration is the product of its potentials.

Let the three gardens stand in a ring, so that each one touches both others. If all lawns are equal, the weight is 3 · 3 · 3 = 27. There are two such configurations. In the other six, one lawn differs from the two others. Then one pair agrees and two pairs disagree, and the weight is 3 · 1 · 1 = 3. The sum of all weights is 2 · 27 + 6 · 3 = 72. We divide by it to get probabilities, so all three lawns agree with probability $54/72=0.75$.

The sum of all weights is called the **partition function** and is written $Z$. The name comes from physics. A model of this kind is a **Markov random field**, or undirected graphical model:

```math
p(x)=\frac1Z\prod_C\psi_C(x_C),\qquad Z=\sum_x\prod_C\psi_C(x_C).
```

Here $C$ runs over **cliques**, groups of nodes in which every two are connected by an edge. An edge itself is a clique with two nodes. The symbol $x_C$ means the values of the nodes in $C$.

**The price of having no direction is $Z$.** In a Bayesian network every table is normalized, and the product adds up to one by itself. Here nothing is normalized locally, and $Z$ is a sum over all configurations. It also depends on every parameter. This makes learning harder, as we shall see. Another consequence is that a potential is not the marginal of its pair. The potential for one edge of the ring says "3 to 1 for equality". The true odds in the ring are 5 to 1, because the third garden also pulls the two together. Indeed, two chosen gardens agree with weight 54 + 6 = 60 of 72.

**Energies.** If all potentials are positive, we can write $\psi_C=e^{-E_C}$ and get $p(x)\propto e^{-E(x)}$, where $E$ is the sum of the $E_C$ and is called the **energy**. So a positive Markov random field is an energy-based model (Chapter 22). The model with two values per node and one number $J$ per edge is the **Ising model**. With values $\pm1$ and potential $e^{Jx_ix_j}$, our ratio of 3 to 1 means $e^{2J}=3$, or $J=\frac12\log3=0.549$. Boltzmann machines and conditional random fields have the same form.

### Separation and the Hammersley–Clifford theorem

In an undirected graph, independence is easy to read. A set $S$ **separates** $A$ from $B$ if every path from $A$ to $B$ goes through $S$. The claim is $X_A\perp X_B\mid X_S$. There are no colliders and no exceptions.

*From the product to independence.* Delete the nodes in $S$. The graph falls into parts, and $A$ and $B$ lie in different ones. A clique cannot contain nodes of two parts, because nodes of a clique are connected directly. So for fixed $x_S$ the product splits into one function for the part with $A$ and one for the rest. This is independence. $\square$

*From independence to the product.* Suppose that we only know that a distribution has all these independences. Can we find potentials on the cliques? The **Hammersley–Clifford theorem** says yes, *if every configuration has a positive probability*. The idea of the proof is short and pretty. Choose a reference value 0 for every node. For any set of nodes $A$ define

```math
Q_A(x)=\sum_{B\subseteq A}(-1)^{|A\setminus B|}\log p(x_B,0),
```

where $p(x_B,0)$ means: nodes in $B$ have the values of $x$, all others are 0. Taking alternating signs like this is inclusion and exclusion. It is made so that the sum of $Q_A$ over all subsets $A$ gives back $\log p(x)$. So $\log p$ is a sum of terms, one for each set of nodes. We only have to show that $Q_A=0$ if $A$ is not a clique. In this case $A$ contains two nodes $i$ and $j$ without an edge. Group the terms in fours: a set $B$ without both, with $i$, with $j$, and with both. Because $x_i$ and $x_j$ are independent given the rest, the four logarithms cancel. $\square$

*A check with numbers.* Take three gardens in a row, 1–2–3, without the edge between 1 and 3. The four terms for the pair (1, 3) are the weights of dry-dry-dry, wet-dry-wet, wet-dry-dry and dry-dry-wet, which are 9, 1, 3 and 3. The combination is $\log\frac{9\cdot1}{3\cdot3}=0$, as it must be. In the ring the weights are 27, 3, 3 and 3, and the result is $\log9$. So the ring needs an edge between 1 and 3.

**Why positivity is needed.** There is a known example with four binary nodes in a ring 1–2–3–4. Give the probability $1/8$ to each of the configurations 0000, 1000, 1100, 1110, 0001, 0011, 0111 and 1111, and zero to the other eight. One can check that opposite nodes are independent given the two others. But for every edge, all four combinations of values occur among the eight. A product of edge potentials must therefore have positive numbers in all its entries, and then all 16 configurations would be possible. So no product exists. The small program at the end of the chapter checks both facts.

### From arrows to edges and back

A Bayesian network can be read as an undirected model: each table $p(x_i\mid x_{\mathrm{pa}(i)})$ is a potential on the node and its parents. For this the parents must be connected with each other. We therefore connect all parents of a common child and forget the directions. This is the moral graph that we already used. For the lawn we add an edge between rain and sprinkler. The new edge hides the information that the two are independent at the start. So an undirected graph cannot express explaining away. In the other direction, a ring of four nodes cannot be expressed by arrows without adding an edge or losing an independence. Neither language contains the other.

### Factor graphs

A **factor graph** makes the product itself visible. It has two kinds of nodes: circles for variables and squares for factors. A square is connected with the variables that appear in it. The model is $p(x)\propto\prod_af_a(x_a)$, where $a$ runs over the squares and $x_a$ are the variables connected to square $a$. The lawn has four squares: the table of rain, the table of sprinkler, the table of wet with three neighbours, and the table of slippery with two. The right half of the figure above shows it.

Factor graphs treat directed and undirected models alike, and they keep a difference that other drawings lose. Three gardens with three pair potentials and three gardens with one common potential for all three have the same undirected graph, a triangle. Their factor graphs differ. Most software for inference works on this representation. Evidence is one more square: "slippery = 1" is a factor with the entries 0 and 1 on the variable slippery.

## Exact inference

### Variable elimination

How probable is rain if the path is slippery? The direct way multiplies out the table and adds rows. For $n$ binary variables this costs about $2^n$ steps. The better way uses only the rule $ab+ac=a(b+c)$: *move each sum inwards, past all factors that do not contain its variable.*

Call the four variables $r,s,w,l$, where $l$ stands for slippery. With $l=1$ fixed:

```math
\sum_{s,w}p(r)\thinspace p(s)\thinspace p(w\mid r,s)\thinspace p(l{=}1\mid w)
=p(r)\sum_wp(l{=}1\mid w)\sum_sp(s)\thinspace p(w\mid r,s).
```

*By hand.* The inner sum removes the sprinkler. With rain, the grass is wet with probability 0.5 · 1.0 + 0.5 · 0.8 = 0.9, without rain with 0.5 · 0.7 + 0.5 · 0.1 = 0.4. The next sum removes wet. With rain we get 0.9 · 0.8 + 0.1 · 0.2 = 0.74, without rain 0.4 · 0.8 + 0.6 · 0.2 = 0.44. At last we multiply by the probabilities of rain and get the weights 0.2 · 0.74 = 0.148 and 0.8 · 0.44 = 0.352. Their sum, 0.5, is the probability of the evidence. The answer is $0.148/0.5=0.296$, as before.

In general, **variable elimination** repeats one step. Choose a variable. Collect all factors that contain it, multiply them, sum the variable out, and put the resulting table back as a new factor. The same works for four variables with the product $p(a)\thinspace p(b\mid a)\thinspace p(c\mid a)\thinspace p(d\mid b,c)$, where one obtains

```math
p(d)=\sum_{b,c}p(d\mid b,c)\sum_ap(a)p(b\mid a)p(c\mid a)=\sum_{b,c}p(d\mid b,c)\thinspace \tau(b,c).
```

Here the elimination of $a$ has created a new table $\tau(b,c)$, which connects two variables that had no common factor before.

**What does it cost?** Let every variable have $k$ values. A product that involves $j$ variables has $k^j$ entries, and after summing one variable $k^{j-1}$ remain. So the largest product decides. In the drawing, eliminating a node connects all its remaining neighbours with each other. If it has $w$ neighbours at that moment, the product table has $k^{w+1}$ entries.

```python
# Variable elimination for any list of factors, and what the order costs.
import itertools
import numpy as np

def eliminate(factors, query, order):
    """factors: list of (names, table). Returns the table over query, and the peak."""
    factors, peak = list(factors), 0
    def multiply(group):
        names = sorted(set().union(*(set(n) for n, _ in group)))
        ids = {v: i for i, v in enumerate(names)}
        args = []
        for n, t in group:
            args += [t, [ids[v] for v in n]]
        return names, np.einsum(*args, list(range(len(names))))
    for v in order:
        group = [f for f in factors if v in f[0]]
        factors = [f for f in factors if v not in f[0]]
        names, t = multiply(group)
        peak = max(peak, t.size)
        factors.append(([n for n in names if n != v], t.sum(names.index(v))))
    names, t = multiply(factors)
    return np.transpose(t, [names.index(q) for q in query]), peak

lawn = [(["R"], np.array([0.8, 0.2])), (["S"], np.array([0.5, 0.5])),
        (["R", "S", "W"], np.array([[[0.9, 0.1], [0.3, 0.7]], [[0.2, 0.8], [0, 1.0]]])),
        (["W", "L"], np.array([[0.8, 0.2], [0.2, 0.8]]))]
seen = lawn + [(["L"], np.array([0.0, 1.0]))]                 # evidence: slippery
weights, peak = eliminate(seen, ["R"], ["L", "S", "W"])
print("weights (dry, rain):", weights.round(3), " P(slippery) = %.3f" % weights.sum(),
      " P(rain | slippery) = %.3f" % (weights[1] / weights.sum()))

def width(edges, choose):
    """Largest number of neighbours at elimination; choose picks the next node."""
    nb = {}
    for a, b in edges:
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
    w = 0
    while nb:
        v = choose(nb)
        w = max(w, len(nb[v]))
        for a, b in itertools.combinations(nb[v], 2):         # fill-in edges
            nb[a].add(b)
            nb[b].add(a)
        for a in nb.pop(v):
            nb[a].discard(v)
    return w

def fill(nb, v):
    return sum(b not in nb[a] for a, b in itertools.combinations(nb[v], 2))

rng = np.random.default_rng(0)
for k in (4, 8, 12):
    grid = [((r, c), (r, c + 1)) for r in range(k) for c in range(k - 1)]
    grid += [((r, c), (r + 1, c)) for r in range(k - 1) for c in range(k)]
    def at_random(nb):
        return list(nb)[rng.integers(len(nb))]
    def min_fill(nb):
        return min(nb, key=lambda v: (fill(nb, v), v))
    print("grid %2d x %2d: width row by row %d, min-fill %d, random order %d"
          % (k, k, width(grid, min), width(grid, min_fill), width(grid, at_random)))
```

The first line repeats the calculation by hand. The rest of the program will be explained in a moment.

**Practice.** An undirected star has a center $C$ and binary leaves $A,B,D$, with edge factors only. Find the largest product table when computing a scalar normalizer with orders $(A,B,D,C)$, $(A,C,B,D)$ and $(C,A,B,D)$.

**Solution.** In the first order, eliminating a leaf reads a two-variable factor and returns a one-variable factor on $C$. Its largest table has 4 entries. In the second order, eliminating $A$ first leaves $C$ attached to $B$ and $D$. Eliminating $C$ multiplies factors involving $C,B,D$, giving 8 entries. In the third order the first product involves all four variables, giving 16 entries. Each order sums the same joint weight. The intermediate table size changes because eliminating the center couples its remaining neighbours.

### Treewidth is about intermediate dependence

The largest number of remaining neighbours during an elimination is the **width** of the order. The smallest width over all orders is the **treewidth** of the graph. Exact inference by elimination costs about $nk^{w+1}$ steps for an order of width $w$.

A tree has treewidth 1: always remove a leaf, which has one neighbour. A ring has treewidth 2. A square grid with $m\times m$ nodes has treewidth $m$, and this is the important example: although every node has at most four neighbours, exact inference on a $100\times100$ image needs tables with $2^{100}$ entries. *Few edges do not guarantee cheap inference.* What counts is how much dependence appears between the variables that remain. In the other direction, a chain with 10,000 nodes is easy.

Finding the best order is itself NP-hard, so programs use simple rules. **Min-fill** always removes the node whose elimination adds the fewest new edges. Our program compares it with the natural order on grids:

| Grid | Row by row | Min-fill | Random order |
|---|---:|---:|---:|
| 4 × 4 | 4 | 4 | 5 |
| 8 × 8 | 8 | 10 | 23 |
| 12 × 12 | 12 | 16 | 43 |

A random order is a catastrophe: a table with $2^{44}$ entries instead of $2^{13}$. Min-fill is much better, but on this graph the simple order row by row beats it. If you know the structure of your graph, use it.

**Can there be a clever algorithm that always works?** Almost certainly not. A logical formula in $n$ yes-or-no variables can be turned into a Bayesian network: fair coins for the variables, one node for each clause that is 1 if the clause is satisfied, and a last node that is 1 if all clauses are 1 (built from small AND nodes, so that no table is large). The probability that the last node is 1 equals the number of solutions divided by $2^n$. A program for exact marginals would therefore count the solutions of any formula. This is a **#P-hard** problem (read: "sharp P"), and even deciding whether the probability is positive is NP-hard. So all exact methods are exponential in something, and treewidth is the most useful name for that something.

### Belief propagation

Elimination answers one question. If we want the marginals of *all* variables, we would have to repeat it $n$ times. On a tree this is wasteful, because most of the work is the same each time. **Belief propagation** (Pearl) computes every reusable piece once.

Take a tree with potentials $\phi_i(x_i)$ on the nodes and $\psi_{ij}(x_i,x_j)$ on the edges. Cut the edge between $i$ and $j$. The tree falls into two parts. The **message** from $i$ to $j$ is what the part on $i$'s side has to say about $x_j$: for each value of $x_j$, the total weight of all configurations on $i$'s side. It can be calculated from the messages that $i$ receives from its other neighbours:

```math
m_{i\to j}(x_j)=\sum_{x_i}\phi_i(x_i)\psi_{ij}(x_i,x_j)\prod_{k\in N(i)\setminus j}m_{k\to i}(x_i),
```

where $N(i)\setminus j$ are the neighbours of $i$ without $j$. The product appears because the parts behind different neighbours have no connection with each other except through $i$. When all messages have arrived, the marginal is

```math
p(x_i)\propto\phi_i(x_i)\prod_{k\in N(i)}m_{k\to i}(x_i).
```

*Why is this right?* By induction over the size of the part. A leaf has no other neighbours, and its message is the sum over its own values, which is the definition. For a larger part, the weight of a configuration is the product of $\phi_i$, $\psi_{ij}$ and the weights of the branches. For fixed $x_i$ the sum over all branches is the product of the sums over each branch, and by induction these are the incoming messages. $\square$

*Order.* Choose any node as the root. First send all messages from the leaves to the root, then back from the root to the leaves. Each edge is used once in each direction. So all marginals together cost only about twice as much as one.

*The lawn as an example.* Its factor graph is a tree. There, messages go between circles and squares. A circle sends to a square the product of the messages from its other squares. A square multiplies its table by the messages from its other circles and sums them out. With the evidence "slippery", the last square sends to wet the message (0.2, 0.8) for dry and wet grass. Sprinkler sends (0.5, 0.5). The square of the wet table combines both and sends to rain (0.44, 0.74). Rain multiplies by its own table (0.8, 0.2) and gets the weights 0.352 and 0.148. These are exactly the numbers of the elimination. A message is an elimination that is remembered.

*Practical points.* Only ratios within a message count, so divide each message by its sum; otherwise the numbers become too small on large trees. If a node has many neighbours, build the product "all except $j$" from products over the first and over the last neighbours. Dividing the full product by one message is dangerous, because the message may contain a zero.

**Worked example with hard evidence.** Let binary center $C$ link to leaves $A,B,D$. The edge between $C$ and $A$ permits equality only, and the unary weight at $A$ is $(0,1)$, corresponding to observing $A=1$. The edge tables for $B$ and $D$ have rows for $C$ and columns for their leaf:

```math
\psi_{CB}=\begin{bmatrix}2&1\\1&3\end{bmatrix},
\qquad
\psi_{CD}=\begin{bmatrix}1&4\\2&1\end{bmatrix}.
```

Every other unary weight is one. The inward message from A is $(0,1)$. To get B's message, sum over B, which gives the row sums $(3,4)$. D sends $(5,3)$. Multiplying these vectors at C gives $(0,12)$, so the normalizer is 12 and $C=1$ has probability one. B consequently has marginal $(1,3)/4$, and D has marginal $(2,1)/3$. If separate evidence forces $C=0$, both weights at C vanish. The evidence has probability zero under this model. Dividing by the sum or adding an arbitrary epsilon would hide the fact that the conditional distribution is undefined. The implementation laboratory compares these messages and three elimination orders with enumeration.

### Maximum instead of sum

For the most probable configuration, replace every sum by a maximum. The derivation stays word for word the same, because for nonnegative $a$ the maximum has the same property as the sum: $\max(ab,ac)=a\max(b,c)$. This is the **max-product** algorithm. With logarithms the products become sums, and it is called **max-sum**. Each message also remembers *which* value gave the maximum, so that the best configuration can be read off at the end by going backwards. On a chain this is the Viterbi algorithm.

*By hand.* With a slippery path, the best sprinkler and wet values for rain have the weight $\max(1.0\cdot0.8\cdot0.5,\ldots)=0.4$, so rain gets 0.2 · 0.4 = 0.08. Without rain the best is "sprinkler, wet" with 0.5 · 0.7 · 0.8 = 0.28, times 0.8 gives 0.224. So the best explanation is no rain, sprinkler on, grass wet. Its posterior probability is $0.224/0.5=0.448$. More than half of the probability lies on other explanations, which is worth saying when somebody asks for "the" explanation.

If two values are equally good, choose the values by following the stored arrows. Reading the maximum of every node separately can mix two different best configurations into one that is not good at all.

### Junction trees: exact inference with loops

On a graph with loops one can still pass messages exactly, if the nodes of the tree are *groups* of variables. Take four gardens in a ring A–B–C–D, with the potentials 3 and 1. We add the edge between B and D, a **chord**, so that no loop with more than three nodes lacks one. This is called **triangulation**. Now there are two cliques, ABD and BCD. We connect them and note what they share: B and D, the **separator**.

Clique ABD sums out A and sends a table over B and D. If B and D are equal, the entry is 3 · 3 + 1 · 1 = 10. If they differ, it is 3 · 1 + 1 · 3 = 6. Clique BCD does the same with C. The total is $2\cdot10^2+2\cdot6^2=272=Z$, and opposite gardens agree with probability $200/272=0.735$.

This is the **junction tree algorithm**: make an undirected graph, add chords, build a tree of the cliques, assign each factor to a clique that contains it, and pass messages twice. The tree must have the **running intersection property**: if a variable appears in two cliques, it appears in every clique on the way between them. Otherwise the tree would treat the two appearances as different variables. Such a tree exists exactly for triangulated graphs. The largest clique has the size of the treewidth plus one if the chords are chosen optimally, so the cost is the same exponential as in elimination. The advantage is that one double pass gives the marginals of all cliques, and new evidence can be added without starting again.

### Where exact methods are used

Exact inference is the normal case for chains and trees: hidden Markov models, Kalman filters, CRF taggers, parsers with grammars, phylogenetic trees. It is also used for expert systems and fault trees with small treewidth. **Probabilistic circuits** take the idea further. They are networks of sums and products with structural conditions that guarantee that marginals cost one pass, whatever the graph would look like. For models in which everything depends on everything, such as dense images or posteriors of neural networks, one needs approximations.

### Approximate inference

There are two ways to give up exactness. One replaces the hard distribution by a simpler one, or the hard calculation by a simpler one, and gets a fast answer with an error that does not go away. The other draws random configurations and averages; its error does go away, but perhaps very slowly. We try the main methods on the ring of three gardens, where we know the truth, and then let them race on a grid.

## Loops: messages, mean field and sampling

### One piece of evidence in a ring

Somebody looks at the first garden and reports that wet is twice as likely as dry. We add the potential (1, 2) to garden 1. The weights with a wet first garden double, so $Z=36+2\cdot36=108$, and garden 1 is wet with probability $2/3$. Garden 2 equals garden 1 with weight 60 of 72. So it is wet with probability $\frac23\cdot\frac{60}{72}+\frac13\cdot\frac{12}{72}=0.611$, and the same holds for garden 3.

**Loopy belief propagation** ignores that there is a loop. It uses the message formula for trees, starts with neutral messages (1, 1) and repeats all updates until nothing changes. Garden 1 sends its evidence through the table with 3 and 1: $(1\cdot3+2\cdot1,\thinspace1\cdot1+2\cdot3)=(5,7)$, normalized (0.417, 0.583). Garden 2 passes it on to garden 3, weakened to (0.458, 0.542). Garden 3 passes it on to garden 1, weakened again, to (0.479, 0.521). And now garden 1 hears from garden 3: "I also think that you are wet." But this is its own evidence, which has travelled around the ring. Garden 1 takes it as a second witness. The iteration converges, to these values:

| Method | Garden 1 wet | Gardens 2 and 3 wet |
|---|---:|---:|
| Exact | 0.667 | 0.611 |
| Loopy belief propagation | 0.707 | 0.638 |
| Mean field | 0.896 | 0.832 |
| Gibbs, 20,000 sweeps | 0.662 | 0.609 |

The messages double-count, and the result is too sure. In this example the error is small, because each step around the ring multiplies the message strength by about one half. With stronger potentials it grows. A converged iteration does *not* prove that the marginals are right. It only says that the messages agree with each other.

```python
# Three gardens in a ring: the exact answer, loopy messages, mean field and Gibbs.
import itertools
import numpy as np
same = np.array([[3.0, 1.0], [1.0, 3.0]])
evidence = [np.array([1.0, 2.0]), np.ones(2), np.ones(2)]

table = np.zeros((2, 2, 2))
for x in itertools.product((0, 1), repeat=3):
    table[x] = np.prod([evidence[i][x[i]] * same[x[i], x[(i + 1) % 3]]
                        for i in range(3)])
exact = [table.sum((1, 2))[1], table.sum((0, 2))[1], table.sum((0, 1))[1]]
print("Z = %.0f, exact P(wet):   " % table.sum(), np.round(exact / table.sum(), 3))

m = {(i, j): np.ones(2) / 2 for i in range(3) for j in range(3) if i != j}
for step in range(100):
    new = {}
    for i, j in m:
        other = 3 - i - j                               # the third garden
        t = (evidence[i] * m[other, i]) @ same
        new[i, j] = t / t.sum()
    m = new
belief = [evidence[i] * m[(i + 1) % 3, i] * m[(i + 2) % 3, i] for i in range(3)]
print("loopy belief propagation:", np.round([b[1] / b.sum() for b in belief], 3))

q = np.full(3, 0.5)
for step in range(200):
    for i in range(3):
        others = [q[j] for j in range(3) if j != i]
        # Expected log weight of wet minus dry.
        gain = np.log(evidence[i][1] / evidence[i][0])
        gain += sum((2 * p - 1) * np.log(3) for p in others)
        q[i] = 1 / (1 + np.exp(-gain))
print("mean field:              ", np.round(q, 3))

rng = np.random.default_rng(48)
x, count = np.zeros(3, int), np.zeros(3)
for sweep in range(20_000):
    for i in range(3):
        w = evidence[i] * same[:, x[i - 1]] * same[:, x[(i + 1) % 3]]
        x[i] = rng.random() < w[1] / w.sum()
    count += x
print("Gibbs, 20,000 sweeps:    ", np.round(count / 20_000, 3))
```

Loopy belief propagation is nevertheless a success story. Iterative decoders for turbo codes and low-density parity-check codes, which are used in mobile phones, wireless networks and satellites, are belief propagation on graphs whose loops are long. [Murphy, Weiss and Jordan (1999)](https://arxiv.org/abs/1301.6725) tried it on other networks. It often converged and was then a good approximation, but on a large medical network it oscillated and had no obvious relation to the right answer.

### Mean field

The second method looks for the best distribution in a simple class. The simplest class treats all variables as independent: $q(x)=\prod_iq_i(x_i)$. "Best" means the smallest Kullback–Leibler divergence $\mathrm{KL}(q\Vert p)$ (Chapter 3). Hold all factors fixed except one and ask for the best $q_i$. The divergence, as a function of $q_i$, is

```math
\sum_{x_i}q_i(x_i)\log q_i(x_i)-\sum_{x_i}q_i(x_i)\thinspace\mathbb E_{q_{-i}}[\log p(x)]+\text{constant},
```

where $\mathbb E_{q_{-i}}$ is the average over all other variables. This is itself a divergence between $q_i$ and the distribution proportional to $\exp\mathbb E_{q_{-i}}[\log p(x)]$. It is smallest when the two are equal:

```math
q_i(x_i)\propto\exp\mathbb{E}_{q_{-i}}[\log p(x)].
```

So each variable sees the *average* log potential of its neighbours. For the gardens, a neighbour that is wet with probability $q$ adds $(2q-1)\log3$ to the log-odds of "wet". We repeat this update for one garden after the other. The objective never gets worse, so the iteration converges.

The table shows the result: 0.896, much too sure. The reason is a feedback. Garden 1 is a little more wet than dry. This pulls garden 2, which pulls garden 3, and both pull garden 1 again, each time with an average instead of a random value. In truth there are two groups of likely configurations, all wet and all dry. A product distribution cannot be "either all wet or all dry", because this is a dependence. The divergence $\mathrm{KL}(q\Vert p)$ punishes $q$ for placing mass where $p$ has little, so $q$ settles on one of the two groups. This behaviour is called **mode-seeking**. Q4 below shows the same effect for the variance of a Gaussian.

**Structured mean field** keeps some dependence, for instance complete rows of a grid, and does exact inference inside each piece. Neural networks that output the factors of $q$ lead to amortized inference, which we meet at the end of the chapter.

### Sampling

**Gibbs sampling** visits one variable after the other and draws a new value from its distribution given all the others. This needs only the Markov blanket. In the ring, if garden 2 is wet and garden 3 is dry, garden 1 gets the weights 1 · 1 · 3 = 3 for dry and 2 · 3 · 1 = 6 for wet, so it becomes wet with probability $2/3$. After many sweeps, the share of time in which garden 1 was wet approaches the true marginal.

*Why is the target preserved?* Suppose the present configuration is already a sample from $p$. If we erase $x_i$, the rest is a sample from the marginal of the rest. If we then draw $x_i$ from its true conditional distribution, the pair is again a sample from $p$. So $p$ is a fixed point of the procedure. If every configuration can be reached from every other, it is the only one (Chapter 3).

Methods of this kind, which walk through the configurations in a random chain, are called **Markov chain Monte Carlo** (MCMC). Their weakness is slow **mixing**. If all lawns are wet and the potentials are strong, each single garden wants to stay wet, although "all dry" is equally good. A sampler that changes one variable at a time rarely crosses from one group to the other. Remedies are updating a whole block of variables at once, for instance a tree inside the graph by forward and backward messages; **Metropolis–Hastings** with proposals that change much; **tempering**, which also runs chains with weaker potentials; and, for continuous variables, **Hamiltonian Monte Carlo** (Chapter 55). For ordinary forward sampling in a Bayesian network with evidence, draw everything in the direction of the arrows and weigh each run by the probability of the evidence. This is **likelihood weighting**. It works well if the evidence is not too surprising.

**Expectation propagation** is a third family. It approximates each factor by a simple function, one at a time, in the context of the others, and keeps the mean and the variance right instead of minimizing $\mathrm{KL}(q\Vert p)$. Loopy belief propagation is a special case of it.

### An experiment: equal time for three methods

Textbooks often say: belief propagation is accurate for weak couplings, mean field is fast and rough, and sampling is exact but slow. Is that so if each method gets the same time? We take a $10\times10$ grid of $\pm1$ variables with small random fields. The couplings all have the same strength $J$. In one half of the experiments they all favour equality, in the other half the signs are random, so that some neighbours want to differ. The exact marginals come from a forward and backward pass over the rows with 1,024 states each. Each method runs for 0.02 and for 0.2 seconds on the same processor. Belief propagation uses damping, which is explained below. Gibbs runs 20 chains at once.

```python
# Same time for three methods: which one is closest to the exact marginals?
import time
import numpy as np
SIDE = 10
bits = 2 * ((np.arange(2 ** SIDE)[:, None] >> np.arange(SIDE)) & 1) - 1.0

def exact(h, right, down):
    """Exact P(x=1): forward-backward over the rows, 1024 states per row."""
    inside = [np.exp(bits @ h[r] + (bits[:, 1:] * bits[:, :-1]) @ right[r])
              for r in range(SIDE)]
    def push(v, j):                                     # couple two rows, bit by bit
        v = v.reshape((2,) * SIDE)
        for c in range(SIDE):
            k = np.exp(j[c] * np.array([[1, -1], [-1, 1]]))
            v = np.moveaxis(np.tensordot(k, v, (1, SIDE - 1 - c)), 0, SIDE - 1 - c)
        v = v.reshape(-1)
        return v / v.max()
    up, low = [np.ones(2 ** SIDE)], [np.ones(2 ** SIDE)]
    for r in range(SIDE - 1):
        up.append(push(up[-1] * inside[r], down[r]))
        low.append(push(low[-1] * inside[-1 - r], down[SIDE - 2 - r]))
    p = [up[r] * inside[r] * low[SIDE - 1 - r] for r in range(SIDE)]
    return np.array([(v / v.sum()) @ (bits > 0) for v in p])

def around(right, down):
    """Couplings to the neighbour above, below, left, right; zero at the border."""
    j = np.zeros((4, SIDE, SIDE))
    j[0, 1:], j[1, :-1] = down, down
    j[2, :, 1:], j[3, :, :-1] = right, right
    return j

def look(x):
    """Values of the four neighbours of every site."""
    y = np.zeros((4,) + x.shape)
    y[0][..., 1:, :], y[1][..., :-1, :] = x[..., :-1, :], x[..., 1:, :]
    y[2][..., :, 1:], y[3][..., :, :-1] = x[..., :, :-1], x[..., :, 1:]
    return y

black = np.indices((SIDE, SIDE)).sum(0) % 2 == 0

def mean_field(h, j, rng):
    m = 0.01 * rng.normal(size=h.shape)
    while True:
        for color in (black, ~black):
            m = np.where(color, np.tanh(h + (j * look(m)).sum(0)), m)
        yield (1 + m) / 2

def belief_propagation(h, j, rng):
    # u[d] is the message, as a field, that comes from neighbour d.
    u, back = np.zeros_like(j), [1, 0, 3, 2]
    while True:
        cavity = h + u.sum(0) - u                        # without the message from d
        sent = np.stack([look(cavity[back[d]])[d] for d in range(4)])
        u = 0.5 * u + 0.5 * np.arctanh(np.tanh(j) * np.tanh(sent))
        yield (1 + np.tanh(h + u.sum(0))) / 2

def gibbs(h, j, rng, chains=20):
    x = rng.choice([-1.0, 1.0], (chains, SIDE, SIDE))
    total, n = np.zeros((SIDE, SIDE)), 0
    jj = j[:, None]
    while True:
        for color in (black, ~black):
            p = 1 / (1 + np.exp(-2 * (h + (jj * look(x)).sum(0))))
            x = np.where(color, 2.0 * (rng.random(x.shape) < p) - 1, x)
            total += np.where(color, p.sum(0), 0.0)      # average p, not x
        n += chains
        yield total / n

def race(method, h, j, rng, truth, budget=(0.02, 0.2)):
    errors, start, run = [], time.perf_counter(), method(h, j, rng)
    for limit in budget:
        while time.perf_counter() - start < limit:
            p = next(run)
        errors.append(np.abs(p - truth).mean())
    return errors

methods = {"mean field": mean_field, "loopy BP": belief_propagation, "Gibbs": gibbs}
race_result = {}
for signs in ("same sign", "mixed signs"):
    for strength in (0.1, 0.3, 0.5, 0.8):
        rows = {name: [] for name in methods}
        for seed in range(12):
            rng = np.random.default_rng([48, seed])
            h = rng.normal(0, 0.2, (SIDE, SIDE))
            right = strength * np.ones((SIDE, SIDE - 1))
            down = strength * np.ones((SIDE - 1, SIDE))
            if signs == "mixed signs":
                right = right * rng.choice([-1, 1], right.shape)
                down = down * rng.choice([-1, 1], down.shape)
            truth = exact(h, right, down)
            for name, method in methods.items():
                rows[name].append(race(method, h, around(right, down), rng, truth))
        race_result[signs, strength] = {k: np.array(v) for k, v in rows.items()}
        print("%-11s J=%.1f" % (signs, strength), end="")
        for name, e in rows.items():
            e = np.array(e)
            print(" | %s %.3f, %.3f (+-%.3f)" % (name, *e.mean(0),
                  e[:, 1].std(ddof=1) / 12 ** 0.5), end="")
        print()
```

The table shows the mean absolute error of $P(x_i=1)$ over all nodes, averaged over 12 random grids, after 0.2 seconds, with the result after 0.02 seconds in brackets where it differs.

| Couplings | $J$ | Mean field | Loopy BP | Gibbs |
|---|---:|---:|---:|---:|
| Equal signs | 0.1 | 0.003 | 0.000 | 0.000 (0.001) |
| Equal signs | 0.3 | 0.147 | 0.008 | 0.002 (0.005) |
| Equal signs | 0.5 | 0.294 | 0.194 | 0.013 (0.070) |
| Equal signs | 0.8 | 0.398 | 0.203 | 0.298 (0.298) |
| Random signs | 0.1 | 0.003 | 0.000 | 0.000 (0.001) |
| Random signs | 0.3 | 0.064 | 0.002 | 0.001 (0.004) |
| Random signs | 0.5 | 0.258 | 0.016 | 0.003 (0.010) |
| Random signs | 0.8 | 0.317 | 0.118 (0.128) | 0.010 (0.039) |

The usual story is only partly right. In the very weak case belief propagation wins. But already for $J=0.3$ and equal signs, Gibbs sampling has the smaller error after 20 milliseconds, and with time it gets better while the two others have reached their final error. The sampler was not slow here, because all black fields of a chessboard can be updated together. Where sampling is said to fail, it did fail: for strong equal couplings each chain quickly settles in one of the two groups and stays there, and ten times more time changes nothing. There belief propagation has the smallest error, but it varies strongly between the grids (standard error 0.07), because it chooses one of the two groups and is sometimes lucky.

What this does not show: other graphs, other fields, other programs. The times were measured with one implementation in NumPy on a processor that also did other work, so a repetition gives slightly different numbers. In a second complete run the entries of Gibbs changed by up to 0.017 after 0.02 seconds and by up to 0.003 after 0.2 seconds, those of belief propagation for random signs and $J=0.8$ by up to 0.008, because the messages there never settle on most grids (in a separate check they still oscillated after 3,000 rounds on 10 of the 12). No conclusion changed. A graph with long loops and few neighbours, as in decoding, favours belief propagation. For a single problem of your own, the practical advice is to run two methods with different weaknesses and to distrust both if they disagree.

## Exponential families and inference as optimisation

All these methods can be seen as solutions of *one* optimization problem that has been simplified in different ways. This view explains their errors, gives bounds, and is the common language of the literature. It follows Wainwright and Jordan (2008).

### Moments are derivatives of the log-partition function

Write the weight of a configuration as $e^{\theta^\top\phi(x)}$. The vector $\phi(x)$ lists features of the configuration. In the ring these could be three numbers, "gardens 1 and 2 are equal", "2 and 3 are equal", "3 and 1 are equal", each 1 or 0. The vector $\theta$ contains the corresponding strengths, here $\log3$ for each. A family of this form is an **exponential family**, $\phi$ is its **sufficient statistic**, and $\theta$ are the **natural parameters**:

```math
p_\theta(x)=\exp\big(\theta^\top\phi(x)-A(\theta)\big),\qquad A(\theta)=\log\sum_x\exp\big(\theta^\top\phi(x)\big)=\log Z(\theta).
```

Now differentiate $A$. The derivative of a logarithm is one over its argument times the inner derivative:

```math
\nabla A(\theta)=\sum_x\frac{e^{\theta^\top\phi(x)}}{Z}\phi(x)=\mathbb E_\theta[\phi(X)],\qquad \nabla^2A(\theta)=\mathrm{Cov}_\theta[\phi(X)].
```

*In words:* the slope of $\log Z$ in the direction of one parameter is the expected value of its feature. If the feature is an indicator such as "garden 1 is wet", the slope is a marginal probability. *Computing marginals and differentiating* $\log Z$ *are the same task.* For the second formula, differentiate the fraction once more; the result is $\mathbb E[\phi\phi^\top]-\mathbb E[\phi]\mathbb E[\phi]^\top$. A covariance matrix has no negative direction, so $A$ is convex.

*Check with the ring.* With $\theta$ for all three edges, $Z=2e^{3\theta}+6e^{\theta}$. The derivative of $\log Z$ is $(6e^{3\theta}+6e^\theta)/Z$. At $e^\theta=3$ this is $(162+18)/72=2.5$, the expected number of equal pairs. Directly: three equal pairs with probability 0.75 and one with probability 0.25 give 2.25 + 0.25 = 2.5.

**Learning an undirected model.** For data $x^{(1)},\ldots,x^{(N)}$, the mean log-likelihood is $\theta^\top\bar\phi-A(\theta)$, where $\bar\phi$ is the average of the features over the data. Its gradient is $\bar\phi-\mathbb E_\theta[\phi]$: observed features minus expected features. At the optimum both agree, which is called **moment matching**. The function is concave, so there are no bad local optima. The difficulty is that every gradient step needs the expected features, and these need inference. In a Bayesian network, learning was counting. Here it is an iteration with inference inside, even with complete data.

Two shortcuts avoid $Z$. The **pseudo-likelihood** (Besag, 1975) replaces the likelihood by $\sum_i\log p_\theta(x_i\mid x_{-i})$, in which each term is normalized over a single variable. If the model is right, it finds the true parameters with enough data. **Contrastive divergence** estimates the expected features with a few Gibbs steps that start at the data. It is cheap and biased (Chapter 22).

### Inference as maximising entropy plus expected energy

Take any distribution $q$ over configurations and write out its divergence from the model, using $\log p_\theta=\theta^\top\phi-A$:

```math
\mathrm{KL}(q\Vert p_\theta)=\sum_xq(x)\log\frac{q(x)}{p_\theta(x)}=A(\theta)-\big(\theta^\top\mathbb E_q[\phi]+H(q)\big)\ge0,
```

where $H(q)=-\sum_xq(x)\log q(x)$ is the entropy. Rearranged: for every $q$, the number $\theta^\top\mathbb E_q[\phi]+H(q)$ is at most $\log Z$, and it is equal to $\log Z$ exactly for $q=p_\theta$. So

```math
\log Z(\theta)=\max_q\big\lbrace\theta^\top\mathbb E_q[\phi]+H(q)\big\rbrace .
```

*In words:* find the distribution that puts its mass on high weights but stays as spread out as possible. The best compromise is the model itself. So inference is optimization. Unfortunately the unknown $q$ has as many entries as the table that we wanted to avoid.

The first term depends on $q$ only through the expected features $\mu=\mathbb E_q[\phi]$, which are also called **mean parameters**. The set of all $\mu$ that some distribution can produce is the **marginal polytope** $\mathcal M$. It is the convex hull of the feature vectors of all configurations. We may therefore optimize over $\mu\in\mathcal M$, with the largest entropy that is possible for each $\mu$. This is exact and still useless, for two reasons: describing $\mathcal M$ needs exponentially many inequalities, and the entropy as a function of $\mu$ has no simple formula. *Each approximate method replaces one of these two things, or both.*

**Mean field** restricts $q$ to products. Each product is a real distribution, so its value is a true lower bound on $\log Z$. But the set of products is not convex, and there can be several local optima. For the Ising model $p(x)\propto\exp(\sum_ih_ix_i+\sum_{(i,j)}J_{ij}x_ix_j)$ with $x_i=\pm1$, describe $q_i$ by its mean $m_i$. The first term is $\sum_ih_im_i+\sum_{(i,j)}J_{ij}m_im_j$, because means of products factorize. The entropy of one factor has the derivative $-\mathrm{artanh}(m_i)$ with respect to $m_i$. Setting the total derivative to zero gives

```math
m_i=\tanh\Big(h_i+\sum_{j\in N(i)}J_{ij}m_j\Big).
```

Each node feels its own field and the *mean* of its neighbours. With one evidence of 2 to 1 and $J=0.549$, this is the update that we ran on the gardens.

**The Bethe approximation** keeps beliefs $b_i(x_i)$ for the nodes and $b_{ij}(x_i,x_j)$ for the edges. It makes two replacements. First, instead of asking that some joint distribution has these marginals, it only asks that each edge belief has the right node beliefs as its marginals. This larger set is the **local polytope** $\mathcal L$. Second, it uses the **Bethe entropy**, which is right for trees. On a tree the joint distribution can be written with its own marginals, $p(x)=\prod_ip_i(x_i)\prod_{(i,j)}\frac{p_{ij}(x_i,x_j)}{p_i(x_i)p_j(x_j)}$. This follows from the chain rule, starting at the root. Taking minus the expected logarithm gives

```math
H_{\mathrm B}(b)=\sum_iH(b_i)-\sum_{(i,j)}I(b_{ij})=\sum_{(i,j)}H(b_{ij})-\sum_i(d_i-1)H(b_i),
```

where $I$ is the mutual information of the two ends of an edge and $d_i$ the number of neighbours of node $i$. On graphs with loops one simply uses the same formula, although it is no longer the entropy of anything.

**Loopy belief propagation solves this problem.** Yedidia, Freeman and Weiss (2005) showed that its fixed points are exactly the stationary points of the **Bethe free energy** $F_{\mathrm B}(b)=-\theta^\top b-H_{\mathrm B}(b)$ on $\mathcal L$. The derivation is a calculation with Lagrange multipliers. Give each consistency condition $\sum_{x_j}b_{ij}(x_i,x_j)=b_i(x_i)$ a multiplier $\lambda_{ji}(x_i)$ and set the derivatives to zero. One finds, after collecting terms,

```math
b_i\propto\phi_i\prod_{j\in N(i)}m_{j\to i},\qquad b_{ij}\propto\psi_{ij}\phi_i\phi_j\prod_{k\ne j}m_{k\to i}\prod_{l\ne i}m_{l\to j},
```

where the multipliers appear as logarithms of (products of) messages. Now insert these into the consistency condition, and the message update of belief propagation comes out. We have left out the bookkeeping of the multipliers.

Three consequences are frequent follow-up questions. The local polytope is larger than the marginal polytope if there are loops, so the beliefs may belong to *no* joint distribution at all. In a ring of three, for example, the statement "each pair differs with certainty" is consistent on every edge, but no three yes-or-no values can all differ from each other. Second, $H_{\mathrm B}$ is not concave in general, so there can be several fixed points, or none that the iteration reaches. Third, $-F_{\mathrm B}$ at a fixed point is an estimate of $\log Z$ and in general neither an upper nor a lower bound. For binary variables whose potentials favour agreement it is a lower bound. [Ruozzi, 2012](https://papers.nips.cc/paper_files/paper/2012/hash/03afdbd66e7929b125f8597834fa83a4-Abstract.html). **Tree-reweighted** belief propagation (Wainwright, Jaakkola and Willsky, 2005) replaces the entropy by an average of tree entropies. This is concave, has one optimum, and gives an upper bound on $\log Z$.

| Method | Set of beliefs | Entropy | What we get for $\log Z$ |
|---|---|---|---|
| Exact | marginal polytope | true | the value |
| Mean field | products only | true for products | lower bound |
| Bethe, loopy BP | local polytope | tree formula | estimate |
| Tree-reweighted | local polytope | average over trees | upper bound |

**When does loopy belief propagation converge?** The iteration certainly converges, to a single fixed point, if each round shrinks the differences between two sets of messages. For binary variables with pair potentials, Mooij and Kappen (2005) gave a condition of this kind. Make a matrix with one row and column for each directed edge. The entry from edge $k\to i$ to edge $i\to j$, with $k\ne j$, is $\tanh\vert J_{ik}\vert$. If the largest absolute eigenvalue (the spectral radius) is below one, the iteration converges. In words: a message that travels around the loops is weakened faster than it is copied. In our ring, every directed edge has one successor, so the radius is $\tanh0.549=0.5$. The condition is sufficient, not necessary.

If the messages oscillate, **damping** helps: take a mixture $m\leftarrow(1-\lambda)F(m)+\lambda m$ of the new and the old messages, with $\lambda$ between 0 and 1. The fixed points stay the same, but the jumps become smaller.

### Laboratory: exact, Bethe and mean-field inference on a frustrated grid

The laboratory builds an Ising model on a $3\times3$ grid with random fields and couplings with random signs. Such a model is called **frustrated**, because not all wishes can be fulfilled at once. With 512 configurations, everything can be enumerated. The table shows the largest error of a marginal, and the estimates of $\log Z$.

| Strength | BP error (rounds) | Damped BP error | Mean-field error | True $\log Z$ | Bethe | Mean-field bound | Radius |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.0001 (11) | 0.0001 | 0.0047 | 6.5461 | 6.5461 | 6.4921 | 0.173 |
| 0.3 | 0.0029 (22) | 0.0029 | 0.0813 | 6.9648 | 6.9631 | 6.4873 | 0.505 |
| 0.6 | 0.0176 (62) | 0.0176 | 0.3780 | 8.4121 | 8.4085 | 7.4078 | 0.930 |
| 1.0 | 0.3510 (not converged) | 0.0464 | 0.4171 | 11.4116 | 11.2357 | 10.5470 | 1.319 |

At strength 1.0 the plain iteration did not converge in 500 rounds. With damping it converged in 610 rounds, to beliefs that are off by 0.046. The Bethe column belongs to the undamped run, so its last entry is not a value at a fixed point. The radius was below one exactly where plain belief propagation converged and above one where it failed. Four cases are no proof that this is always so. The last line of the output checks the identity of the first section: the numerical derivative of $\log Z$ with respect to each field equals the exact mean of the node, up to $5\cdot10^{-9}$.

```python
def chapter48_variational_lab():
    import itertools
    import numpy as np
    rng = np.random.default_rng(4801)
    n = 9
    edges = [(r * 3 + c, r * 3 + c + 1) for r in range(3) for c in range(2)] + \
            [(r * 3 + c, (r + 1) * 3 + c) for r in range(2) for c in range(3)]
    h = rng.normal(0, 0.3, n)
    sign = rng.choice([-1.0, 1.0], len(edges))
    states = np.array(list(itertools.product([-1, 1], repeat=n)), dtype=float)

    def exact(J, h=h):
        energy = states @ h + sum(J[k] * states[:, i] * states[:, j] for k, (i, j) in enumerate(edges))
        logz = np.logaddexp.reduce(energy)
        return np.exp(energy - logz) @ (states > 0), logz

    def loopy(J, damping=0.0, iters=500, tol=1e-10):
        vals = np.array([-1.0, 1.0]); nbr = {i: [] for i in range(n)}; pot = {}
        for k, (i, j) in enumerate(edges):
            nbr[i].append(j); nbr[j].append(i)
            pot[(i, j)] = np.exp(J[k] * np.outer(vals, vals)); pot[(j, i)] = pot[(i, j)].T
        phi = np.exp(np.outer(h, vals))
        m = {key: np.full(2, 0.5) for key in pot}
        for it in range(iters):
            new = {}
            for (i, j) in pot:
                prod = phi[i].copy()
                for k in nbr[i]:
                    if k != j: prod = prod * m[(k, i)]
                msg = prod @ pot[(i, j)]; msg = msg / msg.sum()
                new[(i, j)] = (1 - damping) * msg + damping * m[(i, j)]
            delta = max(np.abs(new[key] - m[key]).max() for key in m); m = new
            if delta < tol: break
        b = np.array([phi[i] * np.prod([m[(k, i)] for k in nbr[i]], axis=0) for i in range(n)])
        b = b / b.sum(1, keepdims=True)
        bethe = 0.0                                                   # -F_Bethe from node and edge beliefs
        for (i, j) in edges:
            ci = phi[i] * np.prod([m[(k, i)] for k in nbr[i] if k != j], axis=0)
            cj = phi[j] * np.prod([m[(k, j)] for k in nbr[j] if k != i], axis=0)
            bij = pot[(i, j)] * np.outer(ci, cj); bij = bij / bij.sum()
            bethe += np.sum(bij * np.log(pot[(i, j)] * np.outer(phi[i], phi[j]))) - np.sum(bij * np.log(bij))
        for i in range(n):
            bethe += (len(nbr[i]) - 1) * (np.sum(b[i] * np.log(b[i])) - np.sum(b[i] * np.log(phi[i])))
        return b[:, 1], it + 1, delta < tol, bethe

    def meanfield(J, iters=500):
        W = np.zeros((n, n))
        for k, (i, j) in enumerate(edges): W[i, j] = W[j, i] = J[k]
        mu = np.zeros(n)
        for _ in range(iters):
            for i in range(n): mu[i] = np.tanh(h[i] + W[i] @ mu)
        q = (1 + mu) / 2
        entropy = -np.sum(q * np.log(q) + (1 - q) * np.log(1 - q))
        return q, h @ mu + 0.5 * mu @ W @ mu + entropy                 # lower bound on log Z

    def mooij_kappen(J):
        directed = list(edges) + [(j, i) for i, j in edges]
        w = {}
        for k, (i, j) in enumerate(edges): w[(i, j)] = w[(j, i)] = abs(J[k])
        pos = {e: a for a, e in enumerate(directed)}; A = np.zeros((len(directed), len(directed)))
        for (i, j) in directed:
            for (k, i2) in directed:
                if i2 == i and k != j: A[pos[(i, j)], pos[(k, i)]] = np.tanh(w[(k, i)])
        return np.abs(np.linalg.eigvals(A)).max()

    for scale in (0.1, 0.3, 0.6, 1.0):
        J = scale * sign
        ex, logz = exact(J)
        bp, it, conv, bethe = loopy(J)
        bpd, itd, convd, _ = loopy(J, damping=0.5, iters=5000)
        mf, bound = meanfield(J)
        print(f"|J|={scale:.1f}: BP error {np.abs(bp - ex).max():.4f} ({'converged' if conv else 'not converged'} in {it}), "
              f"damped BP {np.abs(bpd - ex).max():.4f} ({'converged' if convd else 'not converged'} in {itd}), "
              f"mean field {np.abs(mf - ex).max():.4f}; log Z {logz:.4f}, Bethe {bethe:.4f}, mean-field bound {bound:.4f}; "
              f"Mooij-Kappen radius {mooij_kappen(J):.3f}")
    J = 0.6 * sign; ex, _ = exact(J); eps = 1e-6
    grad = [(exact(J, h + eps * e)[1] - exact(J, h - eps * e)[1]) / (2 * eps) for e in np.eye(n)]
    print(f"d log Z / d h_i versus E[x_i]: max difference {np.abs(np.array(grad) - (2 * ex - 1)).max():.1e}")
chapter48_variational_lab()
```

### Laboratory: a structured exponential-family gradient

The second program checks the two derivative formulas on a chain with three binary labels. There are two features, the number of ones and the number of equal neighbours. The gradient "observed minus expected" agrees with finite differences, and the covariance matrix of the features has no negative eigenvalue. We need exactly this result for conditional random fields.

```python
def structured_depth_checks():
    import itertools
    import numpy as np
    from scipy.special import logsumexp
    paths = list(itertools.product((0, 1), repeat=3))
    features = np.array([[sum(y), sum(y[t] == y[t-1] for t in (1, 2))]
                         for y in paths], dtype=float)
    theta = np.array([0.3, -0.2])
    observed = features[3]
    def loglik(v):
        return v @ observed-logsumexp(features @ v)
    mass = np.exp(features @ theta-logsumexp(features @ theta))
    analytic = observed-mass @ features
    step = 1e-6
    finite = np.array([(loglik(theta+step*e)-loglik(theta-step*e))/(2*step)
                       for e in np.eye(2)])
    assert np.allclose(analytic, finite, atol=1e-8)
    centered = features-mass @ features
    covariance = centered.T @ (mass[:, None]*centered)
    assert np.linalg.eigvalsh(covariance).min() >= -1e-12
    print("structured depth: CRF feature expectation and PSD curvature passed")
structured_depth_checks()
```

## Hidden Markov models

### The weather behind a week of grass

So far we looked at a single morning. Now we look at many, one after the other. The weather is not drawn anew each night: after a rainy night the next one is rainy with probability 0.6, after a dry night with probability 0.1. We do not see the rain, only the grass. The sprinkler still runs on random nights, and we sum it out as before: the grass is wet with probability 0.9 after rain and 0.4 without.

This is a **hidden Markov model** (HMM). It has a hidden state $z_t$ for each time $t=1,\ldots,T$, here rain or dry, and an observation $x_t$, here wet or dry grass. The word *Markov* means that the next state depends on the present state only and not on the earlier past. Three tables describe the model. The start probabilities are $\pi_i=p(z_1=i)$, here 0.2 for rain. The **transition matrix** has the entries $A_{ij}=p(z_t=j\mid z_{t-1}=i)$, where $i$ is the old and $j$ the new state, so each row adds up to one. The **emission** probabilities are $B_j(x)=p(x_t=x\mid z_t=j)$. The joint distribution is

```math
p(x_{1:T},z_{1:T})=\pi_{z_1}B_{z_1}(x_1)\prod_{t=2}^TA_{z_{t-1}z_t}B_{z_t}(x_t),
```

where $x_{1:T}$ is short for $x_1,\ldots,x_T$. As a graph this is a chain of hidden states, and one observation hangs from each. It is a tree. So everything from the section on exact inference applies: there are cheap exact answers, and they are messages along the chain. (Our numbers fit together: if a day is rainy with probability 0.2, the next one is too, since 0.2 · 0.6 + 0.8 · 0.1 = 0.2.)

We follow three mornings: *wet, wet, dry*. There are $2^3=8$ possible weather histories. For 100 days there would be $2^{100}$.

### Forward: the state today

**Forward algorithm (filtering and likelihood).** Define $\alpha_t(j)=p(x_{1:t},z_t=j)$, the probability of the observations so far *together with* the present state $j$. For the first day $\alpha_1(j)=\pi_jB_j(x_1)$. For a later day, sum over the state of the day before. The state before influences today only through the transition, and the state today influences the grass only through the emission:

```math
\alpha_t(j)=\sum_ip(x_{1:t-1},z_{t-1}=i)\thinspace p(z_t=j\mid z_{t-1}=i)\thinspace p(x_t\mid z_t=j)=B_j(x_t)\sum_i\alpha_{t-1}(i)A_{ij}.
```

*By hand.* On day 1 the grass is wet: rain 0.2 · 0.9 = 0.18, dry 0.8 · 0.4 = 0.32. On day 2 it is wet again. For rain we need 0.18 · 0.6 + 0.32 · 0.1 = 0.14, times 0.9 gives 0.126. For dry, 0.18 · 0.4 + 0.32 · 0.9 = 0.36, times 0.4 gives 0.144. On day 3 the grass is dry: for rain (0.126 · 0.6 + 0.144 · 0.1) · 0.1 = 0.009, for dry (0.126 · 0.4 + 0.144 · 0.9) · 0.6 = 0.108.

The sum over the states gives the probability of the observations: $p(x_{1:3})=0.009+0.108=0.117$. This is the **likelihood** of the model for this week. Dividing by the sum gives the **filtering** distribution $p(z_t\mid x_{1:t})$, the best knowledge about today: rain with probability 0.36 on day 1, $0.126/0.27=0.467$ on day 2 and $0.009/0.117=0.077$ on day 3. Two wet mornings make rain more likely than one, and a dry morning almost rules it out.

Each step combines $K$ old states with $K$ new ones, if $K$ is the number of states. So the cost is $O(TK^2)$ instead of $O(K^T)$.

### Backward: the state on an earlier day

What was the weather on day 1, now that we know all three mornings? This is **smoothing**, $p(z_t\mid x_{1:T})$. We need a message from the other side. Define $\beta_t(i)=p(x_{t+1:T}\mid z_t=i)$, the probability of the *future* observations if the state today is $i$. At the end there is no future, so $\beta_T=1$. Going back one day, sum over the state of the next day:

```math
\beta_t(i)=\sum_jA_{ij}B_j(x_{t+1})\beta_{t+1}(j).
```

*By hand.* On day 2 the future is one dry morning. After rain it has the probability 0.6 · 0.1 + 0.4 · 0.6 = 0.30, after a dry day 0.1 · 0.1 + 0.9 · 0.6 = 0.55. On day 1 the values are 0.6 · 0.9 · 0.30 + 0.4 · 0.4 · 0.55 = 0.25 and 0.1 · 0.9 · 0.30 + 0.9 · 0.4 · 0.55 = 0.225.

Given the state today, the past and the future are independent. So the two messages can be multiplied:

```math
\gamma_t(i)=p(z_t=i\mid x_{1:T})=\frac{\alpha_t(i)\beta_t(i)}{p(x_{1:T})},\qquad\xi_t(i,j)=p(z_t=i,z_{t+1}=j\mid x_{1:T})=\frac{\alpha_t(i)A_{ij}B_j(x_{t+1})\beta_{t+1}(j)}{p(x_{1:T})}.
```

The first formula gives the probability of a state, the second that of a pair of neighbouring states. For day 1 we get $0.18\cdot0.25/0.117=0.385$ for rain. The filter had said 0.36 on that day. For day 2 we get $0.126\cdot0.30/0.117=0.323$, much less than the 0.467 of the filter, because the dry third morning speaks against rain the night before. This is the **forward–backward algorithm**. It is belief propagation on a chain.

### Viterbi: the best history

**Viterbi decoding.** Which complete weather history is the most probable? Replace the sum by a maximum. Let $\delta_t(j)$ be the probability of the best history that ends in state $j$ at time $t$, together with the observations. Whatever the best continuation is, its beginning must be the best way to reach its state. Therefore

```math
\delta_t(j)=B_j(x_t)\max_i\delta_{t-1}(i)A_{ij}.
```

For each $j$ and $t$ store the $i$ that gave the maximum, the **backpointer**. At the end choose the best last state and follow the pointers backwards.

*By hand.* Day 1 is as before, 0.18 and 0.32. Day 2, rain: the candidates are 0.18 · 0.6 = 0.108 from rain and 0.32 · 0.1 = 0.032 from dry. The first wins, and 0.108 · 0.9 = 0.0972. Day 2, dry: 0.072 from rain and 0.288 from dry, so 0.288 · 0.4 = 0.1152. Day 3, rain: 0.0583 · 0.1 = 0.0058, coming from rain. Day 3, dry: the candidates are 0.0972 · 0.4 = 0.0389 and 0.1152 · 0.9 = 0.1037, so 0.1037 · 0.6 = 0.0622, coming from dry. The best end is dry, and the pointers lead back over dry to dry. "No rain at all" has the posterior probability $0.0622/0.117=0.532$.

![Five mornings: the best single history says that it never rained, although rain is more probable than not on each of the first three days.](../diagrams/trellis-best-path-and-smoothing.svg)

### Filtering, smoothing, and decoding answer different questions

Now take five mornings: *wet, wet, wet, wet, dry*. The program gives the smoothed probabilities of rain 0.538, 0.591, 0.556, 0.413 and 0.093. So on each of the first three days rain is more probable than dry weather. The Viterbi algorithm nevertheless returns the history "never rain". There is no contradiction. "Never rain" is a single history and has the probability 0.221, more than any other single one. But there are many different histories with some rain on the first days, and together they weigh more.

| Question | Quantity | Algorithm | Right if you pay for |
|---|---|---|---|
| What is the state now, with the data until now? | $p(z_t\mid x_{1:t})$ | forward | online decisions |
| What was the state then, with all data? | $p(z_t\mid x_{1:T})$ | forward–backward | each wrong position |
| What was the whole history? | $\max_zp(z\mid x_{1:T})$ | Viterbi | any mistake in the sequence |
| What histories are plausible? | samples of $z_{1:T}$ | forward, then sample backward | uncertainty of a later quantity |

The last row deserves a word. To draw a complete history from the posterior, draw the last state from the last filter distribution. Then go back: given the state tomorrow, today's state has the weights "filter times transition". This is **forward filtering, backward sampling**. The program checks that the samples have the smoothed marginals.

A sequence of the most probable single states can even be *impossible*, if two neighbouring choices have a transition probability of zero.

**Worked decoding comparison.** Suppose every state emits the same observed symbol with probability one. Choose a prior and transition matrix so that the joint mass of the two states is

```math
p(z_1,z_2)=
\begin{bmatrix}
0.21&0&0.18\\
0.03&0.30&0\\
0.04&0.22&0.02
\end{bmatrix}
```

in state order A, B, C. The prior is the vector of row sums $(0.39,0.33,0.28)$, and each transition row is the corresponding row divided by its prior. Observations do not change these masses. The marginal mode at time one is A, and the column sums $(0.28,0.52,0.20)$ put the time-two mode at B. The path A→B has zero probability. Viterbi selects B→B because 0.30 is the largest joint entry. For Baum–Welch (below) on this one sequence, the expected A→B count is zero while the expected B→B count is 0.30. The same probability table supports three different outputs because each procedure answers a different question.

One warning for forecasting systems: the smoother uses the future. A smoothed state is not allowed as an input of a model that must decide at time $t$, because the later observations were not yet known. If a small delay is acceptable, one uses **fixed-lag smoothing**, $p(z_t\mid x_{1:t+L})$, which looks only $L$ steps ahead.

### Missing days, scaling and logarithms

**A missing observation** needs no imputation. If nobody looked at the grass on day 2, no emission probability applies, and we simply leave the factor out (or use the factor 1 for every state). The transition is still made. For *wet, nothing, dry* the filter says 0.28 on day 2, which is the pure prediction 0.36 · 0.6 + 0.64 · 0.1. This assumes that the reason for the gap has nothing to do with the state (Chapter 4).

**Numerical stability.** The numbers $\alpha_t$ shrink with each day. With emission probabilities around 0.1, after 400 steps they are near $10^{-400}$, which a computer stores as zero. The usual solution normalizes after every step. Let $f_t$ be the filter distribution. Compute the weights $u_t(j)=B_j(x_t)\sum_if_{t-1}(i)A_{ij}$, on the first day $\pi_jB_j(x_1)$. Their sum $c_t$ is the probability of today's observation given all earlier ones, and $f_t=u_t/c_t$. By the chain rule the likelihood is the product of the $c_t$, so

```math
\log p(x_{1:T})=\sum_t\log c_t.
```

In our example $c=(0.5,\thinspace0.54,\thinspace0.4333)$ with the product 0.117. In the backward pass, divide the step from $t+1$ to $t$ by $c_{t+1}$; then the scaled backward values times $f_t$ are directly the smoothed probabilities. If some $c_t$ is zero, the model considers the observations impossible, and there is no posterior to report.

The other solution works with logarithms and replaces sums by the **log-sum-exp** function, which subtracts the maximum before the exponential. It is slower but also handles scores that are not probabilities. The Viterbi algorithm needs no sums, so with logarithms it consists of additions and comparisons only.

**Practice.** Two hidden states have equal prior probability, and an observed symbol has likelihoods 0.8 and 0.2. The unnormalized forward weights are 0.4 and 0.1. Their sum, 0.5, is the predictive probability of the symbol. Dividing by 0.5 gives the filtered state probabilities 0.8 and 0.2. The factor 0.5 still belongs in the sequence likelihood even though the stored state vector now sums to one.

```python
# Five mornings on the lawn: filter, smoother, best path, samples, missing days.
import itertools
import numpy as np
start = np.array([0.8, 0.2])                                   # dry, rain
move = np.array([[0.9, 0.1], [0.4, 0.6]])
wet_given = np.array([0.4, 0.9])                               # P(grass wet | state)

def likelihoods(grass):
    """One row per day; None is a day without observation."""
    table = {1: wet_given, 0: 1 - wet_given, None: np.ones(2)}
    return np.array([table[g] for g in grass])

def filter_and_smooth(e):
    T = len(e)
    f, c, back = np.zeros((T, 2)), np.zeros(T), np.ones((T, 2))
    for t in range(T):
        u = e[t] * (start if t == 0 else f[t - 1] @ move)
        c[t] = u.sum()                                 # P(today | days before)
        f[t] = u / c[t]
    for t in range(T - 2, -1, -1):
        back[t] = move @ (e[t + 1] * back[t + 1]) / c[t + 1]
    return f, f * back, np.log(c).sum()

def viterbi_log(e):
    score, arrows = np.log(start) + np.log(e[0]), []
    for row in e[1:]:
        options = score[:, None] + np.log(move)
        arrows.append(options.argmax(0))
        score = options.max(0) + np.log(row)
    path = [score.argmax()]
    for a in reversed(arrows):
        path.append(a[path[-1]])
    return [int(s) for s in path[::-1]], score.max()

def sample_path(f, rng):
    """Draw a whole path from the posterior: last day first, then backwards."""
    z = [rng.choice(2, p=f[-1])]
    for t in range(len(f) - 2, -1, -1):
        w = f[t] * move[:, z[-1]]
        z.append(rng.choice(2, p=w / w.sum()))
    return z[::-1]

for grass in ([1, 1, 0], [1, 1, 1, 1, 0], [1, None, 0]):
    e = likelihoods(grass)
    f, s, ll = filter_and_smooth(e)
    path, best = viterbi_log(e)
    weights = {z: start[z[0]] * e[0, z[0]] * np.prod(
        [move[z[t - 1], z[t]] * e[t, z[t]] for t in range(1, len(e))])
        for z in itertools.product((0, 1), repeat=len(e))}
    assert np.isclose(sum(weights.values()), np.exp(ll))
    assert np.isclose(weights[tuple(path)], np.exp(best))
    assert np.isclose(max(weights.values()), np.exp(best))
    print("grass", grass, " P(grass) = %.5f" % np.exp(ll))
    print("  filter  P(rain):", f[:, 1].round(3))
    print("  smooth  P(rain):", s[:, 1].round(3))
    print("  best path", path, "with posterior probability %.3f" % np.exp(best - ll))
    rng = np.random.default_rng(1)
    draws = np.array([sample_path(f, rng) for _ in range(5000)])
    print("  mean of 5,000 sampled paths:", draws.mean(0).round(3))
```

### Baum–Welch: learning the tables

Where do the tables come from? If somebody had written down the true weather, we would count: how often was rain followed by rain, how often was the grass wet after rain. The weather is hidden, so we count in expectation, exactly as for the hidden sprinkler. For HMMs this EM algorithm is called **Baum–Welch**.

**E-step.** Run forward–backward with the present tables. The number $\gamma_t(i)$ is the expected count of "state $i$ at time $t$", and $\xi_t(i,j)$ the expected count of "a step from $i$ to $j$ at time $t$".

**M-step.** The expected complete log-likelihood is a sum of three separate parts, because the logarithm of the joint distribution is a sum:

```math
\sum_i\gamma_1(i)\log\pi_i+\sum_{i,j}\Big(\sum_{t< T}\xi_t(i,j)\Big)\log A_{ij}+\sum_{j}\sum_t\gamma_t(j)\log B_j(x_t).
```

Take one row $i$ of the transition matrix and write $n_{ij}=\sum_{t< T}\xi_t(i,j)$. We maximize $\sum_jn_{ij}\log A_{ij}$ with $\sum_jA_{ij}=1$. A Lagrange multiplier gives $n_{ij}/A_{ij}=\lambda$ and hence $A_{ij}=n_{ij}/\sum_{j'}n_{ij'}$. The other two parts have the same form. So:

```math
\pi_i=\gamma_1(i),\qquad A_{ij}=\frac{\sum_{t< T}\xi_t(i,j)}{\sum_{t< T}\gamma_t(i)},\qquad B_j(v)=\frac{\sum_t\gamma_t(j)\thinspace \mathbb{1}[x_t=v]}{\sum_t\gamma_t(j)}.
```

The symbol $\mathbb 1[\cdot]$ is 1 if the statement in brackets is true and 0 otherwise. With several sequences, add the counts of all of them before dividing. For Gaussian emissions, the last formula becomes a weighted mean and covariance, as in Chapter 10.

*By hand, for wet, wet, dry.* The expected counts of steps are:

| Step | Day 1 to 2 | Day 2 to 3 | Sum |
|---|---:|---:|---:|
| rain → rain | 0.249 | 0.065 | 0.314 |
| rain → dry | 0.135 | 0.258 | 0.394 |
| dry → rain | 0.074 | 0.012 | 0.086 |
| dry → dry | 0.542 | 0.665 | 1.206 |

The new probability of staying in rain is $0.314/(0.314+0.394)=0.443$ instead of 0.6. The new probability of wet grass after rain is $(0.385+0.323)/(0.385+0.323+0.077)=0.902$. Three mornings are of course far too few for learning. The example only shows where each number comes from.

**What to know in practice.** The likelihood never goes down, by the proof in Chapter 10, if the E-step is exact and the M-step improves its objective. The result depends on the start, so use several starts. A transition that has probability zero at the start stays zero forever, because its expected count is zero. This is useful for building in structure and harmful if it happens by accident. If a state is never visited, its row is undetermined, and one keeps the old values. Small pseudo-counts avoid zeros but change the objective, and this should be said. Compare models by the likelihood of held-out sequences. The number of states can be chosen in the same way, or with BIC as a rough guide. One can also skip EM and maximize the likelihood by gradient ascent: write the tables as softmaxes and differentiate the forward algorithm automatically. [Rabiner, §III and §V](https://www.ee.columbia.edu/~dpwe/e6820/papers/Rabiner89-hmm.pdf). **Viterbi training** (hard EM) counts along the best path instead. It is faster and optimizes another objective.

Latent-state learning adds another distinction. The guarantee of a rising likelihood assumes that the E-step computes the required posterior quantities. Approximate inference or early optimization can remove it. Even exact EM can approach a stationary point or a singular boundary, where for example the variance of a Gaussian emission goes to zero.

### Where HMMs are used

HMMs were the foundation of speech recognition, first with Gaussian mixtures as emissions and later with neural networks (Chapter 52). They were used for part-of-speech tagging and gene finding, and they are still used for segmenting time series, for market regimes, for animal behaviour, and for matching noisy GPS points to roads, where the hidden state is the road segment. The CTC loss of speech recognition is a forward algorithm on a special chain. A **factorial HMM** has several hidden chains side by side; its exact inference is exponential in their number, because observing the common output couples them, which is explaining away again.

## Hidden Markov models: durations, identifiability and spectral learning

### Durations

How long does a rainy period last in our model? Each morning it ends with probability 0.4. A state with self-transition probability $a$ therefore lasts exactly $d$ days with probability $P(d)=(1-a)a^{d-1}$. This is a **geometric distribution**. Its mean is $1/(1-a)$, here 2.5 days, and its most probable value is always *one* day, however large $a$ is.

Many real things do not behave like this. A spoken vowel, a gene or a machine cycle has a typical length, and very short ones are rare. There are two remedies. Speech recognizers put several states with the same emission in a row, so that the total duration is a sum of geometric ones with a peak away from one. A **hidden semi-Markov model** gives each state its own distribution $p_j(d)$ over durations. In the forward recursion one then sums over the previous state *and* the length of the segment that ends now. In its simple form this costs $O(TK^2D)$ for a largest duration $D$.

### Identifiability

Can the tables be recovered from observations, even with infinitely much data? At most up to the names of the states: if we exchange "rain" and "dry" everywhere, the observations have the same distribution. There are also worse cases. If two states emit the same symbols with the same probabilities, we may be unable to tell them apart at all.

A positive result holds under two conditions. Let $O$ be the matrix whose column $j$ is the emission distribution of state $j$, and suppose that these columns are linearly independent. Let $T$ be the transition matrix, now with the convention $T_{ij}=P(h_{t+1}=i\mid h_t=j)$, so that *columns* add up to one, and suppose that it is invertible. If also every state can occur at the start, the distribution of *three* consecutive observations determines the model up to the names of the states. Pairs are not enough in general.

### The spectral method

**Hsu, Kakade and Zhang (2008)** turned a closely related idea into an algorithm that has no local optima. We derive why it works.

*Step 1: write the likelihood as a product of matrices.* For each symbol $x$ define $A_x=T\thinspace\mathrm{diag}(O_{x,\cdot})$. It weighs each state by the probability of emitting $x$ and then moves on. So

```math
P(x_1,\dots,x_t)=\mathbf 1^\top A_{x_t}\cdots A_{x_1}\pi .
```

This is the forward algorithm. (The last factor contains one more transition, but adding over its result changes nothing, since the columns of $T$ add up to one.) The matrices $A_x$ are unknown, because the hidden states are.

*Step 2: the hidden coordinates do not matter.* For any invertible matrix $S$, replace $\pi$ by $S\pi$, each $A_x$ by $SA_xS^{-1}$ and $\mathbf 1^\top$ by $\mathbf 1^\top S^{-1}$. In the product all $S^{-1}S$ cancel, and every probability stays the same. So we need not find the $A_x$ themselves. Any version of them in other coordinates will do.

*Step 3: such a version can be computed from observable frequencies.* Count single symbols, pairs and triples at the start of the sequences:

```math
P_1=O\pi,\qquad P_{21}=OT\thinspace\mathrm{diag}(\pi)O^\top,\qquad P_{3x1}=OA_xT\thinspace\mathrm{diag}(\pi)O^\top,
```

where $`(P_{21})_{ij}=P(x_2=i,x_1=j)`$ and $`(P_{3x1})_{ij}=P(x_3=i,x_2=x,x_1=j)`$. The right sides follow by summing over the hidden states. Let $U$ contain the top $m$ left singular vectors of $P_{21}$, where $m$ is the number of hidden states. Then $U^\top O$ is an invertible $m\times m$ matrix. We take it as our $S$. Now write $M=T\thinspace\mathrm{diag}(\pi)O^\top$, so that

```math
U^\top P_{21}=(U^\top O)M,\qquad U^\top P_{3x1}=(U^\top O)A_xM .
```

$M$ has full row rank, so it can be removed with a pseudoinverse (written $+$): $MM^+=I$ and $((U^\top O)M)^+=M^+(U^\top O)^{-1}$. This gives

```math
B_x=(U^\top P_{3x1})(U^\top P_{21})^+=(U^\top O)A_x(U^\top O)^{-1},
```

which is $SA_xS^{-1}$. In the same way $b_1=U^\top P_1=S\pi$, and $b_\infty=(P_{21}^\top U)^+P_1$ satisfies $b_\infty^\top=\mathbf 1^\top S^{-1}$, because $\mathbf 1^\top M=\pi^\top O^\top=P_1^\top$ and hence $P_1^\top(SM)^+=\mathbf 1^\top S^{-1}$. By step 2,

```math
P(x_1,\dots,x_t)=b_\infty^\top B_{x_t}\cdots B_{x_1}b_1 .
```

The matrices $B_x$ are called **observable operators**. Counting, one singular value decomposition and a few products: no iteration and no start values. $\square$

The price is statistical. Counts from $N$ sequences have errors of order $N^{-1/2}$, the pseudoinverse multiplies them by one over the smallest singular value, and the results can be negative "probabilities". Under similar rank conditions, **tensor decomposition** recovers the tables themselves. [Anandkumar et al., 2014](https://www.jmlr.org/papers/v15/anandkumar14b.html).

### Laboratory: observable operators and durations

The laboratory builds a two-state HMM over three symbols, forms the exact moments, and compares the product of operators with the forward algorithm on all 81 sequences of length four. The largest difference was $1.7\times10^{-16}$. Estimated from 10,000 sampled triples, the largest relative error over those sequences was 0.153, and from a million triples 0.012. A hundred times more data made the error about ten times smaller, as $N^{-1/2}$ predicts. A self-transition of 0.85 gave a mean duration of 6.667 steps, while the most likely duration is one step, with probability 0.15.

```python
def chapter48_spectral_hmm_lab():
    import itertools
    import numpy as np
    rng = np.random.default_rng(4806)
    m, n = 2, 3
    T = np.array([[0.85, 0.25], [0.15, 0.75]])                          # T[i, j] = P(h'=i | h=j)
    O = np.array([[0.7, 0.1], [0.2, 0.3], [0.1, 0.6]])                 # O[x, j] = P(x | h=j)
    pi = np.array([0.6, 0.4])
    def forward(seq):
        a = O[seq[0]] * pi
        for x in seq[1:]: a = O[x] * (T @ a)
        return a.sum()
    def operators(P1, P21, P3x1):
        U = np.linalg.svd(P21)[0][:, :m]
        return U.T @ P1, np.linalg.pinv(P21.T @ U) @ P1, [U.T @ P3 @ np.linalg.pinv(U.T @ P21) for P3 in P3x1]
    def spectral(seq, b1, binf, B):
        v = b1
        for x in seq: v = B[x] @ v
        return binf @ v
    P1 = O @ pi; P21 = O @ T @ np.diag(pi) @ O.T
    P3x1 = [O @ T @ np.diag(O[x]) @ T @ np.diag(pi) @ O.T for x in range(n)]
    ops = operators(P1, P21, P3x1); seqs = list(itertools.product(range(n), repeat=4))
    print(f"exact moments: max |spectral - forward| over {len(seqs)} sequences "
          f"{max(abs(spectral(s, *ops) - forward(s)) for s in seqs):.1e}")
    for N in (10_000, 1_000_000):
        h = (rng.random(N) < pi[1]).astype(int); X = []
        for _ in range(3):
            X.append((rng.random(N)[None] > np.cumsum(O[:, h], axis=0)).sum(0))
            h = (rng.random(N) < T[1, h]).astype(int)
        X = np.stack(X, 1)
        P1 = np.bincount(X[:, 0], minlength=n) / N
        P21 = np.zeros((n, n)); np.add.at(P21, (X[:, 1], X[:, 0]), 1); P21 /= N
        P3x1 = [np.zeros((n, n)) for _ in range(n)]
        for x in range(n):
            sel = X[:, 1] == x; np.add.at(P3x1[x], (X[sel, 2], X[sel, 0]), 1); P3x1[x] /= N
        ops = operators(P1, P21, P3x1)
        print(f"from {N:>9,} triples: max relative error {max(abs(spectral(s, *ops) - forward(s)) / forward(s) for s in seqs):.3f}")
    a = T[0, 0]; d = np.arange(1, 400)
    print(f"duration of state 0: mean {np.sum(d * (1 - a) * a ** (d - 1)):.3f} (1/(1-a) = {1 / (1 - a):.3f}), "
          f"P(d=1) = {1 - a:.2f} is the mode")
chapter48_spectral_hmm_lab()
```

### An experiment: is the spectral method better than EM?

EM can get stuck, and the spectral method cannot. Does this make it better? We draw 20 random HMMs with 3 states and 6 symbols, sample $N$ triples from each, and give the same triples to three methods: the plain frequencies of the 216 possible triples, the spectral method, and EM with 300 steps from one random start or from the best of five (chosen by training likelihood). The measure is the total variation distance to the true distribution of three symbols: half the sum of the absolute differences.

```python
# EM against the spectral method on the same triples, 20 random HMMs per size.
import itertools
import numpy as np
M, V = 3, 6                                                     # states, symbols
triples = np.array(list(itertools.product(range(V), repeat=3)))

def triple_law(pi, T, O):
    """p(x1, x2, x3); T[i, j] = P(next i | now j), O[x, j] = P(x | j)."""
    return np.einsum("j,aj,ij,bi,ki,ck->abc", pi, O, T, O, T, O)

def em(counts, rng, steps=300):
    pi, T, O = (rng.dirichlet(np.ones(k), n).T
                for k, n in ((M, 1), (M, M), (V, M)))
    pi = pi[:, 0]
    for _ in range(steps):
        # Posterior over the three hidden states for every distinct triple.
        g = np.einsum("j,aj,ij,bi,ki,ck->abcjik", pi, O, T, O, T, O)
        p = g.sum((3, 4, 5), keepdims=True)
        g *= counts[..., None, None, None] / np.maximum(p, 1e-300)
        s1 = g.sum((1, 2, 4, 5))                                # symbol by state
        s2, s3 = g.sum((0, 2, 3, 5)), g.sum((0, 1, 3, 4))
        moves = g.sum((0, 1, 2, 5)).T + g.sum((0, 1, 2, 3)).T
        pi = s1.sum(0) / s1.sum()
        T = moves / moves.sum(0)
        O = (s1 + s2 + s3) / (s1 + s2 + s3).sum(0)
    law = triple_law(pi, T, O)
    return law, (counts * np.log(np.maximum(law, 1e-300))).sum()

def spectral(counts):
    p = counts / counts.sum()
    P1, P21 = p.sum((1, 2)), p.sum(2).T
    P3x1 = p.transpose(1, 2, 0)                                 # [x2][x3, x1]
    U = np.linalg.svd(P21)[0][:, :M]
    inv = np.linalg.pinv(U.T @ P21)
    B = np.array([U.T @ P3 @ inv for P3 in P3x1])
    b1, binf = U.T @ P1, np.linalg.pinv(P21.T @ U) @ P1
    return np.einsum("i,cij,bjk,akl,l->abc", binf, B, B, B, b1)

distance = lambda p, q: 0.5 * np.abs(p - q).sum()
print("total variation distance to the true law of three symbols")
for N in (300, 3_000, 30_000, 300_000):
    rows, negative = [], 0
    for seed in range(20):
        rng = np.random.default_rng([48, seed])
        pi = rng.dirichlet(np.ones(M) * 3)
        T = 0.6 * np.eye(M) + 0.4 * rng.dirichlet(np.ones(M), M).T
        O = rng.dirichlet(np.ones(V) * 0.5, M).T
        truth = triple_law(pi, T, O)
        n = rng.multinomial(N, truth.ravel() / truth.sum()).reshape(truth.shape)
        runs = [em(n, rng) for _ in range(5)]
        best = max(runs, key=lambda r: r[1])[0]
        s = spectral(n)
        negative += s.min() < 0
        rows.append([distance(n / N, truth), distance(s, truth),
                     distance(runs[0][0], truth), distance(best, truth)])
    r = np.array(rows)
    print("N=%7d  counts %.3f | spectral %.3f (median %.3f) | EM, 1 start %.3f"
          " | EM, best of 5 %.3f | spectral has negative values in %d of 20"
          % (N, r[:, 0].mean(), r[:, 1].mean(), np.median(r[:, 1]),
             r[:, 2].mean(), r[:, 3].mean(), negative))
```

| Triples | Plain counts | Spectral | EM, one start | EM, best of five |
|---:|---:|---:|---:|---:|
| 300 | 0.261 | 0.242 | 0.106 | 0.106 |
| 3,000 | 0.085 | 0.081 | 0.042 | 0.032 |
| 30,000 | 0.026 | 0.026 | 0.035 | 0.012 |
| 300,000 | 0.009 | 0.009 | 0.019 | 0.008 |

EM with several starts was the best at every size. The spectral method was hardly better than counting triples, although it knows that there are only three hidden states. The fear of bad optima is justified, though: with one start and much data, EM was worse than plain counting, because some runs ended in a poor solution or had not finished after 300 steps, and more data cannot repair that. With 300 triples the spectral estimate contained negative "probabilities" in all 20 cases.

The experiment is kind to EM, since the model class is exactly right and the problem is small. Its measure is also kind to counting, because only triples are compared. For longer sequences counting is impossible, and both model-based methods still work. A sensible use of the spectral method is as a start value for EM.

## Linear-Gaussian state-space models and the Kalman filter

### A room temperature and a noisy thermometer

Now the hidden state is a number instead of "rain or dry". An indoor robot wants to know the temperature of a room. The temperature drifts slowly, and the thermometer is noisy. The graph is the same chain as in the hidden Markov model: a hidden state for each time, and one reading that hangs from it. The recursions are also the same: *predict* with the transition, *correct* with the observation, normalize. Only the sums over states become integrals.

In general such integrals have no formula. With linear equations and Gaussian noise they do, because a Gaussian stays a Gaussian under both steps. Then the whole belief is described by a mean and a variance. This special case is the **Kalman filter**.

We begin with one number. At the time of the first reading, but before we look at it, we believe that the temperature is 2 degrees with variance 4, so a typical error is 2 degrees. The thermometer has noise with variance 1. It shows 5. How should we combine 2 and 5? The thermometer is four times as precise as our guess, so the answer should lie closer to 5. We shall derive that the right weight on the reading is $4/(4+1)=0.8$. The new estimate is 2 + 0.8 · (5 − 2) = 4.4, and its variance falls to 0.8.

In an hour the temperature drifts by a random amount with variance 0.2. Our estimate stays 4.4, but the variance grows to 0.8 + 0.2 = 1.0. The second reading is 4. Now both sources have variance 1 and get equal weight: 4.4 + 0.5 · (4 − 4.4) = 4.2, with variance 0.5. That is the entire algorithm. The rest of the section derives it for vectors, looks backwards in time, and shows what can go wrong.

### The model

Let the state $z_t$ be a vector, such as position and velocity, and the observation $x_t$ a vector, such as position alone. Use a Gaussian prior $z_0\sim\mathcal N(m_0,P_0)$ and, for $t\ge1$, the equations

```math
z_t=Fz_{t-1}+w_t,\quad w_t\sim\mathcal N(0,Q),
\qquad
x_t=Hz_t+v_t,\quad v_t\sim\mathcal N(0,R).
```

The matrix $F$ moves the old state forward. For position and velocity with a time step of one second, it adds the velocity to the position. The matrix $H$ says what the sensor would show without noise. The **process noise** $w_t$ stands for everything that $F$ does not know, for example that the car brakes. The **measurement noise** $v_t$ is the error of the sensor. All noises are independent of each other and of the start. A known control input adds a known vector to the first equation and changes nothing else.

### Predict, then condition on the measurement

Suppose that, given all readings up to $t-1$, the state is Gaussian with mean $m_{t-1}$ and covariance $P_{t-1}$.

**Predict.** The mean of $Fz_{t-1}+w_t$ is $m^-=Fm_{t-1}$. The minus sign means "before the reading". For the covariance, the error of the prediction is $F(z_{t-1}-m_{t-1})+w_t$. The two parts are independent, so their covariances add:

```math
P^-=FP_{t-1}F^\top+Q .
```

**Correct.** We predict the reading $Hm^-$ and see $x_t$. The difference $\nu=x_t-Hm^-$ is called the **innovation**: the part of the reading that is news. It equals $H(z_t-m^-)+v_t$. Again two independent parts, so its covariance is $S=HP^-H^\top+R$. Its covariance with the state error $z_t-m^-$ is $P^-H^\top$.

We look for an estimate of the form $m=m^-+K\nu$. The matrix $K$ is the **gain**. How should we choose it? Good use of the news means that nothing predictable is left: the remaining error $e=(z_t-m^-)-K\nu$ should have no covariance with $\nu$. This covariance is $P^-H^\top-KS$. Setting it to zero gives

```math
K=P^-H^\top S^{-1},\qquad m=m^-+K(x_t-Hm^-),\qquad P=(I-KH)P^- .
```

*Why is this exactly the conditional distribution?* The error $e$ and the innovation $\nu$ are jointly Gaussian, because both are linear functions of Gaussian vectors. For jointly Gaussian vectors, zero covariance means independence. So $e$ has mean zero and covariance $P$ whatever value $\nu$ takes. Therefore the state $z_t=m+e$, given the readings, is Gaussian with mean $m$ and covariance $\mathrm{Cov}(e)$. And the covariance is $\mathrm{Cov}(e)=\mathrm{Cov}(z_t-m^-)-KSK^\top=P^--KHP^-$, using $KS=P^-H^\top$. $\square$ The mean of the conditional distribution is also the estimate with the smallest expected squared error. [Kalman, 1960](https://doi.org/10.1115/1.3662552).

In code, do not form $S^{-1}$. Solve the linear system $KS=P^-H^\top$.

**What the formula says.** In one dimension with $H=1$, the gain is $P^-/(P^-+R)$. If our prediction is uncertain compared with the sensor, the gain is near 1 and we follow the reading. If the sensor is poor, it is near 0. The innovations also give the likelihood for free: $x_t$ given the past is Gaussian with mean $Hm^-$ and covariance $S$, so the log-likelihood of the whole sequence is the sum of these terms.

Look at the covariance formulas again. They contain no reading at all. The variances, and hence the gains, can be calculated before the first measurement is taken. In a model that does not change with time they usually converge. For the thermometer the steady state satisfies $P=\frac{(P+0.2)\cdot1}{P+0.2+1}$, or $P^2+0.2P-0.2=0$, so $P=0.358$. After a few hours the filter is simply a running average with a fixed weight.

**Missing readings.** If the sensor is silent, do the prediction and leave out the correction. The mean moves with $F$, and the variance grows by $Q$ at each step. Readings at irregular times are treated in the same way: predict over the actual time difference.

**In several dimensions**, a measurement of position also corrects the *velocity*, although no sensor measures it. After one prediction, the errors of position and velocity are correlated: if the car is further than expected, it was probably faster than expected. The matrix $P^-H^\top$ contains this correlation. On the other hand, a direction of the state that never influences any reading can never be learned. One says that it is not **observable**.

### Update the covariance without subtracting nearly equal values

The short formula $P=(I-KH)P^-$ is dangerous in floating point. If the sensor is very precise, $KH$ is close to $I$, and we subtract two almost equal numbers. The result can be zero, asymmetric or even negative in some direction. A filter with a zero variance ignores all later readings, and one with a negative variance produces nonsense.

A better formula writes the remaining error as $e=(I-KH)(z_t-m^-)-Kv_t$. The two terms are independent, so their covariances add. This is the **Joseph form**:

```math
P=(I-KH)P^-(I-KH)^\top+KRK^\top.
```

It is a sum of two matrices that are both positive semidefinite, and it is correct for *any* gain, also for a slightly wrong one. For a prior variance of 1 and a measurement variance of $10^{-10}$ in float32, the gain is rounded to 1. The short form then returns zero. The Joseph form returns $1^2\cdot10^{-10}$, the right answer.

**Square-root filters** go one step further. They never store $P$, but a matrix $L$ with $P=LL^\top$. A covariance computed as $LL^\top$ cannot be negative, and $L$ needs only half as many digits, because its entries are like standard deviations instead of variances. The update uses one orthogonal transformation. Write the two sources of uncertainty side by side in one array, and rotate it from the right with an orthogonal matrix $\Theta$ until it is lower triangular:

```math
\begin{bmatrix}L_R&HL^-\\0&L^-\end{bmatrix}\Theta=\begin{bmatrix}X&0\\Y&L\end{bmatrix},\qquad L_RL_R^\top=R,\quad L^-(L^-)^\top=P^- .
```

A rotation does not change the product of an array with its own transpose. Compare the blocks of these products on both sides. The upper left block gives $XX^\top=R+HP^-H^\top=S$. The lower left gives $YX^\top=P^-H^\top$, so $K=YX^{-1}$. The lower right gives $LL^\top=P^--YY^\top=P^--KSK^\top$, which is the new covariance. So one QR factorization delivers the gain and the new square root, without ever subtracting covariances. The program below checks this against the Joseph form.

### Smooth after the last observation

The filter uses readings up to now. For the past we can do better, as with the weather. In the example, the second reading of 4 was lower than expected. This suggests that the temperature an hour ago was also a bit lower than 4.4.

Suppose somebody told us the true next state $z_{t+1}$. How would we correct our estimate of $z_t$? This is a conditioning step like the one above, with $z_{t+1}$ in the role of the reading, $F$ in the role of $H$ and $Q$ in the role of $R$. The "gain" is therefore $`G_t=P_tF^\top(P^-_{t+1})^{-1}`$, and

```math
z_t=m_t+G_t(z_{t+1}-m^-_{t+1})+e_t,\qquad \mathrm{Cov}(e_t)=P_t-G_tP^-_{t+1}G_t^\top .
```

The error $e_t$ is independent of $z_{t+1}$ and of all later readings. In truth we do not know $z_{t+1}$, but the later readings give it a mean $m^s_{t+1}$ and a covariance $P^s_{t+1}$ (s for "smoothed"). Take the mean and the covariance of the equation, given all readings:

```math
m^s_t=m_t+G_t(m^s_{t+1}-m^-_{t+1}),\qquad
P^s_t=P_t+G_t(P^s_{t+1}-P^-_{t+1})G_t^\top.
```

This is the **Rauch–Tung–Striebel smoother**. Start at the last filtered state and go backwards.

*By hand.* For the first hour, $G=0.8/1.0=0.8$. The smoothed mean is 4.4 + 0.8 · (4.2 − 4.4) = 4.24, and the variance is 0.8 + 0.64 · (0.5 − 1.0) = 0.48. The later reading reduced the variance of the *earlier* temperature from 0.8 to 0.48.

A negative variance beyond rounding is a sign of a numerical or modelling error, never a real result.

### Choosing the noise, and testing the filter

In practice $F$ and $H$ come from physics, and $Q$ and $R$ are the difficult part. $R$ can be measured with a sensor at rest. $Q$ describes our ignorance. If it is too small, the filter believes its own prediction, reacts late, and reports a variance that is far too small. If it is too large, the filter follows every noise.

The innovations tell us. If the model is right, the scaled innovations $\nu_t/\sqrt{S_t}$ are independent with mean 0 and variance 1. So check two things: is their mean square near 1, and are neighbours uncorrelated? One can also choose the parameters by maximum likelihood, since the filter computes the likelihood. The EM algorithm works too. Its E-step is the smoother, and its M-step consists of weighted regressions.

```python
# The room temperature: filter, smoother, missing readings, square roots, particles.
import numpy as np

def kalman(y, m, P, q, r):
    """Scalar filter; y may contain nan. The first reading needs no prediction."""
    out, ll = [], 0.0
    for t, value in enumerate(y):
        mp, Pp = (m, P) if t == 0 else (m, P + q)              # predict
        m, P = mp, Pp
        if not np.isnan(value):                                 # correct
            S = Pp + r
            K = Pp / S
            m, P = mp + K * (value - mp), (1 - K) * Pp
            ll += -0.5 * (np.log(2 * np.pi * S) + (value - mp) ** 2 / S)
        out.append((mp, Pp, m, P))
    return np.array(out), ll

def smoother(f):
    m, P = f[:, 2].copy(), f[:, 3].copy()
    for t in range(len(f) - 2, -1, -1):
        G = f[t, 3] / f[t + 1, 1]
        m[t] += G * (m[t + 1] - f[t + 1, 0])
        P[t] += G ** 2 * (P[t + 1] - f[t + 1, 1])
    return m, P

f, _ = kalman([5.0, 4.0], 2.0, 4.0, 0.2, 1.0)
print("filter  (mean, variance):", f[:, 2:].round(3).tolist())
m, P = smoother(f)
print("smoother mean", m.round(3), "variance", P.round(3))

rng = np.random.default_rng(48)
q, r, T = 0.2, 1.0, 400
z = np.cumsum(np.r_[rng.normal(2, 2), rng.normal(0, q ** 0.5, T - 1)])
y = z + rng.normal(0, r ** 0.5, T)
y[100:110] = np.nan                                            # the sensor is off
f, _ = kalman(y, 2.0, 4.0, q, r)
m, P = smoother(f)
print("variance before, at the end of and after the gap: %.3f, %.3f, %.3f"
      % (f[99, 3], f[109, 3], f[110, 3]))
print("in the middle of the gap: filter %.3f, smoother %.3f" % (f[104, 3], P[104]))
print("rms error: readings %.3f, filter %.3f, smoother %.3f" % tuple(
      np.sqrt(np.nanmean((x - z) ** 2)) for x in (y, f[:, 2], m)))
for guess in (0.002, 0.02, 0.2, 2.0):
    g, ll = kalman(y, 2.0, 4.0, guess, r)
    e = (y - g[:, 0]) / np.sqrt(g[:, 1] + r)                   # should be N(0, 1)
    e = e[~np.isnan(e)]
    print("q=%.3f: log-likelihood %.1f, mean square of scaled innovations %.2f, "
          "lag-1 correlation %+.2f" % (guess, ll, (e ** 2).mean(),
                                       np.corrcoef(e[1:], e[:-1])[0, 1]))

# Square-root form: one QR factorisation does the whole covariance update.
A = rng.normal(size=(3, 3))
Pp, H, R = A @ A.T, rng.normal(size=(2, 3)), np.diag([0.1, 0.2])
L, LR = np.linalg.cholesky(Pp), np.linalg.cholesky(R)
array = np.block([[LR, H @ L], [np.zeros((3, 2)), L]])
low = np.linalg.qr(array.T)[1].T                               # lower triangular
S = H @ Pp @ H.T + R
K = np.linalg.solve(S, H @ Pp).T
J = np.eye(3) - K @ H
joseph = J @ Pp @ J.T + K @ R @ K.T
print("square root against Joseph: %.0e, gain %.0e" % (
      np.abs(low[2:, 2:] @ low[2:, 2:].T - joseph).max(),
      np.abs(np.linalg.solve(low[:2, :2].T, low[2:, :2].T).T - K).max()))

# A bootstrap particle filter on the same readings, compared with the exact mean.
for n in (10, 100, 1000, 10_000):
    x, gap = rng.normal(2, 2, n), []
    for t in range(T):
        x = x if t == 0 else x + rng.normal(0, q ** 0.5, n)    # move
        if not np.isnan(y[t]):
            w = -0.5 * (y[t] - x) ** 2 / r                     # weight
            w = np.exp(w - w.max())
            w /= w.sum()
            at = (np.arange(n) + rng.random()) / n             # resample
            x = x[np.minimum(np.searchsorted(np.cumsum(w), at), n - 1)]
        gap.append(x.mean() - f[t, 2])
    print("%6d particles: rms distance to the Kalman mean %.4f"
          % (n, np.sqrt(np.mean(np.square(gap)))))
```

The program simulates 400 hours with true $q=0.2$ and $r=1$ and switches the sensor off for ten hours. The root mean square error of the raw readings is 1.00, of the filter 0.56 and of the smoother 0.47. During the gap the variance of the filter grows from 0.358 to 2.358 and falls back to 0.719 with the next reading. In the middle of the gap the smoother has 0.726 where the filter has 1.358, because it knows both ends.

| Assumed $q$ | Log-likelihood | Mean square of scaled innovations | Correlation of neighbours |
|---:|---:|---:|---:|
| 0.002 | −1219.8 | 4.36 | +0.73 |
| 0.02 | −722.5 | 1.72 | +0.34 |
| 0.2 (true) | −639.2 | 0.99 | −0.05 |
| 2 | −710.8 | 0.48 | −0.34 |

A filter that is too confident has large innovations with the same sign for a long time. This pattern is the most useful thing to look at when a tracker lags behind.

### Curved models: extended, unscented and particle filters

Often $z_t=f(z_{t-1})+w_t$ and $x_t=h(z_t)+v_t$ with curved functions $f$ and $h$. A radar, for example, measures a distance, which contains a square root. Then the belief does not remain Gaussian. There are three standard answers. Chapter 155 treats them in detail with examples from robotics.

The **extended Kalman filter** replaces $f$ and $h$ by their tangents at the present estimate. The matrices $F$ and $H$ are then the Jacobians. It is cheap and works well if the functions are nearly straight over the width of the belief.

The **unscented Kalman filter** picks $2n+1$ points for a state with $n$ dimensions, which together have the mean and covariance of the belief, sends them through the true function, and computes the mean and covariance of the results. No derivatives are needed.

*By hand.* Let $z$ have mean 1 and variance 0.25, and let the function be the square, $z^2$. The true mean is $1^2+0.25=1.25$, and the true variance is 1.125. The tangent at 1 has the slope 2, so the extended filter reports the mean 1 and the variance 4 · 0.25 = 1. It misses the shift of the mean. For the unscented filter with its usual scaling for Gaussians, take the points 1 and $1\pm\sqrt{3\cdot0.25}=1\pm0.866$ with the weights $2/3$, $1/6$ and $1/6$. Their squares are 1, 3.482 and 0.018. The weighted mean is 0.667 + 0.580 + 0.003 = 1.25, and the weighted variance is 1.125. In this example both are exact. In general, the mean is right up to terms of second order.

The **particle filter**, or sequential Monte Carlo, gives up the Gaussian. The belief is a cloud of, say, 1,000 guesses. *Move* each one with the transition model, including random noise. *Weigh* each by the probability of the reading, $p(x_t\mid z_t)$. *Resample*: draw a new cloud from the old one with probabilities proportional to the weights, so that hopeless guesses die out and good ones are copied. Resampling adds noise of its own, so one often does it only when the **effective sample size** $(\sum_iw_i)^2/\sum_iw_i^2$ becomes small. This filter can represent "either here or there". Its weakness is dimension: in a space with many dimensions almost no guess lies near the truth, and nearly all weight falls on one particle.

On the thermometer data, where the Kalman filter is exact, the program measures the root mean square distance of the particle mean from the exact one: 0.385 with 10 particles, 0.097 with 100, 0.030 with 1,000 and 0.008 with 10,000. From 100 to 10,000 particles the distance falls by a factor of twelve; the usual rule of one over the square root predicts ten. Two numbers of the Kalman filter do the work of thousands of particles, so use it when it applies.

### From the filter to neural sequence layers

The recurrence "new state = matrix times old state + input" also appears in modern **state-space layers** such as S4 and Mamba (Chapter 19). The relation is close, but the purpose differs. In the Kalman filter, substitute the prediction into the correction: $m_t=(I-KH)Fm_{t-1}+Kx_t$. With a constant gain this *is* a linear recurrent layer whose state is the best estimate, and whose matrices are not free but follow from $F,H,Q,R$. A neural layer learns the matrices freely by gradient descent. Its state has no error bar, and no probabilistic meaning is promised.

Recent work asks when networks learn the filter by themselves. [Goel and Bartlett (2023)](https://arxiv.org/abs/2312.06937) construct a Transformer that approximates the Kalman filter for observable systems with a bounded error. [Sattar et al. (2026)](https://arxiv.org/abs/2606.12691) prove for two-layer linear autoregressive models, trained on data from such systems, that the learned representation approximates the state estimates of the filter up to a change of coordinates. [Shaj et al. (2026)](https://arxiv.org/abs/2602.10743) go the other way and build the filter into a language model layer. In information form, that is, with inverse covariances, its updates become associative and can be computed in parallel. They report better state tracking than linear state-space layers. These papers of 2026 are preprints, and we have read their abstracts only. **KalmanNet** ([Revach et al., 2021](https://arxiv.org/abs/2107.10043)) keeps the structure of the filter and replaces the calculation of the gain by a recurrent network, for cases in which the noise is not known.

## Conditional random fields

### From generating the input to scoring the labels

Many tasks ask for a label at every position of a sequence. In named-entity recognition, for example, each word gets a tag such as B-PER (a person's name begins here), I-PER (it continues) or O (no name). An HMM can do this: the tags are the hidden states, the words the observations. But an HMM must explain how the words are generated, and it assumes that each word depends only on its own tag. Useful facts such as "the word is capitalized", "it ends in -ville" and "the previous word is *Mr*" overlap and depend on each other. A generative model would have to describe all these dependences, although we only want the tags.

A **linear-chain conditional random field** (CRF) models only the labels *given* the input. It gives each complete label sequence a score, takes the exponential, and normalizes over all sequences:

```math
p(y\mid x)=\frac{1}{Z(x)}\exp\Big(\sum_{t=1}^TU_{t,y_t}(x)+\sum_{t=2}^TV_{y_{t-1},y_t}\Big),
```

```math
Z(x)=\sum_{y'}\exp\Big(\sum_{t=1}^TU_{t,y'_t}(x)+\sum_{t=2}^TV_{y'_{t-1},y'_t}\Big).
```

The **unary score** $U_{t,k}(x)$ says how well label $k$ fits at position $t$. It may look at the *whole* input. In older systems it is a weighted sum of hand-made features, today it is the output of a neural network. The **transition score** $V_{jk}$ says how well label $k$ follows label $j$. The scores are arbitrary real numbers. The CRF is a Markov random field on a chain, but $Z(x)$ is computed separately for every input. Nothing about the probability of $x$ itself is modelled.

**The weather as a CRF.** Take the HMM of the lawn and put $U_{t,j}=\log B_j(x_t)$, with $\log\pi_j$ added at $t=1$, and $V_{ij}=\log A_{ij}$. Then the score of a history is the logarithm of its joint probability, $Z(x)$ is the likelihood 0.117, and $p(y\mid x)$ is the HMM's posterior. So every HMM gives a CRF with the same conditional distribution. The CRF may use other scores that do not come from probability tables, and it is trained for the labels directly.

**Inference.** Nothing new is needed. $Z(x)$ comes from the forward algorithm in logarithms, the marginals from forward–backward, and the best labels from the Viterbi algorithm:

```math
\log\alpha_t(k)=U_{t,k}+\log\sum_j\exp\big(\log\alpha_{t-1}(j)+V_{jk}\big).
```

The cost is $O(TK^2)$ for $K$ labels.

### A CRF gradient is observed minus expected features

For training we maximize $\log p(y\mid x)$ for the correct labels $y$. Write the score as $\theta^\top F(x,y)$, where $F$ counts how often each unary and each transition feature occurs in $y$. Then $\log p=\theta^\top F(x,y)-\log Z$. We differentiated $\log Z$ in the section on exponential families. The result is

```math
\nabla_\theta\log p_\theta(y\mid x)
=F(x,y)-\mathbb{E}_{Y\sim p_\theta(\cdot\mid x)}[F(x,Y)].
```

*In words:* the features of the correct labelling minus the average features of all labellings, weighted by the present model. For a unary score this is

```math
\frac{\partial\log p(y\mid x)}{\partial U_{t,k}}=\mathbb 1[y_t=k]-\gamma_t(k),
```

and for a transition score it is the number of transitions $j\to k$ in $y$ minus $\sum_t\xi_t(j,k)$. So one forward–backward pass gives the exact gradient over exponentially many label sequences.

*By hand.* Let the correct history for wet, wet, dry be "dry, dry, dry". The gradient with respect to the score of rain on day 1 is 0 − 0.385: push it down. For dry on day 1 it is 1 − 0.615 = 0.385: push it up. For the transition dry→dry it is 2 − 1.206 = 0.794, where 1.206 is the expected count from the Baum–Welch table. When the model gives the correct sequence the probability one, all differences vanish.

**Three facts that follow.** First, at the optimum the expected features equal the observed ones, summed over the training data. Second, the log-likelihood is concave in $\theta$, because $\log Z$ is convex, so a CRF with fixed features has no bad local optima. With a neural network below, the whole problem is of course not concave. Third, nobody has to program the backward pass. Automatic differentiation through the forward algorithm gives $\partial\log Z/\partial U_{t,k}=\gamma_t(k)$. This is the backward algorithm in disguise. The implementation laboratory checks it.

This pattern returns in other chapters: in sequence training of speech recognizers (Chapter 52) the second term is computed over a graph of words.

### HMM, MEMM, softmax or CRF?

| Model | What it models | Normalized over | Can labels influence each other? |
|---|---|---|---|
| HMM | $p(x,y)$ | tables | yes |
| Softmax at each position | $p(y_t\mid x)$ | labels at one position | no |
| MEMM | $p(y_t\mid y_{t-1},x)$ | next label | yes, forwards |
| CRF | $p(y\mid x)$ | complete sequences | yes |

A **softmax** at each position treats the labels as independent *given the input*. With a strong network that sees the whole input, this is less naive than it sounds, because the network can take the neighbouring evidence into account. But it cannot guarantee consistency. If "New York" may be a place or a football team, a model that is unsure can choose "place" for the first word and "team" for the second, although no sensible reading contains this mixture. A CRF chooses between complete readings.

A cheap repair is **constrained decoding**: train the softmax and use the Viterbi algorithm only at test time, with the score $-\infty$ for forbidden transitions such as O → I-PER. This guarantees valid outputs. It does not learn that some allowed transitions are more usual than others.

### CRF layers on neural networks

**Huang, Xu and Yu (2015)** and **Lample et al. (2016)** put a CRF on a bidirectional LSTM, which became the standard for tagging before pretrained Transformers. The network gives the unary scores, the CRF has only the $K\times K$ transition scores and perhaps scores for the first and last label, and everything is trained together with the CRF loss.

Three practical points are asked about. **Speed:** the forward algorithm must go through the sequence step by step, and $K^2$ numbers are formed in each step. For 10 labels this is nothing, for a vocabulary of 50,000 "labels" it is impossible without tricks such as low rank. **Subwords:** if the tokenizer splits a word, only its first piece should take part in the chain, or the transitions between pieces must be allowed. **Learning rate:** the transition scores start at zero and are few, so with a pretrained encoder and its tiny learning rate they hardly move; give them their own, larger one.

### An experiment: does the CRF layer help?

"A CRF on top improves tagging" is often repeated. We test it on real data that every reader has: the source code of Python's own library. The task is syntax colouring, letter by letter. Each letter of a line gets one of 13 labels: B and I for keywords, names, numbers, strings, comments and operators, and O for the rest. The correct labels come from Python's tokenizer. The training and test lines come from different files. The network is a small bidirectional GRU. We compare a softmax and a CRF with the same start values and the same number of steps, each with and without a decoder that forbids impossible label pairs. The measure is the F1 score of complete spans: kind, beginning and end must all be right.

```python
# A tagger for Python code, letter by letter, with and without a CRF layer.
import io, sysconfig, time, tokenize
import keyword as kw
from pathlib import Path
import numpy as np
import torch
from torch import nn
torch.set_num_threads(2)
KINDS = ("KEY", "NAME", "NUM", "STR", "COM", "OP")
TAGS = ["O"] + [p + k for k in KINDS for p in ("B-", "I-")]    # I follows its B
WIDTH = 40

def spans_of(line):
    """Exact labels from Python's own tokenizer: (kind, first, last + 1)."""
    out = []
    for t in tokenize.generate_tokens(io.StringIO(line).readline):
        kind = {tokenize.NUMBER: "NUM", tokenize.STRING: "STR",
                tokenize.COMMENT: "COM", tokenize.OP: "OP"}.get(t.type)
        if t.type == tokenize.NAME:
            kind = "KEY" if kw.iskeyword(t.string) else "NAME"
        if kind and t.start[0] == 1:
            out.append((KINDS.index(kind), t.start[1], t.end[1]))
    return out

def load():
    """Lines of five standard library folders; whole files go to one side."""
    root, sets = Path(sysconfig.get_paths()["stdlib"]), ([], [])
    files = sorted(f for d in ("json", "email", "http", "logging", "asyncio")
                   for f in (root / d).glob("*.py"))
    for n, f in enumerate(files):
        for line in dict.fromkeys(f.read_text().splitlines()):
            line = line.strip()
            if 8 <= len(line) <= WIDTH and line.isascii():
                try:
                    sets[n % 3 == 0].append((line, spans_of(line)))
                except (tokenize.TokenError, SyntaxError, IndentationError):
                    pass                      # for instance half of a long string
    return sets

def encode(rows):
    x = torch.zeros(len(rows), WIDTH, dtype=torch.long)
    y = torch.zeros(len(rows), WIDTH, dtype=torch.long)
    for n, (line, spans) in enumerate(rows):
        x[n, :len(line)] = torch.tensor([ord(c) for c in line])
        for k, a, b in spans:
            y[n, a:b] = 2 + 2 * k
            y[n, a] = 1 + 2 * k
    return x, y, x > 0

K = len(TAGS)
allowed = torch.ones(K, K, dtype=torch.bool)                   # from, to
for k in range(len(KINDS)):
    allowed[:, 2 + 2 * k] = False
    allowed[[1 + 2 * k, 2 + 2 * k], 2 + 2 * k] = True
start_ok = torch.tensor([not t.startswith("I-") for t in TAGS])

class Tagger(nn.Module):
    def __init__(self, crf):
        super().__init__()
        self.crf = crf
        self.embed = nn.Embedding(128, 24)
        self.rnn = nn.GRU(24, 48, batch_first=True, bidirectional=True)
        self.out = nn.Linear(96, K)
        self.move = nn.Parameter(torch.zeros(K, K))

    def unary(self, x):
        return self.out(self.rnn(self.embed(x))[0])

    def loss(self, x, y, mask):
        u = self.unary(x)
        if not self.crf:
            return nn.functional.cross_entropy(u[mask], y[mask])
        gold = (u.gather(2, y[..., None])[..., 0] * mask).sum()
        gold += (self.move[y[:, :-1], y[:, 1:]] * mask[:, 1:]).sum()
        a = u[:, 0]                                             # forward algorithm
        for t in range(1, WIDTH):
            new = torch.logsumexp(a[:, :, None] + self.move, 1) + u[:, t]
            a = torch.where(mask[:, t, None], new, a)
        return (torch.logsumexp(a, 1).sum() - gold) / mask.sum()

def decode(u, mask, move):
    """Viterbi for a batch. Padding keeps the score and points to itself."""
    a, back, same = u[:, 0], [], torch.arange(K).expand(len(u), K)
    for t in range(1, WIDTH):
        best, arg = (a[:, :, None] + move).max(1)
        on = mask[:, t, None]
        a = torch.where(on, best + u[:, t], a)
        back.append(torch.where(on, arg, same))
    path = [a.argmax(1)]
    for b in reversed(back):
        path.append(b.gather(1, path[-1][:, None])[:, 0])
    return torch.stack(path[::-1], 1)

def read_spans(tags):
    """Spans of a tag sequence; an I without its B opens nothing."""
    out, now = set(), None
    for i, t in enumerate(list(tags) + [0]):
        if now and t != 2 + 2 * now[0]:
            out.add((now[0], now[1], i))
            now = None
        if t % 2 == 1:
            now = ((t - 1) // 2, i)
    return out

def f1(tags, rows):
    hit = made = true = 0
    for p, (line, spans) in zip(tags.tolist(), rows):
        p = read_spans(p[:len(line)])
        hit, made, true = hit + len(p & set(spans)), made + len(p), true + len(spans)
    return 200 * hit / (made + true)

def broken(tags, mask):
    """Share of lines that contain a forbidden pair or a forbidden first tag."""
    bad = (~allowed[tags[:, :-1], tags[:, 1:]] & mask[:, 1:]).any(1)
    return 100 * (bad | ~start_ok[tags[:, 0]]).float().mean().item()

torch.manual_seed(0)
pool, held = load()
rng = np.random.default_rng(48)
held = [held[i] for i in rng.permutation(len(held))[:1000]]
xt, yt, mt = encode(held)
print("%d training lines available, %d test lines, %.1f spans per line"
      % (len(pool), len(held), np.mean([len(s) for _, s in held])))
hard = torch.where(allowed, 0.0, -1e4)
tagger_result = {}
for n in (30, 100, 1000):
    rows, clock = [], [0.0, 0.0]
    for seed in range(6):
        pick = np.random.default_rng([n, seed]).permutation(len(pool))[:n]
        x, y, mask = encode([pool[i] for i in pick])
        row = []
        for crf in (False, True):
            torch.manual_seed(seed)
            net = Tagger(crf)
            opt = torch.optim.Adam(net.parameters(), lr=5e-3)
            begin = time.time()
            for step in range(250):
                i = torch.randint(n, (32,))
                opt.zero_grad()
                net.loss(x[i], y[i], mask[i]).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
            clock[crf] += time.time() - begin
            with torch.no_grad():
                u = net.unary(xt)
                first = u.clone()
                first[:, 0, ~start_ok] = -1e4
                if crf:
                    tags = decode(u, mt, net.move)
                    row += [f1(tags, held), broken(tags, mt),
                            f1(decode(first, mt, net.move + hard), held)]
                else:
                    tags = u.argmax(2)
                    row += [f1(tags, held), broken(tags, mt),
                            f1(decode(first, mt, hard), held)]
        rows.append(row)
    r = np.array(rows)
    tagger_result[n] = r
    se = lambda v: v.std(ddof=1) / len(v) ** 0.5
    print("n=%4d softmax %.1f (broken %2.0f%%) | softmax + rules %.1f | CRF %.1f "
          "(broken %2.0f%%) | CRF + rules %.1f" % (n, *r.mean(0)))
    print("       CRF + rules minus softmax + rules: %+.1f +- %.1f; "
          "CRF minus softmax: %+.1f +- %.1f; training time x %.1f"
          % ((r[:, 5] - r[:, 2]).mean(), se(r[:, 5] - r[:, 2]),
             (r[:, 3] - r[:, 0]).mean(), se(r[:, 3] - r[:, 0]), clock[1] / clock[0]))
```

The table shows the mean F1 score over 6 random choices of the training lines and start values, on 1,000 test lines. In brackets is the share of test lines whose raw output contains an impossible label pair.

| Training lines | Softmax | Softmax + rules | CRF | CRF + rules | Gain of CRF training, both with rules |
|---:|---:|---:|---:|---:|---:|
| 30 | 79.8 (36%) | 80.8 | 81.1 (30%) | 81.5 | +0.7 ± 0.2 |
| 100 | 91.4 (17%) | 92.7 | 92.4 (12%) | 93.0 | +0.3 ± 0.1 |
| 1,000 | 97.8 (6%) | 98.3 | 98.2 (2%) | 98.4 | +0.1 ± 0.0 |

The number after ± is the standard error over the paired runs. The usual story holds in part: the CRF is always better than the plain softmax, by 1.3, 1.0 and 0.5 points. But most of this gain does not come from the CRF. Forbidding impossible pairs at test time, which needs no training at all, brings the softmax to within 0.7 points or less. What the sequence loss adds beyond the rules is small and shrinks with more data. The CRF took 1.3 to 1.5 times as long to train. One surprise is that the CRF itself often produced impossible pairs. It has to *learn* from the data that O → I is impossible, and in 250 steps its transition scores do not become very negative. So put known rules into the decoder as hard constraints, also with a CRF.

The experiment has one small network, one task and one learning rate for both. The input is unusually clear, since the correct labels follow from the letters with certainty. With labels that depend on each other in ways that the input does not show, the CRF could gain more.

### Label bias, made concrete

A **maximum-entropy Markov model** (MEMM) sits between the HMM and the CRF. It writes $p(y\mid x)=\prod_tp(y_t\mid y_{t-1},x)$ and normalizes every factor over the next label. This makes training easy, since each step is an ordinary classifier. But it has a hidden defect. All probability that enters a label must leave it again, *whatever the next observation says*. A label with a single possible successor passes on everything, even if the observation contradicts this successor. In general, a label with few successors tends to ignore the input. **Lafferty, McCallum and Pereira (2001)** called this the **label-bias problem** and introduced the CRF as the cure.

*The smallest example.* The training data contain the input "r i" in 60 percent of the cases, with labels 1, 2, and "r o" in 40 percent, with labels 4, 5. Label 1 can only be followed by 2, and 4 only by 5. At the first position both inputs look the same, so the MEMM learns $p(1\mid r)=0.6$ and $p(4\mid r)=0.4$. At the second position the successor is certain: $p(2\mid1,\cdot)=p(5\mid4,\cdot)=1$. The path 1, 2 therefore always has the probability 0.6, and the path 4, 5 has 0.4. The letter "o" arrives, says clearly "path 4, 5", and has no effect. A CRF gives scores to whole paths. The feature "o together with label 5" adds to the score of the path 4, 5, nothing has to be normalized locally, and the path wins.

One qualification is important today. The defect comes from local normalization *together with* a decision that cannot see the later evidence. A tagger whose first decision may look at the whole input does not have the problem in this example. A language model that generates from left to right does have it. [Andor et al. (2016)](https://arxiv.org/abs/1603.06042) argue that, because of label bias, globally normalized models can be strictly more expressive than locally normalized ones. In the section on constrained generation, the same effect appears in a modern dress.

## Structured prediction beyond the likelihood

**Structured prediction** is the general name for predicting an object with parts that depend on each other: a sequence, a tree, a segmentation, a matching. Three components are always the same: a score for each possible output, an algorithm that finds the best one, and a loss for training.

### Margins and loss-augmented inference

The CRF loss needs $Z$. Sometimes the best output can be computed, but the sum over all outputs cannot, for example for matchings. Then one can train with a margin, like a support vector machine. Let $s_w(x,y)=w^\top\Phi(x,y)$ be the score and $\Delta(y,y^\ast)$ the cost of predicting $y$ when $y^\ast$ is right, for example the number of wrong labels. We demand that the right output beats every wrong one by at least its cost. The violation is the **structured hinge loss** (Tsochantaridis et al., 2005):

```math
\ell(w)=\max_y\big[s_w(x,y)+\Delta(y,y^\ast)\big]-s_w(x,y^\ast).
```

*It bounds the real cost.* Let $\hat y$ be the prediction, the output with the best score. Put $\hat y$ into the maximum: $\ell\ge s_w(x,\hat y)-s_w(x,y^\ast)+\Delta(\hat y,y^\ast)$. The difference of the first two terms is not negative, since $\hat y$ has the best score. So $\ell\ge\Delta(\hat y,y^\ast)$. The loss is also convex in $w$, being a maximum of linear functions minus a linear function. $\square$

A subgradient is $\Phi(x,\tilde y)-\Phi(x,y^\ast)$, where $\tilde y$ is the maximizer. Finding it is called **loss-augmented inference**: look for an output that has a good score *and* is very wrong. If the cost is a sum over positions, like the number of wrong labels, add 1 to every wrong unary score and run the usual Viterbi algorithm.

The **structured perceptron** (Collins, 2002) is the simplest member of the family. Predict; if wrong, add the features of the right output and subtract those of the prediction: $w\leftarrow w+\Phi(x,y^\ast)-\Phi(x,\hat y)$. Compare this with the CRF gradient. There the *expected* features are subtracted, here those of the single best output. Margin methods need only the best output and aim at the real cost, but they give no probabilities.

### Smoothing the maximum: differentiable dynamic programming

Can one put a Viterbi decoder *inside* a network and train through it? The best path does not change if the scores change a little, so the derivative of the chosen labels is zero almost everywhere. The remedy is to smooth the maximum. For scores $s(y)$ over a finite set $\mathcal Y$ of outputs and a temperature $\gamma>0$ define

```math
\max\nolimits_\gamma(s)=\gamma\log\sum_y\exp\big(s(y)/\gamma\big)=\max_{p}\big(p^\top s+\gamma H(p)\big),
```

where $p$ runs over the probability distributions on $\mathcal Y$. The second form is our variational formula for $\log Z$, scaled by $\gamma$. The smoothed maximum lies between $\max s$ and $\max s+\gamma\log|\mathcal Y|$ (Exercise 48.8). Its gradient is the distribution $p_\gamma(y)\propto e^{s(y)/\gamma}$. On a chain it is computed by the forward algorithm with all scores divided by $\gamma$, and the gradient with respect to the unary scores is the matrix of marginals.

So one parameter connects everything in this chapter. For $\gamma=1$ we have $\log Z$ and the forward–backward marginals. For $\gamma\to0$ we get the Viterbi score, and the marginals become the indicator of the best path. [Mensch and Blondel (2018)](https://arxiv.org/abs/1802.03676) replace the entropy by other strongly convex functions. A squared norm, for instance, gives "marginals" of which many are exactly zero. The same construction gives soft versions of dynamic time warping and attention over segments or trees.

**Longer pieces and trees.** A **semi-Markov CRF** labels whole segments, so that it can use features such as the length of a name. The forward recursion then sums over the length of the last segment, at cost $O(TLK^2)$ for a largest length $L$. For parse trees, the **inside algorithm** plays the role of the forward algorithm: it sums over all ways to split a span into two smaller ones, which costs $O(T^3)$. Its derivative gives the outside probabilities.

### Laboratory: label bias, margins and smoothed Viterbi

The laboratory trains the MEMM by counting and the CRF by gradient ascent on the example with "r i" and "r o". The MEMM decoded "r o" as 1, 2 and labelled 60 percent of the training sequences correctly. The CRF decoded it as 4, 5 and labelled all of them correctly. On 200 random chains of length 6 with 3 labels, Viterbi with the added Hamming cost agreed with brute force in all cases, and the structured hinge was at least the real cost of the prediction in all cases. The last part smooths one Viterbi problem:

| $\gamma$ | Smoothed maximum | Upper bound | Marginal mass on the Viterbi labels |
|---:|---:|---:|---:|
| 1 | 9.5979 | 14.1952 | 0.723 |
| 0.1 | 7.6133 | 8.2627 | 0.984 |
| 0.01 | 7.6035 | 7.6694 | 1.000 |

The Viterbi score itself is 7.6035. Finite differences of the smoothed maximum agree with the enumerated marginals up to about $10^{-9}$.

```python
def chapter48_structured_prediction_lab():
    import itertools
    import numpy as np
    from scipy.special import logsumexp
    paths = [(1, 2), (4, 5)]
    data = [(("r", "i"), (1, 2))] * 60 + [(("r", "o"), (4, 5))] * 40
    p_first = {1: 0.6, 4: 0.4}                                          # MEMM by counting: p(y1 | "r")
    p_next = {1: {2: 1.0}, 4: {5: 1.0}}                                 # the only successor gets probability 1
    memm = lambda x: max(paths, key=lambda y: p_first[y[0]] * p_next[y[0]][y[1]])
    feats = [(lab, o) for lab in (1, 2, 4, 5) for o in "rio"]; idx = {f: k for k, f in enumerate(feats)}
    def phi(x, y):
        v = np.zeros(len(feats))
        for lab, obs in zip(y, x): v[idx[(lab, obs)]] += 1
        return v
    theta = np.zeros(len(feats))
    for _ in range(300):
        g = np.zeros_like(theta)
        for x, y in data:
            s = np.array([theta @ phi(x, yy) for yy in paths]); p = np.exp(s - logsumexp(s))
            g += phi(x, y) - sum(pk * phi(x, yy) for pk, yy in zip(p, paths))
        theta += 0.1 * g / len(data) - 0.001 * theta
    crf = lambda x: max(paths, key=lambda y: theta @ phi(x, y))
    for name, decode in (("MEMM", memm), ("CRF", crf)):
        print(f"{name}: 'r o' -> {decode(('r', 'o'))}, sequence accuracy {np.mean([decode(x) == y for x, y in data]):.2f}")

    rng = np.random.default_rng(4807); T, K = 6, 3
    def viterbi(U, V):
        d = U[0].copy(); back = []
        for t in range(1, len(U)):
            s = d[:, None] + V; back.append(s.argmax(0)); d = s.max(0) + U[t]
        y = [int(d.argmax())]
        for b in reversed(back): y.append(int(b[y[-1]]))
        return tuple(y[::-1]), d.max()
    score = lambda U, V, y: sum(U[t, y[t]] for t in range(T)) + sum(V[y[t - 1], y[t]] for t in range(1, T))
    hamming = lambda a, b: sum(u != v for u, v in zip(a, b))
    same = bound = 0
    for _ in range(200):
        U, V = rng.normal(size=(T, K)), rng.normal(size=(K, K)); y_true = tuple(rng.integers(0, K, T))
        y_aug, _ = viterbi(U + (np.arange(K)[None, :] != np.array(y_true)[:, None]), V)
        brute = max(itertools.product(range(K), repeat=T), key=lambda y: score(U, V, y) + hamming(y, y_true))
        same += y_aug == brute
        hinge = score(U, V, y_aug) + hamming(y_aug, y_true) - score(U, V, y_true)
        bound += hinge >= hamming(viterbi(U, V)[0], y_true) - 1e-12
    print(f"loss-augmented Viterbi = brute force in {same}/200; hinge >= Hamming loss of the prediction in {bound}/200")

    U, V = rng.normal(size=(T, K)), rng.normal(size=(K, K))
    allp = list(itertools.product(range(K), repeat=T)); scores = np.array([score(U, V, y) for y in allp])
    def smooth(U, V, g):
        a = U[0] / g
        for t in range(1, T): a = U[t] / g + logsumexp(a[:, None] + V / g, axis=0)
        return g * logsumexp(a)
    y_star, best = viterbi(U, V)
    for g in (1.0, 0.1, 0.01):
        w = np.exp(scores / g - logsumexp(scores / g)); marg = np.zeros((T, K))
        for wk, y in zip(w, allp):
            for t in range(T): marg[t, y[t]] += wk
        fd = np.zeros((T, K)); eps = 1e-6
        for t in range(T):
            for k in range(K):
                E = np.zeros((T, K)); E[t, k] = eps
                fd[t, k] = (smooth(U + E, V, g) - smooth(U - E, V, g)) / (2 * eps)
        print(f"gamma={g:4.2f}: smoothed max {smooth(U, V, g):.4f}, bounds [{best:.4f}, {best + g * np.log(len(allp)):.4f}]; "
              f"|gradient - marginals| {np.abs(fd - marg).max():.1e}; marginal mass on Viterbi labels "
              f"{np.mean([marg[t, y_star[t]] for t in range(T)]):.3f}")
chapter48_structured_prediction_lab()
```

## Learning the structure of a graphical model

Until now the graph was given. Can it be found from data? The question comes up when nobody knows which quantities influence each other: genes, sensors in a factory, prices. It is asked in interviews both for its own sake and because it can go wrong in instructive ways.

### Scores, and the special case of trees

**What does an edge bring?** Suppose that all variables are observed and discrete, and that the tables are estimated by counting. Put these estimates back into the log-likelihood. For one node $i$ with parents $\mathrm{pa}(i)$, the average of $\log\hat p(x_i\mid x_{\mathrm{pa}(i)})$ over the data is minus the conditional entropy, and this is $\hat I(X_i;X_{\mathrm{pa}(i)})-\hat H(X_i)$ (Chapter 3). Here $\hat H$ is the entropy and $\hat I$ the mutual information, both calculated with the observed frequencies. Hence, for $N$ data rows and a graph $G$,

```math
\ell(G)=N\sum_i\Big(\hat I\big(X_i;X_{\mathrm{pa}(i)}\big)-\hat H(X_i)\Big).
```

The entropies do not depend on the graph. So a good graph gives each node parents that say much about it.

*An example.* For the lawn, wet grass has a mutual information of 0.090 nats with rain and of 0.142 with the sprinkler, if we use the exact probabilities. The sprinkler is the better single parent, although rain wets the grass more reliably, because it varies more often.

**More edges always look better.** Another parent can never reduce the mutual information, not even on pure noise. The likelihood therefore prefers the complete graph. One needs a penalty, for example **BIC**, which subtracts $\frac12\log N$ for every free number in the tables, or a test on held-out data. **Score-based** learning searches for the graph with the best penalized score by adding, removing and reversing edges. Finding the very best DAG is NP-hard, even with large samples and a sensible score. [Chickering, Meek and Heckerman](https://arxiv.org/abs/1212.2468).

**Trees are the exception.** Let every node have at most one parent. Then the score is a constant plus $N$ times the sum of $\hat I(X_i;X_j)$ over the edges of the tree. We want the tree with the largest sum of edge weights. This is a **maximum-weight spanning tree**, which Kruskal's algorithm finds by taking the edges from the heaviest to the lightest and skipping those that would close a loop. This is the method of **Chow and Liu (1968)**. For $d$ variables, computing all pairs costs $O(Nd^2)$ and the tree $O(d^2\log d)$. The directions do not matter, since a rooted tree has no colliders, so all choices of the root are Markov equivalent. In other words, the result is the tree distribution with the smallest divergence $\mathrm{KL}(\hat p\Vert q)$ from the observed frequencies.

### Tests, and why orientation is fragile

**Constraint-based** methods ask for independences instead of likelihoods. The **PC algorithm** starts with the complete graph. It tests each pair for independence, first without conditioning, then given one neighbour, then given two, and so on. If some set makes the pair independent, the edge is removed and the set remembered. Then it orients: if A–B–C is a path without an edge A–C, and B was *not* in the set that separated A and C, then B must be a collider. Some further directions follow, since no new collider and no cycle may appear.

With perfect tests and a faithful distribution, the result is the correct equivalence class. With real data there are many tests, each can be wrong, and one wrongly removed edge changes everything that comes later. And in the best case one gets an equivalence class, not a DAG: some arrows stay without direction. Directions need interventions, knowledge of time, or additional assumptions about the form of the equations (Chapter 4).

### Acyclicity as a smooth equation

**Continuous structure learning.** Searching over graphs is awkward because "no cycle" is a yes-or-no condition. **NOTEARS** (Zheng et al., 2018) replaces it by an equation that can be differentiated. Let $W$ be the matrix of a linear model, where $W_{ij}\ne0$ means an edge $i\to j$, and $d$ the number of variables. Define

```math
h(W)=\mathrm{tr}\big(e^{W\circ W}\big)-d=\sum_{k\ge1}\frac{\mathrm{tr}\big((W\circ W)^k\big)}{k!},
```

where $\circ$ multiplies entry by entry, so that $W\circ W$ contains the squares and is never negative.

*Why does this measure cycles?* The entry $(i,j)$ of the $k$-th power of a matrix adds up the weights of all walks with $k$ steps from $i$ to $j$. The trace adds the walks that return to their start. All terms are nonnegative, so the sum is zero exactly if there is no closed walk of any length, that is, no cycle. $\square$

One can now minimize the squared error of the linear model under the condition $h(W)=0$ with gradient methods. This has made structure learning easy to combine with neural networks. **GOLEM** (Ng, Ghassami and Zhang, 2020) uses a likelihood with soft penalties, and **DAGMA** (Bello, Aragam and Ravikumar, 2022) replaces the exponential by a log-determinant.

There is an important caveat. **Reisach, Seiler and Weichwald (2021)** noticed that in the usual simulated data the variance grows along the arrows, because each variable adds noise to what it receives. A trivial method, "sort the variables by variance", then explains much of the success of such algorithms. After standardization of the data this information is gone. So in every benchmark, include the trivial baseline and test on standardized data.

### Gaussian graphical models

For $x\sim\mathcal N(\mu,\Sigma)$ the undirected graph can be read off one matrix. Let $\Theta=\Sigma^{-1}$ be the **precision matrix**. Then

```math
x_i\perp x_j\mid x_{-ij}\iff\Theta_{ij}=0,
```

where $x_{-ij}$ stands for all other variables.

*Proof.* The logarithm of the density is $-\frac12(x-\mu)^\top\Theta(x-\mu)$ plus a constant. Hold all variables fixed except $x_i$ and $x_j$. What remains is a quadratic function of these two, in which the only product of both is $-\Theta_{ij}x_ix_j$. So the conditional distribution of the pair is a Gaussian whose precision is the $2\times2$ block of $\Theta$. Its inverse is the conditional covariance, and the off-diagonal entry of this inverse is $-\Theta_{ij}/(\Theta_{ii}\Theta_{jj}-\Theta_{ij}^2)$. It is zero exactly if $\Theta_{ij}=0$, and for Gaussians zero covariance means independence. $\square$

Dividing by the standard deviations gives the **partial correlation** $-\Theta_{ij}/\sqrt{\Theta_{ii}\Theta_{jj}}$, the correlation of two variables after all others have been taken into account.

*Covariance and precision tell different stories.* In a chain of three temperatures, first room, second room, third room, the first and the third are correlated, because heat passes through the second. The covariance is not zero. Given the second room they are independent, and the entry of the precision matrix is zero. Covariance measures connections over all paths, precision only the direct edge.

**Estimation.** The inverse of the sample covariance has no exact zeros, and it does not exist if there are fewer rows than variables. The **graphical lasso** (Friedman, Hastie and Tibshirani, 2008) maximizes the Gaussian log-likelihood with a penalty on the off-diagonal entries,

```math
\log\det\Theta-\mathrm{tr}(S\Theta)-\alpha\sum_{i\ne j}\vert\Theta_{ij}\vert ,
```

where $S$ is the sample covariance and $\alpha$ the strength of the penalty. The problem is convex and its solution has exact zeros. Alternatively, regress each variable on all others with a lasso and connect it with the ones that are used. The penalty also shrinks the entries that remain. If their values matter, estimate them again on the chosen graph without a penalty.

### Laboratory: Chow–Liu, partial correlations and acyclicity

The laboratory has three parts. First it samples from a random tree over eight binary variables and runs Chow–Liu.

| Samples | True edges found (of 7) | Training log-likelihood of the learned tree | of the true tree |
|---:|---:|---:|---:|
| 100 | 3 | −461.7 | −467.8 |
| 1,000 | 5 | −4874.7 | −4877.4 |
| 10,000 | 6 | −48770.1 | −48773.1 |

The learned tree always fits the training data at least as well as the true one, as the theory promises. So the missed edges are not failures of the search. The information was not in the data: the mutual information of the true edges ranges from 0.0000 to 0.0768 nats, and the weakest edge is practically invisible.

Second, it checks the precision matrix on a Gaussian chain with ten variables. All covariances are different from zero (the smallest is 0.0009), while the precision has 72 exact zeros. The partial correlation of neighbours is 0.4 by both formulas. With 400 samples, the inverse of the sample covariance, with a threshold of 0.001, found all 9 edges and called all 36 non-edges edges as well. The graphical lasso with $\alpha=0.05$ found the 9 edges and 6 false ones. Third, $h(W)$ is zero for an acyclic matrix and 0.0308 after one edge backwards.

```python
def chapter48_structure_lab():
    import numpy as np
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.linalg import expm
    from sklearn.covariance import GraphicalLasso
    rng = np.random.default_rng(4802)
    d = 8
    parent = [-1] + [int(rng.integers(0, i)) for i in range(1, d)]
    true_tree = {tuple(sorted((i, parent[i]))) for i in range(1, d)}
    cpt = rng.uniform(0.1, 0.9, (d, 2))                                 # P(x_i = 1 | parent value)
    def sample(n):
        x = np.zeros((n, d), dtype=int); x[:, 0] = rng.random(n) < 0.5
        for i in range(1, d): x[:, i] = rng.random(n) < cpt[i, x[:, parent[i]]]
        return x
    def mutual_information(x):
        n, dd = x.shape; mi = np.zeros((dd, dd))
        for i in range(dd):
            for j in range(i + 1, dd):
                joint = np.histogram2d(x[:, i], x[:, j], bins=2)[0] / n
                outer = np.outer(joint.sum(1), joint.sum(0)); nz = joint > 0
                mi[i, j] = mi[j, i] = np.sum(joint[nz] * np.log(joint[nz] / outer[nz]))
        return mi
    def tree_loglik(x, edges):                                           # N (sum of edge MI - sum of entropies)
        mi = mutual_information(x); p1 = x.mean(0)
        return len(x) * (sum(mi[a, b] for a, b in edges) + np.sum(p1 * np.log(p1) + (1 - p1) * np.log(1 - p1)))
    for n in (100, 1000, 10000):
        xs = sample(n); tree = minimum_spanning_tree(-mutual_information(xs)).tocoo()
        found = {tuple(sorted((int(a), int(b)))) for a, b in zip(tree.row, tree.col)}
        print(f"Chow-Liu, n={n:5d}: {len(found & true_tree)} of {d - 1} true edges; training log-likelihood "
              f"{tree_loglik(xs, found):.1f} (learned) vs {tree_loglik(xs, true_tree):.1f} (true tree)")
    mi_pop = mutual_information(sample(200000))
    print("mutual information of the true edges:", sorted(round(mi_pop[a, b], 4) for a, b in true_tree))

    g = np.random.default_rng(4803); dg = 10
    theta = 2.0 * np.eye(dg)
    for i in range(dg - 1): theta[i, i + 1] = theta[i + 1, i] = -0.8
    sigma = np.linalg.inv(theta)
    print(f"Gaussian chain: smallest |Sigma_ij| {np.abs(sigma).min():.4f}; exact zeros in Theta {(theta == 0).sum()}")
    def conditional_cov(a, b, given):
        return sigma[a, b] - sigma[a, given] @ np.linalg.solve(sigma[np.ix_(given, given)], sigma[given, b])
    for a, b in ((0, 1), (0, 2)):
        rest = [k for k in range(dg) if k not in (a, b)]
        pc = conditional_cov(a, b, rest) / np.sqrt(conditional_cov(a, a, rest) * conditional_cov(b, b, rest))
        pp = -theta[a, b] / np.sqrt(theta[a, a] * theta[b, b])
        print(f"partial correlation ({a},{b}): by conditioning {abs(pc) if abs(pc) < 1e-12 else pc:.4f}, "
              f"from the precision {abs(pp) if abs(pp) < 1e-12 else pp:.4f}")
    x = g.multivariate_normal(np.zeros(dg), sigma, 400)
    edges = np.abs(np.triu(theta, 1)) > 0; upper = np.triu(np.ones((dg, dg), bool), 1)
    for name, P in (("inverse sample covariance", np.linalg.inv(np.cov(x.T))),
                    ("graphical lasso, alpha=0.05", GraphicalLasso(alpha=0.05).fit(x).precision_)):
        est = (np.abs(P) > 1e-3) & upper
        print(f"{name}: {(est & edges).sum()} of {edges.sum()} chain edges, {(est & ~edges).sum()} spurious "
              f"among {(upper & ~edges).sum()} non-edges")
    r = np.random.default_rng(4804)
    W = np.triu(r.normal(size=(5, 5)), 1) * (r.random((5, 5)) < 0.6)
    h = lambda W: np.trace(expm(W * W)) - W.shape[0]
    Wc = W.copy(); Wc[4, 0] = 0.5
    print(f"NOTEARS h(acyclic W) = {h(W):.2e}; h(W with a back edge) = {h(Wc):.4f}")
chapter48_structure_lab()
```

## MAP inference: linear programs and graph cuts

The most probable configuration of a grid with a million pixels cannot be found by elimination. Two ideas help: relax the problem to a linear program, or use a special form of the potentials.

### A linear program and its relaxation

The best configuration maximizes $\theta^\top\phi(x)$. This is a linear function of the feature vector, and the maximum of a linear function over a set of points equals its maximum over their convex hull. The hull is the marginal polytope $\mathcal M$. So MAP inference *is* a linear program, but with too many inequalities. Replace $\mathcal M$ by the local polytope $\mathcal L$, which asks only for consistency between edges and nodes. This is the **LP relaxation**. The set becomes larger, so the maximum can only grow. The result is an upper bound. If the solution has only zeros and ones, it belongs to a real configuration and is therefore optimal. On trees this always happens. On loops the solution can contain values of one half.

*Example.* Three nodes in a ring, each pair prefers to differ and gets one point for it. At most two pairs can differ, so the true maximum is 2. The relaxation gives each node the belief one half and each edge the belief "differ with certainty". This is consistent and scores 3. The gap comes from the odd loop.

**Dual decomposition** reaches the same bound in another way: split the model into parts that can be solved, for instance trees, let each part choose its own copy of the variables, and change prices until the copies agree. If they agree, the answer is optimal, and one has a certificate. Ordinary max-product messages on a loopy graph give no such certificate. [Sontag, Globerson and Jaakkola, 2011](https://people.csail.mit.edu/dsontag/papers/SonGloJaa_optbook.pdf).

### Graph cuts

One important class can be solved exactly, on graphs of any treewidth. Let each variable be 0 or 1, for example "background" and "object" for a pixel, and minimize the energy

```math
E(x)=\sum_i\theta_i(x_i)+\sum_{(i,j)}E_{ij}(x_i,x_j).
```

The condition is that neighbours do not prefer to differ. In detail: for every edge, the energies of the two mixed cases together are at least those of the two equal cases,

```math
E_{ij}(0,1)+E_{ij}(1,0)\ge E_{ij}(0,0)+E_{ij}(1,1).
```

Such energies are called **submodular**.

*The construction.* Abbreviate the four values by $E_{ij}(0,0)=A$, $E_{ij}(0,1)=B$, $E_{ij}(1,0)=C$, $E_{ij}(1,1)=D$. Then

```math
E_{ij}(x_i,x_j)=A+(C-A)x_i+(D-C)x_j+(B+C-A-D)(1-x_i)x_j.
```

Check the four cases. For (0, 0) only $A$ remains. For (1, 0) we get $A+C-A=C$. For (0, 1) we get $A+D-C+B+C-A-D=B$. For (1, 1) we get $A+C-A+D-C=D$. The linear terms belong to single variables and are added to the $\theta_i$. The last term is a cost that must be paid exactly if $x_i=0$ and $x_j=1$, and under our condition it is not negative.

Now build a network of pipes with a source $s$, a sink $t$ and one node per variable. A **cut** divides the nodes into a part with $s$ and a part with $t$. Its cost is the total capacity of the pipes that lead from the first part to the second. Read the source side as $x_i=0$ and the sink side as $x_i=1$. Give the pipe $s\to i$ the capacity $\theta_i(1)$: it is cut exactly if $i$ is on the sink side. Give $i\to t$ the capacity $\theta_i(0)$, and $i\to j$ the capacity $B+C-A-D$. (Capacities must not be negative, so first subtract the smaller of the two values $\theta_i(0),\theta_i(1)$ from both. This changes all energies by the same constant.) Every labelling is a cut, and its cost is the energy up to a constant. So the **minimum cut** is the best labelling. By the max-flow min-cut theorem it is found by computing a maximum flow, in polynomial time. $\square$ Kolmogorov and Zabih showed that for such binary pair energies the condition is also necessary for a construction of this kind. [Kolmogorov and Zabih, 2004](https://www.robots.ox.ac.uk/~cvrg/trinity2005/kolmogorov_zabih_pami04.pdf).

*The smallest example.* Two pixels. Pixel 1 prefers the object: its energies are 4 for background and 0 for object. Pixel 2 slightly prefers the background: 0 and 1. A difference between neighbours costs 2. The four energies are 4 for (0, 0), 7 for (0, 1), 2 for (1, 0) and 1 for (1, 1). The best labelling is object, object. The smoothing cost has pulled pixel 2 over.

**A remarkable contrast.** For the Ising model with $J\ge0$ and arbitrary fields, the best configuration takes polynomial time, while the partition function is #P-hard. For negative couplings, even the best configuration is hard in general, because the problem then contains **maximum cut**.

**More than two labels.** **$`\alpha`$-expansion** (Boykov, Veksler and Zabih, 2001) improves a labelling by moves of the form "each pixel may keep its label or switch to $\alpha$". Each move is a binary problem and is solved by one cut, provided that the pair cost is a metric. For the Potts model, in which any difference costs the same, the result is within a factor of two of the optimum. Graph cuts were the standard for interactive segmentation and stereo before neural networks, and they are still useful for cleaning up the output of a network.

### Laboratory: graph cuts against brute force

The laboratory implements the construction with a simple maximum-flow algorithm (Edmonds–Karp) and compares it with brute force over all 65,536 labellings of a $4\times4$ grid. The cut found the minimum in all 5 random submodular problems. A pair table that rewards differences was rejected, because its pipe would need a negative capacity.

```python
def chapter48_graphcut_lab():
    import itertools
    from collections import deque
    import numpy as np
    def maxflow(cap, s, t):                                             # Edmonds-Karp
        n = len(cap); flow = np.zeros_like(cap); total = 0.0
        while True:
            prev = [-1] * n; prev[s] = s; q = deque([s])
            while q and prev[t] == -1:
                u = q.popleft()
                for v in range(n):
                    if prev[v] == -1 and cap[u, v] - flow[u, v] > 1e-12: prev[v] = u; q.append(v)
            if prev[t] == -1: return total, {v for v in range(n) if prev[v] != -1}
            v, bottleneck = t, np.inf
            while v != s: u = prev[v]; bottleneck = min(bottleneck, cap[u, v] - flow[u, v]); v = u
            v = t
            while v != s: u = prev[v]; flow[u, v] += bottleneck; flow[v, u] -= bottleneck; v = u
            total += bottleneck
    def graphcut(unary, pair):                                          # source side = label 0
        n = len(unary); s, t = n, n + 1; cap = np.zeros((n + 2, n + 2)); const = 0.0
        th = np.array(unary, dtype=float).copy()
        for (i, j), E in pair.items():
            A, B, C, D = E[0][0], E[0][1], E[1][0], E[1][1]
            if B + C < A + D - 1e-12: raise ValueError("not submodular: B + C < A + D")
            const += A; th[i, 1] += C - A; th[j, 1] += D - C; cap[i, j] += B + C - A - D
        for i in range(n):
            low = th[i].min(); const += low; cap[s, i] += th[i, 1] - low; cap[i, t] += th[i, 0] - low
        value, source_side = maxflow(cap, s, t)
        return np.array([0 if i in source_side else 1 for i in range(n)]), value + const
    def energy(x, unary, pair):
        return sum(unary[i][x[i]] for i in range(len(x))) + sum(E[x[i]][x[j]] for (i, j), E in pair.items())
    rng = np.random.default_rng(4805); side = 4; n = side * side; agree = 0
    for trial in range(5):
        unary = rng.normal(0, 1, (n, 2)); pair = {}
        for r in range(side):
            for c in range(side):
                i = r * side + c
                for j in ([i + 1] if c + 1 < side else []) + ([i + side] if r + 1 < side else []):
                    A, D = rng.normal(0, 0.5, 2); B, C = rng.normal(0, 0.5, 2)
                    excess = max(0.0, A + D - B - C) + rng.uniform(0, 1)
                    pair[(i, j)] = [[A, B + excess / 2], [C + excess / 2, D]]
        x_cut, e_cut = graphcut(unary, pair)
        e_min = min(energy(x, unary, pair) for x in itertools.product((0, 1), repeat=n))
        agree += bool(np.isclose(e_cut, e_min) and np.isclose(energy(x_cut, unary, pair), e_min))
    print(f"graph cut found the brute-force minimum over 2^{n} labellings in {agree} of 5 random submodular grids")
    try:
        graphcut(np.zeros((2, 2)), {(0, 1): [[1.0, 0.0], [0.0, 1.0]]})
    except ValueError as err:
        print("antiferromagnetic pair rejected:", err)
chapter48_graphcut_lab()
```

## Latent Dirichlet allocation and topic models

A company has 100,000 customer reviews and wants to know what they are about. Nobody has labelled them. A **topic model** assumes that there are a few hidden topics, such as battery, delivery and price, and that each review mixes some of them. **Latent Dirichlet allocation** (LDA; Blei, Ng and Jordan, 2003) is the classical model. It is the standard example of a directed graphical model whose posterior cannot be computed exactly, and it is still asked about: "explain LDA", "derive the Gibbs update", "how do you choose the number of topics", "LDA or embeddings for our reviews?". The abbreviation also stands for linear discriminant analysis (Chapter 7), which has nothing to do with it. In an interview, ask which one is meant.

### The generative model

There are $D$ documents, a vocabulary with $V$ words and $K$ topics. A **topic** $\phi_k$ is a probability distribution over the vocabulary: the topic "battery" gives high probability to *charge*, *hours*, *empty*. Each document $d$ has **topic proportions** $\theta_d$, a distribution over the topics, such as 60 percent battery and 40 percent delivery. The model tells the following story. Draw every topic from a Dirichlet distribution, $\phi_k\sim\mathrm{Dir}(\beta)$. For every document draw its proportions, $\theta_d\sim\mathrm{Dir}(\alpha)$. For every position $n$ in the document, draw a topic $z_{dn}$ from $\theta_d$, and then a word $w_{dn}$ from the topic $\phi_{z_{dn}}$.

In plate notation, $\phi$ stands in a plate of size $K$, $\theta$ in a plate over the documents, and $z$ and $w$ in a plate over the words, which lies inside the document plate. This position is the main idea: *the topic is drawn again for each word, but the proportions only once for each document.* In a simple mixture model, $z$ would stand outside the word plate, and each review would have one topic. LDA is a **mixed-membership** model. The order of the words plays no role, so a document is a **bag of words**.

**Why the Dirichlet distribution?** It is a distribution over probability vectors, with density proportional to $\prod_k\theta_k^{\alpha_k-1}$. After seeing counts $n_k$, the posterior is again a Dirichlet distribution, with parameters $\alpha_k+n_k$. Such a prior is called **conjugate**, and this makes the formulas below possible. A parameter acts like an imagined count. For values below one, most of the probability lies near the corners, so documents use few topics and topics use few words. Typical values are $\alpha\approx0.1$ or $50/K$, and $\beta$ between 0.01 and 0.1. Wallach, Mimno and McCallum (2009) found that learning a different $\alpha_k$ for each topic helps substantially, while different values for the words do not.

**Relation to matrix factorization.** The probability of word $w$ in document $d$ is $\sum_k\theta_{dk}\phi_{kw}$. So LDA approximates the large table of word frequencies by a product of a $D\times K$ and a $K\times V$ table, both nonnegative. **pLSA** (Hofmann, 1999) fits the same product by maximum likelihood without priors. Its number of parameters grows with the number of documents, and it has no rule for a new document. Nonnegative matrix factorization with the KL objective is the same fit in another language (Ding, Li and Peng, 2008).

### Inference: why the posterior is intractable

We see only the words. We want $\theta$, $\phi$ and $z$ given $w$. Bayes' rule needs the probability of all words,

```math
p(w)=\int\int\prod_k p(\phi_k)\prod_d p(\theta_d)\prod_{n}\Big(\sum_{k}\theta_{dk}\phi_{k,w_{dn}}\Big)\thinspace d\theta\thinspace d\phi .
```

Every word contributes a sum over $K$ topics. Multiplying out gives $K^N$ terms for $N$ words, and the shared $\phi$ ties all documents together. The observed words are common effects of topics and proportions: explaining away on a large scale. Two approximations are standard.

### Collapsed Gibbs sampling, derived

*Idea.* If we knew the topic of every word, estimating $\theta$ and $\phi$ would be counting. So sample only the topics $z$, one word at a time, and never store $\theta$ and $\phi$. "Collapsed" means that these two have been integrated out.

*Step 1: integrate.* Let $n_{dk}$ be the number of words in document $d$ with topic $k$, $n_{kw}$ the number of times that word $w$ has topic $k$ in the whole corpus, and $n_k$ the number of all words with topic $k$. For one document, the integral of $\prod_k\theta_k^{n_k}$ against a Dirichlet density is a ratio of normalizers, $B(n+\alpha)/B(\alpha)$ with $B(a)=\prod_k\Gamma(a_k)/\Gamma(\sum_ka_k)$. The topics give the same kind of factor. So

```math
p(z,w)=\prod_d\frac{B(n_{d\cdot}+\alpha)}{B(\alpha)}\prod_k\frac{B(n_{k\cdot}+\beta)}{B(\beta)} .
```

*Step 2: change one word.* Take out word $i$, which is the word $w$ in document $d$. Mark the counts without it by a superscript $-i$. Now give it topic $k$. This raises $n_{dk}$, $n_{kw}$ and $n_k$ by one. The gamma function satisfies $\Gamma(a+1)=a\Gamma(a)$. So in each ratio only one simple factor changes:

```math
p(z_i=k\mid z_{-i},w)\propto\left(n_{dk}^{-i}+\alpha\right)\frac{n_{kw}^{-i}+\beta}{n_k^{-i}+V\beta}.
```

*In words:* a topic is likely if it is already common in this document *and* if it often produces this word.

*By hand.* Two topics, $\alpha=1$, $\beta=0.1$, $V=10$. The word is *charge*. In this document, 3 other words have topic 1 and 1 has topic 2. In the corpus, *charge* has topic 1 in 2 of 19 cases, and topic 2 in 9 of 29 cases. The weights are $(3+1)\cdot\frac{2.1}{20}=0.42$ and $(1+1)\cdot\frac{9.1}{30}=0.607$. So topic 2 gets the probability 0.591, although the document prefers topic 1.

After enough sweeps, estimate $\hat\phi_{kw}=(n_{kw}+\beta)/(n_k+V\beta)$ and $\hat\theta_{dk}=(n_{dk}+\alpha)/(N_d+K\alpha)$, where $N_d$ is the length of the document. One sweep costs $O(NK)$.

Three practical points are asked about. **Label switching:** the numbers of the topics have no meaning, so topic 3 of one run may be topic 7 of another. Never average $\hat\phi$ over different runs without matching the topics. **Speed:** most counts are zero. SparseLDA (Yao, Mimno and McCallum, 2009) uses this, and AliasLDA and LightLDA combine prepared tables with a Metropolis–Hastings correction, so that the cost per word hardly depends on $K$. **Many machines:** approximate distributed LDA (Newman et al., 2009) lets each machine sample its documents with slightly outdated counts and adds up the changes afterwards. This is no longer an exact Gibbs sampler, but it works well in practice.

### Variational inference

The other way is mean field. For each document use a Dirichlet distribution with parameters $\gamma_d$ for the proportions, and for each word its own table $\varphi_{dn}$ over the topics, all independent. Apply the general rule "the new factor is the exponential of the average log joint". For the word table, the average of $\log\theta_{dk}$ under a Dirichlet is $\psi(\gamma_{dk})-\psi(\sum_j\gamma_{dj})$, where $\psi$ is the digamma function, the derivative of $\log\Gamma$. For the proportions, the average counts are added to $\alpha$:

```math
\varphi_{dnk}\propto\phi_{k,w_{dn}}\exp\left(\psi(\gamma_{dk})-\psi\left(\textstyle\sum_j\gamma_{dj}\right)\right),\qquad \gamma_{dk}=\alpha+\sum_n\varphi_{dnk}.
```

Repeat both until they do not change. Then update the topics with the expected counts, either as point estimates or with their own Dirichlet parameters $\lambda_{kw}=\beta+\sum_{d,n}\varphi_{dnk}\mathbb 1[w_{dn}=w]$. **Online variational Bayes** (Hoffman, Blei and Bach, 2010) does this with small batches of documents and a decreasing step size, so that it can process a stream. Scikit-learn and gensim offer it.

Which one? Variational inference is deterministic, easy to run in parallel and easy to stop, but biased: mean field is too sure of itself and depends on the start. Collapsed Gibbs is simple and correct in the limit, but there is no clear sign that it has run long enough.

### Evaluation and the number of topics

**Held-out likelihood.** The probability of a new document again needs an integral over $\theta$. Wallach et al. (2009) showed that a popular simple estimate, the harmonic mean, is badly wrong. An honest and simple test is **document completion**: estimate $\theta$ from the first half of a new document and score the second half. The result is often given as **perplexity**, $\exp(-\text{log-likelihood per word})$. It is the number of equally likely words that would be equally hard to guess. A model that knows nothing has perplexity $V$.

**Interpretability is something else.** Chang et al. (2009) let people find the intruder among the top words of a topic. The models with better held-out likelihood were sometimes *less* understandable. Topic **coherence** measures how often the top words of a topic occur together in reference texts, for example by the normalized pointwise mutual information

```math
\mathrm{NPMI}(w_i,w_j)=\log\frac{p(w_i,w_j)}{p(w_i)p(w_j)}\Big/\left(-\log p(w_i,w_j)\right),
```

which is 1 for words that always appear together, 0 for independent words and near −1 for words that never do. Röder, Both and Hinneburg (2015) compared many variants with human judgements. Choose $K$ by the purpose: coherence and reading if people use the topics, the validation score of the later task if a classifier uses them.

The **hierarchical Dirichlet process** (Teh et al., 2006) lets the number of topics grow with the data. It removes the choice of $K$ and introduces other parameters with a similar role.

### Laboratory: collapsed Gibbs on a corpus drawn from the model

The laboratory generates 300 documents of 60 words from an LDA model with four topics over 40 words. Each true topic puts 80 percent of its mass on its own block of ten words. It trains on 250 documents and tests document completion on the other 50.

```python
import numpy as np, time
# Laboratory: latent Dirichlet allocation by collapsed Gibbs sampling, on a corpus drawn from the model itself.
lda_rng = np.random.default_rng(4801)
lda_K, lda_V, lda_D, lda_len = 4, 40, 300, 60
lda_alpha, lda_beta = 0.3, 0.05
# True topics: each concentrates on its own block of 10 words, with a little mass elsewhere.
lda_phi_true = np.full((lda_K, lda_V), 0.2 / (lda_V - 10))
for k in range(lda_K):
    lda_phi_true[k, 10 * k:10 * (k + 1)] = 0.8 / 10
lda_theta_true = lda_rng.dirichlet(np.full(lda_K, lda_alpha), size=lda_D)
lda_docs = []
for d in range(lda_D):
    z = lda_rng.choice(lda_K, size=lda_len, p=lda_theta_true[d])
    lda_docs.append(np.array([lda_rng.choice(lda_V, p=lda_phi_true[k]) for k in z]))
lda_train, lda_test = lda_docs[:250], lda_docs[250:]
```

```python
def lda_gibbs(docs, K, V, alpha, beta, sweeps, rng):
    """Collapsed Gibbs sampling: theta and phi are integrated out; only the topic of each token is sampled."""
    z = [rng.integers(K, size=len(doc)) for doc in docs]
    n_dk = np.zeros((len(docs), K)); n_kw = np.zeros((K, V)); n_k = np.zeros(K)
    for d, doc in enumerate(docs):
        for w, k in zip(doc, z[d]):
            n_dk[d, k] += 1; n_kw[k, w] += 1; n_k[k] += 1
    trace = []
    for s in range(sweeps):
        for d, doc in enumerate(docs):
            for i, w in enumerate(doc):
                k = z[d][i]
                n_dk[d, k] -= 1; n_kw[k, w] -= 1; n_k[k] -= 1          # remove the token's own assignment
                p = (n_dk[d] + alpha) * (n_kw[:, w] + beta) / (n_k + V * beta)
                k = rng.choice(K, p=p / p.sum())
                z[d][i] = k
                n_dk[d, k] += 1; n_kw[k, w] += 1; n_k[k] += 1
        phi = (n_kw + beta) / (n_k[:, None] + V * beta)
        theta = (n_dk + alpha) / (n_dk.sum(1, keepdims=True) + K * alpha)
        trace.append(np.mean([np.log(theta[d] @ phi[:, doc]).sum() / len(doc) for d, doc in enumerate(docs)]))
    return phi, theta, trace

t0 = time.time()
lda_phi, lda_theta, lda_trace = lda_gibbs(lda_train, lda_K, lda_V, lda_alpha, lda_beta, 60, np.random.default_rng(4802))
print(f"training log-likelihood per token: sweep 1 {lda_trace[0]:.3f}, sweep 10 {lda_trace[9]:.3f}, sweep 60 {lda_trace[-1]:.3f}"
      f" (true-parameter value {np.mean([np.log(lda_theta_true[d] @ lda_phi_true[:, doc]).sum()/len(doc) for d, doc in enumerate(lda_train)]):.3f}); {time.time()-t0:.1f} s")
# Topics are identified only up to permutation: match each learned topic to the closest true topic.
from itertools import permutations
lda_tv = lambda a, b: 0.5 * np.abs(a - b).sum()
lda_perm = min(permutations(range(lda_K)), key=lambda p: sum(lda_tv(lda_phi[p[k]], lda_phi_true[k]) for k in range(lda_K)))
print("total-variation distance of each matched topic:", [round(lda_tv(lda_phi[lda_perm[k]], lda_phi_true[k]), 3) for k in range(lda_K)])
print("top words of learned topics:", [sorted(np.argsort(-lda_phi[lda_perm[k]])[:5].tolist()) for k in range(lda_K)])

def lda_fold_in(doc, phi, alpha, sweeps, rng):
    """Held-out document: keep phi fixed, sample its topic assignments, return theta."""
    K = len(phi); z = rng.integers(K, size=len(doc)); n = np.bincount(z, minlength=K).astype(float)
    for _ in range(sweeps):
        for i, w in enumerate(doc):
            n[z[i]] -= 1
            p = (n + alpha) * phi[:, w]; z[i] = rng.choice(K, p=p / p.sum()); n[z[i]] += 1
    return (n + alpha) / (n.sum() + K * alpha)

def lda_perplexity(docs, phi, alpha, rng):
    # Document completion: estimate theta from the first half of each document, score the second half.
    ll, n = 0.0, 0
    for doc in docs:
        h = len(doc) // 2
        th = lda_fold_in(doc[:h], phi, alpha, 20, rng)
        ll += np.log(th @ phi[:, doc[h:]]).sum(); n += len(doc) - h
    return np.exp(-ll / n)
lda_unigram = (np.bincount(np.concatenate(lda_train), minlength=lda_V) + 1) / (sum(map(len, lda_train)) + lda_V)
lda_unigram_pp = np.exp(-np.mean(np.log(lda_unigram[np.concatenate([d[len(d)//2:] for d in lda_test])])))
print(f"held-out perplexity: unigram {lda_unigram_pp:.1f}, LDA K=4 {lda_perplexity(lda_test, lda_phi, lda_alpha, np.random.default_rng(4803)):.1f},"
      f" true model {lda_perplexity(lda_test, lda_phi_true, lda_alpha, np.random.default_rng(4803)):.1f} (vocabulary {lda_V})")
for K_try in (2, 8):
    phi_k, _, _ = lda_gibbs(lda_train, K_try, lda_V, lda_alpha, lda_beta, 40, np.random.default_rng(4804))
    print(f"held-out perplexity with K={K_try}: {lda_perplexity(lda_test, phi_k, lda_alpha, np.random.default_rng(4803)):.1f}")
```

The run prints the following. The training log-likelihood per token rises from −3.683 after the first sweep to −3.457 after ten and −3.335 after sixty. It ends slightly *above* the value of the true parameters (−3.352), because each document's proportions are fitted to its own words. This is why held-out evaluation is needed. The learned topics have total variation distances of 0.08 to 0.12 from the true ones, and the five most probable words of each fall into the right block.

| Model | Held-out perplexity |
|---|---:|
| Word frequencies only | 40.0 |
| LDA, $K=2$ | 36.8 |
| LDA, $K=4$ | 31.2 |
| LDA, $K=8$ | 31.3 |
| True model | 30.5 |

Two topics are clearly too few. Eight are hardly worse than the correct four, because surplus topics split a true topic or stay almost empty. Held-out likelihood therefore detects too few topics much more sharply than too many. This is one reason why $K$ is often chosen by coherence or by the later use.

### LDA in an applied-science interview

"Group customer reviews by what they discuss." LDA is a reasonable start, and the comparison to know is **clustering of embeddings**. Encode each review with a sentence encoder, reduce the dimension (for example with UMAP), cluster (for example with HDBSCAN; both are explained in Chapter 10), and describe each cluster by its characteristic words. [BERTopic](https://arxiv.org/abs/2203.05794) (Grootendorst, 2022) is this recipe with a class-based TF-IDF for the description. Embeddings know that *battery life* and *lasts all day* belong together, and they work for short texts, in which too few words occur together for LDA. LDA gives each document a *mixture*, runs cheaply, and its topics are directly lists of words. [ProdLDA](https://arxiv.org/abs/1703.01488) (Srivastava and Sutton, 2017) trains a model of the LDA type with a variational autoencoder.

Newer systems ask a language model. [TopicGPT](https://arxiv.org/abs/2311.01449) (Pham et al., 2023) lets it propose topics with names and descriptions; its authors report a closer agreement with human categories than for the older methods they compare. The price is a call per document. [TopicMerge](https://arxiv.org/abs/2610.19323) (Raffel et al., 2026, preprint) first makes many small clusters with embeddings and asks the model only whether two of them should be merged; the authors report over 92 percent fewer calls than methods that ask for every document.

Whatever the method, the hard parts remain: cleaning the text of boilerplate and very common words, agreeing with the user on how fine the topics should be, and checking that they are stable over random seeds and over time.

## Graphical ideas in current systems

Few new products are advertised as graphical models. The algorithms work inside other systems. This section shows where, and the recent-work part lists what we found up to December 2026.

### Forcing a language model to obey a constraint

A language model must produce valid JSON, or a sentence that contains a given word. The common method is **masking**: at each step, set the probability of every token to zero after which the constraint can no longer be fulfilled, and normalize the rest. The output is always valid. But is it drawn from the right distribution, the model's distribution *given* that the constraint holds?

*A tiny language model.* A sentence starts with *the*. Then comes *cat* with probability 0.7 or *dog* with 0.3. Cats bark with probability 0.01 and sleep otherwise. Dogs bark or sleep with probability 0.5 each. The constraint: the sentence must contain *barks*. After *the*, both animals are still possible, so the mask does nothing, and *cat* is chosen with probability 0.7. After *cat*, only *barks* is allowed. So masking says "the cat barks" in 70 percent of the cases. The true conditional distribution compares 0.7 · 0.01 = 0.007 with 0.3 · 0.5 = 0.15, so the cat should appear with probability $0.007/0.157=0.045$.

This is the label-bias problem again. Each step is normalized locally, and a decision that has become nearly impossible to continue passes on all its mass. The cure is also the same: weigh each next token by the probability that the constraint *will still be fulfilled* afterwards. This probability is exactly a backward message $\beta$.

For a Markov chain or an HMM we can compute it. Write the constraint as a **finite automaton**, a machine with a few states that reads the words and knows how far the constraint is fulfilled. Here it has two states, "no *barks* yet" and "done". Run the backward algorithm on pairs (word, automaton state).

```python
# A constraint on generated text: masking step by step against exact conditioning.
import itertools
import numpy as np
words = ("the", "cat", "dog", "barks", "sleeps", ".")
start = np.array([1.0, 0, 0, 0, 0, 0])
nxt = np.array([[0, 0.7, 0.3, 0.00, 0.00, 0],                 # the
                [0, 0.0, 0.0, 0.01, 0.99, 0],                 # cat
                [0, 0.0, 0.0, 0.50, 0.50, 0],                 # dog
                [0, 0.0, 0.0, 0.00, 0.00, 1],                 # barks
                [0, 0.0, 0.0, 0.00, 0.00, 1],                 # sleeps
                [0, 0.0, 0.0, 0.00, 0.00, 1]])                # . (stays)
LENGTH = 4
# Automaton for "barks occurs": state 0 = not yet, state 1 = done.
step = lambda q, w: 1 if q == 1 or words[w] == "barks" else 0

# can[k][q, w]: probability of success with k words to go, now in q after word w.
can = [np.array([np.zeros(6), np.ones(6)])]
for k in range(1, LENGTH):
    can.append(np.array([[sum(nxt[w, v] * can[-1][step(q, v), v] for v in range(6))
                          for w in range(6)] for q in (0, 1)]))
print("P(barks occurs) = %.4f" % (start @ [can[-1][step(0, w), w] for w in range(6)]))

def law(rule):
    """Probability of every sentence when each step uses rule(q, w, k)."""
    out = {}
    for s in itertools.product(range(6), repeat=LENGTH):
        p, q = start[s[0]], step(0, s[0])
        for i in range(1, LENGTH):
            if p == 0:
                break
            p *= rule(q, s[i - 1], LENGTH - i)[s[i]]
            q = step(q, s[i])
        if p > 0:
            out[" ".join(words[w] for w in s)] = p
    return out

def masked(q, w, k):
    """Forbid words after which success has become impossible, renormalise."""
    p = np.array([nxt[w, v] * (can[k - 1][step(q, v), v] > 0) for v in range(6)])
    return p / p.sum()

def conditioned(q, w, k):
    """Weigh every word by the probability of still succeeding."""
    p = np.array([nxt[w, v] * can[k - 1][step(q, v), v] for v in range(6)])
    return p / p.sum()

free = law(lambda q, w, k: nxt[w])
good = {s: p for s, p in free.items() if "barks" in s}
truth = {s: p / sum(good.values()) for s, p in good.items()}
for name, rule in (("masked", masked), ("conditioned", conditioned)):
    got = law(rule)
    print("%-12s total variation distance to the true conditional law %.3f" % (
          name, 0.5 * sum(abs(got.get(s, 0) - truth.get(s, 0))
                          for s in set(got) | set(truth))))
    for s, p in sorted(got.items(), key=lambda kv: -kv[1])[:3]:
        print("     %-26s %.3f (true %.3f)" % (s, p, truth.get(s, 0)))
```

The program confirms the numbers over all sentences of four words: total variation distance 0.655 for masking and zero for the corrected rule.

For a real language model the backward message cannot be computed, because the future depends on the entire past. Three ways are in use. **GeLaTo** ([Zhang et al., 2023](https://arxiv.org/abs/2304.07438)) trains an HMM to imitate the language model and takes the backward messages from the HMM. **Ctrl-G** ([Zhang et al., 2024](https://arxiv.org/abs/2406.13892)) extends this to all constraints that a deterministic finite automaton can express. For inserting text under constraints with a model of 7 billion parameters, its authors report that people rated the results as satisfactory more than 30 percent more often than those of GPT-4. [TRACE](https://arxiv.org/abs/2504.18535) (Weng, Wang and Van den Broeck, 2025) uses the same idea with a small classifier for properties such as "not toxic". The second way is **sequential Monte Carlo**: run many generations as particles, weigh and resample them ([Lew et al., 2023](https://arxiv.org/abs/2306.03081); [Loula et al., 2025](https://arxiv.org/abs/2504.13139)). The third combines both: [Dang et al. (2026)](https://arxiv.org/abs/2606.01926) build proposals from automata and HMMs that look ahead and report that the particles reach the target distribution with far fewer samples than with masking.

### Probabilistic programs

We have written special code for each model. A **probabilistic programming language** separates the two: the user writes the *story* as a program with random choices, and a general algorithm does the inference. Stan, PyMC, Pyro, NumPyro and Gen are well-known systems. The core is small enough to write here. The program below runs the story of the lawn. At each random choice it asks whether the value was observed. If so, it uses this value and multiplies the weight of the run by its probability. This is likelihood weighting for any program.

```python
# A probabilistic program in thirty lines: write the story, get the posterior.
import numpy as np

class Trace:
    """Runs a model once; observed values are fixed and leave a weight behind."""
    def __init__(self, data, rng):
        self.data, self.rng, self.log_weight = data, rng, 0.0
    def flip(self, name, p):
        if name not in self.data:
            return self.rng.random() < p
        value = self.data[name]
        q = p if value else 1 - p
        self.log_weight += np.log(q) if q > 0 else -np.inf
        return value

def lawn(t):
    rain = t.flip("rain", 0.2)
    sprinkler = t.flip("sprinkler", 0.5)
    table = {(1, 1): 1.0, (1, 0): 0.8, (0, 1): 0.7, (0, 0): 0.1}
    wet = t.flip("wet", table[int(rain), int(sprinkler)])
    t.flip("slippery", 0.8 if wet else 0.2)
    return rain

def infer(model, data, runs, rng):
    """Likelihood weighting: a weighted average over runs of the program."""
    values, logs = [], []
    for _ in range(runs):
        t = Trace(data, rng)
        values.append(model(t))
        logs.append(t.log_weight)
    w = np.exp(np.array(logs) - max(logs))
    return (w @ np.array(values)) / w.sum(), w.sum() ** 2 / (w ** 2).sum()

rng = np.random.default_rng(48)
for data, truth in (({"slippery": 1}, 0.296), ({"wet": 1}, 0.36),
                    ({"wet": 1, "sprinkler": 1}, 0.263)):
    estimate, ess = infer(lawn, data, 20_000, rng)
    print("P(rain | %s): %.3f (exact %.3f), effective runs %.0f of 20,000"
          % (data, estimate, truth, ess))
```

With 20,000 runs it finds 0.288, 0.350 and 0.261 for the three questions, near the exact 0.296, 0.360 and 0.263. The first two are about two standard errors too low, so do not read the third digit. Serious systems use better algorithms: Hamiltonian Monte Carlo for continuous variables, or automatic variational inference ([ADVI, Kucukelbir et al., 2016](https://arxiv.org/abs/1603.00788)), in which the gradient of the program is computed automatically.

Language models now write such programs from a description in words. [Large Language Bayes](https://arxiv.org/abs/2504.14025) (Domke, 2025) lets a model propose many programs and averages their answers with proper weights. Two preprints from 2026 describe what goes wrong. When models are trained to write programs with a high likelihood, they learn to write programs whose probabilities do not add up to one ([Karwowski et al.](https://arxiv.org/abs/2603.24126)). And the usual checks notice *that* a program is wrong, but often not *where* ([Xu et al.](https://arxiv.org/abs/2606.31630)).

### Amortized inference

Message passing and sampling start from zero for each new observation. If the same model is used for millions of observations, one can train a network that maps the observation directly to an approximate posterior. This is **amortized inference**: pay once for training, then answer quickly. The encoder of a variational autoencoder is the best-known case (Chapter 22). The network can also be trained on pairs drawn from the model itself, "hidden values and what they produce", without any real data.

The graph helps here as well. In **Delta-AI** ([Falet et al., 2023](https://arxiv.org/abs/2310.02423)) a sampler is trained with a *local* condition: each variable must have the right distribution given its Markov blanket. So a training step touches only a few variables. **Neural enhanced belief propagation** ([Satorras and Welling, 2020](https://arxiv.org/abs/2003.01998)) runs a graph network beside the messages and lets it correct them. Message-passing graph networks (Chapter 49) can be seen as belief propagation with learned functions.

### Tensor networks and circuits

A table over $n$ variables is a **tensor** with $n$ indices. A **tensor network** writes it as many small tensors with shared indices that are summed over. This is the same thing as a factor graph with hidden variables, and *contracting* the network is variable elimination. The simplest case is a chain, called **matrix product state** in physics and **tensor train** in numerical mathematics. An HMM is such a chain with nonnegative entries. [Glasser et al. (2019)](https://arxiv.org/abs/1907.03741) make this correspondence precise and compare it with **Born machines**, in which a probability is the *square* of a contracted number, so that the entries may be negative. For some distributions one form needs far fewer parameters than the other. [Han et al. (2018)](https://arxiv.org/abs/1709.01662) train such chains on small images. **Probabilistic circuits**, mentioned above, are a related family with guaranteed fast marginals.

### CRFs and neural networks today

With strong pretrained encoders, a CRF layer has become an optional part. With forbidden transitions it still guarantees valid tag sequences, and it gives exact marginals. [Torch-Struct](https://arxiv.org/abs/2002.00876) (Rush, 2020) offers chains, segmentations and trees as differentiable distributions. The chain has returned in an unexpected place. **Diffusion language models** fill in many tokens at once, and if they choose each one independently, neighbours do not fit together. [Bjerregaard and Winther (2026)](https://arxiv.org/abs/2612.29437) put a small linear-chain CRF with low-rank transitions on a frozen diffusion model and draw the missing tokens jointly. They report better text than the native decoder in half the steps. [Floquet, Le Roux and Tomeh (2026)](https://arxiv.org/abs/2606.18856) use a CRF inside each denoising step for tagging and also report that most of their gain comes from the diffusion, and that explicit structure adds small gains, largest without pretraining. This fits our own small experiment, in which most of the gain came from the rules and little from the sequence loss.

## Research state, 2020–2026

This part lists further work that we found in a search of arXiv in December 2026. It is a selection and not a complete review. We read the abstracts. Items from 2026 are preprints unless we say otherwise, and we repeated none of their experiments.

**HMMs at scale.** [Chiu and Rush (2020)](https://arxiv.org/abs/2011.04640) train HMM language models with very many states and exact inference. They are better than earlier HMMs and n-gram models and approach neural models, without reaching them. [Chiu, Deng and Rush (2022)](https://arxiv.org/abs/2201.02715) use low-rank transition matrices, so that a step costs less than $K^2$. [Gao and Yang (2025)](https://arxiv.org/abs/2509.25439) compress an HMM with 4,096 states for constrained generation to 8 bits without loss.

**Do language models carry belief states?** [Shai et al. (2024)](https://arxiv.org/abs/2405.15943) train Transformers on data from HMMs and find the filter distribution as a linear image in the activations. [Dai et al. (2025)](https://arxiv.org/abs/2506.07298) report that pretrained language models predict HMM data in the prompt nearly optimally. [Balcells et al. (2026)](https://arxiv.org/abs/2609.17376) find belief states in the activations of six open models and show by interventions that they are used. A preprint with the title [Transformers are Bayesian Networks](https://arxiv.org/abs/2603.17063) (Coppola, 2026) makes a much stronger claim, for a special type of network. We have not checked its proofs and would not repeat its title as a fact.

**Approximate inference.** [Lázaro-Gredilla et al. (2024)](https://arxiv.org/abs/2406.17863) show that planning, too, is a variational problem of the kind in this chapter, with other weights on the entropy terms. [Badreddine et al. (2026)](https://arxiv.org/abs/2611.13862) use tensor trains to approximate counting problems that join a neural network with logical rules.

**Probabilistic circuits.** [Peharz (2026)](https://arxiv.org/abs/2608.16565) gives an overview. [Sharma et al. (2026)](https://arxiv.org/abs/2612.32857) combine a neural recognizer with a circuit and replace an average that takes exponential time by an approximation that takes time linear in the size of the circuit.

**Structure learning.** [Kitson and Constantinou (2026)](https://arxiv.org/abs/2608.27472) combine learning from data with the opinions of language models. In their 26 test networks the data were better at finding edges, and the language models at giving them a direction; a simple average of both was better than the better single source in 22. Well-known test networks may of course occur in the training texts of language models. [Lyu, Kolar and Aragam (2026)](https://arxiv.org/abs/2611.30822) prove that a fast approximation of cross-validation selects the right graph under stated conditions. [Yang and Chen (2026)](https://arxiv.org/abs/2612.34740) improve exact search by integer programming. [Chavira-Flores et al. (2026)](https://arxiv.org/abs/2610.36502) show that nearly all known separation criteria, d-separation among them, can be checked in linear time by a search like ours.

## Implementation laboratory

The following program collects the main algorithms in one place and compares each with brute force. It covers the exclusive-or collider, belief propagation on a random tree, the star with hard evidence and its three elimination orders, forward–backward, Viterbi and Baum–Welch, the Kalman filter and smoother against conditioning of the complete joint Gaussian, and the CRF with automatic differentiation.

```python
import numpy as np, itertools, torch
rng = np.random.default_rng(0)

# 1. Collider: A, C independent fair bits, B = A xor C.
samples = rng.integers(0, 2, size=(100_000, 2)); A, C = samples[:, 0], samples[:, 1]; B = A ^ C
print(f"corr(A,C) = {np.corrcoef(A, C)[0, 1]:+.3f}; given B=0: P(A=C) = {np.mean(A[B == 0] == C[B == 0]):.3f}")

# 2. Belief propagation on a random tree vs brute-force marginals.
K, n = 3, 7
edges = [(i, int(rng.integers(0, i))) for i in range(1, n)]                    # random tree
phi = rng.uniform(0.2, 1.0, (n, K)); psi = {e: rng.uniform(0.2, 1.0, (K, K)) for e in edges}
nbr = {i: [] for i in range(n)}
for (i, j) in edges: nbr[i].append(j); nbr[j].append(i)
pot = lambda i, j: psi[(i, j)] if (i, j) in psi else psi[(j, i)].T            # psi(x_i, x_j)
msgs = {}
def msg(i, j):                                                                 # m_{i->j}(x_j), recursive on the tree
    if (i, j) not in msgs:
        prod = phi[i].copy()
        for k in nbr[i]:
            if k != j: prod = prod * msg(k, i)
        m = prod @ pot(i, j); msgs[(i, j)] = m / m.sum()
    return msgs[(i, j)]
bp = np.array([phi[i] * np.prod([msg(k, i) for k in nbr[i]], axis=0) for i in range(n)]); bp /= bp.sum(1, keepdims=True)
joint = np.zeros((K,) * n)
for x in itertools.product(range(K), repeat=n):
    joint[x] = np.prod([phi[i, x[i]] for i in range(n)]) * np.prod([psi[(i, j)][x[i], x[j]] for (i, j) in edges])
joint /= joint.sum()
brute = np.array([joint.sum(axis=tuple(a for a in range(n) if a != i)) for i in range(n)])
print("BP vs brute-force marginals, max error:", np.abs(bp - brute).max())

# Hard evidence on a star. Axes in the enumerated joint are C, A, B, D.
observed_a = np.array([0.0, 1.0])
equal = np.eye(2)
edge_b = np.array([[2.0, 1.0], [1.0, 3.0]])
edge_d = np.array([[1.0, 4.0], [2.0, 1.0]])
star = [((1,), observed_a), ((0, 1), equal), ((0, 2), edge_b), ((0, 3), edge_d)]
star_joint = np.empty((2, 2, 2, 2))
for c, a, b, d in itertools.product(range(2), repeat=4):
    star_joint[c, a, b, d] = observed_a[a] * equal[c, a] * edge_b[c, b] * edge_d[c, d]

def eliminate_all(factors, order):
    factors = list(factors)
    largest_table = 1
    for variable in order:
        participating = [(scope, values) for scope, values in factors if variable in scope]
        factors = [(scope, values) for scope, values in factors if variable not in scope]
        scope = tuple(sorted({axis for axes, _ in participating for axis in axes}))
        product = np.ones((2,) * len(scope))
        for axes, values in participating:
            product *= values.reshape(tuple(2 if axis in axes else 1 for axis in scope))
        largest_table = max(largest_table, product.size)
        summed = product.sum(axis=scope.index(variable))
        factors.append((tuple(axis for axis in scope if axis != variable), summed))
    return np.prod([values for _, values in factors]), largest_table

center_weight = (equal @ observed_a) * edge_b.sum(axis=1) * edge_d.sum(axis=1)
np.testing.assert_array_equal(center_weight, star_joint.sum(axis=(1, 2, 3)))
normalizer = center_weight.sum()
assert normalizer == 12
np.testing.assert_allclose(star_joint.sum(axis=(0, 1, 3)) / normalizer, [0.25, 0.75])
np.testing.assert_allclose(star_joint.sum(axis=(0, 1, 2)) / normalizer, [2 / 3, 1 / 3])
for order, peak in [((1, 2, 3, 0), 4), ((1, 0, 2, 3), 8), ((0, 1, 2, 3), 16)]:
    assert eliminate_all(star, order) == (normalizer, peak)
conflicting_evidence = star + [((0,), np.array([1.0, 0.0]))]
assert eliminate_all(conflicting_evidence, (1, 2, 3, 0))[0] == 0

# 3. HMM: forward likelihood, posteriors, and Viterbi vs enumeration; Baum-Welch monotonicity.
K, V, T = 3, 4, 7
pi = rng.dirichlet(np.ones(K)); Atr = rng.dirichlet(np.ones(K), K); Bem = rng.dirichlet(np.ones(V), K)
x = rng.integers(0, V, T)
def forward_backward(pi, A, B, x):
    steps, states = len(x), len(pi)
    if steps == 0:
        return 0.0, np.empty((0, states)), np.empty((0, states, states))

    filtered = np.empty((steps, states))
    backward = np.ones_like(filtered)
    scales = np.empty(steps)
    predicted = pi
    for t, symbol in enumerate(x):
        weights = predicted * B[:, symbol]
        scales[t] = weights.sum()
        if scales[t] == 0:
            raise ValueError("the observation prefix has zero probability")
        filtered[t] = weights / scales[t]
        predicted = filtered[t] @ A

    pair_posterior = np.empty((steps - 1, states, states))
    for t in range(steps - 2, -1, -1):
        next_factor = B[:, x[t + 1]] * backward[t + 1] / scales[t + 1]
        backward[t] = A @ next_factor
        pair_posterior[t] = filtered[t, :, None] * A * next_factor[None, :]
    return np.log(scales).sum(), filtered * backward, pair_posterior


one_ll, one_gamma, one_xi = forward_backward(pi, Atr, Bem, x[:1])
assert one_gamma.shape == (1, K) and one_xi.shape == (0, K, K)
np.testing.assert_allclose(np.exp(one_ll), pi @ Bem[:, x[0]])
assert forward_backward(pi, Atr, Bem, x[:0])[0] == 0
try:
    forward_backward(np.array([1.0]), np.array([[1.0]]), np.array([[1.0, 0.0]]), [1])
except ValueError:
    pass
else:
    raise AssertionError("an impossible sequence has no posterior")

ll, gamma, xi = forward_backward(pi, Atr, Bem, x)
paths = list(itertools.product(range(K), repeat=T))
pj = np.array([pi[z[0]] * Bem[z[0], x[0]] * np.prod([Atr[z[t - 1], z[t]] * Bem[z[t], x[t]] for t in range(1, T)]) for z in paths])
post = np.zeros((T, K))
for z, p in zip(paths, pj):
    for t in range(T): post[t, z[t]] += p
print(f"HMM log-likelihood: forward {ll:.10f}, enumeration {np.log(pj.sum()):.10f}; posterior max error {np.abs(gamma - post / pj.sum()).max():.1e}")
def viterbi(pi, A, B, x):
    if len(x) == 0:
        return []
    # An impossible transition or emission has log probability -infinity.
    with np.errstate(divide="ignore"):
        log_transition = np.log(A)
        log_emission = np.log(B)
        scores = np.log(pi) + log_emission[:, x[0]]
    backpointers = []
    for symbol in x[1:]:
        candidates = scores[:, None] + log_transition
        backpointers.append(candidates.argmax(axis=0))
        scores = candidates.max(axis=0) + log_emission[:, symbol]
    if np.isneginf(scores).all():
        raise ValueError("the observation sequence has no possible state path")
    path = [int(scores.argmax())]
    for previous_states in reversed(backpointers):
        path.append(int(previous_states[path[-1]]))
    return path[::-1]

print("Viterbi path", viterbi(pi, Atr, Bem, x), "== enumeration argmax", list(paths[int(pj.argmax())]),
      "| per-position argmax", list(gamma.argmax(1)))
joint_two_steps = np.array([[0.21, 0, 0.18], [0.03, 0.30, 0], [0.04, 0.22, 0.02]])
two_step_prior = joint_two_steps.sum(axis=1)
two_step_transition = joint_two_steps / two_step_prior[:, None]
certain_emission = np.ones((3, 1))
ll_two_steps, gamma_two_steps, xi_two_steps = forward_backward(
    two_step_prior, two_step_transition, certain_emission, [0, 0]
)
np.testing.assert_allclose(ll_two_steps, 0, atol=1e-14)
np.testing.assert_allclose(gamma_two_steps, [two_step_prior, joint_two_steps.sum(axis=0)])
np.testing.assert_allclose(xi_two_steps[0], joint_two_steps)
assert gamma_two_steps.argmax(axis=1).tolist() == [0, 1]
assert xi_two_steps[0, 0, 1] == 0
assert viterbi(two_step_prior, two_step_transition, certain_emission, [0, 0]) == [1, 1]

xs = [rng.integers(0, V, 50) for _ in range(20)]                               # Baum-Welch on 20 sequences
p_, A_, B_ = rng.dirichlet(np.ones(K)), rng.dirichlet(np.ones(K), K), rng.dirichlet(np.ones(V), K)
lls = []
for it in range(15):
    acc_pi, acc_A, acc_B, tot = np.zeros(K), np.zeros((K, K)), np.zeros((K, V)), 0.0
    for s in xs:
        l, g, xi_ = forward_backward(p_, A_, B_, s); tot += l
        acc_pi += g[0]; acc_A += xi_.sum(0)
        for t, v in enumerate(s): acc_B[:, v] += g[t]
    lls.append(tot); p_ = acc_pi / acc_pi.sum(); A_ = acc_A / acc_A.sum(1, keepdims=True); B_ = acc_B / acc_B.sum(1, keepdims=True)
print("Baum-Welch log-likelihood monotone:", all(b >= a - 1e-9 for a, b in zip(lls, lls[1:])), f"({lls[0]:.2f} -> {lls[-1]:.2f})")

# 4. Kalman filter equals exact Gaussian conditioning of the joint (constant-velocity model, position observed).
dt, T = 1.0, 6
F = np.array([[1, dt], [0, 1]]); H = np.array([[1.0, 0.0]]); Q = 0.05 * np.eye(2); R = np.array([[0.5]])
m0, P0 = np.zeros(2), np.eye(2)
z = [rng.multivariate_normal(m0, P0)]
for t in range(1, T): z.append(F @ z[-1] + rng.multivariate_normal(np.zeros(2), Q))
obs = np.array([H @ zt + rng.normal(0, np.sqrt(R[0, 0]), 1) for zt in z])[:, 0]
m, P = m0, P0
predicted, filtered_states = [], []
for t in range(T):
    if t > 0:
        m, P = F @ m, F @ P @ F.T + Q
    predicted.append((m, P))
    S = H @ P @ H.T + R
    gain = np.linalg.solve(S, H @ P).T
    m = m + gain @ (obs[t:t + 1] - H @ m)
    residual_map = np.eye(2) - gain @ H
    P = residual_map @ P @ residual_map.T + gain @ R @ gain.T
    filtered_states.append((m, P))

# Batch baseline: condition the joint Gaussian over all states on all observations.
Phi = [np.linalg.matrix_power(F, t) for t in range(T)]
Cz = np.zeros((2 * T, 2 * T))
for s in range(T):
    for t in range(T):
        c = Phi[s] @ P0 @ Phi[t].T + sum(Phi[s - k] @ Q @ Phi[t - k].T for k in range(1, min(s, t) + 1))
        Cz[2 * s:2 * s + 2, 2 * t:2 * t + 2] = c
Hb = np.kron(np.eye(T), H)
Sxx = Hb @ Cz @ Hb.T + np.kron(np.eye(T), R)
Szx = Cz @ Hb.T
m_batch = Szx @ np.linalg.solve(Sxx, obs)
P_batch = Cz - Szx @ np.linalg.solve(Sxx, Szx.T)
np.testing.assert_allclose(m, m_batch[-2:], atol=1e-12)
np.testing.assert_allclose(P, P_batch[-2:, -2:], atol=1e-12)

# Smoothing recovers every diagonal block of the batch posterior.
smooth_m, smooth_P = filtered_states[-1]
for t in range(T - 2, -1, -1):
    m_t, P_t = filtered_states[t]
    m_next, P_next = predicted[t + 1]
    smoothing_gain = np.linalg.solve(P_next, F @ P_t).T
    smooth_m = m_t + smoothing_gain @ (smooth_m - m_next)
    smooth_P = P_t + smoothing_gain @ (smooth_P - P_next) @ smoothing_gain.T
    state_slice = slice(2 * t, 2 * t + 2)
    np.testing.assert_allclose(smooth_m, m_batch[state_slice], atol=1e-12)
    np.testing.assert_allclose(smooth_P, P_batch[state_slice, state_slice], atol=1e-12)

prior_variance = np.float32(1)
measurement_variance = np.float32(1e-10)
gain32 = prior_variance / (prior_variance + measurement_variance)
remainder32 = np.float32(1) - gain32
short = remainder32 * prior_variance
joseph = remainder32**2 * prior_variance + gain32**2 * measurement_variance
assert short == 0
np.testing.assert_allclose(joseph, 1 / (1 + 1 / float(measurement_variance)), rtol=1e-7, atol=0)
print("Kalman filter and smoother match the batch Gaussian posterior.")

# 5. Linear-chain CRF: log Z by forward algorithm vs enumeration; autograd of log Z gives the marginals.
T, K = 5, 3
U = torch.randn(T, K, dtype=torch.float64, requires_grad=True); Vt = torch.randn(K, K, dtype=torch.float64, requires_grad=True)
def logZ(U, Vt):
    a = U[0]
    for t in range(1, T): a = U[t] + torch.logsumexp(a[:, None] + Vt, 0)
    return torch.logsumexp(a, 0)
lz = logZ(U, Vt); lz.backward()
scores = torch.stack([sum(U[t, y[t]] for t in range(T)) + sum(Vt[y[t - 1], y[t]] for t in range(1, T))
                      for y in itertools.product(range(K), repeat=T)])
probs = torch.softmax(scores.detach(), 0); marg = torch.zeros(T, K, dtype=torch.float64)
for p, y in zip(probs, itertools.product(range(K), repeat=T)):
    for t in range(T): marg[t, y[t]] += p
print(f"CRF log Z: forward {lz.item():.10f}, enumeration {torch.logsumexp(scores, 0).item():.10f}; "
      f"d logZ / dU equals marginals: {torch.allclose(U.grad, marg)}")
```

**Measured results.**

| Check | Result |
|---|---|
| Exclusive or, 100,000 samples | correlation of $A$ and $C$ is −0.006; given $B=0$ they are always equal |
| Belief propagation on a tree with 7 nodes and 3 states | equal to enumeration of 2,187 configurations up to $4\cdot10^{-16}$ |
| HMM log-likelihood | −11.3801006892 by both ways; posteriors equal up to $6\cdot10^{-16}$ |
| Viterbi | the best enumerated path; in the two-step example B→B |
| Baum–Welch on 20 random sequences, 15 rounds | log-likelihood rises in every round, from −1495.8 to −1386.3 |
| Kalman filter and smoother | equal to the joint Gaussian within the tolerance of $10^{-12}$ |
| Joseph form in float32 | positive variance, while the short form returns zero |
| CRF | $\log Z$ equals enumeration over 243 labellings; the automatic gradient equals the marginals |

The last digits of the rounding errors depend on the machine.

### Compare the best path with the most likely states

An HMM posterior answers several questions. Viterbi finds the entire state sequence with the largest posterior probability. Smoothing at time $t$ sums the posterior mass of every path that passes through a given state at that time. A Baum–Welch update instead counts expected transitions, so it needs the posterior of pairs of adjacent states.

Here is the smallest example in which all three differ. Take two states, 0 and 1, with initial probabilities 0.4 and 0.6. From state 0, the next state has probabilities 0.875 and 0.125. From state 1, they are 0.5 and 0.5. Suppose both states always emit the same symbol, so the observations carry no information. Multiplying gives the path weights:

| Path | Weight |
|---|---:|
| 0, 0 | 0.35 |
| 0, 1 | 0.05 |
| 1, 0 | 0.30 |
| 1, 1 | 0.30 |

The largest path is 0, 0. At time 1 the marginals are 0.4 and 0.6, so state 1 is more probable. At time 2 they are 0.65 and 0.35, so state 0 is. The two marginal modes form a different path, 1, 0. The expected number of steps from 1 to 0 is 0.30. Counting only along the best path would give zero and would change the learning algorithm.

```python
import numpy as np

start_hmm = np.array([0.4, 0.6])
transition_hmm = np.array([[0.875, 0.125], [0.5, 0.5]])
emission_hmm = np.ones((2, 1))
observations_hmm = np.zeros(2, dtype=int)
log_likelihood, posterior, transitions = forward_backward(
    start_hmm, transition_hmm, emission_hmm, observations_hmm
)
np.testing.assert_allclose(log_likelihood, 0, atol=1e-14)
np.testing.assert_allclose(posterior, [[.4, .6], [.65, .35]])
np.testing.assert_allclose(transitions[0], [[.35, .05], [.3, .3]])
assert tuple(posterior.argmax(1)) == (1, 0)
assert np.unravel_index(transitions[0].argmax(), (2, 2)) == (0, 0)
```

### Keep a small posterior variance representable

One more look at the Joseph form with other numbers. Let the prior variance be 1, $H=1$, and the noise variance $R=10^{-8}$. The exact posterior variance is $10^{-8}/(1+10^{-8})$. In float32, $1+10^{-8}$ is rounded to one, so the gain is one, and the short update gives zero. The Joseph form $(1-K)^2P^-+K^2R$ still gives about $10^{-8}$, because the second term keeps the noise of the reading. For a filter with several dimensions, also check that the matrix stays symmetric and has no negative eigenvalue. [NASA/JPL, Square-Root Formulas for Kalman Filter](https://ipnpr.jpl.nasa.gov/progress_report/42-233/42-233A-orig.pdf#page=4)

```python
prior = np.float32(1)
sensor_variance = np.float32(1e-8)
gain = prior / (prior + sensor_variance)
remaining = np.float32(1) - gain
short_covariance = remaining * prior
joseph_covariance = remaining * prior * remaining + gain * sensor_variance * gain
assert short_covariance == 0 and joseph_covariance > 0
np.testing.assert_allclose(joseph_covariance, 1e-8 / (1 + 1e-8), rtol=1e-6)
```

## Interview questions with model answers

**"What is a graphical model, in one minute?"** A way to write a large joint distribution as a product of small tables, with a graph that shows which variables share a table. In a Bayesian network each table is the probability of a node given its parents, and the product is normalized by itself. In a Markov random field the tables are arbitrary positive weights, and one has to divide by the sum $Z$. The graph tells me which independences hold and what exact inference costs.

**"Explain d-separation and explaining away."** Chains and forks are blocked by conditioning on the middle node. Colliders are blocked unless the collider or one of its descendants is conditioned on. Conditioning on a common effect makes independent causes dependent. In the lawn example, wet grass raises the probability of rain from 0.20 to 0.36, and learning that the sprinkler ran lowers it to 0.26.

**"Why is exact inference hard in general and easy on trees?"** Eliminating a variable creates a table over its remaining neighbours, so the cost is exponential in the treewidth. On a tree each message summarizes an independent subtree, so two passes of belief propagation give all marginals in linear time. In general the problem is #P-hard, because it could count the solutions of a logical formula.

**"Derive the forward algorithm."** Let $\alpha_t(j)$ be the probability of the observations until $t$ together with state $j$ at time $t$. Sum over the previous state: $\alpha_t(j)=B_j(x_t)\sum_i\alpha_{t-1}(i)A_{ij}$. This uses that the next state depends only on the present one and that the observation depends only on its state. The cost is $O(TK^2)$. I normalize in every step against underflow; the sum of the logarithms of the normalizers is the log-likelihood.

**"Why can the sequence of per-position most likely states be an invalid path?"** Each position's marginal sums over different paths, so the combination need not be jointly probable or even possible. Viterbi maximizes the joint probability of the whole sequence. I choose by the loss: marginals if each position counts, Viterbi if the sequence must be right as a whole.

**"What are Baum–Welch's E-step and M-step?"** The E-step runs forward–backward and gives the expected number of visits to each state and of each transition. The M-step divides these counts, as if the states had been observed. The likelihood never decreases, but the result depends on the start.

**"Derive the Kalman update."** Prediction and noise give $P^-=FP F^\top+Q$. The innovation $\nu=x-Hm^-$ has covariance $S=HP^-H^\top+R$ and covariance $P^-H^\top$ with the state error. I choose $K$ so that the remaining error is uncorrelated with the innovation: $K=P^-H^\top S^{-1}$. For Gaussians, uncorrelated means independent, so $m^-+K\nu$ is the conditional mean, and the covariance shrinks by $KHP^-$.

**"What is the gradient of a CRF's log-likelihood?"** Observed feature counts minus expected feature counts under the model, with expectations from forward–backward marginals. For one unary score it is the indicator of the right label minus its marginal probability.

**"HMM or CRF for tagging?"** With labelled data, a CRF: it conditions on the whole input with arbitrary features and does not have to model the words. An HMM is generative, can use unlabelled data through EM, handles missing observations, and gives a joint model of the inputs. With very little labelled data it can be the better choice.

**"What is the difference between mean field and loopy belief propagation?"** Mean field restricts the distribution to a product, gives a true lower bound on $\log Z$ and always converges, but ignores dependence and is too sure. Loopy belief propagation keeps pair beliefs, is exact on trees and often far more accurate, but may not converge and gives no bound in general.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Graphical-model questions remain common in research interviews and in quantitative and robotics roles, where filtering, sampling, and causal adjustment are everyday tools.

**Q1 (math). "Why does Viterbi run in time proportional to $`TK^2`$, and why must it be computed in log space?"**

The best path to state $j$ at time $t$ must begin with the best path to its previous state $i$. So $\delta_t(j)=\max_i\delta_{t-1}(i)A_{ij}B_j(o_t)$, where $o_t$ is the observation. For each of the $T$ steps and $K$ states we compare $K$ predecessors: $TK^2$ operations instead of $K^T$ paths. Backpointers recover the path and need $TK$ memory.

Products of hundreds of probabilities underflow. For example $0.1^{400}=10^{-400}$ is below the smallest number in double precision and becomes 0. Then all paths look equal. With logarithms the products become sums, and the maximum does not change, because the logarithm is increasing. *Follow-up: and the forward algorithm?* It has sums of probabilities, so it needs log-sum-exp or a normalization in each step (Chapter 6, Q9). The program below checks Viterbi against all paths.

**Q2 (stats). "Compute $`P(y\mid\mathrm{do}(x))`$ when a variable $`z`$ confounds $`x`$ and $`y`$. How does it differ from $`P(y\mid x)`$?"**

Suppose that $z$ influences both $x$ and $y$, and $x$ influences $y$. If we *see* $x$, we also learn something about $z$: $P(y\mid x)=\sum_zP(y\mid x,z)P(z\mid x)$. If we *set* $x$ from outside, the arrow from $z$ to $x$ is cut, and $z$ keeps its ordinary distribution:

```math
P(y\mid\mathrm{do}(x))=\sum_zP(y\mid x,z)P(z).
```

This is the back-door adjustment. It is valid if the variables in $z$ block every path from $x$ to $y$ that begins with an arrow into $x$, and if none of them is a descendant of $x$. The only difference is the weight $P(z)$ instead of $P(z\mid x)$. In the program below, the true effect is 0.100, the plain difference of the outcome rates is 0.280, and the adjusted value is 0.100. Simpson's paradox (Chapter 4, Q7) is the same calculation.

**Q3 (depth). "Why does Gibbs sampling mix slowly for strongly correlated variables?"**

It moves along one axis at a time. Take two Gaussian variables with variance 1 and correlation $\rho$. Given $y$, the variable $x$ has mean $\rho y$ and variance $1-\rho^2$. For $\rho=0.99$ a step has the typical length $\sqrt{1-\rho^2}=0.14$, but the long narrow distribution extends over a distance of about 1 and more. The values of $x$ in successive sweeps have the correlation $\rho^2$. A sequence with correlation $a$ between neighbours is worth only a fraction $\frac{1-a}{1+a}$ of independent samples, here about 1 percent.

*Remedies:* update correlated variables together, change to uncorrelated coordinates, or use samplers that follow the gradient, such as Hamiltonian Monte Carlo. *Follow-up: is a low acceptance rate the problem?* No, Gibbs steps are always accepted. That is why the problem is easy to overlook.

**Q4 (math). "Why does mean-field variational inference underestimate posterior variance?"**

Mean field chooses a product $q(z)=\prod_iq_i(z_i)$ with the smallest $\mathrm{KL}(q\Vert p)$. Let $p$ be a Gaussian with mean $\mu$ and precision matrix $\Lambda=\Sigma^{-1}$. The rule from the text says $\log q_i(z_i)=\mathbb E_{q_{-i}}[\log p(z)]+$ constant. The only quadratic term in $z_i$ is $-\frac12\Lambda_{ii}z_i^2$. So $q_i$ is a Gaussian with variance $1/\Lambda_{ii}$. This is the *conditional* variance of $z_i$ when all other variables are known. The true marginal variance is $`(\Lambda^{-1})_{ii}`$, which is never smaller, because knowing more cannot increase the variance of a Gaussian.

For two variables with variance 1 and correlation $\rho$, mean field gives $1-\rho^2$. With $\rho=0.9$ this is 0.19 instead of 1. The means are right in the Gaussian case. In words: $q$ must fit inside the narrow ridge without being able to tilt, since the divergence punishes mass where $p$ is small. In Bayesian neural networks (Chapter 55) the result is predictions that are too sure. *Remedies:* a full covariance matrix, a low-rank one, or a mixture of several solutions.

**Q5 (depth). "When is a Kalman filter optimal, and what do you do when the system is nonlinear?"**

With linear equations, Gaussian noise and correct parameters, it computes the exact posterior, whose mean has the smallest mean squared error of all estimators. If the noise is not Gaussian but its variances are right, it is still the best *linear* estimator.

For curved models the extended filter uses tangents and can diverge when the curve bends strongly within the width of the belief. The unscented filter sends a few chosen points through the true function and needs no Jacobians. A particle filter represents any distribution, but needs very many particles in high dimension. In practice the filter fails more often for other reasons: a process noise that is too small, so that new readings are ignored, or a delay between sensors that nobody modelled (Chapter 26, Q6). I would check the innovations. They should have the predicted variance and no correlation over time.

**Q6 (depth). "What does loopy belief propagation compute?"**

On trees, exact marginals in two passes. On graphs with loops, the same updates are repeated until they stop changing, if they do. The fixed points are the stationary points of the Bethe free energy (Yedidia, Freeman, and Weiss). This is an approximation in which the entropy is replaced by a formula that is right for trees, and the marginals only have to agree on each edge. The results are good when loops are long and couplings weak, as in decoding turbo and LDPC codes. They are too sure when evidence returns through short and strong loops. Damping helps the convergence. Graph neural networks (Chapter 49) can be seen as learned versions of such updates.

**Q7 (depth). "Loopy belief propagation returned marginals on your grid model. How do you decide whether to trust them?"**

First, did it converge? Oscillating messages mean nothing. I add damping and start from several initial values. Different fixed points are a warning.

Second, how strong are the loops? If the Mooij–Kappen radius is below one, there is a single fixed point and the iteration converges. But that does not mean the values are right. In the laboratory the radius was 0.93, and the largest error was 0.018. At 1.32 the plain iteration failed with an error of 0.35.

Third, I compare with something else: exact inference on a small window of the same model, or a long Gibbs run. In the race on the $10\times10$ grids, Gibbs was better than belief propagation for medium couplings and for random signs, but worse for strong couplings of equal sign, so a disagreement between the two is informative.

Fourth, if a guarantee is needed, mean field gives a lower bound on $\log Z$ and tree-reweighted belief propagation an upper bound.

**Q8 (math). "Why can you compute the exact MAP of a ferromagnetic Ising model with arbitrary fields in polynomial time, when its partition function is #P-hard?"**

Finding the best configuration means minimizing an energy. If neighbours never prefer to differ, that is, $E(0,1)+E(1,0)\ge E(0,0)+E(1,1)$ for each edge, every labelling corresponds to a cut in a network with nonnegative capacities, and the cost of the cut is the energy up to a constant. A minimum cut is found by a maximum flow in polynomial time.

The partition function adds up *all* labellings. The cut construction says nothing about the sum. Counting is generally harder than finding one best object. If some couplings favour difference, a capacity would be negative, and the problem contains maximum cut, which is NP-hard. *Follow-up: can I at least sample?* [Jerrum and Sinclair (1993)](https://www.math.cmu.edu/~af1p/Teaching/MCC17/Papers/JSIsing.pdf) give a randomized polynomial algorithm that approximates $Z$ of the ferromagnetic model to any accuracy; this result is for fields that all point to the same side. Exact counting stays hard.

**Q9 (math). "Learn a tree-structured distribution over $`d`$ discrete variables from data, and prove your method is optimal."**

For a fixed tree, counting gives the maximum-likelihood tables. Put them back into the likelihood: $N\sum_{(i,j)}\hat I(X_i;X_j)-N\sum_i\hat H(X_i)$, where the first sum runs over the edges. The second sum is the same for every tree. So the best tree is the spanning tree with the largest sum of mutual informations. Kruskal's algorithm finds it exactly, after computing $d(d-1)/2$ pair tables (Chow–Liu).

*Follow-ups.* The direction does not matter, since trees with a root have no colliders. A missed true edge is a problem of the data and not of the search, because the learned tree always has at least the training likelihood of the true one. With a BIC penalty per edge, one gets a forest, as weak edges no longer pay.

**Q10 (depth). "Explain label bias with a two-step example. Does a CRF fix it?"**

The inputs are "r i" with labels 1, 2 (60 percent) and "r o" with labels 4, 5 (40 percent). A locally normalized model decides at the first letter, where both look the same, and chooses 1. From there the only successor has probability one, whatever the second letter says. So "r o" is labelled 1, 2, and the accuracy is 0.60. A CRF normalizes over whole sequences. The score of "o with label 5" counts in the comparison of the paths, and the accuracy is 1.00.

It fixes this defect and nothing else. A weak encoder stays weak. And a tagger that sees the whole input at the first step does not have the defect to begin with. *Follow-up: where do you meet it today?* In masked decoding of language models: the model runs into a branch that can only be completed by improbable words, and the mask renormalizes the improbability away.

**Q11 (depth). "How would you learn an HMM without EM's local optima?"**

By the method of moments. If the emission distributions of the states are linearly independent and the transition matrix is invertible, the frequencies of three consecutive observations determine the model up to the names of the states. The spectral algorithm of Hsu, Kakade and Zhang takes the singular vectors $U$ of the pair table and forms $B_x=(U^\top P_{3x1})(U^\top P_{21})^+$. These are the forward matrices in other coordinates. Products of them give all sequence probabilities. The method is consistent and needs one decomposition.

But I would not promise that it is better. It amplifies noise by the inverse of the smallest singular value and can return negative probabilities. In our experiment on small models, EM with five starts was better at every sample size, while EM with one start was sometimes stuck. I would start EM from the spectral estimate and from random points.

**Q12 (breadth). "Explain latent Dirichlet allocation and how you would fit it."**

Each document has its own mixture of topics, drawn from a Dirichlet distribution. Each topic is a distribution over words. Each word is produced by drawing a topic from the document's mixture and then a word from the topic. The posterior is intractable, because every word contributes a sum over topics and all documents share the topics.

I would fit it with collapsed Gibbs sampling: integrate out the mixtures and topics and resample the topic of one word with weight $(n_{dk}+\alpha)(n_{kw}+\beta)/(n_k+V\beta)$, counts without this word. For a large or growing collection I would use online variational inference. I evaluate with document completion and with coherence, which can disagree, and I read the topics. *Follow-up: why not cluster embeddings?* Often that is better for short texts. LDA gives mixtures and needs no large model.

**Q13 (depth). "Your LDA topics change completely between two runs. Is the model broken?"**

Not necessarily. The numbering of the topics is arbitrary, so first match the topics of the two runs, for example with the Hungarian algorithm on the distances between their word distributions. If they agree after matching, nothing has changed. If not, the posterior has several modes, or the topics are poorly determined: too many topics, too few or too short documents, or boilerplate that produces its own topics. I would clean the vocabulary, reduce $K$, sample longer, learn an asymmetric $\alpha$, and report only topics that return over several seeds.

**Q14 (depth). "You give a filtered state and a smoothed state to two teams. One of them reports a wonderful backtest. What happened?"**

The smoothed state at time $t$ contains observations after $t$. A forecast of the next value that uses it sees the future. In production only the filtered state exists. In the thermometer example the smoother has an error of 0.47 and the filter of 0.56, so the difference is real and not a matter of taste. The same leak appears more quietly if the *parameters* of the filter were estimated with the complete series. *Repair:* store only filtered values with the time at which they were known, estimate the parameters on data before the test period, and use a fixed lag if the application allows a delay.

**Q15 (math). "Show that forward–backward is just backpropagation."**

Let the forward pass compute $\log Z$ from the scores $U_{t,k}$ and $V_{jk}$. We proved that $\partial\log Z/\partial U_{t,k}=\gamma_t(k)$, because $\log Z$ is the log-partition function of an exponential family whose features are indicators. Now look at the chain rule through the recursion $\log\alpha_{t+1}(k)=U_{t+1,k}+\log\sum_j\exp(\log\alpha_t(j)+V_{jk})$. The derivative of $\log Z$ with respect to $\log\alpha_t(j)$ is the sum over $k$ of the derivative with respect to $\log\alpha_{t+1}(k)$ times $\alpha_t(j)e^{V_{jk}+U_{t+1,k}}/\alpha_{t+1}(k)$. If we call the derivative $\alpha_t(j)\beta_t(j)/Z$, this becomes $\beta_t(j)=\sum_ke^{V_{jk}+U_{t+1,k}}\beta_{t+1}(k)$: the backward recursion. So a framework with automatic differentiation needs only the forward pass. *Follow-up: what about Viterbi?* The derivative of the *maximum* is the indicator of the best path, so backpropagation through max-sum returns the backtrace.

**Q16 (design). "You match noisy GPS points to roads. Build a model."**

The hidden state is the road segment at each time, the observation the GPS point. The emission score falls with the squared distance between the point and the segment, divided by the variance of the GPS error. The transition score compares the length of the shortest route between two segments with the straight distance between the two points; a large difference is unlikely. Only the segments near each point are candidates, perhaps ten, so $K$ is small although there are millions of segments. Viterbi gives the route.

Points that need care: missing points in a tunnel (no emission, longer transitions), two parallel roads (the distance alone cannot decide, the connection can), a delay for online use (fixed lag), and evaluation by the share of the route length that is right. *(An interview guide of PracHub for Cambridge Mobile Telematics, 2026, names map matching with an HMM as a part of a design question. The guide does not say that candidates reported this detail.)*

**Q17 (debugging). "Your Kalman tracker follows a car well on a straight road and lags behind in every curve. What do you do?"**

The model assumes constant velocity, and a curve is an acceleration that it does not know. I look at the innovations: in the curve they point to the same side for many steps and are larger than their predicted variance. This is the pattern of a process noise that is too small. The quick repair is a larger $Q$, at the price of more noise on straight roads. Better is a model that can turn, or several filters in parallel with a hidden mode "straight" or "turning" (an interacting multiple model). In the thermometer table, a ten times too small $q$ gave scaled innovations with mean square 1.72 and a correlation of 0.34.

*Follow-up: the lag appears on straight roads too, and grows with speed.* Then I suspect time stamps: a delay of 0.1 seconds at 30 m/s is 3 metres.

**Q18 (depth). "Walk me through a Kalman filter that fuses GPS and an inertial sensor."**

The state contains position, velocity, orientation and the slowly changing biases of the inertial sensor. The inertial sensor runs at a high rate, for example 200 times per second. Its readings are used in the *prediction*: they move position, velocity and orientation forward, and their noise enters through $Q$. The GPS gives a position a few times per second and is used in the *correction*, with $H$ selecting the position. Between two GPS readings the variance grows. The correction repairs the position and, through the off-diagonal covariances, also the velocity and the biases. Since rotations are curved, one uses the extended filter in its error-state form (Chapter 155). I would add a gate that rejects GPS jumps, by comparing the squared scaled innovation with a threshold. *(Reported as practice material: Torc Robotics, PracHub guide, 2026, in our wording.)*

**Q19 (coding and math). "Estimate a Markov transition matrix from observed steps, and give the probability of going from a to b in exactly k steps."**

Count the steps from $i$ to $j$ and divide each row by its sum. This is the maximum-likelihood estimate, by the same argument as for any table. A state without observed departures has no estimate; I say so, or use a prior that adds a small count to each entry, and report it. The probability of $k$ steps is the entry $(a,b)$ of the $k$-th power of the matrix, because the sum over the intermediate state is exactly the matrix product. With repeated squaring this needs $O(\log k)$ products. For the weather, two steps from rain to rain: 0.6 · 0.6 + 0.4 · 0.1 = 0.40. *Follow-up: the states are hidden?* Then the counts are replaced by expected counts: Baum–Welch. *(Reported: a data scientist technical screen without company name, PracHub, 2025, in our wording.)*

**Q20 (math). "The core steps of a Kalman filter, please. And what happens if I set the process noise to zero?"**

Predict: move the mean and covariance with the model and add $Q$. Update: weigh prediction and measurement by their uncertainties. With $Q=0$ and a constant state, the filter computes the average of all readings. The variance falls like $R/t$ (Exercise 48.3), the gain like $1/t$, and after a while the filter ignores new readings. This is right if the state really is constant. If it drifts, the filter falls asleep, sure of itself and wrong. *(Reported: a data scientist interview without company name, PracHub, November 2026, in our wording; the second part is one of the follow-ups listed there.)*

**Q21 (depth). "We mask invalid tokens, and all our JSON is valid. Why should we do more?"**

Validity is guaranteed, but the distribution is changed. A mask only asks whether success is still *possible*, not how probable it is. In the example of the text, the wrong animal is chosen in 70 percent of the cases instead of 4.5 percent. The error is large when the model likes a beginning whose valid continuations are all improbable. It is small when nearly every beginning can be completed naturally. I would first measure: how much probability does the mask remove at each step? If the kept mass is close to one everywhere, masking is fine. If it is sometimes tiny, use look-ahead weights from an HMM, sequential Monte Carlo, or several samples weighted by the product of the kept masses.

**Q22 (math). "Prove that a node is independent of everything else given its Markov blanket."**

Write the joint distribution as a product and look at it as a function of $x_i$ with all other values fixed. Only the factors that contain $x_i$ matter: its own table, and the tables of its children. The variables that appear there are its parents, its children, and the other parents of its children. After normalizing over $x_i$, all other factors cancel. So the conditional distribution given *all* others depends only on the blanket, and this is the claim. For a Markov random field the same argument gives the direct neighbours. *Follow-up: why the co-parents?* They stand in the same table. If the child is known, they compete with $x_i$ to explain it.

**Q23 (depth). "Does it matter whether you put a CRF on top of a strong encoder?"**

Together with forbidden transitions it guarantees valid sequences, but the same Viterbi decoder on top of a softmax does that as well. What remains is the training with a sequence loss. In our experiment on code, the CRF beat a plain softmax by 0.5 to 1.3 points of F1, but beat a softmax with the same rules in the decoder by only 0.7 points with 30 training lines and 0.1 with 1,000. With a strong pretrained encoder I would expect the difference to be small, and I would measure it with the same tuning for both. A CRF earns its place when labels depend on each other in a way that the input does not show, when data are scarce, or when one needs calibrated probabilities of whole spans.

**Q24 (math). "Two graphs, one with A → B → C and one with A → B ← C. You have only observational data. Which can you tell apart?"**

The chain says that $A$ and $C$ are independent given $B$ and in general dependent without it. The collider says the opposite: independent without $B$, in general dependent given it. So with enough data and a faithful distribution, two independence tests distinguish them. The chain cannot be distinguished from its reversal or from the fork, because all three have the same independences. *Follow-up: and with jointly Gaussian variables?* Test the correlation and the partial correlation. *Second follow-up: what breaks this in practice?* A hidden common cause of $A$ and $C$, selection of the data, and too little data, so that a weak dependence looks like independence.

```python
# Checks for the interview answers of this section.
import numpy as np, itertools
rng = np.random.default_rng(0)

# Q1: Viterbi equals brute-force enumeration of all paths.
K, T = 3, 7; A = rng.dirichlet(np.ones(K), K); Bm = rng.dirichlet(np.ones(4), K); pi = rng.dirichlet(np.ones(K)); obs = rng.integers(0, 4, T)
lA, lB, lpi = np.log(A), np.log(Bm), np.log(pi)
delta = lpi + lB[:, obs[0]]; back = []
for t in range(1, T):
    scores = delta[:, None] + lA; back.append(scores.argmax(0)); delta = scores.max(0) + lB[:, obs[t]]
path = [int(delta.argmax())]
for bp in reversed(back): path.append(int(bp[path[-1]]))
path = path[::-1]
def logp(p): return lpi[p[0]] + lB[p[0], obs[0]] + sum(lA[p[t - 1], p[t]] + lB[p[t], obs[t]] for t in range(1, T))
best = max(itertools.product(range(K), repeat=T), key=logp)
print("Q1 Viterbi path equals brute force:", tuple(path) == best, " log-probabilities:", round(logp(path), 6), round(logp(best), 6))
print("Q1 0.1^400 in float64:", 0.1 ** 400)

# Q2: back-door adjustment recovers the causal effect; the naive contrast is biased.
n = 1_000_000; z = rng.random(n) < 0.5; x = rng.random(n) < np.where(z, 0.8, 0.2); y = rng.random(n) < 0.2 + 0.1 * x + 0.3 * z
naive = y[x].mean() - y[~x].mean()
adj = sum((y[x & (z == v)].mean() - y[~x & (z == v)].mean()) * np.mean(z == v) for v in (True, False))
print(f"Q2 true effect 0.100, naive difference {naive:.3f}, back-door adjusted {adj:.3f}")

# Q3: Gibbs autocorrelation for a bivariate Gaussian with rho = 0.99.
rho = 0.99; xs = []; xv = yv = 0.0
for _ in range(200_000):
    xv = rho * yv + np.sqrt(1 - rho ** 2) * rng.standard_normal(); yv = rho * xv + np.sqrt(1 - rho ** 2) * rng.standard_normal(); xs.append(xv)
xs = np.array(xs); ac = np.corrcoef(xs[:-1], xs[1:])[0, 1]
print(f"Q3 lag-1 autocorrelation {ac:.4f} (rho^2 = {rho ** 2:.4f}); ESS fraction (1-a)/(1+a) = {(1 - ac) / (1 + ac):.4f}")

# Q4: mean-field variance for a correlated Gaussian equals 1/Lambda_ii = 1 - rho^2.
r = 0.9; Sig = np.array([[1, r], [r, 1]]); Lam = np.linalg.inv(Sig)
print("Q4 mean-field variances:", np.round(1 / np.diag(Lam), 4), " true marginal variances:", np.diag(Sig))
```

## Exercises

**Exercise 48.1.** In $A\to B\to C\to D$ with $B\to E$, are $A$ and $D$ independent given $E$?

*Solution.* No, not in general. The only path from $A$ to $D$ is the chain $A\to B\to C\to D$. Neither $B$ nor $C$ is observed, so it is open. $E$ is a child of $B$ and does not lie on the path. Observing it tells us something about $B$ but does not fix it.

**Exercise 48.2.** Show that the Viterbi recursion computes the maximum joint probability.

*Solution.* Let $\delta_t(j)=\max_{z_{1:t-1}}p(x_{1:t},z_{1:t-1},z_t=j)$. The joint probability is the product of the part until $t-1$, the transition $A_{z_{t-1}j}$ and the emission $B_j(x_t)$. First hold $z_{t-1}=i$ fixed and maximize over the earlier states. They appear only in the first part, which gives $\delta_{t-1}(i)$, and the other factors are nonnegative constants. Then maximize over $i$: $\delta_t(j)=B_j(x_t)\max_i\delta_{t-1}(i)A_{ij}$. The start is $\delta_1(j)=\pi_jB_j(x_1)$, and the claim follows by induction.

**Exercise 48.3.** For a scalar Kalman filter with $F=H=1$, $Q=0$, and prior variance $P_0$, what is $P_t$ after $t$ observations with noise variance $R$?

*Solution.* Assume $P_0,R>0$. The prediction leaves the variance unchanged. With $K=P_{t-1}/(P_{t-1}+R)$ the new variance is $(1-K)P_{t-1}=RP_{t-1}/(P_{t-1}+R)$. Taking the reciprocal gives $1/P_t=1/P_{t-1}+1/R$. So precisions add, and after $t$ measurements $P_t=\big(1/P_0+t/R\big)^{-1}$. With $P_0=4$ and $R=1$: 0.8, 0.444, 0.308.

**Exercise 48.4.** Why is a CRF's log-likelihood concave in its parameters when scores are linear in them?

*Solution.* $\log Z$ is a log-sum-exp of linear functions, and its second derivative is the covariance matrix of the features, which has no negative direction. So it is convex. The score of the observed labels is linear. Linear minus convex is concave.

**Exercise 48.5.** Two spins with coupling $J>0$ and no fields. Write the mean-field equations and find all their solutions. What are the exact marginals?

*Solution.* $m_1=\tanh(Jm_2)$ and $m_2=\tanh(Jm_1)$. Zero for both is always a solution. The slope of $\tanh(Jm)$ at zero is $J$. For $J\le1$ the curve stays below the diagonal and there is no other solution. For $J>1$ there are two more, $m_1=m_2=\pm m^\ast$ with $m^\ast=\tanh(Jm^\ast)$, and they have the higher objective. The exact marginals are one half for both signs, by symmetry. So for $J>1$ mean field picks one of two groups and reports a preference that does not exist.

**Exercise 48.6.** For $`\Theta=\begin{bmatrix}2&-1&0\cr-1&2&-1\cr 0&-1&2\end{bmatrix}`$, are $x_1$ and $x_3$ independent? Conditionally independent given $x_2$? Compute the partial correlation of $x_1$ and $x_2$.

*Solution.* The inverse has the entry $\Sigma_{13}=1/4$, which is not zero, so they are dependent. Since $\Theta_{13}=0$, the density for fixed $x_2$ contains no product of $x_1$ and $x_3$ and splits into two factors: conditionally independent. The partial correlation of $x_1,x_2$ is $-\Theta_{12}/\sqrt{\Theta_{11}\Theta_{22}}=1/2$.

**Exercise 48.7.** Give the graph-cut capacities for a Potts pair term that costs $w\ge0$ if the labels differ and nothing otherwise.

*Solution.* $A=D=0$ and $B=C=w$. The formula adds $w$ to $\theta_i(1)$ and $-w$ to $\theta_j(1)$, and gives a pipe $i\to j$ with capacity $2w$. A more symmetric way without changing the unaries uses two pipes, $i\to j$ and $j\to i$, with capacity $w$ each. If the labels differ, exactly one of them is cut.

**Exercise 48.8.** Show that $\max_ys(y)\le\gamma\log\sum_ye^{s(y)/\gamma}\le\max_ys(y)+\gamma\log\vert\mathcal Y\vert$.

*Solution.* The sum contains the largest term, $e^{\max s/\gamma}$, and it has $\vert\mathcal Y\vert$ terms, none larger than this one. So it lies between $e^{\max s/\gamma}$ and $\vert\mathcal Y\vert e^{\max s/\gamma}$. Apply the logarithm and multiply by $\gamma$.

**Exercise 48.9.** Derive the collapsed Gibbs conditional for LDA from $p(z,w)=\prod_dB(n_{d\cdot}+\alpha)/B(\alpha)\prod_kB(n_{k\cdot}+\beta)/B(\beta)$.

*Solution.* Fix all assignments except that of token $i$, which is word $w$ in document $d$. Giving it topic $k$ adds one to $n_{dk}$, $n_{kw}$ and $n_k$. The document factor is $\prod_j\Gamma(n_{dj}+\alpha)/\Gamma(N_d+K\alpha)$. Only $\Gamma(n_{dk}+\alpha)$ depends on $k$, and because of $\Gamma(a+1)=a\Gamma(a)$ it grows by the factor $n_{dk}^{-i}+\alpha$. In the topic factor the numerator grows by $n_{kw}^{-i}+\beta$ and the denominator by $n_k^{-i}+V\beta$. Everything else is the same for all $k$. The product of the three changes is the formula of the text.

**Exercise 48.10.** Why does document-completion perplexity barely penalise $K=8$ when the data have four topics, while it penalises $K=2$ heavily (36.8 against 31.2 in the laboratory)?

*Solution.* With two topics, each must cover two true ones, so half of the probability goes to words that the document does not use. More data do not help. With eight topics the true model is almost contained in the larger one: two learned topics can share a true one, or a surplus topic gets few words, because $\alpha<1$ favours documents with few topics. The price is only the noise of more estimated numbers, which is small with 15,000 training words. This is the usual difference between a model that is too small (an error that stays) and one that is somewhat too large (an error that shrinks with data).

**Exercise 48.11.** You are implementing a tree message in log space. For one receiving state, every possible sending state is forbidden. For another, the two log weights are −1000 and −1001. What should the implementation return, and how should a caller handle an impossible observation?

*Solution.* A forbidden state has the log weight $-\infty$, so the first component of the message is $-\infty$. Test for this case before subtracting the maximum, because $-\infty-(-\infty)$ is undefined. For the other state, subtract the finite maximum: $-1000+\log(1+e^{-1})\approx-999.687$. If all entries of the final posterior are $-\infty$, the observation has probability zero under the model. Report this to the caller. Do not return a uniform posterior.

### Warm-up

**Exercise 48.12 (easy).** On the lawn, how probable is it that the sprinkler ran, given wet grass? And given wet grass and rain?

*Solution.* Of the 50 wet mornings, 38 had the sprinkler: 0.76. With rain as well, 10 of 18: 0.556. Rain explains the sprinkler away.

**Exercise 48.13 (easy).** A network has 10 binary nodes, and each has at most two parents. What is the largest number of free parameters, and what would the full table need?

*Solution.* At most 10 · 4 = 40, in truth fewer, because the first node has no parent and the second at most one: 1 + 2 + 8 · 4 = 35. The full table needs $2^{10}-1=1023$.

**Exercise 48.14 (easy).** In the lawn network, what is the Markov blanket of the sprinkler, and that of wet?

*Solution.* Sprinkler: its child wet and the co-parent rain. Wet: its parents rain and sprinkler and its child slippery.

**Exercise 48.15 (easy).** Two gardens have the potential 3 for equal and 1 for different. Garden 1 has the extra potential (1, 2) for dry and wet. Calculate $Z$ and the probability that garden 2 is wet.

*Solution.* The weights are 3 for dry-dry, 1 for dry-wet, 2 for wet-dry and 6 for wet-wet. $Z=12$, and garden 2 is wet with $7/12=0.583$. This is the first message in the loopy example.

**Exercise 48.16 (easy).** Filter the lawn HMM for the mornings *dry, wet*.

*Solution.* Day 1: rain 0.2 · 0.1 = 0.02, dry 0.8 · 0.6 = 0.48, so rain has 0.04. Prediction: 0.04 · 0.6 + 0.96 · 0.1 = 0.12. Day 2: rain 0.12 · 0.9 = 0.108, dry 0.88 · 0.4 = 0.352. Rain has $0.108/0.46=0.235$.

**Exercise 48.17 (easy).** A state of an HMM has a mean duration of 20 steps. What is its self-transition probability, and which duration is the most probable?

*Solution.* $1/(1-a)=20$, so $a=0.95$. The most probable duration is one step, with probability 0.05.

**Exercise 48.18 (easy).** Prior mean 10 with variance 9, reading 16 with noise variance 3. Compute the gain, the new mean and the new variance.

*Solution.* $K=9/12=0.75$. Mean 10 + 0.75 · 6 = 14.5. Variance 0.25 · 9 = 2.25. Check with precisions: $1/9+1/3=4/9$, whose inverse is 2.25.

**Exercise 48.19 (easy).** A tagger has the labels O, B-X, I-X. Which transitions must be forbidden, and what about the first position?

*Solution.* I-X may only follow B-X or I-X, so O → I-X is forbidden. At the first position I-X is forbidden. All others are allowed, also B-X → B-X for two entities next to each other.

**Exercise 48.20 (easy).** Which elimination order is good for a chain of 1,000 variables with 10 values each, and what does it cost? What happens if you begin in the middle?

*Solution.* Begin at one end. Each step has a product table of $10^2$ entries, so about $10^5$ operations in total. Eliminating an inner node first connects its two neighbours, and the product table has $10^3$ entries. That is still harmless for one node. Eliminating every second node first costs 1,000 per step.

### Medium

**Exercise 48.21 (medium).** Compute $P(\text{rain}\mid\text{slippery},\text{sprinkler off})$ on the lawn with elimination, and explain why it differs from 0.296.

*Solution.* With the sprinkler off, wet has probability 0.8 with rain and 0.1 without. Slippery then has the probability 0.8 · 0.8 + 0.2 · 0.2 = 0.68 with rain and 0.1 · 0.8 + 0.9 · 0.2 = 0.26 without. The weights are 0.2 · 0.68 = 0.136 and 0.8 · 0.26 = 0.208, so rain has 0.395. The other cause has been excluded, so rain must explain more.

**Exercise 48.22 (medium).** In a chain $X_1\to X_2\to X_3$ of binary variables with uniform start and probability $1-\varepsilon$ of keeping the value, compute $P(X_3=X_1)$ and the general formula for $n$ steps.

*Solution.* Two steps: both keep or both flip, $(1-\varepsilon)^2+\varepsilon^2$. In general let $c_n=2P(X_{n+1}=X_1)-1$. One more step multiplies this correlation by $1-2\varepsilon$, so $P=\frac12(1+(1-2\varepsilon)^n)$. Dependence decays exponentially along a chain.

**Exercise 48.23 (medium).** Four gardens stand in a ring with potentials 3 and 1. Calculate $Z$ by multiplying matrices, and the probability that all four agree.

*Solution.* With $`M=\begin{bmatrix}3&1\cr1&3\end{bmatrix}`$, going around the ring gives $Z=\mathrm{tr}(M^4)$. The eigenvalues are 4 and 2, so $Z=256+16=272$, as in the junction tree. All agree with weight $2\cdot3^4=162$: probability 0.596. For a ring of any length $n$, $Z=4^n+2^n$.

**Exercise 48.24 (medium).** Show that the fixed point of loopy belief propagation is exact for a single loop without any evidence and with symmetric potentials, but its estimate of $Z$ is not. Use the ring of three gardens.

*Solution.* Without evidence, uniform messages are a fixed point, since the rows of the table have equal sums. The beliefs are one half for each garden, which is right by symmetry. The edge beliefs are $\psi/8$, that is, 3/8 for equal pairs, so "equal" has 0.75. The truth is 60/72 = 0.833. Now the Bethe estimate of $\log Z$: the expected log potentials are $3\cdot0.75\cdot\log3=2.472$. The entropy of one edge belief is 1.2555, and the tree formula gives $3\cdot1.2555-3\cdot\log2=1.687$. The sum is 4.159, which is $\log64$. The exact value is $72=4^3+2^3$. Belief propagation finds the first term and misses the second, which describes the way once around the loop.

**Exercise 48.25 (medium).** Write down the mean-field objective for the two gardens of Exercise 48.15 without the extra evidence and check that it is a lower bound for $\log Z$ at the uniform solution.

*Solution.* $Z=8$ and $\log Z=2.079$. With both factors uniform, the expected log potential is $\frac12\log3=0.549$ and the entropy is $2\log2=1.386$. The sum is 1.936, below 2.079. The difference, 0.144, is the divergence $\mathrm{KL}(q\Vert p)$.

**Exercise 48.26 (medium).** One Gibbs step on the lawn: grass wet, path slippery, sprinkler currently on. With which probability is rain drawn? Then rain was drawn. With which probability is the sprinkler on in the next step?

*Solution.* Rain: weights 0.2 · 1.0 and 0.8 · 0.7, so 0.263. Slippery does not matter, since it is outside the blanket. Sprinkler with rain and wet: weights 0.5 · 1.0 and 0.5 · 0.8, so 0.556.

**Exercise 48.27 (medium).** Do one Baum–Welch update for the sequence *wet, dry* on the lawn HMM, for the row "rain" of the transition matrix.

*Solution.* $\alpha_1=(0.32,0.18)$ for dry and rain. The joint weights of the pairs are: rain→rain 0.18 · 0.6 · 0.1 = 0.0108, rain→dry 0.18 · 0.4 · 0.6 = 0.0432. The common factor $1/p(x)$ cancels in the row. New row: rain 0.2, dry 0.8.

**Exercise 48.28 (medium).** Show that with a constant gain the Kalman filter for a slowly drifting number is exponential smoothing, and find the smoothing weight for $q=0.2$ and $r=1$.

*Solution.* With $F=H=1$, $m_t=(1-K)m_{t-1}+Kx_t$, which is exponential smoothing with weight $K$. In the steady state $P=0.358$, so $P^-=0.558$ and $K=0.558/1.558=0.358$. (For $r=1$ the gain equals the filtered variance.) The reading from $k$ steps ago has the weight $0.358\cdot0.642^k$.

**Exercise 48.29 (medium).** A constant-velocity model has the state (position, velocity), $`F=\begin{bmatrix}1&1\cr0&1\end{bmatrix}`$, $P=I$, $Q=0$ and a position sensor with $R=1$. Predict once and compute the gain. Why is the gain of the velocity not zero?

*Solution.* $`P^-=FF^\top=\begin{bmatrix}2&1\cr1&1\end{bmatrix}`$. With $H=(1,0)$ we get $S=3$ and $K=(2/3,1/3)$. The prediction step has created a covariance of 1 between position and velocity: a car that is further along than expected probably drove faster.

**Exercise 48.30 (medium).** Two labels, two positions. The unary scores are $U_1=(1,0)$, $U_2=(0,0)$ and the transitions are $V=\log3$ for equal labels and 0 otherwise. Compute $Z$ and the gradient with respect to the score of label 1 at position 2, if the correct labels are 1, 1.

*Solution.* The weights of (1,1), (1,2), (2,1), (2,2) are $3e$, $e$, 1 and 3, that is 8.155, 2.718, 1 and 3, so $Z=14.873$. The marginal of label 1 at position 2 is $(8.155+1)/14.873=0.616$. The gradient is 1 − 0.616 = 0.384. The first position influences the second only through the transition.

**Exercise 48.31 (medium).** Chow–Liu with three variables and the mutual informations 0.30 for (A, B), 0.25 for (B, C) and 0.20 for (A, C). Which tree results? With $N=100$ binary samples and BIC, which edges pay for themselves?

*Solution.* Take (A, B), then (B, C); (A, C) would close a loop. In a tree of binary variables each edge costs one more free number, so BIC charges $\frac12\log100=2.30$ per edge and pays $100\cdot\hat I$. Both edges pay easily, with 30 and 25. An edge pays as soon as $\hat I>0.023$.

**Exercise 48.32 (medium).** Why can collapsed Gibbs sampling for LDA not update all words at the same time without error, although this would be ideal for a GPU?

*Solution.* After integrating out $\theta$ and $\phi$, every topic assignment depends on all others through the counts. Gibbs sampling is right only if each word sees the current values of the others. Updating all at once uses old counts. If the parameters are *not* integrated out, the words are independent given $\theta$ and $\phi$, and all can be drawn in parallel, but the chain then usually mixes more slowly. This is a trade between speed per sweep and number of sweeps.

### Hard

**Exercise 48.33 (hard).** Prove that a distribution is a tree distribution with node marginals $p_i$ and edge marginals $p_{ij}$ exactly if $p(x)=\prod_ip_i(x_i)\prod_{(i,j)}\frac{p_{ij}(x_i,x_j)}{p_i(x_i)p_j(x_j)}$, and derive the entropy formula.

*Solution.* Choose a root and direct all edges away from it. Then $p(x)=p_r(x_r)\prod_{i\ne r}p(x_i\mid x_{\mathrm{pa}(i)})$ and $p(x_i\mid x_j)=p_{ij}/p_j=p_i\cdot p_{ij}/(p_ip_j)$. Collecting all $p_i$ gives the formula. In the other direction, the right side is a product of functions on the edges of the tree, so it has the tree form; summing out the leaves one after the other uses only $\sum_{x_i}p_{ij}=p_j$ and shows that its marginals are the given ones. Taking $-\mathbb E\log$ yields $\sum_iH(p_i)-\sum_{ij}I(p_{ij})$, because $I$ is the expected logarithm of the ratio.

**Exercise 48.34 (hard).** The forward algorithm is a product of matrices, and matrix products are associative. Use this to compute $\log Z$ of a chain on a parallel machine in $O(\log T)$ rounds. What is the price?

*Solution.* Define $M_t(i,j)=A_{ij}B_j(x_t)$. Then $p(x)=\pi^\top\mathrm{diag}(B(x_1))M_2M_3\cdots M_T\mathbf 1$. Multiply neighbouring pairs at the same time, then neighbouring results, and so on: $\log_2T$ rounds. The price is that matrix times matrix costs $K^3$ instead of $K^2$ for vector times matrix. The total work grows from $TK^2$ to about $TK^3$. This pays for long sequences and few states. For Viterbi replace (sum, product) by (max, sum), which is also associative. The same idea makes state-space layers parallel (Chapter 19).

**Exercise 48.35 (hard).** Show that the information form of the Kalman update adds precisions: $P^{-1}=(P^-)^{-1}+H^\top R^{-1}H$. When is this form better?

*Solution.* The posterior density is proportional to prior times likelihood. The exponent is $-\frac12(z-m^-)^\top(P^-)^{-1}(z-m^-)-\frac12(x-Hz)^\top R^{-1}(x-Hz)$. The quadratic part in $z$ has the matrix $(P^-)^{-1}+H^\top R^{-1}H$, which is the posterior precision. The form is better if there are many sensors with independent noise, since each simply adds a term; if one starts without any knowledge, because precision zero can be stored and infinite variance cannot; and if the precision matrix is sparse, as in mapping. Its prediction step is less convenient.

**Exercise 48.36 (hard).** Prove that a triangulated graph has an elimination order without fill-in, and conclude its treewidth. You may use that every triangulated graph has a node whose neighbours are all connected with each other.

*Solution.* Eliminate such a node. Its neighbours are already connected, so no edge is added. What remains is a subgraph with some nodes removed, and this is still triangulated, because every loop in it was a loop before and has its chord. Repeat. At each step the node and its neighbours form a clique of the original graph, so the width of the order is the size of the largest clique minus one. No order can do better: consider the first node of a largest clique that is eliminated; at that moment the others are still its neighbours. So the treewidth is the size of the largest clique minus one.

**Exercise 48.37 (hard).** Show that particle filters without resampling fail for long sequences, by calculating how the variance of the weights grows if each step multiplies the weight by an independent factor with mean 1 and second moment $c>1$.

*Solution.* After $t$ steps the weight is a product of $t$ independent factors. Its mean is 1 and its second moment $c^t$. The effective sample size of $n$ particles is about $n/c^t$, so it falls exponentially. With $c=1.5$ and $n=10{,}000$, it is below one after 23 steps, since $1.5^{23}\approx11{,}200$. Resampling resets the weights at each step and keeps the errors from multiplying, at the price of copies of the same particle.

**Exercise 48.38 (hard).** The linear-programming relaxation gives 3 for the ring in which each pair wants to differ, while the truth is 2. Which additional inequality removes the wrong solution, and why is it valid?

*Solution.* Let $d_{ij}$ be the belief that $i$ and $j$ differ. In every true configuration of three binary values, the number of differing pairs is 0 or 2. So $d_{12}+d_{23}+d_{13}\le2$ holds for all configurations and hence for all mixtures of them. Adding this **triangle inequality** cuts off the solution with three ones. In the same way, going around any loop, the number of changes is even, which gives the *cycle inequalities*. For planar graphs without fields these suffice; in general more would be needed.

**Exercise 48.39 (hard).** A language model is replaced by a Markov chain and the constraint by an automaton with $Q$ states. What do exact constrained sampling and the exact probability of the constraint cost for a vocabulary of $V$ words and length $T$? How does an HMM with $K$ states change this?

*Solution.* The backward table has an entry for each time, automaton state and last word: $TQV$ numbers, each a sum over $V$ next words, so $O(TQV^2)$. For $V=50{,}000$ this is hopeless. With an HMM the future depends only on the hidden state, so the table has $TQK$ entries. Each needs a sum over the next hidden state and over the words. Precompute, for each hidden state and pair of automaton states, the total emission probability of the words that cause this automaton step: $O(KQV)$ once. Then the backward pass costs at most $O(TK^2Q+TKQ^2)$, if the automaton and the hidden state are moved in two separate stages. The vocabulary is gone from the recursion. This is the reason why GeLaTo and Ctrl-G use an HMM.

**Exercise 48.40 (coding).** Write a function that draws exact samples from the posterior over histories of an HMM, and test it.

*Solution.* Run the filter and store all $f_t$. Draw the last state from $f_T$. Going backwards, draw $z_t$ with weights $f_t(i)A_{i,z_{t+1}}$, normalized. This is right because $p(z_t\mid z_{t+1},x_{1:T})=p(z_t\mid z_{t+1},x_{1:t})$: given the next state, the later observations say nothing more about $z_t$. The function `sample_path` in the text does this. Test: the means of many samples must agree with the smoothed marginals, and the frequency of each complete path with its enumerated probability.

**Exercise 48.41 (coding, debugging).** A colleague's scaled forward algorithm returns the right filter, but a log-likelihood that is a little too small, by about the same amount for short and long sequences. The code computes `w = (f @ A) * B[:, x]`, then `f = w / w.max()`, and adds `log(w.max())`. It normalizes `f` only when it prints it. What is wrong, and how do you repair it without changing the scaling?

*Solution.* Dividing by the maximum is allowed as a scaling. But then $f$ does not add up to one, and the product of the maxima is not yet the likelihood. The unscaled vector $\alpha_T$ is the final $f$ times the product of all maxima. The likelihood is the sum of its entries. So add `log(f.sum())` once at the end. The missing term lies between 0 and $\log K$, because the largest entry of $f$ is one, and it does not grow with the length. An error that grew with every step would point to another bug, for instance an emission that is counted twice. Sequences of length one and two are good tests, because they can be checked by hand.

### Check the small calculations of this chapter

```python
# The small hand calculations of this chapter.
import itertools
from math import comb, e, exp, log, sqrt
import numpy as np

def near(x, y, tol=0.006):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    return x.shape == y.shape and bool(np.all(abs(x - y) <= tol * abs(y) + 6e-4))

# The lawn: 100 mornings, explaining away, learning.
wet = np.array([10, 8, 28, 4])
assert near([wet.sum(), 18 / 50, 10 / 38, 8 / 12], [50, 0.36, 0.263, 0.667])
assert near([0.8 * 0.5 * 0.7 * 0.8, 0.224 / 0.5], [0.224, 0.448])
assert near(1 - 0.9 * (2 / 9) * (1 / 3), 0.933) and 40 * 2**3 == 320
def better(q):
    on = [18 * q / (q + 0.8 * (1 - q)), 48 * 0.7 * q / (0.7 * q + 0.1 * (1 - q)),
          32 * 0.3 * q / (0.3 * q + 0.9 * (1 - q))]
    return sum(on) / 100
q = [0.5]
for _ in range(300):
    q.append(better(q[-1]))
assert near([q[1], q[2], q[-1]], [0.6, 0.662, 0.786])
H = lambda p: -p * log(p) - (1 - p) * log(1 - p)
info = [H(0.5) - 0.2 * H(0.9) - 0.8 * H(0.4),
        H(0.5) - 0.5 * H(0.76) - 0.5 * H(0.24)]
assert near(info, [0.090, 0.142])
# Gardens: rings of three and four, junction tree, Hammersley-Clifford.
M = np.array([[3.0, 1], [1, 3]])
ring = lambda n: np.trace(np.linalg.matrix_power(M, n))
assert near([ring(3), ring(4), 200 / 272, 162 / 272], [72, 272, 0.735, 0.596])
assert near(log(27 * 3 / 9), log(9)) and near(log(9 * 1 / 9), 0)
theta = log(3)
Z = lambda t: 2 * exp(3 * t) + 6 * exp(t)
assert near((log(Z(theta + 1e-5)) - log(Z(theta - 1e-5))) / 2e-5, 2.5)
rows = ["0000", "1000", "1100", "1110", "0001", "0011", "0111", "1111"]
p = np.zeros((2,) * 4)
for r in rows:
    p[tuple(map(int, r))] = 1 / 8
for order in ((0, 2, 1, 3), (1, 3, 0, 2)):             # opposite nodes, given the rest
    t = p.transpose(order)
    s = t.sum((0, 1), keepdims=True)
    assert np.allclose(t * s, t.sum(1, keepdims=True) * t.sum(0, keepdims=True))
for i in range(4):                                     # every edge: all four pairs
    assert len({(r[i], r[(i + 1) % 4]) for r in rows}) == 4
# HMM: wet, wet, dry.
A, pi = np.array([[0.9, 0.1], [0.4, 0.6]]), np.array([0.8, 0.2])
E = np.array([[0.4, 0.9], [0.4, 0.9], [0.6, 0.1]])
a = [pi * E[0]]
for t in (1, 2):
    a.append(a[-1] @ A * E[t])
b2 = A @ E[2]
b1 = A @ (E[1] * b2)
assert near(np.r_[a[0], a[1], a[2]], [0.32, 0.18, 0.144, 0.126, 0.108, 0.009])
assert near(np.r_[b2, b1], [0.55, 0.30, 0.225, 0.25])
xi = a[0][:, None] * A * E[1] * b2 / 0.117 + a[1][:, None] * A * E[2] / 0.117
assert near(xi.ravel(), [1.206, 0.086, 0.394, 0.314]) and near(0.314 / 0.708, 0.443)
assert near(0.708 / 0.785, 0.902) and near(0.0622 / 0.117, 0.532)
# Temperatures, extended and unscented filter for a square.
G = 0.8
assert near([4.4 + G * (4.2 - 4.4), 0.8 + G**2 * (0.5 - 1)], [4.24, 0.48])
P = (-0.2 + sqrt(0.04 + 0.8)) / 2
assert near([P, (P + 0.2) / (P + 1.2)], [0.358, 0.358])
x, w = np.array([1, 1 + sqrt(0.75), 1 - sqrt(0.75)])**2, np.array([4, 1, 1]) / 6
assert near([w @ x, w @ (x - w @ x)**2, 4 * 0.25 + 2 * 0.0625], [1.25, 1.125, 1.125])
# Graph cut with two pixels, Gibbs weight for a topic, the barking cat.
cut = [t1 + t2 + 2 * (i != j) for i, t1 in enumerate((4, 0))
       for j, t2 in enumerate((0, 1))]
assert cut == [4, 7, 2, 1]
w1, w2 = 4 * 2.1 / 20, 2 * 9.1 / 30
assert near([w1, w2, w2 / (w1 + w2), 0.007 / 0.157], [0.42, 0.607, 0.591, 0.0446])
# Exercises.
assert near([0.02 / 0.5, 0.108 / 0.46, 7 / 12], [0.04, 0.235, 0.583])
assert near([0.136 / 0.344, 0.5 / 0.9], [0.395, 0.556])
edge = np.array([3, 1, 1, 3]) / 8
h = -(edge * np.log(edge)).sum()
assert near([h, 2.25 * log(3) + 3 * h - 3 * log(2)], [1.2555, log(64)], 1e-4)
assert near([0.5 * log(3) + 2 * log(2), log(8)], [1.936, 2.079])
F = np.array([[1, 1], [0, 1]])
assert near((F @ F.T)[:, 0] / 3, [2 / 3, 1 / 3])
assert near([4 * e + 4, (3 * e + 1) / (4 * e + 4)], [14.873, 0.616])
assert near([1.5**23, 0.5 * log(100), 1 / (1 / 4 + 2)], [11223, 2.30, 0.444])
assert near(np.linalg.inv([[2, -1, 0], [-1, 2, -1], [0, -1, 2]])[0, 2], 0.25)
assert near([-1000 + log(1 + exp(-1)), 0.6 * 0.6 + 0.4 * 0.1], [-999.687, 0.40], 1e-6)
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Hidden states and observation likelihood

**Fundamentals.** Two hidden states have prior probabilities 0.4 and 0.6. An observation has conditional likelihood 0.5 in both states. What does observing it do to their relative probabilities?

**Follow-up.** In a two-state hidden Markov model, the current belief in state A is 0.8. The next-state chance of A is 0.75 from A and 0.25 from B. Update the belief after seeing an observation with likelihoods 0.6 in A and 0.2 in B.

### Worked solutions

**Fundamentals.** It doesn't change them. Both unnormalized probabilities are multiplied by the same positive factor, which cancels on normalization.

**Follow-up.** First predict A with probability $0.8\cdot0.75+0.2\cdot0.25=0.65$, leaving B at 0.35. Multiply by the observation likelihoods to get the joint weights 0.39 and 0.07. Normalize to get $0.39/(0.39+0.07)\approx0.848$. Prediction and conditioning are separate operations.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Multiagent Learning (Fall 2026)](source:C03). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Revised in December 2026.* What was read for this edition, and how far: for every arXiv link of this chapter we read the abstract and compared our sentences with it, unless the list below says otherwise. We repeated none of the experiments of these papers. Works from 2026 are preprints as far as we know. The books and the older papers without a link are cited from the earlier edition and were not opened again.

**Books and surveys.** Koller and Friedman, *Probabilistic Graphical Models* (2009), the most complete text, with the full proof for d-separation; Lauritzen, *Graphical Models* (1996); Pearl, *Probabilistic Reasoning in Intelligent Systems* (1988) and *Causality* (2009); Bishop, *Pattern Recognition and Machine Learning* (2006), Chapters 8 and 13, the gentlest introduction; Murphy, *Probabilistic Machine Learning: Advanced Topics* ([source B04](source:B04)); [Algorithms for Decision Making](source:B07), with code for Bayesian networks; the MIT 6.262 notes ([source:B19](source:B19)) on Markov chains; Wainwright and Jordan, "Graphical models, exponential families, and variational inference" (2008).

**Inference.** Yedidia, Freeman and Weiss, "Constructing free-energy approximations and generalized belief propagation algorithms" (2005); Murphy, Weiss and Jordan, ["Loopy belief propagation for approximate inference: an empirical study"](https://arxiv.org/abs/1301.6725) (1999); Mooij and Kappen, ["Sufficient conditions for convergence of the sum-product algorithm"](https://arxiv.org/abs/cs/0504030) (2005); Wainwright, Jaakkola and Willsky, ["A new class of upper bounds on the log partition function"](https://arxiv.org/abs/1301.0610) (2002, journal version 2005); Ruozzi (2012, linked in the text); Lázaro-Gredilla et al., ["What type of inference is planning?"](https://arxiv.org/abs/2406.17863) (2024); Verma and Pearl, "Equivalence and synthesis of causal models" (1990).

**Sequences.** Rabiner, "A tutorial on hidden Markov models" (Proc. IEEE, 1989); Hsu, Kakade and Zhang, ["A spectral algorithm for learning hidden Markov models"](https://arxiv.org/abs/0811.4413) (2008); Kalman (1960); Särkkä, *Bayesian Filtering and Smoothing* (2013); Lafferty, McCallum and Pereira, "Conditional random fields" (ICML, 2001); Sutton and McCallum, "An introduction to conditional random fields" (2012); Huang, Xu and Yu, ["Bidirectional LSTM-CRF models for sequence tagging"](https://arxiv.org/abs/1508.01991) (2015); Lample et al., ["Neural architectures for named entity recognition"](https://arxiv.org/abs/1603.01360) (2016); Ma and Hovy, ["End-to-end sequence labeling via bi-directional LSTM-CNNs-CRF"](https://arxiv.org/abs/1603.01354) (2016), and a [reproduction](https://arxiv.org/abs/2510.10936) by Ganesh and Reddy (2025), who report an F1 score of 91.18 on the CoNLL-2003 names, where the original has 91.21; Tsochantaridis et al. on structured support vector machines (2005); Collins on the structured perceptron (2002); Mensch and Blondel, ["Differentiable dynamic programming for structured prediction and attention"](https://arxiv.org/abs/1802.03676) (2018); Rush, ["Torch-Struct"](https://arxiv.org/abs/2002.00876) (2020).

**Structure and best configurations.** Chow and Liu (1968); Friedman, Hastie and Tibshirani, "Sparse inverse covariance estimation with the graphical lasso" (2008); Zheng et al., ["DAGs with NO TEARS"](https://arxiv.org/abs/1803.01422) (2018); Ng, Ghassami and Zhang, ["On the role of sparsity and DAG constraints for learning linear DAGs"](https://arxiv.org/abs/2006.10201) (2020); Bello, Aragam and Ravikumar, ["DAGMA"](https://arxiv.org/abs/2209.08037) (2022); Reisach, Seiler and Weichwald, ["Beware of the simulated DAG!"](https://arxiv.org/abs/2102.13647) (2021); Kolmogorov and Zabih (2004) and Boykov, Veksler and Zabih (2001) on graph cuts.

**Topic models.** Blei, Ng and Jordan, "Latent Dirichlet allocation" (JMLR, 2003); Griffiths and Steyvers, "Finding scientific topics" (PNAS, 2004), the collapsed Gibbs sampler; Hoffman, Blei and Bach, "Online learning for latent Dirichlet allocation" (NeurIPS, 2010); Wallach, Mimno and McCallum, "Rethinking LDA: why priors matter" (NeurIPS, 2009); Wallach et al., "Evaluation methods for topic models" (ICML, 2009); Chang et al., "Reading tea leaves: how humans interpret topic models" (NeurIPS, 2009); Röder, Both and Hinneburg, "Exploring the space of topic coherence measures" (WSDM, 2015); Teh et al., "Hierarchical Dirichlet processes" (JASA, 2006); Blei, "Probabilistic topic models" (Communications of the ACM, 2012), a readable survey.

**Programs.** All programs run on a CPU. The numbers were produced on 26 December 2026 with Python 3.9.19 and PyTorch 2.8.0 on an Intel i9-12900KF under Linux, while other programs were running. The race between the approximate methods depends on the time measured on this machine. The tagger is trained on the source files of this Python version; another version gives other lines and slightly different numbers.

**Reported questions.** Two questions follow entries on PracHub that name no company: [transition probabilities](https://prachub.com/interview-questions/compute-and-estimate-markov-transition-probabilities) (data scientist, technical screen, 2025) and [the core steps of the Kalman filter](https://prachub.com/interview-questions/explain-the-core-steps-of-the-kalman-filter-prediction-and-update-at-a-conceptual-level) (data scientist, November 2026). The question on GPS and an inertial sensor is practice material in its [guide for Torc Robotics](https://prachub.com/interview-guide/torc-robotics-software-engineer-interview-questions-guide-2026), and map matching is a remark in its [guide for Cambridge Mobile Telematics](https://prachub.com/interview-guide/cambridge-mobile-telematics-software-engineer-interview-questions-guide-2026). We read summaries of these pages. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
