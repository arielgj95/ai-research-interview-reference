# Graph machine learning and social systems

A social app wants to suggest people you might know. Two people can be close to each other because they share several old friends, or because they both follow the same celebrity. In the data, both cases look like “connected through somebody else”. For the suggestion they mean very different things. Before counting anything, we have to decide what a connection represents, when the system learned about it, and who may appear in the list at all.

Connections also change the work that a computer has to do. Asking for the friends of one person can mean reading ten numbers or a hundred million. A system that is fast for most people can break down for the few who are connected to everybody. And when a model learns from connections, it is surprisingly easy to show it the answer by accident, because the answer is itself a connection.

This chapter follows these questions from the beginning to a complete system. We explain what a graph is, how it is stored, how one finds good candidates for a new friendship, how one tests the result fairly, how neural networks use connections, how the work is divided over many machines, and how people who cheat are found. No knowledge of graphs is needed. A small running club with eight members will accompany us through the whole chapter, because with eight people every formula can be calculated by hand. The inner construction of graph neural networks, with their mathematics, is the subject of Chapter 49. Here we explain as much of it as the systems need.

## A running club with eight members

### People, friendships and a drawing

Eight people run together: Ana, Ben, Cleo, Dan, Eva, Finn, Gus and Hana. They use an app in which two people can become friends. Eva is the trainer. Up to now there are eleven friendships. We write down each of them with the day on which it began:

| Day | Friendship | Day | Friendship |
|---|---|---|---|
| 1 | Ana and Ben | 6 | Ben and Dan |
| 2 | Ana and Cleo | 7 | Gus and Hana |
| 3 | Ben and Cleo | 8 | Eva and Hana |
| 3 | Eva and Finn | 9 | Cleo and Eva |
| 4 | Eva and Gus | 10 | Ana and Eva |
| 5 | Finn and Gus | | |

This table is a **graph**. In this field the word does not mean a curve in a diagram. A graph is a set of things together with the connections between them. The things are called **nodes**, and the connections are called **edges**. Here each person is a node, and each friendship is an edge. One often writes $G=(V,E)$, where $V$ is the set of nodes and $E$ the set of edges. The number of nodes is $n=8$ and the number of edges is $m=11$.

It helps to draw it once. Take a sheet of paper, put Ana, Ben, Cleo and Dan on the left, Eva, Finn, Gus and Hana on the right, and draw a line for each friendship. You will see two groups that hold together, and only two lines between them, from Ana to Eva and from Cleo to Eva. We will meet this picture again when we look for communities, when we divide the graph over two computers, and when we plan an experiment.

### Neighbours, degree and distance

The people directly connected with a person $u$ are the **neighbours** of $u$. We write $N(u)$ for this set. So $N(\text{Ana})$ contains Ben, Cleo and Eva. The number of neighbours is the **degree**, $d_u=|N(u)|$. The degrees are:

| Person | Ana | Ben | Cleo | Dan | Eva | Finn | Gus | Hana |
|---|---|---|---|---|---|---|---|---|
| Degree | 3 | 3 | 3 | 1 | 5 | 2 | 3 | 2 |

Add them up and you get 22, which is twice the number of friendships. This is always so, because each friendship is counted at both of its ends: $\sum_ud_u=2m$. The mean degree is therefore $2m/n=22/8=2.75$. This little formula is used constantly to estimate sizes. If somebody says “two billion people with 300 friends on average”, there are $2\cdot10^9\cdot300/2=3\cdot10^{11}$ friendships.

A **path** is a sequence of edges that leads from one person to another. The **distance** between two people is the number of edges on the shortest path. Dan's only friend is Ben, so from Dan to Ana the distance is 2, and to Finn it is 4: Ben, Ana, Eva, Finn. People at distance 2 are called friends of friends. If there is a path between any two nodes, the graph is **connected**. Otherwise it falls apart into several **connected components**.

How does one find distances? One starts at a person, visits all their neighbours, then all neighbours of these that were not visited yet, and so on, like a wave. The method is called **breadth-first search**. It needs a queue, that is a waiting line in which new people join at the end. Because everybody at distance 1 is served before anybody at distance 2, the first time that we reach a person is on a shortest path.

```python
from collections import deque

# The running club: 8 members, 11 friendships, with the day of each friendship.
CLUB = [("Ana", "Ben", 1), ("Ana", "Cleo", 2), ("Ben", "Cleo", 3),
        ("Eva", "Finn", 3), ("Eva", "Gus", 4), ("Finn", "Gus", 5),
        ("Ben", "Dan", 6), ("Gus", "Hana", 7), ("Eva", "Hana", 8),
        ("Cleo", "Eva", 9), ("Ana", "Eva", 10)]
members = sorted({p for a, b, _ in CLUB for p in (a, b)})
friends = {p: set() for p in members}
for a, b, _ in CLUB:
    # A friendship has no direction, so we store it on both sides.
    friends[a].add(b)
    friends[b].add(a)

def distances(start):
    """Breadth-first search: the number of steps from start to everybody."""
    dist, queue = {start: 0}, deque([start])
    while queue:
        p = queue.popleft()
        for q in sorted(friends[p]):
            if q not in dist:
                dist[q] = dist[p] + 1
                queue.append(q)
    return dist

print("degrees", {p: len(friends[p]) for p in members})
print("steps from Ana", distances("Ana"))
print("steps from Dan", distances("Dan"))
```

Look at how each friendship is stored: twice, once in Ana's set and once in Ben's. This costs memory, but then the question “who are Ben's friends?” needs only one look. The output confirms the degrees in our table, and it shows the wave: from Ana, three people are one step away and the other four are two steps away. The question about the number of steps between two people is itself a popular interview question *(Reported: Liftoff, PracHub, page of 2026, in our wording.)* In a very large graph one starts two waves, one from each person, and stops when they meet. If each person has 100 friends and the distance is 4, one wave of four steps can reach up to $100^4=10^8$ people, while two waves of two steps reach about $2\cdot100^2=20{,}000$.

Real social networks are large but surprisingly narrow. A study of all active Facebook users in May 2011, about 721 million people with 69 billion friendships, found an average distance of 4.7 between two people. So “everybody within four steps” is no useful list of candidates. It is almost the whole world.

### How a graph lies in memory

The simplest mathematical form is a table with one row and one column per person, with a 1 where two people are friends and a 0 elsewhere. This is the **adjacency matrix** $A$. For eight people it has 64 entries, of which 22 are ones. For two billion people it would have $4\cdot10^{18}$ entries, nearly all of them zero. Nobody stores it. But it is useful for thinking. For example, the entry of the product $A^2$ in row $u$ and column $v$ is $\sum_wA_{uw}A_{wv}$. Each term is 1 exactly when $w$ is a friend of both. So the matrix product counts common friends, and we will use this in the programs.

In memory one stores only the ones. The most compact usual form is called **compressed sparse row**, or CSR. One long list contains the neighbours of person 0, then those of person 1, and so on. A second, short list says where each person's part begins. Let us number our members from 0 (Ana) to 7 (Hana). The two lists are:

```text
start of each part:   0  3  6  9 10 15 17 20 22
neighbours:           1 2 4 | 0 2 3 | 0 1 4 | 1 | 0 2 5 6 7 | 4 6 | 4 5 7 | 4 6
```

Eva has number 4. Her part begins at position 10 and ends before 15, so her friends are 0, 2, 5, 6 and 7. The degree is the difference of two starts, $15-10=5$, and it can be read without touching the list itself.

How large is this for a real network? A node number fits into 4 bytes as long as there are fewer than about four billion nodes. The starts need 8 bytes, because the long list has more than four billion entries. Every friendship appears twice, so the long list has $n\bar d$ entries, where $\bar d$ is the mean degree. Together:

```math
\text{bytes}=8\thinspace(n+1)+4\thinspace n\thinspace\bar d .
```

The program builds the lists for the club, finds common friends, and evaluates this formula for two large networks.

```python
import numpy as np

# Compressed sparse row (CSR) storage of the running club.
number = {p: i for i, p in enumerate(members)}
pairs = [(number[a], number[b]) for a, b, _ in CLUB]
both = np.array(pairs + [(v, u) for u, v in pairs])
both = both[np.lexsort((both[:, 1], both[:, 0]))]
neighbours = both[:, 1]
counts = np.bincount(both[:, 0], minlength=len(members))
offsets = np.concatenate([[0], np.cumsum(counts)])

def row(u):
    return neighbours[offsets[u]:offsets[u + 1]]

def common_sorted(a, b):
    """Intersect two sorted lists with one walk through both."""
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(int(a[i]))
            i, j = i + 1, j + 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out

print("offsets   ", offsets)
print("neighbours", neighbours)
ana, gus, dan = number["Ana"], number["Gus"], number["Dan"]
print("friends of Ana:", [members[v] for v in row(ana)])
for other in (gus, dan):
    shared = [members[w] for w in common_sorted(row(ana), row(other))]
    print(f"Ana and {members[other]} share", shared)

def gigabytes(nodes, mean_degree):
    """8-byte offsets, 4-byte node numbers, every edge stored twice."""
    return (8 * (nodes + 1) + 4 * nodes * mean_degree) / 1e9

for nodes, degree in [(721e6, 190), (2e9, 300)]:
    print(f"{nodes:.2e} people, {degree} friends: {gigabytes(nodes, degree):,.0f} GB")
```

For the Facebook graph of 2011 the formula gives 554 gigabytes, and for two billion people with 300 friends about 2,400. This is an important number for an interview. The bare structure of even a very large friendship graph fits into the memory of a few machines, or of one large one. What does not fit are the things attached to it: features of the people, properties of each edge, and vectors.

The program also shows why the neighbours of each person are kept sorted. Two sorted lists can be compared in one common walk. One looks at the first entry of each, and moves forward in the list with the smaller one. If they are equal, a common friend is found. For lists of lengths $a$ and $b$ this needs at most $a+b$ steps. If one list is very short and the other very long, it is better to look up each entry of the short one in the long one by binary search, which needs about $a\log_2b$ steps. For 300 friends against 20 million followers, these are $300\cdot24\approx7{,}300$ steps instead of 20 million.

CSR has one weakness. To insert a new friendship, everything behind it would have to move. So it is used for snapshots that are read very often and rebuilt from time to time, for example every night. For a graph that changes every second, one stores one separate list per person under the key of this person. We return to this in the section about serving.

## Graph semantics come first

### What does an edge mean?

In our club, a friendship is confirmed by both people. Other apps are different, and the difference decides what one can calculate. So the first step of every project is to write down the **node types** and the **edge types** and what each of them means.

An edge can have a direction. A friendship is **undirected**: if Ana is Ben's friend, Ben is Ana's friend. Following somebody is **directed**. Ana can follow a famous runner who has never heard of her. Then each node has two degrees, the number of edges that arrive and the number that leave, called *in-degree* and *out-degree*. The famous runner has a huge in-degree and perhaps an out-degree of ten.

An edge can have a **weight**, for example the number of messages that two people exchanged last month. It can have a **time**, like the days in our table; then it is called *timestamped*. And there can be different *types* of edges between the same people: friendship, message, membership in the same team. Nodes also come in types. If the graph contains people, running events and shoes, with edges such as “took part in” and “bought”, it is a **heterogeneous** graph. A graph with one type of node and one type of edge is **homogeneous**. A graph with two types of nodes in which edges run only between the types, for example people and the events they took part in, is **bipartite**. The data of a recommender system from Chapter 78 are a bipartite graph of users and items, whether one calls it so or not.

Three further questions are often forgotten. How long is an edge valid? A friendship that ended yesterday must not produce a suggestion today. Who created the edge? If the app suggested Eva to Ana and Ana agreed, this edge says something about Ana, but it also says something about the app. A model trained on such edges partly learns its own earlier behaviour. And what does a *missing* edge mean? Ana and Dan are not friends in the data. Perhaps they do not know each other. Perhaps they have been married for ten years and never thought of using the button. A missing edge is not a “no”. It is an unanswered question.

This leads to a practical rule. Write the definition in one sentence that includes the time: “there is an edge of type friendship between $u$ and $v$ at time $t$ if both had confirmed before $t$ and neither had ended it before $t$.” Most of the mistakes in this chapter happen when this sentence is missing.

### Which problems are graph problems?

With this vocabulary we can sort the tasks. **Link prediction** asks which edges will appear, or which exist without being recorded. Friend suggestions belong here, also “customers who bought this also bought”, and missing facts in a **knowledge graph**, that is a graph whose nodes are things such as cities and people and whose edges are statements such as “is the capital of”. **Node classification** asks for a property of a node: is this account a robot, what is this page about? Some properties should not be predicted at all without a very good reason. Guessing somebody's religion or illness from their friends is technically easy and is a serious violation of privacy. **Graph-based recommendation** suggests items by walking through the bipartite graph of people and items. **Community detection** looks for groups that hold together, without being told which. **Edge or graph-level prediction** asks about an existing edge, for example whether a payment between two accounts is fraudulent, or about a whole small graph, for example whether a molecule, seen as atoms and bonds, is soluble in water.

Is a graph needed at all? Chapter 74 discusses this decision. The short answer is that a graph helps if the *neighbours* contain information that the person's own data do not contain, and if this information is available at the moment of the decision. If the number of friends and the number of common friends already say everything, two columns in a table are sufficient, and no graph network is needed.

### Few people have very many friends

**Degree distributions are heavy-tailed.** Look again at the degrees in the club: most are 2 or 3, and the trainer has 5. In real networks this difference is extreme. In the Facebook study the average person had 190 friends, but half of all people had fewer than 100, and the technical limit was 5,000. In networks where one can *follow*, some accounts have a hundred million followers. “Heavy-tailed” means that very large values are rare, but far more frequent than a bell curve would allow. A node with a very large degree is called a **hub**.

A frequently used model is the **power law**. The share of nodes with degree $k$ is proportional to $k^{-\gamma}$, where the exponent $\gamma$ is a number, often between 2 and 3. With $\gamma=2.5$, a degree of 1,000 is $1000^{2.5}\approx3\cdot10^7$ times rarer than a degree of 1. In a network with a billion people such hubs still exist. Under a bell curve with a mean of a few friends there would be none at all. Real degrees follow this formula only roughly, and the Facebook study explicitly describes a different shape. What matters for a system is not the exact formula but the consequence: averages are misleading. We will calculate this for two-step neighbours below.

### Similar people, closed triangles

**Homophily and triadic closure** are two regularities that make graphs useful for prediction. The first is **homophily**, literally “love of the same”: connected people resemble each other more often than people chosen at random. In the club, 9 of the 11 friendships, 82 percent, connect people of the same half of the club. Is this much? We need a comparison. Suppose that each person keeps the number of their friendships, but the partners are drawn at random. The left group owns $3+3+3+1=10$ of the 22 ends of friendships, the right group 12. Then the probability that both ends lie in the same group would be about $(10/22)^2+(12/22)^2=0.207+0.298=0.504$. So 82 percent is much more than the 50 percent that chance would give.

There are two explanations for homophily, and they are difficult to distinguish. Perhaps similar people choose each other. Perhaps friends make each other similar, because Ana starts to run at night after Eva has told her about it. The first is called *selection*, the second *influence*. If a network shows that friends of buyers often buy, too, this alone does not show that advertising by friends works.

The second regularity is called **triadic closure**. If Ana knows Ben, and Ben knows Dan, then Ana and Dan have a good chance of meeting. The open pair of edges becomes a closed triangle. This is why common friends predict new friendships so well. One can measure how closed a neighbourhood is. The **clustering coefficient** of a person is the share of pairs of their friends who are friends with each other. Ana has three friends, thus three pairs: Ben and Cleo are friends, Cleo and Eva are friends, Ben and Eva are not. Her coefficient is $2/3$. Eva has five friends and $5\cdot4/2=10$ pairs, of which only three are friends (Ana and Cleo, Finn and Gus, Gus and Hana). Her coefficient is $0.3$. This is typical: the friends of a hub come from different places and mostly do not know each other. In the Facebook study, a user with 100 friends had an average coefficient of 0.14. In a random graph with these numbers it would be close to $190/721{,}000{,}000$, practically zero.

## Candidate generation on graphs

### Why there are two steps

We now want to suggest new friends to Ana. In principle one could calculate a score for every pair of people. With two billion people there are $2\cdot10^9$ possible partners for each. Even if a score took only one microsecond, this would be 2,000 seconds for Ana alone. So one proceeds as in every recommender system (Chapter 78). A cheap first step, the **candidate generation**, finds some hundreds or thousands of people who come into question. A richer and slower model, the **ranker**, puts them in order. At the end, rules decide which of them may be shown.

This division has a consequence that one should say aloud in an interview. A person whom the first step does not find can never be suggested, however good the ranker is. So the first step is measured by its **recall**: of the friendships that really form later, which share had been among the candidates?

### Counting common friends

**Neighbourhood heuristics.** The most natural candidates are the friends of friends. For Ana these are Dan (through Ben) and Finn, Gus and Hana (all through Eva). A *heuristic* is a simple rule that works well without a guarantee. The simplest rule here is to count the **common neighbours**:

```math
\mathrm{CN}(u,v)=|N(u)\cap N(v)| .
```

The sign $\cap$ means “in both sets”. For Ana, all four candidates have exactly one common friend with her. So this rule cannot choose between them. Our intuition can. Ben has only three friends, and one of them is Dan. If Ben is Ana's friend, there is a good chance that all three meet. Eva is the trainer, she knows everybody, and that Finn also knows her says little.

A first correction is to divide by the number of all friends that the two have together. This is the **Jaccard coefficient**:

```math
J(u,v)=\frac{|N(u)\cap N(v)|}{|N(u)\cup N(v)|},
```

where $\cup$ means “in at least one of the sets”. Ana and Dan have together the friends Ben, Cleo and Eva, so $J=1/3$. Ana and Gus have together Ben, Cleo, Eva, Finn and Hana, so $J=1/5$. Jaccard corrects for how many friends *Ana and Gus* have. It does not look at the person in the middle.

The correction for the middle person is the **Adamic–Adar** score. Each common friend $w$ counts less, the more friends $w$ has:

```math
\text{AA}(u,v)=\sum_{w\in N(u)\cap N(v)}\frac{1}{\log|N(w)|}.
```

For Ana and Dan the only term is Ben with three friends: $1/\ln3=0.910$. For Ana and Finn it is Eva with five: $1/\ln5=0.621$. (We use the natural logarithm $\ln$. A different base multiplies all scores by the same factor and changes no order. A common friend always has at least two friends, namely $u$ and $v$, so we never divide by $\ln1=0$.) A sharper version is the **resource-allocation** index, which uses $1/|N(w)|$ instead of $1/\log|N(w)|$. It gives $1/3$ for Dan and $1/5$ for Finn.

```python
import math

def link_scores(u, v, graph):
    shared = graph[u] & graph[v]
    size = lambda w: len(graph[w])
    return dict(
        common=len(shared),
        jaccard=len(shared) / len(graph[u] | graph[v]),
        adamic_adar=sum(1 / math.log(size(w)) for w in shared),
        allocation=sum(1 / size(w) for w in shared),
        popularity=size(u) * size(v))

def two_steps(u, graph):
    """Friends of friends who are neither u nor already a friend."""
    found = set().union(*(graph[w] for w in graph[u])) if graph[u] else set()
    return found - graph[u] - {u}

for u in ("Ana", "Ben"):
    for v in sorted(two_steps(u, friends)):
        s = link_scores(u, v, friends)
        print(u, f"{v:5s}", "  ".join(f"{k} {x:.3g}" for k, x in s.items()))
```

| For | Candidate | Common friends | Jaccard | Adamic–Adar | Resource allocation | Product of degrees |
|---|---|---|---|---|---|---|
| Ana | Dan | 1 | 0.33 | 0.91 | 0.33 | 3 |
| Ana | Finn | 1 | 0.25 | 0.62 | 0.20 | 6 |
| Ana | Gus | 1 | 0.20 | 0.62 | 0.20 | 9 |
| Ana | Hana | 1 | 0.25 | 0.62 | 0.20 | 6 |
| Ben | Eva | 2 | 0.33 | 1.82 | 0.67 | 15 |

The last column is the product of the two degrees, called *preferential attachment*. It expresses the opposite idea, “who has many friends will get more”. It ranks Gus first for Ana. It has nothing to do with whether the two could know each other, and it is a useful warning: a rule can be good at predicting who gets *any* new friend and useless for predicting *which* one.

Which of these is best? There is no general answer. In a comparison on six networks, the authors of the resource-allocation index found that plain common neighbours did best among nine known measures, with Adamic–Adar second, and that their new index was better still. The laboratory at the end of this chapter uses a synthetic graph without hubs, and there the three rules are practically equal. The advantage of discounting the middle person appears only if there are hubs, as in real social graphs. We will see this in a moment with numbers.

In a company, the first version of such a list is often a database query, and interviewers like to ask for it. *(Reported: company not named, data scientist, PracHub, page of 2026, in our wording.)* A friendship table is joined with itself: the first copy gives the friends, the second one the friends of the friends. Then direct friends and blocked people are removed, and the middle people are counted.

```python
import sqlite3

# Friends of friends in SQL, without direct friends and blocked people.
db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE friends(user_id TEXT, friend_id TEXT)")
db.execute("CREATE TABLE blocks(user_id TEXT, blocked_id TEXT)")
db.executemany("INSERT INTO friends VALUES (?, ?)",
               [(a, b) for a in friends for b in friends[a]])
db.execute("INSERT INTO blocks VALUES ('Hana', 'Ana')")
QUERY = """
SELECT f1.user_id, f2.friend_id AS suggestion,
       COUNT(DISTINCT f1.friend_id) AS mutual
FROM friends AS f1
JOIN friends AS f2 ON f2.user_id = f1.friend_id
WHERE f2.friend_id <> f1.user_id
  AND NOT EXISTS (SELECT 1 FROM friends AS d
                  WHERE d.user_id = f1.user_id
                    AND d.friend_id = f2.friend_id)
  AND NOT EXISTS (SELECT 1 FROM blocks AS b
                  WHERE (b.user_id = f1.user_id AND b.blocked_id = f2.friend_id)
                     OR (b.user_id = f2.friend_id AND b.blocked_id = f1.user_id))
GROUP BY f1.user_id, f2.friend_id
ORDER BY f1.user_id, mutual DESC, suggestion
"""
for line in db.execute(QUERY).fetchall():
    if line[0] in ("Ana", "Ben"):
        print(line)
```

The result for Ana contains Dan, Finn and Gus, but not Hana, because Hana has blocked Ana. Two details decide whether such an answer is correct. The word `DISTINCT` protects against double rows in the table. And a block must work in both directions here. If one removes only the people whom Ana has blocked, Hana appears in Ana's list, and the person who wanted to be left alone gets a request. The reported task counts only blocks in one direction. In a product one should ask.

### The cost of friends of friends

How many steps does this take? With an average degree $\bar k$, the simple estimate is that a user has about $\bar k^2$ paths of two steps, 90,000 for $\bar k=300$. For two billion users every day, this is $1.8\cdot10^{14}$. The estimate is common, and it is too low, often by a large factor. Let us see why.

### The cost of two-hop candidates on a heavy-tailed graph, derived

Do not count from the point of view of the person who asks. Count from the person in the middle. If $w$ has $d_w$ friends, then $w$ lies in the middle of every path that enters from one friend and leaves to another. There are $d_w$ choices for the first and $d_w-1$ for the second. So the number of two-step paths in the whole graph is

```math
\sum_wd_w(d_w-1).
```

For the club: $3\cdot2$ for each of Ana, Ben, Cleo and Gus, $0$ for Dan, $5\cdot4$ for Eva, and $2\cdot1$ for Finn and Hana. The sum is $24+0+20+4=48$, or 6 per person. Eva alone is responsible for 20 of the 48, more than 40 percent, although she is one of eight people.

Divide by the number of people $n$. The average number of paths per person is

```math
\frac1n\sum_wd_w(d_w-1)=\mathbb E[d^2]-\mathbb E[d],
```

where $\mathbb E$ means the average over all people. The average of the *squares* appears, and not the square of the average. The difference between the two is the variance, $\mathbb E[d^2]=(\mathbb E[d])^2+\mathrm{Var}(d)$. If all degrees were equal, the simple estimate would be right. With heavy tails the variance is enormous. A graph with 990,000 people of degree 10 and 10,000 of degree 1,000 has a mean of 19.9 and a mean square of 10,099, instead of $19.9^2=396$. The one percent of hubs causes 99 percent of the paths.

There is a second way to see the same thing. Choose a friendship at random and look at one of its ends. A person with ten friends is found ten times as often as a person with one. So the average degree at the end of a random friendship is

```math
\frac{\sum_ud_u\cdot d_u}{\sum_ud_u}=\frac{\mathbb E[d^2]}{\mathbb E[d]}=\mathbb E[d]+\frac{\mathrm{Var}(d)}{\mathbb E[d]},
```

which is larger than $\mathbb E[d]$ whenever the degrees differ. In the club it is $70/22=3.18$ against 2.75. This is the **friendship paradox** (Feld, 1991): on average, your friends have more friends than you. In the Facebook data the average person had 190 friends, but the average at the end of a random friendship was 635. And a user with 100 friends had on average not $100\cdot99=9{,}900$ but 40,300 paths of two steps, which led to 27,500 different people.

Under a power law with an exponent below 3, it is worse still. The average of the squares is a sum of $k^2\cdot k^{-\gamma}=k^{2-\gamma}$ over all degrees $k$ up to the largest one. If $\gamma< 3$, this sum has no limit. It grows like $k_{\max}^{3-\gamma}$. The largest degree grows with the size of the network. So the cost *per person* grows when the network grows, even if the average person has no more friends than before.

What can be done? The answer lies in how links form. Suppose Ana meets a new person because a friend $w$ introduces her to one of their $d_w$ friends, chosen at random. Then a particular person $v$ is chosen with probability $1/d_w$. A path through Ben with three friends is strong evidence. A path through a hub with 10,000 friends has the weight $1/10{,}000$. So the paths that cost most are the ones that say least. If we read only a sample of the hub's friends, we save almost all the work and lose almost no information. This argument also explains the resource-allocation index: adding $1/d_w$ over the common friends is, up to a constant, exactly the probability of being introduced. Adamic–Adar, with $1/\log d_w$, discounts hubs much less than this model demands.

The program tests both claims. It builds a graph with 20,000 people. Each person gets an intended degree from a heavy-tailed distribution, and edges are drawn between people with probabilities proportional to these numbers. This construction is called a *Chung–Lu graph*. Future friendships are produced by introductions, as above. Then candidates are ranked, with and without a limit, a **cap**, on the number of friends that are read for each middle person.

```python
import numpy as np
from collections import defaultdict
# Two-hop candidate generation on a heavy-tailed graph. A Chung-Lu graph with power-law expected degrees;
# future edges form by triadic closure: a random user u, a random friend w of u, a random friend v of w.
# For 300 users: two-hop paths enumerated, and recall@50 of their future edges ranked by Adamic-Adar,
# with and without a cap on how many neighbours of each intermediate are expanded, and with resource-
# allocation weights 1/d_w (RA) in place of Adamic-Adar's 1/log d_w (AA).
th_rng = np.random.default_rng(8301)
th_N = 20_000
wdeg = (th_rng.pareto(1.3, th_N) + 1) * 4.0
wdeg = np.minimum(wdeg, 3_000)
m = int(wdeg.sum() / 2)
a = th_rng.choice(th_N, m, p=wdeg / wdeg.sum()); b = th_rng.choice(th_N, m, p=wdeg / wdeg.sum())
adj = defaultdict(set)
for u, v in zip(a, b):
    if u != v: adj[u].add(v); adj[v].add(u)
deg = np.array([len(adj[i]) for i in range(th_N)])
nbrs = {u: np.fromiter(adj[u], int) for u in adj}
print(f"mean degree {deg.mean():.1f}, max {deg.max()}; mean degree of a random friend {np.sum(deg**2) / np.sum(deg):.1f} "
      f"(friendship paradox E[d^2]/E[d]); two-hop paths per user sum_w d_w(d_w-1)/N = {np.sum(deg * (deg - 1)) / th_N:,.0f}")
users = th_rng.choice(np.flatnonzero(deg >= 3), 300, replace=False)
future = defaultdict(set)
for u in users:
    for _ in range(20):
        w = th_rng.choice(nbrs[u]); v = th_rng.choice(nbrs[w])
        if v != u and v not in adj[u]: future[u].add(v)
for cap, weight in [(None, 'AA'), (None, 'RA'), (200, 'AA'), (50, 'AA'), (10, 'AA')]:
    paths = 0; rec = []
    for u in users:
        score = defaultdict(float)
        for w in nbrs[u]:
            nw = nbrs[w] if cap is None or len(nbrs[w]) <= cap else th_rng.choice(nbrs[w], cap, replace=False)
            paths += len(nw)
            for v in nw:
                if v != u and v not in adj[u]: score[v] += 1 / np.log(max(deg[w], 2)) if weight == 'AA' else 1 / deg[w]
        top = sorted(score, key=score.get, reverse=True)[:50]
        if future[u]: rec.append(len(future[u] & set(top)) / len(future[u]))
    print(f"cap {str(cap):>4s}, {weight}: paths enumerated per user {paths / len(users):9,.0f}; recall@50 of future edges {np.mean(rec):.3f}")
```

| Friends read per middle person | Weight of a common friend | Paths read per user | Share of future friends in the top 50 |
|---|---|---|---|
| all | Adamic–Adar | 4,092 | 38.3% |
| all | resource allocation | 4,092 | 44.2% |
| at most 200 | Adamic–Adar | 1,348 | 41.3% |
| at most 50 | Adamic–Adar | 573 | 43.3% |
| at most 10 | Adamic–Adar | 179 | 35.8% |

First look at the graph. The mean degree is 15.0, the largest is 2,117, and a random friend has 224.8 friends on average. A user has 3,347 paths of two steps on average, 4,092 in the sample of 300 users, against the $15^2=225$ that the square of the mean suggests. (That this number is so close to the 224.8 before is a coincidence.) Now look at the table. Weighting by $1/d_w$ is better than by $1/\log d_w$, as the argument predicts, because in this world links really do form by introduction. A cap of 50 reads only a seventh of the paths, and the result does not get worse. It even gets better than the full Adamic–Adar ranking. The cap throws away most of the paths through hubs, and this repairs a part of what the weak discount does wrong. Only the very strict cap of 10 loses real friends.

Do not remember the number 50. Remember the method. Which weighting is right depends on how friendships form on the platform. This can be estimated from the records of the past, and it should be measured before a rule is copied from a paper or from this book.

In a real system one combines several measures of this kind. One reads at most a few hundred friends of each friend and prefers recent or close ones. One leaves out middle people with an extreme number of friends, or gives them a very small weight. One calculates the lists at night for everybody who is likely to open the app, and corrects them during the day when new friendships arise.

### Small sketches instead of long lists

The ranker will later want the number of common friends for hundreds of candidates. Reading hundreds of friend lists for one request is expensive. There is an elegant way to estimate the number from short summaries.

Take a **hash function** $h$, that is a fixed rule which turns every person's number into another number that looks random. Apply it to all friends of Ana and keep only the *smallest* result. Do the same for Gus. How likely is it that both smallest results are equal? Think of all friends of Ana and Gus together, in our case Ben, Cleo, Eva, Finn and Hana. One of these five has the smallest hash value of all, and each is equally likely to be the one. If it is a common friend (only Eva), it is the smallest in both lists, and the results agree. If it is a friend of only one of them, the other list has a larger minimum, and they differ. So

```math
P(\text{the two minima agree})=\frac{|N(u)\cap N(v)|}{|N(u)\cup N(v)|}=J(u,v),
```

the Jaccard coefficient, here $1/5$. With $k$ different hash functions we store $k$ minima per person, a **MinHash sketch**. The share of positions at which two sketches agree estimates $J$. The number of common friends follows with one more step. Write $c$ for the number of common friends and $a,b$ for the two degrees. The union has $a+b-c$ members, because the common ones would otherwise be counted twice. From $J=c/(a+b-c)$ we get

```math
c=\frac{J}{1+J}\thinspace(a+b).
```

For Ana and Gus: $a=b=3$ and $J=1/5$, so $c=\frac{0.2}{1.2}\cdot6=1$. The error can be predicted, too. A share estimated from $k$ positions has a standard deviation of $\sqrt{J(1-J)/k}$.

```python
import numpy as np

# How many friends do two people share, if we only look at small sketches?
mh_rng = np.random.default_rng(8310)
PRIME = 2 ** 31 - 1

def sketch(people, a, b):
    """For each of the k hash functions, keep the smallest hash value."""
    h = (a[:, None] * np.asarray(people)[None, :] + b[:, None]) % PRIME
    return h.min(1)

def estimate_common(sa, sb, na, nb):
    """J = |A and B| / |A or B| and |A or B| = na + nb - |A and B|."""
    j = (sa == sb).mean()
    return j * (na + nb) / (1 + j)

everybody = mh_rng.permutation(1_000_000)
for size_a, size_b, both_ in [(300, 300, 60), (300, 300, 6), (300, 20_000, 60)]:
    list_a = everybody[:size_a]
    list_b = everybody[size_a - both_:size_a - both_ + size_b]
    for k in (64, 512):
        est = []
        for _ in range(200):
            a = mh_rng.integers(1, PRIME, k)
            b = mh_rng.integers(0, PRIME, k)
            est.append(estimate_common(sketch(list_a, a, b), sketch(list_b, a, b),
                                       size_a, size_b))
        print(f"sizes {size_a} and {size_b}, common {both_}, {k} hashes:",
              f"estimate {np.mean(est):.1f} +- {np.std(est):.1f}")
```

| Friends of the two people | Common friends | 64 hash functions | 512 hash functions |
|---|---|---|---|
| 300 and 300 | 60 | 59 ± 19 | 60 ± 6 |
| 300 and 300 | 6 | 6 ± 7 | 6 ± 3 |
| 300 and 20,000 | 60 | 47 ± 120 | 65 ± 56 |

For two ordinary people with many common friends, 512 numbers give a usable estimate. For few common friends the error is as large as the value. And next to a hub the method fails completely, because $J$ becomes tiny: 60 of 20,240 is 0.3 percent, so of 512 positions only one or two agree. In this case, look up the 300 friends of the ordinary person in the hub's list. An approximation should always come with the statement for which cases it was tested.

### Random walks

Counting common friends sees two steps and no more. If Ana and Hana are connected through several longer routes, the count does not notice it. The following idea does. Put a walker on Ana. In each step, the walker goes home with a certain probability $\alpha$, the *restart probability*. Otherwise the walker moves to a random friend of the present person. We let the walker run for a long time and note how often each person is visited. People who can be reached from Ana by many short routes are visited often. The share of visits at $v$ is called the **personalized PageRank** of $v$ for $u$, written $\pi_u(v)$. It is “personalized” because the walker always returns to the same person. (The original PageRank for web pages restarts anywhere.)

There is an equivalent picture that is easier to calculate with. The walker starts at Ana and, before each step, *stops forever* with probability $\alpha$. Then $\pi_u(v)$ is the probability of stopping at $v$. Let us derive the equation. To stop at Dan, the walker must first come to Dan, from a friend of Dan. A walker who is at $w$ and does not stop moves on to each friend of $w$ with probability $1/d_w$. If we compare the probability of stopping at $w$ with that of moving on from $w$ to $v$, the common factor “being at $w$” cancels, and we obtain

```math
\pi_u(v)=\alpha\thinspace[v=u]+(1-\alpha)\sum_{w\in N(v)}\frac{\pi_u(w)}{d_w}.
```

The bracket $[v=u]$ is 1 if $v$ is the starting person and 0 otherwise. The sum says: Dan receives from each of his friends an equal share of what that friend has. One solves the equation by starting with any values and inserting them on the right again and again, a **power iteration**. In each round the remaining error is multiplied by $1-\alpha$, so with $\alpha=0.3$ it falls below one millionth after about 39 rounds.

With $\alpha=0.3$ and Ana as the start, the result is:

| Person | Ana | Eva | Ben | Cleo | Gus | Dan | Finn | Hana |
|---|---|---|---|---|---|---|---|---|
| Stops here | 0.393 | 0.160 | 0.151 | 0.149 | 0.046 | 0.035 | 0.033 | 0.033 |

We can check one entry by hand. Dan's only friend is Ben, so his value must be $0.7\cdot0.151/3=0.035$. For Gus, we add his three friends: $0.7\cdot(0.160/5+0.033/2+0.033/2)=0.7\cdot0.065=0.046$.

Now something interesting has happened. Adamic–Adar prefers Dan for Ana. The random walk prefers Gus. Both are right from their point of view. Adamic–Adar says that the *single* connection through Ben is stronger than the one through Eva. The walk also counts that a walker who has gone from Eva to Finn or Hana can still arrive at Gus. Gus is reached by more routes. Only data can tell which of the two views is better on a given platform. This is a good reason to use both as sources of candidates.

The two views are closely related. The shortest route from Ana to a friend of a friend has two steps. Its contribution to $\pi_u(v)$ is the probability of not stopping twice, then choosing $w$ among Ana's friends, then $v$ among the friends of $w$, then stopping:

```math
\alpha(1-\alpha)^2\sum_{w\in N(u)\cap N(v)}\frac1{d_u}\cdot\frac1{d_w}=\frac{\alpha(1-\alpha)^2}{d_u}\sum_{w\in N(u)\cap N(v)}\frac1{d_w}.
```

The sum is the resource-allocation index. So personalized PageRank is resource allocation, plus everything that longer routes add.

For a very large graph one cannot update all nodes for each person. Two methods read only a small part. The first is called **push**. It keeps two numbers for each person: the probability that has already *settled* there, and the probability that is still *waiting* there to be handled. At the beginning, all of it, 1, waits at Ana. To handle a person, we settle the share $\alpha$ of the waiting amount and send the rest in equal parts to the friends. For Ana, 0.3 settles and $0.7/3=0.233$ goes to each of Ben, Cleo and Eva. We always handle a person with a large waiting amount relative to the degree, and stop when nobody has more than $\varepsilon$ per friend. Everybody far away is never touched.

How much work is it? Each time we handle a person $u$, more than $\varepsilon d_u$ was waiting there, so at least $\alpha\varepsilon d_u$ settles, and the work is $d_u$ edges. The settled amounts add up to at most 1. So the sum of all work, the total of the $d_u$, is at most $1/(\alpha\varepsilon)$. This limit does not contain the size of the graph at all.

```python
import numpy as np

# Personalized PageRank on the running club: by repeated steps and by "push".
club_n = len(members)
step = np.zeros((club_n, club_n))
for p in members:
    for q in friends[p]:
        step[number[p], number[q]] = 1 / len(friends[p])

def ppr_by_steps(source, stop=0.3, rounds=200):
    start = np.eye(club_n)[source]
    x = start.copy()
    for _ in range(rounds):
        x = stop * start + (1 - stop) * step.T @ x
    return x

def ppr_by_push(source, stop=0.3, eps=1e-3):
    """Settle a share of the waiting walkers at one node, send on the rest."""
    settled, waiting, work = np.zeros(club_n), np.eye(club_n)[source], 0
    while True:
        too_much = np.flatnonzero(waiting > eps * counts)
        if len(too_much) == 0:
            return settled, waiting.sum(), work
        u = too_much[0]
        amount, waiting[u] = waiting[u], 0.0
        settled[u] += stop * amount
        waiting += (1 - stop) * amount * step[u]
        work += counts[u]

exact_club = ppr_by_steps(number["Ana"])
for eps in (0.05, 0.001):
    push, left, work = ppr_by_push(number["Ana"], eps=eps)
    print(f"eps {eps}: {work} edges read, {left:.3f} still waiting,",
          f"largest error {np.abs(push - exact_club).max():.4f}")
order = np.argsort(-exact_club)
print({members[i]: round(float(exact_club[i]), 3) for i in order})
```

With $\varepsilon=0.05$, 18 edges are read and 39 percent of the probability is still waiting, a rough result. With $\varepsilon=0.001$ the largest error is 0.003. The bound says at most $1/(0.3\cdot0.001)=3{,}333$ edges, and 255 were needed.

The second method is to really send out walkers.

### How many random walks personalized PageRank needs

Let $R$ walkers start at $u$, and count how many stop at $v$. Each one stops there with probability $\pi_u(v)$, independently of the others. So the count is like the number of heads in $R$ throws of an unfair coin. For such a coin with probability $\pi$, the share of heads has the average $\pi$ and the standard deviation $\sqrt{\pi(1-\pi)/R}$. Divide this by $\pi$ to get the error relative to the value:

```math
\frac{\mathrm{sd}(\hat\pi_u(v))}{\pi_u(v)}=\sqrt{\frac{1-\pi_u(v)}{R\thinspace\pi_u(v)}}\approx\frac{1}{\sqrt{R\thinspace\pi_u(v)}}.
```

The hat marks the estimate. The approximation holds for small $\pi$. The product $R\pi$ is simply the expected number of walkers that stop at $v$. So the rule is easy to remember: if 100 walkers arrive, the relative error is about 10 percent. If one arrives, it is about 100 percent. To estimate Gus with $\pi=0.046$ to 10 percent, we need $R\approx(1-0.046)/(0.01\cdot0.046)\approx2{,}070$ walkers. For a person with $\pi=0.0001$ we would need a million.

For a list of candidates we need the order and not the values. But the order is also uncertain when two values are close. The difference of two counts scatters by about $\sqrt{2\pi/R}$ in units of the share. To see a true difference $\Delta$ clearly, this must be smaller than $\Delta$, so $R$ must be larger than about $\pi/\Delta^2$, up to a constant. At the end of a top-$`k`$ list, the differences between neighbouring places are tiny. So the last places of the list always contain some chance.

```python
import numpy as np
import scipy.sparse as sp
# Monte Carlo personalized PageRank on the graph above. A walk from u stops with probability 0.15 at each
# step; the share of R walks ending at v estimates pi_u(v), a binomial proportion with relative standard
# error sqrt((1 - pi) / (R pi)). Compared with power iteration.
pp_rng = np.random.default_rng(8302)
pp_alpha = 0.15
rows = np.repeat(np.arange(th_N), deg); cols = np.concatenate([nbrs.get(i, np.array([], int)) for i in range(th_N)])
T = sp.csr_matrix((1.0 / deg[rows], (rows, cols)), shape=(th_N, th_N))      # row-stochastic (deg > 0 rows)
def pp_exact(u, iters=60):
    e = np.zeros(th_N); e[u] = 1; x = e.copy()
    for _ in range(iters): x = pp_alpha * e + (1 - pp_alpha) * (T.T @ x)
    return x
def pp_mc(u, R):
    end = np.empty(R, int)
    for r in range(R):
        v = u
        while pp_rng.random() > pp_alpha: v = nbrs[v][pp_rng.integers(len(nbrs[v]))]
        end[r] = v
    return np.bincount(end, minlength=th_N) / R
pp_users = pp_rng.choice(np.flatnonzero(deg >= 5), 20, replace=False)
exact = {u: pp_exact(u) for u in pp_users}
for R in [100, 1_000, 10_000]:
    prec, rel, pred = [], [], []
    for u in pp_users:
        x = exact[u].copy(); x[u] = 0; est = pp_mc(u, R); est[u] = 0
        top = np.argsort(-x)[:10]; top_est = np.argsort(-est)[:10]
        prec.append(np.isin(top_est, top).mean())
        rel.append(np.mean(np.abs(est[top] - x[top]) / x[top]))
        pred.append(np.mean(np.sqrt((1 - x[top]) / (R * x[top])) * np.sqrt(2 / np.pi)))   # mean |error| of a normal
    print(f"R={R:6d} walks: precision of estimated top 10 {np.mean(prec):.3f}; mean relative error of top-10 scores "
          f"{np.mean(rel):.3f} (binomial prediction {np.mean(pred):.3f})")
```

| Walkers per user | Mean relative error of the ten largest scores | Predicted by the formula | Correct among the ten found |
|---|---|---|---|
| 100 | 0.854 | 0.770 | 42.0% |
| 1,000 | 0.234 | 0.244 | 77.5% |
| 10,000 | 0.075 | 0.077 | 86.5% |

The program compares walks with the power iteration on the large graph from above, for 20 users and $\alpha=0.15$. (The predicted column contains one more factor, $\sqrt{2/\pi}\approx0.8$ with the circle number $\pi$, because the average size of a normal error is 0.8 standard deviations.) The formula describes the errors well as soon as several walkers arrive at each place. With 10,000 walkers the scores are accurate to 7.5 percent, and still one or two of the ten people are different, because the tenth and the eleventh score are almost equal.

Is that a problem? For candidates it is not. We do not need the ten best people in the right order. We need the future friends to be somewhere among some hundreds of candidates, and the ranker sorts them afterwards. So the number of walkers should be chosen by the recall of later friendships, and not by the accuracy of the scores.

If one wants the score of *one given pair* $u,v$, walking from $u$ is wasteful when the score is small. **Bidirectional** methods work from both ends. From $v$ they push backwards and find a neighbourhood of people from whom $v$ is easy to reach. From $u$ they send walkers, and it is sufficient that a walker arrives somewhere in this larger target. The published method FAST-PPR needs a time of order $\sqrt{\bar d/\delta}$ on average to find scores above $\delta$, instead of $1/\delta$. For $\delta=10^{-6}$ and $\bar d=100$, this is of the order of 10,000 instead of 1,000,000.

The same walk can recommend *things*. Take a bipartite graph of people and running events. Ana has taken part in the Park Run and the Night Run, Ben in the Park Run and the Trail Run, Cleo in the Park Run, the Night Run and the Sea Run. A walker goes from Ana to one of her events, from there to one of its participants, and from this person to one of their events. How likely is it to end at the Trail Run? Only one way leads there: Park Run ($1/2$), Ben ($1/3$), Trail Run ($1/2$), together $1/12=0.083$. Two ways lead to the Sea Run, both through Cleo: over the Park Run $\frac12\cdot\frac13\cdot\frac13=\frac1{18}$ and over the Night Run $\frac12\cdot\frac12\cdot\frac13=\frac1{12}$, together 0.139. So the Sea Run is suggested first. Cleo has more in common with Ana, and the small Night Run counts more than the large Park Run. This is graph-based recommendation in its simplest form, and it needs no training.

Random walks have been used in large products. Pinterest described Pixie, a system that walks on a bipartite graph of pictures (“pins”) and the collections in which people save them. According to its authors, one server with the graph in memory answered 1,200 requests per second with 60 milliseconds of delay, on a graph with 3 billion nodes and 17 billion edges. The walks can be directed: more steps along recent edges, or along edges that fit the language of the user. Twitter's first “Who to Follow” service also kept the whole graph in the memory of single servers, found a “circle of trust” around each user with such walks, and ranked accounts that this circle follows.

### Vectors for people: graph embeddings

**Graph embeddings.** Friends of friends are at distance two. But two people can fit together without a single common friend, for example because their friends' friends overlap in many ways. To find such pairs, we would like to give each person a list of numbers, a vector $z_u$, so that people with similar surroundings have similar vectors. Such a vector is called an **embedding**. Then the search for candidates is a search for the nearest vectors, for which there are fast indexes (Chapter 82).

How can one learn such vectors when there is nothing but friendships? The method **DeepWalk** (2014) borrows an idea from language. In a text, words that appear in similar surroundings have similar meanings. So one produces “sentences” from the graph. Start at each person, walk 20 steps or so to random friends, and write down the names: Ana, Eva, Gus, Hana, Eva, Cleo, and so on. People who stand close together in such a sentence are treated as a pair, for example all pairs with a distance of at most four. The list of pairs is the training data.

For each pair $(u,v)$, a small model should answer whether it is a real pair or an invented one. It gives each person two vectors, $z_u$ for the role in the centre and $c_v$ for the role of the neighbour, and calculates the inner product $x=z_u^\top c_v$. The probability “real” is $\sigma(x)=1/(1+e^{-x})$. For each real pair we invent $k$ false ones, whose second person is drawn at random from a distribution $q$. This is called *skip-gram with negative sampling*.

What do the vectors learn? Look at one pair $(u,v)$. Suppose that it occurs $n_{uv}$ times as a real pair. The person $u$ occurs $n_u$ times in the centre, so there are $k\thinspace n_u$ invented pairs, of which about $m_{uv}=k\thinspace n_u\thinspace q_v$ have $v$ as the second person. The part of the loss that contains $x$ is

```math
L(x)=-n_{uv}\log\sigma(x)-m_{uv}\log\sigma(-x).
```

The derivative of $\log\sigma(x)$ is $1-\sigma(x)$, and that of $\log\sigma(-x)$ is $-\sigma(x)$. So $L'(x)=-n_{uv}(1-\sigma(x))+m_{uv}\sigma(x)$. It is zero when $\sigma(x)=n_{uv}/(n_{uv}+m_{uv})$, that is, when $e^x=n_{uv}/m_{uv}$. Hence the best value is

```math
z_u^\top c_v=\log\frac{n_{uv}}{n_u\thinspace q_v}-\log k .
```

The fraction compares how often $v$ really appears near $u$ with how often $v$ appears anywhere. Try it with the club and pairs that are direct neighbours in a walk. In a long walk, each of the 22 directed friendships is used equally often, so the pair (Ana, Ben) has the share $1/22$, Ana has $3/22$, and with $q$ equal to the share of visits Ben has $3/22$, too. The fraction is $\frac{1/22}{(3/22)(3/22)}=22/9=2.44$. For Ana and Eva it is $\frac{1/22}{(3/22)(5/22)}=22/15=1.47$. So the friendship with the trainer counts for less, for the same reason as in Adamic–Adar. The method corrects for hubs by itself.

If every pair could have its own value, pairs that never occur would need $\log0=-\infty$. But with, say, 32 numbers per person, the vectors cannot represent $n^2$ arbitrary values. The model must find a compromise, and in this compromise people with similar surroundings end up at similar places. That is what we want. A later paper showed that DeepWalk and several similar methods are factorizations of a matrix that one can write down exactly, as this small calculation suggests.

The method **node2vec** (2016) uses walks with two controls. Suppose that the walker came from person $t$ to person $w$ and now chooses the next person $x$ among the friends of $w$. The choice gets the weight $1/p$ if $x$ is $t$ itself, that is a step back. It gets 1 if $x$ is a friend of $t$, and $1/q$ if $x$ is further away from $t$. A walker who came from Ana to Eva, with $p=4$ and $q=0.5$, gives the weight 0.25 to Ana, 1 to Cleo, who is Ana's friend, and 2 each to Finn, Gus and Hana. The sum is 7.25, so the walker returns with a probability of 3 percent and goes further away with 83 percent. A small $q$ explores widely, a large one stays in the neighbourhood.

For the following experiments we need a larger world than the club, one in which time passes. The next program creates it, and we use it several times in this chapter. There are 4,000 people in 40 groups. Friendships arise one after the other. In 55 of 100 cases, a person meets a friend of a friend. In 35 cases, two people of the same group meet. In 10 cases, two strangers do. Some people are much more active than others. Of 48,000 friendships, the first 40,000 are “the past”, and the last 8,000 are “later”. The program then learns DeepWalk vectors from the past alone, and asks which of the later friendships are found in a list of 50 candidates for the person who starts the friendship.

```python
import numpy as np
import scipy.sparse as sp
import torch

torch.set_num_threads(4)

# A growing social network, used again below. 4,000 people in 40 groups.
# With probability 0.55 a new link closes a triangle, otherwise two people of
# one group meet (0.35) or two strangers (0.10). Every link gets its time.
gr_rng = np.random.default_rng(8311)
GN, GROUPS, LINKS = 4_000, 40, 48_000
group = gr_rng.integers(0, GROUPS, GN)
in_group = [np.flatnonzero(group == g) for g in range(GROUPS)]
adjacent = [[] for _ in range(GN)]
known, links = set(), []
activity = gr_rng.pareto(2.0, GN) + 0.3
activity = np.cumsum(activity / activity.sum())
while len(links) < LINKS:
    u = int(min(np.searchsorted(activity, gr_rng.random()), GN - 1))
    dice = gr_rng.random()
    if dice < 0.55 and adjacent[u]:
        w = adjacent[u][gr_rng.integers(len(adjacent[u]))]
        v = adjacent[w][gr_rng.integers(len(adjacent[w]))]
    elif dice < 0.90:
        v = int(gr_rng.choice(in_group[group[u]]))
    else:
        v = int(gr_rng.integers(GN))
    if u != v and (min(u, v), max(u, v)) not in known:
        known.add((min(u, v), max(u, v)))
        adjacent[u].append(v)
        adjacent[v].append(u)
        links.append((u, v))
links = np.array(links)
past, later = links[:40_000], links[40_000:]

def matrix(edges):
    m = sp.coo_matrix((np.ones(len(edges)), edges.T), shape=(GN, GN)).tocsr()
    return m + m.T

G0 = matrix(past)
d0 = np.asarray(G0.sum(1)).ravel()
print(f"mean degree {d0.mean():.1f}, largest {d0.max():.0f},",
      f"without any link {np.sum(d0 == 0)}")

def walk_pairs(graph, walks=10, length=20, window=4, seed=0):
    """(centre, context) pairs from random walks, as in DeepWalk."""
    r = np.random.default_rng(seed)
    deg_ = np.diff(graph.indptr)
    at = np.repeat(np.flatnonzero(deg_ > 0), walks)
    path = [at]
    for _ in range(length - 1):
        jump = (r.random(len(at)) * deg_[at]).astype(int)
        at = graph.indices[graph.indptr[at] + jump]
        path.append(at)
    path = np.array(path)
    out = [np.stack([path[:-g].ravel(), path[g:].ravel()], 1)
           for g in range(1, window + 1)]
    return np.concatenate(out)

def deepwalk(graph, dim=32, epochs=3, negatives=5, lr=0.01):
    torch.manual_seed(0)
    p = torch.tensor(walk_pairs(graph))
    deg_ = np.diff(graph.indptr) ** 0.75
    noise = torch.tensor(deg_ / deg_.sum())
    centre = torch.nn.Embedding(GN, dim)
    context = torch.nn.Embedding(GN, dim)
    torch.nn.init.normal_(centre.weight, std=0.1)
    torch.nn.init.zeros_(context.weight)
    params = [*centre.parameters(), *context.parameters()]
    opt = torch.optim.Adam(params, lr=lr)
    log = torch.nn.functional.logsigmoid
    for _ in range(epochs):
        for batch in torch.randperm(len(p)).split(20_000):
            u, v = p[batch].T
            fake = torch.multinomial(noise, len(u) * negatives, True)
            fake = fake.view(len(u), negatives)
            cu = centre(u)
            good = log((cu * context(v)).sum(1))
            bad = log(-(context(fake) @ cu[:, :, None])[:, :, 0]).sum(1)
            loss = -(good + bad).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    z = centre.weight.detach().numpy()
    return z / np.linalg.norm(z, axis=1, keepdims=True)

vectors = deepwalk(G0)
mates = [gr_rng.choice(g, 2, replace=False) for g in in_group]
same = np.mean([vectors[a] @ vectors[b] for a, b in mates])
print(f"mean cosine: same group {same:.2f},",
      f"all pairs {np.mean(vectors[:500] @ vectors[500:1000].T):.2f}")

# Which later links are found in lists of 50, near and far?
paths2 = G0 @ G0
weights = sp.diags(1 / np.log(np.maximum(d0, 2)))
aa_all = (G0 @ weights @ G0).toarray()
emb_all = vectors @ vectors.T
fresh = [(u, v) for u, v in later if d0[u] > 0 and d0[v] > 0]
def in_top50(scores, u, v):
    s = scores[u].copy()
    s[G0[u].indices] = -np.inf
    s[u] = -np.inf
    return s[v] > 0 and np.sum(s > s[v]) < 50
rows_ = []
for u, v in fresh:
    aa, em = in_top50(aa_all, u, v), in_top50(emb_all, u, v)
    rows_.append((paths2[u, v] > 0, aa, em, aa or em))
found = np.array(rows_)
for name, mask in [("two steps away", found[:, 0]), ("further away", ~found[:, 0]),
                   ("all", np.ones(len(found), bool))]:
    r = found[mask].mean(0)
    print(f"{name:14s} {mask.sum():5d} links: Adamic-Adar {r[1]:.3f},",
          f"embedding {r[2]:.3f}, either {r[3]:.3f}")
```

| Later friendships | Number | Adamic–Adar | Embedding | Either of the two |
|---|---|---|---|---|
| between people two steps apart | 6,422 | 0.381 | 0.334 | 0.486 |
| between people further apart | 1,578 | 0 | 0.099 | 0.099 |
| all | 8,000 | 0.305 | 0.288 | 0.409 |

In total, the simple rule and the learned vectors are about equally good. A person who sees only the last line of the two separate columns would say that the embedding is not worth its trouble. But the first two lines tell more. For people without a common friend, counting common friends finds nothing at all, by definition. The embedding finds a tenth of them. And even at distance two, the two lists contain different people. Together they find 41 percent (with up to 100 candidates instead of 50, so the comparison is a little generous). This is the reason why real systems use several sources: they are *complementary*, which means that each finds what the other one misses.

The disadvantage of DeepWalk is also visible in the program. The vectors stand in a table with one row per person. A person who joined after the training has no row. Such a method is called **transductive**. A method that *calculates* the vector from the person's features and friends can do it for somebody new. It is called **inductive**. Graph neural networks such as GraphSAGE and PinSage are of this kind, and we come to them below.

**Other sources.** Social products have more to go on than the graph. People can upload their contact book, and then the app knows whose telephone number or email address they have. People state schools, workplaces, groups and events. Some have been at the same place at the same time. Some have written to each other or appear in the same photo. For a new user without any friends, these are the only sources. Some of them are delicate, and we discuss this in the section on ranking.

## Dynamic graphs and leakage

### Two ways to hide a friendship

How do we find out whether a method is good? We hide some friendships, let the method predict, and compare. The question is *which* ones we hide.

The convenient way is to take today's graph and remove, say, 20 percent of the edges at random. The rest is used for calculating features and for training. This looks reasonable, and it is wrong for our purpose. Let us see it in the club. On day 12, Ana and Dan become friends. On day 14, Ana introduces Dan to Cleo, and they become friends, too. Now it is day 20, and we hide the edge between Ana and Dan in order to test our method. In the remaining graph, Ana and Dan have two common friends, Ben *and Cleo*. The method counts two and predicts the friendship with confidence. But on day 11, when the prediction would really have been made, there was only one common friend. The second one exists *because* of the friendship that we want to predict. The method has seen a consequence of the answer.

This is called **leakage**: information that is not available at the moment of the prediction gets into the features. The right way is a **temporal split**. One chooses a moment $t$, calculates all features from the graph as it was at $t$, and predicts the edges that appear *after* $t$. For this, each edge must carry the time of its beginning and, if it was deleted, of its end. Without the times of deletion there is a subtler error. If one takes today's graph and leaves out all edges that began after $t$, the friendships that existed at $t$ and ended later are missing, and one does not notice it.

The second trap is the choice of the **negative examples**, that is the pairs for which the right answer is “no friendship”. The convenient way is to draw two people at random. In a network with two billion people, two random people live in different countries and have nothing in common. To distinguish them from real friends is no achievement. The ranker in a real system never sees such pairs. It sees the candidates that the first step has delivered, most of whom have common friends with the user. So the test should use such **hard negatives**.

The program measures both effects on our growing network with the simplest possible method, the number of common friends. The measure is the **AUC**, the probability that a randomly chosen true pair gets a higher score than a randomly chosen false pair, with ties counted as one half. An AUC of 0.5 is guessing, 1 is perfect.

```python
import numpy as np
from sklearn.metrics import roc_auc_score

# One link, two ways of testing. How good does "mutual friends" look?
ev_rng = np.random.default_rng(8312)

def mutual(graph, pairs_):
    return np.asarray(graph[pairs_[:, 0]].multiply(graph[pairs_[:, 1]]).sum(1)).ravel()

def strangers(count, graph):
    """Random pairs that never become friends."""
    p = ev_rng.integers(0, GN, (3 * count, 2))
    ok = (p[:, 0] != p[:, 1]) & (np.asarray(graph[p[:, 0], p[:, 1]]).ravel() == 0)
    return p[ok][:count]

def near_strangers(people, graph, final):
    """For each person somebody two steps away who never becomes a friend."""
    out = []
    for u in people:
        two = (graph[u] @ graph).indices
        two = two[(two != u) & (np.asarray(final[u, two].todense()).ravel() == 0)]
        if len(two):
            out.append((u, ev_rng.choice(two)))
    return np.array(out)

final_graph = matrix(links)
hidden = ev_rng.permutation(len(links))[:8_000]
keep_random = np.delete(links, hidden, axis=0)
tests = {"random edges hidden": (matrix(keep_random), links[hidden]),
         "later edges hidden ": (G0, later)}
for name, (graph, positive) in tests.items():
    easy = strangers(len(positive), final_graph)
    hard = near_strangers(positive[:, 0], graph, final_graph)
    m_pos = mutual(graph, positive)
    line = []
    for neg in (easy, hard):
        s = np.r_[m_pos, mutual(graph, neg)]
        y = np.r_[np.ones(len(positive)), np.zeros(len(neg))]
        line.append(roc_auc_score(y, s))
    print(f"{name}: mean mutual friends of a true pair {m_pos.mean():.2f},",
          f"AUC easy negatives {line[0]:.3f}, hard negatives {line[1]:.3f}")
```

| What was hidden | Common friends of a true pair, on average | AUC with random strangers | AUC with friends of friends as negatives |
|---|---|---|---|
| random edges | 3.17 | 0.904 | 0.697 |
| the latest edges | 2.29 | 0.857 | 0.568 |

The same method on the same network gets 0.90 or 0.57, depending on how it is tested. With hidden random edges, true pairs have 3.17 common friends, with later edges only 2.29. One reason is the leak that we have just seen. (Early and late friendships may differ in other ways, too. How much each reason contributes cannot be read from this comparison alone.) The larger difference comes from the negatives. Among people who already have common friends, the bare number says almost nothing more. An impressive number in a report is worthless as long as one does not know these two choices.

This is not only a problem of small examples. A study from 2023 compared graph neural networks for link prediction under equal conditions. Its authors list unrealistic easy negatives as one of three common flaws and propose a test with hard ones. For graphs that change over time, another study showed that a method that simply *remembers* which edges occurred before is surprisingly strong when the negatives are easy.

### Which number should one report?

The AUC compares pairs with each other. The user sees a list. So the measures of ranking from Chapter 78 fit better. **Recall@$`k`$**, also called Hits@$`k`$, is the share of real later friends who appear among the first $k$ candidates. The **mean reciprocal rank** (MRR) takes, for each true friend, one divided by the place in the list, and averages. If the true friends stand at the places 1, 4 and 20, the MRR is $(1+0.25+0.05)/3=0.43$, and the recall@5 is $2/3$. For the first step one uses recall with a large $k$, for the ranker a measure of the first places.

One should also know who is being averaged. If one averages over friendships, active people count more, because they have more friendships. If one averages over people, everybody counts equally. And one should always report new users separately. For them there is no friendship to count, and a good total number can hide that nothing works for the people who need suggestions most.

### Practice with graph edges that change over time

A link predictor scores pairs of users at midnight on Monday and predicts which pairs will connect by the end of Sunday. A friendship formed on Wednesday can supply a positive label. But the Monday model could only see the Monday graph. If the edge from Wednesday is used to count common friends for Monday, the future has leaked. So both the training features and the test features are built from the snapshot that existed when the score was calculated. And a pair may be called negative only when the time window has closed, here on Sunday night. On Thursday, “not yet connected” is not a “no”.

Users without any history in the graph at the time of scoring get a separate result. For them one first decides which features outside the graph are available, for example the language or the invited contact, and then compares with a simple model that uses only those.

The same care is needed inside a model that reads neighbours. Suppose that one vertex has 10,000 neighbours and another has 10, and that we read a uniform sample of at most 20. Then 20 are read for the first and all 10 for the second. If the sampled neighbours are chosen uniformly and without repetition, their average is an unbiased estimate of the average over all neighbours of this node, that is, right on average over many samples. If we need the *sum* instead, we must multiply the sample average by the full number of neighbours, 10,000 and not 20. After a nonlinear function the result need not be unbiased any more, even if the average was. We calculate an example below.

And the work must be measured where it happens. Besides the total number of edges read, one reports the requests per machine and the load of the busiest machine. If all sampled neighbours lie on the same machine, the service can be slow although the total work is small.

### Reading the neighbours as they were

For training, each example has its own moment. For an example of March 3, only friendships from before March 3 may be read, for another one those from before June 7. To store a complete copy of the graph for each day would be expensive. There is a simple trick. In the CSR lists, sort the neighbours of each person by the *time* of the friendship and store the times in a second list. Then the friends before the time $t$ are always the first part of the list. The end of this part is found by binary search, in $\log_2d$ steps, and from the part one draws as many neighbours as needed.

```python
import time
import numpy as np

# Neighbours as they were at time t: scan the list, or sort once and search.
ts_rng = np.random.default_rng(8313)
hub_neighbours = ts_rng.integers(0, 10**8, 40_000)
hub_times = np.sort(ts_rng.random(40_000))

def sample_by_scan(t, k):
    valid = np.flatnonzero(hub_times < t)
    return hub_neighbours[valid[ts_rng.integers(0, len(valid), k)]]

def sample_by_search(t, k):
    end = np.searchsorted(hub_times, t)
    return hub_neighbours[ts_rng.integers(0, end, k)]

for f in (sample_by_scan, sample_by_search):
    begin = time.perf_counter()
    for t in np.linspace(0.1, 0.9, 2_000):
        f(t, 30)
    print(f.__name__, f"{(time.perf_counter() - begin) / 2_000 * 1e6:.0f} us per call")
day = {frozenset((a, b)): d for a, b, d in CLUB}
print("Ana before day 10:", sorted(q for q in friends["Ana"]
                                   if day[frozenset(("Ana", q))] < 10))
```

For a hub with 40,000 friends, the program compares this with the obvious method, which looks at all times and selects the valid ones. On our machine a call took about 13 microseconds with the full scan and about 4 with the search. (The exact times differ from run to run. A part of the 4 microseconds is Python's own overhead, so in a compiled program the ratio would look different.) Before day 10, Ana's friends are Ben and Cleo. Eva comes later.

This is exactly the method that engineers of the social network VK published in 2026 for a friendship graph with 194 million users and 28 billion edges. They also measured what happens if one forgets the time. A model that was allowed to read later friendships during training was worse by 0.037 in AUC in the test. The leak does not only make the report look better. It teaches the model to rely on signals that will be missing in the real system. The authors use one more precaution. They ignore all edges from the last 30 minutes before the example, because in the running system the newest friendships arrive with a delay.

### Labels of neighbours

Graphs also create **label leakage through neighbours**. In fraud detection, “how many of the accounts that share this telephone are known to be fraudulent?” is a powerful feature. But “known” has a date. An account that was identified as fraudulent in April was still an ordinary account in March. A March example may count only the labels that existed in March (Chapter 81). The same holds for communities, embeddings and any other quantity that was calculated from the whole graph: a DeepWalk vector trained on the graph of June contains the friendships of June.

### Models that remember events

In some networks the edges are not lasting states but events: a message, a payment, a visit. Then their order and rhythm carry information. **Temporal graph networks** treat the graph as a stream of events with times. Each node has a *memory*, a vector that is updated whenever the node takes part in an event, a little like the hidden state of a recurrent network. When a prediction is needed, the model combines the memory with recent neighbours and the time that has passed since the last event. The memory at the time of an event must of course be read *before* the event is used to update it. Otherwise the model sees the answer. In practice, one predicts a small batch of events first and updates the memories afterwards.

## Ranking social recommendations

### A suggestion has two sides

Friend suggestions are **two-sided**: they concern the person who sees them and the person who is suggested. The first step has delivered some hundreds of candidates for Ana. The **ranker** now puts them in order. What should it predict?

The obvious answer is the probability that Ana sends a request. It is easy to measure, and there are many examples. But a request alone helps nobody. The other person must accept it. And the friendship should be **meaningful**, that is, the two should later have something to do with each other. A request that is ignored is a small disappointment for Ana and an annoyance for the recipient. So there is a chain of events: the suggestion is shown, a request is sent, it is accepted, the two later interact. We predict each step, given the one before:

```math
V(u,v)=P(\text{request})\cdot\Bigl[P(\text{accept}\mid\text{request})\cdot P(\text{talk}\mid\text{accepted})\cdot g-\bigl(1-P(\text{accept}\mid\text{request})\bigr)\cdot c\Bigr].
```

Here $g$ is the value of a friendship in which people really talk to each other, and $c$ is the cost of an unwanted request. Both are measured in the same unit, for example in “good friendships”. The formula simply says: with a certain probability a request is sent. Then either it is accepted, and with some probability something good results, or it is not, and it costs.

Take two candidates for Ana and set $g=1$ and $c=0.2$. For Dan, let the probabilities be 0.08 for a request, 0.8 for acceptance, and 0.5 for later contact. His value is $0.08\cdot(0.8\cdot0.5-0.2\cdot0.2)=0.08\cdot0.36=0.029$. The second candidate is a famous runner. Ana would send a request with probability 0.20, but the runner accepts only 10 percent. The value is $0.20\cdot(0.1\cdot0.5-0.9\cdot0.2)=0.20\cdot(-0.13)=-0.026$. A model that predicts only requests puts the famous person first. In truth it would be better to show an empty place. From which acceptance rate $a$ on is a suggestion worth anything? Set the bracket to zero: $a\cdot0.5=(1-a)\cdot0.2$, so $a=0.2/0.7=0.29$. Below 29 percent acceptance, the suggestion does harm, whatever the probability of a request.

Multiplying the three probabilities requires that each is meant *given* the step before, and that each is a true probability and not only a score that sorts correctly. Chapter 80 explains the same chain for ads, with the same mistakes.

The simulation shows what the choice of the goal does to a whole population. Each of 5,000 people gets 30 candidates, five of whom are shown. Some people are famous: many want to be their friends, and they rarely accept. All numbers are invented. Only the comparison matters.

```python
import numpy as np

# Four ways to rank 30 candidates for each of 5,000 senders; 5 are shown.
rk_rng = np.random.default_rng(8320)
SENDERS, SLOTS = 5_000, 5
fame = rk_rng.pareto(1.5, SENDERS) + 1
who = rk_rng.choice(SENDERS, (SENDERS, 30), p=fame / fame.sum())
closeness = rk_rng.normal(size=who.shape)
sigmoid = lambda x: 1 / (1 + np.exp(-x))
p_request = sigmoid(-2.0 + 0.8 * closeness + 0.5 * np.log(fame[who]))
p_accept = sigmoid(0.3 + 1.0 * closeness - 0.8 * np.log(fame[who]))
p_talk = sigmoid(-0.5 + 1.0 * closeness)
VALUE, ANNOYANCE = 1.0, 0.2
value = p_request * (p_accept * p_talk * VALUE - (1 - p_accept) * ANNOYANCE)

def outcome(name, score, cap=None):
    load = np.zeros(SENDERS)
    chosen = np.zeros(who.shape, bool)
    for s in rk_rng.permutation(SENDERS):
        for c in np.argsort(-score[s]):
            if chosen[s].sum() == SLOTS or score[s, c] <= 0:
                break
            if cap is None or load[who[s, c]] + p_request[s, c] <= cap:
                chosen[s, c] = True
                load[who[s, c]] += p_request[s, c]
    sent = p_request[chosen].sum()
    friends_ = (p_request * p_accept)[chosen].sum()
    talk = (p_request * p_accept * p_talk)[chosen].sum()
    print(f"{name:17s} requests {sent:5.0f}, accepted {friends_:5.0f},",
          f"talking {talk:5.0f}, unwanted {sent - friends_:5.0f},",
          f"most for one person {load.max():4.0f}")

outcome("request only", p_request)
outcome("request x accept", p_request * p_accept)
outcome("value of outcome", value)
outcome("value, cap of 5", value, cap=5)
```

| Order by | Requests | Accepted | Lead to contact | Unwanted | Most requests to one person |
|---|---|---|---|---|---|
| probability of a request | 16,186 | 3,438 | 2,578 | 12,749 | 2,839 |
| request and acceptance | 10,875 | 6,726 | 4,928 | 4,150 | 37 |
| value | 10,078 | 6,657 | 4,848 | 3,421 | 20 |
| value, at most 5 requests per person | 9,205 | 6,268 | 4,470 | 2,937 | 5 |

The first line would win every contest for “requests sent”. It produces the most requests by far, and the fewest friendships. One single person receives about 2,800 requests. With acceptance in the score, the requests fall by a third and the friendships double. The full value costs very few friendships and saves another 700 unwanted requests. The last line sets a limit for each recipient. This limit is a rule and not a prediction. It costs 6 percent of the friendships, and nobody receives more than five expected requests.

### Features

What does the ranker get to see? First there are measures from the graph: common friends, Adamic–Adar, the PageRank score, the number of common groups. It matters how *strong* the connecting friendships are. A path through Ana's best friend, with whom she writes daily, is worth more than one through an old classmate. A common way to measure strength adds up the contacts between two people, each one fading with its age: $s=\sum_ie^{-a_i/\tau}$, where $a_i$ is the age of contact number $i$ in days and $\tau$ sets how fast it fades. With $\tau=30$, contacts 0, 30 and 60 days ago count $1+0.37+0.14=1.50$.

Then there is the comparison of the two profiles: place, age group, language, school. There is the history between the two: has Ana looked at Dan's profile, are both in the same photo? There is the candidate alone: how many requests did this person receive recently, and which share did they accept? And there is the *newness* of the connecting edge. If Ana's friend has started at a new company last week, that friend's new contacts may be interesting to Ana now, but not in a year. Finally the vectors from DeepWalk or from a graph neural network enter, usually as the inner product or cosine of the two people's vectors.

The model itself is usually a gradient-boosted tree model or a neural network with several outputs, one for each step of the chain, as in Chapter 78. In the VK system mentioned above, too, the graph neural network does not decide alone. Its score is one feature of a gradient-boosted ranker.

### Where the labels come from

The training examples are suggestions that were shown in the past, together with what happened. This brings the known problems of such data. People click more often on what stands at the top, whether it is good or not. And we know nothing about candidates who were never shown (Chapter 72). To correct this one needs a small share of deliberately varied lists with recorded probabilities.

Acceptance needs patience. Some people answer a request after ten days. If one builds the table of examples after two days, these look like rejections. So one waits until the window is closed, or one models the delay.

Friendship data have one more peculiarity: the graph is changed by the recommender itself. We suggest people with many common friends. Some of them become friends. This creates new triangles, and in the next training the number of common friends looks even more important. The following simulation lets this happen. It starts with the past of our growing network. 8,000 times, a person receives one suggestion and accepts it.

```python
import numpy as np
from collections import Counter

# The recommender changes the graph from which it learns.
def grow(rule, steps=8_000, seed=8321):
    r = np.random.default_rng(seed)
    adj_ = [set(G0[u].indices.tolist()) for u in range(GN)]
    lists = [G0[u].indices.tolist() for u in range(GN)]
    ends = []
    for u in r.integers(0, GN, steps):
        score = Counter()
        for w in lists[u]:
            gain = {"mutual": 1, "allocation": 1 / len(lists[w]), "random": 1}[rule]
            for v in lists[w]:
                if v != u and v not in adj_[u]:
                    score[v] += gain
        if not score:
            continue
        if rule == "random":
            v = int(r.choice(list(score)))
        else:
            v = max(score, key=score.get)
        adj_[u].add(v)
        adj_[v].add(int(u))
        lists[u].append(v)
        lists[v].append(int(u))
        ends.append((u, v))
    ends = np.array(ends)
    famous = d0 >= np.quantile(d0, 0.99)
    return famous[ends[:, 1]].mean(), (group[ends[:, 0]] == group[ends[:, 1]]).mean()

top = d0 >= np.quantile(d0, 0.99)
print(f"the top 1% hold {d0[top].sum() / d0.sum():.2f} of all link ends today")
for rule in ("mutual", "allocation", "random"):
    f, g = grow(rule)
    print(f"accepting the best by {rule:10s}: {f:.2f} of new links go to the top 1%,",
          f"{g:.2f} stay in the group")
base_f = (top[later[:, 0]] | top[later[:, 1]]).mean()
print(f"without a recommender: {base_f:.2f} touch the top 1%,",
      f"{(group[later[:, 0]] == group[later[:, 1]]).mean():.2f} stay in the group")
```

| Rule for the suggestion | New friendships with a member of the top 1% | New friendships inside the own group |
|---|---|---|
| most common friends | 40% | 68% |
| resource allocation | 25% | 80% |
| random friend of a friend | 4% | 17% |
| no recommender (the later friendships) | 15% (counted at both ends) | 47% |

The top one percent of the people hold 8 percent of all friendship ends at the beginning. The rule “most common friends” gives them 40 percent of the new friendships. This is understandable: a hub has common friends with almost everybody. The rich get richer. The rule that discounts hubs gives the top less, 25 percent, but it keeps people even more strongly in their own group. A random friend of a friend brings people out of their group, but in reality most of these suggestions would probably not be accepted.

So a rule has effects on the shape of the network that no test of single suggestions shows. One should measure them: how the new friendships are distributed over the people, which share crosses group borders, how many people receive no suggestions at all. Whether such crossing is worth something can even be tested. In experiments at LinkedIn with more than 20 million people over five years, the suggestion algorithm was varied so that people received different shares of weak ties. The authors found that moderately weak ties, measured by the number of common friends, led to more job changes than strong ones. The suggestion with the most common friends was not the most useful one for this purpose.

### Privacy

A friend suggestion says something about both people, and sometimes it says too much. Imagine that two patients of the same therapist have the therapist's number in their phones. The app suggests them to each other. Nobody has published anything, and still a secret is out. Or somebody uploads a contact book. The app now knows the telephone number of a person who never uploaded anything and never agreed to anything. If this person then sees the uploader as a suggestion, the app has revealed that the uploader has the number.

Some rules follow from this. Certain sources are not used at all, or only if both sides have agreed, for example places such as clinics. People can decide whether they may be suggested. A block works immediately, everywhere and in both directions. An explanation such as “you both know Eva” is shown only if both could see their friendship with Eva anyway. And one should ask of every new source not only “does it increase the number of friendships?” but “what does a surprised person learn from this suggestion?”

One more point is often missed. Embeddings keep what the graph contained. Even if a friendship is deleted, a vector calculated last week still contains it. And vectors can reveal friendships. Researchers have shown that one can often infer from the outputs of a graph neural network whether two nodes were connected in the training graph. So vectors of people are personal data. They are protected, given out sparingly, and recalculated after deletions.

## Graph neural networks at scale

### What one layer calculates

Up to now we have used either the connections (common friends, walks) or the features of a person. A **graph neural network**, short GNN, combines both. Its idea is simple. Every person has a list of numbers. In one step, a **layer**, every person looks at the numbers of their friends, averages them, and combines the average with their own numbers. After the first layer, each person's numbers contain something about the friends. After the second, they contain something about the friends' friends, because the friends have already listened to theirs. This exchange is called **message passing**. Chapter 49 treats its mathematics, the main architectures and their limits.

We calculate it for the club. Each member has one feature $h^{(0)}$: 1 if they like to run on Sundays, and 0 if not. The Sunday runners are Ana, Cleo, Eva and Hana. Our layer is as simple as possible: half of the own value plus half of the average over the friends,

```math
h_u^{(l+1)}=\frac12\thinspace h_u^{(l)}+\frac12\cdot\frac1{d_u}\sum_{w\in N(u)}h_w^{(l)} .
```

Ana's friends have the values 0 (Ben), 1 (Cleo) and 1 (Eva), so her new value is $0.5\cdot1+0.5\cdot\frac23=0.833$. For everybody:

| Layer | Ana | Ben | Cleo | Dan | Eva | Finn | Gus | Hana |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 0 | 1 | 0 | 1 | 0 | 0 | 1 |
| 1 | 0.833 | 0.333 | 0.833 | 0 | 0.800 | 0.250 | 0.333 | 0.750 |
| 2 | 0.744 | 0.444 | 0.744 | 0.167 | 0.700 | 0.408 | 0.467 | 0.658 |

Look at Dan. He is no Sunday runner, and his only friend Ben is none either. After one layer his value is still 0. After two layers it is $0.5\cdot0+0.5\cdot0.333=0.167$, because Ben has meanwhile heard from Ana and Cleo. Information has travelled two steps. Look also at how the numbers approach each other. With many layers of this kind, everybody would end up with nearly the same value. This is called *over-smoothing*, and it is one reason why networks on social graphs usually have only two or three layers.

In a real network, the feature is a vector of some hundred numbers, and the two factors $\frac12$ are replaced by learned matrices. A frequent form, the one of **GraphSAGE**, is

```math
h_u^{(l+1)}=\sigma\Bigl(W^{(l)}\bigl[\thinspace h_u^{(l)}\thinspace,\thinspace\frac1{d_u}\sum_{w\in N(u)}h_w^{(l)}\bigr]\Bigr),
```

where the square bracket means that the two vectors are written one below the other, $W^{(l)}$ is a matrix that is learned, and $\sigma$ is a simple nonlinear function such as “replace negative numbers by zero”. The same matrices are used for all people. So the model has no private numbers for Ana. It has a rule for *calculating* her vector from features and friends. This is why it can handle people who were not there during training. It is inductive, in the word introduced above.

### What a network of this kind cannot see

Before we make it large, one limit is important for friend suggestions. A GNN calculates one vector for each *person*, and the score of a pair is made from the two vectors, for example by their inner product. Think of six people who sit in a circle, each a friend of the left and the right neighbour, all without features. Every person sees exactly the same: two friends, each with two friends. So all six get the same vector, however many layers there are. Then all pairs get the same score. But the person two places away has a common friend with me, and the one opposite has none. The network cannot count common friends, although this was our best simple signal.

There are two remedies. The simple one is to give the ranker the pair features directly: common friends, Adamic–Adar, PageRank, next to the vectors. The other is to build the network for the *pair*. The method SEAL cuts out the neighbourhood around the two people, marks for each node how far it is from both of them, and lets a GNN look at this small marked graph. This is accurate and expensive, since it must be repeated for each pair. A newer method called BUDDY calculates in advance sketches like the MinHash that we have seen, and gets similar information cheaply. Its authors begin with the observation that many GNNs do worse than simple rules in link prediction, and they give the inability to count triangles as one reason.

### The neighbourhood explosion

To calculate the vector of one person with two layers, one needs the friends and their friends. With $L$ layers, the whole neighbourhood up to distance $L$. For a mean degree of 200, two layers already need up to 40,000 people, and by our calculation for friends of friends it is really more, because of the hubs. This is the **neighbourhood explosion**.

The answer for training is **sampling**. GraphSAGE reads only a fixed number of friends, say 25 for the person itself and 10 for each of these. Then at most $1+25+25\cdot10=276$ people are involved, whether somebody has 30 friends or 30 million. A group of 1,024 examples that are processed together, a **batch**, touches at most $1024\cdot276=282{,}624$ people. If each has a feature vector of 128 numbers with 4 bytes, these are 145 megabytes per batch. With ten batches per second, 1.45 gigabytes per second must be collected from many places in memory or from other machines. In such a system the graphics processor often waits. Finding and transporting the neighbours is the bottleneck, and not the multiplication of matrices.

Other methods choose differently. **PinSage**, built for Pinterest, sends short random walks from a node and takes those neighbours that are visited most often, with the number of visits as weights. So it does not take *any* neighbours but the important ones. The authors trained it on a graph with 3 billion nodes and 18 billion edges. **Cluster-GCN** first cuts the graph into groups that hold together, and in each step it trains on some of the groups, as if the rest did not exist. Neighbours are then reused within the batch, but the edges between groups are lost for the moment. **GraphSAINT** samples whole small subgraphs and corrects by weights for the fact that some nodes and edges are sampled more often than others.

### Sample a message average without changing its target

This correction deserves a closer look, because it is often done wrong. A graph layer averages the messages from a node's four neighbours. Three neighbours send 2, 4 and 6. A fourth one, a hub, sends 20. The full average is $(2+4+6+20)/4=8$. To save time, we want to read only two of the four. We always keep the hub, because its data lie ready in our cache, and choose one of the other three at random. If we simply average the two messages, the expected result is $(20+(2+4+6)/3)/2=(20+4)/2=12$. This is not 8. The hub now has half of the weight instead of a quarter.

The repair comes from the theory of surveys. Weight each message by one divided by the probability with which it is included in the sample. The hub is always included, so its weight is 1. Each of the others is included with probability $1/3$, so whichever appears counts three times. Why is this right? The neighbour with the message 2 contributes $3\cdot2=6$ with probability $1/3$ and nothing otherwise, on average $\frac13\cdot6=2$. The same calculation gives 4 and 6 for the other two. So the weighted *sum* is right on average, and we divide it by the known number of neighbours, 4. The three possible results are $(20+6)/4=6.5$, $(20+12)/4=8$ and $(20+18)/4=9.5$. Their average is 8.

```python
from fractions import Fraction

possible = [Fraction(20 + 3 * sampled, 4) for sampled in (2, 4, 6)]
assert sum(possible) / len(possible) == 8
assert sum(Fraction(20 + sampled, 2) for sampled in (2, 4, 6)) / 3 == 12
```

The first line of the check is the corrected estimate, the second one the wrong value 12.

Compare this with drawing two of the four neighbours uniformly. That is unbiased without any weights, but the results scatter much more. The four messages have the variance $\frac14(36+16+4+144)=50$ around 8. For $k$ draws without repetition from $d$ values the variance of the average is $\frac{50}{k}\cdot\frac{d-k}{d-1}$, here $\frac{50}2\cdot\frac23=16.7$. The three values 6.5, 8 and 9.5 have a variance of only $\frac13(2.25+0+2.25)=1.5$. Reading the large contribution always and sampling only the small ones is a good idea, if the weights are right.

Two warnings remain. The correction makes the *average* right before the nonlinear function. If a function such as “replace negative numbers by zero” follows, the expected value of the result can still be wrong. This can be seen with the two estimates $-1$ and $+1$, whose average is 0. After the function they are 0 and 1, with the average 0.5. And if the hub is needed in nearly every sample, its features can be copied to every machine or kept in a cache, which removes many repeated reads over the network. This changes where the message comes from. It must not change how much the message counts.

### A small GraphSAGE from scratch

The next program puts everything together, with nothing but matrix operations. It uses the network with 4,000 people from above. Each person has a **profile** of 16 numbers, a noisy version of the typical profile of their group. The order in time is respected twice. Messages travel over the first 36,000 friendships only. The next 4,000 are the training examples. The last 8,000 are the test, and for the test the messages travel over all 40,000 of the past.

Why may a training example not also be used for messages? If Ana and Dan are to be predicted, and at the same time Ana's vector is calculated with Dan's message, the network learns a trick: “pairs whose vectors contain each other are friends”. In the test, where the friendship does not exist yet, the trick does not work. The separation in time prevents it. If one does not separate, one must at least remove the example's own edge from the messages.

The loss is the one of two-tower models from Chapter 78. In a batch of 256 friendships, the score of each person with the true partner should be larger than with the 255 partners of the others. The function `forward` samples ten friends for each of the two layers. The function `everybody` calculates the exact result for all people, first the entire layer 1, then the entire layer 2.

```python
import numpy as np
import torch
from torch import nn

# GraphSAGE with sampled neighbours on the growing network, without a library.
torch.manual_seed(8314)
sg = torch.Generator().manual_seed(8314)
centres = np.random.default_rng(8314).normal(size=(GROUPS, 16))
profile = centres[group] + np.random.default_rng(8315).normal(size=(GN, 16)) * 1.5
profile = torch.tensor(profile, dtype=torch.float32)

def sample_neighbours(graph, nodes, k):
    """k neighbours of each node, drawn with replacement; a loner gets itself."""
    ptr = torch.tensor(graph.indptr, dtype=torch.long)
    idx = torch.tensor(graph.indices, dtype=torch.long)
    size = ptr[nodes + 1] - ptr[nodes]
    pick = torch.rand(len(nodes), k, generator=sg) * size[:, None]
    pos = (ptr[nodes][:, None] + pick.long()).clamp(max=len(idx) - 1)
    return torch.where(size[:, None] > 0, idx[pos], nodes[:, None])

class Sage(nn.Module):
    def __init__(self, d=16, hidden=64, out=32):
        super().__init__()
        self.first = nn.Linear(2 * d, hidden)
        self.second = nn.Linear(2 * hidden, out)

    def layer1(self, own, mean):
        return torch.relu(self.first(torch.cat([own, mean], -1)))

    def layer2(self, own, mean):
        return nn.functional.normalize(self.second(torch.cat([own, mean], -1)), dim=-1)

    def forward(self, graph, nodes, k1=10, k2=10):
        """The target needs k1 friends, and everybody needs k2 friends."""
        near = sample_neighbours(graph, nodes, k1)
        everyone = torch.cat([nodes[:, None], near], 1)
        far = sample_neighbours(graph, everyone.reshape(-1), k2)
        h0 = profile
        h1 = self.layer1(h0[everyone], h0[far].mean(1).view(*everyone.shape, -1))
        return self.layer2(h1[:, 0], h1[:, 1:].mean(1))

    @torch.no_grad()
    def everybody(self, graph):
        """Exact result for all nodes, one layer at a time."""
        g = graph.tocoo()
        size = torch.tensor(np.diff(graph.indptr)).clamp(min=1)[:, None]
        a, b = torch.tensor(g.row).long(), torch.tensor(g.col).long()
        mean = lambda h: torch.zeros(GN, h.shape[1]).index_add_(0, a, h[b]) / size
        h1 = self.layer1(profile, mean(profile))
        return self.layer2(h1, mean(h1))

def recall50(z, graph, edges):
    """How often is the true partner among the 50 nearest non-friends?"""
    z = z.numpy()
    hits = []
    for u, v in edges:
        s = z @ z[u]
        s[graph[u].indices] = -np.inf
        s[u] = -np.inf
        hits.append(np.sum(s > s[v]) < 50)
    return np.mean(hits)

# Messages travel over the first 36,000 links; the next 4,000 are the labels.
message, label = matrix(past[:36_000]), torch.tensor(past[36_000:])

def train(model, embed, epochs=30):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        for b in torch.randperm(len(label), generator=sg).split(256):
            u, v = label[b].T
            score = embed(u) @ embed(v).T / 0.1
            loss = nn.functional.cross_entropy(score, torch.arange(len(u)))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model

sage = Sage()
train(sage, lambda nodes: sage(message, nodes))
mlp = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 32))
train(mlp, lambda nodes: nn.functional.normalize(mlp(profile[nodes]), dim=-1))
z_sage = sage.everybody(G0)
with torch.no_grad():
    z_mlp = nn.functional.normalize(mlp(profile), dim=-1)
    z_10 = sage(G0, torch.arange(GN))
rows_ = [("profile only", z_mlp), ("DeepWalk", torch.tensor(vectors)),
         ("GraphSAGE, 10 x 10 sampled", z_10), ("GraphSAGE, all friends", z_sage),
         ("... with the future inside", sage.everybody(matrix(links)))]
for name, z in rows_:
    print(f"{name:27s} recall@50 of later links {recall50(z, G0, fresh):.3f}")
print(f"cosine of sampled and exact vectors {(z_10 * z_sage).sum(1).mean():.3f}")
```

| Method | Later friends found among 50 candidates |
|---|---|
| neural network on the profile, without the graph | 0.064 |
| DeepWalk, without the profile | 0.288 |
| GraphSAGE, 10 friends sampled per layer | 0.254 |
| GraphSAGE, all friends | 0.290 |
| the same, with the test friendships already in the graph | 0.336 |
| Adamic–Adar (from the earlier program) | 0.305 |

The profile alone is weak here. The graph multiplies its use. Between sampling and reading all friends lies a visible difference. The vectors agree well, with a cosine of 0.958, but the noise of sampling costs an eighth of the recall. So one can train with samples and still calculate the final vectors with all friends, or with more of them. The line before the last shows the leak once more. If the later friendships are already in the graph when the vectors are calculated, the same model seems to find 34 percent. This number means nothing.

And then the last line, which should make us modest. A sum over common friends, without any training, finds more than the neural network. On this network we created most friendships by closing triangles, so this is not surprising. But the same is frequently reported for real data. So the simple rule always belongs in the comparison. What the GNN offers is not a victory over the rule but something else, which we test now.

### What the network learns from: negatives and types of edges

In the program, the false partners of a person are the true partners of the other people in the batch. This is cheap, because their vectors are calculated anyway. But it has a side effect. A person with many friends occurs in many batches, thus often as a false partner, and the network learns to push popular people away. If the share of person $v$ among the training examples is $q_v$, one subtracts $\log q_v$ from the score of $v$ during training. During training, this lowers the score of a person who appears ten times as often as another by $\ln10=2.3$ units relative to the other. So the network no longer needs to push the vector of the popular person away by itself. In operation one uses the score without the correction. Chapter 78 explains the same correction for items.

The second question is how hard the negatives should be. Partners from the batch are mostly strangers. In operation, the ranker must distinguish between people who all have common friends. So one mixes in some harder negatives, for example friends of friends who did not become friends. PinSage increased the share of such examples in the course of the training. But the harder a negative is, the more probable it is that it is no negative at all. The two may know each other and simply not be connected yet. If all negatives are of this kind, the network learns that common friends are a bad sign. Suggestions that were shown and expressly dismissed are better evidence than missing edges.

Third, real graphs have several types of edges. A message says something different from a common group. In a **heterogeneous** GNN each type $r$ has its own matrix $W_r$. For each type one averages separately, multiplies by the matrix of this type, and adds up the results:

```math
h_u'=\sigma\Bigl(W_0h_u+\sum_rW_r\thinspace\frac1{|N_r(u)|}\sum_{w\in N_r(u)}h_w\Bigr),
```

where $N_r(u)$ are the neighbours over edges of type $r$, and $W_0$ is the matrix for the own values. With 50 types there are 50 matrices, and rare types have too little data for their own. Then similar types share a matrix. One can also let the network calculate how much each single neighbour counts, from the two vectors. This is **attention**, which Chapter 49 explains.

### New people

A person has joined a minute ago, with a short profile and perhaps one or two first friends. There is no vector in any table. We calculate one with the trained network from the profile and the first friends, and look at whom it would suggest. The program counts how many of the 50 suggestions belong to the right group of the new person.

```python
import torch

# A person who joined a minute ago: no vector in any table, but a few friends.
@torch.no_grad()
def newcomer(first_friends, own_profile):
    """The same two layers, computed for one new node from its neighbours."""
    g = G0.tocoo()
    size = torch.tensor(np.diff(G0.indptr)).clamp(min=1)[:, None]
    a, b = torch.tensor(g.row).long(), torch.tensor(g.col).long()
    around = torch.zeros(GN, 16).index_add_(0, a, profile[b]) / size
    h1_old = sage.layer1(profile, around)
    if len(first_friends) == 0:
        h1_new = sage.layer1(own_profile, own_profile)
        return sage.layer2(h1_new, h1_new)
    h1_new = sage.layer1(own_profile, profile[first_friends].mean(0))
    return sage.layer2(h1_new, h1_old[first_friends].mean(0))

nc_rng = np.random.default_rng(8316)
for n_friends in (0, 1, 3, 10):
    share = []
    for _ in range(300):
        g_new = nc_rng.integers(GROUPS)
        own = centres[g_new] + 1.5 * nc_rng.normal(size=16)
        first = nc_rng.choice(in_group[g_new], n_friends, replace=False)
        z = newcomer(torch.tensor(first).long(), torch.tensor(own).float())
        score = z_sage @ z
        score[first] = -np.inf
        share.append((group[score.topk(50).indices.numpy()] == g_new).mean())
    print(f"{n_friends:2d} friends: {np.mean(share):.2f} of 50 suggestions",
          "are from the right group")
```

| First friends of the new person | Suggestions from the right group |
|---|---|
| 0 | 40% |
| 1 | 84% |
| 3 | 97% |
| 10 | 99% |

Without friends, only the noisy profile speaks, and 40 percent is already much better than chance, which is $1/40$. The first friend doubles it. This is the practical value of inductive models, and it explains why apps ask new users so insistently to connect with one person they know. For people with a long history, the counting rules are hard to beat. For new people they have nothing to count.

### Training on many machines

**Training infrastructure.** Many real graphs with their features do not fit into one machine. The usual division of labour looks like this. The graph is distributed over several machines (the next section explains how). The features of the nodes are stored in a distributed store, sometimes on the same machines. **Sampling workers**, ordinary processors with much memory, take the examples of a batch, collect the neighbours and their features, and build a small graph. Accelerators, that is graphics processors, receive the finished batches and train. Because the two kinds of work need different machines in different numbers, they are separated by a queue. If the queue is empty, one needs more samplers. If it is full, more accelerators.

Some networks also learn a private vector for each user as an additional input. For 200 million users with 256 numbers of 4 bytes each, this table has 205 gigabytes. It can be distributed over many machines like the tables in Chapter 75. The VK system mentioned above took another way. It calculates three different hash values from each user's number and uses them as positions in one much smaller table with about two million rows. The three vectors found there are combined. Two different users can meet at one of the three positions, but hardly at all three. If the table has $B$ rows, the probability is $1/B$ for one position and $1/B^3$ for all. According to the authors, 2 gigabytes gave the same quality as the full table of 203.

It is also worth asking whether many machines are needed at all. The same system keeps the entire graph, 28 billion entries with their times, in the main memory of a single computer. We can check this with the formula for CSR: $28\cdot10^9\cdot(4+4)$ bytes are 224 gigabytes.

### Calculating the vectors for everybody

**Inference**, the use of the trained model, is usually done **offline** for all people together, for example once per day. Then there is a much better way than going from person to person. If we calculate Ana's vector alone, we need the first-layer vectors of Ben, Cleo and Eva. For Dan's vector we need Ben's again, for Finn's we need Eva's again. The same intermediate results are calculated over and over.

Instead we calculate the first layer for *everybody* and store it. Then we calculate the second layer for everybody from the stored values. Each layer reads each friendship once in each direction. Count the messages in the club. Layer by layer, it is 22 messages per layer, in total 44. Person by person, the vector of $u$ needs $d_u$ messages in the second layer, and before it the first-layer vectors of $u$ itself ($d_u$ messages) and of each friend $w$ ($d_w$ messages). Summed over all people, this is $22+22+\sum_wd_w^2=22+22+70=114$. In the Facebook graph of 2011, with a mean degree of 190 and 635 friends at the end of a random friendship, one person would need more than $190\cdot635\approx120{,}000$ messages, against $2\cdot190=380$ per person for the layered way. That is a factor of about 320.

The price is **staleness**: the vectors describe the graph as it was at the time of the calculation. If a new friendship arises, whose vectors change? With one layer, only those of the two people. With two layers, also those of all their friends. When Ana and Dan become friends, these are Ana, Dan, Ben, Cleo and Eva, five of eight people. With 300 friends each, about 600 vectors change for each new friendship. With 300 million new friendships per day, this would be $1.8\cdot10^{11}$ changes for two billion people. So nobody follows every change. One recalculates at fixed times, and one calculates fresh vectors on request only where it matters most.

This **online inference** for a single person means: fetch a sample of the friends and their stored first-layer vectors, and apply the second layer. For two layers with 25 and 10 neighbours, up to 276 feature vectors must be fetched within some tens of milliseconds, in two rounds that wait for each other. If the first-layer vectors of all people are stored, one round with 25 fetches is sufficient. This is what one does for new users in their first minutes, when the daily calculation knows nothing about them.

## Dividing a graph over machines

### Cutting between people

If the graph is too large or the number of requests too high for one machine, it must be divided. Chapter 70 explains how one distributes independent records: calculate a hash of the key, and let it decide on the machine. With a graph there is a new difficulty. The records are not independent. Ana's list is on one machine, her friends' lists are on others, and a question about friends of friends needs all of them.

If each person is assigned to one machine, an edge between two people on different machines is called a **cut edge**. Every cut edge means communication. With $K$ machines and a random assignment, what share of the edges is cut? Whatever machine Ana is on, Ben is on the same one with probability $1/K$. So the share is $1-1/K$. With two machines half of the edges are cut, with 100 machines 99 percent. Random assignment destroys all the structure of the graph. But the *people* are evenly distributed, no plan is needed, and everybody can calculate where Ana is.

For the club we can do better. Put Ana, Ben, Cleo and Dan on machine 1 and the others on machine 2. Only two of the eleven friendships are cut, Ana–Eva and Cleo–Eva. A random-looking assignment such as Ana, Cleo, Eva, Gus against Ben, Dan, Finn, Hana cuts six. Finding the assignment with the fewest cut edges and equally full machines is called the *balanced graph partitioning* problem. It cannot be solved exactly for large graphs in a reasonable time, but there are good approximate methods.

One of them is so simple that it can run while the graph is being read. Take one person after the other. Look at the machines on which the friends already are, and choose the one with the most friends, but multiply by a factor $1-\text{size}/\text{capacity}$, so that a machine becomes less attractive as it fills up. After one round, repeat it a few times with the current assignment.

### Cutting through people

A hub is a problem for every assignment of this kind. A person with 50 million followers must be on *one* machine, and this machine gets all the work for this list. The alternative is to assign the **edges** to the machines, and to let a person exist on each machine that has one of their edges. This is called a **vertex cut**, since the cut goes through the nodes. The followers of the hub are then spread evenly. If an average over all followers is needed, each machine averages its part and sends one partial sum. So a hub costs at most $K$ messages, not 50 million.

The price is the copies. How many copies does a person with $d$ edges have if the edges are assigned at random? A given machine gets none of the $d$ edges with probability $(1-1/K)^d$. So it has a copy with probability $1-(1-1/K)^d$, and the expected number of copies is

```math
K\Bigl(1-\Bigl(1-\frac1K\Bigr)^{d}\Bigr).
```

For $K=8$, Dan with $d=1$ has 1 copy and Eva with $d=5$ has $8\cdot(1-0.875^5)=8\cdot0.487=3.9$. A person with 100 friends has practically 8. For $K=1{,}000$ and $d=300$ there are 259 copies. The same formula also says how many different machines one must ask if the *friends* of a person are randomly distributed.

```python
import numpy as np

# Dividing the growing network over 8 machines.
pt_rng = np.random.default_rng(8317)
K = 8

def report(name, home):
    a, b = past.T
    cut = np.mean(home[a] != home[b])
    size = np.bincount(home, minlength=K)
    work = np.bincount(home, weights=d0, minlength=K)
    asked = np.mean([len(np.unique(home[G0[u].indices])) for u in range(GN)])
    print(f"{name:20s} links cut {cut:.2f}, machines asked per person {asked:.1f},",
          f"fullest/mean: people {size.max() / size.mean():.2f},",
          f"links {work.max() / work.mean():.2f}")

report("by hash", pt_rng.integers(0, K, GN))

def stream(rounds=3, slack=1.05):
    """Give each person the machine with most of its friends, if it has room."""
    home = np.full(GN, -1)
    size = np.zeros(K)
    room = slack * GN / K
    for _ in range(rounds):
        for u in pt_rng.permutation(GN):
            if home[u] >= 0:
                size[home[u]] -= 1
            near = home[G0[u].indices]
            votes = np.bincount(near[near >= 0], minlength=K)
            gain = np.where(size < room, votes * (1 - size / room) + 1e-9, -1.0)
            home[u] = np.argmax(gain - 1e-6 * size)
            size[home[u]] += 1
    return home

home = stream()
report("friends together", home)
# Vertex cut: links are placed, and a person is copied wherever a link needs it.
place = pt_rng.integers(0, K, len(past))
copies = np.zeros((GN, K), bool)
copies[past[:, 0], place] = True
copies[past[:, 1], place] = True
theory = np.mean(K * (1 - (1 - 1 / K) ** d0))
per_machine = np.bincount(place)
print(f"vertex cut: {copies.sum(1).mean():.2f} copies per person",
      f"(theory {theory:.2f}), fullest/mean:",
      f"links {per_machine.max() / per_machine.mean():.2f}")
```

| Assignment | Friendships cut | Machines on which a person's friends are | Fullest machine compared with the mean, by friendships |
|---|---|---|---|
| people at random | 0.87 | 6.9 | 1.10 |
| people near their friends | 0.37 | 4.2 | 1.10 |
| friendships at random | none, but 6.85 copies per person | | 1.03 |

The formula predicts 6.84 copies, and 6.85 are counted. Placing friends together cuts the communication by more than half in this network. But note that the number of machines to be asked falls only from 6.9 to 4.2. Even with a good division, most questions about a whole circle of friends concern several machines. This is why such a division helps with large calculations in which every edge is used, and helps less for the answers to single requests, where the slowest of the asked machines decides.

What is right in practice? For serving friend lists, random assignment is common, with copies of what is read most. The balance is good, and the assignment does not have to be recalculated while the graph changes. For the training of GNNs, a division with few cut edges saves much time. The system DistDGL, for example, uses such a division and also keeps copies of the neighbours just across the border, so-called *halo nodes*. Facebook has described a middle way, Social Hash. A slow calculation divides the graph into many small groups of people who belong together. A second, quick step distributes the groups over the machines and can be changed if one machine becomes too busy. According to the authors, assigning web requests in this way reduced the misses in a cache by 25 percent.

## Storage, serving, and hot nodes

### The questions that a graph store must answer

The app needs answers within milliseconds. Who are Ana's latest 50 friends? Are Ana and Gus friends? How many friends does Eva have? For such questions one stores **adjacency lists** under a key made of the person and the type of the edge, such as (Ana, friend). Each entry contains the other person and the time, and the list is sorted with the newest first, because most questions concern recent things.

A well documented example is **TAO**, the store for Facebook's social graph. It knows two kinds of records: objects, that is nodes, and associations, that is directed edges with a type and a time. A friendship is stored as two associations, one in each direction, and the system creates and deletes both. The permitted questions are few: does this edge exist, how many edges of this type are there, give me the newest ones in this range. In the measurements of the authors, 99.8 percent of the requests were reads. So nearly everything is answered from caches in front of the databases. The abstract speaks of a billion reads and millions of writes per second.

Why so few types of questions? A store that permits “all friends of friends who live in Rome” cannot promise a time for the answer. The complicated questions are answered elsewhere, on snapshots, or are calculated in advance.

### Hot nodes

**High-degree nodes** make trouble in two ways. The first is the size of the list. A list with 100 million followers has 800 megabytes if each entry needs 8 bytes. No request may read it completely. So it is divided into *pages* that are read one after the other, and everything that needs “all followers” is replaced: by a stored count, by a sample, or by a calculation in the background. TAO typically limits a single question to 6,000 edges.

There is a nice consequence for the question whether an edge exists. “Does this famous account have Ana among its followers?” would search the huge list. The reversed question “does Ana follow this account?” searches Ana's short list and gives the same answer, because both directions are stored. The TAO paper describes exactly this: compare the two counts and ask on the shorter side.

The second problem is the number of requests. If the famous person posts something, millions of apps ask for the same record in the same minute, and all of these requests go to the one machine that is responsible. This is a **hot key**. The known remedies from Chapter 70 apply: several copies of the hot part, and a small cache at each asking server. For distributing posts to followers there is another decision. One can write a new post into the lists of all followers at once, or let each follower collect the posts when opening the app. For accounts with very many followers one does the second, called **fan-out on read** (Chapter 71).

### How long does a request take?

Let us calculate one suggestion request. The candidates were prepared at night. The request reads the stored list (one read, about 2 milliseconds), the new friendships since then (2 ms, at the same time), the features and vectors of 500 candidates (in groups by machine, 10 ms), calculates the scores (15 ms), and checks blocks and privacy settings (5 ms). This is about 32 milliseconds. All numbers are assumptions, but the pattern is typical: collecting takes as long as calculating.

Without preparation it would look different. Ana's 300 friends lie on, say, 100 machines, and all of their lists must be read. The request is finished when the *slowest* machine has answered. If each machine is slow in one of 100 cases, all 100 are fast only with probability $0.99^{100}=0.37$. So 63 percent of such requests would be slow. This is the main reason why two-step questions are not asked in the live system without a limit.

### Lists that grow old

**Graph updates** arrive as a stream of events: a new friendship, a deleted one, a block. The event is first written into a durable log (Chapter 70). From there it goes to the online store, within seconds, and to the snapshot for training and nightly calculation, on a schedule. So the prepared lists of candidates are always somewhat old. How bad is that?

The repair is called **base plus delta**. The *base* is the prepared list with its scores. The *delta* is a small calculation at the time of the request that looks only at the *new* friends. When Ana has won Gus as a friend an hour ago, only Gus's friends must be read, and their scores are added to the stored ones. The program asks for the latest 4,000 friendships of the network, with lists that are 0 to 20,000 friendships old.

```python
import numpy as np
from collections import Counter

# Stored lists of suggestions grow old. Base alone, or base plus new friends?
def two_step_scores(graph, u, keep, through=None):
    """Adamic-Adar over two steps; optionally only through some friends."""
    w = graph[u].indices if through is None else np.asarray(through)
    if len(w) == 0:
        return Counter()
    sizes = np.maximum(np.diff(graph.indptr)[w], 2)
    score = np.asarray((1 / np.log(sizes)) @ graph[w]).ravel()
    best = np.argsort(-score)[:keep]
    return Counter({int(v): score[v] for v in best if score[v] > 0})

def top50(scores, u, current):
    allowed = [v for v in scores if v != u and v not in current]
    return sorted(allowed, key=lambda v: -scores[v])[:50]

st_rng = np.random.default_rng(8318)
target = links[44_000:]
now = matrix(links[:44_000])
sampled = target[st_rng.choice(len(target), 1_500, replace=False)]
for age in (0, 4_000, 10_000, 20_000):
    old = matrix(links[:44_000 - age])
    hits = []
    for u, v in sampled:
        current = set(now[u].indices)
        base = two_step_scores(old, u, 300)
        new_friends = np.setdiff1d(now[u].indices, old[u].indices)
        merged = base + two_step_scores(now, u, 300, through=new_friends)
        # Has this person won at least a third of the friends since then?
        active = 3 * len(new_friends) >= len(current)
        hits.append((active, v in top50(base, u, current),
                     v in top50(merged, u, current)))
    hits = np.array(hits)
    print(f"{age:6d} links old: base {hits[:, 1].mean():.3f},",
          f"with new friends {hits[:, 2].mean():.3f}")
    if age == 10_000:
        chosen = hits[hits[:, 0]]
        print(f"   {len(chosen)} active people: base {chosen[:, 1].mean():.3f},",
              f"with new friends {chosen[:, 2].mean():.3f}")
```

| Age of the prepared lists | Later friends found with the base alone | With the new friends added |
|---|---|---|
| fresh | 0.317 | 0.317 |
| 4,000 friendships | 0.309 | 0.313 |
| 10,000 | 0.281 | 0.302 |
| 10,000, only active people | 0.232 | 0.330 |
| 20,000 | 0.231 | 0.291 |

After 4,000 new friendships, a tenth of the network, almost nothing is lost. Lists for the average person age slowly. But look at the “active people”, those who have won at least a third of their friends since the last calculation. For them the old list finds 23 percent, and with the delta 33 percent. A new user belongs to this group by definition. So the frequency of the nightly job should be chosen for the average person, and the delta exists for those whose life has just changed.

### Snapshots with a number

For training and for tests, the live graph is unsuitable. It changes while one reads it, and nobody can repeat the experiment. So one works with a **snapshot**, a state of the graph that is never changed again and has a version number. A complete copy for each day would be expensive: 2.4 terabytes every day are 876 in a year. It is sufficient to store a full copy once per month and in between only the log of the changes. The graph of March 17 is then “the copy of March 1 plus all events up to March 17, midnight”. Each trained model notes this version, together with the version of the features. If a result cannot be explained later, one can build exactly the same graph again. (For deletions demanded by users, old copies need a maximum age.)

### What must never be old

An old suggestion is a pity. A suggested person who blocked Ana yesterday is a violation of trust. So the two kinds of information are treated differently. Scores, lists and vectors may be old. Permissions may not. Deletions, blocks and privacy settings are checked **at the moment of display**, against the store that has the latest state, for every candidate, whatever source it came from. An ANN index can still contain a deleted account for hours. The filter at the end removes it. For the same reason one fetches more candidates than are shown, so that something is left after the filter.

Vectors have one more trap. After a new training of the GNN, the directions in the new space mean something different. A vector of the new model must not be compared with an index of the old one. Every stored vector carries the version of its model, and one changes the index and the vectors of the users together (Chapters 73 and 82).

## Communities and influence

### What is a community?

In our drawing of the club, two groups are visible at once. In a graph with millions of nodes we need a definition. **Community detection** looks for groups with many edges inside and few to the outside. But “many” compared to what? If a group contains half of all people, it naturally contains many edges.

The usual answer compares with chance, as we did for homophily. Let $2m$ be the number of friendship ends, and let $D_c$ be the sum of the degrees in group $c$. If all ends were connected at random, a friendship would have both ends in group $c$ with probability about $(D_c/2m)^2$. The **modularity** $Q$ is the real share of friendships inside groups minus this expected share:

```math
Q=\sum_c\left[\frac{m_c}{m}-\left(\frac{D_c}{2m}\right)^2\right],
```

where $m_c$ is the number of friendships inside group $c$. For the two halves of the club, $m_1=4$, $m_2=5$, $D_1=10$ and $D_2=12$. So $Q=\frac9{11}-\bigl(\frac{10}{22}\bigr)^2-\bigl(\frac{12}{22}\bigr)^2=0.818-0.207-0.298=0.314$. If all eight people were one group, $Q$ would be $1-1=0$.

A large $Q$ is found step by step. In the **Louvain** method everybody starts as a group of one. Then one person after the other moves to that neighbouring group where $Q$ rises most. What does person $u$ gain by joining group $c$? Let $k$ be the number of friends of $u$ in $c$. The share of inner friendships grows by $k/m$. The expected share changes from $D_c^2+d_u^2$ to $(D_c+d_u)^2$, over $(2m)^2$, thus by $2D_cd_u/(2m)^2$. The gain is

```math
\Delta Q=\frac km-\frac{2D_cd_u}{(2m)^2}=\frac1m\left(k-\frac{D_c\thinspace d_u}{2m}\right).
```

The bracket is easy to read: *my real friends in this group, minus the number that I would have there by chance*. When nobody wants to move any more, each group is shrunk to a single node, and the same thing is repeated with groups instead of people. Two groups with $e$ friendships between them join if $e$ is larger than the number expected by chance, $D_1D_2/(2m)$.

```python
import numpy as np
from sklearn.metrics import adjusted_rand_score

# Communities: move people one by one to the group that raises modularity most.
def modularity(graph, lab):
    a, b = graph.nonzero()
    size = np.bincount(lab, weights=np.asarray(graph.sum(1)).ravel())
    return np.mean(lab[a] == lab[b]) - np.sum((size / graph.sum()) ** 2)

def single_moves(graph, seed=0, rounds=20):
    r = np.random.default_rng(seed)
    n = graph.shape[0]
    degree = np.asarray(graph.sum(1)).ravel()
    total = degree.sum()
    # Everybody starts alone. mass = sum of the degrees in each community.
    lab, mass = np.arange(n), degree.copy()
    for _ in range(rounds):
        moved = 0
        for u in r.permutation(n):
            near = graph[u].indices
            mass[lab[u]] -= degree[u]
            groups, links_to = np.unique(lab[near], return_counts=True)
            best = groups[np.argmax(links_to - degree[u] * mass[groups] / total)]
            moved += best != lab[u]
            lab[u] = best
            mass[best] += degree[u]
        if moved == 0:
            break
    return np.unique(lab, return_inverse=True)[1]

def join_communities(graph, lab):
    """Then join pairs of whole communities as long as modularity rises."""
    lab = lab.copy()
    s = sp.csr_matrix((np.ones(len(lab)), (np.arange(len(lab)), lab)))
    share = (s.T @ graph @ s).toarray() / graph.sum()
    while True:
        mass = share.sum(1)
        gain = share - np.outer(mass, mass)
        np.fill_diagonal(gain, -1)
        i, j = sorted(np.unravel_index(np.argmax(gain), gain.shape))
        if gain[i, j] <= 0:
            return np.unique(lab, return_inverse=True)[1]
        lab[lab == j] = i
        share[i] += share[j]
        share[:, i] += share[:, j]
        share[j] = share[:, j] = 0

club_graph = sp.csr_matrix((np.ones(len(neighbours)), neighbours, offsets))
lab_club = single_moves(club_graph)
print({p: int(lab_club[number[p]]) for p in members},
      f"modularity {modularity(club_graph, lab_club):.3f}")
first = single_moves(G0)
joined = join_communities(G0, first)
results = [("single moves", first), ("then joined", joined), ("true groups", group)]
for name, lab in results:
    print(f"{name:12s} {lab.max() + 1:3d} communities,",
          f"modularity {modularity(G0, lab):.3f},",
          f"agreement with the truth {adjusted_rand_score(group, lab):.2f}")
```

| Result | Number of groups | Modularity | Agreement with the true groups |
|---|---|---|---|
| after moving single people | 42 | 0.581 | 0.92 |
| after joining whole groups | 32 | 0.588 | 0.80 |
| the 40 true groups | 40 | 0.585 | 1.00 |

(The agreement is the adjusted Rand index. It is 1 for the same division and about 0 for a random one.) For the club, the method finds the two halves. For the large network, something instructive happens. The second phase improves the modularity, even beyond the value of the truth, and makes the result *worse*. It joins groups that are really separate. We can see why. Each true group has about 100 people with 20 friends each, so $D\approx2{,}000$, and $2m=80{,}000$. Two groups are expected to have $2{,}000\cdot2{,}000/80{,}000=50$ friendships between them by chance. If they happen to have 60, joining them increases $Q$, although each of them has hundreds inside. The larger the whole graph, the smaller this threshold becomes. In a graph with $2m=10^{11}$, two groups with $D=10{,}000$ join if there is a single friendship between them. This is known as the **resolution limit** of modularity. The remedy is a factor $\gamma$ in front of the expected share, which one can raise to get smaller groups. The lesson is more general. A higher value of the goal is not automatically a better answer.

The Louvain method has another defect. A group can fall apart internally when the person who connected two of its halves moves away. The **Leiden** method repairs this. Its authors found that up to 25 percent of the groups found by Louvain were badly connected and up to 16 percent not connected at all, and they prove that their own groups are always connected. Chapter 10 compares both methods with other ways of clustering.

What does a social product do with communities? They are features (“are both in the same group?”), sources of candidates, a way to divide the graph over machines, a way to find rings of fraudulent accounts, and the units of an experiment, as we will see. They are not facts about people. They change with every calculation, and a person can belong to several groups, which this method does not allow.

### Who influences whom?

The app wants to announce a charity run. It can invite two members personally and hopes that they tell the others. Whom should it choose? The two people with the most friends?

We need a model of how news spreads. In the **independent cascade** model, each person who hears the news tells each friend with probability $p$, once. Set $p=0.2$. For a small graph one can calculate the expected number of people reached exactly, by going through all $2^{11}=2{,}048$ combinations of friendships that work or do not work. For one person the best choice is Eva, with 2.32 people reached on average, herself included. Ana and Cleo follow with 1.96, Gus with 1.89 and Ben with 1.83. Now we add a second person to Eva:

| Pair | Eva and Ben | Eva and Dan | Eva and Ana | Eva and Gus |
|---|---|---|---|---|
| People reached on average | 3.75 | 3.55 | 3.43 | 3.30 |

Alone, Ana and Gus are better than Ben. As partners of Eva they are worse. Even Dan, with a single friend, is a better partner than Ana. The reason is that Eva already reaches the surroundings of Ana and Gus herself, but hardly those of Ben and Dan. What counts is how many people the second person *adds*.

This property has a name. The function “people reached by the set $S$” has **diminishing returns**: a person adds less to a larger set than to a smaller one. Such functions are called *submodular*. Why is it true here? Toss all coins in advance, so that it is fixed which friendships will pass on the news. Then each person reaches a fixed set of people, and a set $S$ reaches the union of these sets. The more is already covered, the less new a further person can add. This holds for every outcome of the coins, thus also for the average.

For such functions, a simple procedure has a guarantee. The **greedy** method takes, again and again, the person who adds most. Let $\mathrm{OPT}$ be the best value that is possible with $k$ people, and let $f_i$ be the value after $i$ greedy steps. The $k$ best people together would lift us from $f_i$ at least to $\mathrm{OPT}$. So at least one of them, added alone, brings at least $(\mathrm{OPT}-f_i)/k$, since by diminishing returns the single contributions add up to at least the common one. The greedy choice is at least as good. So the gap shrinks in each step at least by the factor $1-1/k$, and after $k$ steps

```math
\mathrm{OPT}-f_k\le\left(1-\frac1k\right)^k\mathrm{OPT}\le\frac1e\thinspace\mathrm{OPT}\approx0.37\thinspace\mathrm{OPT}.
```

The greedy method always reaches at least 63 percent of the best possible value. This is the result of Kempe, Kleinberg and Tardos (2003). They also show that finding the exact best set is, in the language of complexity theory, NP-hard. (If the spread is only estimated by simulation, a small error is added to the guarantee.)

```python
import numpy as np

# Whom should we tell first? Spread of news in the independent cascade model.
ic_rng = np.random.default_rng(8319)
P_TELL, WORLDS = 0.03, 100
a_, b_ = G0.nonzero()
reach_sets = []
for _ in range(WORLDS):
    # Toss all coins in advance: a "world" is the set of links that work.
    # For a friendship both directions share one coin here.
    once = a_ < b_
    live = ic_rng.random(once.sum()) < P_TELL
    g = matrix(np.stack([a_[once][live], b_[once][live]], 1))
    n_comp, comp = sp.csgraph.connected_components(g, directed=False)
    reach_sets.append((comp, np.bincount(comp)))

def spread(seeds):
    return np.mean([size[np.unique(comp[seeds])].sum() for comp, size in reach_sets])

def greedy(k):
    chosen = []
    taken = [np.zeros(len(size), bool) for _, size in reach_sets]
    for _ in range(k):
        gain = np.zeros(GN)
        for (comp, size), t in zip(reach_sets, taken):
            gain += np.where(t, 0, size)[comp]
        best = int(np.argmax(gain))
        chosen.append(best)
        for (comp, _), t in zip(reach_sets, taken):
            t[comp[best]] = True
    return chosen

big = np.argsort(-d0)
for k in (1, 5, 20):
    rnd = np.mean([spread(ic_rng.choice(GN, k, replace=False)) for _ in range(50)])
    print(f"{k:2d} seeds: random {rnd:.0f}, most friends {spread(big[:k]):.0f},",
          f"greedy {spread(greedy(k)):.0f} people reached")
```

| Invited people | Chosen at random | Most friends | Greedy |
|---|---|---|---|
| 1 | 12 | 165 | 165 |
| 5 | 59 | 251 | 254 |
| 20 | 171 | 358 | 364 |

In the larger network, with $p=0.03$, any clever choice is much better than chance. But the difference between greedy and “most friends” is small, about 2 percent. (The greedy choice is also measured here in the same 100 simulated worlds in which it was selected, which favours it a little.) The rule by degree is bad when the hubs sit close together and reach the same people. Here this is apparently not the case.

Now the most important point, which has nothing to do with algorithms. All of this assumes that we *know* $p$, that is, that people really influence each other. In observed data, influence and homophily look alike. If Eva buys new shoes and Hana buys the same a week later, perhaps Eva told her. Perhaps both just read the same magazine. The data alone cannot distinguish this. Only an experiment can, in which one chooses at random who gets the information first. Without such evidence, a “list of influencers” is a list of people with many friends.

## Adversarial graphs

### Accounts that are not people

Where friendships have value, somebody will forge them. A person who wants to spread fraud or advertising creates many **fake accounts**, also called **Sybils**. A single empty account looks suspicious. So the fake accounts become friends with each other, which costs nothing, and look like a lively group. Then they send requests to real people. Some accept.

What can the attacker control, and what not? The number of accounts, the friendships among them, the photos and the texts are all under the attacker's control. A real person's acceptance is not. Every friendship between a fake and a real person needs a real person who agreed. These friendships are called **attack edges**. They are the bottleneck, and good methods build on it.

### Trust that flows

Suppose we know some people for certain, for example because an employee has checked them. We give them “trust” and let it flow along the friendships, like the walkers from above, but without a return. In each step, everybody passes their trust on to the friends in equal parts. The real people have many friendships among each other, so the trust spreads quickly among them. To the fakes it comes only over the few attack edges. After a few steps we stop and look at who has much and who has little.

A small calculation with the club shows how it works. Three fake accounts X, Y and Z are friends with each other, and Dan has accepted a request from X. That is one attack edge. We know that Ana and Eva are real, and give each of them 1/2 of the trust. After four steps:

| | Ana | Ben | Cleo | Dan | Eva | Finn | Gus | Hana | X | Y | Z |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Friends | 3 | 3 | 3 | 2 | 5 | 2 | 3 | 2 | 3 | 2 | 2 |
| Trust | 0.135 | 0.115 | 0.129 | 0.052 | 0.229 | 0.081 | 0.138 | 0.081 | 0.020 | 0.009 | 0.009 |
| Trust per friend | 0.045 | 0.038 | 0.043 | 0.026 | 0.046 | 0.041 | 0.046 | 0.041 | 0.007 | 0.005 | 0.005 |

Eva has almost three times as much trust as Finn, but she also has more friends. In the long run, trust is distributed in proportion to the degree, simply because a person with more friends is reached by more ways. So one divides by the degree, and only then can people be compared fairly. In the last line, all eight real members have clearly more than the three fakes. Dan has the least of the real ones. He is far away from Ana and Eva, and he passes half of his trust on to X. This method is called **SybilRank**. The accounts at the bottom of the list are then checked by employees or asked for further proof. In the test at the Spanish network Tuenti, about 90 percent of the 200,000 accounts that the method considered most suspicious really deserved to be suspended. Of the accounts that users had reported, only about 5 percent were fake.

Trust is one signal among several. Others look at behaviour. How many requests does the account send per hour? What share is accepted? Are its friends friends with each other, as is normal for real people? How quickly did it get its first hundred friends? A classifier combines them, as in Chapter 81. **Request spam** is also limited by simple rules, such as a maximum number of open requests. A low acceptance rate is itself one of the best signals. And the suggestions must not help the attacker: an account with little trust is not suggested to anybody.

### Why trust propagation separates Sybils, and when it stops working

The method rests on two assumptions, and one should know them (Cao et al., 2012).

The first concerns the real people. A walk that starts at the trusted people must spread over all real people within a small number of steps, about $\log n$ for $n$ accounts. Such a graph is called **fast-mixing**. The second assumption concerns the fakes: they have only a limited number $g$ of attack edges, however many accounts there are and however densely these are connected to each other.

Now follow the trust. In one step, a real person with trust $t_u$ and degree $d_u$ sends $t_u/d_u$ over each friendship. When the trust is well spread over the real region, the quotient $t_u/d_u$ is nearly the same for everybody. All real people together have one unit of trust and $2m_h$ friendship ends, so the quotient is about $1/(2m_h)$. Over $g$ attack edges, the amount $g/(2m_h)$ flows out per step, and in $w$ steps at most about

```math
w\cdot\frac{g}{2m_h} .
```

This grows with the number of attack edges and with the number of steps. It does *not* grow with the number of fake accounts. If the attacker creates ten times as many, each one gets a tenth. That is the core of the method. With $w=O(\log n)$ steps, the authors conclude that the number of fakes ranked above real people is of the order $g\log n$, that is, about $\log n$ per attack edge.

Why does one stop early? If the trust flows forever, it reaches a balance in which everybody has trust in proportion to the degree. Then after the division by the degree everybody is equal, and the ranking says nothing. The number of steps must be large enough to reach all real people and small enough not to fill the fake region.

The program tests this. There are 3,000 real accounts in ten communities and 600 densely connected fakes. The trust starts at 30 real people and flows for 12 steps, since $\log_23600=11.8$.

```python
import numpy as np
import scipy.sparse as sp
# SybilRank-style trust propagation. Honest region: 3,000 accounts in 10 communities (average degree
# about 12); Sybil region: 600 densely connected fake accounts; g attack edges between the regions.
# Trust starts on 30 known-honest seeds, is propagated for ceil(log2 n) power-iteration steps, and nodes
# are ranked by trust divided by degree. AUC: probability that a random honest node outranks a random Sybil.
sy_rng = np.random.default_rng(8303)
def sy_graph(g):
    Nh, Ns = 3_000, 600; edges = []
    comm = sy_rng.integers(0, 10, Nh)
    for _ in range(Nh * 6):                                    # honest: mostly within communities
        u = sy_rng.integers(Nh)
        v = sy_rng.choice(np.flatnonzero(comm == comm[u])) if sy_rng.random() < 0.9 else sy_rng.integers(Nh)
        edges.append((u, v))
    for _ in range(Ns * 8):                                    # Sybils: dense among themselves
        edges.append((Nh + sy_rng.integers(Ns), Nh + sy_rng.integers(Ns)))
    for _ in range(g):                                         # attack edges: honest users fooled into links
        edges.append((sy_rng.integers(Nh), Nh + sy_rng.integers(Ns)))
    e = np.array([x for x in edges if x[0] != x[1]]); n = Nh + Ns
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    return A, Nh, n
def sy_auc(score, Nh):
    h, s = score[:Nh], score[Nh:]
    r = np.argsort(np.argsort(np.r_[h, s]))                    # ranks (ties broken arbitrarily)
    return (r[:Nh].sum() - Nh * (Nh - 1) / 2) / (Nh * len(s))
for g in [10, 100, 1_000, 5_000]:
    A, Nh, n = sy_graph(g)
    d = np.asarray(A.sum(1)).ravel(); P = sp.diags(1 / d) @ A
    t = np.zeros(n); t[sy_rng.choice(Nh, 30, replace=False)] = 1.0
    for _ in range(int(np.ceil(np.log2(n)))): t = P.T @ t
    print(f"attack edges {g:5d} ({g / 600:.2f} per Sybil): AUC honest vs Sybil {sy_auc(t / d, Nh):.3f}; "
          f"share of trust reaching the Sybil region {t[Nh:].sum() / t.sum():.3f}")
```

| Attack edges | Per fake account | AUC, real against fake | Share of trust that reached the fakes |
|---|---|---|---|
| 10 | 0.02 | 1.000 | 0.3% |
| 100 | 0.17 | 1.000 | 2.8% |
| 1,000 | 1.67 | 0.925 | 16.5% |
| 5,000 | 8.33 | 0.518 | 26.3% |

With up to 100 attack edges the separation is perfect. We can check the formula. The real region has almost 18,000 friendships, so $2m_h\approx36{,}000$. For $g=100$ and 12 steps, $12\cdot100/36{,}000=3.3$ percent. The program finds 2.8 percent, since at the beginning the trust is not yet spread out. With 1,000 edges, the first weaknesses appear. With 5,000, more than eight per fake account, the fakes are as well connected to real people as real people are, and the result is no better than chance. The leaked share, 26.3 percent, approaches the share that the fakes own of all friendship ends, which is where the trust settles in the long run.

So the method fails in two cases. The first is that attack edges become cheap. Somebody buys friendships, or takes over real accounts with their real friends. The second is that the real region is *not* fast-mixing. Imagine a village whose inhabitants have friends only among each other. If there is no trusted person in this village, no trust arrives, and honest people look like fakes. This is why the trusted people are spread over all communities, which one finds first with a method such as Louvain. And it is why a low rank is a reason for a check and not a verdict. The method becomes weaker gradually, as long as each fake account gets few accepted requests. To limit and examine the requests of new accounts is therefore a part of the same defence.

## Experiments on networks

### When my treatment changes your result

Is the new suggestion model better? Usually one answers this with an A/B test (Chapter 96). Users are divided at random into two groups. The **treatment** group gets the new version, the **control** group keeps the old one, and the averages are compared. This rests on a quiet assumption: what one user gets does not change the result of another. In a social network this is wrong. If Ana gets the new suggestions and sends a request to Gus, who is in the control group, Gus has one more friend. If Ana writes more posts, her friends read more, whatever group they belong to. This is called **interference**, or a **network effect**.

Look first at the simplest case, the number of friendships. Suppose that the new model lets each treated person start $\delta$ additional friendships on average. Half of the $N$ users are treated, so there are $\delta N/2$ additional friendships. Each one has two ends. One end belongs to the treated person who started it. The other belongs to anybody, half to treated and half to control people. So the treated group receives $\delta N/2+\delta N/4$ ends, which are $1.5\thinspace\delta$ per treated person. The control group receives $\delta N/4$, which is $0.5\thinspace\delta$ per person. The test shows the difference, $\delta$. But if everybody gets the new model, there are $\delta N$ new friendships with $2\delta N$ ends, so $2\delta$ per person. The test reports half of the truth, without any mistake in the statistics.

### What a network experiment estimates

Now more generally. We write a simple model for the result $y_i$ of user $i$, for example the minutes of use per day:

```math
y_i=\beta+\tau z_i+\gamma e_i+\varepsilon_i .
```

Here $z_i$ is 1 if the user is treated and 0 otherwise. The number $e_i$ is the share of the user's friends who are treated, called the **exposure**. $\beta$ is the level without anything, $\tau$ is the direct effect, $\gamma$ is the effect that comes through the friends, and $\varepsilon_i$ is chance.

The management wants to know what happens if *everybody* gets the new version, compared with nobody. For everybody, $z_i=1$ and $e_i=1$. For nobody, both are 0. So the wanted number, the **total effect**, is $\tau+\gamma$.

What does the usual test measure? If each user is assigned by a coin, the friends of a treated user are treated with probability $1/2$, and the friends of a control user, too. So the average exposure is $1/2$ in both groups. In the difference of the averages it cancels:

```math
\Bigl(\beta+\tau+\frac\gamma2\Bigr)-\Bigl(\beta+\frac\gamma2\Bigr)=\tau .
```

The part that comes through the friends is not measured at all.

The remedy is to assign whole groups of friends together. In **graph cluster randomization** one first divides the graph into clusters, for example with a community method, and then throws one coin per cluster. Let $\rho$ be the share of a user's friendships that lie inside the own cluster. For a treated user, the friends inside are all treated, and those outside with probability $1/2$, so $e=\rho+(1-\rho)/2$. For a control user the inside friends are all untreated, and $e=(1-\rho)/2$. The difference of the two exposures is $\rho$. So the test measures

```math
\tau+\gamma\rho .
```

The more closed the clusters, the closer this comes to the total effect. In our club with the two halves as clusters, Ana has two of three friends inside, Cleo too, Eva three of five, and the others all of them. On average $\rho=(\frac23+\frac23+\frac35+5)/8=0.87$.

What does it cost? Chance. With a million users there are a million coins, but perhaps only a few thousand clusters. And users of the same cluster resemble each other: they live in the same town and have the same holidays. If $m$ is the size of a cluster and $r$ the correlation between two members (the *intraclass correlation*), the variance of an average is larger by the **design effect**

```math
1+(m-1)\thinspace r .
```

The reason is quickly seen. The variance of a sum of $m$ values, each with variance $\sigma^2$, is the sum of $m$ variances and $m(m-1)$ covariances $r\sigma^2$. That is $m\sigma^2\thinspace(1+(m-1)r)$ instead of $m\sigma^2$. With $m=20$ and $r=0.05$ the factor is 1.95. One needs almost twice as many users.

```python
import numpy as np
import scipy.sparse as sp
# Network interference. 5,000 users in 100 communities (90% of each user's 20 links inside its community).
# Outcome y_i = 1 + c_k + tau * z_i + gamma * (share of i's friends treated) + noise, where c_k ~ N(0, 0.1^2)
# is a community effect redrawn each replication, with tau = 0.10, gamma = 0.20,
# so the effect of treating everyone versus no one is tau + gamma = 0.30. Difference in means under
# (a) user-level randomization and (b) community-level randomization, over 400 replications.
ni_rng = np.random.default_rng(8304)
ni_N, ni_K = 5_000, 100
comm = np.repeat(np.arange(ni_K), ni_N // ni_K)
src = np.repeat(np.arange(ni_N), 10)
inside = ni_rng.random(len(src)) < 0.9
dst = np.where(inside, comm[src] * (ni_N // ni_K) + ni_rng.integers(0, ni_N // ni_K, len(src)), ni_rng.integers(0, ni_N, len(src)))
keep = src != dst
A = sp.coo_matrix((np.ones(keep.sum()), (src[keep], dst[keep])), shape=(ni_N, ni_N)).tocsr()
A = ((A + A.T) > 0).astype(float); W = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
tau, gamma = 0.10, 0.20
for name in ["user-level", "community-level"]:
    est = []
    for _ in range(400):
        z = (ni_rng.random(ni_N) < 0.5) if name == "user-level" else (ni_rng.random(ni_K) < 0.5)[comm]
        c = 0.1 * ni_rng.standard_normal(ni_K)[comm]
        y = 1 + c + tau * z + gamma * (W @ z) + 0.5 * ni_rng.standard_normal(ni_N)
        est.append(y[z].mean() - y[~z].mean())
    est = np.array(est)
    print(f"{name:16s} randomization: mean estimate {est.mean():.3f} (total effect {tau + gamma:.2f}, direct effect {tau:.2f}); "
          f"standard deviation across replications {est.std():.4f}")
```

| Assignment | Average estimate | What it should estimate | Scatter between repetitions |
|---|---|---|---|
| per user | 0.100 | direct effect 0.10 | 0.0152 |
| per community | 0.275 | $0.10+0.20\cdot0.9=0.28$ | 0.0249 |
| | | total effect 0.30 | |

In the simulation, 5,000 users live in 100 communities, with 90 percent of the friendships inside. The test per user misses two thirds of the effect. It misses them *precisely*, with a small error bar, which makes it dangerous. The test per community comes close to the truth and scatters 1.6 times as much. (Why 0.275 and not 0.28? The program draws 90 percent of the friendships inside, but in a small community the same pair is often drawn twice and then counts once. We counted afterwards: on average 88.2 percent of a user's friends live in the own community. This gives $0.10+0.20\cdot0.882=0.276$, and the rest is chance.)

There are other designs. **Ego-network** designs assign a chosen person together with all direct friends, and compare many such small islands. One can randomize both sides: which senders get the new model *and* which people may be suggested by it. One can use whole countries if they have few connections with each other. If a test with clusters and one with single users run side by side, their difference is itself a measurement of the network effect. Facebook has described a system for such experiments. In the experience of its authors, clusters of unequal size can capture interference better than equal ones without losing accuracy, if a statistical correction is applied.

And time matters. New friendships lead to more posts, more posts lead to more visits, and more visits to new friendships. This takes weeks. So a small group is kept without the new version for months (a **holdout**), and the test measures not only requests but later contact.

## Worked design: people you may know at a large social network

An interviewer asks: *design the feature “people you may know” for a large social network.* *(Reported: Meta, software engineer, PracHub, 2026, in our wording.)* Here is one way to go through it. The order matters as much as the content.

### Questions and goal

*Framing.* I ask first: must both sides confirm, or can one follow? How many users and friendships are there, and what are the largest friend lists? Which sources may be used, and with what consent? How quickly must a new friendship change the suggestions? And what counts as success?

Assume two billion users with 300 confirmed friends on average, 300 million requests for suggestions per day, and 300 million new friendships per day. The goal is the number of *accepted* requests between people who later have contact. Not the number of requests, because that rewards famous people and spam. As limits I fix the acceptance rate, the reports and blocks per thousand suggestions, the largest number of requests per recipient, and the list of forbidden sources.

### Size

*Scale.* The friendships need about 2.4 terabytes as bare lists. How many two-step paths are there? Not $300^2$ per user, but more. If the ratio between the friends of a random friend and the mean is as in the Facebook data of 2011, $635/190=3.3$, a friend has about 1,000 friends, and a user has 300,000 paths. For all users these are $6\cdot10^{14}$ per day. If each path is sent between machines as an 8-byte number, 4.8 petabytes would travel through the network every day. With a limit of 100 friends per middle person there are at most 30,000 paths per user, 480 terabytes. It is less again if only the people who open the app are calculated, or only those whose surroundings have changed. This little calculation justifies the cap.

The results are small. For each user I store 500 candidates with a number (8 bytes) and a score (4 bytes). That is 6 kilobytes per user and 12 terabytes in total. On the request side, 300 million per day are on average 3,500 per second, perhaps 10,000 at the busiest time. With 500 candidates each, the ranker calculates 5 million scores per second at the peak. This is a serious number of machines, so a simple first ranker reduces 500 to 100.

### Candidates

*Candidate generation.* Several sources work side by side, because each finds different people. A nightly job calculates friends of friends with a cap per middle person and a discount for hubs. The weight is learned from recorded friendships. A second source is random walks, which also find people three steps away. A third is the nearest neighbours of a GNN vector, trained on friendships, shared groups and contacts. A fourth is shared schools, workplaces and groups, and a fifth the contact book, where both the law and the users permit it. All lists are merged, and each candidate keeps a note of where it came from.

During the day, events keep the lists alive. If Ana and Gus become friends, a small job reads Gus's friends (with the cap) and adds them to Ana's list, and the other way round. A new user thus sees reasonable suggestions a few minutes after the first friendship.

*What does a new user without friends see?* The contact book, if allowed. People who have uploaded this person's number, but only if this does not reveal who did so. Groups and events chosen at the registration. The person who sent the invitation, who is then the first friend, and from there the graph works. Popular accounts only if following is possible.

### Ranking and rules

*Ranking.* At the time of the request, a model with several outputs estimates the probabilities of a request, of acceptance and of later contact, and combines them into the value from above, minus the cost of unwanted requests. It sees the graph features, the strength of the connecting friendships, shared places and groups, the vectors, and the state of the recipient: how many open requests are there, which share is accepted?

Then rules follow. Friends, open requests, blocked people and suggestions that Ana has dismissed are removed, with a look into the current store and not into last night's snapshot. Accounts with little trust are removed. Not all ten places may come from the same group. A person who already has many open requests is shown less often.

### Learning, test and operation

*Learning and evaluation.* Training uses suggestions that were shown, with the outcome after 14 days. Every feature has the state of the moment at which the suggestion was made. The test consists of the last week, and it is evaluated separately for new, normal and very connected users. A small share of the traffic shows varied lists, so that the model also learns about candidates that it would not have chosen.

Online, a test per user comes first. It is quick and shows errors. Then follows a test with clusters, whose result is reported as the effect of the whole. Both sides are measured, senders and recipients, for several weeks.

*Failures and integrity.* What can go wrong? The nightly job fails: yesterday's lists are still there, and the events of the day continue. The ranker is too slow: the order of the stored scores is shown. The store for blocks does not answer: then *nothing* is shown, since an empty box is better than a blocked person. A new source of candidates may only be used after a privacy review. And one watches the network itself: the share of new friendships that go to the most connected people, and the share of users who get no suggestion at all.

## Research state, 2023–2026

We checked the following statements against the abstracts of the papers, and in some cases against the full text. The list at the end says which.

The first development is a stricter way of testing. The **Temporal Graph Benchmark** (2023) collects large graphs with times from social networks, trade, payments and transport. Its authors found that the performance of the usual models varies drastically between the data sets, and that for predicting properties of nodes over time, simple methods are often better than the special temporal models. A second edition from 2024 for graphs with many types of edges reports the same for simple rules: they are often competitive. In addition, most methods could not be run at all on its largest data sets. Together with the study on hard negatives from 2023, this supports the attitude of this chapter: time splits, hard negatives, and simple rules in every comparison.

The second development is reports from companies about systems in use. **LiGNN** (LinkedIn, 2024) describes temporal networks, additional edges for new nodes, ID vectors, and training that became seven times faster through adaptive sampling and a better arrangement of the data. The reported gains in A/B tests are about 1 percent in the rate at which job applicants hear back, 2 percent in the click rate of ads, 0.5 percent in daily active users of the feed, and 0.1 percent in weekly active users from people recommendation. **GiGL** (Snapchat, 2025) is an open library for the entire way from tables to trained vectors. It has been used in more than 35 launches in two years, among others for friend suggestions. An earlier Snapchat paper (2023) used GNN vectors with nearest-neighbour search as a source of candidates in addition to friends of friends, and found significantly more friendships in online tests. The report from **VK** (2026) that we have used several times gives 16 percent more friendships from suggestions, relative to a strong existing system. Such numbers cannot be compared with each other, because the starting points and the measures differ. 0.1 percent of all weekly users and 16 percent of friendships from one box on the page are different things.

The third development tries to have one model for many graphs, a **graph foundation model**. A related idea is to understand a relational database as a graph: each row is a node, each reference to another table is an edge. *Relational deep learning* (2023) trains GNNs directly on such data, so that the many hand-made summary columns become unnecessary. In July 2025, researchers at Google described a single model that works on tables it has never seen. On internal tasks such as finding spam in ads, they report an average precision 3 to 40 times higher than well-tuned models that look at one table alone. The report says nothing about comparisons with other graph models, and no independent repetition is known to us. A paper from February 2026 (*GraphBFF*) trains a transformer with more than a billion parameters on a real graph of similar size and reports regular scaling laws, as in language models. And a report from November 2026 describes a graph foundation model that Google uses in production for diagnosing broken computers in its data centres. So such models have arrived in practice in some places. For friend suggestions we have found no published evidence that one of them has replaced a specialized system.

Finally there is work on the consequences for society. We have already mentioned the experiment with weak ties. An audit of Twitter's friend suggestions with automated accounts during the American election of 2022 found that the suggestions led into dense groups with mutual connections, but to *less* political uniformity than when the accounts chose new contacts from the endorsements of others. A simulation study with five algorithms found that nearly all of them favour people who are already followed by many, and that minorities can become less visible. Results of this kind depend strongly on the network and the model. They are a reason to measure, and not a finished answer.

## Implementation laboratory

The laboratory builds one more artificial network, this time with the library `networkx`, and goes through the whole evaluation: growth in time, a split by time, the three counting rules, and a comparison with random walks.

```python
import numpy as np, networkx as nx
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(15)

# Build a graph over time: community structure plus triadic closure (friends of friends connect).
n, communities = 3_000, 30
comm = rng.integers(0, communities, n)
G = nx.Graph(); G.add_nodes_from(range(n)); events = []
for step in range(60_000):
    u = int(rng.integers(n))
    if G.degree(u) > 0 and rng.random() < 0.6:                       # triadic closure
        w = int(rng.choice(list(G.neighbors(u))))
        nbrs = list(G.neighbors(w))
        v = int(rng.choice(nbrs)) if nbrs else int(rng.integers(n))
    elif rng.random() < 0.85:                                         # within community
        v = int(rng.choice(np.where(comm == comm[u])[0]))
    else:
        v = int(rng.integers(n))
    if u != v and not G.has_edge(u, v):
        G.add_edge(u, v); events.append((u, v))
split = int(0.8 * len(events))
G_train = nx.Graph(); G_train.add_nodes_from(range(n)); G_train.add_edges_from(events[:split])
future = [(u, v) for u, v in events[split:] if G_train.degree(u) > 0 and G_train.degree(v) > 0]
print(f"edges: {len(events)}, train {split}, future test edges {len(future)}, mean degree {2 * split / n:.1f}")

# Negatives: random non-edges (not in the full final graph).
negatives = []
while len(negatives) < len(future):
    u, v = (int(x) for x in rng.integers(n, size=2))
    if u != v and not G.has_edge(u, v): negatives.append((u, v))
pairs = future + negatives; labels = np.r_[np.ones(len(future)), np.zeros(len(negatives))]

def common(u, v): return len(set(G_train[u]) & set(G_train[v]))
def jaccard(u, v):
    a, b = set(G_train[u]), set(G_train[v]); return len(a & b) / max(len(a | b), 1)
def adamic_adar(u, v):
    return sum(1 / np.log(G_train.degree(w)) for w in set(G_train[u]) & set(G_train[v]) if G_train.degree(w) > 1)
for name, f in [("common neighbours", common), ("Jaccard", jaccard), ("Adamic-Adar", adamic_adar)]:
    print(f"{name:18s} AUC {roc_auc_score(labels, [f(u, v) for u, v in pairs]):.3f}")
```

| Rule | AUC, later friendships against random strangers |
|---|---|
| common neighbours | 0.884 |
| Jaccard | 0.886 |
| Adamic–Adar | 0.885 |

The three rules are practically equal. This network has no hubs. Its largest degree is 53, with a mean of 25.6, so there is nothing to discount. Remember also that the negatives are random strangers. After the section on fair tests we know that 0.88 is an easy number.

```python
# Personalized PageRank (random walk with restart) by Monte Carlo, scored for the same pairs,
# compared on recall of future edges among each user's top-50 candidates.
def ppr_scores(source, walks=400, restart=0.3):
    counts = {}
    for _ in range(walks):
        node = source
        while True:
            nbrs = list(G_train[node])
            if not nbrs or rng.random() < restart: break
            node = int(rng.choice(nbrs)); counts[node] = counts.get(node, 0) + 1
    return counts
users = rng.choice(list({u for u, _ in future}), 150, replace=False)
future_by_user = {}
for u, v in future:
    future_by_user.setdefault(u, set()).add(v); future_by_user.setdefault(v, set()).add(u)
rec_aa = rec_ppr = 0; total = 0
for u in users:
    friends = set(G_train[u]) | {u}
    fof = {w for f in G_train[u] for w in G_train[f]} - friends
    aa_top = sorted(fof, key=lambda v: -adamic_adar(u, v))[:50]
    ppr = ppr_scores(u); ppr_top = [v for v, _ in sorted(ppr.items(), key=lambda kv: -kv[1]) if v not in friends][:50]
    truth = future_by_user.get(u, set())
    rec_aa += len(truth & set(aa_top)); rec_ppr += len(truth & set(ppr_top)); total += len(truth)
print(f"recall of future edges in top-50: Adamic-Adar over friends-of-friends {rec_aa / total:.3f}, "
      f"personalized PageRank {rec_ppr / total:.3f}")
deg = np.array([d for _, d in G_train.degree()])
print(f"friend-of-friend paths per user: mean {np.mean([sum(deg[list(G_train[u])]) for u in users]):.0f}, "
      f"max degree {deg.max()}")
```

The second part takes 150 people and makes a list of 50 candidates for each. Friends of friends in the order of Adamic–Adar contain 37 percent of the later friendships. The random walks with 400 walkers contain 26 percent. The reason lies in the way the network grows. In this world, most new friendships close a triangle, and for these the two-step rule is made. The walks also spend their steps further away, where few new friends are, and with 400 walkers the order at the end of the list is noisy. In networks where important people are further away, or are reached by many ways, the walks bring what the counting misses. That is why real systems use both.

The last line of the output confirms our calculation of the cost. The number of two-step paths of a user is the sum of the friends' degrees, here 679 on average. The mean degree of 25.6 squared would be 655. Without hubs, the two agree.

## Interview questions with model answers

**“How do you generate friend suggestions for two billion users?”** In two steps. At night, a job prepares some hundreds of candidates per user from several sources: friends of friends with a limit on how many friends of each middle person are read, random walks, nearest neighbours of learned vectors, shared groups and, where permitted, contact books. New friendships during the day add candidates at once. When the user opens the app, a model orders the stored and the fresh candidates by the expected value: request, acceptance, later contact, minus the cost of unwanted requests. Directly before the display, blocked people and existing friends are removed.

**“Why does Adamic–Adar beat common-neighbour counts?”** Because it asks how selective the common friend is. A friend with three friends has probably introduced all of them to each other. A friend with 5,000 says almost nothing. Adamic–Adar divides by the logarithm of the degree. But it beats plain counting only if there are hubs. In a graph with similar degrees the two are equal. If friendships arise by introduction, dividing by the degree itself is even better.

**“How do you train a GNN on a graph with billions of edges?”** I sample a fixed number of neighbours per layer, so that each example has a limited size. The graph lies in memory in compressed lists, distributed over several machines if necessary. Ordinary processors build the batches, and accelerators train. For each example I read only edges from before its time, and never the edge that is to be predicted. The final vectors for all users are calculated layer by layer over the whole graph, which avoids repeated work. The model calculates vectors from features and neighbours, so it also works for new users.

**“How do you split graph data for link prediction?”** By time. Features come from the graph at a certain moment, and the labels are the edges that appear afterwards. If I hide random edges instead, the rest of the graph contains consequences of the hidden ones, for example triangles that were closed later. The negatives are candidates that the first step would really have delivered, not random strangers. In our example, this changed the AUC of the same method from 0.90 to 0.57.

**“How do you detect fake accounts in a social graph?”** I use what the attacker cannot forge cheaply, the acceptance by real people. Trust starts at accounts that were checked, spreads over friendships for a few steps, and is divided by the degree. Groups of fakes with few connections to real people receive little. I combine this with behaviour: requests per hour, acceptance rate, speed of growth. The result is a reason for a check, not a verdict.

**“Why does an A/B test of friend suggestions need special design?”** Because each friendship has two ends, and the other end may lie in the control group. The control group profits as well, and the difference between the groups becomes too small. I assign whole communities to one version, measure senders and recipients, accept the larger uncertainty, and let the test run for weeks.

**“What is personalized PageRank, and how do you calculate it for millions of users?”** It is the probability that a walker who starts at the user, and stops at each step with a fixed probability, stops at a certain person. For candidates, I simulate some hundreds or thousands of walks per user on a graph in memory. If 100 walkers arrive somewhere, the relative error is about 10 percent. For one user, the push method also works, and its cost does not depend on the size of the graph.

**“Given a list of connections, find the number of steps between two people.”** *(Reported: Liftoff, PracHub, page of 2026, in our wording.)* Breadth-first search with a queue. I store for each person the distance and, if the path is wanted, the person from whom we came. If the start is the target, the answer is 0, and if the queue becomes empty, it is $-1$. The time is proportional to people plus connections. On a huge network, I search from both ends at once.

**“For each account, count the followers of its followers, without direct followers and without the account itself. Accounts without any must appear with 0.”** *(Reported: Databricks, PracHub, page of 2026, in our wording.)* I start from the list of all accounts and join the table twice with `LEFT JOIN`, so that accounts without results are kept. The second join finds the followers of followers. A third `LEFT JOIN` looks whether they are direct followers, and I keep only those without a match. Then I count with `COUNT(DISTINCT ...)`, because the same person can be reached in several ways. The condition for the exclusion must stand in the join or in a `CASE` inside the count. In the `WHERE` clause it would remove the accounts with 0.

**“When is a graph neural network worth its price?”** When neighbours know something that the user's own data and simple counts do not contain. This holds especially for new users, for connections over several steps, and if several kinds of edges must be combined. I first build counts and a tree model. The GNN's vector is then one more feature or one more source. If it does not improve the result in a test split by time, I leave it out, because sampling, training and refreshing are expensive in operation.

## Hard interview questions with worked answers

**Q1 (cost). “The nightly job for friends of friends takes 30 hours. Bring it under 6 without losing quality.”** First I look at where the paths come from. The number is $\sum_wd_w(d_w-1)$, so I sort the middle people by $d_w^2$. Probably a small share of them causes most of the work. Their paths are also the weakest evidence, since each one counts only $1/d_w$. So I read at most 100 or so friends per middle person, preferably recent and close ones, and leave out those above a very high degree. Second, I draw this sample once per middle person and store it, not once per user. Third, I calculate only what is needed: daily for people who open the app often, weekly for the others, and between the runs only for users whose surroundings have changed. In our simulation, a cap of 50 left one seventh of the paths, and the recall did not fall. I would prove the same with recorded friendships: recall of later accepted suggestions, before and after, on a split by time. Finally I check whether the slowest part is one overloaded machine with a hub. Then more machines do not help, and the hub must be divided.

**Q2 (leakage). “A new link-prediction model shows an AUC of 0.97 offline but no gain online. What do you check first?”** How the test was made. If random edges were hidden in today's graph, features such as common friends contain later events. I rebuild the test with a split by time and features from the past. If the model uses learned vectors, I also check from which graph they come, since a vector trained on today's graph contains the test edges. Next, the negatives. With random strangers almost any method looks good. I replace them by candidates that the present system really delivers. If the value now falls to, say, 0.65, the riddle is solved. If not, I compare the offline label with the online goal: perhaps the model predicts friendships that would arise without any suggestion. Such friendships count as success offline and change nothing online.

**Q3 (two sides). “The suggestions increased requests by 10 percent, but complaints about unwanted requests by 30 percent. What do you change?”** The model was trained for the click of the sender and ignores the recipient. I add the probability of acceptance and that of a report, and use the value “accepted and talking, minus the cost of a refusal”. With a cost of 0.2 and a chance of contact of 0.5, a suggestion with less than 29 percent acceptance does harm. I also include how many requests the recipient already has, and set a hard limit per week. Then I look at who complains. Often a small group receives most of the requests, famous people for instance or young women, and an average hides it. The next test measures recipients too, and assigns clusters.

**Q4 (Sybils). “Fake accounts have started to buy friendships from real users. Our trust scores no longer separate them. What changed, and what do you do?”** Trust works because a fake gets only a few attack edges. The trust that leaks grows with the number of these edges, not with the number of fakes. Buying removes the scarcity. In our simulation the separation was perfect with 0.17 attack edges per fake and no better than chance with 8. I make the edges scarce again: limits for requests from new accounts, and less weight for friendships that arose without any earlier contact. An edge gets its weight from evidence that is costly to forge, for example messages in both directions over weeks. I add signals from behaviour, such as sudden bursts of accepted requests. And I look for the sellers. A real account that suddenly accepts hundreds of strangers behaves unusually. Its edges can be ignored for the trust without punishing the person at once.

**Q5 (experiment). “A user-level test of a new suggestion model shows 1 percent more connections. The management asks what the gain will be after the launch.”** Probably more, and I can say why. A friendship started by a treated user has an end in the control group in half of the cases. In the simplest model, the treated group gains $1.5\delta$, the control group $0.5\delta$, and the test shows $\delta$, while the launch brings $2\delta$. So 1 percent could mean 2. But there may be opposite effects: if recipients can only accept a certain number, more requests displace others, and the launch brings less than the test shows. So I do not multiply. I run a test with clusters, compare it with the one per user, and report the total effect with its larger uncertainty. In the linear example of this chapter, the user-level test found one third of the total effect, the community test 92 percent.

**Q6 (launch decision). “You may choose at most three main metrics and three guardrails for a new friend-recommendation algorithm. After 14 days, monthly active users are up 5 percent (p < 0.05), engagement per user is down 3 percent (p < 0.05), and confirmed friends per daily user are up 2 percent (p = 0.07). Launch?”** *(Reported: Meta, data scientist, PracHub, 2025, in our wording.)* Main metrics: confirmed friendships per user, the share of them with contact within 14 days, and returning users. Guardrails: reports and blocks per thousand suggestions, the acceptance rate, and the requests for the ten percent of users who receive most. Each has a fixed window that starts with the first display.

Now the numbers. Engagement *per user* has fallen while there are more users. Perhaps the additional users are simply less active and pull the average down. The total is $1.05\cdot0.97=1.0185$, so 1.9 percent more. To see whether existing users are really worse off, I compare people who were active *before* the test, in both groups. This composition is fixed. The friendships with $p=0.07$ are the direct goal, and the result is not certain. In addition, monthly active users cannot be measured properly in 14 days, and the assignment per user biases the friendships. So I do not launch for everybody yet. I would extend the test with clusters. If previously active users lose nothing and the guardrails hold, I launch step by step and keep a control group for months.

**Q7 (cluster test). “Design a test for group calls in a messenger. Define exposure, clusters, and the treatment of people with contacts in other clusters. The mean cluster size is 20 and the intraclass correlation 0.05. What is the design effect? What if the size doubles and the correlation halves? When is a simple test per user biased downward, and when upward?”** *(Reported: Meta, data scientist, PracHub, 2025, in our wording.)* A call needs several people, so a treated person without treated friends has nothing. The exposure is the own assignment and the share of frequent contacts who are treated. The wanted number is the effect if everybody has the function.

For the clusters, I weight edges by messages and calls in the last weeks, remove weak ones, and use a community method with an upper limit on the size. The design effect is $1+19\cdot0.05=1.95$. With 40 and 0.025 it is $1+39\cdot0.025=1.975$, practically the same. So larger clusters cost nothing here in variance and capture more of the interference. But this holds only if the correlation really falls.

People with many contacts outside their cluster stay in the main analysis, since removing them after the fact changes the population. In a second analysis I show the effect by the share of treated contacts. The test per user is biased downward if the control group profits too: treated people call untreated ones. It is biased upward if the treatment takes something away from the control group, for example if treated people now spend their time with each other and write less to the others.

**Q8 (hot node). “Your graph store has a p99 of 5 milliseconds. Since a football star joined, some requests take 800. What do you do?”** I first separate the two possible causes. Either the *list* is too large and somebody reads it completely, or the *key* is asked too often. The log of slow requests shows it: many bytes per request, or a long queue on one machine. Against the large list: pages with an upper limit, a stored count, samples for features, and questions asked from the shorter side (“does Ana follow him?” and not “is Ana among his followers?”). Against the frequency: copies of the record on several machines and a cache for a few seconds in the asking servers. Then I look at the other jobs. The nightly path calculation has a term $d_w^2$, for a star with $10^8$ followers this is $10^{16}$. Without a cap, it will never end. And in the ranker, common friends through the star must count next to nothing.

**Q9 (GNN without gain). “We replaced hand-made graph features by a GNN. Offline it is slightly worse. The team wants more layers. Your opinion?”** More layers are not my first idea. A GNN of the usual kind gives each person one vector and cannot count common friends of a *pair*. In a ring of six people without features, all vectors are equal. If the old features included common friends, exactly this information was lost. So I put the pair features back into the ranker, next to the vectors. Then I check three things: are the negatives in training as hard as the candidates in operation? Are examples and messages separated in time? Is the sampling too coarse at the end? In our example, using all friends for the final vectors instead of ten brought the recall from 0.254 to 0.290. More layers increase the cost, because the neighbourhood explodes, and make vectors more similar. I would look at the results by group. If the GNN helps new users and hurts old ones, using both is the answer.

**Q10 (communities). “The community method finds 32 groups. A colleague has a version with a higher modularity and says it must be better.”** Not necessarily. In our example the network was built with 40 groups. A result with 42 groups and a modularity of 0.581 agreed with the truth much better than one with 32 groups and 0.588. The method joins two groups as soon as there are more friendships between them than expected by chance, $D_1D_2/(2m)$. In a large graph this is a tiny number, so small real groups disappear. I would ask what the groups are for. For an experiment, I measure how many friendships stay inside, how equal the sizes are, and how stable the result is when the calculation is repeated. For features, I measure the gain of the model. For fraud rings I would raise the resolution. Modularity is a means, not the goal.

**Q11 (deleted data). “A user deletes the account and demands that all data disappear. Where are traces in a graph system?”** The record and both directions of every edge, also in the lists of all former friends. Prepared candidate lists of other people. Caches and copies. The vector of the user, and the index in which it lies. Then the indirect traces: vectors of the friends, which were calculated with this person's features, common-friend counts, community numbers, training tables, old snapshots, and the trained model. At once, a filter before the display removes the person everywhere. Within hours or days, the edges are deleted from the stores through the log, and a marker prevents an old copy from bringing them back. The vectors of the friends change with the next regular calculation. Snapshots and training data get a maximum age. For each of these places I state the time until deletion. If a private vector per user was trained, its row is removed. Whether the model must be trained again is a question for the lawyers, and I would tell them honestly what the model can still contain.

## Exercises

**Exercise 83.1.** The users $u$ and $v$ share three friends with the degrees 5, 50 and 5,000. Calculate the number of common neighbours, the Adamic–Adar score and the resource-allocation index.

*Solution.* There are 3 common neighbours. Adamic–Adar: $1/\ln5+1/\ln50+1/\ln5000=0.621+0.256+0.117=0.994$. Resource allocation: $0.2+0.02+0.0002=0.2202$. In both, the friend with the fewest friends dominates, in the second much more strongly: 91 percent of the sum instead of 62.

**Exercise 83.2.** A user has 300 friends whose degrees average 400. How many two-hop paths start at the user? How many are read if at most 100 friends are read per friend?

*Solution.* About $300\cdot400=120{,}000$. (More exactly $300\cdot399$, if the way back to the user is not counted.) With the cap at most $30{,}000$.

**Exercise 83.3.** A GraphSAGE model with two layers samples 25 neighbours for the target and 10 for each of these. How many nodes does the calculation of one vector touch at most? How many with a third layer of 5?

*Solution.* $1+25+250=276$. With the third layer $276+1{,}250=1{,}526$.

**Exercise 83.4.** Why must a model that finds fraudulent accounts use only those labels of neighbours that were known before the moment of the prediction?

*Solution.* Labels of neighbours often arrive later than the event that is to be judged. In training they would be visible, in operation they do not exist yet. The model relies on a signal that is missing when it counts, and the offline result is too good.

**Exercise 83.5.** In a graph with a million users, 990,000 have degree 10 and 10,000 have degree 1,000. Calculate the mean degree, the mean degree of a random friend, and the mean number of two-hop paths per user. What share of the paths leads through hubs?

*Solution.* The mean is $(9.9\cdot10^6+10^7)/10^6=19.9$. The mean square is $(990{,}000\cdot100+10{,}000\cdot10^6)/10^6=10{,}099$. A random friend has $10{,}099/19.9=507$ friends on average. There are $10{,}099-19.9=10{,}079$ paths per user. Of these, $10{,}000\cdot1{,}000\cdot999/10^6=9{,}990$ lead through hubs, 99 percent.

**Exercise 83.6.** How many random walks are needed to estimate a personalized PageRank score of 0.002 with a relative standard error of 10 percent?

*Solution.* $R=(1-\pi)/(\epsilon^2\pi)=0.998/(0.01\cdot0.002)=49{,}900$. In words: 100 walkers must arrive, and only 2 of 1,000 do.

### More practice, from easy to hard

**Exercise 83.7 (easy).** A network has 50 million users and 4 billion friendships. What is the mean degree? How much memory do the bare CSR lists need?

*Solution.* The mean degree is $2\cdot4\cdot10^9/(5\cdot10^7)=160$. The lists contain $8\cdot10^9$ entries of 4 bytes, 32 gigabytes, and the starts $5\cdot10^7\cdot8$ bytes, 0.4 gigabytes. Together 32.4.

**Exercise 83.8 (easy).** Is each of these edges directed or undirected, and does it need a time: “follows”, “is married to”, “sent money to”, “bought”?

*Solution.* “Follows” is directed, with a beginning and an end. “Is married to” is undirected, also with a beginning and an end. “Sent money to” is directed and is an event with one moment and an amount. “Bought” is directed from a person to a product, thus in a bipartite graph, and is also an event.

**Exercise 83.9 (easy).** In the running club, calculate the common friends, the Jaccard coefficient and the Adamic–Adar score for Finn and Hana.

*Solution.* Finn's friends are Eva and Gus, and Hana's are the same two. So there are 2 common friends, $J=2/2=1$, and $1/\ln5+1/\ln3=0.621+0.910=1.531$. This is the strongest unconnected pair after Ben and Eva if we order by Adamic–Adar.

**Exercise 83.10 (easy).** What is the clustering coefficient of Gus? And of Finn?

*Solution.* Gus has the friends Eva, Finn and Hana. Eva and Finn are friends, Eva and Hana too, Finn and Hana not. So $2/3$. Finn has only Eva and Gus, who are friends, so 1.

**Exercise 83.11 (easy).** The true later friends of a user stand at the places 2, 10 and 60 of a list of 50 (so the last one is not in it). Calculate the recall@50 and the mean reciprocal rank, if a missing friend counts zero.

*Solution.* Recall $2/3$. MRR: $(1/2+1/10+0)/3=0.2$.

**Exercise 83.12 (easy).** A suggestion leads to a request with probability 0.10. Requests are accepted with 0.4, and accepted friends talk with 0.5. An unwanted request costs 0.2 good friendships. What is the value? Is the suggestion worth showing?

*Solution.* $0.10\cdot(0.4\cdot0.5-0.6\cdot0.2)=0.10\cdot0.08=0.008$. It is positive, so yes, but only just. The break-even acceptance rate is 29 percent.

**Exercise 83.13 (easy).** People are distributed over 20 machines at random. What share of the friendships is cut? A person has 10 friends. On how many different machines are they, on average?

*Solution.* $1-1/20=95$ percent. $20\cdot(1-0.95^{10})=20\cdot0.401=8.0$ machines.

**Exercise 83.14 (easy).** Give one reason each why a missing edge in a friendship graph does not mean “these two do not want to be friends”.

*Solution.* They may not know that the other uses the app. The suggestion may never have been shown. They may know each other well and never have thought of the button. The request may still be open. In all four cases the pair is unlabelled, not negative.

**Exercise 83.15 (medium).** Calculate one round of the simple message passing of this chapter for the feature “likes hills”, which is 1 for Dan and Gus and 0 for the others. What is Ben's value after one round, and what is Ana's after two?

*Solution.* After round 1, Ben has $0.5\cdot0+0.5\cdot\frac13=0.167$ (from Dan). Cleo has 0 (her friends Ana, Ben and Eva all have 0). Eva has $0.5\cdot\frac15=0.1$ (from Gus), and Ana has 0. After round 2, Ana has $0.5\cdot0+0.5\cdot\frac{0.167+0+0.1}{3}=0.044$. She hears of Dan through Ben and of Gus through Eva, and Dan's contribution is larger.

**Exercise 83.16 (medium).** Insert the stationary shares of a walk without restart into the balance equation, and show that each person is visited in proportion to the degree. Which value has Eva?

*Solution.* Let $\pi_v=d_v/(2m)$. In one step, $v$ receives $\sum_{w\in N(v)}\pi_w/d_w=\sum_{w\in N(v)}1/(2m)=d_v/(2m)$. So the shares do not change. For Eva $5/22=0.227$. This is why trust is divided by the degree.

**Exercise 83.17 (medium).** Two MinHash sketches with 128 positions agree at 16 of them. The two people have 200 and 300 friends. Estimate the number of common friends and its standard deviation.

*Solution.* $J=0.125$, so $c=\frac{0.125}{1.125}\cdot500=55.6$. The standard deviation of $J$ is $\sqrt{0.125\cdot0.875/128}=0.0292$. The derivative of $500J/(1+J)$ is $500/(1+J)^2=395$. So the uncertainty is $395\cdot0.0292=11.5$ friends.

**Exercise 83.18 (medium).** A sampler always reads the messages of two hubs, 10 and 30, and draws 2 of the remaining 8 neighbours, whose messages have the sum 40. Write down an unbiased estimator for the average over all 10 neighbours. Which wrong value does the simple average have in expectation?

*Solution.* Each of the 8 is included with probability $2/8$, so its weight is 4. The estimate is $(10+30+4(x_1+x_2))/10$. In expectation, $x_1+x_2$ is $2\cdot5=10$, which gives $(40+40)/10=8$, the true average $80/10$. The simple average of the four messages has the expectation $(10+30+10)/4=12.5$.

**Exercise 83.19 (medium).** The vectors for one million people are to be calculated with two layers. The mean degree is 50, and the mean square of the degree is 10,000. Compare the number of messages layer by layer with that person by person.

*Solution.* Layer by layer: $2\cdot10^6\cdot50=10^8$. Person by person: $\sum d_u$ for the second layer, $\sum d_u$ for the own first layer and $\sum d_w^2$ for the friends, $10^6\cdot(50+50+10{,}000)=1.01\cdot10^{10}$, about 101 times as many.

**Exercise 83.20 (medium).** A team removes 10 percent of the edges at random, trains DeepWalk on *all* edges, and then scores the removed pairs with the vectors. Where is the error? Is it sufficient to train DeepWalk on the remaining 90 percent?

*Solution.* The vectors have seen the test edges, since walks have crossed them. Training on 90 percent removes this direct leak. But if the 10 percent were chosen at random, the remaining edges still contain consequences of the hidden ones. For the task “predict the future”, only the split by time is right.

**Exercise 83.21 (medium).** Two communities have 60 people each, with a mean degree of 30. The network has 6 million friendships. From how many friendships between the two on does joining them increase the modularity?

*Solution.* $D_1=D_2=1{,}800$ and $2m=12\cdot10^6$. The threshold is $1{,}800^2/(12\cdot10^6)=0.27$. A single friendship is sufficient. The modularity cannot resolve groups of this size in this network.

**Exercise 83.22 (medium).** A user-level test assigns 50 percent of the users. Treated users start 0.2 additional friendships. Calculate the additional friendships per person in both groups, the difference, and the effect if everybody is treated.

*Solution.* Treated $1.5\cdot0.2=0.3$, control $0.5\cdot0.2=0.1$, difference 0.2, launch $2\cdot0.2=0.4$. The test shows half.

**Exercise 83.23 (medium).** In a cluster test with 100 users per cluster, the correlation inside the clusters is 0.02. A test per user would need 200,000 users. How many are needed now, and in how many clusters?

*Solution.* Design effect $1+99\cdot0.02=2.98$. So 596,000 users in 5,960 clusters. If the cluster test measures an effect that is twice as large, because it includes the influence of friends, only a quarter of this is needed, 149,000.

**Exercise 83.24 (medium, programming).** Write a function that finds the distance between two people with a search from both ends. Test it with the club.

*Solution.* One keeps two sets of visited people with distances and always extends the smaller border. When a new person is already known from the other side, the sum of the distances is a candidate. After the complete layer, one takes the smallest candidate.

```python
def steps_between(a, b, graph):
    """Search from both ends; always extend the smaller border by one layer."""
    if a == b:
        return 0
    seen = [{a: 0}, {b: 0}]
    border = [[a], [b]]
    while border[0] and border[1]:
        side = 0 if len(border[0]) <= len(border[1]) else 1
        mine, other = seen[side], seen[1 - side]
        found, nxt = [], []
        for p in border[side]:
            for q in graph[p]:
                if q not in mine:
                    mine[q] = mine[p] + 1
                    nxt.append(q)
                    if q in other:
                        found.append(mine[q] + other[q])
        if found:
            return min(found)
        border[side] = nxt
    return -1

club_friends = {p: set() for p in members}
for a, b, _ in CLUB:
    club_friends[a].add(b)
    club_friends[b].add(a)
assert steps_between("Dan", "Hana", club_friends) == 4
assert steps_between("Ana", "Ana", club_friends) == 0
assert steps_between("Ana", "Zoe", {**club_friends, "Zoe": set()}) == -1
everyone = [(p, q) for p in members for q in members]
together = [steps_between(p, q, club_friends) for p, q in everyone]
print("largest distance in the club:", max(together))
```

**Exercise 83.25 (medium).** Trust starts with 1 at 50 checked people and flows for 15 steps. The real region has 2 million friendships, and there are 2,000 attack edges. Estimate the share of the trust that reaches the fakes. How does it change if the attacker creates ten times as many fakes with the same number of attack edges?

*Solution.* $15\cdot2{,}000/(4\cdot10^6)=0.75$ percent. The total stays the same, and each fake gets a tenth of what it had before. The fakes sink further in the ranking.

**Exercise 83.26 (medium).** The stored candidate lists are 24 hours old. Which of the following may come from them, and which must be asked at the moment of display: the score, the block, the number of common friends in the text “7 common friends”, the photo, the deleted account?

*Solution.* The score may be old. Block and deletion must be current. The number of common friends is visible to the user, who can count, so it should be calculated again for the ten people who are shown. The photo can have a short cache, but a photo that was deleted must disappear quickly.

**Exercise 83.27 (medium, reported).** John gets three points for each common friend with a person and two for each page that both like. People whom John has blocked and people who are already his friends are excluded. Describe the query. What happens with a person who shares only pages? *(Reported: company not named, data scientist, PracHub, 2026, in our wording.)*

*Solution.* One produces two lists and joins them with `UNION ALL`: for each pair of John and a friend of a friend the value 3 per *different* common friend, and for each person who likes one of John's pages the value 2 per different page. Then one adds up per person and removes John, his friends and the blocked. With an inner join between the two lists, a person who shares only pages would disappear. In the reported example, the right answer is such a person, who shares one page with John and no friend. So one needs `UNION ALL` or a full outer join. If the two tables were joined directly with each other, the rows would multiply (3 friends and 2 pages give 6 rows), and the sums would be wrong.

**Exercise 83.28 (hard).** Show that for a random walk that stops with probability $\alpha$ in each step, the values $\pi_u(v)$ and $\pi_v(u)$ in an undirected graph are related by $d_u\thinspace\pi_u(v)=d_v\thinspace\pi_v(u)$. Check it for Ana and Dan. What is it good for?

*Solution.* A certain path $u,w_1,\dots,w_{l-1},v$ is taken with probability $\frac1{d_u}\frac1{d_{w_1}}\cdots\frac1{d_{w_{l-1}}}$. In the opposite direction the product is $\frac1{d_v}\frac1{d_{w_{l-1}}}\cdots\frac1{d_{w_1}}$. Multiplied by $d_u$ and $d_v$ respectively, both are equal. The factors for continuing and stopping, $(1-\alpha)^l\alpha$, are the same. Summing over all paths gives the statement. For $\alpha=0.3$: $3\cdot0.0353=0.106$, so $\pi_{\text{Dan}}(\text{Ana})=0.106$ with $d=1$. The program at the end confirms it. This symmetry allows one to calculate from the target instead of the source, and it is the reason why methods from both ends work.

**Exercise 83.29 (hard).** Derive that the expected degree of a random friend is $\mathbb E[d]+\mathrm{Var}(d)/\mathbb E[d]$. How large is the variance of the degrees in the Facebook data of 2011 (mean 190, mean degree at the end of a random friendship 635)?

*Solution.* Each person is the end of $d_u$ friendships and is drawn with probability $d_u/\sum d$. The expected degree is $\sum d_u^2/\sum d_u=\mathbb E[d^2]/\mathbb E[d]$. With $\mathbb E[d^2]=\mathrm{Var}(d)+\mathbb E[d]^2$ the statement follows. The variance is $190\cdot(635-190)=84{,}550$, so the standard deviation is about 291, much larger than the mean.

**Exercise 83.30 (hard).** In the independent cascade model, show with a small example that the marginal gain can fall, and explain why “live edges” prove it in general.

*Solution.* Take a chain $a-b$ with $p=1$. The set $\lbrace a\rbrace$ reaches both. Adding $b$ to the empty set brings 2, adding $b$ to $\lbrace a\rbrace$ brings 0. In general: for fixed coins, $S$ reaches the union $R(S)=\bigcup_{s\in S}R(s)$. The person $x$ adds $R(x)$ without $R(S)$. If $S\subseteq T$, then $R(S)\subseteq R(T)$, and what is left of $R(x)$ is smaller for $T$. Averages of such functions keep the property.

**Exercise 83.31 (hard).** A two-layer GNN is refreshed once per day. A user has 300 friends, each of whom has 300. In the network, 1 percent of all people get at least one new friend per day. What is the probability that the user's vector is out of date after one day, because the user or one of the friends has a new friend? (Assume independence.) What follows?

*Solution.* $1-0.99^{301}=0.951$. Practically every vector is a little out of date. So the question is not *whether* a vector is old, but how much it changes. One of 300 messages changes the average little. For people with few friends the change is large. So one refreshes them more often, or calculates their vectors at the request.

**Exercise 83.32 (hard).** You may choose between two designs for the test of a new suggestion model: 2,000 clusters of 500 users with $\rho=0.6$, or 20 countries with $\rho=0.98$. The model is $y=\beta+\tau z+\gamma e$ with $\tau=0.1$ and $\gamma=0.2$. The standard error of the first design is 0.02, that of the second 0.09. Calculate the bias and the mean squared error of both. Which one do you take?

*Solution.* The first estimates $0.1+0.2\cdot0.6=0.22$ instead of 0.30, the bias is $-0.08$. The mean squared error is $0.0064+0.0004=0.0068$. The second estimates 0.296, the bias is $-0.004$, the mean squared error $0.000016+0.0081=0.0081$. The first is a little better, although it is always too low. In addition, 20 countries are too few for a reliable standard error. One can correct the first with a second test at another $\rho$: from the two results one gets $\tau$ and $\gamma$.

**Exercise 83.33 (hard, design).** Transfer the design of this chapter to a professional network in which users want to find new jobs through contacts. What changes in the goal, the features and the measurement?

*Solution.* The goal is not the probability of knowing each other but the use of the contact. The experiments at LinkedIn show that moderately weak ties, by the number of common friends, helped most with job changes. A ranker for “most common friends” would suggest the wrong people. So one needs a value for bridges between groups: other companies, the same profession, people in recruiting. Edges have types and times (colleague from 2015 to 2019). The label “new job” comes after months and is rare, so one needs early signs such as messages and applications, and a test of whether these predict the job. Recipients with much demand, recruiters for instance, need a limit. For the privacy: a suggestion can tell the present employer that somebody is looking for a job. And the measurement runs for months with a permanent control group.

The following program checks the hand calculations of the chapter, the questions and the exercises.

```python
# The small hand calculations of this chapter.
import itertools
import math
import numpy as np

def near(x, y, tol=6e-3):
    return np.allclose(x, y, atol=tol, rtol=0)

EDGES = ["AB", "AC", "BC", "EF", "EG", "FG", "BD", "GH", "EH", "CE", "AE"]
PEOPLE = "ABCDEFGH"

def table(edges, people):
    m = np.zeros((len(people), len(people)))
    for a, b in edges:
        m[people.index(a), people.index(b)] = m[people.index(b), people.index(a)] = 1
    return m

adj8 = table(EDGES, PEOPLE)
deg8 = adj8.sum(1)
two8 = adj8 @ adj8
assert list(deg8) == [3, 3, 3, 1, 5, 2, 3, 2] and deg8.sum() == 22
# Degrees, paths, clustering, homophily, sizes.
assert (deg8 * (deg8 - 1)).sum() == 48 and near((deg8 ** 2).sum() / 22, 3.18)
closed = [(adj8 @ adj8 @ adj8)[i, i] / (deg8[i] * (deg8[i] - 1)) for i in (0, 4, 5, 6)]
assert near(closed, [2 / 3, 0.3, 1, 2 / 3])
left = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
inside = (adj8 * (left[:, None] == left[None, :])).sum() / 22
chance = (10 / 22) ** 2 + (12 / 22) ** 2
assert near([inside, chance, inside - chance], [0.82, 0.504, 0.314])
assert near([300 * math.log2(20e6), 1000 ** 2.5 / 1e7], [7276, 3.16], 1)
assert near([19.9 ** 2, 635 / 190, 15 ** 2], [396, 3.34, 225], 0.1)
assert near(0.7 ** 39, 0, 1.01e-6) and 0.7 ** 38 > 1e-6
ln = math.log
assert near([1 / ln(3), 1 / ln(5), 1 / ln(5) + 1 / ln(3)], [0.910, 0.621, 1.531])
# Finn and Hana are the second strongest unconnected pair by Adamic-Adar.
aa8 = adj8 @ np.diag([1 / ln(d) if d > 1 else 0 for d in deg8]) @ adj8
open_pairs = sorted((aa8[i, j], PEOPLE[i] + PEOPLE[j])
                    for i, j in itertools.combinations(range(8), 2) if not adj8[i, j])
assert [p for _, p in open_pairs[-2:]] == ["FH", "BE"]
# Personalized PageRank: balance, two-step part, symmetry.
walk8 = adj8 / deg8[:, None]
ppr8 = 0.3 * np.linalg.inv(np.eye(8) - 0.7 * walk8)
assert near(ppr8[0], [0.393, 0.151, 0.149, 0.035, 0.160, 0.033, 0.046, 0.033], 6e-4)
assert near([0.7 * 0.151 / 3, 0.7 * (0.16 / 5 + 0.033)], [0.035, 0.046], 6e-4)
assert np.allclose(deg8[:, None] * ppr8, (deg8[:, None] * ppr8).T)
assert near([ppr8[3, 0], 3 * ppr8[0, 3]], [0.106, 0.106], 6e-4)
assert near([0.954 / (0.01 * 0.046), 0.998 / (0.01 * 0.002)], [2074, 49900], 1)
trail, sea = 1 / 2 / 3 / 2, 1 / 2 / 3 / 3 + 1 / 2 / 2 / 3
assert near([trail, sea, math.log(10), 2.4 * 365], [0.083, 0.139, 2.30, 876], 3e-3)
# MinHash.
def from_sketch(j, total, k):
    return j / (1 + j) * total, math.sqrt(j * (1 - j) / k) * total / (1 + j) ** 2
assert near(from_sketch(0.2, 6, 1)[0], 1) and near(60 / 20240, 0.003, 1e-3)
assert near(from_sketch(0.125, 500, 128), [55.6, 11.5], 0.1)
# Embeddings, node2vec.
assert near([(1 / 22) / (3 / 22) ** 2, (1 / 22) / (3 * 5 / 22 ** 2)], [2.44, 1.47])
assert near([0.25 / 7.25, 6 / 7.25], [0.03, 0.83])
# Fair tests, ranking, strength.
assert near([(1 + 0.25 + 0.05) / 3, (0.5 + 0.1) / 3], [0.43, 0.2])
def suggestion(request, accept, talk, cost=0.2):
    return request * (accept * talk - (1 - accept) * cost)
assert near([suggestion(0.08, 0.8, 0.5), suggestion(0.2, 0.1, 0.5),
             suggestion(0.1, 0.4, 0.5), 0.2 / 0.7], [0.029, -0.026, 0.008, 0.286], 6e-4)
assert near(sum(math.exp(-a / 30) for a in (0, 30, 60)), 1.50)
assert near([1 - 6268 / 6657, 1 - 10875 / 16186], [0.06, 0.33])
# Message passing: two rounds for "runs on Sundays" and "likes hills".
def rounds(h, n):
    for _ in range(n):
        h = 0.5 * h + 0.5 * walk8 @ h
    return h
sunday = np.array([1, 0, 1, 0, 1, 0, 0, 1.0])
assert near(rounds(sunday, 1), [0.833, 0.333, 0.833, 0, 0.8, 0.25, 0.333, 0.75], 6e-4)
assert near(rounds(sunday, 2),
            [0.744, 0.444, 0.744, 0.167, 0.700, 0.408, 0.467, 0.658], 6e-4)
hills = np.array([0, 0, 0, 1, 0, 0, 1, 0.0])
assert near([rounds(hills, 1)[1], rounds(hills, 1)[4], rounds(hills, 2)[0]],
            [0.167, 0.1, 0.044], 6e-4)
ring = np.roll(np.eye(6), 1, 1) + np.roll(np.eye(6), -1, 1)
assert (ring @ ring)[0, 2] == 1 and (ring @ ring)[0, 3] == 0
# Sampling, sizes, inference.
assert near([1024 * 276, 1024 * 276 * 512 / 1e6], [282624, 145], 0.5)
four = np.array([2, 4, 6, 20])
assert four.var() == 50 and near(50 / 2 * 2 / 3, 16.7, 0.05)
pairs_of_two = [np.mean(p) for p in itertools.combinations(four, 2)]
assert near([np.mean(pairs_of_two), np.var(pairs_of_two)], [8, 16.67])
assert near(np.var([6.5, 8, 9.5]), 1.5) and near(200e6 * 1024 / 1e9, 204.8)
assert 22 + 22 + (deg8 ** 2).sum() == 114 and near(28e9 * 8 / 1e9, 224)
assert near([190 * 635, 190 * 635 / 380], [120650, 317.5])
assert 3e8 * 600 == 1.8e11
# Dividing the graph.
copies_of = lambda k, d: k * (1 - (1 - 1 / k) ** d)
assert near([copies_of(8, 1), copies_of(8, 5), copies_of(1000, 300), copies_of(20, 10)],
            [1, 3.9, 259, 8.0], 0.5) and copies_of(8, 100) > 7.99
cut_edges = lambda one: sum((a in one) != (b in one) for a, b in EDGES)
assert cut_edges("ABCD") == 2 and cut_edges("ACEG") == 6 and near(0.99 ** 100, 0.37)
# Communities and influence.
assert near([2000 ** 2 / 80_000, 1e8 / 1e11, 1800 ** 2 / 12e6], [50, 0.001, 0.27])
def reach(seeds, p=0.2):
    total = 0.0
    for bits in range(2 ** 11):
        live = [e for i, e in enumerate(EDGES) if bits >> i & 1]
        found = set(seeds)
        for _ in PEOPLE:
            for a, b in live:
                if a in found or b in found:
                    found |= {a, b}
        total += p ** len(live) * (1 - p) ** (11 - len(live)) * len(found)
    return total
assert near([reach(s) for s in "EACGB"], [2.32, 1.96, 1.96, 1.89, 1.83])
assert near([reach(s) for s in ("EB", "ED", "EA", "EG")], [3.75, 3.55, 3.43, 3.30])
best_pair = max(itertools.combinations(PEOPLE, 2), key=reach)
assert best_pair == ("B", "E")
# Trust with three fakes behind Dan.
with_fakes = table(EDGES + ["DX", "XY", "YZ", "XZ"], PEOPLE + "XYZ")
deg11, trust = with_fakes.sum(1), np.zeros(11)
trust[[0, 4]] = 0.5
for _ in range(4):
    trust = (with_fakes / deg11[:, None]).T @ trust
assert near(trust, [0.135, 0.115, 0.129, 0.052, 0.229, 0.081, 0.138, 0.081,
                    0.020, 0.009, 0.009], 6e-4)
assert near(trust / deg11, [0.045, 0.038, 0.043, 0.026, 0.046, 0.041, 0.046, 0.041,
                            0.007, 0.005, 0.005], 6e-4)
assert near([12 * 100 / 36_000, 15 * 2000 / 4e6, math.log2(3600)],
            [0.033, 0.0075, 11.81])
# Experiments.
share_in = (adj8 * (left[:, None] == left[None, :])).sum(1) / deg8
effect = lambda m, r: 1 + (m - 1) * r
assert near([share_in.mean(), 0.1 + 0.2 * 0.882, 0.275 / 0.3], [0.87, 0.276, 0.92])
assert near([effect(20, 0.05), effect(40, 0.025), effect(100, 0.02)],
            [1.95, 1.975, 2.98])
assert near([1.05 * 0.97, 0.0249 / 0.0152, 2.98 * 200, 2.98 * 2000, 2.98 * 50],
            [1.0185, 1.64, 596, 5960, 149])
bias = np.array([0.1 + 0.2 * 0.6 - 0.3, 0.1 + 0.2 * 0.98 - 0.3])
assert near(bias ** 2 + np.array([0.02, 0.09]) ** 2, [0.0068, 0.0081], 6e-5)
# The large design.
assert near([2e9 * 3e5 / 1e14, 6e14 * 8 / 1e15, 2e9 * 3e4 * 8 / 1e12], [6, 4.8, 480])
assert near([2e9 * 500 * 12 / 1e12, 300e6 / 86_400, 1e4 * 500 / 1e6], [12, 3472, 5], 1)
# Exercises.
aa1 = [1 / ln(5), 1 / ln(50), 1 / ln(5000)]
assert near(aa1 + [sum(aa1), 0.2 / 0.2202, aa1[0] / sum(aa1)],
            [0.621, 0.256, 0.117, 0.994, 0.91, 0.62])
assert near([10_099 / 19.9, 10_099 - 19.9, 9990 / 10_079], [507.5, 10_079, 0.99], 0.2)
assert near([8e9 / 5e7, 8e9 * 4 / 1e9 + 0.4, 5 / 22], [160, 32.4, 0.227])
assert near([(40 + 40) / 10, 50 / 4, 1e6 * 10_100 / 1e8], [8, 12.5, 101])
assert near([190 * 445, math.sqrt(84_550), 1 - 0.99 ** 301],
            [84_550, 290.8, 0.951], 0.1)
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Graph splits and leakage

**Fundamentals.** A graph model predicts links that will be created after January. Can it aggregate those future links when building training-time features?

**Follow-up.** Evaluate a link predictor for brand-new users. What changes from a random edge split?

### Worked solutions

**Fundamentals.** No. At the end of January these links do not exist yet. If they were used, the model would see the answer or its consequences. The right input is the snapshot of the graph that was available when the prediction would have been made, including the delay with which new links arrive in the system. The links after January are the labels, and nothing else.

**Follow-up.** I split by time and, in addition, keep the identities of the new users out of the training completely. The candidates and features are built as they would be available shortly after the registration: a short profile, perhaps an invitation, perhaps one first friend. The result for new users is reported separately from that for established users. A random edge split puts the same person into training and test at once, only with different friendships. The model already knows this person, and the test is easier than the real cold start.

## Further reading

**Predicting links.** David Liben-Nowell and Jon Kleinberg, ["The link-prediction problem for social networks"](https://doi.org/10.1002/asi.20591) (2007), compares rules based on neighbourhoods and paths. Lada Adamic and Eytan Adar, "Friends and neighbors on the Web" (2003). Tao Zhou, Linyuan Lü and Yi-Cheng Zhang, ["Predicting missing links via local information"](https://arxiv.org/abs/0901.0553) (2009), introduces the resource-allocation index. Lars Backstrom and Jure Leskovec, ["Supervised random walks"](https://arxiv.org/abs/1011.4071) (2010), learns the strength of edges so that walks lead to future friends. Juanhui Li et al., ["Evaluating graph neural networks for link prediction"](https://arxiv.org/abs/2306.10453) (2023), on easy negatives. Farimah Poursafaei et al., ["Towards better evaluation for dynamic link prediction"](https://arxiv.org/abs/2207.10128) (2022), on the strong method that only remembers.

**Structure of social networks.** Scott Feld, "Why your friends have more friends than you do" (American Journal of Sociology, 1991). Johan Ugander et al., ["The anatomy of the Facebook social graph"](https://arxiv.org/abs/1111.4503) (2011), the source of the Facebook numbers in this chapter. Lars Backstrom et al., ["Four degrees of separation"](https://arxiv.org/abs/1111.4570) (2011). Karthik Rajkumar et al., ["A causal test of the strength of weak ties"](https://digitaleconomy.stanford.edu/publication/a-causal-test-of-the-strength-of-weak-ties) (Science, 2022). Cosma Shalizi and Andrew Thomas, "Homophily and contagion are generically confounded in observational social network studies" (2011).

**Random walks and vectors.** Dániel Fogaras et al., "Towards scaling fully personalized PageRank" (Internet Mathematics, 2005), for the estimation with walks. Reid Andersen, Fan Chung and Kevin Lang, "Local graph partitioning using PageRank vectors" (2006), for the push method. Peter Lofgren et al., ["FAST-PPR"](https://arxiv.org/abs/1404.3181) (2014) and ["Personalized PageRank estimation and search: a bidirectional approach"](https://arxiv.org/abs/1507.05999) (2015). Chantat Eksombatchai et al., ["Pixie"](https://arxiv.org/abs/1711.07601) (2017, WWW 2018). Pankaj Gupta et al., "WTF: the Who to Follow service at Twitter" (WWW 2013). Bryan Perozzi et al., ["DeepWalk"](https://arxiv.org/abs/1403.6652) (KDD 2014). Aditya Grover and Jure Leskovec, ["node2vec"](https://arxiv.org/abs/1607.00653) (KDD 2016). Jiezhong Qiu et al., ["Network embedding as matrix factorization"](https://arxiv.org/abs/1710.02971) (2018). Andrei Broder, "On the resemblance and containment of documents" (1997), for the sketches.

**Graph neural networks.** Chapter 49 develops the theory. William Hamilton et al., ["Inductive representation learning on large graphs"](https://arxiv.org/abs/1706.02216) (GraphSAGE, NeurIPS 2017). Rex Ying et al., ["Graph convolutional neural networks for web-scale recommender systems"](https://arxiv.org/abs/1806.01973) (PinSage, KDD 2018). Wei-Lin Chiang et al., ["Cluster-GCN"](https://arxiv.org/abs/1905.07953) (2019). Hanqing Zeng et al., ["GraphSAINT"](https://arxiv.org/abs/1907.04931) (2020). Muhan Zhang and Yixin Chen, ["Link prediction based on graph neural networks"](https://arxiv.org/abs/1802.09691) (SEAL, 2018). Benjamin Chamberlain et al., ["Graph neural networks for link prediction with subgraph sketching"](https://arxiv.org/abs/2209.15486) (BUDDY, 2023). Emanuele Rossi et al., ["Temporal graph networks for deep learning on dynamic graphs"](https://arxiv.org/abs/2006.10637) (2020). Xinlei He et al., ["Stealing links from graph neural networks"](https://arxiv.org/abs/2005.02131) (2020).

**Systems.** Nathan Bronson et al., ["TAO: Facebook’s distributed data store for the social graph"](https://www.usenix.org/conference/atc13/technical-sessions/presentation/bronson) (USENIX ATC 2013). Joseph Gonzalez et al., ["PowerGraph"](https://www.usenix.org/conference/osdi12/technical-sessions/presentation/gonzalez) (OSDI 2012), for dividing graphs with hubs. Isabelle Stanton and Gabriel Kliot, "Streaming graph partitioning for large distributed graphs" (KDD 2012). Alon Shalita et al., ["Social Hash"](https://www.usenix.org/conference/nsdi16/technical-sessions/presentation/shalita) (NSDI 2016). Da Zheng et al., ["DistDGL"](https://arxiv.org/abs/2010.05337) (2020). Maksim Utushkin et al., ["Scaling graph neural networks for friend recommendation"](https://arxiv.org/abs/2608.27413) (VK, 2026). Tong Zhao et al., ["GiGL"](https://arxiv.org/abs/2502.15054) (Snapchat, 2025). Jiahui Shi et al., ["Embedding based retrieval in friend recommendation"](https://research.snap.com/publications/embedding-based-retrieval-in-friend-recommendation.html) (Snapchat, SIGIR 2023). Fedor Borisyuk et al., ["LiGNN: graph neural networks at LinkedIn"](https://arxiv.org/abs/2402.11139) (KDD 2024).

**Communities, influence, fakes, experiments.** Vincent Blondel et al., ["Fast unfolding of communities in large networks"](https://arxiv.org/abs/0803.0476) (Louvain, 2008). Vincent Traag et al., ["From Louvain to Leiden"](https://arxiv.org/abs/1810.08473) (2019). Santo Fortunato and Marc Barthélemy, "Resolution limit in community detection" (2007). David Kempe, Jon Kleinberg and Éva Tardos, "Maximizing the spread of influence through a social network" (KDD 2003). Qiang Cao et al., ["Aiding the detection of fake accounts in large scale social online services"](https://www.usenix.org/conference/nsdi12/technical-sessions/presentation/cao) (SybilRank, NSDI 2012). Johan Ugander et al., ["Graph cluster randomization: network exposure to multiple universes"](https://arxiv.org/abs/1305.6979) (KDD 2013). Dean Eckles et al., ["Design and analysis of experiments in networks"](https://arxiv.org/abs/1404.7530) (2014). Brian Karrer et al., ["Network experimentation at scale"](https://arxiv.org/abs/2012.08591) (Facebook, 2020).

**Recent work.** Shenyang Huang et al., ["Temporal Graph Benchmark for machine learning on temporal graphs"](https://arxiv.org/abs/2307.01026) (NeurIPS 2023), and Julia Gastinger et al., ["TGB 2.0"](https://arxiv.org/abs/2406.09639) (2024). Matthias Fey et al., ["Relational deep learning"](https://arxiv.org/abs/2312.04615) (2023). Google Research, ["Graph foundation models for relational data"](https://research.google/blog/graph-foundation-models-for-relational-data/) (July 2025). Maya Bechler-Speicher et al., ["Billion-scale graph foundation models"](https://arxiv.org/abs/2602.04768) (GraphBFF, 2026). Yuanlin Wen et al., ["HardwareDx"](https://arxiv.org/abs/2611.23398) (Google, 2026). Kayla Duskin et al., ["Echo chambers in the age of algorithms"](https://arxiv.org/abs/2404.06422) (2024). Antonio Ferrara et al., ["Link recommendations: their impact on network structure and minorities"](https://arxiv.org/abs/2205.06048) (2022).

**What was checked.** The abstracts of all papers that are linked to arXiv were read in December 2026. Parts of the full text were read for the Facebook study of 2011, for SybilRank, for TAO, for the VK paper and for the Twitter paper. For the papers by Liben-Nowell and Kleinberg, Feld, Fogaras, Andersen, Broder, Stanton and Kliot, Shalizi and Thomas, and Fortunato and Barthélemy, the abstracts were read in the database OpenAlex, and the abstract of Kempe et al. in the paper itself. The pages of Snapchat, Google, Stanford and USENIX were read as machine-made summaries, and so were the abstracts of PowerGraph and Social Hash. For Adamic and Adar no abstract was found. The formula is standard, and the statements about it are derived here. The guarantee of the greedy method and the bounds for push and SybilRank are derived in the text in a simplified form. The complete theorems have more conditions.

The questions marked as reported come from PracHub: [people you may know](https://prachub.com/interview-questions/design-a-people-you-may-know-friend-recommendation-system), [the launch of a friend recommendation](https://prachub.com/interview-questions/measure-a-friend-recommendation-launch) and [a test with clusters](https://prachub.com/interview-questions/design-cluster-randomized-test-under-network-effects) (Meta), [steps between two people](https://prachub.com/interview-questions/find-degrees-of-connection-in-a-linkedin-graph) (Liftoff), [followers of followers](https://prachub.com/interview-questions/calculate-second-degree-followers-for-each-youtuber) (Databricks), and, without a company, [friends of friends with blocks](https://prachub.com/coding-questions/recommend-friends-of-friends-with-mutual-friend-counts-excluding-direct-friends-and-blocked-users) and [points for potential friends](https://prachub.com/interview-questions/rank-candidate-friends-from-mutual-connections). Their origin was not verified, the wording here is ours, and so are the answers. The years are those shown on the pages, which need not be the years of the interviews.
