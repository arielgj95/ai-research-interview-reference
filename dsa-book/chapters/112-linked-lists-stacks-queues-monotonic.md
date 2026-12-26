# Linked lists, stacks, queues, deques, and monotonic structures

Take a pile of plates and a line of people at a counter. From the pile you take the plate that was put there last. From the line, the person who came first is served first. Both are collections with one simple rule about who leaves next, and this rule is often all that a problem needs. A bracket must be closed before the brackets around it, so brackets behave like plates. The pages of a cache are thrown out in the order in which they were last used, so they behave like a line in which people sometimes move back to the end.

This chapter has three parts. The first is about **linked lists**, in which every element knows only its neighbour. Here the difficulty is not to find an idea but to change arrows without losing the rest of the list. The second is about **stacks and queues**: what is waiting, and who is next? The third asks one more question: *can a new element make a waiting one useless for ever?* If it can, we throw the waiting one away at once. This gives the monotonic stack and the monotonic deque, which turn many quadratic programs into linear ones.

## How the problems are presented

The form is that of Chapter 111. Each problem has its own heading with everything about it: the task, a simple correct program, the observation that saves work, the better program, a small input followed through it line by line, the reason why it is right, its cost, mistakes that people make, and common changes of the question. The step tables were produced by programs and not by hand, and all wrong versions were really executed.

The programs build on each other: a later one may use a name that an earlier one has defined. Only blocks that begin with `# fragment` cannot be run, because they show a pattern with gaps.

The tests use the same helper as in Chapter 111. It runs the fast and the slow program on many small random inputs and stops at the first difference.

```python
import copy
import itertools
import math
import random
from collections import Counter, OrderedDict, defaultdict, deque

rng = random.Random(112)


def compare(fast, slow, make_input, trials=400):
    """Run both functions on random inputs and stop at the first difference."""
    for _ in range(trials):
        args = make_input()
        # Some functions change their input, so each one gets its own copy.
        expected = slow(*copy.deepcopy(args))
        result = fast(*copy.deepcopy(args))
        assert result == expected, (args, result, expected)


def random_list(low, high, longest, shortest=0):
    length = rng.randint(shortest, longest)
    return [rng.randint(low, high) for _ in range(length)]


def random_text(letters, longest, shortest=0):
    length = rng.randint(shortest, longest)
    return "".join(rng.choice(letters) for _ in range(length))
```

The function `make_input` returns a tuple with the arguments of one call.

## Linked lists

A **singly linked list** is a chain of nodes. Each node holds a value and a reference to the next node, called `next`. In the last node, `next` is `None`. We hold the list by a reference to its first node, the **head**. The empty list is simply `None`.

```text
head
 |
 4 -> 7 -> 1 -> None
```

The nodes may lie anywhere in memory, unlike the elements of an array. This has a disadvantage and an advantage. The disadvantage is that we cannot jump to a position. To reach the third node we must go through the first two, so access by position costs $O(n)$. The advantage is that nothing has to be shifted. If we already stand at a node, a new node can be inserted after it, or the next one removed, by changing one or two arrows, in $O(1)$. Finding the place still costs $O(n)$.

How do you recognize these problems? The word "list" with "nodes" says it. In most of them no clever algorithm is needed. The interviewer wants to see whether you can change arrows in the right order, whether you treat the head and the end correctly, and whether you do it with $O(1)$ extra memory. For almost every problem there is a simple solution that copies all values into a Python list. Say it first. It is correct, it costs $O(n)$ memory, and it is a good test for the real solution.

### Nodes, and helpers to build and print lists

The class has two fields. We use the names `val` and `next`, which are common on practice sites.

```python
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


def build(values):
    head = None
    for value in reversed(values):
        head = ListNode(value, head)
    return head


def to_list(head, limit=1000):
    values = []
    node = head
    while node is not None:
        if len(values) == limit:
            raise ValueError("too many nodes: probably a cycle")
        values.append(node.val)
        node = node.next
    return values


def show(head):
    return " -> ".join([str(value) for value in to_list(head)] + ["None"])
```

Building is easiest from the back. For `build([4, 7, 1])`:

| `value` | `head` before | `head` after `ListNode(value, head)` |
|---|---|---|
| 1 | `None` | `1 -> None` |
| 7 | `1 -> None` | `7 -> 1 -> None` |
| 4 | `7 -> 1 -> None` | `4 -> 7 -> 1 -> None` |

Each new node points to the list that exists already and becomes its head. The function `to_list` contains the most important loop of this chapter, the walk: start at the head, do something, go to `node.next`, stop at `None`. Its limit protects us. A wrong program can easily create a ring, and a walk through a ring never ends. (For lists with more than 1,000 nodes, pass a larger limit.)

The tests need functions that take and return ordinary lists of values. The next helper turns a function on nodes into one on values.

```python
def on_values(function):
    """f(head, ...) -> head becomes f(values, ...) -> values."""
    def wrapped(values, *rest):
        return to_list(function(build(values), *rest))
    return wrapped


assert to_list(build([])) == []
assert show(build([4, 7, 1])) == "4 -> 7 -> 1 -> None"
```

**Insert a node.** Let the list be A → B, and let a new node N go between them. Two arrows must change.

```python
def insert_after(node, new_node):
    new_node.next = node.next
    node.next = new_node
```

First N points to B, then A points to N. In the wrong order, A points to N first. The only reference to B was in `A.next`, and it has just been overwritten. The next line, `N.next = A.next`, now makes N point to itself. B is lost, and the list has become a ring. A simple rule prevents this: *first connect the new node to the old ones, then let the old ones point to it.*

**Delete a node.** To remove a node we must change the arrow of the node *before* it: `node.next = node.next.next` removes the node after `node`. A singly linked list has no way back. If a node must be removed and only this node itself is known, a **doubly linked list** helps. It has a second reference, `prev`, and a known node is removed by joining its two neighbours: `node.prev.next = node.next` and `node.next.prev = node.prev`. The LRU cache later in this chapter needs this.

There is a well-known trick question here: delete a node from a *singly* linked list, given only a reference to this node, which is not the last one. We cannot remove the node, but we can copy the next node into it and remove the next one.

```python
def delete_this_node(node):
    node.val = node.next.val
    node.next = node.next.next


letters = build(["a", "b", "c"])
insert_after(letters, ListNode("n"))
assert to_list(letters) == ["a", "n", "b", "c"]
delete_this_node(letters.next)
assert to_list(letters) == ["a", "b", "c"]
```

In the example, the node with "n" gets the value "b", and the old node with "b" is bypassed. Say what is wrong with this trick too: whoever holds a reference to the old "b" node now holds a node outside the list. And it cannot delete the last node.

**The same node, or an equal value?** Two different nodes can hold the same value. In the list 7 → 7 there are two nodes and one value. If an algorithm asks "have I been at this node before?", it must compare the nodes themselves, with `a is b`, and not `a.val == b.val`. A set of nodes works too, since Python compares objects by identity unless the class defines something else.

**Say what each reference means.** Before writing code, state in words what every variable stands for, and keep this true after every round. Such a statement is called an **invariant**. For reversing a list it could be: "`previous` is the first node of the part that is already reversed, and `current` is the first node that has not been processed." This helps against the three usual mistakes. The rest of the list is lost because `next` was overwritten before it was saved. Two arrows are changed in the wrong order. Or the head changes, and the function returns the old one.

### Dummy nodes

The task is to remove all nodes with a given value. From 7 → 7 → 2 → 7 → 5 and the value 7, the list 2 → 5 should remain.

To remove a node we need the node before it. The head has none, so the direct program needs a special case.

```python
def remove_value_two_cases(head, val):
    while head is not None and head.val == val:
        head = head.next
    node = head
    while node is not None and node.next is not None:
        if node.next.val == val:
            node.next = node.next.next
        else:
            node = node.next
    return head
```

This is correct, but the work is described twice, once for the head and once for the rest. We avoid this by putting an artificial node in front, a **dummy** node. Now every real node has a node before it, and one piece of code handles all cases. The result begins at `dummy.next`.

```python
def remove_value(head, val):
    dummy = ListNode(0, head)
    previous = dummy
    while previous.next is not None:
        if previous.next.val == val:
            # previous stays: its new neighbour has not been examined.
            previous.next = previous.next.next
        else:
            previous = previous.next
    return dummy.next
```

In the table, `D` is the dummy.

| kept so far, ending at `previous` | `previous.next.val` | decision | list behind the dummy afterwards |
|---|---|---|---|
| `D` | 7 | remove it, `previous` stays | `7 -> 2 -> 7 -> 5 -> None` |
| `D` | 7 | remove it, `previous` stays | `2 -> 7 -> 5 -> None` |
| `D` | 2 | keep it, move `previous` | `2 -> 7 -> 5 -> None` |
| `D -> 2` | 7 | remove it, `previous` stays | `2 -> 5 -> None` |
| `D -> 2` | 5 | keep it, move `previous` | `2 -> 5 -> None` |

Notice that `previous` moves only when the next node is *kept*. After a deletion a new node stands behind `previous`, and nobody has looked at it yet. Exercise 112.13 shows what happens if `previous` moves in both cases. The invariant is: all nodes up to and including `previous` are kept nodes, in their old order, and everything behind them has not been examined. Each round removes or passes one node, so the time is $O(n)$ and the extra memory $O(1)$.

The most frequent mistake with a dummy is to end with `return head`. If the first node was removed, `head` still refers to it. For 7 → 2 and the value 7 the wrong program returns `7 -> 2 -> None` instead of `2 -> None`.

Use a dummy whenever the first node of the result may differ from the first node of the input: when removing, merging, splitting or reversing a part.

```python
def remove_value_slow(values, val):
    return [value for value in values if value != val]


compare(on_values(remove_value), remove_value_slow,
        lambda: (random_list(0, 3, 8), rng.randint(0, 3)))
compare(on_values(remove_value_two_cases), remove_value_slow,
        lambda: (random_list(0, 3, 8), rng.randint(0, 3)))
```

### Remove duplicates from a sorted list

The list is sorted, and every value should remain once: 1 → 1 → 2 → 3 → 3 becomes 1 → 2 → 3. The first node always stays, so no dummy is needed. Because equal values stand together, it is enough to compare neighbours.

```python
def keep_one_of_each(head):
    node = head
    while node is not None and node.next is not None:
        if node.next.val == node.val:
            node.next = node.next.next
        else:
            node = node.next
    return head
```

| `node` | `node.next` | decision | list afterwards |
|---|---|---|---|
| 1 | 1 | equal: remove the next one | `1 -> 2 -> 3 -> 3 -> None` |
| 1 | 2 | different: move on | `1 -> 2 -> 3 -> 3 -> None` |
| 2 | 3 | different: move on | `1 -> 2 -> 3 -> 3 -> None` |
| 3 | 3 | equal: remove the next one | `1 -> 2 -> 3 -> None` |

This takes $O(n)$ time and $O(1)$ memory. Again `node` stays after a deletion. If it always moved on, 1 → 1 → 1 would become `1 -> 1 -> None`.

**Remove every value that occurs more than once.** Now 1 → 1 → 2 → 3 → 3 becomes 2. The first node may disappear, so we need a dummy. We stand before a group of equal values, look whether it has more than one node, and if so jump over the whole group.

```python
def keep_unique_only(head):
    dummy = ListNode(0, head)
    previous = dummy
    while previous.next is not None:
        last = previous.next
        while last.next is not None and last.next.val == last.val:
            last = last.next
        if last is previous.next:
            # The group has one node: keep it.
            previous = last
        else:
            previous.next = last.next
    return dummy.next
```

| kept so far | group | decision | list afterwards |
|---|---|---|---|
| `D` | `1 -> 1` | several nodes: remove all | `2 -> 3 -> 3 -> None` |
| `D` | `2` | one node: keep it | `2 -> 3 -> 3 -> None` |
| `D -> 2` | `3 -> 3` | several nodes: remove all | `2 -> None` |

Each node is visited by `last` once, so this is $O(n)$ too. Exercise 112.13 and Question Q2 treat related cases, among them the list that is not sorted.

```python
compare(on_values(keep_one_of_each), lambda a: sorted(set(a)),
        lambda: (sorted(random_list(0, 4, 8)),))
compare(on_values(keep_unique_only),
        lambda a: [value for value in a if a.count(value) == 1],
        lambda: (sorted(random_list(0, 4, 8)),))
```

### Reversal

Reverse a list: 1 → 2 → 3 becomes 3 → 2 → 1. This is the most important operation here, because many harder problems use it. Ask whether the old list may be changed. Usually it may, and the nodes should be used again.

The simple program copies the values and builds a new list from them.

```python
def reverse_with_copy(head):
    return build(to_list(head)[::-1])
```

It is correct and needs $O(n)$ extra memory. But no value has to move at all. Only the arrows must point the other way. So walk through the list and turn each arrow round. When the arrow of a node is turned, the way to the next node is gone, so it must be saved before.

```python
def reverse(head):
    previous = None
    current = head
    while current is not None:
        # Save the way forward before the arrow is changed.
        following = current.next
        current.next = previous
        previous = current
        current = following
    return previous
```

Each line of the table shows the state at the beginning of a round, and the last line the state after the loop.

| `previous` (reversed part) | `current` (rest) | what the round does |
|---|---|---|
| `None` | `1 -> 2 -> 3 -> None` | let 1 point to None |
| `1 -> None` | `2 -> 3 -> None` | let 2 point to 1 |
| `2 -> 1 -> None` | `3 -> None` | let 3 point to 2 |
| `3 -> 2 -> 1 -> None` | `None` | end: return `previous` |

The list is always in two pieces. `previous` is the head of the reversed piece and `current` is the head of the rest. Each round moves one node from the front of the rest to the front of the reversed piece. At the end the rest is empty, and `previous` is the head of the complete reversed list. For an empty list the loop does not run and `None` is returned. The time is $O(n)$ and the memory $O(1)$.

Two mistakes are common. If the arrow is turned before the way forward is saved, that is, if the first two lines of the loop are exchanged, `following` is `previous`, the walk ends after the first node, and 1 → 2 → 3 becomes `1 -> None`. If the function returns `current` instead of `previous`, it always returns the empty list, because `current` is `None` when the loop ends.

**The recursive version.** Interviewers like to ask for it as a second solution. Suppose that everything behind the head is already reversed. For 1 → 2 → 3 this gives 3 → 2, and node 1 still points to node 2, which is now the *last* node of the reversed part. So `head.next` is the node that must point to the head.

```python
def reverse_recursive(head):
    if head is None or head.next is None:
        return head
    new_head = reverse_recursive(head.next)
    head.next.next = head
    head.next = None
    return new_head
```

The calls go down to the last node and do their work on the way back. The table shows this way back.

| `head` | `new_head`, the reversed rest | `head.next.next = head` | result after `head.next = None` |
|---|---|---|---|
| 2 | `3 -> None` | 3 points to 2 | `3 -> 2 -> None` |
| 1 | `3 -> 2 -> None` | 2 points to 1 | `3 -> 2 -> 1 -> None` |

Without the line `head.next = None`, the old head keeps its arrow to node 2, and node 2 points to it: a ring. The printing helper then stops with `ValueError`. The recursion uses one function call per node, so $O(n)$ memory, and Python stops at about 1,000 nested calls. Use the loop unless recursion is asked for.

```python
compare(on_values(reverse), lambda a: a[::-1], lambda: (random_list(0, 9, 8),))
compare(on_values(reverse_recursive), lambda a: a[::-1],
        lambda: (random_list(0, 9, 8),))
compare(on_values(reverse_with_copy), lambda a: a[::-1],
        lambda: (random_list(0, 9, 8),))
```

### Reverse a part of a list

Reverse only the nodes from position `first` to position `last`, counted from 1. For 1 → 2 → 3 → 4 → 5 and the positions 2 to 4 the result is 1 → 4 → 3 → 2 → 5. The simple solution uses a copy of the values and a slice, as in the test below. In place, it can be done in one walk.

Go to the node before the part, and call it `before`. The first node of the part, here 2, will end up as its last one, so call it `tail`. Now repeat: take the node directly behind `tail` and put it directly behind `before`. This is called **head insertion**. With `last - first` such moves the part is reversed.

```python
def reverse_between(head, first, last):
    dummy = ListNode(0, head)
    before = dummy
    for _ in range(first - 1):
        before = before.next
    tail = before.next
    for _ in range(last - first):
        moved = tail.next
        # Take the node out of its place ...
        tail.next = moved.next
        # ... and put it at the front of the part.
        moved.next = before.next
        before.next = moved
    return dummy.next
```

| `before` | `tail` | `moved` | list before the move | list after it |
|---|---|---|---|---|
| 1 | 2 | 3 | `1 -> 2 -> 3 -> 4 -> 5 -> None` | `1 -> 3 -> 2 -> 4 -> 5 -> None` |
| 1 | 2 | 4 | `1 -> 3 -> 2 -> 4 -> 5 -> None` | `1 -> 4 -> 3 -> 2 -> 5 -> None` |

The node `tail` never changes. It only moves back as other nodes are put in front of it. The invariant is: the nodes from `before.next` to `tail` are the reversed beginning of the part, and `tail.next` is the first node that has not been moved. Each move changes three arrows, so the time is $O(\text{last})$ and the memory $O(1)$.

A typical mistake is to write `moved.next = tail` in place of `moved.next = before.next`. With one move there is no difference, because then `tail` *is* the front of the part. With two moves a node is lost: the example becomes `1 -> 4 -> 2 -> 5 -> None`. Therefore test this function with a part of at least three nodes. The dummy is needed for parts that begin at position 1.

```python
def reverse_between_slow(values, first, last):
    return values[:first - 1] + values[first - 1:last][::-1] + values[last:]


def list_and_part():
    values = random_list(0, 9, 8, shortest=1)
    first = rng.randint(1, len(values))
    return values, first, rng.randint(first, len(values))


compare(on_values(reverse_between), reverse_between_slow, list_and_part)
```

### Reverse in groups of k

Reverse every block of `k` nodes. If fewer than `k` nodes are left at the end, they stay as they are. For 1 → 2 → 3 → 4 → 5 and `k = 2` the result is 2 → 1 → 4 → 3 → 5. Ask what should happen to an incomplete block, since both rules exist. We assume that `k` is at least 1.

The parts are known: find out whether `k` nodes are left, reverse them, and connect the block on both sides. Counting *before* reversing matters. If you find out in the middle of a block that nodes are missing, you must turn it back.

```python
def reverse_k_group(head, k):
    dummy = ListNode(0, head)
    before = dummy
    while True:
        # Find the last node of the next block.
        last = before
        for _ in range(k):
            last = last.next
            if last is None:
                return dummy.next
        after = last.next
        # Reverse the block; its first node will point to `after`.
        previous = after
        current = before.next
        while current is not after:
            following = current.next
            current.next = previous
            previous = current
            current = following
        # The old first node is now the end of the block.
        block_end = before.next
        before.next = last
        before = block_end
```

Compare the inner loop with the plain reversal. There are only two changes. `previous` starts as `after` and not as `None`, so the block is connected on its right side at once. And the loop stops at `after` and not at `None`.

| `before` | block | `after` | list after the block is reversed |
|---|---|---|---|
| D | 1 to 2 | 3 | `2 -> 1 -> 3 -> 4 -> 5 -> None` |
| 1 | 3 to 4 | 5 | `2 -> 1 -> 4 -> 3 -> 5 -> None` |

In the third round only node 5 is left. The search for a second node reaches `None`, and the function returns. Every node is visited twice, once when counting and once when reversing, so the time is $O(n)$, and the memory is $O(1)$. A recursive version is shorter but uses memory for $n/k$ calls.

The usual mistake is in the last three lines. After `before.next = last`, the old first node can no longer be reached through `before.next`, so it must be saved first. If the last line is `before = last`, the next block begins inside the block that has just been reversed. Node 1 is then moved again and again, and the example becomes `2 -> 3 -> 4 -> 5 -> 1 -> None`.

**Swap neighbours.** The question "exchange every two neighbouring nodes" is the case `k = 2`.

**Reverse the incomplete block too.** Then no counting is needed in advance. Reverse up to `k` nodes and stop early if the list ends.

```python
def reverse_all_groups(head, k):
    dummy = ListNode(0, head)
    before = dummy
    while before.next is not None:
        block_end = before.next
        previous = None
        current = block_end
        for _ in range(k):
            if current is None:
                break
            following = current.next
            current.next = previous
            previous = current
            current = following
        before.next = previous
        block_end.next = current
        before = block_end
    return dummy.next
```

For 1 → 2 → 3 → 4 → 5 and `k = 2` or `k = 3`, compare the two rules:

| `k` | incomplete block stays | incomplete block is reversed |
|---|---|---|
| 2 | `2 -> 1 -> 4 -> 3 -> 5 -> None` | `2 -> 1 -> 4 -> 3 -> 5 -> None` |
| 3 | `3 -> 2 -> 1 -> 4 -> 5 -> None` | `3 -> 2 -> 1 -> 5 -> 4 -> None` |

```python
def reverse_groups_slow(values, k, incomplete_too):
    result = []
    for start in range(0, len(values), k):
        block = values[start:start + k]
        if len(block) == k or incomplete_too:
            block = block[::-1]
        result += block
    return result


list_and_k = lambda: (random_list(0, 9, 10), rng.randint(1, 4))
compare(on_values(reverse_k_group),
        lambda a, k: reverse_groups_slow(a, k, False), list_and_k)
compare(on_values(reverse_all_groups),
        lambda a, k: reverse_groups_slow(a, k, True), list_and_k)
```

### Merging two sorted lists

Two sorted lists should become one sorted list, using the same nodes. From 2 → 4 and 2 → 3 → 6 we want 2 → 2 → 3 → 4 → 6. The simple program collects all values and sorts them, in $O(n\log n)$ for $n$ values together. It forgets that both lists are already sorted. The smallest of all values must be one of the two heads, so one comparison finds it. After it has been taken away, the same is true again.

We build the result behind a dummy and keep a reference `tail` to its last node.

```python
def merge_sorted(first, second):
    dummy = ListNode()
    tail = dummy
    while first is not None and second is not None:
        # On a tie take from the first list; this keeps the merge stable.
        if first.val <= second.val:
            tail.next = first
            first = first.next
        else:
            tail.next = second
            second = second.next
        tail = tail.next
    # At most one list still has nodes. They are already connected.
    if first is not None:
        tail.next = first
    else:
        tail.next = second
    return dummy.next
```

| rest of `first` | rest of `second` | comparison | attached |
|---|---|---|---|
| `2 -> 4 -> None` | `2 -> 3 -> 6 -> None` | 2 <= 2: yes | 2 from the first list |
| `4 -> None` | `2 -> 3 -> 6 -> None` | 4 <= 2: no | 2 from the second list |
| `4 -> None` | `3 -> 6 -> None` | 4 <= 3: no | 3 from the second list |
| `4 -> None` | `6 -> None` | 4 <= 6: yes | 4 from the first list |

After the loop the first list is empty, and the rest of the second one, here the node 6, is attached with a *single* assignment, however long it is. Everything up to `tail` is sorted and at most as large as everything that remains; this is the invariant. The time is $O(m+n)$ for lists of length $m$ and $n$, and the extra memory is $O(1)$.

If the last step is forgotten, the rest is lost: the wrong program returns `2 -> 2 -> 3 -> 4 -> None`. **Stable** means that of two equal values the one from the first list comes first. This matters if the values are keys of larger records, and it is why the comparison is `<=`. With `<` the values in the result are the same, so a test with plain numbers cannot find this error.

Merging $k$ sorted lists uses this function as a building block, or a heap. Chapter 115 explains both, under "Merge linked lists in pairs" and in the section before it. Merging two *arrays* in place is in Chapter 111.

```python
def merge_values(first, second):
    return to_list(merge_sorted(build(first), build(second)))


compare(merge_values, lambda a, b: sorted(a + b),
        lambda: (sorted(random_list(0, 6, 6)), sorted(random_list(0, 6, 6))))
```

### Add two numbers

Two numbers are stored as lists of digits, with the *last* digit first. So 5 → 6 means 65, and 7 → 9 → 9 means 997. Return the sum in the same form. Here 65 + 997 = 1062, so the result is 2 → 6 → 0 → 1.

One could turn both lists into integers, add, and turn the sum back. In Python this works, because its integers have no limit. In most languages it fails beyond 19 digits, and the interviewer wants to see the addition itself. It is the addition from school: add the two digits and the carry, write the last digit of the result, carry the rest. The digits already come in the convenient order.

```python
def add_two_numbers(first, second):
    dummy = ListNode()
    tail = dummy
    carry = 0
    while first is not None or second is not None or carry > 0:
        total = carry
        if first is not None:
            total += first.val
            first = first.next
        if second is not None:
            total += second.val
            second = second.next
        tail.next = ListNode(total % 10)
        tail = tail.next
        carry = total // 10
    return dummy.next
```

| digit of `first` | digit of `second` | carry in | `total` | digit written | carry out |
|---|---|---|---|---|---|
| 5 | 7 | 0 | 12 | 2 | 1 |
| 6 | 9 | 1 | 16 | 6 | 1 |
| none | 9 | 1 | 10 | 0 | 1 |
| none | none | 1 | 1 | 1 | 0 |

The loop continues while *any* of three things remains: digits in the first list, digits in the second, or a carry. In the third line the first list is already empty, and it counts as 0. In the last line both lists are empty, and only the carry is left. If the condition `carry > 0` is forgotten, this digit is lost and the result is `2 -> 6 -> 0 -> None`, which means 62. The time is $O(\max(m,n))$, and the new list has at most one digit more than the longer input.

If the digits come with the *first* digit first, the addition must begin at the ends of the lists. Exercise 112.5 does this with two stacks, and Exercise 112.15 adds 1 with constant memory.

```python
def digits_of(number):
    return [int(digit) for digit in reversed(str(number))]


def add_values(a, b):
    return to_list(add_two_numbers(build(digits_of(a)), build(digits_of(b))))


assert add_values(342, 465) == [7, 0, 8]
compare(add_values, lambda a, b: digits_of(a + b),
        lambda: (rng.randrange(10**4), rng.randrange(10**rng.randint(1, 6))))
```

### Partition a list

Given a value `x`, rearrange the nodes so that all values below `x` come before the others, and keep the old order within each group. For 1 → 4 → 3 → 2 → 5 → 2 and `x = 3` the result is 1 → 2 → 2 → 4 → 3 → 5.

Moving nodes about within one list is confusing. Build *two* lists, each with its own dummy, and join them at the end.

```python
def partition_list(head, x):
    small_dummy = ListNode()
    large_dummy = ListNode()
    small_tail = small_dummy
    large_tail = large_dummy
    node = head
    while node is not None:
        if node.val < x:
            small_tail.next = node
            small_tail = node
        else:
            large_tail.next = node
            large_tail = node
        node = node.next
    # The last large node may still point to a small one.
    large_tail.next = None
    small_tail.next = large_dummy.next
    return small_dummy.next
```

| `node` | goes to | small part | large part |
|---|---|---|---|
| 1 | small | `1` | empty |
| 4 | large | `1` | `4` |
| 3 | large | `1` | `4 -> 3` |
| 2 | small | `1 -> 2` | `4 -> 3` |
| 5 | large | `1 -> 2` | `4 -> 3 -> 5` |
| 2 | small | `1 -> 2 -> 2` | `4 -> 3 -> 5` |

The line `large_tail.next = None` looks unnecessary, and it is the one that is forgotten. The last large node is 5, and in the original list it points to the last 2. This 2 is now the end of the small part, which points to 4. Without the line the walk goes 1, 2, 2, 4, 3, 5, 2, 4, and so on for ever; our helper reports `ValueError`. With it, the time is $O(n)$, the memory $O(1)$, and the order within each group is kept, since nodes are only ever added at the end.

**Odd and even positions.** The same idea solves another question: put the nodes at the positions 1, 3, 5, … first, followed by those at 2, 4, 6, …. The two lists can be built without dummies, because positions alternate.

```python
def odd_even_list(head):
    if head is None:
        return None
    odd = head
    even = head.next
    first_even = even
    while even is not None and even.next is not None:
        odd.next = even.next
        odd = odd.next
        even.next = odd.next
        even = even.next
    odd.next = first_even
    return head
```

For the letters a → b → c → d → e, the table shows both chains at the beginning of each round.

| odd chain | even chain | what the round does |
|---|---|---|
| `a` | `b` | c joins the odd chain, d the even chain |
| `a -> c` | `b -> d` | e joins the odd chain, nothing the even chain |

After the loop `odd` is the last node at an odd position, and it is connected to `first_even`, which was saved at the beginning. The result is a → c → e → b → d. Note that the question is about positions and not about values. For an even number of nodes the loop ends because `even.next` is `None`, for an odd number because `even` itself is `None`.

```python
compare(on_values(partition_list),
        lambda a, x: [v for v in a if v < x] + [v for v in a if v >= x],
        lambda: (random_list(0, 6, 9), rng.randint(0, 7)))
compare(on_values(odd_even_list), lambda a: a[::2] + a[1::2],
        lambda: (random_list(0, 9, 9),))
```

## Fast and slow pointers

Two pointers that walk through a list in different ways can answer questions for which we would otherwise need the length, or a set of visited nodes. There are two forms. Either one pointer moves faster than the other, or one starts earlier and keeps a fixed distance. In both forms the memory is $O(1)$.

You recognize the family by words such as "middle", "n-th from the end", "cycle", "second half", and by the demand for constant memory or a single pass.

```python
# fragment
slow = fast = head
while fast is not None and fast.next is not None:
    slow = slow.next
    fast = fast.next.next
```

The condition tests both nodes that `fast` is about to step over. In this order it never reads `None.next`.

### The middle of a list

Return the middle node. With 1 → 2 → 3 it is node 2. With four nodes there are two middle nodes, 2 and 3, so ask which one is wanted. The simple program walks twice: count the nodes, then go half the way.

```python
def length_of(head):
    length = 0
    node = head
    while node is not None:
        length += 1
        node = node.next
    return length


def find_middle_two_passes(head):
    node = head
    for _ in range(length_of(head) // 2):
        node = node.next
    return node
```

In one pass, let `slow` make one step and `fast` two. When `fast` has reached the end, `slow` has gone half the way.

```python
def find_middle(head):
    slow = head
    fast = head
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
    return slow
```

For 1 → 2 → 3 → 4:

| round | `slow` | `fast` |
|---|---|---|
| start | 1 | 1 |
| after round 1 | 2 | 3 |
| after round 2 | 3 | None |

After $t$ rounds `slow` stands at index $t$ and `fast` at index $2t$. With an odd number of nodes, `fast` ends on the last node. With an even number it falls off the end, and `slow` is at the *second* of the two middle nodes. If `fast` starts one node later, at `head.next`, we get the first one.

```python
def find_first_middle(head):
    slow = head
    fast = head.next
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
    return slow
```

Which one is right depends on what follows. Merge sort cuts the list behind the middle, and there only the first middle works, as we will see. The time is $O(n)$ in all versions.

```python
middle_value = lambda values: find_middle(build(values)).val
compare(middle_value, lambda a: find_middle_two_passes(build(a)).val,
        lambda: (random_list(0, 9, 9, shortest=1),))
compare(lambda a: find_first_middle(build(a)).val, lambda a: a[(len(a) - 1) // 2],
        lambda: (random_list(0, 9, 9, shortest=1),))
```

### Remove the n-th node from the end

From 1 → 2 → 3 → 4 → 5 and `n = 2`, remove node 4. We assume that `n` is at least 1 and at most the length, and we ask whether this is guaranteed.

With two passes, count the nodes first. The node to remove then has a known position from the front.

```python
def remove_nth_two_passes(head, n):
    dummy = ListNode(0, head)
    before = dummy
    for _ in range(length_of(head) - n):
        before = before.next
    before.next = before.next.next
    return dummy.next
```

A frequent request is: do it in one pass. Then the end must tell us where to stop. Send one pointer ahead and let the second follow at a fixed distance. When the first falls off the end, the second is at the right place.

How large must the distance be? To remove a node we must stand *before* it. Behind the wanted place come the removed node and the `n - 1` nodes after it, and then `None`. So `None` is `n + 1` steps away from the node before.

```python
def remove_nth_from_end(head, n):
    dummy = ListNode(0, head)
    ahead = dummy
    behind = dummy
    for _ in range(n + 1):
        ahead = ahead.next
    while ahead is not None:
        ahead = ahead.next
        behind = behind.next
    behind.next = behind.next.next
    return dummy.next
```

| `ahead` | `behind` | what happens |
|---|---|---|
| 3 | D | start, after 3 steps of `ahead`: move both |
| 4 | 1 | move both |
| 5 | 2 | move both |
| None | 3 | stop: remove 4 |

When `ahead` is `None`, `behind` stands at 3, and node 4 is removed. For `n = 5`, the head, `ahead` is `None` at once, `behind` stays at the dummy, and the same line removes the head. This is why both pointers start at the dummy. The time is $O(n)$ for a list of $n$ nodes, the memory $O(1)$. (Strictly speaking the list is still read by two pointers, so "one pass" saves no steps. It helps if the list arrives as a stream.)

The usual error is a distance that is too small by one. With `range(n)` the second pointer stops *at* the wanted node and removes the next one: the example becomes `1 -> 2 -> 3 -> 4 -> None`.

```python
def list_and_n():
    values = random_list(0, 9, 8, shortest=1)
    return values, rng.randint(1, len(values))


def remove_nth_slow(values, n):
    position = len(values) - n
    return values[:position] + values[position + 1:]


compare(on_values(remove_nth_from_end), remove_nth_slow, list_and_n)
compare(on_values(remove_nth_two_passes), remove_nth_slow, list_and_n)
```

### Does the list contain a cycle?

Some node may point back to an earlier one, and then a walk never ends. Say whether this is the case. In the picture, node 5 points back to node 3.

```text
1 -> 2 -> 3 -> 4 -> 5
          ^         |
          +---------+
```

The simple solution remembers the nodes. It is $O(n)$ in time and in memory.

```python
def has_cycle_with_set(head):
    visited = set()
    node = head
    while node is not None:
        if node in visited:
            return True
        visited.add(node)
        node = node.next
    return False
```

The set contains nodes and not values. With a set of values, the harmless list 7 → 7 would be reported as a cycle.

**Floyd's method** needs only two pointers. Think of two runners. On a straight road the faster one runs away and arrives at the end. On a circular track the faster one catches the slower one again.

```python
def has_cycle(head):
    slow = head
    fast = head
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            return True
    return False
```

| round | `slow` | `fast` | same node? |
|---|---|---|---|
| 1 | 2 | 3 | no |
| 2 | 3 | 5 | no |
| 3 | 4 | 4 | yes |

Compare *after* the move. Before the first move both stand at the head, so a comparison at the beginning of the round would always answer `True`, even for the list with a single node.

**Why must they meet?** If there is no cycle, `fast` reaches the end, and the two never meet, because after $t$ rounds `fast` is $t$ nodes ahead. If there is a cycle, let $a$ be the number of steps from the head to its first node and $c$ the number of its nodes. After $a$ rounds `slow` enters the cycle, and `fast` is already in it. From then on, look at the distance that `fast` must still run to reach `slow`. It is at most one lap, $c$ steps. In every round `slow` moves away by one step and `fast` comes closer by two, so the distance shrinks by exactly 1. It cannot jump over 0. So they meet after at most $c$ further rounds. The time is $O(a+c)$ and the memory $O(1)$.

**How long is the cycle?** Stop where they meet, and let one pointer walk round until it is back.

```python
def cycle_length(head):
    slow = head
    fast = head
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            length = 1
            node = slow.next
            while node is not slow:
                node = node.next
                length += 1
            return length
    return 0
```

In the example they meet at node 4. The walk 5, 3, 4 has three steps, so the length is 3.

### Where does the cycle begin?

Return the first node of the cycle, node 3 in the example, or `None` if there is no cycle. With a set it is easy: return the first node that is visited twice. With two pointers there is a method that looks like magic at first. When the two have met, put one pointer back at the head, leave the other where it is, and move both *one* step at a time. They meet at the entrance.

```python
def cycle_entrance(head):
    slow = head
    fast = head
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            start = head
            while start is not slow:
                start = start.next
                slow = slow.next
            return start
    return None
```

| phase | first pointer | second pointer | same node? |
|---|---|---|---|
| 1: single and double steps | `slow` at 2 | `fast` at 3 | no |
| 1: single and double steps | `slow` at 3 | `fast` at 5 | no |
| 1: single and double steps | `slow` at 4 | `fast` at 4 | yes |
| 2: single steps | `start` at 1 | `slow` at 4 | no |
| 2: single steps | `start` at 2 | `slow` at 5 | no |
| 2: single steps | `start` at 3 | `slow` at 3 | yes |

**Why it works.** Suppose that the pointers first meet after $t$ rounds. Then `slow` has made $t$ steps and `fast` $2t$ steps. Both stand on the same node of the cycle. So the additional $2t-t=t$ steps of `fast` were complete laps, and

```math
t\ \text{is a multiple of}\ c.
```

Now look at the second phase after $a$ steps. The pointer `start` has gone from the head to the entrance, by the definition of $a$. The pointer `slow` had already made $t$ steps before, and now $a$ more, so it stands where a walk of $a+t$ steps from the head ends. The first $a$ of these steps lead to the entrance. The other $t$ steps are complete laps and lead back to it. So both are at the entrance.

They cannot meet earlier, because `start` is not yet in the cycle and `slow` is always in it. If the cycle begins at the head, then $a=0$ and the inner loop does not run. In the example $a=2$, $c=3$ and $t=3$.

A typical mistake is to go on with double steps for `fast` in the second phase. The proof needs equal speeds. The theory section counts the steps exactly and shows a method that needs fewer.

```python
def list_with_cycle():
    """A random list whose values repeat; perhaps its end points back."""
    n = rng.randint(1, 10)
    nodes = [ListNode(rng.randint(0, 2)) for _ in range(n)]
    for left, right in zip(nodes, nodes[1:]):
        left.next = right
    entrance = rng.choice([None] + nodes)
    nodes[-1].next = entrance
    length = 0 if entrance is None else n - nodes.index(entrance)
    return nodes[0], entrance, length


for _ in range(500):
    head, entrance, length = list_with_cycle()
    assert cycle_entrance(head) is entrance
    assert has_cycle(head) == has_cycle_with_set(head) == (entrance is not None)
    assert cycle_length(head) == length
assert not has_cycle(None)
```

### Cycles without a list: the duplicate number and happy numbers

Floyd's method needs no list. It needs only a rule that says where to go next.

```python
def entrance_of_walk(step, start):
    """First element of the cycle in start, step(start), step(step(start)), ..."""
    slow = step(start)
    fast = step(step(start))
    while slow != fast:
        slow = step(slow)
        fast = step(step(fast))
    slow = start
    while slow != fast:
        slow = step(slow)
        fast = step(fast)
    return slow
```

**Find the duplicate number.** An array has $n+1$ integers from 1 to $n$, and exactly one value occurs more than once. Find it without changing the array and with constant extra memory. Read the array as a list: each index is a node, and the number stored there is the index of the next node. For `[1, 3, 4, 2, 2]`, the walk from index 0 is 0, 1, 3, 2, 4, 2, 4, and so on.

It must run into a cycle, because every value is a valid index and there are only finitely many. Index 0 is not in the cycle, since no value is 0. So the entrance is reached from two different places, once from outside and once from inside the cycle. Two places of the array therefore contain the same value, and this value is the entrance itself. In the example, 2 is stored at index 3 and at index 4.

```python
def find_duplicate(nums):
    return entrance_of_walk(lambda i: nums[i], 0)
```

Chapter 111 writes the same program out for arrays, among its model answers, and lists the pairs of positions for this input.

**Happy numbers.** Replace a number by the sum of the squares of its digits, and repeat. The number is called *happy* if this ends at 1. For example 19 gives 82, 68, 100, 1. The number 2 gives 4, 16, 37, 58, 89, 145, 42, 20, and then 4 again. The simple program keeps the numbers in a set. With the walk no set is needed: every start runs into a cycle, since a number with four or more digits becomes smaller, and the number is happy exactly if the cycle is the one that contains only 1.

```python
def digit_square_sum(number):
    return sum(int(digit) ** 2 for digit in str(number))


def is_happy(number):
    return entrance_of_walk(digit_square_sum, number) == 1
```

For 19 and for 2, the pairs (`slow`, `fast`) in the first phase are:

| start | pairs (`slow`, `fast`) until they are equal | entrance | happy? |
|---|---|---|---|
| 19 | (82, 68), (68, 1), (100, 1), (1, 1) | 1 | yes |
| 2 | (4, 16), (16, 58), (37, 145), (58, 20), (89, 16), (145, 58), (42, 145), (20, 20) | 4 | no |

```python
def is_happy_with_set(number):
    seen = set()
    while number not in seen:
        seen.add(number)
        number = digit_square_sum(number)
    return number == 1


assert find_duplicate([1, 3, 4, 2, 2]) == 2
assert find_duplicate([2, 2, 2]) == 2
assert [n for n in range(1, 30) if is_happy(n)] == [1, 7, 10, 13, 19, 23, 28]
assert all(is_happy(n) == is_happy_with_set(n) for n in range(1, 500))
```

### Palindrome list

Does the list read the same in both directions? 1 → 2 → 2 → 1 does, 1 → 2 → 3 does not. Copying the values makes it one line, `values == values[::-1]`, with $O(n)$ memory. In a list we cannot walk backwards from the end. But we can turn the second half round and then walk forwards in both halves.

```python
def is_palindrome_list(head):
    second_half = reverse(find_middle(head))
    same = True
    left = head
    right = second_half
    while right is not None:
        if left.val != right.val:
            same = False
        left = left.next
        right = right.next
    # Give the caller the list back as it was.
    reverse(second_half)
    return same
```

For the input 1 → 2 → 3 → 2 → 1 the middle is node 3, and the second half 3 → 2 → 1 is turned into 1 → 2 → 3. The last node of the first half still points to node 3.

| `left` | `right` | equal? |
|---|---|---|
| 1 | 1 | yes |
| 2 | 2 | yes |
| 3 | 3 | yes |

With an odd number of nodes the middle node is compared with itself, which does no harm. With an even number both halves have the same length. Three steps of $O(n)$ give $O(n)$ time, and the memory is $O(1)$.

The last call of `reverse` is not decoration. A function that answers a question should not damage its input. Without it, the caller's list 1 → 2 → 3 is only 1 → 2 → None after the call. The same happens if you `return False` at the first difference and forget to restore. Say to the interviewer that during the call the list is changed, so no other thread may read it.

```python
def palindrome_and_list_after(values):
    head = build(values)
    return is_palindrome_list(head), to_list(head)


assert is_palindrome_list(None)
compare(palindrome_and_list_after, lambda a: (a == a[::-1], a),
        lambda: (random_list(0, 1, 7),))
```

### Reorder a list

From 1 → 2 → 3 → 4 → 5 make 1 → 5 → 2 → 4 → 3: the first, the last, the second, the last but one, and so on. The values must stay in their nodes. With a Python list of the nodes one can take from both ends. With constant memory, three known steps do it: find the middle, reverse the second half, and take nodes from the two halves in turn.

```python
def reorder_list(head):
    if head is None:
        return None
    middle = find_middle(head)
    second = reverse(middle.next)
    # The first half ends here.
    middle.next = None
    first = head
    while second is not None:
        first_rest = first.next
        second_rest = second.next
        first.next = second
        second.next = first_rest
        first = first_rest
        second = second_rest
    return head
```

| `first` half, rest | `second` half, rest | list so far |
|---|---|---|
| `1 -> 2 -> 3 -> None` | `5 -> 4 -> None` | `1 -> 2 -> 3 -> None` |
| `2 -> 3 -> None` | `4 -> None` | `1 -> 5 -> 2 -> 3 -> None` |
| `3 -> None` | `None` | `1 -> 5 -> 2 -> 4 -> 3 -> None` |

The first half is never shorter than the second, so `first` is not `None` while `second` still has nodes. Each round hangs one node of the second half behind one node of the first. The time is $O(n)$, the memory $O(1)$. If the line `middle.next = None` is forgotten, node 3 still points to node 4, and node 4 is put in front of 3: a ring, and our helper reports `ValueError`.

```python
def reorder_slow(values):
    waiting = deque(values)
    result = []
    while waiting:
        result.append(waiting.popleft())
        if waiting:
            result.append(waiting.pop())
    return result


compare(on_values(reorder_list), reorder_slow, lambda: (random_list(0, 9, 9),))
```

### Intersection of two lists

Two lists may join at some node and share everything after it. Return the first shared node, or `None`.

```text
1 -> 2 \
        8 -> 9 -> None
     5 /
```

Shared means the *same* nodes and not equal values. A list may contain another 8 that is not shared. The simple solution puts all nodes of the first list into a set and walks through the second until it finds one of them. This takes $O(m+n)$ time and $O(m)$ memory.

If both lists had the same length, we could walk through both side by side and stop at the first common node. They differ only before the joint. So let each pointer walk through its own list and then through the *other* one.

```python
def intersection(first_head, second_head):
    p = first_head
    q = second_head
    while p is not q:
        p = p.next if p is not None else second_head
        q = q.next if q is not None else first_head
    return p
```

| step | `p` | `q` | same node? |
|---|---|---|---|
| 0 | 1 | 5 | no |
| 1 | 2 | 8 | no |
| 2 | 8 | 9 | no |
| 3 | 9 | None | no |
| 4 | None | 1 | no |
| 5 | 5 | 2 | no |
| 6 | 8 | 8 | yes |

The reason is a sum that does not depend on the order. The pointer `p` walks the private part of the first list, the shared part, and the private part of the second: 2 + 2 + 1 nodes and one `None`. The pointer `q` walks 1 + 2 + 2 nodes and one `None`. After the same number of steps both stand at the first shared node. If nothing is shared, both have walked through both lists and are `None` at the same moment, so the loop ends and `None` is returned. The time is $O(m+n)$, the memory $O(1)$.

For this it is essential that `None` counts as a step. A version that skips it, `p = p.next if p.next is not None else second_head`, never lets the pointers be `None`. For two lists without a common node, such as 1 and 2, it runs for ever.

An alternative that is easier to explain: compute both lengths, let the pointer of the longer list walk ahead by the difference, and then walk side by side.

```python
def intersection_with_set(first_head, second_head):
    nodes = set()
    node = first_head
    while node is not None:
        nodes.add(node)
        node = node.next
    node = second_head
    while node is not None and node not in nodes:
        node = node.next
    return node


def attach(values, tail):
    head = tail
    for value in reversed(values):
        head = ListNode(value, head)
    return head


for _ in range(400):
    shared = build(random_list(0, 3, 4))
    one = attach(random_list(0, 3, 4), shared)
    two = attach(random_list(0, 3, 4), shared)
    assert intersection(one, two) is shared
    assert intersection_with_set(one, two) is shared
```

## Sorting and copying linked lists

### Sort a list by merging

Sort 4 → 2 → 1 → 3 in $O(n\log n)$ time. Copying the values into a Python list, sorting it and writing the values back is a correct first answer with $O(n)$ memory. If only links may change, which sorting method fits? Quicksort and heapsort jump to positions, which a list does not allow. **Merge sort** reads its inputs from front to back, and merging two lists needs no second array. So the method is: cut the list in the middle, sort both halves in the same way, and merge them.

```python
def sort_list(head):
    if head is None or head.next is None:
        return head
    middle = find_first_middle(head)
    second_half = middle.next
    middle.next = None
    return merge_sorted(sort_list(head), sort_list(second_half))
```

The table lists the calls in the order in which they *finish*.

| list of the call | cut into | merge | result |
|---|---|---|---|
| `4 -> 2 -> None` | `4 -> None` and `2 -> None` | `4 -> None` with `2 -> None` | `2 -> 4 -> None` |
| `1 -> 3 -> None` | `1 -> None` and `3 -> None` | `1 -> None` with `3 -> None` | `1 -> 3 -> None` |
| `4 -> 2 -> 1 -> 3 -> None` | `4 -> 2 -> None` and `1 -> 3 -> None` | `2 -> 4 -> None` with `1 -> 3 -> None` | `1 -> 2 -> 3 -> 4 -> None` |

Here the choice of the middle matters. For two nodes, `find_middle` returns the second one. Then the "first half" is the whole list again, the second half is empty, and the recursion never ends; Python stops with `RecursionError`. With `find_first_middle` both halves are shorter than the input.

The list is halved about $\log_2n$ times, and on every level of the recursion all $n$ nodes are merged once. This gives $O(n\log n)$ time. The recursion needs $O(\log n)$ memory. The sort is stable, because the merge is.

**With constant memory.** If even the $O(\log n)$ is not allowed, start from below. The single nodes are sorted lists of length 1. Merge neighbours to sorted pieces of length 2, then 4, then 8, until one piece remains. The helper cuts off a piece and returns the rest.

```python
def cut_after(head, size):
    """Cut the list after `size` nodes and return the head of the rest."""
    node = head
    for _ in range(size - 1):
        if node is None:
            return None
        node = node.next
    if node is None:
        return None
    rest = node.next
    node.next = None
    return rest


def sort_list_from_below(head):
    length = length_of(head)
    dummy = ListNode(0, head)
    size = 1
    while size < length:
        tail = dummy
        rest = dummy.next
        while rest is not None:
            first = rest
            second = cut_after(first, size)
            rest = cut_after(second, size)
            tail.next = merge_sorted(first, second)
            while tail.next is not None:
                tail = tail.next
        size *= 2
    return dummy.next
```

For 5 → 2 → 4 → 1 → 3 the list at the beginning of each pass is:

| `size` | list | sorted pieces |
|---|---|---|
| 1 | `5 -> 2 -> 4 -> 1 -> 3 -> None` | 5 · 2 · 4 · 1 · 3 |
| 2 | `2 -> 5 -> 1 -> 4 -> 3 -> None` | 2 5 · 1 4 · 3 |
| 4 | `1 -> 2 -> 4 -> 5 -> 3 -> None` | 1 2 4 5 · 3 |
| 8 | `1 -> 2 -> 3 -> 4 -> 5 -> None` | 1 2 3 4 5 |

```python
compare(on_values(sort_list), sorted, lambda: (random_list(-9, 9, 12),))
compare(on_values(sort_list_from_below), sorted, lambda: (random_list(-9, 9, 12),))
```

### Copy a list with random pointers

Each node has, besides `next`, a second reference `random` that may lead to any node of the list or to `None`. Make a complete copy: new nodes with the same values, whose references lead only to new nodes.

```python
class RandomNode:
    def __init__(self, val):
        self.val = val
        self.next = None
        self.random = None
```

As an example take three nodes A → B → C, where the random pointer of A leads to C, that of B to A, and that of C is `None`.

The difficulty appears at the first node. The copy of A should point to the copy of C, and this copy does not exist yet. So work in two passes. First create all copies and remember in a dictionary which copy belongs to which original. Then every target can be looked up.

```python
def copy_random_list(head):
    copy_of = {None: None}
    node = head
    while node is not None:
        copy_of[node] = RandomNode(node.val)
        node = node.next
    node = head
    while node is not None:
        copy_of[node].next = copy_of[node.next]
        copy_of[node].random = copy_of[node.random]
        node = node.next
    return copy_of[head]
```

The second pass, where a prime marks a copy:

| `node` | `node.next` | `next` of the copy | `node.random` | `random` of the copy |
|---|---|---|---|---|
| A | B | B' | C | C' |
| B | C | C' | A | A' |
| C | None | None | None | None |

The entry `{None: None}` saves two special cases, because the copy of "nothing" is "nothing". The keys are the nodes themselves, not their values, since values may repeat. The time is $O(n)$ and the dictionary needs $O(n)$ memory.

If someone tries it in one pass and writes `copy_of.get(node.random)`, all random pointers that lead forwards are lost: the copy of A gets `None` in place of the copy of C.

**Without a dictionary.** Put each copy directly behind its original. Then the copy of any node is simply the node after it, and the list itself plays the role of the dictionary.

```python
def copy_random_list_interleaved(head):
    node = head
    while node is not None:
        twin = RandomNode(node.val)
        twin.next = node.next
        node.next = twin
        node = twin.next
    node = head
    while node is not None:
        if node.random is not None:
            node.next.random = node.random.next
        node = node.next.next
    # Separate the two lists again.
    copy_head = head.next if head is not None else None
    node = head
    while node is not None:
        twin = node.next
        node.next = twin.next
        if twin.next is not None:
            twin.next = twin.next.next
        node = node.next
    return copy_head
```

```text
after the first loop    A -> A' -> B -> B' -> C -> C' -> None
second loop             A.random  is C, and C.next is C', so A'.random = C'
                        B.random  is A, and A.next is A', so B'.random = A'
                        C.random  is None, so C'.random stays None
third loop              A -> B -> C -> None    and    A' -> B' -> C' -> None
```

The extra memory is now $O(1)$ apart from the copy. The original is changed for a moment and restored at the end. The random pointers must all be set *before* the lists are separated, because afterwards `node.random.next` is an original and no longer a copy.

Chapter 129 uses the first idea for graphs, under "Mock META-4: cloning a graph with random pointers".

```python
def random_pointer_list(longest=7):
    nodes = [RandomNode(rng.randint(0, 3)) for _ in range(rng.randint(0, longest))]
    for left, right in zip(nodes, nodes[1:]):
        left.next = right
    for node in nodes:
        node.random = rng.choice(nodes + [None])
    return nodes[0] if nodes else None


def nodes_of(head):
    nodes = []
    while head is not None:
        nodes.append(head)
        head = head.next
    return nodes


def describe(head):
    """Values and positions of the random targets."""
    nodes = nodes_of(head)
    position = {node: i for i, node in enumerate(nodes)}
    position[None] = None
    return [(node.val, position[node.random]) for node in nodes]


for copy_function in (copy_random_list, copy_random_list_interleaved):
    for _ in range(300):
        original = random_pointer_list()
        before = describe(original)
        duplicate = copy_function(original)
        assert describe(duplicate) == before == describe(original)
        assert not set(nodes_of(duplicate)) & set(nodes_of(original))
```

## LRU cache

A **cache** keeps a small number of entries close at hand. When it is full and a new entry comes, one entry must go. The **least recently used** (LRU) rule removes the entry that has not been used for the longest time. It rests on the experience that what was used a moment ago will probably be used again soon.

### Build an LRU cache

Write a class with a fixed capacity and two operations, both in $O(1)$ expected time. `get(key)` returns the value, or −1 if the key is not there. `put(key, value)` stores or changes an entry, and removes the least recently used one if there are too many. Ask three things. Does `get` count as a use? (Yes, and so does changing a value.) What does `get` return for a missing key? Can the capacity be 0? Here we demand at least 1. *(Reported: TikTok, software engineer, PracHub, 2026, in our wording, with the questions about the choice of data structures, the capacity 0, threads and testing.)*

The simplest version keeps a Python list of the entries in the order of use, the most recent one last.

```python
class LRUCacheSlow:
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = []

    def _take_out(self, key):
        for index, entry in enumerate(self.entries):
            if entry[0] == key:
                return self.entries.pop(index)
        return None

    def get(self, key):
        entry = self._take_out(key)
        if entry is None:
            return -1
        self.entries.append(entry)
        return entry[1]

    def put(self, key, value):
        self._take_out(key)
        self.entries.append((key, value))
        if len(self.entries) > self.capacity:
            self.entries.pop(0)
```

It is correct, and it shows clearly what must happen. But every operation searches the list and shifts entries, which costs $O(n)$ for $n$ entries. We need three things quickly: *find* an entry by its key, *take it out* of the middle of the order, and *add* it at one end.

One structure is not enough. A dictionary finds a key at once, but it does not help to take something out of the middle of a list. A linked list lets us take a node out in $O(1)$ if we stand at it, but searching in it is slow. So combine them. The dictionary leads from each key to its *node* in a doubly linked list that is ordered by use. The list must be doubly linked, because a node in the middle must be joined to its neighbours on both sides. Two dummy nodes at the ends make sure that every real node has two neighbours.

![An LRU cache with three entries, before and after the key A is read. The dictionary points to the nodes and does not change. Only links of the list change.](../diagrams/dsa-lru-cache.svg)

In the figure, reading A takes its node out of the middle and puts it behind the dummy `newest`. The dictionary stays as it is, because it leads to nodes and not to positions.

```python
class CacheNode:
    def __init__(self, key=None, value=None):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None


class LRUCache:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("the capacity must be at least 1")
        self.capacity = capacity
        self.nodes = {}
        # Dummies: newest.next is the most recent entry, oldest.prev the least recent.
        self.newest = CacheNode()
        self.oldest = CacheNode()
        self.newest.next = self.oldest
        self.oldest.prev = self.newest

    def _unlink(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def _add_newest(self, node):
        second = self.newest.next
        node.prev = self.newest
        node.next = second
        self.newest.next = node
        second.prev = node

    def get(self, key):
        if key not in self.nodes:
            return -1
        node = self.nodes[key]
        self._unlink(node)
        self._add_newest(node)
        return node.value

    def put(self, key, value):
        if key in self.nodes:
            node = self.nodes[key]
            node.value = value
            self._unlink(node)
            self._add_newest(node)
            return
        if len(self.nodes) == self.capacity:
            victim = self.oldest.prev
            self._unlink(victim)
            del self.nodes[victim.key]
        node = CacheNode(key, value)
        self.nodes[key] = node
        self._add_newest(node)
```

Follow a cache with capacity 2. The most recently used entry is written on the left.

| operation | returns | order afterwards, newest first | what happens |
|---|---|---|---|
| `put(A, 1)` | — | A 1 | new entry |
| `put(B, 2)` | — | B 2, A 1 | new entry |
| `get(A)` | 1 | A 1, B 2 | found: A moves to the front |
| `put(C, 3)` | — | C 3, A 1 | full: the oldest entry B is removed |
| `get(B)` | −1 | C 3, A 1 | not found, nothing changes |
| `put(A, 5)` | — | A 5, C 3 | A exists: new value, and it moves to the front |
| `put(D, 4)` | — | D 4, A 5 | full: the oldest entry C is removed |

Look at the third row. Reading A moves it to the front, and therefore B is the victim in the fourth row. Without this move A would have been removed. In the sixth row the value of A changes, which is a use too. So C becomes the oldest and is removed when D arrives.

**Why it is right.** After every operation two statements hold. The dictionary and the list contain the same entries. And the list is ordered by the time of the last use, because every used node goes to the front and the order of the others does not change. So the node before the dummy `oldest` is the least recently used one. Each operation changes a fixed number of references and does a fixed number of dictionary steps, so it takes $O(1)$ expected time. The memory is $O(\text{capacity})$.

**Mistakes.** Each of these three wrong versions was run on a cache of capacity 2.

| Wrong version | Operations | It returns | Right answer |
|---|---|---|---|
| `get` does not move the node | put A 1, put B 2, get A, put C 3, get A | `-1` | `1` |
| the victim is not deleted from the dictionary | put A 1, put B 2, put C 3, get A | `1` | `-1` |
| the victim is chosen before `put` looks whether the key exists | put A 1, put B 2, put B 5, get A | `-1` | `1` |

The table shows the result of the last operation. The second error is the reason why a node stores its *key* and not only its value. We reach the victim through the list, and we need its key to find it in the dictionary.

**With the standard library.** Python's `OrderedDict` contains exactly this combination of a dictionary and a doubly linked list.

```python
class LRUCacheOrdered:
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = OrderedDict()

    def get(self, key):
        if key not in self.entries:
            return -1
        self.entries.move_to_end(key)
        return self.entries[key]

    def put(self, key, value):
        self.entries[key] = value
        self.entries.move_to_end(key)
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
```

Here the most recent entry is at the end, and `popitem(last=False)` removes the first one. For the operations of the table above, the entries afterwards are, from old to new:

| operation | returns | entries, oldest first |
|---|---|---|
| `put(A, 1)` | — | A 1 |
| `put(B, 2)` | — | A 1, B 2 |
| `get(A)` | 1 | B 2, A 1 |
| `put(C, 3)` | — | A 1, C 3 |
| `get(B)` | −1 | A 1, C 3 |
| `put(A, 5)` | — | C 3, A 5 |
| `put(D, 4)` | — | A 5, D 4 |

Mention this version in an interview, and ask whether you may use it. Usually the interviewer wants to see the links.

**What comes next in the interview.** Entries that expire after some time are Exercise 112.33. Many threads and the question whether LRU is the right policy at all are Exercise 112.27. A version with snapshots is a mock interview in Chapter 129. How far LRU can be from the best possible policy is proved in the theory section below.

```python
def same_answers(first, second, rounds=300, length=60):
    """Compare two cache classes on random sequences of operations."""
    for _ in range(rounds):
        capacity = rng.randint(1, 4)
        one = first(capacity)
        two = second(capacity)
        for _ in range(length):
            key = rng.choice("ABCDEF")
            if rng.random() < 0.5:
                assert one.get(key) == two.get(key)
            else:
                value = rng.randint(0, 99)
                one.put(key, value)
                two.put(key, value)


same_answers(LRUCache, LRUCacheSlow)
same_answers(LRUCacheOrdered, LRUCacheSlow)
```

### Build an LFU cache

The **least frequently used** (LFU) rule counts the uses of each entry and removes the one with the fewest. If several entries have the same number, the least recently used of them goes. Creating an entry counts as its first use. Again `get` and `put` should take $O(1)$ expected time.

The simple version stores for each key the number of uses and the time of the last use, and searches for the smallest pair when an entry must go.

```python
class LFUCacheSlow:
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = {}
        self.clock = 0

    def _use(self, key, value, uses):
        self.clock += 1
        self.entries[key] = (uses, self.clock, value)

    def get(self, key):
        if key not in self.entries:
            return -1
        uses, _, value = self.entries[key]
        self._use(key, value, uses + 1)
        return value

    def put(self, key, value):
        uses = 0
        if key in self.entries:
            uses = self.entries[key][0]
        elif len(self.entries) == self.capacity:
            victim = min(self.entries, key=self.entries.get)
            del self.entries[victim]
        self._use(key, value, uses + 1)
```

The search costs $O(n)$. A heap would bring it to $O(\log n)$. For $O(1)$, observe how the counts change: a use raises a count by exactly 1. So keep the keys in **buckets**, one bucket for each number of uses. A used key moves from its bucket to the next one. Within a bucket the keys are in the order in which they arrived there, which is the order of their last use. So each bucket is a small LRU list. For the victim we must know the lowest bucket that is not empty.

```python
class LFUCache:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("the capacity must be at least 1")
        self.capacity = capacity
        self.value_of = {}
        self.uses_of = {}
        # Number of uses -> its keys, the least recently used one first.
        self.bucket = defaultdict(OrderedDict)
        self.fewest = 0

    def _count_use(self, key):
        uses = self.uses_of[key]
        del self.bucket[uses][key]
        if not self.bucket[uses]:
            del self.bucket[uses]
            if uses == self.fewest:
                # The key itself moves to the next bucket, so that one is not empty.
                self.fewest = uses + 1
        self.uses_of[key] = uses + 1
        self.bucket[uses + 1][key] = None

    def get(self, key):
        if key not in self.value_of:
            return -1
        self._count_use(key)
        return self.value_of[key]

    def put(self, key, value):
        if key in self.value_of:
            self.value_of[key] = value
            self._count_use(key)
            return
        if len(self.value_of) == self.capacity:
            victim, _ = self.bucket[self.fewest].popitem(last=False)
            del self.value_of[victim]
            del self.uses_of[victim]
        self.value_of[key] = value
        self.uses_of[key] = 1
        self.bucket[1][key] = None
        self.fewest = 1
```

With capacity 2:

| operation | returns | buckets (uses: keys) | `fewest` | what happens |
|---|---|---|---|---|
| `put(A, 1)` | — | 1: A | 1 | new, one use |
| `put(B, 2)` | — | 1: A, B | 1 | new, one use |
| `get(A)` | 1 | 1: B; 2: A | 1 | A now has two uses |
| `put(C, 3)` | — | 1: C; 2: A | 1 | full: B has the fewest uses and is removed |
| `get(B)` | −1 | 1: C; 2: A | 1 | not found, nothing changes |
| `put(C, 4)` | — | 2: A, C | 2 | C exists: new value, now two uses; bucket 1 is empty |
| `put(D, 6)` | — | 1: D; 2: C | 1 | full: A and C have two uses, A was used longer ago |

When C arrives, A has two uses and B one, so B goes, although B was stored after A. When D arrives, both A and C have two uses. A was used longer ago and stands first in its bucket, so A goes.

How can `fewest` be kept without searching? It changes in only two ways. A new key has one use, and nothing can have fewer, so `fewest` becomes 1. Or the last key of the lowest bucket is used. It moves to the bucket directly above, so this one is now the lowest that is not empty. After an eviction the lowest bucket may be empty for a moment, but the new key sets `fewest` to 1 at once. All steps are dictionary steps, so every operation takes $O(1)$ expected time. If the line `self.fewest = 1` is forgotten, the program looks into a bucket that does not exist: on the operations of the table it stops with `KeyError`.

The idea of one list per frequency was described by Shah, Mitra and Matani. Their lists of keys hang on a second linked list of frequencies. The dictionary of buckets above is shorter to write. If `OrderedDict` is not allowed, each bucket is a doubly linked list like the one in the LRU cache. In practice LFU has a weakness: an entry that was popular last month keeps its high count and stays. Real systems let the counts decay. Chapter 129 uses the LFU cache as one round of a mock interview.

```python
same_answers(LFUCache, LFUCacheSlow)
```

## Stacks

A **stack** gives back the element that was put in last. `push` puts an element on top, `pop` takes the top one away, and both cost $O(1)$. In Python a list does this with `append` and `pop()`, and `stack[-1]` reads the top.

A stack is the right tool when *the thing that was opened last must be finished first*. A bracket inside other brackets must be closed before them. A function that was called from another one returns before it. In a path, `..` leaves the directory that was entered last. You recognize the family by words such as "nested", "matching", "undo", "inner first".

```python
# fragment
stack = []
for item in items:
    while stack and item finishes stack[-1]:
        use(stack.pop())
    if item still has to wait:
        stack.append(item)
# what is left on the stack was never finished
```

For each problem decide three things: what is put on the stack, what takes it off, and what it means if something is left at the end or if the stack is empty too early.

### Valid Parentheses

A text consists of the brackets `()[]{}`. Say whether every bracket is closed by one of the same kind and in the right order. `{[]}` is valid. `([)]` is not, although it contains the right number of every bracket. The empty text counts as valid. Ask whether other characters can occur.

A simple program uses the fact that every valid text contains a pair with nothing between. Remove such pairs until nothing changes.

```python
def is_valid_slow(text):
    previous = None
    while text != previous:
        previous = text
        for pair in ("()", "[]", "{}"):
            text = text.replace(pair, "")
    return text == ""
```

This is correct, but for `((((…))))` each round removes only one pair, and the time is $O(n^2)$. What does the program need to know when it reads a closing bracket? Only which bracket was opened last and is still open. This is the top of a stack.

```python
PARTNER = {")": "(", "]": "[", "}": "{"}


def is_valid(text):
    open_brackets = []
    for char in text:
        if char not in PARTNER:
            open_brackets.append(char)
        elif not open_brackets or open_brackets.pop() != PARTNER[char]:
            return False
    return not open_brackets
```

For the valid text `{[]}`:

| character | open brackets before | decision |
|---|---|---|
| `{` | empty | opening: push |
| `[` | `{` | opening: push |
| `]` | `{ [` | closes `[`: pop |
| `}` | `{` | closes `{`: pop |
| end | empty | nothing is open: valid |

There are three ways to fail, and each has its place in the code.

| Text | What happens | Where it is noticed |
|---|---|---|
| `([)]` | `)` arrives, but the last open bracket is `[` | the comparison with the partner |
| `)(` | `)` arrives, and nothing is open | `not open_brackets` in the loop |
| `((` | the text ends, and two brackets are open | the last line |

The invariant is: the stack contains the brackets that are open, in the order in which they were opened. The time is $O(n)$, and the memory is $O(n)$ for a text of opening brackets only.

Many first attempts forget one of the last two cases. Without the test for an empty stack, `)(` stops with `IndexError`. If the last line is `return True`, `((` is accepted. Three counters, one for each kind, accept `([)]`, because counters do not know the order. With only *one* kind of bracket a counter is enough: count up and down, and never fall below 0. Exercise 112.7 uses this. *(Reported: Snowflake, "balanced parentheses with multiple bracket types", PracHub, title only.)*

```python
assert is_valid("")
assert not is_valid("([)]")
assert not is_valid(")(")
assert not is_valid("((")
compare(is_valid, is_valid_slow, lambda: (random_text("()[]{}", 8),))
compare(is_valid, is_valid_slow, lambda: (random_text("()[", 6),))
```

### Remove as few parentheses as possible

A text contains letters and the brackets `(` and `)`. Remove the smallest number of brackets so that the rest is valid, and return one such result. For `a)b(c)(d` a result is `ab(c)d`.

The simple solution tries to remove 0, 1, 2, … characters in all ways, which takes exponential time. The stack tells us directly which brackets have no partner. A `)` that arrives when nothing is open can never get a partner. A `(` that is still on the stack at the end did not get one. To remove them we must know where they are, so the stack holds *positions*.

```python
def remove_unmatched(text):
    open_positions = []
    unmatched = set()
    for position, char in enumerate(text):
        if char == "(":
            open_positions.append(position)
        elif char == ")":
            if open_positions:
                open_positions.pop()
            else:
                unmatched.add(position)
    unmatched.update(open_positions)
    kept = [char for i, char in enumerate(text) if i not in unmatched]
    return "".join(kept)
```

| position | character | `open_positions` before | what happens |
|---|---|---|---|
| 0 | `a` | empty | letter: nothing |
| 1 | `)` | empty | no partner: mark it |
| 2 | `b` | empty | letter: nothing |
| 3 | `(` | empty | opens: push 3 |
| 4 | `c` | `3` | letter: nothing |
| 5 | `)` | `3` | has a partner: pop |
| 6 | `(` | empty | opens: push 6 |
| 7 | `d` | `6` | letter: nothing |

At the end position 6 is still open, so the characters at 1 and 6 are removed.

*Why is this the smallest number?* The removal of the marked brackets is enough, since all others were matched in pairs. And it is necessary. When a `)` finds nothing open, the text up to this point has more closing than opening brackets, so at least one closing bracket in it must go. Each further `)` without a partner forces one more. From the right end, the same argument holds for the `(` that are left. They all stand behind the last marked `)`, because nothing was open there, so no removal is counted twice. The time and memory are $O(n)$.

If the last step, `unmatched.update(open_positions)`, is forgotten, the example becomes `'ab(c)(d'`. Exercise 112.8 does the same with two counters and no stack. Finding *all* shortest results is a search problem (Chapter 118).

```python
def balance_ok(text):
    balance = 0
    for char in text:
        if char == "(":
            balance += 1
        elif char == ")":
            balance -= 1
        if balance < 0:
            return False
    return balance == 0


def fewest_removals_slow(text):
    for removed in range(len(text) + 1):
        for kept in itertools.combinations(text, len(text) - removed):
            if balance_ok(kept):
                return removed


def removed_and_valid(text):
    result = remove_unmatched(text)
    assert balance_ok(result)
    return len(text) - len(result)


compare(removed_and_valid, fewest_removals_slow, lambda: (random_text("()a", 8),))
```

### Longest valid block of parentheses

In a text of `(` and `)`, find the length of the longest valid block. For `)()())(` it is 4, the block `()()`.

```python
def longest_valid_slow(text):
    best = 0
    for start in range(len(text)):
        for end in range(start, len(text) + 1):
            if balance_ok(text[start:end]):
                best = max(best, end - start)
    return best
```

This takes $O(n^3)$. Use the stack of positions again. When a `)` closes something, how long is the valid block that ends here? It begins directly after the last position that is *not* matched. After the pop, this position is the new top of the stack, if we keep unmatched `)` on the stack too, as walls. At the beginning, a wall stands before the text, at position −1.

```python
def longest_valid(text):
    # Bottom: the last wall. Above it: positions of open brackets.
    stack = [-1]
    best = 0
    for position, char in enumerate(text):
        if char == "(":
            stack.append(position)
            continue
        stack.pop()
        if stack:
            best = max(best, position - stack[-1])
        else:
            # Nothing was open: this bracket is the new wall.
            stack.append(position)
    return best
```

| `position` | character | `stack` before | `stack` after | valid block that ends here | `best` |
|---|---|---|---|---|---|
| 0 | `)` | `[-1]` | `[0]` | none: new wall | 0 |
| 1 | `(` | `[0]` | `[0, 1]` | — | 0 |
| 2 | `)` | `[0, 1]` | `[0]` | 1 to 2, length 2 | 2 |
| 3 | `(` | `[0]` | `[0, 3]` | — | 2 |
| 4 | `)` | `[0, 3]` | `[0]` | 1 to 4, length 4 | 4 |
| 5 | `)` | `[0]` | `[5]` | none: new wall | 4 |
| 6 | `(` | `[5]` | `[5, 6]` | — | 4 |

In the fifth row the `)` at position 4 closes the `(` at position 3. The new top is 0, the wall, so the block from 1 to 4 is valid, with length 4 − 0 = 4. This contains the pair at positions 1 and 2, which was closed earlier and is no longer on the stack. A program that adds up lengths of single pairs misses such neighbours.

The invariant is: the bottom element is the position of the last unmatched `)`, or −1, and above it are the positions of the brackets that are open. Everything between the top and the current position is matched. The time and memory are $O(n)$. If one starts with an empty stack, the text `()` gives `0`: the pop empties the stack, and the closing bracket is taken for a wall.

**With constant memory.** One kind of bracket needs only counters. Go from left to right and count both kinds. When they are equal, everything since the last restart is valid. When there are too many `)`, restart. This misses blocks behind a surplus `(`, as in `(()`, so go from right to left as well, with the roles exchanged.

```python
def longest_valid_counting(text):
    best = 0
    for chars, opening in ((text, "("), (reversed(text), ")")):
        opened = 0
        closed = 0
        for char in chars:
            if char == opening:
                opened += 1
            else:
                closed += 1
            if opened == closed:
                best = max(best, 2 * closed)
            elif closed > opened:
                opened = 0
                closed = 0
    return best
```

For `(()` the first pass has the counts (1, 0), (2, 0), (2, 1), which are never equal. The second pass reads `)`, `(`, `(` and has (1, 0), (1, 1), so it finds the length 2; then (1, 2) restarts it.

```python
compare(longest_valid, longest_valid_slow, lambda: (random_text("()", 11),))
compare(longest_valid_counting, longest_valid_slow, lambda: (random_text("()", 11),))
```

### Valid parentheses with wildcards

The text may also contain `*`, and each star may stand for `(`, for `)`, or for nothing. Can the stars be chosen so that the text is valid? For `(*))` yes: the star becomes `(`.

Trying all choices for $s$ stars means $3^s$ texts.

```python
def is_valid_with_stars_slow(text):
    options = [("(", ")", "") if char == "*" else (char,) for char in text]
    return any(balance_ok("".join(choice)) for choice in itertools.product(*options))
```

With one kind of bracket only the number of open brackets matters. With stars, this number is not known, but the *set* of possible numbers is simple. After `(*` it can be 0, 1 or 2. So keep the smallest and the largest possible number.

```python
def is_valid_with_stars(text):
    fewest = 0
    most = 0
    for char in text:
        if char == "(":
            fewest += 1
            most += 1
        elif char == ")":
            fewest -= 1
            most -= 1
        else:
            fewest -= 1
            most += 1
        if most < 0:
            return False
        # A negative number of open brackets is not allowed.
        fewest = max(fewest, 0)
    return fewest == 0
```

| character | `fewest` | `most` | possible numbers of open brackets |
|---|---|---|---|
| `(` | 1 | 1 | 1 |
| `*` | 0 | 2 | 0, 1, 2 |
| `)` | 0, raised from −1 | 1 | 0, 1 |
| `)` | 0, raised from −1 | 0 | 0 |

*Why are two numbers enough?* The possible counts are always *all* integers from `fewest` to `most`. At the beginning this is the single number 0. A bracket shifts all possible counts by one. A star replaces a count $b$ by $b-1$, $b$ and $b+1$, so an unbroken range stays unbroken and grows by one on both sides. A count of −1 means that some `)` has no partner, and such a choice is dropped; the rest is still an unbroken range. The text is valid if 0 is possible at the end. The time is $O(n)$, the memory $O(1)$.

Without the line that raises `fewest` to 0, the text `*(` is accepted: `fewest` goes to −1 and back to 0, although the last bracket is never closed. Setting `most` to 0 when it falls below, in place of returning `False`, accepts `)`, which cannot be repaired by anything that follows.

```python
assert is_valid_with_stars("(*))")
assert not is_valid_with_stars("*(")
compare(is_valid_with_stars, is_valid_with_stars_slow,
        lambda: (random_text("()*", 7),))
```

### Min stack

Build a stack with `push`, `pop`, `top` and `get_min`, the smallest value on the stack, all in $O(1)$. The simple version calls `min(items)` for each question, which reads the whole stack.

One variable for the minimum is not enough. When the minimum leaves, we would have to search for the next one. But a stack has a helpful property: as long as an element is on the stack, nothing below it can change. So the minimum of the stack *up to this element* can be written beside the element when it is pushed.

```python
class MinStack:
    def __init__(self):
        # Pairs (value, minimum of this value and everything below).
        self.items = []

    def push(self, value):
        smallest = value
        if self.items:
            smallest = min(value, self.items[-1][1])
        self.items.append((value, smallest))

    def pop(self):
        return self.items.pop()[0]

    def top(self):
        return self.items[-1][0]

    def get_min(self):
        return self.items[-1][1]
```

| operation | returns | stack as (value, minimum) | minimum now |
|---|---|---|---|
| `push(5)` | — | `[(5, 5)]` | 5 |
| `push(3)` | — | `[(5, 5), (3, 3)]` | 3 |
| `push(4)` | — | `[(5, 5), (3, 3), (4, 3)]` | 3 |
| `pop()` | 4 | `[(5, 5), (3, 3)]` | 3 |
| `pop()` | 3 | `[(5, 5)]` | 5 |
| `get_min()` | 5 | `[(5, 5)]` | 5 |

When 3 leaves, the minimum is 5 again, without any search. On an empty stack `pop`, `top` and `get_min` raise an `IndexError`; ask whether something else is wanted.

**Less memory.** If the minimum changes rarely, store only the changes: a second stack receives a value only if it is at most the present minimum, and gives it back when this value is popped.

```python
class MinStackShort:
    def __init__(self):
        self.items = []
        self.minima = []

    def push(self, value):
        self.items.append(value)
        if not self.minima or value <= self.minima[-1]:
            self.minima.append(value)

    def pop(self):
        value = self.items.pop()
        if value == self.minima[-1]:
            self.minima.pop()
        return value

    def get_min(self):
        return self.minima[-1]
```

Here `<=` is essential. With `<`, the second of two equal minima is not stored. Push 2, 2 and 3, pop twice: the stack holds one 2, but the wrong version has already removed the minimum 2 and `get_min` stops with `IndexError`. A test with different values does not find this.

```python
for stack_class in (MinStack, MinStackShort):
    for _ in range(200):
        stack = stack_class()
        plain = []
        for _ in range(40):
            if plain and rng.random() < 0.45:
                assert stack.pop() == plain.pop()
            else:
                value = rng.randint(0, 5)
                stack.push(value)
                plain.append(value)
            if plain:
                assert stack.get_min() == min(plain)
```

### Evaluate postfix notation

In **postfix notation**, also called reverse Polish notation, an operator stands after its two operands. `2 3 4 * +` means 2 + 3 · 4. No brackets are needed. Given the list of tokens, compute the value. Ask how division is rounded. Many statements cut off the part after the point, so that −7 / 2 gives −3, while Python's `-7 // 2` gives −4.

The simple method looks for the first operator, replaces it and the two numbers before it by the result, and starts again. Every search begins at the front. But the numbers directly before an operator are always the ones that were produced last. So numbers wait on a stack.

```python
def divide(a, b):
    """Integer division that cuts off towards zero."""
    quotient = abs(a) // abs(b)
    return quotient if (a < 0) == (b < 0) else -quotient


OPERATIONS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": divide,
}


def evaluate_postfix(tokens):
    numbers = []
    for token in tokens:
        if token in OPERATIONS:
            # The right operand was pushed last, so it comes off first.
            right = numbers.pop()
            left = numbers.pop()
            operation = OPERATIONS[token]
            numbers.append(operation(left, right))
        else:
            numbers.append(int(token))
    return numbers[0]
```

For the tokens `2 9 4 - *`, which mean 2 · (9 − 4):

| token | what happens | stack afterwards |
|---|---|---|
| `2` | number: push | `[2]` |
| `9` | number: push | `[2, 9]` |
| `4` | number: push | `[2, 9, 4]` |
| `-` | pop 4 (right) and 9 (left), push 9 − 4 = 5 | `[2, 5]` |
| `*` | pop 5 (right) and 2 (left), push 2 · 5 = 10 | `[10]` |

The invariant is: the stack holds the values of all finished parts of the expression, from left to right. Each token is handled once, so the time and memory are $O(n)$.

The classic mistake is to exchange the operands. With `left` popped first, the example gives `-10`. Addition and multiplication do not show the error, so test with subtraction or division. One often reads `int(a / b)` for the division. For moderate numbers it is correct, but `a / b` is a floating-point number with about 16 digits: `int(10**17 / 3)` gives 33333333333333332, and the right quotient is 33333333333333333.

```python
assert evaluate_postfix(["2", "3", "4", "*", "+"]) == 14
assert evaluate_postfix(["7"]) == 7
assert evaluate_postfix(["0", "7", "-", "2", "/"]) == -3
```

The random test for this function follows two headings below, where infix expressions are translated into postfix.

### Calculator with plus, minus and parentheses

Now the expression is ordinary text, such as `10-(3-1)`, with numbers of several digits, spaces, `+`, `-` and parentheses. Compute its value without `eval`.

Without parentheses it would be easy: keep the total so far and the sign of the next number. An opening bracket interrupts this work. The part inside is an expression of its own, and when it is finished, we need the old total and the sign before the bracket. Brackets are nested, so these pairs wait on a stack.

```python
def calculate_sums(text):
    total = 0
    sign = 1
    number = 0
    interrupted = []
    # A plus at the end makes sure that the last number is added.
    for char in text + "+":
        if char.isdigit():
            number = number * 10 + int(char)
        elif char in "+-":
            total += sign * number
            number = 0
            sign = 1 if char == "+" else -1
        elif char == "(":
            interrupted.append((total, sign))
            total = 0
            sign = 1
        elif char == ")":
            inner = total + sign * number
            number = 0
            total, sign = interrupted.pop()
            total += sign * inner
    return total
```

The table shows the variables after each character.

| character | `total` | `sign` | `number` | `interrupted` |
|---|---|---|---|---|
| `1` | 0 | 1 | 1 | `[]` |
| `0` | 0 | 1 | 10 | `[]` |
| `-` | 10 | −1 | 0 | `[]` |
| `(` | 0 | 1 | 0 | `[(10, -1)]` |
| `3` | 0 | 1 | 3 | `[(10, -1)]` |
| `-` | 3 | −1 | 0 | `[(10, -1)]` |
| `1` | 3 | −1 | 1 | `[(10, -1)]` |
| `)` | 8 | −1 | 0 | `[]` |
| `+` (added at the end) | 8 | 1 | 0 | `[]` |

After `(` the program has saved the total 10 and the sign −1 and works on a new expression. At `)` the inner value is 3 − 1 = 2, and the total becomes 10 − 2 = 8. The number is then 0, so the final plus adds nothing.

Every character is read once: $O(n)$ time, and memory for the depth of the nesting. A minus in front of a bracket or number, as in `-(2+3)`, works too, because the number before it counts as 0. The most frequent error is to forget `number = 0`, so that a number is used twice. If it is missing in the branch for `)`, the example gives `7`. If only the total is saved and not the sign, `10-(3-1)` becomes 12.

```python
def random_sum(depth):
    if depth == 0:
        return str(rng.randint(0, 20))
    left = random_sum(depth - 1)
    right = random_sum(depth - 1)
    operator = rng.choice(["+", "-", " - "])
    if rng.random() < 0.5:
        return f"({left}{operator}{right})"
    return left + operator + right


assert calculate_sums("-(2+3)") == -5
compare(calculate_sums, eval, lambda: (random_sum(rng.randint(0, 3)),))
```

### Calculator with precedence

First take `+`, `-`, `*` and `/` without parentheses, as in `14-3*2+9/2`. The difficulty is that a product must be finished before the difference that was read earlier. Split the expression into **terms**: 14, −3 · 2 and 9 / 2. The value is the sum of the terms. When a number has been read, the operator *before* it decides what to do. After a plus or minus a new term begins. After `*` or `/`, the number belongs to the last term, which is still at hand, on top of a stack.

```python
def calculate_terms(text):
    terms = []
    number = 0
    operator_before = "+"
    for char in text + "+":
        if char.isdigit():
            number = number * 10 + int(char)
        elif char in "+-*/":
            if operator_before == "+":
                terms.append(number)
            elif operator_before == "-":
                terms.append(-number)
            elif operator_before == "*":
                terms.append(terms.pop() * number)
            else:
                terms.append(divide(terms.pop(), number))
            operator_before = char
            number = 0
    return sum(terms)
```

| operator read | `number` | `operator_before` | what happens | `terms` afterwards |
|---|---|---|---|---|
| `-` | 14 | `+` | new term | `[14]` |
| `*` | 3 | `-` | new negative term | `[14, -3]` |
| `+` | 2 | `*` | multiply the last term | `[14, -6]` |
| `/` | 9 | `+` | new term | `[14, -6, 9]` |
| `+` (added at the end) | 2 | `/` | divide the last term | `[14, -6, 4]` |

The sum is 14 − 6 + 4 = 12. The time and memory are $O(n)$. Only the last term can still change, so the stack is not really needed; Exercise 112.2 removes it. The typical error is to act on the operator that has just been read instead of the one before the number.

*(Reported: Meta, machine learning engineer, onsite, PracHub, 2026. The page says only that a calculator with precedence and integer division must be written.)*

**With parentheses too: the shunting-yard algorithm.** Dijkstra's method lets *operators* wait on a stack, until it is certain that they can be carried out. Take 2 + 3 · 4 − 5. When `*` arrives, the waiting `+` must go on waiting, because `*` binds more strongly. When `-` arrives, `*` can be carried out, and then `+` too, since it binds equally strongly and stands further left. An opening bracket is a wall: operators before it must wait until the bracket is closed.

We first cut the text into numbers and symbols. This makes the main loop much clearer.

```python
def split_tokens(text):
    tokens = []
    position = 0
    while position < len(text):
        char = text[position]
        if char.isdigit():
            end = position
            while end < len(text) and text[end].isdigit():
                end += 1
            tokens.append(int(text[position:end]))
            position = end
        else:
            if char != " ":
                tokens.append(char)
            position += 1
    return tokens


# The bracket has the lowest rank, so no operator is carried out across it.
RANK = {"(": 0, "+": 1, "-": 1, "*": 2, "/": 2}


def evaluate(text):
    numbers = []
    waiting = []

    def carry_out_top():
        operation = OPERATIONS[waiting.pop()]
        right = numbers.pop()
        left = numbers.pop()
        numbers.append(operation(left, right))

    for token in split_tokens(text):
        if isinstance(token, int):
            numbers.append(token)
        elif token == "(":
            waiting.append(token)
        elif token == ")":
            while waiting[-1] != "(":
                carry_out_top()
            waiting.pop()
        else:
            while waiting and RANK[waiting[-1]] >= RANK[token]:
                carry_out_top()
            waiting.append(token)
    while waiting:
        carry_out_top()
    return numbers[0]
```

For `2+3*4-(9-7)`, after each token:

| token | what happens | `numbers` | `waiting` |
|---|---|---|---|
| `2` | number | `2` | empty |
| `+` | `+` waits | `2` | `+` |
| `3` | number | `2 3` | `+` |
| `*` | `*` waits | `2 3` | `+ *` |
| `4` | number | `2 3 4` | `+ *` |
| `-` | 3 · 4 = 12, then 2 + 12 = 14, then `-` waits | `14` | `-` |
| `(` | wall | `14` | `- (` |
| `9` | number | `14 9` | `- (` |
| `-` | `-` waits | `14 9` | `- ( -` |
| `7` | number | `14 9 7` | `- ( -` |
| `)` | 9 − 7 = 2, then remove the wall | `14 2` | `-` |
| end | 14 − 2 = 12 | `12` | empty |

Within one bracket level, the waiting operators have rising rank from bottom to top. So the top is always the strongest, and only it must be compared with the new one. Each operator is pushed and carried out once, which gives $O(n)$ time and memory.

The comparison is `>=` and not `>`. With `>`, equal operators wait, and `8-3-1` is computed as 8 − (3 − 1) = `6`. For an operator that groups from the right, such as a power, `>` would be right. This version assumes a correct expression without a minus sign in front of a number. In an interview, ask whether such signs can occur. If they can, the next version is easier to extend.

**The recursive version.** The same rules can be written as three functions that call each other. An *expression* is a sum of terms, a *term* is a product of factors, and a *factor* is a number, a bracket with an expression inside, or a minus sign with a factor.

```python
def evaluate_recursive(text):
    tokens = deque(split_tokens(text))

    def next_is(symbols):
        return bool(tokens) and tokens[0] in symbols

    def expression():
        value = term()
        while next_is(("+", "-")):
            operation = OPERATIONS[tokens.popleft()]
            value = operation(value, term())
        return value

    def term():
        value = factor()
        while next_is(("*", "/")):
            operation = OPERATIONS[tokens.popleft()]
            value = operation(value, factor())
        return value

    def factor():
        token = tokens.popleft()
        if token == "-":
            return -factor()
        if token == "(":
            value = expression()
            # Remove the closing bracket.
            tokens.popleft()
            return value
        return token

    return expression()
```

For `2*(3+4)` the calls are: `expression` calls `term`, which calls `factor` and gets 2. It sees `*` and calls `factor` again. This one reads the bracket and calls `expression`, which returns 7 and stops in front of `)`. The bracket is removed, and the term is 2 · 7 = 14. The stack is still there: it is the stack of function calls.

**From infix to postfix.** If `carry_out_top` writes the operator into a list instead of computing, and numbers are written into the same list, the result is the postfix form. This gives the promised test for `evaluate_postfix`.

```python
def to_postfix(text):
    output = []
    waiting = []
    for token in split_tokens(text):
        if isinstance(token, int):
            output.append(str(token))
        elif token == "(":
            waiting.append(token)
        elif token == ")":
            while waiting[-1] != "(":
                output.append(waiting.pop())
            waiting.pop()
        else:
            while waiting and RANK[waiting[-1]] >= RANK[token]:
                output.append(waiting.pop())
            waiting.append(token)
    while waiting:
        output.append(waiting.pop())
    return output


def random_expression(depth, operators, brackets=True):
    if depth == 0:
        return str(rng.randint(1, 12))
    left = random_expression(depth - 1, operators, brackets)
    right = random_expression(depth - 1, operators, brackets)
    text = left + rng.choice(operators) + right
    if brackets and rng.random() < 0.5:
        return "(" + text + ")"
    return text


assert to_postfix("2*(9-4)") == ["2", "9", "4", "-", "*"]
assert evaluate("8-3-1") == 4
assert evaluate("(0-7)/2") == evaluate_recursive("-7/2") == -3
compare(calculate_terms, eval, lambda: (random_expression(3, "+-*", False),))
compare(evaluate, eval, lambda: (random_expression(3, "+-*"),))
compare(evaluate_recursive, eval, lambda: (random_expression(3, "+-*"),))
compare(lambda text: evaluate_postfix(to_postfix(text)), eval,
        lambda: (random_expression(3, "+-*"),))
```

Python's `eval` rounds divisions differently, so the random test leaves them out. The fixed cases check them.

### Decode a nested string

`3[ab]` means that `ab` is written three times. The patterns can be nested: `2[a3[c]]` becomes `acccaccc`. Ask whether numbers can have several digits (yes) and whether the input is always correct (yes).

A simple method replaces an innermost pattern, one without brackets inside, and repeats this until no bracket is left.

```python
def decode_string_slow(text):
    while "]" in text:
        end = text.index("]")
        start = text.rindex("[", 0, end)
        digits = start
        while digits > 0 and text[digits - 1].isdigit():
            digits -= 1
        block = text[start + 1:end] * int(text[digits:start])
        text = text[:digits] + block + text[end + 1:]
    return text
```

It copies the text for every pattern. In one pass, an opening bracket interrupts the present string, as in the calculator. When the bracket is closed, we need the string before it and the number in front of it.

```python
def decode_string(text):
    interrupted = []
    current = ""
    number = 0
    for char in text:
        if char.isdigit():
            number = number * 10 + int(char)
        elif char == "[":
            interrupted.append((current, number))
            current = ""
            number = 0
        elif char == "]":
            before, times = interrupted.pop()
            current = before + current * times
        else:
            current += char
    return current
```

After each character of `2[a3[c]]`:

| character | `current` | `number` | `interrupted` |
|---|---|---|---|
| `2` | `''` | 2 | `[]` |
| `[` | `''` | 0 | `[('', 2)]` |
| `a` | `'a'` | 0 | `[('', 2)]` |
| `3` | `'a'` | 3 | `[('', 2)]` |
| `[` | `''` | 0 | `[('', 2), ('a', 3)]` |
| `c` | `'c'` | 0 | `[('', 2), ('a', 3)]` |
| `]` | `'accc'` | 0 | `[('', 2)]` |
| `]` | `'acccaccc'` | 0 | `[]` |

`current` is always the decoded text of the innermost open bracket, and the stack holds, for every bracket around it, what came before and how often the inside is repeated. The time is proportional to the input plus the text that is copied, which is at most the depth of the nesting times the length of the output. The output itself can be exponentially long: `9[9[9[a]]]` has 10 characters and gives 729.

If the digits are not combined, that is, with `number = int(char)`, the text `10[a]` gives `''`: the number is 0 when the bracket opens.

```python
def random_pattern(depth):
    pieces = []
    for _ in range(rng.randint(1, 3)):
        if depth == 0 or rng.random() < 0.5:
            pieces.append(random_text("abc", 2, shortest=1))
        else:
            pieces.append(f"{rng.randint(1, 11)}[{random_pattern(depth - 1)}]")
    return "".join(pieces)


assert decode_string("") == ""
assert decode_string("3[a2[c]]") == "accaccacc"
compare(decode_string, decode_string_slow, lambda: (random_pattern(2),), trials=200)
```

### Simplify a path

A path in Unix begins at the root `/`. A dot means "here", two dots mean "one directory up", and several slashes count as one. Bring `/a/./b/../../c/` into its shortest form, `/c`. At the root, `..` does nothing. A name such as `...` is an ordinary name.

Split the path at the slashes. Only the part that was entered last can be left by `..`, so the parts live on a stack.

```python
def simplify_path(path):
    directories = []
    for part in path.split("/"):
        if part == "" or part == ".":
            continue
        if part == "..":
            if directories:
                directories.pop()
        else:
            directories.append(part)
    return "/" + "/".join(directories)
```

| `part` | `directories` before | what happens |
|---|---|---|
| `''` | `[]` | skip |
| `'a'` | `[]` | enter |
| `'.'` | `['a']` | skip |
| `'b'` | `['a']` | enter |
| `'..'` | `['a', 'b']` | leave the last directory |
| `'..'` | `['a']` | leave the last directory |
| `'c'` | `[]` | enter |
| `''` | `['c']` | skip |

The empty parts come from the slash at the beginning and at the end. The time and memory are $O(n)$. Without the test `if directories`, the path `/..` stops with `IndexError`. For a *relative* path, which does not begin with a slash, `..` at the beginning must be kept, because we do not know what lies above; ask about it.

```python
import posixpath


def random_path():
    parts = rng.choices(["a", "b", ".", "..", ""], k=6)
    return "/" + "/".join(parts).lstrip("/")


assert simplify_path("/") == "/"
assert simplify_path("/...") == "/..."
compare(simplify_path, posixpath.normpath, lambda: (random_path(),))
```

(The library function keeps exactly two slashes at the beginning, a special rule of the standard. The test avoids this case.)

### Asteroid collision

Asteroids fly along a line, all at the same speed. The absolute value is the size, a positive number flies to the right, a negative one to the left. When two meet, the smaller one is destroyed. If they are equally large, both are destroyed. Which ones survive? For `[-1, 5, 2, -2, -4, -6, 3]` the answer is `[-1, -6, 3]`.

Two asteroids meet only if the left one flies to the right and the right one to the left. So −1 and 5 never meet, and neither do two that fly in the same direction. The simple program looks for the first such neighbours, lets them collide, and starts again.

```python
def collide_slow(asteroids):
    row = list(asteroids)
    i = 0
    while i + 1 < len(row):
        left, right = row[i], row[i + 1]
        if left > 0 and right < 0:
            survivors = []
            if left > -right:
                survivors = [left]
            elif left < -right:
                survivors = [right]
            row[i:i + 2] = survivors
            i = 0
        else:
            i += 1
    return row
```

Read the row from the left. A new asteroid that flies to the left meets first the one that is *nearest* to it, the last survivor so far. So the survivors form a stack.

```python
def collide(asteroids):
    survivors = []
    for asteroid in asteroids:
        alive = True
        while alive and asteroid < 0 and survivors and survivors[-1] > 0:
            if survivors[-1] < -asteroid:
                # The one on the stack is destroyed; the new one flies on.
                survivors.pop()
            elif survivors[-1] == -asteroid:
                survivors.pop()
                alive = False
            else:
                alive = False
        if alive:
            survivors.append(asteroid)
    return survivors
```

| new | survivors before | what happens | survivors after |
|---|---|---|---|
| −1 | `[]` | stays | `[-1]` |
| 5 | `[-1]` | stays | `[-1, 5]` |
| 2 | `[-1, 5]` | stays | `[-1, 5, 2]` |
| −2 | `[-1, 5, 2]` | 2 and −2 are destroyed | `[-1, 5]` |
| −4 | `[-1, 5]` | is destroyed by 5 | `[-1, 5]` |
| −6 | `[-1, 5]` | destroys 5, stays | `[-1, -6]` |
| 3 | `[-1, -6]` | stays | `[-1, -6, 3]` |

The loop condition says when a collision happens: the new one is alive and flies left, and the last survivor flies right. The invariant is that among the survivors no further collision is possible: first come those that fly left, then those that fly right. Each asteroid is pushed and removed at most once, so the time is $O(n)$ although there is a loop inside a loop.

The branch for equal sizes needs both actions. Without the `pop`, `[5, -5]` leaves `[5]`. If the `while` is only an `if`, the new asteroid destroys at most one other, and `[1, 2, -3]` leaves `[1, -3]`.

```python
compare(collide, collide_slow,
        lambda: ([size * rng.choice([-1, 1]) for size in random_list(1, 4, 9)],))
```

## Queues and deques

A **queue** gives back the element that has waited longest: first in, first out. In Python use `collections.deque` with `append` and `popleft`, both $O(1)$. Never use `list.pop(0)`. It shifts all other elements, so it costs $O(n)$ (Chapter 106). A queue is right when things are served in the order of arrival. Examples are breadth-first search (Chapter 116), going through a tree level by level (Chapter 114), jobs that are handed from one program to another, and simulations of waiting lines.

A **deque** (double-ended queue) allows both operations at both ends in $O(1)$. It can be used as a stack, as a queue, or as a mixture. The monotonic deque below is such a mixture, and so is the search in graphs with edge weights 0 and 1 (Chapter 116). Reading in the *middle* of a deque costs $O(n)$, so it does not replace an array.

```python
# fragment
waiting = deque([start])
while waiting:
    item = waiting.popleft()
    for new_item in what_follows(item):
        waiting.append(new_item)
```

### Build a queue from two stacks

Only stacks are available. Build a queue with `push` and `pop`. The simple way pours everything into a second stack, takes the last one, and pours everything back; each `pop` then costs $O(n)$.

Pouring a stack into another one reverses the order, so the oldest element comes to the top. The observation is that there is no need to pour back. The second stack already has the right order for the next removals too. New elements wait in the first stack until the second is empty.

```python
class QueueFromStacks:
    def __init__(self):
        self.incoming = []
        self.outgoing = []

    def push(self, value):
        self.incoming.append(value)

    def pop(self):
        if not self.outgoing:
            while self.incoming:
                self.outgoing.append(self.incoming.pop())
        return self.outgoing.pop()
```

| operation | returns | `incoming`, top on the right | `outgoing`, top on the right |
|---|---|---|---|
| `push(1)` | — | `[1]` | `[]` |
| `push(2)` | — | `[1, 2]` | `[]` |
| `push(3)` | — | `[1, 2, 3]` | `[]` |
| `pop()` | 1 | `[]` | `[3, 2]` |
| `push(4)` | — | `[4]` | `[3, 2]` |
| `pop()` | 2 | `[4]` | `[3]` |
| `pop()` | 3 | `[4]` | `[]` |
| `pop()` | 4 | `[]` | `[]` |

The second `pop` finds 2 ready at the top of `outgoing` and moves nothing, although 4 has arrived in the meantime. The invariant is: the queue, from old to new, is `outgoing` read from top to bottom, followed by `incoming` read from bottom to top.

A single `pop` can cost $O(n)$. But every element is pushed once, moved at most once and removed at most once, so $n$ operations cost $O(n)$ together. This is $O(1)$ **amortized** per operation, an average over any sequence and not a matter of luck. Chapter 108 proves it with an account of saved steps.

The mistake that destroys the order is to move elements while `outgoing` is not empty. Without the test `if not self.outgoing`, the operations of the table return 1, 4, 2, 3 in place of 1, 2, 3, 4.

```python
stack_queue = QueueFromStacks()
plain_queue = deque()
for _ in range(2000):
    if plain_queue and rng.random() < 0.5:
        assert stack_queue.pop() == plain_queue.popleft()
    else:
        value = rng.randint(0, 99)
        stack_queue.push(value)
        plain_queue.append(value)
```

The theory section extends this queue: it can also tell the total, the maximum or the product of its elements at any time.

### Practice with a stack built from one queue

Now only a queue is available, and we want a stack. The queue removes at the front. So keep the *newest* element at the front. A new element arrives at the back. Then all older ones go round once, each from the front to the back.

```python
class StackFromQueue:
    def __init__(self):
        self.items = deque()

    def push(self, value):
        older = len(self.items)
        self.items.append(value)
        for _ in range(older):
            self.items.append(self.items.popleft())

    def pop(self):
        return self.items.popleft()
```

| operation | returns | queue afterwards, front on the left |
|---|---|---|
| `push(1)` | — | `[1]` |
| `push(2)` | — | `[2, 1]` |
| `push(3)` | — | `[3, 2, 1]` |
| `pop()` | 3 | `[2, 1]` |
| `pop()` | 2 | `[1]` |

The rotation keeps the order of the older elements and puts the new one before them. So after every operation the queue, read from the front, is the stack read from the top. `push` costs $O(n)$ and `pop` $O(1)$. One can also do it the other way round, with a cheap `push` and a `pop` that rotates. A trick as with two stacks does not help here, since moving elements from one queue to another does not reverse them. If the loop runs one time too often, `range(older + 1)`, the new element goes to the back again, and the structure is an ordinary queue: pushing 1, 2, 3 and popping once returns 1 and not 3.

```python
queue_stack = StackFromQueue()
plain_stack = []
for _ in range(2000):
    if plain_stack and rng.random() < 0.5:
        assert queue_stack.pop() == plain_stack.pop()
    else:
        value = rng.randint(0, 99)
        queue_stack.push(value)
        plain_stack.append(value)
try:
    StackFromQueue().pop()
except IndexError:
    pass
else:
    raise AssertionError("an empty stack should raise an error")
```

## Two small designs: a cursor and a ring buffer

### A text editor with a cursor

We want to type at a cursor, delete characters to its left, and move it. With one long string, each insertion in the middle copies all characters after it, which costs $O(n)$ for a text of length $n$.

All changes happen at one place, the cursor. Cut the text there. The left part changes only at its right end, and the right part only at its left end. These are two stacks whose tops face each other.

```text
text   m o d r ^ e l        left:  m o d r   (top is r)
                            right: l e       (top is e)
```

```python
class CursorText:
    def __init__(self):
        self.left = []
        # The character next to the cursor is on top, at the end of the list.
        self.right = []

    def type(self, text):
        self.left.extend(text)

    def delete(self, count):
        for _ in range(min(count, len(self.left))):
            self.left.pop()

    def move(self, steps):
        """Negative steps move the cursor to the left."""
        if steps < 0:
            source, target = self.left, self.right
        else:
            source, target = self.right, self.left
        for _ in range(min(abs(steps), len(source))):
            target.append(source.pop())

    def text(self):
        return "".join(self.left) + "^" + "".join(reversed(self.right))
```

| operation | `left` | `right` | text |
|---|---|---|---|
| `type('model')` | `m o d e l` | empty | `model^` |
| `move(-2)` | `m o d` | `l e` | `mod^el` |
| `type('r')` | `m o d r` | `l e` | `modr^el` |
| `delete(2)` | `m o` | `l e` | `mo^el` |
| `move(9)` | `m o e l` | empty | `moel^` |

Moving the cursor by one place moves one character from one stack to the other. Every operation costs time in proportion to the characters that it types, deletes or passes, whatever the length of the document. Only `text` reads everything; it marks the cursor with `^`. The method `move` stops at the ends, because it takes at most as many characters as there are. A common slip is to forget `reversed`: the right part is stored backwards.

```python
class SlowText:
    def __init__(self):
        self.content = ""
        self.cursor = 0

    def type(self, text):
        self.content = self.content[:self.cursor] + text + self.content[self.cursor:]
        self.cursor += len(text)

    def delete(self, count):
        start = max(0, self.cursor - count)
        self.content = self.content[:start] + self.content[self.cursor:]
        self.cursor = start

    def move(self, steps):
        self.cursor = min(len(self.content), max(0, self.cursor + steps))

    def text(self):
        return self.content[:self.cursor] + "^" + self.content[self.cursor:]


for _ in range(100):
    fast_editor = CursorText()
    slow_editor = SlowText()
    for _ in range(30):
        method = rng.choice(["type", "delete", "move"])
        if method == "type":
            argument = random_text("abc", 3)
        elif method == "delete":
            argument = rng.randint(0, 4)
        else:
            argument = rng.randint(-5, 5)
        getattr(fast_editor, method)(argument)
        getattr(slow_editor, method)(argument)
        assert fast_editor.text() == slow_editor.text()
```

### Browser history

The *back* and *forward* buttons of a browser are the same structure with pages in place of characters. `visit(page)` opens a new page, `back(steps)` and `forward(steps)` move and return the page that is then shown. There is one new rule: after a visit, forward has nothing to offer.

```python
class BrowserHistory:
    def __init__(self, homepage):
        # The last entry of `past` is the page that is shown now.
        self.past = [homepage]
        self.future = []

    def visit(self, page):
        self.past.append(page)
        self.future.clear()

    def back(self, steps):
        while steps > 0 and len(self.past) > 1:
            self.future.append(self.past.pop())
            steps -= 1
        return self.past[-1]

    def forward(self, steps):
        while steps > 0 and self.future:
            self.past.append(self.future.pop())
            steps -= 1
        return self.past[-1]
```

| operation | returns | `past` | `future` |
|---|---|---|---|
| `visit('a')` | — | `['home', 'a']` | `[]` |
| `visit('b')` | — | `['home', 'a', 'b']` | `[]` |
| `back(5)` | home | `['home']` | `['b', 'a']` |
| `forward(1)` | a | `['home', 'a']` | `['b']` |
| `visit('c')` | — | `['home', 'a', 'c']` | `[]` |
| `forward(1)` | c | `['home', 'a', 'c']` | `[]` |

The present page must always exist, so `back` keeps one page in `past`; with `while steps > 0 and self.past` the third operation would empty the stack and stop with `IndexError`. If `visit` does not clear `future`, the last operation of the table returns the page b, which was left behind on another path. A move costs $O(\text{steps})$. Undo and redo in an editor follow the same pattern (Chapter 107).

An array with a position does it in $O(1)$ per move. Store all pages and the index of the present one, move the index, and on a visit cut off or overwrite what lies behind it.

```python
class BrowserHistoryArray:
    def __init__(self, homepage):
        self.pages = [homepage]
        self.now = 0

    def visit(self, page):
        del self.pages[self.now + 1:]
        self.pages.append(page)
        self.now += 1

    def back(self, steps):
        self.now = max(0, self.now - steps)
        return self.pages[self.now]

    def forward(self, steps):
        self.now = min(len(self.pages) - 1, self.now + steps)
        return self.pages[self.now]


for _ in range(100):
    one = BrowserHistory("home")
    two = BrowserHistoryArray("home")
    for step in range(30):
        method = rng.choice(["visit", "back", "forward"])
        argument = f"page {step}" if method == "visit" else rng.randint(0, 4)
        assert getattr(one, method)(argument) == getattr(two, method)(argument)
```

### A ring buffer

A queue of limited size should live in an array of fixed length, without shifting anything. This is asked under the names *ring buffer* and *circular queue*.

Let the queue wander through the array. Removing moves its beginning one place to the right, adding writes behind its end. When the end of the array is reached, continue at index 0. The remainder of a division does exactly this.

```python
class RingBuffer:
    def __init__(self, capacity):
        self.places = [None] * capacity
        self.start = 0
        self.size = 0

    def push(self, value):
        if self.size == len(self.places):
            raise OverflowError("the buffer is full")
        free = (self.start + self.size) % len(self.places)
        self.places[free] = value
        self.size += 1

    def pop(self):
        if self.size == 0:
            raise IndexError("the buffer is empty")
        value = self.places[self.start]
        self.places[self.start] = None
        self.start = (self.start + 1) % len(self.places)
        self.size -= 1
        return value
```

| operation | returns | `places` | `start` | `size` | queue in order |
|---|---|---|---|---|---|
| `push('A')` | — | `A . .` | 0 | 1 | A |
| `push('B')` | — | `A B .` | 0 | 2 | A, B |
| `push('C')` | — | `A B C` | 0 | 3 | A, B, C |
| `pop()` | A | `. B C` | 1 | 2 | B, C |
| `push('D')` | — | `D B C` | 1 | 3 | B, C, D |
| `pop()` | B | `D . C` | 2 | 2 | C, D |

D was written to place (1 + 2) mod 3 = 0, in front of B and C in memory, but behind them in the queue. Nothing was shifted, and all operations are $O(1)$.

Storing the *size* avoids a known trap. If only the start and the end are kept, they are equal both when the buffer is empty and when it is full. The other usual solution leaves one place unused. Ask what should happen when the buffer is full. A logger may overwrite the oldest entry, a job queue must not. To overwrite, move `start` forward too:

```python
class OverwritingRing(RingBuffer):
    def push(self, value):
        if self.size == len(self.places):
            self.pop()
        super().push(value)
```

This is what `deque(maxlen=capacity)` does. Exercise 112.26 uses such a buffer for training data, and Exercise 112.32 for a moving average.

```python
for ring_class, longest in ((RingBuffer, None), (OverwritingRing, 4)):
    ring = ring_class(4)
    plain_queue = deque(maxlen=longest)
    for step in range(1000):
        if plain_queue and rng.random() < 0.45:
            assert ring.pop() == plain_queue.popleft()
        elif ring_class is OverwritingRing or len(plain_queue) < 4:
            ring.push(step)
            plain_queue.append(step)
        else:
            try:
                ring.push(step)
            except OverflowError:
                continue
            raise AssertionError("a full buffer accepted a value")
```

A counter for the hits of the last five minutes is Exercise 112.23, and the game snake, whose body is a queue, Exercise 112.25.

## Which structure does the problem need?

| What the problem asks | Structure | Reason |
|---|---|---|
| the item opened last must be closed first | stack | nesting |
| items are served in the order of arrival | queue | fairness, or distance in breadth-first search |
| for every element, the nearest larger or smaller one | monotonic stack | useless candidates are removed from the end |
| the largest or smallest in a moving window | monotonic deque | candidates also become too old, at the front |
| the best of all remaining items | heap (Chapter 115) | no position, only a priority |
| remove a known item from the middle | doubly linked list with a dictionary | removal and search in constant time |

The step from a stack to a monotonic stack is a question about the items that are waiting: *can a new item make an old one useless for ever?* If yes, remove the old one at once. The step from a monotonic stack to a deque is a second question: *can an item become too old?* If yes, items also leave at the other end.

## Monotonic stacks

People stand in a line, and everyone looks to the right for the first person who is taller. When a very tall person joins the line, many get their answer at once, and nobody behind this person will ever look at them again. A **monotonic stack** is the list of those who are still waiting. It stays sorted by itself, because everyone who could disturb the order has just been removed.

You recognize the family by the words "next greater", "previous smaller", "how long until", "how far can it extend", or by a demand to remove elements so that the rest is as small as possible. The pattern has two places at which an answer can be read.

```python
# fragment
stack = []
for i, value in enumerate(values):
    while stack and values[stack[-1]] < value:
        # i is the next greater position for the one that leaves.
        waiting = stack.pop()
        next_greater[waiting] = i
    # Now stack[-1], if it exists, is the previous position
    # with a value that is greater than or equal to this one.
    stack.append(i)
```

The comparison in the `while` decides everything. The table shows the four versions.

| Removed while the top is … the new value | Order in the stack, bottom to top | The new one is, for the removed | The remaining top is, for the new one |
|---|---|---|---|
| `<` | never rising | next greater | previous greater or equal |
| `<=` | falling | next greater or equal | previous greater |
| `>` | never falling | next smaller | previous smaller or equal |
| `>=` | rising | next smaller or equal | previous smaller |

Do not learn the table by heart. Say what the waiting elements wait for, and test with two equal values.

### Next Greater Element

For each element of a list, find the first larger one to its right, or −1 if there is none. For `[4, 2, 3, 1, 5]` the answer is `[5, 3, 5, 5, -1]`. "First" means the nearest, not the smallest larger one. Ask whether "greater" is strict.

```python
def next_greater_slow(nums):
    result = []
    for i in range(len(nums)):
        larger = [value for value in nums[i + 1:] if value > nums[i]]
        result.append(larger[0] if larger else -1)
    return result
```

This looks at up to $n^2/2$ pairs. For a falling list such as 5, 4, 3, 2, 1, every element walks to the end and finds nothing. Turn the search round. Do not let each element look for its answer. Let each new element look for those to whom it *is* the answer. These are the waiting elements that are smaller. Of the waiting ones, the most recent is always the smallest, as we will see, so the search can stop at the first one that is not smaller.

```python
def next_greater(nums):
    result = [-1] * len(nums)
    # Positions that still wait for a larger value.
    waiting = []
    for i, value in enumerate(nums):
        while waiting and nums[waiting[-1]] < value:
            result[waiting.pop()] = value
        waiting.append(i)
    return result
```

The program stores positions. For reading, the table also shows the values.

| `i` | `value` | `waiting` before: position (value) | who gets the answer | `waiting` afterwards |
|---|---|---|---|---|
| 0 | 4 | empty | nobody | 0 (4) |
| 1 | 2 | 0 (4) | nobody | 0 (4), 1 (2) |
| 2 | 3 | 0 (4), 1 (2) | position 1 (value 2) gets 3 | 0 (4), 2 (3) |
| 3 | 1 | 0 (4), 2 (3) | nobody | 0 (4), 2 (3), 3 (1) |
| 4 | 5 | 0 (4), 2 (3), 3 (1) | position 3 (value 1) gets 5, position 2 (value 3) gets 5, position 0 (value 4) gets 5 | 4 (5) |

At the end the 5 still waits, and its answer remains −1.

**Why is it right?** The values on the stack never rise from bottom to top, because everything smaller than a new value is removed before the new one is put on top. So if the top is not smaller than the new value, nobody below is either, and the loop may stop. Now suppose that a new value removes the element at position `j`. No value between them was larger than the one at `j`, since a larger one would have removed it earlier. So the new value is the *first* larger one. The answer is final.

**Why is it fast?** There is a loop inside a loop, but do not multiply. Every position is put on the stack once and removed at most once. All rounds of the inner loop together are at most $n$. The time is $O(n)$, and the memory is $O(n)$ for a falling list.

**Equal values.** For `[2, 2, 3]` both 2s wait until the 3 arrives, and the answer is `[3, 3, -1]`. With `<=` in the comparison, the second 2 removes the first, and the result is `[2, 3, -1]`. This is right for "greater or equal" and wrong for "greater". A test with different values does not show the difference.

**Asked only for some values.** The list `nums` has different values, and a second list names those whose answers are wanted, in this order. *(Reported: Pinduoduo, PracHub, in our wording.)* Compute all answers once and look them up.

```python
def next_greater_for(queries, nums):
    answer_of = dict(zip(nums, next_greater(nums)))
    return [answer_of[value] for value in queries]
```

For the queries `[1, 4]` and the list `[4, 2, 3, 1, 5]` the dictionary is `{4: 5, 2: 3, 3: 5, 1: 5, 5: -1}`, and the result is `[5, 5]`. The time is linear in the length of both lists. Searching each query from its position would again be quadratic.

```python
assert next_greater_for([1, 4], [4, 2, 3, 1, 5]) == [5, 5]
compare(next_greater, next_greater_slow, lambda: (random_list(0, 6, 10),))
```

### Daily Temperatures

For each day, say how many days one must wait for a warmer one, or 0 if none comes. For `[20, 22, 21, 21, 23]` the answer is `[1, 3, 2, 1, 0]`. It is the same search. Only the answer is a distance, which is why the stack must hold positions.

```python
def days_until_warmer(temperatures):
    days = [0] * len(temperatures)
    waiting = []
    for today, temperature in enumerate(temperatures):
        while waiting and temperatures[waiting[-1]] < temperature:
            earlier = waiting.pop()
            days[earlier] = today - earlier
        waiting.append(today)
    return days
```

| `today` | temperature | `waiting` before: day (temperature) | whose waiting ends | `waiting` afterwards |
|---|---|---|---|---|
| 0 | 20 | empty | nobody | 0 (20) |
| 1 | 22 | 0 (20) | day 0: 1 day | 1 (22) |
| 2 | 21 | 1 (22) | nobody | 1 (22), 2 (21) |
| 3 | 21 | 1 (22), 2 (21) | nobody | 1 (22), 2 (21), 3 (21) |
| 4 | 23 | 1 (22), 2 (21), 3 (21) | day 3: 1 day, day 2: 2 days, day 1: 3 days | 4 (23) |

Day 3 is exactly as warm as day 2 and does not end its waiting. With `<=` the result would be `[1, 3, 1, 1, 0]`. The cost is $O(n)$ as before. If the stack holds temperatures instead of days, the distance cannot be computed; this is the most common wrong start.

```python
def days_until_warmer_slow(temperatures):
    days = []
    for i, today in enumerate(temperatures):
        warmer = [j - i for j in range(i, len(temperatures)) if temperatures[j] > today]
        days.append(warmer[0] if warmer else 0)
    return days


compare(days_until_warmer, days_until_warmer_slow, lambda: (random_list(0, 6, 10),))
```

### Next greater element in a circle

After the last element the list continues with the first. For `[3, 1, 2]` the answer is `[-1, 2, 3]`: the 2 finds the 3 at the beginning of the next lap. One could write the list twice, one copy behind the other, and use the program from above. It is enough to *read* it twice.

```python
def next_greater_circular(nums):
    n = len(nums)
    result = [-1] * n
    waiting = []
    for step in range(2 * n):
        value = nums[step % n]
        while waiting and nums[waiting[-1]] < value:
            result[waiting.pop()] = value
        # In the second lap nobody new begins to wait.
        if step < n:
            waiting.append(step)
    return result
```

| `step` | `value` | `waiting` before | who gets the answer | `waiting` afterwards |
|---|---|---|---|---|
| 0 | 3 | empty | nobody | 0 (3) |
| 1 | 1 | 0 (3) | nobody | 0 (3), 1 (1) |
| 2 | 2 | 0 (3), 1 (1) | position 1 (value 1) gets 2 | 0 (3), 2 (2) |
| 3 | 3 | 0 (3), 2 (2) | position 2 (value 2) gets 3 | 0 (3) |
| 4 | 1 | 0 (3) | nobody | 0 (3) |
| 5 | 2 | 0 (3) | nobody | 0 (3) |

Two laps are enough, because an element sees every other one within one full lap after its own position. The largest value keeps −1. The time is $O(n)$: 2n steps, and each position is still pushed and removed at most once. With one lap only, `[3, 1, 2]` gives `[-1, 2, -1]`.

```python
def next_greater_circular_slow(nums):
    n = len(nums)
    result = []
    for i in range(n):
        lap = [nums[(i + d) % n] for d in range(1, n)]
        result.append(next((value for value in lap if value > nums[i]), -1))
    return result


compare(next_greater_circular, next_greater_circular_slow,
        lambda: (random_list(0, 5, 8),))
```

### Stock span: answers to the left, one day at a time

Prices arrive one per day. After each price, say for how many days in a row, up to and including today, the price was at most today's. For 100, 80, 60, 70, 60, 75, 85 the spans are 1, 1, 1, 2, 1, 4, 6.

Walking back day by day costs $O(n)$ for each price. The day before the span is the *previous greater* price. This is the second place in the pattern: after the smaller or equal prices have been removed, the top of the stack is the answer. The removed days need not be looked at one by one, if each entry remembers how many days it covers.

```python
class StockSpan:
    def __init__(self):
        # Pairs (price, span); the prices fall from bottom to top.
        self.stack = []

    def next(self, price):
        span = 1
        while self.stack and self.stack[-1][0] <= price:
            span += self.stack.pop()[1]
        self.stack.append((price, span))
        return span
```

| `price` | removed (price, span) | `span` | `stack` afterwards |
|---|---|---|---|
| 100 | nothing | 1 | `[(100, 1)]` |
| 80 | nothing | 1 | `[(100, 1), (80, 1)]` |
| 60 | nothing | 1 | `[(100, 1), (80, 1), (60, 1)]` |
| 70 | (60, 1) | 2 | `[(100, 1), (80, 1), (70, 2)]` |
| 60 | nothing | 1 | `[(100, 1), (80, 1), (70, 2), (60, 1)]` |
| 75 | (60, 1), (70, 2) | 4 | `[(100, 1), (80, 1), (75, 4)]` |
| 85 | (75, 4), (80, 1) | 6 | `[(100, 1), (85, 6)]` |

When 75 arrives, it takes over the span 1 of the price 60 and the span 2 of the price 70, which stands for two days. So it covers 1 + 1 + 2 = 4 days. The price 80 stays, because it is greater. The total time for $n$ prices is $O(n)$, so $O(1)$ amortized per price. Here the comparison is `<=`, since equal prices belong to the span. With `<`, the prices 5, 5 would give the spans 1, 1 instead of 1, 2.

```python
def spans(prices):
    counter = StockSpan()
    return [counter.next(price) for price in prices]


def spans_slow(prices):
    result = []
    for today in range(len(prices)):
        day = today
        while day >= 0 and prices[day] <= prices[today]:
            day -= 1
        result.append(today - day)
    return result


compare(spans, spans_slow, lambda: (random_list(0, 5, 10),))
```

### Find the nearest strictly smaller neighbour on both sides

For every position, return the index of the nearest strictly smaller element to the left and to the right, or `None`. Several of the next problems are built on these two lists. In `[3, 1, 1, 2]`, the second 1 is the left answer for 2, and the first 1 is the right answer for 3. Neither 1 is strictly smaller than the other.

One could read the right answers when elements are removed and the left answers from the top. But with equal values the two need different comparisons, as the table of the four versions shows. It is clearer to run the same scan twice, from the left and from the right, and to read the top both times.

```python
def nearest_smaller(values):
    def scan(positions):
        answer = [None] * len(values)
        stack = []
        for i in positions:
            while stack and values[stack[-1]] >= values[i]:
                stack.pop()
            if stack:
                answer[i] = stack[-1]
            stack.append(i)
        return answer

    n = len(values)
    return scan(range(n)), scan(range(n - 1, -1, -1))
```

The scan from the left for `[3, 1, 1, 2]`:

| `i` | value | `stack` before | removed | left answer | `stack` afterwards |
|---|---|---|---|---|---|
| 0 | 3 | empty | nothing | `None` | 0 (3) |
| 1 | 1 | 0 (3) | 0 (3) | `None` | 1 (1) |
| 2 | 1 | 1 (1) | 1 (1) | `None` | 2 (1) |
| 3 | 2 | 2 (1) | nothing | 2 | 2 (1), 3 (2) |

Why may the removed positions be forgotten? Let `j` be one of them. Its value is not smaller than the value at `i`, and `i` is closer to everything that comes later. So whenever `j` would be an answer later on, `i` is a better one. This holds for equal values too. Each scan pushes and removes every position at most once, so the total time and the memory are $O(n)$. With `>` in place of `>=`, equal values stay on the stack, and the left answer of the second 1 would be the first 1, which is not smaller.

```python
def nearest_smaller_slow(values):
    n = len(values)
    left = []
    right = []
    for i in range(n):
        smaller = [j for j in range(n) if values[j] < values[i]]
        left.append(max((j for j in smaller if j < i), default=None))
        right.append(min((j for j in smaller if j > i), default=None))
    return left, right


assert nearest_smaller([]) == ([], [])
compare(nearest_smaller, nearest_smaller_slow, lambda: (random_list(0, 5, 9),))
```

### Largest rectangle in a histogram

Bars of width 1 stand side by side. Find the area of the largest rectangle that fits inside them. For the heights `[3, 5, 4, 2]` it is 9. *(Reported: Palo Alto Networks, PracHub, title only.)*

```text
5  . # . .
4  . # # .
3  # # # .      the first three bars at height 3: area 9
2  # # # #
1  # # # #
   3 5 4 2
```

The simple program tries every block of bars. The rectangle over a block is as high as its lowest bar.

```python
def largest_rectangle_slow(heights):
    best = 0
    for start in range(len(heights)):
        lowest = heights[start]
        for end in range(start, len(heights)):
            lowest = min(lowest, heights[end])
            best = max(best, lowest * (end - start + 1))
    return best
```

This is $O(n^2)$. Most blocks are not interesting. The best rectangle is exactly as high as one of its bars, since otherwise it could be made higher. So there is one candidate for each bar: a rectangle of its height that extends to the left and to the right until the first *lower* bar. If the lower neighbours stand at `left` and `right`, the bars strictly between them are covered, and the width is `right - left - 1`. If there is no lower bar on a side, take the position just outside the list.

Two scans of `nearest_smaller` solve the problem already. One scan is enough if we read both answers at the moment when a bar leaves the stack. The new bar that removes it is its right limit, and the bar below it on the stack is its left limit.

```python
def largest_rectangle(heights):
    best = 0
    # Positions of bars with rising heights.
    stack = []
    # A bar of height 0 at the end removes everything that is left.
    for right, height in enumerate(heights + [0]):
        while stack and heights[stack[-1]] >= height:
            top = stack.pop()
            left = stack[-1] if stack else -1
            best = max(best, heights[top] * (right - left - 1))
        stack.append(right)
    return best
```

| `right`, `height` | removed: `top` (height) | `left` | width | area | `best` afterwards |
|---|---|---|---|---|---|
| 0, 3 | nothing, push 0 | — | — | — | 0 |
| 1, 5 | nothing, push 1 | — | — | — | 0 |
| 2, 4 | 1 (5) | 0 | 1 | 5 | 5 |
| 3, 2 | 2 (4) | 0 | 2 | 8 | 8 |
| 3, 2 | 0 (3) | −1 | 3 | 9 | 9 |
| 4, 0 | 3 (2) | −1 | 4 | 8 | 9 |

Look at the row in which the bar of height 4 is removed. It stands at index 2, but its rectangle has width 2, because the bar of height 5 at index 1 is also high enough. That bar left the stack earlier. The only trace of it is the *gap* between the positions 0 and 2. This is why the width uses the new top of the stack and not the index of the removed bar.

**Why it is right.** When `top` is removed by the bar at `right`, all bars between them were higher than or equal to `top`, since they have left the stack before it. And the bars between `left` and `top` were removed by `top` itself or by bars in between, so they are not lower either. The bar at `left` is lower. So the rectangle cannot be extended, with one exception: equal heights. For `[2, 2]` the second bar removes the first one at width 1, although the right limit is not lower. But then the second bar is removed at the end with `left = -1` and width 2, which is the right answer for both. In a group of equal bars the last one always gets the full width.

Each bar is pushed and removed once: $O(n)$ time and memory.

| Wrong version | Heights | It returns | Right answer |
|---|---|---|---|
| width `right - top` | `[5, 4]` | `5` | `8` |
| no bar of height 0 at the end | `[1, 2, 3]` | `0` | `4` |

The first one forgets that the height 4 also covers the bar before it. In the second one the bars rise, nothing is ever removed, and no area is computed.

```python
assert largest_rectangle([]) == 0
assert largest_rectangle([2, 2]) == 4
compare(largest_rectangle, largest_rectangle_slow, lambda: (random_list(0, 6, 9),))
```

### The same histogram with start positions

There is another way to write this algorithm, which some find easier because it avoids the width formula. Store on the stack each height together with the place where a rectangle of this height could *begin*. When a lower bar arrives, remove the higher ones and compute their areas, up to but not including the new bar. The new bar takes over the start of the last one removed, because all bars since then were at least as high as the new one.

```python
def largest_rectangle_with_starts(heights):
    best = 0
    # Pairs (start, height) with rising heights.
    stack = []
    for right, height in enumerate(heights + [0]):
        start = right
        while stack and stack[-1][1] > height:
            start, taller = stack.pop()
            best = max(best, taller * (right - start))
        if not stack or stack[-1][1] < height:
            stack.append((start, height))
    return best
```

For the heights `[1, 4, 3]`:

| `right` | `height` | closed rectangles | `best` | `stack` afterwards |
|---|---|---|---|---|
| 0 | 1 | nothing | 0 | `[(0, 1)]` |
| 1 | 4 | nothing | 0 | `[(0, 1), (1, 4)]` |
| 2 | 3 | height 4 from 1: 4 · 1 = 4 | 4 | `[(0, 1), (1, 3)]` |
| 3 | 0 | height 3 from 1: 3 · 2 = 6; height 1 from 0: 1 · 3 = 3 | 6 | `[(0, 0)]` |

The bar of height 4 closes with width 1, and its start, position 1, is handed to the height 3, which can later span two bars. If a bar of equal height is already on the stack, nothing is added, and the earlier start stays valid. If the start is not taken over, so that `(right, height)` is stored, the example gives `4` in place of `6`. The cost is the same as before.

```python
compare(largest_rectangle_with_starts, largest_rectangle_slow,
        lambda: (random_list(0, 6, 9),))
```

### Maximal rectangle of ones in a matrix

A matrix contains 0 and 1. Find the area of the largest rectangle that contains only ones.

```text
1 0 1 1
1 1 1 1
0 1 1 1
```

Here it is 6, the ones in the last two rows and the last three columns. There are about $m^2n^2/4$ rectangles in a matrix with $m$ rows and $n$ columns. Checking each one cell by cell is hopeless for large inputs, although it is a good test.

Fix the *bottom* row of the rectangle. Above each cell of this row stands a column of ones, up to the first zero. These columns form a histogram, and a rectangle of ones with this bottom row is a rectangle in the histogram. From one row to the next, the heights are easy to update: a one makes the column higher by 1, a zero sets it to 0.

```python
def maximal_rectangle(matrix):
    if not matrix:
        return 0
    heights = [0] * len(matrix[0])
    best = 0
    for row in matrix:
        for column, cell in enumerate(row):
            heights[column] = heights[column] + 1 if cell == 1 else 0
        best = max(best, largest_rectangle(heights))
    return best
```

| `row` | `heights` | largest rectangle here | `best` afterwards |
|---|---|---|---|
| `[1, 0, 1, 1]` | `[1, 0, 1, 1]` | 2 | 2 |
| `[1, 1, 1, 1]` | `[2, 1, 2, 2]` | 4 | 4 |
| `[0, 1, 1, 1]` | `[0, 2, 3, 3]` | 6 | 6 |

In the second row all four columns are used at height 1, or the last two at height 2, both with area 4. In the third row three neighbouring columns have a height of at least 2, which gives 6. Every rectangle has some bottom row, so none is missed. Each row costs $O(n)$ for the update and for the histogram, so the total time is $O(mn)$, which is as long as reading the matrix, and the memory is $O(n)$. Often the cells are the *characters* `"0"` and `"1"`; then `cell == 1` is never true and the result is 0. If a zero does not reset the height but only leaves it unchanged, columns seem to continue through a hole: `[[1], [0], [1]]` gives `2`.

```python
def random_matrix(low, high, longest):
    rows = rng.randint(1, longest)
    columns = rng.randint(1, longest)
    return [[rng.randint(low, high) for _ in range(columns)] for _ in range(rows)]


def maximal_rectangle_slow(matrix):
    best = 0
    rows, columns = len(matrix), len(matrix[0])
    for top, bottom in itertools.combinations(range(rows + 1), 2):
        for left, right in itertools.combinations(range(columns + 1), 2):
            if all(all(row[left:right]) for row in matrix[top:bottom]):
                best = max(best, (bottom - top) * (right - left))
    return best


compare(maximal_rectangle, maximal_rectangle_slow, lambda: (random_matrix(0, 1, 5),))
compare(maximal_rectangle, maximal_rectangle_slow,
        lambda: ([[min(1, cell) for cell in row] for row in random_matrix(0, 3, 5)],))
```

### Trapping rain water with a stack

Chapter 111 introduces this problem, under "Trapping Rain Water": how much water stays on top of a row of bars? It finds the walls with two lists. Here are the two other solutions. We use the heights `[3, 0, 2, 0, 4, 1, 2]`, which hold 8 units.

```text
4  . . . . # . .
3  # ~ ~ ~ # . .
2  # ~ # ~ # ~ #
1  # ~ # ~ # # #
   3 0 2 0 4 1 2
```

The solution with two lists adds the water *column by column*. The stack adds it *layer by layer*. Think of water that lies in a hollow. A hollow has a floor, a wall on the left and a wall on the right. The right wall is noticed when it arrives: it is the first bar that is higher than the floor. The left wall is the bar below the floor on the stack. This is again "next greater" and "previous greater" at the same moment.

```python
def trap_with_stack(heights):
    water = 0
    # Positions of bars with falling heights, still open to the right.
    stack = []
    for right, height in enumerate(heights):
        while stack and heights[stack[-1]] < height:
            floor = stack.pop()
            if not stack:
                # No wall on the left: the water runs off.
                break
            left = stack[-1]
            depth = min(heights[left], height) - heights[floor]
            water += depth * (right - left - 1)
        stack.append(right)
    return water
```

| `right` | `height` | `floor` (height) | `left` (height) | depth | width | `water` afterwards |
|---|---|---|---|---|---|---|
| 0 | 3 | nothing | — | — | — | 0 |
| 1 | 0 | nothing | — | — | — | 0 |
| 2 | 2 | 1 (0) | 0 (3) | 2 | 1 | 2 |
| 3 | 0 | nothing | — | — | — | 2 |
| 4 | 4 | 3 (0) | 2 (2) | 2 | 1 | 4 |
| 4 | 4 | 2 (2) | 0 (3) | 1 | 3 | 7 |
| 4 | 4 | 0 (3) | none | — | — | 7 |
| 5 | 1 | nothing | — | — | — | 7 |
| 6 | 2 | 5 (1) | 4 (4) | 1 | 1 | 8 |

When the bar of height 4 arrives, it fills three things. First the hole above index 3, up to the height 2 of its left neighbour. Then a layer of depth 1 that lies over the bars 1 to 3, from height 2 up to 3; its width is 3, because it also covers the parts that are already filled. Then the bar 3 at index 0 is removed, there is no wall on its left, and nothing more can be kept.

Each layer is counted once, namely when its floor is removed. Between `left` and `right` everything is filled up to the height of the floor. The time and the memory are $O(n)$. The common mistake is again the width: with `right - floor` in place of `right - left - 1`, the example gives `7`. If two bars have the same height, the first one stays on the stack below the second, and the layer over the second has depth 0. This does no harm.

### Trapping rain water with two pointers

*(Reported: Tesla, "optimize trapping rain water" with constant space, PracHub, title only.)*

The level above a bar is the lower of the two walls: the highest bar to its left and the highest bar to its right, both including the bar itself. The two lists of Chapter 111 store all these walls. Can we do without the lists?

Put one pointer at each end. Remember the highest bar that each pointer has seen. Say the left pointer has seen a highest bar of 3, and the right pointer one of 4. Then for the bar at the left pointer, the left wall is known exactly: 3. The right wall is not known, but it is *at least* 4. This is enough, since the lower of the two is 3 in any case. So the side with the lower wall can be finished, and its pointer moves.

```python
def trap(heights):
    left = 0
    right = len(heights) - 1
    wall_left = 0
    wall_right = 0
    water = 0
    while left <= right:
        wall_left = max(wall_left, heights[left])
        wall_right = max(wall_right, heights[right])
        if wall_left <= wall_right:
            water += wall_left - heights[left]
            left += 1
        else:
            water += wall_right - heights[right]
            right -= 1
    return water
```

| `left` | `right` | `wall_left` | `wall_right` | decision | `water` afterwards |
|---|---|---|---|---|---|
| 0 | 6 | 3 | 2 | finish bar 6: 2 − 2 = 0 | 0 |
| 0 | 5 | 3 | 2 | finish bar 5: 2 − 1 = 1 | 1 |
| 0 | 4 | 3 | 4 | finish bar 0: 3 − 3 = 0 | 1 |
| 1 | 4 | 3 | 4 | finish bar 1: 3 − 0 = 3 | 4 |
| 2 | 4 | 3 | 4 | finish bar 2: 3 − 2 = 1 | 5 |
| 3 | 4 | 3 | 4 | finish bar 3: 3 − 0 = 3 | 8 |
| 4 | 4 | 4 | 4 | finish bar 4: 4 − 4 = 0 | 8 |

The right side works first, because its wall 2 is lower than 3. When the right pointer reaches the bar of height 4, the left wall is the lower one, and the left pointer does the rest.

**Why it is right.** Suppose `wall_left <= wall_right`. The bar at `left` has the exact left wall `wall_left`. Its right wall is the maximum over everything to its right, which includes the bar that gave `wall_right`, so it is at least `wall_right`. The minimum of the two is therefore `wall_left`. The other case is symmetric. In each round one bar is finished, so the time is $O(n)$, and the memory is $O(1)$.

The mistake to avoid is to move the *other* pointer, the one with the higher wall. Then a level is used that is not yet certain. For `[3, 0, 1]` this version computes `5`, and the right answer is `1`. One may also compare `heights[left]` with `heights[right]` instead of the walls; this version is known too and is right, but its proof needs one more step.

```python
def trap_slow(heights):
    water = 0
    for i, height in enumerate(heights):
        level = min(max(heights[:i + 1]), max(heights[i:]))
        water += level - height
    return water


assert trap([]) == trap_with_stack([]) == 0
compare(trap, trap_slow, lambda: (random_list(0, 6, 10),))
compare(trap_with_stack, trap_slow, lambda: (random_list(0, 6, 10),))
```

### Sum of subarray minimums

Take the smallest element of every contiguous block of a list and add them all. For `[3, 1, 2]` there are six blocks. Their minimums are 3, 1, 2 for the single elements, 1 and 1 for the pairs, and 1 for the whole list, together 9.

```python
def sum_of_minimums_slow(nums):
    total = 0
    for start in range(len(nums)):
        smallest = nums[start]
        for value in nums[start:]:
            smallest = min(smallest, value)
            total += smallest
    return total
```

There are $n(n+1)/2$ blocks, so this takes $O(n^2)$. Turn the question round: *for how many blocks is this element the minimum?* Then multiply and add. This way of counting is called **counting contributions**, and it helps in many problems.

A block in which the element at `i` is the minimum must contain `i` and must not contain a smaller element. So it starts somewhere between the previous smaller element and `i`, and ends somewhere between `i` and the next smaller one. If there are $L_i$ possible starts and $R_i$ possible ends, every start can be combined with every end, and the sum is

```math
\sum_{i}a_i\,L_i\,R_i.
```

For the 1 in `[3, 1, 2]`: it can start at index 0 or 1 and end at index 1 or 2, so it is the minimum of 2 · 2 = 4 blocks.

If the same minimum occurs twice in a block, the block must be counted for only one of the two. So on one side we stop at a strictly smaller element, and on the other side at a smaller *or equal* one.

```python
def sum_of_minimums(nums):
    n = len(nums)
    # Number of possible starts: stop after the previous strictly smaller value.
    starts = [0] * n
    stack = []
    for i in range(n):
        while stack and nums[stack[-1]] >= nums[i]:
            stack.pop()
        starts[i] = i - (stack[-1] if stack else -1)
        stack.append(i)
    # Number of possible ends: stop before the next smaller or equal value.
    ends = [0] * n
    stack = []
    for i in range(n - 1, -1, -1):
        while stack and nums[stack[-1]] > nums[i]:
            stack.pop()
        ends[i] = (stack[-1] if stack else n) - i
        stack.append(i)
    return sum(nums[i] * starts[i] * ends[i] for i in range(n))
```

For `[3, 1, 2, 1]`, with two equal minimums:

| `i` | value | possible starts | possible ends | blocks | contribution |
|---|---|---|---|---|---|
| 0 | 3 | 1 | 1 | 1 | 3 |
| 1 | 1 | 2 | 2 | 4 | 4 |
| 2 | 2 | 1 | 1 | 1 | 2 |
| 3 | 1 | 4 | 1 | 4 | 4 |
| sum |  |  |  | 10 | 13 |

The two 1s share the work. The second one may reach back over the first, since only a strictly smaller value stops it, and gets all blocks that contain both. The first one must stop before the second. Together they count 4 · 1 + 2 · 2 = 8 of the 10 blocks, and no block twice.

With strict comparisons on both sides, `[2, 2]` gives `8` in place of `6`, because the block with both 2s is counted for each of them. With "smaller or equal" on both sides it is counted for neither, and the result is `4`. The time is $O(n)$ for two scans, the memory $O(n)$. Sums of this kind become large, and a task may ask for the remainder after division by some number.

**In one scan.** Let `ending[i]` be the sum of the minimums of all blocks that end at `i`. If the previous smaller element stands at `j`, the blocks that start after `j` have the minimum `nums[i]`. The blocks that start at `j` or before have the same minimum as without the elements after `j`, because `nums[i]` and everything between are larger than `nums[j]`. So `ending[i] = nums[i] * (i - j) + ending[j]`.

```python
def sum_of_minimums_one_scan(nums):
    ending = [0] * len(nums)
    stack = []
    for i, value in enumerate(nums):
        while stack and nums[stack[-1]] >= value:
            stack.pop()
        if stack:
            j = stack[-1]
            ending[i] = value * (i - j) + ending[j]
        else:
            ending[i] = value * (i + 1)
        stack.append(i)
    return sum(ending)
```

For `[3, 1, 2]` the values of `ending` are 3, 2 and 2 + 2 = 4, together 9. Exercise 112.31 uses the same idea for the difference between the largest and the smallest element.

```python
compare(sum_of_minimums, sum_of_minimums_slow, lambda: (random_list(0, 5, 9),))
compare(sum_of_minimums_one_scan, sum_of_minimums_slow,
        lambda: (random_list(-4, 5, 9),))
```

### Remove k digits

From a number, given as text, remove `k` digits so that the remaining number is as small as possible. The order of the digits stays. For `"52934"` and `k = 3` the answer is `"23"`. Drop zeros at the front, and return `"0"` if nothing is left.

Trying all choices means choosing which digits to keep, and there are exponentially many ways. What makes a number small? All results have the same length. For two numbers of equal length, the first position in which they differ decides. So a small digit should come as far to the front as possible. Read from the left. If a digit is smaller than the one before it, removing the larger one in front of it brings the small digit forward.

```python
def remove_k_digits(number, k):
    kept = []
    for digit in number:
        while k > 0 and kept and kept[-1] > digit:
            kept.pop()
            k -= 1
        kept.append(digit)
    # The digits never fall now: the last ones are the largest.
    if k > 0:
        kept = kept[:-k]
    return "".join(kept).lstrip("0") or "0"
```

| `digit` | what happens | `k` left | `kept` afterwards |
|---|---|---|---|
| 5 | keep 5 | 3 | 5 |
| 2 | remove 5, keep 2 | 2 | 2 |
| 9 | keep 9 | 2 | 2 9 |
| 3 | remove 9, keep 3 | 1 | 2 3 |
| 4 | keep 4 | 1 | 2 3 4 |
| end | cut off the last 1 | 0 | 2 3 |

**Why it is right.** Suppose that the last kept digit is larger than the new one and a removal is still allowed. Compare the two decisions. If we keep the larger digit, this place of the result holds it or something from before. If we remove it, the place holds the smaller digit, and everything before is unchanged. Any result with the larger digit in this place is therefore larger, whatever happens later. If the digits never fall, no removal in the front helps, and removing the last digit is the best choice, since it is the largest.

Every digit is pushed and removed at most once, so the time and memory are $O(n)$. The digits are compared as characters, which gives the same order as for numbers, because each is a single digit.

Two special cases are easily forgotten. If the digits never fall, nothing is removed in the loop: without the cut at the end, `"1234"` with `k = 2` gives `'1234'`. And zeros can come to the front: `"1002"` with `k = 1` gives `"002"`, so 2. A third mistake is `>=` in the comparison. It wastes a removal on an equal digit: `"112"` with `k = 1` gives `'12'`, and the right answer is `'11'`.

Exercise 112.19 adds the condition that every letter must be kept once.

```python
def remove_k_digits_slow(number, k):
    choices = itertools.combinations(number, len(number) - k)
    return str(min(int("".join(choice) or "0") for choice in choices))


def number_and_k():
    number = random_text("01235", 7, shortest=1)
    return number, rng.randint(0, len(number))


assert remove_k_digits("10", 2) == "0"
compare(remove_k_digits, remove_k_digits_slow, number_and_k)
```

## Monotonic deques

A window moves over a list, and at every position we want its largest or smallest element. Or we look for the best starting point among those that are still allowed. As with the monotonic stack, a new element makes some of the old ones useless. But now an element can also become too old. So we need access to both ends: at the back, useless candidates leave and new ones arrive; at the front, old ones leave. In Python this is a `deque` of positions.

```python
# fragment
candidates = deque()
for i, value in enumerate(values):
    while candidates and values[candidates[-1]] <= value:
        # Older and not larger: it can never be the maximum again.
        candidates.pop()
    candidates.append(i)
    if candidates[0] is too old:
        candidates.popleft()
    use(values[candidates[0]])
```

You recognize the family by a window together with "maximum" or "minimum". A sum over a window needs no deque, because the element that leaves can be subtracted (Chapter 111). A maximum cannot be corrected in this way.

### Sliding Window Maximum

A window of `k` elements moves over a list. Return its maximum at every position. For `[5, 3, 4, 1, 2, 6]` and `k = 3` the answer is `[5, 4, 4, 6]`. We assume that `k` is between 1 and the length.

```python
def window_maxima_slow(nums, k):
    return [max(nums[i:i + k]) for i in range(len(nums) - k + 1)]
```

This costs $O(nk)$. Neighbouring windows share `k - 1` elements, and we compare them again each time. Look at the 3 and the 4 in the example. When the 4 has arrived, the 3 is older *and* smaller. It leaves every window before the 4 does. So it will never again be a maximum, and we may forget it. The candidates that remain have falling values from front to back, and the front is the maximum.

```python
def window_maxima(nums, k):
    result = []
    # Positions in the window with falling values.
    candidates = deque()
    for i, value in enumerate(nums):
        while candidates and nums[candidates[-1]] <= value:
            candidates.pop()
        candidates.append(i)
        if candidates[0] == i - k:
            # The front has just left the window.
            candidates.popleft()
        if i >= k - 1:
            result.append(nums[candidates[0]])
    return result
```

| `i` | `value` | removed at the back | removed at the front | `candidates` afterwards | maximum |
|---|---|---|---|---|---|
| 0 | 5 | nothing | nothing | 0 (5) | — |
| 1 | 3 | nothing | nothing | 0 (5), 1 (3) | — |
| 2 | 4 | 1 (3) | nothing | 0 (5), 2 (4) | 5 |
| 3 | 1 | nothing | 0 (5) | 2 (4), 3 (1) | 4 |
| 4 | 2 | 3 (1) | nothing | 2 (4), 4 (2) | 4 |
| 5 | 6 | 4 (2), 2 (4) | nothing | 5 (6) | 6 |

At position 3 the window covers the positions 1 to 3, so the 5 at position 0 is too old. At position 5 the 6 is larger than all candidates and removes them.

**Why it is right.** The deque contains exactly those positions of the window whose value is larger than everything after them in the window. The maximum of the window belongs to them (its last copy, if there are several), and it is the largest, so it stands in front. Only one position can become too old in each step, which is why an `if` is enough at the front. At the back a `while` is needed.

**Cost.** Every position is added once and removed at most once, at one end or the other. This gives $O(n)$ time. The deque holds at most `k` positions, so the memory is $O(k)$ apart from the result. A heap with pairs (value, position), in which outdated entries are thrown away when they come to the top, needs $O(n\log n)$. It is a good second-best answer (Chapter 115).

**Mistakes.** If the test for old elements is forgotten, the example gives `[5, 5, 5, 6]`: the 5 stays the maximum too long. If the back is not cleaned, so that only old elements leave, the front is simply the oldest element, and the result is `[5, 3, 4, 1]`. Storing values in place of positions is possible but dangerous; Exercise 112.14 shows why. For the minimum, turn the comparison round, `>=`.

```python
def list_and_window():
    nums = random_list(-5, 5, 10, shortest=1)
    return nums, rng.randint(1, len(nums))


compare(window_maxima, window_maxima_slow, list_and_window)
```

### Follow equal maxima past the edge of a window

What happens with equal values? Take `[4, 4, 1, 2, 0]` and `k = 3`. With `<=`, the second 4 removes the first one. This is allowed: it supplies the same maximum and stays in the window longer. With `<`, both 4s stay, and when the first one is too old, the second one takes its place.

| `i` | `value` | `candidates` with `<=` | `candidates` with `<` | maximum |
|---|---|---|---|---|
| 0 | 4 | 0 (4) | 0 (4) | — |
| 1 | 4 | 1 (4) | 0 (4), 1 (4) | — |
| 2 | 1 | 1 (4), 2 (1) | 0 (4), 1 (4), 2 (1) | 4 |
| 3 | 2 | 1 (4), 3 (2) | 1 (4), 3 (2) | 4 |
| 4 | 0 | 3 (2), 4 (0) | 3 (2), 4 (0) | 2 |

At position 3 the two versions differ in what they do and agree in the result, 4. Both are correct for the maximum. The version with `<=` keeps fewer positions. This is different from the monotonic stack, where `<` and `<=` answer different questions.

```python
def window_maxima_keep_equal(nums, k):
    result = []
    candidates = deque()
    for i, value in enumerate(nums):
        while candidates and nums[candidates[-1]] < value:
            candidates.pop()
        candidates.append(i)
        if candidates[0] == i - k:
            candidates.popleft()
        if i >= k - 1:
            result.append(nums[candidates[0]])
    return result


assert window_maxima([4, 4, 1, 2, 0], 3) == [4, 4, 2]
assert window_maxima([3, 3], 1) == [3, 3]
compare(window_maxima_keep_equal, window_maxima_slow, list_and_window)
```

### Shortest subarray with sum at least k, with negative numbers

Find the length of the shortest contiguous block with a sum of at least `k`, where `k` is positive, or −1 if there is none. The numbers may be negative. For `[4, -3, 2, 3]` and `k = 5` the answer is 2, the last two elements.

If all numbers are positive, a sliding window solves this ("Minimum Size Subarray Sum" in Chapter 111). With negative numbers it fails: for `[5, -10, 6]` and `k = 6` the sum of the window falls below 0 and drags the 6 down with it. The simple program tries all blocks.

```python
def shortest_at_least_slow(nums, k):
    lengths = []
    for start in range(len(nums)):
        total = 0
        for end in range(start, len(nums)):
            total += nums[end]
            if total >= k:
                lengths.append(end - start + 1)
                break
    return min(lengths, default=-1)
```

Use prefix sums. Let `prefix[j]` be the sum of the first `j` elements. The block from position `i` to position `j - 1` has the sum `prefix[j] - prefix[i]` and the length `j - i`. In the example the prefix sums are 0, 4, 1, 3, 6. So for each `j` we look for the *nearest* `i` before it with `prefix[i] <= prefix[j] - k`.

Which starts `i` can be forgotten? Two observations help.

First, compare the starts 1 and 2, with the prefix sums 4 and 1. Start 2 is later and its prefix sum is smaller. For every end after that, it gives a larger sum and a shorter block. So start 1 is useless as soon as start 2 exists. In general, a new start removes all earlier ones whose prefix sum is not smaller. The starts that remain have rising prefix sums.

Second, once a start has been used successfully with some end, any later end gives only a longer block. So this start is finished too, and it can be removed. The starts with the smallest prefix sums, which reach the goal most easily, stand in front.

```python
def shortest_at_least(nums, k):
    prefix = list(itertools.accumulate(nums, initial=0))
    best = len(nums) + 1
    # Possible starts with rising prefix sums.
    starts = deque()
    for end, total in enumerate(prefix):
        while starts and total - prefix[starts[0]] >= k:
            # Later ends would only give longer blocks for this start.
            best = min(best, end - starts.popleft())
        while starts and prefix[starts[-1]] >= total:
            starts.pop()
        starts.append(end)
    return best if best <= len(nums) else -1
```

| `end` | `total` | starts used at the front | removed at the back | `starts` (prefix sum) afterwards | `best` |
|---|---|---|---|---|---|
| 0 | 0 | nothing | nothing | 0 (0) | — |
| 1 | 4 | nothing | nothing | 0 (0), 1 (4) | — |
| 2 | 1 | nothing | 1, because 4 ≥ 1 | 0 (0), 2 (1) | — |
| 3 | 3 | nothing | nothing | 0 (0), 2 (1), 3 (3) | — |
| 4 | 6 | 0: 6 − 0 = 6, length 4; 2: 6 − 1 = 5, length 2 | nothing | 3 (3), 4 (6) | 2 |

At `end = 4` the first two starts reach the goal, one after the other: start 0 with length 4, then start 2 with length 2. Start 3 gives only 6 − 3 = 3 and stays.

**Why it is right.** Look at the best block, from `i` to `j`. The start `i` was not removed at the back before `j`, because the later start with a smaller or equal prefix sum would give a shorter block that is also large enough. If it was removed at the front before `j`, it had already reached the goal with an earlier end, and the block would be shorter. So it is still there at `j`. And all starts in front of it have smaller or equal prefix sums, so they reach the goal as well and are removed before it. So the loop at the front gets to `i`.

Each position enters and leaves once, which gives $O(n)$ time and memory. This works for "at least". For a sum of *exactly* `k`, a dictionary of prefix sums is the right tool (Chapter 111).

If the cleaning at the back is left out, the prefix sums in the deque are no longer sorted, and a useless start blocks the others. For `[4, -3, 2, 3]` the result is then `4`, because the start 1 with the prefix sum 4 stands before start 2 and does not reach the goal.

```python
assert shortest_at_least([5, -10, 6], 6) == 1
compare(shortest_at_least, shortest_at_least_slow,
        lambda: (random_list(-4, 6, 10), rng.randint(1, 10)))
```

### Longest subarray with a limited difference

Find the length of the longest contiguous block in which the largest and the smallest element differ by at most `limit`. For `[2, 6, 3, 4, 1]` and `limit = 3` the answer is 3, the block `[6, 3, 4]`.

If a block is good, every part of it is good too, because its maximum cannot be larger nor its minimum smaller. So the sliding window for "longest" from Chapter 111 fits: extend to the right, and shrink from the left while the window is not allowed. The only problem is to know the maximum *and* the minimum of the window at any time. Use one deque for each.

```python
def longest_within_limit(nums, limit):
    # Positions with falling values: the front is the maximum.
    largest = deque()
    # Positions with rising values: the front is the minimum.
    smallest = deque()
    left = 0
    best = 0
    for right, value in enumerate(nums):
        while largest and nums[largest[-1]] <= value:
            largest.pop()
        largest.append(right)
        while smallest and nums[smallest[-1]] >= value:
            smallest.pop()
        smallest.append(right)
        while nums[largest[0]] - nums[smallest[0]] > limit:
            left += 1
            if largest[0] < left:
                largest.popleft()
            if smallest[0] < left:
                smallest.popleft()
        best = max(best, right - left + 1)
    return best
```

Each line of the table shows the state when the shrinking for this `right` is finished.

| `right` | `value` | `left` | window | `largest` | `smallest` | `best` |
|---|---|---|---|---|---|---|
| 0 | 2 | 0 | `[2]` | 0 (2) | 0 (2) | 1 |
| 1 | 6 | 1 | `[6]` | 1 (6) | 1 (6) | 1 |
| 2 | 3 | 1 | `[6, 3]` | 1 (6), 2 (3) | 2 (3) | 2 |
| 3 | 4 | 1 | `[6, 3, 4]` | 1 (6), 3 (4) | 2 (3), 3 (4) | 3 |
| 4 | 1 | 2 | `[3, 4, 1]` | 3 (4), 4 (1) | 4 (1) | 3 |

When 6 arrives, the 2 is the minimum and the difference is 4. The window gives up position 0, and the deque of the minimum loses its front. When the 1 arrives, the window must give up the 6 at position 1; then the largest is 4 and the difference is 3, which is allowed.

All three pointers only move to the right, and each position enters and leaves each deque at most once, so the time is $O(n)$, against $O(n^2)$ for all starts. The memory is $O(n)$. If only one of the two deques is updated when `left` moves, an element outside the window goes on deciding. Without the second `if`, the old minimum 2 stays in front for ever, the window shrinks until the other deque is empty, and the program stops with `IndexError`.

```python
def longest_within_limit_slow(nums, limit):
    best = 0
    for start in range(len(nums)):
        for end in range(start + 1, len(nums) + 1):
            block = nums[start:end]
            if max(block) - min(block) <= limit:
                best = max(best, end - start)
    return best


compare(longest_within_limit, longest_within_limit_slow,
        lambda: (random_list(0, 9, 10), rng.randint(0, 6)))
```

### The best of the last k results in dynamic programming

In dynamic programming (Chapter 119), the best result at position `i` is sometimes computed from the largest of the `k` results before it. An example: choose at least one element of a list so that neighbouring chosen positions are at most `k` apart, and the sum is as large as possible. (This task is known as *constrained subsequence sum*.) Let `best[i]` be the largest sum of a choice that ends at position `i`. Either `i` is chosen alone, or it extends the best choice that ends at one of the `k` positions before it.

```python
def best_choice_slow(nums, k):
    best = []
    for i, value in enumerate(nums):
        previous = max(best[max(0, i - k):i], default=0)
        best.append(value + max(0, previous))
    return max(best)
```

The inner `max` is a sliding window maximum over the *results themselves*. The window is filled while we compute.

```python
def best_choice(nums, k):
    best = []
    candidates = deque()
    for i, value in enumerate(nums):
        if candidates and candidates[0] < i - k:
            candidates.popleft()
        previous = best[candidates[0]] if candidates else 0
        best.append(value + max(0, previous))
        while candidates and best[candidates[-1]] <= best[i]:
            candidates.pop()
        candidates.append(i)
    return max(best)
```

For `[5, -3, -4, 6, -9]` and `k = 2`:

| `i` | `value` | too old | candidates (`best`) | `previous` | `best[i]` | `candidates` afterwards |
|---|---|---|---|---|---|---|
| 0 | 5 | nothing | empty | 0 | 5 + 0 = 5 | 0 (5) |
| 1 | −3 | nothing | 0 (5) | 5 | −3 + 5 = 2 | 0 (5), 1 (2) |
| 2 | −4 | nothing | 0 (5), 1 (2) | 5 | −4 + 5 = 1 | 0 (5), 1 (2), 2 (1) |
| 3 | 6 | 0 | 1 (2), 2 (1) | 2 | 6 + 2 = 8 | 3 (8) |
| 4 | −9 | nothing | 3 (8) | 8 | −9 + 8 = −1 | 3 (8), 4 (−1) |

The best choice is 5, −3, 6 with the sum 8. The time falls from $O(nk)$ to $O(n)$. Note the order. Here the maximum is needed *before* the new result exists, so old candidates are removed first and the new one is added last. In the sliding window maximum, the new element belongs to its own window and is added first. Chapter 120 lists this among the ways to make a transition of dynamic programming faster.

```python
compare(best_choice, best_choice_slow,
        lambda: (random_list(-6, 6, 9, shortest=1), rng.randint(1, 4)))
```

## Theory of pointer and stack structures

Good interviewers often ask one question more. How many steps does cycle detection need, and can it be cheaper? Why do so many problems yield to a monotonic stack? How can we keep the total of a queue if the operation cannot be undone? And how good is LRU? This section answers them.

### Cycle detection: how many steps, and Brent's improvement

As we saw with the duplicate number, cycle detection works for every sequence in which each element is computed from the one before: $x_1=f(x_0)$, $x_2=f(x_1)$, and so on. If there are only finitely many possible values, the sequence must repeat at some point. Then it looks like the Greek letter $\rho$: a tail of $\mu$ elements that leads into a cycle of $\lambda$ elements. In the section on Floyd's method these numbers were called $a$ and $c$. Now we count how often $f$ is evaluated, because $f$ may be expensive.

By the argument given there, the pointers meet after at most $\mu+\lambda$ rounds. A round evaluates $f$ three times, once for `slow` and twice for `fast`. This makes at most $3(\mu+\lambda)$ evaluations. Finding the entrance moves two pointers by $\mu$ steps, which costs $2\mu$ more. Walking once round the cycle to find its length costs $\lambda$ more.

**Brent's algorithm** (1980) moves only one pointer, the *hare*. The other one, the *tortoise*, waits. The hare moves step by step, and after each step we check whether it is back at the tortoise. If this does not happen for a while, the tortoise jumps to the hare's place, and we wait *twice as long* as before. So the waiting times are 1, 2, 4, 8, and so on.

This must succeed. After enough jumps two things are true: the tortoise is in the cycle, and the waiting time is at least $\lambda$. Then the hare returns to it after exactly $\lambda$ steps, so we also learn the length of the cycle. To find the entrance, start two pointers at $x_0$, move one of them $\lambda$ steps ahead, and then move both together. They are always one lap apart, so they are equal for the first time at the entrance.

How long does it take? Before the waiting time $2^i$ begins, the hare has made $1+2+\cdots+2^{i-1}=2^i-1$ steps, and there the tortoise sits down. It is in the cycle if $2^i-1\ge\mu$, and the time is long enough if $2^i\ge\lambda$. The smallest power of two with both properties is less than twice the larger of $\mu+1$ and $\lambda$. So the hare is found after at most $2\max(\mu,\lambda)+\lambda$ steps, with one evaluation each.

Use the earlier list, whose sequence is 1, 2, 3, 4, 5, 3, 4, 5, and so on, with $\mu=2$ and $\lambda=3$.

| tortoise waits at position | waiting time | the hare reads | result |
|---|---|---|---|
| 0 (value 1) | 1 | 2 | not back: jump |
| 1 (value 2) | 2 | 3, 4 | not back: jump |
| 3 (value 4) | 4 | 5, 3, 4 | back after 3 steps: $\lambda=3$ |

To find $\mu$, put one pointer at position 0 and one at position 3 and move them together. The pairs are (1, 4), (2, 5) and (3, 3). They agree after two moves, so $\mu=2$.

```python
def brent(f, start):
    """Return (length of the tail, length of the cycle)."""
    waiting_time = 1
    steps = 1
    tortoise = start
    hare = f(start)
    while tortoise != hare:
        if steps == waiting_time:
            # Not found in time: sit down here and wait twice as long.
            tortoise = hare
            waiting_time *= 2
            steps = 0
        hare = f(hare)
        steps += 1
    cycle = steps

    tortoise = start
    hare = start
    for _ in range(cycle):
        hare = f(hare)
    tail = 0
    while tortoise != hare:
        tortoise = f(tortoise)
        hare = f(hare)
        tail += 1
    return tail, cycle


def floyd(f, start):
    """Return (length of the tail, length of the cycle)."""
    slow = f(start)
    fast = f(f(start))
    while slow != fast:
        slow = f(slow)
        fast = f(f(fast))
    slow = start
    tail = 0
    while slow != fast:
        slow = f(slow)
        fast = f(fast)
        tail += 1
    cycle = 1
    fast = f(slow)
    while slow != fast:
        fast = f(fast)
        cycle += 1
    return tail, cycle


def tail_and_cycle_with_dictionary(f, start):
    position_of = {}
    x = start
    while x not in position_of:
        position_of[x] = len(position_of)
        x = f(x)
    return position_of[x], len(position_of) - position_of[x]


def average_evaluations(method, trials=300):
    """Evaluations of f, divided by tail + cycle, on random functions."""
    source = random.Random(1980)
    total = 0
    for _ in range(trials):
        size = source.randint(2, 5000)
        table = [source.randrange(size) for _ in range(size)]
        calls = 0

        def f(x):
            nonlocal calls
            calls += 1
            return table[x]

        tail, cycle = method(f, 0)
        total += calls / (tail + cycle)
        assert (tail, cycle) == tail_and_cycle_with_dictionary(table.__getitem__, 0)
    return total / trials


for method in (floyd, brent):
    print(method.__name__, round(average_evaluations(method), 2))
```

The program compared the methods on 300 random functions with up to 5,000 values. Both found the same $\mu$ and $\lambda$ as the method with a dictionary. For each element of tail and cycle, Floyd's method evaluated $f$ 3.90 times on average, and Brent's 3.03 times, about 22% less. Brent's own abstract says that his cycle finder is about 36% faster than Floyd's on average. The two numbers count different things. Ours includes the search for $\mu$ and for Floyd's $\lambda$. In a separate run on 1,500 random functions we counted only up to the moment when a repetition is found, and there Brent's method needed 35% fewer evaluations.

Both methods need only $O(1)$ memory. A dictionary needs only $\mu+\lambda$ evaluations but stores as many values. For the sequences used in factoring integers (Pollard's rho method) this would be far too much, and there Brent's method was introduced.

### What a monotonic stack builds: the Cartesian tree

A monotonic stack secretly builds a tree. Take an array of different values. Put the position of the *smallest* value at the root. Everything to its left forms the left subtree, everything to its right the right subtree, and both are built by the same rule. This is the **Cartesian tree**. Parents have smaller values than their children, as in a heap. And if we list the left subtree, then the node, then the right subtree, we get the positions in their order, as in a search tree.

The stack holds the path that starts at the root and always goes to the right child. On this path the values increase. Now a new value arrives. It stands to the right of everything so far. First remove all larger values from the stack. They stand to the left of the new value and are larger, so they belong in its left subtree. They are already connected with each other, and the last one removed is the top of this piece, so it becomes the left child of the new value. Then look at the top of the stack. It is the nearest smaller value on the left, and the new value becomes its right child.

```python
def cartesian_parents(values):
    """parent[i] is the position of the parent of i, or None for the root."""
    parent = [None] * len(values)
    stack = []
    for i, value in enumerate(values):
        last_removed = None
        while stack and values[stack[-1]] > value:
            last_removed = stack.pop()
        if last_removed is not None:
            parent[last_removed] = i
        if stack:
            parent[i] = stack[-1]
        stack.append(i)
    return parent
```

For the values `[2, 5, 3, 1, 4]`:

| `i` | value | removed: position (value) | new links | `stack` afterwards |
|---|---|---|---|---|
| 0 | 2 | nothing | nothing | 0 (2) |
| 1 | 5 | nothing | 5 becomes the right child of 2 | 0 (2), 1 (5) |
| 2 | 3 | 1 (5) | 5 becomes the left child of 3; 3 becomes the right child of 2 | 0 (2), 2 (3) |
| 3 | 1 | 2 (3), 0 (2) | 2 becomes the left child of 1 | 3 (1) |
| 4 | 4 | nothing | 4 becomes the right child of 1 | 3 (1), 4 (4) |

```text
          1 (position 3)
         / \
 (0)    2   4    (position 4)
         \
          3      (position 2)
         /
        5        (position 1)
```

Each position is added and removed at most once, so building the tree takes $O(n)$. A parent can be changed later: position 1 first hangs below position 0 and then below position 2.

The tree explains why the same stack solves so many problems, since they all read something from it. The *subtree* of a position covers exactly the positions between the previous smaller and the next smaller value. For the histogram, the number of its nodes is the width of the rectangle. For the sum of subarray minimums, $L_i$ is one more than the size of the left subtree, and $R_i$ one more than the size of the right. The *parent* of a position is one of its two smaller neighbours, namely the one with the larger value. And the *minimum of a range* from $l$ to $r$ is at the lowest common ancestor of $l$ and $r$, the deepest node that has both below it or is one of them. For the range from position 1 to position 4 this is the root, and the minimum is 1. For 1 to 2 it is position 2 with the value 3.

So a method that finds common ancestors quickly also answers questions about range minimums. After $O(n)$ preparation, $O(1)$ per question is possible (Bender and Farach-Colton, "The LCA problem revisited"; Chapter 124 treats range queries).

```python
def cartesian_parents_slow(values, low=0, high=None, above=None, parent=None):
    """The definition, written as a recursion."""
    if high is None:
        high = len(values)
        parent = [None] * len(values)
    if low < high:
        root = min(range(low, high), key=values.__getitem__)
        parent[root] = above
        cartesian_parents_slow(values, low, root, root, parent)
        cartesian_parents_slow(values, root + 1, high, root, parent)
    return parent


def range_minimum_by_tree(values, left, right):
    parent = cartesian_parents(values)
    ancestors = set()
    node = left
    while node is not None:
        ancestors.add(node)
        node = parent[node]
    node = right
    while node not in ancestors:
        node = parent[node]
    return values[node]


def different_values():
    return rng.sample(range(100), rng.randint(1, 12))


def values_and_range():
    values = different_values()
    ends = sorted(rng.choices(range(len(values)), k=2))
    return values, ends[0], ends[1]


compare(cartesian_parents, cartesian_parents_slow, lambda: (different_values(),))
compare(range_minimum_by_tree, lambda a, l, r: min(a[l:r + 1]), values_and_range)
```

### Aggregates over a queue: two stacks for any associative operation

The deque for the sliding window uses the fact that a larger element makes a smaller one useless. This works for the maximum and the minimum. For a sum there is another method: subtract the element that leaves. But some operations offer neither, for example the greatest common divisor or the product of matrices. For these we only assume that the operation is **associative**: $(a\circ b)\circ c=a\circ(b\circ c)$, so the brackets do not matter. The order may matter.

A stack is easy: store with each element the total of everything from the bottom up to it, as in the min stack. After a removal, the old total is there again. And a queue can be built from two stacks. So keep totals in both. In the incoming stack, an entry stores the total from its oldest element up to itself. In the outgoing stack, it stores the total from itself up to the newest element of *this* stack. The elements of the outgoing stack are all older. So the total of the whole queue is the total at the top of `outgoing`, combined with the total at the top of `incoming`, in this order.

```python
class AggregateQueue:
    def __init__(self, combine):
        self.combine = combine
        # Both hold pairs (value, total).
        self.incoming = []
        self.outgoing = []

    def push(self, value):
        total = value
        if self.incoming:
            total = self.combine(self.incoming[-1][1], value)
        self.incoming.append((value, total))

    def pop(self):
        if not self.outgoing:
            while self.incoming:
                value, _ = self.incoming.pop()
                total = value
                if self.outgoing:
                    total = self.combine(value, self.outgoing[-1][1])
                self.outgoing.append((value, total))
        return self.outgoing.pop()[0]

    def total(self):
        if not self.outgoing:
            return self.incoming[-1][1]
        if not self.incoming:
            return self.outgoing[-1][1]
        return self.combine(self.outgoing[-1][1], self.incoming[-1][1])
```

As an example, keep the greatest common divisor (gcd) of a queue.

| operation | returns | `incoming` (value, total) | `outgoing` (value, total) | `total()` |
|---|---|---|---|---|
| `push(12)` | — | `[(12, 12)]` | `[]` | 12 |
| `push(18)` | — | `[(12, 12), (18, 6)]` | `[]` | 6 |
| `push(27)` | — | `[(12, 12), (18, 6), (27, 3)]` | `[]` | 3 |
| `pop()` | 12 | `[]` | `[(27, 27), (18, 9)]` | 9 |
| `push(4)` | — | `[(4, 4)]` | `[(27, 27), (18, 9)]` | 1 |
| `pop()` | 18 | `[(4, 4)]` | `[(27, 27)]` | 1 |

When 12 leaves, all three values have been moved, and the new top of `outgoing` already says that the gcd of 18 and 27 is 9. Nothing has to be computed again. A sum could be corrected by subtracting; a gcd cannot.

Look at the order of the arguments. In `push` the new value stands on the right, in `pop` on the left. With numbers and gcd an exchange would not be noticed. The test therefore uses 2×2 matrices, for which the order matters. Every element is moved at most once, so an operation needs $O(1)$ combinations on average over any sequence, although a single removal can be expensive. With `combine = max` and one `pop` per step, this is another linear solution of the sliding window maximum.

```python
def multiply(p, q):
    (a, b), (c, d) = p
    (e, f), (g, h) = q
    return ((a * e + b * g, a * f + b * h), (c * e + d * g, c * f + d * h))


def random_two_by_two():
    a, b, c, d = (rng.randint(-2, 2) for _ in range(4))
    return ((a, b), (c, d))


matrix_queue = AggregateQueue(multiply)
plain_queue = deque()
for _ in range(5000):
    if plain_queue and rng.random() < 0.48:
        assert matrix_queue.pop() == plain_queue.popleft()
    else:
        new_matrix = random_two_by_two()
        matrix_queue.push(new_matrix)
        plain_queue.append(new_matrix)
    if 0 < len(plain_queue) <= 12:
        product = plain_queue[0]
        for factor in itertools.islice(plain_queue, 1, None):
            product = multiply(product, factor)
        assert matrix_queue.total() == product


def window_maxima_two_stacks(nums, k):
    window = AggregateQueue(max)
    result = []
    for i, value in enumerate(nums):
        window.push(value)
        if i >= k:
            window.pop()
        if i >= k - 1:
            result.append(window.total())
    return result


compare(window_maxima_two_stacks, window_maxima_slow, list_and_window)
```

### How good is LRU? Competitive analysis of paging

Let a cache hold $k$ pages. A **miss** happens if the requested page is not in the cache. It must then be loaded, and if the cache is full, another page must go. LRU has to decide without knowing the future. For comparison, imagine a rule that knows all future requests. **Belady's rule** (1966) removes the page that will be needed latest. No rule has fewer misses.

A small sequence shows the difference. The cache holds 2 pages, and the requests are 1, 2, 3, 1, 2, 3.

| request | LRU | cache afterwards | Belady | cache afterwards |
|---|---|---|---|---|
| 1 | miss | 1 | miss | 1 |
| 2 | miss | 1, 2 | miss | 1, 2 |
| 3 | miss, remove 1 | 2, 3 | miss, remove 2 | 1, 3 |
| 1 | miss, remove 2 | 1, 3 | hit | 1, 3 |
| 2 | miss, remove 3 | 1, 2 | miss, remove 1 | 2, 3 |
| 3 | miss, remove 1 | 2, 3 | hit | 2, 3 |

LRU always throws out exactly the page that is needed next, and all 6 requests are misses. Belady's rule has 4.

*Why Belady's rule is optimal.* Take any optimal plan, and look at the first time at which it differs from Belady's rule. The plan removes page $q$, and Belady's rule removes page $p$, which is needed later than $q$ or never. Change the plan: remove $p$ now and keep $q$. After this, the two caches are equal except that the changed plan has $q$ where the original has $p$.

Follow the original plan from there. If it removes $p$, let the changed plan remove $q$, and the caches are equal again. If it loads $q$, which costs it a miss, the changed plan has $q$ already. It can use this time to load $p$ back, so again the caches are equal and the costs are too. One of these happens before $p$ is needed, because $q$ is needed first. So the changed plan has no more misses than the original, and it agrees with Belady's rule for one decision more. Repeat this until there is no difference left. (Such a proof is called an *exchange argument*, Chapter 121.)

A rule that decides without knowing the future is called **online**. No real cache can use Belady's rule. It serves as a yardstick. An online rule is **$`c`$-competitive** if, on every sequence of requests, it has at most $c$ times as many misses as the optimal plan, plus a constant. The following two results go back to Sleator and Tarjan (1985).

**LRU is $`k`$-competitive.** Cut the sequence of requests into **phases**. A phase continues until a request would bring in the $(k+1)$-th different page. This request begins the next phase. For $k=2$, the sequence 1, 2, 1, 3, 3, 2, 1 has the phases (1, 2, 1), (3, 3, 2) and (1).

*LRU has at most $`k`$ misses in a phase.* A phase contains at most $k$ different pages. We show that none of them is loaded twice in the phase. After a page has been requested, fewer than $k$ *other* pages are requested in the rest of the phase. So it stays among the $k$ most recently used pages, and LRU keeps it.

*Every rule has at least one miss per phase.* Let $p$ be the first page of a phase. After this request, $p$ is in the cache, which leaves room for $k-1$ others. Now look at the requests from the second of this phase to the first of the next phase. They ask for $k$ different pages other than $p$: the $k-1$ others of this phase and the new one that begins the next. They cannot all be in the cache, so at least one is a miss.

So each phase costs LRU at most $k$ misses and the optimal plan at least one. Only the last phase has no next phase, so

```math
\text{misses of LRU}\le k\cdot(\text{misses of the optimal plan})+k.
```

**No online rule without randomness is better.** Use only $k+1$ different pages. At every moment, one of them is not in the cache, and we always request this one. This is possible because the rule is known and uses no randomness. So the online rule misses *every* request. Belady's rule, on the same sequence, removes the page that is needed latest. The next miss comes only when this page is requested. Before that, all the $k-1$ other pages that stay in the cache are requested at least once, since they are needed earlier. So there are at least $k-1$ requests without a miss between two misses, and at most about one request in $k$ is a miss. The ratio comes as close to $k$ as we like.

**With randomness.** This compares the rules on the *worst* sequence. Random choices help even there, because the worst sequence can no longer be aimed at the choice. The **marking algorithm** of Fiat, Karp, Luby, McGeoch, Sleator and Young (1991) marks each page when it is requested. When a page must go, it removes a random page without a mark. If all are marked, a new phase begins, and all marks are erased. Its expected number of misses is at most $2H_k$ times the optimum, plus a constant, where $H_k=1+\frac12+\cdots+\frac1k$. No randomized rule can do better than $H_k$, and McGeoch and Sleator (1991) found a more complicated one that reaches it. For $k=8$, $H_k$ is about 2.7, so the marking algorithm is at most about 5.4 times as bad as the optimum, and not 8 times.

```python
def misses_with_order(requests, k, reading_counts):
    """LRU if reading counts as a use, otherwise first in, first out."""
    cache = OrderedDict()
    misses = 0
    for page in requests:
        if page in cache:
            if reading_counts:
                cache.move_to_end(page)
            continue
        misses += 1
        if len(cache) == k:
            cache.popitem(last=False)
        cache[page] = True
    return misses


def misses_belady(requests, k):
    # First compute when each requested page is needed again.
    next_use = [math.inf] * len(requests)
    upcoming = {}
    for i in range(len(requests) - 1, -1, -1):
        next_use[i] = upcoming.get(requests[i], math.inf)
        upcoming[requests[i]] = i
    needed_at = {}
    misses = 0
    for i, page in enumerate(requests):
        if page not in needed_at:
            misses += 1
            if len(needed_at) == k:
                latest = max(needed_at, key=needed_at.get)
                del needed_at[latest]
        needed_at[page] = next_use[i]
    return misses


def misses_marking(requests, k, source):
    marked = set()
    unmarked = []
    misses = 0
    for page in requests:
        if page in marked:
            continue
        if page in unmarked:
            unmarked.remove(page)
        else:
            misses += 1
            if len(marked) + len(unmarked) == k:
                if not unmarked:
                    unmarked = sorted(marked)
                    marked.clear()
                unmarked.pop(source.randrange(len(unmarked)))
        marked.add(page)
    return misses


source = random.Random(1985)
circle = [i % 9 for i in range(9000)]
skewed = [min(int(1 / (1 - source.random()) ** 1.2), 200) for _ in range(9000)]
paging_results = {}
for name, requests in (("circle", circle), ("skewed", skewed)):
    paging_results[name] = (
        misses_with_order(requests, 8, True),
        misses_with_order(requests, 8, False),
        misses_marking(requests, 8, source),
        misses_belady(requests, 8),
    )
    print(name, paging_results[name])
```

The program measured two situations for a cache with 8 pages and 9,000 requests.

| Requests | LRU | FIFO | marking | Belady | LRU / Belady | marking / Belady |
|---|---|---|---|---|---|---|
| 9 pages in a circle | 9,000 | 9,000 | 3,043 | 1,132 | 7.95 | 2.69 |
| random, some pages much more popular | 2,203 | 2,816 | 2,433 | 1,360 | 1.62 | 1.79 |

FIFO (first in, first out) removes the page that was *loaded* first, however often it was used. The first row is almost the worst case of the theorem for LRU, and there the random choices of the marking algorithm help. The second row shows that on requests in which some pages are much more popular, LRU is much better than the bound suggests.

```python
def fewest_misses_by_search(requests, k):
    """Try every possible victim (only for very short sequences)."""
    states = {frozenset(): 0}
    for page in requests:
        following = {}
        for cache, misses in states.items():
            if page in cache:
                options = [(cache, misses)]
            elif len(cache) < k:
                options = [(cache | {page}, misses + 1)]
            else:
                options = [((cache - {old}) | {page}, misses + 1) for old in cache]
            for new_cache, count in options:
                following[new_cache] = min(count, following.get(new_cache, count))
        states = following
    return min(states.values())


for _ in range(300):
    requests = random_list(1, 5, 12, shortest=1)
    capacity = rng.randint(1, 3)
    fewest = fewest_misses_by_search(requests, capacity)
    assert misses_belady(requests, capacity) == fewest
    lru_misses = misses_with_order(requests, capacity, True)
    assert lru_misses <= capacity * fewest + capacity
```

The last test compares Belady's rule with a search over all possible decisions, and checks the inequality for LRU on short random sequences. It does not replace the proofs, but it would find a mistake in the program.

## Implementation laboratory

Almost every function of this chapter has been compared with a slow and simple one directly after its explanation. Here we look at costs. Measured times depend on the machine. The number of executed program lines does not, so we count lines, with the helper that Chapter 111 explains.

**A loop inside a loop can be linear.** The first experiment compares the two programs for the largest rectangle on random heights.

```python
import sys


def count_lines(function, *args):
    """Number of executed lines, including those of called chapter functions."""
    executed = 0

    def watch(frame, event, argument):
        nonlocal executed
        if event == "line":
            executed += 1
        return watch

    previous = sys.gettrace()
    sys.settrace(watch)
    try:
        function(*args)
    finally:
        sys.settrace(previous)
    return executed


def random_heights(n):
    source = random.Random(n)
    return [source.randint(0, n) for _ in range(n)]


rectangle_lines = {}
for n in (50, 100, 200, 400):
    heights = random_heights(n)
    rectangle_lines[n] = (
        count_lines(largest_rectangle_slow, heights),
        count_lines(largest_rectangle, heights),
    )
    print(n, *rectangle_lines[n])
```

| Bars | `largest_rectangle_slow` | `largest_rectangle` |
|---|---|---|
| 50 | 3,978 | 357 |
| 100 | 15,453 (×3.9) | 707 (×2.0) |
| 200 | 60,903 (×3.9) | 1,407 (×2.0) |
| 400 | 241,803 (×4.0) | 2,807 (×2.0) |

In brackets stands the factor by which the count grew from the line above. When $n$ doubles, the slow program needs about four times as many lines, the program with the stack about twice as many.

**One expensive step, many cheap ones.** Amortized cost means that a single step may be slow while the average is small. We count, for `next_greater`, how many positions are removed in each step.

```python
def removals_per_step(nums):
    waiting = []
    removals = []
    for i, value in enumerate(nums):
        before = len(waiting)
        while waiting and nums[waiting[-1]] < value:
            waiting.pop()
        removals.append(before - len(waiting))
        waiting.append(i)
    return removals


source = random.Random(7)
random_order = list(range(1000))
source.shuffle(random_order)
removal_inputs = {
    "random order": random_order,
    "falling, then one large value": list(range(999, 0, -1)) + [1000],
    "rising": list(range(1000)),
}
for name, nums in removal_inputs.items():
    steps = removals_per_step(nums)
    print(name, max(steps), sum(steps))
```

| Input with 1,000 values | most removals in one step | removals in total |
|---|---|---|
| random order | 10 | 996 |
| falling, then one large value | 999 | 999 |
| rising | 1 | 999 |

In the second input the last step alone removes 999 positions. But this can happen only because 999 earlier steps removed nothing. In all three cases the total is below 1,000.

**LRU or LFU?** The last experiment runs our two caches with 50 places on 20,000 requests. The popularity of the keys is very uneven. In the second case a job reads 100 rare keys one after another, again and again, between the normal requests.

```python
def hit_rate(cache, requests):
    hits = 0
    normal = 0
    for key in requests:
        found = cache.get(key) != -1
        if not found:
            cache.put(key, 1)
        # Count only the normal requests, not those of the scan.
        if not isinstance(key, tuple):
            normal += 1
            hits += found
    return hits / normal


source = random.Random(20)
normal_requests = [int(1 / (1 - source.random())) for _ in range(20000)]
with_scans = []
for i, key in enumerate(normal_requests):
    with_scans.append(key)
    if i % 500 == 0:
        with_scans.extend(("scan", number) for number in range(100))
hit_rates = {}
for name, requests in (("normal", normal_requests), ("with scans", with_scans)):
    hit_rates[name] = (
        hit_rate(LRUCache(50), requests),
        hit_rate(LFUCache(50), requests),
    )
    print(name, *(round(100 * rate, 1) for rate in hit_rates[name]))
```

| Requests | LRU | LFU |
|---|---|---|
| normal | 96.9% | 97.6% |
| with a scan of 100 rare keys every 500 requests | 92.3% | 97.4% |

The rate counts only the normal requests. A scan fills the LRU cache with keys that nobody needs again soon and pushes out all popular ones. LFU keeps those with high counts. The numbers belong to these invented requests. With a popularity that changes over time, the order can be the other way round.

## Interview questions with model answers

**"Why use a dummy node?"** It gives the head a predecessor. Then inserting, deleting or merging at the front is the same operation as anywhere else, and no special case is needed. The result starts at `dummy.next`, which is right even if the old head has been removed.

**"Prove that Floyd's algorithm finds the entrance of the cycle."** Let $a$ be the distance from the head to the entrance, and let the pointers meet after $t$ steps of the slow one. The fast one has made $2t$ steps and stands on the same node, so the extra $t$ steps are complete laps. Now one pointer starts at the head and the other goes on from the meeting node, both with single steps. After $a$ steps the first is at the entrance. The second has made $a+t$ steps from the head, which also leads to the entrance, since $t$ steps are complete laps. Earlier they cannot meet, because the first is still outside the cycle.

**"Why is a monotonic stack linear? There is a loop inside a loop."** I count the work of the inner loop over the whole run. Each round of it removes one position from the stack. Every position is added once, so it can be removed at most once. All inner rounds together are at most $n$.

**"How do you get $O(1)$ `get` and `put` in an LRU cache?"** A dictionary leads from the key to a node of a doubly linked list, which is ordered by the last use. To use an entry, I unlink its node and put it at the front. To make room, I remove the node at the back, and I delete its key from the dictionary, which is why the node stores its key. Each step changes a fixed number of references.

**"Sliding window maximum: why store positions in the deque?"** I must know when the front has left the window. With positions I compare the front with `i - k`. With values alone I could confuse an old maximum with an equal newer one.

**"When do you write `<` and when `<=` in a monotonic stack?"** I ask what an element waits for. If it waits for a strictly greater one, an equal one must not remove it, so I remove only smaller ones. If it waits for "greater or equal", an equal one removes it. If I count blocks and every block must be counted once, I use the strict comparison on one side and the other one on the other side. Then I test with two equal values.

**"Is a linked list ever better than an array?"** It is better when I already hold a reference to a node and must insert or remove there, as in an LRU cache, or when pieces of lists must be joined without copying. For almost everything else an array is faster, although both may be $O(n)$, because its elements lie next to each other in memory and need no space for links.

**"Should I write the recursive or the iterative version of a list function?"** The loop, unless you ask for recursion. The recursion is shorter for reversing or merging, but it keeps one call per node in memory, and in Python it stops at about 1,000 nested calls.

**"How do you test a function on linked lists?"** I convert lists of values into nodes and back and compare with the same operation on ordinary lists. I always include the empty list, one node, two nodes, a change at the head and a change at the last node. The conversion back has a limit on the number of nodes, so a ring created by mistake is reported and does not run for ever.

**"You use a heap for the sliding window maximum. Can you do better?"** With a heap I need $O(\log n)$ per element, and elements that have left the window stay in it until they reach the top. The deque uses more: an older element that is not larger than a newer one can never win again, so I throw it away at once. This gives $O(n)$ in total and at most $k$ stored positions.

## Hard interview questions with worked answers

**Q1. "Design a stack that also supports `peek_max` and `pop_max`, which removes the topmost occurrence of the maximum."** The trick of the min stack, a maximum stored beside each element, is not enough now, because `pop_max` removes an element from the *middle*. A simple solution pops elements until the maximum appears and pushes the others back, which costs $O(n)$.

For $O(\log n)$, give every element a serial number and keep two views of the same elements. The stack order is the order of the serial numbers. The order by size is a heap (Chapter 115) with the pairs (value, serial number), so that among equal values the newest comes first. If an element is removed through one view, it stays in the other as an outdated entry. Note its serial number in a set, and skip it when it comes to the top. This is **lazy deletion**.

```python
import heapq


class MaxStack:
    def __init__(self):
        self.stack = []
        # heapq gives the smallest entry, so both numbers are negated.
        self.heap = []
        self.removed = set()
        self.serial = 0

    def push(self, value):
        self.serial += 1
        self.stack.append((value, self.serial))
        heapq.heappush(self.heap, (-value, -self.serial))

    def _clean(self):
        while self.stack and self.stack[-1][1] in self.removed:
            self.stack.pop()
        while self.heap and -self.heap[0][1] in self.removed:
            heapq.heappop(self.heap)

    def pop(self):
        self._clean()
        value, serial = self.stack.pop()
        self.removed.add(serial)
        return value

    def peek_max(self):
        self._clean()
        return -self.heap[0][0]

    def pop_max(self):
        self._clean()
        value, serial = heapq.heappop(self.heap)
        self.removed.add(-serial)
        return -value
```

| operation | returns | `stack` | heap, largest first | removed numbers |
|---|---|---|---|---|
| `push(5)` | — | 5 (no. 1) | 5 (no. 1) | none |
| `push(1)` | — | 5 (no. 1), 1 (no. 2) | 5 (no. 1), 1 (no. 2) | none |
| `push(5)` | — | 5 (no. 1), 1 (no. 2), 5 (no. 3) | 5 (no. 3), 5 (no. 1), 1 (no. 2) | none |
| `pop_max()` | 5 | 5 (no. 1), 1 (no. 2), 5 (no. 3) | 5 (no. 1), 1 (no. 2) | 3 |
| `pop()` | 1 | 5 (no. 1) | 5 (no. 1), 1 (no. 2) | 2, 3 |
| `peek_max()` | 5 | 5 (no. 1) | 5 (no. 1), 1 (no. 2) | 2, 3 |
| `pop()` | 5 | empty | 5 (no. 1), 1 (no. 2) | 1, 2, 3 |

In the table an entry is written as value and serial number, and removed entries are shown as long as they are still stored. Every element enters each structure once and leaves it once, so `push`, `pop` and `pop_max` cost $O(\log n)$ amortized. The set of removed numbers can be kept small by deleting a number when it has been skipped in the other structure. With a doubly linked list for the stack order and a balanced tree for the values, outdated entries can be avoided altogether.

```python
class MaxStackSlow:
    def __init__(self):
        self.items = []

    def push(self, value):
        self.items.append(value)

    def pop(self):
        return self.items.pop()

    def peek_max(self):
        return max(self.items)

    def pop_max(self):
        largest = max(self.items)
        position = len(self.items) - 1 - self.items[::-1].index(largest)
        return self.items.pop(position)


for _ in range(200):
    fast_stack = MaxStack()
    slow_stack = MaxStackSlow()
    for _ in range(40):
        if slow_stack.items and rng.random() < 0.5:
            method = rng.choice(["pop", "peek_max", "pop_max"])
            assert getattr(fast_stack, method)() == getattr(slow_stack, method)()
        else:
            value = rng.randint(0, 5)
            fast_stack.push(value)
            slow_stack.push(value)
```

**Q2. "Remove duplicates from an unsorted linked list, keeping the first copy of each value. First without extra memory. What does it cost, and what changes if memory is allowed?"** Without memory, take each node in turn and remove its value from the rest of the list. This is `remove_value` started at every node: $O(n^2)$ time and $O(1)$ memory. With a set of the values seen so far, one walk is enough: $O(n)$ expected time and $O(n)$ memory. As always, the pointer moves on only if the next node is kept.

```python
def remove_repeated(head):
    seen = set()
    dummy = ListNode(0, head)
    previous = dummy
    while previous.next is not None:
        if previous.next.val in seen:
            previous.next = previous.next.next
        else:
            seen.add(previous.next.val)
            previous = previous.next
    return dummy.next


def remove_repeated_no_memory(head):
    node = head
    while node is not None:
        node.next = remove_value(node.next, node.val)
        node = node.next
    return head


compare(on_values(remove_repeated), lambda a: list(dict.fromkeys(a)),
        lambda: (random_list(0, 4, 9),))
compare(on_values(remove_repeated_no_memory), lambda a: list(dict.fromkeys(a)),
        lambda: (random_list(0, 4, 9),))
```

For 3 → 1 → 3 → 1 → 2, the set version works like this:

| next value | `seen` before | decision | list behind the dummy afterwards |
|---|---|---|---|
| 3 | empty | new: keep | `3 -> 1 -> 3 -> 1 -> 2 -> None` |
| 1 | `{3}` | new: keep | `3 -> 1 -> 3 -> 1 -> 2 -> None` |
| 3 | `{1, 3}` | seen: remove | `3 -> 1 -> 1 -> 2 -> None` |
| 1 | `{1, 3}` | seen: remove | `3 -> 1 -> 2 -> None` |
| 2 | `{1, 3}` | new: keep | `3 -> 1 -> 2 -> None` |

A third possibility is to sort first, which costs $O(n\log n)$ time and destroys the order.

**Q3. "For each element of an array, find the number of subarrays in which it is the maximum, with duplicates. Why must the comparisons be asymmetric?"** Element `i` is the maximum of the blocks that start after the previous greater element and end before the next greater element. A block that contains two equal maximums would be counted for both. So stop on the left at a strictly greater element and on the right at a greater *or equal* one. Then each block belongs to its *rightmost* maximum: equal values on the left do not stop the extension, and an equal value on the right does. The counts add up to the number of all blocks, which is a good test.

```python
def blocks_as_maximum(nums):
    n = len(nums)
    starts = [0] * n
    ends = [n - i for i in range(n)]
    stack = []
    for i, value in enumerate(nums):
        while stack and nums[stack[-1]] <= value:
            # i is the next greater or equal position of the removed one.
            removed = stack.pop()
            ends[removed] = i - removed
        # The top is now the previous strictly greater position.
        starts[i] = i - (stack[-1] if stack else -1)
        stack.append(i)
    return [s * e for s, e in zip(starts, ends)]


def blocks_as_maximum_slow(nums):
    counts = [0] * len(nums)
    for start in range(len(nums)):
        for end in range(start + 1, len(nums) + 1):
            largest = max(nums[start:end])
            rightmost = max(i for i in range(start, end) if nums[i] == largest)
            counts[rightmost] += 1
    return counts


compare(blocks_as_maximum, blocks_as_maximum_slow, lambda: (random_list(0, 4, 9),))
```

| `i` | value | possible starts | possible ends | blocks |
|---|---|---|---|---|
| 0 | 2 | 1 | 2 | 2 |
| 1 | 1 | 1 | 1 | 1 |
| 2 | 2 | 3 | 1 | 3 |

For `[2, 1, 2]` the counts are 2, 1 and 3, together 6 = 3 · 4 / 2. The whole list, which contains both 2s, is counted for the second one. One scan is enough here, because the comparison `<=` gives exactly the pair that we want: "next greater or equal" for the removed ones and "previous strictly greater" for the new one.

**Q4. "Plants stand in a row, each with an amount of pesticide. Every day, all plants that have more pesticide than their left neighbour die. After how many days does no plant die any more?"** *(Reported: Walmart Labs, software engineer, technical screen, PracHub, in our wording.)* For `[6, 5, 8, 4, 7, 10, 9]` the answer is 2. On the first day 8, 7 and 10 die, on the second day the 9, and 6, 5, 4 remain.

Simulating day by day can take $O(n^2)$. Let us ask instead on which day each plant dies. A plant dies when its left neighbour is smaller. So it must wait until all plants between it and the nearest smaller one to the left are gone. These are plants that are at least as large as it. If the last of them dies on day `d`, the plant dies on day `d + 1`. If there is no smaller plant to its left, it never dies.

```python
def last_day_of_dying(plants):
    # Pairs (amount, day of death), amounts rising; day 0 means never.
    stack = []
    answer = 0
    for amount in plants:
        latest = 0
        while stack and stack[-1][0] >= amount:
            latest = max(latest, stack.pop()[1])
        day = latest + 1 if stack else 0
        stack.append((amount, day))
        answer = max(answer, day)
    return answer
```

| `amount` | removed | nearest smaller on the left | dies on day | `stack` afterwards |
|---|---|---|---|---|
| 6 | nothing | none | never | `[(6, 0)]` |
| 5 | 6 (never dies) | none | never | `[(5, 0)]` |
| 8 | nothing | 5 | 1 | `[(5, 0), (8, 1)]` |
| 4 | 8 (dies on day 1), 5 (never dies) | none | never | `[(4, 0)]` |
| 7 | nothing | 4 | 1 | `[(4, 0), (7, 1)]` |
| 10 | nothing | 7 | 1 | `[(4, 0), (7, 1), (10, 1)]` |
| 9 | 10 (dies on day 1) | 7 | 2 | `[(4, 0), (7, 1), (9, 2)]` |

The 9 removes the 10, which dies on day 1. The nearest smaller plant is then 7, which is dead by that time as well, and the 9 faces the 4 on day 2. Why may removed plants be forgotten? Take a later plant. If it has more than `amount`, then `amount` is a nearer smaller plant, and only what stands between them matters. If it has at most `amount`, it must wait for this plant, which dies later than everything it removed. (Or this plant never dies, because nothing to its left is smaller; then the later plant never dies either.) Each plant is pushed and removed once, so the time is $O(n)$.

```python
def last_day_of_dying_slow(plants):
    days = 0
    while True:
        survivors = [
            amount for i, amount in enumerate(plants)
            if i == 0 or amount <= plants[i - 1]
        ]
        if len(survivors) == len(plants):
            return days
        plants = survivors
        days += 1


assert last_day_of_dying([6, 5, 8, 4, 7, 10, 9]) == 2
compare(last_day_of_dying, last_day_of_dying_slow, lambda: (random_list(0, 9, 12),))
```

**Q5. "For each element, find the *second* larger element to its right: not the first position with a larger value, but the second one."** For `[2, 4, 0, 9, 6]` the answer is `[9, 6, 6, -1, -1]`. An element now waits twice. So use two stacks: one for those that have seen no larger value, and one for those that have seen exactly one. A new value first serves the second stack, and then moves elements from the first stack to the second. When they are moved they must keep their order, so that the second stack stays sorted.

```python
def second_greater(nums):
    result = [-1] * len(nums)
    seen_none = []
    seen_one = []
    for i, value in enumerate(nums):
        while seen_one and nums[seen_one[-1]] < value:
            result[seen_one.pop()] = value
        moving = []
        while seen_none and nums[seen_none[-1]] < value:
            moving.append(seen_none.pop())
        seen_one.extend(reversed(moving))
        seen_none.append(i)
    return result
```

| `i` | `value` | second larger found | now have seen one | `seen_none` | `seen_one` |
|---|---|---|---|---|---|
| 0 | 2 | nobody | nobody | 0 (2) | empty |
| 1 | 4 | nobody | 2 | 1 (4) | 0 (2) |
| 2 | 0 | nobody | nobody | 1 (4), 2 (0) | 0 (2) |
| 3 | 9 | 2 gets 9 | 4, 0 | 3 (9) | 1 (4), 2 (0) |
| 4 | 6 | 0 gets 6, 4 gets 6 | nobody | 3 (9), 4 (6) | empty |

After the first loop, all values left on `seen_one` are at least as large as the new value, and those that move are smaller. So the second stack never rises from bottom to top. Every position passes through each stack at most once, and the time is $O(n)$. If the two loops are exchanged, an element could use the same value as its first and its second larger one.

```python
def second_greater_slow(nums):
    result = []
    for i, value in enumerate(nums):
        larger = [other for other in nums[i + 1:] if other > value]
        result.append(larger[1] if len(larger) > 1 else -1)
    return result


assert second_greater([2, 4, 0, 9, 6]) == [9, 6, 6, -1, -1]
compare(second_greater, second_greater_slow, lambda: (random_list(0, 7, 10),))
```

**Q6. "The value of a block is its minimum times its sum. All numbers are positive. Find the largest value."** For `[3, 1, 6, 4, 5]` it is 60, from `[6, 4, 5]` with 4 · 15. This is the histogram in another dress. For a fixed minimum the sum should be as large as possible, and since all numbers are positive, the block should extend until the first smaller element on both sides. The sum of a block comes from prefix sums (Chapter 111).

```python
def best_minimum_times_sum(nums):
    prefix = list(itertools.accumulate(nums, initial=0))
    before, after = nearest_smaller(nums)
    best = 0
    for i, value in enumerate(nums):
        start = 0 if before[i] is None else before[i] + 1
        end = len(nums) if after[i] is None else after[i]
        best = max(best, value * (prefix[end] - prefix[start]))
    return best


def best_minimum_times_sum_slow(nums):
    spans = itertools.combinations(range(len(nums) + 1), 2)
    return max((min(nums[i:j]) * sum(nums[i:j]) for i, j in spans), default=0)


assert best_minimum_times_sum([3, 1, 6, 4, 5]) == 60
compare(best_minimum_times_sum, best_minimum_times_sum_slow,
        lambda: (random_list(1, 9, 9),))
```

| `value` | `start` | `end` (not included) | sum of the block | product | `best` afterwards |
|---|---|---|---|---|---|
| 3 | 0 | 1 | 3 | 9 | 9 |
| 1 | 0 | 5 | 19 | 19 | 19 |
| 6 | 2 | 3 | 6 | 36 | 36 |
| 4 | 2 | 5 | 15 | 60 | 60 |
| 5 | 4 | 5 | 5 | 25 | 60 |

The time and memory are $O(n)$. With negative numbers the argument breaks, because a longer block can have a smaller sum.

**Q7. "A list contains a cycle by mistake. Repair it."** The last node of the cycle must point to `None`. Find the entrance as before, and walk round the cycle until the next node is the entrance.

```python
def remove_cycle(head):
    entrance = cycle_entrance(head)
    if entrance is not None:
        last = entrance
        while last.next is not entrance:
            last = last.next
        last.next = None
    return head


for _ in range(200):
    head, entrance, _ = list_with_cycle()
    nodes = []
    node = head
    while node not in nodes:
        nodes.append(node)
        node = node.next
        if node is None:
            break
    assert to_list(remove_cycle(head)) == [node.val for node in nodes]
```

For 1 → 2 → 3 → 4 → 5 with the arrow from 5 to 3, the entrance is 3. The walk goes 3, 4, 5, and the next node of 5 is the entrance, so its arrow is removed. The time is linear, the memory constant. A point to mention: if the cycle begins at the head, the entrance is the head, and the same loop finds the last node.

## Exercises

Each exercise changes a problem of the main text. Try it before you read the solution, and say first what stays true in every round.

**Exercise 112.1.** Undo what the function under "Reorder a list" does: from $L_0\to L_n\to L_1\to L_{n-1}\to\cdots$ restore $L_0\to L_1\to\cdots\to L_n$, in place.

*Solution.* In the reordered list, the nodes of the first half stand at the odd positions 1, 3, 5, …, in order, and those of the second half at the even positions, in reverse order. So separate the positions, as in "Partition a list", turn the second part round, and attach it. For 1 → 5 → 2 → 4 → 3 the parts are 1 → 2 → 3 and 5 → 4; the second becomes 4 → 5.

```python
def undo_reorder(head):
    if head is None or head.next is None:
        return head
    odd = head
    even = head.next
    second_half = even
    while even is not None and even.next is not None:
        odd.next = even.next
        odd = odd.next
        even.next = odd.next
        even = even.next
    # odd is the end of the first half. Cut before the second half is reversed.
    odd.next = None
    odd.next = reverse(second_half)
    return head


assert to_list(undo_reorder(build([1, 5, 2, 4, 3]))) == [1, 2, 3, 4, 5]
compare(on_values(lambda head: undo_reorder(reorder_list(head))), lambda a: a,
        lambda: (random_list(0, 9, 9),))
```

| first half so far | second half so far, reversed order |
|---|---|
| `1` | `5` |
| `1 -> 2` | `5 -> 4` |
| `1 -> 2 -> 3` | `5 -> 4` |

The last line of the table is the state after the loop. The time is $O(n)$, the memory $O(1)$.

**Exercise 112.2.** Evaluate an expression with `+ - * /` (integer division that cuts off towards zero) and no parentheses, in one pass and with constant extra memory.

*Solution.* The version in "Calculator with precedence" keeps all terms on a stack, but only the last one can still change. So keep the sum of the finished terms and the last term. When a new term begins, the last one is finished and is added to the sum.

```python
def calculate_terms_constant_memory(text):
    finished = 0
    last_term = 0
    number = 0
    operator_before = "+"
    for char in text + "+":
        if char.isdigit():
            number = number * 10 + int(char)
        elif char in "+-*/":
            if operator_before == "*":
                last_term *= number
            elif operator_before == "/":
                last_term = divide(last_term, number)
            else:
                finished += last_term
                last_term = number if operator_before == "+" else -number
            operator_before = char
            number = 0
    return finished + last_term


assert calculate_terms_constant_memory(" 3/2 ") == 1
assert calculate_terms_constant_memory("0-7/2") == -3
compare(calculate_terms_constant_memory, calculate_terms,
        lambda: (random_expression(3, "+-*/", False),))
```

For `14-3*2+9/2`:

| operator read | `number` | `operator_before` | `finished` afterwards | `last_term` afterwards |
|---|---|---|---|---|
| `-` | 14 | `+` | 0 | 14 |
| `*` | 3 | `-` | 14 | −3 |
| `+` | 2 | `*` | 14 | −6 |
| `/` | 9 | `+` | 8 | 9 |
| `+` (added at the end) | 2 | `/` | 8 | 4 |

At the end 8 + 4 = 12. The time is $O(n)$ and the memory $O(1)$.

**Exercise 112.3.** For each day, return the number of days until a strictly higher price (0 if none). Which stack and which comparison does the usual solution need? Then solve it *without* a stack.

*Solution.* The stack holds the days that wait, with prices that never rise from bottom to top, and a day is removed when the new price is *strictly* greater. Equal prices stay ("Daily Temperatures").

Without a stack, go from right to left. The answers of later days are already known, and they can be used as jumps. Look at the next day. If its price is not higher, jump to the day that is higher than *it*. All days that are skipped are not higher than the day from which we jumped, so they cannot be the answer.

```python
def days_until_higher(prices):
    days = [0] * len(prices)
    for today in range(len(prices) - 2, -1, -1):
        candidate = today + 1
        while prices[candidate] <= prices[today] and days[candidate] > 0:
            candidate += days[candidate]
        if prices[candidate] > prices[today]:
            days[today] = candidate - today
    return days


compare(days_until_higher, days_until_warmer, lambda: (random_list(0, 6, 12),))
```

For `[23, 20, 21, 19, 25]`:

| `today` | price | days looked at | result | `days` afterwards |
|---|---|---|---|---|
| 3 | 19 | day 4 (25) | 1 | `[0, 0, 0, 1, 0]` |
| 2 | 21 | day 3 (19), then day 4 (25) | 2 | `[0, 0, 2, 1, 0]` |
| 1 | 20 | day 2 (21) | 1 | `[0, 1, 2, 1, 0]` |
| 0 | 23 | day 1 (20), then day 2 (21), then day 4 (25) | 4 | `[4, 1, 2, 1, 0]` |

Each jump passes over a day that will never be visited again: the later days further left begin their search at `today` or before it and jump over it in the same way. This is the monotonic stack in another form, where the answers themselves store who stands below whom. The time is $O(n)$, and besides the result no memory is used.

**Exercise 112.4.** Partition a linked list around a value `x` into three groups: first the values below `x`, then those equal to `x`, then those above, each in the old order.

*Solution.* Use three lists, each with a dummy. The new difficulty is the joining, because the middle list may be empty. Attach from the back: first the third list to the end of the second, then the second to the end of the first. If the second is empty, its tail is its own dummy, whose `next` is by then the head of the third list, so nothing special is needed.

```python
def partition_three(head, x):
    dummies = [ListNode(), ListNode(), ListNode()]
    tails = list(dummies)
    node = head
    while node is not None:
        if node.val < x:
            group = 0
        elif node.val == x:
            group = 1
        else:
            group = 2
        tails[group].next = node
        tails[group] = node
        node = node.next
    tails[2].next = None
    tails[1].next = dummies[2].next
    tails[0].next = dummies[1].next
    return dummies[0].next


def partition_three_slow(values, x):
    below = [v for v in values if v < x]
    above = [v for v in values if v > x]
    return below + [v for v in values if v == x] + above


compare(on_values(partition_three), partition_three_slow,
        lambda: (random_list(0, 5, 9), rng.randint(0, 5)))
```

For 5 → 1 → 3 → 6 → 3 → 2 and `x = 3`, the lists are 1 → 2, then 3 → 3, then 5 → 6. Joined they give 1 → 2 → 3 → 3 → 5 → 6. For 5 → 1 and `x = 3`, the middle list is empty. The second dummy points to 5, and so does the end of the first list: 1 → 5. One walk, $O(n)$ time and $O(1)$ memory.

**Exercise 112.5.** Add two non-negative integers stored as linked lists with the most significant digit first, without changing the input lists.

*Solution.* The addition must begin at the ends. Put the digits of each list on a stack; then the last digits come off first. The result is built from its last digit to its first, so each new node is put *in front* of the list.

```python
def add_from_the_front(first, second):
    first_digits = to_list(first)
    second_digits = to_list(second)
    head = None
    carry = 0
    while first_digits or second_digits or carry > 0:
        total = carry
        if first_digits:
            total += first_digits.pop()
        if second_digits:
            total += second_digits.pop()
        head = ListNode(total % 10, head)
        carry = total // 10
    return head


def add_from_the_front_values(a, b):
    lists = [build([int(digit) for digit in str(number)]) for number in (a, b)]
    return int("".join(map(str, to_list(add_from_the_front(*lists)))))


compare(add_from_the_front_values, lambda a, b: a + b,
        lambda: (rng.randint(0, 10**4), rng.randint(0, 10**6)))
```

For 6 → 5 (65) and 9 → 9 → 7 (997):

| digit of the first | digit of the second | carry in | `total` | result so far |
|---|---|---|---|---|
| 5 | 7 | 0 | 12 | `2 -> None` |
| 6 | 9 | 1 | 16 | `6 -> 2 -> None` |
| none | 9 | 1 | 10 | `0 -> 6 -> 2 -> None` |
| none | none | 1 | 1 | `1 -> 0 -> 6 -> 2 -> None` |

Time and memory are $O(m+n)$. The memory for the stacks can be avoided by reversing both lists, adding, and reversing everything back, if the inputs may be changed for a moment.

**Exercise 112.6.** Implement a queue with `push`, `pop` and `get_min`, all in amortized $O(1)$. Give two solutions.

*Solution.* The first is ready: `AggregateQueue(min)` from the theory section, two min stacks that work together. The second uses the idea of the sliding window. The queue is a window whose ends move when we want. Keep the elements in one deque and the *candidates* for the minimum in another. A new element removes all larger candidates from the back, because they leave the queue earlier and are not smaller. When an element leaves the queue and it is the first candidate, it leaves there too.

```python
class MinQueue:
    def __init__(self):
        self.items = deque()
        # Never falling from front to back; the front is the minimum.
        self.candidates = deque()

    def push(self, value):
        self.items.append(value)
        while self.candidates and self.candidates[-1] > value:
            self.candidates.pop()
        self.candidates.append(value)

    def pop(self):
        value = self.items.popleft()
        if value == self.candidates[0]:
            self.candidates.popleft()
        return value

    def get_min(self):
        return self.candidates[0]


min_queue = MinQueue()
min_queue_stacks = AggregateQueue(min)
plain_queue = deque()
for _ in range(3000):
    if plain_queue and rng.random() < 0.48:
        expected = plain_queue.popleft()
        assert min_queue.pop() == min_queue_stacks.pop() == expected
    else:
        value = rng.randint(-9, 9)
        min_queue.push(value)
        min_queue_stacks.push(value)
        plain_queue.append(value)
    if plain_queue:
        assert min_queue.get_min() == min_queue_stacks.total() == min(plain_queue)
```

| operation | returns | `items` | `candidates` | minimum |
|---|---|---|---|---|
| `push(4)` | — | `[4]` | `[4]` | 4 |
| `push(2)` | — | `[4, 2]` | `[2]` | 2 |
| `push(2)` | — | `[4, 2, 2]` | `[2, 2]` | 2 |
| `push(5)` | — | `[4, 2, 2, 5]` | `[2, 2, 5]` | 2 |
| `pop()` | 4 | `[2, 2, 5]` | `[2, 2, 5]` | 2 |
| `pop()` | 2 | `[2, 5]` | `[2, 5]` | 2 |
| `pop()` | 2 | `[5]` | `[5]` | 5 |

Here values are stored and not positions, so equal candidates must all be kept: the comparison is `>` and not `>=` (compare Exercise 112.14). Each element enters and leaves each deque once.

**Exercise 112.7.** Return the minimum number of parentheses that must be *inserted* to make a string of `(` and `)` valid.

*Solution.* With one kind of bracket the stack can be replaced by its size. Count the open brackets. A `)` that finds nothing open needs a new `(` before it. At the end each open bracket needs a new `)`.

```python
def fewest_insertions(text):
    opened = 0
    inserted = 0
    for char in text:
        if char == "(":
            opened += 1
        elif opened > 0:
            opened -= 1
        else:
            inserted += 1
    return inserted + opened


def fewest_insertions_slow(text):
    texts = {text}
    inserted = 0
    while not any(balance_ok(t) for t in texts):
        texts = {t[:i] + char + t[i:]
                 for t in texts for i in range(len(t) + 1) for char in "()"}
        inserted += 1
    return inserted


compare(fewest_insertions, fewest_insertions_slow,
        lambda: (random_text("()", 6),), trials=200)
```

For `())(`: after `(` one is open; after `)` none; the next `)` needs an insertion; the last `(` stays open. The answer is 1 + 1 = 2, for example `(())()`. The time is $O(n)$, the memory $O(1)$. The number equals the smallest number of *removals*, since each bracket without a partner can be repaired in either way.

**Exercise 112.8.** Remove the minimum number of parentheses from a text of letters and parentheses to make it valid, as in "Remove as few parentheses as possible", but without a stack of positions.

*Solution.* Go through the text once from the left and drop each `)` that finds nothing open. What remains can only have too many `(`. The surplus ones are the *last* `(` in the text. So go through the result from the right and drop a `(` as long as there is a surplus.

```python
def remove_unmatched_counting(text):
    opened = 0
    first_pass = []
    for char in text:
        if char == ")":
            if opened == 0:
                continue
            opened -= 1
        elif char == "(":
            opened += 1
        first_pass.append(char)
    # opened is now the number of "(" without a partner.
    kept = []
    for char in reversed(first_pass):
        if char == "(" and opened > 0:
            opened -= 1
            continue
        kept.append(char)
    return "".join(reversed(kept))


def counting_is_as_good(text):
    result = remove_unmatched_counting(text)
    assert balance_ok(result)
    return len(result)


compare(counting_is_as_good, lambda text: len(remove_unmatched(text)),
        lambda: (random_text("()a", 9),))
```

For `a)b(c)(d`, the first pass drops the `)` at position 1 and ends with one open bracket. The second pass reads `d`, drops the `(` before it, and keeps the rest: `ab(c)d`. For `(()` this version drops the second `(` and returns `()`, the version with the stack drops the first and returns the same text. Why is it right to drop the last ones? Take any beginning of the text. If no `(` was dropped inside it, the first pass has made sure that it does not have too many `)`. If one was dropped inside it, then every `(` behind it was dropped too, so behind it only `)` remain. The whole text has as many `(` as `)`, so the beginning has at least as many `(` as `)`. Time $O(n)$; apart from the result only a counter is needed.

**Exercise 112.9.** Robots stand at different positions on a line. Each has a health and a direction, `"L"` or `"R"`, and all move at the same speed. When two meet, the one with less health disappears and the other loses 1 health. With equal health both disappear. The robots are given in *any* order. Return the health of the survivors in the order of the input.

*Solution.* This is Asteroid collision with two changes. The order of the input is not the order on the line, so sort the indices by position first. And the winner changes, so the health must be updated on the stack or in the list. Only robots that move to the right need to wait on the stack.

```python
def surviving_robots(positions, healths, directions):
    healths = list(healths)
    moving_right = []
    for robot in sorted(range(len(positions)), key=positions.__getitem__):
        if directions[robot] == "R":
            moving_right.append(robot)
            continue
        while moving_right and healths[robot] > 0:
            other = moving_right[-1]
            if healths[other] > healths[robot]:
                healths[other] -= 1
                healths[robot] = 0
            elif healths[other] < healths[robot]:
                healths[robot] -= 1
                healths[other] = 0
                moving_right.pop()
            else:
                healths[robot] = 0
                healths[other] = 0
                moving_right.pop()
    return [health for health in healths if health > 0]
```

For the positions `[3, 5, 2, 6]`, the healths `[10, 10, 15, 12]` and the directions `"RLRL"`, the order on the line is robot 2, 0, 1, 3.

| robot | health | direction | what happens | waiting (health) |
|---|---|---|---|---|
| 2 | 15 | R | waits | robot 2 (15) |
| 0 | 10 | R | waits | robot 2 (15), robot 0 (10) |
| 1 | 10 | L | equal: robots 0 and 1 disappear | robot 2 (15) |
| 3 | 12 | L | robot 2 wins and has 14 | robot 2 (14) |

Only robot 2 survives, with health 14. Each meeting removes at least one robot, so all meetings cost $O(n)$, and the sorting $O(n\log n)$.

```python
def surviving_robots_slow(positions, healths, directions):
    row = sorted(zip(positions, healths, directions, range(len(positions))))
    row = [[health, direction, index] for _, health, direction, index in row]
    i = 0
    while i + 1 < len(row):
        left, right = row[i], row[i + 1]
        if left[1] == "R" and right[1] == "L":
            if left[0] == right[0]:
                del row[i:i + 2]
            elif left[0] > right[0]:
                left[0] -= 1
                del row[i + 1]
            else:
                right[0] -= 1
                del row[i]
            i = 0
        else:
            i += 1
    return [health for health, _, _ in sorted(row, key=lambda entry: entry[2])]


def random_robots():
    n = rng.randint(0, 7)
    directions = "".join(rng.choice("LR") for _ in range(n))
    healths = [rng.randint(1, 6) for _ in range(n)]
    return rng.sample(range(20), n), healths, directions


compare(surviving_robots, surviving_robots_slow, random_robots)
```

## Reference problem bank: linked lists, stacks, queues, and monotonic structures

This bank began as a separate collection. Its problems are now worked out in the main text, each at one place. Use the table for repetition: cover the right column, say the idea aloud, write the code, and compare.

| Problem | Heading in this chapter |
|---|---|
| Merge two sorted lists | "Merging two sorted lists" |
| Middle of a list | "The middle of a list" |
| Floyd's cycle detection, with the entrance | "Does the list contain a cycle?", "Where does the cycle begin?" |
| Intersection of two lists | "Intersection of two lists" |
| Palindrome list in $O(1)$ space | "Palindrome list" |
| Reversing nodes in groups of $k$ | "Reverse in groups of k" |
| Copying a list with random pointers | "Copy a list with random pointers" |
| LRU cache, LFU cache | "Build an LRU cache", "Build an LFU cache" |
| Valid parentheses, also with wildcards | "Valid Parentheses", "Valid parentheses with wildcards" |
| A queue from two stacks | "Build a queue from two stacks" |
| Expression evaluation | "Calculator with precedence" and the two headings before it |
| Next greater element, circular version | "Next Greater Element", "Next greater element in a circle" |
| Daily temperatures | "Daily Temperatures" |
| Largest rectangle in a histogram | the heading of this name and the one after it |
| Sliding-window maximum | "Sliding Window Maximum" |
| Shortest subarray with sum at least $K$, with negative values | the heading of this name |

Three sentences from the old collection sum up the chapter. For lists, a dummy node and two pointers remove most special cases. For monotonic structures, there is one question: *which stored candidates can never be the best again?* And if a function changes its input for a moment, it must restore it, because a function that silently damages its argument is a bug in shared code. The combination of a dictionary with a list ordered by use also appears in systems that serve language models, where blocks of the key-value cache are thrown out (Chapter 44).

## Graded practice: lists, stacks and queues

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes are common in published question collections, but no company is named where we have not found an entry. For linked lists, draw three nodes and move the arrows before you write code. For stacks and deques, say in one sentence what the waiting items are waiting for.

### Warm-up

**Exercise 112.10.** The operations add 1, add 2, remove, add 3, remove, remove are carried out on an empty stack and on an empty queue. In which order do the numbers come out?

*Solution.* From the stack: 2, 3, 1. From the queue: 1, 2, 3. A queue always returns the order of arrival. A stack can return different orders, depending on when the removals happen. Exercise 112.17 asks which orders are possible.

**Exercise 112.11.** In a doubly linked list, insert the node `n` between the neighbours `a` and `b`. How many references change? Which mistake is possible if you have only a variable for `a`?

*Solution.* Four references: `n.prev = a`, `n.next = b`, `a.next = n`, `b.prev = n`. If `b` is only known as `a.next`, it must be read before `a.next` is overwritten. After `a.next = n`, the statement `a.next.prev = n` would make `n` its own predecessor. Either save `b = a.next` first, as `_add_newest` in the LRU cache does with the name `second`, or set the two references of `n` first and then write `a.next.prev = n` *before* `a.next = n`.

**Exercise 112.12.** Find the next strictly greater element for 2, 1, 2, 4, 3 by hand, and write the stack after each value.

*Solution.* The stacks, as values, are: 2; then 2, 1; then 2, 2, because the new 2 removes 1 but not the equal 2; then 4, because 4 removes both; then 4, 3. The answers are 4, 2, 4, none, none.

**Exercise 112.13 (debugging).** The function should delete all nodes with the value `val`. For which lists does it fail?

```python
# fragment
def remove_value(head, val):
    dummy = ListNode(0, head)
    previous = dummy
    while previous.next is not None:
        if previous.next.val == val:
            previous.next = previous.next.next
        previous = previous.next
    return dummy.next
```

*Solution.* After a deletion it moves on without looking at the new neighbour. For 7 → 7 and the value 7, the first 7 is removed, and then `previous` moves onto the second 7, which survives. If the deleted node is the last one, `previous` becomes `None`, and the test `previous.next` raises an error. One missing `else` causes both problems. A list with two equal neighbours and a list whose last node is deleted belong in every test of such a function.

**Exercise 112.14 (debugging).** To save memory, a candidate stores values instead of positions in the deque for the sliding-window maximum. What does the function return for 4, 4, 1 and windows of length 2?

```python
def window_maxima_of_values(nums, k):
    candidates = deque()
    result = []
    for i, value in enumerate(nums):
        while candidates and candidates[-1] <= value:
            candidates.pop()
        candidates.append(value)
        # The value that leaves the window may be the front.
        if i >= k and candidates[0] == nums[i - k]:
            candidates.popleft()
        if i >= k - 1:
            result.append(candidates[0])
    return result


assert window_maxima_of_values([4, 4, 1], 2) == [4, 1]
assert window_maxima([4, 4, 1], 2) == [4, 4]
```

*Solution.* It returns 4, 1, but the second window is 4, 1 with the maximum 4. The second 4 removed the first one from the deque. When the first 4 leaves the window, the program sees an equal value at the front and removes the *second* 4. There are two repairs. Store positions, or remove only strictly smaller values, `candidates[-1] < value`, so that the deque holds one copy for every occurrence. Both are correct, and the version with positions is easier to explain.

### Interview level

**Exercise 112.15 (coding).** A number is stored as a list of digits with the *first* digit first, so 1 → 2 → 9 means 129. Add 1, in place and with constant extra memory. (Adding two numbers is explained in the main text.)

*Solution.* Adding 1 changes only the end of the number: all 9s at the end become 0, and the digit before them grows by 1. So find the last digit that is not a 9. A dummy with the digit 0 in front catches the case that all digits are 9.

```python
def plus_one(head):
    dummy = ListNode(0, head)
    last_not_nine = dummy
    node = head
    while node is not None:
        if node.val != 9:
            last_not_nine = node
        node = node.next
    last_not_nine.val += 1
    node = last_not_nine.next
    while node is not None:
        node.val = 0
        node = node.next
    return dummy if dummy.val == 1 else dummy.next


def plus_one_value(number):
    result = to_list(plus_one(build([int(digit) for digit in str(number)])))
    return int("".join(map(str, result)))


assert to_list(plus_one(build([9, 9]))) == [1, 0, 0]
compare(plus_one_value, lambda number: number + 1,
        lambda: (rng.choice([9, 99, 199, 909, rng.randrange(5000)]),))
```

| Input | last digit that is not 9 | after adding | after setting the rest to 0 |
|---|---|---|---|
| 1 → 2 → 9 | 2 | 1 → 3 → 9 | 1 → 3 → 0 |
| 1 → 9 → 9 | 1 | 2 → 9 → 9 | 2 → 0 → 0 |
| 9 → 9 | the dummy | 1 → 9 → 9 | 1 → 0 → 0 |

The time is $O(n)$ for two walks, the memory $O(1)$.

**Exercise 112.16 (coding).** (a) Rotate a list to the right by `k` places, where `k` may be larger than the length. (b) Cut a list into `parts` pieces whose lengths differ by at most 1, the longer ones first.

*Solution.* (a) Rotating by the full length $L$ changes nothing, so only the remainder of `k` divided by $L$ counts. Connect the last node to the head, which gives a ring. Then cut the ring after node $L-k$. For 1 → 2 → 3 → 4 → 5 and `k = 2` or `k = 7`, cut after node 3, and the list is 4 → 5 → 1 → 2 → 3.

```python
def rotate_right(head, k):
    if head is None:
        return None
    length = 1
    last = head
    while last.next is not None:
        last = last.next
        length += 1
    # Close the ring, walk to the new last node, and open it there.
    last.next = head
    for _ in range(length - k % length):
        last = last.next
    new_head = last.next
    last.next = None
    return new_head


def rotate_right_slow(values, k):
    for _ in range(k if values else 0):
        values = values[-1:] + values[:-1]
    return values


compare(on_values(rotate_right), rotate_right_slow,
        lambda: (random_list(0, 9, 8), rng.randint(0, 20)))
```

In the example `last` starts at 5 with the ring closed and makes 5 − 2 = 3 steps: to 1, 2 and 3. The new head is 4. The time is $O(n)$ whatever `k` is, the memory $O(1)$.

(b) With $L$ nodes, each piece gets `L // parts` nodes, and the first `L % parts` pieces get one more. For 7 nodes and 3 pieces the lengths are 3, 2, 2. If there are more pieces than nodes, the last pieces are empty.

```python
def split_into_parts(head, parts):
    size, longer = divmod(length_of(head), parts)
    pieces = []
    rest = head
    for number in range(parts):
        pieces.append(rest)
        length = size + 1 if number < longer else size
        if length == 0:
            # Nothing is left; this piece is None.
            continue
        rest = cut_after(rest, length)
    return pieces


pieces = split_into_parts(build([1, 2, 3, 4, 5, 6, 7]), 3)
assert [to_list(piece) for piece in pieces] == [[1, 2, 3], [4, 5], [6, 7]]
pieces = split_into_parts(build([1, 2]), 3)
assert [to_list(piece) for piece in pieces] == [[1], [2], []]
```

`cut_after` comes from the sorting of lists; it ends a piece and returns the rest. In the first example the calls cut after 3, after 5 and after 7. The time is $O(L+\text{parts})$.

**Exercise 112.17 (coding).** The numbers in `pushed` are all different and are pushed in this order. Pops may happen at any time. Can the numbers leave the stack in the order `popped`?

*Solution.* Simulate. After each push, pop as long as the top is the next number wanted. Popping at once is never a mistake. The wanted number must leave before anything else can. If we pushed another number first, that one would lie on top of it and would have to leave earlier. The order is possible if the stack is empty at the end.

```python
def is_possible_order(pushed, popped):
    stack = []
    done = 0
    for value in pushed:
        stack.append(value)
        while stack and stack[-1] == popped[done]:
            stack.pop()
            done += 1
    return not stack


def all_orders(waiting, stack=(), out=()):
    """All orders that a stack can produce, by trying every decision."""
    if not waiting and not stack:
        yield out
    if waiting:
        yield from all_orders(waiting[1:], stack + waiting[:1], out)
    if stack:
        yield from all_orders(waiting, stack[:-1], out + stack[-1:])


numbers_of_orders = []
for n in range(1, 7):
    pushed = tuple(range(n))
    possible = set(all_orders(pushed))
    numbers_of_orders.append(len(possible))
    for order in itertools.permutations(pushed):
        assert is_possible_order(pushed, order) == (order in possible)
assert numbers_of_orders == [1, 2, 5, 14, 42, 132]
```

For the pushes 1, 2, 3, compare a possible and an impossible order:

| push | wanted 2, 3, 1 | wanted 3, 1, 2 |
|---|---|---|
| 1 | nothing; stack [1] | nothing; stack [1] |
| 2 | pop 2; stack [1] | nothing; stack [1, 2] |
| 3 | pop 3, 1; stack empty | pop 3; stack [1, 2] |
| end | stack empty: possible | stack not empty: impossible |

When 3 leaves first, 2 lies above 1, so 1 cannot be the next. For three numbers, 5 of the 6 orders are possible. The counts 1, 2, 5, 14, … are the Catalan numbers. The time and memory are $O(n)$, since each number is pushed and popped once.

**Exercise 112.18 (coding).** A processor runs one function at a time. A log contains entries (function, "start" or "end", time). An entry "end" at time $t$ means the end of time unit $t$. Functions can call each other and themselves. How long does each function run, without the time of the functions it calls?

*Solution.* Calls are nested, so a stack holds the open calls, and the top one is running. At every event, the time since the last event belongs to the function on top. The only difficulty is the one unit between the two kinds of entries: "start at 5" means the beginning of unit 5, and "end at 5" means the beginning of unit 6. Converting every end to $t+1$ at once removes all special cases.

```python
def exclusive_times(count, log):
    total = [0] * count
    running = []
    last_event = 0
    for function, kind, time in log:
        now = time if kind == "start" else time + 1
        if running:
            total[running[-1]] += now - last_event
        last_event = now
        if kind == "start":
            running.append(function)
        else:
            running.pop()
    return total


def random_log(count, units=12):
    """Build a run unit by unit and note the true times."""
    log = []
    true_times = [0] * count
    running = []
    time = 0
    while time < units or running:
        if time < units and (not running or rng.random() < 0.4):
            running.append(rng.randrange(count))
            log.append((running[-1], "start", time))
        true_times[running[-1]] += 1
        if time >= units or rng.random() < 0.4:
            log.append((running.pop(), "end", time))
        time += 1
    return log, true_times


for _ in range(300):
    log, true_times = random_log(3)
    assert exclusive_times(3, log) == true_times
```

For function 0 from 0 to 6, which calls function 1 from 2 to 5:

| entry | `now` | time since the last event | goes to function | open calls afterwards |
|---|---|---|---|---|
| 0, start, 0 | 0 | 0 | — | 0 |
| 1, start, 2 | 2 | 2 | 0 | 0, 1 |
| 1, end, 5 | 6 | 4 | 1 | 0 |
| 0, end, 6 | 7 | 1 | 0 | none |

Function 0 runs in the units 0, 1 and 6, and function 1 in the units 2 to 5. A profiler that reports "self time" does the same calculation. The time is linear in the length of the log, the memory is the depth of the calls.

**Exercise 112.19 (coding).** Remove letters from a string so that every letter that occurs remains exactly once, and the result is the first possible one in alphabetical order. For `cbacdcbc` the answer is `acdb`.

*Solution.* This is the idea of "Remove k digits" with an extra condition. Build the result as a stack. A new letter that is already in the result is skipped. Otherwise, remove the top while it is larger than the new letter *and occurs again later*. A letter that does not occur again must stay, or we would lose it for ever.

```python
def smallest_unique_letters(text):
    last_position = {char: i for i, char in enumerate(text)}
    kept = []
    for i, char in enumerate(text):
        if char in kept:
            continue
        while kept and kept[-1] > char and last_position[kept[-1]] > i:
            kept.pop()
        kept.append(char)
    return "".join(kept)


def smallest_unique_letters_slow(text):
    count = len(set(text))
    choices = itertools.combinations(text, count)
    return min("".join(c) for c in choices if len(set(c)) == count)


assert smallest_unique_letters("cbacdcbc") == "acdb"
compare(smallest_unique_letters, smallest_unique_letters_slow,
        lambda: (random_text("abcd", 8),))
```

| `i` | letter | what happens | `kept` afterwards |
|---|---|---|---|
| 0 | `c` | keep c | c |
| 1 | `b` | remove c, which comes again, keep b | b |
| 2 | `a` | remove b, which comes again, keep a | a |
| 3 | `c` | keep c | a c |
| 4 | `d` | keep d | a c d |
| 5 | `c` | already kept: skip | a c d |
| 6 | `b` | d does not come again and stays, keep b | a c d b |
| 7 | `c` | already kept: skip | a c d b |

The stack holds at most 26 different letters, so `char in kept` costs constant time, and the whole program $O(n)$. For a larger alphabet, keep a set beside the stack. Why may a letter that is already kept be skipped? If another letter stands behind it on the stack, that one is larger: a smaller one would have removed our letter, because our letter does occur again. So taking it out now and adding it at the end would put a larger letter into its place.

**Exercise 112.20 (coding).** Does an array contain positions $i< j< k$ with $a_i< a_k< a_j$? This is called a 132 pattern: small, large, middle.

*Solution.* Scan from the right, and look for the small value last. While scanning, keep `middle`, the largest value that can be the *middle* of a pair (large, middle), which means that a larger value stands somewhere to its left among those already seen. If the current value is smaller than `middle`, we have all three.

How is `middle` found? Keep a stack of values that have not yet found a larger one to their left. A new value removes all smaller ones from the stack, and each removed value can now be the middle, with the new value as the large one. Values leave the stack in increasing order, so the last one removed is the largest.

```python
def has_132_pattern(nums):
    stack = []
    middle = float("-inf")
    for value in reversed(nums):
        if value < middle:
            return True
        while stack and stack[-1] < value:
            middle = stack.pop()
        stack.append(value)
    return False


def has_132_pattern_slow(nums):
    triples = itertools.combinations(nums, 3)
    return any(small < mid < large for small, large, mid in triples)


assert not has_132_pattern([1, 2, 3, 4])
compare(has_132_pattern, has_132_pattern_slow, lambda: (random_list(0, 6, 7),))
```

For `[3, 1, 4, 2]`, from the right:

| `value` | removed | `middle` | `stack` afterwards |
|---|---|---|---|
| 2 | nothing | none | `[2]` |
| 4 | 2 | 2 | `[4]` |
| 1 | — | 2 | 1 < 2: found, return `True` |

The pattern is 1, 4, 2. Why does `middle` never fall? If the new value is not smaller than `middle`, only values smaller than the new one are removed. A value still on the stack is at least as large as everything that was removed before, because removing stopped there. The time and memory are $O(n)$.

**Exercise 112.21 (coding).** People with different heights stand in a line and look to the right. Person $i$ can see person $j$ if everyone between them is shorter than both. How many people does each person see?

*Solution.* Person $i$ sees a rising sequence to the right, up to and including the first person who is taller. Scan from the right with a stack of candidates. Everybody shorter than $i$ on the stack is seen, and is removed, because $i$ now hides them from everybody further left. If somebody remains on the stack, this is the first taller person, who is seen as well.

```python
def count_visible(heights):
    visible = [0] * len(heights)
    stack = []
    for i in range(len(heights) - 1, -1, -1):
        while stack and stack[-1] < heights[i]:
            stack.pop()
            visible[i] += 1
        if stack:
            visible[i] += 1
        stack.append(heights[i])
    return visible


def count_visible_slow(heights):
    visible = []
    for i, own in enumerate(heights):
        seen = 0
        for j in range(i + 1, len(heights)):
            if max(heights[i + 1:j], default=-1) < min(own, heights[j]):
                seen += 1
        visible.append(seen)
    return visible


compare(count_visible, count_visible_slow,
        lambda: (rng.sample(range(20), rng.randint(0, 8)),))
```

For `[5, 1, 2, 3, 6]`:

| `i` | height | removed (seen) | first taller (seen) | sees | `stack` afterwards |
|---|---|---|---|---|---|
| 4 | 6 | nobody | nobody | 0 | `[6]` |
| 3 | 3 | nobody | 6 | 1 | `[6, 3]` |
| 2 | 2 | nobody | 3 | 1 | `[6, 3, 2]` |
| 1 | 1 | nobody | 2 | 1 | `[6, 3, 2, 1]` |
| 0 | 5 | 1, 2, 3 | 6 | 4 | `[6, 5]` |

This shows a third way to use a monotonic stack. Earlier, the answer was the element that causes the removal, or the element left on top. Here it is the *number* of removals. The time and memory are $O(n)$.

**Exercise 112.22 (coding).** Cars at different positions drive in the same direction towards a goal at position $T$, each with its own speed. A car that catches up with a slower one stays behind it. Cars that arrive together form a fleet. How many fleets arrive?

*Solution.* Compute for each car the time it would need alone, $(T-\text{position})/\text{speed}$. Go through the cars from the one nearest to the goal backwards. If a car needs no more time than the fleet in front of it, it catches up and joins, and the time of the fleet does not change. If it needs more time, it starts a new fleet. So we count how often the largest time so far is exceeded.

```python
from fractions import Fraction


def count_fleets(target, cars):
    fleets = 0
    slowest = -1
    for position, speed in sorted(cars, reverse=True):
        time = Fraction(target - position, speed)
        if time > slowest:
            fleets += 1
            slowest = time
    return fleets


assert count_fleets(12, [(10, 2), (8, 4), (5, 1)]) == 2
```

For the goal 12 and the cars (position, speed) = (10, 2), (8, 4), (0, 1), (5, 1), (3, 3):

| position | speed | `time` | `slowest` before | decision | `fleets` |
|---|---|---|---|---|---|
| 10 | 2 | 1 | none | new fleet | 1 |
| 8 | 4 | 1 | 1 | joins | 1 |
| 5 | 1 | 7 | 1 | new fleet | 2 |
| 3 | 3 | 3 | 7 | joins | 2 |
| 0 | 1 | 12 | 7 | new fleet | 3 |

The usual solution keeps a stack of times. Only its top is ever used, so one variable is enough. Noticing this is a good sign in an interview. Exact fractions avoid a wrong result when two times are equal but rounded differently. Sorting dominates the cost, $O(n\log n)$.

```python
def count_fleets_slow(target, cars):
    """No car can pass another: it arrives with the slowest one in front of it."""
    arrivals = set()
    for position, _ in cars:
        in_front = [car for car in cars if car[0] >= position]
        arrivals.add(max(Fraction(target - p, speed) for p, speed in in_front))
    return len(arrivals)


def random_cars():
    positions = rng.sample(range(12), rng.randint(0, 6))
    return 12, [(position, rng.randint(1, 4)) for position in positions]


compare(count_fleets, count_fleets_slow, random_cars)
```

**Exercise 112.23 (coding).** Design a counter for page views with `hit(t)` and `count(t)`, the number of hits in the last 300 seconds. Times are whole seconds and never decrease. Then change it so that the memory does not grow with the number of hits.

*Solution.* The direct version is a queue of times. Old times leave at the front.

```python
class HitQueue:
    def __init__(self, window=300):
        self.window = window
        self.times = deque()

    def hit(self, t):
        self.times.append(t)

    def count(self, t):
        while self.times and self.times[0] <= t - self.window:
            self.times.popleft()
        return len(self.times)
```

It is exact, but a million hits per second mean 300 million entries. The second version is a ring of 300 buckets, one for each value of `t % 300`. A bucket stores the second it belongs to and a count. If the second is not the current one, the bucket is old, so reset it before adding.

```python
class HitCounter:
    def __init__(self, window=300):
        self.window = window
        self.second_of = [None] * window
        self.hits_in = [0] * window

    def hit(self, t):
        bucket = t % self.window
        if self.second_of[bucket] != t:
            self.second_of[bucket] = t
            self.hits_in[bucket] = 0
        self.hits_in[bucket] += 1

    def count(self, t):
        total = 0
        for second, hits in zip(self.second_of, self.hits_in):
            if second is not None and t - self.window < second:
                total += hits
        return total


for _ in range(100):
    one = HitQueue(10)
    two = HitCounter(10)
    t = 0
    for _ in range(80):
        t += rng.choice([0, 0, 1, 1, 2, 15])
        if rng.random() < 0.7:
            one.hit(t)
            two.hit(t)
        assert one.count(t) == two.count(t)
```

With a window of 3 seconds, the buckets (second: hits) develop like this:

| operation | returns | bucket 0 | bucket 1 | bucket 2 |
|---|---|---|---|---|
| `hit(1)` | — | — | 1: 1 | — |
| `hit(1)` | — | — | 1: 2 | — |
| `hit(2)` | — | — | 1: 2 | 2: 1 |
| `count(3)` | 3 | — | 1: 2 | 2: 1 |
| `hit(4)` | — | — | 4: 1 | 2: 1 |
| `count(4)` | 2 | — | 4: 1 | 2: 1 |

The hit at second 4 falls into the bucket of second 1, which is too old and is reset. Now `hit` is constant time and `count` reads 300 buckets, whatever the traffic. Follow-up questions are likely. With times in milliseconds, wider buckets give an approximate answer, wrong by at most the hits of one bucket. With several servers, each keeps its own buckets, and the counts for the same second are added.

**Exercise 112.24 (coding).** Design tic-tac-toe on an $n\times n$ board. `move(row, column, player)` returns the player if this move wins, and 0 otherwise. All moves are legal. A move should cost $O(1)$.

*Solution.* Checking the row, the column and the diagonals after each move costs $O(n)$. But the cells themselves are never needed. A line is won when one player has filled all $n$ places of it. Let player 1 add 1 and player 2 add −1 to the sum of the row, the column, and a diagonal if the cell lies on it. The sum of a line reaches $n$ or $-n$ only if all $n$ cells belong to the same player, since every other filling has a smaller absolute value.

```python
class TicTacToe:
    def __init__(self, n):
        self.n = n
        self.rows = [0] * n
        self.columns = [0] * n
        self.diagonal = 0
        self.other_diagonal = 0

    def move(self, row, column, player):
        step = 1 if player == 1 else -1
        self.rows[row] += step
        self.columns[column] += step
        if row == column:
            self.diagonal += step
        if row + column == self.n - 1:
            self.other_diagonal += step
        sums = (self.rows[row], self.columns[column],
                self.diagonal, self.other_diagonal)
        if any(abs(total) == self.n for total in sums):
            return player
        return 0


def has_line(board, player):
    n = len(board)
    lines = [list(row) for row in board]
    lines += [list(column) for column in zip(*board)]
    lines.append([board[i][i] for i in range(n)])
    lines.append([board[i][n - 1 - i] for i in range(n)])
    return any(all(cell == player for cell in line) for line in lines)


for _ in range(300):
    n = rng.randint(1, 4)
    game = TicTacToe(n)
    board = [[0] * n for _ in range(n)]
    cells = list(itertools.product(range(n), repeat=2))
    rng.shuffle(cells)
    for turn, (row, column) in enumerate(cells):
        player = turn % 2 + 1
        board[row][column] = player
        winner = player if has_line(board, player) else 0
        assert game.move(row, column, player) == winner
        if winner:
            break
```

On a 3×3 board:

| move (row, column, player) | `rows` | `columns` | `diagonal` | `other_diagonal` | returns |
|---|---|---|---|---|---|
| `move(0, 2, 1)` | `[1, 0, 0]` | `[0, 0, 1]` | 0 | 1 | 0 |
| `move(0, 0, 2)` | `[0, 0, 0]` | `[-1, 0, 1]` | −1 | 1 | 0 |
| `move(1, 1, 1)` | `[0, 1, 0]` | `[-1, 1, 1]` | 0 | 2 | 0 |
| `move(2, 2, 2)` | `[0, 1, -1]` | `[-1, 1, 0]` | −1 | 2 | 0 |
| `move(2, 0, 1)` | `[0, 1, 0]` | `[0, 1, 0]` | −1 | 3 | 1 |

The fifth move brings the other diagonal to 3, and player 1 wins. Each move costs $O(1)$, and the memory is $O(n)$. If moves could be illegal, the board would have to be stored after all, to detect that a cell is occupied.

**Exercise 112.25 (coding).** Design the game *snake*. The snake starts with length 1 in the corner (0, 0) and moves one cell per step. Food appears in a given order, and the next piece appears after the previous one is eaten. Eating makes the snake one cell longer. Return the score after each move, or −1 if the snake leaves the board or hits itself.

*Solution.* The body is a queue of cells. The head enters at one end, and the tail leaves at the other. To test for a collision in constant time, keep the same cells in a set as well. The order of the steps matters. If nothing is eaten, the tail leaves *before* the collision test, because the head may move into the cell that the tail is just leaving.

```python
STEP = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


class Snake:
    def __init__(self, rows, columns, food):
        self.rows = rows
        self.columns = columns
        self.food = deque(food)
        self.score = 0
        # The head is at the left end of the queue.
        self.body = deque([(0, 0)])
        self.occupied = {(0, 0)}

    def move(self, direction):
        row = self.body[0][0] + STEP[direction][0]
        column = self.body[0][1] + STEP[direction][1]
        head = (row, column)
        if self.food and self.food[0] == head:
            self.food.popleft()
            self.score += 1
        else:
            self.occupied.remove(self.body.pop())
        inside = 0 <= row < self.rows and 0 <= column < self.columns
        if not inside or head in self.occupied:
            return -1
        self.body.appendleft(head)
        self.occupied.add(head)
        return self.score


game = Snake(2, 2, [(0, 1), (1, 1), (1, 0)])
assert [game.move(direction) for direction in "RDLU"] == [1, 2, 3, 3]
game = Snake(2, 3, [(0, 1)])
assert [game.move(direction) for direction in "RRR"] == [1, 1, -1]
```

For the first game:

| move | food | body, head first | returns |
|---|---|---|---|
| `R` | eats, tail stays | (0, 1), (0, 0) | 1 |
| `D` | eats, tail stays | (1, 1), (0, 1), (0, 0) | 2 |
| `L` | eats, tail stays | (1, 0), (1, 1), (0, 1), (0, 0) | 3 |
| `U` | nothing eaten, tail leaves | (0, 0), (1, 0), (1, 1), (0, 1) | 3 |

After three moves the snake fills all four cells, and its fourth move enters the cell that the tail leaves. With the two steps exchanged, the game would end there wrongly. Every move costs $O(1)$; the memory is the length of the snake.

**Exercise 112.26 (coding, machine learning).** A reinforcement-learning agent stores its last $N$ transitions in a ring buffer that overwrites the oldest ones. For training we need random sequences of $L$ consecutive transitions. Which start positions are allowed?

*Solution.* Let the buffer be full, and let `next_place` be the place that will be written next. This place holds the *oldest* transition, and the place before it the newest. A sequence that passes over this border would join the newest transition to the oldest, two moments that are $N$ steps apart. The program would run without an error, and the training data would be wrong. So count from the oldest: the start may have the age position $0,1,\dots,N-L$, and the place in the array is that number plus the place of the oldest, modulo $N$.

```python
class ReplayBuffer:
    def __init__(self, capacity):
        self.data = [None] * capacity
        self.next_place = 0
        self.size = 0

    def add(self, transition):
        self.data[self.next_place] = transition
        self.next_place = (self.next_place + 1) % len(self.data)
        self.size = min(self.size + 1, len(self.data))

    def sample(self, length, source):
        if length > self.size:
            raise ValueError("not enough data for a sequence of this length")
        oldest = (self.next_place - self.size) % len(self.data)
        start = oldest + source.randrange(self.size - length + 1)
        return [self.data[(start + i) % len(self.data)] for i in range(length)]


buffer = ReplayBuffer(7)
for t in range(40):
    buffer.add(t)
    if t >= 2:
        first, second, third = buffer.sample(3, rng)
        assert (second, third) == (first + 1, first + 2)
        assert first > t - 7
starts_seen = {buffer.sample(3, rng)[0] for _ in range(500)}
assert starts_seen == {33, 34, 35, 36, 37}
```

After adding the transitions 0 to 11 to a buffer with 5 places, and with $L=3$:

| age position | place | transition | allowed start? |
|---|---|---|---|
| 0 | 2 | 7 | yes |
| 1 | 3 | 8 | yes |
| 2 | 4 | 9 | yes |
| 3 | 0 | 10 | no, the sequence would pass the border |
| 4 | 1 | 11 | no, the sequence would pass the border |

A sequence that starts at place 0 would read the transitions 10, 11 and 7, a jump back in time. Adding costs $O(1)$ and sampling $O(L)$. A second border is the end of an episode. A sequence must not join the last step of one episode to the first step of the next, unless the model receives a flag and resets its state there.

**Exercise 112.27 (design).** Your LRU cache works in one thread. It will now store feature vectors for a prediction service with many threads. What do you change, and how do you find out whether LRU is the right policy?

*Solution.* *Correctness first.* Even `get` changes the list, so two threads that only read can damage the links. A single lock around every operation is correct and simple. Measure it before doing anything more complicated. Chapter 127 has the code (Question Q3 there).

*Then contention.* If threads wait for the lock too often, divide the keys by their hash over, say, 16 independent caches with a lock each. Each part removes its own oldest entry, so the policy is only approximately LRU for the whole. Another method does not move an entry on every read, but sets a "recently used" bit. The entry gets a second chance when it would be removed. This is the CLOCK policy.

*Freshness.* Features change. Give each entry an expiry time, and treat an expired entry as missing (Exercise 112.33). Decide what happens when many requests miss the same key at the same moment. One of them should fetch the value while the others wait. Otherwise the database receives a burst of equal requests.

*Size.* Limit the cache by bytes and not by the number of entries if vectors have different sizes.

*Is LRU right?* Record a sample of real requests, and replay it through LRU, a policy based on frequency such as LFU, and Belady's rule. Belady's rule shows the best hit rate that any policy could reach with this capacity when all entries have the same size. If LRU is close to it, a better policy cannot help, and only more memory can. A weakness of LRU to look for is a long scan, for example a nightly job that reads every user once. It pushes out the popular entries, as the last experiment of the laboratory shows.

**Exercise 112.28 (coding).** A linked list is given. Return, as a Python list, for each node the value of the first later node with a larger value, or 0.

*Solution.* There are no positions, so number the nodes while walking. The stack holds pairs (position, value). The result grows with the walk, because the length is not known.

```python
def next_larger_nodes(head):
    result = []
    waiting = []
    node = head
    while node is not None:
        while waiting and waiting[-1][1] < node.val:
            position, _ = waiting.pop()
            result[position] = node.val
        waiting.append((len(result), node.val))
        result.append(0)
        node = node.next
    return result


compare(lambda a: next_larger_nodes(build(a)),
        lambda a: [max(0, larger) for larger in next_greater_slow(a)],
        lambda: (random_list(1, 6, 9),))
```

For 2 → 1 → 5:

| `node.val` | `waiting` before | what happens | `result` afterwards |
|---|---|---|---|
| 2 | `[]` | nobody gets an answer | `[0]` |
| 1 | `[(0, 2)]` | nobody gets an answer | `[0, 0]` |
| 5 | `[(0, 2), (1, 1)]` | position 1 gets 5, position 0 gets 5 | `[5, 5, 0]` |

One walk, $O(n)$ time and memory. One can also reverse the list first and scan it from the back, as in Exercise 112.21.

**Exercise 112.29 (coding).** In a doubly linked list, a node may also have a `child`, the head of another such list, whose nodes may have children too. Flatten it into one list: the nodes of a child list come directly after their parent.

*Solution.* A child list must be finished before we continue with the rest, and children can be nested. So the rest waits on a stack. Take a node from the stack, connect it to the last node of the result, and push first its `next` and then its `child`, so that the child comes off first.

```python
class LevelNode:
    def __init__(self, val):
        self.val = val
        self.prev = None
        self.next = None
        self.child = None


def flatten(head):
    waiting = [head] if head is not None else []
    last = None
    while waiting:
        node = waiting.pop()
        if node.next is not None:
            waiting.append(node.next)
        if node.child is not None:
            waiting.append(node.child)
            node.child = None
        node.prev = last
        node.next = None
        if last is not None:
            last.next = node
        last = node
    return head


def build_levels(description):
    """[1, 2, [7, 8], 3] means: 2 has the child list 7, 8."""
    head = None
    last = None
    for entry in description:
        if isinstance(entry, list):
            last.child = build_levels(entry)
            continue
        node = LevelNode(entry)
        if last is None:
            head = node
        else:
            last.next = node
            node.prev = last
        last = node
    return head


flat = flatten(build_levels([1, 2, [7, 8, [11, 12], 9], 3, 4]))
assert to_list(flat) == [1, 2, 7, 8, 11, 12, 9, 3, 4]
while flat.next is not None:
    assert flat.next.prev is flat and flat.child is None
    flat = flat.next
```

For 1, 2, 3 where 2 has the child list 7, 8:

| `node` | waiting afterwards, top on the right | result so far |
|---|---|---|
| 1 | 2 | 1 |
| 2 | 3, 7 | 1 -> 2 |
| 7 | 3, 8 | 1 -> 2 -> 7 |
| 8 | 3 | 1 -> 2 -> 7 -> 8 |
| 3 | empty | 1 -> 2 -> 7 -> 8 -> 3 |

Every node is pushed once, so the time is $O(n)$. The stack holds at most one waiting rest for each level, plus one. The same order, "node, then child, then next", is the preorder of a binary tree (Chapter 114).

**Exercise 112.30 (coding).** Remove from a string, again and again, `k` equal neighbouring letters. For `abbbaac` and `k = 3` first `bbb` goes, then `aaa` has come together and goes too, and `c` remains.

*Solution.* Store on the stack pairs (letter, how many of them in a row). A new letter raises the count of an equal top. When the count reaches `k`, the pair disappears, and the letters around it become neighbours by themselves.

```python
def remove_groups(text, k):
    groups = []
    for char in text:
        if groups and groups[-1][0] == char:
            groups[-1][1] += 1
        else:
            groups.append([char, 1])
        if groups[-1][1] == k:
            groups.pop()
    return "".join(char * count for char, count in groups)


def remove_groups_slow(text, k):
    for i in range(len(text) - k + 1):
        if len(set(text[i:i + k])) == 1:
            return remove_groups_slow(text[:i] + text[i + k:], k)
    return text


compare(remove_groups, remove_groups_slow,
        lambda: (random_text("ab", 12), rng.randint(2, 3)))
```

| `char` | `groups` before removing | what happens |
|---|---|---|
| `a` | `[['a', 1]]` | nothing |
| `b` | `[['a', 1], ['b', 1]]` | nothing |
| `b` | `[['a', 1], ['b', 2]]` | nothing |
| `b` | `[['a', 1], ['b', 3]]` | three equal: remove the group |
| `a` | `[['a', 2]]` | nothing |
| `a` | `[['a', 3]]` | three equal: remove the group |
| `c` | `[['c', 1]]` | nothing |

Each letter is handled once: $O(n)$ time and memory. The slow version starts again after every removal.

**Exercise 112.31 (coding).** For every contiguous block of a list take the largest minus the smallest element, and add these differences.

*Solution.* The sum of the differences is the sum of the maximums minus the sum of the minimums. "Sum of subarray minimums" gives the second. For the first, change all signs: the maximum of a block is minus the minimum of the negated block.

```python
def sum_of_ranges(nums):
    negated = [-value for value in nums]
    maximums = -sum_of_minimums_one_scan(negated)
    return maximums - sum_of_minimums_one_scan(nums)


def sum_of_ranges_slow(nums):
    spans = itertools.combinations(range(len(nums) + 1), 2)
    return sum(max(nums[i:j]) - min(nums[i:j]) for i, j in spans)


compare(sum_of_ranges, sum_of_ranges_slow, lambda: (random_list(-5, 5, 9),))
```

For `[3, 1, 2]`: the minimums add up to 9, as in the main text. For the negated list `[-3, -1, -2]`, `ending` is −3, then −1 + (−3) = −4 (the blocks `[-1]` and `[-3, -1]`), then −2 + … with the previous smaller element −3 at index 0: −2 · 2 + (−3) = −7. The sum is −14, so the maximums add up to 14, and the answer is 14 − 9 = 5. Check: the blocks `[3, 1]`, `[1, 2]` and `[3, 1, 2]` have the differences 2, 1 and 2. The time is $O(n)$.

**Exercise 112.32 (coding).** Numbers arrive one by one. After each, return the average of the last `size` numbers (or of all, if there are fewer). Use a fixed amount of memory.

*Solution.* Keep the last numbers in a ring and their sum in a variable. The place that is written next holds the number that leaves the window. At the beginning all places contain 0, so subtracting them does no harm.

```python
class MovingAverage:
    def __init__(self, size):
        self.places = [0] * size
        self.arrived = 0
        self.total = 0

    def next(self, value):
        place = self.arrived % len(self.places)
        self.total += value - self.places[place]
        self.places[place] = value
        self.arrived += 1
        return self.total / min(self.arrived, len(self.places))


for size in (1, 2, 5):
    average = MovingAverage(size)
    values = random_list(-9, 9, 30, shortest=30)
    for i, value in enumerate(values):
        window = values[max(0, i + 1 - size):i + 1]
        assert average.next(value) == sum(window) / len(window)
```

| `value` | `places` afterwards | `total` | divided by | average |
|---|---|---|---|---|
| 4 | `[4, 0, 0]` | 4 | 1 | 4 |
| 8 | `[4, 8, 0]` | 12 | 2 | 6 |
| 3 | `[4, 8, 3]` | 15 | 3 | 5 |
| 1 | `[1, 8, 3]` | 12 | 3 | 4 |

Each number costs $O(1)$. If the numbers are not integers, small rounding errors collect in `total` over a long time. Then compute the sum anew from the ring now and then, for example each time the ring has been filled once, which still costs $O(1)$ per number on average.

**Exercise 112.33 (coding).** Extend the LRU cache by an expiry time. `put(key, value, now, lifetime)` stores an entry that is valid before the time `now + lifetime`; `get(key, now)` returns −1 for an entry that is missing or expired. Times never decrease.

*Solution.* Store the time of expiry beside the value. Each operation first removes the entries that have expired. The question is what to do when the cache is full: an expired entry should go before a valid one. Finding it needs a second order, by time of expiry. A heap gives this order, with lazy deletion as in Question Q1: a pair in the heap counts only if it agrees with the entry that is stored now.

```python
class ExpiringCache:
    def __init__(self, capacity):
        self.capacity = capacity
        # key -> (value, time of expiry), least recently used first.
        self.entries = OrderedDict()
        self.expiries = []

    def _remove_expired(self, now):
        while self.expiries and self.expiries[0][0] <= now:
            expiry, key = heapq.heappop(self.expiries)
            if key in self.entries and self.entries[key][1] == expiry:
                del self.entries[key]

    def get(self, key, now):
        self._remove_expired(now)
        if key not in self.entries:
            return -1
        self.entries.move_to_end(key)
        return self.entries[key][0]

    def put(self, key, value, now, lifetime):
        self._remove_expired(now)
        self.entries[key] = (value, now + lifetime)
        self.entries.move_to_end(key)
        heapq.heappush(self.expiries, (now + lifetime, key))
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
```

With capacity 2:

| operation | returns | entries, least recently used first |
|---|---|---|
| `put(A, 1, 0, 5)` | — | A (value 1, until 5) |
| `put(B, 2, 1, 20)` | — | A (value 1, until 5), B (value 2, until 21) |
| `get(A, 4)` | 1 | B (value 2, until 21), A (value 1, until 5) |
| `put(C, 3, 6, 10)` | — | B (value 2, until 21), C (value 3, until 16) |
| `get(B, 7)` | 2 | C (value 3, until 16), B (value 2, until 21) |
| `get(A, 8)` | −1 | C (value 3, until 16), B (value 2, until 21) |

At time 6 the entry A has expired, although it was used most recently, so there is room for C, and B stays. A pure LRU cache would have removed B. Every pair enters and leaves the heap once, so the operations cost $O(\log m)$ amortized for $m$ pairs in the heap. If a key is written again and again, old pairs collect in the heap; when it becomes much larger than the cache, build it anew. If all lifetimes are equal, a queue replaces the heap, because entries then expire in the order in which they were written.

```python
class ExpiringCacheSlow:
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = []

    def _drop(self, now, key=None):
        self.entries = [e for e in self.entries if e[2] > now and e[0] != key]

    def get(self, key, now):
        found = [e for e in self.entries if e[0] == key and e[2] > now]
        self._drop(now, key)
        self.entries += found
        return found[0][1] if found else -1

    def put(self, key, value, now, lifetime):
        self._drop(now, key)
        self.entries.append((key, value, now + lifetime))
        if len(self.entries) > self.capacity:
            self.entries.pop(0)


for _ in range(200):
    fast_cache = ExpiringCache(3)
    slow_cache = ExpiringCacheSlow(3)
    now = 0
    for _ in range(50):
        now += rng.randint(0, 2)
        key = rng.choice("ABCDE")
        if rng.random() < 0.5:
            assert fast_cache.get(key, now) == slow_cache.get(key, now)
        else:
            entry = (key, rng.randint(0, 99), now, rng.randint(1, 8))
            fast_cache.put(*entry)
            slow_cache.put(*entry)
```

**Exercise 112.34 (coding).** Add the power operator `^` to `evaluate`. It binds more strongly than `*`, and it groups from the *right*: `2^3^2` means 2 to the power 9, which is 512.

*Solution.* Two things change. The rank of `^` is 3. And a waiting operator of equal rank must *not* be carried out if the operator groups from the right, because the later power belongs to the exponent. So for `^` the comparison is `>` and for the others `>=`.

```python
def evaluate_with_powers(text):
    rank = {**RANK, "^": 3}
    operations = {**OPERATIONS, "^": lambda a, b: a ** b}
    numbers = []
    waiting = []

    def carry_out_top():
        operation = operations[waiting.pop()]
        right = numbers.pop()
        left = numbers.pop()
        numbers.append(operation(left, right))

    def must_come_first(old, new):
        if new == "^":
            return rank[old] > rank[new]
        return rank[old] >= rank[new]

    for token in split_tokens(text):
        if isinstance(token, int):
            numbers.append(token)
        elif token == "(":
            waiting.append(token)
        elif token == ")":
            while waiting[-1] != "(":
                carry_out_top()
            waiting.pop()
        else:
            while waiting and must_come_first(waiting[-1], token):
                carry_out_top()
            waiting.append(token)
    while waiting:
        carry_out_top()
    return numbers[0]


assert evaluate_with_powers("2^3^2") == 512
assert evaluate_with_powers("2*3^2-1") == 17


def random_power_expression():
    small = [str(rng.randint(1, 3)) for _ in range(5)]
    operators = [rng.choice("+-*^") for _ in range(4)]
    # At most two powers, so that the numbers stay small.
    while operators.count("^") > 2:
        operators[operators.index("^")] = "+"
    return "".join(a + b for a, b in zip(small, operators + [""]))


compare(evaluate_with_powers, lambda text: eval(text.replace("^", "**")),
        lambda: (random_power_expression(),))
```

For `2*3^2-1`:

| token | what happens | `numbers` | `waiting` |
|---|---|---|---|
| `2` | number | `2` | empty |
| `*` | `*` waits | `2` | `*` |
| `3` | number | `2 3` | `*` |
| `^` | `^` waits | `2 3` | `* ^` |
| `2` | number | `2 3 2` | `* ^` |
| `-` | 3 ^ 2 = 9, then 2 · 9 = 18, then `-` waits | `18` | `-` |
| `1` | number | `18 1` | `-` |
| end | 18 − 1 = 17 | `17` | empty |

The time stays $O(n)$ steps, if we count one arithmetic operation as one step.

### Check the small calculations of this chapter

The text contains many small numbers that do not come from a table. The next block recomputes them, so that a wrong digit would stop it.

```python
def check_small_examples():
    # Lists.
    assert add_values(65, 997) == [2, 6, 0, 1]
    assert to_list(reverse_k_group(build([1, 2, 3, 4, 5]), 2)) == [2, 1, 4, 3, 5]
    walk = [0]
    for _ in range(6):
        walk.append([1, 3, 4, 2, 2][walk[-1]])
    assert walk == [0, 1, 3, 2, 4, 2, 4]
    walk = [19]
    while walk[-1] != 1:
        walk.append(digit_square_sum(walk[-1]))
    assert walk == [19, 82, 68, 100, 1]
    walk = [2]
    for _ in range(9):
        walk.append(digit_square_sum(walk[-1]))
    assert walk == [2, 4, 16, 37, 58, 89, 145, 42, 20, 4]
    assert digit_square_sum(9999) < 1000 and digit_square_sum(999) == 243
    # Expressions and strings.
    assert -7 // 2 == -4 and divide(-7, 2) == -3
    assert evaluate("14-3*2+9/2") == 12
    assert decode_string("2[a3[c]]") == "acccaccc"
    # Next smaller element, contributions and digits.
    assert sum_of_minimums([3, 1, 2]) == 9
    assert remove_k_digits("52934", 3) == "23"
    assert remove_k_digits("1002", 1) == "2"
    # Exercises 112.12 and 112.31.
    assert next_greater([2, 1, 2, 4, 3]) == [4, 2, 4, -1, -1]
    assert next_greater([2, 2, 3, 1]) == [3, 3, -1, -1]
    assert sum_of_ranges([3, 1, 2]) == 5
    assert sum_of_minimums([-3, -1, -2]) == -14
    # Exercise 112.10.
    stack = [1, 2]
    order = [stack.pop()]
    stack.append(3)
    order += [stack.pop(), stack.pop()]
    assert order == [2, 3, 1]
    # The table of Exercise 112.15.
    assert to_list(plus_one(build([1, 2, 9]))) == [1, 3, 0]
    assert to_list(plus_one(build([1, 9, 9]))) == [2, 0, 0]
    # Harmonic number and phases in the paging section.
    harmonic = sum(1 / i for i in range(1, 9))
    assert round(harmonic, 1) == 2.7 and round(2 * harmonic, 1) == 5.4
    phases = [[]]
    for page in [1, 2, 1, 3, 3, 2, 1]:
        if len(set(phases[-1]) | {page}) > 2:
            phases.append([])
        phases[-1].append(page)
    assert phases == [[1, 2, 1], [3, 3, 2], [1]]
    return "small examples confirmed"


print(check_small_examples())
```

## Fundamentals and follow-up

### Stacks and monotonic order

**Fundamentals.** Starting from an empty stack, push 3, push 7, pop once and push 4. What will the next pop return?

**Follow-up.** Find the next strictly greater element for every entry of $[2,2,3,1]$ using a left-to-right stack. Explain the comparison.

### Worked solutions

**Fundamentals.** It returns 4. The earlier pop removed 7 and left 3 below the newest item.

**Follow-up.** Keep on a stack the positions that still wait. The second 2 is not strictly greater than the first, so both wait. The 3 is greater than both: it removes them, and both answers are 3. The 1 removes nothing. No later value is greater than 3 or than the final 1. The answers are 3, 3, none, none. The comparison must be "strictly smaller than the new value". With "smaller or equal", the second 2 would become the answer of the first. Each position is pushed once and removed at most once.

## Further reading

Donald Knuth, *The Art of Computer Programming*, volume 2, section 3.1, exercise 6, describes Floyd's algorithm for finding a cycle. Thomas Cormen and others, *Introduction to Algorithms* (4th edition, 2022), chapter 10, treats the elementary data structures. Antti Laaksonen, *Competitive Programmer's Handbook* (2018, freely available), has a chapter on amortized analysis with the nearest smaller elements and the sliding window minimum. Chapter 64 of the machine-learning part connects the promises that data structures make to applications in machine learning. These books are cited from the earlier edition of this chapter and were not opened again.

**Course material.** [G03: Open Data Structures (pseudocode edition)](source:G03); [G04: Competitive Programmer's Handbook](source:G04).

**Papers.** Richard Brent, ["An improved Monte Carlo factorization algorithm"](https://maths-people.anu.edu.au/~brent/pub/pub051.html) (BIT, 1980), contains the second cycle finder. Edsger Dijkstra, ["Algol 60 translation"](https://ir.cwi.nl/pub/9251) (1961), is the source usually given for the shunting-yard algorithm; the library of the institute lists it as report MR 34/61, while other places cite MR 35. Dhruv Matani, Ketan Shah and Anirban Mitra, ["An O(1) algorithm for implementing the LFU cache eviction scheme"](https://arxiv.org/abs/2110.11602) (arXiv, 2021; the text is older). Michael Bender and Martin Farach-Colton, ["The LCA problem revisited"](https://link.springer.com/chapter/10.1007/10719839_9) (LATIN 2000). On paging: Daniel Sleator and Robert Tarjan, ["Amortized efficiency of list update and paging rules"](https://www.cs.cmu.edu/afs/cs/user/sleator/www/papers/Amortized-Efficiency.htm) (1985); Amos Fiat and others, ["Competitive paging algorithms"](https://arxiv.org/abs/cs/0205038) (1991); Lyle McGeoch and Daniel Sleator, ["A strongly competitive randomized paging algorithm"](https://www.cs.cmu.edu/~sleator/papers/opt-rand-paging.html) (1991). For these papers we read the abstract or a summary of it on 26 December 2026, not the complete text. László Belady's rule (1966) is cited from the earlier edition.

**Reported questions.** The marked questions follow entries on PracHub: [TikTok](https://prachub.com/coding-questions/design-lru-cache-with-o-1-operations) (LRU cache), [Meta](https://prachub.com/interview-questions/solve-tree-views-columns-and-calculator) (calculator), [Walmart Labs](https://prachub.com/coding-questions/compute-days-until-plants-stop-dying) (plants), [Snowflake](https://prachub.com/coding-questions/check-balanced-parentheses-with-multiple-bracket-types) (brackets), and a [guide to monotonic stacks](https://prachub.com/resources/monotonic-stack-interview-pattern) that names Pinduoduo, Palo Alto Networks and Tesla. The year, where one is given, is that of the last change of the page. We read summaries of these pages, and for Walmart Labs and Snowflake only the extract of a search. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
