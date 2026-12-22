# Linked lists, stacks, queues, deques, and monotonic structures

When you remove a node from a linked list, you need to keep a reference to the next node before changing the link. A queue gives a different promise: the element that arrived first leaves first. In both cases the hard part often appears at a boundary, such as an empty structure or two equal values.

We will trace those boundaries before relying on the code. Draw the nodes or list the queue contents after each operation, then use that trace to explain why the implementation can discard a reference or an entry without losing a future answer.

## Linked lists

A singly linked list is a chain of nodes. Each node holds a value and a reference to the next node, called `next`. In the last node, `next` is `None`. We hold the list by a reference to its first node, the **head**.

```python
# fragment
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next
```

The nodes may lie anywhere in memory, unlike the elements of an array. This has a disadvantage and an advantage. The disadvantage is that we cannot jump to a position. To reach the third node we must go through the first two, so access by position costs $O(n)$. The advantage is that nothing has to be shifted. If we already have a reference to a node, inserting a new node after it takes just two assignments, and so $O(1)$:

```python
# fragment
new_node.next = node.next     # first: the new node points to the rest of the list
node.next = new_node          # then: the old node points to the new node
```

The order of the two assignments matters, as the next example shows. And remember that the $O(1)$ holds only if the position is already known. Finding it still costs $O(n)$.

To delete a node, we must change the link of the node *before* it. In a singly linked list a node does not know the one before it. A **doubly linked list** adds a second reference, `prev`. A known node can then be removed in $O(1)$ by joining its two neighbours: `node.prev.next = node.next` and `node.next.prev = node.prev`. This is what an LRU cache needs, which comes later in this chapter.

Try it on `A -> B` with a new node `N` to be placed after `A`. In the right order, `N` first points to `B`, and then `A` points to `N`: the list is `A -> N -> B`. In the wrong order, `A` points to `N` first. The only reference to `B` was in `A.next`, and it has just been overwritten. The next line, `N.next = A.next`, now makes `N` point to itself. The list has become a loop, and a program that walks through it never stops. A simple rule prevents this: *first connect the new node to the old ones, then let the old ones point to it.*

**The same node, or an equal value?** Two different nodes can hold the same value. In the list 7, 7 there are two nodes and one value. If an algorithm asks "have I been at this node before?", it must compare the nodes themselves, with `a is b`, and not `a.val == b.val`. Otherwise it would report a cycle in the list 7, 7. A set of nodes works too, since Python compares objects by identity unless the class defines something else.

**Say what each reference means.** Before writing code, state in words what every reference stands for, and keep it true after each step. Such a statement is called an **invariant**. For reversing a list it could be: "`prev` is the first node of the part that is already reversed, and `curr` is the first node that is not yet processed."

This helps against the three usual mistakes. The rest of the list is lost because `next` was overwritten before it was saved. Two links are changed in the wrong order. Or the head changes, and the function returns the old one.

### Dummy nodes

The head is a special case, because no node stands before it. Deleting the head or inserting before it would need extra code. We avoid this by putting an artificial node in front, a **dummy** node. Now every real node has a node before it, and one piece of code handles all cases. The result is the list that begins at `dummy.next`. The dummy itself is not part of it. Use a dummy whenever the first node of the result may differ from the first node of the input, for example when removing, merging or partitioning.

```python
# fragment
def remove_value(head, val):
    dummy = ListNode(0, head)
    prev = dummy
    while prev.next:
        if prev.next.val == val:
            prev.next = prev.next.next      # delete; prev stays, to examine the new prev.next
        else:
            prev = prev.next                # keep; advance
    return dummy.next
```

Notice that `prev` moves forward only when the next node is *kept*. After a deletion, a new node stands behind `prev`, and it has not been examined yet. In the list 7, 7 with 7 to be removed, moving `prev` too early would skip the second 7.

### Reversal

Reversing a list is the most important operation here, because many harder problems use it. We keep two references. `prev` is the head of the reversed part and starts as `None`. `curr` is the first node not yet processed. Each step does four things in this order: save `curr.next`, let `curr` point back to `prev`, move `prev` to `curr`, and move `curr` to the saved node.

```python
# fragment
def reverse(head):
    prev, curr = None, head
    while curr:
        nxt = curr.next       # 1. save the rest
        curr.next = prev      # 2. reverse the pointer
        prev = curr           # 3. advance prev
        curr = nxt            # 4. advance curr
    return prev
```

Trace on `1 -> 2 -> 3`:

| step | `prev` (reversed part) | `curr` | remaining list |
|---|---|---|---|
| start | None | 1 | 1 -> 2 -> 3 |
| after node 1 | 1 -> None | 2 | 2 -> 3 |
| after node 2 | 2 -> 1 -> None | 3 | 3 |
| after node 3 | 3 -> 2 -> 1 -> None | None | (empty) |

If the second action came before the first, `curr.next` would be overwritten and node 2 would be lost.

There is also a recursive version. Suppose that everything behind the head is already reversed. For 1, 2, 3 this gives 3, 2, and node 1 still points to node 2, which is now the *last* node. So `head.next` is the node that must point to the head: set `head.next.next = head`, and then `head.next = None`, because the old head is now the end. This version is short, but it uses one function call per node, so $O(n)$ memory, and Python stops at about 1,000 nested calls. Use the loop unless recursion is asked for.

**Reversing a part of a list**, from position $m$ to position $n$. Put a dummy in front, and walk to the node before position $m$. Then repeat $n-m$ times: take the node behind the tail of the part and put it at the front of the part. This is called **head insertion**.

**Reversing in groups of $`k`$.** First check that $k$ nodes are left. If so, reverse them and join them to the end of the previous group. If fewer than $k$ nodes are left, leave them as they are.

Take the list 1, 2, 3, 4, 5 and reverse the positions 2 to 4. The node before the part is 1. The first node of the part, 2, will end up as its last one, so we call it the tail. We need $n-m=4-2=2$ moves.

| move | node taken from behind the tail | list afterwards |
|---|---|---|
| start | | 1, **2**, 3, 4, 5 |
| 1 | 3 goes directly after node 1 | 1, 3, **2**, 4, 5 |
| 2 | 4 goes directly after node 1 | 1, 4, 3, **2**, 5 |

The tail, printed in bold, never changes. It only moves back as other nodes are put in front of it. Each move is three assignments: the tail skips the moved node, the moved node points to the current first node of the part, and node 1 points to the moved node.

For groups of size $k=2$, the same list becomes 2, 1, 4, 3, 5. The last node stays alone. Counting $k$ nodes *before* reversing is important: if you find out in the middle of a group that nodes are missing, you have to reverse it back.

### Fast and slow pointers

Two pointers moving through the list at different speeds solve several problems in $O(1)$ space.

**Middle of the list.** `slow` moves one step at a time and `fast` two. When `fast` has reached the end, `slow` has gone half the way, so it is in the middle. If the number of nodes is even, there are two middle nodes. With the loop condition `while fast and fast.next`, and both starting at the head, we get the second. If `fast` starts one node later, we get the first.

With four nodes 1, 2, 3, 4, both pointers start at 1. After one round they are at 2 and 3. After the second, `slow` is at 3 and `fast` has gone past the end. The result is 3, the second middle. If `fast` starts at node 2, the loop runs only once and `slow` stops at 2. Merge sort needs this version. With two nodes, the first version returns the second node, the "first half" would be the whole list again, and the recursion would never end.

**Does the list contain a cycle?** Some node may point back to an earlier one, and then a walk never ends. We could store all visited nodes in a set, but this costs $O(n)$ memory. **Floyd's method** needs only two pointers.

Start both at the head. In each round, move `slow` by one node and `fast` by two. If `fast` reaches the end, there is no cycle. If the two stand at the same node *after* a move, there is one. (Before the first move they are both at the head, so do not compare then.) Without a cycle they can never meet, because after $t$ rounds `fast` is $t$ nodes ahead.

Why must they meet if there is a cycle? Let $a$ be the number of steps from the head to the first node of the cycle, and let $c$ be the number of nodes in the cycle. After $a$ rounds `slow` enters the cycle, and `fast` is already in it. Think of two runners on a circular track. `fast` is some distance behind `slow`, less than $c$. In every round it comes one step closer. It cannot jump over `slow`, because the distance shrinks by exactly 1. So it reaches `slow` in fewer than $c$ further rounds. The time is $O(a+c)$ and the extra memory $O(1)$.

**Where does the cycle begin?** Suppose that the pointers first meet after $t$ rounds. Then `slow` has made $t$ steps and `fast` $2t$. Both stand on the same node of the cycle. So the additional $2t-t=t$ steps of `fast` were complete laps, and

```math
t\ \text{is a multiple of}\ c.
```

This gives a simple method. Put one pointer back at the head, leave the other at the meeting node, and move both one step at a time. **They meet at the entry of the cycle.**

To see why, look at the moment after $a$ steps. The first pointer has gone from the head to the entry, by the definition of $a$. The second had already made $t$ steps before, and now $a$ more, so it stands where a walk of $a+t$ steps from the head ends. The first $a$ steps lead to the entry. The other $t$ steps are complete laps and lead back to the entry. So both are there.

They cannot meet earlier, because the first pointer is not yet in the cycle and the second is always in it. If the cycle begins at the head, then $a=0$, and both are at the entry at once.

For example, let node 5 point back to node 3 in the path $1\to2\to3\to4\to5$. The slow and fast pointers land on $(2,3)$, then $(3,5)$, then $(4,4)$. Reset one to node 1. The next pairs are $(2,5)$ and $(3,3)$. The list has $a=2$ and $c=3$, and the first meeting took $t=3$ slow steps.

**Follow-up.** The input is an array of $n+1$ integers in $1,\ldots,n$, and exactly one distinct value is repeated. You may neither mutate the array nor store a second array. How can you find the duplicate?

**Solution.** Read the array as a linked list. Each index is a node, and the number stored there is the index of the next node. Start at index 0. Take the array 1, 3, 4, 2, 2. The walk is 0, 1, 3, 2, 4, 2, 4, and so on. It runs into the cycle 2, 4.

There is always a cycle, because the array is finite and every value is a valid index. Index 0 is not in it, since no value is 0. So the entry of the cycle is reached from two different places: once from outside and once from inside the cycle. Two places of the array therefore contain the same value, which is the entry itself. In the example, 2 is stored at index 3 and at index 4. So the entry is the repeated number, and Floyd's method finds it.

**Deleting the $n$-th node from the end.** Assume $1\le n\le L$ for a list of length $L$. Start both pointers at a dummy node just before the head. Take $n+1$ steps with the fast pointer, then move both one step at a time until the fast pointer becomes $\mathtt{None}$. Treat the dummy as position zero and $\mathtt{None}$ as position $L+1$. The slow pointer is now at position $(L+1)-(n+1)=L-n$. The node to remove is at position $L-n+1$, so bypass it by writing `slow.next = slow.next.next`. For $n=L$, the slow pointer stays at the dummy and the same assignment removes the head.

### Merging and sorting

**Merging two sorted lists.** Use a dummy and a reference `tail` to the last node of the result. Compare the two heads, attach the smaller to `tail`, and move on. When one list is empty, attach the rest of the other. No new nodes are needed, since only links change.

This makes **merge sort** a good method for lists. Find the middle, cut the list there, sort both halves in the same way, and merge them. The time is $O(n\log n)$. The recursion needs $O(\log n)$ memory.

Merge 1, 4 and 2, 3, 6. The tail starts at the dummy. Compare 1 and 2, attach 1. Compare 4 and 2, attach 2. Compare 4 and 3, attach 3. Compare 4 and 6, attach 4. The first list is empty, and the rest of the second one, the node 6, is attached with a *single* assignment, however long it is. After each step, everything up to the tail is sorted and at most as large as everything that remains.

**Palindrome check.** Does the list read the same in both directions? Find the middle, reverse the second half, and compare the halves node by node. This needs only $O(1)$ extra memory. Reverse the second half again before you return, so that the caller gets the list back unchanged.

**Intersection of two lists.** Two lists may join at some node and share everything after it. Find this node. Let one pointer walk through each list. A pointer that reaches the end continues at the head of the *other* list. They meet at the first shared node. If there is none, both become `None` at the same time.

Suppose the first list is 1, 2, 8, 9 and the second is 5, 8, 9, and that they share the nodes 8 and 9. The first pointer visits 1, 2, 8, 9, then 5, 8. The second visits 5, 8, 9, then 1, 2, 8. Both are at the shared node 8 after five moves. The reason is a sum that does not depend on the order: private part, shared part, other private part is $2+2+1$ for one pointer and $1+2+2$ for the other. Remember to compare nodes and not values. A list may contain another 8 that is not shared.

**Copying a list with random pointers.** Each node has a second reference, `random`, to any node of the list or to `None`. We want an independent copy. The difficulty is that a `random` reference may lead to a node that has not been copied yet. So work in two passes. First create a copy of every node, and store in a dictionary which copy belongs to which original. Then set `next` and `random` of each copy by looking up the copies of the original's targets.

Without a dictionary, put each copy directly behind its original: A, A', B, B'. The copy of any node is then the node after it. So `random` of a copy is the node behind the original's `random`. At the end, separate the two lists.

## LRU cache

A cache keeps a limited number of entries. When it is full and a new entry comes, one must go. The **least recently used** (LRU) rule removes the entry that has not been used for the longest time. The task is to support `get(key)` and `put(key, value)` in $O(1)$.

One structure is not enough. A dictionary finds a key quickly but does not know which entry was used last. A linked list in the order of use knows the order, but searching in it is slow. So combine them. The dictionary leads from each key to its *node* in a doubly linked list. The most recently used entry is at the front.

For `get`, find the node with the dictionary, take it out of the list, and put it at the front. For `put`, change the value or create a new node, and put it at the front. If there are now too many entries, remove the node at the end. The list must be doubly linked, because a node in the middle must be removed without searching for the one before it. Dummy nodes at both ends avoid special cases.

Python's `OrderedDict` can do the same with `move_to_end` and `popitem(last=False)`, but interviewers usually want to see the structure itself. The program below writes it out. A related task is the LFU cache, which removes the entry with the fewest uses. It keeps one such list for every number of uses and remembers the smallest number.

```python
class SmallLRU:
    def __init__(self, capacity):
        self.capacity, self.nodes = capacity, {}
        self.front, self.back = [None] * 4, [None] * 4      # a node is [key, value, prev, next]
        self.front[3], self.back[2] = self.back, self.front

    def _unlink(self, node):
        node[2][3], node[3][2] = node[3], node[2]           # join the two neighbours

    def _to_front(self, node):
        after = self.front[3]
        node[2], node[3] = self.front, after
        self.front[3] = after[2] = node

    def get(self, key):
        if key not in self.nodes:
            return None
        node = self.nodes[key]
        self._unlink(node); self._to_front(node)            # reading counts as a use
        return node[1]

    def put(self, key, value):
        if key in self.nodes:
            node = self.nodes[key]; node[1] = value
            self._unlink(node)
        else:
            if len(self.nodes) == self.capacity:
                oldest = self.back[2]
                self._unlink(oldest); del self.nodes[oldest[0]]
            node = self.nodes[key] = [key, value, None, None]
        self._to_front(node)

cache = SmallLRU(2)
cache.put('A', 1); cache.put('B', 2)
print(cache.get('A'))                                       # 1, and A is now the most recent
cache.put('C', 3)
print(cache.get('B'), cache.get('A'))                       # None 1
```

Follow a cache with capacity 2. The most recently used key is written on the left.

| operation | order afterwards | remark |
|---|---|---|
| put A | A | |
| put B | B, A | |
| get A | A, B | a read also counts as a use |
| put C | C, A | B was the oldest and is removed |
| get B | C, A | not found, the order does not change |

Without the read in the third row, A would have been removed instead of B. Forgetting to move a key on `get` is the most common mistake. The second most common concerns the node's content. When the oldest node is removed from the list, its key must also be deleted from the dictionary. We reach this node through the list, not through the dictionary, so the node must store its *key* as well as its value. The complete code is in the laboratory below.

## Stacks

A stack is a last-in, first-out collection: `push` adds on top, `pop` removes from the top, both $O(1)$ (a Python list's `append` and `pop`). Stacks appear whenever **the most recently opened, unresolved item must be handled first**: matching brackets, nested expressions, function calls (the call stack), undo, depth-first search, backtracking, and parsing.

**Valid parentheses.** Push each opening bracket; on a closing bracket, the stack's top must be the matching opening bracket, which is popped. At the end the stack must be empty. The invariant: the stack holds the unmatched opening brackets in the order they were opened.

Two inputs show why each part of the rule is needed. For `{[]}` the stack is `{`, then `{[`, then `{`, then empty, so the string is valid. For `([)]` the stack after two characters is `([`. The next character is `)`, but the top is `[`, so the string is invalid at once, although it contains the right number of every bracket. There are three ways to fail: the wrong bracket is on top, the stack is empty when a closing bracket arrives, as in `)(`, or something remains at the end, as in `((`. Many first attempts forget one of the last two.

**Min stack.** Support `getMin` in $O(1)$ by storing, with each element, the minimum of the stack up to and including it (or a second stack of minima).

Push 5, 3 and 4. The stored minima are 5, 3, 3. After popping 4 the minimum is still 3, and after popping 3 it is 5 again. One variable for the minimum would not be enough: when 3 leaves, we would have to search for the next smallest value. Storing the minimum beside each element works because of the order of a stack. The elements below a given one cannot change while it is there.

**Queues from stacks and stacks from queues.** A queue from two stacks has $O(1)$ amortized operations (Chapter 108). A stack from one queue rotates the queue after each push so that the newest element is at the front: $O(n)$ per push.

**Evaluating an expression.** The same task appears in interviews in three forms of different difficulty. In all of them, ask how division is rounded. Many problem statements cut off the part after the point, so that $-7/2$ gives $-3$. Python's `-7 // 2` gives $-4$. Use `int(a / b)` for numbers of moderate size (Chapter 106).

Let us take the three forms one at a time.

*Reverse Polish notation* writes an operator after its two numbers. The expression `2 3 4 * +` means $2+3\cdot4$. Push 2, 3 and 4. The operator `*` takes the top two numbers and pushes 12. The operator `+` takes 2 and 12 and pushes 14. The first number popped is the *right* operand. This does not matter for addition, but for `8 3 -` it decides between 5 and $-5$.

*Only `+`, `-` and parentheses.* Keep a running result and the sign of the next number. For $8-(3-1)$, the result is 8 and the sign is minus when the parenthesis opens. Save both on the stack and start again from 0. Inside, the result becomes $3-1=2$. When the parenthesis closes, combine: $8+(-1)\cdot2=6$.

*All four operators.* The difficulty is that `*` must be done before a `+` that was read earlier. The **shunting-yard** algorithm lets operators wait on a stack. Before a new operator is added, all waiting operators that bind at least as strongly are carried out. For $2+3\cdot4-5$, the operators `+` and `*` wait while 2, 3 and 4 are read. When `-` arrives, `*` is stronger, so $3\cdot4=12$ is computed. Then `+` binds equally strongly and stands further left, so $2+12=14$ is computed. Finally $14-5=9$.

```python
def shunting_yard(s):
    rank = {"+": 1, "-": 1, "*": 2, "/": 2}
    numbers, waiting, i = [], [], 0
    def apply():
        op, b, a = waiting.pop(), numbers.pop(), numbers.pop()       # b was read last
        if op == "+": numbers.append(a + b)
        elif op == "-": numbers.append(a - b)
        elif op == "*": numbers.append(a * b)
        else:
            q = abs(a) // abs(b)                                      # truncate towards zero, exactly
            numbers.append(q if (a < 0) == (b < 0) else -q)
    while i < len(s):
        if s[i].isdigit():
            j = i
            while j < len(s) and s[j].isdigit(): j += 1
            numbers.append(int(s[i:j])); i = j; continue
        if s[i] == "(": waiting.append("(")
        elif s[i] == ")":
            while waiting[-1] != "(": apply()
            waiting.pop()                                             # discard the opening one
        elif s[i] in rank:
            while waiting and waiting[-1] != "(" and rank[waiting[-1]] >= rank[s[i]]: apply()
            waiting.append(s[i])
        i += 1
    while waiting: apply()
    return numbers[0]

assert shunting_yard("2+3*4-5") == 9
assert shunting_yard("8-(3-1)") == 6 and shunting_yard("8-3-1") == 4
assert shunting_yard("2*(3+4)") == 14 and shunting_yard("(0-7)/2") == -3
```

The comparison is `>=` and not `>`. With `>`, the expression $8-3-1$ would be computed as $8-(3-1)=6$. This version assumes a correct expression without a minus sign in front of a number. In an interview, ask whether such signs can occur before you start.

**Decode string** (`3[a2[c]]` becomes `accaccacc`): on `[`, push the current string and repeat count and start fresh; on `]`, pop and combine. **Simplify a Unix path**: split on `/`, push directory names, pop on `..`, ignore `.` and empty parts. **Asteroid collision**: a stack of surviving asteroids, where a left-moving asteroid destroys right-moving ones on top of the stack while it is larger.

For `3[a2[c]]`, the program holds a current string and a number. After `3[` it has saved the pair (empty, 3) and starts with an empty string. It reads `a`. After `2[` it has also saved (`a`, 2) and starts again. It reads `c`. The first `]` restores (`a`, 2) and gives `a` + `cc` = `acc`. The second restores (empty, 3) and gives `accaccacc`. A number may have several digits, so multiply the old number by 10 before adding a digit.

For the path `/a/./b/../c`, the parts are `a`, `.`, `b`, `..`, `c`. The stack is a, then a and b, then a, then a and c, so the result is `/a/c`. A `..` at the top directory does nothing.

## Queues and deques

A queue is first-in, first-out; in Python use `collections.deque` (`append`, `popleft`), never `list.pop(0)` (Chapter 106). Queues schedule work in arrival order: breadth-first search (Chapter 116), level-order traversal (Chapter 114), producer–consumer pipelines, round-robin scheduling, and simulations. A deque supports both ends in $O(1)$ and is the structure for monotonic windows below and for 0–1 BFS (Chapter 116).

### Practice with a stack built from one queue

A stack removes the newest item first. A queue removes the oldest. To make the queue provide stack order, maintain the newest item at its front. On push, append the new item at the back and rotate each old item from the front to the back exactly once. Pop then removes the front.

```python
from collections import deque


class StackFromQueue:
    def __init__(self):
        self.items = deque()

    def push(self, value):
        old_size = len(self.items)
        self.items.append(value)
        for _ in range(old_size):
            self.items.append(self.items.popleft())

    def pop(self):
        return self.items.popleft()


stack_from_queue = StackFromQueue()
for value in (1, 2, 1):
    stack_from_queue.push(value)
assert [stack_from_queue.pop() for _ in range(3)] == [1, 2, 1]
try:
    stack_from_queue.pop()
except IndexError:
    pass
else:
    raise AssertionError("an empty pop should fail")
```

After rotating the old items, their relative order is preserved and the new item is in front, so the invariant holds by induction over pushes and pops. Push takes $O(n)$ time for $n$ old items. Pop takes $O(1)$. The code uses only tail insertion and head removal from the deque.

## Two small designs: a cursor and a ring buffer

**A text editor with a cursor.** We want to type at a cursor, delete to its left, and move it. With one long string, each insertion in the middle moves all characters after it. Two stacks avoid this. The left stack holds the text before the cursor, with the nearest character on top. The right stack holds the text after it, again with the nearest character on top. Moving the cursor by one place moves one character from one stack to the other. Typing pushes to the left stack, and deleting pops from it.

```python
class CursorText:
    def __init__(self): self.left, self.right = [], []
    def type(self, text): self.left.extend(text)
    def delete(self, k):
        for _ in range(min(k, len(self.left))): self.left.pop()
    def move(self, k):                               # negative k moves to the left
        source, target = (self.left, self.right) if k < 0 else (self.right, self.left)
        for _ in range(min(abs(k), len(source))): target.append(source.pop())
    def text(self): return "".join(self.left) + "|" + "".join(reversed(self.right))

t = CursorText()
t.type("model"); t.move(-2); t.type("r")
assert t.text() == "modr|el"
t.delete(2); t.move(9)
assert t.text() == "moel|"
```

Every operation costs time in proportion to the characters it types, deletes or passes, whatever the length of the document. The *back* and *forward* buttons of a browser are the same structure with pages instead of characters. There is one extra rule: visiting a new page empties the forward stack.

**A ring buffer.** A queue of limited size can live in a fixed array. Keep the index of the oldest element and the number of elements. The next free place is `(start + size) % capacity`, where the remainder makes the index continue at 0 after the end of the array.

Take a capacity of 3. After adding A, B and C the array is A, B, C with start 0. Removing A moves the start to 1. Adding D writes to place $(1+2)\bmod3=0$. The array now reads D, B, C, while the queue in order is B, C, D. Nothing was shifted.

```python
class RingBuffer:
    def __init__(self, capacity): self.a, self.start, self.size = [None] * capacity, 0, 0
    def push(self, x):
        if self.size == len(self.a): raise OverflowError("full")
        self.a[(self.start + self.size) % len(self.a)] = x; self.size += 1
    def pop(self):
        if not self.size: raise IndexError("empty")
        x = self.a[self.start]; self.a[self.start] = None
        self.start = (self.start + 1) % len(self.a); self.size -= 1
        return x

q = RingBuffer(3)
for x in "ABC": q.push(x)
assert q.pop() == "A"
q.push("D")
assert q.a == ["D", "B", "C"] and [q.pop() for _ in range(3)] == ["B", "C", "D"]
```

Storing the size avoids a known trap. If only the start and end indices are kept, they are equal both when the buffer is empty and when it is full. The other usual solution leaves one place unused. Ask what should happen when the buffer is full. A logger may overwrite the oldest entry, a job queue must not.

## Which structure does the problem need?

| what the problem asks | structure | reason |
|---|---|---|
| the item opened last must be closed first | stack | nesting |
| items are served in order of arrival | queue | fairness, or distance in breadth-first search |
| for every element, the nearest larger or smaller one | monotonic stack | useless candidates are removed from the end |
| the largest or smallest in a moving window | monotonic deque | candidates also become too old, at the front |
| the best of all remaining items | heap (Chapter 115) | no position, only a priority |
| remove a known item from the middle | doubly linked list with a dictionary | constant-time removal and search |

The step from a stack to a monotonic stack is a question about the items that are waiting: *can a new item make an old one useless for ever?* If yes, remove the old one at once. The step from a monotonic stack to a deque is a second question: *can an item become too old?* If yes, items also leave at the other end.

## Monotonic stacks

For each number in an array, we often want the **next greater element**: the first larger number to its right. Comparing each number with everything behind it takes $O(n^2)$. A stack does it in $O(n)$.

The idea is to keep a list of numbers that are *still waiting* for their answer. When a new number $x$ arrives, it is the answer for all waiting numbers smaller than $x$. They leave the list. Then $x$ starts waiting too. What is left is always sorted, with the smallest number on top, because every smaller number was removed before $x$ was put there. A stack that is kept sorted in this way is called a **monotonic stack**.

```python
# fragment
def next_greater(nums):
    result = [-1] * len(nums)
    stack = []                       # indices whose next greater element is not yet known; values decreasing
    for i, x in enumerate(nums):
        while stack and nums[stack[-1]] < x:
            result[stack.pop()] = x  # x is the first greater element to the right of the popped index
        stack.append(i)
    return result
```

**Why is the answer right?** Suppose that $x$ removes the number at index $j$. All numbers between $j$ and $x$ were not larger than the number at $j$, since a larger one would have removed it before. So $x$ is the first larger one. The answer of $j$ is final, and $j$ is not needed any more.

**Why is it fast?** There is a loop inside a loop, but every index is put on the stack once and removed at most once. So the total number of steps is at most $2n$.

Here is the trace for the values 4, 2, 3, 1, 5. For readability the stack shows values, while the program stores their indices.

| new value | removed, with answer | stack afterwards |
|---|---|---|
| 4 | | 4 |
| 2 | | 4, 2 |
| 3 | 2 gets the answer 3 | 4, 3 |
| 1 | | 4, 3, 1 |
| 5 | 1, 3 and 4 get the answer 5 | 5 |

The answers in the original order are 5, 3, 5, 5 and none. The stack is a waiting room. Everyone in it is waiting for somebody larger. The smallest one stands nearest to the door, so a newcomer has to look only at that one: if the newcomer is not larger than the smallest, it is not larger than anybody.

**Variants.** For the next *smaller* element, reverse the comparison: remove the waiting numbers that are larger than the new one. For the *previous* greater element, read the answer in the other direction: after the smaller-or-equal numbers have been removed, the top of the stack is the nearest greater one on the left.

**Equal values** need care. Take the array 2, 2, 3. If we remove only numbers *strictly smaller* than the new one, the first 2 waits until 3 arrives, and both 2s get the answer 3. This is right for "strictly greater". If we also remove *equal* numbers, the second 2 becomes the answer of the first, which is right for "greater or equal". So decide first what the problem wants, and test with equal numbers. A mistake here does not show if all numbers are different.

Several known problems are the same search. **Daily temperatures** asks how many days one must wait for a warmer day: this is the next greater element, with the distance $i-j$ as the answer. **Circular next greater** lets the search continue at the beginning of the array: go through the array twice. **Stock span** asks for how many days in a row, up to today, the price was not above today's: the previous greater element marks the day before the first of them.

**Largest rectangle in a histogram.** Bars of width 1 stand side by side. Find the largest rectangle that fits inside them. The best rectangle is as high as one of the bars, since otherwise it could be made higher. So for each bar, ask how far a rectangle of its height can extend. It extends to the left and to the right until the first lower bar. If those stand at the indices $l$ and $r$, the bars strictly between them are covered, and the width is

```math
r-l-1.
```

A stack finds both ends. Keep the indices of bars in increasing height. When a lower bar arrives at index $i$, remove all higher bars. For each removed bar, the right end is $r=i$. The left end $l$ is the index that is now on top of the stack: it belongs to a bar that is not higher, and all bars between were higher and have been removed. If the stack is empty, there is no lower bar on the left, and the width is $i$. An additional bar of height 0 at the end removes everything that is left. The time is $O(n)$. If two bars are equally high, one of them gets a width that is too small, but the other gets the right one, so the maximum is correct.

**The largest rectangle of ones in a matrix** uses this for every row. The height of a bar is the number of ones in the column, counted upwards from the row. For $m$ rows and $n$ columns, the time is $O(mn)$.

Work through the heights 3, 5, 4, 2, with indices 0 to 3 and the additional bar of height 0 at index 4.

| index, height | bar removed | stack top after removal | width | area |
|---|---|---|---|---|
| 0, 3 | | | | |
| 1, 5 | | | | |
| 2, 4 | height 5 | index 0 | $2-0-1=1$ | 5 |
| 3, 2 | height 4 | index 0 | $3-0-1=2$ | 8 |
| 3, 2 | height 3 | none | 3 | 9 |
| 4, 0 | height 2 | none | 4 | 8 |

The answer is 9, the first three bars at height 3. Look at the fourth row. The removed bar has height 4 and stands at index 2, but its rectangle has width 2, because the bar of height 5 at index 1 is also high enough. That bar left the stack earlier, and the only trace of it is the *gap* between index 0 and index 2. This is why the width uses the new top of the stack and not the index of the removed bar. The bars strictly between the lower neighbours at indices 0 and 3 are the bars 1 and 2, and $3-0-1=2$ counts them.

**Trapping rain water.** The water above index $i$ is $`\min(\text{maxLeft}_i,\text{maxRight}_i)-h_i`$ (if positive). Three solutions: prefix and suffix maxima arrays ($O(n)$ time and space); a monotonic stack that fills water layer by layer between a bar and the previous higher bar; and two pointers in $O(1)$ space. The two-pointer version moves the side with the smaller running maximum: if `left_max <= right_max`, the water at `left` is determined by `left_max`, because the true right maximum for `left` is at least `right_max`, which is at least `left_max`; so the left side's answer is final, and `left` advances.

Take the heights 4, 1, 3, 0, 2. Above index 1, the highest bar to the left is 4 and to the right 3, so the water rises to 3 and its depth is $3-1=2$. Above index 3 the two maxima are 4 and 2, and the depth is $2-0=2$. The total is 4.

The two-pointer version starts with `left` at height 4 and `right` at height 2. The right side has the smaller maximum, so its water can be decided now. There is certainly a bar of height 4 on the left, and what lies between does not matter, because the smaller side limits the level. Moving inwards from the right, the running maximum is 2, 2, 3, 3, and the depths are 0, 2, 0, 2. The sum is again 4, without any extra array.

**Sum of subarray minimums.** Take the smallest element of every contiguous subarray and add them all. There are about $n^2/2$ subarrays, so we do not want to list them. Turn the question round: *for how many subarrays is the element $`a_i`$ the minimum?*

Such a subarray must contain $i$ and must not contain a smaller element. Let $L_i$ be the distance from $i$ to the previous smaller element, and $R_i$ the distance to the next smaller one. If there is none, count to just outside the array. The subarray can begin at $L_i$ places and end at $R_i$ places, and each start can be combined with each end. The total is therefore

```math
\sum_{i}a_i\,L_i\,R_i.
```

If the same minimum occurs twice in a subarray, it must be counted only once. So stop at a strictly smaller element on one side, and at a smaller *or equal* one on the other. Two passes with a stack find all distances in $O(n)$. Counting how often each element contributes, instead of going through all subarrays, helps in many problems.

For 3, 1, 2 there are six subarrays. Their minima are 3, 1, 2 for the single elements, 1 and 1 for the pairs, and 1 for the whole array. The sum is 9. Now count from the other side. The value 1 may start at index 0 or 1, two choices, and end at index 1 or 2, two choices. It is the minimum of $2\cdot2=4$ subarrays and contributes 4. The values 3 and 2 are the minimum only of themselves. The sum is $3+4+2=9$.

With the equal values 2, 2, the subarray that contains both must be given to exactly one of them. The rule above lets the *second* one extend to the left over the first, since only a strictly smaller value stops it. The counts are 1 and 2, and the sum is $2\cdot1+2\cdot2=6$, the correct result for minima 2, 2, 2. With strict comparisons on both sides, the pair would be counted twice and the result would be 8.

**Remove $`k`$ digits to make the smallest number.** Read the digits from left to right and keep them on a stack. While the last kept digit is larger than the new one and removals are left, remove it. If removals are left at the end, remove digits from the end.

Take 5293 and $k=2$. Read 5. Read 2: it is smaller, so remove 5. Read 9. Read 3: it is smaller than 9, so remove 9. The result is 23. Removing a digit that is followed by a smaller one always helps, because the first position at which two numbers of equal length differ decides which is smaller. Two special cases are easy to forget. If the digits never fall, as in 1234, nothing is removed during the scan, and the last $k$ digits must be cut off at the end. And zeros at the front must be dropped: 1002 with $k=1$ gives 002, which is 2.

### The same histogram with start positions

There is another way to write the histogram algorithm, which avoids the width formula. Store on the stack each height together with the place where a rectangle of this height could *begin*. When a lower bar arrives, remove the higher ones and compute their areas, up to but not including the new bar. The new bar takes over the start of the last one removed, because all bars since then were at least as high as the new one. If a bar of equal height is already on the stack, keep the earlier start. A bar of height 0 at the end closes all rectangles that are still open.

```python
def histogram_start_positions(heights):
    stack = []
    best = 0
    for right in range(len(heights) + 1):
        height = heights[right] if right < len(heights) else 0
        start = right
        while stack and stack[-1][1] > height:
            start, taller = stack.pop()
            best = max(best, taller * (right - start))
        if not stack or stack[-1][1] < height:
            stack.append((start, height))
    return best

def histogram_reference(heights):
    return max(
        (min(heights[i:j]) * (j - i)
         for i in range(len(heights)) for j in range(i + 1, len(heights) + 1)),
        default=0,
    )

for heights in ([], [0], [2, 2, 2], [2, 1, 5, 6, 2, 3], [3, 2, 1], [1, 2, 3]):
    assert histogram_start_positions(heights) == histogram_reference(heights)
```

For heights 2, 4 and 3, the third bar ends the width-one rectangle of height 4. That pop gives height 3 a start at position 1, so it can later span bars 4 and 3 for area 6. The earliest bar of height 2 can span all three bars, also giving area 6. Heights are nonnegative. Every entry is pushed and popped at most once, which gives linear time and linear worst-case stack space.

### Find the nearest strictly smaller neighbour on both sides

**Interview prompt.** For every position, return the indices of the nearest strictly smaller element to the left and right. Use `None` when a side has no such element. In $[3,1,1,2]$, the second 1 is the left answer for 2, and the first 1 is the right answer for 3. Neither 1 is strictly smaller than the other.

**Worked answer.** For the left answers, go from left to right with a stack of indices. At index $i$, remove every index from the top whose value is greater than or equal to the new value. What is now on top is the nearest smaller element to the left. Read the answer, and only then put $i$ on the stack.

Why may the removed indices be forgotten? Let $j$ be one of them. Its value is not smaller than the value at $i$, and $i$ is closer to everything that comes later. So whenever $j$ would be a possible answer later on, $i$ is a better one. This is true for equal values too.

Run the same rule right to left to get the right answers. This exercise asks for strict inequality on both sides. A separate problem that counts subarrays by assigning their minimum to exactly one index may instead give one side a non-strict comparison to resolve equal minima.

```python
def nearest_strictly_smaller(values):
    def scan(indices):
        answer = [None] * len(values)
        stack = []
        for i in indices:
            while stack and values[stack[-1]] >= values[i]:
                stack.pop()
            if stack:
                answer[i] = stack[-1]
            stack.append(i)
        return answer

    return scan(range(len(values))), scan(range(len(values) - 1, -1, -1))

assert nearest_strictly_smaller([3, 1, 1, 2]) == (
    [None, None, None, 2], [1, None, None, None]
)
assert nearest_strictly_smaller([2, 2]) == ([None, None], [None, None])
assert nearest_strictly_smaller([]) == ([], [])
```

Each index is pushed once and popped at most once in each pass, so both scans together take $O(n)$ time. The arrays and the stack use $O(n)$ space.

## Monotonic deques

**Sliding window maximum.** A window of $k$ elements moves over an array. Report its maximum at every position. Computing each maximum anew costs $O(nk)$, and a heap $O(n\log n)$.

As with the monotonic stack, we keep only elements that can still matter. Suppose that a new element is at least as large as an older one. The older one also leaves the window earlier, so it can never be the maximum again. Remove it. The remaining candidates are in decreasing order, and the first is the maximum.

The difference from a stack is that candidates also become too old. So we need a structure with access to both ends, a **deque**. At the back, remove the candidates that are not larger than the new element, and add the new one. At the front, remove the first candidate if it has left the window. Store indices and not values, since the index shows when a candidate is too old. Each index enters and leaves once, so the time is $O(n)$.

**Shortest subarray with sum at least $k$, with negative numbers.** With prefix sums $P$, we need for each $j$ the largest $i< j$ with $P_j-P_i\ge k$. Keep a deque of indices with increasing prefix sums: pop from the front while $P_j-P_{\text{front}}\ge k$ (recording lengths; such an `i` will never give a shorter subarray for a later `j`); pop from the back while $P_{\text{back}}\ge P_j$ (a later, smaller prefix sum is a better start for all future `j`). $O(n)$. This is the problem where the sliding window of Chapter 111 fails because of negative values.

Let the array be 4, $-3$, 2, 3 and let $k=5$. The prefix sums are $P=0,4,1,3,6$, for the indices 0 to 4. A subarray from $i$ to $j$ has the sum $P_j-P_i$.

| $j$ | $P_j$ | removed at the back | removed at the front | deque of indices |
|---|---|---|---|---|
| 0 | 0 | | | 0 |
| 1 | 4 | | | 0, 1 |
| 2 | 1 | 1, because $4\ge1$ | | 0, 2 |
| 3 | 3 | | | 0, 2, 3 |
| 4 | 6 | | 0 (length 4), then 2 (length 2) | 3, 4 |

The answer is 2, the last two elements with the sum 5. Why was index 1 useless after index 2 arrived? For any later end $j$, starting at 2 gives a sum that is larger by 3 and a subarray that is shorter by 1. It is better in both respects. And why may index 0 leave after it has been used with $j=4$? Any later end would only give a longer subarray from the same start.

**In dynamic programming**, the best result at position $i$ is sometimes computed from the largest result among the $k$ positions before it. This is a sliding window maximum over the results themselves. The same deque reduces the time from $O(nk)$ to $O(n)$. An example is the problem *constrained subsequence sum* (Chapter 120).

### Follow equal maxima past the edge of a window

Find the maximum in each length-three window of $[4,4,1,2,0]$. Keep a deque, a queue that allows removal from either end. Store indices in increasing order and keep their values decreasing from front to back. If a new value equals an older value, keep the newer one. It can supply the same maximum for as long as the older one could and stays in the window longer.

After reading index 0 the deque holds $[0]$. At index 1 the second 4 removes the first 4 from the back, leaving $[1]$. At index 2 the value 1 joins, giving $[1,2]$, so the maximum is 4. At index 3, the value 2 removes index 2, leaving $[1,3]$, and the next maximum remains 4. At index 4, the window begins at index 2, so index 1 expires from the front. Index 4 then joins to make $[3,4]$, and the next maximum is 2. The outputs are $[4,4,2]$.

```python
from collections import deque

def maxima_with_indices(values, size):
    if not 1 <= size <= len(values):
        raise ValueError("window size must fit the input")
    candidates = deque()
    maxima = []
    for end, value in enumerate(values):
        while candidates and candidates[0] <= end - size:
            candidates.popleft()
        while candidates and values[candidates[-1]] <= value:
            candidates.pop()
        candidates.append(end)
        if end + 1 >= size:
            maxima.append(values[candidates[0]])
    return maxima

assert maxima_with_indices([4, 4, 1, 2, 0], 3) == [4, 4, 2]
assert maxima_with_indices([3, 3], 1) == [3, 3]
assert maxima_with_indices([3, 3], 2) == [3]
```

Each index enters once and leaves at most once, even though a single arrival can remove several candidates. This bounds total deque operations by a constant times the input length. At most one window's indices are present at a time.

## Theory of pointer and stack structures

Good interviewers often ask one question more. How many steps does cycle detection need, and can it be cheaper? Why do so many problems yield to a monotonic stack? How can we keep the total of a queue if the operation cannot be undone? And how good is LRU? This section answers them.

### Cycle detection: how many steps, and Brent's improvement

Cycle detection does not need a list. It works for every sequence in which each element is computed from the one before: $x_1=f(x_0)$, $x_2=f(x_1)$, and so on. If there are only finitely many possible values, the sequence must repeat at some point. Then it looks like the Greek letter $\rho$: a tail of $\mu$ elements that leads into a cycle of $\lambda$ elements. In the section on Floyd's method these numbers were called $a$ and $c$. Now we count how often $f$ is evaluated.

By the argument given there, the pointers meet after at most $\mu+\lambda$ rounds. A round evaluates $f$ three times, once for `slow` and twice for `fast`. This makes at most $3(\mu+\lambda)$ evaluations. Finding the entry moves two pointers by $\mu$ steps, which costs $2\mu$ more. Walking once round the cycle to find its length costs $\lambda$ more.

**Brent's algorithm** (1980) moves only one pointer, the hare. The tortoise waits. The hare moves step by step, and after each step we check whether it is back at the tortoise. If this does not happen for a while, the tortoise jumps to the hare's place, and we wait *twice as long* as before. So the waiting times are 1, 2, 4, 8, and so on.

This must succeed. After enough jumps, two things are true: the tortoise is in the cycle, and the waiting time is at least $\lambda$. Then the hare returns to it after exactly $\lambda$ steps, so we also learn the length of the cycle. To find the entry, start two pointers at $x_0$, move one of them $\lambda$ steps ahead, and then move both together. They meet at the entry.

The hare makes at most about $2\max(\mu,\lambda)+\lambda$ steps before it is found, with one evaluation each. The advantage of both methods is that they need only $O(1)$ memory. A set of visited values needs only $\mu+\lambda$ evaluations but also stores that many values. For the sequences used in factoring integers (Pollard's rho method) this would be far too much.

Use the earlier list, whose sequence is 1, 2, 3, 4, 5, 3, 4, 5, and so on, with $\mu=2$ and $\lambda=3$. Number the positions from 0. The tortoise waits at position 0 for one step, at position 1 for two steps, and at position 3 for up to four steps. At position 3 the value is 4. The hare reads 5, 3, 4 and is back at the value 4 after three steps, so $\lambda=3$. To find $\mu$, put one pointer at position 0 and one at position 3 and move them together: the pairs are $(1,4)$, $(2,5)$, $(3,3)$. They agree after two moves, so $\mu=2$.

```python
import random

def t112_floyd(f, x0):
    """Returns (mu, lam, evaluations of f)."""
    calls = 0
    def F(x):
        nonlocal calls
        calls += 1
        return f(x)
    slow, fast = F(x0), F(F(x0))
    while slow != fast:
        slow, fast = F(slow), F(F(fast))
    mu, slow = 0, x0
    while slow != fast:
        slow, fast, mu = F(slow), F(fast), mu + 1
    lam, fast = 1, F(slow)
    while slow != fast:
        fast, lam = F(fast), lam + 1
    return mu, lam, calls

def t112_brent(f, x0):
    calls = 0
    def F(x):
        nonlocal calls
        calls += 1
        return f(x)
    power = lam = 1
    tortoise, hare = x0, F(x0)
    while tortoise != hare:
        if power == lam:                   # start a new window twice as long
            tortoise, power, lam = hare, power * 2, 0
        hare, lam = F(hare), lam + 1
    tortoise = hare = x0
    for _ in range(lam):
        hare = F(hare)
    mu = 0
    while tortoise != hare:
        tortoise, hare, mu = F(tortoise), F(hare), mu + 1
    return mu, lam, calls

def t112_brute(f, x0):
    seen, x, i = {}, x0, 0
    while x not in seen:
        seen[x], x, i = i, f(x), i + 1
    return seen[x], i - seen[x]

t112_rng = random.Random(112)
t112_ratio_floyd = t112_ratio_brent = 0
for _ in range(300):
    size = t112_rng.randint(2, 5000)
    table = [t112_rng.randrange(size) for _ in range(size)]
    f = table.__getitem__
    mu, lam = t112_brute(f, 0)
    fm, fl, fc = t112_floyd(f, 0)
    bm, bl, bc = t112_brent(f, 0)
    assert (fm, fl) == (bm, bl) == (mu, lam)
    t112_ratio_floyd += fc / (mu + lam)
    t112_ratio_brent += bc / (mu + lam)
print(f'evaluations per (mu + lambda), mean over 300 random mappings: '
      f'Floyd {t112_ratio_floyd / 300:.2f}, Brent {t112_ratio_brent / 300:.2f}')
```

The program compared the methods on 300 random functions on up to 5,000 values. Both found the same $\mu$ and $\lambda$ as the method with a set. Per element of tail and cycle, Floyd's algorithm evaluated $f$ 3.91 times on average, and Brent's 3.06 times, which is about 22% less.

### What a monotonic stack builds: the Cartesian tree

A monotonic stack secretly builds a tree. Take an array of different values. Put the position of the *smallest* value at the root. Everything to its left forms the left subtree, everything to its right the right subtree, and both are built by the same rule. This is the **Cartesian tree**. Parents have smaller values than their children, as in a heap. And if we list the left subtree, then the node, then the right subtree, we get the positions in their order, as in a search tree.

The stack holds the path that starts at the root and always goes to the right child. On this path the values increase. Now a new value $a_i$ arrives. It stands to the right of everything so far.

First, remove all larger values from the stack. They stand to the left of $a_i$ and are larger, so they belong in its left subtree. They are already connected with each other. The last one removed is the top of this piece, so it becomes the left child of $a_i$.

Then look at the top of the stack. It is the nearest smaller value on the left, and $a_i$ becomes its right child. Finally put $a_i$ on the stack. Each position is added and removed at most once, so building the tree takes $O(n)$.

For the values 3, 1, 2, the root is 1, its left child is 3 and its right child is 2. The stack method finds the same tree. It pushes 3. The value 1 arrives and removes 3, which becomes the left child of 1. The value 2 arrives, removes nothing, and becomes the right child of 1.

The tree explains why the same stack solves so many problems, since they all read something from it.

The *subtree* of position $i$ covers exactly the positions between the previous smaller and the next smaller value. For the histogram, this is the width of the rectangle. For the sum of subarray minimums, $L_i$ is one more than the size of the left subtree, and $R_i$ one more than the size of the right.

The *parent* of $i$ is one of its two smaller neighbours, namely the larger of the two values.

The *minimum of a range* from $l$ to $r$ is at the lowest common ancestor of $l$ and $r$, the deepest node that has both below it or is one of them. So a method that finds common ancestors quickly also answers range-minimum questions. After $O(n)$ preparation, $O(1)$ per question is possible (Bender and Farach-Colton; Chapter 124).

### Aggregates over a queue: two stacks for any associative operation

The deque for the sliding window uses the fact that a larger element makes a smaller one useless. This works for the maximum and the minimum. For a sum there is another method: subtract the element that leaves. But some operations offer neither, for example the greatest common divisor or the product of matrices. For these we only assume that the operation is **associative**: $(a\circ b)\circ c=a\circ(b\circ c)$, so the brackets do not matter. The order may matter.

A stack is easy: store with each element the total of everything from the bottom up to it. After a removal, the old total is there again. A queue can be built from two stacks (Chapter 108). New elements go on the *back* stack. Old elements leave from the *front* stack. When the front stack is empty, all elements of the back stack are moved over one by one, which reverses their order, so that the oldest is on top.

Each stack keeps its own totals. In the back stack, an entry stores the total from the oldest element of this stack up to itself. In the front stack, it stores the total from itself up to the newest element of this stack. The elements of the front stack are all older. So the total of the whole queue is

```math
(\text{total at the top of the front stack})\circ(\text{total at the top of the back stack}),
```

in this order. Every element is moved at most once, so an operation costs $O(1)$ on average over any sequence, although a single removal can be expensive.

As an example, keep the greatest common divisor of a queue with 12, 18 and 27. A sum could be corrected by subtracting the element that leaves. A greatest common divisor cannot. After the transfer, the front stack stores three aggregates: 27 for the newest element alone, $\gcd(18,27)=9$, and $\gcd(12,18,27)=3$ on top. When 12 leaves, the new top already says 9. Nothing has to be computed again. If 4 is then added at the back, the whole queue has $\gcd(9,4)=1$.

```python
def t112_cartesian_tree(a):
    """Min-rooted Cartesian tree by a monotonic stack; returns parent indices (-1 for the root)."""
    parent, stack = [-1] * len(a), []
    for i, x in enumerate(a):
        last = -1
        while stack and a[stack[-1]] > x:
            last = stack.pop()
        if last != -1:
            parent[last] = i                  # the popped chain hangs as i's left subtree
        if stack:
            parent[i] = stack[-1]             # i is the right child of the new top
        stack.append(i)
    return parent

def t112_cartesian_brute(a, lo, hi, up, parent):
    if lo >= hi:
        return
    m = min(range(lo, hi), key=a.__getitem__)
    parent[m] = up
    t112_cartesian_brute(a, lo, m, m, parent)
    t112_cartesian_brute(a, m + 1, hi, m, parent)

def t112_lca(parent, u, v):
    ancestors = set()
    while u != -1:
        ancestors.add(u); u = parent[u]
    while v not in ancestors:
        v = parent[v]
    return v

for _ in range(300):
    n = t112_rng.randint(1, 40)
    a = t112_rng.sample(range(1000), n)
    fast, slow = t112_cartesian_tree(a), [None] * n
    t112_cartesian_brute(a, 0, n, -1, slow)
    assert fast == slow
    for _ in range(10):
        i, j = sorted(t112_rng.sample(range(n), 2)) if n > 1 else (0, 0)
        assert t112_lca(fast, i, j) == min(range(i, j + 1), key=a.__getitem__)
print('stack-built Cartesian trees match the recursive definition; LCA equals range-minimum position')

class t112_AggregateQueue:
    """FIFO queue with O(1) amortised aggregate under any associative operation."""
    def __init__(self, op):
        self.op, self.front, self.back = op, [], []    # front: (value, aggregate of value..oldest-last order)
        self.moves = 0
    def push(self, x):
        agg = self.op(self.back[-1][1], x) if self.back else x
        self.back.append((x, agg))
    def pop(self):
        if not self.front:
            while self.back:                            # each element is moved at most once
                x, _ = self.back.pop()
                self.moves += 1
                agg = self.op(x, self.front[-1][1]) if self.front else x
                self.front.append((x, agg))
        return self.front.pop()[0]
    def aggregate(self):
        if self.front and self.back:
            return self.op(self.front[-1][1], self.back[-1][1])
        return (self.front or self.back)[-1][1]

def t112_matmul(p, q):                                  # 2x2 integer matrices: associative, not commutative
    return ((p[0][0] * q[0][0] + p[0][1] * q[1][0], p[0][0] * q[0][1] + p[0][1] * q[1][1]),
            (p[1][0] * q[0][0] + p[1][1] * q[1][0], p[1][0] * q[0][1] + p[1][1] * q[1][1]))
t112_queue, t112_reference, t112_ops = t112_AggregateQueue(t112_matmul), [], 0
for _ in range(20000):
    if t112_reference and t112_rng.random() < 0.45:
        assert t112_queue.pop() == t112_reference.pop(0)
    else:
        m = ((t112_rng.randint(-2, 2), t112_rng.randint(-2, 2)), (t112_rng.randint(-2, 2), t112_rng.randint(-2, 2)))
        t112_queue.push(m); t112_reference.append(m)
    t112_ops += 1
    if t112_reference and len(t112_reference) <= 8:
        expected = t112_reference[0]
        for m in t112_reference[1:]:
            expected = t112_matmul(expected, m)
        assert t112_queue.aggregate() == expected
print(f'aggregate queue: product of the queued matrices correct; {t112_queue.moves} transfers in {t112_ops} operations')
```

The program compared trees built with a stack against the definition, on 300 random arrays, and checked that the minimum of a range is always at the lowest common ancestor. For the queue it used products of 2×2 matrices, where the order matters. All results were right over 20,000 random operations. There were 10,644 moves between the stacks, fewer than one per operation.

### How good is LRU? Competitive analysis of paging

How good is LRU? Let a cache hold $k$ pages. A **miss** happens if the requested page is not in the cache. It must then be loaded, and if the cache is full, another page must go. LRU has to decide without knowing the future. For comparison, imagine a rule that knows all future requests. **Belady's rule** (1966) removes the page that will be needed latest. No rule has fewer misses.

*Why Belady's rule is optimal.* Take any optimal plan, and look at the first time at which it differs from Belady's rule. The plan removes page $q$, and Belady's rule removes page $p$, which is needed later than $q$. Change the plan: remove $p$ now and keep $q$. After this, the two caches are equal except that the changed plan has $q$ where the original has $p$.

Follow the original plan from there. If it removes $p$, remove $q$, and the caches are equal again. If it loads $q$, which costs it a miss, the changed plan has $q$ already. It can use this time to load $p$ back, so again the caches are equal and the costs are too. One of these happens before $p$ is needed, because $q$ is needed first. So the changed plan has no more misses than the original, and it agrees with Belady's rule for one decision more. Repeat this until there is no difference left.

A rule that decides without knowing the future is called **online**. It is **$`c`$-competitive** if, on every sequence of requests, it has at most $c$ times as many misses as the optimal plan, plus a constant. Sleator and Tarjan (1985) proved the following two statements.

A small sequence shows the difference between the policies. Let the cache hold 2 pages and let the requests be 1, 2, 3, 1, 2, 3. LRU always throws out exactly the page that is needed next, and all 6 requests are misses. Belady's rule loads 1 and 2. When 3 is requested it removes 2, because 1 is needed sooner. Then 1 is a hit. When 2 is requested it removes 1, which is not needed again, and 3 is a hit. That is 4 misses. The word **online** means that the decision must be taken without knowing the future, so no real cache can use Belady's rule. It serves as a yardstick.

**LRU is $`k`$-competitive.** Cut the sequence of requests into **phases**. A phase continues until a request would bring in the $(k+1)$-th different page. This request begins the next phase. For $k=2$, the sequence 1, 2, 1, 3, 3, 2, 1 has the phases (1, 2, 1), (3, 3, 2) and (1).

*LRU has at most $`k`$ misses in a phase.* A phase contains at most $k$ different pages. We show that none of them is loaded twice in the phase. After a page has been requested, fewer than $k$ *other* pages are requested in the rest of the phase. So it stays among the $k$ most recently used pages, and LRU keeps it.

*Every rule has at least one miss per phase.* Let $p$ be the first page of a phase. After this request, $p$ is in the cache, which leaves room for $k-1$ others. Now look at the requests from the second of this phase to the first of the next phase. They ask for $k$ different pages other than $p$: the $k-1$ others of this phase and the new one that begins the next. They cannot all be in the cache, so at least one is a miss.

So each phase costs LRU at most $k$ misses and the optimal plan at least one. Only the last phase has no next phase, so

```math
\text{misses of LRU}\le k\cdot(\text{misses of the optimal plan})+k.
```

**No online rule without randomness is better.** Use only $k+1$ different pages. At every moment, exactly one of them is not in the cache, and we always request this one. This is possible because the rule is known and uses no randomness. So the online rule misses *every* request.

Belady's rule, on the same sequence, removes the page that is needed latest. The next miss comes only when this page is requested. Before that, all the $k-1$ other pages that stay in the cache are requested at least once, since they are needed earlier. So there are at least $k-1$ requests without a miss between two misses, and at most about one request in $k$ is a miss. The ratio comes as close to $k$ as we like.

This compares the rules on the *worst* sequence. Real requests often go to pages that were used a short time ago, and there LRU is much closer to the optimum. Random choices help even against the worst sequence. A randomised rule by Fiat and others (1991) has at most $2H_k$ times the optimal number of misses in expectation, where $H_k=1+\frac12+\cdots+\frac1k$. For $k=8$ this is about 5.4 instead of 8. No randomised rule can do better than $H_k$, about 2.7.

```python
from collections import OrderedDict, deque

def t112_misses(policy, requests, k):
    if policy == 'LRU':
        cache, misses = OrderedDict(), 0
        for p in requests:
            if p in cache:
                cache.move_to_end(p)
            else:
                misses += 1
                if len(cache) == k:
                    cache.popitem(last=False)
                cache[p] = True
        return misses
    if policy == 'FIFO':
        cache, order, misses = set(), deque(), 0
        for p in requests:
            if p not in cache:
                misses += 1
                if len(cache) == k:
                    cache.discard(order.popleft())
                cache.add(p); order.append(p)
        return misses
    # Belady: evict the page whose next request is farthest in the future
    next_use, upcoming = [0] * len(requests), {}
    for i in range(len(requests) - 1, -1, -1):
        next_use[i] = upcoming.get(requests[i], float('inf'))
        upcoming[requests[i]] = i
    cache, misses = {}, 0                     # page -> index of its next request
    for i, p in enumerate(requests):
        if p not in cache:
            misses += 1
            if len(cache) == k:
                victim = max(cache, key=cache.get)
                del cache[victim]
        cache[p] = next_use[i]
    return misses

t112_k = 8
t112_cyclic = [i % (t112_k + 1) for i in range(9000)]          # the adversary's sequence
t112_zipf = [min(int(1 / (1 - t112_rng.random()) ** 1.2), 200) for _ in range(9000)]
for t112_name, t112_seq in (('cyclic over k+1 pages', t112_cyclic), ('skewed random', t112_zipf)):
    counts = {p: t112_misses(p, t112_seq, t112_k) for p in ('LRU', 'FIFO', 'OPT')}
    print(f'{t112_name}: misses {counts}, LRU/OPT = {counts["LRU"] / counts["OPT"]:.2f}')
    assert counts['OPT'] <= min(counts['LRU'], counts['FIFO'])
```

The program measured both situations for a cache with 8 pages:

| Requests | LRU | FIFO | Belady | LRU / Belady |
|---|---:|---:|---:|---:|
| 9 pages in a circle, 9,000 requests | 9,000 | 9,000 | 1,132 | 7.95 |
| random, some pages much more popular | 2,193 | 2,818 | 1,368 | 1.60 |

FIFO removes the page that was *loaded* first, however often it was used. The first row is almost the worst case of the theorem. The second shows that on ordinary requests LRU is much better than the bound suggests.

## Implementation laboratory

The laboratory implements the chapter's algorithms, with helpers to convert between Python lists and linked lists, and checks each against a direct computation on random inputs.

```python
import random
from collections import deque, OrderedDict

rng = random.Random(112)

class ListNode:
    def __init__(self, val=0, next=None):
        self.val, self.next = val, next

def build(values):
    dummy = tail = ListNode()
    for v in values:
        tail.next = ListNode(v); tail = tail.next
    return dummy.next

def to_list(head, limit=10_000):
    out = []
    while head and len(out) < limit:
        out.append(head.val); head = head.next
    return out

def reverse(head):
    prev, curr = None, head
    while curr:
        nxt = curr.next; curr.next = prev; prev = curr; curr = nxt
    return prev

def reverse_between(head, m, n):            # 1-indexed positions m..n
    dummy = ListNode(0, head); prev = dummy
    for _ in range(m - 1):
        prev = prev.next
    tail = prev.next                          # will become the end of the reversed segment
    for _ in range(n - m):                    # head insertion
        moved = tail.next
        tail.next = moved.next
        moved.next = prev.next
        prev.next = moved
    return dummy.next

def reverse_k_group(head, k):
    dummy = ListNode(0, head); group_prev = dummy
    while True:
        kth = group_prev
        for _ in range(k):
            kth = kth.next
            if kth is None:
                return dummy.next
        group_next = kth.next
        prev, curr = group_next, group_prev.next
        while curr is not group_next:
            nxt = curr.next; curr.next = prev; prev = curr; curr = nxt
        first = group_prev.next
        group_prev.next = kth
        group_prev = first

def remove_nth_from_end(head, n):
    dummy = ListNode(0, head); fast = slow = dummy
    for _ in range(n + 1):
        fast = fast.next
    while fast:
        fast = fast.next; slow = slow.next
    slow.next = slow.next.next
    return dummy.next

def merge(a, b):
    dummy = tail = ListNode()
    while a and b:
        if a.val <= b.val:
            tail.next, a = a, a.next
        else:
            tail.next, b = b, b.next
        tail = tail.next
    tail.next = a or b
    return dummy.next

def sort_list(head):
    if head is None or head.next is None:
        return head
    slow, fast = head, head.next            # slow ends at the first middle: even split
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
    second, slow.next = slow.next, None
    return merge(sort_list(head), sort_list(second))

def is_palindrome(head):
    slow = fast = head
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
    second = reverse(slow); first, p = head, second; ok = True
    while p:
        if p.val != first.val:
            ok = False; break
        p, first = p.next, first.next
    reverse(second)                          # restore the input
    return ok

for _ in range(800):
    vals = [rng.randint(0, 4) for _ in range(rng.randint(0, 9))]
    assert to_list(reverse(build(vals))) == vals[::-1]
    assert to_list(sort_list(build(vals))) == sorted(vals)
    assert is_palindrome(build(vals)) == (vals == vals[::-1])
    if vals:
        m = rng.randint(1, len(vals)); n = rng.randint(m, len(vals))
        assert to_list(reverse_between(build(vals), m, n)) == vals[:m - 1] + vals[m - 1:n][::-1] + vals[n:]
        k = rng.randint(1, 4)
        expected = []
        for i in range(0, len(vals), k):
            chunk = vals[i:i + k]
            expected += chunk[::-1] if len(chunk) == k else chunk
        assert to_list(reverse_k_group(build(vals), k)) == expected
        nth = rng.randint(1, len(vals))
        assert to_list(remove_nth_from_end(build(vals), nth)) == vals[:len(vals) - nth] + vals[len(vals) - nth + 1:]
    other = sorted(rng.randint(0, 4) for _ in range(rng.randint(0, 5)))
    assert to_list(merge(build(sorted(vals)), build(other))) == sorted(vals + other)

# Floyd's cycle detection and the entrance, on lists with cycles of random shape.
def cycle_entrance(head):
    slow = fast = head
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
        if slow is fast:                     # identity, not value
            p = head
            while p is not slow:
                p, slow = p.next, slow.next
            return p
    return None
for _ in range(500):
    n = rng.randint(1, 12); nodes = [ListNode(rng.randint(0, 2)) for _ in range(n)]   # repeated values on purpose
    for a, b in zip(nodes, nodes[1:]):
        a.next = b
    entry = rng.choice([None] + list(range(n)))
    if entry is not None:
        nodes[-1].next = nodes[entry]
    found = cycle_entrance(nodes[0])
    assert found is (nodes[entry] if entry is not None else None)

def find_duplicate(nums):                    # n+1 values in 1..n, one repeated
    slow = fast = nums[0]
    while True:
        slow, fast = nums[slow], nums[nums[fast]]
        if slow == fast:
            break
    p = nums[0]
    while p != slow:
        p, slow = nums[p], nums[slow]
    return p
for _ in range(300):
    n = rng.randint(1, 10); dup = rng.randint(1, n)
    vals = list(range(1, n + 1)) + [dup] * rng.randint(1, 3)
    vals = vals[:n + 1] if len(vals) > n + 1 else vals
    vals = [v for v in vals]; rng.shuffle(vals)
    if len(vals) == n + 1 and len(set(vals)) < len(vals):
        expected = next(v for v in set(vals) if vals.count(v) > 1)
        assert find_duplicate(vals) == expected

def get_intersection(a, b):
    p, q = a, b
    while p is not q:
        p = p.next if p else b
        q = q.next if q else a
    return p
shared = build([7, 8]); x = build([1, 2]); x.next.next = shared; y = build([5])
y.next = shared
assert get_intersection(x, y) is shared and get_intersection(build([1]), build([2])) is None

# LRU cache with an explicit doubly linked list, checked against OrderedDict.
class DNode:
    __slots__ = ("key", "val", "prev", "next")
    def __init__(self, key=None, val=None):
        self.key, self.val, self.prev, self.next = key, val, None, None

class LRUCache:
    def __init__(self, capacity):
        self.cap, self.map = capacity, {}
        self.head, self.tail = DNode(), DNode()            # dummies: head.next is most recent
        self.head.next, self.tail.prev = self.tail, self.head
    def _remove(self, node):
        node.prev.next, node.next.prev = node.next, node.prev
    def _push_front(self, node):
        node.prev, node.next = self.head, self.head.next
        self.head.next.prev = node; self.head.next = node
    def get(self, key):
        node = self.map.get(key)
        if node is None:
            return -1
        self._remove(node); self._push_front(node)
        return node.val
    def put(self, key, val):
        if key in self.map:
            node = self.map[key]; node.val = val; self._remove(node)
        else:
            if len(self.map) == self.cap:
                lru = self.tail.prev; self._remove(lru); del self.map[lru.key]
            node = DNode(key, val); self.map[key] = node
        self._push_front(node)

for _ in range(200):
    cap = rng.randint(1, 4); lru, ref = LRUCache(cap), OrderedDict()
    for _ in range(60):
        k = rng.randint(0, 6)
        if rng.random() < 0.5:
            expected = ref[k] if k in ref else -1
            if k in ref:
                ref.move_to_end(k)
            assert lru.get(k) == expected
        else:
            v = rng.randint(0, 100); ref[k] = v; ref.move_to_end(k)
            if len(ref) > cap:
                ref.popitem(last=False)
            lru.put(k, v)

# Stacks: parentheses, RPN, basic calculator, decode string.
def valid_parentheses(s):
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif not stack or stack.pop() != pairs[ch]:
            return False
    return not stack
assert valid_parentheses("([]{})") and not valid_parentheses("(]") and not valid_parentheses("((")

def calculate(s):                            # + - ( ) with integers and spaces
    total, num, sign, stack = 0, 0, 1, []
    for ch in s + "+":
        if ch.isdigit():
            num = num * 10 + int(ch)
        elif ch in "+-":
            total += sign * num; num = 0; sign = 1 if ch == "+" else -1
        elif ch == "(":
            stack.append((total, sign)); total, sign = 0, 1
        elif ch == ")":
            total += sign * num; num = 0
            prev_total, prev_sign = stack.pop(); total = prev_total + prev_sign * total
    return total
for expr in ["1 + 1", " 2-1 + 2 ", "(1+(4+5+2)-3)+(6+8)", "-(2+3)", "10-(3-(2-1))"]:
    assert calculate(expr) == eval(expr), expr

def decode_string(s):
    stack, cur, k = [], "", 0
    for ch in s:
        if ch.isdigit():
            k = k * 10 + int(ch)
        elif ch == "[":
            stack.append((cur, k)); cur, k = "", 0
        elif ch == "]":
            prev, times = stack.pop(); cur = prev + cur * times
        else:
            cur += ch
    return cur
assert decode_string("3[a2[c]]") == "accaccacc" and decode_string("2[abc]3[cd]ef") == "abcabccdcdcdef"

# Monotonic structures against brute force.
def brute_next_greater(a):
    return [next((a[j] for j in range(i + 1, len(a)) if a[j] > a[i]), -1) for i in range(len(a))]
def next_greater(a):
    res, st = [-1] * len(a), []
    for i, x in enumerate(a):
        while st and a[st[-1]] < x:
            res[st.pop()] = x
        st.append(i)
    return res

def largest_rectangle(h):
    st, best = [], 0
    for i, x in enumerate(h + [0]):
        while st and h[st[-1]] >= x:
            height = h[st.pop()]
            width = i - st[-1] - 1 if st else i
            best = max(best, height * width)
        st.append(i)
    return best
def brute_rectangle(h):
    return max((min(h[i:j]) * (j - i) for i in range(len(h)) for j in range(i + 1, len(h) + 1)), default=0)

def trap(h):
    left, right, lmax, rmax, water = 0, len(h) - 1, 0, 0, 0
    while left < right:
        lmax, rmax = max(lmax, h[left]), max(rmax, h[right])
        if lmax <= rmax:
            water += lmax - h[left]; left += 1
        else:
            water += rmax - h[right]; right -= 1
    return water
def brute_trap(h):
    return sum(max(0, min(max(h[:i + 1]), max(h[i:])) - h[i]) for i in range(len(h)))

def sum_subarray_mins(a):
    n = len(a); left, right, st = [0] * n, [0] * n, []
    for i in range(n):                       # previous strictly smaller
        while st and a[st[-1]] >= a[i]:
            st.pop()
        left[i] = i - st[-1] if st else i + 1; st.append(i)
    st = []
    for i in range(n - 1, -1, -1):           # next smaller or equal
        while st and a[st[-1]] > a[i]:
            st.pop()
        right[i] = st[-1] - i if st else n - i; st.append(i)
    return sum(a[i] * left[i] * right[i] for i in range(n))

def window_max(a, k):
    dq, out = deque(), []
    for i, x in enumerate(a):
        while dq and a[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:
            dq.popleft()
        if i >= k - 1:
            out.append(a[dq[0]])
    return out

def shortest_subarray_at_least(a, k):
    P = [0]
    for x in a:
        P.append(P[-1] + x)
    dq, best = deque(), float("inf")
    for j, pj in enumerate(P):
        while dq and pj - P[dq[0]] >= k:
            best = min(best, j - dq.popleft())
        while dq and P[dq[-1]] >= pj:
            dq.pop()
        dq.append(j)
    return best if best != float("inf") else -1
def brute_shortest(a, k):
    lens = [j - i for i in range(len(a)) for j in range(i + 1, len(a) + 1) if sum(a[i:j]) >= k]
    return min(lens) if lens else -1

for _ in range(1500):
    a = [rng.randint(0, 6) for _ in range(rng.randint(0, 10))]
    assert next_greater(a) == brute_next_greater(a)
    assert largest_rectangle(a) == brute_rectangle(a)
    assert trap(a) == brute_trap(a)
    if a:
        assert sum_subarray_mins(a) == sum(min(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1))
        k = rng.randint(1, len(a))
        assert window_max(a, k) == [max(a[i:i + k]) for i in range(len(a) - k + 1)]
    b = [rng.randint(-4, 6) for _ in range(rng.randint(1, 9))]
    t = rng.randint(1, 8)
    assert shortest_subarray_at_least(b, t) == brute_shortest(b, t)
print("linked-list, LRU, stack, monotonic stack and deque checks pass")
```

All checks pass in the recorded run: list reversal, sublist reversal by head insertion, reversal in groups, removal of the $n$-th node from the end (including the head), merging, merge sort, and the palindrome test agree with list operations on 800 random lists; Floyd's algorithm finds the exact cycle entrance node on 500 random lists whose nodes deliberately share values (so a value comparison would fail); the array version finds duplicates; the LRU cache agrees with an `OrderedDict` reference over random operation sequences; the calculator agrees with Python's `eval` on the test expressions; and the monotonic algorithms agree with brute force on 1,500 random arrays, including the histogram width formula, the two-pointer rain-water argument, the asymmetric strictness in the subarray-minimums contribution count, the sliding-window maximum, and the deque solution for shortest subarrays with negative values.

## Interview questions with model answers

**"Why use a dummy node?"** It gives the head a predecessor, so insertion and deletion at the head need no special case, and the result is `dummy.next`.

**"Prove that Floyd's algorithm finds the cycle entrance."** With $a$ the distance to the entrance, $c$ the cycle length and $b$ the meeting offset, $2(a+b)=a+b+kc$ gives $a=(k-1)c+(c-b)$, so a pointer from the head and one from the meeting point, moving one step at a time, meet at the entrance after $a$ steps.

**"Why is a monotonic stack linear?"** Each index is pushed once and popped at most once, so all `while`-loop iterations together are at most $n$.

**"How do you get $O(1)$ `get` and `put` in an LRU cache?"** A hash map from key to node of a doubly linked list ordered by recency; moving a node to the front and evicting the tail's predecessor are constant-time pointer operations.

**"Sliding window maximum: why store indices in the deque?"** To know when the front element has left the window; values alone cannot be expired correctly when duplicates are present.

## Hard interview questions with worked answers

**Q1. "Design a data structure that supports push, pop, and retrieving the maximum, plus 'pop the maximum' (removing the topmost occurrence), all efficiently."** A doubly linked list for stack order plus a sorted structure (a heap with lazy deletion, or a balanced tree / `SortedList`) keyed by (value, insertion counter) for the maximum: push and pop are $O(\log n)$, `peekMax` $O(\log n)$ or $O(1)$, `popMax` $O(\log n)$ by removing the node from the list in $O(1)$ via its reference. Lazy deletion marks removed entries and skips them when they reach the top of the heap (Chapter 115).

**Q2. "Remove duplicates from an unsorted linked list without extra memory. What is the complexity, and how would you improve it with memory?"** Without extra memory: for each node, scan the remainder and delete matching values: $O(n^2)$ time, $O(1)$ space. With a set of seen values: $O(n)$ expected time and $O(n)$ space, using a `prev` pointer that advances only when a node is kept (the same rule as `remove_value`).

**Q3. "For each element of an array, find the number of subarrays in which it is the maximum, with duplicates. Why must the comparisons be asymmetric?"** Element $i$ is the maximum of subarrays starting after the previous greater element and ending before the next greater element. With duplicates, a subarray containing two equal maxima would be counted for both; making one side strict (previous strictly greater) and the other non-strict (next greater or equal) assigns each such subarray to exactly one of the equal elements (with this choice, the rightmost occurrence of the maximum in the subarray, since equal values to the left do not stop the left extension while an equal value to the right does stop the right extension), so the counts sum to the number of subarrays.

## Exercises

**Exercise 112.1.** Reorder a list $L_0\to L_1\to\dots\to L_n$ into $L_0\to L_n\to L_1\to L_{n-1}\to\dots$ in place.

*Solution.* Find the middle, reverse the second half, and interleave the two halves.

```python
def reorder(head):
    if not head:
        return head
    slow = fast = head
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
    second = reverse(slow.next); slow.next = None
    first = head
    while second:
        n1, n2 = first.next, second.next
        first.next, second.next = second, n1
        first, second = n1, n2
    return head
assert to_list(reorder(build([1, 2, 3, 4, 5]))) == [1, 5, 2, 4, 3]
assert to_list(reorder(build([1, 2, 3, 4]))) == [1, 4, 2, 3]
```

**Exercise 112.2.** Evaluate an expression with `+ - * /` (integer division truncating towards zero) and no parentheses, in one pass.

*Solution.* Keep a stack of terms: push `+num` or `-num` for additive operators; for `*` and `/`, pop the last term, combine it with the number, and push the result; the answer is the sum of the stack.

```python
def calculate2(s):
    stack, num, op = [], 0, "+"
    for i, ch in enumerate(s + "+"):
        if ch.isdigit():
            num = num * 10 + int(ch)
        elif ch in "+-*/":
            if op == "+": stack.append(num)
            elif op == "-": stack.append(-num)
            elif op == "*": stack.append(stack.pop() * num)
            else: stack.append(int(stack.pop() / num))
            op, num = ch, 0
    return sum(stack)
assert calculate2("3+2*2") == 7 and calculate2(" 3/2 ") == 1 and calculate2("14-3/2") == 13 and calculate2("0-7/2") == -3
```

**Exercise 112.3.** Given daily prices, return for each day the number of days until a strictly higher price (0 if none). Which stack, which comparison?

*Solution.* A decreasing stack of indices, popping while the current price is strictly greater than the top's price; the answer for a popped index $j$ is $i-j$. Equal prices remain on the stack, so equal later prices do not count as "higher".

**Exercise 112.4.** Partition a linked list around a value $x$ so that all nodes with values less than $x$ come before the others, preserving the relative order within each group.

*Solution.* Walk the list once, appending each node to one of two lists built behind dummy heads (one for values below $x$, one for the rest), then join the first list's tail to the second list's head and terminate the second list. Reusing the nodes gives $O(n)$ time and $O(1)$ extra space; forgetting to set the last node's `next` to `None` creates a cycle when the original last node belonged to the first group.

```python
import random

class LNode:
    def __init__(self, val, nxt=None): self.val, self.next = val, nxt
def from_list(vals):
    head = None
    for v in reversed(vals): head = LNode(v, head)
    return head
def to_list(head):
    out = []
    while head: out.append(head.val); head = head.next
    return out

def partition_list(head, x):
    lo = lo_tail = LNode(0); hi = hi_tail = LNode(0)
    while head:
        if head.val < x: lo_tail.next = head; lo_tail = head
        else: hi_tail.next = head; hi_tail = head
        head = head.next
    hi_tail.next = None; lo_tail.next = hi.next
    return lo.next

r = random.Random(1124)
for _ in range(400):
    vals = [r.randint(0, 6) for _ in range(r.randint(0, 10))]; x = r.randint(0, 7)
    assert to_list(partition_list(from_list(vals), x)) == [v for v in vals if v < x] + [v for v in vals if v >= x]
```

**Exercise 112.5.** Add two non-negative integers stored as linked lists with the most significant digit first, without reversing the input lists.

*Solution.* Push the digits of each list onto a stack, then pop both stacks together, adding digits and a carry, and prepend each result digit as a new head. The stacks reverse the order without modifying the inputs; time and space $O(m+n)$. A recursive version that first pads the shorter list is the alternative.

```python
def add_msd(l1, l2):
    s1, s2 = [], []
    while l1: s1.append(l1.val); l1 = l1.next
    while l2: s2.append(l2.val); l2 = l2.next
    head, carry = None, 0
    while s1 or s2 or carry:
        total = carry + (s1.pop() if s1 else 0) + (s2.pop() if s2 else 0)
        head = LNode(total % 10, head); carry = total // 10
    return head or LNode(0)

for _ in range(400):
    a, b = r.randint(0, 10**6), r.randint(0, 10**6)
    got = to_list(add_msd(from_list([int(c) for c in str(a)]), from_list([int(c) for c in str(b)])))
    assert int("".join(map(str, got))) == a + b
```

**Exercise 112.6.** Implement a queue with `push`, `pop` and `get_min`, all in amortized $O(1)$.

*Solution.* Two stacks, each storing (value, minimum of the stack up to this element). Push onto the input stack. To pop, if the output stack is empty, move every element from the input stack to it (recomputing the running minimum as they are pushed), then pop from the output stack. The queue's minimum is the smaller of the two stacks' top minima. Each element is moved once, so all operations are amortized $O(1)$ (the same argument as for the queue made of two stacks).

```python
class MinQueue:
    def __init__(self): self.inp, self.out = [], []
    def push(self, x): self.inp.append((x, min(x, self.inp[-1][1]) if self.inp else x))
    def pop(self):
        if not self.out:
            while self.inp:
                x, _ = self.inp.pop(); self.out.append((x, min(x, self.out[-1][1]) if self.out else x))
        return self.out.pop()[0]
    def get_min(self):
        return min(s[-1][1] for s in (self.inp, self.out) if s)

from collections import deque
for _ in range(200):
    q, ref = MinQueue(), deque()
    for _ in range(60):
        if ref and r.random() < 0.4: assert q.pop() == ref.popleft()
        else: x = r.randint(-9, 9); q.push(x); ref.append(x)
        if ref: assert q.get_min() == min(ref)
```

**Exercise 112.7.** Return the minimum number of parenthesis insertions needed to make a string of `(` and `)` valid.

*Solution.* Scan with a balance counter: an opening parenthesis increments it; a closing one decrements it if positive, and otherwise must be matched by an inserted `(`, so count one insertion. At the end, each remaining unmatched `(` needs an inserted `)`. The answer is insertions plus the final balance. This is the stack algorithm with the stack replaced by its size, since only one kind of bracket exists.

```python
def min_insertions(s):
    bal = ins = 0
    for ch in s:
        if ch == "(": bal += 1
        elif bal: bal -= 1
        else: ins += 1
    return ins + bal

def valid(t):
    b = 0
    for ch in t:
        b += 1 if ch == "(" else -1
        if b < 0: return False
    return b == 0
for _ in range(300):
    s = "".join(r.choice("()") for _ in range(r.randint(0, 7)))
    # brute force: BFS over insertions
    frontier, d = {s}, 0
    while not any(valid(t) for t in frontier):
        frontier = {t[:i] + c + t[i:] for t in frontier for i in range(len(t) + 1) for c in "()"}; d += 1
    assert min_insertions(s) == d
```

**Exercise 112.8.** Remove the minimum number of characters from a string of letters and parentheses to make the parentheses valid, returning one valid result.

*Solution.* First pass left to right with a stack of indices of unmatched `(`: a `)` with an empty stack is unmatched and marked for removal; after the pass, the indices left on the stack are unmatched `(` and also marked. Removing exactly the marked characters gives a valid string, and the number removed is minimum because each marked character has no possible partner. $O(n)$.

```python
def min_remove_to_valid(s):
    stack, remove = [], set()
    for i, ch in enumerate(s):
        if ch == "(": stack.append(i)
        elif ch == ")":
            if stack: stack.pop()
            else: remove.add(i)
    remove |= set(stack)
    return "".join(ch for i, ch in enumerate(s) if i not in remove)

for _ in range(300):
    s = "".join(r.choice("()a") for _ in range(r.randint(0, 9)))
    t = min_remove_to_valid(s); u = "".join(c for c in t if c in "()")
    assert valid(u) and len(s) - len(t) == min_insertions("".join(c for c in s if c in "()"))
```

**Exercise 112.9.** Given asteroid sizes moving left (negative) or right (positive) along a line, return the survivors after all collisions (the smaller explodes; equal sizes both explode).

*Solution.* A stack of survivors so far. A left-moving asteroid collides with right-moving ones on top of the stack: pop while the top is right-moving and smaller; if the top is equal, pop it and drop the incoming one; if the top is larger, drop the incoming one; if the stack top is left-moving or the stack is empty, push. Each asteroid is pushed and popped at most once: $O(n)$.

```python
def asteroids(a):
    st = []
    for x in a:
        alive = True
        while alive and x < 0 and st and st[-1] > 0:
            if st[-1] < -x: st.pop()
            elif st[-1] == -x: st.pop(); alive = False
            else: alive = False
        if alive: st.append(x)
    return st

def simulate(a):
    a = list(a)
    while True:
        for i in range(len(a) - 1):
            if a[i] > 0 and a[i + 1] < 0:
                x, y = a[i], -a[i + 1]
                a[i:i + 2] = [] if x == y else ([a[i]] if x > y else [a[i + 1]]); break
        else: return a
for _ in range(400):
    a = [r.choice([-1, 1]) * r.randint(1, 5) for _ in range(r.randint(0, 9))]
    assert asteroids(a) == simulate(a)
```

## Reference problem bank: linked lists, stacks, queues, and monotonic structures

This section collects further worked problems, with one long program that implements and tests them all. Use it for more practice after the main treatment. Some topics return here in a shorter form, so that you can check whether you remember them.

#### Linked lists

Linked-list problems test pointer manipulation more than algorithms. Two devices remove most special cases. A *dummy head* node before the real head means that inserting or deleting at the front is no different from anywhere else. *Fast and slow pointers*, advancing two steps and one step, find midpoints and cycles in $O(1)$ space.

**Merging two sorted lists.** Splice nodes onto the tail of a dummy head, taking the smaller head each time and attaching the remainder at the end. Taking from the first list on ties ($\le$) keeps the merge stable, which matters when the list is a step of merge sort (Chapter 113).

**Middle of a list.** When the fast pointer reaches the end, the slow pointer is at the middle: after $t$ steps the slow pointer is at node $t$ and the fast pointer at node $2t$. The loop condition `fast and fast.next` returns the second of two middles for even lengths.

**Floyd's cycle detection.** If a cycle exists, both pointers eventually enter it, and inside it the distance from the slow to the fast pointer, measured forward along the cycle, decreases by one per step, so they meet within one traversal of the cycle. To find the entry, let $\mu$ be the distance from the head to the entry, $\lambda$ the cycle length, and suppose they meet $k$ nodes past the entry. The slow pointer has walked $\mu+k$ steps and the fast pointer $2(\mu+k)$, and the difference is a multiple of the cycle length: $\mu+k=m\lambda$ for some integer $m$. Hence $\mu=m\lambda-k$: walking $\mu$ steps from the meeting point lands at the entry. Restarting one pointer at the head and advancing both by one step makes them meet exactly at the entry. The algorithm uses $O(n)$ time and $O(1)$ space, against $O(n)$ space for a visited set.

**Intersection of two lists.** Walk pointer $p$ along list A and then list B, and $q$ along B and then A. Both travel $|A|+|B|-c$ steps before reaching the common suffix of length $c$, so they meet at the first shared node, or both reach the end together (`None`) if there is none.

**Palindrome list in $O(1)$ space.** Find the middle, reverse the second half in place, compare the halves, and reverse again to restore the input. Restoring the input matters in an interview: a function that silently mutates its argument is a bug in shared code.

**Reversing nodes in groups of $k$.** For each group, check that $k$ nodes remain, reverse the group by the standard three-pointer loop with the node after the group as the initial `prev`, and reconnect the previous group's tail to the new group head. Each node is visited a constant number of times, so the cost is $O(n)$ time and $O(1)$ space. The group's original first node becomes its tail and is the `group_prev` of the next group.

**Copying a list with random pointers.** Map each original node to its copy in a first pass, then set `next` and `random` of each copy through the map. The map costs $O(n)$ space; interleaving copies between originals (A, A', B, B', ...) avoids it at the cost of more pointer surgery.

**LRU cache.** `get` and `put` must take $O(1)$ time, and eviction removes the least recently used key. A hash map gives $O(1)$ lookup of a node, and a doubly linked list ordered by recency gives $O(1)$ removal of that node from the middle (its neighbours are reachable through `prev` and `next`) and $O(1)$ insertion at the front. A singly linked list cannot remove an arbitrary node in $O(1)$, because the predecessor is unknown. Sentinel head and tail nodes remove the empty-list cases. Python's `OrderedDict.move_to_end` provides the same structure, and the test compares the two on random operation sequences. The same design appears in serving systems as KV-cache block eviction (Chapter 44).

#### Stacks and queues

**Valid parentheses.** Push opening brackets; on a closing bracket, the top must be the matching opener. A counter suffices for one bracket type but not for several, because `([)]` has balanced counts and invalid nesting; the stack records the order of opening.

**Parentheses with wildcards.** If `*` can be `(`, `)`, or empty, track the range $[lo,hi]$ of possible numbers of unmatched open brackets. An opener raises both, a closer lowers both, and a star lowers $lo$ and raises $hi$. If $hi<0$ the prefix has too many closers under every choice; $lo$ is clamped at zero, since a negative count is never a valid state; the string is valid if $lo=0$ at the end. Every integer in $[lo,hi]$ is reachable, which is what makes tracking two numbers sufficient. The test compares with enumeration of all $3^s$ star assignments.

**A queue from two stacks.** Push to an inbox; to pop, if the outbox is empty, move everything from the inbox to the outbox, reversing the order, then pop the outbox. Each element is moved once, so a sequence of $n$ operations costs $O(n)$: amortized $O(1)$ per operation, though a single pop can cost $O(n)$.

**Expression evaluation.** For `+ - * /` with parentheses, keep a stack of signed terms: on `+` or `-` push the next number with its sign, on `*` or `/` combine it with the stack top immediately, and recurse on parentheses; the result is the sum of the stack. Integer division in such problems usually truncates toward zero, which in Python is `int(a / b)`, not `a // b` (floor). The test compares with Python's evaluator on random expressions with `+`, `-`, `*`, and parentheses. Dijkstra's shunting-yard algorithm generalizes this with an operator stack and precedence rules. An explicit stack also avoids recursion limits on deeply nested input.

#### Monotonic stacks

A monotonic stack keeps indices whose values are decreasing (or increasing) from bottom to top. When a new element arrives, it pops every element it dominates, and for each popped element the new one is the answer to "next greater element". The indices left on the stack are exactly those whose next greater element has not appeared yet. Storing indices rather than values gives access to both the value and the position, which answers like "how many days until a warmer temperature" need.

**Complexity.** Each index is pushed once and popped at most once, so the total number of stack operations over the whole scan is at most $2n$, and the algorithm is $O(n)$ despite the nested `while`. The same amortized argument covers every monotonic structure in this section.

**Variants.** *Next greater element* uses a stack of decreasing values; *previous smaller element* uses an increasing stack and reads the stack top before pushing. In a *circular* array, scan $2n$ positions, pushing only during the first pass, so each element can find a greater element that wraps around. *Daily temperatures* records the index distance instead of the value.

**Largest rectangle in a histogram.** The largest rectangle has the height of some bar $i$ and extends from the first bar to the left lower than $h_i$ to the first bar to the right lower than $h_i$. With an increasing stack, bar $i$ is popped exactly when its right boundary arrives (the first lower bar), and after popping, the new stack top is its left boundary (the last earlier bar lower than it). Appending a sentinel bar of height 0 flushes the stack at the end. With ties, popping on $\ge$ computes some equal-height rectangles with too short a width, but the leftmost bar of each run of equal heights is popped last and gets the full width, so the maximum is correct. The algorithm is $O(n)$, against $O(n^2)$ for checking every range.

#### Monotonic deques

**Sliding-window maximum.** Keep a deque of indices with decreasing values. A new element removes from the back every element not larger than itself, since those are older and smaller and can never be a window maximum again; the front is removed when it leaves the window. The front is then the maximum of the window. Each index enters and leaves once: $O(n)$ total, against $O(nk)$ for rescanning each window and $O(n\log k)$ for a heap with lazy deletion.

**Shortest subarray with sum at least $K$, with negative values.** The sliding window of Chapter 111 fails with negative numbers. With prefix sums $P$, we want the smallest $j-i$ with $P_j-P_i\ge K$. Keep a deque of indices with increasing prefix values and apply two rules. From the front: while $P_j-P_{\text{front}}\ge K$, record $j-\text{front}$ and pop the front, because any later $j'>j$ would give a longer subarray from the same start. From the back: pop indices whose prefix value is at least $P_j$, because $j$ is later and no larger, so it is a better start for every future end. The result is $O(n)$. The stack and deque patterns reduce to one question: which stored candidates can never be optimal again?

```python
from collections import OrderedDict, deque
class Node:
    def __init__(s, val, nxt=None): s.val, s.next = val, nxt
def build(vals):
    head = None
    for v in reversed(vals): head = Node(v, head)
    return head
def to_list(h):
    out = []
    while h: out.append(h.val); h = h.next
    return out

def merge_sorted(a, b):
    dummy = tail = Node(0)                                # a dummy head removes the empty-list special case
    while a and b:
        if a.val <= b.val: tail.next, a = a, a.next       # <= keeps the merge stable
        else: tail.next, b = b, b.next
        tail = tail.next
    tail.next = a or b; return dummy.next
def middle(h):                                        # second middle for even length
    slow = fast = h
    while fast and fast.next: slow, fast = slow.next, fast.next.next
    return slow
def cycle_entry(h):                                   # Floyd: meet inside the cycle, then restart one pointer at the head
    slow = fast = h
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
        if slow is fast:
            p = h
            while p is not slow: p, slow = p.next, slow.next
            return p
    return None
def intersection(a, b):                               # walk A then B, and B then A: both travel |A| + |B| - common
    p, q = a, b
    while p is not q: p = p.next if p else b; q = q.next if q else a
    return p
def reverse(h):
    prev = None
    while h: h.next, prev, h = prev, h, h.next
    return prev
def is_palindrome(h):                                 # O(1) space: reverse the second half, compare, restore
    mid = middle(h); tail = reverse(mid); ok, p, q = True, h, tail
    while q:
        if p.val != q.val: ok = False
        p, q = p.next, q.next
    reverse(tail); return ok
def reverse_k_group(h, k):
    dummy = Node(0, h); group_prev = dummy
    while True:
        kth = group_prev
        for _ in range(k):
            kth = kth.next
            if kth is None: return dummy.next         # fewer than k nodes remain: leave them
        group_next = kth.next; prev, cur = group_next, group_prev.next
        while cur is not group_next: cur.next, prev, cur = prev, cur, cur.next
        first = group_prev.next; group_prev.next = kth; group_prev = first
class RNode:
    def __init__(s, val): s.val, s.next, s.random = val, None, None
def copy_random(h):                                   # hash map from old node to new node: O(n) time and space
    m = {None: None}; p = h
    while p: m[p] = RNode(p.val); p = p.next
    p = h
    while p: m[p].next, m[p].random = m[p.next], m[p.random]; p = p.next
    return m[h]
class LRU:                                            # doubly linked list + hash map; O(1) get and put
    class N:
        __slots__ = ("k", "v", "prev", "next")
        def __init__(s, k=None, v=None): s.k, s.v, s.prev, s.next = k, v, None, None
    def __init__(s, cap):
        s.cap, s.map = cap, {}; s.head, s.tail = s.N(), s.N(); s.head.next, s.tail.prev = s.tail, s.head
    def _remove(s, n): n.prev.next, n.next.prev = n.next, n.prev
    def _add_front(s, n): n.next, n.prev = s.head.next, s.head; s.head.next.prev = n; s.head.next = n
    def get(s, k):
        if k not in s.map: return -1
        n = s.map[k]; s._remove(n); s._add_front(n); return n.v
    def put(s, k, v):
        if k in s.map: s._remove(s.map[k])
        n = s.N(k, v); s.map[k] = n; s._add_front(n)
        if len(s.map) > s.cap: lru = s.tail.prev; s._remove(lru); del s.map[lru.k]
class LRURef:
    def __init__(s, cap): s.cap, s.d = cap, OrderedDict()
    def get(s, k):
        if k not in s.d: return -1
        s.d.move_to_end(k); return s.d[k]
    def put(s, k, v):
        s.d[k] = v; s.d.move_to_end(k)
        if len(s.d) > s.cap: s.d.popitem(last=False)

def valid_parens(s):
    pair, st = {")": "(", "]": "[", "}": "{"}, []
    for c in s:
        if c in "([{": st.append(c)
        elif not st or st.pop() != pair[c]: return False
    return not st
def valid_parens_ref(s):
    prev = None
    while prev != s: prev, s = s, s.replace("()", "").replace("[]", "").replace("{}", "")
    return s == ""
class TwoStackQueue:                                  # amortized O(1): each element moves from inbox to outbox once
    def __init__(s): s.inbox, s.outbox = [], []
    def push(s, x): s.inbox.append(x)
    def pop(s):
        if not s.outbox:
            while s.inbox: s.outbox.append(s.inbox.pop())
        return s.outbox.pop()
def next_greater(a, circular=False):                  # monotonic stack of indices with decreasing values
    n = len(a); out = [-1] * n; st = []
    for i in range(2 * n if circular else n):
        x = a[i % n]
        while st and a[st[-1]] < x: out[st.pop()] = x
        if i < n: st.append(i)
    return out
def next_greater_ref(a, circular=False):
    n = len(a); return [next((a[(i + d) % n] for d in range(1, n if circular else n - i) if a[(i + d) % n] > a[i]), -1) for i in range(n)]
def daily_temperatures(t):
    out, st = [0] * len(t), []
    for i, x in enumerate(t):
        while st and t[st[-1]] < x: j = st.pop(); out[j] = i - j
        st.append(i)
    return out
def largest_rectangle(h):                             # each bar popped when its right boundary appears; left boundary = new stack top
    st, best = [], 0
    for i, x in enumerate(h + [0]):                   # sentinel 0 flushes the stack
        while st and h[st[-1]] >= x:
            height = h[st.pop()]; left = st[-1] + 1 if st else 0; best = max(best, height * (i - left))
        st.append(i)
    return best
def largest_rectangle_ref(h): return max([min(h[i:j]) * (j - i) for i in range(len(h)) for j in range(i + 1, len(h) + 1)] or [0])
def sliding_max(a, k):                                # deque of indices with decreasing values; front is the window maximum
    dq, out = deque(), []
    for i, x in enumerate(a):
        while dq and a[dq[-1]] <= x: dq.pop()         # dominated: smaller and older
        dq.append(i)
        if dq[0] <= i - k: dq.popleft()               # expired
        if i >= k - 1: out.append(a[dq[0]])
    return out
def shortest_subarray_at_least(a, K):                 # signed values: prefix sums + increasing deque; O(n)
    P = [0]
    for x in a: P.append(P[-1] + x)
    dq, best = deque(), float("inf")
    for j, pj in enumerate(P):
        while dq and pj - P[dq[0]] >= K: best = min(best, j - dq.popleft())   # front can never give a shorter answer later
        while dq and P[dq[-1]] >= pj: dq.pop()                                # a later, smaller prefix dominates
        dq.append(j)
    return -1 if best == float("inf") else best
def shortest_ref(a, K): return min([j - i for i in range(len(a)) for j in range(i + 1, len(a) + 1) if sum(a[i:j]) >= K] or [-1])
def check_wildcard_parens(s):                         # '*' is '(', ')' or empty: track the range of possible open counts
    lo = hi = 0
    for c in s:
        lo += 1 if c == "(" else -1; hi += -1 if c == ")" else 1
        if hi < 0: return False
        lo = max(lo, 0)
    return lo == 0
def wildcard_ref(s):
    def ok(t):
        b = 0
        for c in t:
            b += 1 if c == "(" else -1
            if b < 0: return False
        return b == 0
    import itertools
    stars = [i for i, c in enumerate(s) if c == "*"]
    for choice in itertools.product(["(", ")", ""], repeat=len(stars)):
        t = list(s)
        for i, ch in zip(stars, choice): t[i] = ch
        if ok("".join(t)): return True
    return False
def calculate(s):                                     # + - * / with parentheses, integer division toward zero
    def parse(i):
        st, num, op = [], 0, "+"
        while i < len(s):
            c = s[i]
            if c.isdigit(): num = num * 10 + int(c)
            if c == "(": num, i = parse(i + 1)
            if c in "+-*/)" or i == len(s) - 1:
                if op == "+": st.append(num)
                elif op == "-": st.append(-num)
                elif op == "*": st.append(st.pop() * num)
                else: st.append(int(st.pop() / num))
                if c == ")": return sum(st), i
                op, num = c, 0
            i += 1
        return sum(st), i
    return parse(0)[0]

import random
R = random.Random(1)
def check(name, fn, ref, gen, trials=300):
    for _ in range(trials):
        args = gen(); got, want = fn(*args), ref(*args)
        assert got == want, (name, args, got, want)
    print(f"{name:34s} ok ({trials} random cases against brute force)")
ri = lambda n, lo, hi: [R.randint(lo, hi) for _ in range(n)]
check("merge_sorted", lambda a, b: to_list(merge_sorted(build(a), build(b))), lambda a, b: sorted(a + b), lambda: (sorted(ri(R.randint(0, 6), 0, 9)), sorted(ri(R.randint(0, 6), 0, 9))))
check("middle", lambda a: middle(build(a)).val, lambda a: a[len(a) // 2], lambda: (ri(R.randint(1, 9), 0, 9),))
def cyc_case():
    n = R.randint(1, 9); nodes = [Node(i) for i in range(n)]
    for i in range(n - 1): nodes[i].next = nodes[i + 1]
    e = R.choice([None] + list(range(n)))
    if e is not None: nodes[-1].next = nodes[e]
    return (nodes[0], None if e is None else nodes[e])
check("cycle_entry (Floyd)", lambda h, e: cycle_entry(h) is e, lambda h, e: True, cyc_case)
def inter_case():
    common = build(ri(R.randint(0, 4), 0, 9)); a = build(ri(R.randint(0, 4), 0, 9)); b = build(ri(R.randint(0, 4), 0, 9))
    def attach(h):
        if h is None: return common
        p = h
        while p.next: p = p.next
        p.next = common; return h
    return (attach(a), attach(b), common)
check("intersection", lambda a, b, c: intersection(a, b) is c, lambda a, b, c: True, inter_case)
check("is_palindrome (and list restored)", lambda a: (lambda h: (is_palindrome(h), to_list(h)))(build(a)), lambda a: (a == a[::-1], a), lambda: (R.choice([ri(R.randint(1, 7), 0, 2), (lambda x: x + x[::-1])(ri(R.randint(1, 4), 0, 2))]),))
check("reverse_k_group", lambda a, k: to_list(reverse_k_group(build(a), k)), lambda a, k: sum((a[i:i + k][::-1] if i + k <= len(a) else a[i:] for i in range(0, len(a), k)), []), lambda: (ri(R.randint(0, 10), 0, 9), R.randint(1, 4)))
def rand_case():
    n = R.randint(0, 7); nodes = [RNode(R.randint(0, 9)) for _ in range(n)]
    for i in range(n - 1): nodes[i].next = nodes[i + 1]
    for x in nodes: x.random = R.choice(nodes + [None])
    return (nodes[0] if nodes else None,)
def rand_sig(h):
    nodes, p = [], h
    while p: nodes.append(p); p = p.next
    return [(x.val, None if x.random is None else nodes.index(x.random)) for x in nodes], set(map(id, nodes))
check("copy_random (deep copy)", lambda h: (lambda c: (rand_sig(c)[0], rand_sig(c)[1].isdisjoint(rand_sig(h)[1])))(copy_random(h)), lambda h: (rand_sig(h)[0], True), rand_case)
for _ in range(200):
    cap = R.randint(1, 4); a, b = LRU(cap), LRURef(cap)
    for _ in range(40):
        k = R.randint(0, 6)
        if R.random() < 0.5: assert a.get(k) == b.get(k)
        else: v = R.randint(0, 99); a.put(k, v); b.put(k, v)
print(f"{'LRU cache':34s} ok (200 random operation sequences against OrderedDict)")
check("valid_parens", valid_parens, valid_parens_ref, lambda: ("".join(R.choice("()[]{}") for _ in range(R.randint(0, 8))),))
q, ref = TwoStackQueue(), deque()
for _ in range(2000):
    if ref and R.random() < 0.5: assert q.pop() == ref.popleft()
    else: x = R.randint(0, 99); q.push(x); ref.append(x)
print(f"{'queue from two stacks':34s} ok (2000 random operations)")
check("next_greater", next_greater, next_greater_ref, lambda: (ri(R.randint(0, 9), 0, 5),))
check("next_greater (circular)", lambda a: next_greater(a, True), lambda a: next_greater_ref(a, True), lambda: (ri(R.randint(1, 9), 0, 5),))
check("daily_temperatures", daily_temperatures, lambda t: [next((j - i for j in range(i + 1, len(t)) if t[j] > t[i]), 0) for i in range(len(t))], lambda: (ri(R.randint(0, 9), 0, 5),))
check("largest_rectangle", largest_rectangle, largest_rectangle_ref, lambda: (ri(R.randint(0, 9), 0, 6),))
check("sliding_max", sliding_max, lambda a, k: [max(a[i:i + k]) for i in range(len(a) - k + 1)], lambda: (lambda a: (a, R.randint(1, len(a))))(ri(R.randint(1, 10), -5, 5)))
check("shortest_subarray_at_least (deque)", shortest_subarray_at_least, shortest_ref, lambda: (ri(R.randint(1, 10), -4, 6), R.randint(1, 10)))
check("wildcard parentheses", check_wildcard_parens, wildcard_ref, lambda: ("".join(R.choice("()*") for _ in range(R.randint(0, 7))),))
def expr_case():
    def gen(d):
        if d == 0 or R.random() < 0.3: return str(R.randint(1, 9))
        return gen(d - 1) + R.choice("+-*") + (("(" + gen(d - 1) + ")") if R.random() < 0.4 else gen(d - 1))
    return (gen(3),)
check("calculator (+ - * and parentheses)", calculate, lambda s: eval(s), expr_case)
```

All functions pass the randomized tests: list functions against Python lists, Floyd's algorithm and intersection against the planted structure, the LRU cache against `OrderedDict` on random operation sequences, and the stack and deque algorithms against quadratic brute force.

## Graded practice: lists, stacks and queues

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes are common in published question collections, but no company is named because we have not confirmed where a given question was asked. For linked lists, draw three nodes and move the arrows before you write code. For stacks and deques, say in one sentence what the waiting items are waiting for.

### Warm-up

**Exercise 112.10.** The operations add 1, add 2, remove, add 3, remove, remove are carried out on an empty stack and on an empty queue. In which order do the numbers come out?

*Solution.* From the stack: 2, 3, 1. From the queue: 1, 2, 3. A queue always returns the order of arrival. A stack can return different orders, depending on when the removals happen. Exercise 112.17 asks which orders are possible.

**Exercise 112.11.** In a doubly linked list, insert the node `n` between the neighbours `a` and `b`. How many references change? Which mistake is possible if you have only a variable for `a`?

*Solution.* Four references: `n.prev = a`, `n.next = b`, `a.next = n`, `b.prev = n`. If `b` is only known as `a.next`, it must be read before `a.next` is overwritten. After `a.next = n`, the statement `a.next.prev = n` would make `n` its own predecessor. Either save `b = a.next` first, or set the two references of `n` first and then write `a.next.prev = n` *before* `a.next = n`.

**Exercise 112.12.** Find the next strictly greater element for 2, 1, 2, 4, 3 by hand, and write the stack after each value.

*Solution.* The stacks, as values, are: 2; then 2, 1; then 2, 2, because the new 2 removes 1 but not the equal 2; then 4, because 4 removes both; then 4, 3. The answers are 4, 2, 4, none, none.

**Exercise 112.13 (debugging).** The function should delete all nodes with the value `val`. For which lists does it fail?

```python
# fragment
def remove_value(head, val):
    dummy = Node(0, head); prev = dummy
    while prev.next:
        if prev.next.val == val: prev.next = prev.next.next
        prev = prev.next
    return dummy.next
```

*Solution.* After a deletion it moves on without looking at the new neighbour. For 7, 7 and the value 7, the first 7 is removed, and then `prev` moves onto the second 7, which survives. If the deleted node is the last one, `prev` becomes `None`, and the test `prev.next` raises an error. One missing `else` causes both problems. A list with two equal neighbours and a list whose last node is deleted belong in every test of such a function.

**Exercise 112.14 (debugging).** To save memory, a candidate stores values instead of indices in the deque for the sliding-window maximum. What does the function return for 4, 4, 1 and windows of length 2?

```python
# fragment
def window_max_values(a, k):
    dq, out = deque(), []
    for i, x in enumerate(a):
        while dq and dq[-1] <= x: dq.pop()
        dq.append(x)
        if i >= k and dq[0] == a[i - k]: dq.popleft()      # the old value leaves the window
        if i >= k - 1: out.append(dq[0])
    return out
```

*Solution.* It returns 4, 1, but the second window is 4, 1 with the maximum 4. The second 4 removed the first one from the deque. When the first 4 leaves the window, the program sees an equal value at the front and removes the *second* 4. There are two repairs. Store indices, or pop only strictly smaller values, `dq[-1] < x`, so that the deque holds one copy for every occurrence. Both are correct, and the version with indices is easier to explain.

### Interview level

The code in this section uses the class `Node` and the helpers `build` and `to_list` from the program above.

**Exercise 112.15 (coding).** Two numbers are stored as lists of digits, with the *last* digit first, so 2, 4, 3 means 342. Return their sum in the same form.

*Solution.* This is addition as learned at school, and the digits are already in the convenient order. Add the two digits and the carry, write the last digit of the result, and carry the rest. Example: 2, 4, 3 plus 5, 6, 4 is $342+465=807$, stored as 7, 0, 8. The loop continues while *any* of three things remains: digits in the first list, digits in the second, or a carry. Forgetting the last one loses the leading 1 of $5+5=10$.

```python
import random as _g112r, itertools as _g112it
from collections import deque, OrderedDict
_g112rng = _g112r.Random(112)

def g112_add(a, b):
    dummy = tail = Node(0); carry = 0
    while a or b or carry:
        carry += (a.val if a else 0) + (b.val if b else 0)
        tail.next = tail = Node(carry % 10); carry //= 10
        a, b = a and a.next, b and b.next
    return dummy.next

digits = lambda n: [int(c) for c in reversed(str(n))]
assert to_list(g112_add(build([2, 4, 3]), build([5, 6, 4]))) == [7, 0, 8]
for _ in range(300):
    x, y = _g112rng.randrange(10 ** _g112rng.randint(1, 6)), _g112rng.randrange(10 ** _g112rng.randint(1, 6))
    assert to_list(g112_add(build(digits(x)), build(digits(y)))) == digits(x + y)
```

The line `tail.next = tail = Node(...)` works in Python because the targets are assigned from left to right: first the old tail gets its successor, then `tail` moves. Write two lines if you are not sure of this in another language.

**Exercise 112.16 (coding).** (a) Rotate a list to the right by $k$ places, where $k$ may be larger than the length. (b) Rearrange a list so that the nodes at positions 1, 3, 5, … come first, followed by those at positions 2, 4, 6, ….

*Solution.* (a) Rotating by the full length changes nothing, so use $k \bmod L$. Connect the last node to the head, which gives a ring. Then cut the ring after node $L-k$. For 1, 2, 3, 4, 5 and $k=2$, cut after node 3, and the list is 4, 5, 1, 2, 3. (b) Build two chains in one pass, one for odd and one for even positions, and join them at the end.

```python
def g112_rotate(head, k):
    if not head: return head
    length, last = 1, head
    while last.next: last = last.next; length += 1
    last.next = head                                   # close the ring
    for _ in range(length - k % length): last = last.next
    head, last.next = last.next, None                  # cut it
    return head

def g112_odd_even(head):
    if not head: return head
    odd, even, first_even = head, head.next, head.next
    while even and even.next:
        odd.next = odd = even.next
        even.next = even = odd.next
    odd.next = first_even
    return head

for n in range(9):
    a = list(range(n))
    assert to_list(g112_odd_even(build(a))) == a[::2] + a[1::2]
    for k in range(12):
        s = n - k % n if n else 0
        assert to_list(g112_rotate(build(a), k)) == a[s:] + a[:s]
```

**Exercise 112.17 (coding).** The numbers in `pushed` are all different and are pushed in this order. Pops may happen at any time. Can the numbers leave the stack in the order `popped`?

*Solution.* Simulate. After each push, pop as long as the top is the next number wanted. Popping at once is never a mistake: the wanted number must leave before anything else can, and if we pushed another number first, that one would lie on top of it and would have to leave earlier. The order is possible if the stack is empty at the end. For the pushes 1, 2, 3, the order 3, 1, 2 is impossible: when 3 leaves first, 2 lies above 1.

```python
def g112_valid_sequences(pushed, popped):
    stack, wanted = [], iter(popped)
    target = next(wanted, None)
    for x in pushed:
        stack.append(x)
        while stack and stack[-1] == target: stack.pop(); target = next(wanted, None)
    return not stack

def g112_all_orders(items, stack=(), out=()):
    if not items and not stack: yield out; return
    if items: yield from g112_all_orders(items[1:], stack + (items[0],), out)
    if stack: yield from g112_all_orders(items, stack[:-1], out + (stack[-1],))

for n in range(1, 7):
    possible = set(g112_all_orders(tuple(range(n))))
    assert all(g112_valid_sequences(range(n), p) == (p in possible) for p in _g112it.permutations(range(n)))
assert len(set(g112_all_orders((1, 2, 3)))) == 5
```

For three numbers, 5 of the 6 orders are possible. The counts 1, 2, 5, 14, … are the Catalan numbers.

**Exercise 112.18 (coding).** A processor runs one function at a time. A log contains entries (function, "start" or "end", time). An entry "end" at time $t$ means the end of time unit $t$. Functions can call each other and themselves. How long does each function run, without the time of the functions it calls?

*Solution.* Calls are nested, so a stack holds the open calls, and the top one is running. At every event, the time since the last event belongs to the function on top. The only difficulty is the one unit between the two kinds of entries: "start at 5" means the beginning of unit 5, and "end at 5" means the beginning of unit 6. Converting every end to $t+1$ at once removes all special cases.

```python
def g112_exclusive_time(n, log):
    total, stack, last = [0] * n, [], 0
    for f, kind, t in log:
        now = t if kind == "start" else t + 1
        if stack: total[stack[-1]] += now - last
        last = now
        if kind == "start": stack.append(f)
        else: stack.pop()
    return total

assert g112_exclusive_time(2, [(0, "start", 0), (1, "start", 2), (1, "end", 5), (0, "end", 6)]) == [3, 4]
for _ in range(300):                                   # build a random run unit by unit, then compare
    log, true, stack, t = [], [0] * 3, [], 0
    for _ in range(12):
        if not stack or _g112rng.random() < .4:
            stack.append(_g112rng.randrange(3)); log.append((stack[-1], "start", t))
        true[stack[-1]] += 1
        if _g112rng.random() < .4: log.append((stack.pop(), "end", t))
        t += 1
    while stack:
        true[stack[-1]] += 1; log.append((stack.pop(), "end", t)); t += 1
    assert g112_exclusive_time(3, log) == true
```

In the example, function 0 runs in the units 0, 1 and 6, and function 1 in the units 2 to 5. A profiler that reports "self time" does the same calculation.

**Exercise 112.19 (coding).** Remove letters from a string so that every letter that occurs remains exactly once, and the result is the first possible one in alphabetical order. For `cbacdcbc` the answer is `acdb`.

*Solution.* This is the idea of "remove $k$ digits" with an extra condition. Build the result as a stack. A new letter that is already in the result is skipped. Otherwise, remove the top while it is larger than the new letter *and occurs again later*. A letter that does not occur again must stay. Without this condition we would lose it for ever.

For `cbacdcbc`: `c`; then `b` removes `c`, which occurs again; `a` removes `b`; then `c` and `d` are added; the next `c` is skipped; `b` cannot remove `d`, because no other `d` follows; the last `c` is skipped. The result is `acdb`.

```python
def g112_unique_letters(s):
    last = {ch: i for i, ch in enumerate(s)}
    stack = []
    for i, ch in enumerate(s):
        if ch in stack: continue
        while stack and stack[-1] > ch and last[stack[-1]] > i: stack.pop()
        stack.append(ch)
    return "".join(stack)

assert g112_unique_letters("cbacdcbc") == "acdb"
for _ in range(500):
    s = "".join(_g112rng.choice("abcd") for _ in range(_g112rng.randint(0, 8)))
    k = len(set(s))
    assert g112_unique_letters(s) == min(t for t in map("".join, _g112it.combinations(s, k)) if len(set(t)) == k)
```

The stack holds at most 26 different letters, so `ch in stack` costs constant time. For a larger alphabet, keep a set beside the stack.

**Exercise 112.20 (coding).** Does an array contain positions $i< j< k$ with $a_i< a_k< a_j$? This is called a 132 pattern: small, large, middle.

*Solution.* Scan from the right, and look for the small value last. While scanning, keep `middle`, the largest value that can be the *middle* of a pair (large, middle), which means that a larger value stands somewhere to its left among those already seen. If the current value is smaller than `middle`, we have all three.

How is `middle` found? Keep a stack of values that have not yet found a larger one to their left. A new value removes all smaller ones from the stack, and each removed value can now be the middle, with the new value as the large one. Values leave the stack in increasing order, so the last one removed is the largest. For 3, 1, 4, 2, from the right: 2 is pushed; 4 removes 2, so `middle` is 2; 1 is smaller than 2, and the pattern is 1, 4, 2.

```python
def g112_has_132(a):
    stack, middle = [], float("-inf")
    for x in reversed(a):
        if x < middle: return True
        while stack and stack[-1] < x: middle = stack.pop()
        stack.append(x)
    return False

assert g112_has_132([3, 1, 4, 2]) and not g112_has_132([1, 2, 3, 4])
for _ in range(1500):
    a = [_g112rng.randint(0, 6) for _ in range(_g112rng.randint(0, 7))]
    assert g112_has_132(a) == any(x < z < y for x, y, z in _g112it.combinations(a, 3))
```

Why does `middle` never fall? If $x$ is not smaller than `middle`, only values smaller than $x$ are removed. A value still on the stack is at least as large as everything that was removed before, because removing stopped there.

**Exercise 112.21 (coding).** People with different heights stand in a line and look to the right. Person $i$ can see person $j$ if everyone between them is shorter than both. How many people does each person see?

*Solution.* Person $i$ sees a rising sequence to the right, up to and including the first person who is taller than $i$. Scan from the right with a stack of candidates. Everybody shorter than $i$ on the stack is seen, and is removed, because $i$ now hides them from everybody further left. If somebody remains on the stack, this is the first taller person, who is seen as well. For 5, 1, 2, 3, 6: person 5 sees 1, 2, 3 and 6, four people. Person 1 sees only 2.

```python
def g112_visible(h):
    out, stack = [0] * len(h), []
    for i in range(len(h) - 1, -1, -1):
        while stack and stack[-1] < h[i]: stack.pop(); out[i] += 1
        out[i] += bool(stack)
        stack.append(h[i])
    return out

assert g112_visible([5, 1, 2, 3, 6]) == [4, 1, 1, 1, 0]
for _ in range(500):
    h = _g112rng.sample(range(20), _g112rng.randint(0, 8))
    assert g112_visible(h) == [sum(max(h[i + 1:j], default=-1) < min(h[i], h[j]) for j in range(i + 1, len(h)))
                               for i in range(len(h))]
```

This shows a third way to use a monotonic stack. Earlier, the answer was the element that causes the removal, or the element left on top. Here it is the *number* of removals.

**Exercise 112.22 (coding).** Cars at different positions drive in the same direction towards a goal at position $T$, each with its own speed. A car that catches up with a slower one stays behind it. Cars that arrive together form a fleet. How many fleets arrive?

*Solution.* Compute for each car the time it would need alone, $(T-\text{position})/\text{speed}$. Go through the cars from the one nearest to the goal backwards. If a car needs no more time than the fleet in front of it, it catches up and joins, and the time of the fleet does not change. If it needs more time, it starts a new fleet. So we count how often the largest time so far is exceeded. For $T=12$, positions 10, 8, 5 and speeds 2, 4, 1, the times are 1, 1 and 7. There are two fleets.

```python
from fractions import Fraction

def g112_fleets(target, cars):
    fleets, slowest = 0, -1
    for position, speed in sorted(cars, reverse=True):
        time = Fraction(target - position, speed)
        if time > slowest: fleets += 1; slowest = time
    return fleets

assert g112_fleets(12, [(10, 2), (8, 4), (5, 1)]) == 2
assert g112_fleets(12, [(10, 2), (8, 4), (0, 1), (5, 1), (3, 3)]) == 3
```

The usual solution keeps a stack of times. Only its top is ever used, so one variable is enough. Noticing this is a good sign in an interview. Exact fractions avoid a wrong result when two times are equal but rounded differently.

**Exercise 112.23 (coding).** Design a counter for page views with `hit(t)` and `count(t)`, the number of hits in the last 300 seconds. Times are whole seconds and never decrease. Then change it so that the memory does not grow with the number of hits.

*Solution.* The direct version is a queue of times. Remove times that are at most $t-300$ from the front. It is exact, but a million hits per second mean 300 million entries. The second version uses 300 buckets, one for each value of $t \bmod 300$. A bucket stores the second it belongs to and a count. If the second is not the current one, the bucket is old, so reset it to zero before adding.

```python
class G112HitCounter:
    def __init__(self, window=300):
        self.window, self.second, self.hits = window, [None] * window, [0] * window
    def hit(self, t):
        i = t % self.window
        if self.second[i] != t: self.second[i], self.hits[i] = t, 0
        self.hits[i] += 1
    def count(self, t):
        return sum(h for s, h in zip(self.second, self.hits) if s is not None and t - self.window < s <= t)

for _ in range(100):
    c, times, t = G112HitCounter(10), [], 0
    for _ in range(80):
        t += _g112rng.choice([0, 0, 1, 1, 2, 15])
        if _g112rng.random() < .7: c.hit(t); times.append(t)
        assert c.count(t) == sum(t - 10 < x <= t for x in times)
```

Now `hit` is constant time and `count` reads 300 buckets, whatever the traffic. Follow-up questions are likely. With times in milliseconds, wider buckets give an approximate answer, wrong by at most one bucket. With several servers, each keeps its own buckets, and the counts for the same second are added.

**Exercise 112.24 (coding).** Design tic-tac-toe on an $n\times n$ board. `move(row, col, player)` returns the player if this move wins, and 0 otherwise. All moves are legal. A move should cost $O(1)$.

*Solution.* Checking the row, the column and the diagonals after each move costs $O(n)$. But the cells themselves are never needed. A line is won when one player has filled all $n$ places of it. Let player 1 add $+1$ and player 2 add $-1$ to the sum of the row, the column, and a diagonal if the cell lies on it. The sum of a line reaches $+n$ or $-n$ only if all $n$ cells belong to the same player, since every other filling has a smaller absolute value.

```python
class G112TicTacToe:
    def __init__(self, n): self.n, self.rows, self.cols, self.diag, self.anti = n, [0] * n, [0] * n, 0, 0
    def move(self, r, c, player):
        step = 1 if player == 1 else -1
        self.rows[r] += step; self.cols[c] += step
        self.diag += step * (r == c)
        self.anti += step * (r + c == self.n - 1)
        won = max(map(abs, (self.rows[r], self.cols[c], self.diag, self.anti))) == self.n
        return player if won else 0

for _ in range(500):
    n = _g112rng.randint(1, 4); game = G112TicTacToe(n); board = [[0] * n for _ in range(n)]
    cells = _g112rng.sample([(r, c) for r in range(n) for c in range(n)], n * n)
    for turn, (r, c) in enumerate(cells):
        p = turn % 2 + 1; board[r][c] = p
        lines = board + list(zip(*board)) + [[board[i][i] for i in range(n)], [board[i][n - 1 - i] for i in range(n)]]
        won = any(all(x == p for x in line) for line in lines)
        assert game.move(r, c, p) == (p if won else 0)
        if won: break
```

If moves could be illegal, the board would have to be stored after all, to detect that a cell is occupied.

**Exercise 112.25 (coding).** Design the game *snake*. The snake starts with length 1 in the corner $(0,0)$ and moves one cell per step. Food appears in a given order, and the next piece appears after the previous one is eaten. Eating makes the snake one cell longer. Return the score after each move, or $-1$ if the snake leaves the board or hits itself.

*Solution.* The body is a queue of cells. The head enters at one end, and the tail leaves at the other. To test for a collision in constant time, keep the same cells in a set as well. The order of the steps matters. If nothing is eaten, the tail leaves *before* the collision test, because the head may move into the cell that the tail is just leaving.

```python
class G112Snake:
    def __init__(self, rows, cols, food):
        self.rows, self.cols, self.food, self.score = rows, cols, deque(food), 0
        self.body, self.cells = deque([(0, 0)]), {(0, 0)}
    def move(self, direction):
        dr, dc = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}[direction]
        head = (self.body[0][0] + dr, self.body[0][1] + dc)
        if self.food and self.food[0] == head: self.food.popleft(); self.score += 1
        else: self.cells.remove(self.body.pop())                 # the tail leaves first
        if not (0 <= head[0] < self.rows and 0 <= head[1] < self.cols) or head in self.cells: return -1
        self.body.appendleft(head); self.cells.add(head)
        return self.score

g = G112Snake(2, 2, [(0, 1), (1, 1), (1, 0)])
assert [g.move(d) for d in "RDLU"] == [1, 2, 3, 3]          # the head follows the tail around the square
g = G112Snake(2, 3, [(0, 1)])
assert [g.move(d) for d in "RRR"] == [1, 1, -1]             # out of the board
```

In the first test, the snake fills all four cells, and its fourth move enters the cell that the tail leaves. With the two steps exchanged, the game would end there wrongly.

**Exercise 112.26 (coding, machine learning).** A reinforcement-learning agent stores its last $N$ transitions in a ring buffer that overwrites the oldest ones. For training we need random sequences of $L$ consecutive transitions. Which start positions are allowed?

*Solution.* Let the buffer be full and let `next` be the place that will be written next. This place holds the *oldest* transition, and the place before it the newest. A sequence that passes over this border would join the newest transition to the oldest, two moments that are $N$ steps apart. The program would run without an error, and the training data would be wrong. So count from the oldest: the start may have age position $0,1,\dots,N-L$, and the place in the array is that number plus `next`, modulo $N$.

```python
class G112Replay:
    def __init__(self, capacity): self.data, self.next, self.size = [None] * capacity, 0, 0
    def add(self, x):
        self.data[self.next] = x
        self.next = (self.next + 1) % len(self.data); self.size = min(self.size + 1, len(self.data))
    def sample(self, length, rng):
        if length > self.size: raise ValueError("not enough data")
        oldest = (self.next - self.size) % len(self.data)
        start = oldest + rng.randrange(self.size - length + 1)
        return [self.data[(start + i) % len(self.data)] for i in range(length)]

buffer = G112Replay(7); starts = set()
for t in range(40):
    buffer.add(t)
    if t >= 2:
        s = buffer.sample(3, _g112rng); assert s == [s[0], s[0] + 1, s[0] + 2] and s[0] > t - 7
for _ in range(500): starts.add(buffer.sample(3, _g112rng)[0])
assert starts == set(range(33, 38))
```

A second border is the end of an episode. A sequence must not join the last step of one episode to the first step of the next, unless the model receives a flag and resets its state there.

**Exercise 112.27 (design).** Your LRU cache works in one thread. It will now store feature vectors for a prediction service with many threads. What do you change, and how do you find out whether LRU is the right policy?

*Solution.* *Correctness first.* Even `get` changes the list, so two threads that only read can damage the links. A single lock around every operation is correct and simple. Measure it before doing anything more complicated.

*Then contention.* If threads wait for the lock too often, divide the keys by their hash over, say, 16 independent caches with a lock each. Each part removes its own oldest entry, so the policy is only approximately LRU for the whole. Another method does not move an entry on every read, but sets a "recently used" bit. The entry gets a second chance when it would be removed. This is the CLOCK policy.

*Freshness.* Features change. Give each entry an expiry time, and treat an expired entry as missing. Decide what happens when many requests miss the same key at the same moment. One of them should fetch the value while the others wait. Otherwise the database receives a burst of equal requests.

*Size.* Limit the cache by bytes and not by the number of entries if vectors have different sizes.

*Is LRU right?* Record a sample of real requests, and replay it through LRU, a frequency-based policy such as LFU (Chapter 129), and Belady's rule. Belady's rule shows the best hit rate that any policy could reach with this capacity when all entries have the same size. If LRU is close to it, a better policy cannot help, and only more memory can. A weakness of LRU to look for is a long scan, for example a nightly job that reads every user once. It pushes out all the popular entries.

The next block recomputes the small examples of this chapter, so that a wrong digit in the text would stop it.

```python
def g112_check_examples():
    vals = lambda h: to_list(h)
    assert vals(reverse_between(build([1, 2, 3, 4, 5]), 2, 4)) == [1, 4, 3, 2, 5]
    assert vals(reverse_k_group(build([1, 2, 3, 4, 5]), 2)) == [2, 1, 4, 3, 5]
    assert middle(build([1, 2, 3, 4])).val == 3
    assert vals(merge_sorted(build([1, 4]), build([2, 3, 6]))) == [1, 2, 3, 4, 6]
    shared = build([8, 9]); a, b = build([1, 2]), build([5]); a.next.next = shared; b.next = shared
    p, q, moves = a, b, 0
    while p is not q: p, q, moves = p.next if p else b, q.next if q else a, moves + 1
    assert moves == 6 and p is shared                       # five links and one switch of lists
    cache, order = OrderedDict(), []
    def use(k):
        cache[k] = 1; cache.move_to_end(k)
        if len(cache) > 2: cache.popitem(last=False)
        order.append("".join(reversed(cache)))
    for k in "ABAC": use(k)
    assert order == ["A", "BA", "AB", "CA"]
    assert decode_string("3[a2[c]]") == "accaccacc"
    assert next_greater([4, 2, 3, 1, 5]) in ([5, 3, 5, 5, -1], [5, 3, 5, 5, None])
    st, seen = [], []
    for x in [2, 1, 2, 4, 3]:
        while st and st[-1] < x: st.pop()
        st.append(x); seen.append(list(st))
    assert seen == [[2], [2, 1], [2, 2], [4], [4, 3]]
    st, rows, h = [], [], [3, 5, 4, 2, 0]
    for i, x in enumerate(h):
        while st and h[st[-1]] >= x:
            y = h[st.pop()]; w = i - st[-1] - 1 if st else i; rows.append((i, y, w, y * w))
        st.append(i)
    assert rows == [(2, 5, 1, 5), (3, 4, 2, 8), (3, 3, 3, 9), (4, 2, 4, 8)]
    h = [4, 1, 3, 0, 2]; assert trap(h) == 4
    run = list(_g112it.accumulate(h[:0:-1], max)); assert run == [2, 2, 3, 3] and [m - x for m, x in zip(run, h[:0:-1])] == [0, 2, 0, 2]
    assert sum_subarray_mins([3, 1, 2]) == 9 and sum_subarray_mins([2, 2]) == 6
    keep = lambda s, k: min(int("".join(c)) for c in _g112it.combinations(s, len(s) - k))
    assert keep("5293", 2) == 23 and keep("1002", 1) == 2
    P = [0] + list(_g112it.accumulate([4, -3, 2, 3])); assert P == [0, 4, 1, 3, 6]
    dq, rows = deque(), []
    for j, x in enumerate(P):
        cut = []
        while dq and x - P[dq[0]] >= 5: cut.append(j - dq.popleft())
        while dq and P[dq[-1]] >= x: dq.pop()
        dq.append(j); rows.append((cut, list(dq)))
    assert rows == [([], [0]), ([], [0, 1]), ([], [0, 2]), ([], [0, 2, 3]), ([4, 2], [3, 4])]
    seq = [1, 2, 3, 4, 5, 3, 4, 5]; assert seq[3] == seq[6] == 4 and seq[4:7] == [5, 3, 4] and seq[2] == seq[5]
    from math import gcd
    assert (gcd(18, 27), gcd(12, 9), gcd(9, 4)) == (9, 3, 1)
    req = [1, 2, 3, 1, 2, 3]
    def misses(belady):
        c, m = [], 0
        for i, x in enumerate(req):
            if x in c: c.remove(x)
            else:
                m += 1
                if len(c) == 2:
                    nxt = lambda y: req.index(y, i) if y in req[i:] else 99
                    c.remove(max(c, key=nxt) if belady else c[0])
            c.append(x)
        return m
    assert (misses(False), misses(True)) == (6, 4)
    def window_max_values(a, k):
        dq, out = deque(), []
        for i, x in enumerate(a):
            while dq and dq[-1] <= x: dq.pop()
            dq.append(x)
            if i >= k and dq[0] == a[i - k]: dq.popleft()
            if i >= k - 1: out.append(dq[0])
        return out
    assert window_max_values([4, 4, 1], 2) == [4, 1]
    s = []; [s.append(x) for x in (1, 2)]; got = [s.pop()]; s.append(3); got += [s.pop(), s.pop()]; assert got == [2, 3, 1]
    for _ in range(500):                                    # shunting-yard against exact evaluation
        def expr(d):
            if d == 0: return str(_g112rng.randint(0, 9))
            return "(" + expr(d - 1) + _g112rng.choice("+-*") + expr(d - 1) + ")" if _g112rng.random() < .5 else expr(d - 1) + _g112rng.choice("+-*") + expr(d - 1)
        e = expr(3); assert shunting_yard(e) == eval(e)
    assert abs(2 * sum(1 / i for i in range(1, 9)) - 5.4) < 0.05 and abs(sum(1 / i for i in range(1, 9)) - 2.7) < 0.05
    def phases(seq, k):
        out = [[]]
        for x in seq:
            if len(set(out[-1]) | {x}) > k: out.append([])
            out[-1].append(x)
        return out
    assert phases([1, 2, 1, 3, 3, 2, 1], 2) == [[1, 2, 1], [3, 3, 2], [1]]
    dup, walk = [1, 3, 4, 2, 2], [0]
    for _ in range(6): walk.append(dup[walk[-1]])
    assert walk == [0, 1, 3, 2, 4, 2, 4]
    small = SmallLRU(2)
    small.put('A', 1); small.put('B', 2); assert small.get('A') == 1
    small.put('C', 3); assert small.get('B') is None and small.get('A') == 1 and small.get('C') == 3
    return 'small examples confirmed'

print(g112_check_examples())
```

## Fundamentals and follow-up

### Stacks and monotonic order

**Fundamentals.** Starting from an empty stack, push 3, push 7, pop once and push 4. What will the next pop return?

**Follow-up.** Find the next strictly greater element for every entry of $[2,2,3,1]$ using a left-to-right stack. Explain the comparison.

### Worked solutions

**Fundamentals.** It returns 4. The earlier pop removed 7 and left 3 below the newest item.

**Follow-up.** Keep unresolved indices on a stack. On reading a new value, pop and answer each top with a strictly smaller value. The second 2 leaves the first unresolved, then 3 resolves both. No later value is greater than 3 or the final 1. The outputs are 3, 3, absent, absent. Each index is pushed and popped at most once.

## Further reading

Robert Floyd's cycle-finding algorithm as described by Donald Knuth, *The Art of Computer Programming*, volume 2, section 3.1, exercise 6; Richard Brent, "An improved Monte Carlo factorization algorithm" (BIT, 1980), for Brent's alternative. Edsger Dijkstra's shunting-yard algorithm (Mathematisch Centrum report MR 35, 1961). Thomas Cormen et al., *Introduction to Algorithms* (4th edition, 2022), chapter 10 (elementary data structures). Antti Laaksonen, *Competitive Programmer's Handbook* (2018), on stack-based algorithms and the nearest smaller elements problem. Chapter 64 of the ML part connects algorithmic contracts to ML applications.

**Primary course material (Appendix G).** [G03: Open Data Structures (pseudocode edition)](source:G03); [G04: Competitive Programmer's Handbook](source:G04).
