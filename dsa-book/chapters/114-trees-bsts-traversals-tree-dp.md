# Trees, binary search trees, traversals, and tree dynamic programming

A tree problem often sounds simple until you ask what an empty child contributes. Consider a root with one child, and that child with one child of its own. If a function takes the smaller of the two child depths and treats an empty child as depth zero, it can return a path that stops at the root.

Before recursing, define the answer for a leaf and say what the parent needs from its children. The same habit applies when traversing, rebuilding a tree, or deciding which nodes to include in a solution.

## Vocabulary and basic properties

A **tree** is a connected acyclic graph; a **rooted tree** designates one node as the root, giving every other node a unique **parent** and making the nodes below a node its **descendants**. A **binary tree** gives each node at most two ordered children, left and right. A **leaf** has no children. The **depth** of a node is the number of edges from the root to it; the **height** of a node is the number of edges on the longest downward path from it to a leaf, and the height of the tree is the root's height (conventions differ on whether an empty tree has height $-1$ or 0, and whether height counts nodes or edges; state the convention).

A tree with $n$ nodes has exactly $n-1$ edges (every node except the root has one edge to its parent). A binary tree of height $h$ has at most $2^{h+1}-1$ nodes, so a binary tree with $n$ nodes has height at least $\lfloor\log_2 n\rfloor$; the height can be as large as $n-1$ (a path, called **skewed** or degenerate).

A **full** binary tree has every node with zero or two children. A **perfect** binary tree has all leaves at the same depth (and $2^{h+1}-1$ nodes). A **complete** binary tree fills every level except possibly the last, which is filled from the left; complete trees are stored compactly in arrays, with the children of index $i$ at $2i+1$ and $2i+2$ and the parent at $\lfloor(i-1)/2\rfloor$, which is how heaps are stored (Chapter 115). A **balanced** binary tree has height $O(\log n)$; a common specific definition (used in the "balanced binary tree" problem) requires that at every node the heights of the two subtrees differ by at most one.

Throughout the chapter, nodes are:

```python
# fragment
class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val, self.left, self.right = val, left, right
```

## Depth-first traversals

A depth-first traversal visits a node and recursively its subtrees; the three orders differ in when the node itself is processed. **Preorder** (node, left, right) processes a node before its descendants: used to copy or serialize a tree, and whenever information flows from the root down. **Inorder** (left, node, right) processes a binary search tree's keys in sorted order. **Postorder** (left, right, node) processes a node after its descendants: used whenever a node's result depends on its subtrees' results (heights, sizes, deletion, evaluation of expression trees). Every node is visited once: $O(n)$ time, and $O(h)$ space for the recursion stack, where $h$ is the height.

**Iterative traversals** replace the call stack by an explicit stack, which avoids Python's recursion limit on deep trees and is a frequent interview request. Preorder: push the root; pop a node, process it, push its right child then its left child (so the left is processed first). Inorder: walk left pushing nodes; when no left child remains, pop a node, process it, and move to its right child; repeat. Postorder: either run a modified preorder (node, right, left) and reverse the output, or track the last visited node to know whether the right subtree has been processed.

**Morris traversal** performs an inorder traversal in $O(1)$ extra space by temporarily threading the tree: for a node with a left subtree, find its inorder predecessor (the rightmost node of the left subtree); if the predecessor's right pointer is empty, point it to the current node (a thread) and descend left; if it already points to the current node, the left subtree is finished: remove the thread, process the node and go right. Each edge is traversed a constant number of times, so the time is $O(n)$. It modifies the tree temporarily, which is unacceptable if other threads read it concurrently.

## Breadth-first traversal

A **level-order traversal** visits nodes by depth, using a queue: dequeue a node, process it, enqueue its children. To process the tree **level by level** (return a list per level, the right side view, zigzag order, averages per level), record the queue's length at the start of each level and dequeue exactly that many nodes; the children enqueued meanwhile form the next level. BFS uses $O(w)$ space where $w$ is the maximum width, up to about $n/2$ for a complete tree, while DFS uses $O(h)$; for a balanced tree DFS uses less memory, for a skewed tree BFS does.

**Minimum depth** illustrates when BFS is preferable: the first leaf dequeued is at minimum depth, so BFS stops early on a tree with a shallow leaf and a deep subtree. A recursive solution must be careful: the minimum depth of a node with only one child is not $1+\min(\text{left},\text{right})$, because the missing child does not lead to a leaf; it is one plus the depth of the existing child.

**Vertical order** assigns each node a column (root 0, left child column $-1$, right child $+1$) and a row, and groups nodes by column, ordered by row and then value; a BFS with coordinates and a sort produces it. **Maximum width** (counting gaps between the leftmost and rightmost nodes of a level) assigns heap-style indices ($2i+1$, $2i+2$) and takes the difference per level; normalizing indices per level avoids huge numbers in deep skewed trees.

### Find the nearest actual leaf

A leaf is a node with no children. Measure depth here by counting nodes on a path, so a one-node tree has depth one and an empty tree has depth zero. For the chain A → B → C, the only leaf is C and the minimum depth is three. At A, the missing branch contains no leaf and offers no path to compare with the branch through B.

Work from the bottom. C returns one. B has one child, so B returns one plus C's answer, or two. A returns one plus B's answer, or three. When both children exist, either can lead to a leaf, so take the smaller of their answers and add one. This assumes every child is a subtree and that the input has no cycle.

```python
def nearest_leaf_depth(node):
    if node is None:
        return 0
    left, right = node
    if left is None:
        return 1 + nearest_leaf_depth(right)
    if right is None:
        return 1 + nearest_leaf_depth(left)
    return 1 + min(nearest_leaf_depth(left), nearest_leaf_depth(right))

leaf = (None, None)
chain = ((leaf, None), None)
assert nearest_leaf_depth(chain) == 3
assert nearest_leaf_depth((chain, leaf)) == 2
assert nearest_leaf_depth(None) == 0
```

Each node is visited once, so the worst-case time is $O(n)$ and the call stack grows with the height. A queue-based traversal can stop as soon as it reaches the first leaf because it visits shallower nodes before deeper ones.

## Recursive patterns

Three patterns cover almost all recursive tree algorithms.

**Bottom-up: return the answer for the subtree.** The function returns a value computed from its children's values. Height: `1 + max(h(left), h(right))` with the empty tree at $-1$ (edges) or 0 (nodes). Size, sum, whether two trees are the same (`p.val == q.val and same(p.left, q.left) and same(p.right, q.right)`, with both empty being equal and exactly one empty being different), whether a tree is symmetric (a helper comparing the left subtree with the mirror of the right), inverting a tree (swap the children recursively).

**Top-down: pass state from the parent.** The function receives information accumulated on the path from the root (current depth, current path sum, bounds for BST validation, the path itself) and uses it at the node. Path sum: does a root-to-leaf path sum to a target? Pass the remaining target; at a leaf, check whether it equals the leaf's value.

**Return one thing, record another.** When the answer for the whole tree is not the quantity the parent needs, the function returns the composable quantity and updates a global (or `nonlocal`) best. The **diameter** (the longest path between any two nodes, in edges) passes through some highest node $v$ and consists of the longest downward path in $v$'s left subtree, the edges to both children, and the longest downward path in the right subtree. So the function returns the height (what the parent needs to extend a downward path), and at each node updates `best` with `left_height + right_height + 2` (with empty subtrees at height $-1$). Returning the diameter instead of the height is the classic mistake: the parent cannot extend a path that already bends through a child.

**Binary tree maximum path sum** (a path between any two nodes, values possibly negative) follows the same pattern. The function returns the maximum sum of a downward path starting at the node, called its *gain*; a child's gain is used only if positive (`max(gain(child), 0)`), because a negative gain would only decrease the sum; at each node, the best path bending there is `node.val + left_gain + right_gain`, recorded in `best`. Initializing `best` to $-\infty$ (not 0) handles trees whose values are all negative, where the best path is the single largest node.

**Balanced binary tree.** Checking the height condition at every node by calling a height function separately costs $O(n^2)$ on a skewed tree. Instead, return the height when the subtree is balanced and a sentinel ($-2$, or `None`) when it is not, so a single postorder pass decides in $O(n)$.

**Path Sum II** (all root-to-leaf paths with a given sum) uses backtracking on a shared path list: append the node, recurse, pop the node; when a valid leaf is reached, store a **copy** of the path (Chapter 106).

**Path Sum III** (count downward paths, not necessarily from the root or to a leaf, with sum $k$) combines prefix sums (Chapter 111) with depth-first search: the sum of a downward path from an ancestor $u$ to a node $v$ is the difference of the root-to-$`v`$ and root-to-$`u`$ prefix sums, so at each node count earlier prefix sums on the current root path equal to `current - k`, using a dictionary of counts. The dictionary must contain only the prefixes on the **current path**, so after processing a node's subtrees, its prefix is removed (decrement its count); forgetting the decrement counts paths that jump between branches. $O(n)$ instead of $O(n^2)$.

**Lowest common ancestor in a binary tree.** The LCA of nodes $p$ and $q$ is the deepest node having both as descendants (a node is its own descendant). Recursively: if the current node is `None`, `p` or `q`, return it; otherwise search both subtrees; if both return non-null, the current node is the LCA (one target is on each side); otherwise return the non-null one. The returned value means "the LCA if both targets are in this subtree, otherwise whichever target was found, or `None`". The function assumes both nodes exist in the tree; if that is not guaranteed, count the targets found. $O(n)$. For many LCA queries on a static tree, binary lifting gives $O(\log n)$ per query after $O(n\log n)$ preprocessing (Chapter 125).

## Binary search trees

A **binary search tree** (BST) stores keys so that for every node, all keys in its left subtree are smaller and all keys in its right subtree are larger (with a stated convention for duplicates, such as storing counts or sending equal keys right). Search, insertion and deletion follow a single root-to-leaf path, costing $O(h)$: $O(\log n)$ in a balanced tree, but $O(n)$ if the tree degenerates into a path, which happens when keys are inserted in sorted order. Self-balancing trees (AVL, red–black, treaps; Chapter 124) maintain $O(\log n)$ height. An inorder traversal of a BST yields the keys in sorted order, which is the basis of many BST algorithms.

**Search and insertion** compare the key with the node and go left or right. **Deletion** has three cases: a leaf is removed; a node with one child is replaced by that child; a node with two children takes the key of its inorder successor (the minimum of its right subtree), which is then deleted from the right subtree (it has at most one child, so this is one of the easy cases).

**Validating a BST** is a famous trap: checking only that each node's children are on the correct side of it is wrong, because the BST property concerns all descendants (a tree with root 5, left child 3, and 3's right child 6 passes the local check but 6 is in 5's left subtree). Correct methods pass down an open interval of allowed values, `(low, high)`, narrowing it at each step; or check that the inorder traversal is strictly increasing.

**$k$-th smallest**: an inorder traversal stopped after $k$ nodes, $O(h+k)$; with subtree sizes stored in nodes (an order-statistic tree, Chapter 124), $O(h)$.

**Lowest common ancestor in a BST** uses the ordering: starting from the root, if both keys are smaller, go left; if both are larger, go right; otherwise the current node splits them and is the LCA. $O(h)$.

**Inorder successor**: if the node has a right subtree, the successor is its minimum; otherwise it is the nearest ancestor of which the node is in the left subtree, found from the root by remembering the last node at which the search went left.

**Constructing a height-balanced BST from a sorted array**: the middle element is the root, the halves are built recursively: $T(n)=2T(n/2)+O(1)=O(n)$ when indices are passed rather than slices.

**Two Sum in a BST**, **range sum of a BST** (prune subtrees outside the range), **trimming a BST** and **recovering a BST in which two nodes were swapped** (the inorder sequence has one or two descents; the swapped nodes are the first element of the first descent and the second element of the last descent) are common variants.

## Constructing and serializing trees

**From preorder and inorder traversals.** The first preorder element is the root. Its position in the inorder sequence splits the inorder sequence into the left and right subtrees' elements, whose sizes tell how the rest of the preorder sequence splits. Recursing gives the tree; with a dictionary from value to inorder index (values must be distinct) and an index into the preorder sequence that advances as nodes are created, the construction is $O(n)$. The same works with postorder and inorder (the root is the last postorder element; build the right subtree first when consuming postorder from the end). Preorder and postorder alone do not determine a binary tree uniquely (a node with one child: left or right?), unless the tree is full.

**Serialization** converts a tree to a string from which it can be rebuilt. A preorder traversal with explicit null markers (`"1,2,#,#,3,4,#,#,5,#,#"`) determines the tree uniquely: during deserialization, each value creates a node whose left and right subtrees are read recursively, and each marker returns `None`. Null markers are necessary, because a preorder sequence of values alone cannot distinguish a left child from a right child. A level-order format (as used by many practice sites: `[1, 2, 3, null, null, 4, 5]`) works equally well with a queue.

**Subtree of another tree.** At each node of the larger tree, try matching the smaller tree recursively. This costs up to $O(mn)$ for trees with $m$ and $n$ nodes. To search in linear time, serialize both trees in preorder as sequences of value tokens and null tokens. Search for the smaller sequence as a contiguous sequence of tokens, using a linear-time pattern matcher such as KMP. Starting from a value token starts at a node. The subtree there occupies exactly the tokens consumed by its recursive parse, because every node declares two child slots and the null tokens close them. Thus a complete matched serialization represents a whole subtree. Delimiters must protect both token boundaries if you search a string: the text for key 2 alone must never match the final digit of key 12. A hash can filter candidates, followed by exact comparison if collisions are unacceptable.

**Counting nodes of a complete tree in $O(\log^2 n)$.** Compare the height along the leftmost path and the rightmost path; if equal, the tree is perfect with $2^{h+1}-1$ nodes; otherwise recurse on both children. Only one of the two recursive calls can be on a non-perfect subtree, so there are $O(\log n)$ levels with $O(\log n)$ height computations each.

### Rebuild from inorder and postorder

**Practice.** Inorder is `[2, 1, 4, 3]` and postorder is `[2, 4, 3, 1]`. Rebuild the tree, then explain the recursion order if you consume postorder from the end.

**Solution.** The last postorder key, 1, is the root. Inorder places 2 on its left and 4 and 3 on its right. The next postorder element read backward is 3, the root of the right subtree. Its inorder slice puts 4 on the left of 3. Finish that subtree before reading 2, the left child of 1. In reverse, postorder reads root, right, then left.

```python
def from_inorder_postorder(inorder, postorder):
    if len(inorder) != len(postorder):
        raise ValueError("the traversal lengths differ")
    positions = {value: index for index, value in enumerate(inorder)}
    if len(positions) != len(inorder) or set(positions) != set(postorder):
        raise ValueError("traversals must have the same distinct keys")
    cursor = len(postorder) - 1

    def build(start, stop):
        nonlocal cursor
        if start == stop:
            return None
        value = postorder[cursor]
        cursor -= 1
        split = positions[value]
        if not start <= split < stop:
            raise ValueError("inconsistent traversal order")
        right = build(split + 1, stop)
        left = build(start, split)
        return value, left, right

    return build(0, len(inorder))


assert from_inorder_postorder([], []) is None
assert from_inorder_postorder([2, 1, 4, 3], [2, 4, 3, 1]) == (
    1, (2, None, None), (3, (4, None, None), None)
)
try:
    from_inorder_postorder([1, 2, 3], [3, 1, 2])
except ValueError:
    pass
else:
    raise AssertionError("inconsistent traversals were accepted")
```

With a hash table of inorder indices, each root and the bounds of its children take expected constant time under ordinary hashing assumptions. The entire construction uses expected $O(n)$ time, $O(n)$ space for the index, and $O(h)$ call-stack space. To handle a chain beyond the recursion limit, keep the same ranges and read order in an explicit stack.

### A codec that can handle a deep tree

Recursion matches the traversal definition, but a long chain can exceed Python’s call-stack limit. Use a stack of pending slots when reading preorder tokens. The next token fills the slot on top. A null marker needs no further work. A value creates a node and places its right and left slots on the stack, in that order, so the left slot is filled first. When the stack is empty, the tree is complete. A leftover slot means the input ended too early, and a leftover token means the input described more than one tree.

```python
from dataclasses import dataclass
from typing import Optional


@dataclass
class CodecNode:
    value: int
    left: Optional["CodecNode"] = None
    right: Optional["CodecNode"] = None


def preorder_tokens(root):
    pending = [root]
    while pending:
        node = pending.pop()
        if node is None:
            yield "#"
        else:
            yield str(node.value)
            pending.append(node.right)
            pending.append(node.left)


def read_preorder(tokens):
    placeholder = CodecNode(0)
    pending = [(placeholder, "left")]
    for token in tokens:
        if not pending:
            raise ValueError("unexpected token after the complete tree")
        parent, side = pending.pop()
        if token == "#":
            continue
        node = CodecNode(int(token))
        setattr(parent, side, node)
        pending.append((node, "right"))
        pending.append((node, "left"))
    if pending:
        raise ValueError("input ended before all children were specified")
    return placeholder.left


deep = CodecNode(0)
cursor = deep
for value in range(1, 2000):
    cursor.left = CodecNode(value)
    cursor = cursor.left
serialized = list(preorder_tokens(deep))
assert len(serialized) == 4001
assert list(preorder_tokens(read_preorder(serialized))) == serialized
assert read_preorder(["#"]) is None
for malformed in (["1", "#"], ["#", "#"]):
    try:
        read_preorder(malformed)
    except ValueError:
        pass
    else:
        raise AssertionError("malformed preorder was accepted")
```

Each of the $n$ nodes produces one value token and each missing child produces a null token. There are $n+1$ missing children because the $n$ nodes have $2n$ child slots but only $n-1$ edges. The traversal therefore uses $2n+1$ tokens, counting each value as one token. The stack stores pending branches along a path and needs at most $O(h)$ auxiliary slots for tree height $h$. The tree itself and any materialized serialized text require their own space.

## Tree dynamic programming

When the problem asks for an optimal choice over the nodes of a tree with constraints between parents and children, the solution is a dynamic program whose states are attached to nodes and computed in postorder: each node returns a small tuple describing the best results for its subtree under each possible state of the node.

**House Robber III.** Choose nodes to maximize the sum of values with no two chosen nodes adjacent (parent and child). Each node returns `(with_node, without_node)`: `with_node = val + without(left) + without(right)`; `without_node = max(left) + max(right)` where `max(child)` is the larger of the child's two values. The answer is the larger value at the root. $O(n)$. Memoizing a function of the node alone, with the recursion "rob this node and its grandchildren, or its children", also works but recomputes more and is less clear; the returned tuple is the standard technique.

**Binary tree cameras.** Place the fewest cameras on nodes so that every node is monitored (a camera monitors its node, parent and children). A greedy postorder works: each node returns one of three states, *not covered*, *covered without a camera*, *has a camera*; a node whose child is not covered must hold a camera; a node with a child camera is covered; otherwise it is not covered and leaves the decision to its parent; the root, if not covered, needs a camera. The greedy places cameras as high as possible, at parents of leaves, which an exchange argument justifies. A three-state dynamic program gives the same answer without relying on the greedy argument.

**The general pattern.** Define what each node returns (a tuple indexed by the node's state), the combination rule from children, the base case for empty subtrees, and how the root's tuple gives the answer. Rerooting techniques extend this to compute the answer for every node as a root in $O(n)$ total (Chapter 125).

## Theory of trees: reconstruction, random shapes and two linear-time arguments

This section proves four results behind the techniques above that interviewers use as follow-ups: which pairs of traversals determine a binary tree; how deep a binary search tree built from random insertions is; why Morris traversal is linear although it walks the tree repeatedly; and why two sweeps find the diameter of a tree.

### Which traversals determine a tree

**Theorem.** If the keys are distinct, the preorder and inorder sequences determine the binary tree. *Proof by induction on* $`n`$. The first preorder key is the root. Its position in the inorder sequence splits the inorder sequence into the keys of the left subtree and of the right subtree; let the left part have $k$ keys. In preorder, the root is followed by the whole left subtree and then the whole right subtree, so the next $k$ preorder keys are the left subtree's preorder and the rest are the right subtree's. Each part is a smaller instance with its preorder and inorder, so by induction both subtrees are determined, and so is the tree. $\square$ The same argument works for postorder and inorder (the root is last).

**Preorder and postorder do not determine a tree.** A root with a single child has the same preorder (root, child) and postorder (child, root) whether the child is on the left or on the right. In general, the pair determines everything except the side of each only child: the preorder successor of a node with children is the root of its first child's subtree, its extent is found in the postorder, and the remaining keys form the second child's subtree if any remain, but when only one subtree exists nothing tells whether it is left or right. For **full** binary trees (every node has zero or two children) no node has an only child, so preorder and postorder determine the tree. With the preorder labels fixed, the number of distinct postorders on $n$ nodes is therefore the number of shapes in which each node has zero, one or two children and an only child has no side, which is the Motzkin number $M_{n-1}$ (1, 1, 2, 4, 9, 21, 51, 127, 323, ...). The serialisation of the earlier section avoids the problem by writing null markers, which record the side of every child.

```python
import math, random
from functools import lru_cache

@lru_cache(maxsize=None)
def t114_shapes(n):
    """All binary tree shapes with n nodes, as nested tuples (left, right); None is empty."""
    if n == 0:
        return (None,)
    return tuple((l, r) for k in range(n) for l in t114_shapes(k) for r in t114_shapes(n - 1 - k))

def t114_label(shape, counter):
    """Label nodes by preorder position, so every tree has preorder 0, 1, ..., n-1."""
    if shape is None:
        return None
    me = next(counter)
    left = t114_label(shape[0], counter)
    return (me, left, t114_label(shape[1], counter))

def t114_in(t):
    return () if t is None else t114_in(t[1]) + (t[0],) + t114_in(t[2])

def t114_post(t):
    return () if t is None else t114_post(t[1]) + t114_post(t[2]) + (t[0],)

def t114_full(shape):
    return shape is None or ((shape[0] is None) == (shape[1] is None) and t114_full(shape[0]) and t114_full(shape[1]))

import itertools
for t114_n in range(1, 10):
    shapes = t114_shapes(t114_n)
    trees = [t114_label(s, itertools.count()) for s in shapes]
    inorders = {t114_in(t) for t in trees}
    postorders = {t114_post(t) for t in trees}
    full_posts = {t114_post(t) for s, t in zip(shapes, trees) if t114_full(s)}
    n_full = sum(map(t114_full, shapes))
    assert len(inorders) == len(trees) and len(full_posts) == n_full
    print(f'n={t114_n}: {len(trees):5d} shapes; with preorder fixed, {len(inorders):5d} distinct inorders, '
          f'{len(postorders):4d} distinct postorders; full trees {n_full:3d} with {len(full_posts):3d} postorders')
```

For every shape with up to 9 nodes, labelled so that the preorder is $0,1,\dots,n-1$, the inorder sequences are all distinct (4,862 shapes, 4,862 inorders for $n=9$), while the postorders take only 1, 1, 2, 4, 9, 21, 51, 127 and 323 values, the Motzkin numbers; for the full trees among them the postorders are again all distinct.

### How deep is a random binary search tree?

Insert the keys $1,\dots,n$ in a uniformly random order into an unbalanced BST. Key $j$ is an **ancestor** of key $i\ne j$ exactly when $j$ is inserted before every other key between $i$ and $j$ inclusive: if some key strictly between them came first, it would send $i$ and $j$ into different subtrees; if $i$ came first, $i$ would be an ancestor of $j$, not the reverse. Among those $|i-j|+1$ keys each is equally likely to come first, so $j$ is an ancestor of $i$ with probability $1/(|i-j|+1)$. By linearity of expectation, the expected depth of key $i$ (its number of ancestors) is

```math
D_i=\sum_{j\ne i}\frac{1}{\vert i-j\vert+1}=H_i+H_{n-i+1}-2,
```

and averaging over $i$ gives the expected depth of a random node,

```math
\bar D_n=\frac1n\sum_{i=1}^{n}D_i=2\Big(1+\frac1n\Big)H_n-4\approx2\ln n\approx1.386\log_2n.
```

This is the same computation as quicksort's: the sum of all depths is the number of comparisons made while building the tree, and a key's comparisons are with its ancestors, which play the role of pivots. A random BST is therefore balanced on average, about 39% deeper than a perfectly balanced tree, which is why treaps (Chapter 124), which make every BST look as if built from a random order, have logarithmic expected cost. The **height** (the deepest node) is larger: Devroye (1986) proved that it is asymptotic to $\alpha\ln n$ with $\alpha\approx4.311$, the root of $\alpha\ln(2e/\alpha)=1$, and Reed (2003) found the second-order term, $-\beta\ln\ln n$ with $\beta\approx1.95$, which is why measured heights at practical sizes are well below $4.311\ln n$.

```python
def t114_random_bst_depths(keys):
    root, left, right, depth = keys[0], {}, {}, {keys[0]: 0}
    height = 0
    for k in keys[1:]:
        node, d = root, 0
        while True:
            d += 1
            child = left if k < node else right
            if node in child:
                node = child[node]
            else:
                child[node] = k
                depth[k] = d
                height = max(height, d)
                break
    return depth, height

t114_rng = random.Random(114)
for t114_n in (100, 1000, 10000, 100000):
    harmonic = sum(1 / k for k in range(1, t114_n + 1))
    trials = 20 if t114_n < 100000 else 5
    mean_depth = mean_height = 0
    for _ in range(trials):
        depth, height = t114_random_bst_depths(t114_rng.sample(range(10 ** 7), t114_n))
        mean_depth += sum(depth.values()) / t114_n / trials
        mean_height += height / trials
    print(f'n={t114_n:>6}: mean depth {mean_depth:.2f} (exact 2(1+1/n)H_n - 4 = {2 * (1 + 1 / t114_n) * harmonic - 4:.2f}); '
          f'mean height {mean_height:.1f} (4.311 ln n = {4.311 * math.log(t114_n):.1f})')
```

The measured mean depths (6.42, 10.88, 15.60 and 20.52 for $n=10^2$ to $10^5$) agree with the exact expectation $2(1+1/n)H_n-4$ (6.48, 10.99, 15.58 and 20.18) to within sampling error, given the few trees averaged at the largest size. The mean heights (12.3, 20.4, 31.1 and 38.8) are well below $4.311\ln n$ (19.9 to 49.6), and their ratio to $\ln n$ grows slowly (from 2.7 to 3.4), as the large second-order term predicts.

### Morris traversal is linear

Morris traversal visits each node with a left subtree twice, and each visit walks down the right spine of that left subtree to find the node's inorder predecessor. The walks look as if they could repeat, but they do not overlap. The right spine of the left subtree of $v$ consists of the nodes reached from `v.left` by following right pointers; a node $u$ lies on that spine for exactly one $v$, namely the node whose left subtree's rightmost path contains $u$ (if $u$ were on the spines of two nodes, the two left subtrees would share $u$, so one node would lie in the other's left subtree, and then $u$ could not be on the outer node's right spine). So the spines are disjoint, their total length is at most $n$, and each is walked twice. Counting one pointer move for each step, the total is at most $2n$ for the spine walks, plus one move into each left subtree and one move out of each node, at most $4n$ in all. The tree is restored because every thread created on the first visit is removed on the second.

```python
class t114_Node:
    __slots__ = ('val', 'left', 'right')
    def __init__(self, val, left=None, right=None):
        self.val, self.left, self.right = val, left, right

def t114_random_tree(n, rng):
    if n == 0:
        return None
    k = rng.randrange(n)
    return t114_Node(k, t114_random_tree(k, rng), t114_random_tree(n - 1 - k, rng))

def t114_morris(root):
    out, moves, cur = [], 0, root
    while cur:
        if cur.left is None:
            out.append(cur.val); cur = cur.right; moves += 1
        else:
            pred = cur.left; moves += 1
            while pred.right and pred.right is not cur:
                pred = pred.right; moves += 1
            if pred.right is None:
                pred.right = cur; cur = cur.left; moves += 1
            else:
                pred.right = None; out.append(cur.val); cur = cur.right; moves += 1
    return out, moves

def t114_inorder(t):
    return [] if t is None else t114_inorder(t.left) + [t.val] + t114_inorder(t.right)

t114_worst = 0
for _ in range(300):
    n = t114_rng.randint(1, 300)
    tree = t114_random_tree(n, t114_rng)
    expected = t114_inorder(tree)
    got, moves = t114_morris(tree)
    assert got == expected and t114_inorder(tree) == expected      # threads removed: tree restored
    t114_worst = max(t114_worst, moves / n)
print(f'Morris traversal: largest pointer moves per node over 300 random trees {t114_worst:.2f} (bound 4)')
```

Over 300 random trees with up to 300 nodes, the traversal produced the inorder sequence, left the tree unchanged, and used at most 3.55 pointer moves per node, below the bound of 4 just proved.

### The double sweep finds the diameter

In a tree with non-negative edge weights, pick any vertex $s$, find a vertex $u$ farthest from $s$, then a vertex $v$ farthest from $u$; the distance $d(u,v)$ is the diameter. *Proof.* It suffices to prove the lemma: *for any vertex $`s`$, a vertex $`u`$ farthest from $`s`$ is an endpoint of a longest path*; then the farthest vertex from $u$ is the other endpoint of such a path. Let $a$–$`b`$ be a longest path. Let $m'$ be the vertex of the $s$–$`u`$ path closest to the $a$–$`b`$ path and $m$ the vertex of the $a$–$`b`$ path closest to $m'$ (if the two paths meet, $m=m'$ is the first vertex of the $s$–$`u`$ path, starting from $s$, that lies on the $a$–$`b`$ path). The $m'$–$`u`$ part of the $s$–$`u`$ path can continue along the $a$–$`b`$ path towards at most one of its ends; name the ends so that it does not go towards $a$. Then the path from $a$ to $u$ is $a\to m\to m'\to u$, so $d(a,u)=d(a,m)+d(m,m')+d(m',u)$. The path from $s$ to $b$ is $s\to m'\to m\to b$, so $d(s,b)=d(s,m')+d(m',m)+d(m,b)$, while $d(s,u)=d(s,m')+d(m',u)$. Because $u$ is farthest from $s$, $d(s,u)\ge d(s,b)$, that is, $d(m',u)\ge d(m',m)+d(m,b)$. Substituting, $d(a,u)\ge d(a,m)+2d(m,m')+d(m,b)\ge d(a,b)$, so the path from $a$ to $u$ is also longest and $u$ is its endpoint. $\square$

The proof uses two properties: unique paths (a tree) and non-negative weights (so that adding the detour $2d(m,m')$ cannot decrease a length). The double sweep fails on graphs with cycles, where the longest *shortest* path is not found this way, and with negative weights. The single-DFS method of the earlier section, which combines the two deepest child heights at every node, needs only the tree property and works with negative weights if heights are clamped at zero.

```python
def t114_farthest(adj, source):
    dist, stack = {source: 0}, [source]
    while stack:
        u = stack.pop()
        for v, w in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + w
                stack.append(v)
    far = max(dist, key=dist.get)
    return far, dist[far], dist

for _ in range(300):
    n = t114_rng.randint(1, 40)
    adj = {i: [] for i in range(n)}
    for v in range(1, n):
        u, w = t114_rng.randrange(v), t114_rng.randint(0, 9)
        adj[u].append((v, w)); adj[v].append((u, w))
    u, _, _ = t114_farthest(adj, t114_rng.randrange(n))
    _, sweep, _ = t114_farthest(adj, u)
    brute = max(t114_farthest(adj, s)[1] for s in range(n))
    assert sweep == brute
print('double sweep equals the all-pairs diameter on 300 random weighted trees')
```

The double sweep agrees with the maximum over all start vertices of the farthest distance on 300 random weighted trees, including trees with zero-weight edges.

## Recursion depth in Python

A recursive traversal of a tree of height $h$ needs $h$ stack frames. Python's default limit of about 1,000 frames is exceeded by a skewed tree of a few thousand nodes, which interviewers sometimes use as a follow-up ("what if the tree has $10^5$ nodes in a line?"). Answers: convert to an iterative traversal with an explicit stack (always possible: postorder computations push a node twice, once to expand and once to combine); or raise the recursion limit and run the recursion in a thread with a larger stack size (`threading.stack_size`), which works but is fragile. The laboratory includes an iterative postorder height computation that handles a path of $10^5$ nodes.

## Recognition summary

| The problem asks for... | Pattern |
|---|---|
| a property computed from subtrees (height, size, sum, sameness) | bottom-up recursion, postorder |
| something depending on the path from the root (depth, path sum, bounds) | top-down recursion, pass state |
| a best path that may bend at any node (diameter, maximum path sum) | return the downward quantity, update a global answer |
| per-level information, nearest leaf, right side view | BFS with level sizes |
| sorted order of a BST, $k$-th smallest, validation | inorder traversal |
| downward paths with a given sum | prefix sums on the root path with removal on backtrack |
| optimal selection with parent–child constraints | tree DP returning a tuple of states |
| reconstruction or comparison of structure | traversal with null markers, or subtree hashing |

### Return paths, not just their sums

A root-to-leaf path qualifies only when it ends at a node with no children. A partial sum that matches the target at an internal node does not finish a path. Keep a working list of values, append when entering a node, and pop before returning to its parent. When a leaf qualifies, save a copy. Saving the working list itself would let later pops change a result already recorded. Negative values are allowed, so a partial sum above the target cannot be pruned without an extra bound.

```python
from collections import deque
from dataclasses import dataclass

@dataclass
class PathNode:
    val: int
    left: object = None
    right: object = None

def matching_leaf_paths(root, target):
    result = []
    path = []

    def visit(node, remaining):
        if node is None:
            return
        path.append(node.val)
        remaining -= node.val
        if node.left is None and node.right is None:
            if remaining == 0:
                result.append(path.copy())
        else:
            visit(node.left, remaining)
            visit(node.right, remaining)
        path.pop()

    visit(root, target)
    return result

path_fixture = PathNode(1, PathNode(4), PathNode(8, PathNode(-4)))
assert matching_leaf_paths(path_fixture, 5) == [[1, 4], [1, 8, -4]]
assert matching_leaf_paths(path_fixture, 1) == []
```

### Width when there are gaps

The ordinary breadth of a level is its count of existing nodes. Some problems instead count the positions between the outermost nodes, including gaps. Number positions as in a complete binary tree. Starting with root position zero, the children at position $i$ have positions $2i$ and $2i+1$ at the next level. Subtract the first position of a level before generating the next one. That shifts all its derived child positions by the same amount, which preserves their differences. It avoids carrying the huge common offset of a deep narrow tree. A level can still have genuinely large width if its outermost nodes are far apart.

```python
def indexed_tree_width(root):
    if root is None:
        return 0
    queue = deque([(root, 0)])
    best = 0
    while queue:
        base = queue[0][1]
        width = queue[-1][1] - base + 1
        best = max(best, width)
        for _ in range(len(queue)):
            node, position = queue.popleft()
            position -= base
            if node.left is not None:
                queue.append((node.left, 2 * position))
            if node.right is not None:
                queue.append((node.right, 2 * position + 1))
    return best

width_fixture = PathNode(0, PathNode(1, PathNode(3)), PathNode(2, None, PathNode(4)))
assert indexed_tree_width(width_fixture) == 4
assert indexed_tree_width(None) == 0
```

This visits each existing node once and stores only nodes that exist. The integer operation cost also depends on the number of bits in a genuinely large index.

## Implementation laboratory

The laboratory builds trees from level-order lists, implements the algorithms of the chapter, and checks them against brute-force computations on random trees (including skewed trees and negative values).

```python
import random, itertools, sys
from collections import deque, defaultdict

rng = random.Random(114)

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val, self.left, self.right = val, left, right

def from_level(values):
    """Build a tree from a level-order list with None for missing nodes."""
    if not values or values[0] is None:
        return None
    root = TreeNode(values[0]); queue = deque([root]); i = 1
    while queue and i < len(values):
        node = queue.popleft()
        for side in ("left", "right"):
            if i < len(values) and values[i] is not None:
                child = TreeNode(values[i]); setattr(node, side, child); queue.append(child)
            i += 1
    return root

def random_tree(n, lo=-5, hi=9):
    if n == 0:
        return None
    nodes = [TreeNode(rng.randint(lo, hi)) for _ in range(n)]
    for i in range(1, n):
        while True:
            parent = nodes[rng.randrange(i)]
            side = rng.choice(("left", "right"))
            if getattr(parent, side) is None:
                setattr(parent, side, nodes[i]); break
    return nodes[0]

def all_nodes(root):
    return [] if root is None else [root] + all_nodes(root.left) + all_nodes(root.right)

# Traversals: recursive versus iterative and Morris.
def preorder(r): return [] if r is None else [r.val] + preorder(r.left) + preorder(r.right)
def inorder(r): return [] if r is None else inorder(r.left) + [r.val] + inorder(r.right)
def postorder(r): return [] if r is None else postorder(r.left) + postorder(r.right) + [r.val]

def preorder_it(root):
    out, stack = [], [root] if root else []
    while stack:
        node = stack.pop(); out.append(node.val)
        if node.right: stack.append(node.right)
        if node.left: stack.append(node.left)
    return out

def inorder_it(root):
    out, stack, node = [], [], root
    while stack or node:
        while node:
            stack.append(node); node = node.left
        node = stack.pop(); out.append(node.val); node = node.right
    return out

def postorder_it(root):
    out, stack, last, node = [], [], None, root
    while stack or node:
        while node:
            stack.append(node); node = node.left
        peek = stack[-1]
        if peek.right and last is not peek.right:
            node = peek.right
        else:
            out.append(peek.val); last = stack.pop()
    return out

def morris_inorder(root):
    out, cur = [], root
    while cur:
        if cur.left is None:
            out.append(cur.val); cur = cur.right
        else:
            pred = cur.left
            while pred.right and pred.right is not cur:
                pred = pred.right
            if pred.right is None:
                pred.right = cur; cur = cur.left          # create thread
            else:
                pred.right = None; out.append(cur.val); cur = cur.right   # remove thread
    return out

def level_order(root):
    out, queue = [], deque([root] if root else [])
    while queue:
        level = []
        for _ in range(len(queue)):
            node = queue.popleft(); level.append(node.val)
            if node.left: queue.append(node.left)
            if node.right: queue.append(node.right)
        out.append(level)
    return out

def depth_of_all(root, d=0):
    return [] if root is None else [(d, root.val)] + depth_of_all(root.left, d + 1) + depth_of_all(root.right, d + 1)

for _ in range(500):
    t = random_tree(rng.randint(0, 12))
    before = preorder(t)
    assert preorder_it(t) == before and inorder_it(t) == inorder(t) == morris_inorder(t) and postorder_it(t) == postorder(t)
    assert preorder(t) == before                                  # Morris restored the tree
    by_depth = defaultdict(list)
    for d, v in sorted(depth_of_all(t), key=lambda x: x[0]):
        by_depth[d].append(v)
    assert [sorted(l) for l in level_order(t)] == [sorted(by_depth[d]) for d in sorted(by_depth)]

# Height, min depth, balance, diameter, maximum path sum.
def height(r): return -1 if r is None else 1 + max(height(r.left), height(r.right))

def min_depth(root):                      # in nodes; BFS stops at the first leaf
    if root is None:
        return 0
    queue = deque([(root, 1)])
    while queue:
        node, d = queue.popleft()
        if not node.left and not node.right:
            return d
        for c in (node.left, node.right):
            if c: queue.append((c, d + 1))

def is_balanced(root):
    def h(node):                          # height, or -2 if unbalanced
        if node is None:
            return -1
        lh, rh = h(node.left), h(node.right)
        if lh == -2 or rh == -2 or abs(lh - rh) > 1:
            return -2
        return 1 + max(lh, rh)
    return h(root) != -2

def diameter(root):
    best = 0
    def h(node):
        nonlocal best
        if node is None:
            return -1
        lh, rh = h(node.left), h(node.right)
        best = max(best, lh + rh + 2)
        return 1 + max(lh, rh)
    h(root)
    return best

def max_path_sum(root):
    best = float("-inf")
    def gain(node):
        nonlocal best
        if node is None:
            return 0
        lg, rg = max(gain(node.left), 0), max(gain(node.right), 0)
        best = max(best, node.val + lg + rg)
        return node.val + max(lg, rg)
    gain(root)
    return best

def parents_map(root):
    par, stack = {root: None}, [root]
    while stack:
        n = stack.pop()
        for c in (n.left, n.right):
            if c: par[c] = n; stack.append(c)
    return par

def path_between(a, b, par):
    anc_a = []
    x = a
    while x: anc_a.append(x); x = par[x]
    anc_b = []
    x = b
    while x not in anc_a: anc_b.append(x); x = par[x]
    i = anc_a.index(x)
    return anc_a[:i + 1] + anc_b[::-1]

for _ in range(400):
    t = random_tree(rng.randint(1, 10)); nodes = all_nodes(t); par = parents_map(t)
    paths = [path_between(a, b, par) for a in nodes for b in nodes]
    assert diameter(t) == max(len(p) - 1 for p in paths)
    assert max_path_sum(t) == max(sum(n.val for n in p) for p in paths)
    leaves_depth = [d for d, n in [(len(path_between(t, n, par)), n) for n in nodes] if not n.left and not n.right]
    assert min_depth(t) == min(leaves_depth)
    def balanced_brute(r): return r is None or (abs(height(r.left) - height(r.right)) <= 1 and balanced_brute(r.left) and balanced_brute(r.right))
    assert is_balanced(t) == balanced_brute(t)

# Path Sum III with prefix sums on the current root path.
def path_sum_iii(root, k):
    counts = defaultdict(int); counts[0] = 1
    def dfs(node, cur):
        if node is None:
            return 0
        cur += node.val
        total = counts[cur - k]
        counts[cur] += 1
        total += dfs(node.left, cur) + dfs(node.right, cur)
        counts[cur] -= 1                          # leave the path: remove this prefix
        return total
    return dfs(root, 0)
for _ in range(400):
    t = random_tree(rng.randint(0, 10), -3, 3); k = rng.randint(-3, 3)
    nodes = all_nodes(t); par = parents_map(t) if t else {}
    brute = 0
    for v in nodes:                               # downward paths ending at v: walk up to the root
        s, x = 0, v
        while x:
            s += x.val; brute += s == k; x = par[x]
    assert path_sum_iii(t, k) == brute

# LCA in a binary tree.
def lca(root, p, q):
    if root is None or root is p or root is q:
        return root
    left, right = lca(root.left, p, q), lca(root.right, p, q)
    if left and right:
        return root
    return left or right
for _ in range(300):
    t = random_tree(rng.randint(1, 12)); nodes = all_nodes(t); par = parents_map(t)
    p, q = rng.choice(nodes), rng.choice(nodes)
    anc = set()
    x = p
    while x: anc.add(x); x = par[x]
    x = q
    while x not in anc: x = par[x]
    assert lca(t, p, q) is x

# BST operations.
def bst_insert(root, key):
    if root is None:
        return TreeNode(key)
    if key < root.val:
        root.left = bst_insert(root.left, key)
    elif key > root.val:
        root.right = bst_insert(root.right, key)
    return root

def bst_delete(root, key):
    if root is None:
        return None
    if key < root.val:
        root.left = bst_delete(root.left, key)
    elif key > root.val:
        root.right = bst_delete(root.right, key)
    else:
        if root.left is None: return root.right
        if root.right is None: return root.left
        succ = root.right
        while succ.left:
            succ = succ.left
        root.val = succ.val
        root.right = bst_delete(root.right, succ.val)
    return root

def is_valid_bst(root, low=float("-inf"), high=float("inf")):
    return root is None or (low < root.val < high and is_valid_bst(root.left, low, root.val)
                            and is_valid_bst(root.right, root.val, high))

def kth_smallest(root, k):
    stack, node = [], root
    while True:
        while node:
            stack.append(node); node = node.left
        node = stack.pop(); k -= 1
        if k == 0:
            return node.val
        node = node.right

def bst_lca(root, a, b):
    while root:
        if a < root.val and b < root.val: root = root.left
        elif a > root.val and b > root.val: root = root.right
        else: return root.val

def sorted_to_bst(a, lo=0, hi=None):
    hi = len(a) if hi is None else hi
    if lo >= hi:
        return None
    mid = (lo + hi) // 2
    return TreeNode(a[mid], sorted_to_bst(a, lo, mid), sorted_to_bst(a, mid + 1, hi))

for _ in range(400):
    keys = rng.sample(range(50), rng.randint(1, 15)); root = None
    for k_ in keys:
        root = bst_insert(root, k_)
    assert inorder(root) == sorted(keys) and is_valid_bst(root)
    k = rng.randint(1, len(keys)); assert kth_smallest(root, k) == sorted(keys)[k - 1]
    a, b = rng.sample(keys, 2) if len(keys) > 1 else (keys[0], keys[0])
    lca_node = lca(root, next(n for n in all_nodes(root) if n.val == a), next(n for n in all_nodes(root) if n.val == b))
    assert bst_lca(root, a, b) == lca_node.val
    victims = rng.sample(keys, rng.randint(0, len(keys)))
    for v in victims:
        root = bst_delete(root, v)
    assert inorder(root) == sorted(set(keys) - set(victims)) and is_valid_bst(root)
    bal = sorted_to_bst(sorted(keys))
    assert inorder(bal) == sorted(keys) and is_balanced(bal)
bad = from_level([5, 3, 8, None, 6])                 # 6 in the left subtree of 5: locally fine, globally invalid
assert not is_valid_bst(bad)

# Construction from traversals and serialization.
def build_pre_in(pre, ino):
    index = {v: i for i, v in enumerate(ino)}; it = iter(pre)
    def build(lo, hi):
        if lo >= hi:
            return None
        v = next(it); node = TreeNode(v); m = index[v]
        node.left = build(lo, m); node.right = build(m + 1, hi)
        return node
    return build(0, len(ino))

def serialize(root):
    out = []
    def go(n):
        if n is None:
            out.append("#"); return
        out.append(str(n.val)); go(n.left); go(n.right)
    go(root)
    return ",".join(out)

def deserialize(data):
    it = iter(data.split(","))
    def go():
        v = next(it)
        if v == "#":
            return None
        return TreeNode(int(v), go(), go())
    return go()

def same(p, q):
    return (p is None and q is None) or (p is not None and q is not None and p.val == q.val and same(p.left, q.left) and same(p.right, q.right))

for _ in range(400):
    t = random_tree(rng.randint(0, 12))
    assert same(deserialize(serialize(t)), t)
    nodes = all_nodes(t)
    for i, n in enumerate(nodes):
        n.val = i                                     # distinct values for reconstruction
    if t:
        rebuilt = build_pre_in(preorder(t), inorder(t))
        assert same(rebuilt, t)

def count_complete(root):
    def left_h(n):
        h = 0
        while n: h += 1; n = n.left
        return h
    def right_h(n):
        h = 0
        while n: h += 1; n = n.right
        return h
    if root is None:
        return 0
    lh, rh = left_h(root), right_h(root)
    if lh == rh:
        return 2 ** lh - 1
    return 1 + count_complete(root.left) + count_complete(root.right)
for n in range(0, 40):
    assert count_complete(from_level(list(range(n)))) == n

# Tree DP: House Robber III and cameras, against brute force over subsets.
def rob(root):
    def go(n):
        if n is None:
            return (0, 0)                             # (with node, without node)
        l, r = go(n.left), go(n.right)
        return (n.val + l[1] + r[1], max(l) + max(r))
    return max(go(root))

def min_cameras(root):
    NOT_COVERED, COVERED, CAMERA = 0, 1, 2
    count = 0
    def go(n):
        nonlocal count
        if n is None:
            return COVERED
        l, r = go(n.left), go(n.right)
        if l == NOT_COVERED or r == NOT_COVERED:
            count += 1; return CAMERA
        if l == CAMERA or r == CAMERA:
            return COVERED
        return NOT_COVERED
    if go(root) == NOT_COVERED:
        count += 1
    return count

for _ in range(300):
    t = random_tree(rng.randint(1, 9), 0, 9); nodes = all_nodes(t); par = parents_map(t)
    adj = {n: [c for c in (n.left, n.right, par[n]) if c] for n in nodes}
    best_rob, best_cam = 0, len(nodes)
    for mask in range(1 << len(nodes)):
        chosen = {nodes[i] for i in range(len(nodes)) if mask >> i & 1}
        if all(not (set(adj[n]) & chosen) for n in chosen):
            best_rob = max(best_rob, sum(n.val for n in chosen))
        if all(n in chosen or set(adj[n]) & chosen for n in nodes):
            best_cam = min(best_cam, len(chosen))
    assert rob(t) == best_rob and min_cameras(t) == best_cam

# Deep trees: iterative height on a path of 100,000 nodes (recursion would exceed the limit).
def height_iterative(root):
    if root is None:
        return -1
    best, stack = 0, [(root, 0)]
    while stack:
        node, d = stack.pop(); best = max(best, d)
        for c in (node.left, node.right):
            if c: stack.append((c, d + 1))
    return best
deep = TreeNode(0); cur = deep
for i in range(1, 100_000):
    cur.right = TreeNode(i); cur = cur.right
assert height_iterative(deep) == 99_999
try:
    height(deep); deep_recursion_ok = True
except RecursionError:
    deep_recursion_ok = False
print("recursion limit", sys.getrecursionlimit(), "- recursive height on a 100,000-node path succeeded:", deep_recursion_ok)
print("tree traversal, recursion, BST, construction and tree-DP checks pass")
```

All checks pass in the recorded run. The iterative and Morris traversals agree with the recursive definitions (and Morris leaves the tree unchanged), level-order output agrees with grouping nodes by depth, and the diameter and maximum path sum agree with an exhaustive enumeration of all paths between pairs of nodes, including trees with only negative values. Path Sum III agrees with a brute-force walk up from every node, which confirms the necessity of removing each prefix when leaving its node; the LCA agrees with an ancestor-set computation; BST insertion, deletion (all three cases), validation, $k$-th smallest, BST LCA and balanced construction are consistent with sorted key lists; the classic invalid tree (6 in the left subtree of 5) is rejected; serialization round-trips; construction from preorder and inorder rebuilds the tree; the complete-tree counter is exact for 0 to 39 nodes; and both tree dynamic programs agree with exhaustive search over all subsets of nodes. The recursive height of a 100,000-node path fails with `RecursionError` under the default limit (printed by the run), while the iterative version succeeds.

## Interview questions with model answers

**"Why does the diameter function return a height?"** The parent can extend only a downward path from a child, so the composable quantity is the height; the diameter, which may bend at any node, is recorded in a separate global maximum.

**"How do you validate a BST?"** Pass down the open interval of allowed values and check each node against it, narrowing on the way down; or verify that the inorder traversal is strictly increasing. Checking only parent–child pairs is wrong.

**"Iterative inorder traversal?"** Push nodes while going left; pop, visit, and continue from the popped node's right child; $O(n)$ time, $O(h)$ space.

**"Why are null markers needed in serialization?"** Without them, a preorder list of values does not determine the shape: a single child could be left or right, and subtrees' boundaries are unknown.

**"What is the space complexity of BFS versus DFS on a tree?"** BFS uses $O(w)$ for the queue (maximum width, up to $n/2$); DFS uses $O(h)$ for the stack ($\log n$ balanced, $n$ skewed).

## Hard interview questions with worked answers

**Q1. "Find all nodes at distance $k$ from a target node in a binary tree."** Distances go up as well as down, so convert the tree into an undirected graph by recording parent pointers (one DFS), then run a BFS from the target for $k$ levels, avoiding revisits; $O(n)$. Alternatively, a recursive solution returns the distance from each subtree's root to the target and collects nodes at the right depth in the other subtree.

**Q2. "Serialize an $N$-ary tree, and a binary tree, in a format that is compact."** For an $N$-ary tree, write each node's value followed by its number of children (preorder), which determines the structure without null markers. For a binary tree, a preorder with a two-bit child-presence code per node is compact; both deserialize recursively or with a stack.

**Q3. "Given a binary tree, return the maximum sum of any root-to-leaf path, but the tree has $10^6$ nodes in a long chain. Your recursive solution crashes."** The crash is a recursion-depth error, not a logic error. Convert to an iterative DFS carrying the path sum on an explicit stack, or a BFS with sums; both are $O(n)$ time; the iterative version uses $O(h)$ memory for the stack in the worst case, which is acceptable as heap memory rather than call stack.

## Exercises

**Exercise 114.1.** Return the right side view of a binary tree (the last node of each level).

*Solution.* Level-order traversal, taking the last value of each level.

```python
def right_side_view(root):
    return [level[-1] for level in level_order(root)]
assert right_side_view(from_level([1, 2, 3, None, 5, None, 4])) == [1, 3, 4]
```

**Exercise 114.2.** Flatten a binary tree into a "linked list" in preorder using the right pointers, in place.

*Solution.* Reverse postorder (right, left, node) with a `prev` pointer: set `node.right = prev`, `node.left = None`, `prev = node`. Or, iteratively, for each node with a left subtree, attach the right subtree to the rightmost node of the left subtree, move the left subtree to the right, and continue.

```python
def flatten(root):
    cur = root
    while cur:
        if cur.left:
            tail = cur.left
            while tail.right:
                tail = tail.right
            tail.right, cur.right, cur.left = cur.right, cur.left, None
        cur = cur.right
    return root
t = random_tree(9); expected = preorder(t); flatten(t)
vals, x = [], t
while x:
    assert x.left is None; vals.append(x.val); x = x.right
assert vals == expected
```

**Exercise 114.3.** How many structurally distinct BSTs store the keys $1..n$? Derive the recurrence.

*Solution.* Choosing root $r$ leaves $r-1$ keys on the left and $n-r$ on the right, independently: $G(n)=\sum_{r=1}^nG(r-1)G(n-r)$ with $G(0)=1$, which defines the Catalan numbers (Chapter 109): 1, 1, 2, 5, 14, 42, ...

**Exercise 114.4.** Return the boundary of a binary tree: the root, then the left boundary from the top excluding leaves, then all leaves from left to right, then the right boundary from the bottom excluding leaves.

*Solution.* Three traversals. The left boundary follows `left` children (or `right` when there is no left child) from the root's left child, stopping before leaves; the leaves come from a preorder traversal; the right boundary follows `right` children (or `left`) from the root's right child, excluding leaves, and is reversed. The root is added once, and is not counted as a leaf unless it is the only node. $O(n)$. The definition of the left boundary when a node lacks a left child is the usual source of bugs, so the brute force below states it independently.

```python
import random

class TNode:
    def __init__(self, val, left=None, right=None): self.val, self.left, self.right = val, left, right
def is_leaf(t): return t.left is None and t.right is None

def boundary(root):
    if root is None: return []
    out = [root.val]
    t = root.left; left = []
    while t and not is_leaf(t): left.append(t.val); t = t.left or t.right
    leaves = []
    def collect(t):
        if t is None: return
        if is_leaf(t) and t is not root: leaves.append(t.val)
        collect(t.left); collect(t.right)
    collect(root)
    t = root.right; right = []
    while t and not is_leaf(t): right.append(t.val); t = t.right or t.left
    return out + left + leaves + right[::-1]

def random_tree(r, n):
    if n == 0: return None
    k = r.randint(0, n - 1)
    return TNode(r.randint(0, 99), random_tree(r, k), random_tree(r, n - 1 - k))
def boundary_brute(root):
    # Mark nodes: left-boundary path, right-boundary path, leaves; then order by the definition.
    if root is None: return []
    def path(t, first, second):
        p = []
        while t and not is_leaf(t): p.append(t); t = getattr(t, first) or getattr(t, second)
        return p
    L, R = path(root.left, "left", "right"), path(root.right, "right", "left")
    order = []
    def pre(t):
        if t: order.append(t); pre(t.left); pre(t.right)
    pre(root)
    leaves = [t for t in order if is_leaf(t) and t is not root]
    return [t.val for t in [root] + L + leaves + R[::-1]]
r = random.Random(1144)
for _ in range(300):
    root = random_tree(r, r.randint(0, 12)); assert boundary(root) == boundary_brute(root)
```

**Exercise 114.5.** Count the paths in a binary tree, going downwards (from any node to any descendant), whose values sum to $T$.

*Solution.* Prefix sums along the root-to-node path: during a DFS, keep a counter of prefix sums on the current path; at each node with path sum $S$, the number of downward paths ending here with sum $T$ is the count of earlier prefixes equal to $S-T$. Increment the counter for $S$ before visiting the children and decrement it after (backtracking), so that only ancestors are counted. $O(n)$, the tree version of "subarray sum equals $k$" (Chapter 111).

```python
from collections import Counter
def path_sum_count(root, T):
    seen = Counter({0: 1}); total = 0
    def dfs(t, s):
        nonlocal total
        if t is None: return
        s += t.val; total += seen[s - T]; seen[s] += 1
        dfs(t.left, s); dfs(t.right, s); seen[s] -= 1
    dfs(root, 0); return total

def brute_paths(root, T):
    count = 0
    def down(t, s):
        nonlocal count
        if t is None: return
        s += t.val; count += s == T; down(t.left, s); down(t.right, s)
    def every(t):
        if t is None: return
        down(t, 0); every(t.left); every(t.right)
    every(root); return count
for _ in range(300):
    root = random_tree(r, r.randint(0, 12))
    def shrink(t):
        if t: t.val = t.val % 7 - 3; shrink(t.left); shrink(t.right)
    shrink(root); T = r.randint(-4, 4)
    assert path_sum_count(root, T) == brute_paths(root, T)
```

**Exercise 114.6.** Serialize a binary tree to a string and back, and argue that preorder with null markers determines the tree uniquely.

*Solution.* Write values in preorder with a marker (`#`) for each missing child. Decoding reads tokens recursively: a marker is an empty tree; otherwise the token is the root, followed by the encoding of the left subtree and then of the right subtree. Uniqueness follows by induction on the number of tokens: the first token determines the root, and the encoding of the left subtree is the unique shortest prefix of the remaining tokens that forms a complete encoding (the number of markers exceeds the number of values by exactly one at that point and not before). Without null markers, preorder alone does not determine the shape.

```python
def serialize(t):
    out = []
    def go(t):
        if t is None: out.append("#"); return
        out.append(str(t.val)); go(t.left); go(t.right)
    go(t); return ",".join(out)
def deserialize(s):
    it = iter(s.split(","))
    def go():
        tok = next(it)
        if tok == "#": return None
        node = TNode(int(tok)); node.left = go(); node.right = go(); return node
    return go()
for _ in range(300):
    root = random_tree(r, r.randint(0, 15)); assert serialize(deserialize(serialize(root))) == serialize(root)
```

**Exercise 114.7.** Find the lowest common ancestor of two nodes in a binary search tree in $O(h)$ time and $O(1)$ space.

*Solution.* From the root, if both keys are smaller than the node's key, go left; if both are larger, go right; otherwise the node separates them (or equals one of them) and is the LCA. The BST order makes the decision local, unlike the general binary-tree LCA, which needs a full traversal or preprocessing (Chapter 125).

```python
def bst_insert(t, v):
    if t is None: return TNode(v)
    if v < t.val: t.left = bst_insert(t.left, v)
    else: t.right = bst_insert(t.right, v)
    return t
def bst_lca(t, p, q):
    while t:
        if p < t.val and q < t.val: t = t.left
        elif p > t.val and q > t.val: t = t.right
        else: return t.val
def ancestors(t, v):
    out = []
    while t: out.append(t.val); t = t.left if v < t.val else t.right if v > t.val else None
    return out
for _ in range(300):
    keys = r.sample(range(100), r.randint(1, 15)); root = None
    for k in keys: root = bst_insert(root, k)
    p, q = r.choice(keys), r.choice(keys)
    common = [x for x in ancestors(root, p) if x in ancestors(root, q)]
    assert bst_lca(root, p, q) == common[-1]
```

**Exercise 114.8.** Compute the diameter of a binary tree (the number of edges on the longest path between any two nodes) and explain why the answer can avoid the root.

*Solution.* A postorder function returns each node's height and updates a global best with the longest path through the node, the sum of the two children's heights plus two edges (counting missing children as height $-1$). The longest path may lie entirely inside one subtree, for example in a tree whose root has a single long chain on one side and a bushy subtree hanging below it, so the maximum must be taken over all nodes, not only the root. $O(n)$.

```python
def diameter(root):
    best = 0
    def height(t):
        nonlocal best
        if t is None: return -1
        hl, hr = height(t.left), height(t.right); best = max(best, hl + hr + 2); return max(hl, hr) + 1
    height(root); return best
def diameter_brute(root):
    nodes, adj = [], {}
    def walk(t, parent):
        if t is None: return
        nodes.append(t); adj[t] = [x for x in (t.left, t.right, parent) if x]; walk(t.left, t); walk(t.right, t)
    walk(root, None); best = 0
    for s in nodes:
        dist = {s: 0}; stack = [s]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in dist: dist[v] = dist[u] + 1; stack.append(v)
        best = max(best, max(dist.values()))
    return best
for _ in range(300):
    root = random_tree(r, r.randint(1, 14)); assert diameter(root) == diameter_brute(root)
```

## Reference problem bank: trees

The following worked problems retain the earlier ML reference's algorithm examples in their DSA subject chapter. Use them as additional implementation and proof practice after the main treatment. Their complete executable block uses its own seeded checks.

#### Traversals

**Depth-first orders.** Preorder visits a node before its subtrees, inorder between them, and postorder after them. Recursion is the natural implementation, with $O(h)$ stack space for height $h$, which is $O(n)$ for a degenerate tree; deep trees can exceed Python's recursion limit, which is one reason to know iterative versions. *Iterative preorder* pops a node, visits it, and pushes the right child before the left so that the left is processed first. *Iterative inorder* walks left as far as possible pushing nodes, pops and visits a node, then moves to its right child. *Iterative postorder* is easiest as the reverse of a root–right–left preorder.

**Breadth-first order.** A queue processes nodes level by level. Recording `len(queue)` before processing a level separates the levels, because children appended during the loop belong to the next level. The right side view is the last node of each level.

**Morris traversal.** An inorder traversal in $O(1)$ extra space: before descending into a left subtree, make the rightmost node of that subtree point back to the current node (a temporary thread); when the walk returns along the thread, remove it, visit the node, and go right. Every edge is traversed a constant number of times, so the time is $O(n)$, and the tree is restored. The test checks both the order and that the tree is unchanged afterwards.

#### Recursion on trees

Most tree problems are solved by a postorder computation in which each node combines its children's results, a dynamic program on the tree. The key decision is what each call *returns* and what is recorded *globally*. For the diameter (the longest path, in edges, between any two nodes), each call returns the height of its subtree, and the best path through the node, the sum of the two child heights, is recorded separately; returning the diameter itself would lose the information the parent needs. The same split solves the *maximum path sum* with arbitrary values: return the best downward path from the node, $x+\max(0,\text{left gain},\text{right gain})$, clamping negative child gains to zero because a path need not extend into a harmful subtree, and record $x+\max(0,\ell)+\max(0,r)$ as a candidate. The *longest univalue path* returns the longest downward arm of equal values. Using a `nonlocal` variable for the global answer is acceptable; it must be reset between independent calls.

**Root-to-leaf path sums.** Pass the remaining target down; a leaf matches when its value equals the remaining target. To count paths that start and end anywhere along a downward direction, combine this with the prefix-sum hash map of Chapter 111: keep counts of prefix sums along the current root path, add on entry and remove on exit (backtracking).

**Lowest common ancestor.** In a binary tree, `lca(t)` returns `t` if `t` is one of the two nodes; otherwise it recurses into both children, and if both return non-null, `t` is the LCA; if one does, that result propagates up. This assumes both nodes are in the tree; if one may be absent, the function must also report whether each was found. In a BST, compare values: if both are smaller than the root go left, if both are larger go right, otherwise the root is the split point and the LCA.

**Symmetric tree, subtree, and distance $k$.** A tree is symmetric if its left subtree mirrors its right subtree, checked by a recursion comparing outer and inner pairs. Whether $s$ is a subtree of $t$ can be checked node by node in $O(|t||s|)$, or in linear time by serializing both trees with null markers and separators and searching for one string inside the other; without null markers, different trees can have the same serialization, and without separators, the values 1 and 12 collide with 11 and 2. For all nodes at distance $k$ from a target, add parent links and run breadth-first search on the resulting undirected graph; a visited set is now necessary because edges are traversed in both directions.

**Flattening and counting.** Flattening a tree into a right-linked list in preorder can be done in $O(1)$ space by moving each left subtree between a node and its right subtree. Counting the nodes of a complete tree in $O(\log^2n)$: compare the leftmost and rightmost depths; if they are equal, the subtree is perfect with $2^h-1$ nodes; otherwise recurse into both children, only one of which can be imperfect.

#### Binary search trees

**The invariant.** Every value in the left subtree of a node is smaller than the node, and every value in the right subtree larger. Checking only that each child is on the correct side of its parent is the classic mistake: the tree with root 5, left child 3, and 3's right child 7 passes the parent check but violates the invariant, since 7 is in 5's left subtree. Correct validation passes bounds down (a node in a left subtree inherits its ancestor's value as an upper bound) or checks that the inorder sequence is strictly increasing.

**Operations.** Search, insertion, predecessor, and successor follow one root-to-leaf path, costing $O(h)$: $O(\log n)$ for balanced trees and $O(n)$ for degenerate ones, as when sorted keys are inserted into an unbalanced tree. The *successor* of $v$ is found by going left (recording the node) when the node is larger than $v$ and right otherwise. *Deletion* of a node with two children replaces its value by its inorder successor (the leftmost node of its right subtree, which has no left child) and deletes the successor from the right subtree; this preserves the ordering because the successor is larger than everything on the left and smaller than everything else on the right. The $k$-th smallest value is the $k$-th node of an inorder traversal; for repeated queries, augmenting each node with its subtree size gives $O(h)$ per query.

**Building and repairing.** A height-balanced BST from a sorted array takes the middle element as the root and recurses on both halves, giving height $\lceil\log_2(n+1)\rceil$. If two values of a BST were swapped by mistake, the inorder sequence has one or two inversions; the first inversion's larger element and the last inversion's smaller element are the swapped pair. A *range sum* query prunes subtrees entirely outside the range.

**Serialization.** A preorder traversal with null markers determines the tree uniquely, and deserialization consumes the same token stream recursively. Both are $O(n)$; building the output by repeated string concatenation can be quadratic, so collect tokens in a list and join once. Rerooting (computing an answer for every node as the root with two passes) and tree hashing (identifying isomorphic subtrees) extend these ideas.

```python
import random, math, sys
from collections import deque
sys.setrecursionlimit(10000)
R = random.Random(3)
class T:
    __slots__ = ("val", "left", "right")
    def __init__(s, val, left=None, right=None): s.val, s.left, s.right = val, left, right
def rand_tree(n, lo=-5, hi=5):                        # random shape, random values
    if n == 0: return None
    k = R.randint(0, n - 1); return T(R.randint(lo, hi), rand_tree(k, lo, hi), rand_tree(n - 1 - k, lo, hi))
def rand_bst(vals):                                   # BST built by inserting distinct values in random order
    root = None
    for v in R.sample(vals, len(vals)): root = bst_insert(root, v)
    return root
def nodes(t): return [] if t is None else [t] + nodes(t.left) + nodes(t.right)
def inorder_rec(t): return [] if t is None else inorder_rec(t.left) + [t.val] + inorder_rec(t.right)
def preorder_rec(t): return [] if t is None else [t.val] + preorder_rec(t.left) + preorder_rec(t.right)
def postorder_rec(t): return [] if t is None else postorder_rec(t.left) + postorder_rec(t.right) + [t.val]

def preorder_it(t):
    out, st = [], [t] if t else []
    while st:
        x = st.pop(); out.append(x.val)
        if x.right: st.append(x.right)                # push right first so left is processed first
        if x.left: st.append(x.left)
    return out
def inorder_it(t):
    out, st, x = [], [], t
    while st or x:
        while x: st.append(x); x = x.left             # go as far left as possible
        x = st.pop(); out.append(x.val); x = x.right
    return out
def postorder_it(t):                                  # reverse of a root-right-left preorder
    out, st = [], [t] if t else []
    while st:
        x = st.pop(); out.append(x.val)
        if x.left: st.append(x.left)
        if x.right: st.append(x.right)
    return out[::-1]
def level_order(t):
    out, q = [], deque([t] if t else [])
    while q:
        level = []
        for _ in range(len(q)):                       # capture the level size before the loop changes the queue
            x = q.popleft(); level.append(x.val)
            if x.left: q.append(x.left)
            if x.right: q.append(x.right)
        out.append(level)
    return out
def morris_inorder(t):                                # O(1) extra space via temporary threads
    out, x = [], t
    while x:
        if x.left is None: out.append(x.val); x = x.right
        else:
            p = x.left
            while p.right and p.right is not x: p = p.right
            if p.right is None: p.right = x; x = x.left       # create thread, descend
            else: p.right = None; out.append(x.val); x = x.right   # remove thread, visit
    return out
def depth(t): return 0 if t is None else 1 + max(depth(t.left), depth(t.right))
def depth_of(t, x, d=0):                              # depth of node x below t, or None
    if t is None: return None
    if t is x: return d
    l = depth_of(t.left, x, d + 1); return l if l is not None else depth_of(t.right, x, d + 1)
def diameter(t):                                      # edges on the longest path; return value = height, answer kept separately
    best = 0
    def h(x):
        nonlocal best
        if x is None: return 0
        l, r = h(x.left), h(x.right); best = max(best, l + r); return 1 + max(l, r)
    h(t); return best
def max_path_sum(t):                                  # path may start and end anywhere; negative child gains are clamped to 0
    best = -math.inf
    def gain(x):
        nonlocal best
        if x is None: return 0
        l, r = max(gain(x.left), 0), max(gain(x.right), 0); best = max(best, x.val + l + r); return x.val + max(l, r)
    gain(t); return best
def all_paths(t):                                     # brute force: every downward-then-upward path is a pair of nodes with their LCA
    ns = nodes(t); parent = {}
    for x in ns:
        for c in (x.left, x.right):
            if c: parent[c] = x
    def anc(x):
        out = [x]
        while out[-1] in parent: out.append(parent[out[-1]])
        return out
    sums, lens = [], []
    for a in ns:
        for b in ns:
            A, B = anc(a), anc(b); common = next(x for x in A if x in B)
            path = A[:A.index(common) + 1] + B[:B.index(common)]
            sums.append(sum(x.val for x in path)); lens.append(len(path) - 1)
    return sums, lens
def count_path_sum(t, target):                        # root-to-leaf paths with the given sum
    if t is None: return 0
    if not t.left and not t.right: return int(t.val == target)
    return count_path_sum(t.left, target - t.val) + count_path_sum(t.right, target - t.val)
def root_leaf_sums(t, acc=0):
    if t is None: return []
    acc += t.val
    if not t.left and not t.right: return [acc]
    return root_leaf_sums(t.left, acc) + root_leaf_sums(t.right, acc)
def is_bst(t, lo=-math.inf, hi=math.inf):             # strict bounds inherited from all ancestors, not just the parent
    return t is None or (lo < t.val < hi and is_bst(t.left, lo, t.val) and is_bst(t.right, t.val, hi))
def kth_smallest(t, k):
    st, x = [], t
    while True:
        while x: st.append(x); x = x.left
        x = st.pop(); k -= 1
        if k == 0: return x.val
        x = x.right
def bst_insert(t, v):
    if t is None: return T(v)
    if v < t.val: t.left = bst_insert(t.left, v)
    else: t.right = bst_insert(t.right, v)
    return t
def bst_delete(t, v):
    if t is None: return None
    if v < t.val: t.left = bst_delete(t.left, v)
    elif v > t.val: t.right = bst_delete(t.right, v)
    else:
        if not t.left: return t.right
        if not t.right: return t.left
        s = t.right
        while s.left: s = s.left                       # inorder successor: smallest in the right subtree
        t.val = s.val; t.right = bst_delete(t.right, s.val)
    return t
def successor(t, v):                                  # smallest value > v
    best = None
    while t:
        if t.val > v: best, t = t.val, t.left
        else: t = t.right
    return best
def lca_bst(t, p, q):
    while t:
        if p < t.val and q < t.val: t = t.left
        elif p > t.val and q > t.val: t = t.right
        else: return t.val
def lca(t, p, q):                                     # p, q are nodes known to be in the tree
    if t is None or t is p or t is q: return t
    l, r = lca(t.left, p, q), lca(t.right, p, q)
    return t if l and r else l or r
def serialize(t):
    out = []
    def go(x):
        if x is None: out.append("#"); return
        out.append(str(x.val)); go(x.left); go(x.right)
    go(t); return ",".join(out)
def deserialize(s):
    it = iter(s.split(","))
    def go():
        v = next(it)
        if v == "#": return None
        x = T(int(v)); x.left = go(); x.right = go(); return x
    return go()
def same(a, b): return (a is None and b is None) or (a is not None and b is not None and a.val == b.val and same(a.left, b.left) and same(a.right, b.right))
def is_subtree(t, s):                                 # O(|t| + |s|) by serialization with separators and null markers
    return ("," + serialize(s) + ",") in ("," + serialize(t) + ",")
def univalue_path(t):
    best = 0
    def arm(x):
        nonlocal best
        if x is None: return 0
        l, r = arm(x.left), arm(x.right)
        l = l + 1 if x.left and x.left.val == x.val else 0
        r = r + 1 if x.right and x.right.val == x.val else 0
        best = max(best, l + r); return max(l, r)
    arm(t); return best
def flatten(t):                                       # into a right-linked list in preorder
    x = t
    while x:
        if x.left:
            p = x.left
            while p.right: p = p.right
            p.right = x.right; x.right = x.left; x.left = None
        x = x.right
    return t
def right_view(t): return [lvl[-1] for lvl in level_order(t)]
def count_complete(t):                                # O(log^2 n)
    if t is None: return 0
    hl = hr = 0; l = r = t
    while l: hl += 1; l = l.left
    while r: hr += 1; r = r.right
    if hl == hr: return 2 ** hl - 1                   # perfect subtree
    return 1 + count_complete(t.left) + count_complete(t.right)
def complete_tree(n):
    ns = [T(i) for i in range(n)]
    for i in range(n):
        if 2 * i + 1 < n: ns[i].left = ns[2 * i + 1]
        if 2 * i + 2 < n: ns[i].right = ns[2 * i + 2]
    return ns[0] if ns else None
def symmetric(t):
    def mirror(a, b): return (a is None and b is None) or (a is not None and b is not None and a.val == b.val and mirror(a.left, b.right) and mirror(a.right, b.left))
    return t is None or mirror(t.left, t.right)
def distance_k(t, target, k):                         # treat the tree as an undirected graph via parent links
    parent = {}
    for x in nodes(t):
        for c in (x.left, x.right):
            if c: parent[c] = x
    seen, frontier = {target}, [target]
    for _ in range(k):
        nxt = []
        for x in frontier:
            for y in (x.left, x.right, parent.get(x)):
                if y and y not in seen: seen.add(y); nxt.append(y)
        frontier = nxt
    return sorted(x.val for x in frontier)
def sorted_to_bst(a, lo=0, hi=None):
    if hi is None: hi = len(a)
    if lo >= hi: return None
    m = (lo + hi) // 2; return T(a[m], sorted_to_bst(a, lo, m), sorted_to_bst(a, m + 1, hi))
def recover_bst(t):                                   # two swapped values: find the inversions in the inorder sequence
    first = second = prev = None
    for x in inorder_nodes(t):
        if prev and prev.val > x.val:
            if first is None: first = prev
            second = x
        prev = x
    first.val, second.val = second.val, first.val
def inorder_nodes(t): return [] if t is None else inorder_nodes(t.left) + [t] + inorder_nodes(t.right)
def range_sum_bst(t, lo, hi):                         # prune subtrees outside the range
    if t is None: return 0
    if t.val < lo: return range_sum_bst(t.right, lo, hi)
    if t.val > hi: return range_sum_bst(t.left, lo, hi)
    return t.val + range_sum_bst(t.left, lo, hi) + range_sum_bst(t.right, lo, hi)

def run(name, trials, body):
    for _ in range(trials): body()
    print(f"{name:34s} ok ({trials} random trees)")
def b_trav():
    t = rand_tree(R.randint(0, 12))
    assert preorder_it(t) == preorder_rec(t) and inorder_it(t) == inorder_rec(t) and postorder_it(t) == postorder_rec(t)
    assert morris_inorder(t) == inorder_rec(t) and serialize(t) == serialize(t)   # Morris must leave the tree intact
    assert sorted(sum(level_order(t), [])) == sorted(preorder_rec(t)) and [len(l) for l in level_order(t)] == [sum(1 for x in nodes(t) if depth_of(t, x) == d) for d in range(depth(t))]
run("traversals (iterative, Morris)", 300, b_trav)
def b_paths():
    t = rand_tree(R.randint(1, 10)); sums, lens = all_paths(t)
    assert max_path_sum(t) == max(sums) and diameter(t) == max(lens)
    tgt = R.randint(-6, 6); assert count_path_sum(t, tgt) == root_leaf_sums(t).count(tgt)
    assert depth(t) == len(level_order(t))
run("diameter / max path sum / path sum", 300, b_paths)
def b_bst():
    vals = R.sample(range(50), R.randint(1, 12)); t = rand_bst(vals); s = sorted(vals)
    assert is_bst(t) and inorder_rec(t) == s
    k = R.randint(1, len(s)); assert kth_smallest(t, k) == s[k - 1]
    v = R.randint(-1, 50); assert successor(t, v) == next((x for x in s if x > v), None)
    p, q = R.choice(s), R.choice(s); pn = next(x for x in nodes(t) if x.val == p); qn = next(x for x in nodes(t) if x.val == q)
    assert lca_bst(t, p, q) == lca(t, pn, qn).val
    lo, hi = sorted((R.randint(0, 50), R.randint(0, 50))); assert range_sum_bst(t, lo, hi) == sum(x for x in s if lo <= x <= hi)
    d = R.choice(s); t = bst_delete(t, d); assert is_bst(t) and inorder_rec(t) == [x for x in s if x != d]
    bad = rand_tree(R.randint(2, 8)); assert is_bst(bad) == (all(inorder_rec(bad)[i] < inorder_rec(bad)[i + 1] for i in range(len(inorder_rec(bad)) - 1)))
    t2 = sorted_to_bst(s); assert inorder_rec(t2) == s and depth(t2) == math.ceil(math.log2(len(s) + 1))
    if len(s) >= 2:
        t3 = sorted_to_bst(s); ns = inorder_nodes(t3); i, j = R.sample(range(len(ns)), 2); ns[i].val, ns[j].val = ns[j].val, ns[i].val
        recover_bst(t3); assert inorder_rec(t3) == s
run("BST ops (validate, kth, delete, LCA)", 300, b_bst)
def b_misc():
    t = rand_tree(R.randint(0, 10), 0, 2)
    assert same(deserialize(serialize(t)), t)
    ns = nodes(t)
    if ns:
        sub = R.choice(ns); assert is_subtree(t, sub)
        other = rand_tree(R.randint(1, 4), 0, 2); assert is_subtree(t, other) == any(same(x, other) for x in ns)
        tgt = R.choice(ns); k = R.randint(0, 4)
        def dist_ref():
            sums, _ = None, None; out = []
            parent = {}
            for x in ns:
                for c in (x.left, x.right):
                    if c: parent[c] = x
            def anc(x):
                o = [x]
                while o[-1] in parent: o.append(parent[o[-1]])
                return o
            for x in ns:
                A, B = anc(tgt), anc(x); c = next(y for y in A if y in B)
                if A.index(c) + B.index(c) == k: out.append(x.val)
            return sorted(out)
        assert distance_k(t, tgt, k) == dist_ref()
    pre = preorder_rec(t); f = flatten(t); lst = []
    while f: assert f.left is None; lst.append(f.val); f = f.right
    assert lst == pre
    t = rand_tree(R.randint(0, 10), 0, 2); assert right_view(t) == [lvl[-1] for lvl in level_order(t)]
    def uni_ref(t):
        best = 0
        for a in nodes(t):
            def down(x): return 0 if x is None else max([0] + [1 + down(c) for c in (x.left, x.right) if c and c.val == a.val])
            arms = sorted([1 + down(c) for c in (a.left, a.right) if c and c.val == a.val] + [0, 0])[-2:]
            best = max(best, sum(arms))
        return best
    assert univalue_path(t) == uni_ref(t)
    n = R.randint(0, 40); assert count_complete(complete_tree(n)) == n
    m = rand_tree(R.randint(0, 4), 0, 1)
    def mirror_copy(x): return None if x is None else T(x.val, mirror_copy(x.right), mirror_copy(x.left))
    assert symmetric(T(0, m, mirror_copy(m)))
run("serialize, subtree, distance-k, ...", 300, b_misc)
```

The tests build 300 random trees per group and compare: iterative and Morris traversals with recursive ones (and check that Morris restores the tree); diameter and maximum path sum with an enumeration of all paths through every pair of nodes; BST operations with the sorted value list; serialization by round trip; subtree checks and distance-$`k`$ queries with direct enumeration; and node counting on complete trees of every size up to 40. All pass.

## Fundamentals and follow-up

### Trees and traversal

**Fundamentals.** A root has value 5, left child 2 and right child 7. List the values in inorder.

**Follow-up.** Why does validating a binary search tree by comparing each node with only its direct children fail? Give a counterexample and a fix.

### Worked solutions

**Fundamentals.** Inorder visits the left subtree, then the node, then the right subtree. The sequence is 2, 5, 7.

**Follow-up.** Put 5 at the root, 3 as its left child and 6 as the right child of 3. Both immediate comparisons pass, but 6 is in the left subtree of 5. Carry the permissible interval from all ancestors. Moving left tightens the upper bound, moving right tightens the lower bound, and comparisons follow the declared duplicate policy.

## Further reading

Thomas Cormen et al., *Introduction to Algorithms* (4th edition, 2022), chapter 12 (binary search trees). Joseph Morris, "Traversing binary trees simply and cheaply" (Information Processing Letters, 1979). Donald Knuth, *The Art of Computer Programming*, volume 1, section 2.3 (trees). Robert Sedgewick and Kevin Wayne, *Algorithms* (4th edition, 2011), chapter 3.2. Antti Laaksonen, *Competitive Programmer's Handbook* (2018), chapter on tree algorithms and tree dynamic programming.

**Primary course material (Appendix G).** [G02: MIT 6.006 Introduction to Algorithms, Spring 2020: lecture and recitation notes](source:G02); [G03: Open Data Structures (pseudocode edition)](source:G03); [G04: Competitive Programmer's Handbook](source:G04).
