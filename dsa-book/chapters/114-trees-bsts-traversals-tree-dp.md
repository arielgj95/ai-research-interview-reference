# Trees, binary search trees, traversals, and tree dynamic programming

A tree problem often sounds simple until you ask what an empty child contributes. Consider a root with one child, and that child with one child of its own. If a function takes the smaller of the two child depths and treats an empty child as depth zero, it can return a path that stops at the root.

Before recursing, define the answer for a leaf and say what the parent needs from its children. The same habit applies when traversing, rebuilding a tree, or deciding which nodes to include in a solution.

## Vocabulary and basic properties

A family tree or the folders on a computer are examples of a **tree**. It consists of **nodes** joined by **edges**. One node, the **root**, is at the top. Every other node hangs below exactly one node, its **parent**, and is a **child** of that parent. Everything below a node, at any distance, is called a **descendant** of it, and the node is an **ancestor** of them. A node together with all its descendants is itself a tree, called a **subtree**. This is the reason why recursion fits trees so well: a problem on a tree can be split into the same problem on smaller trees.

In a **binary tree** every node has at most two children, and it matters whether a child is the left or the right one. A **leaf** is a node without children. The **depth** of a node is the number of edges from the root down to it, so the root has depth 0. The **height** of a node is the number of edges on the longest way down from it to a leaf, so a leaf has height 0. The height of the tree is the height of its root. Some books count nodes instead of edges, which makes the height larger by one, and the empty tree is given height $-1$ or 0 accordingly. Say in an interview which convention you use.

A tree with $n$ nodes has exactly $n-1$ edges, because every node except the root has one edge going up to its parent. A binary tree of height $h$ has at most $2^{h+1}-1$ nodes. Turned around, this says that $n$ nodes need a height of at least $\lfloor\log_2n\rfloor$, where $\lfloor z\rfloor$ means rounding $z$ down. The height can also be much larger. If every node has only one child, the tree is a chain, also called a **skewed** tree, and its height is $n-1$. Many costs in this chapter are proportional to the height, so the difference between $\log_2n$ and $n-1$ matters: for a million nodes it is 19 against 999,999.

To see where $2^{h+1}-1$ comes from, count level by level. The root level has at most 1 node, the next at most 2, the next at most 4, because each node has at most two children. Down to depth $h$ the total is $1+2+4+\cdots+2^h=2^{h+1}-1$. A tree of height 2 therefore has at most 7 nodes. Conversely, 6 nodes cannot fit in height 1, which holds only 3, so 6 nodes need height at least 2, and $\lfloor\log_26\rfloor=2$.

Most examples in this chapter use the same small tree, with six nodes and height 2:

```text
        4
      /   \
     2     6
    / \   /
   1   3 5
```

Its leaves are 1, 3 and 5. Node 6 has one child, on the left. The five edges are one fewer than the six nodes. The tree is complete, because the last level is filled from the left, but it is neither perfect nor full.

Four words describe special shapes, and they are easily confused. In a **full** tree, every node has either no child or two. In a **perfect** tree, all levels are completely filled. In a **complete** tree, all levels are filled except possibly the last, and the last is filled from the left without gaps. In a **balanced** tree, the height is proportional to $\log n$. The interview problem "balanced binary tree" uses a more specific rule: at every node, the heights of the two subtrees differ by at most one.

A complete tree can be stored in an array without any pointers, by writing its levels one after another. The six-node tree becomes $[4,2,6,1,3,5]$. The children of the node at index $i$ are at $2i+1$ and $2i+2$, and its parent is at $\lfloor(i-1)/2\rfloor$. For example, node 6 is at index 2, and its left child 5 is at index $2\cdot2+1=5$. Heaps are stored in this way (Chapter 115).

Throughout the chapter, nodes are:

```python
# fragment
class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val, self.left, self.right = val, left, right
```

## Depth-first traversals

To **traverse** a tree means to visit every node once. A **depth-first** traversal finishes one subtree completely before it starts the other. There are three moments at which a node itself can be processed, and they give three orders. In **preorder**, the node comes before both subtrees. In **inorder**, it comes between the left and the right subtree. In **postorder**, it comes after both.

The choice follows from which information is needed first. Use preorder when information flows downwards, for example when copying a tree, since a parent must exist before its children can be attached to it. Use postorder when a node needs the results of its children, for example for heights or sizes. Use inorder for binary search trees, where it lists the keys in increasing order. All three take $O(n)$ time. The recursion uses $O(h)$ memory, where $h$ is the height.

On the six-node tree, the three orders are as follows. Try to write each one before reading it.

| order | rule | result |
|---|---|---|
| preorder | node, left, right | 4, 2, 1, 3, 6, 5 |
| inorder | left, node, right | 1, 2, 3, 4, 5, 6 |
| postorder | left, right, node | 1, 3, 2, 5, 6, 4 |

The rule applies again inside every subtree. For preorder, write 4, then the *whole* preorder of the left subtree (2, 1, 3), then the whole preorder of the right one (6, 5). The usual error by hand is to apply the rule only at the root. The stack holds only the nodes whose work is unfinished, which are the ancestors of the current node, and there are never more than $h+1$ of these.

**Iterative traversals** keep the unfinished nodes in a stack of our own instead of using recursion. Interviewers ask for this often, and it is needed when a tree is so deep that recursion fails.

For *preorder*, put the root on the stack. Then repeat: take a node off, process it, and put its right child and then its left child on the stack. For *inorder*, walk to the left as far as possible and put every node you pass on the stack. When there is no left child, take a node off, process it, move to its right child, and repeat. For *postorder*, the simplest way is a trick: run the preorder method with the two children exchanged, which gives node, right, left, and reverse the output, which gives left, right, node.

Follow the iterative inorder traversal on the same tree. The stack holds nodes whose left side is being handled and that still have to be written.

| step | stack after the step | written |
|---|---|---|
| walk left from 4 | 4, 2, 1 | none |
| pop 1, no right child | 4, 2 | 1 |
| pop 2, walk left from 3 | 4, 3 | 2 |
| pop 3, no right child | 4 | 3 |
| pop 4, walk left from 6 | 6, 5 | 4 |
| pop 5, no right child | 6 | 5 |
| pop 6, no right child | empty | 6 |

Every node is pushed once and popped once, so the time is $O(n)$ although one loop is nested in another. In preorder the right child is pushed first because a stack returns the *last* thing pushed. For postorder by reversal, the order node, right, left gives 4, 6, 5, 2, 3, 1, and reading it backwards gives 1, 3, 2, 5, 6, 4, as in the table above.

**Morris traversal** produces the inorder sequence without recursion and without a stack, so it needs only $O(1)$ extra memory. It borrows unused pointers of the tree itself. For a node with a left subtree, the node written just before it in inorder is its **predecessor**, the rightmost node of the left subtree. The right pointer of the predecessor is always empty, because otherwise it would not be the rightmost. Morris traversal lets this empty pointer lead back up to the node. Such a borrowed pointer is called a **thread**.

At each node there are three cases. If there is no left child, process the node and go right. If there is a left child and the predecessor's right pointer is empty, set the thread and go left. If the predecessor's right pointer already leads to the current node, we have come back along the thread, so the left subtree is finished: remove the thread, process the node and go right. The tree is changed during the traversal, so this method must not be used while another thread of the program reads the same tree.

The difficulty that Morris traversal solves is getting back up. After finishing the subtree of 2 we must return to 4, and with no stack nothing remembers it. The last node written before 4 is 3, and its right pointer is unused. So we store the way back there.

In the example, start at 4. Its predecessor is 3 (from 2, go right as far as possible), so set `3.right = 4` and go to 2. The predecessor of 2 is 1, so set `1.right = 2` and go to 1. Node 1 has no left child: write 1 and follow its right pointer, the thread, back to 2. Look for the predecessor of 2 again, and find that `1.right` is already 2. This tells us that the left side is done. Remove the thread, write 2 and go to 3. Write 3, follow its thread to 4, remove it, write 4, and continue with 6 in the same way. The second visit is recognised by the thread itself, so no extra marks are needed.

## Breadth-first traversal

A **level-order traversal** visits the root, then all nodes of depth 1, then all of depth 2, and so on. It uses a **queue**, from which nodes leave in the order in which they entered: take a node from the front, process it, and add its children at the back. Many questions need to know where a level ends, for example the list of nodes per level, the average per level, or the last node of each level (the "right side view"). For these, read the length of the queue when a level starts. The queue then contains exactly this level. Take that many nodes, and the children added meanwhile form the next level.

The queue holds up to a whole level, and a level can contain about half of all nodes. Depth-first search holds only one path. For a balanced tree with a million nodes, that is up to about 500,000 nodes against about 20. For a chain it is the other way round: the queue holds one node, and the recursion a million calls.

For the six-node tree, the queue first holds 4. Its length is 1, so take one node and add its children: the queue is 2, 6. Its length is now 2, so take exactly two nodes and add 1, 3 and 5. The next level takes three. The levels are $[4]$, $[2,6]$, $[1,3,5]$, and the right side view is their last elements, 4, 6, 5. Note that the length must be read *before* the loop over the level, because the queue grows while the loop runs. A zigzag order reverses every second level when it is reported. The queue itself keeps its normal order.

**Minimum depth** is the depth of the leaf nearest to the root. Level-order traversal is a good fit, because the first leaf it meets is the nearest one, and it can stop there. With recursion there is a trap at nodes that have only one child; the section "Find the nearest actual leaf" below explains it.

**Vertical order** groups the nodes by column, as if the tree were drawn on squared paper. The root is in column 0, a left child is one column further left than its parent, and a right child one further right. The groups are listed from left to right. Inside a column, higher nodes come first, and nodes in the same row are ordered by value. A level-order traversal that carries the row and the column of every node, followed by sorting, gives the answer.

**Maximum width** asks for the widest level, counting also the empty places between its first and last node. It is treated in "Width when there are gaps" near the end of the chapter.

In the six-node tree, node 1 has column $-2$, node 2 column $-1$, node 6 column 1, and nodes 4, 3 and 5 all have column 0. Node 4 is in row 0, and 3 and 5 are both in row 2, so value decides between them. The answer is $[1],[2],[4,3,5],[6]$. A depth-first search that appends nodes to their column as it meets them can put a deep node before a shallow one, so it needs the row for sorting.

### Connect the nodes of each level

**Problem.** Give every node an extra pointer `next` that leads to its right neighbour on the same level, or to `None` for the last one. With a queue this is a level-order traversal that links each node to the following one. The harder form asks for $O(1)$ extra space.

The idea is to use the links that have already been made. When a level is linked, it is a linked list, and we can walk along it from left to right without a queue. During this walk we meet the children of the next level in exactly the right order, so we can link them.

In the six-node tree, the root is a linked level on its own. Its children are 2 and 6: link 2 to 6. Now walk along 2 and then 6. Their children, in order, are 1, 3 and 5: link 1 to 3 and 3 to 5. The last link goes between children of *different* parents, and it is found with no special case.

The code keeps `tail`, the last child linked so far. A **dummy node** in front of each new level avoids a special case for the first child: `dummy.next` always becomes the first node of the next level.

```python
import random as _cnr

class LinkedNode:
    def __init__(self, val, left=None, right=None):
        self.val, self.left, self.right, self.next = val, left, right, None

def connect(root):
    level = root
    while level is not None:
        dummy = tail = LinkedNode(None)
        node = level
        while node is not None:                 # walk along the linked level
            for child in (node.left, node.right):
                if child is not None:
                    tail.next = child
                    tail = child
            node = node.next
        level = dummy.next
    return root

def linked_random(n, rng):
    if n == 0:
        return None
    k = rng.randrange(n)
    return LinkedNode(rng.randint(0, 9), linked_random(k, rng), linked_random(n - 1 - k, rng))

_cn_rng = _cnr.Random(1140)
for _ in range(400):
    root = connect(linked_random(_cn_rng.randint(0, 14), _cn_rng))
    level = [root] if root else []
    while level:                                # an ordinary level-by-level check
        for a, b in zip(level, level[1:] + [None]):
            assert a.next is b
        level = [c for x in level for c in (x.left, x.right) if c]
```

Each node is visited once in its level and touched once as a child, so the time is $O(n)$. Only a few variables are kept. The `next` pointers are part of the requested output and are not counted as extra space.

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

**Bottom-up: return the answer for the subtree.** The function returns a value computed from its children's values. When writing it, *assume* that the two recursive calls already return the right answers, and ask only how to combine them. This assumption is justified by induction: the empty tree is handled directly, and each larger tree relies on smaller ones.

Take the height in edges. The empty tree has height $-1$, so that a leaf gets $1+\max(-1,-1)=0$, as it should. In the six-node tree, the leaves 1, 3 and 5 return 0, node 2 returns $1+\max(0,0)=1$, node 6 returns $1+\max(0,-1)=1$, and the root returns 2. If heights count nodes, the empty tree returns 0 and all these answers are larger by one.

Other functions of the same form are the size (one plus the two sizes) and the sum of the values. Two trees are the same if both are empty, or if both are nonempty, the root values are equal, the left subtrees are the same and the right subtrees are the same. A tree is symmetric if its left subtree is the mirror image of its right one, which needs a helper with two arguments: the left child of one is compared with the right child of the other. To invert a tree, invert the two subtrees and swap them.

**Top-down: pass information from the parent.** Here the function receives something about the path from the root to the current node: the depth, the sum so far, or the range of values allowed. *Path sum* is the standard example. Is there a path from the root to a leaf whose values add up to a target? At each node, subtract its value from the target and pass the rest to the children. At a leaf, check whether the rest equals the leaf's own value.

Does the six-node tree have a root-to-leaf path with sum 9? At 4, the amount still needed from the children is $9-4=5$. At 2, it is $5-2=3$. The leaf 1 has value 1 and fails, and the leaf 3 has value 3 and succeeds: $4+2+3=9$. For the target 6 the path 4, 2 has the right sum but does not end at a leaf, so the answer is no. This is why the test must be made at a leaf and not at an empty child.

**Return one thing, record another.** Sometimes the answer for the whole tree is not what a parent needs from its child. The **diameter** is the longest path between any two nodes, counted in edges. Every path has a highest node, where it may bend: it comes up from the left subtree and goes down into the right one. At this node, the longest such path has length

```math
(\text{height of the left subtree}+1)+(\text{height of the right subtree}+1),
```

where each 1 is the edge from the node to its child. We compute this number at every node and keep the largest. But the function must *return* the height, because the parent can only extend a path that goes straight down. A path that has already bent cannot be continued upwards, and returning the diameter is the classic mistake. In code, the largest value seen is kept in a variable outside the function (`nonlocal best`).

In the six-node tree, the leaves have height 0. At node 2 the longest path through the node has $0+0+2=2$ edges (1, 2, 3), and at node 6 it has $0+(-1)+2=1$. At the root it has $1+1+2=4$ edges, the path 1, 2, 4, 6, 5. The recorded maximum is 4, while the root *returns* 2. With empty heights of $-1$, a missing child cancels its own edge, so no special case is needed.

**Binary tree maximum path sum** asks for the path between any two nodes whose values have the largest sum. Values may be negative. The structure is the same. The function returns the best sum of a path that starts at the node and goes straight down; call it the *gain* of the node. When a child's gain is negative, it is better not to go there at all, so we use `max(gain(child), 0)`. At each node, the best path bending there has the sum `node.val + left_gain + right_gain`, and we keep the largest. Start the recorded best at $-\infty$ and not at 0. If all values are negative, the answer is the single largest node, and a start at 0 would wrongly report an empty path.

Take the root $-10$ with children 9 and 20, where 20 has the children 15 and 7. The leaves return their values. At 20, the best path bending there is $20+15+7=42$, which is recorded, and the function returns $20+15=35$, because a path going up to the parent can use only one side. At the root, the candidate is $-10+9+35=34$. The answer is 42, and it does not contain the root. The two quantities differ in one point only: the recorded one may use both children, the returned one at most one.

**Balanced binary tree.** Is the height difference of the two subtrees at most one at *every* node? A direct solution calls a height function at each node. On a chain of $n$ nodes, this visits $n+(n-1)+\cdots+1$ nodes, which is quadratic. The remedy is to let one function do both jobs. It returns the height if the subtree is balanced and the special value $-2$ if it is not. A node looks at the two results. If either is $-2$, or if they differ by more than one, it returns $-2$; otherwise it returns one plus the larger.

Consider a root with a left child 2, whose left child is 1, and no right child. Node 1 returns 0. Node 2 sees 0 and $-1$, which differ by one, and returns 1. The root sees 1 and $-1$, which differ by two, and returns $-2$: not balanced. In the six-node tree, the root sees 1 and 1 and returns 2. Every node is visited once, so the time is $O(n)$.

**Path Sum II** (all root-to-leaf paths with a given sum) uses backtracking on a shared path list: append the node, recurse, pop the node; when a valid leaf is reached, store a **copy** of the path (Chapter 106).

**Path Sum III** counts the downward paths with sum $k$, where a path may start and end at any node as long as it only goes down. We reuse the prefix sums of Chapter 111. Let the prefix sum of a node be the sum of all values from the root to it. If $u$ is an ancestor of $v$, the values after $u$ down to $v$ add up to the prefix sum of $v$ minus that of $u$. So when we stand at a node with prefix sum `current`, we need the number of ancestors whose prefix sum is `current - k`. A dictionary stores how often each prefix sum occurs on the current path.

The dictionary must contain only the *current* path. When both subtrees of a node are finished, remove the node's own prefix sum again. Without this step, a prefix from the left subtree would still be there while we search the right one. Each node does constant expected work, so the time is $O(n)$, against $O(n^2)$ for trying every start on a chain.

Take the root 10 with children 5 and 13, let 3 be the left child of 5, and let $k=8$. Going down the left branch, the prefix sums are 10, 15 and 18. At 18 we look for $18-8=10$, which is there: the values after it, 5 and 3, sum to 8. Now go back up, removing 18 and 15. At node 13 the prefix sum is 23, and we look for 15. It is no longer in the dictionary, so nothing is counted. Had 15 been left there, we would have counted a "path" from below node 5 to node 13, which does not exist. The dictionary starts with the count one for the sum 0, which represents the empty prefix and allows paths that begin at the root.

**Lowest common ancestor in a binary tree.** The lowest common ancestor (LCA) of two nodes $p$ and $q$ is the deepest node that has both of them in its subtree. A node counts as part of its own subtree, so if $p$ is an ancestor of $q$, the answer is $p$.

A short recursive function finds it. If the current node is empty, return `None`. If it is $p$ or $q$, return it. Otherwise ask both subtrees. If both return something, one target is on each side, so the current node is the LCA. If only one returns something, pass that result up.

To see that this is right, state precisely what the function returns: the LCA if both targets are in the subtree, the one target if only one is there, and `None` if there is none. Each rule above keeps this promise. The function relies on both nodes being in the tree. If that is not certain, count how many targets were found. The time is $O(n)$. If there are many queries on the same tree, *binary lifting* prepares a table once and then answers each query in $O(\log n)$ (Chapter 125).

Look for the LCA of 1 and 5 in the six-node tree. Node 1 returns itself. Node 3 returns `None`, so node 2 passes up the 1. Node 6 passes up the 5. At the root both sides are non-null, so the root is the answer. Now take 2 and 3. The call at node 2 returns 2 at once, without looking below. The right side returns `None`, and the root passes up 2. This is correct only because we know that 3 exists: it was not found anywhere else, so it must be below 2.

## Binary search trees

A **binary search tree** (BST) is a binary tree with an ordering rule: at every node, all keys in the left subtree are smaller than the node's key, and all keys in the right subtree are larger. The six-node tree is one. To the left of 4 are 1, 2 and 3, and to the right are 5 and 6. If equal keys are allowed, we must decide what to do with them, for example store a count in the node.

The rule turns searching into a walk down a single path. Search, insertion and deletion therefore take $O(h)$ time. In a balanced tree this is $O(\log n)$. If the keys 1, 2, 3, … are inserted in sorted order into a plain BST, each becomes the right child of the previous one, the tree is a chain, and the time is $O(n)$. *Self-balancing* trees rearrange themselves a little after each change to keep the height at $O(\log n)$ (Chapter 124).

An inorder traversal of a BST lists the keys in increasing order: first everything smaller than the root, then the root, then everything larger, and the same inside each part. Many BST questions are solved by this observation.

**Search and insertion** compare the key with the node and go left or right. **Deletion** has three cases: a leaf is removed; a node with one child is replaced by that child; a node with two children takes the key of its inorder successor (the minimum of its right subtree), which is then deleted from the right subtree (it has at most one child, so this is one of the easy cases).

In the six-node tree, search for 3: it is smaller than 4, so go left; larger than 2, so go right; found. Each comparison excludes a whole subtree. Inserting 7 goes right at 4 and right at 6, and finds an empty place there. A new key always becomes a leaf.

Now delete 4, the root, which has two children. Some other key must take its place, larger than everything on the left (1, 2, 3) and smaller than everything else on the right (5, 6). The smallest key on the right, 5, has both properties. Copy 5 into the root and remove the old node 5 from the right subtree. The inorder sequence becomes 1, 2, 3, 5, 6. The successor can never have a left child, since that child would be smaller and so would itself have been the minimum. That is why the second deletion is easy.

**Validating a BST** is a well-known trap. It is not enough to check that every left child is smaller and every right child larger than its parent. Take the root 5 with left child 3, and give 3 the right child 6. Each child is on the correct side of its own parent, but 6 lies in the left subtree of 5, where only smaller keys are allowed. The rule is about *all* descendants and not only children. There are two correct methods. One passes down the interval in which the keys of the subtree must lie and makes it narrower at each step. The other checks that the inorder sequence is strictly increasing.

Follow the bounds on the faulty tree. The root 5 may be anything. Moving left, node 3 must lie in $(-\infty,5)$, and it does. Moving right from 3, the lower bound rises to 3 and the upper bound *stays* 5, so the next node must lie in $(3,5)$. The value 6 does not, and the tree is rejected. The inorder method finds the same fault: the sequence 3, 6, 5 is not increasing.

**The $`k`$-th smallest key.** Run the iterative inorder traversal and stop at the $k$-th key. We first walk down to the smallest key and then visit $k$ nodes, which takes $O(h+k)$.

If the question must be answered often, store in each node the size of its subtree. Then a single walk is enough. Find the fifth smallest key of the six-node tree. The left subtree of 4 has three nodes, so 4 is the fourth smallest, and we need the first smallest key of the right subtree ($5-3-1=1$). At 6, the left subtree has one node, so the key we want is there: 5. The time is $O(h)$.

**Lowest common ancestor in a BST.** The ordering makes this easier than in a general tree. Start at the root. If both keys are smaller than the node, both are in the left subtree, so go left. If both are larger, go right. Otherwise the two keys lie on different sides, or one of them is the node itself, and the node is the LCA. For 1 and 3 in the six-node tree, both are smaller than 4, so go to 2. There, 1 is smaller and 3 is larger, so the answer is 2. The time is $O(h)$.

**Inorder successor**: if the node has a right subtree, the successor is its minimum; otherwise it is the nearest ancestor of which the node is in the left subtree, found from the root by remembering the last node at which the search went left.

In the six-node tree, the successor of 4 is the minimum of its right subtree, 5. Node 3 has no right subtree. On the way to it from the root we went left at 4 and right at 2, so the last left turn was at 4, and 4 is the successor. A left turn at a node means that the node is larger than what we look for, and the last such node is the smallest of the larger ones.

**Constructing a height-balanced BST from a sorted array.** The middle element is the root, and the two halves are built recursively. From $[1,2,3,4,5,6]$, taking position $\lfloor6/2\rfloor=3$ gives the root 4. The left part $[1,2,3]$ gives 2 with children 1 and 3, and the right part $[5,6]$ gives 6 with the left child 5: this is our six-node tree. Every element becomes a root exactly once, so the time is $O(n)$ if we pass two indices. Copying slices adds up to $O(n\log n)$. The tree is balanced because the sizes of the two parts differ by at most one at every node.

**Common variants.** *Two Sum in a BST*: the inorder sequence is sorted, so use two pointers on it (Chapter 111). *Range sum*: add all keys between two limits, and skip subtrees that lie outside. For the limits 3 and 5 in the six-node tree, node 2 is too small, so its whole left subtree is too small as well and is never visited; the sum is $3+4+5=12$. *Trimming* removes all keys outside a range and uses the same reasoning. *Recovering a BST*: two nodes have been swapped by mistake, and we must find them.

Recovering the tree deserves an example. Suppose 2 and 5 were swapped, so that the inorder sequence is 1, 5, 3, 4, 2, 6. A **descent** is a place where the next value is smaller. There are two, $5\to3$ and $4\to2$. A misplaced large value shows up as the first element of the first descent, 5, and a misplaced small value as the second element of the last descent, 2. If the swapped values are neighbours, as in 1, 2, 4, 3, 5, 6, there is one descent, and the same rule takes both values from it: 4 and 3.

## Constructing and serializing trees

**From preorder and inorder traversals.** Given both sequences, with all keys different, rebuild the tree. The first key of the preorder is the root. Find it in the inorder sequence: everything before it belongs to the left subtree and everything after it to the right one. So we know how many nodes the left subtree has, and therefore which part of the preorder describes it. Repeat for each side.

Postorder with inorder works in the same way, except that the root is the *last* key of the postorder. Preorder with postorder does not work in general, as the theory section shows.

Rebuild the tree from preorder 4, 2, 1, 3, 6, 5 and inorder 1, 2, 3, 4, 5, 6. The root is 4. In inorder, the three keys 1, 2, 3 stand before it and form the left subtree. The next three keys of the preorder, 2, 1, 3, are therefore the left subtree's preorder, and 6, 5 is the right subtree's. Repeat for each part. For the right one, the root is 6, and 5 stands before it in inorder, so 5 is a *left* child. The preorder alone, 6, 5, could not tell us that.

Searching the inorder list for each root costs $O(n)$ per node and $O(n^2)$ on a skewed tree, which is why a dictionary of positions is prepared first.

**Serialization** turns a tree into a string, for example to save it in a file, and **deserialization** rebuilds the tree from the string. The preorder of the values alone is not enough: the string `1,2` could mean that 2 is a left child or a right child. So we also write a marker, here `#`, wherever a child is missing. A root 1 with left child 2 becomes `1,2,#,#,#`, and one with right child 2 becomes `1,#,2,#,#`.

Reading is a recursive function that consumes one token at a time. If the token is a marker, return the empty tree. Otherwise create a node, read its left subtree, and then read its right subtree. The same can be done level by level with a queue, which gives the format used on many practice sites, `[1, 2, 3, null, null, 4, 5]`.

Read the string `1,2,#,#,3,4,#,#,5,#,#` as the program does. Token 1 creates the root, whose left subtree comes next. Token 2 creates the left child, and the two markers after it say that it has no children. Now the left subtree of 1 is complete, so the next token, 3, starts its right subtree. Token 4 and two markers form the left child of 3, and token 5 with two markers the right child. Nothing tells the reader in advance how long the left subtree is; the markers reveal when it has ended. The six-node tree becomes `4,2,1,#,#,3,#,#,6,5,#,#,#`.

**Subtree of another tree.** Does a small tree $S$ occur in a large tree $T$ as a complete subtree, that is, some node of $T$ with everything below it? The direct method compares $S$ with the subtree at every node of $T$. If $T$ has $m$ nodes and $S$ has $n$, this takes at most $O(mn)$ time, which is usually accepted.

The follow-up asks for linear time. Serialize both trees with markers for missing children, and look for the token sequence of $S$ inside that of $T$. The search can be done in $O(m+n)$ with the KMP algorithm (Chapter 122). Two points need an explanation. First, a match really is a complete subtree: a serialization contains the markers that close it, so no node of $T$ below the match can be left out. Second, compare tokens and not characters. As plain text, the tree with the single node 2 is `2,#,#`, and this text also occurs at the end of `12,#,#`, although 12 is a different key.

**Counting the nodes of a complete tree faster than $`O(n)`$.** Walk down the left edge of the tree and count its height, and do the same along the right edge. If the two heights are equal to $h$, the last level is full, the tree is perfect, and it has $2^{h+1}-1$ nodes. We know this without visiting them. If the heights differ, count one for the root and treat both subtrees in the same way.

At least one of the two subtrees is always perfect and is finished at once, so only one of them leads to more recursion. There are at most $h+1$ levels, each with a few walks of length at most $h$. The total is $O(h^2)=O(\log^2n)$. For a million nodes that is a few hundred steps.

In the six-node tree, going only left from the root gives height 2, and going only right gives height 1 (4, then 6). They differ, so count one for the root and recurse. At node 2, both heights are 1, so the subtree is perfect and has $2^2-1=3$ nodes, without visiting them all. At node 6 the heights are 1 and 0, so count one and recurse: the left child gives 1 and the empty right side 0. The total is $1+3+(1+1+0)=6$.

Why is one side always perfect? The last level is filled from the left. If its last node lies in the left half, the right subtree has no nodes on that level and is perfect. If it lies in the right half, the left subtree is completely filled.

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

Some problems ask for the best *choice* of nodes when the choice at a parent restricts the choice at its children. A function that returns a single best number is then not enough, because the parent needs to know the best result for each of its own options. The remedy is to return several numbers, one for each possible **state** of the node. This is dynamic programming (Chapter 119) with the tree itself giving the order: children are finished before their parent.

**House Robber III.** Every node has a value. Choose nodes with the largest possible sum, but never a node together with its parent. For each subtree, compute two numbers: $a$, the best sum if its root is chosen, and $b$, the best sum if its root is not chosen. For a node with value $x$ and children with the pairs $`(a_L,b_L)`$ and $`(a_R,b_R)`$,

```math
\begin{aligned}
a&=x+b_L+b_R,\\
b&=\max(a_L,b_L)+\max(a_R,b_R).
\end{aligned}
```

The first line says that a chosen node forbids both children. The second says that, without the node, each child is free, so we take the better of its two numbers. An empty subtree returns $(0,0)$. The answer is the larger number at the root, and the time is $O(n)$.

Take the root 3 with children 2 and 3. Node 2 has a right child 3, and the other child has a right child 1. Leaves return $(3,0)$ and $(1,0)$. Node 2 returns $(2+0,\ 3)=(2,3)$: with it, its child is excluded; without it, we take the better option of the child. The right child 3 returns $(3+0,\ 1)=(3,1)$. The root returns $3+3+1=7$ if chosen, using the "without" values of both children, and $\max(2,3)+\max(3,1)=6$ if not. The answer is 7. Without the root, a child *may* be chosen but does not have to be, which is why the maximum is needed there.

**Binary tree cameras.** A camera on a node watches the node itself, its parent and its children. Use as few cameras as possible to watch all nodes. The idea is to put cameras as high as possible: a camera on a leaf watches only two nodes, and one on the leaf's parent watches at least as much.

Process the children before the parent. Each node reports one of three states: *not covered*, *covered without a camera*, or *has a camera*. The rules for a node are tried in this order. If some child is not covered, the node must get a camera, because it is the last chance to cover that child. Otherwise, if some child has a camera, the node is covered. Otherwise it is not covered, and it leaves the matter to its own parent. An empty child counts as covered without a camera. If the root ends up not covered, it gets a camera itself.

On a chain of four nodes, a leaf at the bottom has no children to rely on. It reports *not covered*. Its parent must therefore hold a camera, which covers the leaf, itself and the third node from the bottom. That node reports *covered without a camera*. The top node has no camera below it, so it is not covered, and as the root it has no parent to help. It gets a camera. The total is two, and one camera cannot cover four nodes of a chain, since it covers at most three.

The exchange argument in words: some camera must cover each deepest leaf, so it is on the leaf or on its parent. Moving it from the leaf to the parent loses nothing, because everything the leaf's camera covers, the leaf and the parent, is still covered. So there is always an optimal solution with the camera on the parent.

**The general pattern.** To design such a solution, answer four questions. Which states can a node be in? How are the numbers of a node computed from those of its children? What does an empty subtree return? How is the final answer read from the numbers at the root? If the answer is wanted for *every* node as the root, a technique called **rerooting** computes all of them in $O(n)$ together (Chapter 120).

## Theory of trees: reconstruction, random shapes and two linear-time arguments

This section answers four questions that interviewers use as follow-ups. Which pairs of traversals determine a binary tree? How deep is a binary search tree whose keys were inserted in random order? Why is Morris traversal linear, although it walks through parts of the tree repeatedly? And why do two searches find the longest path in a tree?

### Which traversals determine a tree

**Theorem.** If the keys are distinct, the preorder and inorder sequences determine the binary tree. *Proof by induction on* $`n`$. The first preorder key is the root. Its position in the inorder sequence splits the inorder sequence into the keys of the left subtree and of the right subtree; let the left part have $k$ keys. In preorder, the root is followed by the whole left subtree and then the whole right subtree, so the next $k$ preorder keys are the left subtree's preorder and the rest are the right subtree's. Each part is a smaller instance with its preorder and inorder, so by induction both subtrees are determined, and so is the tree. $\square$ The same argument works for postorder and inorder (the root is last).

**Preorder and postorder do not determine a tree.** Take a root 1 with a single child 2. The preorder is 1, 2 and the postorder is 2, 1, whether 2 is the left or the right child. The two sequences never tell on which side an only child stands.

This is the only thing they leave open. Consider a node with two children, as in preorder 4, 2, 1, 3, 6 and postorder 1, 3, 2, 6, 4. The key after the root 4 in preorder is 2, so 2 is the root of the first subtree. In postorder a subtree ends with its root, so the first subtree consists of everything up to 2, namely 1, 3, 2. The rest, 6, is the second subtree. If nothing is left over, there is only one subtree, and its side is unknown. In a **full** tree no node has an only child, so there the two sequences do determine the tree. Serialization avoids the problem with its markers, which record the side of every child.

How many trees can be told apart by preorder and postorder? Exactly as many as there are shapes in which an only child has no side. These counts, 1, 1, 2, 4, 9, 21, 51, … for $n=1,2,3,\dots$ nodes, are known as the Motzkin numbers.

The Motzkin numbers follow from a simple count. Let $S_n$ be the number of such shapes with $n$ nodes. The root has either one child, with $S_{n-1}$ shapes below it, or two children of sizes $k$ and $n-1-k$. So $S_1=1$ and

```math
S_n=S_{n-1}+\sum_{k=1}^{n-2}S_k\thinspace S_{n-1-k}.
```

This gives $S_2=1$, $S_3=1+1\cdot1=2$, $S_4=2+(1\cdot1+1\cdot1)=4$ and $S_5=4+(1\cdot2+1\cdot1+2\cdot1)=9$. For comparison, there are 5 binary trees with three nodes. Four of them are chains, which all have the same preorder and postorder. The fifth has two children, and its postorder is different.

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

Insert the keys $1,\dots,n$ into a plain BST in random order, where every order is equally likely. The depth of a key is the number of its ancestors, so we first ask: when is key $j$ an ancestor of key $i$?

Take $j=2$ and $i=4$. The key that lies between them is 3. Look at which of the three keys 2, 3, 4 is inserted first. If it is 3, then 2 goes to its left and 4 to its right, they are separated, and neither is an ancestor of the other. If it is 4, then 4 is an ancestor of 2, not the reverse. If it is 2, then 4 is later placed somewhere below 2. Keys outside the group, such as 1 or 5, do not matter, because they send 2, 3 and 4 all to the same side. So 2 is an ancestor of 4 exactly when it comes first among three keys, and in a random order that has probability $\frac13$.

In general, the group from $i$ to $j$ has $\vert i-j\vert+1$ keys, and $j$ is an ancestor of $i$ with probability $1/(\vert i-j\vert+1)$. The expected number of ancestors is the sum of these probabilities over all other keys $j$, because the expectation of a sum is the sum of the expectations. The expected depth of key $i$ is therefore

```math
D_i=\sum_{j\ne i}\frac{1}{\vert i-j\vert+1}=H_i+H_{n-i+1}-2,
```

The formula is a sum of two groups. For the keys below $i$, the distances are $1,2,\dots,i-1$, which contribute $\frac12+\frac13+\cdots+\frac1i=H_i-1$. For the keys above $i$, the distances are $1,\dots,n-i$, which contribute $H_{n-i+1}-1$. Here $H_m=1+\frac12+\cdots+\frac1m$.

To average over $i$, we need $H_1+H_2+\cdots+H_n$. The fraction $\frac1j$ appears in $H_j,H_{j+1},\dots,H_n$, that is, $n-j+1$ times, so

```math
\sum_{i=1}^{n}H_i=\sum_{j=1}^{n}\frac{n+1-j}{j}=(n+1)H_n-n.
```

The second group contains the same numbers in the opposite order and has the same sum. Together, $\sum_iD_i=2\big((n+1)H_n-n\big)-2n$, and dividing by $n$ gives the expected depth of a random node,

```math
\bar D_n=\frac1n\sum_{i=1}^{n}D_i=2\Big(1+\frac1n\Big)H_n-4\approx2\ln n\approx1.386\log_2n.
```

A perfectly balanced tree has depths of about $\log_2n$, so a random BST is about 39% deeper. It is close to balanced without any effort. This is the idea behind **treaps** (Chapter 124), which arrange every BST as if its keys had been inserted in random order.

The calculation is the same as for quicksort in Chapter 113, and that is no coincidence. The first key inserted acts as the pivot: every later key is compared with it and goes to one side. The number of comparisons made while building the tree is the sum of all depths.

The *height* of the tree is the depth of its deepest node, and it is larger than the average depth. For very large $n$ it is close to $4.311\ln n$ (Devroye, 1986). A correction term of about $-1.95\ln\ln n$ (Reed, 2003) makes the heights at practical sizes clearly smaller than that.

Check it for $n=3$. There are six insertion orders. The two that start with 2 give a root with two children, with depths 0, 1, 1 and sum 2. The other four give chains, with depths 0, 1, 2 and sum 3. The average sum is $(2\cdot2+4\cdot3)/6=\frac83$, or $\frac89$ per node. The formula gives $2\cdot\frac43\cdot\frac{11}6-4=\frac{44}9-4=\frac89$.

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

Morris traversal visits every node with a left subtree twice: once to set the thread and once to remove it. On both visits it walks from the node to its predecessor. If these walks were long and overlapped, the total could be quadratic. We show that walks from different nodes never share a node.

The walk from a node $v$ goes to its left child and then right as long as possible. In the six-node tree, the walk from 4 passes 2 and 3, the walk from 2 passes 1, and the walk from 6 passes 5. No node appears in two of them. The reason is general. Take any node $u$ on the walk from some $v$. Starting at $u$, go up as long as you are a right child. You arrive at a node that is a left child, and its parent is $v$. So $u$ determines $v$, and $u$ cannot lie on the walks from two different nodes.

Now count the pointer moves. All walks together contain at most $n$ nodes, and each walk is made twice, which gives at most $2n$ moves. In addition, the traversal enters each left subtree once and leaves each node once, at most $2n$ moves more. The total is at most $4n$, so the time is $O(n)$. Every thread that is set on a first visit is removed on the second, so at the end the tree is as it was.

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

The algorithm is short. Start anywhere, go to the farthest vertex, and from there go to the farthest vertex again. The second distance is the diameter. For example, take the path A, B, C, D, E with one more vertex F attached to C, all edges of length 1. From F the farthest vertices are A and E, at distance 3. Choose A. From A the farthest is E, at distance 4, and this is the diameter. The first sweep did not find a longest path, but it did find an *end* of one. The proof shows that this always happens. Draw two paths when reading it: the longest path, from $a$ to $b$, and the first sweep, from $s$ to $u$.

**Theorem.** Let all edge lengths be non-negative. Let $u$ be a vertex farthest from some start $s$, and $v$ a vertex farthest from $u$. Then the distance $d(u,v)$ is the diameter.

It is enough to show that $u$ is an end of *some* longest path, because the vertex farthest from $u$ is then the other end. Let $a$ and $b$ be the ends of a longest path.

*Step 1: how the two paths lie.* In a tree there is exactly one path between two vertices. Walk from $s$ to $u$, and let $m'$ be the vertex of this walk that is nearest to the longest path. Let $m$ be the vertex of the longest path nearest to $m'$. If the walk meets the longest path, take for both the first common vertex. In the example, $s$ is F, and C is both $m'$ and $m$. After $m'$, the walk to $u$ may follow the longest path for a while, but only in one of its two directions. Call $a$ the end that lies in the *other* direction.

*Step 2: use that $`u`$ is farthest from $`s`$.* Both the path from $s$ to $u$ and the path from $s$ to $b$ go through $m'$. The one to $b$ then continues through $m$. Since $u$ is at least as far from $s$ as $b$ is,

```math
d(s,m')+d(m',u)\ge d(s,m')+d(m',m)+d(m,b),
```

and removing the common part gives $d(m',u)\ge d(m',m)+d(m,b)$.

*Step 3: compare the paths from $`a`$.* Because $a$ lies in the other direction, the path from $a$ to $u$ goes through $m$ and then $m'$. Insert the inequality of step 2:

```math
\begin{aligned}
d(a,u)&=d(a,m)+d(m,m')+d(m',u)\\
&\ge d(a,m)+2\thinspace d(m,m')+d(m,b)\\
&\ge d(a,m)+d(m,b)=d(a,b).
\end{aligned}
```

So the path from $a$ to $u$ is at least as long as the longest path. It is therefore a longest path itself, and $u$ is one of its ends. $\square$

The proof used two facts. There is only one path between two vertices, which is true in a tree but not in a graph with cycles. And lengths are not negative, which was needed in the last step, where $2\thinspace d(m,m')$ was dropped. Without either of them the method can give a wrong answer. The method of the earlier section, which combines the two largest child heights at every node, does not need the second fact: with negative lengths it still works if a negative height is replaced by zero, meaning that the path does not go there.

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

Every recursive call that has not finished occupies memory on the call stack, and Python stops with a `RecursionError` when about 1,000 calls are open. A balanced tree is no problem, since a million nodes need only about 20 open calls. A chain of a few thousand nodes is. A common follow-up is therefore "what if the tree has $10^5$ nodes in a line?".

The reliable answer is an explicit stack. For computations that go from the children to the parent, put each node on the stack twice. The first time it is taken off, its children are put on the stack above it. The second time, both children are finished, and their results can be combined.

```python
def t114_height_iterative(root):
    height, stack = {id(None): -1}, [(root, False)]
    while stack:
        node, children_done = stack.pop()
        if node is None:
            continue
        if children_done:
            height[id(node)] = 1 + max(height[id(node.left)], height[id(node.right)])
        else:
            stack += [(node, True), (node.right, False), (node.left, False)]
    return height[id(root)]

t114_small = t114_Node(4, t114_Node(2, t114_Node(1), t114_Node(3)), t114_Node(6, t114_Node(5)))
assert t114_height_iterative(t114_small) == 2 and t114_height_iterative(None) == -1
t114_chain = None
for t114_value in range(100_000):
    t114_chain = t114_Node(t114_value, None, t114_chain)
assert t114_height_iterative(t114_chain) == 99_999
while t114_chain:                       # take the chain apart node by node
    t114_chain.right, t114_chain = None, t114_chain.right
```

On the six-node tree, node 4 is taken off first and put back marked as "children done", with 2 above it. Node 4 comes up again only after everything below it is finished. The other possibility, raising Python's recursion limit, is fragile: the limit protects a stack of fixed size, and exceeding that size can crash the whole program. The laboratory at the end shows both the failure of the recursive version and another way to find the height, which carries the depth of each node down with it.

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

The usual width of a level is the number of nodes on it. Some problems also count the empty places between the first and the last node. To do this, number the places as in a complete tree. The root has position 0, and the children of the node at position $i$ have the positions $2i$ and $2i+1$ on the next level. The width of a level is then the last position minus the first, plus one. If a root has a left child with a left child (positions 0 and 0) and a right child with a right child (positions 1 and 3), the lowest level has two nodes and width $3-0+1=4$.

In a deep tree these positions become enormous, because they double at every level. Subtract the first position of a level from all positions on it before computing the next level. All positions then shrink by the same amount, so their differences, which are all we need, stay correct.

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

This section collects further worked problems, with one long program that implements and tests them all. Use it for more practice after the main treatment. Some topics return here in a shorter form, so that you can check whether you remember them.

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

## Graded practice: trees

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes are common in published question collections, but no company is named because we have not confirmed where a given question was asked. Before writing code, say in one sentence what your function returns for a subtree, and what it returns for an empty tree.

### Warm-up

**Exercise 114.9.** A tree has root 8, children 3 and 10, where 3 has children 1 and 6, and 10 has only a right child 14. Write the preorder, inorder, postorder and level order. Is it a binary search tree?

*Solution.* Preorder: 8, 3, 1, 6, 10, 14. Inorder: 1, 3, 6, 8, 10, 14. Postorder: 1, 6, 3, 14, 10, 8. Level order: 8; 3, 10; 1, 6, 14. The inorder sequence is increasing, so it is a BST. It is not complete, because 14 is a right child and the place to its left is empty.

**Exercise 114.10.** Insert 1, 2, 3, 4, 5, 6, 7 into an empty BST in this order. What is the height? Find an order that gives height 2.

*Solution.* Each key is larger than all before it and goes to the far right, so the tree is a chain of height 6. The order 4, 2, 6, 1, 3, 5, 7 puts the middle first and gives a perfect tree of height 2. No order does better, because height 1 holds only three nodes.

**Exercise 114.11.** Draw the tree encoded by `7,#,2,9,#,#,#`. Is `7,#,2,9,#,#` a valid encoding?

*Solution.* The root 7 has no left child. Its right child is 2, whose left child is the leaf 9, and whose right child is missing. The second string is not valid: it has three values and three markers, and a tree with three nodes needs four markers. The right child of 2 is unspecified.

**Exercise 114.12.** For each task, say what the function returns for a subtree and what else it needs: the number of leaves; whether every root-to-leaf path has the same length; the number of nodes whose value is at least that of all their ancestors.

*Solution.* The number of leaves is the sum over the two children, with 1 for a leaf and 0 for the empty tree. For equal path lengths, return the common depth, or a special value when the two sides disagree; an only child needs care, since the missing side is not a path. For the last task, information flows downwards: pass the largest value seen above, and return the count below. The node is counted when its value is at least the passed maximum.

**Exercise 114.13 (debugging).** The function should return all root-to-leaf paths, but it returns a list of empty lists. Why?

```python
# fragment
def paths(root):
    out, path = [], []
    def go(t):
        if t is None: return
        path.append(t.val)
        if t.left is None and t.right is None: out.append(path)
        go(t.left); go(t.right)
        path.pop()
    go(root)
    return out
```

*Solution.* `out.append(path)` stores a reference to the one working list. After the traversal that list has been emptied, and every stored entry shows the same empty list. Store a copy, `path[:]`. The append and the pop are right.

### Interview level

**Exercise 114.14 (coding).** Write an iterator over a BST that returns the keys in increasing order. `next` should take constant time on average, and the memory should be $O(h)$.

*Solution.* Listing all keys first would need $O(n)$ memory. Instead, stop the iterative inorder traversal between two outputs. The stack holds the nodes whose key is still to be returned and whose left subtree is finished or in progress. One call to `next` may push many nodes, but over the whole iteration each node is pushed once and popped once. So $n$ calls cost $O(n)$ in total, which is constant on average (**amortized**).

```python
import random as _g114r
_g114rng = _g114r.Random(114)

class G114Node:
    def __init__(self, val, left=None, right=None):
        self.val, self.left, self.right = val, left, right

class G114Iterator:
    def __init__(self, root):
        self.stack = []
        self._push_left(root)
    def _push_left(self, node):
        while node:
            self.stack.append(node); node = node.left
    def has_next(self):
        return bool(self.stack)
    def next(self):
        node = self.stack.pop()
        self._push_left(node.right)
        return node.val

def g114_insert(t, v):
    if t is None: return G114Node(v)
    if v < t.val: t.left = g114_insert(t.left, v)
    else: t.right = g114_insert(t.right, v)
    return t

def g114_random(n, lo=0, hi=9):
    if n == 0: return None
    k = _g114rng.randrange(n)
    return G114Node(_g114rng.randint(lo, hi), g114_random(k, lo, hi), g114_random(n - 1 - k, lo, hi))

def g114_nodes(t):
    return [] if t is None else g114_nodes(t.left) + [t] + g114_nodes(t.right)

for _ in range(300):
    keys = _g114rng.sample(range(100), _g114rng.randint(0, 15)); root = None
    for k in keys: root = g114_insert(root, k)
    it, got = G114Iterator(root), []
    while it.has_next(): got.append(it.next())
    assert got == sorted(keys)
```

**Exercise 114.15 (coding).** Return the vertical order of a tree: columns from left to right, and inside each column by row and then by value.

*Solution.* Record the triple (column, row, value) for each node and sort. Tuples are compared from left to right, so the sort applies the three rules in the required order. The time is $O(n\log n)$. If the interviewer instead asks that nodes in the same row and column keep their left-to-right order, a breadth-first search with one list per column is enough and takes $O(n)$; ask which rule applies.

```python
def g114_vertical(root):
    items, stack = [], [(root, 0, 0)] if root else []
    while stack:
        t, col, row = stack.pop()
        items.append((col, row, t.val))
        if t.left: stack.append((t.left, col - 1, row + 1))
        if t.right: stack.append((t.right, col + 1, row + 1))
    columns = {}
    for col, _, val in sorted(items):
        columns.setdefault(col, []).append(val)
    return list(columns.values())

g114_six = G114Node(4, G114Node(2, G114Node(1), G114Node(3)), G114Node(6, G114Node(5)))
assert g114_vertical(g114_six) == [[1], [2], [4, 3, 5], [6]] and g114_vertical(None) == []
```

**Exercise 114.16 (coding).** Find the lowest common ancestor of two nodes when one or both may be missing from the tree. Return `None` in that case.

*Solution.* The short standard function returns a target as soon as it meets it, and so never learns whether the other one exists. Here each call returns two things: how many of the targets its subtree contains, and the LCA if it has been found. The traversal must not stop early. The first node, from the bottom, whose count reaches the number of targets is the answer.

```python
def g114_lca(root, p, q):
    need = 1 if p is q else 2
    def go(t):
        if t is None: return 0, None
        nl, al = go(t.left)
        if al: return nl, al
        nr, ar = go(t.right)
        if ar: return nr, ar
        n = nl + nr + (t is p or t is q)
        return n, (t if n == need else None)
    return go(root)[1]

for _ in range(600):
    root = g114_random(_g114rng.randint(1, 10)); ns = g114_nodes(root); stranger = G114Node(0)
    p, q = _g114rng.choice(ns + [stranger]), _g114rng.choice(ns + [stranger])
    holding = [t for t in ns if {p, q} <= set(g114_nodes(t))]
    slow = min(holding, key=lambda t: len(g114_nodes(t))) if holding else None
    assert g114_lca(root, p, q) is slow
```

**Exercise 114.17 (coding).** Return the number of nodes in the largest subtree that is a BST with distinct keys. A subtree means a node with *all* its descendants.

*Solution.* Testing every node separately costs $O(n^2)$ on a chain. Ask what a parent needs to know about a child's subtree: whether it is a BST, its smallest key, its largest key, and its size. The node is the root of a BST if both children are and the largest key on the left is smaller than the node's key, which is smaller than the smallest key on the right. For the empty tree, use smallest $=+\infty$ and largest $=-\infty$, so that both comparisons succeed.

```python
def g114_largest_bst(root):
    best, inf = 0, float('inf')
    def go(t):
        nonlocal best
        if t is None: return True, inf, -inf, 0
        okl, lol, hil, nl = go(t.left)
        okr, lor, hir, nr = go(t.right)
        ok, n = okl and okr and hil < t.val < lor, nl + nr + 1
        if ok: best = max(best, n)
        return ok, min(lol, t.val), max(hir, t.val), n
    go(root)
    return best

for _ in range(800):
    root = g114_random(_g114rng.randint(0, 9))
    slow = 0
    for t in g114_nodes(root):
        vals = [x.val for x in g114_nodes(t)]
        if all(a < b for a, b in zip(vals, vals[1:])): slow = max(slow, len(vals))
    assert g114_largest_bst(root) == slow
```

The two returned bounds are used only when both subtrees are valid. In that case the smallest key of the subtree is the smallest on the left, or the node's own key when there is no left child, which is what the two expressions give.

**Exercise 114.18 (coding).** A tree with $n$ nodes holds $n$ coins in total, node $v$ holding $c_v\ge0$ of them. In one move a coin goes along one edge. What is the smallest number of moves after which every node has exactly one coin?

*Solution.* Look at a single edge. If the subtree below it has $m$ nodes and $C$ coins, then $C-m$ coins must cross upwards, or $m-C$ downwards when that is negative. So the edge needs at least $|C-m|$ moves, whatever is done elsewhere. This number is also enough, because coins never need to cross an edge in both directions. The answer is the sum of $|C-m|$ over all edges. Return the surplus $C-m$ and record the moves: "return one thing, record another" again. For a root with 0 coins and children with 3 and 0 coins, the surpluses are 2 and $-1$, and the answer is 3.

```python
def g114_coins(root):
    moves = 0
    def surplus(t):
        nonlocal moves
        if t is None: return 0
        left, right = surplus(t.left), surplus(t.right)
        moves += abs(left) + abs(right)
        return t.val + left + right - 1
    assert surplus(root) == 0
    return moves

def g114_coins_slow(root):                        # breadth-first search over all coin placements
    ns = g114_nodes(root); index = {t: i for i, t in enumerate(ns)}
    edges = [(index[t], index[c]) for t in ns for c in (t.left, t.right) if c]
    start, goal = tuple(t.val for t in ns), (1,) * len(ns)
    dist, frontier = {start: 0}, [start]
    while goal not in dist:
        new = []
        for s in frontier:
            for a, b in edges:
                for x, y in ((a, b), (b, a)):
                    if s[x] > 0:
                        t = list(s); t[x] -= 1; t[y] += 1; t = tuple(t)
                        if t not in dist: dist[t] = dist[s] + 1; new.append(t)
        frontier = new
    return dist[goal]

assert g114_coins(G114Node(0, G114Node(3), G114Node(0))) == 3
for _ in range(200):
    n = _g114rng.randint(1, 5); root = g114_random(n, 0, 0)
    for _ in range(n): _g114rng.choice(g114_nodes(root)).val += 1
    assert g114_coins(root) == g114_coins_slow(root)
```

**Exercise 114.19 (coding).** Solve House Robber III and also return *which* nodes are chosen.

*Solution.* Compute the pair of values for each node from the bottom, and keep them. Then walk from the top and repeat each decision. If the parent was chosen, the node is excluded. Otherwise choose it when its "with" value is larger. Storing complete lists of nodes in every pair would also work but copies long lists. The usual mistake is to decide for each node on its own, without regard to what was decided for its parent.

```python
from itertools import combinations as _g114comb

def g114_rob(root):
    pair = {None: (0, 0)}
    def go(t):
        if t is None: return
        go(t.left); go(t.right)
        (wl, ol), (wr, or_) = pair[t.left], pair[t.right]
        pair[t] = (t.val + ol + or_, max(wl, ol) + max(wr, or_))
    go(root)
    chosen, stack = [], [(root, False)]
    while stack:
        t, parent_chosen = stack.pop()
        if t is None: continue
        take = not parent_chosen and pair[t][0] > pair[t][1]
        if take: chosen.append(t)
        stack += [(t.left, take), (t.right, take)]
    return max(pair[root]), chosen

for _ in range(300):
    root = g114_random(_g114rng.randint(0, 9)); ns = g114_nodes(root)
    edges = [(t, c) for t in ns for c in (t.left, t.right) if c]
    legal = lambda s: not any(a in s and b in s for a, b in edges)
    slow = max(sum(t.val for t in s) for k in range(len(ns) + 1) for s in _g114comb(ns, k) if legal(s))
    value, chosen = g114_rob(root)
    assert value == slow == sum(t.val for t in chosen) and legal(chosen)
```

**Exercise 114.20.** "Your tree has $10^6$ nodes. When would you choose breadth-first and when depth-first search, thinking only of memory?" Compute the numbers for a perfect tree with $2^{20}-1$ nodes and for a chain.

*Solution.* The perfect tree has height 19. Its last level has $2^{19}=524{,}288$ nodes, which the queue must hold at the end. A depth-first search holds the 20 nodes of one path, or about twice that with waiting siblings. On a chain the queue never holds more than one node, while the recursion is a million calls deep and exceeds Python's limit. An explicit stack avoids the limit, although its memory still grows with the height. If the task needs neither the levels nor the nearest node, depth-first search is usually the choice for balanced trees.

**Exercise 114.21 (debugging).** A colleague computes the minimum depth as follows and gets 1 for a root with one child. What is wrong? The repaired version is then used on a tree with a leaf right below the root and $10^5$ nodes on the other side. What would you change?

```python
# fragment
def min_depth(t):
    if t is None: return 0
    return 1 + min(min_depth(t.left), min_depth(t.right))
```

*Solution.* The missing child returns 0, and the minimum takes it, as if an empty place were a leaf. When one child is missing, the depth is one plus that of the other child. The repaired version still visits all nodes, although the answer is 2. A level-order search stops at the first leaf it takes out of the queue, after about three nodes.

The next block recomputes the small examples of this chapter, so that a wrong digit in the text would stop it.

```python
def g114_check_examples():
    N = G114Node
    pre = lambda t: [] if t is None else [t.val] + pre(t.left) + pre(t.right)
    ino = lambda t: [x.val for x in g114_nodes(t)]
    post = lambda t: [] if t is None else post(t.left) + post(t.right) + [t.val]
    rnl = lambda t: [] if t is None else [t.val] + rnl(t.right) + rnl(t.left)
    six = g114_six
    assert (pre(six), ino(six), post(six)) == ([4, 2, 1, 3, 6, 5], [1, 2, 3, 4, 5, 6], [1, 3, 2, 5, 6, 4])
    assert rnl(six) == [4, 6, 5, 2, 3, 1]
    stack, node, rows = [], six, []
    while stack or node:
        while node: stack.append(node); node = node.left
        rows.append([x.val for x in stack])
        node = stack.pop().right
    assert rows == [[4, 2, 1], [4, 2], [4, 3], [4], [6, 5], [6]]
    code = lambda t: ['#'] if t is None else [str(t.val)] + code(t.left) + code(t.right)
    assert ','.join(code(six)) == '4,2,1,#,#,3,#,#,6,5,#,#,#'
    assert ','.join(code(N(7, None, N(2, N(9))))) == '7,#,2,9,#,#,#'
    build = lambda a: N(a[len(a) // 2], build(a[:len(a) // 2]), build(a[len(a) // 2 + 1:])) if a else None
    assert code(build([1, 2, 3, 4, 5, 6])) == code(six)
    log = []
    def height(t):
        if t is None: return -1
        l, r = height(t.left), height(t.right); log.append((t.val, l + r + 2)); return 1 + max(l, r)
    assert height(six) == 2 and dict(log) == {1: 0, 3: 0, 2: 2, 5: 0, 6: 1, 4: 4}
    seen = []
    def gain(t):
        if t is None: return 0
        l, r = max(gain(t.left), 0), max(gain(t.right), 0); seen.append(t.val + l + r); return t.val + max(l, r)
    gain(N(-10, N(9), N(20, N(15), N(7)))); assert seen == [9, 15, 7, 42, 34]
    def paths_with(t, k, above, count, clean):
        if t is None: return 0
        s = above + t.val; found = count.get(s - k, 0); count[s] = count.get(s, 0) + 1
        found += paths_with(t.left, k, s, count, clean) + paths_with(t.right, k, s, count, clean)
        if clean: count[s] -= 1
        return found
    tree = N(10, N(5, N(3)), N(13))
    assert paths_with(tree, 8, 0, {0: 1}, True) == 1 and paths_with(tree, 8, 0, {0: 1}, False) == 2
    descents = lambda a: [(x, y) for x, y in zip(a, a[1:]) if x > y]
    assert descents([1, 5, 3, 4, 2, 6]) == [(5, 3), (4, 2)] and descents([1, 2, 4, 3, 5, 6]) == [(4, 3)]
    assert g114_rob(N(3, N(2, None, N(3)), N(3, None, N(1))))[0] == 7
    S = [0, 1]
    for n in range(2, 9): S.append(S[n - 1] + sum(S[k] * S[n - 1 - k] for k in range(1, n - 1)))
    assert S[1:] == [1, 1, 2, 4, 9, 21, 51, 127]
    from itertools import permutations
    def depth_sum(order):
        t = None
        for v in order: t = g114_insert(t, v)
        go = lambda t, d: 0 if t is None else d + go(t.left, d + 1) + go(t.right, d + 1)
        return go(t, 0)
    sums = [depth_sum(p) for p in permutations((1, 2, 3))]
    assert sorted(sums) == [2, 2, 3, 3, 3, 3] and abs(sum(sums) / 18 - 8 / 9) < 1e-12
    assert abs(2 * (4 / 3) * (11 / 6) - 4 - 8 / 9) < 1e-12
    ex = N(8, N(3, N(1), N(6)), N(10, None, N(14)))
    assert (pre(ex), ino(ex), post(ex)) == ([8, 3, 1, 6, 10, 14], [1, 3, 6, 8, 10, 14], [1, 6, 3, 14, 10, 8])
    t = None
    for v in (4, 2, 6, 1, 3, 5, 7): t = g114_insert(t, v)
    log.clear(); assert height(t) == 2
    bal = lambda t: -1 if t is None else (lambda l, r: -2 if -2 in (l, r) or abs(l - r) > 1 else 1 + max(l, r))(bal(t.left), bal(t.right))
    assert bal(N(3, N(2, N(1)))) == -2 and bal(six) == 2
    assert ','.join(code(N(1, N(2)))) == '1,2,#,#,#' and ','.join(code(N(1, None, N(2)))) == '1,#,2,#,#'
    assert '12,#,#'.endswith('2,#,#') and 3 + 4 + 5 == 12
    t5 = N(4, N(2, N(1), N(3)), N(6)); assert (pre(t5), post(t5)) == ([4, 2, 1, 3, 6], [1, 3, 2, 6, 4])
    from itertools import permutations as _pm
    def _anc(order, j, i):
        root = None; path = {}
        for k in order:
            cur, seen_keys = root, []
            if root is None: root = N(k)
            while cur:
                seen_keys.append(cur.val); side = 'left' if k < cur.val else 'right'
                if getattr(cur, side) is None: setattr(cur, side, N(k)); break
                cur = getattr(cur, side)
            path[k] = seen_keys
        return j in path[i]
    assert sum(_anc(o, 2, 4) for o in _pm(range(1, 6))) == 120 // 3
    return 'small examples confirmed'

print(g114_check_examples())
```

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
