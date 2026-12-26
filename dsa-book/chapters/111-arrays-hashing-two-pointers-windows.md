# Arrays, hashing, two pointers, sliding windows, and prefix sums

Suppose you must find two numbers in a list that add up to 100. The first program that comes to mind compares every number with every other one. For ten numbers this is fine. For a million numbers it means about 500 billion comparisons, and almost all of them are wasted, because the program forgets everything it has read and starts again.

Every technique in this chapter removes such waste, and there are only a few of them. A dictionary remembers what has been read. Two pointers in a sorted list rule out many pairs with one comparison. A sliding window changes a sum instead of calculating it again. A prefix sum answers a question about a range by one subtraction. A difference array writes down where a change begins and where it ends instead of carrying it out everywhere. The skill that interviews test is to see which waste a problem contains, to choose the technique that removes it, and to explain why the shorter program still finds every answer.

## How the problems are presented

Each problem has its own heading, and everything about it stands there. We begin with the task and a small input. Then comes the simplest program that is certainly correct, and the question of what work it repeats. The better program follows, and the same small input is run through it in a table, one line for each step. After that come the reason why it is correct, its cost, mistakes that people really make, and the ways in which interviewers change the question. For the mistakes we ran the wrong program too, so you can see what it returns.

Two habits make this reading useful. Cover the better program and try to write it from the paragraph before it. Then take a pencil and fill in the table for an input of your own.

The programs build on each other: a later one may use a name that an earlier one has imported or defined. Only blocks that begin with the line `# fragment` cannot be run, because they show a pattern with gaps.

### A small test helper

A program that works on one example can still be wrong. A good way to find mistakes is to write the slow, obviously correct program too, to let both run on many small random inputs, and to stop at the first difference (Chapter 105 explains why small inputs find most mistakes). All tests of this chapter use the following helper.

```python
import copy
import itertools
import math
import random
from collections import Counter, defaultdict

rng = random.Random(111)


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

The function `make_input` returns a tuple with the arguments of one call. The comma in `(random_list(0, 5, 8),)` is therefore needed: it makes a tuple that contains one list. Small values and short lists are chosen on purpose, because repeated values, empty lists and sums of zero then occur often.

## Arrays as a data structure

An **array** stores its elements one after another in memory, with no gaps. This makes finding an element a matter of arithmetic. Suppose the array begins at memory address 1,000 and each element takes 8 bytes. Element 0 is at address 1,000, element 1 at 1,008, and element 5 at 1000 + 5 · 8 = 1040. The computer does one multiplication and one addition, whatever the index is, so reading the element at index `i` takes constant time, written $O(1)$. Reading any position directly in this way is called **random access**. A linked list does not have it: to reach the fifth node, you must follow the links one by one (Chapter 112).

The same layout explains the other costs. To search an unsorted array for a value, you may have to look at every element. With $n$ elements this is $O(n)$. To insert at the front of an array of 1,000 elements, all 1,000 must first move one place to the right, so inserting or deleting at the front or in the middle is also $O(n)$. Appending at the end of a Python list is $O(1)$ **amortized**. This means that a single append can be slow, because the list sometimes has to be copied to a larger block of memory, but the total cost of $n$ appends is proportional to $n$ (Chapter 106).

Neighbours in memory have one more advantage. The processor does not fetch single numbers from memory. It fetches a block of about 64 bytes, called a **cache line**, and keeps it in a small fast memory. After reading element 0, the next seven elements of 8 bytes are therefore already close at hand. This property is called **locality**. It is why a scan of an array often runs several times faster than a walk through a linked list of the same length, although both are $O(n)$. (A Python list stores references next to each other, and the objects may lie elsewhere. Arrays of NumPy or of C store the numbers themselves.)

Strings in Python are arrays of characters that cannot be changed (Chapter 106). When a problem says "modify the string in place", turn it into a list of characters, change that, and join it at the end.

### Subarray, subsequence, subset

Three words will be used all the time and must not be confused. Take the array `[4, 7, 1]`. A **subarray** (for text, a **substring**) is a block of neighbouring elements, such as `[4, 7]` or `[7, 1]`. A **subsequence** keeps the original order but may skip elements, so `[4, 1]` is a subsequence and not a subarray. A **subset** ignores order altogether. Most problems of this chapter are about subarrays.

How many nonempty subarrays does an array of length $n$ have? A subarray that starts at the first element can end at any of $n$ places, one that starts at the second element at any of $n-1$ places, and so on down to 1. The total is $n+(n-1)+\cdots+1=n(n+1)/2$. For three elements this gives 6: three of length one, two of length two, one of length three.

This number tells you what to expect. A program that examines every subarray takes at least about $n^2/2$ steps, and one that also adds up each subarray from the beginning takes on the order of $n^3$. With 100,000 elements there are about five billion subarrays. Every technique below avoids looking at most of them, and the question to ask is always the same: how do we know that the ones we skipped cannot matter?

## Hashing: from search to lookup

Suppose someone gives you a list of names and asks whether "Ada" is on it. With a plain list you read names until you find it. A **hash set** works differently. It computes a number from the name, the **hash**, uses this number to choose a storage slot, and looks only there. A **hash map**, in Python a dictionary, stores a value next to each key, for example the position where the name was seen.

On average, finding, adding or removing a key takes a constant number of steps, however many keys are stored. In rare bad cases, when many keys fall into the same slot, one operation can take $O(n)$ steps. Chapter 106 explains the mechanism. "Expected $O(n)$" below refers to the average. A key must be **hashable**, which for the built-in types of Python means that it cannot be changed: numbers, strings and tuples of such things are allowed, lists and dictionaries are not.

The family is easy to recognize. Whenever the slow program searches the elements that it has already read, for a certain value, a set or a dictionary can replace the search. The common pattern is this one.

```python
# fragment
seen = {}
for index, item in enumerate(items):
    if what_i_look_for(item) in seen:
        use(seen[what_i_look_for(item)], index)
    seen[key_of(item)] = what_i_must_remember
```

For each problem you decide three things: what the current element looks for, under which key it is stored for later elements, and what must be remembered next to the key (nothing, an index, a count, or a list).

### Contains Duplicate

The task is to say whether some value occurs at least twice in a list. For `[4, 7, 1, 7, 3]` the answer is yes, because of the 7. An empty list and a list with one element have no duplicate. There is little to ask here, except whether the list may be changed (then it could be sorted in place) and whether it fits into memory.

The simplest program compares every pair.

```python
def contains_duplicate_slow(nums):
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            if nums[i] == nums[j]:
                return True
    return False
```

For $n$ elements this makes up to $n(n-1)/2$ comparisons, which is $O(n^2)$. The waste is visible in the example. For every element the program walks through the others, only to ask "is this value among them?". A set answers this question in one step, if it contains the values that have been read so far.

```python
def contains_duplicate(nums):
    seen = set()
    for value in nums:
        if value in seen:
            return True
        seen.add(value)
    return False
```

| `value` | `seen` before the check | already seen? | what happens |
|---|---|---|---|
| 4 | empty | no | add 4 |
| 7 | `{4}` | no | add 7 |
| 1 | `{4, 7}` | no | add 1 |
| 7 | `{4, 7, 1}` | yes | return `True` |

The last value, 3, is never read. The program is right because `seen` always contains exactly the values that stand before the current one. If some value occurs twice, then at the moment when its second copy is read, the first copy is in the set. If the loop ends, no element had an equal one before it, so there is no duplicate. The time is $O(n)$ expected, and the set needs $O(n)$ memory. Sorting a copy and comparing neighbours is the other good answer: it takes $O(n\log n)$ time, and little extra memory if the list may be sorted in place.

Two mistakes occur. If the two lines in the loop are exchanged, so that the value is added before the question, every value finds itself, and the wrong program answers `True` for the list `[4]`. The other mistake does not change the answer but the cost: if `seen` is a list, `value in seen` walks through it, and the program is as slow as the first one.

**Duplicates that are close together.** A common change is: are there two equal values at most `k` positions apart? Now only the last `k` values matter. Keep them in the set and remove the one that has become too old.

```python
def contains_nearby_duplicate(nums, k):
    window = set()
    for index, value in enumerate(nums):
        if value in window:
            return True
        window.add(value)
        # The next element may look back k positions, so keep k values.
        if len(window) > k:
            window.remove(nums[index - k])
    return False
```

For `[1, 2, 3, 1, 1]` and `k = 2`, the first two 1s are three positions apart and do not count, but the last two are neighbours.

| `index` | `value` | `window` before the check | what happens |
|---|---|---|---|
| 0 | 1 | empty | add 1 |
| 1 | 2 | `{1}` | add 2 |
| 2 | 3 | `{1, 2}` | add 3, remove 1 (index 0) |
| 3 | 1 | `{2, 3}` | add 1, remove 2 (index 1) |
| 4 | 1 | `{1, 3}` | return `True` |

The set never holds more than `k + 1` values, so the memory is $O(k)$, and a stream of any length can be checked. Exercise 111.20 asks the harder question, whether two values are close together in position *and* in size.

```python
assert not contains_duplicate([])
assert not contains_duplicate([4])
assert contains_duplicate([4, 7, 1, 7, 3])
assert not contains_nearby_duplicate([1, 1], 0)
compare(contains_duplicate, contains_duplicate_slow, lambda: (random_list(0, 9, 8),))


def nearby_slow(nums, k):
    pairs = itertools.combinations(range(len(nums)), 2)
    return any(nums[i] == nums[j] and j - i <= k for i, j in pairs)


compare(contains_nearby_duplicate, nearby_slow,
        lambda: (random_list(0, 5, 8), rng.randint(0, 4)))
```

### Two Sum

Given a list `nums` and a number `target`, find two positions whose values add up to `target`. For `nums = [5, 2, 8, 4]` and `target = 6`, the answer is `(1, 3)`, because 2 + 4 = 6. The task leaves several things open, and it is good to ask about them. May one element be used twice? (No, the two positions must differ.) What should be returned if there is no such pair, or more than one? Here we return `None` and any one of the pairs.

The simplest program tries all pairs.

```python
def two_sum_slow(nums, target):
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            if nums[i] + nums[j] == target:
                return (i, j)
    return None
```

This takes $O(n^2)$ time. Look at what the inner loop does for the last element of the example, the 4. Its partner must have the value 6 − 4 = 2 and nothing else. So the program is searching for one known value. This is the **complement pattern**: if the current element tells you exactly which partner it needs, do not search for the partner, look it up. We store every value that has been read together with its position.

```python
def two_sum(nums, target):
    index_of = {}
    for j, value in enumerate(nums):
        partner = target - value
        if partner in index_of:
            return (index_of[partner], j)
        index_of[value] = j
    return None
```

| `j` | `value` | `partner` | `index_of` before the check | what happens |
|---|---|---|---|---|
| 0 | 5 | 1 | empty | store 5 with index 0 |
| 1 | 2 | 4 | `{5: 0}` | store 2 with index 1 |
| 2 | 8 | −2 | `{5: 0, 2: 1}` | store 8 with index 2 |
| 3 | 4 | 2 | `{5: 0, 2: 1, 8: 2}` | found: return `(1, 3)` |

The pair was found when its second member was read. This is always so, and it is the reason why looking only backwards misses nothing: when we stand on the later of the two elements, the earlier one is already stored. Before each check, the dictionary contains exactly the values at the positions before `j`. One pass is enough, so the time is $O(n)$ expected and the memory $O(n)$.

The order of the last two steps matters. If a value is stored before the check, it can find itself: for `nums = [3, 5]` and target 6, the wrong program returns `(0, 0)` and uses the 3 twice. With the check first, this cannot happen, and `[3, 3]` still works, because the second 3 finds the first one. A related mistake appears in versions with two passes, which first store all values and then look for partners. They must test that the two positions differ. Exercise 111.12 follows this error in detail.

**Count the pairs.** If the question is *how many* pairs of positions have the sum `target`, one position per value is not enough. Store how often each value has occurred.

```python
def count_pairs_with_sum(nums, target):
    times_seen = Counter()
    pairs = 0
    for value in nums:
        pairs += times_seen[target - value]
        times_seen[value] += 1
    return pairs
```

For `[2, 4, 2, 4]` and target 6, there are four pairs, since each 2 fits each 4.

| `value` | partner | `times_seen` before | new pairs | `pairs` after |
|---|---|---|---|---|
| 2 | 4 | empty | 0 | 0 |
| 4 | 2 | `{2: 1}` | 1 | 1 |
| 2 | 4 | `{2: 1, 4: 1}` | 1 | 2 |
| 4 | 2 | `{2: 2, 4: 1}` | 2 | 4 |

Compare the two programs. One remembers *where* a value was, the other *how often*. The question decides what to store. A third form of the question asks for the number of different pairs of *values*; it is Exercise 111.24.

**Numbers that arrive one at a time.** Sometimes you must build an object that receives numbers and can say at any time whether two of them have a given sum. Here the target is not known when a number arrives, so nothing can be prepared for it. Store counts, and search when the question comes.

```python
class PairSums:
    def __init__(self):
        self.count = Counter()

    def add(self, value):
        self.count[value] += 1

    def has_pair(self, target):
        for value in self.count:
            partner = target - value
            copies_needed = 2 if partner == value else 1
            if self.count.get(partner, 0) >= copies_needed:
                return True
        return False


numbers = PairSums()
for number in (3, 8, 1):
    numbers.add(number)
assert numbers.has_pair(9)
assert not numbers.has_pair(6)
numbers.add(3)
assert numbers.has_pair(6)
```

Adding costs $O(1)$ and a question $O(n)$. The target 6 needs two copies of 3, which exist only after the second 3 has been added. If questions are frequent and additions rare, one can store all sums of pairs instead, so that adding costs $O(n)$ and a question $O(1)$.

If the list is sorted, two pointers find the pair without any extra memory. This version, under "Two Sum on a sorted array", is the basis of 3Sum.

```python
def has_pair(nums, target):
    return two_sum_slow(nums, target) is not None


assert two_sum([], 6) is None
assert two_sum([3], 6) is None
assert two_sum([3, 3], 6) == (0, 1)


def check_two_sum(nums, target):
    answer = two_sum(nums, target)
    if answer is None:
        return False
    i, j = answer
    return i < j and nums[i] + nums[j] == target


def count_pairs_slow(nums, target):
    pairs = itertools.combinations(nums, 2)
    return sum(a + b == target for a, b in pairs)


number_and_list = lambda: (random_list(-5, 5, 9), rng.randint(-6, 6))
compare(check_two_sum, has_pair, number_and_list)
compare(count_pairs_with_sum, count_pairs_slow, number_and_list)
```

### Anagrams and other questions about counts

Two words are **anagrams** if they have the same letters, each the same number of times. "silent" and "listen" are anagrams. "aab" and "abb" are not: they have the same length and the same *set* of letters, but not the same counts. Ask whether capital letters, spaces and punctuation count. If they do not, clean both words first.

Sorting both words and comparing them is a complete solution, with $O(L\log L)$ time for words of length $L$. But the order of the letters is not needed, only how often each occurs. So count the letters of the first word up and those of the second word down.

```python
def are_anagrams(first, second):
    if len(first) != len(second):
        return False
    balance = defaultdict(int)
    for a, b in zip(first, second):
        balance[a] += 1
        balance[b] -= 1
    return all(count == 0 for count in balance.values())
```

For "aab" and "abb":

| `a` | `b` | `balance` after both changes |
|---|---|---|
| a | a | `{'a': 0}` |
| a | b | `{'a': 1, 'b': -1}` |
| b | b | `{'a': 1, 'b': -1}` |

At the end `a` stands at 1 and `b` at −1, so the answer is no. For anagrams every letter returns to 0. The time is $O(L)$, and the memory is proportional to the number of different letters. In Python you may also write `Counter(first) == Counter(second)`, but be ready to write the loop. The typical mistake is to compare sets, as in `set(first) == set(second)`, which says yes for "aab" and "abb".

A few other short questions use the same idea of a **frequency map**. The first asks for the position of the **first character that occurs only once**. For "level", it is the `v` at position 2.

```python
def first_unique(text):
    times = Counter(text)
    for index, char in enumerate(text):
        if times[char] == 1:
            return index
    return -1
```

Two passes are needed. When the first `l` is read, nothing yet says that another `l` will come. After the first pass the counts are l: 2, e: 2, v: 1. The second pass reads `l` (2), `e` (2) and stops at `v`.

The second question: can a **ransom note** be built from the letters of a magazine, where each letter can be used once? Count the letters of the magazine and take away those of the note.

```python
def can_build(note, magazine):
    available = Counter(magazine)
    for char in note:
        if available[char] == 0:
            return False
        available[char] -= 1
    return True
```

For the note "aab" and the magazine "abc", the supply is a: 1, b: 1, c: 1. The first `a` takes the only `a`, the second `a` finds 0, and the answer is no. All these programs read each input once or twice and are $O(n)$.

```python
assert are_anagrams("silent", "listen")
assert are_anagrams("", "")
assert not are_anagrams("", "a")
assert first_unique("level") == 2
assert first_unique("") == -1
assert not can_build("aab", "abc")
two_words = lambda: (random_text("abc", 4), random_text("abc", 4))
compare(are_anagrams, lambda s, t: sorted(s) == sorted(t), two_words)
compare(can_build, lambda s, t: not Counter(s) - Counter(t), two_words)
compare(first_unique,
        lambda s: next((i for i in range(len(s)) if s.count(s[i]) == 1), -1),
        lambda: (random_text("abcd", 7),))
```

### Group Anagrams

Given a list of words, put the words that are anagrams of each other into groups. For `["eat", "tan", "ate", "nat", "bat"]` the groups are `eat, ate`, then `tan, nat`, then `bat`. Ask whether the order of the groups matters (usually not) and which characters occur.

The direct way compares each word with one word of every group that exists so far.

```python
def group_anagrams_slow(words):
    groups = []
    for word in words:
        for group in groups:
            if are_anagrams(group[0], word):
                group.append(word)
                break
        else:
            # No existing group fits, so the word starts a new one.
            groups.append([word])
    return groups
```

With $m$ words that all belong to different groups, this makes about $m^2/2$ comparisons of words. Again we search among things that we have already seen. To look up the right group directly, we need a **key** that is the same for all anagrams and different for all other words. Sorting the letters gives such a key: "eat" and "ate" both become "aet".

```python
def group_anagrams(words):
    groups = defaultdict(list)
    for word in words:
        key = "".join(sorted(word))
        groups[key].append(word)
    return list(groups.values())
```

| `word` | `key` | `groups` afterwards |
|---|---|---|
| eat | aet | `{'aet': ['eat']}` |
| tan | ant | `{'aet': ['eat'], 'ant': ['tan']}` |
| ate | aet | `{'aet': ['eat', 'ate'], 'ant': ['tan']}` |
| nat | ant | `{'aet': ['eat', 'ate'], 'ant': ['tan', 'nat']}` |
| bat | abt | `{'aet': ['eat', 'ate'], 'ant': ['tan', 'nat'], 'abt': ['bat']}` |

No word was compared with another word. If a word has at most $L$ letters, a key costs $O(L\log L)$ and all $m$ words together $O(mL\log L)$. For words of lowercase letters, the 26 counts are a key that costs only $O(L)$.

```python
def letter_counts(word):
    counts = [0] * 26
    for char in word:
        counts[ord(char) - ord("a")] += 1
    return tuple(counts)
```

For "eat" this is a tuple with a 1 at the positions of `a`, `e` and `t` and 0 elsewhere. It must be a tuple, because a list cannot be a key: Python would stop with `TypeError: unhashable type: 'list'`.

The mistakes here are bad keys. With `key = frozenset(word)` the words "aab" and "abb" land in the same group: the wrong program returns `[['aab', 'abb']]`. A more hidden mistake is to join the counts into one string without a separator. One `a` and eleven `b` give the counts 1 and 11, and eleven `a` and one `b` give 11 and 1. Written together, both become "111" followed by zeros. Use the tuple, or put a separator between the numbers.

```python
assert group_anagrams([]) == []
assert group_anagrams([""]) == [[""]]
joined = lambda word: "".join(map(str, letter_counts(word)))
assert joined("a" + 11 * "b") == joined(11 * "a" + "b")
assert letter_counts("a" + 11 * "b") != letter_counts(11 * "a" + "b")
sort_groups = lambda groups: sorted(sorted(group) for group in groups)
compare(lambda words: sort_groups(group_anagrams(words)),
        lambda words: sort_groups(group_anagrams_slow(words)),
        lambda: ([random_text("abc", 3) for _ in range(rng.randint(0, 8))],))
```

### Designing keys

Group Anagrams shows a general method: to put equivalent things together, find a key and let the dictionary do the rest. A good key has three properties. All equivalent inputs give the same key, inputs that are not equivalent give different keys, and the key is hashable. Three more examples follow.

**Shifted strings.** Two words belong together if one becomes the other when every letter moves the same number of places in the alphabet, where `a` follows `z`. So "abc", "bcd" and "xyz" belong together, and "az" and "ba" too. What does not change when all letters move? The steps between neighbours. For "abc" and "xyz" the steps are (1, 1), and for "abd" they are (1, 2).

```python
def shift_key(word):
    steps = []
    for current, following in zip(word, word[1:]):
        steps.append((ord(following) - ord(current)) % 26)
    return (len(word), tuple(steps))


def group_shifted(words):
    groups = defaultdict(list)
    for word in words:
        groups[shift_key(word)].append(word)
    return list(groups.values())


assert shift_key("abc") == shift_key("xyz") == (3, (1, 1))
assert shift_key("za") == shift_key("ab") == (2, (1,))
assert group_shifted(["abc", "az", "xyz", "ba", "abd"]) == [
    ["abc", "xyz"], ["az", "ba"], ["abd"]]
```

The remainder `% 26` handles the end of the alphabet: from `z` to `a` the difference is −25, and −25 % 26 = 1. The length is part of the key because the empty word and a word of one letter both have no steps.

**Directions.** Which points lie on one line through a given point? Take the point (0, 0) and the others (2, 4), (3, 6), (−1, −2) and (1, 3). The first three lie on one line, so their keys must agree. Dividing by the greatest common divisor makes (2, 4) and (3, 6) both (1, 2). The third becomes (−1, −2), the same line in the opposite direction. So we also fix a sign: the horizontal difference must be positive, and if it is 0, the vertical one.

```python
def direction_key(dx, dy):
    divisor = math.gcd(dx, dy)
    dx //= divisor
    dy //= divisor
    if dx < 0 or (dx == 0 and dy < 0):
        dx = -dx
        dy = -dy
    return (dx, dy)


keys = [direction_key(*point) for point in [(2, 4), (3, 6), (-1, -2), (1, 3)]]
assert keys == [(1, 2), (1, 2), (1, 2), (1, 3)]
assert direction_key(0, -5) == (0, 1)
```

The largest group has three points, so together with the starting point the line contains four. A floating-point slope `dy / dx` would be a bad key: it fails for vertical lines, and two different slopes can be rounded to the same number (Chapter 106). Exercise 111.18 uses this key to find the largest number of points on one line.

**Boxes of a Sudoku.** The cell in row 4 and column 7 lies in the box with the key `(4 // 3, 7 // 3)`, which is (1, 2). The section on matrices uses it.

### Longest Consecutive Sequence

Given unsorted integers, find the length of the longest run of consecutive values, wherever they stand. For `[100, 4, 200, 1, 3, 2]` the answer is 4, because 1, 2, 3 and 4 are all present. Repeated values count once, and for an empty list the answer is 0. The interviewer usually asks for linear time.

Sorting solves the problem in $O(n\log n)$: equal values are removed, and then we walk along and count how long each value is one more than the last.

```python
def longest_consecutive_sorted(nums):
    best = 0
    length = 0
    previous = None
    for value in sorted(set(nums)):
        if previous is not None and value == previous + 1:
            length += 1
        else:
            length = 1
        best = max(best, length)
        previous = value
    return best
```

Can we do without the order? With a set we can ask at once whether a value is present. Starting from 1 we ask for 2, 3, 4 and 5, and find that 5 is missing. The run has length 4. Doing this from *every* value would be wasteful: from 2 we would count 2, 3, 4 again, and from 3 again 3, 4. The observation is that only the smallest value of a run is worth starting from, and it is easy to recognize: the value just below it is missing.

```python
def longest_consecutive(nums):
    present = set(nums)
    best = 0
    for value in present:
        if value - 1 in present:
            # A longer run starts further down, so nothing can begin here.
            continue
        length = 1
        while value + length in present:
            length += 1
        best = max(best, length)
    return best
```

| `value` | is `value - 1` present? | what happens | `length` | `best` afterwards |
|---|---|---|---|---|
| 1 | no, 0 is missing | count 1, 2, 3, 4; 5 is missing | 4 | 4 |
| 2 | yes, 1 | skip | — | 4 |
| 3 | yes, 2 | skip | — | 4 |
| 100 | no, 99 is missing | count 100; 101 is missing | 1 | 4 |
| 4 | yes, 3 | skip | — | 4 |
| 200 | no, 199 is missing | count 200; 201 is missing | 1 | 4 |

(A set has no meaningful order. The table shows the order in which Python happened to go through it.)

Every run is counted from its smallest value, and the longest run is among them, so the answer is right. Two nested loops look like $O(n^2)$, but they are not. The inner loop does work only at the start of a run, and there it walks through the values of this run. Every value belongs to exactly one run. So all inner loops together take at most as many steps as there are values, and the total is $O(n)$ expected time and $O(n)$ memory.

If you leave out the test with `continue`, the answer stays right, but a single run of $n$ values now costs about $n^2/2$ steps; the laboratory at the end of the chapter counts them. It is also a mistake to loop over `nums` instead of the set. A list with 5,000 copies of the value 1 and the values 2 to 5,000 would then count the same long run 5,000 times.

**Numbers that arrive one at a time.** Suppose the values come one by one, and after each we want the longest run so far. It is enough to store, at the two *ends* of each run, how long it is. A new value joins the run on its left and the run on its right.

```python
class ConsecutiveRuns:
    def __init__(self):
        self.length_at = {}
        self.best = 0

    def add(self, value):
        if value in self.length_at:
            return self.best
        left = self.length_at.get(value - 1, 0)
        right = self.length_at.get(value + 1, 0)
        total = left + 1 + right
        self.length_at[value] = total
        # Only the entries at the two ends of the run must be correct.
        self.length_at[value - left] = total
        self.length_at[value + right] = total
        self.best = max(self.best, total)
        return self.best


runs = ConsecutiveRuns()
assert [runs.add(value) for value in [1, 2, 4, 5, 3, 3]] == [1, 2, 2, 2, 5, 5]
```

After 1, 2, 4 and 5 have arrived, there are two runs of length 2. The value 3 finds a run of length 2 that ends at 2 and one of length 2 that starts at 4. Together this makes 5, and the entries at 1 and 5 are set to 5. Entries inside a run may be out of date, but nobody asks for them, because a new value can only touch a run at its ends. Each `add` takes constant expected time.

```python
assert longest_consecutive([]) == 0
assert longest_consecutive([7]) == 1
assert longest_consecutive([1, 2, 2, 3]) == 3


def longest_by_arrival(nums):
    collected = ConsecutiveRuns()
    for value in nums:
        collected.add(value)
    return collected.best


compare(longest_consecutive, longest_consecutive_sorted,
        lambda: (random_list(-8, 8, 12),))
compare(longest_by_arrival, longest_consecutive_sorted,
        lambda: (random_list(-8, 8, 12),))
```

### Reading Roman numerals

Roman numerals are a common first question, because they test a small table and one comparison. The symbols are I = 1, V = 5, X = 10, L = 50, C = 100, D = 500 and M = 1000. Normally the values are written from large to small and added: XVI is 10 + 5 + 1 = 16. When a smaller symbol stands directly before a larger one, it is subtracted: IV is 5 − 1 = 4.

One could treat the six pairs IV, IX, XL, XC, CD and CM as special cases. It is simpler to see that each symbol can be decided by looking at its right neighbour. If the neighbour is larger, subtract the symbol, otherwise add it.

```python
VALUE_OF = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def roman_to_int(text):
    total = 0
    for index, symbol in enumerate(text):
        value = VALUE_OF[symbol]
        has_next = index + 1 < len(text)
        if has_next and value < VALUE_OF[text[index + 1]]:
            total -= value
        else:
            total += value
    return total
```

For MCMXCIV, which is 1994:

| `symbol` | `value` | right neighbour | decision | `total` afterwards |
|---|---|---|---|---|
| M | 1000 | C = 100 | add | 1000 |
| C | 100 | M = 1000 | subtract | 900 |
| M | 1000 | X = 10 | add | 1900 |
| X | 10 | C = 100 | subtract | 1890 |
| C | 100 | I = 1 | add | 1990 |
| I | 1 | V = 5 | subtract | 1989 |
| V | 5 | — | add | 1994 |

The other direction, from a number to a numeral, always takes the largest table entry that still fits, writes it, and subtracts it. The table must also contain the six pairs.

```python
SYMBOLS = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
           (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
           (5, "V"), (4, "IV"), (1, "I")]


def int_to_roman(number):
    pieces = []
    for value, symbol in SYMBOLS:
        while number >= value:
            pieces.append(symbol)
            number -= value
    return "".join(pieces)
```

For 49:

| `number` | largest entry that fits | written so far | `number` afterwards |
|---|---|---|---|
| 49 | XL = 40 | XL | 9 |
| 9 | IX = 9 | XLIX | 0 |

Without the pairs in the table, 49 would come out as XXXXVIIII. For numbers up to 3999 the numeral has at most 15 symbols (3888 is MMMDCCCLXXXVIII), so both directions take a small constant time.

```python
assert roman_to_int("MCMXCIV") == 1994
assert int_to_roman(58) == "LVIII"
assert all(roman_to_int(int_to_roman(n)) == n for n in range(1, 4000))
assert max(len(int_to_roman(n)) for n in range(1, 4000)) == 15
assert len(int_to_roman(3888)) == 15
```

The first function accepts any string of these symbols, also wrong ones such as IIX, for which it returns 10. If wrong input is possible, ask what to do with it. A simple test of validity is to convert the result back and to compare: 10 gives X and not IIX, so IIX is not a correct numeral.

## Two pointers

Two pointers are two positions in an array that only move in fixed directions. If each of them moves at most $n$ times, the whole scan takes $O(n)$ steps, although there are about $n^2/2$ pairs of positions. This is allowed only if every move is justified: before a pointer leaves an element, we must know that this element cannot be part of an answer that we have not yet seen.

There are three forms. In the first, the pointers start at both ends and move towards each other. It fits sorted arrays, palindromes and problems about two walls. In the second, a reading pointer runs ahead and a writing pointer follows, and the array is rewritten in place. In the third, there is one pointer for each of two sorted inputs, as when merging. (Slow and fast pointers on linked lists are in Chapter 112.)

The pattern for the first form is short.

```python
# fragment
left = 0
right = len(nums) - 1
while left < right:
    if the pair (left, right) is an answer:
        record it and move
    elif left cannot belong to any remaining answer:
        left += 1
    else:
        right -= 1
```

Before you write it, finish this sentence: "I may throw away the left element because every partner that is still available would …". If you cannot finish it, two pointers are the wrong tool. For the pair with a given sum, the sentence needs sorted values. In an unsorted list, a sum that is too small tells you nothing about which pointer to move.

### Valid Palindrome

Say whether a text reads the same forwards and backwards, if only letters and digits count and capital letters are equal to small ones. "Ah, ha!" is such a palindrome. Ask whether an empty text counts (usually yes) and which characters are ignored.

The simple solution cleans the text and compares it with its reverse.

```python
def is_palindrome_slow(text):
    cleaned = [char.lower() for char in text if char.isalnum()]
    return cleaned == cleaned[::-1]
```

This is already $O(n)$ and quite acceptable, but it makes two copies. Without copies, compare the outermost characters, then the next ones, and so on. A character that does not count is stepped over.

```python
def is_palindrome(text):
    left = 0
    right = len(text) - 1
    while left < right:
        if not text[left].isalnum():
            left += 1
        elif not text[right].isalnum():
            right -= 1
        elif text[left].lower() != text[right].lower():
            return False
        else:
            left += 1
            right -= 1
    return True
```

| `left` | `right` | characters | decision |
|---|---|---|---|
| 0 | 6 | `'A'` and `'!'` | right one does not count: move `right` |
| 0 | 5 | `'A'` and `'a'` | equal: move both |
| 1 | 4 | `'h'` and `'h'` | equal: move both |
| 2 | 3 | `','` and `' '` | left one does not count: move `left` |

After the last step both pointers stand on the same character, so nothing is left to compare, and the answer is yes. In every round, all characters outside the two pointers have been compared with their partners or do not count. The time is $O(n)$ and the extra memory $O(1)$.

Many people write the stepping over as inner loops, `while not text[left].isalnum(): left += 1`, and forget to test `left < right` there too. On the text `"!!!"` this version walks off the end and stops with `IndexError`. The version above has only one loop, so its condition is checked before every access.

**One character may be deleted.** A popular second part: is the text a palindrome after deleting at most one character? (Now all characters count.) Walk inwards as before. As long as the two characters are equal, nothing has to be decided. At the first difference, one of these two characters must be the deleted one. So there are only two texts left to test, and both must now be palindromes without any further deletion.

```python
def is_plain_palindrome(text, left, right):
    while left < right:
        if text[left] != text[right]:
            return False
        left += 1
        right -= 1
    return True


def almost_palindrome(text):
    left = 0
    right = len(text) - 1
    while left < right:
        if text[left] != text[right]:
            without_left = is_plain_palindrome(text, left + 1, right)
            without_right = is_plain_palindrome(text, left, right - 1)
            return without_left or without_right
        left += 1
        right -= 1
    return True
```

Take "cbbcc". The outer letters `c` and `c` agree. Then `b` at index 1 meets `c` at index 3. Without the left one, "bc" remains, which is no palindrome. Without the right one, "bb" remains, which is one. The answer is yes. A program that tries only the left deletion returns `False` here.

Why must it be one of these two? Look at the other possibilities. If the deleted character lies between the two unequal ones, or if none is deleted, the two unequal characters still face each other, and the text is no palindrome. Now suppose that a character further left is deleted, at a position where the pairs still agreed. Then every later character on the left side moves one place outwards and must agree with the partner of its left neighbour. But the left neighbour agreed with this partner too. So all characters from the deleted one up to the place of the difference are equal, as in "aaa". From a row of equal characters it makes no difference which one is deleted, so we may as well delete the one at the difference. The right side is the same.

The time is $O(n)$, because the second part runs at most twice. With up to $k$ deletions, two branches at every difference would give $2^k$ cases, and one uses dynamic programming instead (Chapter 119).

```python
def almost_palindrome_slow(text):
    shorter = [text[:i] + text[i + 1:] for i in range(len(text))]
    return any(t == t[::-1] for t in [text] + shorter)


assert is_palindrome("")
assert is_palindrome("No lemon, no melon")
assert is_palindrome("!!!")
assert not is_palindrome("ab")
compare(is_palindrome, is_palindrome_slow, lambda: (random_text("aB,b", 7),))
compare(almost_palindrome, almost_palindrome_slow, lambda: (random_text("abc", 8),))
```

### Two Sum on a sorted array

The list is now sorted, and we want two positions with a given sum, using no extra memory. For `nums = [1, 3, 4, 7, 11]` and `target = 10` the answer is `(1, 3)`, because 3 + 7 = 10. The hash map from before would work, but it does not use the order.

Here is what the order gives. Add the smallest and the largest value: 1 + 11 = 12. This is too much. The 11 has just been tried with the *smallest* value there is. Every other partner makes the sum still larger. So 11 is in no solution, and one addition has ruled out four pairs. If a sum is too small, the same argument removes the smallest value, because it has been tried with the largest partner.

```python
def two_sum_sorted(nums, target):
    left = 0
    right = len(nums) - 1
    while left < right:
        total = nums[left] + nums[right]
        if total == target:
            return (left, right)
        if total < target:
            # nums[left] was tried with its largest possible partner.
            left += 1
        else:
            # nums[right] was tried with its smallest possible partner.
            right -= 1
    return None
```

| `left` | `right` | `total` | decision |
|---|---|---|---|
| 0 | 4 | 1 + 11 = 12 | too large, 11 is out: `right -= 1` |
| 0 | 3 | 1 + 7 = 8 | too small, 1 is out: `left += 1` |
| 1 | 3 | 3 + 7 = 10 | found: return `(1, 3)` |

Three sums were enough, out of ten pairs. The statement that stays true is: *if there is a solution, at least one lies between `left` and `right`, both included.* At the beginning this is clear, and each step removes only an element that is in no solution with the remaining ones. Each step makes the range shorter by one, so there are at most $n-1$ steps: $O(n)$ time, $O(1)$ extra memory. The theory section shows the same argument in a picture.

What goes wrong if the list is not sorted? For `[3, 1, 2]` and target 5, the first sum is 3 + 2 = 5 and the program is lucky. For `[1, 3, 2, 0]` and target 5 it returns `None`, although 3 + 2 = 5, because it threw the values away for reasons that do not hold. Sorting first costs $O(n\log n)$ and changes the positions; if positions are asked for, sort pairs of value and position, or use the hash map. A second mistake is `while left <= right`. It allows both pointers to stand on the same element. For `[1, 3, 4]` and target 6 the wrong program returns `(1, 1)` and uses the 3 twice.

**Count the pairs with a sum of at most the target.** The same scan can count. If `nums[left] + nums[right]` is small enough, then `nums[left]` fits with *every* element between the pointers and with the right one. These are `right - left` pairs, counted in one step.

```python
def count_pairs_at_most(nums, target):
    left = 0
    right = len(nums) - 1
    pairs = 0
    while left < right:
        if nums[left] + nums[right] <= target:
            pairs += right - left
            left += 1
        else:
            right -= 1
    return pairs
```

For `[1, 3, 4, 7]` and target 8:

| `left` | `right` | sum | decision | `pairs` afterwards |
|---|---|---|---|---|
| 0 | 3 | 1 + 7 = 8 | small enough: count 3, `left += 1` | 3 |
| 1 | 3 | 3 + 7 = 10 | too large: `right -= 1` | 3 |
| 1 | 2 | 3 + 4 = 7 | small enough: count 1, `left += 1` | 4 |

The four pairs are 1 + 3, 1 + 4, 1 + 7 and 3 + 4.

```python
assert two_sum_sorted([], 1) is None
assert two_sum_sorted([2, 2], 4) == (0, 1)
sorted_and_number = lambda: (sorted(random_list(-5, 5, 9)), rng.randint(-6, 6))
compare(lambda a, t: two_sum_sorted(a, t) is not None, has_pair, sorted_and_number)
compare(count_pairs_at_most,
        lambda a, t: sum(x + y <= t for x, y in itertools.combinations(a, 2)),
        sorted_and_number)
```

### 3Sum

Given a list of integers, return all *different* triples of values that add up to 0. For `[-1, 0, 1, 2, -1, -4]` the answer consists of two triples, `(-1, -1, 2)` and `(-1, 0, 1)`.

Two things make this problem unclear, and both concern repeated values. First, the three numbers must come from three different *positions*. The triple `(-1, -1, 2)` is allowed only because the list contains −1 twice. Second, the *answer* must not contain the same three values twice. The list has two ways to build `(-1, 0, 1)`, one with each copy of −1, but we report it once. Ask also whether the order of the triples matters (usually it does not) and whether there may be fewer than three numbers (then the answer is empty).

**Three nested loops.** The simplest program tries all choices of three positions. Sorting each triple makes `(0, 1, -1)` and `(-1, 0, 1)` the same, and a set keeps each triple only once.

```python
def three_sum_slow(nums):
    found = set()
    n = len(nums)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                if nums[i] + nums[j] + nums[k] == 0:
                    found.add(tuple(sorted((nums[i], nums[j], nums[k]))))
    return sorted(found)
```

There are $n(n-1)(n-2)/6$ choices of three positions, so the time is $O(n^3)$. For the six numbers of the example these are 20 triples, and for 1,000 numbers already about 166 million.

**What work is repeated?** Hold the first number fixed, for example −4. The two inner loops now look for two numbers with the sum 4. That is Two Sum, and we know how to solve it with one pass instead of two loops. We could use the hash map, but then the repeated triples would be troublesome. Sorting the list first helps twice. The pair can be found with two pointers and no extra memory. And equal values stand next to each other, so repetitions are easy to skip.

The sorted list of the example is this. The outer loop puts `i` on the first number, and `left` and `right` search for the pair to its right.

```text
index        0      1      2      3      4      5
value       -4     -1     -1      0      1      2
             i   left                       right
```

Why only to the right of `i`? Every triple has a smallest member. If `i` is the position of the smallest one, the other two stand to its right in the sorted list. So each triple is found exactly from its smallest member, and there is no need to look back.

**The program.**

```python
def three_sum(nums):
    nums = sorted(nums)
    triples = []
    for i in range(len(nums) - 2):
        if i > 0 and nums[i] == nums[i - 1]:
            # This first value has already produced all its triples.
            continue
        left = i + 1
        right = len(nums) - 1
        while left < right:
            total = nums[i] + nums[left] + nums[right]
            if total < 0:
                left += 1
            elif total > 0:
                right -= 1
            else:
                triples.append((nums[i], nums[left], nums[right]))
                left += 1
                right -= 1
                # Step over further copies of the second value just used.
                while left < right and nums[left] == nums[left - 1]:
                    left += 1
    return triples
```

**The example, step by step.** Each line of the table is one round of the inner loop, or one skipped value of `i`.

| `i` | `nums[i]` | `left` (value) | `right` (value) | `total` | decision |
|---|---|---|---|---|---|
| 0 | −4 | 1 (−1) | 5 (2) | −3 | below 0: `left += 1` |
| 0 | −4 | 2 (−1) | 5 (2) | −3 | below 0: `left += 1` |
| 0 | −4 | 3 (0) | 5 (2) | −2 | below 0: `left += 1` |
| 0 | −4 | 4 (1) | 5 (2) | −1 | below 0: `left += 1` |
| 1 | −1 | 2 (−1) | 5 (2) | 0 | record `(-1, -1, 2)`, move both |
| 1 | −1 | 3 (0) | 4 (1) | 0 | record `(-1, 0, 1)`, move both |
| 2 | −1 | — | — | — | same first value as before: skip |
| 3 | 0 | 4 (1) | 5 (2) | 3 | above 0: `right -= 1` |

Go through it once with the program in view. For the first number −4, the best that can be reached is −4 + 1 + 2 = −1. The sum is always too small, `left` moves until it meets `right`, and there is no triple. For the first −1 the scan starts at the second −1 and at 2, and finds the first triple at once. Both pointers move inwards and find the second triple. Then `i` reaches the second −1. Everything it could find has been found from the first −1, which had even more partners to its right, so it is skipped. For 0 the only remaining pair is 1 and 2, which is too large.

**Skipping after a find.** In this example the last inner loop, which steps over copies, never moves. It is needed for `[-2, 0, 0, 2, 2]`:

```text
index        0      1      2      3      4
value       -2      0      0      2      2
             i   left                right
```

| `i` | `nums[i]` | `left` (value) | `right` (value) | `total` | decision |
|---|---|---|---|---|---|
| 0 | −2 | 1 (0) | 4 (2) | 0 | record `(-2, 0, 2)`, move both |
| 0 | −2 | 2 (0) | 3 (2) | — | same second value as before: `left += 1` |
| 1 | 0 | 2 (0) | 4 (2) | 2 | above 0: `right -= 1` |
| 1 | 0 | 2 (0) | 3 (2) | 2 | above 0: `right -= 1` |
| 2 | 0 | — | — | — | same first value as before: skip |

After the find, `left` moves to index 2, which holds 0 again, and `right` to index 3, which holds 2 again. Without the skipping, −2 + 0 + 2 would be found a second time. With it, `left` moves on and meets `right`, and the scan is over. (The rest of the table belongs to first values of 0, which find nothing.) Why is it enough to skip on the left side? If the second value is new and larger, the third value must be smaller than before to give the sum 0. An old third value then gives a sum above 0, and the normal rule moves `right` past it.

**Why it is right.** Fix `i`. Inside the scan the argument is that of Two Sum on a sorted array. If the total is below 0, the left number has been tried with the largest partner that remains, so it can be dropped. If the total is above 0, the right number has been tried with the smallest partner, so it can be dropped. After a find, both may be dropped: with the same second value, only the same third value gives 0, and this triple has been recorded. So no triple is lost. No triple is reported twice either, because two reported triples differ in the first value or, for the same `i`, in the second.

**Cost.** Sorting takes $O(n\log n)$. For each of the $n$ first numbers, the two pointers together move at most $n$ times. This gives $O(n^2)$ in total, and the sorting is small beside it. Apart from the output, the sorted copy needs $O(n)$ memory. For 1,000 numbers, 166 million triples have become at most about 500,000 steps. The theory section says what is known about faster algorithms.

**Mistakes with the repeated values.** These four lines look plausible, and each of them is wrong.

| Wrong version | Input | It returns | Right answer |
|---|---|---|---|
| `if nums[i] == nums[i + 1]: continue` (looks ahead) | `[-1, -1, 2]` | `[]` | `[(-1, -1, 2)]` |
| `if nums[i] == nums[i - 1]` without `i > 0` | `[0, 0, 0]` | `[]` | `[(0, 0, 0)]` |
| no skipping after a find | `[-2, 0, 0, 2, 2]` | `[(-2, 0, 2), (-2, 0, 2)]` | `[(-2, 0, 2)]` |
| skipping equal `left` values *before* the sum is checked | `[-2, 1, 1]` | `[]` | `[(-2, 1, 1)]` |

The first one skips the first −1 instead of the second. The triple `(-1, -1, 2)` needs the first copy as its first member and the second copy as its second member, and it is lost. The second one compares `nums[0]` with `nums[-1]`, which in Python is the last element. The third reports a triple twice. The fourth throws away the 1 that the triple needs. The rule behind all four is: *a value may be skipped only after the same value has done its work in the same role.*

**A small gain.** Once the first number is positive, all three are positive, and no sum can be 0. So the outer loop may stop with `if nums[i] > 0: break`. This does not change the worst case.

```python
assert three_sum([]) == []
assert three_sum([0, 0]) == []
assert three_sum([0, 0, 0, 0]) == [(0, 0, 0)]
assert three_sum([-1, 0, 1, 2, -1, -4]) == [(-1, -1, 2), (-1, 0, 1)]
compare(three_sum, three_sum_slow, lambda: (random_list(-4, 4, 9),))
```

The comparison would also notice a repeated triple, because the slow program returns each one once.

### 3Sum Closest

Now find the sum of three numbers that is closest to a given target. For `[-1, 2, 1, -4]` and target 1 the answer is 2, from −1 + 2 + 1. No other sum of three numbers from this list is nearer to 1. Ask what to return if two sums are equally close. (Often the task promises that this does not happen.)

The scan is the same. We compare the total with the target instead of 0, and remember the best total seen. Repeated values do no harm, because we return one number and not a list, so all the skipping disappears.

```python
def three_sum_closest(nums, target):
    nums = sorted(nums)
    best = nums[0] + nums[1] + nums[2]
    for i in range(len(nums) - 2):
        left = i + 1
        right = len(nums) - 1
        while left < right:
            total = nums[i] + nums[left] + nums[right]
            if abs(total - target) < abs(best - target):
                best = total
            if total < target:
                left += 1
            elif total > target:
                right -= 1
            else:
                return target
    return best
```

The sorted list is `[-4, -1, 1, 2]`. Before the loop, `best` is −4 − 1 + 1 = −4.

| `i` (value) | `left` (value) | `right` (value) | `total` | distance to 1 | `best` afterwards | move |
|---|---|---|---|---|---|---|
| 0 (−4) | 1 (−1) | 3 (2) | −3 | 4 | −3 | `left += 1` |
| 0 (−4) | 2 (1) | 3 (2) | −1 | 2 | −1 | `left += 1` |
| 1 (−1) | 2 (1) | 3 (2) | 2 | 1 | 2 | `right -= 1` |

Why may we throw away numbers here, where every sum could be the best? Suppose the total is below the target. The left number has its largest partner, so all other sums with it are at most this total. They are further away from the target, or equally far, and can be ignored. The same holds on the other side. The time is again $O(n^2)$.

A typical mistake is to start with `best = 0`. For `[5, 5, 5]` and target 1, zero is closer to the target than 15, but no three numbers have this sum. The wrong program returns `0` instead of 15.

```python
def closest_distance_slow(nums, target):
    return min(abs(sum(triple) - target)
               for triple in itertools.combinations(nums, 3))


def closest_distance(nums, target):
    return abs(three_sum_closest(nums, target) - target)


assert three_sum_closest([0, 0, 0], 1) == 0
assert three_sum_closest([-1, 2, 1, -4], 1) == 2
compare(closest_distance, closest_distance_slow,
        lambda: (random_list(-9, 9, 8, shortest=3), rng.randint(-15, 15)))
```

### Counting triples

If only a number is asked for, positions count: the list `[0, 0, 0, 0]` has four triples of positions with the sum 0, although there is only one triple of values.

**Triples with a sum below the target.** For `[-2, 0, 1, 3]` and target 2 the answer is 2, namely (−2, 0, 1) with sum −1 and (−2, 0, 3) with sum 1. If the total with `right` is small enough, then every position between `left` and `right` also fits as the third one. So we count `right - left` triples at once instead of visiting them.

```python
def count_triples_below(nums, target):
    nums = sorted(nums)
    count = 0
    for i in range(len(nums) - 2):
        left = i + 1
        right = len(nums) - 1
        while left < right:
            if nums[i] + nums[left] + nums[right] < target:
                count += right - left
                left += 1
            else:
                right -= 1
    return count
```

| `i` (value) | `left` (value) | `right` (value) | sum | decision | `count` afterwards |
|---|---|---|---|---|---|
| 0 (−2) | 1 (0) | 3 (3) | 1 | below 2: count 2, `left += 1` | 2 |
| 0 (−2) | 2 (1) | 3 (3) | 2 | not below 2: `right -= 1` | 2 |
| 1 (0) | 2 (1) | 3 (3) | 4 | not below 2: `right -= 1` | 2 |

In the first line, `left` stays at the 0 and the third number may be 3 or 1. These are the two triples.

**Triples with exactly the target.** Counting equal values with two pointers is awkward, since every copy on the left fits every copy on the right. It is easier to fix the first position and to count the pairs behind it with the program from Two Sum.

```python
def count_triples_equal(nums, target):
    count = 0
    for i in range(len(nums)):
        rest = nums[i + 1:]
        count += count_pairs_with_sum(rest, target - nums[i])
    return count
```

For `[0, 0, 0, 0]` and target 0, the first position sees three zeros behind it, which make 3 pairs. The second sees two, which make 1 pair. The other two see none. The sum is 4. Each call takes linear time, so the whole program takes $O(n^2)$ expected time. No sorting is needed.

```python
def count_triples_slow(nums, accept):
    return sum(accept(sum(t)) for t in itertools.combinations(nums, 3))


assert count_triples_equal([0, 0, 0, 0], 0) == 4
three_numbers = lambda: (random_list(-4, 4, 9), rng.randint(-6, 6))
compare(count_triples_below,
        lambda a, t: count_triples_slow(a, lambda s: s < t), three_numbers)
compare(count_triples_equal,
        lambda a, t: count_triples_slow(a, lambda s: s == t), three_numbers)
```

### 4Sum and k numbers

Return all different groups of *four* values with a given sum. For `[1, 0, -1, 0, -2, 2]` and target 0 there are three: `(-2, -1, 1, 2)`, `(-2, 0, 0, 2)` and `(-1, 0, 0, 1)`.

Trying all groups of four takes $O(n^4)$. In 3Sum, one loop fixed the first number and the two pointers found the rest. Here two loops fix two numbers. Each loop skips repeated values by the same rule: a value is skipped if the same loop has already used it, so the second loop compares only from its own starting place onwards, `j > i + 1`.

```python
def four_sum(nums, target):
    nums = sorted(nums)
    n = len(nums)
    groups = []
    for i in range(n - 3):
        if i > 0 and nums[i] == nums[i - 1]:
            continue
        for j in range(i + 1, n - 2):
            if j > i + 1 and nums[j] == nums[j - 1]:
                continue
            left = j + 1
            right = n - 1
            while left < right:
                total = nums[i] + nums[j] + nums[left] + nums[right]
                if total < target:
                    left += 1
                elif total > target:
                    right -= 1
                else:
                    groups.append((nums[i], nums[j], nums[left], nums[right]))
                    left += 1
                    right -= 1
                    while left < right and nums[left] == nums[left - 1]:
                        left += 1
    return groups
```

The sorted list is `[-2, -1, 0, 0, 1, 2]`.

| `i` (value) | `j` (value) | `left` (value) | `right` (value) | `total` | decision |
|---|---|---|---|---|---|
| 0 (−2) | 1 (−1) | 2 (0) | 5 (2) | −1 | below 0: `left += 1` |
| 0 (−2) | 1 (−1) | 3 (0) | 5 (2) | −1 | below 0: `left += 1` |
| 0 (−2) | 1 (−1) | 4 (1) | 5 (2) | 0 | record `(-2, -1, 1, 2)`, move both |
| 0 (−2) | 2 (0) | 3 (0) | 5 (2) | 0 | record `(-2, 0, 0, 2)`, move both |
| 0 (−2) | 3 (0) | — | — | — | same second value as before: skip |
| 1 (−1) | 2 (0) | 3 (0) | 5 (2) | 1 | above 0: `right -= 1` |
| 1 (−1) | 2 (0) | 3 (0) | 4 (1) | 0 | record `(-1, 0, 0, 1)`, move both |
| 1 (−1) | 3 (0) | — | — | — | same second value as before: skip |
| 2 (0) | 3 (0) | 4 (1) | 5 (2) | 3 | above 0: `right -= 1` |

With `j > 0` instead of `j > i + 1`, the second loop would refuse a value that equals the first number. For `[0, 0, 0, 0]` the wrong program returns `[]`. The two loops make about $n^2/2$ rounds and each scan is linear, so the time is $O(n^3)$. In languages with 32-bit integers, the sum of four large numbers can overflow; Python integers cannot.

**k numbers.** The pattern can be written once for any count. While more than two numbers are missing, fix one of them and call the same function for the rest. With two missing numbers, use two pointers.

```python
def k_sum(nums, target, k):
    nums = sorted(nums)
    groups = []

    def search(start, missing, remaining, chosen):
        if missing == 2:
            left = start
            right = len(nums) - 1
            while left < right:
                total = nums[left] + nums[right]
                if total < remaining:
                    left += 1
                elif total > remaining:
                    right -= 1
                else:
                    groups.append((*chosen, nums[left], nums[right]))
                    left += 1
                    right -= 1
                    while left < right and nums[left] == nums[left - 1]:
                        left += 1
            return
        for i in range(start, len(nums) - missing + 1):
            if i > start and nums[i] == nums[i - 1]:
                continue
            value = nums[i]
            search(i + 1, missing - 1, remaining - value, (*chosen, value))

    search(0, k, target, ())
    return groups
```

For 4Sum on the example, the first call fixes −2 and asks for three numbers with the sum 2 behind it. That call fixes −1 and asks for two numbers with the sum 3 behind it, and the two pointers find 1 and 2. For $k\ge3$ the time is $O(n^{k-1})$: there are $k-2$ nested loops around one linear scan.

If only the *number* of groups of four is wanted, or a yes or no, there is a faster way that uses memory. For four separate lists, store all sums of one number from the first and one from the second list, and look up the opposite sums of the other two.

```python
def count_four_lists(a, b, c, d):
    first_half = Counter(x + y for x in a for y in b)
    return sum(first_half[-(x + y)] for x in c for y in d)


assert count_four_lists([1, 2], [-2, -1], [-1, 2], [0, 2]) == 2
```

In this example the sums of the first two lists are −1, 0, 0 and 1. The sums of the other two are −1, 1, 2 and 4. The −1 needs a 1 (there is one), the 1 needs a −1 (there is one), and 2 and 4 find nothing: two groups. With lists of length $n$, this takes $O(n^2)$ time and memory instead of $O(n^4)$ time. Cutting a problem in the middle like this is called **meet in the middle**.

```python
def groups_slow(nums, target, k):
    choices = itertools.combinations(sorted(nums), k)
    return sorted({group for group in choices if sum(group) == target})


assert four_sum([0, 0, 0, 0], 0) == [(0, 0, 0, 0)]
assert four_sum([1, 2, 3], 6) == []
compare(four_sum, lambda a, t: groups_slow(a, t, 4), three_numbers)
for k in (2, 3, 4, 5):
    compare(k_sum, groups_slow, lambda: (*three_numbers(), k), trials=150)
```

### Container With Most Water

The numbers in a list are the heights of vertical lines that stand one step apart. Choose two lines. Together with the ground they form a container, whose water reaches up to the *shorter* line. What is the largest area? For lines `i` and `j` it is `min(heights[i], heights[j]) * (j - i)`. For `[1, 8, 6, 2, 5, 4, 8, 3, 7]` the answer is 49, from the lines of height 8 and 7 at positions 1 and 8. The lines between them do not matter; that is the difference from the next problem.

Trying every pair takes $O(n^2)$.

```python
def max_area_slow(heights):
    best = 0
    for i in range(len(heights)):
        for j in range(i + 1, len(heights)):
            area = min(heights[i], heights[j]) * (j - i)
            best = max(best, area)
    return best
```

Start with the two outermost lines. The width is 8, and the lower line has height 1, so the area is 8. What could be done with this line of height 1? Every other partner is closer, so the width becomes smaller. And the water can never stand higher than 1. So this line has already had its best container and can be thrown away. One area has ruled out seven other pairs.

```python
def max_area(heights):
    left = 0
    right = len(heights) - 1
    best = 0
    while left < right:
        height = min(heights[left], heights[right])
        best = max(best, height * (right - left))
        # The shorter line has now had its widest container.
        if heights[left] < heights[right]:
            left += 1
        else:
            right -= 1
    return best
```

| Step | `left` | `right` | heights | width | area | `best` afterwards | move |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 8 | 1 and 7 | 8 | 8 | 8 | `left += 1` |
| 2 | 1 | 8 | 8 and 7 | 7 | 49 | 49 | `right -= 1` |
| 3 | 1 | 7 | 8 and 3 | 6 | 18 | 49 | `right -= 1` |
| 4 | 1 | 6 | 8 and 8 | 5 | 40 | 49 | `right -= 1` |
| 5 | 1 | 5 | 8 and 4 | 4 | 16 | 49 | `right -= 1` |
| 6 | 1 | 4 | 8 and 5 | 3 | 15 | 49 | `right -= 1` |
| 7 | 1 | 3 | 8 and 2 | 2 | 4 | 49 | `right -= 1` |
| 8 | 1 | 2 | 8 and 6 | 1 | 6 | 49 | `right -= 1` |

In round 4 the two lines have the same height, and the program moves the right one. The argument holds for both: neither can do better with a partner that is closer. So on a tie, either may be moved.

The statement that stays true is: *every pair with a line outside the pointers has an area that is at most `best`.* When the pointers meet, all pairs have been covered. The time is $O(n)$ and the extra memory $O(1)$.

The common mistake is to move the *taller* line, with the idea that it is the more interesting one to vary. For `[1, 5, 5]` the wrong program returns `2`, while the right answer is `5`. The taller line is the one that could still be useful, so it must stay.

Two changes of the question show the limits. If the lines had different distances (positions in a sorted list `x`), use `x[right] - x[left]` as width, and the argument stays the same, because the width still shrinks. If the area were `max` of the heights instead of `min`, the taller line would have to be kept with the *farthest* partner, and one would simply try the first and last line for each position.

```python
assert max_area([]) == 0
assert max_area([5]) == 0
assert max_area([1, 8, 6, 2, 5, 4, 8, 3, 7]) == 49
compare(max_area, max_area_slow, lambda: (random_list(0, 9, 10),))
```

### Trapping Rain Water

The numbers are now heights of bars that stand side by side, each one step wide, and it rains. How much water stays on top of the bars? For `[3, 0, 2, 0, 4]` the answer is 7. In the picture `#` is a bar and `~` is water.

```text
4  . . . . #
3  # ~ ~ ~ #
2  # ~ # ~ #
1  # ~ # ~ #
   3 0 2 0 4   heights
```

Unlike the previous problem, all bars stay in place, and we want the total amount. Look at one bar only, the one with height 2 in the middle. Water above it can flow to the left until it meets a bar that is high enough, and the same to the right. The highest bar to the left has height 3, the highest to the right has height 4. The water rises to the lower of these two walls, so to 3, and 3 − 2 = 1 unit stands on this bar.

```python
def rain_water_slow(heights):
    water = 0
    for i in range(len(heights)):
        wall_left = max(heights[:i + 1])
        wall_right = max(heights[i:])
        water += min(wall_left, wall_right) - heights[i]
    return water
```

Both maxima include the bar itself. Then the level is never below the bar, and a bar without higher neighbours gets 0. This program is correct, but for every bar it reads the whole array again, which gives $O(n^2)$. The repeated work is the maximum. The highest bar up to position `i` is the larger of the highest bar up to position `i - 1` and the bar `i`. So one pass from the left gives all left walls, and one pass from the right gives all right walls.

```python
def rain_water(heights):
    n = len(heights)
    wall_left = [0] * n
    wall_right = [0] * n

    highest = 0
    for i in range(n):
        highest = max(highest, heights[i])
        wall_left[i] = highest

    highest = 0
    for i in range(n - 1, -1, -1):
        highest = max(highest, heights[i])
        wall_right[i] = highest

    water = 0
    for i in range(n):
        level = min(wall_left[i], wall_right[i])
        water += level - heights[i]
    return water
```

| `i` | `heights[i]` | `wall_left[i]` | `wall_right[i]` | `level` | water here | `water` afterwards |
|---|---|---|---|---|---|---|
| 0 | 3 | 3 | 4 | 3 | 0 | 0 |
| 1 | 0 | 3 | 4 | 3 | 3 | 3 |
| 2 | 2 | 3 | 4 | 3 | 1 | 4 |
| 3 | 0 | 3 | 4 | 3 | 3 | 7 |
| 4 | 4 | 4 | 4 | 4 | 0 | 7 |

The time is $O(n)$, with three passes, and the two lists need $O(n)$ memory. It is right because water at a position rises exactly until the lower of the two highest walls lets it escape, and both walls are looked up exactly.

If the walls do not include the bar itself, the amount can become negative. With `wall_left[i]` set before the update, the wrong program returns `3` for `[3, 0, 2, 0, 4]`: the first bar has no left wall and counts as 0 − 3 = −3 units, the last one has a left wall of 3 and counts as 3 − 4 = −1, so 7 becomes 3. Another mistake is to use only the direct neighbours as walls. That finds no water in the wide valley `[3, 0, 0, 3]`, where six units stand.

Interviewers often ask for constant extra memory. Two pointers can replace the two lists, and a stack gives a third solution. Both are in Chapter 112, under trapping rain water, where the stack also explains the water layer by layer.

```python
assert rain_water([]) == 0
assert rain_water([5]) == 0
assert rain_water([3, 0, 2, 0, 4]) == 7
assert rain_water([3, 0, 0, 3]) == 6
compare(rain_water, rain_water_slow, lambda: (random_list(0, 6, 9),))
```

### Remove Duplicates from a Sorted Array

A sorted array must be cleaned *in place*: every value should occur once, at the front of the array, and the function returns how many values remain. For `[1, 1, 2, 3, 3]` the front becomes `[1, 2, 3]` and the function returns 3. What stands behind the first three positions does not matter. "In place" means that no second array may be used.

With a second array the task is trivial.

```python
def unique_values_slow(nums):
    result = []
    for value in nums:
        if not result or value != result[-1]:
            result.append(value)
    return result
```

Look at the length of `result` during this loop. It is never longer than the part of `nums` that has been read. So the result fits into the part of the array that is no longer needed. Use the front of `nums` itself as the result, with a pointer `write` to the next free place.

```python
def remove_duplicates(nums):
    write = 0
    for read in range(len(nums)):
        # nums[write - 1] is the last value that was kept.
        if write == 0 or nums[read] != nums[write - 1]:
            nums[write] = nums[read]
            write += 1
    return write
```

| `read` | `nums[read]` | last kept value | decision | `nums` afterwards | `write` afterwards |
|---|---|---|---|---|---|
| 0 | 1 | — | new: copy to index 0 | `[1, 1, 2, 3, 3]` | 1 |
| 1 | 1 | 1 | same: ignore | `[1, 1, 2, 3, 3]` | 1 |
| 2 | 2 | 1 | new: copy to index 1 | `[1, 2, 2, 3, 3]` | 2 |
| 3 | 3 | 2 | new: copy to index 2 | `[1, 2, 3, 3, 3]` | 3 |
| 4 | 3 | 3 | same: ignore | `[1, 2, 3, 3, 3]` | 3 |

This is the second form of two pointers, **read and write**. The statement that stays true is: `nums[:write]` is the correct result for the part that has been read. The pointer `write` never overtakes `read`, so a value is overwritten only after it has been read. The time is $O(n)$ and the extra memory $O(1)$. The array now ends with old values, `[1, 2, 3, 3, 3]`, and the caller must use only the first three.

The mistake that costs most is deleting elements with `del nums[i]` inside the loop. Each deletion moves all later elements, which makes the program $O(n^2)$, and the positions shift under the loop. For `for i in range(len(nums))` with a `del`, the input `[1, 1, 2]` ends in `IndexError`, because the array has become shorter than the range.

**At most two copies.** Each value may stay twice. Then a value is refused only if the last *two* kept values are equal to it. In a sorted array it suffices to look at the one two places back. The program works for any number `k` of allowed copies.

```python
def keep_at_most(nums, k):
    write = 0
    for read in range(len(nums)):
        if write < k or nums[read] != nums[write - k]:
            nums[write] = nums[read]
            write += 1
    return write
```

For `[1, 1, 1, 2, 2, 3]` and `k = 2`:

| `read` | `nums[read]` | `nums[write - 2]` | decision | `nums` afterwards | `write` afterwards |
|---|---|---|---|---|---|
| 0 | 1 | — | keep: copy to index 0 | `[1, 1, 1, 2, 2, 3]` | 1 |
| 1 | 1 | — | keep: copy to index 1 | `[1, 1, 1, 2, 2, 3]` | 2 |
| 2 | 1 | 1 | third copy: ignore | `[1, 1, 1, 2, 2, 3]` | 2 |
| 3 | 2 | 1 | keep: copy to index 2 | `[1, 1, 2, 2, 2, 3]` | 3 |
| 4 | 2 | 1 | keep: copy to index 3 | `[1, 1, 2, 2, 2, 3]` | 4 |
| 5 | 3 | 2 | keep: copy to index 4 | `[1, 1, 2, 2, 3, 3]` | 5 |

The comparison must be with `nums[write - k]`, the kept values, and not with `nums[read - k]`, the original places. The reason is that places near `read` may already have been overwritten. For `[1, 1, 1, 2, 2]`, the wrong version keeps `[1, 1, 2]` and loses a 2: when it looks at the last 2, the place two before it already contains the 2 that was written there.

**Remove a value.** To remove all copies of a given value, change only the condition.

```python
def remove_value(nums, unwanted):
    write = 0
    for read in range(len(nums)):
        if nums[read] != unwanted:
            nums[write] = nums[read]
            write += 1
    return write
```

For `[3, 2, 3, 4]` and the value 3, the 2 is copied to index 0 and the 4 to index 1, and the function returns 2. This version does not need sorted input. The pattern is always the same: *decide for each value read whether it belongs to the result, and if so, write it to the next free place.*

```python
def kept(function):
    """Turn an in-place function into one that returns the kept part."""
    def wrapper(nums, *rest):
        length = function(nums, *rest)
        return nums[:length]
    return wrapper


def at_most_slow(nums, k):
    result = []
    for value in nums:
        if result.count(value) < k:
            result.append(value)
    return result


assert remove_duplicates([]) == 0
assert remove_duplicates([7]) == 1
sorted_list = lambda: sorted(random_list(0, 4, 10))
compare(kept(remove_duplicates), unique_values_slow, lambda: (sorted_list(),))
compare(kept(keep_at_most), at_most_slow, lambda: (sorted_list(), rng.randint(1, 3)))
compare(kept(remove_value), lambda a, x: [v for v in a if v != x],
        lambda: (random_list(0, 3, 8), rng.randint(0, 3)))
```

### Move Zeroes

Move all zeros to the end of an array, in place, and keep the order of the other numbers. `[0, 1, 0, 3, 2]` becomes `[1, 3, 2, 0, 0]`.

One could remove the zeros with the program above and then fill the rest with zeros. That is correct and needs two passes. With an exchange instead of a copy, one pass is enough: the zero that stood at the writing place moves to where the number came from.

```python
def move_zeroes(nums):
    write = 0
    for read in range(len(nums)):
        if nums[read] != 0:
            nums[write], nums[read] = nums[read], nums[write]
            write += 1
    return nums
```

| `read` | `nums[read]` | `write` | what happens | `nums` afterwards |
|---|---|---|---|---|
| 0 | 0 | 0 | zero: go on | `[0, 1, 0, 3, 2]` |
| 1 | 1 | 0 | exchange indices 0 and 1, `write` becomes 1 | `[1, 0, 0, 3, 2]` |
| 2 | 0 | 1 | zero: go on | `[1, 0, 0, 3, 2]` |
| 3 | 3 | 1 | exchange indices 1 and 3, `write` becomes 2 | `[1, 3, 0, 0, 2]` |
| 4 | 2 | 2 | exchange indices 2 and 4, `write` becomes 3 | `[1, 3, 2, 0, 0]` |

After each step the array has three parts: the numbers other than 0 that have been read, in their old order; then only zeros, from `write` to `read`; then the unread part. An exchange takes the first zero of the middle part and puts it at the end of this part. If there has been no zero yet, `write` equals `read`, and the element is exchanged with itself. The time is $O(n)$, the extra memory $O(1)$.

If you copy instead of exchange and forget to fill the end with zeros, the array above ends as `[1, 3, 2, 3, 2]`. And if you exchange from the right end, taking the last element to fill a hole, the order is lost: this is faster in the number of writes, but allowed only if order does not matter.

To collect the zeros at the *front*, run the same program from the right: let `read` go from the last index down to 0, and let `write` start at the last index and decrease.

```python
def zeroes_to_front(nums):
    write = len(nums) - 1
    for read in range(len(nums) - 1, -1, -1):
        if nums[read] != 0:
            nums[write], nums[read] = nums[read], nums[write]
            write -= 1
    return nums


def zeroes_last_slow(nums):
    return [v for v in nums if v != 0] + [0] * nums.count(0)


assert move_zeroes([]) == []
assert zeroes_to_front([0, 1, 0, 3, 2]) == [0, 0, 1, 3, 2]
compare(move_zeroes, zeroes_last_slow, lambda: (random_list(0, 3, 9),))
compare(zeroes_to_front, lambda a: zeroes_last_slow(a[::-1])[::-1],
        lambda: (random_list(0, 3, 9),))
```

### Merge two sorted arrays in place

The array `first` has room for more elements at its end: only its first `count` places hold values. The array `second` is sorted too. Put everything into `first`, sorted. For `first = [1, 4, 6, 0, 0]` with `count = 3` and `second = [2, 5]`, the result is `[1, 2, 4, 5, 6]`. The two zeros at the end are only free places.

Copying `second` into the free places and sorting is one line, but it costs $O(n\log n)$ and ignores that both parts are sorted. The normal way to merge compares the two smallest remaining values and writes the smaller one to the front. Here this goes wrong. After 1 comes 2, and writing the 2 to index 1 destroys the 4, which has not been read.

The free places are at the end. So work from the end: the largest value of all is one of the two last ones, and its place is free.

```python
def merge_into(first, count, second):
    read_first = count - 1
    read_second = len(second) - 1
    write = count + len(second) - 1
    while read_second >= 0:
        if read_first >= 0 and first[read_first] > second[read_second]:
            first[write] = first[read_first]
            read_first -= 1
        else:
            first[write] = second[read_second]
            read_second -= 1
        write -= 1
    return first
```

| `read_first` (value) | `read_second` (value) | `write` | written | `first` afterwards |
|---|---|---|---|---|
| 2 (6) | 1 (5) | 4 | 6 from `first` | `[1, 4, 6, 0, 6]` |
| 1 (4) | 1 (5) | 3 | 5 from `second` | `[1, 4, 6, 5, 6]` |
| 1 (4) | 0 (2) | 2 | 4 from `first` | `[1, 4, 4, 5, 6]` |
| 0 (1) | 0 (2) | 1 | 2 from `second` | `[1, 2, 4, 5, 6]` |

When the loop ends, `second` is used up. The value 1 has never been moved, because what remains of `first` is already in place. This is why the loop needs only the condition on `second`.

Can a value of `first` be overwritten before it is read? The number of places between `read_first` and `write` is always the number of values that remain in `second`. As long as this is at least 1, `write` lies to the right of `read_first`. With $m$ and $n$ values, the time is $O(m+n)$ and the extra memory $O(1)$.

The usual mistake is the loop condition `while read_first >= 0 and read_second >= 0`. If `first` is used up before `second`, the rest of `second` is never copied. For `first = [4, 5, 0, 0]`, `count = 2` and `second = [1, 2]`, the wrong program returns `[4, 5, 4, 5]`.

The third form of two pointers, one for each input, also finds the common values of two sorted lists (Exercise 111.26) and multiplies two sparse vectors (Exercise 111.27). Merging many sorted lists uses a heap (Chapter 115).

```python
def merge_slow(first, count, second):
    return sorted(first[:count] + second)


def merge_case():
    a = sorted(random_list(0, 9, 5))
    b = sorted(random_list(0, 9, 5))
    return a + [0] * len(b), len(a), b


assert merge_into([], 0, []) == []
assert merge_into([0], 0, [3]) == [3]
assert merge_into([3], 1, []) == [3]
compare(merge_into, merge_slow, merge_case)
```

### Sort Colors: the Dutch national flag

An array contains only the values 0, 1 and 2, for three colours. Sort it in place. `[2, 0, 1, 2, 0, 1]` becomes `[0, 0, 1, 1, 2, 2]`. A library sort would work in $O(n\log n)$. The interviewer wants to see that three values allow more.

Counting solves it in two passes: count how many 0s, 1s and 2s there are, then write them.

```python
def sort_colors_counting(nums):
    count = [0, 0, 0]
    for value in nums:
        count[value] += 1
    nums[:] = [0] * count[0] + [1] * count[1] + [2] * count[2]
    return nums
```

This is $O(n)$ and correct. It works only if equal values cannot be told apart. If the elements are objects with a colour, one must move them, and often the task asks for a single pass. The idea is to divide the array into four parts.

```text
| 0 0 ... 0 | 1 1 ... 1 | not yet read | 2 2 ... 2 |
              ^low        ^middle    ^high
```

The part before `low` contains only 0s. From `low` up to but not including `middle` there are only 1s. From `middle` to `high`, both included, nothing is known. Behind `high` there are only 2s. At the beginning everything is unknown. In each step we look at the first unknown element and make the unknown part shorter by one.

```python
def sort_colors(nums):
    low = 0
    middle = 0
    high = len(nums) - 1
    while middle <= high:
        if nums[middle] == 0:
            nums[low], nums[middle] = nums[middle], nums[low]
            low += 1
            middle += 1
        elif nums[middle] == 1:
            middle += 1
        else:
            nums[middle], nums[high] = nums[high], nums[middle]
            # The value that came from the right is still unknown.
            high -= 1
    return nums
```

| `low` | `middle` | `high` | `nums[middle]` | what happens | `nums` afterwards |
|---|---|---|---|---|---|
| 0 | 0 | 5 | 2 | exchange with `high`, move `high` | `[1, 0, 1, 2, 0, 2]` |
| 0 | 0 | 4 | 1 | leave it, move `middle` | `[1, 0, 1, 2, 0, 2]` |
| 0 | 1 | 4 | 0 | exchange with `low`, move `low` and `middle` | `[0, 1, 1, 2, 0, 2]` |
| 1 | 2 | 4 | 1 | leave it, move `middle` | `[0, 1, 1, 2, 0, 2]` |
| 1 | 3 | 4 | 2 | exchange with `high`, move `high` | `[0, 1, 1, 0, 2, 2]` |
| 1 | 3 | 3 | 0 | exchange with `low`, move `low` and `middle` | `[0, 0, 1, 1, 2, 2]` |

Why does `middle` move after an exchange with `low`, but not after one with `high`? The element that comes from `low` is known. It is a 1, the first of the ones, or, if there are no ones yet, it is the 0 itself. The element that comes from `high` has never been looked at, so it must be examined in the next round. If `middle` moves there too, `[1, 2, 0]` becomes `[1, 0, 2]`: the 0 arrived from the right and nobody looked at it. The other mistake is `while middle < high`. The last unknown element is then not examined, and `[1, 0]` stays `[1, 0]`.

Each round makes the unknown part one element shorter, so there are $n$ rounds: $O(n)$ time, $O(1)$ extra memory, one pass.

**Three parts around a pivot.** The same program divides any array into values smaller than, equal to, and larger than a chosen value. Only the comparisons change.

```python
def three_way_partition(nums, pivot):
    low = 0
    middle = 0
    high = len(nums) - 1
    while middle <= high:
        if nums[middle] < pivot:
            nums[low], nums[middle] = nums[middle], nums[low]
            low += 1
            middle += 1
        elif nums[middle] == pivot:
            middle += 1
        else:
            nums[middle], nums[high] = nums[high], nums[middle]
            high -= 1
    return low, high
```

For `[7, 3, 5, 9, 5, 1]` and pivot 5, the array becomes `[1, 3, 5, 5, 9, 7]`, and the function returns `(2, 3)`, the first and the last position of the fives. Quicksort uses this step (Chapter 113): many equal keys are then put in place at once and never touched again.

```python
def check_partition(nums, pivot):
    before = sorted(nums)
    low, high = three_way_partition(nums, pivot)
    smaller = all(value < pivot for value in nums[:low])
    equal = all(value == pivot for value in nums[low:high + 1])
    larger = all(value > pivot for value in nums[high + 1:])
    return smaller and equal and larger and sorted(nums) == before


assert sort_colors([]) == []
assert sort_colors([2]) == [2]
compare(sort_colors, sorted, lambda: (random_list(0, 2, 12),))
compare(sort_colors_counting, sorted, lambda: (random_list(0, 2, 12),))
compare(check_partition, lambda a, p: True,
        lambda: (random_list(0, 5, 10), rng.randint(0, 5)))
```

## Sliding windows

A sliding window is a block of neighbouring elements, from position `left` to position `right`, both included. We keep one summary of its contents, such as the sum, the counts of the letters, or the number of different values. When `right` moves one step, one element is added to the summary. When `left` moves one step, one element is taken away. The summary is never calculated again from the beginning, and this is where the time is saved.

You recognize the family by two things together. The answer is a *contiguous* block (a subarray or substring), and the condition is of the kind "at most" or "at least", so that it changes in only one direction when the block grows. What this means exactly is explained with the first problem in which the window has no fixed length.

### Maximum sum of k consecutive elements

Find the largest sum of `k` neighbouring elements. For `[2, 1, 5, 1, 3]` and `k = 3` the answer is 9, from `[5, 1, 3]`. Ask what to do if the array has fewer than `k` elements. We return `None`.

The direct program adds up every block again.

```python
def max_sum_fixed_slow(nums, k):
    best = None
    for start in range(len(nums) - k + 1):
        total = sum(nums[start:start + k])
        if best is None or total > best:
            best = total
    return best
```

It costs $O(nk)$. The first two blocks are `[2, 1, 5]` and `[1, 5, 1]`. They share 1 and 5. The second sum is the first one minus the 2 that leaves plus the 1 that enters: 8 − 2 + 1 = 7. Two operations are enough, however large `k` is.

```python
def max_sum_fixed(nums, k):
    total = 0
    best = None
    for right in range(len(nums)):
        total += nums[right]
        if right >= k:
            # The element k places back has left the window.
            total -= nums[right - k]
        if right >= k - 1:
            if best is None or total > best:
                best = total
    return best
```

| `right` | enters | leaves | `total` | `best` afterwards |
|---|---|---|---|---|
| 0 | 2 | — | 2 | — |
| 1 | 1 | — | 3 | — |
| 2 | 5 | — | 8 | 8 |
| 3 | 1 | 2 | 7 | 8 |
| 4 | 3 | 1 | 9 | 9 |

The first two rounds only fill the window. After the round for `right`, `total` is the sum of the last `k` elements read, so every block is seen exactly once. The time is $O(n)$ and the extra memory $O(1)$.

Most errors come from the index of the leaving element. The window ends at `right` and has `k` elements, so it starts at `right - k + 1`, and the element that has just left is the one before, `right - k`. With `right - k + 1` the program subtracts an element that is still inside, and returns `8` here. Starting with `best = 0` is wrong when all sums are negative: `[-3, -1]` with `k = 1` must give −1. For an average, divide the final result by `k`. For the *maximum* instead of the sum, a leaving element cannot be subtracted; this needs a deque (Chapter 112, Exercise 111.2).

```python
assert max_sum_fixed([], 2) is None
assert max_sum_fixed([4], 2) is None
assert max_sum_fixed([-3, -1], 1) == -1
compare(max_sum_fixed, max_sum_fixed_slow,
        lambda: (random_list(-5, 5, 9), rng.randint(1, 5)))
```

### Permutation in String

Does `text` contain a rearrangement of `pattern` as a block? For the pattern "aab" and the text "cabbaab" the answer is yes: the block "baa" has the same letters. A rearrangement has the same length and the same letter counts. So we slide a window of the length of the pattern and compare counts.

```python
def contains_permutation_slow(pattern, text):
    size = len(pattern)
    for start in range(len(text) - size + 1):
        if sorted(text[start:start + size]) == sorted(pattern):
            return True
    return False
```

This sorts every block. With a table of counts, one step changes only two counts. But comparing the two complete tables after each step still costs up to 26 comparisons for lowercase letters. That is a constant, and an acceptable answer. The better answer keeps a single number: `matches`, the number of different letters of the pattern whose count in the window is exactly right.

```python
def contains_permutation(pattern, text):
    if not pattern:
        return True
    needed = Counter(pattern)
    window = Counter()
    matches = 0
    for right, char in enumerate(text):
        if char in needed:
            window[char] += 1
            if window[char] == needed[char]:
                matches += 1
            elif window[char] == needed[char] + 1:
                # The count was right and is now one too high.
                matches -= 1
        if right >= len(pattern):
            old = text[right - len(pattern)]
            if old in needed:
                window[old] -= 1
                if window[old] == needed[old]:
                    matches += 1
                elif window[old] == needed[old] - 1:
                    # The count was right and is now one too low.
                    matches -= 1
        if matches == len(needed):
            return True
    return False
```

The pattern "aab" needs two `a` and one `b`, so two letters must match.

| `right` | enters | leaves | `a` in window (needs 2) | `b` in window (needs 1) | `matches` |
|---|---|---|---|---|---|
| 0 | c | — | 0 | 0 | 0 |
| 1 | a | — | 1 | 0 | 0 |
| 2 | b | — | 1 | 1 | 1 |
| 3 | b | c | 1 | 2 | 0 |
| 4 | a | a | 1 | 2 | 0 |
| 5 | a | b | 2 | 1 | 2 |

When both letters match, the window contains two `a` and one `b`. It has only three places, so there is no room for any other letter, and it is a rearrangement. Each step takes constant time, and the whole scan $O(n)$ for a text of length $n$, after the pattern has been read once.

If you forget to lower `matches` when a count becomes one too high, a letter is counted as right twice. For the pattern "ab" and the text "aac", the second `a` makes the count too high. When the first `a` leaves, the count is right again and `matches` rises to 2, although no `b` was ever read. The wrong program returns `True`.

To return the positions of *all* such blocks, collect `right - len(pattern) + 1` instead of returning at the first match; Exercise 111.17 does this with one table of differences instead of two tables of counts.

```python
assert contains_permutation("", "")
assert not contains_permutation("ab", "a")
assert contains_permutation("ab", "cbac")
assert not contains_permutation("ab", "aac")
compare(contains_permutation, contains_permutation_slow,
        lambda: (random_text("abc", 4), random_text("abc", 9)))
```

### Longest block with a sum of at most a limit

Now the window has no fixed length. Given numbers that are *not negative* and a limit, find the length of the longest block whose sum is at most the limit. For `[1, 3, 1, 4, 1, 6, 2]` and limit 5 the answer is 3, from `[1, 3, 1]`. If no block fits, the answer is 0.

The direct program tries every start and extends the block as long as it fits.

```python
def longest_at_most_slow(nums, limit):
    best = 0
    for start in range(len(nums)):
        total = 0
        for end in range(start, len(nums)):
            total += nums[end]
            if total <= limit:
                best = max(best, end - start + 1)
    return best
```

This takes $O(n^2)$. Follow the start 0: the block `[1, 3, 1]` fits, and `[1, 3, 1, 4]` with sum 9 does not. Now the direct program goes to start 1 and adds 3 + 1 + 4 again. But we know the sum 9 already. Take the first 1 away, and 8 remains, still too much. Take the 3 away, and 5 remains, which fits. Nothing was added twice.

```python
def longest_at_most(nums, limit):
    left = 0
    total = 0
    best = 0
    for right in range(len(nums)):
        total += nums[right]
        while total > limit:
            total -= nums[left]
            left += 1
        best = max(best, right - left + 1)
    return best
```

| `right` | `nums[right]` | removed | window afterwards | `total` | `best` afterwards |
|---|---|---|---|---|---|
| 0 | 1 | — | `[1]` | 1 | 1 |
| 1 | 3 | — | `[1, 3]` | 4 | 2 |
| 2 | 1 | — | `[1, 3, 1]` | 5 | 3 |
| 3 | 4 | 1, 3 | `[1, 4]` | 5 | 3 |
| 4 | 1 | 1 | `[4, 1]` | 5 | 3 |
| 5 | 6 | 4, 1, 6 | `[]` | 0 | 3 |
| 6 | 2 | — | `[2]` | 2 | 3 |

For the 6, which alone is larger than the limit, everything is removed, also the 6 itself. The window is then empty: `left` is 6, one more than `right`, and the length `right - left + 1` is 0. So this case needs no special treatment.

**Why no start is lost.** Two facts are needed. First, take one position of `right`. The inner loop tries the starts from left to right and stops at the first one that fits. An earlier start would give a longer block, but it did not fit. So the window at which the loop stops is the longest one that ends at `right`. Second, `left` never goes back, so starts that were given up in earlier rounds are not tried again. This is safe because a block that is too heavy stays too heavy when it grows. The numbers are not negative, so another element cannot make the sum smaller.

The second fact is the heart of every sliding window. It has two forms.

| Question | Condition that must hold | Examples |
|---|---|---|
| longest or number of blocks | a smaller block inside a valid block is also valid | sum at most a limit (no negative numbers), at most `k` different values, no repeated letter |
| shortest block | a larger block around a valid block is also valid | sum at least a target (no negative numbers), contains all required letters |

A condition of one of these kinds is called **monotone in the window**. "The sum is exactly 5" is neither: a block with sum 5 can become invalid when it grows and also when it shrinks.

**Cost.** There is a loop inside a loop, but count the moves. Every element enters the window once and leaves it at most once. So there are at most $2n$ moves in total, and the time is $O(n)$, with $O(1)$ extra memory.

**The template.** All problems of the form "longest" follow this pattern, and only three places change.

```python
# fragment
left = 0
for right in range(len(items)):
    add(items[right])
    while not valid():
        remove(items[left])
        left += 1
    best = max(best, right - left + 1)
```

**Negative numbers break it.** For `[5, -4]` and limit 2, the complete array has sum 1 and length 2. The scan reads 5, finds it too large and throws it away. Then it reads −4 and reports 1. The block that was given up would have become valid later. This is why "can the values be negative?" is one of the first questions about any problem with sums of subarrays. Prefix sums, treated after this section, solve many such problems.

The length must be recorded *after* the shrinking. If the line with `best` stands before the inner loop, an invalid window is counted, and the program returns `4` instead of `3` for the example. A second change, `if total > limit` instead of `while`, looks like a mistake too, because one removal may not be enough to make the window valid. For the *length of the longest* window it nevertheless gives the right answer: the window then never becomes shorter, and it grows only when it is valid. For *counting* windows and for *shortest* windows it is wrong. Write `while`, and the question does not arise.

```python
assert longest_at_most([], 5) == 0
assert longest_at_most([7], 5) == 0
assert longest_at_most([1, 3, 1, 4, 1, 6, 2], 5) == 3
compare(longest_at_most, longest_at_most_slow,
        lambda: (random_list(0, 6, 9), rng.randint(0, 12)))
```

### Longest substring without repeating characters

![A window update on abcabcbb preserves uniqueness and a monotone left boundary.](../diagrams/dsa-window-invariant.svg)

Find the length of the longest block of a text in which no character occurs twice. For "abcabcbb" it is 3 ("abc"), and for "abba" it is 2 ("ab" or "ba"). Ask whether the substring itself is wanted, and what counts as a character. In Python, some visible signs, for example a letter with a separate accent or an emoji with a skin colour, consist of several code points.

The direct program extends a block from every start until a character repeats.

```python
def longest_unique_slow(text):
    best = 0
    for start in range(len(text)):
        seen = set()
        for char in text[start:]:
            if char in seen:
                break
            seen.add(char)
        best = max(best, len(seen))
    return best
```

It rebuilds the set for every start, and takes up to $O(n^2)$ steps. The condition "no repetition" is of the first kind: a part of a block without repetitions has none either. So the template applies. The summary of the window is the set of its characters. When the new character is already inside, remove characters from the left until it is gone.

```python
def longest_unique(text):
    inside = set()
    left = 0
    best = 0
    for right, char in enumerate(text):
        while char in inside:
            inside.remove(text[left])
            left += 1
        inside.add(char)
        best = max(best, right - left + 1)
    return best
```

For "abba":

| `right` | `char` | characters inside before | removed | window afterwards | `best` afterwards |
|---|---|---|---|---|---|
| 0 | a | — | — | a | 1 |
| 1 | b | a | — | ab | 2 |
| 2 | b | ab | a, b | b | 2 |
| 3 | a | b | — | ba | 2 |

At the second `b`, the program removes `a` first and then the old `b`. The time is $O(n)$, because each character enters and leaves once. The memory is the number of different characters in a window.

To return the substring, remember the start of the best window: when `right - left + 1` is larger than `best`, store `left` as `best_start`, and return `text[best_start:best_start + best]` at the end.

### Jump directly over the previous occurrence

In the version above, `left` walks step by step past the old copy. If we know where the old copy stood, `left` can jump there at once. Store the last position of every character.

```python
def longest_unique_jump(text):
    last_seen = {}
    left = 0
    best = 0
    for right, char in enumerate(text):
        if char in last_seen:
            # The old copy may lie before the window, so never move back.
            left = max(left, last_seen[char] + 1)
        last_seen[char] = right
        best = max(best, right - left + 1)
    return best
```

The same input "abba" shows why the `max` is there.

| `right` | `char` | `last_seen` before | `left` afterwards | window | `best` afterwards |
|---|---|---|---|---|---|
| 0 | a | empty | 0 | a | 1 |
| 1 | b | `{'a': 0}` | 0 | ab | 2 |
| 2 | b | `{'a': 0, 'b': 1}` | max(0, 1 + 1) = 2 | b | 2 |
| 3 | a | `{'a': 0, 'b': 2}` | max(2, 0 + 1) = 2 | ba | 2 |

In the last line, the earlier `a` stood at index 0, which is no longer in the window. One place after it is index 1, but `left` is already 2. Without the `max`, `left` would go back to 1, the window would be "bba" with two `b`, and the answer would be `3`. The `set` version cannot make this error, because it contains only characters inside the window.

After each round, the window is the longest block without repetition that ends at `right`: starting one place earlier would include either the old copy of the new character or a repetition that was found before. Both versions take $O(n)$ time. The second one makes exactly one step per character, but it stores the position of every character that has ever been read.

```python
assert longest_unique("") == 0
assert longest_unique("abcabcbb") == 3
assert longest_unique_jump("dvdf") == 3
compare(longest_unique, longest_unique_slow, lambda: (random_text("abcd", 10),))
compare(longest_unique_jump, longest_unique_slow, lambda: (random_text("abcd", 10),))
```

### Longest substring with at most k distinct characters

Find the length of the longest block that contains at most `k` different characters. For "eceba" and `k = 2` the answer is 3, from "ece". With `k = 2` and fruit types instead of characters, the same problem is known as "fruit into baskets".

A direct program tries all blocks and counts the different characters of each, as the test below does. For the window, a set is not enough any more. When a character leaves, we must know whether another copy of it remains. So we count.

```python
def longest_k_distinct(items, k):
    count = {}
    left = 0
    best = 0
    for right, item in enumerate(items):
        count[item] = count.get(item, 0) + 1
        while len(count) > k:
            old = items[left]
            count[old] -= 1
            if count[old] == 0:
                # Only characters that are really inside may stay as keys.
                del count[old]
            left += 1
        best = max(best, right - left + 1)
    return best
```

| `right` | `item` | removed | window afterwards | `count` afterwards | `best` afterwards |
|---|---|---|---|---|---|
| 0 | e | — | e | `{'e': 1}` | 1 |
| 1 | c | — | ec | `{'e': 1, 'c': 1}` | 2 |
| 2 | e | — | ece | `{'e': 2, 'c': 1}` | 3 |
| 3 | b | e, c | eb | `{'e': 1, 'b': 1}` | 3 |
| 4 | a | e | ba | `{'b': 1, 'a': 1}` | 3 |

When `b` arrives, there are three different characters. The first `e` leaves, but another `e` is still inside. Then `c` leaves, and it was the only one. Now two kinds remain. The condition "at most `k` kinds" is of the first kind, so the template is correct, and the time is $O(n)$ with a table of at most `k + 1` entries.

The line with `del` is the one that people forget. Without it, `len(count)` never becomes smaller. The inner loop throws the whole window away, goes on to a character that has not been counted yet, and stops with `KeyError`. If you prefer not to delete, keep a separate number of kinds, and change it when a count goes from 0 to 1 or from 1 to 0.

**A stream that can be read only once.** The program above reads `items[left]` again, so it needs the old elements. For a stream, store for every kind inside the window the *last* position where it occurred. If there are too many kinds, the one whose last position is the smallest must go, and the window starts right after it.

```python
def longest_k_distinct_stream(stream, k):
    if k == 0:
        return 0
    last_seen = {}
    left = 0
    best = 0
    for right, item in enumerate(stream):
        last_seen[item] = right
        if len(last_seen) > k:
            oldest = min(last_seen, key=last_seen.get)
            left = last_seen.pop(oldest) + 1
        best = max(best, right - left + 1)
    return best
```

For "eceba", when `b` arrives, the last positions are c: 1, e: 2, b: 3. The kind `c` has the smallest one, so it is dropped and `left` becomes 2. This needs only $O(k)$ memory. Finding the minimum costs $O(k)$ per step. A dictionary kept in the order of last use, as in the LRU cache of Chapter 112, makes it $O(1)$.

```python
def blocks(items):
    """All nonempty blocks of neighbouring elements."""
    n = len(items)
    return [items[i:j] for i in range(n) for j in range(i + 1, n + 1)]


def longest_block(items, accept):
    return max((len(b) for b in blocks(items) if accept(b)), default=0)


def longest_k_distinct_slow(items, k):
    return longest_block(items, lambda block: len(set(block)) <= k)


text_and_k = lambda: (random_text("abcd", 9), rng.randint(0, 4))
assert longest_k_distinct("eceba", 2) == 3
assert longest_k_distinct("abc", 0) == 0
compare(longest_k_distinct, longest_k_distinct_slow, text_and_k)
compare(longest_k_distinct_stream, longest_k_distinct_slow, text_and_k)
```

The function `blocks` lists all blocks. We use it from now on for the direct solutions of the tests.

### Longest Repeating Character Replacement

You may change up to `k` characters of a text into other ones. How long can a block of one repeated character become? For "AABABBA" and `k = 1` the answer is 4: in "AABA", change the `B` into `A`.

Look at one block. The cheapest way to make it uniform is to keep its most frequent character and to change all others. So a block is possible exactly if its length minus the count of its most frequent character is at most `k`. If a block satisfies this, so does each block inside it, because removing a character cannot increase the number of characters to change. The template applies again.

```python
def character_replacement(text, k):
    count = Counter()
    left = 0
    best = 0
    for right, char in enumerate(text):
        count[char] += 1
        while (right - left + 1) - max(count.values()) > k:
            count[text[left]] -= 1
            left += 1
        best = max(best, right - left + 1)
    return best
```

| `right` | `char` | removed | window afterwards | counts | to change | `best` afterwards |
|---|---|---|---|---|---|---|
| 0 | A | — | A | A: 1, B: 0 | 0 | 1 |
| 1 | A | — | AA | A: 2, B: 0 | 0 | 2 |
| 2 | B | — | AAB | A: 2, B: 1 | 1 | 3 |
| 3 | A | — | AABA | A: 3, B: 1 | 1 | 4 |
| 4 | B | A, A | BAB | A: 1, B: 2 | 1 | 4 |
| 5 | B | — | BABB | A: 1, B: 3 | 1 | 4 |
| 6 | A | B, A | BBA | A: 1, B: 2 | 1 | 4 |

With 26 letters, `max(count.values())` looks at up to 26 numbers, so the time is $O(26n)$, which is linear. This version is easy to explain, and I would write it first.

**The shortcut that is often shown.** Many published solutions keep one variable `max_count`, the largest count seen in *any* window so far, and never lower it. They also remove at most one character per step.

```python
def character_replacement_shortcut(text, k):
    count = Counter()
    left = 0
    max_count = 0
    for right, char in enumerate(text):
        count[char] += 1
        max_count = max(max_count, count[char])
        if (right - left + 1) - max_count > k:
            count[text[left]] -= 1
            left += 1
    return len(text) - left
```

On "AABABBA" the variable `max_count` reaches 3 in the window "AABA". One step later the window is "ABAB", which contains only two equal letters, so `max_count` is too large for it. Why is the answer still right?

The window never becomes shorter: each step adds one character and removes at most one. So we only have to check the moments when it becomes longer. Let the new length be $L$, and let $m$ be `max_count`. The program has just tested that $L\le m+k$. There are two cases. If $m$ belongs to the present window, this window really is valid. If $m$ belongs to an older window, take the start of that older window and the block of length $L$ from there. It lies inside the part of the text that has been read, because the window has only moved to the right. It contains the older window, because windows never shrink. So it contains $m$ equal characters and has at most $k$ others. It is a valid block of length $L$. In both cases some real block has this length. An old `max_count` can keep the window at the best length, but cannot make it too long. The last window may be invalid, but its *length* is the answer.

If you use the shortcut in an interview, you must be able to give this argument. The first version costs little more and needs no such explanation.

A frequent mistake in both versions is to compare with the number of *different* characters instead of the count of the most frequent one. For "AABB" and `k = 1`, a program with `len(count) - 1 > k` as its condition accepts the whole text and returns 4, but the best is 3.

**Longest block of ones after changing at most k zeros.** With only the values 0 and 1, and only zeros that may be changed, the summary becomes a single number, the count of zeros in the window.

```python
def longest_ones(bits, k):
    zeros = 0
    left = 0
    best = 0
    for right, bit in enumerate(bits):
        if bit == 0:
            zeros += 1
        while zeros > k:
            if bits[left] == 0:
                zeros -= 1
            left += 1
        best = max(best, right - left + 1)
    return best
```

For `[1, 0, 1, 1, 0, 1]` and `k = 1`, the window grows to `[1, 0, 1, 1]`. The second zero then forces out the first 1 and the first 0, and the window continues as `[1, 1, 0]` and `[1, 1, 0, 1]`. The answer is 4. Question Q2 below asks for this with a stream.

```python
def replacement_slow(text, k):
    def fits(block):
        return len(block) - max(Counter(block).values()) <= k
    return longest_block(text, fits)


text_and_changes = lambda: (random_text("ABC", 10), rng.randint(0, 3))
bits_and_changes = lambda: (random_list(0, 1, 10), rng.randint(0, 3))
assert character_replacement("", 2) == 0
assert character_replacement("AABB", 1) == 3
assert longest_ones([1, 0, 1, 1, 0, 1], 1) == 4
compare(character_replacement, replacement_slow, text_and_changes)
compare(character_replacement_shortcut, replacement_slow, text_and_changes)
compare(longest_ones,
        lambda b, k: longest_block(b, lambda block: block.count(0) <= k),
        bits_and_changes)
```

### Minimum Size Subarray Sum

Given *positive* numbers and a target, find the length of the shortest block whose sum is at least the target, or 0 if there is none. For `[2, 3, 1, 2, 4, 3]` and target 7 the answer is 2, from `[4, 3]`.

This is the second form of the window. We look for the *shortest* block, and a block that contains a valid block is valid too. So the roles change: extend the window until it is valid, then shrink it *while it is still valid*, and record its length each time.

```python
def min_subarray_len(nums, target):
    left = 0
    total = 0
    best = len(nums) + 1
    for right in range(len(nums)):
        total += nums[right]
        while total >= target:
            # The window is valid now; after the removal it may not be.
            best = min(best, right - left + 1)
            total -= nums[left]
            left += 1
    return best if best <= len(nums) else 0
```

Each line of the table is one evaluation of the condition of the inner loop.

| `right` | window | `total` | decision | `best` afterwards |
|---|---|---|---|---|
| 0 | `[2]` | 2 | too small: extend | — |
| 1 | `[2, 3]` | 5 | too small: extend | — |
| 2 | `[2, 3, 1]` | 6 | too small: extend | — |
| 3 | `[2, 3, 1, 2]` | 8 | valid: record 4, remove 2 | 4 |
| 3 | `[3, 1, 2]` | 6 | too small: extend | 4 |
| 4 | `[3, 1, 2, 4]` | 10 | valid: record 4, remove 3 | 4 |
| 4 | `[1, 2, 4]` | 7 | valid: record 3, remove 1 | 3 |
| 4 | `[2, 4]` | 6 | too small: extend | 3 |
| 5 | `[2, 4, 3]` | 9 | valid: record 3, remove 2 | 3 |
| 5 | `[4, 3]` | 7 | valid: record 2, remove 4 | 2 |
| 5 | `[3]` | 3 | too small: extend | 2 |

Why is nothing lost when an element on the left is removed? At this moment the window that starts at `left` is valid and its length has been recorded. Every later window with the same start is longer. So this start can never give a better answer. Each element enters and leaves once: $O(n)$ time and $O(1)$ extra memory.

The place of the recording is the usual mistake. In "longest" problems it stands *after* the inner loop, in "shortest" problems *inside* it, before the removal. If the length is recorded after the removal, it is one too small: the wrong program returns `1` in the example.

If negative numbers are allowed, both arguments fail, because a longer window can have a smaller sum. Then one keeps candidates for the start in a deque of prefix sums (Chapter 112). And if `target` is 0 or negative, the task needs a decision about the empty block; our program is meant for positive targets.

```python
def min_len_slow(nums, target):
    lengths = [len(b) for b in blocks(nums) if sum(b) >= target]
    return min(lengths, default=0)


assert min_subarray_len([], 7) == 0
assert min_subarray_len([1, 1], 7) == 0
assert min_subarray_len([7], 7) == 1
compare(min_subarray_len, min_len_slow,
        lambda: (random_list(1, 5, 9), rng.randint(1, 15)))
```

### Minimum Window Substring

Find the shortest block of a text that contains all characters of a second string, each at least as often as it occurs there. For the text "ADOBECODEBANC" and the required string "ABC" the answer is "BANC". Ask whether repeated letters in the required string count (yes: "AAB" needs two `A`), what to return if there is no such block (the empty string), and which block to return if several are equally short (we return the first).

```python
def min_window_slow(text, required):
    best = ""
    for block in blocks(text):
        missing = Counter(required) - Counter(block)
        if not missing and (best == "" or len(block) < len(best)):
            best = block
    return best
```

A larger block around a valid block is valid too, so this is a "shortest" window, as in the last problem. The new question is how to know quickly whether the window is valid. Comparing two tables of counts after every step is wasteful, because one step changes one count. Keep the number of *kinds* of letters whose requirement is not yet met. It changes only at two moments. When a letter enters and its count reaches exactly the required number, one more kind is satisfied. When a letter leaves and its count falls below the required number, one kind is lost.

```python
def min_window(text, required):
    if not required:
        return ""
    needed = Counter(required)
    window = Counter()
    kinds_missing = len(needed)
    left = 0
    best_start = 0
    best_length = len(text) + 1
    for right, char in enumerate(text):
        window[char] += 1
        if char in needed and window[char] == needed[char]:
            kinds_missing -= 1
        while kinds_missing == 0:
            length = right - left + 1
            if length < best_length:
                best_start = left
                best_length = length
            old = text[left]
            window[old] -= 1
            if old in needed and window[old] < needed[old]:
                kinds_missing += 1
            left += 1
    if best_length > len(text):
        return ""
    return text[best_start:best_start + best_length]
```

A small input shows all the branches: the text "bacaba" and the required string "aab", which needs two `a` and one `b`. Each line is one evaluation of the condition of the inner loop.

| `right` | window | `kinds_missing` | decision | best so far |
|---|---|---|---|---|
| 0 | b | 1 | not valid: extend | — |
| 1 | ba | 1 | not valid: extend | — |
| 2 | bac | 1 | not valid: extend | — |
| 3 | baca | 0 | valid, length 4: remove b | baca |
| 3 | aca | 1 | not valid: extend | baca |
| 4 | acab | 0 | valid, length 4: remove a | baca |
| 4 | cab | 1 | not valid: extend | baca |
| 5 | caba | 0 | valid, length 4: remove c | baca |
| 5 | aba | 0 | valid, length 3: remove a | aba |
| 5 | ba | 1 | not valid: extend | aba |

The first `a` does not yet satisfy the requirement for `a`, because two are needed. When the second `a` arrives at index 3, both kinds are satisfied, and the window "baca" is recorded. Removing the `b` breaks it. The next `b` repairs it with "acab", which is no shorter. Later "aba" is found, with length 3.

For the well-known example, look only at the rounds in which the window is valid.

| `right` | window | length | remove | best so far |
|---|---|---|---|---|
| 5 | ADOBEC | 6 | A, now A is missing | ADOBEC |
| 10 | DOBECODEBA | 10 | D, still valid | ADOBEC |
| 10 | OBECODEBA | 9 | O, still valid | ADOBEC |
| 10 | BECODEBA | 8 | B, still valid | ADOBEC |
| 10 | ECODEBA | 7 | E, still valid | ADOBEC |
| 10 | CODEBA | 6 | C, now C is missing | ADOBEC |
| 12 | ODEBANC | 7 | O, still valid | ADOBEC |
| 12 | DEBANC | 6 | D, still valid | ADOBEC |
| 12 | EBANC | 5 | E, still valid | EBANC |
| 12 | BANC | 4 | B, now B is missing | BANC |

Each removal is justified as in Minimum Size Subarray Sum: the window with this start has been recorded, and later windows with the same start are longer. Each character enters and leaves once, so the time is $O(m+n)$ for a text of length $m$ and a required string of length $n$, plus memory for the counts.

Two mistakes are common. The first treats `required` as a set and ignores repeated letters: for the text "ab" and the required string "aab" it returns `'ab'`, although the text has only one `a`. The second lowers `kinds_missing` whenever `window[char] >= needed[char]`. Then a third `a` is counted as another satisfied kind. For the text "aaab" and the required string "ab", it returns `'a'` instead of `'ab'`.

```python
assert min_window("ADOBECODEBANC", "ABC") == "BANC"
assert min_window("", "a") == ""
assert min_window("a", "aa") == ""
compare(min_window, min_window_slow,
        lambda: (random_text("abc", 9), random_text("abc", 3, shortest=1)))
```

### Subarrays with exactly k distinct values

*Count* the blocks that contain exactly `k` different values. For `[1, 2, 1, 3]` and `k = 2` there are four: `[1, 2]`, `[2, 1]`, `[1, 2, 1]` and `[1, 3]`.

The condition "exactly `k`" is not monotone. The block `[1, 2]` has two kinds, a smaller block `[1]` has one, and a larger one `[1, 2, 1, 3]` has three. A single window cannot follow it. But "at most `k` kinds" *is* monotone, and

```math
N_{\text{exactly }k}=N_{\text{at most }k}-N_{\text{at most }k-1},
```

where $N$ is the number of blocks with this property. The blocks with at most $k$ kinds are those with exactly $k$ and those with at most $k-1$; subtract the second group, and the first remains.

It remains to *count* blocks with a window. For each `right`, the inner loop finds the earliest valid start `left`. All starts from `left` to `right` are valid too, since they give blocks inside this one. So exactly `right - left + 1` valid blocks end at `right`.

```python
def count_at_most_k_distinct(nums, k):
    count = {}
    left = 0
    total = 0
    for right, value in enumerate(nums):
        count[value] = count.get(value, 0) + 1
        while len(count) > k:
            old = nums[left]
            count[old] -= 1
            if count[old] == 0:
                del count[old]
            left += 1
        # Valid blocks that end here start at left, left + 1, ..., right.
        total += right - left + 1
    return total


def count_exactly_k_distinct(nums, k):
    if k <= 0:
        return 0
    return count_at_most_k_distinct(nums, k) - count_at_most_k_distinct(nums, k - 1)
```

The first call, with at most 2 kinds:

| `right` | earliest valid start `left` | valid blocks that end here | number | `total` afterwards |
|---|---|---|---|---|
| 0 | 0 | `[1]` | 1 | 1 |
| 1 | 0 | `[1, 2]`, `[2]` | 2 | 3 |
| 2 | 0 | `[1, 2, 1]`, `[2, 1]`, `[1]` | 3 | 6 |
| 3 | 2 | `[1, 3]`, `[3]` | 2 | 8 |

The second call, with at most 1 kind, leaves only the single elements, because no two neighbours are equal: 4 blocks. The difference is 8 − 4 = 4. Both calls are linear, so the time is $O(n)$.

People often try one window with the condition "exactly `k`" and count one block for each `right` at which it holds. In the example this finds the windows `[1, 2]`, `[1, 2, 1]` and `[1, 3]` and misses `[2, 1]`, because for one `right` several starts can be right.

**The same trick for sums.** How many blocks of a list of zeros and ones have a sum of exactly `goal`? How many blocks contain exactly `k` odd numbers? The second question becomes the first if every number is replaced by its remainder modulo 2.

```python
def count_sum_at_most(nums, limit):
    if limit < 0:
        return 0
    left = 0
    total = 0
    found = 0
    for right, value in enumerate(nums):
        total += value
        while total > limit:
            total -= nums[left]
            left += 1
        found += right - left + 1
    return found


def count_sum_exactly(nums, goal):
    return count_sum_at_most(nums, goal) - count_sum_at_most(nums, goal - 1)


def count_exactly_k_odd(nums, k):
    parities = [value % 2 for value in nums]
    return count_sum_exactly(parities, k)
```

For `[1, 1, 2, 1]` and `k = 2`, the parities are `[1, 1, 0, 1]`. There are 9 blocks with a sum of at most 2 and 6 with a sum of at most 1. The difference is 3, namely `[1, 1]`, `[1, 1, 2]` and `[1, 2, 1]`. Here the inner loop must be a `while`. With `if`, the function `count_sum_at_most` returns `5` for `[1, 1, 5]` and limit 5, although only `4` blocks fit, because it counts blocks of an invalid window.

```python
def count_blocks(nums, accept):
    return sum(accept(block) for block in blocks(nums))


assert count_exactly_k_distinct([1, 2, 1, 3], 2) == 4
assert count_exactly_k_distinct([], 1) == 0
compare(count_exactly_k_distinct,
        lambda a, k: count_blocks(a, lambda block: len(set(block)) == k),
        lambda: (random_list(1, 4, 9), rng.randint(1, 4)))
compare(count_sum_exactly,
        lambda a, g: count_blocks(a, lambda block: sum(block) == g),
        lambda: (random_list(0, 3, 9), rng.randint(0, 6)))
```

With negative numbers this trick fails, like every window over sums. The next section solves "sum exactly `k`" for all numbers.

## Prefix sums

A prefix sum is the sum of the first elements of an array, up to some position. If all prefix sums are known, the sum of any block is the difference of two of them. You recognize the family by one of three signs: many questions about sums of ranges; sums of subarrays where values can be negative, so that no window works; or a condition such as "exactly `k`", "divisible by `k`", "as many of these as of those".

### Range sums

Given an array that does not change, answer many questions of the form "what is the sum of the elements from index `l` to index `r`, both included?". Adding the elements for every question costs up to $n$ steps each time.

For `nums = [3, 1, -2, 5]`, write down the running sums, and put a 0 in front.

```text
index          0     1     2     3
nums           3     1    -2     5
prefix     0     3     4     2     7
```

The prefix sums are written into the gaps between the elements, because each one stands for everything to its left. The entry `prefix[j]` is the sum of the *first `j` elements*, that is, of the elements at the indices 0 to `j - 1`. There is one entry more than there are elements. To get the sum of the elements 1 to 3, which are 1, −2 and 5, take the sum of the first four elements and subtract the sum of the first one: 7 − 3 = 4. The common part, the 3, cancels.

In general, let $a_t$ be the elements and $P_j$ the prefix sums, with $P_0=0$ and $P_{j+1}=P_j+a_j$. Then for $0\le l\le r< n$

```math
a_l+a_{l+1}+\cdots+a_r=P_{r+1}-P_l.
```

```python
class RangeSums:
    def __init__(self, nums):
        self.prefix = [0]
        for value in nums:
            self.prefix.append(self.prefix[-1] + value)

    def total(self, left, right):
        """Sum of nums[left] to nums[right], both included."""
        return self.prefix[right + 1] - self.prefix[left]


sums = RangeSums([3, 1, -2, 5])
assert sums.prefix == [0, 3, 4, 2, 7]
assert sums.total(1, 3) == 4
assert sums.total(0, 0) == 3
```

Building takes $O(n)$ time and memory, and each question $O(1)$. In Python, `itertools.accumulate(nums, initial=0)` builds the same list.

The 0 in front is not decoration. Without it, a block that starts at index 0 has nothing to subtract and needs a special case. The usual mistake is to write `prefix[right] - prefix[left]` with such a shorter list. For the elements 1 to 3, the list is `[3, 4, 2, 7]`, and 7 − 4 = 3 is not the right answer 4: the element at `left` has been subtracted too. If values change between the questions, every change would alter up to $n$ prefix sums. A Fenwick tree does both in $O(\log n)$ (Chapter 124).

```python
def range_sum_slow(nums, left, right):
    return sum(nums[left:right + 1])


def range_case():
    nums = random_list(-5, 5, 8, shortest=1)
    left, right = sorted(rng.choices(range(len(nums)), k=2))
    return nums, left, right


compare(lambda a, l, r: RangeSums(a).total(l, r), range_sum_slow, range_case)
```

### Subarray Sum Equals K

Count the blocks whose sum is exactly `k`. The values may be negative. For `[1, 2, -1, 2]` and `k = 3` the answer is 2: `[1, 2]` and `[2, -1, 2]`. Ask whether negative values occur (they decide the method) and whether the number of blocks or only a yes or no is wanted.

With a running sum, the direct program takes $O(n^2)$.

```python
def count_sum_k_slow(nums, k):
    found = 0
    for start in range(len(nums)):
        total = 0
        for end in range(start, len(nums)):
            total += nums[end]
            if total == k:
                found += 1
    return found
```

A window cannot help, because with negative numbers a longer block can have a smaller sum. Use prefix sums instead. For the example they are 0, 1, 3, 2, 4. A block has sum 3 exactly if two prefix sums, the later minus the earlier, differ by 3. These pairs are 3 − 0 and 4 − 1. So the question is now: *how many pairs of positions in this list have the difference 3?* This is Two Sum with a difference. While reading the running sum `prefix`, look up how many earlier prefix sums are equal to `prefix - k`.

```python
def count_sum_k(nums, k):
    # The empty prefix has sum 0 and has been seen once.
    times_seen = Counter({0: 1})
    prefix = 0
    found = 0
    for value in nums:
        prefix += value
        found += times_seen[prefix - k]
        times_seen[prefix] += 1
    return found
```

| `value` | `prefix` | needed, `prefix - k` | `times_seen` before | new | `found` afterwards |
|---|---|---|---|---|---|
| 1 | 1 | −2 | `{0: 1}` | 0 | 0 |
| 2 | 3 | 0 | `{0: 1, 1: 1}` | 1 | 1 |
| −1 | 2 | −1 | `{0: 1, 1: 1, 3: 1}` | 0 | 1 |
| 2 | 4 | 1 | `{0: 1, 1: 1, 3: 1, 2: 1}` | 1 | 2 |

In the line for the value 2 at index 1, the running sum is 3, and we need an earlier prefix sum 0. The empty prefix has it, and the block found is everything read so far, `[1, 2]`. In the last line we need 1, which was the sum after the first element. The block starts after it: `[2, -1, 2]`.

For each `right` the program counts all starts that give the sum `k`, because a start is right exactly if the prefix sum before it is `prefix - k`. All blocks have some end, so all are counted once. The time is $O(n)$ expected, and the memory $O(n)$.

There are two places for mistakes. Without the first entry `{0: 1}`, every block that starts at index 0 is lost, and the program returns `1` in the example. If the running sum is stored *before* the look-up, then for `k = 0` it finds itself, which stands for an empty block. For `[1]` and `k = 0` this wrong program returns `1` instead of 0. For other values of `k` the error does not show, which makes it dangerous.

If the numbers are all positive, a window solves the problem with $O(1)$ extra memory; Exercise 111.25 asks for it.

**The same with XOR.** The operation XOR, written `^` in Python, compares two numbers bit by bit and is undone by itself: `x ^ x = 0`. So the XOR of a block is the XOR of two prefix values, and the program changes in two places.

```python
def count_xor_k(nums, k):
    times_seen = Counter({0: 1})
    prefix = 0
    found = 0
    for value in nums:
        prefix ^= value
        # An earlier prefix p fits if p ^ prefix == k, so p == prefix ^ k.
        found += times_seen[prefix ^ k]
        times_seen[prefix] += 1
    return found
```

For `[4, 2, 2, 6]` and `k = 6`:

| `value` | `prefix` | needed, `prefix ^ k` | seen before | `found` afterwards |
|---|---|---|---|---|
| 4 | 4 | 2 | 0 | 0 |
| 2 | 6 | 0 | 1 | 1 |
| 2 | 4 | 2 | 0 | 1 |
| 6 | 2 | 4 | 2 | 3 |

The three blocks are `[4, 2]`, `[2, 2, 6]` and `[6]`.

```python
def xor_of(block):
    result = 0
    for value in block:
        result ^= value
    return result


signed_and_k = lambda: (random_list(-3, 3, 9), rng.randint(-4, 4))
assert count_sum_k([], 0) == 0
assert count_sum_k([0, 0], 0) == 3
assert count_xor_k([4, 2, 2, 6], 6) == 3
compare(count_sum_k, count_sum_k_slow, signed_and_k)
compare(count_xor_k, lambda a, k: count_blocks(a, lambda b: xor_of(b) == k),
        lambda: (random_list(0, 7, 9), rng.randint(0, 7)))
```

### Longest subarray with sum k

Now find the *length* of the longest block with sum `k`, or 0 if there is none. For `[1, -1, 3, 0, -2]` and `k = 3` the answer is 4, from `[1, -1, 3, 0]`.

The equation is the same: we need an earlier prefix sum `prefix - k`. But how often it was seen does not matter now. The block is longest if it starts as early as possible, so we store only the *first* position of each prefix sum.

```python
def longest_sum_k(nums, k):
    # The empty prefix, of length 0, has the sum 0.
    first_length = {0: 0}
    prefix = 0
    best = 0
    for length, value in enumerate(nums, start=1):
        prefix += value
        if prefix - k in first_length:
            best = max(best, length - first_length[prefix - k])
        if prefix not in first_length:
            first_length[prefix] = length
    return best
```

The variable `length` is the number of elements read. If the prefix of length `length` and an earlier prefix of length `i` have the difference `k`, the block between them has `length - i` elements.

| `length` | `value` | `prefix` | needed, `prefix - k` | `first_length` before | block length | `best` afterwards |
|---|---|---|---|---|---|---|
| 1 | 1 | 1 | −2 | `{0: 0}` | — | 0 |
| 2 | −1 | 0 | −3 | `{0: 0, 1: 1}` | — | 0 |
| 3 | 3 | 3 | 0 | `{0: 0, 1: 1}` | 3 | 3 |
| 4 | 0 | 3 | 0 | `{0: 0, 1: 1, 3: 3}` | 4 | 4 |
| 5 | −2 | 1 | −2 | `{0: 0, 1: 1, 3: 3}` | — | 4 |

If the position is always overwritten, a later and therefore worse start replaces the first one. In the example the prefix sum 0 occurs with length 0 and again with length 2. The wrong program returns `2`. Compare the three programs that use this idea: *count* the blocks, and you store how often; *longest* block, store the first position; *shortest* block, store the last position.

```python
assert longest_sum_k([], 3) == 0
assert longest_sum_k([1, -1, 3, 0, -2], 3) == 4
compare(longest_sum_k,
        lambda a, k: longest_block(a, lambda block: sum(block) == k),
        signed_and_k)
```

### Contiguous Array: as many zeros as ones

A list contains only 0 and 1. How long is the longest block with equally many of both? For `[0, 1, 1, 1, 0, 0]` it is the complete list, with length 6.

Counting zeros and ones separately gives two numbers for each block. One number is enough: let every 1 count as +1 and every 0 as −1. Then a block is balanced exactly if its sum is 0, and we have the last problem with `k = 0`.

```python
def longest_balanced(bits):
    steps = [1 if bit == 1 else -1 for bit in bits]
    return longest_sum_k(steps, 0)
```

The steps are `[-1, 1, 1, 1, -1, -1]`, and the prefix sums, with the 0 in front, are 0, −1, 0, 1, 2, 1, 0. The sum 0 occurs first at length 0 and last at length 6, so the block between them has length 6. The sum 1 occurs at the lengths 3 and 5, which gives the block `[1, 0]`. The trick of giving two kinds the weights +1 and −1 works for any question "as many A as B". Exercise 111.7 extends it to three kinds.

```python
assert longest_balanced([0, 1, 1, 1, 0, 0]) == 6
assert longest_balanced([1, 1]) == 0
compare(longest_balanced,
        lambda b: longest_block(b, lambda c: 2 * sum(c) == len(c)),
        lambda: (random_list(0, 1, 12),))
```

### Subarray sums divisible by k

Count the blocks whose sum is divisible by a positive number `k`. For `[4, 5, 0, -2, -3, 1]` and `k = 5` there are 7, for example `[5]`, `[0]` and `[5, 0, -2, -3]`. Note that 0 is divisible by every `k`.

The sum of a block is the difference of two prefix sums. When is a difference divisible by 5? Take 9 − 4 = 5. Both numbers leave the remainder 4 when divided by 5, and in the difference the remainders cancel. If the remainders are different, as for 9 and 7, something is left over. So a block has a divisible sum exactly if the two prefix sums have the *same remainder*. For each prefix, count the earlier ones with the same remainder.

```python
def count_divisible(nums, k):
    times_seen = Counter({0: 1})
    remainder = 0
    found = 0
    for value in nums:
        remainder = (remainder + value) % k
        found += times_seen[remainder]
        times_seen[remainder] += 1
    return found
```

| `value` | sum so far | `remainder` | seen before | `found` afterwards |
|---|---|---|---|---|
| 4 | 4 | 4 | 0 | 0 |
| 5 | 9 | 4 | 1 | 1 |
| 0 | 9 | 4 | 2 | 3 |
| −2 | 7 | 2 | 0 | 3 |
| −3 | 4 | 4 | 3 | 6 |
| 1 | 5 | 0 | 1 | 7 |

The time is $O(n)$, and the memory is at most $O(\min(n,k))$, because there are only `k` remainders.

In Python the remainder of a negative number is not negative: `-2 % 5` is 3. In C, C++ and Java it is −2, and then the prefix sums 3 and −2 seem to have different remainders, although their difference is 5. There one writes `((x % k) + k) % k`. To see the effect, we ran the program with a remainder that keeps the sign, `math.fmod`. For `[3, -5]` and `k = 5`, the prefix sums are 0, 3 and −2, and the block `[-5]` is not found: the result is `0` instead of 1.

**At least two elements.** A common version, often called continuous subarray sum, asks for a yes or no: is there a block of *length at least two* whose sum is divisible by `k`? Now we store the first length at which each remainder occurred and look at the distance.

```python
def has_divisible_block(nums, k):
    first_length = {0: 0}
    remainder = 0
    for length, value in enumerate(nums, start=1):
        remainder = (remainder + value) % k
        if remainder not in first_length:
            first_length[remainder] = length
        elif length - first_length[remainder] >= 2:
            return True
    return False
```

For `[5, 1, 4]` and `k = 5`, the remainders with the empty prefix are 0, 0, 1, 0. At length 1, the remainder 0 was seen at length 0, but the distance is only 1, since the block `[5]` has one element. At length 3 the distance is 3, and the answer is yes. The first position must be kept and not overwritten, for the same reason as in the last problem. The *longest* block with a divisible sum is the largest of these distances.

```python
def longest_divisible(nums, k):
    first_length = {0: 0}
    remainder = 0
    best = 0
    for length, value in enumerate(nums, start=1):
        remainder = (remainder + value) % k
        if remainder in first_length:
            best = max(best, length - first_length[remainder])
        else:
            first_length[remainder] = length
    return best


signed_and_divisor = lambda: (random_list(-5, 5, 9), rng.randint(1, 5))
assert count_divisible([4, 5, 0, -2, -3, 1], 5) == 7
assert not has_divisible_block([5], 5)
assert has_divisible_block([0, 0], 5)
compare(count_divisible,
        lambda a, k: count_blocks(a, lambda b: sum(b) % k == 0),
        signed_and_divisor)
compare(has_divisible_block,
        lambda a, k: any(len(b) > 1 and sum(b) % k == 0 for b in blocks(a)),
        signed_and_divisor)
compare(longest_divisible,
        lambda a, k: longest_block(a, lambda b: sum(b) % k == 0),
        signed_and_divisor)
```

### Product of Array Except Self

For each position, return the product of all *other* elements. For `[2, 3, 4, 5]` the result is `[60, 40, 30, 24]`. Usually division is forbidden, and the interviewer asks for linear time.

Multiplying the others for each position costs $O(n^2)$. Dividing the product of all elements by each element would be linear, but it fails as soon as a 0 occurs. Look at the position of the 4. The others are 2 and 3 on its left and 5 on its right. The product to the left, 6, is the product to the left of the 3, times 3. So the left products can be built step by step, like prefix sums, and the right products in the same way from the other end.

```python
def product_except_self(nums):
    n = len(nums)
    result = [1] * n

    product_left = 1
    for i in range(n):
        result[i] = product_left
        product_left *= nums[i]

    product_right = 1
    for i in range(n - 1, -1, -1):
        result[i] *= product_right
        product_right *= nums[i]
    return result
```

The first pass writes the products of everything to the left, `[1, 2, 6, 24]`. The second pass goes from right to left.

| `i` | `result[i]` after pass 1 | `product_right` | new `result[i]` | `product_right` for the next step |
|---|---|---|---|---|
| 3 | 24 | 1 | 24 | 5 |
| 2 | 6 | 5 | 30 | 20 |
| 1 | 2 | 20 | 40 | 60 |
| 0 | 1 | 60 | 60 | 120 |

In both passes the value is used *before* `nums[i]` is multiplied into the running product, because the element itself must not be included. If the two lines are exchanged in the first pass, the result is `[120, 120, 120, 120]`, in which each element is included once. The time is $O(n)$. Besides the output, only two numbers are stored.

Zeros need no special treatment. With one zero, all results are 0 except the one at the position of the zero: for `[2, 0, 4]` we get `[0, 8, 0]`. With two zeros, everything is 0. In languages with fixed integers, ask whether the products fit.

```python
def product_except_slow(nums):
    return [math.prod(nums[:i] + nums[i + 1:]) for i in range(len(nums))]


assert product_except_self([]) == []
assert product_except_self([7]) == [1]
compare(product_except_self, product_except_slow, lambda: (random_list(-3, 3, 7),))
```

### Two-dimensional prefix sums

Given a matrix that does not change, answer many questions of the form "what is the sum of the entries in this rectangle?". In the matrix

```text
  1   2   3
  4   5   6
  7   8   9
```

the lower right block with 5, 6, 8 and 9 has the sum 28.

Let `table[i][j]` be the sum of the first `i` rows, restricted to the first `j` columns. As in one dimension, there is one additional row and one additional column of zeros. Here is the table for this matrix.

```text
  0   0   0   0
  0   1   3   6
  0   5  12  21
  0  12  27  45
```

How is one entry computed from earlier ones? Take the 12 in the third row and third column of the table. It is the sum of 1, 2, 4 and 5. The part above it (1 and 2) has the sum 3, the part to its left (1 and 4) has the sum 5, and the new element is 5. If we add 5 + 3 + 5, the 1 in the corner has been counted twice, so subtract it once: 13 − 1 = 12. This correction for double counting is called **inclusion–exclusion**.

The question is answered in the same way. For the lower right block, start with the whole matrix, 45. Subtract the row above the block, 6, and the column to its left, 1 + 4 + 7 = 12. The corner element 1 lies in both and has now been removed twice, so add it back: 45 − 6 − 12 + 1 = 28.

![The sum of the lower right block is the whole matrix minus the rows above minus the columns to the left plus the corner.](../diagrams/dsa-rectangle-sum.svg)

```python
class MatrixSums:
    def __init__(self, matrix):
        rows = len(matrix)
        columns = len(matrix[0])
        self.table = [[0] * (columns + 1) for _ in range(rows + 1)]
        for i in range(rows):
            for j in range(columns):
                above = self.table[i][j + 1]
                left = self.table[i + 1][j]
                corner = self.table[i][j]
                self.table[i + 1][j + 1] = matrix[i][j] + above + left - corner

    def total(self, top, left, bottom, right):
        """Sum of the rectangle; all four borders are included."""
        whole = self.table[bottom + 1][right + 1]
        above = self.table[top][right + 1]
        beside = self.table[bottom + 1][left]
        corner = self.table[top][left]
        return whole - above - beside + corner


matrix_sums = MatrixSums([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
assert matrix_sums.total(1, 1, 2, 2) == 28
```

Written as formulas, with $S$ for the table and $a$ for the matrix:

```math
S_{i+1,j+1}=a_{i,j}+S_{i,j+1}+S_{i+1,j}-S_{i,j},
```

```math
\text{sum}=S_{r_2+1,c_2+1}-S_{r_1,c_2+1}-S_{r_2+1,c_1}+S_{r_1,c_1}.
```

Here $r_1$ and $r_2$ are the first and last row of the rectangle, and $c_1$ and $c_2$ its first and last column. For $m$ rows and $n$ columns, building takes $O(mn)$, and each question $O(1)$. Two errors are frequent. One forgets to add the corner back: the example then gives 27. The other creates the table with `[[0] * (columns + 1)] * (rows + 1)`. This makes one row and refers to it several times, so that every change appears in all rows (Chapter 106). Exercise 111.21 uses this table for images.

```python
def random_matrix(low, high, largest):
    rows = rng.randint(1, largest)
    columns = rng.randint(1, largest)
    return [[rng.randint(low, high) for _ in range(columns)] for _ in range(rows)]


def rectangle_case():
    matrix = random_matrix(-5, 5, 5)
    top, bottom = sorted(rng.choices(range(len(matrix)), k=2))
    left, right = sorted(rng.choices(range(len(matrix[0])), k=2))
    return matrix, top, left, bottom, right


def rectangle_slow(matrix, top, left, bottom, right):
    return sum(sum(row[left:right + 1]) for row in matrix[top:bottom + 1])


compare(lambda m, *corners: MatrixSums(m).total(*corners),
        rectangle_slow, rectangle_case)
```

### Counting submatrices with sum k

How many rectangles inside a matrix have the sum `k`? For the matrix with the rows `[1, 2]` and `[1, -2]` and `k = 2`, there are 3.

With the table of the last problem, each rectangle costs $O(1)$. But a matrix with $m$ rows and $n$ columns has about $m^2n^2/4$ rectangles. We can do better by using what is known in one dimension. Fix the top row and the bottom row of the rectangle. Add the entries of each column between them. A rectangle with this top and bottom is now a block of neighbouring column sums, and counting blocks with sum `k` is the problem that `count_sum_k` solves.

```python
def count_submatrices(matrix, k):
    columns = len(matrix[0])
    found = 0
    for top in range(len(matrix)):
        column_sums = [0] * columns
        for bottom in range(top, len(matrix)):
            for j in range(columns):
                column_sums[j] += matrix[bottom][j]
            found += count_sum_k(column_sums, k)
    return found
```

| `top` | `bottom` | `column_sums` | blocks with sum 2 | `found` afterwards |
|---|---|---|---|---|
| 0 | 0 | `[1, 2]` | 1 | 1 |
| 0 | 1 | `[2, 0]` | 2 | 3 |
| 1 | 1 | `[1, -2]` | 0 | 3 |

With only the first row there is the block `[2]`. Both rows together have two blocks, `[2]` and `[2, 0]`, which are the left column and the whole matrix. The second row alone has none. When the bottom row moves down, the column sums are updated and not calculated again, so each pair of rows costs $O(n)$. There are about $m^2/2$ pairs, and the time is $O(m^2n)$. If the matrix has more rows than columns, exchange the roles.

```python
def rectangles(matrix):
    row_pairs = itertools.combinations(range(len(matrix) + 1), 2)
    column_pairs = list(itertools.combinations(range(len(matrix[0]) + 1), 2))
    for top, bottom in row_pairs:
        for left, right in column_pairs:
            yield [row[left:right] for row in matrix[top:bottom]]


def rectangle_sums(matrix):
    return [sum(map(sum, part)) for part in rectangles(matrix)]


assert count_submatrices([[1, 2], [1, -2]], 2) == 3
compare(count_submatrices, lambda m, k: rectangle_sums(m).count(k),
        lambda: (random_matrix(-2, 2, 4), rng.randint(-3, 3)), trials=200)
```

## Difference arrays

Prefix sums make many *questions* cheap when the values stay the same. A difference array makes many *changes* cheap when the values are read only once, at the end. You recognize it by many updates of whole ranges ("add 3 to all positions from 1 to 4") followed by one look at the result.

### Add to a range that reaches the final position

Start with five zeros. The first update adds 3 to the indices 1 to 4, both included. The second adds −2 to the indices 0 to 1. The result is `[-2, 1, 3, 3, 3]`.

Carrying out each update takes as many steps as the range is long.

```python
def range_additions_slow(size, updates):
    values = [0] * size
    for left, right, amount in updates:
        for i in range(left, right + 1):
            values[i] += amount
    return values
```

With $u$ updates of long ranges this costs up to $O(un)$. Now imagine walking along the finished array from left to right and noting only how the value *changes*. The first update raises the level by 3 when we reach index 1, and lowers it again after index 4. Between these places it changes nothing. So write down two notes per update: `+amount` at the left end, and `-amount` just after the right end. The level at any place is the sum of all notes up to there.

```python
def range_additions(size, updates):
    # One more place, for updates that reach the last index.
    change = [0] * (size + 1)
    for left, right, amount in updates:
        change[left] += amount
        change[right + 1] -= amount

    values = []
    level = 0
    for i in range(size):
        level += change[i]
        values.append(level)
    return values
```

The two updates write these notes:

| update | note at the left end | note after the right end | `change` afterwards |
|---|---|---|---|
| add 3 to 1–4 | +3 at 1 | −3 at 5 | `[0, 3, 0, 0, 0, -3]` |
| add −2 to 0–1 | −2 at 0 | +2 at 2 | `[-2, 3, 2, 0, 0, -3]` |

The running sum then gives the values.

| `i` | `change[i]` | `level` | `values` |
|---|---|---|---|
| 0 | −2 | −2 | `[-2]` |
| 1 | 3 | 1 | `[-2, 1]` |
| 2 | 2 | 3 | `[-2, 1, 3]` |
| 3 | 0 | 3 | `[-2, 1, 3, 3]` |
| 4 | 0 | 3 | `[-2, 1, 3, 3, 3]` |

The note at index 5 lies behind the array and is never read. Without this additional place, the first update would need a special case or would stop the program with `IndexError`. The other common mistake is to write the second note at `right` instead of `right + 1`. The last element of each range then misses its update, and the result is `[-2, 3, 3, 3, 0]`.

Each update costs $O(1)$ and the final pass $O(n)$, together $O(u+n)$ time and $O(n)$ memory. If values must be read between the updates, the running sum is not available yet, and one uses a Fenwick tree (Chapter 124). To start from an array that is not zero, add the levels to it at the end.

**Car pooling.** The updates are often hidden in a story. A car with a number of free seats drives in one direction. Each trip has passengers who get in at one place and leave at another. Is the car ever too full? Passengers are on board from `start` up to but not including `end`, so here the second note stands at `end` itself.

```python
def car_pooling(trips, seats):
    last_stop = max((end for _, _, end in trips), default=0)
    change = [0] * (last_stop + 1)
    for passengers, start, end in trips:
        change[start] += passengers
        change[end] -= passengers
    on_board = 0
    for people in change:
        on_board += people
        if on_board > seats:
            return False
    return True
```

For the trips `(2, 1, 5)` and `(3, 3, 7)`, which mean passengers, start and end, the notes are +2 at 1, +3 at 3, −2 at 5 and −3 at 7. The number on board is 2 from place 1, 5 from place 3, and 3 from place 5. With 4 seats the answer is no, with 5 it is yes. If the places are far apart, for example times in seconds, sort only the notes instead of making a long array. This is called a sweep line (Chapter 113). The problem "corporate flight bookings", where each booking reserves seats on a range of flights, is `range_additions` under another name.

**Rectangles.** To add an amount to a rectangle in a matrix, make four notes: `+amount` at its upper left corner, `-amount` one column right of its upper right corner, `-amount` one row below its lower left corner, and `+amount` diagonally outside its lower right corner. A two-dimensional prefix sum then gives the values.

```python
def rectangle_additions(rows, columns, updates):
    change = [[0] * (columns + 1) for _ in range(rows + 1)]
    for top, left, bottom, right, amount in updates:
        change[top][left] += amount
        change[top][right + 1] -= amount
        change[bottom + 1][left] -= amount
        change[bottom + 1][right + 1] += amount
    # The value at (i, j) is the sum of all notes above and to the left.
    table = MatrixSums(change).table
    return [[table[i + 1][j + 1] for j in range(columns)] for i in range(rows)]


assert rectangle_additions(3, 3, [(0, 0, 1, 1, 5), (1, 1, 2, 2, 1)]) == [
    [5, 5, 0], [5, 6, 1], [0, 1, 1]]
```

```python
def update_case():
    size = rng.randint(1, 8)
    updates = []
    for _ in range(rng.randint(0, 5)):
        left, right = sorted(rng.choices(range(size), k=2))
        updates.append((left, right, rng.randint(-3, 3)))
    return size, updates


def pooling_slow(trips, seats):
    def on_board(place):
        return sum(p for p, start, end in trips if start <= place < end)
    return all(on_board(place) <= seats for place in range(20))


def trips_case():
    trips = []
    for _ in range(rng.randint(0, 4)):
        start, end = sorted(rng.sample(range(10), 2))
        trips.append((rng.randint(1, 4), start, end))
    return trips, rng.randint(4, 8)


assert range_additions(5, [(1, 4, 3), (0, 1, -2)]) == [-2, 1, 3, 3, 3]
assert range_additions(1, [(0, 0, 9)]) == [9]
assert range_additions(0, []) == []
assert not car_pooling([(2, 1, 5), (3, 3, 7)], 4)
assert car_pooling([(2, 1, 5), (3, 3, 7)], 5)
compare(range_additions, range_additions_slow, update_case)
compare(car_pooling, pooling_slow, trips_case)
```

## Kadane's algorithm and its family

This family asks for the *best* contiguous block, where "best" means the largest sum, product or profit, and where neither the length nor the sum is prescribed. The pattern is a question about one position: what is the best block that ends *exactly here*? If the answer for position `i - 1` helps to find the one for position `i`, a single pass is enough.

```python
# fragment
current = best = value of the first element alone
for each further element:
    current = the better of (element alone) and (previous block + element)
    best = the better of best and current
```

### Maximum Subarray

Find the largest sum of a nonempty block. For `[-2, 1, -3, 4, -1, 2, 1, -5, 4]` it is 6, from `[4, -1, 2, 1]`. Ask whether the empty block, with sum 0, is allowed. Here it is not, so for `[-3, -1]` the answer is −1.

The direct program calculates the sum of every block, with a running sum for each start.

```python
def max_subarray_slow(nums):
    best = nums[0]
    for start in range(len(nums)):
        total = 0
        for end in range(start, len(nums)):
            total += nums[end]
            best = max(best, total)
    return best
```

This is $O(n^2)$. Stand on the element 4 at index 3. All blocks that end here consist of the 4 and possibly something directly before it. Which of the parts before it are useful? The best block that ends at index 2 has the sum −2. Even this best one makes the result smaller than 4 alone. So we start anew at 4. On the next element, −1, the best block ending just before has the sum 4, and 4 − 1 = 3 is better than −1 alone. So we continue. For every position there are only these two choices.

```python
def max_subarray(nums):
    current = nums[0]
    best = nums[0]
    for value in nums[1:]:
        # Extend the best block that ends just before, or start here.
        current = max(value, current + value)
        best = max(best, current)
    return best
```

If the block itself is wanted, remember where the current block started, and copy its borders whenever it becomes the best one.

```python
def max_subarray_with_positions(nums):
    current = nums[0]
    start = 0
    best = nums[0]
    best_start = 0
    best_end = 0
    for i in range(1, len(nums)):
        if current < 0:
            # What came before can only make the sum smaller.
            current = nums[i]
            start = i
        else:
            current += nums[i]
        if current > best:
            best = current
            best_start = start
            best_end = i
    return best, best_start, best_end
```

The condition `current < 0` says the same as `nums[i] > current + nums[i]`. The table follows this second program. Before the loop, the block consists of the first element −2, and `best` is −2.

| `i` | `nums[i]` | sum before it | decision | `current` | block | `best` afterwards |
|---|---|---|---|---|---|---|
| 1 | 1 | −2 | start anew | 1 | 1 to 1 | 1 |
| 2 | −3 | 1 | extend | −2 | 1 to 2 | 1 |
| 3 | 4 | −2 | start anew | 4 | 3 to 3 | 4 |
| 4 | −1 | 4 | extend | 3 | 3 to 4 | 4 |
| 5 | 2 | 3 | extend | 5 | 3 to 5 | 5 |
| 6 | 1 | 5 | extend | 6 | 3 to 6 | 6 |
| 7 | −5 | 6 | extend | 1 | 3 to 7 | 6 |
| 8 | 4 | 1 | extend | 5 | 3 to 8 | 6 |

The result is `(6, 3, 6)`: the sum 6 from index 3 to index 6.

Look at the element −1 at index 4. It is negative, but the sum before it is 4, and with it still 3, which helps the elements that follow. *A negative element is no reason to start anew. A negative running sum is.*

Why is it right? Let $c_i$ be the largest sum of a block that ends exactly at index $i$. Such a block is either the element $a_i$ alone, or it consists of a block that ends at $i-1$ followed by $a_i$. In the second case the first part should be as large as possible, so it is $c_{i-1}$. Therefore

```math
c_i=\max(a_i,\ c_{i-1}+a_i),\qquad \text{answer}=\max_i c_i.
```

Every block ends somewhere, so the largest $c_i$ is the answer. This is dynamic programming with one state per position. Since only the previous state is needed, one variable replaces the whole table (Chapter 119). Chapter 108 proves the program with a loop invariant. The time is $O(n)$ and the extra memory $O(1)$.

The most frequent mistake is to start with `current = 0` and `best = 0`. Then the empty block is allowed by accident, and for `[-3, -1, -2]` the result is `0` instead of −1. Another one is to look for the best block that lies *within* the first `i` elements and to extend that one. If this block ended earlier, it does not touch element `i`, and extending it is impossible.

**Divide and conquer, briefly.** Interviewers sometimes ask for another solution. Cut the array in the middle. The best block lies in the left half, in the right half, or it crosses the middle. The best crossing block is the best sum going left from the middle plus the best sum going right. This takes $O(n\log n)$.

```python
def max_subarray_halves(nums):
    if len(nums) == 1:
        return nums[0]
    middle = len(nums) // 2
    best_to_left = max(itertools.accumulate(reversed(nums[:middle])))
    best_to_right = max(itertools.accumulate(nums[middle:]))
    crossing = best_to_left + best_to_right
    left_half = max_subarray_halves(nums[:middle])
    right_half = max_subarray_halves(nums[middle:])
    return max(left_half, right_half, crossing)
```

For `[4, -1, 2, 1]` the halves are `[4, -1]` and `[2, 1]`. Going left from the middle, the sums are −1 and 3, going right 2 and 3. The crossing block has 3 + 3 = 6, and the halves alone reach 4 and 3.

```python
def positions_are_right(nums):
    best, start, end = max_subarray_with_positions(nums)
    assert sum(nums[start:end + 1]) == best
    return best


some_numbers = lambda: (random_list(-5, 5, 10, shortest=1),)
assert max_subarray([-3, -1, -2]) == -1
assert max_subarray_with_positions([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == (6, 3, 6)
for function in (max_subarray, positions_are_right, max_subarray_halves):
    compare(function, max_subarray_slow, some_numbers)
```

### Best time to buy and sell once

The prices of a share on successive days are given. Buy on one day and sell on a later one. What is the largest profit? For `[7, 1, 5, 3, 6, 4]` it is 5: buy at 1 and sell at 6. If prices only fall, we do not trade, and the profit is 0. Ask whether this is allowed.

Trying all pairs of days is $O(n^2)$. If we sell today, the best day to buy was the one with the lowest price before today. That one number can be carried along.

```python
def max_profit(prices):
    lowest = math.inf
    best = 0
    for price in prices:
        best = max(best, price - lowest)
        lowest = min(lowest, price)
    return best
```

| `price` | `lowest` before today | profit if sold today | `best` afterwards |
|---|---|---|---|
| 7 | none | — | 0 |
| 1 | 7 | −6 | 0 |
| 5 | 1 | 4 | 4 |
| 3 | 1 | 2 | 4 |
| 6 | 1 | 5 | 5 |
| 4 | 1 | 3 | 5 |

In the first line there is no earlier price, so `lowest` is infinite and the difference is not a profit. The program is $O(n)$ with constant memory. A tempting wrong solution takes the difference between the largest and the smallest price. For `[7, 1, 5, 3, 6, 4]` this is 6, but the 7 comes before the 1, and one cannot sell before buying.

This is Kadane's algorithm in disguise. Count the days from 0. The profit from day 1 to day 4 is the sum of the daily changes between them. So the answer is the largest sum of a block in the list of changes `[-6, 4, -2, 3, -2]`, which is 4 − 2 + 3 = 5, or 0 for no trade.

**As many trades as you like.** If you may buy and sell repeatedly, holding one share at a time, collect every rise from one day to the next.

```python
def max_profit_many(prices):
    profit = 0
    for yesterday, today in zip(prices, prices[1:]):
        if today > yesterday:
            profit += today - yesterday
    return profit
```

For the same prices this gives 4 + 3 = 7: buy at 1, sell at 5, buy at 3, sell at 6. No plan can do better, because the profit of any trade is a sum of daily changes, and we take all positive ones and no negative one. Versions with at most two trades, a fee or a day of rest need dynamic programming (Chapter 119).

```python
def max_profit_slow(prices):
    pairs = itertools.combinations(prices, 2)
    return max((sell - buy for buy, sell in pairs), default=0)


def profit_from_changes(prices):
    changes = [b - a for a, b in zip(prices, prices[1:])]
    return max(0, max_subarray(changes)) if changes else 0


assert max_profit([]) == 0
assert max_profit([5, 4, 3]) == 0
assert max_profit_many([7, 1, 5, 3, 6, 4]) == 7
compare(max_profit, lambda p: max(0, max_profit_slow(p)),
        lambda: (random_list(1, 9, 9),))
compare(profit_from_changes, max_profit, lambda: (random_list(1, 9, 9),))
```

### Maximum Circular Subarray

The array is now a ring: after the last element comes the first one again. Find the largest sum of a nonempty block in which no element is used twice. For `[5, -3, 5]` the answer is 10: the last 5 and the first 5 are neighbours in the ring.

The direct solution writes the array twice in a row and tries all blocks of up to $n$ elements, which costs $O(n^2)$. The better idea looks at what is *left out*. There are two kinds of blocks. The first does not cross the end, and Kadane's algorithm finds the best one, here 5 − 3 + 5 = 7. The second crosses the end. The elements that it leaves out then form an ordinary block in the middle. The sum of the block is the total minus the sum of the part left out, so this part should be as *small* as possible. Here it is `[-3]`, and 7 − (−3) = 10.

The smallest sum of a block is found by Kadane's algorithm with `min` instead of `max`.

```python
def max_circular(nums):
    total = 0
    largest_here = 0
    smallest_here = 0
    best = nums[0]
    smallest = nums[0]
    for value in nums:
        total += value
        largest_here = max(value, largest_here + value)
        best = max(best, largest_here)
        smallest_here = min(value, smallest_here + value)
        smallest = min(smallest, smallest_here)
    if best < 0:
        # All values are negative; the wrapped block would be empty.
        return best
    return max(best, total - smallest)
```

| `value` | `total` | `largest_here` | `best` | `smallest_here` | `smallest` afterwards |
|---|---|---|---|---|---|
| 5 | 5 | 5 | 5 | 5 | 5 |
| −3 | 2 | 2 | 5 | −3 | −3 |
| 5 | 7 | 7 | 7 | 2 | −3 |

At the end, `best` is 7 and `total - smallest` is 7 + 3 = 10.

The special case matters. If all values are negative, the block with the smallest sum is the whole array. Leaving everything out gives an empty block with sum 0, which is not allowed. For `[-3, -1, -2]`, a program without this test returns `0` instead of −1. In all other cases, some element is 0 or larger. If the smallest block should then be the whole array, `total - smallest` is 0 and `best` is at least 0 as well, so nothing goes wrong. The time is $O(n)$ and the extra memory $O(1)$.

```python
def max_circular_slow(nums):
    n = len(nums)
    ring = nums + nums
    return max(sum(ring[start:start + length])
               for start in range(n) for length in range(1, n + 1))


assert max_circular([-3, -1, -2]) == -1
assert max_circular([4]) == 4
compare(max_circular, max_circular_slow, some_numbers)
```

### Maximum Product Subarray

Find the largest *product* of a nonempty block. For `[2, 3, -2, 4, -1]` the answer is 48, the product of all five numbers.

The program for sums does not carry over directly. Keep the largest product that ends at each position. After 2, 3 and −2 it is −2, and the block with product −12 seems worthless. But two steps later comes −1, and a negative number far below 0 becomes a large positive one. So we must also keep the *smallest* product that ends here.

A new element gives three candidates: the element alone, the element times the old largest product, and the element times the old smallest product. The new largest and the new smallest product are among them.

```python
def max_product(nums):
    largest = nums[0]
    smallest = nums[0]
    best = nums[0]
    for value in nums[1:]:
        candidates = (value, largest * value, smallest * value)
        largest = max(candidates)
        smallest = min(candidates)
        best = max(best, largest)
    return best
```

| `value` | candidates | `largest` | `smallest` | `best` afterwards |
|---|---|---|---|---|
| 3 | 3, 6, 6 | 6 | 3 | 6 |
| −2 | −2, −12, −6 | −2 | −12 | 6 |
| 4 | 4, −8, −48 | 4 | −48 | 6 |
| −1 | −1, −4, 48 | 48 | −4 | 48 |

Why are these three candidates enough? A block that ends here is the element alone or the element behind a block that ended one place earlier. If the element is positive, the largest product comes from the largest earlier one and the smallest from the smallest. If it is negative, the two change places. If it is 0, all products are 0, and the next element starts anew. The time is $O(n)$ and the extra memory $O(1)$.

The candidates must be calculated *before* `largest` is changed. A popular wrong version updates `largest` first and then uses the new value for `smallest`. For `[-3, -3, -3]` the wrong program returns `81`, while the right answer is `9`. The other mistake is to keep only the maximum; in the example this gives `6` instead of 48.

```python
def max_product_slow(nums):
    return max(math.prod(block) for block in blocks(nums))


assert max_product([-2]) == -2
assert max_product([-2, 0, -1]) == 0
compare(max_product, max_product_slow,
        lambda: (random_list(-3, 3, 8, shortest=1),))
```

### Maximum-Sum Rectangle

Find the rectangle with the largest sum in a matrix that also contains negative numbers. For the rows `[2, -5]` and `[3, 1]` the answer is 5, the left column.

Trying all rectangles with the table of two-dimensional prefix sums takes $O(m^2n^2)$ time. The better way is the same as in Counting submatrices with sum k. Fix the top and the bottom row and add the entries of each column between them. A rectangle with these two rows is a block of the column sums, and Kadane's algorithm finds the best one.

```python
def max_sum_rectangle(matrix):
    columns = len(matrix[0])
    best = matrix[0][0]
    for top in range(len(matrix)):
        column_sums = [0] * columns
        for bottom in range(top, len(matrix)):
            for j in range(columns):
                column_sums[j] += matrix[bottom][j]
            best = max(best, max_subarray(column_sums))
    return best
```

| `top` | `bottom` | `column_sums` | best block | `best` afterwards |
|---|---|---|---|---|
| 0 | 0 | `[2, -5]` | 2 | 2 |
| 0 | 1 | `[5, -4]` | 5 | 5 |
| 1 | 1 | `[3, 1]` | 4 | 5 |

There are about $m^2/2$ pairs of rows. Updating the column sums costs $O(n)$, and so does Kadane's algorithm. The total is $O(m^2n)$, or $O(n^3)$ for a square matrix. Every rectangle has one top and one bottom row, so none is forgotten. The mistake to avoid is to reset `column_sums` inside the inner loop, which would examine only rectangles with a single row. The theory section says what is known about faster methods.

```python
assert max_sum_rectangle([[2, -5], [3, 1]]) == 5
assert max_sum_rectangle([[-3]]) == -3
compare(max_sum_rectangle, lambda m: max(rectangle_sums(m)),
        lambda: (random_matrix(-5, 5, 4),), trials=200)
```

## Using the array as its own storage

When a problem asks for $O(1)$ extra memory, the array itself must store the information. There are three ways to do this. Elements can be exchanged until each stands in its place. The sign of an element can carry one additional bit. Or a part of the array that is known to have a simple form, such as "in decreasing order", needs no storage at all. Always ask first whether the input may be changed.

### Rotate an array

Move every element `k` places to the right; what falls off at the end comes back at the front. `[1, 2, 3, 4, 5]` with `k = 2` becomes `[4, 5, 1, 2, 3]`. The number `k` may be larger than the length. After $n$ rotations by one place the array is the same again, so only `k % n` matters.

With a second array this is one line, and it needs $O(n)$ memory.

```python
def rotate_copy(nums, k):
    if not nums:
        return []
    k %= len(nums)
    return nums[len(nums) - k:] + nums[:len(nums) - k]
```

Moving everything by one place, `k` times, needs no memory but $O(nk)$ time. Look at the goal in the example. The last two elements, 4 and 5, come to the front, and the first three move behind them. If we reverse the whole array, we get `[5, 4, 3, 2, 1]`. Both groups are now where they belong, but each is in the wrong order. So reverse each group separately.

```python
def reverse_part(nums, left, right):
    while left < right:
        nums[left], nums[right] = nums[right], nums[left]
        left += 1
        right -= 1


def rotate(nums, k):
    n = len(nums)
    if n == 0:
        return nums
    k %= n
    reverse_part(nums, 0, n - 1)
    reverse_part(nums, 0, k - 1)
    reverse_part(nums, k, n - 1)
    return nums
```

| about to do | `nums` before it |
|---|---|
| reverse everything | `[1, 2, 3, 4, 5]` |
| reverse the first `k = 2` | `[5, 4, 3, 2, 1]` |
| reverse the rest | `[4, 5, 3, 2, 1]` |
| return | `[4, 5, 1, 2, 3]` |

Why is it right in general? The array consists of a front part $A$ and a back part $B$ with $k$ elements. Reversing everything gives $B$ backwards, then $A$ backwards. Reversing each part again gives $B$, then $A$. Each element is moved twice, so the time is $O(n)$, and only two positions are stored.

Without `k %= n`, a large `k` leads outside the array: for `k = 7` the program stops with `IndexError`. For a rotation to the *left* by `k`, use `rotate(nums, n - k % n)`, or do the same three reversals with the parts of length `n - k` and `k`.

```python
assert rotate([], 3) == []
assert rotate([1, 2, 3, 4, 5], 7) == [4, 5, 1, 2, 3]
compare(rotate, rotate_copy, lambda: (random_list(0, 9, 8), rng.randint(0, 20)))
```

### Majority Element

One value occurs in more than half of the positions. Find it. For `[2, 2, 1, 1, 1, 2, 2]` it is 2, which occurs four times in seven positions. Ask whether such a value is guaranteed to exist.

Counting with a dictionary takes $O(n)$ time and $O(n)$ memory, and is the natural first answer.

```python
def majority_counting(nums):
    count = Counter(nums)
    for value, times in count.items():
        if 2 * times > len(nums):
            return value
    return None
```

Constant memory is possible with an idea by Boyer and Moore. Imagine that two *different* values always cancel each other and leave together. The majority value has more copies than all other values together. Even if every other element cancels one of its copies, at least one copy remains. So we only need one candidate and the number of its copies that are not yet cancelled.

```python
def majority_vote(nums):
    candidate = None
    count = 0
    for value in nums:
        if count == 0:
            candidate = value
            count = 1
        elif value == candidate:
            count += 1
        else:
            count -= 1
    return candidate
```

| `value` | `candidate` and `count` before | decision | afterwards |
|---|---|---|---|
| 2 | none, 0 | new candidate | 2, 1 |
| 2 | 2, 1 | same: +1 | 2, 2 |
| 1 | 2, 2 | different: −1 | 2, 1 |
| 1 | 2, 1 | different: −1 | 2, 0 |
| 1 | 2, 0 | new candidate | 1, 1 |
| 2 | 1, 1 | different: −1 | 1, 0 |
| 2 | 1, 0 | new candidate | 2, 1 |

After four elements, two copies of 2 have cancelled two copies of 1, and nothing is left. The next element becomes the new candidate. In the end the candidate is 2. The theory section contains the complete proof.

The vote only says who *could* be the majority. For `[1, 2, 3]` it returns 3, which occurs once. If a majority is not guaranteed, count the candidate in a second pass.

```python
def majority_checked(nums):
    candidate = majority_vote(nums)
    if nums and 2 * nums.count(candidate) > len(nums):
        return candidate
    return None
```

Both passes take $O(n)$ time and constant memory. The usual mistakes are to omit this check, and to continue with the old candidate when `count` is 0. The latter happens if the comparison with the candidate stands before the test for 0.

**All values that occur more than n/k times.** For `k = 3` there can be two such values, and in general at most `k - 1`. So keep up to `k - 1` candidates with counters. If a new value has no counter and no counter is free, it cancels one copy of *each* candidate. This is the summary of Misra and Gries.

```python
def misra_gries(stream, k):
    counters = {}
    for value in stream:
        if value in counters:
            counters[value] += 1
        elif len(counters) < k - 1:
            counters[value] = 1
        else:
            # The new value cancels one copy of every candidate.
            for key in list(counters):
                counters[key] -= 1
                if counters[key] == 0:
                    del counters[key]
    return counters


def frequent_values(nums, k):
    candidates = misra_gries(nums, k)
    return [v for v in candidates if nums.count(v) * k > len(nums)]
```

Follow the stream `a b a c a d b a` with `k = 3`, so with two counters.

| `value` | counters before | what happens |
|---|---|---|
| a | none | new counter with 1 |
| b | a: 1 | new counter with 1 |
| a | a: 1, b: 1 | has a counter: +1 |
| c | a: 2, b: 1 | no counter is free: −1 for both |
| a | a: 1 | has a counter: +1 |
| d | a: 2 | new counter with 1 |
| b | a: 2, d: 1 | no counter is free: −1 for both |
| a | a: 1 | has a counter: +1 |
| end | a: 2 | — |

The value `a` occurs 4 times in 8 elements, which is more than 8/3, and it has survived. Its counter says 2, so the counters are too low, but nobody with more than n/k copies is lost. A second pass confirms the candidates. The method needs memory only for `k - 1` counters, however long the stream is, and is used to find the most frequent items of data streams (Chapter 127). The loop over `list(counters)` is necessary, because Python does not allow deleting from a dictionary while going through it.

```python
def frequent_slow(nums, k):
    return sorted(v for v, times in Counter(nums).items() if times * k > len(nums))


assert majority_checked([]) is None
assert majority_checked([1, 2, 3]) is None
assert majority_checked([7]) == 7
compare(majority_checked, majority_counting, lambda: (random_list(0, 2, 9),))
compare(lambda a, k: sorted(frequent_values(a, k)), frequent_slow,
        lambda: (random_list(0, 4, 12), rng.randint(2, 5)))
```

### First Missing Positive

Find the smallest positive integer that does *not* occur in an unsorted array. For `[3, 4, -1, 1, 1]` the answer is 2. The task asks for $O(n)$ time and $O(1)$ extra memory, and the array may be changed.

With a set the problem is easy: ask for 1, 2, 3 and so on until one is missing.

```python
def first_missing_positive_set(nums):
    present = set(nums)
    candidate = 1
    while candidate in present:
        candidate += 1
    return candidate
```

This takes $O(n)$ expected time, but also $O(n)$ memory. How large can the answer be? With $n$ elements, the numbers 1 to $n$ can at best all be present, and then the answer is $n+1$. Otherwise one of 1 to $n$ is missing. So values that are 0, negative or larger than $n$ do not matter, and the interesting values are exactly as many as the positions of the array. The array can be its own set, if every value `v` between 1 and $n$ is brought to its **home**, the index `v - 1`. This technique is called **cyclic placement** or cycle sort.

```python
def first_missing_positive(nums):
    n = len(nums)
    for i in range(n):
        while 1 <= nums[i] <= n and nums[nums[i] - 1] != nums[i]:
            home = nums[i] - 1
            nums[i], nums[home] = nums[home], nums[i]
    for i in range(n):
        if nums[i] != i + 1:
            return i + 1
    return n + 1
```

| `i` | `nums` before | `nums[i]` | what happens | `nums` afterwards |
|---|---|---|---|---|
| 0 | `[3, 4, -1, 1, 1]` | 3 | home is index 2, which holds −1: exchange | `[-1, 4, 3, 1, 1]` |
| 1 | `[-1, 4, 3, 1, 1]` | 4 | home is index 3, which holds 1: exchange | `[-1, 1, 3, 4, 1]` |
| 1 | `[-1, 1, 3, 4, 1]` | 1 | home is index 0, which holds −1: exchange | `[1, -1, 3, 4, 1]` |

After the first loop the array is `[1, -1, 3, 4, 1]`. The second loop looks for the first index that does not hold its value. Index 1 holds −1 and not 2, so the answer is 2.

**Why it is right.** The loop leaves an index only if the value there has no home in the array, is at home, or finds another copy of itself at home. So when the first loop is over, the home of every value between 1 and $n$ that occurs in the array holds this value. If index `i` does not hold `i + 1`, this number occurs nowhere.

**Why it is fast.** The two nested loops look like $O(n^2)$. But every exchange puts at least one value into its home, and a value at home is never moved again, because an exchange only happens if the home holds a *different* value. There are $n$ homes, so there are at most $n$ exchanges in the whole run, and the time is $O(n)$.

Three mistakes are typical. With `if` instead of `while`, the value that has just arrived at index `i` is not looked at; for `[3, 4, -1, 1]` the wrong program returns `1` instead of 2. Without the test for an equal value at the home, two copies of the same number are exchanged with each other forever: for `[1, 1]` the program does not end. The third one is special to Python. In the line

```python
# fragment
nums[i], nums[nums[i] - 1] = nums[nums[i] - 1], nums[i]
```

the left side is processed from left to right. First `nums[i]` gets its new value, and only then `nums[i] - 1` is calculated, now with the *new* value. The exchange goes to the wrong place, and even for `[2, 1]` the program does not end. Calculate `home` first.

**Missing and repeated values.** If all values lie between 1 and $n$, the same first loop shows which values are missing and which are repeated: at an index with the wrong value, the index names a missing number and the value is a repeated one.

```python
def missing_and_repeated(nums):
    for i in range(len(nums)):
        while nums[nums[i] - 1] != nums[i]:
            home = nums[i] - 1
            nums[i], nums[home] = nums[home], nums[i]
    missing = []
    repeated = set()
    for i, value in enumerate(nums):
        if value != i + 1:
            missing.append(i + 1)
            repeated.add(value)
    return missing, sorted(repeated)
```

For `[3, 1, 3, 1]`, the first loop produces `[1, 3, 3, 1]`. The indices 1 and 3 hold wrong values. So 2 and 4 are missing, and 3 and 1, the values found there, are repeated.

```python
def missing_and_repeated_slow(nums):
    count = Counter(nums)
    missing = [v for v in range(1, len(nums) + 1) if count[v] == 0]
    return missing, sorted(v for v in count if count[v] > 1)


def values_in_range():
    n = rng.randint(0, 8)
    return ([rng.randint(1, n) for _ in range(n)],)


assert first_missing_positive([]) == 1
assert first_missing_positive([1, 1]) == 2
assert first_missing_positive([1, 2, 3]) == 4
assert missing_and_repeated([3, 1, 3, 1]) == ([2, 4], [1, 3])
compare(first_missing_positive, first_missing_positive_set,
        lambda: (random_list(-2, 8, 8),))
compare(missing_and_repeated, missing_and_repeated_slow, values_in_range)
```

### Find repeated values by sign marking

An array of length $n$ contains only values from 1 to $n$. Return the values that occur more than once, in $O(n)$ time and without a set. For `[2, 3, 2, 1]` this is `[2]`.

A set would store one bit for every value: seen or not seen. There are $n$ values and $n$ positions, and the *sign* of each element is a free bit, because all elements are positive. To mark that `v` has been seen, make the element at index `v - 1` negative. The number itself is not lost, since its absolute value remains.

```python
def find_repeated(nums):
    repeated = []
    for i in range(len(nums)):
        # The element may have been marked, so take its absolute value.
        value = abs(nums[i])
        if nums[value - 1] < 0:
            repeated.append(value)
        else:
            nums[value - 1] = -nums[value - 1]
    for i in range(len(nums)):
        nums[i] = abs(nums[i])
    return sorted(set(repeated))
```

| `i` | `nums` before | `value` | sign at index `value - 1` | what happens | `nums` afterwards |
|---|---|---|---|---|---|
| 0 | `[2, 3, 2, 1]` | 2 | positive | mark index 1 | `[2, -3, 2, 1]` |
| 1 | `[2, -3, 2, 1]` | 3 | positive | mark index 2 | `[2, -3, -2, 1]` |
| 2 | `[2, -3, -2, 1]` | 2 | negative | 2 is repeated | `[2, -3, -2, 1]` |
| 3 | `[2, -3, -2, 1]` | 1 | positive | mark index 0 | `[-2, -3, -2, 1]` |

The second loop restores the array. The time is $O(n)$, and besides the output nothing is stored. The absolute value in the first line of the loop is necessary. Without it, for `[2, 2]` the first step makes the second element −2, the second step calculates the index −2 − 1 = −3 from it, and the program stops with `IndexError`.

The method needs values that fit the indices and are not 0. Cyclic placement needs the same. Sign marking keeps every element at its place, which is an advantage if the order must be preserved.

```python
assert find_repeated([]) == []
assert find_repeated([2, 3, 2, 1]) == [2]
compare(find_repeated, lambda a: missing_and_repeated_slow(a)[1], values_in_range)
```

### Next Permutation

The arrangements of some numbers can be listed in dictionary order: for 1, 2, 3 this is 123, 132, 213, 231, 312, 321. Change a given arrangement in place into the next one. After the last arrangement comes the first one again. For `[1, 3, 5, 4, 2]` the next one is `[1, 4, 2, 3, 5]`.

One could list all arrangements and look up the given one. With $n$ numbers there are up to $n!$ of them, so this works only for tests.

```python
def next_permutation_slow(nums):
    arrangements = sorted(set(itertools.permutations(nums)))
    position = arrangements.index(tuple(nums))
    return list(arrangements[(position + 1) % len(arrangements)])
```

Think of an odometer, or of counting. To get the next larger number, change a digit as far to the right as possible, and increase it as little as possible. In `[1, 3, 5, 4, 2]`, look at the end. The part `[5, 4, 2]` is in decreasing order. No rearrangement of these three numbers is larger, so the change must happen further left. The number before this part is 3. It must be replaced by something larger from the part behind it, but as small as possible: by the 4. This gives `[1, 4, 5, 3, 2]`. The numbers behind the 4 should now be as small as possible, that is, in increasing order. They are in decreasing order, so it is enough to reverse them.

```python
def next_permutation(nums):
    # 1. Find the last place where a number is smaller than its neighbour.
    pivot = len(nums) - 2
    while pivot >= 0 and nums[pivot] >= nums[pivot + 1]:
        pivot -= 1

    if pivot >= 0:
        # 2. Find the last number that is larger than the pivot.
        larger = len(nums) - 1
        while nums[larger] <= nums[pivot]:
            larger -= 1
        nums[pivot], nums[larger] = nums[larger], nums[pivot]

    # 3. The part behind the pivot is in decreasing order: reverse it.
    reverse_part(nums, pivot + 1, len(nums) - 1)
    return nums
```

| about to do | `pivot` | `larger` | `nums` |
|---|---|---|---|
| 4 against 2: not smaller, go left | 3 (4) | — | `[1, 3, 5, 4, 2]` |
| 5 against 4: not smaller, go left | 2 (5) | — | `[1, 3, 5, 4, 2]` |
| 3 against 5: smaller, stop | 1 (3) | — | `[1, 3, 5, 4, 2]` |
| 2 against 3: not larger, go left | 1 (3) | 4 (2) | `[1, 3, 5, 4, 2]` |
| 4 against 3: larger, stop and exchange | 1 (3) | 3 (4) | `[1, 3, 5, 4, 2]` |
| reverse from index 2 | 1 | 3 | `[1, 4, 5, 3, 2]` |
| return | — | — | `[1, 4, 2, 3, 5]` |

If there is no such place, the whole array is in decreasing order. It is the last arrangement, `pivot` ends at −1, step 2 is skipped, and step 3 reverses everything, which gives the first arrangement.

Why is the *last* number larger than the pivot the smallest one that is larger? Because the part behind the pivot is in decreasing order: going from right to left, the numbers grow, and the first one above the pivot is the smallest above it. Why is the part still in decreasing order after the exchange? The pivot takes the place of the 4. Its new right neighbour is at most as large as the pivot, because we stopped at the last larger number, and its left neighbour is at least as large as the 4. The time is $O(n)$ and the extra memory $O(1)$.

The equality signs matter for repeated values. With `>` instead of `>=` in step 1, the search stops at two equal neighbours. For `[2, 1, 1]` the wrong program returns `[1, 2, 1]` instead of `[1, 1, 2]`. Without step 3, `[1, 3, 2]` becomes `[2, 3, 1]`, and the arrangement `[2, 1, 3]` is skipped.

**The previous arrangement.** Exchange every "smaller" for "larger": find the last place where a number is *larger* than its right neighbour, exchange it with the last number that is *smaller*, and reverse the rest.

```python
def previous_permutation(nums):
    pivot = len(nums) - 2
    while pivot >= 0 and nums[pivot] <= nums[pivot + 1]:
        pivot -= 1
    if pivot >= 0:
        smaller = len(nums) - 1
        while nums[smaller] >= nums[pivot]:
            smaller -= 1
        nums[pivot], nums[smaller] = nums[smaller], nums[pivot]
    reverse_part(nums, pivot + 1, len(nums) - 1)
    return nums


assert next_permutation([]) == []
assert next_permutation([3, 2, 1]) == [1, 2, 3]
assert next_permutation([1, 1, 5]) == [1, 5, 1]
compare(next_permutation, next_permutation_slow,
        lambda: (random_list(0, 4, 6),), trials=200)
compare(lambda a: previous_permutation(next_permutation(a)), lambda a: a,
        lambda: (random_list(0, 4, 6),))
```

## Matrices

A matrix is a list of rows. The entry in row `i` and column `j` is `matrix[i][j]`, and both numbers start at 0. Matrix problems use the same ideas as arrays, but there are two more sources of errors: the borders, and the mix-up of rows and columns. Always try a matrix with one row and one with one column. For most of this section we use

```text
  1   2   3
  4   5   6
  7   8   9
```

### Spiral order

Read the entries of a matrix in a spiral: along the top row, down the right column, back along the bottom row, up the left column, and then the same for the inner part. For the matrix above the result is `[1, 2, 3, 6, 9, 8, 7, 4, 5]`.

A direct way is to imitate a walker who goes straight on until the next cell is outside or already visited, and then turns right. It works, but it must remember all visited cells.

```python
def spiral_walk(matrix):
    if not matrix or not matrix[0]:
        return []
    rows = len(matrix)
    columns = len(matrix[0])
    visited = set()
    result = []
    i, j = 0, 0
    step_i, step_j = 0, 1
    for _ in range(rows * columns):
        result.append(matrix[i][j])
        visited.add((i, j))
        next_cell = (i + step_i, j + step_j)
        inside = 0 <= next_cell[0] < rows and 0 <= next_cell[1] < columns
        if not inside or next_cell in visited:
            # Turn right: (0, 1) -> (1, 0) -> (0, -1) -> (-1, 0).
            step_i, step_j = step_j, -step_i
        i += step_i
        j += step_j
    return result
```

After each side, the cells that remain to be read form a rectangle. Four numbers describe it: its first and last row and its first and last column. After reading a side, move its border inwards.

```python
def spiral(matrix):
    result = []
    if not matrix:
        return result
    top = 0
    bottom = len(matrix) - 1
    left = 0
    right = len(matrix[0]) - 1
    while top <= bottom and left <= right:
        for j in range(left, right + 1):
            result.append(matrix[top][j])
        top += 1
        for i in range(top, bottom + 1):
            result.append(matrix[i][right])
        right -= 1
        # The two steps above may have used up all rows or all columns.
        if top <= bottom:
            for j in range(right, left - 1, -1):
                result.append(matrix[bottom][j])
            bottom -= 1
        if left <= right:
            for i in range(bottom, top - 1, -1):
                result.append(matrix[i][left])
            left += 1
    return result
```

| side | entries read | still to read afterwards |
|---|---|---|
| top row | 1, 2, 3 | rows 1–2, columns 0–2 |
| right column | 6, 9 | rows 1–2, columns 0–1 |
| bottom row, backwards | 8, 7 | rows 1–1, columns 0–1 |
| left column, upwards | 4 | rows 1–1, columns 1–1 |
| top row | 5 | top 2, bottom 1, left 1, right 1: nothing left |
| right column | nothing | top 2, bottom 1, left 1, right 0: nothing left |

The second round of the loop reads the single cell in the middle with its first step. After that, `top` is 2 and `bottom` is 1, so nothing else may be read.

The two `if` lines are the point that interviewers check. For the matrix `[[1, 2, 3]]` with one row, the top row is read, and `top` becomes 1. Without the first `if`, the same row would be read again backwards, and the result would be `[1, 2, 3, 2, 1]`. Without the second one, a matrix with one column, such as `[[1], [2], [3]]`, gives `[1, 2, 3, 2]`. Every entry is read once, so the time is $O(mn)$, and besides the output only four numbers are stored.

To *fill* a matrix with 1, 2, 3, … in spiral order, use the same borders and write instead of reading.

```python
def fill_spiral(n):
    positions = [[(i, j) for j in range(n)] for i in range(n)]
    matrix = [[0] * n for _ in range(n)]
    for number, (i, j) in enumerate(spiral(positions), start=1):
        matrix[i][j] = number
    return matrix


assert fill_spiral(3) == [[1, 2, 3], [8, 9, 4], [7, 6, 5]]
```

This version reuses `spiral` on a matrix that contains the positions themselves, which avoids writing the borders a second time.

```python
def numbered_matrix():
    rows = rng.randint(1, 5)
    columns = rng.randint(1, 5)
    return ([[i * columns + j for j in range(columns)] for i in range(rows)],)


assert spiral([]) == []
assert spiral([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
compare(spiral, spiral_walk, numbered_matrix)
```

### Rotate a square matrix by 90 degrees

Rotate a matrix with equally many rows and columns clockwise, in place. The first row becomes the last column:

```text
1 2 3              7 4 1
4 5 6      ->      8 5 2
7 8 9              9 6 3
```

With a second matrix, one line per entry is enough. Row `i` becomes the column that is the `i`-th from the right, so the entry at row `i` and column `j` moves to row `j` and column `n - 1 - i`.

```python
def rotate_matrix_copy(matrix):
    n = len(matrix)
    result = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            result[j][n - 1 - i] = matrix[i][j]
    return result
```

In place, this would overwrite entries that are still needed. But the movement can be divided into two simple ones, each of which only exchanges pairs. First exchange rows and columns, so that the entry at (`i`, `j`) goes to (`j`, `i`). This is called the **transpose**. Then reverse each row, which moves column `i` to column `n - 1 - i`. Together the entry goes from (`i`, `j`) to (`j`, `n - 1 - i`), which is what we want.

```python
def rotate_matrix(matrix):
    n = len(matrix)
    for i in range(n):
        # Only entries to the right of the diagonal, or each pair
        # would be exchanged twice.
        for j in range(i + 1, n):
            matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]
    for row in matrix:
        reverse_part(row, 0, n - 1)
    return matrix
```

For the example, each exchange and each reversal is one line:

| about to do | `matrix` before it |
|---|---|
| exchange 2 and 4 | `[[1, 2, 3], [4, 5, 6], [7, 8, 9]]` |
| exchange 3 and 7 | `[[1, 4, 3], [2, 5, 6], [7, 8, 9]]` |
| exchange 6 and 8 | `[[1, 4, 7], [2, 5, 6], [3, 8, 9]]` |
| reverse row `[1, 4, 7]` | `[[1, 4, 7], [2, 5, 8], [3, 6, 9]]` |
| reverse row `[2, 5, 8]` | `[[7, 4, 1], [2, 5, 8], [3, 6, 9]]` |
| reverse row `[3, 6, 9]` | `[[7, 4, 1], [8, 5, 2], [3, 6, 9]]` |
| return | `[[7, 4, 1], [8, 5, 2], [9, 6, 3]]` |

If the inner loop starts at 0, each pair is exchanged twice, and the transpose has no effect. Only the reversal remains, and the result is `[[3, 2, 1], [6, 5, 4], [9, 8, 7]]`. The time is $O(n^2)$, which is linear in the number of entries, and the extra memory is $O(1)$. For a rotation to the left, reverse each row *first* and transpose afterwards. For half a turn, reverse the order of the rows and each row. A matrix that is not square changes its shape and needs a new one.

```python
def rotate_matrix_left(matrix):
    n = len(matrix)
    for row in matrix:
        reverse_part(row, 0, n - 1)
    for i in range(n):
        for j in range(i + 1, n):
            matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]
    return matrix


def random_square(low, high, largest):
    n = rng.randint(1, largest)
    return [[rng.randint(low, high) for _ in range(n)] for _ in range(n)]


assert rotate_matrix([[1, 2], [3, 4]]) == [[3, 1], [4, 2]]
compare(rotate_matrix, rotate_matrix_copy, lambda: (random_square(0, 9, 5),))
compare(lambda m: rotate_matrix_left(rotate_matrix(m)), lambda m: m,
        lambda: (random_square(0, 9, 5),))
```

### Set Matrix Zeroes

If an entry is 0, its whole row and column must become 0. Do this in place. For the rows `[1, 0, 1]` and `[1, 1, 1]`, the result is `[0, 0, 0]` and `[1, 0, 1]`.

Clearing a row and a column as soon as a zero is found is wrong. The new zeros look like original ones, and the next step clears their rows and columns too. The example would become entirely 0. So first look for all zeros, and only then write. Two sets are enough to remember what must be cleared.

```python
def set_zeroes_with_sets(matrix):
    zero_rows = set()
    zero_columns = set()
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if value == 0:
                zero_rows.add(i)
                zero_columns.add(j)
    for i, row in enumerate(matrix):
        for j in range(len(row)):
            if i in zero_rows or j in zero_columns:
                row[j] = 0
    return matrix
```

This takes $O(mn)$ time and $O(m+n)$ extra memory, and it is a good answer. To get rid of the sets, note that they store one bit for each row and one for each column. The first *column* has one cell for each row, and the first *row* has one cell for each column. Use them as the memory: for a zero at (`i`, `j`), write 0 into `matrix[i][0]` and `matrix[0][j]`. Nothing is lost, because both cells must become 0 anyway.

One question remains: must the first row and the first column themselves be cleared? The marks would hide the answer. So look before writing any mark, and keep the answers in two variables.

```python
def set_zeroes(matrix):
    rows = len(matrix)
    columns = len(matrix[0])
    first_row_has_zero = 0 in matrix[0]
    first_column_has_zero = any(row[0] == 0 for row in matrix)

    # Write the marks into the first row and the first column.
    for i in range(1, rows):
        for j in range(1, columns):
            if matrix[i][j] == 0:
                matrix[i][0] = 0
                matrix[0][j] = 0

    # Read the marks and clear the inner part.
    for i in range(1, rows):
        for j in range(1, columns):
            if matrix[i][0] == 0 or matrix[0][j] == 0:
                matrix[i][j] = 0

    # Only now may the marks themselves be overwritten.
    if first_row_has_zero:
        for j in range(columns):
            matrix[0][j] = 0
    if first_column_has_zero:
        for i in range(rows):
            matrix[i][0] = 0
    return matrix
```

Follow the matrix with the rows `[1, 2, 0, 4]`, `[3, 4, 5, 6]`, `[6, 0, 7, 8]`. It has one zero in the first row and one inside.

| about to do | `matrix` before it |
|---|---|
| mark row 2 and column 1 because of the 0 at (2, 1) | `[[1, 2, 0, 4], [3, 4, 5, 6], [6, 0, 7, 8]]` |
| clear (1, 1), because column 1 is marked | `[[1, 0, 0, 4], [3, 4, 5, 6], [0, 0, 7, 8]]` |
| clear (1, 2), because column 2 is marked | `[[1, 0, 0, 4], [3, 0, 5, 6], [0, 0, 7, 8]]` |
| clear (2, 1), because row 2 is marked and column 1 is marked | `[[1, 0, 0, 4], [3, 0, 0, 6], [0, 0, 7, 8]]` |
| clear (2, 2), because row 2 is marked and column 2 is marked | `[[1, 0, 0, 4], [3, 0, 0, 6], [0, 0, 7, 8]]` |
| clear (2, 3), because row 2 is marked | `[[1, 0, 0, 4], [3, 0, 0, 6], [0, 0, 0, 8]]` |
| clear the first row (it had a zero at the start) | `[[1, 0, 0, 4], [3, 0, 0, 6], [0, 0, 0, 0]]` |
| return | `[[0, 0, 0, 0], [3, 0, 0, 6], [0, 0, 0, 0]]` |

The mark at the bottom left clears the last row, and the mark in the first row clears the second column. The original 0 in the first row works as a mark too and clears the third column. At last the first row is cleared because of the variable.

The order of the last steps is essential. If the first row is cleared *before* the marks are read, all its cells look like marks, and every column is cleared. For the example the wrong program returns `[[0, 0, 0, 0], [3, 0, 0, 0], [0, 0, 0, 0]]`. The 6 at the end of the second row is lost, although neither its row nor its column contained a zero.

```python
assert set_zeroes([[1, 0, 1], [1, 1, 1]]) == [[0, 0, 0], [1, 0, 1]]
assert set_zeroes([[0]]) == [[0]]
compare(set_zeroes, set_zeroes_with_sets, lambda: (random_matrix(0, 5, 4),))
```

### Search in a matrix with sorted rows and columns

Each row grows from left to right, and each column from top to bottom. Is a given number in the matrix? In

```text
  1   4   7  11
  2   5   8  12
  3   6   9  16
 10  13  14  17
```

the number 14 is present, and 20 is not. Looking at every entry costs $O(mn)$. Using binary search in each row costs $O(m\log n)$, but it uses only that the rows are sorted.

Stand at the top right corner, on the 11. We look for 14. Everything to the left of 11 in this row is smaller, so the whole row can be thrown away with one comparison. We move down to 12, which is also too small, and so we lose its row as well. Now we are on 16, which is too large. Everything below it in this column is larger still, so the column can be thrown away. In every step one row or one column disappears.

```python
def search_sorted_matrix(matrix, target):
    if not matrix:
        return None
    row = 0
    column = len(matrix[0]) - 1
    while row < len(matrix) and column >= 0:
        value = matrix[row][column]
        if value == target:
            return (row, column)
        if value < target:
            # Everything to the left in this row is smaller still.
            row += 1
        else:
            # Everything below in this column is larger still.
            column -= 1
    return None
```

| `row` | `column` | `value` | decision |
|---|---|---|---|
| 0 | 3 | 11 | too small: row 0 is out |
| 1 | 3 | 12 | too small: row 1 is out |
| 2 | 3 | 16 | too large: column 3 is out |
| 2 | 2 | 9 | too small: row 2 is out |
| 3 | 2 | 14 | found |

This is the same argument as in Two Sum on a sorted array, and the theory section shows that the two problems are the same. With $m$ rows and $n$ columns there are at most $m+n$ steps.

Why not start at the top *left*? There, both possible moves lead to larger values. If the value is too small, we do not know whether to go right or down. Only the top right and the bottom left corner give one direction for "larger" and another for "smaller". Chapter 113 returns to this problem.

If each row also begins with a number larger than the last one of the row above, the whole matrix is one long sorted array, and binary search needs only $O(\log(mn))$ steps. This version is under "A sorted matrix" in the problem bank below.

**Count the entries that are at most x.** The same walk can count. If the value is at most `x`, all `column + 1` entries of this row up to here are at most `x` too.

```python
def count_at_most(matrix, x):
    row = 0
    column = len(matrix[0]) - 1
    count = 0
    while row < len(matrix) and column >= 0:
        if matrix[row][column] <= x:
            count += column + 1
            row += 1
        else:
            column -= 1
    return count
```

For the matrix above and `x = 7`, the walk counts 3 in the first row (1, 4, 7), 2 in the second (2, 5), and 2 in the third (3, 6), and then moves out on the left in the last row. The total is 7. Together with binary search over `x`, this finds the k-th smallest entry (Chapter 113).

```python
def sorted_matrix_case():
    """Sums of two sorted lists give sorted rows and columns."""
    first = sorted(random_list(0, 9, 4, shortest=1))
    second = sorted(random_list(0, 9, 4, shortest=1))
    return [[a + b for b in second] for a in first], rng.randint(0, 20)


def contains(matrix, target):
    return any(target in row for row in matrix)


assert search_sorted_matrix([], 3) is None
compare(lambda m, x: search_sorted_matrix(m, x) is not None, contains,
        sorted_matrix_case)
compare(count_at_most, lambda m, x: sum(v <= x for row in m for v in row),
        sorted_matrix_case)
```

### Valid Sudoku

A Sudoku board has nine rows and nine columns and is divided into nine boxes of three by three cells. Some cells contain digits, the others a dot. Is the board valid, that is, does no digit occur twice in a row, a column or a box? A valid board need not have a solution. We are only asked about repetitions.

One could check all rows, then all columns, then all boxes, each with a set as in Contains Duplicate. One pass is enough if each cell is entered into three sets at once. The box of a cell has the key `(i // 3, j // 3)`, as explained under "Designing keys".

```python
def is_valid_sudoku(board):
    rows = defaultdict(set)
    columns = defaultdict(set)
    boxes = defaultdict(set)
    for i in range(9):
        for j in range(9):
            digit = board[i][j]
            if digit == ".":
                continue
            box = (i // 3, j // 3)
            if digit in rows[i] or digit in columns[j] or digit in boxes[box]:
                return False
            rows[i].add(digit)
            columns[j].add(digit)
            boxes[box].add(digit)
    return True
```

Take a board that is empty except for four digits: a 5 at (0, 0), a 7 at (0, 4), a 5 at (1, 4) and a 5 at (2, 2).

| cell | digit | digits in the row | in the column | in the box | what happens |
|---|---|---|---|---|---|
| (0, 0) | 5 | none | none | none | enter it into all three |
| (0, 4) | 7 | 5 | none | none | enter it into all three |
| (1, 4) | 5 | none | 7 | 7 | enter it into all three |
| (2, 2) | 5 | none | none | 5 | repeated: return `False` |

The last 5 is alone in its row and in its column. Only the box shows the repetition. A frequent mistake is to test rows and columns only; this board would then pass. Another one is the key `(i // 3 + j // 3)`, which gives the same number to different boxes, for example 1 to the boxes (0, 1) and (1, 0). The board has a fixed size of 81 cells, so the cost is constant. For a board with $n$ rows and $n$ columns it is $O(n^2)$.

```python
def empty_board():
    return [["."] * 9 for _ in range(9)]


def board_with(entries):
    board = empty_board()
    for (i, j), digit in entries.items():
        board[i][j] = digit
    return board


def sudoku_slow(board):
    units = [[(i, j) for j in range(9)] for i in range(9)]
    units += [[(i, j) for i in range(9)] for j in range(9)]
    for top in (0, 3, 6):
        for left in (0, 3, 6):
            units.append([(top + a, left + b) for a in range(3) for b in range(3)])
    for unit in units:
        digits = [board[i][j] for i, j in unit if board[i][j] != "."]
        if len(digits) != len(set(digits)):
            return False
    return True


def sudoku_case():
    cells = rng.sample([(i, j) for i in range(9) for j in range(9)], 8)
    return (board_with({cell: rng.choice("123456789") for cell in cells}),)


assert is_valid_sudoku(empty_board())
assert not is_valid_sudoku(
    board_with({(0, 0): "5", (0, 4): "7", (1, 4): "5", (2, 2): "5"}))
compare(is_valid_sudoku, sudoku_slow, sudoku_case)
```

## Theory of the array techniques

The sections above justify each program on its problem. An expert interviewer may ask for the general statement. Under exactly which condition is a sliding window correct? Why do two pointers never skip a solution? Which operations allow prefix sums? Why can the vote not lose the majority? Can 3Sum be solved faster than in quadratic time? This section answers these questions, and it tests two of the statements with programs, also where their condition is violated.

### Two pointers as elimination in a sorted matrix

The scan for a pair in a sorted array has a picture that makes its proof clear. Take the array `[1, 3, 4, 7]` and write every sum of two different elements in a table. The smaller index chooses the row and the larger one the column.

| | 3 | 4 | 7 |
|---|---|---|---|
| **1** | 4 | 5 | 8 |
| **3** | | 7 | 10 |
| **4** | | | 11 |

Sums grow from left to right and from top to bottom, because the array is sorted. The scan starts at the top right corner, 1 + 7 = 8. If the target is 10, the value 8 is the largest in its row, so the whole row is too small and can be crossed out: this is the step `left += 1`. If the target were 6, the value 8 would be the smallest in its column, and the column could be crossed out: this is `right -= 1`. So Two Sum on a sorted array is the search in a sorted matrix, whose entries are calculated only when they are needed.

Now in general. Let the sorted array be $a_0\le\dots\le a_{n-1}$, let the target be $T$, and let the table entry in row $i$ and column $j$, for $i< j$, be $a_i+a_j$. Let $p$ and $q$ be the current left and right positions. The invariant is that every pair with a member outside the positions $p$ to $q$ has been ruled out. If $a_p+a_q< T$, then for every remaining column $j\le q$ we have $a_p+a_j\le a_p+a_q< T$. So all of row $p$ is ruled out, and $p$ increases. If the sum is above $T$, then for every remaining row $i\ge p$ we have $a_i+a_q\ge a_p+a_q> T$. So all of column $q$ is ruled out, and $q$ decreases. Each step removes a row or a column, so the scan ends within $n-1$ steps. It cannot skip a solution, because it only removes rows and columns that contain none.

This is called **saddleback search**. In a matrix with sorted rows and columns it takes $O(m+n)$ steps. It also counts: when $a_p+a_q\le T$, every pair in row $p$ up to column $q$ qualifies, so add $q-p$ and move to the next row. For the array above and $T=8$, the first row contributes 3 pairs (4, 5 and 8), the second contributes 1 (the sum 7), and the total is 4, as in the table of `count_pairs_at_most`.

### When a sliding window is correct

Suppose some rule says which blocks $[l,r]$, from index $l$ to index $r$, are valid. Call the rule **closed under sub-windows** if every block contained in a valid block is also valid. This is the precise form of "a smaller block inside a valid block is also valid".

Several common rules have this property: at most $k$ distinct values, no repeated character, a sum of at most $K$ when all values are non-negative, and a difference of at most $d$ between the largest and the smallest value. In each case, removing elements cannot break the rule. Two rules do not have it. With negative values, "sum at most $K$" can fail after a removal, because removing a negative number increases the sum. "Exactly $k$ distinct values" fails because removing elements can leave fewer than $k$.

For each right end $r$, let $L(r)$ be the smallest start $l$ for which $[l,r]$ is valid. If no start works, set $L(r)=r+1$, which stands for the empty window.

**Theorem.** If validity is closed under sub-windows, then $L(r)$ never decreases as $r$ grows, and the scan that advances `left` while the window is invalid stops exactly at $L(r)$.

Two results follow. The longest valid block is found, because the longest one that ends at $r$ starts at $L(r)$. And the number of valid blocks that end at $r$ is $r-L(r)+1$, because every start from $L(r)$ to $r$ works. For instance, if $r=6$ and $L(r)=4$, the starts 4, 5 and 6 work, which is 6 − 4 + 1 = 3 blocks. The whole scan takes $O(n)$ steps when adding, removing and testing cost $O(1)$.

*Proof.* We first show that $L$ does not decrease. Let $l$ be the best start for $r+1$, so $[l,r+1]$ is valid. If $l\le r$, the block $[l,r]$ lies inside it and is valid too, so $l$ is one of the valid starts for $r$, and the smallest of these is at most $l$. If $l$ is $r+1$ or $r+2$, then $L(r)\le r+1\le l$ holds anyway. In all cases $L(r)\le L(r+1)$.

Now the scan. Before it reads $r+1$, assume that `left` is $L(r)$. (For the first element it starts at 0, and the same argument works.) All starts from $L(r)$ up to $L(r+1)-1$ give invalid blocks ending at $r+1$, by the definition of $L(r+1)$. So the inner loop passes them all, and it stops at $L(r+1)$, the first valid start or the empty window. This proves the statement for $r+1$, and so for all positions. Finally, every block $[l,r]$ with $L(r)\le l\le r$ lies inside $[L(r),r]$ and is valid, which gives the number of blocks. The variable `left` only grows and never exceeds $n$, so the total work is linear. $\square$

For **shortest** windows we need the opposite property: every block that *contains* a valid block is also valid. "The sum of non-negative values is at least $K$" and "the block contains every required character" have it. Now look, for each end $r$, at the *latest* start that still gives a valid block. This start never moves back. If $[l,r]$ is valid, then $[l,r+1]$ contains it and is valid too, so for the end $r+1$ the latest valid start is $l$ or something later.

Take the values `[2, 3, 1, 2, 4, 3]` and ask for a sum of at least 7. The ends 0, 1 and 2 have no valid block. For end 3 the latest valid start is 0, with sum 8. For end 4 it is 2, with sum 1 + 2 + 4 = 7. For end 5 it is 4, with sum 4 + 3 = 7. The starts 0, 2, 4 only move forward, and the shortest block has length 2.

The condition is not a technicality. For `[5, -5, 4]` and "sum at most 4", the whole array has sum 4 and is valid, but the block `[5]` inside it is not. The scan throws the 5 away when it reads it, never looks at it again, and reports length 2 instead of 3. The following program compares the scan with a check of all blocks, for two rules that satisfy the condition and one that does not.

```python
def scan_longest(nums, is_valid):
    best = 0
    left = 0
    for right in range(len(nums)):
        while left <= right and not is_valid(nums[left:right + 1]):
            left += 1
        best = max(best, right - left + 1)
    return best


def sum_at_most_4(block):
    return sum(block) <= 4


def two_kinds(block):
    return len(set(block)) <= 2


def count_disagreements(low, high, is_valid, trials=3000):
    source = random.Random(111)
    wrong = 0
    for _ in range(trials):
        length = source.randint(0, 9)
        nums = [source.randint(low, high) for _ in range(length)]
        if scan_longest(nums, is_valid) != longest_block(nums, is_valid):
            wrong += 1
    return wrong


print("at most 2 distinct values:", count_disagreements(0, 3, two_kinds))
print("sum at most 4, values 0 to 3:", count_disagreements(0, 3, sum_at_most_4))
print("sum at most 4, values -5 to 5:", count_disagreements(-5, 5, sum_at_most_4))
print("scan on [5, -5, 4]:", scan_longest([5, -5, 4], sum_at_most_4))
```

| Rule and values | Wrong results in 3,000 random arrays |
|---|---|
| at most 2 distinct values | 0 |
| sum at most 4, values from 0 to 3 | 0 |
| sum at most 4, values from −5 to 5 | 500 |

The two zeros agree with the theorem. The last row shows how dangerous the wrong use is: the program is right in most cases, so a few examples by hand may not reveal the error.

### Prefix sums need inverses; difference arrays are their inverse

The formula for a range sum subtracts one prefix sum from another. The subtraction removes the first $l$ elements from the total. So the method needs an operation that can be *undone*. Addition is undone by subtraction. XOR is undone by applying the same XOR again, since $x\oplus x=0$. Multiplication by a non-zero number is undone by division (modulo a prime, by the modular inverse of Chapter 109). In algebra, a set with an associative operation, a neutral element such as 0 or 1, and an inverse for every element is called a **group**, and prefix subtraction works for every group. Prefix products over numbers that may be 0 fail for this reason, and Product of Array Except Self uses products from both sides instead.

The maximum cannot be undone. Compare the arrays `[9, 1, 2]` and `[9, 1, 5]`. In both, the maximum of the first element is 9 and the maximum of all three is 9. The maximum of the last two is 2 in one array and 5 in the other. The prefix values are the same, so no formula based on them can give both answers. The minimum and the greatest common divisor have the same difficulty. For these operations one stores the results of blocks and combines the blocks that make up the query range (sparse tables and segment trees, Chapter 124).

The same idea explains why a difference array works. Define the differences $d_0=a_0$ and $d_i=a_i-a_{i-1}$ for $i\ge1$. Adding the first differences gives back the array, because the terms between cancel: $a_0+(a_1-a_0)+(a_2-a_1)=a_2$. Taking differences and taking prefix sums are therefore opposite operations. Now add $x$ to the positions $l$ to $r$. Between two changed neighbours the difference stays the same, since both grew by $x$. Only two differences change: the one at $l$ grows by $x$, and the one at $r+1$ falls by $x$. This is why an update of a long range becomes two changes at single places.

### Majority and heavy hitters: proofs

**Boyer–Moore.** The idea is to cross out pairs of different values. After each step of `majority_vote`, the elements read so far can be arranged in two groups. The first contains pairs, each made of two *different* values. The second contains `count` unpaired elements, all equal to `candidate`.

Check that each new element $x$ keeps this arrangement. If `count` is 0, there are no unpaired elements, so $x$ becomes the candidate and is the only unpaired one. If $x$ equals the candidate, it joins the unpaired elements, and `count` grows by 1. If $x$ is different, it forms a pair with one of them, and `count` falls by 1. On the input 2, 1, 2, 3, 2, the pairs are (2, 1) and (2, 3), and the last 2 is left unpaired.

Now suppose a value $m$ occurs more than $n/2$ times. If there are $p$ pairs, they use $2p\le n$ elements, so $p\le n/2$. A pair has two different values and so contains at most one copy of $m$. The pairs therefore hold at most $n/2$ copies of $m$, and at least one copy remains unpaired. All unpaired elements equal the candidate, so the candidate is $m$. $\square$

If no value has a majority, the candidate can be anything. This is why a second pass must count it whenever a majority is not guaranteed.

**Misra–Gries.** The function `misra_gries` keeps up to $k-1$ counters. A new value that finds all counters taken lowers each of them by 1 and is itself thrown away. In the example `a b a c a d b a` with $k=3$, the value `a` occurs 4 times and its counter says 2. The count is too low, but `a` was not lost. The theorem says how low a counter can be.

**Theorem.** Let $f_x$ be the true number of occurrences of $x$ among $n$ elements, and let $\hat f_x$ be its final counter, or 0 if it has none. Then

```math
f_x-\frac nk\le\hat f_x\le f_x .
```

*Proof.* The right side holds because a counter grows only when its own value arrives. For the left side, look at the "subtract" steps, the only steps at which $x$ can lose something. One such step cancels $k$ arrivals together: one from each of the $k-1$ counters, and the new element that is thrown away. An arrival can be cancelled only once, and there are $n$ arrivals, so there are at most $n/k$ such steps. In each step, $x$ loses at most 1: either its counter falls by 1, or $x$ itself is the element thrown away. Both cannot happen in the same step, because an element is thrown away only when it has no counter. So $x$ loses at most $n/k$ in total. $\square$

In the example there were 2 subtract steps, within the limit 8/3 ≈ 2.67, and `a` lost exactly 2. If a value occurs more than $n/k$ times, the left side is positive, so the value still has a counter at the end. The converse is not true, so a second pass is needed to confirm each survivor. The program below measures the loss on a long stream in which a few values are frequent and many are rare.

```python
source = random.Random(111)
stream = []
for _ in range(100_000):
    # Small numbers are frequent, large ones rare.
    value = int(1 / (1 - source.random()) ** 0.9)
    stream.append(min(value, 10_000))
truth = Counter(stream)
print("distinct values:", len(truth))

for k in (10, 100, 1000):
    counters = misra_gries(stream, k)
    losses = [truth[x] - counters.get(x, 0) for x in truth]
    assert min(losses) >= 0
    assert max(losses) <= len(stream) / k
    assert all(x in counters for x in truth if truth[x] * k > len(stream))
    print("k =", k, "largest loss:", max(losses), "limit:", len(stream) // k)
```

The stream has 100,000 elements with 424 distinct values.

| `k` | counters | largest loss | limit n/k |
|---|---|---|---|
| 10 | 9 | 2,717 | 10,000 |
| 100 | 99 | 24 | 1,000 |
| 1,000 | 999 | 0 | 100 |

The loss is always within the limit, and often far below it, because the limit describes the worst case and in this stream a few values dominate. With 1,000 there are more counters than distinct values, so nothing is ever subtracted.

### Next permutation, in-place placement and two-dimensional Kadane

**Next permutation.** Let $i$ be the largest index with $a_i< a_{i+1}$, the pivot. The part behind $i$ never increases, so it is the last arrangement of its elements in dictionary order, and the next arrangement must change position $i$ or something further left. Changing position $i$ is enough, and a change further left would give a later arrangement. Position $i$ must receive a larger value, but the smallest such value from behind it. The remaining elements must then follow in their first arrangement, which is increasing order. The program does exactly this, because the part behind the pivot is still non-increasing after the exchange, as explained at the problem, and reversing it gives increasing order. With repeated values, the comparisons `>=` and `<=` make sure that the pivot is *strictly* smaller than its neighbour and that it is exchanged with something *strictly* larger. So each different arrangement appears once.

The next program goes through all arrangements of several collections and checks each step, including the return from the last to the first.

```python
for collection in ([1, 2, 3, 4], [1, 1, 2, 3], [2, 2, 2], [1, 1, 2, 2, 3]):
    arrangements = sorted(set(itertools.permutations(collection)))
    current = list(arrangements[0])
    for following in arrangements[1:] + arrangements[:1]:
        next_permutation(current)
        assert tuple(current) == following
```

**Cyclic placement.** The nested loops of `first_missing_positive` look quadratic, but there are at most $n$ exchanges. Take one exchange. The value $v$ stands at index $i$ and moves to its home $h$, which holds a different value $w$. Before the exchange, neither of the two places holds the value that belongs there: $v$ belongs to $h$ and not to $i$, and $w$ is not the value that belongs to $h$. Afterwards $h$ holds the right value. So the number of places with the right value grows by at least one in each exchange. There are $n$ places, so there are at most $n$ exchanges.

**Two-dimensional Kadane.** For the largest sum of a rectangle, the method above takes $O(n^3)$ time for an $n$ by $n$ matrix. Backurs, Dikkala and Tzamos (ICALP 2016) proved that a clearly faster method would also give a clearly faster method for the shortest paths between all pairs of vertices of a graph. For years this was read as "probably impossible". The next part explains why this argument has recently lost its basis.

### 3SUM: what is known

In theory the problem of 3Sum is called 3SUM, and usually only a yes or no is asked for. The method with sorting and two pointers takes $O(n^2)$ time. The **3SUM conjecture** (Chapter 105) said that no algorithm runs in $O(n^{2-\varepsilon})$ time for any fixed $\varepsilon>0$. In plain words, the exponent 2 cannot be lowered, not even to 1.99. Smaller gains were known to be possible: Grønlund and Pettie (FOCS 2014) gave an algorithm that is faster than $n^2$ by about a power of $\log n$, which does not contradict the conjecture.

There was also a sign that a proof would be hard. Suppose we count only the *comparisons* between numbers and small sums of numbers, and treat all other work as free. This way of counting is called the **decision-tree model**, because each comparison is a yes-or-no question that selects the next branch. Kane, Lovett and Moran (STOC 2018) showed that $O(n\log^2n)$ comparisons are enough for 3SUM. So the input can be understood with far fewer than $n^2$ questions. The difficulty is to decide quickly which question to ask next.

**News of autumn 2026.** In October 2026, Alman and Vassilevska Williams published a preprint with a deterministic algorithm for 3SUM on $n$ integers (whose size is bounded by a power of $n$) that takes $O(n^{1.9992})$ time. The same paper gives an algorithm for the shortest paths between all pairs of vertices with exponent 2.9995. If the results hold, both conjectures are false. Other groups have since given their own versions. Karingula and Lovett describe a simplified proof with weaker exponents. Chan, Itakura, Ma and Yu give a randomized method that needs no fast matrix multiplication, and they extend the deterministic results to real numbers. In December 2026 Carmel reported the exponent 1.921 with a randomized method. These are preprints. We read their abstracts and did not check the proofs. Several independent simplifications are a good sign, but they do not replace a review.

What does this mean in practice? For a million numbers, $n^{0.0008}$ is about 1.01 and $n^{0.079}$ is about 3, and the constant factors in front of these methods are not small. So the program with two pointers remains the one to write.

It means more for theory. Many problems contain 3SUM. An example is: do any three of $n$ given points lie on one line? Gajentaan and Overmars (1995) showed how to turn a 3SUM input into an input for this problem with little extra work. Problems with this property are called **3SUM-hard**. This remains true, but it was used as evidence that such a problem needs quadratic time, and without the conjecture this evidence is gone. The same holds for lower bounds that rest on the conjecture about shortest paths, such as the one for the largest rectangle.

If an interviewer asks whether 3Sum can be solved in better than quadratic time, a good answer is: "Quadratic is what I would write. For a long time it was conjectured that the exponent 2 cannot be lowered. Preprints of late 2026 claim exponents slightly below 2 for integers, but as far as I know they have no practical use yet."

## Recognition summary

| Clue in the problem | Technique | Worked problem |
|---|---|---|
| find a pair or complement; "have we seen this before?" | hash map or set | Two Sum, Contains Duplicate |
| group items that are equivalent under some change | a key that all equivalent items share | Group Anagrams |
| sorted input, or sorting is allowed; pair or triple with a target sum; palindrome | two pointers from both ends | Two Sum on a sorted array, 3Sum |
| best pair of two walls | two pointers, move the lower wall | Container With Most Water |
| remove, clean or compact in place, keep the order | read and write pointers | Remove Duplicates, Move Zeroes |
| three groups in one pass | three borders | Sort Colors |
| contiguous block of fixed length | add one element, subtract one | Maximum sum of k consecutive elements |
| *longest* block with "at most" (sums only without negative values) | sliding window, record after shrinking | Longest substring with at most k distinct characters |
| *shortest* block with "at least" or "contains all" | sliding window, record while shrinking | Minimum Window Substring |
| number of blocks with *exactly* k of something | at most k minus at most k − 1 | Subarrays with exactly k distinct values |
| block sum equal to, or divisible by, k; negative values allowed | prefix sums and hash map | Subarray Sum Equals K |
| many questions about range sums | prefix sums (Fenwick tree if values change, Chapter 124) | Range sums |
| many range updates, one final look | difference array | Difference arrays |
| best contiguous block by sum or product | best block that ends here | Maximum Subarray |
| values in 1 to n, constant extra memory | cyclic placement or sign marking | First Missing Positive |
| element that occurs more than n/2 times, constant memory | vote | Majority Element |

Use the table backwards too. For each technique, ask what would make it fail: unsorted input for two pointers, negative numbers for a window over sums, an operation without inverse for prefix sums, values outside the indices for cyclic placement.

## Implementation laboratory

Every function of this chapter has been compared with a slow and simple one directly after its explanation. Here we look at the other promise, the cost. Measured times depend on the machine and on what else is running. The number of executed program lines does not, so we count lines. Python can call a function of our own before each line it executes.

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


def longest_consecutive_careless(nums):
    """Right answers, but it counts upwards from every value."""
    present = set(nums)
    best = 0
    for value in present:
        length = 1
        while value + length in present:
            length += 1
        best = max(best, length)
    return best


def random_values(n):
    source = random.Random(n)
    return [source.randint(-n, n) for _ in range(n)]


print("n, three_sum_slow, three_sum")
for n in (20, 40, 80, 160):
    values = random_values(n)
    print(n, count_lines(three_sum_slow, values), count_lines(three_sum, values))

print("n, careless, with the start test")
for n in (100, 200, 400, 800):
    run_of_n = list(range(n))
    careless = count_lines(longest_consecutive_careless, run_of_n)
    careful = count_lines(longest_consecutive, run_of_n)
    print(n, careless, careful)
```

The first experiment uses random numbers and the two programs for 3Sum. In brackets stands the factor by which the count grew from the line above.

| Elements | three loops | sorted, two pointers |
|---|---|---|
| 20 | 2,726 | 698 |
| 40 | 21,507 (×7.9) | 2,964 (×4.2) |
| 80 | 171,234 (×8.0) | 11,562 (×3.9) |
| 160 | 1,367,185 (×8.0) | 43,522 (×3.8) |

When $n$ doubles, the three loops need about 8 times as many lines, as $n^3$ predicts, and the two pointers about 4 times, as $n^2$ predicts. For small $n$ the factors differ a little, because the shorter parts of the program still count.

The second experiment takes the values 0 to $n-1$, one single long run, and removes the test for the start of a run from Longest Consecutive Sequence.

| Values | without the start test | with it |
|---|---|---|
| 100 | 10,304 | 504 |
| 200 | 40,604 (×3.9) | 1,004 (×2.0) |
| 400 | 161,204 (×4.0) | 2,004 (×2.0) |
| 800 | 642,404 (×4.0) | 4,004 (×2.0) |

Both programs give the right answer. With the test, the count doubles when $n$ doubles. Without it, the count grows by a factor of 4. This is the kind of error that tests with small inputs never show. (The exact counts can differ a little between Python versions.)

## Interview questions with model answers

**"Why does the sliding window need non-negative numbers for conditions on sums?"** The window throws away a start as soon as the block becomes too heavy, and never comes back to it. This is right only if a block that is too heavy stays too heavy when it grows. A negative number can make it lighter again. For `[5, -4]` and the limit 2, the window drops the 5 and never finds the whole array with sum 1. With negative numbers I use prefix sums, with a hash map for "exactly k" and with a deque for "shortest block with sum at least k" (Chapter 112).

**"How do you count subarrays with exactly $k$ distinct elements?"** I count those with at most $k$ and subtract those with at most $k-1$. "Exactly" is not monotone, but "at most" is. For each right end, the window finds the earliest valid start, and all later starts are valid too, so I add `right - left + 1`.

**"Why is the prefix array one longer than the input?"** Entry `j` is the sum of the first `j` elements, and `j` can be 0. The first entry is the empty prefix with sum 0. It makes the formula `prefix[r + 1] - prefix[l]` valid for blocks that start at index 0, and it is the reason for the entry `{0: 1}` in the hash map version.

**"Find the duplicate in an array of $n+1$ integers from $1$ to $n$ without changing it and with constant extra space."** I read each index `i` as a place with an arrow to the place `nums[i]`. Two places point to the repeated value, so the walk that starts at 0 runs into a cycle, and the entrance of the cycle is the repeated value. Two walkers find it: one makes single steps, the other double steps, until they meet. Then one starts again from 0, both make single steps, and they meet at the entrance. This takes $O(n)$ time. Chapter 112 proves the last step.

```python
def find_duplicate(nums):
    slow = nums[0]
    fast = nums[nums[0]]
    while slow != fast:
        slow = nums[slow]
        fast = nums[nums[fast]]
    slow = 0
    while slow != fast:
        slow = nums[slow]
        fast = nums[fast]
    return slow


assert find_duplicate([1, 3, 4, 2, 2]) == 2
assert find_duplicate([1, 1]) == 1


def one_repeated():
    n = rng.randint(1, 7)
    extra = rng.randint(1, n)
    nums = list(range(1, n + 1)) + [extra]
    rng.shuffle(nums)
    return (nums,)


compare(find_duplicate, lambda a: Counter(a).most_common(1)[0][0], one_repeated)
```

For `[1, 3, 4, 2, 2]` the walk from 0 is 0, 1, 3, 2, 4, 2, 4, and so on. The cycle consists of 2 and 4, and its entrance is 2. In the first phase the pairs (slow, fast) are (1, 3), (3, 4), (2, 4), (4, 4). In the second phase they are (0, 4), (1, 2), (3, 4), (2, 2).

**"Why is 3Sum $O(n^2)$ and not $O(n^2\log n)$?"** The sorting is done once and costs $O(n\log n)$. Then there are $n$ choices of the first number, and for each one the two pointers walk over the rest once, which is linear. A binary search for the third number, for each pair of the first two, would give $O(n^2\log n)$.

**"There is a loop inside a loop. Why is your sliding window linear?"** I do not multiply the lengths of the loops, I count what the inner loop does in total. Each round of it moves `left` one place to the right. `left` starts at 0 and never goes back, so it moves at most $n$ times during the whole run. The outer loop moves `right` $n$ times. Together there are at most $2n$ moves.

**"Hash map or two pointers for a pair with a given sum?"** If I need the original positions, or the list is unsorted and read only once, I take the hash map: $O(n)$ expected time and $O(n)$ memory. If the list is already sorted, or I need all different pairs or many repetitions of the search as in 3Sum, I take two pointers: no extra memory, and equal values stand together. If the memory is short and the list may be changed, I sort in place first, which costs $O(n\log n)$.

**"How do you test such a function in an interview?"** I run one normal example by hand through the code. Then I take the empty input, one element, all elements equal, and an input in which the answer lies at the first or the last position. For sums I add negative numbers and zero. If there is time, I write the direct solution in a few lines and compare the two on random small inputs.

**"Your solution uses a dictionary. What can go wrong in production?"** Its $O(1)$ is an average. If an attacker can choose the keys, they can produce many collisions and slow the program down. Python makes the hashes of strings random for each process for this reason. The dictionary also grows with the number of different keys. For an endless stream I must limit it, for example to the keys of a window, or accept an approximate answer with a fixed number of counters (Chapter 127).

## Hard interview questions with worked answers

**Q1. "Find the length of the longest subarray whose sum is at most $k$, where values can be negative, in $O(n\log n)$."** Let $P$ be the prefix sums. For each end `j` we want the smallest `i` with `P[j] - P[i] <= k`, that is, with `P[i] >= P[j] - k`. The prefix sums are not sorted, so binary search on them is impossible. But consider the *largest prefix sum so far*. It never decreases, so it is sorted. The first place where it reaches the value `P[j] - k` is also the first place where some prefix sum reaches it, because the running maximum changes only at a prefix sum that sets a new record. So we search in the running maxima.

```python
import bisect


def longest_at_most_signed(nums, limit):
    prefix = 0
    highest = [0]
    best = 0
    for length, value in enumerate(nums, start=1):
        prefix += value
        # First i such that some prefix sum up to i is at least prefix - limit.
        i = bisect.bisect_left(highest, prefix - limit)
        best = max(best, length - i)
        highest.append(max(highest[-1], prefix))
    return best


assert longest_at_most_signed([5, -4], 2) == 2
compare(longest_at_most_signed, longest_at_most_slow, signed_and_k)
```

For `[4, -2, 1, 5]` and limit 3:

| `length` | `value` | `prefix` | needed, `prefix - limit` | `highest` before | `i` | block length | `best` afterwards |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 4 | 1 | `[0]` | 1 | 0 | 0 |
| 2 | −2 | 2 | −1 | `[0, 4]` | 0 | 2 | 2 |
| 3 | 1 | 3 | 0 | `[0, 4, 4]` | 0 | 3 | 3 |
| 4 | 5 | 8 | 5 | `[0, 4, 4, 4]` | 4 | 0 | 3 |

If no earlier prefix sum is large enough, `i` equals `length`, and the block is empty.

A linear version replaces the binary search by two pointers. Besides the running maxima from the left, it needs the running minima from the right: `lowest[j]` is the smallest prefix sum from `j` to the end. Both lists are monotone. If `lowest[j] - highest[i]` is at most the limit, there is a valid block at least `j - i` long, so we try a larger `j`; otherwise we need a larger `i`.

```python
def longest_at_most_signed_linear(nums, limit):
    prefix = list(itertools.accumulate(nums, initial=0))
    highest = list(itertools.accumulate(prefix, max))
    lowest = list(itertools.accumulate(reversed(prefix), min))[::-1]
    i = 0
    j = 0
    best = 0
    while j < len(prefix):
        if lowest[j] - highest[i] <= limit:
            best = max(best, j - i)
            j += 1
        else:
            i += 1
            j = max(i, j)
    return best


compare(longest_at_most_signed_linear, longest_at_most_slow, signed_and_k)
```

For the example, the prefix sums are `[0, 4, 2, 3, 8]`, the maxima `[0, 4, 4, 4, 8]` and the minima `[0, 2, 2, 3, 8]`. With `i = 0`, `j` moves to 3, since 3 − 0 is still allowed. For `j = 4` the difference 8 is too large, and so is 8 − 4, until `i` reaches 4. The best length is 3.

**Q2. "Given a binary array, find the maximum number of consecutive 1s if you can flip at most one 0, for a stream where you cannot store the array."** The window contains at most one zero. When a second zero arrives, the window must start just after the first one. So it is enough to know where the last zero was. Then nothing of the stream is stored, and the memory is constant.

```python
def longest_ones_stream(bits):
    left = 0
    last_zero = -1
    best = 0
    for right, bit in enumerate(bits):
        if bit == 0:
            # The window may keep this zero but not the one before it.
            left = last_zero + 1
            last_zero = right
        best = max(best, right - left + 1)
    return best


assert longest_ones_stream([1, 0, 1, 1, 0, 1]) == 4
compare(longest_ones_stream, lambda b: longest_ones(b, 1),
        lambda: (random_list(0, 1, 12),))
```

For `[1, 0, 1, 1, 0, 1]`, the zero at index 1 leaves `left` at 0, and the window grows to length 4. The zero at index 4 sets `left` to 2, and the window ends with length 4. With up to `k` zeros, store the positions of the last `k` zeros in a queue. When a new zero arrives and the queue is full, take out its oldest position and let the window start right after it.

**Q3. "An interviewer proposes to find the subarray with maximum average of length at least $k$ by Kadane-like greedy extension. Is that right? What is the correct method?"** It is not right. Kadane's algorithm works because the better of two blocks that end at the same place stays better when both are extended by the same element. For sums this holds. For averages it does not. In `[3, 3, 4, 0]`, look at two blocks that end at the 4: `[4]` with average 4 and `[3, 3, 4]` with average 3.33. Extend both by the 0. Now the averages are 2 and 2.5. The order has changed, so the block that looked worse should have been kept. The correct method searches for the answer by bisection. "Is there a block of length at least $k$ with average at least $x$?" becomes, after subtracting $x$ from every element, "is there a block of length at least $k$ with a sum of at least 0?", and prefix sums with a running minimum answer it in $O(n)$. Exercise 111.23 contains the program and an example.

**Q4. "Does some block of at least two elements have a sum divisible by $k$? Then prove that for an array with at least $2k$ elements the answer is always yes."** *(Reported: Microsoft, PracHub, 2026, in our wording; the second part is ours.)* The function `has_divisible_block`, under "Subarray sums divisible by k", solves the first part by storing the first length at which each remainder occurred. For the second part, look at the prefix sums of the lengths 0, 2, 4, …, $2k$. These are $k+1$ numbers with only $k$ possible remainders. So two of them have the same remainder (this is the pigeonhole principle, Chapter 109). The lengths differ by at least 2, so the block between them has at least two elements, and its sum is divisible by $k$.

```python
for k in (1, 2, 3):
    for nums in itertools.product(range(k), repeat=2 * k):
        assert has_divisible_block(nums, k)
```

The loop confirms the statement for all arrays of length $2k$ with `k` up to 3. It is enough to try the values 0 to $k-1$, because only remainders matter.

**Q5. "Count the subarrays with sum $k$ among 200,000 numbers that can be negative or zero. How large can the count become? What changes if I only want to know whether there is one, and what if all numbers are positive?"** *(Reported: TikTok, PracHub, 2026, in our wording.)* The method is that of Subarray Sum Equals K. The largest count occurs if all numbers are 0 and $k=0$. Then all $n(n+1)/2$ blocks count, about 20 billion for 200,000 numbers, which does not fit into 32 bits. In C++ or Java one needs a 64-bit counter. For a yes or no, a set of the prefix sums is enough, and one can stop at the first match. If all numbers are positive, a window with constant memory works; this is Exercise 111.25.

**Q6. "Find the maximum sum of $k$ consecutive elements. Now the array is huge: how would you use several processors?"** *(Reported: Amazon, PracHub, 2026, in our wording.)* One processor needs $O(n)$ with a fixed window. For several, divide the *starting positions* into ranges. A worker that is responsible for the starts from `a` to `b - 1` needs the elements from `a` to `b + k - 2`, so neighbouring parts overlap by `k - 1` elements. Each worker returns its best sum, and the largest of these is the answer. Forgetting the overlap loses the blocks across the borders.

```python
def max_sum_in_parts(nums, k, parts):
    starts = len(nums) - k + 1
    if starts <= 0:
        return None
    size = math.ceil(starts / parts)
    results = []
    for a in range(0, starts, size):
        b = min(a + size, starts)
        # Each call could run on its own processor.
        results.append(max_sum_fixed(nums[a:b + k - 1], k))
    return max(results)


assert max_sum_in_parts([2, 1, 5, 1, 3], 3, 2) == 9
compare(max_sum_in_parts, lambda a, k, parts: max_sum_fixed(a, k),
        lambda: (random_list(-5, 5, 12), rng.randint(1, 4), rng.randint(1, 4)))
```

For `[2, 1, 5, 1, 3]`, `k = 3` and two parts, there are three starts. The first worker gets the starts 0 and 1, so the elements `[2, 1, 5, 1]`, and finds 8. The second gets the start 2 and the elements `[5, 1, 3]`, and finds 9. In the same way every worker does about $n/p+k$ steps with $p$ parts. In the usual build of Python, threads do not execute Python code at the same time, so one would use processes or NumPy.

**Q7. "Return the shortest substring with exactly $k$ different characters."** *(Reported: Meta, PracHub, 2026, in our wording.)* "Exactly" is not monotone. But a shortest block with *at least* $k$ different characters has exactly $k$: if it had more, we could remove its last character, lose at most one kind, and have a shorter block that still qualifies. And "at least $k$ kinds" is monotone in the way that shortest windows need.

```python
def shortest_with_k_distinct(text, k):
    if k <= 0:
        return ""
    count = {}
    left = 0
    best = ""
    for right, char in enumerate(text):
        count[char] = count.get(char, 0) + 1
        while len(count) >= k:
            if best == "" or right - left + 1 < len(best):
                best = text[left:right + 1]
            old = text[left]
            count[old] -= 1
            if count[old] == 0:
                del count[old]
            left += 1
    return best


def shortest_exact_slow(text, k):
    fitting = [block for block in blocks(text) if len(set(block)) == k]
    return min(fitting, key=len, default="")


assert shortest_with_k_distinct("aabcb", 3) == "abc"
compare(shortest_with_k_distinct, shortest_exact_slow, text_and_k)
```

For "aabcb" and `k = 3`:

| `right` | window | kinds | decision | best so far |
|---|---|---|---|---|
| 0 | a | 1 | too few: extend | — |
| 1 | aa | 1 | too few: extend | — |
| 2 | aab | 2 | too few: extend | — |
| 3 | aabc | 3 | enough: length 4, remove a | aabc |
| 3 | abc | 3 | enough: length 3, remove a | abc |
| 3 | bc | 2 | too few: extend | abc |
| 4 | bcb | 2 | too few: extend | abc |

**Q8. "Find the longest substring without repeated characters. The text can contain any Unicode characters, such as letters with accents or emoji. What changes?"** *(Reported: Snowflake, PracHub, 2026, in our wording.)* The algorithm does not change, but its input does. A dictionary accepts any character, so the table of 128 or 26 counters must go. The real question is what one character is. The letter é can be stored as one code point or as `e` followed by an accent, and both look the same. Many emoji consist of several code points. So first divide the text into the units that a reader sees, and then run the window over the list of units. `longest_unique` works on a list as well as on a string.

```python
import unicodedata


def visible_units(text):
    """Join each base character with the combining marks behind it."""
    units = []
    for char in unicodedata.normalize("NFC", text):
        if units and unicodedata.combining(char):
            units[-1] += char
        else:
            units.append(char)
    return units


accented = "x\u0301x\u0301"
assert longest_unique(accented) == 2
assert longest_unique(visible_units(accented)) == 1
# e with an accent also exists as a single code point, 00e9.
assert visible_units("e\u0301e") == ["\u00e9", "e"]
```

The text in the test looks like two equal letters, each with an accent. On code points the program finds the length 2, a letter and its accent. On visible units it finds the right length, 1. The function handles accents and other combining marks. The complete rules for emoji sequences are longer (Unicode calls the units *grapheme clusters*), and in practice one uses a library for them.

**Q9. "Count the triples with sum 0 in ten million numbers that all lie between −100 and 100."** An $O(n^2)$ program would need about $10^{14}$ steps. But there are only 201 different values. Count how often each occurs, and go through pairs of *values*. The third value is then known. To count each triple once, demand `a <= b <= c`, and treat equal values with care: if all three are equal, choose three positions among the copies; if two are equal, choose two.

```python
def count_zero_triples(nums):
    times = Counter(nums)
    values = sorted(times)
    total = 0
    for a in values:
        for b in values:
            c = -a - b
            if not a <= b <= c or c not in times:
                continue
            if a == b == c:
                total += math.comb(times[a], 3)
            elif a == b:
                total += math.comb(times[a], 2) * times[c]
            elif b == c:
                total += times[a] * math.comb(times[b], 2)
            else:
                total += times[a] * times[b] * times[c]
    return total


assert count_zero_triples([0, 0, 0, 0]) == 4
compare(count_zero_triples, lambda a: count_triples_equal(a, 0),
        lambda: (random_list(-3, 3, 12),))
```

For `[-2, 1, 1, 1, 0, 0, 0]`, the values −2, 1, 1 give 1 · 3 = 3 triples, since two of three ones are chosen, and 0, 0, 0 gives 1. The total is 4. The time is $O(n+V^2)$ for $V$ different values, here about 40,000 pairs after one pass.

**Q10. "Find the $k$-th smallest distance between two elements of an array. There are too many pairs to list."** Sort the array. For a given distance `d`, two pointers count the pairs with a distance of at most `d` in linear time: for each right end, the window starts at the first element that is close enough. This count grows with `d`. So search for the smallest `d` for which the count reaches `k` (binary search on the answer, see the problem bank below).

```python
def pairs_within(nums, distance):
    """nums is sorted."""
    left = 0
    pairs = 0
    for right in range(len(nums)):
        while nums[right] - nums[left] > distance:
            left += 1
        pairs += right - left
    return pairs


def kth_smallest_distance(nums, k):
    nums = sorted(nums)
    low = 0
    high = nums[-1] - nums[0]
    while low < high:
        middle = (low + high) // 2
        if pairs_within(nums, middle) >= k:
            high = middle
        else:
            low = middle + 1
    return low


def kth_distance_slow(nums, k):
    pairs = itertools.combinations(nums, 2)
    return sorted(abs(a - b) for a, b in pairs)[k - 1]


def distance_case():
    nums = random_list(0, 20, 8, shortest=2)
    pairs = len(nums) * (len(nums) - 1) // 2
    return nums, rng.randint(1, pairs)


assert kth_smallest_distance([1, 6, 1], 3) == 5
compare(kth_smallest_distance, kth_distance_slow, distance_case)
```

For `[1, 3, 4, 8]` and `k = 3`, the distances are 1, 2, 3, 4, 5 and 7, and the answer is 3. The search tries distance 3 (3 pairs), then distance 1 (1 pair), then distance 2 (2 pairs). The time is $O(n\log n+n\log R)$, where $R$ is the largest distance.

## Exercises

These exercises practise the programs of the main text in small variations. A second set, sorted from easy to hard, follows after the problem bank.

**Exercise 111.1.** Write `is_isomorphic(s, t)`: whether the characters of `s` can be replaced to get `t`, consistently and one-to-one.

*Solution.* "Consistently" means that equal characters of `s` go to equal characters of `t`. "One-to-one" means that different characters of `s` go to different ones. So we need one dictionary for each direction. Each pair of characters must agree with what both dictionaries already say.

```python
def is_isomorphic(s, t):
    if len(s) != len(t):
        return False
    forward = {}
    backward = {}
    for a, b in zip(s, t):
        # setdefault stores the partner if there is none yet, and returns it.
        if forward.setdefault(a, b) != b:
            return False
        if backward.setdefault(b, a) != a:
            return False
    return True


def first_places(word):
    return [word.index(char) for char in word]


assert is_isomorphic("egg", "add")
assert not is_isomorphic("foo", "bar")
compare(is_isomorphic, lambda s, t: first_places(s) == first_places(t), two_words)
```

For "ab" and "aa", the first pair stores a → a in both directions. The second pair stores b → a forward, but backward `a` already belongs to `a`, so the answer is no. A program with only the forward dictionary would say yes. The time is $O(n)$. The test uses another idea: replace each character by the place where it first occurs. "egg" and "add" both become 0, 1, 1.

**Exercise 111.2.** Given an array and $k$, return the maximum of each sliding window of size $k$. State the complexity of the naive method and the best method.

*Solution.* Looking at all `k` elements of each window costs $O(nk)$. The best method takes $O(n)$. An element can never again be the maximum once a later element that is at least as large has entered. So keep only the candidates, as a queue of indices with decreasing values. A new element removes all candidates that are not larger from the back, and the front is dropped when it leaves the window.

```python
from collections import deque


def window_maxima(nums, k):
    candidates = deque()
    result = []
    for right, value in enumerate(nums):
        while candidates and nums[candidates[-1]] <= value:
            candidates.pop()
        candidates.append(right)
        if candidates[0] == right - k:
            candidates.popleft()
        if right >= k - 1:
            result.append(nums[candidates[0]])
    return result


compare(window_maxima,
        lambda a, k: [max(a[i:i + k]) for i in range(len(a) - k + 1)],
        lambda: (random_list(0, 9, 10), rng.randint(1, 4)))
```

For `[4, 2, 1, 3]` and `k = 2`:

| `right` | `value` | candidates (values) after the step | window | maximum |
|---|---|---|---|---|
| 0 | 4 | `[4]` | `[4]` | — |
| 1 | 2 | `[4, 2]` | `[4, 2]` | 4 |
| 2 | 1 | `[2, 1]` | `[2, 1]` | 2 |
| 3 | 3 | `[3]` | `[1, 3]` | 3 |

Each index enters and leaves the queue once. Chapter 112 explains this structure, the monotonic deque, in detail.

**Exercise 111.3.** Count the number of pairs $(i,j)$ with $i< j$ and $a_i+a_j$ divisible by $k$.

*Solution.* This is Two Sum for remainders. If the current element has the remainder `r`, its partner must have the remainder `k - r`, or 0 if `r` is 0. The expression `-value % k` gives both cases at once. So count the earlier elements by remainder.

```python
def pairs_divisible(nums, k):
    times_seen = Counter()
    pairs = 0
    for value in nums:
        pairs += times_seen[-value % k]
        times_seen[value % k] += 1
    return pairs


compare(pairs_divisible,
        lambda a, k: sum((x + y) % k == 0 for x, y in itertools.combinations(a, 2)),
        signed_and_divisor)
```

For `[1, 2, 3, 4]` and `k = 5`:

| `value` | partner needs remainder | seen before | `pairs` afterwards |
|---|---|---|---|
| 1 | 4 | 0 | 0 |
| 2 | 3 | 0 | 0 |
| 3 | 2 | 1 | 1 |
| 4 | 1 | 1 | 2 |

The two pairs are 2 + 3 and 1 + 4. The time is $O(n)$ and the memory $O(\min(n,k))$. One can also count all remainders first and combine them: the counts of `r` and `k - r` are multiplied, and inside the remainder 0, and inside $k/2$ if $k$ is even, a group of $c$ elements has $c(c-1)/2$ pairs. This needs three cases and is easier to get wrong.

**Exercise 111.4.** Explain why "longest subarray with sum exactly $k$" stores the *earliest* index of each prefix sum, while "count subarrays with sum $k$" stores counts.

*Solution.* For the longest block that ends at `j`, all starts `i` with the right prefix sum are valid, and the earliest gives the greatest length. A later place with the same prefix sum is never better, so it must not overwrite the first one. For counting, each of these starts gives a different block, and all of them must be counted, wherever they are.

**Exercise 111.5.** Given an array and a window size $k$, return the largest number of occurrences of any single value inside any window of length $k$, in $O(n)$ expected time.

*Solution.* Keep the count of each value in the window. The difficulty is the largest count, because it can fall when an element leaves. Keep a second table: `values_with[c]` is the number of values that occur exactly `c` times. When the last value with the largest count `top` loses a copy, this value now has the count `top - 1`, so the new largest count is exactly `top - 1`. No search is needed.

```python
def max_frequency_in_windows(nums, k):
    count = Counter()
    values_with = Counter()
    top = 0
    best = 0
    for right, value in enumerate(nums):
        values_with[count[value]] -= 1
        count[value] += 1
        values_with[count[value]] += 1
        top = max(top, count[value])
        if right >= k:
            old = nums[right - k]
            values_with[count[old]] -= 1
            if count[old] == top and values_with[top] == 0:
                top -= 1
            count[old] -= 1
            values_with[count[old]] += 1
        if right >= k - 1:
            best = max(best, top)
    return best


def max_frequency_slow(nums, k):
    windows = [nums[i:i + k] for i in range(len(nums) - k + 1)]
    return max((max(Counter(w).values()) for w in windows), default=0)


compare(max_frequency_in_windows, max_frequency_slow,
        lambda: (random_list(0, 4, 14), rng.randint(1, 5)))
```

For `[1, 1, 2, 3, 3]` and `k = 3`:

| `right` | window | counts | `top` | `best` afterwards |
|---|---|---|---|---|
| 0 | `[1]` | 1: 1 | 1 | 0 |
| 1 | `[1, 1]` | 1: 2 | 2 | 0 |
| 2 | `[1, 1, 2]` | 1: 2, 2: 1 | 2 | 2 |
| 3 | `[1, 2, 3]` | 1: 1, 2: 1, 3: 1 | 1 | 2 |
| 4 | `[2, 3, 3]` | 2: 1, 3: 2 | 2 | 2 |

The answer is 2. Each step changes a constant number of entries, so the time is $O(n)$. Calculating `max(count.values())` for each window would cost $O(nk)$. The program adds the new element before it removes the old one, so for a moment there are `k + 1` elements inside. This does no harm, because `best` is read only after the removal.

**Exercise 111.6.** Remove the shortest prefix of an array so that the remaining values are all distinct; return the number of elements removed.

*Solution.* What remains is the end of the array. So walk from the right and collect values in a set, until a value is already there. It and everything before it must go.

```python
def prefix_to_remove(nums):
    seen = set()
    for i in range(len(nums) - 1, -1, -1):
        if nums[i] in seen:
            return i + 1
        seen.add(nums[i])
    return 0


def prefix_to_remove_slow(nums):
    n = len(nums)
    return min(p for p in range(n + 1) if len(set(nums[p:])) == n - p)


compare(prefix_to_remove, prefix_to_remove_slow, lambda: (random_list(0, 6, 10),))
```

For `[2, 1, 2, 3, 1]`, the walk collects 1, 3 and 2 and then meets the 1 at index 1 again. So two elements are removed, and `[2, 3, 1]` remains. The time is $O(n)$ expected. Walking from the left, one cannot decide locally: whether an element must go depends on what comes later.

**Exercise 111.7.** Find the length of the longest contiguous subarray with equal numbers of 0s and 1s. Then solve the same problem for three values: equally many 0s, 1s and 2s.

*Solution.* The first part is worked out under "Contiguous Array: as many zeros as ones". For three values one sum is not enough, but two *differences* are. Let the key of a prefix be the pair (ones minus zeros, twos minus zeros). If two prefixes have the same key, then between them all three counts grew by the same amount. So store the first length for each key.

```python
def longest_balanced_three(nums):
    count = [0, 0, 0]
    first_length = {(0, 0): 0}
    best = 0
    for length, value in enumerate(nums, start=1):
        count[value] += 1
        key = (count[1] - count[0], count[2] - count[0])
        if key in first_length:
            best = max(best, length - first_length[key])
        else:
            first_length[key] = length
    return best


def balanced_three(block):
    return block.count(0) == block.count(1) == block.count(2)


compare(longest_balanced_three, lambda a: longest_block(a, balanced_three),
        lambda: (random_list(0, 2, 12),))
```

For `[0, 1, 0, 2, 1, 2]`:

| `length` | `value` | zeros, ones, twos | `key` | first seen at length | `best` afterwards |
|---|---|---|---|---|---|
| 1 | 0 | 1, 0, 0 | (−1, −1) | — | 0 |
| 2 | 1 | 1, 1, 0 | (0, −1) | — | 0 |
| 3 | 0 | 2, 1, 0 | (−1, −2) | — | 0 |
| 4 | 2 | 2, 1, 1 | (−1, −1) | 1 | 3 |
| 5 | 1 | 2, 2, 1 | (0, −1) | 2 | 3 |
| 6 | 2 | 2, 2, 2 | (0, 0) | 0 | 6 |

The key (0, 0) returns at the end, so the whole array is balanced. The time is $O(n)$ for a fixed number of kinds.

**Exercise 111.8.** Count the subarrays whose product is strictly less than $k$, for positive integers.

*Solution.* With positive integers, a longer block has a product that is at least as large. So "product below `k`" is monotone, and a window works. As in the counting problems of the main text, all starts from `left` to `right` are valid. For $k\le1$ no block qualifies, and this must be tested first, because otherwise the inner loop would remove everything and run past the end.

```python
def count_product_below(nums, k):
    if k <= 1:
        return 0
    product = 1
    left = 0
    total = 0
    for right, value in enumerate(nums):
        product *= value
        while product >= k:
            product //= nums[left]
            left += 1
        total += right - left + 1
    return total


compare(count_product_below,
        lambda a, k: count_blocks(a, lambda b: math.prod(b) < k),
        lambda: (random_list(1, 6, 10), rng.randint(0, 60)))
```

For `[10, 5, 2, 6]` and `k = 100`:

| `right` | window afterwards | `product` | new blocks | `total` afterwards |
|---|---|---|---|---|
| 0 | `[10]` | 10 | 1 | 1 |
| 1 | `[10, 5]` | 50 | 2 | 3 |
| 2 | `[5, 2]` | 10 | 2 | 5 |
| 3 | `[5, 2, 6]` | 60 | 3 | 8 |

The integer division is exact, because `nums[left]` is a factor of the product. The time is $O(n)$.

**Exercise 111.9.** Return the minimum number of characters to delete from `s` so that no two adjacent characters are equal, and explain why a greedy one-pass solution is optimal.

*Solution.* Look at the longest groups of equal neighbours, such as "aaa". From a group of length $m$, at least $m-1$ characters must go, since two that stay would become neighbours. Deleting exactly $m-1$ is enough, because different groups that follow each other have different characters. So the answer is the number of positions whose character equals the one before.

```python
def deletions_no_adjacent(text):
    deletions = 0
    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            deletions += 1
    return deletions


def deletions_slow(text):
    for kept in range(len(text), -1, -1):
        for chosen in itertools.combinations(text, kept):
            if all(a != b for a, b in zip(chosen, chosen[1:])):
                return len(text) - kept


assert deletions_no_adjacent("aaabb") == 3
compare(deletions_no_adjacent, deletions_slow, lambda: (random_text("ab", 8),))
```

In "aaabb", the positions 1, 2 and 4 repeat the character before them, so 3 deletions leave "ab". The time is $O(n)$.

**Exercise 111.10.** For an array with all values in $1..n$ and length $n$, find all values that appear twice, in $O(n)$ time and $O(1)$ extra space (the array may be modified). Then find all values that do *not* appear, with the same method.

*Solution.* The first part is worked out under "Find repeated values by sign marking". For the second part, mark in the same way, but ask at the end which marks are missing: if the element at index `i` is still positive, the value `i + 1` never occurred.

```python
def find_absent(nums):
    for i in range(len(nums)):
        home = abs(nums[i]) - 1
        nums[home] = -abs(nums[home])
    absent = [i + 1 for i in range(len(nums)) if nums[i] > 0]
    for i in range(len(nums)):
        nums[i] = abs(nums[i])
    return absent


assert find_absent([4, 3, 2, 4]) == [1]
compare(find_absent, lambda a: missing_and_repeated_slow(a)[0], values_in_range)
```

For `[4, 3, 2, 4]`, the marks turn the array into `[4, -3, -2, -4]`. Index 0 is still positive, so 1 is absent. The expression `-abs(...)` keeps a mark that is already there. A plain change of the sign would remove it at the second 4.

## Reference problem bank: arrays, hashing, two pointers, sliding windows, and binary search

This bank began as a separate collection. Its problems on arrays, hashing, pointers and windows are now worked out in the main text, each at one place. The table says where. Below it stand the problems on binary search, which the main text does not contain.

| Problem | Heading in this chapter |
|---|---|
| Two Sum, Group Anagrams | "Two Sum", "Group Anagrams" |
| Subarray sum equals k, also with XOR | "Subarray Sum Equals K" |
| Product of array except self | "Product of Array Except Self" |
| Difference arrays | "Difference arrays" |
| Two Sum on sorted input, Three Sum | "Two Sum on a sorted array", "3Sum" |
| Container with most water | "Container With Most Water" |
| Removing duplicates, moving zeroes | "Remove Duplicates from a Sorted Array", "Move Zeroes" |
| Dutch national flag | "Sort Colors: the Dutch national flag" |
| Longest substring without repeating characters | the heading of this name and the one after it |
| Minimum size subarray sum, minimum window substring | the headings of these names |
| Longest repeating character replacement | the heading of this name |
| Maximum subarray, maximum product subarray | "Maximum Subarray", "Maximum Product Subarray" |

One rule from the old collection is worth repeating. A dictionary of prefix sums answers "how many" if it stores counts, and "how long" if it stores first positions.

#### Binary search

Binary search belongs to Chapter 113, where the ideas are developed slowly. Here we work through the most frequent interview problems with one template, so that this bank is complete.

**One template.** Many questions have this form: a condition is false for all small numbers and true from some number on. Find the first number for which it is true. Look at the middle. If the condition is true there, the answer is the middle or something smaller. If it is false, the answer is larger than the middle. In both cases about half of the numbers are gone.

```python
def first_true(low, high, condition):
    """Smallest x with low <= x < high and condition(x), or high if none."""
    while low < high:
        middle = (low + high) // 2
        if condition(middle):
            high = middle
        else:
            low = middle + 1
    return low
```

Take the sorted array `[2, 5, 5, 8, 9]` and ask for the first position with a value of at least 5: `first_true(0, 5, lambda i: nums[i] >= 5)`.

| `low` | `high` | `middle` | is `nums[middle] >= 5`? | next range |
|---|---|---|---|---|
| 0 | 5 | 2 | 5: yes | 0 to 2 |
| 0 | 2 | 1 | 5: yes | 0 to 1 |
| 0 | 1 | 0 | 2: no | 1 to 1 |

The answer is 1. The statement that stays true is: *the answer lies between `low` and `high`, both included*, where `high` stands for "nowhere". Each round removes at least one candidate, since `middle` is smaller than `high`, so the loop ends. A range of $R$ numbers needs about $\log_2R$ rounds. To find a value in a sorted array, look for the first position with a value of at least the target, and compare. "Last position where the condition is true" is the first position where the opposite is true, minus one.

The most frequent error is `low = middle` instead of `low = middle + 1`. With `low = 3` and `high = 4` the middle is 3, and nothing changes any more: the program never ends.

```python
def position_in_sorted(nums, target):
    i = first_true(0, len(nums), lambda i: nums[i] >= target)
    if i < len(nums) and nums[i] == target:
        return i
    return -1


assert first_true(0, 0, lambda x: True) == 0
assert first_true(3, 7, lambda x: False) == 7
compare(position_in_sorted, lambda a, t: a.index(t) if t in a else -1,
        sorted_and_number)
```

**Binary search on the answer: eating speed.** Koko has piles of bananas, for example `[3, 6, 7, 11]`, and `hours = 8`. She chooses a speed of `k` bananas per hour. In each hour she eats from one pile only; if the pile has fewer than `k` left, the rest of the hour is lost. What is the smallest speed with which she finishes in time? There must be at least as many hours as piles.

Trying the speeds 1, 2, 3, … is correct and slow. A pile with 7 bananas takes 2 hours at speed 4, that is 7/4 rounded up. A higher speed never needs more hours. So the condition "finishes in time" is false for small speeds and true from some speed on, and the template finds this speed. The speeds from 1 to the largest pile suffice, since at the speed of the largest pile each pile takes one hour.

```python
def hours_needed(piles, speed):
    # -(-a // b) is a / b rounded up, without floating-point numbers.
    return sum(-(-pile // speed) for pile in piles)


def min_eating_speed(piles, hours):
    def in_time(speed):
        return hours_needed(piles, speed) <= hours

    return first_true(1, max(piles) + 1, in_time)
```

| `low` | `high` | `middle` (speed) | hours for the piles | in 8 hours? |
|---|---|---|---|---|
| 1 | 12 | 6 | 1 + 1 + 2 + 2 = 6 | yes |
| 1 | 6 | 3 | 1 + 2 + 3 + 4 = 10 | no |
| 4 | 6 | 5 | 1 + 2 + 2 + 3 = 8 | yes |
| 4 | 5 | 4 | 1 + 2 + 2 + 3 = 8 | yes |

The answer is 4. With $n$ piles and the largest pile $M$, the time is $O(n\log M)$.

**Binary search on the answer: shipping packages.** Packages with given weights must be shipped in the given order within `days` days. The ship has the same capacity every day. What is the smallest capacity? For the weights `[3, 2, 2, 4, 1, 4]` and 3 days it is 6. The condition "capacity `c` is enough" is again false for small and true for large capacities. To test one capacity, load each day as much as fits. This is optimal, because loading a package earlier never makes the later days worse. The capacity must be at least the heaviest package, and the sum of all weights is always enough.

```python
def days_needed(weights, capacity):
    days = 1
    load = 0
    for weight in weights:
        if load + weight > capacity:
            days += 1
            load = 0
        load += weight
    return days


def min_ship_capacity(weights, days):
    def enough(capacity):
        return days_needed(weights, capacity) <= days

    return first_true(max(weights), sum(weights) + 1, enough)
```

| `low` | `high` | `middle` (capacity) | days needed | in 3 days? |
|---|---|---|---|---|
| 4 | 17 | 10 | 2 | yes |
| 4 | 10 | 7 | 3 | yes |
| 4 | 7 | 5 | 4 | no |
| 6 | 7 | 6 | 3 | yes |

With 6 the days are 3 + 2, then 2 + 4, then 1 + 4. The words "smallest maximum" or "largest minimum" in a problem are a strong sign for this technique (Chapter 128). A common mistake is to start the search at 1 instead of at the heaviest package. Then `days_needed` puts a package that does not fit at all onto a new day and reports a capacity that is too small: the wrong program returns `1` for the weights `[1, 5]` and 3 days, instead of `5`.

```python
def ship_slow(weights, days):
    capacity = max(weights)
    while days_needed(weights, capacity) > days:
        capacity += 1
    return capacity


def eating_slow(piles, hours):
    speed = 1
    while hours_needed(piles, speed) > hours:
        speed += 1
    return speed


def piles_case():
    piles = random_list(1, 20, 6, shortest=1)
    return piles, rng.randint(len(piles), len(piles) + 8)


assert min_eating_speed([3, 6, 7, 11], 8) == 4
assert min_ship_capacity([3, 2, 2, 4, 1, 4], 3) == 6
compare(min_eating_speed, eating_slow, piles_case)
compare(min_ship_capacity, ship_slow,
        lambda: (random_list(1, 9, 6, shortest=1), rng.randint(1, 6)))
```

**Search in a rotated sorted array.** A sorted array of different values has been rotated by an unknown number of places, such as `[4, 5, 6, 0, 1, 2, 3]`. Find the index of a value, or −1, in $O(\log n)$ steps. The array as a whole is not sorted, but if we cut it in the middle, at least one of the two parts is. For a sorted part, two comparisons tell whether the target lies inside. If it does, continue there, otherwise in the other part.

```python
def search_rotated(nums, target):
    low = 0
    high = len(nums) - 1
    while low <= high:
        middle = (low + high) // 2
        if nums[middle] == target:
            return middle
        if nums[low] <= nums[middle]:
            # The left part, from low to middle, is sorted.
            if nums[low] <= target < nums[middle]:
                high = middle - 1
            else:
                low = middle + 1
        else:
            # The right part, from middle to high, is sorted.
            if nums[middle] < target <= nums[high]:
                low = middle + 1
            else:
                high = middle - 1
    return -1
```

For the target 6:

| `low` | `high` | `middle` (value) | sorted part | decision |
|---|---|---|---|---|
| 0 | 6 | 3 (0) | right, 0 to 3 | 6 is not inside: go left |
| 0 | 2 | 1 (5) | left, 4 to 5 | 6 is not inside: go right |
| 2 | 2 | 2 (6) | — | found |

How do we know which part is sorted? The rotated array has one place where the values fall. If it lies in the right part, the left part is sorted, and then its first value is at most its last one. The equality sign in `nums[low] <= nums[middle]` is needed when the left part consists of one element. With `<` instead, the search for 1 in `[3, 1]` returns `-1`. If values may repeat, `nums[low]`, `nums[middle]` and `nums[high]` can all be equal, nothing can be concluded, and the worst case becomes $O(n)$.

**Minimum of a rotated sorted array.** Compare the middle with the *last* element of the range. If the middle is larger, the fall lies to the right of it, and so does the minimum. Otherwise the part from the middle on is sorted, and the minimum is the middle or lies to its left.

```python
def find_min_rotated(nums):
    low = 0
    high = len(nums) - 1
    while low < high:
        middle = (low + high) // 2
        if nums[middle] > nums[high]:
            low = middle + 1
        else:
            high = middle
    return nums[low]
```

For `[4, 5, 6, 0, 1, 2, 3]`, the middle value 0 is not larger than 3, so `[4, 5, 6, 0]` remains. There the middle value 5 is larger than 0, so the search goes on with `[6, 0]`. The middle is now 6, larger than 0, and only 0 remains. Comparing with the *first* element does not work: in `[1, 2, 3]`, which is not rotated, the middle is larger than the first element, and in `[2, 3, 1]` too, but the minimum is on the left in one case and on the right in the other.

```python
def rotated_case():
    nums = sorted(rng.sample(range(30), rng.randint(1, 10)))
    cut = rng.randrange(len(nums))
    return nums[cut:] + nums[:cut], rng.randint(0, 30)


assert search_rotated([], 5) == -1
compare(search_rotated, lambda a, t: a.index(t) if t in a else -1, rotated_case)
compare(lambda a, t: find_min_rotated(a), lambda a, t: min(a), rotated_case)
```

**A sorted matrix.** Suppose each row is sorted, and each row begins with a larger number than the one with which the row above ends. Written one after another, the rows form one sorted array. The element number `k` of this array stands in row `k // columns` and column `k % columns`. So no copying is needed.

```python
def search_flat_matrix(matrix, target):
    if not matrix or not matrix[0]:
        return False
    columns = len(matrix[0])
    cells = len(matrix) * columns

    def value(k):
        return matrix[k // columns][k % columns]

    k = first_true(0, cells, lambda k: value(k) >= target)
    return k < cells and value(k) == target
```

For the rows `[1, 3, 5]` and `[7, 9, 11]` and the target 9, the search looks at k = 3 (value 7), k = 5 (value 11) and k = 4 (value 9), and the first number with a value of at least 9 is k = 4, in row 1 and column 1. The time is $O(\log(mn))$. If only the rows and the columns are sorted, but not the whole, use the walk from the corner, under "Search in a matrix with sorted rows and columns".

```python
def flat_matrix_case():
    rows = rng.randint(1, 4)
    columns = rng.randint(1, 4)
    values = sorted(rng.sample(range(40), rows * columns))
    matrix = [values[i * columns:(i + 1) * columns] for i in range(rows)]
    return matrix, rng.randint(0, 40)


compare(search_flat_matrix, contains, flat_matrix_case)
```

**Median of two sorted arrays.** The median of a sorted list is its middle element, or the mean of the two middle ones if the length is even. Find the median of all elements of two sorted arrays. For `[1, 3, 8]` and `[2, 7, 9, 10]` the sorted union is 1, 2, 3, 7, 8, 9, 10, and the median is 7. Merging needs $O(m+n)$ steps. A better solution is asked for: $O(\log\min(m,n))$.

The median divides the union into a smaller half and a larger half. So let us look for this division. Cut the first array at `i` and the second at `j`. The elements before the cuts form the left side, and it should contain half of all elements, rounded up. So `i` determines `j`: `j = half - i`. The division is right if every element on the left is at most every element on the right. Inside each array this is clear. Only the two crosswise comparisons remain.

```python
def median_two_sorted(a, b):
    if len(a) > len(b):
        # Cut the shorter array, so that j is never outside the longer one.
        a, b = b, a
    total = len(a) + len(b)
    half = (total + 1) // 2
    low = 0
    high = len(a)
    while True:
        i = (low + high) // 2
        j = half - i
        # An empty side gets a value that never disturbs a comparison.
        a_left = a[i - 1] if i > 0 else -math.inf
        a_right = a[i] if i < len(a) else math.inf
        b_left = b[j - 1] if j > 0 else -math.inf
        b_right = b[j] if j < len(b) else math.inf
        if a_left > b_right:
            # Too much of a is on the left side.
            high = i - 1
        elif b_left > a_right:
            low = i + 1
        else:
            break
    if total % 2 == 1:
        return max(a_left, b_left)
    return (max(a_left, b_left) + min(a_right, b_right)) / 2
```

| `i` | `j` | left side | right side | crosswise check |
|---|---|---|---|---|
| 1 | 3 | `[1]` and `[2, 7, 9]` | `[3, 8]` and `[10]` | 9 > 3: `i` too small |
| 2 | 2 | `[1, 3]` and `[2, 7]` | `[8]` and `[9, 10]` | 3 ≤ 9 and 7 ≤ 8: right |

With the cuts at 2 and 2, the left side contains 1, 3, 2, 7 and the right side 8, 9, 10. The largest element on the left is the median, 7. Why does binary search work? If `a[i - 1]` is larger than `b[j]`, a larger `i` makes `a[i - 1]` larger and `b[j]` smaller, so it would be worse. The same holds in the other direction. At least one of the arrays must have an element; the median of nothing does not exist.

```python
def median_slow(a, b):
    values = sorted(a + b)
    middle = len(values) // 2
    if len(values) % 2 == 1:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2


assert median_two_sorted([], [5]) == 5
compare(median_two_sorted, median_slow,
        lambda: (sorted(random_list(-9, 9, 6)),
                 sorted(random_list(-9, 9, 6, shortest=1))))
```

**Real-valued answers.** If the answer is a real number, there is no "next candidate", so the borders are set to `middle` itself. A square root is the smallest number whose square is at least `x`.

```python
def square_root(x):
    low = 0.0
    high = max(1.0, x)
    for _ in range(100):
        middle = (low + high) / 2
        if middle * middle < x:
            low = middle
        else:
            high = middle
    return high


assert abs(square_root(2.0) - math.sqrt(2)) < 1e-12
assert abs(square_root(1e-6) - 1e-3) < 1e-12
```

For `x = 2` the interval starts as 0 to 2. The middle 1 has the square 1, which is too small, so the interval becomes 1 to 2. The middle 1.5 has the square 2.25, so it becomes 1 to 1.5, and so on. Use a fixed number of rounds and not `while high - low > eps`. Floating-point numbers have gaps, and for large numbers the interval may never become shorter than `eps`. After 100 halvings, the precision of a double is exhausted for all inputs of ordinary size.

## Graded practice: arrays, hashing, windows and prefix sums

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes are common in published question collections. Where a collection names a company, we say so, but we could not confirm where a question was really asked. Try each one before reading its solution, and say aloud what stays true in every round before you write code.

### Warm-up

**Exercise 111.11.** An array has five elements. How many nonempty subarrays does it have? How many of them contain the element at index 2?

*Solution.* There are 5 · 6 / 2 = 15. A subarray that contains index 2 can start at 0, 1 or 2 and end at 2, 3 or 4, so there are 3 · 3 = 9. In general, the element at index $i$ of an array with $n$ elements lies in $(i+1)(n-i)$ subarrays. This gives, for example, the sum of the sums of *all* subarrays in one pass: add $a_i(i+1)(n-i)$ over all $i$.

```python
def sum_of_all_subarrays(nums):
    n = len(nums)
    return sum(value * (i + 1) * (n - i) for i, value in enumerate(nums))


assert sum_of_all_subarrays([4, 7, 1]) == 4 * 3 + 7 * 4 + 1 * 3
compare(sum_of_all_subarrays, lambda a: sum(sum(b) for b in blocks(a)),
        lambda: (random_list(-5, 5, 8),))
```

**Exercise 111.12.** For `nums = [4, 1, 9, 4]` and target 8, trace the one-pass Two Sum. Then explain what goes wrong if all elements are first stored in a dictionary from value to index and the lookup is done afterwards.

*Solution.* Read 4 (partner 4, not there; store index 0), read 1 (partner 7), read 9 (partner −1), read 4 (partner 4, found at index 0). The answer is (0, 3). If everything is stored first, the second 4 overwrites the first, and the dictionary contains `4: 3`. The lookup for index 0 then finds index 3, which is right. But the lookup for index 3 finds index 3 itself. For an array such as `[4, 1, 9]` the lookup at index 0 finds itself too, and there is no right pair at all. The version with two passes must check that the two indices differ.

**Exercise 111.13.** Write the prefix sums of $[2,-1,3,-2]$. Use them to find the sum of the elements at indices 1 to 2 and the number of subarrays with sum 2.

*Solution.* The prefix sums are `[0, 2, 1, 4, 2]`. The sum of the indices 1 to 2 is entry 3 minus entry 1: 4 − 2 = 2. A subarray with sum 2 is a pair of entries, the later minus the earlier, with the difference 2. The pairs of positions are (0, 1), (0, 4) and (1, 3), so there are three: `[2]`, the complete array, and `[-1, 3]`.

**Exercise 111.14.** What integers are XLIX and CDXLIV? Why does the rule "look at the next symbol" never need to look two symbols ahead?

*Solution.* XLIX is −10 + 50 − 1 + 10 = 49. CDXLIV is −100 + 500 − 10 + 50 − 1 + 5 = 444. In a valid numeral only a single smaller symbol is subtracted, and it stands directly before the larger one. So the right neighbour contains all the information.

**Exercise 111.15.** Someone uses a sliding window to find the longest subarray with sum at most 3 in $[4,-2,1]$. What does it return, and what is the right answer?

*Solution.* Reading 4 makes the sum 4, and the window drops it. The remaining window `[-2, 1]` has length 2, which is returned. The complete array has sum 3 and length 3. The 4 was thrown away because the window was invalid with it, but a later negative number would have repaired that window.

### Interview level

**Exercise 111.16 (coding).** Given positive integers and a number $x$, you may repeatedly remove an element from either end of the array and subtract it from $x$. Return the smallest number of removals that bring $x$ to exactly 0, or −1 if it is impossible.

*Solution.* Trying both ends at each step doubles the possibilities each time. Look at what *remains* instead: a middle block whose sum is the total minus $x$. Removing the fewest elements means keeping the longest such block. The numbers are positive, so a window finds it: shrink while the sum is too large, and then check whether it is exact.

```python
def min_removals(nums, x):
    keep = sum(nums) - x
    if keep < 0:
        return -1
    if keep == 0:
        # Everything must be removed; the kept block is empty.
        return len(nums)
    longest = -1
    left = 0
    total = 0
    for right, value in enumerate(nums):
        total += value
        while total > keep:
            total -= nums[left]
            left += 1
        if total == keep:
            longest = max(longest, right - left + 1)
    if longest == -1:
        return -1
    return len(nums) - longest


def min_removals_slow(nums, x):
    n = len(nums)
    counts = []
    for front in range(n + 1):
        for back in range(n + 1 - front):
            if sum(nums[:front]) + sum(nums[n - back:]) == x:
                counts.append(front + back)
    return min(counts, default=-1)


assert min_removals([1, 1, 4, 2, 3], 5) == 2
compare(min_removals, min_removals_slow,
        lambda: (random_list(1, 6, 8), rng.randint(0, 25)))
```

For `[1, 1, 4, 2, 3]` and $x=5$, the total is 11, so the kept block must have the sum 6.

| `right` | window after shrinking | `total` | sum 6? | `longest` afterwards |
|---|---|---|---|---|
| 0 | `[1]` | 1 | no | — |
| 1 | `[1, 1]` | 2 | no | — |
| 2 | `[1, 1, 4]` | 6 | yes | 3 |
| 3 | `[4, 2]` | 6 | yes | 3 |
| 4 | `[2, 3]` | 5 | no | 3 |

The longest block with sum 6 is `[1, 1, 4]`, so 5 − 3 = 2 elements are removed, the 2 and the 3. The time is $O(n)$.

**Exercise 111.17 (coding).** Return every starting index in `text` where an anagram of `pattern` begins. The alphabet is lowercase letters. Can you make each step cost less than comparing two complete tables of counts?

*Solution.* In "Permutation in String" we kept two tables. One is enough: `extra[c]` is the count of `c` in the window minus its count in the pattern. Keep also the number of letters whose entry is not 0. Only the entering and the leaving letter change, so each step takes constant time. An anagram is found when no letter differs.

```python
def anagram_starts(pattern, text):
    extra = Counter(pattern)
    for char in extra:
        extra[char] = -extra[char]
    differing = len(extra)
    starts = []
    for right, char in enumerate(text):
        if extra[char] == 0:
            differing += 1
        extra[char] += 1
        if extra[char] == 0:
            differing -= 1
        if right >= len(pattern):
            old = text[right - len(pattern)]
            if extra[old] == 0:
                differing += 1
            extra[old] -= 1
            if extra[old] == 0:
                differing -= 1
        if differing == 0:
            starts.append(right - len(pattern) + 1)
    return starts


def anagram_starts_slow(pattern, text):
    size = len(pattern)
    return [i for i in range(len(text) - size + 1)
            if sorted(text[i:i + size]) == sorted(pattern)]


assert anagram_starts("abc", "cbaebabacd") == [0, 6]
compare(anagram_starts, anagram_starts_slow,
        lambda: (random_text("abc", 4, shortest=1), random_text("abc", 12)))
```

For the pattern "ab" and the text "cab":

| `right` | enters | leaves | `extra` afterwards | `differing` |
|---|---|---|---|---|
| 0 | c | — | a: −1, b: −1, c: 1 | 3 |
| 1 | a | — | a: 0, b: −1, c: 1 | 2 |
| 2 | b | c | a: 0, b: 0, c: 0 | 0 |

After the last step only `a` and `b` are in the window, each once, and the start 1 is reported.

**Exercise 111.18 (coding).** Given distinct points with integer coordinates, return the largest number of them on one straight line. Do not use floating-point slopes.

*Solution.* Take one point as the starting point and find the direction to every point after it with `direction_key`, from "Designing keys". Points with the same key lie on one line through the starting point. The largest group, plus the starting point, is the best line whose first point is this one. Every line has a first point, so trying all starting points finds the best line.

```python
def max_points_on_line(points):
    if not points:
        return 0
    best = 1
    for i, (x0, y0) in enumerate(points):
        in_direction = Counter()
        for x, y in points[i + 1:]:
            key = direction_key(x - x0, y - y0)
            in_direction[key] += 1
            best = max(best, in_direction[key] + 1)
    return best


def max_points_slow(points):
    best = min(len(points), 2)
    for (a, b), (c, d) in itertools.combinations(points, 2):
        on_line = sum((c - a) * (y - b) == (d - b) * (x - a) for x, y in points)
        best = max(best, on_line)
    return best


def points_case():
    grid = [(x, y) for x in range(-3, 4) for y in range(-3, 4)]
    return (rng.sample(grid, rng.randint(0, 9)),)


compare(max_points_on_line, max_points_slow, points_case, trials=200)
```

For the points (0, 0), (2, 4), (1, 3) and (3, 6), the keys seen from (0, 0) are (1, 2), (1, 3) and (1, 2). The key (1, 2) occurs twice, so three points lie on one line. There are $O(n^2)$ pairs, and each needs one greatest common divisor, which takes about as many steps as the coordinates have digits.

**Exercise 111.19 (coding).** The constant-space version of set matrix zeroes stores its marks inside the matrix (see "Set Matrix Zeroes"). Use the same idea for the Game of Life: every cell of a board is 1 (alive) or 0 (dead) and has up to eight neighbours. A living cell stays alive if it has two or three living neighbours. A dead cell becomes alive if it has exactly three. All cells change at the same moment. Calculate the next board in place, with constant extra memory.

*Solution.* If a cell is changed at once, its neighbours see the new state instead of the old one. But a cell uses only one bit of its number. Store the new state in the second bit: add 2 if the cell will be alive. The old state remains readable as the remainder modulo 2. In a second pass, divide every number by 2, which leaves the new state.

```python
def game_of_life(board):
    rows = len(board)
    columns = len(board[0])
    for i in range(rows):
        for j in range(columns):
            neighbours = 0
            for a in range(max(0, i - 1), min(rows, i + 2)):
                for b in range(max(0, j - 1), min(columns, j + 2)):
                    if (a, b) != (i, j):
                        neighbours += board[a][b] % 2
            alive = board[i][j] % 2 == 1
            if neighbours == 3 or (alive and neighbours == 2):
                board[i][j] += 2
    for row in board:
        for j in range(columns):
            row[j] //= 2
    return board


def game_of_life_copy(board):
    rows = len(board)
    columns = len(board[0])
    alive = {(i, j) for i in range(rows) for j in range(columns) if board[i][j]}
    result = [[0] * columns for _ in range(rows)]
    for i, j in itertools.product(range(rows), range(columns)):
        near = sum((i + a, j + b) in alive
                   for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0))
        result[i][j] = int(near == 3 or (near == 2 and (i, j) in alive))
    return result


assert game_of_life([[0, 1, 0], [0, 1, 0], [0, 1, 0]]) == [
    [0, 0, 0], [1, 1, 1], [0, 0, 0]]
compare(game_of_life, game_of_life_copy, lambda: (random_matrix(0, 1, 5),),
        trials=200)
```

Take the column of three living cells in the example. The middle one has two living neighbours and stays alive: 1 becomes 3. The upper and the lower one have one neighbour and die: 1 stays 1, and 1 divided by 2 is 0. The two cells beside the middle have three neighbours and are born: 0 becomes 2. After the first pass the board is `[[0, 1, 0], [2, 3, 2], [0, 1, 0]]`, and after the division the middle row is alive. The time is $O(mn)$.

**Exercise 111.20 (coding).** Are there two different indices at most $k$ apart whose values differ by at most $t$? Aim for expected linear time.

*Solution.* Checking the last `k` elements each time costs $O(nk)$. The set from Contains Duplicate finds only *equal* values. To find *close* values, divide the number line into boxes of width `t + 1`, so that a box contains `t + 1` neighbouring integers. Two values in the same box differ by at most `t`. Two values that differ by at most `t` lie in the same box or in neighbouring ones. So it is enough to look into three boxes. Each box holds at most one of the last `k` values, because a second one would already have been the answer.

```python
def has_close_pair(nums, k, t):
    if k <= 0 or t < 0:
        return False
    width = t + 1
    value_in = {}
    for i, value in enumerate(nums):
        box = value // width
        for other in (box - 1, box, box + 1):
            if other in value_in and abs(value_in[other] - value) <= t:
                return True
        value_in[box] = value
        if i >= k:
            del value_in[nums[i - k] // width]
    return False


def close_pair_slow(nums, k, t):
    pairs = itertools.combinations(range(len(nums)), 2)
    return any(j - i <= k and abs(nums[i] - nums[j]) <= t for i, j in pairs)


compare(has_close_pair, close_pair_slow,
        lambda: (random_list(-15, 15, 8), rng.randint(0, 4), rng.randint(0, 4)))
```

For `[1, 9, 5, 12, 7]`, `k = 2` and `t = 2`, the boxes have the width 3.

| `i` | `value` | `box` | `value_in` before | values in the three boxes |
|---|---|---|---|---|
| 0 | 1 | 0 | empty | none |
| 1 | 9 | 3 | `{0: 1}` | none |
| 2 | 5 | 1 | `{0: 1, 3: 9}` | 1 (distance 4) |
| 3 | 12 | 4 | `{3: 9, 1: 5}` | 9 (distance 3) |
| 4 | 7 | 2 | `{1: 5, 4: 12}` | 5 (distance 2) |

The values 5 and 7 are two places apart and differ by 2. They lie in neighbouring boxes. Python's `//` rounds down for negative numbers too. In a language that rounds towards zero, the box around 0 would be almost twice as wide and would give false answers.

**Exercise 111.21 (coding).** You need the mean of a grey image inside many axis-aligned boxes of different sizes. Compute each mean in constant time after one pass, and use no loop over pixels.

*Solution.* This is the two-dimensional prefix sum, called an **integral image** in computer vision. With NumPy, put a row and a column of zeros in front and take cumulative sums along both directions.

```python
import numpy as np


def box_means(image, boxes):
    """boxes: rows (top, left, bottom, right); bottom and right are excluded."""
    padded = np.pad(np.asarray(image, dtype=np.int64), ((1, 0), (1, 0)))
    table = padded.cumsum(axis=0).cumsum(axis=1)
    top, left, bottom, right = np.asarray(boxes).T
    total = (table[bottom, right] - table[top, right]
             - table[bottom, left] + table[top, left])
    return total / ((bottom - top) * (right - left))


assert box_means([[1, 2, 3], [4, 5, 6], [7, 8, 9]], [(1, 1, 3, 3)])[0] == 7
image = np.random.default_rng(0).integers(0, 256, (30, 40))
boxes = [(0, 0, 30, 40), (3, 5, 4, 6), (10, 20, 17, 29)]
direct = [image[a:c, b:d].mean() for a, b, c, d in boxes]
assert np.allclose(box_means(image, boxes), direct)
```

For the matrix with the rows `[1, 2, 3]`, `[4, 5, 6]`, `[7, 8, 9]`, the block of 5, 6, 8 and 9 has the sum 45 − 6 − 12 + 1 = 28 and the mean 28 / 4 = 7. Use 64-bit integers for the sums: a 4000 by 4000 image with values up to 255 can reach $4.08\times10^9$, which does not fit in a signed 32-bit integer. For floating-point images, subtracting two large sums can lose precision in small boxes. (The name `boxes` in this program is unrelated to the boxes of the last exercise.)

**Exercise 111.22 (debugging).** A candidate writes this function for the longest subarray with sum exactly $k$. It passes on positive inputs. Find an input on which it fails and correct it.

```python
# fragment
seen = {0: -1}
total = 0
best = 0
for i, value in enumerate(nums):
    total += value
    seen[total] = i
    if total - k in seen:
        best = max(best, i - seen[total - k])
```

*Solution.* The line `seen[total] = i` overwrites the first position of a prefix sum. With positive numbers no prefix sum repeats, so nothing shows. Take `[1, -1, 3]` and $k=3$. The sums are 1, 0, 3. After the second element, `seen[0]` changes from −1 to 1, and the answer becomes 1, although the complete array has sum 3. Store the position only if the sum is new. There is a second fault: storing before checking makes $k=0$ match the current position itself with length 0. That is harmless for a maximum but wrong for a count, so check first. The correct program is `longest_sum_k`, under "Longest subarray with sum k".

**Exercise 111.23 (coding, hard).** Find the largest average over all subarrays of length at least $k$, to a precision of $10^{-6}$.

*Solution.* Ask an easier question first: is there such a block with an average of at least `x`? The average is at least `x` exactly if the sum of the elements, each reduced by `x`, is at least 0. Take prefix sums of the reduced values. For each end `j`, the best start is the smallest prefix sum among the positions up to `j - k`, which one running minimum maintains. If `x` grows, the answer changes once from yes to no. So halve the interval for `x`, as for the square root above.

```python
def average_reachable(nums, k, x):
    prefix = [0.0]
    lowest_start = math.inf
    for length, value in enumerate(nums, start=1):
        prefix.append(prefix[-1] + value - x)
        if length >= k:
            lowest_start = min(lowest_start, prefix[length - k])
            if prefix[length] >= lowest_start:
                return True
    return False


def max_average(nums, k):
    low = min(nums)
    high = max(nums)
    for _ in range(60):
        middle = (low + high) / 2
        if average_reachable(nums, k, middle):
            low = middle
        else:
            high = middle
    return low


def max_average_slow(nums, k):
    return max(sum(b) / len(b) for b in blocks(nums) if len(b) >= k)


assert abs(max_average([1, 12, -5, -6, 50, 3], 4) - 12.75) < 1e-6


def average_case():
    nums = random_list(-9, 9, 8, shortest=1)
    return nums, rng.randint(1, len(nums))


compare(lambda a, k: abs(max_average(a, k) - max_average_slow(a, k)) < 1e-6,
        lambda a, k: True, average_case, trials=200)
```

For `[1, 12, -5, -6, 50, 3]` and `k = 4`, ask for `x = 12`. The reduced values are −11, 0, −17, −18, 38 and −9, and the prefix sums 0, −11, −11, −28, −46, −8 and −17. For the end 5 the possible starts are 0 and 1, with the smallest prefix sum −11. Since −8 is at least −11, the answer is yes: the block `[12, -5, -6, 50]` has the average 51 / 4 = 12.75. For `x = 13` no end succeeds. The running time is $O(n\log(R/\epsilon))$, where $R$ is the range of the values and $\epsilon$ the precision.

**Exercise 111.24 (coding).** Count the different pairs of *values* that add up to $k$. Repeated values do not give additional pairs, and a pair of two equal values counts only if the value occurs at least twice. *(Reported: eBay, PracHub, 2026, in our wording.)*

*Solution.* Count how often each value occurs and go through the *different* values. To count each pair only once, look at it from its smaller member. The pair of equal values is a separate case.

```python
def count_value_pairs(nums, k):
    times = Counter(nums)
    pairs = 0
    for value in times:
        partner = k - value
        if value < partner and partner in times:
            pairs += 1
        elif value == partner and times[value] >= 2:
            pairs += 1
    return pairs


def value_pairs_slow(nums, k):
    pairs = itertools.combinations(sorted(nums), 2)
    return len({pair for pair in pairs if sum(pair) == k})


assert count_value_pairs([1, 5, 3, 3, 3], 6) == 2
compare(count_value_pairs, value_pairs_slow, number_and_list)
```

For `[1, 5, 3, 3, 3]` and `k = 6`, the value 1 finds its larger partner 5. The value 5 has the partner 1, which is smaller, so nothing is counted. The value 3 is its own partner and occurs three times, so it counts once. The answer is 2. The time is $O(n)$ expected.

**Exercise 111.25 (coding).** Count the subarrays with sum $k$ if all numbers are *positive* and $k$ is positive, with constant extra memory. *(Reported as a follow-up question: TikTok, PracHub, 2026, in our wording.)*

*Solution.* With positive numbers, the sum grows with every element that enters and falls with every one that leaves. For one right end, the sums of the blocks that end there are all different, so at most one block has the sum `k`. The window shrinks while its sum is too large. Then it either has the sum `k` or it has not.

```python
def count_sum_k_positive(nums, k):
    left = 0
    total = 0
    found = 0
    for right in range(len(nums)):
        total += nums[right]
        while total > k:
            total -= nums[left]
            left += 1
        if total == k:
            found += 1
    return found


compare(count_sum_k_positive, count_sum_k_slow,
        lambda: (random_list(1, 5, 10), rng.randint(1, 12)))
```

For `[1, 2, 3, 3]` and `k = 6`: after the first 3 the sum is 6, which counts. After the second 3 it is 9; the 1 and the 2 leave, the sum is 6 again, and the count becomes 2. If zeros are allowed, this program is wrong, because then several starts can give the same sum: for `[0, 1]` and `k = 1` it returns 1 instead of 2. The difference of two "at most" counts, `count_sum_exactly`, handles zeros.

**Exercise 111.26 (coding).** Return the common values of two sorted lists, each as often as it occurs in both.

*Solution.* Use one pointer for each list. If the two values are equal, take the value and move both. Otherwise the smaller value cannot occur in the rest of the other list, where all values are at least as large as the present one. So move past it.

```python
def common_values(first, second):
    i = 0
    j = 0
    common = []
    while i < len(first) and j < len(second):
        if first[i] == second[j]:
            common.append(first[i])
            i += 1
            j += 1
        elif first[i] < second[j]:
            i += 1
        else:
            j += 1
    return common


compare(common_values,
        lambda a, b: sorted((Counter(a) & Counter(b)).elements()),
        lambda: (sorted(random_list(0, 6, 8)), sorted(random_list(0, 6, 8))))
```

For `[1, 2, 2, 5]` and `[2, 2, 3, 5]`:

| `first[i]` | `second[j]` | what happens | `common` afterwards |
|---|---|---|---|
| 1 | 2 | first is smaller: move `i` | `[]` |
| 2 | 2 | equal: take it, move both | `[2]` |
| 2 | 2 | equal: take it, move both | `[2, 2]` |
| 5 | 3 | second is smaller: move `j` | `[2, 2]` |
| 5 | 5 | equal: take it, move both | `[2, 2, 5]` |

The time is $O(m+n)$. If one list is much shorter, look up each of its elements in the long list by binary search instead. For unsorted lists, count one of them in a dictionary.

**Exercise 111.27 (coding).** A vector with many zeros is stored as a list of pairs (index, value) for its nonzero entries, sorted by index. Calculate the dot product of two such vectors. *(Reported: Meta, PracHub, 2026, in our wording.)*

*Solution.* Only indices that occur in *both* lists contribute. Finding them is the last exercise, with the indices as the sorted values.

```python
def sparse_dot(first, second):
    i = 0
    j = 0
    total = 0
    while i < len(first) and j < len(second):
        index_a, value_a = first[i]
        index_b, value_b = second[j]
        if index_a == index_b:
            total += value_a * value_b
            i += 1
            j += 1
        elif index_a < index_b:
            i += 1
        else:
            j += 1
    return total


def sparse(vector):
    return [(i, value) for i, value in enumerate(vector) if value != 0]


def two_vectors():
    n = rng.randint(0, 9)
    return ([rng.randint(-2, 2) for _ in range(n)],
            [rng.randint(-2, 2) for _ in range(n)])


compare(lambda a, b: sparse_dot(sparse(a), sparse(b)),
        lambda a, b: sum(x * y for x, y in zip(a, b)), two_vectors)
```

For `[(0, 2), (3, 4), (7, 1)]` and `[(3, 5), (6, 9), (7, 3)]`, the index 0 is smaller than 3, so the first pointer moves. At 3 both agree and give 4 · 5 = 20. Then 7 meets 6, and the second pointer moves. At 7 both agree and give 1 · 3 = 3. The result is 23. With $p$ and $q$ nonzero entries the time is $O(p+q)$. If one vector has far fewer entries, a dictionary of the longer one or binary search in it is faster.

**Exercise 111.28 (coding).** Now each vector is stored in **run-length encoding**, as a list of pairs (value, number of repetitions). Calculate the dot product without writing out the runs, which can be very long. *(Reported: Meta, PracHub, 2026, in our wording.)*

*Solution.* Lay the two vectors side by side. As long as neither run ends, all products are equal. So take the shorter of the two remaining lengths, add `value_a * value_b * length` at once, and go to the next run where one is used up.

```python
def run_length_dot(first, second):
    i = 0
    j = 0
    # How many elements of the present runs have not been used yet.
    left_a = first[0][1] if first else 0
    left_b = second[0][1] if second else 0
    total = 0
    while i < len(first) and j < len(second):
        length = min(left_a, left_b)
        total += first[i][0] * second[j][0] * length
        left_a -= length
        left_b -= length
        if left_a == 0:
            i += 1
            left_a = first[i][1] if i < len(first) else 0
        if left_b == 0:
            j += 1
            left_b = second[j][1] if j < len(second) else 0
    return total


def run_length_encode(vector):
    return [(value, len(list(group))) for value, group in itertools.groupby(vector)]


compare(lambda a, b: run_length_dot(run_length_encode(a), run_length_encode(b)),
        lambda a, b: sum(x * y for x, y in zip(a, b)), two_vectors)
```

For `[(2, 3), (1, 2)]`, which means 2, 2, 2, 1, 1, and `[(5, 1), (3, 4)]`, which means 5, 3, 3, 3, 3:

| run of the first | run of the second | `length` | added | `total` afterwards |
|---|---|---|---|---|
| value 2, 3 left | value 5, 1 left | 1 | 2 · 5 · 1 = 10 | 10 |
| value 2, 2 left | value 3, 4 left | 2 | 2 · 3 · 2 = 12 | 22 |
| value 1, 2 left | value 3, 2 left | 2 | 1 · 3 · 2 = 6 | 28 |

Each round finishes at least one run, so with $p$ and $q$ runs there are at most $p+q$ rounds, however long the runs are.

**Exercise 111.29 (coding).** A word can be abbreviated by replacing groups of letters by their number, as in "i12iz4n" for "internationalization". Does an abbreviation fit a word? Numbers must not begin with 0. *(Reported: Meta, PracHub, 2026, in our wording; the rule about zeros is our addition.)*

*Solution.* Use one pointer in the word and one in the abbreviation. A letter must agree with the word. A number is read completely, digit by digit, and then moves the pointer in the word forward by this amount. At the end both must have arrived exactly at the end.

```python
def abbreviation_fits(word, short):
    i = 0
    j = 0
    while j < len(short):
        if short[j].isdigit():
            if short[j] == "0":
                return False
            number = 0
            while j < len(short) and short[j].isdigit():
                number = 10 * number + int(short[j])
                j += 1
            i += number
        else:
            if i >= len(word) or word[i] != short[j]:
                return False
            i += 1
            j += 1
    return i == len(word)


def all_abbreviations(word):
    results = set()
    for kept in itertools.product((True, False), repeat=len(word)):
        text = ""
        for keep, group in itertools.groupby(zip(kept, word), key=lambda p: p[0]):
            letters = [char for _, char in group]
            text += "".join(letters) if keep else str(len(letters))
        results.add(text)
    return results


assert abbreviation_fits("internationalization", "i12iz4n")
assert not abbreviation_fits("apple", "a2e")
assert not abbreviation_fits("a", "01")
for short in map("".join, itertools.product("ab123", repeat=3)):
    # Two numbers in a row are read as one, so "12" means twelve.
    assert abbreviation_fits("abab", short) == (short in all_abbreviations("abab"))
```

For "apple" and "a2e": the `a` agrees, and `i` becomes 1. The number 2 moves `i` to 3. The `e` is compared with the letter at index 3, which is `l`, so the answer is no. The time is linear in the two lengths.

**Exercise 111.30 (coding).** An array is sorted and can contain negative numbers. Return the squares of all elements in sorted order, in linear time.

*Solution.* The squares of `[-4, -1, 0, 3, 10]` are 16, 1, 0, 9, 100. They fall first and then grow, so the largest square stands at one of the two ends. Compare both ends, write the larger square to the last free place of the result, and move that pointer inwards.

```python
def sorted_squares(nums):
    result = [0] * len(nums)
    left = 0
    right = len(nums) - 1
    for write in range(len(nums) - 1, -1, -1):
        if abs(nums[left]) > abs(nums[right]):
            result[write] = nums[left] ** 2
            left += 1
        else:
            result[write] = nums[right] ** 2
            right -= 1
    return result


compare(sorted_squares, lambda a: sorted(v * v for v in a),
        lambda: (sorted(random_list(-9, 9, 9)),))
```

| `left` (value) | `right` (value) | `write` | square written | `result` afterwards |
|---|---|---|---|---|
| 0 (−4) | 4 (10) | 4 | 100 | `[0, 0, 0, 0, 100]` |
| 0 (−4) | 3 (3) | 3 | 16 | `[0, 0, 0, 16, 100]` |
| 1 (−1) | 3 (3) | 2 | 9 | `[0, 0, 9, 16, 100]` |
| 1 (−1) | 2 (0) | 1 | 1 | `[0, 1, 9, 16, 100]` |
| 2 (0) | 2 (0) | 0 | 0 | `[0, 1, 9, 16, 100]` |

The time is $O(n)$, against $O(n\log n)$ for squaring and sorting. Writing from the back is the same idea as in merging two sorted arrays in place.

### Check the small calculations of this chapter

The step tables of this chapter were produced by running the printed programs. The next block recomputes the small calculations in the running text, so that a wrong digit would stop it.

```python
def check_small_examples():
    # Counts of pairs, triples and subarrays.
    assert 10**6 * (10**6 - 1) // 2 == 499_999_500_000
    assert (math.comb(6, 3), math.comb(1000, 3)) == (20, 166_167_000)
    assert sum(1000 - i - 1 for i in range(1000)) == 499_500
    assert 100_000 * 100_001 // 2 == 5_000_050_000
    assert 200_000 * 200_001 // 2 > 2**32
    # Two pointers.
    assert three_sum_closest([5, 5, 5], 1) == 15
    assert sorted(a + b for a, b in itertools.combinations([1, 3, 4, 7], 2)) == [
        4, 5, 7, 8, 10, 11]
    # Windows.
    assert count_at_most_k_distinct([1, 2, 1, 3], 2) == 8
    assert count_at_most_k_distinct([1, 2, 1, 3], 1) == 4
    # Prefix sums and remainders.
    running = lambda nums: list(itertools.accumulate(nums, initial=0))
    assert running([1, 2, -1, 2]) == [0, 1, 3, 2, 4]
    assert running([-1, 1, 1, 1, -1, -1]) == [0, -1, 0, 1, 2, 1, 0]
    assert [p % 5 for p in running([5, 1, 4])] == [0, 0, 1, 0]
    assert running([2, -1, 3, -2]) == [0, 2, 1, 4, 2]
    assert (-2 % 5, -25 % 26) == (3, 1)
    # Kadane family.
    prices = [7, 1, 5, 3, 6, 4]
    assert [b - a for a, b in zip(prices, prices[1:])] == [-6, 4, -2, 3, -2]
    assert math.prod([2, 3, -2, 4, -1]) == 48
    # Prefix sums of the reduced values in Exercise 111.23.
    reduced = [v - 12 for v in [1, 12, -5, -6, 50, 3]]
    assert running(reduced) == [0, -11, -11, -28, -46, -8, -17]
    assert not average_reachable([1, 12, -5, -6, 50, 3], 4, 13)
    assert 4000 * 4000 * 255 == 4_080_000_000 > 2**31 - 1
    # Meet in the middle, permutations, votes, memory addresses.
    assert sorted(x + y for x in [1, 2] for y in [-2, -1]) == [-1, 0, 0, 1]
    assert sorted(x + y for x in [-1, 2] for y in [0, 2]) == [-1, 1, 2, 4]
    assert list(itertools.permutations([1, 2, 3]))[3] == (2, 3, 1)
    assert 1000 + 5 * 8 == 1040
    assert count_zero_triples([-2, 1, 1, 1, 0, 0, 0]) == 4
    assert 201 * 201 == 40_401
    return "small examples confirmed"


print(check_small_examples())
```

## Fundamentals and follow-up

### Prefix sums and signed windows

**Fundamentals.** The values are $[2,-1,4]$. Find the sum of the half-open interval from index 1 up to index 3.

**Follow-up.** Explain why a shrinking sliding window for sum at most $K$ can fail with negatives. Give an example for $K=3$.

### Worked solutions

**Fundamentals.** "Half-open" means that the left end belongs to the interval and the right end does not. So the interval contains the elements at the indices 1 and 2, which are −1 and 4, and the sum is 3. With the prefix sums `[0, 2, 1, 5]` it is entry 3 minus entry 1, 5 − 2 = 3.

**Follow-up.** On `[4, -2]` the first element alone is above 3, but both together give 2. A window that throws the 4 away immediately loses the longest valid block. The rule for shrinking relies on the fact that a longer block cannot have a smaller sum, and this holds only without negative numbers.

## Further reading

Jon Bentley, *Programming Pearls* (2nd edition, 1999), column 8, tells the story of the maximum subarray problem and Kadane's algorithm. Steven Halim and Felix Halim, *Competitive Programming 4* (2020), and Antti Laaksonen, *Competitive Programmer's Handbook* (2018, freely available), have chapters on arrays, prefix sums and two pointers with many more problems. The two vote algorithms come from Robert Boyer and J Strother Moore, "MJRTY: a fast majority vote algorithm" (1991), and Jayadev Misra and David Gries, "Finding repeated elements" (Science of Computer Programming, 1982). Chapter 64 of the machine-learning part uses the same invariants in retrieval and streaming computations.

**Course material.** [G02: MIT 6.006 Introduction to Algorithms, Spring 2020: lecture and recitation notes](source:G02); [G03: Open Data Structures (pseudocode edition)](source:G03); [G04: Competitive Programmer's Handbook](source:G04).

**3SUM and related bounds.** Allan Grønlund and Seth Pettie, ["Threesomes, degenerates, and love triangles"](https://arxiv.org/abs/1404.0799) (FOCS 2014); Daniel Kane, Shachar Lovett and Shay Moran, ["Near-optimal linear decision trees for k-SUM and related problems"](https://arxiv.org/abs/1705.01720) (STOC 2018); Arturs Backurs, Nishanth Dikkala and Christos Tzamos, ["Tight hardness results for maximum weight rectangles"](https://arxiv.org/abs/1602.05837) (ICALP 2016). The preprints of 2026 are Josh Alman and Virginia Vassilevska Williams, ["Truly subquadratic 3SUM and truly subcubic APSP via triangles in sparse lopsided graphs"](https://arxiv.org/abs/2610.06783); Sankeerth Rao Karingula and Shachar Lovett, ["A simplified proof of polynomial improvements for 3SUM and APSP"](https://arxiv.org/abs/2610.15663); Timothy Chan, Reina Itakura, Zhiyuan Ma and Yuancheng Yu, ["3SUM made simpler"](https://arxiv.org/abs/2610.42012); and Amir Carmel, ["3SUM in … time via selected-entries subset convolution"](https://arxiv.org/abs/2612.10907) (the title names the exponent 1.921). For all of these we read the abstracts on 26 December 2026 and nothing more. Anka Gajentaan and Mark Overmars, "On a class of $O(n^2)$ problems in computational geometry" (1995), is cited from the earlier edition of this chapter and was not opened again.

**Reported questions.** The marked questions follow entries on PracHub: [Snowflake](https://prachub.com/coding-questions/find-longest-unique-character-substring), [Amazon](https://prachub.com/coding-questions/solve-sliding-window-and-heap-problems), [TikTok](https://prachub.com/coding-questions/count-subarrays-summing-to-target), [Microsoft](https://prachub.com/coding-questions/implement-k-means-and-detect-divisible-subarrays), [eBay](https://prachub.com/coding-questions/count-distinct-value-pairs-in-an-array-that-sum-to-k) and the list for [Meta](https://prachub.com/companies/meta/categories/coding-and-algorithms). The year is the one in which the page was last changed or the entry was dated. We read summaries of these pages. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
