# Practical engineering rounds: spreadsheets, paths, storage and data loaders

A practical engineering round might ask you to implement a spreadsheet where one updated cell changes several formulas. The interviewer may then ask what happens when two cells start reading each other, or how the sheet behaves after a rejected update. A short runnable example makes your answer easier to follow than a broad architecture diagram. OpenAI's interview guide describes team-dependent skills assessments such as pair coding, projects and technical tests, and names test coverage among the qualities it looks for in engineering interviews. [OpenAI interview guide](https://openai.com/interview-guide/)

This chapter works four original projects using ordinary tools from daily engineering. Each has a contract, code and tests that check what happens at an awkward boundary. Start by agreeing on what counts as success or failure for one operation. Then make a small case that crosses that boundary, such as a formula update that introduces a cycle, a record that exactly fills a segment or a restart at the beginning of a multibyte character.

## How practical rounds are judged

First settle the meaning of the operations. For the spreadsheet, write down the formula syntax and when a failed update leaves the old value in place. For a log, distinguish an append that returned from a write that reached durable storage. After implementing one ordinary example, demonstrate the most informative boundary case and explain the invariant that makes the result repeatable. A concurrency or performance follow-up is easier once the single-operation behaviour is clear.

## Problem 1: a spreadsheet with formulas and dependency tracking

**Statement.** Implement `set(cell, value)` and `get(cell)` for a spreadsheet. A value is a number or a formula beginning with `=`, using cell references, `+ - * /`, parentheses, unary minus, and the functions `SUM`, `MIN`, `MAX` over arguments and ranges such as `A1:B3`. Updating a cell must update every cell that depends on it, directly or indirectly. A formula that would create a circular reference must be rejected, leaving the sheet unchanged.

**Design.** A reference from cell C1 to cell A1 is a directed edge from C1 to A1. Keep `deps[C1]` for the cells that C1 reads and `users[A1]` for the cells that read A1. The first map helps diagnose a proposed loop, and the second lets a change flow to readers.

Read the formula left to right with a parser that follows its grammar. At each precedence level a recursive-descent parser calls the parser for tighter operations. This is how multiplication binds before addition. Expand a range such as `A1:A3` into three cell references before extracting dependencies. A repeated cell in overlapping ranges still contributes through both ranges to the sum. In the graph it needs only one edge, because it is one dependency.

Validate a new formula before replacing any old state. If C1 would read A1, ask whether A1 already reads C1 directly or indirectly. A path from A1 back to C1 would close a loop when the edge from C1 to A1 is added. Search from all new dependencies in one pass so that a shared subgraph is visited at most once. Thus validation takes at most $O(V+E)$ graph work for $V$ cells and $E$ existing dependency edges, plus parsing the new formula. The old outgoing edges from C1 cannot occur before the search first reaches C1, so you can run this check while the old formula is still installed.

After a successful update, follow the reverse edges to collect every affected reader. For each cell in this set, count the dependencies that are also in the set. Cells whose count is zero can be evaluated now, using current values for any unchanged dependencies outside the set. After evaluating one cell, decrement the counts of its affected readers. This is topological order, an order in which changing inputs are evaluated before the formulas that read them.

```python
# Problem 1: a spreadsheet with formulas, dependency tracking, cycle detection and incremental recomputation.
import math, re
from collections import defaultdict, deque

class CycleError(ValueError):
    pass


class FormulaParser:
    """Recursive-descent parser for  expr := term (('+'|'-') term)* ; term := unary (('*'|'/') unary)* ;
    unary := '-' unary | atom ; atom := number | cell | FUNC '(' args ')' | '(' expr ')' | '[' cells ']' .
    A bracketed cell list is what range expansion produces; functions flatten lists in their arguments."""
    TOKEN = re.compile(r"\s*(?:(\d+\.?\d*)|([A-Z]+[0-9]+)|([A-Z]+)(?=\()|(.))")
    FUNCS = {"SUM": sum, "MIN": min, "MAX": max}

    def __init__(self, text, lookup):
        self.tokens = [m.groups() for m in self.TOKEN.finditer(text) if any(m.groups())]
        self.i, self.lookup = 0, lookup

    def _peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else (None, None, None, None)

    def _take(self, symbol=None):
        tok = self._peek()
        if symbol is not None and tok[3] != symbol:
            raise SyntaxError(f"expected {symbol!r}, found {tok}")
        self.i += 1
        return tok

    def parse(self):
        value = self._expr()
        if self.i != len(self.tokens):
            raise SyntaxError(f"unexpected token {self._peek()}")
        if isinstance(value, list):
            raise SyntaxError("a range must be an argument of a function")
        return value

    def _expr(self):
        v = self._term()
        while self._peek()[3] in ("+", "-"):
            op = self._take()[3]; w = self._term()
            if isinstance(v, list) or isinstance(w, list):
                raise SyntaxError("a range must be an argument of a function")
            v = v + w if op == "+" else v - w
        return v

    def _term(self):
        v = self._unary()
        while self._peek()[3] in ("*", "/"):
            op = self._take()[3]; w = self._unary()
            if isinstance(v, list) or isinstance(w, list):
                raise SyntaxError("a range must be an argument of a function")
            v = v * w if op == "*" else (v / w if w != 0 else math.nan)
        return v

    def _unary(self):
        if self._peek()[3] == "-":
            self._take()
            value = self._unary()
            if isinstance(value, list):
                raise SyntaxError("a range must be an argument of a function")
            return -value
        return self._atom()

    def _atom(self):
        num, ref, func, sym = self._take()
        if num is not None:
            return float(num)
        if ref is not None:
            return self.lookup(ref)
        if func is not None:
            if func not in self.FUNCS:
                raise SyntaxError(f"unknown function {func}")
            self._take("("); args = [self._expr()]
            while self._peek()[3] == ",":
                self._take(); args.append(self._expr())
            self._take(")")
            flat = [x for a in args for x in (a if isinstance(a, list) else [a])]
            if any(math.isnan(x) for x in flat):
                return math.nan
            return float(self.FUNCS[func](flat))
        if sym == "(":
            v = self._expr(); self._take(")"); return v
        if sym == "[":
            cells = [self._expr()]
            while self._peek()[3] == ",":
                self._take(); cells.append(self._expr())
            self._take("]"); return cells
        raise SyntaxError(f"unexpected token {sym!r}")

class Spreadsheet:
    """Cells hold numbers or formulas such as '=A1+B2*2' or '=SUM(A1:A3)'. Setting a cell recomputes only
    the cells that depend on it, in topological order, and rejects a change that would create a cycle."""
    REF = re.compile(r"\b([A-Z]+)([0-9]+)\b")
    RANGE = re.compile(r"\b([A-Z]+)([0-9]+):([A-Z]+)([0-9]+)\b")

    def __init__(self):
        self.raw = {}                          # cell -> raw input (number or formula string)
        self.value = {}                        # cell -> computed value
        self.deps = {}                         # cell -> set of cells it reads
        self.users = defaultdict(set)          # cell -> set of cells that read it (reverse edges)

    @staticmethod
    def _col(s):
        n = 0
        for ch in s:
            n = n * 26 + ord(ch) - 64
        return n

    @staticmethod
    def _name(col, row):
        s = ""
        while col:
            col, r = divmod(col - 1, 26); s = chr(65 + r) + s
        return f"{s}{row}"

    def _expand_ranges(self, expr):
        def repl(m):
            c1, r1, c2, r2 = self._col(m[1]), int(m[2]), self._col(m[3]), int(m[4])
            cells = [self._name(c, r) for c in range(min(c1, c2), max(c1, c2) + 1) for r in range(min(r1, r2), max(r1, r2) + 1)]
            return "[" + ",".join(cells) + "]"
        return self.RANGE.sub(repl, expr)

    def _parse(self, raw):
        if isinstance(raw, (int, float)):
            return None, set()
        if not isinstance(raw, str) or not raw.startswith("="):
            raise SyntaxError("expected a number or a formula starting with '='")
        expr = self._expand_ranges(raw[1:])
        return expr, set(m.group(0) for m in self.REF.finditer(expr))

    def _evaluate(self, cell):
        raw = self.raw.get(cell, 0)
        expr, _ = self._parse(raw)
        if expr is None:
            return float(raw)
        return FormulaParser(expr, lambda ref: self.value.get(ref, 0.0)).parse()

    def _reaches(self, starts, target):
        """Can any proposed input reach the edited cell through the current dependencies?"""
        stack, seen = list(starts), set()
        while stack:
            c = stack.pop()
            if c == target:
                return True
            if c not in seen:
                seen.add(c); stack.extend(self.deps.get(c, ()))
        return False

    def set(self, cell, raw):
        expr, new_deps = self._parse(raw)
        if expr is not None:                   # validate the syntax before changing any state
            FormulaParser(expr, lambda ref: 1.0).parse()
        if self._reaches(new_deps, cell):
            raise CycleError(f"setting {cell} to {raw!r} creates a cycle")
        for d in self.deps.get(cell, ()):                       # replace the cell's outgoing edges
            self.users[d].discard(cell)
        self.raw[cell] = raw; self.deps[cell] = new_deps
        for d in new_deps:
            self.users[d].add(cell)
        return self._recompute_from(cell)

    def _recompute_from(self, cell):
        # Collect the affected subgraph (cell and everything that transitively reads it), then Kahn's algorithm.
        affected, queue = {cell}, deque([cell])
        while queue:
            for u in self.users[queue.popleft()]:
                if u not in affected:
                    affected.add(u); queue.append(u)
        indeg = {c: sum(1 for d in self.deps.get(c, ()) if d in affected) for c in affected}
        ready = deque(c for c in affected if indeg[c] == 0)
        order = []
        while ready:
            c = ready.popleft(); order.append(c)
            self.value[c] = self._evaluate(c)
            for u in self.users[c]:
                if u in affected:
                    indeg[u] -= 1
                    if indeg[u] == 0:
                        ready.append(u)
        assert len(order) == len(affected), "cycle in the affected subgraph"
        return order

    def get(self, cell):
        return self.value.get(cell, 0.0)

def test_sheet():
    s = Spreadsheet()
    s.set("A1", 2); s.set("A2", 3); s.set("B1", "=A1+A2*10")
    assert s.get("B1") == 32
    s.set("C1", "=SUM(A1:A2)+B1"); assert s.get("C1") == 37
    order = s.set("A1", 5)                                         # recomputes A1, B1 and C1 only
    assert s.get("B1") == 35 and s.get("C1") == 43 and order.index("B1") < order.index("C1") and "A2" not in order
    try:
        s.set("A1", "=C1"); raise AssertionError("cycle not detected")
    except CycleError:
        pass
    assert s.get("A1") == 5 and s.raw["A1"] == 5                   # a rejected update leaves the sheet unchanged
    s.set("B1", 1); assert s.get("C1") == 9 and "B1" not in s.users["A1"]   # old edges removed
    s.set("D1", "=MAX(A1:C1)-MIN(A1, A2)"); assert s.get("D1") == 9 - 3
    assert Spreadsheet._name(Spreadsheet._col("AZ"), 1) == "AZ1"
    s.set("E1", "=-(A1 - 1) * 2 / 4"); assert s.get("E1") == -2.0
    s.set("F1", "=1/(A1-5)"); s.set("F2", "=F1+1"); assert math.isnan(s.get("F2"))
    s.set("G1", "=1/(A1-1)")
    assert s.get("G1") == 0.25
    s.set("F3", "=MIN(0,F1)")
    assert math.isnan(s.get("F3"))
    for bad in ("=A1 +", "=FOO(A1)", "=A1:A2", "=A1:A2+1", "invalid value"):
        try:
            s.set("A1", bad); raise AssertionError(bad)
        except SyntaxError:
            assert s.raw["A1"] == 5 and s.get("B1") == 1              # state unchanged by a rejected formula
    print("spreadsheet: pass")
test_sheet()
```

**Follow-ups.** *Cost*: a `set` costs $O(V_a+E_a)$ for the affected subgraph plus parsing; cycle detection is $O(V+E)$ in the worst case, which could be reduced by keeping a topological order and checking only between the positions involved (dynamic topological sorting, as in Pearce and Kelly, 2006). *Lazy evaluation*: instead of recomputing eagerly, mark affected cells dirty and compute on `get`, which is better when many updates arrive between reads. *Large sheets*: ranges like `A1:A100000` create many edges; real spreadsheets store range dependencies as intervals and use interval structures to find the formulas that read a changed cell. *Concurrency*: a single writer with snapshot reads is the usual answer, because the recomputation of one update must appear atomic.

### Interview follow-up on overlapping spreadsheet ranges

Set A1, A2 and A3 to 2, 3 and 5. Set B1 to `=SUM(A1:A2,A2:A3)`. Then try replacing A2 with the formula `=B1+1`. What should the implementation retain after that last operation fails?

The first range sums to $2+3=5$. The second sums to $3+5=8$. B1 is 13 because A2 contributes to both arguments. The dependency set of B1 is still just A1, A2 and A3. The proposed edge from A2 to B1 would complete the existing path from B1 to A2, so the replacement must fail. A2 must stay at 3 and B1 at 13. After the rejection, replacing A2 with 7 must still recompute B1 to $(2+7)+(7+5)=21$. This last update checks both the saved values and the reverse index.

```python
sample_sheet = Spreadsheet()
sample_sheet.set("A1", 2)
sample_sheet.set("A2", 3)
sample_sheet.set("A3", 5)
sample_sheet.set("B1", "=SUM(A1:A2,A2:A3)")
assert sample_sheet.get("B1") == 13
assert sample_sheet.deps["B1"] == {"A1", "A2", "A3"}
try:
    sample_sheet.set("A2", "=B1+1")
except CycleError:
    assert sample_sheet.get("A2") == 3 and sample_sheet.get("B1") == 13
else:
    raise AssertionError("replacement should have been rejected")
assert sample_sheet.set("A2", 7) == ["A2", "B1"]
assert sample_sheet.get("B1") == 21
```

## Problem 2: `cd` with symbolic links

**Statement.** Given the current directory, a path (absolute or relative) and a map from absolute link paths to targets (absolute, or relative to the link's directory), return the canonical absolute directory that `cd path` reaches. Handle `.`, `..`, repeated slashes, `..` at the root, chains of links, links in the middle of a path, and loops.

**Semantics first.** There are two reasonable answers to "what does `..` mean after a link?". The *physical* interpretation (`cd -P` in POSIX shells, and what the kernel does when resolving a path) resolves each link as it is reached, so `..` goes to the parent of the link's *target*. The *logical* interpretation (the default `cd` in bash, `cd -L`) removes the last component of the path *as typed*, so `..` returns to the directory containing the link. The two differ whenever a link points elsewhere. Ask which one is wanted; the solution below is physical, and the logical variant is the simpler stack algorithm without link expansion followed by resolving links in the final path.

**Algorithm.** Keep a stack of resolved components and a stack of pending components. Pop a pending component: `.` is dropped (removed during splitting), `..` pops the resolved stack unless it is empty, and anything else is pushed. If the new prefix is a link, replace it: pop the link's name, reset to the root if the target is absolute, and push the target's components onto the pending stack *before* the remaining components, so they are processed first. Count link expansions and fail after a limit, the way the kernel reports `ELOOP` (Linux allows 40 expansions per lookup). The cost is linear in the total number of components processed, including expanded targets.

```python
# Problem 2: `cd` with symbolic links. Given the current directory, a target path and a map of symbolic links
# (absolute link path -> target path, absolute or relative to the link's directory), return the resulting
# canonical absolute path. Like the shell's `cd -P`: symbolic links are resolved component by component.
class SymlinkLoop(RuntimeError):
    pass

def resolve(cwd, path, links, max_follows=40):
    """Walk the components of `path` from `cwd` (or from / if absolute). After appending each component, if the
    current prefix is a link, replace the prefix by the link's target and continue with the remaining components.
    `..` applies to the resolved (physical) prefix. More than `max_follows` link expansions means a loop
    (Linux uses a similar limit, reporting ELOOP)."""
    def split(p):
        return [c for c in p.split("/") if c not in ("", ".")]
    stack = [] if path.startswith("/") else split(cwd)
    pending = split(path)[::-1]                       # components still to process, next one last
    follows = 0
    while pending:
        comp = pending.pop()
        if comp == "..":
            if stack:
                stack.pop()                           # '..' at the root stays at the root
            continue
        stack.append(comp)
        current = "/" + "/".join(stack)
        if current in links:
            follows += 1
            if follows > max_follows:
                raise SymlinkLoop(f"too many levels of symbolic links at {current}")
            target = links[current]
            stack.pop()                               # the link's parent directory
            if target.startswith("/"):
                stack = []
            pending.extend(split(target)[::-1])       # expand the target before the remaining components
    return "/" + "/".join(stack)

def test_cd():
    assert resolve("/a/b", "../c/./d", {}) == "/a/c/d"
    assert resolve("/a", "/../../x", {}) == "/x"
    links = {"/home/u/proj": "/srv/projects/p1", "/srv/projects/p1/data": "../shared/data", "/srv/latest": "projects/p1"}
    assert resolve("/home/u", "proj", links) == "/srv/projects/p1"
    assert resolve("/home/u", "proj/data/..", links) == "/srv/projects/shared"   # physical '..' after the link
    assert resolve("/", "srv/latest/data", links) == "/srv/projects/shared/data"  # chained relative links
    try:
        resolve("/", "/x/y", {"/x/y": "/x/z", "/x/z": "/x/y"}); raise AssertionError("loop not detected")
    except SymlinkLoop:
        pass
    print("cd with symbolic links: pass")
test_cd()
```

**Follow-ups.** Interviewers ask for the loop limit's justification (a cycle can only be detected by counting or by remembering visited (link, remaining path) states; counting is simpler and bounds work), for the difference from string-only normalisation (`os.path.normpath` is purely lexical and gives wrong answers in the presence of links, which `os.path.realpath` resolves), and for permissions and non-existent components (a real `cd` fails if a component does not exist or is not a directory; add a set of existing directories and check membership after each step).

## Problem 3: serialisation and a persistent store with fixed-size segments

**Statement, part 1.** Serialise a map from strings to strings into a single string or byte sequence, and deserialise it, when keys and values may contain any character, including delimiters, backslashes, newlines and NUL. **Part 2.** Persist a key-value store to disk in files of bounded size, so that the data survive a restart and a crash in the middle of a write does not corrupt earlier data.

**Two correct encodings.** *Length prefixes*: write each string's byte length, then its bytes. No character can be confused with structure, decoding is a single linear pass without scanning for delimiters, and truncation or trailing garbage is detectable. It is the approach of most binary formats (Protocol Buffers' length-delimited fields, netstrings). *Escaping*: reserve delimiters and escape them and the escape character itself inside data. It produces readable text, but every decoder must handle escapes correctly, and a single unescaped delimiter corrupts everything after it. The common wrong answer is to pick an "unlikely" delimiter; the specification says *any* character can occur. Encode strings as UTF-8 and measure lengths in bytes, not characters.

**A log-structured store.** Each update appends a record to a segment. A deletion appends a tombstone. An in-memory index maps each live key to the segment and offset of its latest record. The store starts a new segment when the current one fills and rejects a record that exceeds the segment limit by itself. Each record has a CRC-32 checksum.

The example assumes a single writer on a local POSIX filesystem. After an interrupted append, recovery replays complete records and truncates the active segment to the last valid offset before another write can append. This includes a trailing fragment shorter than the record header. An invalid record in a sealed segment raises an error. A checksum can detect a damaged record, but cannot identify the cause. The active-segment rule assumes a damaged suffix came from an interrupted append.

Compaction writes and syncs the live records to new segments, then removes the old segments in ascending order. An old value disappears before any later tombstone that hides it. Replay can therefore reconstruct the state after an interruption during deletion.

```python
# Problem 3: serialising a key-value map whose strings may contain any character, and a persistent
# log-structured store with fixed-size segment files, crash recovery and compaction.
import os, re, struct, tempfile, zlib

def encode_map(d):
    """Length-prefixed encoding: count, then for each key and value a 4-byte big-endian byte length and the
    UTF-8 bytes. No delimiter can be confused with data, because lengths say where every string ends."""
    out = [struct.pack(">I", len(d))]
    for k, v in d.items():
        for s in (k, v):
            b = s.encode("utf-8"); out.append(struct.pack(">I", len(b))); out.append(b)
    return b"".join(out)

def decode_map(data):
    def read(pos, n):
        if pos + n > len(data):
            raise ValueError("truncated input")
        return data[pos:pos + n], pos + n
    raw, pos = read(0, 4); (count,) = struct.unpack(">I", raw); d = {}
    for _ in range(count):
        parts = []
        for _ in range(2):
            raw, pos = read(pos, 4); (n,) = struct.unpack(">I", raw)
            b, pos = read(pos, n); parts.append(b.decode("utf-8"))
        key, value = parts
        if key in d:
            raise ValueError("duplicate key")
        d[key] = value
    if pos != len(data):
        raise ValueError("trailing bytes")
    return d

key_value_record = encode_map({"k": "v"})[4:]
try:
    decode_map(struct.pack(">I", 2) + key_value_record * 2)
except ValueError:
    pass
else:
    raise AssertionError("duplicate keys are invalid")

def encode_text(d):
    """A text alternative with escaping: '\\' escapes itself, ':' and ','; decoding must scan escapes."""
    esc = lambda s: s.replace("\\", "\\\\").replace(":", "\\:").replace(",", "\\,")
    return ",".join(f"{esc(k)}:{esc(v)}" for k, v in d.items())

def decode_text(s):
    d, field, cur, i, key = {}, [], [], 0, None
    while i <= len(s):
        ch = s[i] if i < len(s) else ","
        if ch == "\\":
            cur.append(s[i + 1]); i += 2; continue
        if ch == ":" and key is None:
            key = "".join(cur); cur = []
        elif ch == ",":
            if key is not None:
                d[key] = "".join(cur)
            elif cur:
                raise ValueError("entry without ':'")
            key, cur = None, []
        else:
            cur.append(ch)
        i += 1
    return d

class LogStore:
    """Append-only segments of at most `segment_bytes` each. Record: crc32 (4 B) | key length (4 B) |
    value length (4 B, 0xFFFFFFFF marks a deletion) | key | value. An in-memory index maps key -> (segment, offset).
    Recovery repairs the active tail and rejects corruption in a sealed segment."""
    TOMBSTONE = 0xFFFFFFFF

    def __init__(self, directory, segment_bytes=256):
        self.dir, self.segment_bytes = directory, segment_bytes
        os.makedirs(directory, exist_ok=True)
        self.index, self.active = {}, 0
        self._recover()

    def _path(self, seg):
        return os.path.join(self.dir, f"segment-{seg:06d}.log")

    def _segments(self):
        return sorted(int(match[1]) for name in os.listdir(self.dir)
                      if (match := re.fullmatch(r"segment-([0-9]{6,})\.log", name)))

    def _sync_directory(self):
        fd = os.open(self.dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _record(key, value):
        kb = key.encode(); vb = b"" if value is None else value.encode()
        body = struct.pack(">II", len(kb), LogStore.TOMBSTONE if value is None else len(vb)) + kb + vb
        return struct.pack(">I", zlib.crc32(body)) + body

    def _recover(self):
        segs = self._segments()
        for seg in segs:
            path = self._path(seg)
            with open(path, "rb") as f:
                data = f.read()
            pos = 0
            while pos + 12 <= len(data):
                crc, klen, vlen = struct.unpack(">III", data[pos:pos + 12])
                end = pos + 12 + klen + (0 if vlen == self.TOMBSTONE else vlen)
                if end > len(data) or zlib.crc32(data[pos + 4:end]) != crc:
                    break
                key = data[pos + 12:pos + 12 + klen].decode()
                if vlen == self.TOMBSTONE:
                    self.index.pop(key, None)
                else:
                    self.index[key] = (seg, pos)
                pos = end
            if pos < len(data):
                if seg != segs[-1]:
                    raise ValueError(f"invalid record in sealed segment {seg}")
                with open(path, "r+b") as f:
                    f.truncate(pos)
                    f.flush()
                    os.fsync(f.fileno())
        self.active = segs[-1] if segs else 0

    def _append(self, key, value):
        rec = self._record(key, value)
        if len(rec) > self.segment_bytes:
            raise ValueError("record exceeds segment capacity")
        path = self._path(self.active)
        if os.path.exists(path) and os.path.getsize(path) + len(rec) > self.segment_bytes:
            self.active += 1; path = self._path(self.active)        # roll over to a new segment
        created = not os.path.exists(path)
        with open(path, "ab") as f:
            offset = f.tell(); f.write(rec); f.flush(); os.fsync(f.fileno())
        if created:
            self._sync_directory()
        return self.active, offset

    def put(self, key, value):
        self.index[key] = self._append(key, value)

    def delete(self, key):
        if key in self.index:
            self._append(key, None); del self.index[key]

    def get(self, key):
        if key not in self.index:
            return None
        seg, off = self.index[key]
        with open(self._path(seg), "rb") as f:
            f.seek(off); crc, klen, vlen = struct.unpack(">III", f.read(12))
            body = f.read(klen + vlen)
        return body[klen:].decode()

    def compact(self):
        """Rewrite live records into fresh segments, then delete the old ones. New segments get higher numbers,
        so a crash midway leaves old and new data, and replay order makes the newer copies win."""
        live = {k: self.get(k) for k in self.index}
        old = self._segments()
        self.active = old[-1] + 1 if old else 0; self.index = {}
        for k, v in live.items():
            self.put(k, v)
        for seg in old:
            os.remove(self._path(seg))
            self._sync_directory()

def test_kv():
    tricky = {"": "", "a:b,c": "x\\y", "ünïcode": "line\nbreak", "len4": "\x00\x00\x00\x04"}
    assert decode_map(encode_map(tricky)) == tricky and decode_text(encode_text(tricky)) == tricky
    for bad in (encode_map(tricky)[:-1], encode_map(tricky) + b"x"):
        try:
            decode_map(bad); raise AssertionError("corruption not detected")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as d:
        s = LogStore(d, segment_bytes=100)
        for i in range(20):
            s.put(f"k{i % 5}", f"value-{i}")
        s.delete("k3")
        n_segments = len(os.listdir(d))
        assert s.get("k4") == "value-19" and s.get("k3") is None and n_segments > 1
        with open(s._path(s.active), "ab") as f:
            f.write(s._record("k0", "half-written")[:-3])     # simulate a crash in the middle of a write
        r = LogStore(d, segment_bytes=100)                      # recovery from disk
        assert r.get("k0") == "value-15" and r.get("k3") is None and r.get("k4") == "value-19"
        before = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
        r.compact()
        after = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
        assert LogStore(d, 100).index.keys() == {"k0", "k1", "k2", "k4"} and after < before
        print(f"log store: {n_segments} segments before compaction, {before} -> {after} bytes; recovery and compaction pass")
    for header_bytes in range(1, 12):
        with tempfile.TemporaryDirectory() as d:
            store = LogStore(d, segment_bytes=128)
            store.put("old", "value")
            with open(store._path(store.active), "ab") as f:
                f.write(store._record("torn", "value")[:header_bytes])
            recovered = LogStore(d, segment_bytes=128)
            recovered.put("new", "acknowledged")
            reopened = LogStore(d, segment_bytes=128)
            assert reopened.get("old") == "value"
            assert reopened.get("torn") is None
            assert reopened.get("new") == "acknowledged"
    with tempfile.TemporaryDirectory() as d:
        exact = LogStore(d, segment_bytes=32)
        exact.put("k", "x" * 19)  # 12 header bytes plus 1 key byte plus 19 value bytes
        assert os.path.getsize(exact._path(0)) == 32
        exact.put("next", "")
        assert exact.active == 1 and exact.get("k") == "x" * 19
    with tempfile.TemporaryDirectory() as d:
        store = LogStore(d, segment_bytes=32)
        try:
            store.put("key", "x" * 40)
        except ValueError:
            assert store.get("key") is None and not store._segments()
        else:
            raise AssertionError("oversized record accepted")
    print("serialisation: pass")
test_kv()
```

In the test, 21 small records with a 100-byte segment limit fill 6 segments (444 bytes); a half-written record appended to the last segment is detected and discarded on recovery, the deleted key stays deleted, and compaction reduces the data to 88 bytes holding the four live keys.

**Follow-ups.** *Durability.* Sync the file after an append. Sync the containing directory when creating or removing a segment. If the store creates a new directory and must survive power loss, its parent directory entry needs to be synced too. Group commit shares the cost of a flush across writes. *Index size.* The in-memory index needs an entry per key. Sorted segments and sparse indexes are one way to reduce that memory cost. *Atomic replacement.* Write and sync a temporary file, rename it over the old file, then sync the containing directory. *Concurrency.* Readers can share immutable segments. Coordinate their lifetime with compaction so a reader can finish before its segment is removed.

### A check that separates format from data

The binary encoder writes each string's byte length followed by UTF-8 bytes. The string é takes two bytes even though it has one character. A decoder that advances by character count would lose its position. Test a map with a non-ASCII key, values containing delimiter characters, and an empty value. A truncated entry must fail before returning a partly decoded map. A binary payload with the same key twice is invalid under the one-value-per-key format. If the task also requires a canonical byte representation, sort the keys using a specified order before encoding. Preserving insertion order alone does not give identical bytes for two equal maps assembled in different orders.

## Problem 4: a resumable iterator over sharded data

**Statement.** Iterate over records stored as JSON lines in several files, and support saving the iterator's position so that a restarted process continues exactly where the previous one stopped, without re-reading or skipping records. This is the data-loader requirement of any long training run that is checkpointed and restarted (Chapter 43).

**Design.** Save the shard index and the byte offset where the next unread record begins. Read in binary mode so that the offset has the same meaning after opening the file in another process. Pin the shard ordering and the data version, since replacing a shard can give the same offset a different meaning. This exercise requires a newline after every record. Skip blank lines. If the final bytes contain no newline, report the incomplete record and keep the cursor at its start rather than moving to the next shard. Only advance after a record is parsed successfully.

For an example, a line that starts at offset 40 and occupies 12 bytes advances the cursor to 52, even if a decoded string inside it contains a single character represented by several bytes. Saving this cursor together with the model state makes the data position correspond to the updates the model has actually applied. That is the checkpoint boundary a resumed training run needs.

```python
# Problem 4: a resumable iterator over a dataset sharded into JSON-lines files, as used to restart a training
# data loader exactly where it stopped. The state must be small, serialisable and independent of the object.
import json, os, tempfile

class ResumableJsonlIterator:
    def __init__(self, paths, state=None):
        self.paths = list(paths)
        self.file_idx, self.offset = (0, 0) if state is None else (state["file"], state["offset"])
        self._fh = None

    def get_state(self):
        """(file index, byte offset of the next unread line): enough to resume after a restart."""
        return {"file": self.file_idx, "offset": self.offset}

    def __iter__(self):
        return self

    def __next__(self):
        while self.file_idx < len(self.paths):
            if self._fh is None:
                self._fh = open(self.paths[self.file_idx], "rb"); self._fh.seek(self.offset)
            line = self._fh.readline()
            if not line:
                self._fh.close()
                self._fh = None
                self.file_idx += 1
                self.offset = 0
                continue
            if not line.endswith(b"\n"):
                self._fh.close()
                self._fh = None
                raise ValueError("incomplete final line")
            next_offset = self._fh.tell()
            if not line.strip():
                self.offset = next_offset
                continue
            try:
                record = json.loads(line)
            except ValueError:
                self._fh.close()
                self._fh = None
                raise
            self.offset = next_offset
            return record
        raise StopIteration

def test_resume():
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for f in range(3):
            p = os.path.join(d, f"shard{f}.jsonl"); paths.append(p)
            with open(p, "w") as fh:
                for i in range(4):
                    fh.write(json.dumps({"shard": f, "i": i}) + "\n")
                if f == 1:
                    fh.write("\n")                          # a blank line is skipped
        full = list(ResumableJsonlIterator(paths))
        it = ResumableJsonlIterator(paths)
        first = [next(it) for _ in range(6)]
        saved = json.dumps(it.get_state())                  # checkpoint, e.g. with the model weights
        rest = list(ResumableJsonlIterator(paths, json.loads(saved)))
        assert first + rest == full and len(full) == 12
        print(f"resumable iterator: state after 6 records {saved}; resumed sequence identical: pass")
test_resume()

def test_partial_line():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "unicode.jsonl")
        complete = '{"name":"Café"}\n'.encode("utf-8")
        city = "\u6771\u4eac"  # Tokyo, stored as two Unicode code points.
        partial = f'{{"name":"{city}"}}\n'.encode("utf-8")
        cut = partial.index(city[0].encode("utf-8")) + 1
        with open(path, "wb") as stream:
            stream.write(complete + partial[:cut])
        iterator = ResumableJsonlIterator([path])
        assert next(iterator) == {"name": "Café"}
        before = iterator.get_state()
        assert before == {"file": 0, "offset": len(complete)}
        try:
            next(iterator)
        except ValueError as exc:
            assert str(exc) == "incomplete final line"
        else:
            raise AssertionError("partial line was consumed")
        assert iterator.get_state() == before
        with open(path, "ab") as stream:
            stream.write(partial[cut:])
        with open(path, "rb") as stream:
            stream.seek(before["offset"])
            assert stream.read() == partial
        resumed = ResumableJsonlIterator([path], before)
        assert list(resumed) == [{"name": city}]

test_partial_line()
```

**Follow-ups.** *Shuffling*: training needs shuffled data; make shuffling resumable by deriving the permutation from a seed and the epoch number and storing the position within the permutation. *Multiple workers*: assign shards to workers deterministically (worker $w$ of $W$ reads shards $s$ with $s\bmod W=w$) and store one state per worker; changing the number of workers on restart then needs a redistribution rule. *Compressed or remote files*: byte offsets into compressed streams are not seekable, so store record counts and checkpoint block boundaries, or use formats designed for random access.

## Laboratory: all four problems together

The code blocks above run in order in one namespace and print the main results.

    spreadsheet: pass
    cd with symbolic links: pass
    log store: 6 segments before compaction, 444 -> 88 bytes; recovery and compaction pass
    serialisation: pass
    resumable iterator: state after 6 records {"file": 1, "offset": 42}; resumed sequence identical: pass

## Interview questions with model answers

**"Why not recompute the whole spreadsheet after every change?"** It is correct and simple, and for a few hundred cells it may be the right answer. But it costs $O(V+E)$ per update regardless of how many cells are affected, and a naive order still needs a topological sort. Incremental recomputation over the affected subgraph costs time proportional to what changed, which is what makes large sheets usable.

**"Your log store keeps every key in memory. What if there are billions of keys?"** Then the index must live on disk. A log-structured merge tree writes sorted runs (SSTables) with a sparse index and Bloom filters per run, and merges runs in the background; reads check the memory table and then runs from newest to oldest. It trades read amplification (several runs to check) for write throughput, while a B-tree trades the other way (Chapter 70).

**"How do you test crash safety?"** By injecting crashes: truncate the last record at every possible byte position, flip bits in random records, kill the process between writing new segments and deleting old ones, and check after recovery that every acknowledged write is present and no unacknowledged write is partly visible. Property-based tests that generate operation sequences and crash points find bugs that example tests miss.

## Exercises

**Exercise 162.1.** Add lazy evaluation to the spreadsheet: `set` marks dependent cells dirty, and `get` computes a cell, and the dirty cells it depends on, on demand. What invariant replaces "all values are current"?

*Solution.* Keep a `dirty` set. `set(c)` validates and installs the formula as before, then adds $c$ and all cells reachable through `users` to `dirty`. `get(c)` returns the stored value if $c$ is clean; otherwise it recursively gets each dependency (memoised through the same mechanism), evaluates $c$, stores the value and removes $c$ from `dirty`. The invariant becomes: every clean cell's value equals the formula applied to its dependencies' current values; dirty cells may be stale. Each cell is evaluated at most once per batch of updates, but a `get` can now take time proportional to the affected subgraph.

**Exercise 162.2.** Implement the logical `cd -L` and give a link map for which `cd -L` and `cd -P` differ.

*Solution.* Logical: normalise the typed path lexically against the logical current directory (a stack where `..` pops the last typed component), then resolve links in the final path physically to find the directory actually reached, but keep the logical path as the new working directory. With `/home/u/proj -> /srv/projects/p1`, from `/home/u`, `cd proj/..` gives `/home/u` logically and `/srv/projects` physically.

**Exercise 162.3.** The length-prefixed encoding uses 4-byte lengths. What breaks for a value of 5 GB, and how do variable-length integers fix it?

*Solution.* A 4-byte unsigned length is at most $2^{32}-1$ bytes, about 4.29 GB, so a 5 GB value cannot be encoded. Variable-length integers (as in Protocol Buffers' varints) store 7 bits per byte with a continuation bit, so small lengths take one byte and arbitrarily large lengths remain representable; the decoder reads bytes until the continuation bit is clear.

## Fundamentals and follow-up

### Crash recovery and write ordering

**Fundamentals.** A journal contains two complete validated records and one final truncated record after a crash. What should recovery consider committed under a format where only completed records are valid?

**Follow-up.** An operation returns success after writing its journal record to a user-space buffer. Explain the durability gap and a test.

### Worked solutions

**Fundamentals.** Replay the two complete records and ignore the incomplete final record. The format needs enough information to detect truncation unambiguously.

**Follow-up.** Acknowledgement can arrive before data reaches the durable storage boundary. A power loss can discard buffered bytes. Write and synchronize the record according to the storage contract before acknowledging durable success. Test with failures at defined write, flush and acknowledgement points, and check that every acknowledged operation survives.

## Further reading

OpenAI's interview guide (openai.com/interview-guide) for the company's own description of its process. Candidate-reported problems, read as indications only: Hello Interview's "OpenAI coding interviews 2025" compilation, interviewing.io's and IGotAnOffer's OpenAI pages, and forum threads collected on PracHub. On the designs: Kleppmann, *Designing Data-Intensive Applications* (2017), chapter 3, for log-structured storage, compaction and SSTables; Sheehy and Smith, "Bitcask: a log-structured hash table for fast key/value data" (Basho, 2010); O'Neil et al., "The log-structured merge-tree" (Acta Informatica 1996); the POSIX specification of `cd` for logical and physical path resolution and the Linux `path_resolution(7)` manual page for symbolic-link limits; Pearce and Kelly, "A dynamic topological sort algorithm for directed acyclic graphs" (JEA 2006).
