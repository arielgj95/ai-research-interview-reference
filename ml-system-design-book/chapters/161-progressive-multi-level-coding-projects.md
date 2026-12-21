# Progressive multi-level coding projects

The first version of a small banking program stores a balance for each account. A later requirement adds scheduled payments, and a final one lets two accounts merge. If the balance is the only thing you kept, the program cannot answer what the balance used to be. If a scheduled payment keeps the old identifier, it may try to credit an account that has closed. Progressive projects test how you adapt working code as new requirements arrive.

The three projects in this chapter are an in-memory database, a bank and a file store. Each starts with a few operations, then adds a feature that forces a decision about time, history, ownership or snapshots. The examples give runnable code and tests. When practising, read one level at a time, implement it and keep its tests for the next level.

## What is reported about the format

CodeSignal describes its Industry Coding Assessment as one project with four progressive levels and a time limit of 90 minutes. Its live interview product also supports progressive questions, where the interviewer can change levels and preserve the candidate's code. Candidate reports describe database, banking and storage variants. The specifications here are original practice problems based on that general format. The instructions supplied with an assessment govern the time limit, scoring and tools. Anthropic, for example, publishes separate candidate guidance on when AI assistance is allowed. [CodeSignal Industry Coding Assessment](https://support.codesignal.com/hc/en-us/articles/19116922232983-What-are-the-Industry-Coding-Assessment-ICA-rules) · [CodeSignal progressive interview questions](https://support.codesignal.com/hc/en-us/articles/7001873354519-Leveraging-Progressive-Questions-in-CodeSignal-Interview) · [Anthropic candidate AI guidance](https://www.anthropic.com/candidate-ai-guidance)

## A method for multi-level projects

**Read the whole specification twice, then list the return conventions.** These projects specify exact output formats: an empty string or `None` for a missing value, `"true"`/`"false"` as strings, sorted lists formatted as `name(value)`, ties broken by name. Most lost tests come from one wrong convention applied everywhere. Before coding, write down for every method its failure return value and its output format, and the order in which ties are broken.

**Model the state explicitly.** Write the data structures before the methods, with a comment saying what each holds and what invariants it keeps (for example "`used[user]` equals the sum of the sizes of the files owned by `user`"). Dictionaries keyed by identifiers are almost always right; sorted containers or heaps are added only where a level asks for ordering or for events in time.

**Anticipate the standard extensions without implementing them.** The later levels of these projects follow a small set of patterns, and choosing level-1 state compatible with them is cheap:

1. *Time.* Every operation may later take a timestamp. Pass a timestamp through internal helpers from the start (defaulting to zero), and decide early whether expiry is checked lazily on read (store the expiry time, filter when reading) or eagerly (a heap of events processed before each operation). Lazy expiry is simpler and correct for "is this alive at time $t$"; eager processing is needed when an event *changes* state (a cashback credited to a balance, which later queries must see).
2. *History.* "What was the value at time $t$" requires a per-entity list of (timestamp, value) pairs appended in time order and searched with binary search; record history in one helper that every mutating method calls, so no method forgets it.
3. *Ownership and capacity.* Store the owner with each item and keep per-owner aggregates (used space, outgoing money) updated in the same helper as the item, so they cannot drift.
4. *Merging.* When two entities merge, references elsewhere (pending payments, scheduled events) still name the old one. Either rewrite all references (simple but $`O(n)`$) or keep an alias map from merged to surviving identifiers and resolve through it, like union-find without ranks (Chapter 117).
5. *Snapshots.* A backup must copy values, not references to mutable objects, and the specification must say what a restore does to time-dependent state (here, whether a restored entry keeps its absolute expiry time or its remaining lifetime).

**Write tests from the specification's examples first,** then one test per edge case named in the text (missing key, duplicate creation, self-transfer, insufficient funds, ties), then run them after every method. In these assessments the provided tests are only part of the hidden ones, so passing visible tests is necessary, not sufficient.

**Keep each method short and each helper single-purpose.** When level 3 adds timestamps to every method, a codebase in which all reads go through one `_fields(key, ts)` helper changes in one place.

**Budget time per level.** A reasonable plan for 90 minutes is 10–15 minutes for level 1, 15–20 for level 2, and the rest for levels 3 and 4, which are reported to carry more weight. If a level is stuck on one failing test, read the specification again for a convention before debugging the logic.

## Project 1: an in-memory database

**Specification (reconstructed).** Records are identified by a string key and hold fields with string values. *Level 1*: `set(key, field, value)` stores a value; `get(key, field)` returns it or the empty string; `delete(key, field)` returns `"true"` if the field existed, else `"false"`, and removes a record with no fields left. *Level 2*: `scan(key)` returns the record's fields as `"f1(v1), f2(v2)"` sorted by field name, and `scan_by_prefix(key, prefix)` the same for fields starting with a prefix. *Level 3*: every operation gains a timestamp, and `set_at_with_ttl` stores a field that is visible on the half-open interval $[t,t+\mathrm{ttl})$; expired fields behave as absent for every operation. *Level 4*: `backup(ts)` saves the database and returns the number of non-empty records; `restore(ts, ts_to_restore)` restores the latest backup taken at or before `ts_to_restore`, and a restored field keeps the *remaining* lifetime it had at backup time, counted from the restore time.

**Design.** The state is a dictionary of dictionaries, `records[key][field] = (value, expires_at)`, with `None` for no expiry. Expiry is lazy: nothing is deleted when time passes, and every read filters through `_alive`. This makes level 3 a matter of threading a timestamp through the existing methods, which is why level 1 is written with a `ts=0` default. Backups store remaining lifetimes, `expires_at - ts`, which makes the restore rule a single line. Backups arrive in time order, so finding the latest one at or before a timestamp is a binary search.

```python
# Project 1: an in-memory database built in four levels. Records are keyed by a string key; each record has fields.
# Level 1: set, get, delete of fields.  Level 2: scan and prefix scan, sorted output.
# Level 3: timestamped operations with time-to-live (TTL).  Level 4: backups and restore at a timestamp.
import bisect, copy

class InMemoryDB:
    def __init__(self):
        # records[key][field] = (value, expires_at or None). Expired entries are filtered lazily on read.
        self.records = {}
        self.backups = []            # sorted list of (timestamp, snapshot of remaining TTLs)

    # ---- helpers -------------------------------------------------------------
    @staticmethod
    def _alive(entry, ts):
        value, expires = entry
        return expires is None or ts < expires

    def _fields(self, key, ts):
        rec = self.records.get(key, {})
        return {f: e[0] for f, e in rec.items() if self._alive(e, ts)}

    @staticmethod
    def _fmt(fields):
        return ", ".join(f"{f}({v})" for f, v in sorted(fields.items()))

    # ---- level 1 (untimed calls use timestamp 0 and never expire) -------------
    def set(self, key, field, value, ts=0, ttl=None):
        self.records.setdefault(key, {})[field] = (value, None if ttl is None else ts + ttl)
        return ""

    def get(self, key, field, ts=0):
        e = self.records.get(key, {}).get(field)
        return e[0] if e is not None and self._alive(e, ts) else ""

    def delete(self, key, field, ts=0):
        rec = self.records.get(key, {})
        e = rec.get(field)
        if e is None or not self._alive(e, ts):
            return "false"
        del rec[field]
        if not rec:
            del self.records[key]
        return "true"

    # ---- level 2 ----------------------------------------------------------------
    def scan(self, key, ts=0):
        return self._fmt(self._fields(key, ts))

    def scan_by_prefix(self, key, prefix, ts=0):
        return self._fmt({f: v for f, v in self._fields(key, ts).items() if f.startswith(prefix)})

    # ---- level 3: timestamped variants -------------------------------------------
    def set_at(self, key, field, value, ts):                 return self.set(key, field, value, ts)
    def set_at_with_ttl(self, key, field, value, ts, ttl):   return self.set(key, field, value, ts, ttl)
    def get_at(self, key, field, ts):                        return self.get(key, field, ts)
    def delete_at(self, key, field, ts):                     return self.delete(key, field, ts)
    def scan_at(self, key, ts):                              return self.scan(key, ts)
    def scan_by_prefix_at(self, key, prefix, ts):            return self.scan_by_prefix(key, prefix, ts)

    # ---- level 4: backups store the *remaining* TTL, so a restored entry lives as long as it had left ----------
    def backup(self, ts):
        snap, count = {}, 0
        for key, rec in self.records.items():
            alive = {f: (v, None if exp is None else exp - ts) for f, (v, exp) in rec.items() if self._alive((v, exp), ts)}
            if alive:
                snap[key] = alive; count += 1
        self.backups.append((ts, snap))                        # timestamps arrive in increasing order
        return str(count)

    def restore(self, ts, ts_to_restore):
        lo, hi = 0, len(self.backups)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.backups[mid][0] <= ts_to_restore:
                lo = mid + 1
            else:
                hi = mid
        i = lo - 1
        if i < 0:
            raise ValueError("no backup at or before the requested timestamp")
        _, snap = self.backups[i]
        self.records = {k: {f: (v, None if rem is None else ts + rem) for f, (v, rem) in rec.items()}
                        for k, rec in snap.items()}
        return ""

def test_db():
    db = InMemoryDB()
    assert db.set("A", "B", "E") == "" and db.get("A", "B") == "E" and db.get("A", "X") == ""
    assert db.delete("A", "B") == "true" and db.delete("A", "B") == "false" and "A" not in db.records
    db.set("u1", "name", "ada"); db.set("u1", "nick", "a"); db.set("u1", "age", "36")
    assert db.scan("u1") == "age(36), name(ada), nick(a)"
    assert db.scan_by_prefix("u1", "n") == "name(ada), nick(a)" and db.scan("nobody") == ""
    t = InMemoryDB()
    t.set_at_with_ttl("k", "f", "v", ts=10, ttl=5)            # alive on [10, 15)
    assert t.get_at("k", "f", 14) == "v" and t.get_at("k", "f", 15) == ""
    assert t.delete_at("k", "f", 15) == "false"               # expired entries cannot be deleted
    t.set_at("k", "g", "w", 20)
    assert t.scan_at("k", 21) == "g(w)"
    b = InMemoryDB()
    b.set_at_with_ttl("x", "a", "1", 1, 10)                   # expires at 11
    b.set_at("x", "b", "2", 2)
    assert b.backup(5) == "1"                                 # one key alive; field a has 6 time units left
    b.delete_at("x", "b", 6); b.set_at("y", "c", "3", 7)
    assert b.restore(100, 5) == ""                            # restore the state of time 5 at time 100
    assert b.get_at("x", "a", 105) == "1" and b.get_at("x", "a", 106) == ""   # 6 units left: expires at 106
    assert b.get_at("x", "b", 200) == "2" and b.get_at("y", "c", 101) == ""
    print("in-memory database: all four levels pass")
test_db()
```

**Discussion.** Three details are where tests are lost. First, the interval is half-open: a field with TTL 5 set at time 10 is visible at 14 and gone at 15, and `delete` of an expired field returns `"false"`. Second, deleting the last field must remove the record, or `backup` will count empty records. Third, the restore rule changes the meaning of time: restoring at time 100 the state of time 5 makes a field that had 6 units left expire at 106, not at its original 11. Lazy expiry has a cost: expired entries stay in memory until overwritten. In a real system a background sweep or a heap of expiry times would reclaim them; in the assessment, say this in a comment rather than implementing it. A hash-table lookup gives expected constant time for `set`, `get` and `delete`. Scanning $f$ fields costs $O(f\log f)$ because the result is sorted. A backup visits all $N$ stored fields. The restore code below finds its target in $O(\log B)$ comparisons for $B$ backups and also visits each field in the restored snapshot.

## Project 2: a banking system

**Specification (reconstructed).** Every operation has a timestamp in milliseconds, and timestamps increase across calls. *Level 1*: `create_account(ts, id)` returns `False` if the account exists; `deposit(ts, id, amount)` returns the new balance or `None` if the account does not exist; `transfer(ts, src, dst, amount)` returns the source's new balance, or `None` if either account is missing, if `src == dst`, or if funds are insufficient. *Level 2*: `top_spenders(ts, n)` returns up to $n$ accounts as `"id(total)"`, ordered by total outgoing money (transfers sent plus payments) descending, ties by identifier. *Level 3*: `pay(ts, id, amount)` withdraws money, returns a payment identifier `"payment1"`, `"payment2"`, …, and schedules a 2% cashback (rounded down) to be credited exactly 24 hours later; `get_payment_status(ts, id, payment)` returns `"IN_PROGRESS"` or `"CASHBACK_RECEIVED"`, or `None` if the payment does not belong to that account. *Level 4*: `merge_accounts(ts, keep, gone)` moves the balance, the spending total, pending cashbacks and payment ownership of `gone` into `keep` and deletes `gone`; `get_balance(ts, id, time_at)` returns the balance the account had at `time_at`, or `None` if it did not exist then.

**Design.** Keep current balances separate from the history of balance changes. In current state a transfer of 30 from an account with 100 leaves 70 and adds 30 to the recipient. The balance history needs an entry for each account at that time. A historical lookup searches for the last entry at or before the requested timestamp and uses its recorded balance.

A **scheduled event** changes state even if the next user request is unrelated to it. Suppose a payment earns 4 units of cashback at time 20 and the next request is a balance read at time 35. The request must include the cashback, and a later historical lookup at time 22 must include it too. Store pending events in a min-heap ordered by due time. At the start of every public operation, pop all events whose due times are at or before the operation time. Record each resulting balance change at the event's due time.

A merge changes what an identifier means. The closed account keeps its own history for times before the merge. After the merge its old identifier is absent for ordinary operations. Pending payment events can still refer to that identifier, so an alias points to the surviving account. When cash is credited, following that alias reaches the account that should now receive it. This keeps history attached to the original account and avoids scanning the heap to change ownership.

```python
# Project 2: a banking system built in four levels. All operations carry a timestamp in milliseconds; calls
# arrive in increasing timestamp order. Methods return None for a failed operation.
# Level 1: accounts, deposits, transfers.  Level 2: top spenders.
# Level 3: payments with delayed cashback.  Level 4: merging accounts and historical balances.
import bisect, heapq

DAY_MS = 24 * 60 * 60 * 1000

class Bank:
    def __init__(self):
        self.balance = {}            # account -> current balance
        self.outgoing = {}           # account -> total money sent or spent (level 2)
        self.history = {}            # account -> ([timestamps], [balances]) after each change (level 4)
        self.closed_at = {}          # account -> timestamp at which it was merged away (level 4)
        self.cashbacks = []          # heap of (due_ts, payment_no, account, amount) (level 3)
        self.payments = {}           # "paymentN" -> [account, status]
        self.alias = {}              # merged account -> surviving account (level 4)
        self.n_payments = 0

    # ---- shared helpers --------------------------------------------------------
    def _resolve(self, acc):
        while acc in self.alias:
            acc = self.alias[acc]
        return acc

    def _record(self, acc, ts):
        times, values = self.history.setdefault(acc, ([], []))
        if times and times[-1] == ts:
            values[-1] = self.balance[acc]
        else:
            times.append(ts); values.append(self.balance[acc])

    def _process_cashbacks(self, ts):
        """Credit every cashback due at or before ts, in due order. Called first by every public method."""
        while self.cashbacks and self.cashbacks[0][0] <= ts:
            due, _, acc, amount = heapq.heappop(self.cashbacks)
            acc = self._resolve(acc)
            self.balance[acc] += amount
            self._record(acc, due)

    # ---- level 1 ------------------------------------------------------------------
    def create_account(self, ts, acc):
        self._process_cashbacks(ts)
        if acc in self.balance or acc in self.closed_at:
            return False
        self.balance[acc] = 0; self.outgoing[acc] = 0; self._record(acc, ts)
        return True

    def deposit(self, ts, acc, amount):
        self._process_cashbacks(ts)
        if acc not in self.balance:
            return None
        self.balance[acc] += amount; self._record(acc, ts)
        return self.balance[acc]

    def transfer(self, ts, src, dst, amount):
        self._process_cashbacks(ts)
        if src == dst or src not in self.balance or dst not in self.balance or self.balance[src] < amount:
            return None
        self.balance[src] -= amount; self.balance[dst] += amount; self.outgoing[src] += amount
        self._record(src, ts); self._record(dst, ts)
        return self.balance[src]

    # ---- level 2 ------------------------------------------------------------------
    def top_spenders(self, ts, n):
        self._process_cashbacks(ts)
        ranked = sorted(self.outgoing.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
        return [f"{acc}({total})" for acc, total in ranked]

    # ---- level 3 ------------------------------------------------------------------
    def pay(self, ts, acc, amount):
        self._process_cashbacks(ts)
        if acc not in self.balance or self.balance[acc] < amount:
            return None
        self.balance[acc] -= amount; self.outgoing[acc] += amount; self._record(acc, ts)
        self.n_payments += 1
        pid = f"payment{self.n_payments}"
        heapq.heappush(self.cashbacks, (ts + DAY_MS, self.n_payments, acc, amount * 2 // 100))   # 2%, rounded down
        self.payments[pid] = [acc, ts + DAY_MS]
        return pid

    def get_payment_status(self, ts, acc, pid):
        self._process_cashbacks(ts)
        if acc not in self.balance or pid not in self.payments or self._resolve(self.payments[pid][0]) != acc:
            return None
        return "CASHBACK_RECEIVED" if ts >= self.payments[pid][1] else "IN_PROGRESS"

    # ---- level 4 ------------------------------------------------------------------
    def merge_accounts(self, ts, keep, gone):
        self._process_cashbacks(ts)
        if keep == gone or keep not in self.balance or gone not in self.balance:
            return False
        self.balance[keep] += self.balance.pop(gone)
        self.outgoing[keep] += self.outgoing.pop(gone)
        self.alias[gone] = keep; self.closed_at[gone] = ts      # pending cashbacks and payments follow the alias
        self._record(keep, ts)
        return True

    def get_balance(self, ts, acc, time_at):
        self._process_cashbacks(ts)
        if acc not in self.history or (acc in self.closed_at and time_at >= self.closed_at[acc]):
            return None
        times, values = self.history[acc]
        i = bisect.bisect_right(times, time_at) - 1
        return None if i < 0 else values[i]

def test_bank():
    b = Bank()
    assert b.create_account(1, "a") and b.create_account(2, "b") and not b.create_account(3, "a")
    assert b.deposit(4, "a", 1000) == 1000 and b.deposit(5, "zz", 5) is None
    assert b.transfer(6, "a", "b", 300) == 700 and b.transfer(7, "a", "a", 1) is None
    assert b.transfer(8, "b", "a", 10_000) is None                          # insufficient funds
    assert b.create_account(9, "c") and b.transfer(10, "b", "c", 100) == 200
    assert b.top_spenders(11, 2) == ["a(300)", "b(100)"]
    assert b.top_spenders(11, 5) == ["a(300)", "b(100)", "c(0)"]
    pid = b.pay(12, "a", 500)                                               # cashback 10 due at 12 + DAY_MS
    assert pid == "payment1" and b.balance["a"] == 200
    assert b.get_payment_status(13, "a", pid) == "IN_PROGRESS"
    assert b.get_payment_status(12 + DAY_MS, "a", pid) == "CASHBACK_RECEIVED" and b.balance["a"] == 210
    assert b.top_spenders(12 + DAY_MS, 1) == ["a(800)"]                     # payments count as outgoing
    p2 = b.pay(DAY_MS + 20, "c", 100)                                       # cashback 2 due later
    assert b.merge_accounts(DAY_MS + 30, "b", "c") and b.balance["b"] == 200
    assert b.get_payment_status(DAY_MS + 40, "b", p2) == "IN_PROGRESS"     # the payment now belongs to b
    assert b.deposit(2 * DAY_MS + 20, "b", 0) == 202                        # merged account received c's cashback
    assert b.get_balance(2 * DAY_MS + 30, "c", 15) == 100                   # c's history before the merge
    assert b.get_balance(2 * DAY_MS + 30, "c", DAY_MS + 30) is None         # c no longer exists
    assert b.get_balance(2 * DAY_MS + 30, "a", 5) == 1000 and b.get_balance(2 * DAY_MS + 30, "a", 0) is None
    assert b.get_balance(2 * DAY_MS + 30, "a", 12 + DAY_MS) == 210
    print("banking system: all four levels pass")
test_bank()
```

**Discussion.** The design decision interviewers probe is the cashback heap. A tempting alternative is to credit cashback when `get_payment_status` is called, which passes simple tests but gives wrong balances to every other method between the due time and the status query. The second subtle point is the time recorded in the history: the cashback is credited at its due time, even if the next operation comes much later, so `get_balance` for an intermediate time must see it. This is why `_process_cashbacks` records with `due`, not `ts`. Third, the specification leaves open how a merged account's history should look; the implementation keeps `gone`'s history readable for times before the merge and returns `None` afterwards, and keeps `keep`'s own history, which only changes from the merge onwards. When a specification is ambiguous in the assessment, choose one reading, implement it consistently and state it in a comment; in a live interview, ask. The complexity is $O(1)$ amortised for deposits and transfers plus $O(\log P)$ per processed cashback with $P$ pending, $O(A\log A)$ for `top_spenders` over $A$ accounts (a heap of size $n$ gives $O(A\log n)$ if $n\ll A$), and $O(\log h)$ for a historical balance with $h$ recorded changes.

## Project 3: a file-storage service

**Specification (reconstructed).** *Level 1*: `add_file(name, size)` returns `False` if the name exists; `get_file_size(name)` returns the size or `None`; `delete_file(name)` returns the deleted size or `None`. *Level 2*: `get_n_largest(prefix, n)` returns the $n$ largest files whose names start with the prefix, as `"name(size)"`, largest first, ties by name. *Level 3*: users have a storage capacity; `add_user(user, capacity)` and `add_file_by(user, name, size)`, which fails if the file would exceed the user's remaining capacity and otherwise returns the remaining capacity. Files added by `add_file` belong to an administrator with unlimited capacity. *Level 4*: `merge_user(keep, gone)` transfers files and remaining capacity; `backup_user(user)` saves the user's files and returns their number; `restore_user(user)` replaces the user's files with the last backup (removing everything if there is none), skipping backed-up names that now belong to someone else, and returns the number restored.

```python
# Project 3: a cloud file-storage service built in four levels.
# Level 1: add, size, delete.  Level 2: the n largest files under a prefix.
# Level 3: users with storage capacity.  Level 4: merging users, backup and restore per user.
import heapq

class FileStore:
    ADMIN = "admin"                                   # files added without a user belong to an unlimited admin

    def __init__(self):
        self.files = {}                                # name -> (size, owner)
        self.capacity = {self.ADMIN: None}             # user -> capacity (None = unlimited)
        self.used = {self.ADMIN: 0}
        self.snapshots = {}                            # user -> {name: size} at the last backup

    # ---- level 1 ------------------------------------------------------------------
    def add_file(self, name, size):
        return self.add_file_by(self.ADMIN, name, size) is not None

    def get_file_size(self, name):
        return self.files[name][0] if name in self.files else None

    def delete_file(self, name):
        if name not in self.files:
            return None
        size, owner = self.files.pop(name)
        self.used[owner] -= size
        return size

    # ---- level 2 ------------------------------------------------------------------
    def get_n_largest(self, prefix, n):
        """Largest first, ties by name. O(m log n) for m matching files with a bounded heap."""
        matching = ((size, name) for name, (size, _) in self.files.items() if name.startswith(prefix))
        top = heapq.nsmallest(n, matching, key=lambda sn: (-sn[0], sn[1]))
        return [f"{name}({size})" for size, name in top]

    # ---- level 3 ------------------------------------------------------------------
    def add_user(self, user, capacity):
        if user in self.capacity:
            return False
        self.capacity[user] = capacity; self.used[user] = 0
        return True

    def _remaining(self, user):
        cap = self.capacity[user]
        return None if cap is None else cap - self.used[user]

    def add_file_by(self, user, name, size):
        """Returns the remaining capacity (or 0 for the unlimited admin), or None on failure."""
        if user not in self.capacity or name in self.files:
            return None
        rem = self._remaining(user)
        if rem is not None and size > rem:
            return None
        self.files[name] = (size, user); self.used[user] += size
        rem = self._remaining(user)
        return 0 if rem is None else rem

    # ---- level 4 ------------------------------------------------------------------
    def merge_user(self, keep, gone):
        if keep == gone or keep not in self.capacity or gone not in self.capacity or self.ADMIN in (keep, gone):
            return None
        for name, (size, owner) in list(self.files.items()):
            if owner == gone:
                self.files[name] = (size, keep)
        self.capacity[keep] += self.capacity.pop(gone)    # the remaining capacity of `gone` is added to `keep`
        self.used[keep] += self.used.pop(gone)
        self.snapshots.pop(gone, None)
        return self._remaining(keep)

    def backup_user(self, user):
        if user not in self.capacity:
            return None
        self.snapshots[user] = {name: size for name, (size, owner) in self.files.items() if owner == user}
        return len(self.snapshots[user])

    def restore_user(self, user):
        """Replace the user's files with the last backup (empty if none). A backed-up file whose name now
        belongs to another user is skipped. Returns the number of files restored."""
        if user not in self.capacity:
            return None
        for name, (size, owner) in list(self.files.items()):
            if owner == user:
                self.delete_file(name)
        restored = 0
        for name, size in self.snapshots.get(user, {}).items():
            if name not in self.files:
                self.files[name] = (size, user); self.used[user] += size; restored += 1
        return restored

def test_files():
    s = FileStore()
    assert s.add_file("/d/a.txt", 10) and not s.add_file("/d/a.txt", 5) and s.get_file_size("/d/a.txt") == 10
    s.add_file("/d/b.txt", 30); s.add_file("/d/c.txt", 30); s.add_file("/e/z.txt", 99)
    assert s.get_n_largest("/d/", 2) == ["/d/b.txt(30)", "/d/c.txt(30)"]
    assert s.delete_file("/d/a.txt") == 10 and s.delete_file("/d/a.txt") is None
    assert s.add_user("u", 100) and not s.add_user("u", 5)
    assert s.add_file_by("u", "/u/1", 60) == 40 and s.add_file_by("u", "/u/2", 50) is None
    assert s.add_user("v", 50) and s.add_file_by("v", "/v/1", 20) == 30
    assert s.merge_user("u", "v") == 70 and s.files["/v/1"][1] == "u"   # capacity 150, used 80
    assert s.backup_user("u") == 2
    s.delete_file("/u/1"); s.add_file_by("u", "/u/3", 5)
    assert s.restore_user("u") == 2 and s.get_file_size("/u/3") is None and s.get_file_size("/u/1") == 60
    assert s.used["u"] == 80
    print("file storage: all four levels pass")
test_files()
```

**Discussion.** Treating the level-1 files as owned by an unlimited administrator makes level 3 an extension instead of a special case: every file has an owner, and `add_file` is `add_file_by(ADMIN, …)`. The per-user `used` total is updated only in `add_file_by`, `delete_file` and the level-4 operations, so it stays equal to the sum of the owner's file sizes; the test checks this invariant after a restore. `get_n_largest` uses a bounded heap (`heapq.nsmallest` with a key that negates sizes), which costs $O(m\log n)$ for $m$ matching files; if prefix queries dominated, a trie or a sorted list of names would avoid scanning all files. The restore rule about names that now belong to another user is the kind of conflict a specification states in one sentence that is easy to miss.

### Practice with an interrupted project upgrade

An in-memory database gains snapshots and restore. Your old fixtures still pass, but a new restore test runs after overwriting a value and unexpectedly returns the later value. A snapshot implemented with a shallow copy can still share nested records with the live state. Write a three-step fixture that snapshots, mutates one nested value and restores. Check both the restored value and any index used to find it. Then retry the restore with the same snapshot and verify that the result is identical. If the new level adds persistence, decide what happens to a snapshot interrupted before its metadata is complete.

### Interview follow-up on account history after a merge

Accounts A, B and C exist. A starts with 100 and B with 200. At time 6, B pays 50, earning 1 unit of cashback due exactly one day later. A absorbs B at time 8. At time 10, A transfers 30 to C. A later balance query runs after the cashback is due. What is the correct history for A and B?

Immediately after the payment, B's balance is $200-50=150$. At the merge, A goes from 100 to $100+150=250$. At time 10, A goes down to 220 and C gains 30. The original payment remains attached to B in the queue, but its alias points to A, so the 1 unit is credited to A at the due time. Its balance is 220 just before the credit and 221 at the due time. B's own historical balance remains 150 at time 7. At time 8, B no longer exists as a separate account. Returning A's 250 for that historical lookup would change the meaning of the old account's history. A transfer requested with B as the source after the merge must fail under this contract, even though its pending payment follows the alias.

```python
history_bank = Bank()
assert history_bank.create_account(1, "A")
assert history_bank.create_account(2, "B")
assert history_bank.create_account(3, "C")
assert history_bank.deposit(4, "A", 100) == 100
assert history_bank.deposit(5, "B", 200) == 200
history_payment = history_bank.pay(6, "B", 50)
assert history_payment == "payment1"
assert history_bank.merge_accounts(8, "A", "B")
assert history_bank.transfer(9, "B", "C", 30) is None
assert history_bank.transfer(10, "A", "C", 30) == 220
assert history_bank.get_balance(11, "B", 7) == 150
assert history_bank.get_balance(12, "B", 8) is None
assert history_bank.get_balance(13, "A", 8) == 250
history_due = 6 + DAY_MS
assert history_bank.get_balance(history_due + 50, "A", history_due - 1) == 220
assert history_bank.get_balance(history_due + 51, "A", history_due) == 221
assert history_bank.get_payment_status(history_due + 52, "A", history_payment) == "CASHBACK_RECEIVED"
```

## Common failure modes and how to check for them

The same handful of errors appears across these projects. *Off-by-one in time intervals*: decide once whether intervals are half-open and test both ends. *Aggregates out of sync*: update totals in the same helper that changes the item. *Mutable snapshots*: copying a dictionary of tuples is safe, copying a dictionary of lists by `dict(d)` is not; test by mutating after a backup. *Non-deterministic ordering*: every sorted output needs an explicit tie-break, and Python's dictionaries iterate in insertion order, not sorted order. *Events processed late*: anything that changes state at a scheduled time must be applied before every operation, not only in the method that reports it. *Rewrites under time pressure*: if a later level forces a redesign, write the new structure next to the old one, migrate method by method, and keep the tests passing, instead of deleting working code.

## Laboratory: extensions and a randomised invariant test

The first extension adds payment cancellation to the bank (Exercise 161.3) with lazy deletion from the heap: a cancelled payment's cashback stays in the heap and is discarded when it reaches the top. The second is the randomised test of Exercise 161.4: 50 random sequences of 300 operations over a few users and file names, checking after every step that each user's `used` total equals the sum of their files' sizes and never exceeds the capacity.

```python
# Extensions: cancelling a payment with lazy heap deletion (Exercise 161.3) and a randomised invariant test
# of the file store (Exercise 161.4).
import heapq, random

class BankWithCancel(Bank):
    def __init__(self):
        super().__init__(); self.cancelled = set(); self.amounts = {}

    def pay(self, ts, acc, amount):
        pid = super().pay(ts, acc, amount)
        if pid is not None:
            self.amounts[pid] = amount
        return pid

    def _process_cashbacks(self, ts):
        while self.cashbacks and self.cashbacks[0][0] <= ts:
            if f"payment{self.cashbacks[0][1]}" in self.cancelled:
                heapq.heappop(self.cashbacks); continue                 # lazily discard a cancelled cashback
            super()._process_cashbacks(self.cashbacks[0][0])

    def cancel_payment(self, ts, acc, pid):
        self._process_cashbacks(ts)
        if pid not in self.payments or pid in self.cancelled or self._resolve(self.payments[pid][0]) != acc \
                or ts >= self.payments[pid][1]:
            return None
        self.cancelled.add(pid)
        amount = self.amounts[pid]
        self.balance[acc] += amount; self.outgoing[acc] -= amount; self._record(acc, ts)
        return True

c = BankWithCancel(); c.create_account(1, "a"); c.deposit(2, "a", 1000)
p = c.pay(3, "a", 500)
assert c.cancel_payment(4, "a", p) and c.balance["a"] == 1000 and c.outgoing["a"] == 0
assert c.deposit(3 + DAY_MS, "a", 0) == 1000                                # no cashback after cancelling
p2 = c.pay(5 + DAY_MS, "a", 100)
assert c.cancel_payment(5 + 2 * DAY_MS, "a", p2) is None and c.balance["a"] == 902   # too late: cashback received
print("payment cancellation: pass")

def random_filestore_test(steps, seed):
    rng = random.Random(seed); s = FileStore(); users = ["u", "v", "w"]; names = [f"/f{i}" for i in range(8)]
    for _ in range(steps):
        op = rng.choice(["add_user", "add", "delete", "merge", "backup", "restore"])
        if op == "add_user": s.add_user(rng.choice(users), rng.randint(0, 60))
        elif op == "add": s.add_file_by(rng.choice(users + ["admin"]), rng.choice(names), rng.randint(1, 30))
        elif op == "delete": s.delete_file(rng.choice(names))
        elif op == "merge": s.merge_user(rng.choice(users), rng.choice(users))
        elif op == "backup": s.backup_user(rng.choice(users))
        else: s.restore_user(rng.choice(users))
        for u in s.capacity:
            assert s.used[u] == sum(size for size, owner in s.files.values() if owner == u), (op, u)
            assert s.capacity[u] is None or s.used[u] <= s.capacity[u], (op, u)
    return True
assert all(random_filestore_test(300, seed) for seed in range(50))
print("file store invariants hold over 50 random sequences of 300 operations")
```

Both pass. Small sets of names and users matter in the randomised test: with eight file names and three users, duplicate names, merges of a user with itself, restores without backups and capacity failures occur in almost every sequence, which is what exercises the edge cases. The capacity invariant holds after restores because capacity never decreases and a backup was within capacity when it was taken; a specification that allowed capacity to shrink would break this, and the test would detect it.

## Interview questions with model answers

**"Why did you choose lazy expiry for TTLs?"** A field's visibility at time $t$ depends only on its own expiry time, so checking it on read is exact and keeps writes $O(1)$; nothing else in the state changes when a field expires. The cost is memory held by expired entries until they are overwritten or swept. If expiry had side effects (freeing quota, notifying a user), the system would need eager processing with a heap or timer wheel.

**"How would you make the bank thread-safe?"** Each public method reads and writes several accounts, so per-account locks must be acquired in a global order (for example sorted by identifier) to avoid deadlock in concurrent transfers, and the cashback heap needs its own lock or a single-threaded event loop (Chapter 66). For an assessment, a single coarse lock around each public method is correct and simple.

**"What changes if timestamps can arrive out of order?"** Histories become insertions into the middle of sorted lists, and cashback processing at an earlier time than already-processed events is ill-defined. The usual fix is to make the system an event log sorted by time and recompute derived state (event sourcing), or to reject out-of-order events with an error.

## Exercises

**Exercise 161.1.** Extend the in-memory database with `get_value_at(key, field, ts, t_past)`, the value a field had at a past time, including deleted and overwritten values.

*Solution.* Keep, per (key, field), a list of (timestamp, value, expires_at) entries appended on every set and a tombstone `(ts, None, None)` on delete. The value at $t_{\mathrm{past}}$ is found by binary search for the last entry at or before $t_{\mathrm{past}}$; return it if it is not a tombstone and $t_{\mathrm{past}}<$ its expiry, else the empty string. The current state becomes the last entry of each list, so the existing methods read it from there.

**Exercise 161.2.** In the banking system, `top_spenders` sorts all accounts on every call. Make it faster when calls are frequent and $n$ is small.

*Solution.* With $A$ accounts and small $n$, `heapq.nsmallest(n, items, key=lambda kv: (-kv[1], kv[0]))` costs $O(A\log n)$. If calls vastly outnumber updates, maintain a sorted container of `(-total, id)` pairs (for example `sortedcontainers.SortedList`, or a balanced tree, Chapter 124), removing and reinserting an account when its total changes, at $O(\log A)$ per update and $O(n)$ per query.

**Exercise 161.3.** A later level asks to cancel a pending payment before its cashback, refunding the payment and removing the cashback. Implement `cancel_payment(ts, id, payment)`.

*Solution.* A heap does not support deletion of arbitrary elements, so mark the payment as cancelled in `self.payments` and skip cancelled entries when they are popped (lazy deletion). Refund the amount to the resolved owner, subtract it from `outgoing`, record the balance, and return `True`; return `None` if the payment is unknown, does not belong to the account, or its cashback has already been received.

**Exercise 161.4.** Write a randomised test that checks the file store's invariant `used[u] == sum of sizes of files owned by u` after any sequence of operations.

*Solution.* Generate random sequences of `add_user`, `add_file_by`, `delete_file`, `merge_user`, `backup_user` and `restore_user` with random arguments drawn from small sets (so collisions and failures happen), apply them, and after each step compare `used` with a recomputation from `files`, and check that no user exceeds capacity. Small argument sets make edge cases frequent; a fixed seed makes failures reproducible (Chapter 110 discusses property-based testing).

## Fundamentals and follow-up

### Progressive coding requirements

**Fundamentals.** A key-value store adds an optional expiration time. What should retrieval return just before the documented expiry boundary?

**Follow-up.** Design tests for a store supporting time-to-live, overwrites and range queries.

### Worked solutions

**Fundamentals.** It should return the value. At the boundary, follow the declared inclusive or exclusive rule consistently.

**Follow-up.** Use a fake monotonic clock to test times immediately before, at and after expiry. Overwrite a short-lived value with a new longer-lived version and ensure the old expiry event cannot delete the replacement. For range queries, include mixed expired and live keys and verify filter and ordering behavior.

## Further reading

Public descriptions of the format, read as indications rather than authority: CodeSignal's documentation of its Industry Coding Framework; community reports of Anthropic online assessments on 1Point3Acres (in-memory database and banking system threads, 2024–2025), the PracHub compilations of the banking-system problem, and preparation guides by Hello Interview and Lodely. Anthropic's careers pages describe its interview process and the rules on AI assistance for each assessment. Chapter 110 (testing and debugging), Chapter 107 (object-oriented design) and Chapter 66 (concurrency) develop the general skills these projects test.
