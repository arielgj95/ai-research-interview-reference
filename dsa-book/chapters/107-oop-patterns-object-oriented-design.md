# Object-oriented programming, design patterns, and object-oriented design

A rate limiter should give each client its own budget. A reservation object should prevent releasing the same room twice. Both designs benefit from naming the part of the program that owns the state and the rules it must enforce whenever the state changes.

Start with an operation and a promise the caller can observe. Then decide which object can enforce that promise, what state it needs, and how the design responds to a retry, an error, or a new policy.

## Why objects: invariants and responsibilities

An object bundles state with the operations that may change it. Its purpose is to protect an **invariant**, a property of the state that must hold whenever no operation is in progress. A bank account's balance equals the sum of its transactions; an LRU cache's size never exceeds its capacity and its order list contains exactly the keys of its map; a parking lot never assigns two vehicles to one spot. If any code anywhere could modify the state directly, every piece of code would be responsible for the invariant, and one careless line could break it. If only the object's methods modify the state, the invariant needs to be checked only in those methods: each method may assume the invariant on entry and must re-establish it on exit.

This view gives practical rules. A class should have one coherent responsibility, so that its invariant is simple to state. Its public methods are the operations that clients need, named in the problem's vocabulary (`park`, `leave`, `available_spots`), not in the vocabulary of the implementation (`set_spot_array_index`). Its internal representation is private and can change without affecting clients. Each method validates its inputs and fails explicitly (raising an exception with a clear message) rather than corrupting state.

## Classes in Python

A class defines a type; calling it creates an instance and runs `__init__` to establish the invariant. Methods receive the instance as the first parameter (`self`).

```python
class BankAccount:
    """Invariant: balance == sum of amounts in history, and balance >= 0."""
    def __init__(self, owner: str):
        self.owner = owner
        self._balance = 0            # leading underscore: internal by convention
        self._history = []
    def deposit(self, amount: int) -> None:
        if amount <= 0:
            raise ValueError("deposit must be positive")
        self._balance += amount
        self._history.append(amount)
    def withdraw(self, amount: int) -> None:
        if amount <= 0:
            raise ValueError("withdrawal must be positive")
        if amount > self._balance:
            raise ValueError("insufficient funds")
        self._balance -= amount
        self._history.append(-amount)
    @property
    def balance(self) -> int:        # read-only view of internal state
        return self._balance

acct = BankAccount("ana")
acct.deposit(100); acct.withdraw(30)
assert acct.balance == 70 and sum(acct._history) == acct.balance
try:
    acct.withdraw(1000); raise AssertionError("should have failed")
except ValueError:
    assert acct.balance == 70        # failed operation left the invariant intact
```

**Encapsulation in Python is by convention.** Python has no `private` keyword. A single leading underscore marks an attribute as internal; a double leading underscore (`__x`) triggers name mangling (`_ClassName__x`) to avoid accidental clashes in subclasses, not to enforce privacy. In interviews, use the single underscore and expose read access through properties or methods.

**Instance, class, and static methods.** Instance methods operate on one object. `@classmethod` methods receive the class (`cls`) and are used for alternative constructors (`Date.from_string("2026-11-02")`) and for behaviour that subclasses should inherit with their own class. `@staticmethod` methods receive neither and are plain functions placed in the class's namespace for organization; a module-level function is often clearer.

**Properties** let an attribute access run code: a read-only `balance`, a computed `area`, or validation on assignment through a setter. They allow a class to start with plain attributes and add logic later without changing clients.

**The data model.** Python's built-in operations call special ("dunder") methods: `len(x)` calls `x.__len__()`, `x[i]` calls `__getitem__`, `x in c` calls `__contains__` (or iterates), `for` calls `__iter__`, `==` calls `__eq__`, `<` calls `__lt__`, `hash(x)` calls `__hash__`, `repr(x)` calls `__repr__`, `with x:` calls `__enter__` and `__exit__`. Implementing them makes custom classes behave like built-in types. Rules worth knowing: `__repr__` should be unambiguous and is used in debugging output; defining `__eq__` without `__hash__` makes instances unhashable (Chapter 106); `functools.total_ordering` derives the remaining comparisons from `__eq__` and `__lt__`; and comparisons must be consistent (a total order) or sorting and heaps misbehave.

**Dataclasses** generate `__init__`, `__repr__` and `__eq__` from annotated fields. The option `frozen=True` makes instances immutable and hashable, suitable for value objects (coordinates, money amounts, keys); `order=True` adds comparisons by field order; and the `default_factory` argument of `field` avoids the shared mutable default problem. Dataclass equality compares field values, which changes semantics when objects were previously compared by identity, so add it deliberately.

## Inheritance, polymorphism, and protocols

**Inheritance** defines a class as an extension of another: the subclass inherits attributes and methods and may override them, calling the parent's version with `super()`. **Polymorphism** means that code written against an interface works with any object that provides it: a function that calls `shape.area()` works for circles and rectangles alike.

The test for correct inheritance is the **Liskov substitution principle**: wherever an instance of the base class is expected, an instance of the subclass must work without the client noticing a difference in the guaranteed behaviour. The classic violation is a `Square` subclass of a mutable `Rectangle`: a client that sets the width and then the height of a rectangle expects the area to be their product, which a square that keeps its sides equal violates. Inheritance should model "is substitutable for", not "is a kind of" in everyday language.

Python offers two ways to state an interface. An **abstract base class** (a subclass of `ABC` whose required methods carry the `abstractmethod` decorator) requires subclasses to implement methods and prevents instantiation of incomplete classes; it uses nominal typing (a class must inherit to conform). A **protocol** (a subclass of `Protocol` from `typing`) describes the methods required and accepts any class that has them, without inheritance (structural typing, checked by static type checkers); this matches Python's "duck typing", in which any object with the right methods works. In interviews, an ABC communicates intent clearly, and duck typing (or a protocol) keeps components decoupled.

**Multiple inheritance** is allowed; Python resolves attribute lookup by the **method resolution order** (MRO), a linearization of the class hierarchy computed by the C3 algorithm, visible as `Class.__mro__`. `super()` follows the MRO, not simply the parent, which makes cooperative multiple inheritance (mixins) possible. In interview designs, prefer composition; use mixins only for small, orthogonal capabilities.

## Design principles

**Composition over inheritance.** Build objects from other objects that they hold and delegate to, rather than inheriting behaviour. A `Car` has an `Engine`; a cache has an eviction policy. Composition allows behaviour to be swapped at run time, keeps classes small, and avoids deep hierarchies in which a change to a base class breaks distant subclasses.

**Dependency injection.** A class receives its collaborators (a clock, a storage backend, a random number generator, a payment gateway) through its constructor instead of creating them. This makes the class testable (inject a fake clock to test expiry without sleeping) and configurable. Interviewers often ask "how would you test this?"; dependency injection is the answer.

**The SOLID principles** summarize these ideas and are worth knowing by name, applied with judgement. *Single responsibility*: a class should have one reason to change. *Open–closed*: add behaviour by adding code (a new strategy class), not by editing existing code (a growing `if` chain). *Liskov substitution*: as above. *Interface segregation*: clients should not depend on methods they do not use; prefer small interfaces. *Dependency inversion*: high-level policy should depend on abstractions (a `Storage` interface), not on concrete details (a specific database client). In a 45-minute interview, the principles justify choices; they do not require elaborate class hierarchies, and over-engineering is penalized as much as a monolith.

## Design patterns

A design pattern is a named, reusable structure for a recurring design problem. Patterns originated in object-oriented languages without first-class functions; in Python, several reduce to passing a function. The patterns below are those that appear in interview-sized problems, each with its purpose, a minimal implementation, and its trade-off.

**Strategy.** Encapsulate interchangeable algorithms behind a common interface, chosen at run time: pricing rules, eviction policies, rate-limiting policies, sorting comparators. In Python, a strategy can be a function or an object with one method; use an object when the strategy has state or several related methods.

**Factory and registration.** Create objects without the client naming concrete classes: `make_vehicle("truck")`. An explicit registry (a dictionary from names to classes, filled by a decorator) keeps the factory open to extension without editing it.

**Adapter and facade.** An adapter wraps an object to give it the interface a client expects (wrapping a third-party payment client to fit your `PaymentGateway` interface). A facade provides a simple interface to a complex subsystem (one `checkout()` method coordinating inventory, payment and shipping).

**Decorator and proxy.** A decorator wraps an object with the same interface and adds behaviour (logging, caching, retries, metrics) without changing the object; Python's function decorators are the same idea for functions. A proxy also has the same interface but controls access (lazy loading, access control, remote calls).

**Observer (publish–subscribe).** Subjects notify registered observers of events without knowing who they are. Lifecycle matters: observers must be able to unsubscribe, a failing observer should not break the others, and strong references from the subject keep observers alive (weak references avoid leaks).

**Command.** Represent an operation as an object with `execute` and, for undo, `undo`. A history stack of commands implements undo and redo in editors and transactional systems.

**State.** An object's behaviour depends on its state (an order is pending, paid, shipped, delivered, cancelled; a vending machine is idle, has money, dispensing). Either encode the states and allowed transitions in an explicit transition table, or give each state its own class with methods for each event. Both are better than scattered `if` statements, because the allowed transitions are visible in one place and illegal transitions are rejected.

**Chain of responsibility.** Pass a request along a chain of handlers until one handles it, or let each validate and pass it on: request validation, middleware, approval workflows.

**Iterator.** Provide sequential access without exposing representation; in Python, implement `__iter__` (often as a generator).

**Builder.** Construct a complex object step by step (a query, a configuration), often with a fluent interface; in Python, keyword arguments and dataclasses cover most cases.

**Template method versus higher-order functions.** A base class defines an algorithm's skeleton and subclasses override steps. In Python, passing the varying steps as functions is often simpler.

**Repository.** Hide data storage behind an interface (`get`, `add`, `find_by_owner`), so that business logic does not depend on the database and tests can use an in-memory implementation.

**Singleton.** Ensure a class has one instance. It is mostly a cautionary pattern: it introduces global state, hidden dependencies and test interference. In Python, a module-level object is already a singleton; prefer creating one instance and injecting it.

```python
from abc import ABC, abstractmethod
from collections import OrderedDict

# Strategy + composition: a cache whose eviction policy is injected.
class EvictionPolicy(ABC):
    @abstractmethod
    def touch(self, key): ...
    @abstractmethod
    def remove(self, key): ...
    @abstractmethod
    def victim(self): ...

class LRUPolicy(EvictionPolicy):
    def __init__(self):
        self._order = OrderedDict()
    def touch(self, key):
        self._order.pop(key, None); self._order[key] = True
    def remove(self, key):
        self._order.pop(key, None)
    def victim(self):
        return next(iter(self._order))

class FIFOPolicy(EvictionPolicy):
    def __init__(self):
        self._order = OrderedDict()
    def touch(self, key):
        self._order.setdefault(key, True)        # insertion order only
    def remove(self, key):
        self._order.pop(key, None)
    def victim(self):
        return next(iter(self._order))

class Cache:
    def __init__(self, capacity, policy: EvictionPolicy):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity, self.policy, self._data = capacity, policy, {}
    def get(self, key, default=None):
        if key not in self._data:
            return default
        self.policy.touch(key)
        return self._data[key]
    def put(self, key, value):
        if key not in self._data and len(self._data) == self.capacity:
            old = self.policy.victim(); self.policy.remove(old); del self._data[old]
        self._data[key] = value; self.policy.touch(key)

for policy, expected in [(LRUPolicy(), {"a", "c"}), (FIFOPolicy(), {"b", "c"})]:
    c = Cache(2, policy)
    c.put("a", 1); c.put("b", 2); c.get("a"); c.put("c", 3)
    assert set(c._data) == expected

# Decorator: add metrics to any cache-like object without changing it.
class CountingCache:
    def __init__(self, inner):
        self.inner, self.hits, self.misses = inner, 0, 0
    def get(self, key, default=None):
        sentinel = object()
        value = self.inner.get(key, sentinel)
        if value is sentinel:
            self.misses += 1; return default
        self.hits += 1; return value
    def put(self, key, value):
        self.inner.put(key, value)

cc = CountingCache(Cache(2, LRUPolicy()))
cc.put("x", 1); cc.get("x"); cc.get("y")
assert (cc.hits, cc.misses) == (1, 1)

# Command with undo.
class Editor:
    def __init__(self):
        self.text, self._undo = "", []
    def run(self, command):
        command.execute(self); self._undo.append(command)
    def undo(self):
        if self._undo:
            self._undo.pop().undo(self)

class Insert:
    def __init__(self, pos, s): self.pos, self.s = pos, s
    def execute(self, ed): ed.text = ed.text[:self.pos] + self.s + ed.text[self.pos:]
    def undo(self, ed): ed.text = ed.text[:self.pos] + ed.text[self.pos + len(self.s):]

ed = Editor(); ed.run(Insert(0, "world")); ed.run(Insert(0, "hello "))
assert ed.text == "hello world"
ed.undo(); assert ed.text == "world"

# State machine as an explicit transition table.
class Order:
    TRANSITIONS = {("pending", "pay"): "paid", ("paid", "ship"): "shipped",
                   ("shipped", "deliver"): "delivered", ("pending", "cancel"): "cancelled",
                   ("paid", "cancel"): "cancelled"}
    def __init__(self): self.state = "pending"
    def handle(self, event):
        nxt = self.TRANSITIONS.get((self.state, event))
        if nxt is None:
            raise ValueError(f"cannot {event} an order that is {self.state}")
        self.state = nxt

o = Order(); o.handle("pay"); o.handle("ship")
try:
    o.handle("cancel"); raise AssertionError
except ValueError as e:
    assert "shipped" in str(e)
print("pattern examples pass")
```

### Practice with an observer that unsubscribes during a callback

Publish an event to listeners A and B. Listener A removes B during its callback. Decide whether B still receives this event. A snapshot of the listener list at the start of delivery means it does, while a freshly checked membership rule can skip B. Either policy can work if the caller knows which delivery semantics it gets. Iterating directly over a list while removing from it can accidentally skip a later listener even when it should still receive the event. Test removal of the current listener and removal of the next one. Decide whether a failing callback stops delivery, or whether the dispatcher records the failure and continues. For an event that changes application state, also specify which side effects are safe to retry.

## A procedure for object-oriented design interviews

**Clarify scope and use cases.** "Design a parking lot" could mean one floor or many, cars only or several vehicle types, payment or not, reservations or not. Ask for the core use cases and list them: park a vehicle, remove a vehicle, find available spots, compute the fee. Agree on what is out of scope.

**Identify entities and their responsibilities.** Nouns in the use cases suggest classes (lot, level, spot, vehicle, ticket); verbs suggest methods (park, leave, pay). Keep only those with state or behaviour; a noun that is just a value becomes a field or an enumeration.

**Define relationships and invariants.** Which objects own which (a lot owns levels, a level owns spots)? What must always hold (a spot holds at most one vehicle; every active ticket refers to an occupied spot)? Which object enforces each invariant?

**Choose data structures for the operations.** "Find an available spot of the right size quickly" suggests a set or heap of free spots per size, not a scan over all spots. Efficiency matters in design interviews too; interviewers ask for the complexity of operations.

**Write the interface, then the code.** Sketch the public methods with signatures, confirm with the interviewer, then implement the core use cases with tests. Leave extension points where the interviewer is likely to go (pricing strategy, spot-assignment strategy).

**Discuss extensions, concurrency and errors.** How would you add reservations, electric-vehicle charging, multiple entrances? What happens if two cars try to take the last spot at the same time (a lock around assignment, or an atomic operation in a database)? Which errors are raised and when?

## Case study: a parking lot

Requirements: several levels, each with spots of three sizes (motorcycle, compact, large); vehicles (motorcycle, car, bus) fit spots of their size or larger, except that a bus needs a large spot; parking returns a ticket; leaving frees the spot and computes a fee from the duration by an hourly rate per vehicle type; queries for free spots per size. The design uses an enumeration for sizes, a frozen dataclass for tickets, a heap of free spot identifiers per size so that the lowest-numbered (nearest) spot is assigned in $O(\log n)$, a dictionary from ticket to spot, an injected clock for testable fees, and a pricing strategy.

```python
import heapq, itertools
from dataclasses import dataclass
from enum import IntEnum

class Size(IntEnum):
    MOTORCYCLE = 1
    COMPACT = 2
    LARGE = 3

VEHICLE_MIN_SIZE = {"motorcycle": Size.MOTORCYCLE, "car": Size.COMPACT, "bus": Size.LARGE}

@dataclass(frozen=True)
class Ticket:
    ticket_id: int
    vehicle_type: str
    spot: tuple          # (size, spot_id)
    start: float

def hourly_pricing(vehicle_type, hours):
    rate = {"motorcycle": 1.0, "car": 2.5, "bus": 6.0}[vehicle_type]
    return rate * max(1, -(-hours // 1))      # charge whole hours, at least one

class ParkingLot:
    """Invariant: every spot is either in exactly one free heap or held by exactly one active ticket."""
    def __init__(self, spots_per_size, clock, pricing=hourly_pricing):
        self._free = {size: list(range(count)) for size, count in spots_per_size.items()}
        for heap in self._free.values():
            heapq.heapify(heap)
        self._active = {}
        self._ids = itertools.count(1)
        self._clock, self._pricing = clock, pricing
    def park(self, vehicle_type):
        if vehicle_type not in VEHICLE_MIN_SIZE:
            raise ValueError(f"unknown vehicle type {vehicle_type!r}")
        for size in sorted(Size):                      # smallest adequate size first
            if size >= VEHICLE_MIN_SIZE[vehicle_type] and self._free.get(size):
                spot = (size, heapq.heappop(self._free[size]))
                ticket = Ticket(next(self._ids), vehicle_type, spot, self._clock())
                self._active[ticket.ticket_id] = ticket
                return ticket
        return None                                    # lot full for this vehicle
    def leave(self, ticket_id):
        ticket = self._active.pop(ticket_id, None)
        if ticket is None:
            raise KeyError(f"no active ticket {ticket_id}")
        size, spot_id = ticket.spot
        heapq.heappush(self._free[size], spot_id)
        hours = (self._clock() - ticket.start) / 3600
        return self._pricing(ticket.vehicle_type, hours)
    def free_count(self, size):
        return len(self._free.get(size, []))

now = [0.0]
lot = ParkingLot({Size.MOTORCYCLE: 1, Size.COMPACT: 2, Size.LARGE: 1}, clock=lambda: now[0])
m1 = lot.park("motorcycle"); m2 = lot.park("motorcycle")    # second motorcycle overflows to compact
assert m1.spot == (Size.MOTORCYCLE, 0) and m2.spot == (Size.COMPACT, 0)
bus = lot.park("bus"); assert bus.spot == (Size.LARGE, 0)
assert lot.park("bus") is None
now[0] = 2.5 * 3600
assert lot.leave(bus.ticket_id) == 18.0                     # 3 whole hours at 6.0
assert lot.free_count(Size.LARGE) == 1
try:
    lot.leave(bus.ticket_id); raise AssertionError
except KeyError:
    pass
```

Extensions the interviewer may ask about: several levels (a `Level` class holding the free heaps, and a lot that tries levels in order or picks the level nearest an entrance); different assignment strategies (inject a strategy that chooses among candidate spots); reservations (a reserved state for spots with expiry); concurrency (a lock around `park` and `leave`, or, in a distributed deployment, atomic reservations in a database). The complexity of `park` is $O(\log n)$ for the heap pop (times the constant number of sizes), and `leave` is $O(\log n)$.

## Case study: an in-memory key-value store with transactions

This is a typical multi-part practical problem. Part 1: `set`, `get`, `delete`. Part 2: nested transactions with `begin`, `commit` and `rollback`. Part 3: `count(value)` returning the number of keys with a given value, in $O(1)$. Part 4: time-to-live on keys.

The design keeps a base dictionary and a stack of transaction layers, each recording the changes made in that transaction (with a sentinel for deletion). A read looks from the top layer down. Commit merges the top layer into the one below (or into the base). Rollback discards the top layer. The value counts are maintained incrementally on every effective change and restored on rollback by recomputing from the layers' recorded previous values; the simplest correct approach records, for each key changed in a layer, its value before the transaction began, so rollback can restore both the key and the counts.

```python
from collections import Counter

class KVStore:
    _DELETED = object()

    def __init__(self):
        self._data = {}
        self._counts = Counter()
        self._undo = []                 # stack of {key: previous value or _DELETED}

    # Part 1
    def get(self, key):
        return self._data.get(key)
    def set(self, key, value):
        self._record(key)
        self._apply(key, value)
    def delete(self, key):
        if key in self._data:
            self._record(key)
            self._apply(key, self._DELETED)

    # Part 3: O(1) count by value, maintained on every change
    def count(self, value):
        return self._counts[value]

    # Part 2: nested transactions via undo logs
    def begin(self):
        self._undo.append({})
    def rollback(self):
        if not self._undo:
            raise RuntimeError("no transaction")
        for key, previous in self._undo.pop().items():
            self._apply(key, previous)
    def commit(self):
        if not self._undo:
            raise RuntimeError("no transaction")
        top = self._undo.pop()
        if self._undo:                       # merge into the enclosing transaction's log
            for key, previous in top.items():
                self._undo[-1].setdefault(key, previous)

    # internals
    def _record(self, key):
        if self._undo and key not in self._undo[-1]:
            self._undo[-1][key] = self._data.get(key, self._DELETED)
    def _apply(self, key, value):
        old = self._data.get(key, self._DELETED)
        if old is not self._DELETED:
            self._counts[old] -= 1
        if value is self._DELETED:
            self._data.pop(key, None)
        else:
            self._data[key] = value; self._counts[value] += 1

kv = KVStore()
kv.set("a", 10); kv.set("b", 10)
assert kv.count(10) == 2
kv.begin(); kv.set("a", 20); kv.begin(); kv.delete("b")
assert kv.get("b") is None and kv.count(10) == 0 and kv.count(20) == 1
kv.rollback()                                   # inner transaction undone
assert kv.get("b") == 10 and kv.count(10) == 1
kv.commit()                                     # outer committed
assert kv.get("a") == 20 and kv.count(20) == 1 and kv.count(10) == 1
kv.begin(); kv.set("c", 5); kv.begin(); kv.set("c", 6); kv.commit(); kv.rollback()
assert kv.get("c") is None and kv.count(5) == 0 and kv.count(6) == 0
print("key-value store passes its tests")
```

The undo-log design gives $O(1)$ reads (the base dictionary always holds the current view), $O(1)$ writes, and rollback in time proportional to the number of keys changed in the transaction. An alternative design stores each transaction's writes in a layer and reads through the layers, which makes commit cheap but reads $O(d)$ for nesting depth $d$. Stating the trade-off and choosing is the point of part 2. The commit of a nested transaction merges its undo log into the parent's, keeping the parent's earlier "previous value" when both changed a key (`setdefault`), so that rolling back the parent restores the state before the parent began. Part 4 (expiry) adds a heap of (expiry time, key) with lazy deletion and an injected clock; expired keys are removed on access and periodically.

## Case study: rate limiters with interchangeable policies

A rate limiter decides whether a request from a client is allowed. Policies: **fixed window** (at most $N$ requests per calendar minute; simple but allows bursts of $2N$ around a window boundary), **sliding log** (store timestamps of recent requests; exact but memory proportional to $N$), **sliding window counter** (weight the previous window's count by its overlap; approximate, constant memory), and **token bucket** (tokens accumulate at rate $r$ up to capacity $b$; each request consumes one; allows bursts up to $b$ and a long-run rate of $r$). Chapter 70 discusses distributed rate limiting; here the object-oriented design: a `RateLimiter` holding a policy object per client, created by a factory, with an injected clock.

```python
from collections import deque

class TokenBucket:
    def __init__(self, rate, capacity, now):
        self.rate, self.capacity = rate, capacity
        self.tokens, self.last = capacity, now
    def allow(self, now):
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now
        if self.tokens >= 1:
            self.tokens -= 1; return True
        return False

class SlidingLog:
    def __init__(self, limit, window, now):
        self.limit, self.window, self.log = limit, window, deque()
    def allow(self, now):
        while self.log and self.log[0] <= now - self.window:
            self.log.popleft()
        if len(self.log) < self.limit:
            self.log.append(now); return True
        return False

class RateLimiter:
    def __init__(self, policy_factory, clock):
        self._factory, self._clock, self._per_client = policy_factory, clock, {}
        self._last_seen = None

    def allow(self, client):
        now = self._clock()
        if self._last_seen is not None and now < self._last_seen:
            raise ValueError("the clock moved backward")
        self._last_seen = now
        if client not in self._per_client:
            self._per_client[client] = self._factory(now)
        return self._per_client[client].allow(now)

t = [0.0]
rl = RateLimiter(lambda now: TokenBucket(rate=1.0, capacity=3, now=now), clock=lambda: t[0])
assert [rl.allow("u") for _ in range(4)] == [True, True, True, False]   # burst of 3
t[0] = 2.0
assert [rl.allow("u") for _ in range(3)] == [True, True, False]         # 2 tokens refilled
rl2 = RateLimiter(lambda now: SlidingLog(limit=2, window=10, now=now), clock=lambda: t[0])
t[0] = 0; assert rl2.allow("v") and rl2.allow("v") and not rl2.allow("v")
t[0] = 10; assert rl2.allow("v")                                         # oldest entries expired
```

### Test client isolation with an injected clock

Give each client a token bucket with capacity two and a refill rate of one token per second. A token is permission to make one request. At time zero, client A can make two requests and uses both tokens. A third request from A fails. A request from B at that same time succeeds because B has its own bucket. At time one, A has regained one token and B has returned to its capacity of two.

The wrapper accepts a clock function so the test can advance time explicitly. Require that readings stay the same or increase between calls. If the clock goes backward, reject the reading before giving it to a policy. Otherwise the bucket can subtract tokens or the sliding log can count events against the wrong interval. Use a monotonic clock for measuring elapsed time in a running process.

```python
clock_reading = [0]
limiter = RateLimiter(lambda now: TokenBucket(1, 2, now), lambda: clock_reading[0])
assert [limiter.allow("A") for _ in range(3)] == [True, True, False]
assert limiter.allow("B")
clock_reading[0] = 1
assert limiter.allow("A")
clock_reading[0] = 0
try:
    limiter.allow("B")
except ValueError:
    pass
else:
    raise AssertionError("a backward clock reading was accepted")
clock_reading[0] = 1
assert [limiter.allow("B") for _ in range(3)] == [True, True, False]
```

This test follows the public method throughout. It catches a bug in the wrapper even if tests of the individual policy classes pass. For a concurrent implementation, protect the lookup and mutation of the per-client state together.

## Case study: a file system with size queries

Requirements: `mkdir(path)`, `write(path, size)` creating or overwriting a file, `size(path)` returning the total size of a file or directory, `ls(path)`. A tree of directory nodes, each with a dictionary of children, models the hierarchy. A naive `size` sums recursively in time proportional to the subtree; to make it $O(\text{depth})$, each directory stores the total size of its subtree, updated along the path from the file to the root on every write. This is the same idea as maintaining aggregates in augmented trees (Chapter 124): store derived data and update it on the path of a change.

```python
class Dir:
    def __init__(self):
        self.children, self.total = {}, 0

class FileSystem:
    def __init__(self):
        self.root = Dir()
    def _walk(self, parts, create=False):
        node, path = self.root, [self.root]
        for p in parts:
            if p not in node.children:
                if not create:
                    raise FileNotFoundError("/" + "/".join(parts))
                node.children[p] = Dir()
            node = node.children[p]
            if not isinstance(node, Dir):
                raise NotADirectoryError(p)
            path.append(node)
        return node, path
    @staticmethod
    def _split(path):
        return [p for p in path.split("/") if p]
    def mkdir(self, path):
        self._walk(self._split(path), create=True)
    def write(self, path, size):
        *dirs, name = self._split(path)
        parent, chain = self._walk(dirs, create=True)
        old = parent.children.get(name, 0)
        if isinstance(old, Dir):
            raise IsADirectoryError(path)
        parent.children[name] = size
        for d in chain:                          # update aggregates on the path to the root
            d.total += size - old
    def size(self, path):
        parts = self._split(path)
        if not parts:
            return self.root.total
        parent, _ = self._walk(parts[:-1])
        node = parent.children.get(parts[-1])
        if node is None:
            raise FileNotFoundError(path)
        return node.total if isinstance(node, Dir) else node
    def ls(self, path):
        node, _ = self._walk(self._split(path))
        return sorted(node.children)

fs = FileSystem()
fs.write("/a/b/x.txt", 10); fs.write("/a/y.txt", 5); fs.write("/a/b/x.txt", 3)
assert fs.size("/a") == 8 and fs.size("/a/b") == 3 and fs.size("/") == 8
assert fs.ls("/a") == ["b", "y.txt"]
print("case studies pass")
```

## Case study: an elevator controller (discussion)

Elevator design is a frequent object-oriented design question whose difficulty is the scheduling policy, not the classes. Entities: elevators (current floor, direction, state, a set of stops), requests (hall calls with a direction, car calls with a destination), and a dispatcher that assigns hall calls to elevators. A good answer separates the **mechanism** (an elevator serves its stop set in its current direction, reverses when there are no further stops ahead: the "SCAN" or elevator algorithm from disk scheduling) from the **policy** (which elevator gets a new hall call: the one that can reach it soonest given its direction and stops, with a cost function that can be swapped as a strategy). The state of each elevator is an explicit state machine (idle, moving up, moving down, doors open, out of service). Testing uses a simulated clock and a scripted sequence of requests. Follow-ups: peak traffic modes (morning up-peak), fairness (no request waits forever), and failure handling (an elevator going out of service returns its assigned calls to the dispatcher).

## Reasoning about objects: contracts, substitutability and verification

The design principles above are usually taught as advice. Behind them is a small body of theory, developed by Hoare, Liskov, Meyer and Herlihy, that turns "the object protects its invariant" into something one can prove or check mechanically. Senior interviewers probe it with questions such as "how do you know your transaction code is right?", "is this subclass safe?", "how would you test the elevator?" and "what does thread-safe mean for this class?". This section gives the theory and checks each part on the case studies.

### Abstraction functions and representation invariants

A class implements an **abstract type** (what clients may assume) with a **representation** (the fields it actually stores). Two definitions, due to Hoare (1972) and developed by Liskov and Guttag, connect them. The **representation invariant** $I$ is the predicate on field values that every reachable object satisfies. The **abstraction function** $A$ maps each representation satisfying $I$ to the abstract value it stands for. A method is correct when two obligations hold for every representation $r$ with $I(r)$: the method leaves a representation $r'$ with $I(r')$ (it preserves the invariant), and $A(r')$ is what the abstract specification says the operation does to $A(r)$ (it commutes with the abstraction function). The constructor must establish $I$. This is induction over the sequence of method calls: if the constructor establishes the invariant and every method preserves it, the invariant holds in every reachable state, which is why fields must be private (a client that writes a field directly bypasses the induction).

For the transactional key–value store above, the abstract value is the current map $M$ together with the stack $S_1,\dots,S_d$ of maps saved at each `begin`, and the specification is: `set` and `delete` change $M$; `begin` pushes a copy of $M$; `rollback` pops $S_d$ into $M$; `commit` pops $S_d$ and discards it. The representation is `_data`, `_counts` and the stack `_undo` of logs. Its invariant has two parts: (i) `_counts[v]` equals the number of keys whose value in `_data` is $v$; (ii) for each $i$, applying the logs $d,d-1,\dots,i$ in that order to `_data` (restoring each logged key to its logged previous value) yields $S_i$. The abstraction function is $M=$ `_data`, with the $S_i$ rebuilt as in (ii).

The proofs are short. `_apply` changes one key and adjusts the two affected counts, so it preserves (i). `_record` logs a key only the first time it changes within the innermost transaction, so the log entry is the key's value when that transaction began, which is what (ii) needs for $S_d$; logs below the top are untouched, and their restoration starts from the state that the higher logs rebuild, so (ii) still holds for $i< d$. `rollback` applies the top log, which by (ii) turns `_data` into $S_d$, and pops it. `commit` must leave a log $d-1$ that restores $S_{d-1}$ from the current data. For a key changed only in the inner transaction, the inner entry (its value at the inner `begin`, which equals its value in $S_{d-1}$ because the outer transaction had not changed it) is correct; for a key changed in both, the outer entry is already correct and must not be overwritten. That is exactly `setdefault`, and the proof shows why `update` would be wrong.

The abstraction function also makes testing stronger. A **model-based test** implements the abstract specification directly (here a map and a stack of copies, written in a few obvious lines), runs random operation sequences on both, and compares. Comparing only method results misses bugs that corrupt hidden state until a later operation reveals it; comparing $A(r)$ with the model's state after every operation catches them when they happen. The laboratory plants the `update` bug and measures both oracles.

```python
import itertools, random
from collections import Counter, deque

class t107_Model:
    """The abstract state of the store: the current map and the maps saved at each begin."""
    def __init__(self):
        self.current, self.saved = {}, []
    def get(self, key):
        return self.current.get(key)
    def set(self, key, value):
        self.current[key] = value
    def delete(self, key):
        self.current.pop(key, None)
    def count(self, value):
        return sum(v == value for v in self.current.values())
    def begin(self):
        self.saved.append(dict(self.current))
    def rollback(self):
        if not self.saved:
            raise RuntimeError("no transaction")
        self.current = self.saved.pop()
    def commit(self):
        if not self.saved:
            raise RuntimeError("no transaction")
        self.saved.pop()

def t107_rep_ok(store):
    actual = Counter(store._data.values())
    return all(store._counts[v] == actual[v] for v in set(actual) | set(store._counts))

def t107_abstract(store):
    """Abstraction function: the current map, and each saved map rebuilt from the undo logs."""
    current, saved, state = dict(store._data), [], dict(store._data)
    for log in reversed(store._undo):
        for key, previous in log.items():
            if previous is KVStore._DELETED:
                state.pop(key, None)
            else:
                state[key] = previous
        saved.append(dict(state))
    return current, saved[::-1]

def t107_run(make, ops, observe_state):
    store, trace = make(), []
    for op in ops:
        try:
            result = getattr(store, op[0])(*op[1:])
        except RuntimeError:
            result = 'error'
        if isinstance(store, KVStore):
            assert t107_rep_ok(store)
            current, saved = t107_abstract(store)
        else:
            current, saved = store.current, store.saved
        trace.append((result, sorted(current.items()), [sorted(m.items()) for m in saved])
                     if observe_state else result)
    return trace

def t107_ops(rng, n, keys):
    ops = []
    for _ in range(n):
        r = rng.random()
        if r < 0.3:   ops.append(('set', rng.choice(keys), rng.randint(1, 2)))
        elif r < 0.4: ops.append(('delete', rng.choice(keys)))
        elif r < 0.55: ops.append(('get', rng.choice(keys)))
        elif r < 0.65: ops.append(('count', rng.randint(1, 2)))
        elif r < 0.8: ops.append(('begin',))
        elif r < 0.9: ops.append(('commit',))
        else:         ops.append(('rollback',))
    return ops

class t107_BuggyKV(KVStore):
    def commit(self):           # planted bug: update instead of setdefault when merging logs
        if not self._undo:
            raise RuntimeError("no transaction")
        top = self._undo.pop()
        if self._undo:
            self._undo[-1].update(top)

t107_rng = random.Random(107)
for t107_observe in (False, True):
    for t107_n in (6, 20):
        t107_bad = 0
        for _ in range(3000):
            t107_seq = t107_ops(t107_rng, t107_n, 'ab')
            assert t107_run(KVStore, t107_seq, t107_observe) == t107_run(t107_Model, t107_seq, t107_observe)
            t107_bad += (t107_run(t107_BuggyKV, t107_seq, t107_observe)
                         != t107_run(t107_Model, t107_seq, t107_observe))
        print(f'observe state={t107_observe!s:5} length {t107_n:2d}: buggy commit detected '
              f'in {t107_bad} of 3000 random sequences')

t107_F = 4
```

The correct store agreed with the model on all 12,000 sequences, and its representation invariant held after every operation. Comparing results only, the planted bug was detected in 11 of 3,000 random sequences of 20 operations; comparing the abstract state after every operation, in 164 of 3,000, fifteen times as often. With sequences of 6 operations it was never detected, because exposing it needs a particular pattern of at least six operations: nested transactions, a key written in both, an inner commit and an outer rollback. The lesson extends the probability model of Chapter 105: the detection rate depends on the generator (sequences must be long enough to reach the state that triggers the bug) and on the oracle (what is compared), and the abstraction function supplies the strongest oracle available.

### Behavioural subtyping

The Liskov substitution principle has a precise form, due to Liskov and Wing ("A behavioral notion of subtyping", 1994). A subtype's method may be called wherever the supertype's method may, so its **precondition** must be no stronger than the supertype's; clients rely on the supertype's guarantees, so its **postcondition** must be no weaker; the subtype must preserve the supertype's invariants; and, under the **history constraint**, the subtype must not allow state changes that the supertype's specification rules out (a mutable subtype of an immutable type breaks clients that cached a value). For method signatures, this means parameter types may be generalised (contravariance) and return types specialised (covariance); Python does not check this at run time, but static type checkers do.

The `Square`/`Rectangle` violation is now precise. `Rectangle.set_width(w)` has the postcondition "width $=w$ and height unchanged". A `Square` that keeps its sides equal satisfies "width $=w$" but not "height unchanged": it weakens the postcondition, so a client proved correct against `Rectangle` (for example, one asserting that the area after `set_width(4)` and `set_height(5)` is 20) fails on a `Square`. The repairs either remove the offending method from the supertype (immutable shapes with a `with_width` method that returns a new object, under which a square's result may legitimately be a rectangle) or drop the inheritance. The same reasoning settles practical questions: a cache subclass that raises on keys its parent accepted strengthens a precondition; a "read-only list" that inherits from `list` and raises on `append` both strengthens a precondition and violates the history of a mutable list that clients rely on.

### Objects as state machines, checked exhaustively

Objects with modes (an elevator, a connection, an order) are state machines, and a state machine with a small state space can be checked exhaustively, which is the idea behind model checking. Two kinds of property matter. A **safety** property says that nothing bad happens: the car's floor is always in range, the doors are never open while moving. It holds if it holds in every reachable state, which breadth-first search over states checks (and, on failure, a shortest path to a bad state is the counterexample). A **liveness** property says that something good eventually happens: every call is eventually served. On a finite state space, a call can wait forever exactly when the reachable graph restricted to states in which the call is pending contains a cycle, since the environment can then keep the system on that cycle. Cycle detection with depth-first search (Chapter 116) checks it.

The laboratory models one car on four floors. The state is the floor, the direction, whether the doors are open, the set of pending calls, and whether the car has just arrived at its floor. At each step the environment may add one call, then the controller acts: close open doors; otherwise serve the current floor if it has a call; otherwise move. Three controllers differ only in when they serve and where they go. `scan` serves the current floor only on arrival (or when that floor is the only call) and moves in its current direction while calls remain ahead, reversing otherwise: the elevator algorithm. `reopen` is `scan` except that it reopens the doors whenever the current floor has a call, as many real elevators do when a hall button is held. `nearest` always heads for the nearest call.

```python
def t107_step(policy, state):
    """One controller step. state = (floor, direction, door_open, requests, arrived)."""
    f, d, door, R, arrived = state
    if door:
        return (f, d, False, R, False)
    if f in R and (policy != 'scan' or arrived or R == {f}):
        return (f, d, True, R - {f}, False)
    if not R:
        return (f, 0, False, R, True)
    if policy == 'nearest':
        target = min(R, key=lambda r: (abs(r - f), r))
        d = 1 if target > f else -1
    else:
        if d == 0:
            d = 1 if any(r > f for r in R) else -1
        if d == 1 and not any(r > f for r in R): d = -1
        if d == -1 and not any(r < f for r in R): d = 1
    return (f + d, d, False, R, True)

def t107_successors(policy, state):
    """Environment adds at most one new call, then the controller steps."""
    f, d, door, R, arrived = state
    options = [state] + [(f, d, door, R | {r}, arrived) for r in range(t107_F) if r not in R]
    return {t107_step(policy, s) for s in options}

def t107_check(policy):
    start = (0, 0, False, frozenset(), True)
    seen, queue = {start}, deque([start])
    while queue:
        s = queue.popleft()
        assert 0 <= s[0] < t107_F
        for t in t107_successors(policy, s):
            if t not in seen: seen.add(t); queue.append(t)
    # liveness with arrivals: is there a cycle on which some call w stays pending forever?
    for w in range(t107_F):
        sub = {s for s in seen if w in s[3]}
        graph = {s: [t for t in t107_successors(policy, s) if t in sub] for s in sub}
        colour = dict.fromkeys(sub, 0)
        def cyclic(u):
            stack=[(u, iter(graph[u]))]; colour[u]=1
            while stack:
                v, it = stack[-1]
                for x in it:
                    if colour[x]==1: return True
                    if colour[x]==0: colour[x]=1; stack.append((x, iter(graph[x]))); break
                else:
                    colour[v]=2; stack.pop()
            return False
        if any(colour[s]==0 and cyclic(s) for s in sub):
            return len(seen), f'call at floor {w} can wait forever'
    # without new arrivals every state empties its calls within a bounded number of steps
    worst = 0
    for s in seen:
        t, steps = s, 0
        while t[3] or t[2]:
            t, steps = t107_step(policy, t), steps + 1
            assert steps < 10 * t107_F
        worst = max(worst, steps)
    return len(seen), 'no starvation', worst
t107_results = {p: t107_check(p) for p in ('scan', 'reopen', 'nearest')}
print(t107_results)
assert t107_results['scan'][1] == 'no starvation'
assert t107_results['reopen'][1] != 'no starvation' and t107_results['nearest'][1] != 'no starvation'
```

The search reached 240 states for `scan`, 278 for `reopen` and 272 for `nearest`. `scan` has no starvation cycle, and with no new calls every reachable state empties its calls within 14 steps. Both alternatives can starve a call at floor 0: `reopen` because a stream of calls at the car's own floor keeps the doors cycling, and `nearest` because calls at floors 2 and 3 keep the car oscillating between them. Two remarks from writing the laboratory are worth recording. The first version of `scan` moved past the top floor when its only call was at its own floor, and the range assertion caught it in the first breadth-first sweep; the second version starved floor 0 because an idle car reopened for repeated calls at its own floor, which the cycle check found. Exhaustive checking works only for small models; the design question is which abstraction (four floors, one car) is small enough to enumerate yet large enough to contain the bugs, which is again the small-scope hypothesis of Chapter 105.

### What thread-safe means: linearizability

When several threads call an object's methods, "thread-safe" needs a definition. The standard one is **linearizability** (Herlihy and Wing, 1990): every operation appears to take effect at a single instant between its invocation and its response, so the concurrent history of calls and results is explained by some sequential order of the operations that (a) respects real time (if one operation responded before another was invoked, it comes first) and (b) is a legal sequential execution of the specification. Linearizability is **compositional**: a system built from linearizable objects is linearizable, which is why it, rather than weaker conditions, is the usual contract of concurrent data structures. Deciding whether a history is linearizable is NP-complete in general (Gibbons and Korach, 1997), but a brute-force search over orders suffices for the small histories that tests produce.

The laboratory checks a shared counter whose `increment` returns the new value. With an atomic increment, every interleaving of two threads making two increments each is linearizable. With an increment written as a read followed by a write (`x = counter; counter = x + 1`), the checker enumerates all 70 interleavings of the four reads and four writes.

```python
def t107_linearizable(history):
    """history: list of (start, end, result) increments on a counter starting at 0.
    Linearizable iff some order respecting real time gives results 1, 2, 3, ... in that order."""
    n = len(history)
    for order in itertools.permutations(range(n)):
        pos = {op: i for i, op in enumerate(order)}
        if all(pos[a] < pos[b] for a in range(n) for b in range(n)
               if history[a][1] < history[b][0]):
            if all(history[op][2] == i + 1 for i, op in enumerate(order)):
                return True
    return False

def t107_histories(atomic):
    """All interleavings of two threads, each doing two increments; non-atomic = read then write."""
    steps = 1 if atomic else 2
    per_thread = 2 * steps
    results = []
    for chosen in itertools.combinations(range(2 * per_thread), per_thread):
        schedule = [0 if t in chosen else 1 for t in range(2 * per_thread)]
        counter, local, progress, ops = 0, [0, 0], [0, 0], []
        open_op = [None, None]
        for time, th in enumerate(schedule):
            k = progress[th]; progress[th] += 1
            if k % steps == 0: open_op[th] = time
            if atomic:
                counter += 1; ops.append((open_op[th], time, counter))
            elif k % 2 == 0:
                local[th] = counter
            else:
                counter = local[th] + 1; ops.append((open_op[th], time, counter))
        results.append((ops, counter))
    return results
for t107_atomic in (True, False):
    t107_hs = t107_histories(t107_atomic)
    t107_bad = sum(not t107_linearizable(h) for h, c in t107_hs)
    t107_lost = sum(c < 4 for h, c in t107_hs)
    assert t107_bad == t107_lost
    print('atomic increment' if t107_atomic else 'read, then write', '|', len(t107_hs), 'interleavings |',
          t107_bad, 'not linearizable |', t107_lost, 'end below 4')
assert t107_linearizable([(0, 3, 2), (1, 2, 1)])        # overlapping: order the second first
assert not t107_linearizable([(0, 1, 2), (2, 3, 1)])    # real-time order forces 2 before 1
```

All six schedules of the atomic version are linearizable. Of the 70 schedules of the read-then-write version, 64 are not, and they are exactly the 64 that end with the counter below 4, the lost updates; the six safe schedules are those in which no thread's read and write are separated by the other thread's steps. This is the formal content of "use a lock or an atomic operation": the lock makes the read and the write one indivisible step, which removes the 64 bad schedules. Chapter 127 continues with mutual exclusion and the consensus hierarchy.

## Interview questions with model answers

**"When would you use inheritance rather than composition?"** When the subclass is genuinely substitutable for the base class in every use (Liskov), and the shared behaviour is stable; otherwise compose and delegate, which keeps classes small and behaviour swappable.

**"What is the difference between an abstract base class and a protocol?"** An ABC requires explicit inheritance and can prevent instantiation of incomplete implementations; a protocol accepts any class with the required methods (structural typing), checked statically, matching duck typing.

**"How would you make this class testable?"** Inject its dependencies (clock, storage, random source, external services) so tests can supply fakes; keep side effects at the edges; expose behaviour through a small public interface.

**"Why is singleton considered an anti-pattern?"** It introduces hidden global state, couples code to a concrete instance, and makes tests interfere with each other; create one instance and pass it where needed.

**"How do you handle concurrent access to the parking lot?"** Make spot assignment atomic: a lock around the free-spot structure in a single process, or an atomic conditional update (compare-and-set) or transaction in a shared database; design idempotent ticket operations so that retries do not double-assign.

## Hard interview questions with worked answers

**Q1. "In the key-value store, the interviewer asks for `count(value)` to be $O(1)$ even inside nested transactions with rollback. Your first design recomputes counts on rollback by scanning all keys. Fix it."** Maintain counts incrementally in `_apply`, which is the only place values change, and make rollback go through `_apply` with the recorded previous values; then counts are always consistent with the data, and rollback costs time proportional to the keys changed in the rolled-back transaction. The implementation above does exactly this; the invariant is "`_counts[v]` equals the number of keys whose current value is `v`", re-established by every `_apply`.

**Q2. "Design a logger that can write to the console, a file, or a remote service, with filtering by level, and with formats that may vary. Which patterns, and why?"** A `Logger` facade receives records; handlers (strategy objects with a common `emit` interface) write to destinations; each handler has a formatter (another strategy) and a level filter; a chain of filters can be applied. New destinations are added as new handler classes without changing the logger (open–closed). A buffering decorator around the remote handler batches records; failures in one handler are caught so that other handlers still receive records. This is the design of Python's own `logging` module.

**Q3. "Your `Order` state machine must now support partial shipments and returns. How do you keep it manageable?"** Keep the explicit transition table but model the order's state as the combination of item-level states (each line item has its own state machine) plus derived order status (all shipped, partially shipped); transitions become events on items; the order status is computed, not stored, avoiding inconsistency. Persist events (event sourcing) if an audit trail is needed, so that the current state is a fold over events.

## Exercises

**Exercise 107.1.** Add time-to-live to the key-value store: `set(key, value, ttl=None)` and expiry checked with an injected clock. Write tests.

*Solution.*

```python
import heapq

class ExpiringKV:
    def __init__(self, clock):
        self.clock, self.data, self.expiry, self.heap = clock, {}, {}, []
    def set(self, key, value, ttl=None):
        self.data[key] = value
        if ttl is None:
            self.expiry.pop(key, None)
        else:
            when = self.clock() + ttl
            self.expiry[key] = when
            heapq.heappush(self.heap, (when, key))
    def _purge(self):
        now = self.clock()
        while self.heap and self.heap[0][0] <= now:
            when, key = heapq.heappop(self.heap)
            if self.expiry.get(key) == when:          # skip stale heap entries (lazy deletion)
                del self.expiry[key]; del self.data[key]
    def get(self, key):
        self._purge(); return self.data.get(key)

now = [0]
e = ExpiringKV(lambda: now[0])
e.set("a", 1, ttl=5); e.set("b", 2, ttl=10); e.set("a", 3, ttl=20)   # resetting a's ttl
now[0] = 6; assert e.get("a") == 3 and e.get("b") == 2
now[0] = 10; assert e.get("b") is None
now[0] = 20; assert e.get("a") is None
```

The stale-entry check handles keys whose expiry was reset: their old heap entry no longer matches the current expiry and is ignored.

**Exercise 107.2.** Identify the design problems in a `User` class that stores user data, sends emails, writes itself to the database, and formats itself as HTML, and propose a refactoring.

*Solution.* It violates single responsibility (four reasons to change) and couples domain logic to infrastructure. Split into a `User` value object (data and invariants), a `UserRepository` (persistence), an `EmailService` injected where emails are sent, and a presentation function or template for HTML. Each part can be tested and changed independently.

**Exercise 107.3.** Why does `Square(Rectangle)` violate Liskov substitution when rectangles are mutable, and does it when they are immutable?

*Solution.* With mutable rectangles, clients may set width and height independently and expect area $=wh$; a square that keeps its sides equal breaks that expectation. With immutable rectangles (no setters), a square is a rectangle whose width equals its height, and every guarantee of rectangles holds, so the subclass is substitutable.

**Exercise 107.4.** Design a parking lot with spots of sizes small, medium and large, vehicles of sizes motorcycle, car and bus, `park(vehicle)` returning a ticket and `leave(ticket)`. A vehicle may use a spot of its size or larger. Keep the allocation rule replaceable.

*Solution.* Domain objects `Spot` (id, size, occupant) and `Vehicle` (plate, size) with sizes as an ordered enumeration; an allocation strategy (`SmallestFit` by default) that chooses among free spots; a `ParkingLot` that owns the spots and a ticket table, with one free-spot set per size so that `park` costs $O(\text{number of sizes})$ instead of a scan. Tests check that a car never takes a large spot while a medium one is free, that a full lot rejects cleanly, and that leaving frees the spot.

```python
from enum import IntEnum
import itertools

class Size(IntEnum):
    SMALL = 1; MEDIUM = 2; LARGE = 3

class ParkingLot:
    def __init__(self, sizes):
        self.free = {s: set() for s in Size}; self.size_of = {}
        for i, s in enumerate(sizes): self.free[s].add(i); self.size_of[i] = s
        self.tickets = {}; self._ids = itertools.count(1)
    def park(self, plate, size):
        for s in Size:                                    # smallest fitting size first
            if s >= size and self.free[s]:
                spot = min(self.free[s]); self.free[s].remove(spot)
                t = next(self._ids); self.tickets[t] = (plate, spot); return t
        return None
    def leave(self, ticket):
        plate, spot = self.tickets.pop(ticket); self.free[self.size_of[spot]].add(spot); return plate

lot = ParkingLot([Size.SMALL, Size.MEDIUM, Size.LARGE])
t1 = lot.park("car-1", Size.MEDIUM); assert lot.tickets[t1][1] == 1           # medium spot, not large
t2 = lot.park("car-2", Size.MEDIUM); assert lot.tickets[t2][1] == 2           # only large is left
assert lot.park("bus", Size.LARGE) is None and lot.leave(t2) == "car-2" and lot.park("bus", Size.LARGE) is not None
```

**Exercise 107.5.** A `dataclass` used as a dictionary key behaves strangely after a field is modified. Explain, and show the correct declaration.

*Solution.* With `eq=True` (the default) and `frozen=False`, a dataclass sets `__hash__` to `None`, so it cannot be a key at all; if someone adds `unsafe_hash=True`, the hash is computed from mutable fields, and mutating the object after insertion leaves it in the wrong bucket, so lookups fail. Declare it `frozen=True`, which makes instances immutable and provides a hash consistent with equality.

```python
from dataclasses import dataclass, FrozenInstanceError
@dataclass
class P: x: int; y: int
@dataclass(unsafe_hash=True)
class Q: x: int; y: int
@dataclass(frozen=True)
class F: x: int; y: int
assert P.__hash__ is None
q = Q(1, 2); d = {q: "v"}; q.x = 5
assert q not in d and Q(1, 2) not in d                           # lost in the wrong bucket
f = F(1, 2); d2 = {f: "v"}
try: f.x = 5
except FrozenInstanceError: pass
assert d2[F(1, 2)] == "v"
```

**Exercise 107.6.** Implement an event bus with `subscribe(topic, handler)`, `unsubscribe` and `publish`, where handlers may unsubscribe themselves during a publish. What goes wrong with naive iteration?

*Solution.* Iterating over the live list of handlers while a handler removes itself skips the next handler (the list shifts under the iterator). Iterate over a snapshot (`list(handlers)`) or mark-and-sweep after the loop. This is the observer pattern; the test below has a handler that unsubscribes itself and checks that the others still run.

```python
from collections import defaultdict
class EventBus:
    def __init__(self): self.subs = defaultdict(list)
    def subscribe(self, topic, h): self.subs[topic].append(h)
    def unsubscribe(self, topic, h): self.subs[topic].remove(h)
    def publish(self, topic, msg):
        for h in list(self.subs[topic]): h(msg)                   # snapshot
bus, seen = EventBus(), []
def once(msg): seen.append(("once", msg)); bus.unsubscribe("t", once)
def always(msg): seen.append(("always", msg))
bus.subscribe("t", once); bus.subscribe("t", always); bus.publish("t", 1); bus.publish("t", 2)
assert seen == [("once", 1), ("always", 1), ("always", 2)]
```

**Exercise 107.7.** A pricing service applies discounts: percentage, fixed amount, and "buy two get one free". Design it so that adding a discount type requires no change to the checkout code, and so that the order of application is explicit.

*Solution.* A `Discount` protocol with `apply(cart, total) -> total`; concrete strategies; the checkout takes an ordered list of discounts and folds them over the total. Order matters (10% then 5 off differs from 5 off then 10%), so the list is part of the configuration and is tested. This is the strategy pattern with composition, the same structure as the fee rules of Chapter 129's refactoring mock.

```python
from typing import Protocol
class Discount(Protocol):
    def apply(self, cart, total): ...
class Percent:
    def __init__(self, p): self.p = p
    def apply(self, cart, total): return total * (1 - self.p / 100)
class Fixed:
    def __init__(self, a): self.a = a
    def apply(self, cart, total): return max(0, total - self.a)
class BuyTwoGetOne:
    def __init__(self, sku): self.sku = sku
    def apply(self, cart, total):
        n, price = cart.get(self.sku, (0, 0)); return total - (n // 3) * price
def checkout(cart, discounts):
    total = sum(n * p for n, p in cart.values())
    for d in discounts: total = d.apply(cart, total)
    return round(total, 2)
cart = {"apple": (3, 2.0), "pear": (1, 5.0)}
assert checkout(cart, [BuyTwoGetOne("apple"), Percent(10), Fixed(1)]) == 7.1      # (6 + 5 - 2) * 0.9 - 1
assert checkout(cart, [Fixed(1), Percent(10)]) != checkout(cart, [Percent(10), Fixed(1)])
```

**Exercise 107.8.** When is inheritance the wrong tool for code reuse? Give an example where composition is better and explain why.

*Solution.* When the subclass is not substitutable for the base class (Liskov), or when reuse is needed along several independent axes. A `Stack` that inherits from `list` exposes `insert`, slicing and `sort`, which break the stack's invariant; a `Stack` that holds a list exposes only `push`, `pop` and `peek`. Composition hides the representation and lets it change (to a deque or a linked list) without affecting callers.

```python
class Stack:
    def __init__(self): self._items = []
    def push(self, x): self._items.append(x)
    def pop(self): return self._items.pop()
    def peek(self): return self._items[-1]
    def __len__(self): return len(self._items)
s = Stack(); s.push(1); s.push(2)
assert s.pop() == 2 and len(s) == 1 and not hasattr(s, "insert")
```

## Fundamentals and follow-up

### Object invariants

**Fundamentals.** An account object promises that its balance cannot become negative. Which method must check this for a withdrawal?

**Follow-up.** Design a transfer that preserves the sum of two account balances even after a failure mid-operation.

### Worked solutions

**Fundamentals.** The method that mutates the balance must enforce the invariant. Callers can check earlier for usability, while the object or persistence layer enforces it at the update.

**Follow-up.** Check sufficient funds and apply both balance changes in one transaction at an isolation level that prevents conflicting concurrent deductions. Commit both updates or roll back both. Since the transaction subtracts and adds the same amount, any committed transfer preserves the sum.

## Further reading

Erich Gamma, Richard Helm, Ralph Johnson and John Vlissides, *Design Patterns: Elements of Reusable Object-Oriented Software* (1994). Barbara Liskov and Jeannette Wing, "A behavioral notion of subtyping" (ACM TOPLAS, 1994). Robert C. Martin, *Agile Software Development: Principles, Patterns, and Practices* (2002), on the SOLID principles. Luciano Ramalho, *Fluent Python* (2nd edition, 2022), on the data model, protocols and design patterns with first-class functions. Brandon Rhodes, "Python design patterns" (python-patterns.guide). Harry Percival and Bob Gregory, *Architecture Patterns with Python* (2020), on repositories, dependency injection and testable design.
