# SQL for machine-learning and data interviews: a workbook

A SQL interviewer might ask how many assigned users converted, which orders had the highest value, or what price was in effect when each order arrived. Before you write a query, decide what one output row represents. Call that unit the **grain**. A result with one row per order answers a different question from a result with one row per customer. A join can change the grain even when the query runs and returns plausible totals.

The workbook uses an SQLite database small enough to trace by hand. The examples build from missing values and joins to window functions, recursive queries, experiment metrics and query plans. Where an example uses a dialect-specific date function, explain the operation in words first, such as counting days between two dates. That makes it easier to translate the query when the interviewer uses a different engine.

## A method for SQL interview questions

1. **Restate the output.** One row per what? Which columns? Sorted how? Most wrong answers compute a different grain than the one asked for (per order instead of per user, per event instead of per session).
2. **Find the grain of each table and the join keys.** A join from a one-row-per-user table to a many-rows-per-user table changes the grain; aggregations after it can double count (Problem 144.8).
3. **Decide where filters go.** Row filters in WHERE, group filters in HAVING, filters on the right table of a LEFT JOIN in ON (Problem 144.6), window-function filters in an outer query (Problem 144.13).
4. **Handle NULLs and ties explicitly.** Say what happens to users with no orders, to missing countries, to equal salaries.
5. **Build in steps with common table expressions,** each with a clear grain, and check each step on a few rows.
6. **Check the result by hand** on a tiny example, and state the complexity or the index that would make it fast if asked.

## The dataset

The problems use eleven small tables of a fictional shop and company. They are deliberately tiny so that each result can be verified by hand.

| Table | Grain (one row per) | Columns |
|---|---|---|
| `users` | user | `user_id`, `name`, `country` (may be NULL), `signup_date` |
| `orders` | order | `order_id`, `user_id`, `order_date`, `amount`, `status` (completed, refunded, cancelled) |
| `products` | product | `product_id`, `category` |
| `order_items` | order line | `order_id`, `product_id`, `qty` |
| `employees` | employee | `emp_id`, `name`, `dept`, `salary`, `manager_id` (NULL for the head) |
| `logins` | user and active day | `user_id`, `login_date` |
| `events` | product event | `user_id`, `ts` (minute resolution), `event` (view, add_to_cart, purchase) |
| `friends` | undirected friendship, stored once | `user_a`, `user_b` with `user_a < user_b` |
| `assignments` | experiment unit | `user_id`, `variant` |
| `conversions` | converted user | `user_id` |
| `prices` | product price period | `product_id`, `valid_from`, `price` |

The full contents are listed in the laboratory at the end of the chapter.

## The semantics behind the traps

The examples in this section ask what rows a query returns and why. A small input is usually enough to decide. Start with a row that has one match, a row that has several, and a row with no match. Then try a missing value in the columns you compare. These cases are the basis for the join, filtering and counting rules below.

### NULL beyond comparisons

NULL marks a missing or unknown value. A comparison such as `salary = NULL` evaluates to UNKNOWN. A WHERE clause retains only TRUE rows, and HAVING applies the same rule to groups. In a join, ON uses TRUE to decide which pairs match. A left join still produces a row for an unmatched left record, with NULLs in the right-hand columns. Use `IS NULL` when you intend to test for a missing value. Several other operations treat NULL differently, and each is a frequent follow-up question.

- **Grouping and DISTINCT treat NULLs as equal.** GROUP BY puts all rows with a NULL key into one group, and DISTINCT keeps one NULL. The standard calls this "not distinct": the comparison used is `IS NOT DISTINCT FROM` (written `IS` in SQLite), which is TRUE for two NULLs, not `=`. A join condition `a.k = b.k`, by contrast, never matches NULL keys. Joining on a nullable column silently drops those rows, and `IS NOT DISTINCT FROM` keeps them.
- **Aggregates skip NULLs.** `COUNT(*)` counts rows, `COUNT(v)` counts non-NULL values, and `SUM`, `AVG`, `MIN` and `MAX` ignore NULLs. Hence `AVG(v)` equals `SUM(v)/COUNT(v)`, not `SUM(v)/COUNT(*)`. If a missing value should count as zero, the query must say `AVG(COALESCE(v, 0))`. Interviewers ask this as "the average looks too high" when missing values were really zeros.
- **Aggregates over no values return NULL, except COUNT.** `SUM`, `AVG`, `MIN` and `MAX` over an empty set, or over a group whose values are all NULL, return NULL, while `COUNT` returns 0. A revenue query that should report 0 for a day without orders therefore needs `COALESCE(SUM(amount), 0)`. A scalar subquery that finds no row returns NULL, which is why "second-highest salary" returns NULL when there is none (Problem 144.12).
- **UNIQUE constraints admit several NULLs** in most databases, because two NULLs are not known to be equal. SQL:2023 adds `UNIQUE NULLS NOT DISTINCT` for the other behaviour.
- **NULLs sort at one end, and which end depends on the database.** SQLite and MySQL put them first in ascending order; PostgreSQL and Oracle put them last. `NULLS FIRST` and `NULLS LAST` make the choice explicit. A top-N query on a nullable column can otherwise return NULLs as the "smallest" values.
- **CASE WHEN NULL takes the ELSE branch,** since the condition is not TRUE. Integer division truncates in SQLite, PostgreSQL and SQL Server (`5/2` is 2), which turns ratios of counts into zeros unless one operand is cast to a real number.

The laboratory checks each rule on a five-row table whose key column contains two NULLs. GROUP BY returns one NULL group with two rows. On the group whose values are all NULL, `SUM` and `AVG` are NULL while `COUNT(v)` is 0. On an empty table, `COUNT` is 0 and `SUM`, `MAX` and `AVG` are NULL; SQLite's `TOTAL` returns 0.0. `AVG(v)` is 2.0 while `SUM(v)/COUNT(*)` is 1.2. A UNIQUE column accepts two NULLs. A self-join on `=` produces 5 rows, while `IS` produces 9 because the two NULL-keyed rows now match each other.

```python
# Laboratory: NULL beyond comparisons, checked in SQLite.
import sqlite3, random, math
sem = sqlite3.connect(':memory:')
sem.executescript("""
CREATE TABLE t(k TEXT, v INTEGER);
INSERT INTO t VALUES ('a', 1), ('a', NULL), (NULL, 2), (NULL, 3), ('b', NULL);
CREATE TABLE empty_t(v INTEGER);
CREATE TABLE u(x INTEGER UNIQUE);
INSERT INTO u VALUES (NULL), (NULL), (1);
""")
q = lambda s: sem.execute(s).fetchall()
groups = q("SELECT k, COUNT(*), COUNT(v), SUM(v), AVG(v) FROM t GROUP BY k ORDER BY k")
print("GROUP BY k:", groups)
assert groups == [(None, 2, 2, 5, 2.5), ('a', 2, 1, 1, 1.0), ('b', 1, 0, None, None)]   # one NULL group; SUM of no values is NULL
assert q("SELECT COUNT(DISTINCT k), COUNT(*) FROM (SELECT DISTINCT k FROM t)") == [(2, 3)]   # DISTINCT keeps one NULL; COUNT(DISTINCT) skips it
assert q("SELECT COUNT(*), COUNT(v), SUM(v), MAX(v), AVG(v), TOTAL(v) FROM empty_t") == [(0, 0, None, None, None, 0.0)]
assert q("SELECT AVG(v), SUM(v) * 1.0 / COUNT(*), AVG(COALESCE(v, 0)) FROM t") == [(2.0, 1.2, 1.2)]   # AVG skips NULLs
assert q("SELECT COUNT(*) FROM u") == [(3,)]                                   # UNIQUE admits several NULLs
assert q("SELECT k FROM t ORDER BY k LIMIT 1") == [(None,)]                    # SQLite sorts NULL first in ASC
assert q("SELECT k FROM t ORDER BY k NULLS LAST LIMIT 1") == [('a',)]
assert q("SELECT COUNT(*) FROM t a JOIN t b ON a.k = b.k") == [(5,)]           # NULL keys never join: 2x2 for 'a' + 1 for 'b'
assert q("SELECT COUNT(*) FROM t a JOIN t b ON a.k IS b.k") == [(9,)]          # IS (IS NOT DISTINCT FROM) matches NULLs: + 2x2
assert q("SELECT 5 / 2, 5 / 2.0, CASE WHEN NULL THEN 'yes' ELSE 'no' END") == [(2, 2.5, 'no')]
print("NULL checks passed")
```

### Join cardinality and the grain

SQL tables are multisets (bags) of rows, not sets, and a join is defined on bags. For an equi-join on key $k$, let $r_k$ and $s_k$ be the number of rows with key value $k$ in $R$ and $S$. Every pair of rows with the same key produces one output row, so

```math
\vert R\bowtie S\vert=\sum_k r_k s_k ,\qquad \vert R\ \text{LEFT JOIN}\ S\vert=\sum_k r_k\max(s_k,1),
```

where the second formula is for the LEFT JOIN, which keeps one row padded with NULLs for each unmatched row of $R$. Three consequences answer most cardinality questions:

1. In general $\vert R\bowtie S\vert\le\vert R\vert\cdot\vert S\vert$, with equality only when every row matches every other: a cross join, or a join on a constant key.
2. If $k$ is a key of $S$ (each $s_k\le1$), then $\vert R\bowtie S\vert\le\vert R\vert$. Equality holds when every row of $R$ finds its match, which a foreign key on a non-NULL column guarantees. A join from the many side to the one side therefore *preserves the grain* of $R$. This is the only kind of join that can be added to a query without changing what its rows mean.
3. If $k$ is not a key of $S$, the join multiplies each row of $R$ by $s_k$. A sum of a measure $m$ of $R$ after the join is then $\sum_{\text{rows of }R}m\cdot s_k$, not $\sum m$. Each value is counted once per matching row of $S$. This is the **fan-out trap** (Problem 144.8), and the formula shows exactly how much it overstates.

Joining one parent table to two child tables at once, for example orders to items and orders to payments, multiplies each order by the product of its two child counts; this is sometimes called the chasm trap. `COUNT(DISTINCT order_id)` repairs a count after such a join, but no DISTINCT repairs a sum, because equal amounts are legitimately repeated. The correct method is to aggregate each child table to the parent's grain before joining. When asked "how many rows will this return?", candidates should reason from the multiplicities, not guess.

For joins of three or more tables with a cycle in their join conditions, the classic example being triangles $R(a,b)\bowtie S(b,c)\bowtie T(c,a)$ in a graph, Atserias, Grohe and Marx (2008) proved the tight bound $\vert R\bowtie S\bowtie T\vert\le\sqrt{\vert R\vert\cdot\vert S\vert\cdot\vert T\vert}$. Any plan that joins two of the tables first can produce an intermediate result of size $\vert R\vert\cdot\vert S\vert$, larger than the final answer, and *worst-case optimal* join algorithms meet the bound. This is an advanced aside, but it explains why graph-pattern queries can be slow even when the answer is small.

The laboratory checks the inner, left-join and fan-out formulas against SQLite on 200 random pairs of tables. For the triangle query on 50 random directed graphs, the largest ratio of output size to $\vert E\vert^{3/2}$ is 1.000, so the bound holds and is attained. It is attained by a graph that contains every possible edge, self-loops included, for which every assignment of vertices is a triangle.

```python
# Laboratory: join cardinality, the fan-out multiplier, and the AGM bound for the triangle query.
rng_join = random.Random(1441)
def table(name, n, keys):
    sem.execute(f"DROP TABLE IF EXISTS {name}"); sem.execute(f"CREATE TABLE {name}(k INTEGER, m INTEGER)")
    rows = [(rng_join.randrange(keys), rng_join.randint(1, 9)) for _ in range(n)]
    sem.executemany(f"INSERT INTO {name} VALUES (?, ?)", rows); return rows
for trial in range(200):
    R = table("r", rng_join.randint(0, 30), 6); S = table("s", rng_join.randint(0, 30), 6)
    r = {k: sum(1 for x, _ in R if x == k) for k in range(6)}; s = {k: sum(1 for x, _ in S if x == k) for k in range(6)}
    inner = sum(r[k] * s[k] for k in range(6)); left = sum(r[k] * max(s[k], 1) for k in range(6))
    fan = sum(m * s[k] for k, m in R)                           # each R measure counted once per matching S row
    assert q("SELECT COUNT(*) FROM r JOIN s USING (k)") == [(inner,)]
    assert q("SELECT COUNT(*) FROM r LEFT JOIN s USING (k)") == [(left,)]
    assert q("SELECT COALESCE(SUM(r.m), 0) FROM r JOIN s USING (k)") == [(fan,)]
print("inner, left and fan-out formulas matched SQLite on 200 random pairs of tables")
# Triangle query on a random directed graph: |R join S join T| <= sqrt(|R| |S| |T|) (Atserias, Grohe and Marx).
worst = 0.0
for trial in range(50):
    n, m = rng_join.randint(5, 40), rng_join.randint(10, 200)
    E = {(rng_join.randrange(n), rng_join.randrange(n)) for _ in range(m)}
    sem.execute("DROP TABLE IF EXISTS e"); sem.execute("CREATE TABLE e(a INTEGER, b INTEGER)")
    sem.executemany("INSERT INTO e VALUES (?, ?)", sorted(E))
    tri = q("SELECT COUNT(*) FROM e r JOIN e s ON r.b = s.a JOIN e t ON s.b = t.a AND t.b = r.a")[0][0]
    worst = max(worst, tri / len(E) ** 1.5)
assert worst <= 1.0
print(f"triangle query: largest output / |E|^1.5 over 50 random graphs = {worst:.3f} (bound 1)")
```

### Correlated subqueries and the COUNT bug

A **correlated subquery** uses a value from the outer query. To reason about the result, take one outer row at a time and ask what the inner query returns for that row. The database may compute an equivalent result in another way. One common rewrite counts matches by key once, then joins those counts back to the outer table. The tricky case is an outer row whose key has no matches.

Consider "departments whose headcount equals their budgeted headcount", written with a correlated `(SELECT COUNT(*) FROM emp WHERE emp.d = dept.d)`. For a department with no employees, the subquery returns 0, so a department budgeted for zero people qualifies. The naive rewrite joins `dept` to `SELECT d, COUNT(*) FROM emp GROUP BY d` with an inner join. A department with no employees has no row in the grouped table, so it disappears instead of contributing a count of 0. The correct rewrite uses a LEFT JOIN and `COALESCE(c, 0)`.

The bug exists because COUNT of an empty set is 0, while a join with an empty set is empty. The same trap appears whenever a per-entity aggregate is joined back to an entity table: users with no orders, days with no events, ads with no clicks. The laboratory finds that the correlated query and the outer-join rewrite both return the departments ml and new, while the naive join loses new.

In a WHERE clause with an ordinary equality match, `EXISTS` and positive `IN` keep the same outer rows. The boolean expressions can still differ. When there is no equality match and a candidate comparison is UNKNOWN, `IN` can be UNKNOWN while `EXISTS` is FALSE. Both are filtered out by WHERE. Negation exposes the difference because `NOT UNKNOWN` is still UNKNOWN, while `NOT FALSE` is TRUE. For example, with outer key 3 and inner keys `(2, NULL)`, `3 NOT IN (2, NULL)` is UNKNOWN. The corresponding `NOT EXISTS` is TRUE. A NULL outer key can cause the same split even if all inner keys are known and the subquery is nonempty. Use `NOT EXISTS` to express the absence of an equality match. If missing keys should match each other, specify a null-safe comparison.

```python
# Laboratory: a correlated subquery, its naive decorrelation (the COUNT bug), and the correct rewrite.
sem.executescript("""
DROP TABLE IF EXISTS dept; DROP TABLE IF EXISTS emp;
CREATE TABLE dept(d TEXT, budget_heads INTEGER);
CREATE TABLE emp(name TEXT, d TEXT);
INSERT INTO dept VALUES ('ml', 2), ('infra', 1), ('legal', 0), ('new', 0);
INSERT INTO emp VALUES ('ana', 'ml'), ('bo', 'ml'), ('cy', 'infra'), ('di', 'infra'), ('ed', 'legal');
""")
correlated = q("""SELECT d FROM dept
                  WHERE budget_heads = (SELECT COUNT(*) FROM emp WHERE emp.d = dept.d) ORDER BY d""")
naive = q("""SELECT dept.d FROM dept JOIN (SELECT d, COUNT(*) AS c FROM emp GROUP BY d) g ON g.d = dept.d
             WHERE dept.budget_heads = g.c ORDER BY dept.d""")
fixed = q("""SELECT dept.d FROM dept LEFT JOIN (SELECT d, COUNT(*) AS c FROM emp GROUP BY d) g ON g.d = dept.d
             WHERE dept.budget_heads = COALESCE(g.c, 0) ORDER BY dept.d""")
print("departments whose headcount equals the budget: correlated", correlated, "| naive join", naive, "| outer join", fixed)
assert correlated == fixed == [('ml',), ('new',)] and naive == [('ml',)]
```

### Keep revenue and eligibility at the right grain

**Interview prompt.** Order 1 belongs to user A, is worth 30 and has two lines in category X. Order 2 also belongs to A, is worth 30 and has one X line and one Y line. Order 3 belongs to B, is worth 20 and has only a Y line. User C has no orders. Return one row for every user with the total full order value of orders containing at least one X line. Give users with no qualifying orders a zero.

**Worked answer.** First answer the yes-or-no question at order grain: does this order have an X line? Order 1 qualifies once even though it has two X lines. Order 2 qualifies once, and order 3 does not qualify. At user grain the totals are therefore A with $30+30=60$, B with 0, and C with 0.

A join from orders to qualifying lines gives three rows for A and would sum to 90. `SUM(DISTINCT amount)` would give 30, since two separate orders happen to have the same amount. The query below uses `EXISTS` so there is one row per qualifying order. It then groups by user and left joins those totals to the user table. The example assumes order amounts are present. If an unknown amount must remain unknown, define that rule before substituting a zero.

```python
import sqlite3

with sqlite3.connect(":memory:") as db:
    db.executescript("""
        CREATE TABLE buyer(id TEXT PRIMARY KEY);
        CREATE TABLE purchase(id INTEGER PRIMARY KEY, buyer_id TEXT, amount INTEGER);
        CREATE TABLE line(purchase_id INTEGER, category TEXT);
        INSERT INTO buyer VALUES ('A'), ('B'), ('C');
        INSERT INTO purchase VALUES (1, 'A', 30), (2, 'A', 30), (3, 'B', 20);
        INSERT INTO line VALUES (1, 'X'), (1, 'X'), (2, 'X'), (2, 'Y'), (3, 'Y');
    """)
    result = db.execute("""
        WITH totals AS (
            SELECT p.buyer_id, SUM(p.amount) AS revenue
            FROM purchase AS p
            WHERE EXISTS (
                SELECT 1 FROM line AS l
                WHERE l.purchase_id = p.id AND l.category = 'X'
            )
            GROUP BY p.buyer_id
        )
        SELECT b.id, COALESCE(t.revenue, 0)
        FROM buyer AS b LEFT JOIN totals AS t ON t.buyer_id = b.id
        ORDER BY b.id
    """).fetchall()
    assert result == [("A", 60), ("B", 0), ("C", 0)]
```

### Window frames, exactly

A window aggregate computes, for each row, a function of the rows in its **frame**. The frame is a contiguous range of the row's partition, ordered by the window's ORDER BY, and it is defined in one of three units.

- **ROWS** counts physical rows: `ROWS BETWEEN 1 PRECEDING AND CURRENT ROW` covers the current row and the one before it.
- **RANGE** uses values of the ORDER BY key. `RANGE BETWEEN 1 PRECEDING AND CURRENT ROW` with key `day` covers rows whose day lies in the interval from day minus 1 to day. A numeric offset needs a single numeric ordering key. Rows with equal keys, called *peers*, are always in or out together.
- **GROUPS** counts peer groups: `GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW` covers the current row's peer group and the previous one, however far back its key lies. It is available in PostgreSQL 11+ and SQLite 3.28+.

Three defaults cause most of the trouble. With ORDER BY and no frame clause, the frame is `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`. A "running total" then includes all peers of the current row, so rows with equal dates get the same total, which is the end-of-day total. Without ORDER BY, the frame is the whole partition. `LAST_VALUE(x) OVER (ORDER BY t)` therefore returns the current row's value, or that of its last peer, rather than the partition's last value, because the default frame ends at the current row. The fix is an explicit `ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING`, or `FIRST_VALUE` with the order reversed.

An `EXCLUDE` clause removes the current row, its peer group or its other peers (the ties) from the frame, which is useful for "average of the other members". Ranking functions (ROW_NUMBER, RANK, DENSE_RANK, NTILE) and LAG and LEAD ignore the frame.

**Determinism.** ROW_NUMBER assigns distinct numbers to tied rows in an order the database is free to choose. The order can change with the physical layout or the plan, so "take row number 1 per user" is nondeterministic under ties, and two runs, or a test and production, can disagree. A deterministic query orders by a key that is unique within the partition, for example `ORDER BY score DESC, user_id`. The same applies to LIMIT without a total order.

The laboratory evaluates each frame on five rows with days 1, 2, 2, 4 and 5 (values 10 to 50). The default frame gives 10, 60, 60, 100, 150, while ROWS gives 10, 30, 60, 100, 150. One RANGE step back gives 40 for day 4, because day 3 is empty. One GROUPS step back gives 90, the day-2 group plus the current row. LAST_VALUE with the default frame returns 10, 30, 30, 40, 50 instead of 50 throughout. Inserting the same tied rows in two different orders makes ROW_NUMBER pick a different "first" row.

```python
# Laboratory: window frames. ROWS, RANGE and GROUPS on ordered values with ties; EXCLUDE; the LAST_VALUE trap.
sem.executescript("""
DROP TABLE IF EXISTS w;
CREATE TABLE w(id INTEGER, day INTEGER, x INTEGER);
INSERT INTO w VALUES (1, 1, 10), (2, 2, 20), (3, 2, 30), (4, 4, 40), (5, 5, 50);
""")
frames = {
  "default (RANGE ... CURRENT ROW)": "SUM(x) OVER (ORDER BY day)",
  "ROWS UNBOUNDED PRECEDING":       "SUM(x) OVER (ORDER BY day, id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)",
  "ROWS 1 PRECEDING":               "SUM(x) OVER (ORDER BY day, id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)",
  "RANGE 1 PRECEDING":              "SUM(x) OVER (ORDER BY day RANGE BETWEEN 1 PRECEDING AND CURRENT ROW)",
  "GROUPS 1 PRECEDING":             "SUM(x) OVER (ORDER BY day GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW)",
  "default, EXCLUDE CURRENT ROW":   "SUM(x) OVER (ORDER BY day RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW)",
  "LAST_VALUE, default frame":      "LAST_VALUE(x) OVER (ORDER BY day)",
  "LAST_VALUE, whole partition":    "LAST_VALUE(x) OVER (ORDER BY day ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)",
}
got = {}
for label, expr in frames.items():
    got[label] = [r[0] for r in q(f"SELECT {expr} FROM w ORDER BY day, id")]
    print(f"{label:32s} {got[label]}")
assert got["default (RANGE ... CURRENT ROW)"] == [10, 60, 60, 100, 150]      # the two day-2 rows are peers
assert got["ROWS UNBOUNDED PRECEDING"] == [10, 30, 60, 100, 150]
assert got["ROWS 1 PRECEDING"] == [10, 30, 50, 70, 90]
assert got["RANGE 1 PRECEDING"] == [10, 60, 60, 40, 90]                      # day 4 looks back to day 3: nothing there
assert got["GROUPS 1 PRECEDING"] == [10, 60, 60, 90, 90]                     # previous peer group, whatever its distance
assert got["default, EXCLUDE CURRENT ROW"] == [None, 40, 30, 60, 100]
assert got["LAST_VALUE, default frame"] == [10, 30, 30, 40, 50]
assert got["LAST_VALUE, whole partition"] == [50] * 5
# ROW_NUMBER under ties depends on the physical order: the same rows inserted in two orders.
sem.executescript("""DROP TABLE IF EXISTS s1; DROP TABLE IF EXISTS s2;
CREATE TABLE s1(name TEXT, score INTEGER); CREATE TABLE s2(name TEXT, score INTEGER);
INSERT INTO s1 VALUES ('ann', 90), ('ben', 90), ('cat', 80);
INSERT INTO s2 VALUES ('ben', 90), ('ann', 90), ('cat', 80);""")
first = [q(f"SELECT name FROM (SELECT name, ROW_NUMBER() OVER (ORDER BY score DESC) AS rn FROM {t}) WHERE rn = 1")[0][0] for t in ("s1", "s2")]
print("row number 1 with a tie, by insertion order:", first)
assert first[0] != first[1]
```

### Recursive queries as fixpoints

`WITH RECURSIVE r AS (seed UNION [ALL] step)` is evaluated by iteration. Start with the seed's rows. Repeatedly run the step on the rows added in the previous iteration (the *working table*), and append the new rows. Stop when an iteration adds nothing. With UNION, rows already produced are discarded, so on finite data the iteration reaches the least fixpoint: the smallest set that contains the seed and is closed under the step. Graph reachability is the standard example. With UNION ALL nothing is discarded, so on a graph with a cycle the iteration never ends. Queries that need UNION ALL, for example to carry a path or a depth, must bound the depth or record visited nodes in a path column.

The standard restricts the step so that a fixpoint exists and iteration finds it. The recursive reference may appear only once (linear recursion), and aggregation and negation of the recursive table are not allowed inside the step, because they are not monotone. Interviewers ask about termination, about the difference between UNION and UNION ALL here, and about the cost: one join per level, so a hierarchy of depth $d$ needs $d$ iterations.

The laboratory computes reachability from node 1 on a graph with a three-node cycle. UNION returns {1, 2, 3, 4} and stops, matching a direct fixpoint iteration in Python. UNION ALL with a depth limit of 9 returns 13 rows with only 4 distinct nodes, because it walks around the cycle.

```python
# Laboratory: recursive CTEs as a fixpoint. Reachability on a graph with a cycle, with UNION and with UNION ALL.
sem.executescript("""DROP TABLE IF EXISTS g; CREATE TABLE g(src INTEGER, dst INTEGER);
INSERT INTO g VALUES (1, 2), (2, 3), (3, 1), (3, 4), (5, 6);""")
reach_union = q("""WITH RECURSIVE r(n) AS (SELECT 1 UNION SELECT g.dst FROM g JOIN r ON g.src = r.n)
                   SELECT n FROM r ORDER BY n""")
# UNION ALL would revisit the cycle forever; a depth counter makes it terminate, at the cost of duplicate rows.
walks = q("""WITH RECURSIVE r(n, depth) AS (SELECT 1, 0 UNION ALL
                 SELECT g.dst, r.depth + 1 FROM g JOIN r ON g.src = r.n WHERE r.depth < 9)
             SELECT COUNT(*), COUNT(DISTINCT n) FROM r""")
print("reachable from 1 with UNION:", [n for (n,) in reach_union], "| UNION ALL to depth 9: rows, distinct =", walks[0])
assert reach_union == [(1,), (2,), (3,), (4,)] and walks == [(13, 4)]
# The same fixpoint computed by naive iteration in Python: start from the seed, add successors until nothing changes.
edges = q("SELECT src, dst FROM g"); seen = {1}
while True:
    new = {d for s, d in edges if s in seen} - seen
    if not new: break
    seen |= new
assert sorted(seen) == [n for (n,) in reach_union]
```

### Percentiles, NTILE and their definitions

"Median" and "90th percentile" have more than one definition, and interviewers check that the candidate knows which one a function computes. For sorted values $x_0\le\dots\le x_{n-1}$:

- **PERCENTILE_CONT($p$)** interpolates linearly at position $h=(n-1)p$, giving $x_{\lfloor h\rfloor}+(h-\lfloor h\rfloor)(x_{\lfloor h\rfloor+1}-x_{\lfloor h\rfloor})$. This is NumPy's default. For an even number of values the median is the mean of the two middle ones.
- **PERCENTILE_DISC($p$)** returns an actual value: the smallest whose cumulative share of rows (`CUME_DIST`) is at least $p$. For an even number of values the median is the lower middle one.
- **CUME_DIST** of a row is the share of rows with values at most its value. **PERCENT_RANK** is $(\mathrm{rank}-1)/(n-1)$.
- **NTILE($b$)** splits $n$ rows into $b$ buckets whose sizes differ by at most one, with the larger buckets first. Ties can therefore straddle buckets, and "top quartile" by NTILE is not the same as "at or above the 75th percentile".

The lab reconstructs these definitions using window functions, so the query works without ordered-set aggregate functions. Filter null inputs before assigning row numbers or computing cumulative shares. If there are no remaining values, both definitions return SQL NULL. The input fraction must lie between zero and one. The Python helpers validate it explicitly; validate the parameter before executing the emulation query too. [PostgreSQL, Aggregate Functions](https://www.postgresql.org/docs/17/functions-aggregate.html). The laboratory implements both definitions in SQL with window functions and compares them with direct computation on 300 random samples. For the values 1, 2, 3, 4 the continuous median is 2.5 and the discrete one is 2. NTILE(4) over ten rows gives buckets of 3, 3, 2 and 2. For the value 8 in a ten-row sample in which it occurs three times, PERCENT_RANK is $5/9$ and CUME_DIST is 0.8.

```python
# Laboratory: percentile definitions, with windows, against direct computation.
rng_pct = random.Random(1442)
def ordered_nonnull(xs, p):
    if not 0 <= p <= 1:
        raise ValueError("percentile must be between zero and one")
    return sorted(x for x in xs if x is not None)

def cont(xs, p):
    xs = ordered_nonnull(xs, p)
    if not xs:
        return None
    h = (len(xs) - 1) * p
    lo = math.floor(h)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (h - lo) * (xs[hi] - xs[lo])

def disc(xs, p):
    xs = ordered_nonnull(xs, p)
    if not xs:
        return None
    return xs[max(math.ceil(p * len(xs)) - 1, 0)]

CONT_SQL = """WITH o AS (SELECT v, ROW_NUMBER() OVER (ORDER BY v) - 1 AS i, COUNT(*) OVER () AS n FROM pv WHERE v IS NOT NULL),
              h AS (SELECT (MAX(n) - 1) * :p AS pos FROM o)
              SELECT (SELECT v FROM o WHERE i = CAST(pos AS INTEGER)) + (pos - CAST(pos AS INTEGER)) *
                     (COALESCE((SELECT v FROM o WHERE i = CAST(pos AS INTEGER) + 1), (SELECT v FROM o WHERE i = CAST(pos AS INTEGER)))
                      - (SELECT v FROM o WHERE i = CAST(pos AS INTEGER))) FROM h"""
DISC_SQL = """SELECT MIN(v) FROM (SELECT v, CUME_DIST() OVER (ORDER BY v) AS cd FROM pv WHERE v IS NOT NULL) WHERE cd >= :p"""
for trial in range(300):
    xs = [rng_pct.randint(0, 50) for _ in range(rng_pct.randint(1, 15))]; p = rng_pct.choice([0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    sem.execute("DROP TABLE IF EXISTS pv"); sem.execute("CREATE TABLE pv(v REAL)"); sem.executemany("INSERT INTO pv VALUES (?)", [(x,) for x in xs])
    assert abs(sem.execute(CONT_SQL, {"p": p}).fetchone()[0] - cont(xs, p)) < 1e-9
    assert sem.execute(DISC_SQL, {"p": p}).fetchone()[0] == disc(xs, p)
for xs in ([], [None, None], [None, 2, 4, None]):
    sem.execute("DELETE FROM pv")
    sem.executemany("INSERT INTO pv VALUES (?)", [(x,) for x in xs])
    for p in (0.0, 0.5, 1.0):
        assert sem.execute(CONT_SQL, {"p": p}).fetchone()[0] == cont(xs, p)
        assert sem.execute(DISC_SQL, {"p": p}).fetchone()[0] == disc(xs, p)
for percentile in (cont, disc):
    try:
        percentile([1, 2], 1.1)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid percentile")
xs = [1, 2, 3, 4]
print("median of 1, 2, 3, 4: PERCENTILE_CONT", cont(xs, 0.5), "| PERCENTILE_DISC", disc(xs, 0.5))
# NTILE(4) over 10 rows gives bucket sizes 3, 3, 2, 2; PERCENT_RANK = (rank - 1) / (n - 1); CUME_DIST = share of rows <= current.
sem.execute("DROP TABLE IF EXISTS pv"); sem.execute("CREATE TABLE pv(v REAL)"); sem.executemany("INSERT INTO pv VALUES (?)", [(x,) for x in (1, 2, 2, 3, 5, 8, 8, 8, 9, 10)])
sizes = [c for _, c in q("SELECT b, COUNT(*) FROM (SELECT NTILE(4) OVER (ORDER BY v) AS b FROM pv) GROUP BY b ORDER BY b")]
pr = q("SELECT DISTINCT v, PERCENT_RANK() OVER (ORDER BY v), CUME_DIST() OVER (ORDER BY v) FROM pv WHERE 1 ORDER BY v")
print("NTILE(4) bucket sizes over 10 rows:", sizes, "| value 8: percent_rank, cume_dist =", [r[1:] for r in pr if r[0] == 8][0])
assert sizes == [3, 3, 2, 2] and [r[1:] for r in pr if r[0] == 8][0] == (5 / 9, 0.8)
print("percentile definitions checked on 300 random samples")
```

## How a query is evaluated, and NULL

**Problem 144.1. Revenue per country, for countries with more than one completed order.** A query is written SELECT, FROM, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT, but evaluated in a different logical order: FROM and JOIN build the rows, WHERE filters rows, GROUP BY forms groups, HAVING filters groups, SELECT computes the output columns (including window functions), DISTINCT removes duplicates, ORDER BY sorts and LIMIT cuts. Two consequences are asked about constantly: a WHERE clause cannot use an aggregate (the groups do not exist yet), and in standard SQL a WHERE clause cannot use a column alias defined in SELECT. The query below filters rows with WHERE, groups, filters groups with HAVING and sorts by an aggregate.

```sql
SELECT u.country, COUNT(*) AS n_orders, SUM(o.amount) AS revenue
FROM orders AS o
JOIN users AS u ON u.user_id = o.user_id
WHERE o.status = 'completed'
GROUP BY u.country
HAVING COUNT(*) > 1
ORDER BY revenue DESC;
```

Portugal has three completed orders (174), the United States two (80 and 20; the cancelled and refunded orders are excluded by WHERE) and China two (70). Italy has one completed order and is removed by HAVING.

**Problem 144.2. Three ways of counting.** COUNT(*) counts rows, COUNT(column) counts rows where the column is not NULL, and COUNT(DISTINCT column) counts distinct non-NULL values. Interviewers use NULL-containing columns to check that a candidate knows the difference.

```sql
SELECT COUNT(*) AS users, COUNT(country) AS with_country, COUNT(DISTINCT country) AS countries
FROM users;
```

Fay has no country, so six users, five with a country, and four distinct countries (PT, US, CN, IT).

**Problem 144.3. NULL and three-valued logic.** A comparison with NULL is neither true nor false but unknown, and WHERE keeps only rows for which the condition is true. Therefore `country <> 'US'` does not return users whose country is NULL; the filter must say so explicitly.

```sql
SELECT name FROM users
WHERE country <> 'US' OR country IS NULL
ORDER BY user_id;
```

Without `OR country IS NULL`, Fay would silently disappear. The same logic explains why `x = NULL` is never true (use `IS NULL`) and why aggregates such as AVG ignore NULLs, which changes an average if missing values should have counted as zero.

**Problem 144.4. The NOT IN trap.** `x NOT IN (subquery)` is true only if x differs from every value returned. If the subquery returns a NULL, the comparison with that NULL is unknown, so the whole predicate is never true and the query returns nothing. The following asks for employees who manage nobody; because the top manager's `manager_id` is NULL, the NOT IN version returns no rows.

```sql
SELECT name FROM employees
WHERE emp_id NOT IN (SELECT manager_id FROM employees)
ORDER BY emp_id;
```

The result is empty although several employees manage nobody. The correct anti-join uses NOT EXISTS, which is unaffected by NULLs (next problem), or filters `WHERE manager_id IS NOT NULL` inside the subquery.

**Problem 144.5. Anti-join with NOT EXISTS.** NOT EXISTS evaluates a correlated subquery per outer row and keeps the row when the subquery returns nothing; NULLs in the subquery do not matter.

```sql
SELECT e.name FROM employees AS e
WHERE NOT EXISTS (SELECT 1 FROM employees AS r WHERE r.manager_id = e.emp_id)
ORDER BY e.emp_id;
```

Kai manages Max, so Kai is excluded; Lea, Max, Oli, Pia and Quinn manage nobody.

## Joins, semi-joins and anti-joins

**Problem 144.6. Users who never ordered (LEFT JOIN anti-join).** A LEFT JOIN keeps every row of the left table; where no right row matches, the right columns are NULL. Filtering for NULL in a right-side key keeps exactly the unmatched rows. This is the other standard anti-join.

```sql
SELECT u.name
FROM users AS u
LEFT JOIN orders AS o ON o.user_id = u.user_id
WHERE o.order_id IS NULL
ORDER BY u.user_id;
```

A common mistake is to put a condition on the right table in WHERE instead of in ON. `LEFT JOIN orders o ON o.user_id = u.user_id WHERE o.status = 'completed'` turns the left join into an inner join, because unmatched rows have NULL status and fail the WHERE. Conditions that restrict which right rows match belong in ON.

**Problem 144.7. Users with at least one completed order (semi-join).** An inner join with a one-to-many table repeats the left row once per match, so "users who did X" written as a join returns duplicates. EXISTS (or IN with a non-NULL subquery) returns each user once.

```sql
SELECT u.name FROM users AS u
WHERE EXISTS (SELECT 1 FROM orders AS o
              WHERE o.user_id = u.user_id AND o.status = 'completed')
ORDER BY u.user_id;
```

Joining instead would list Ana three times. Adding DISTINCT to a join also works but hides the fan-out that the next problem shows is dangerous for sums.

**Problem 144.8. The fan-out trap: summing after a one-to-many join.** Joining orders to order items and then summing the order amount counts each order once per item. The fix is to aggregate each table to the grain of the join key before joining. The first query below is wrong; the second is right.

```sql
-- Wrong: amount is repeated for every item of the order.
SELECT SUM(o.amount) FROM orders AS o JOIN order_items AS i ON i.order_id = o.order_id
WHERE o.status = 'completed';
```

The wrong query returns 588 instead of 404, because orders 101, 105 and 108 have two items each and their amounts (30, 55 and 99) are counted twice. The correct version aggregates items per order first:

```sql
WITH items AS (SELECT order_id, SUM(qty) AS units FROM order_items GROUP BY order_id)
SELECT SUM(o.amount) AS revenue, SUM(i.units) AS units
FROM orders AS o JOIN items AS i ON i.order_id = o.order_id
WHERE o.status = 'completed';
```

This returns revenue 404 and 14 units. Whenever a query joins two one-to-many relationships from the same parent (orders to items and orders to payments, say), the same trap multiplies rows twice.

**Problem 144.9. Pivot with conditional aggregation.** Turning categories into columns is done with an aggregate over a CASE expression, which is portable across databases (some also offer PIVOT or FILTER).

```sql
SELECT u.name,
       SUM(CASE WHEN o.status = 'completed' THEN 1 ELSE 0 END) AS completed,
       SUM(CASE WHEN o.status <> 'completed' THEN 1 ELSE 0 END) AS other,
       COALESCE(SUM(CASE WHEN o.status = 'completed' THEN o.amount END), 0) AS completed_revenue
FROM users AS u LEFT JOIN orders AS o ON o.user_id = u.user_id
GROUP BY u.user_id, u.name
ORDER BY u.user_id;
```

COALESCE turns the NULL sum of a user with no completed orders into 0. Users without orders appear thanks to the LEFT JOIN, with zero counts, because the CASE expressions evaluate to 0 on the NULL row.

**Problem 144.10. Mutual friends with a self-join.** Undirected edges stored once (with `user_a < user_b`) are first made symmetric, then the edge table is joined with itself on the shared friend.

```sql
WITH f AS (SELECT user_a AS u, user_b AS v FROM friends
           UNION ALL SELECT user_b, user_a FROM friends)
SELECT x.u AS a, y.u AS b, COUNT(*) AS mutual
FROM f AS x JOIN f AS y ON x.v = y.v AND x.u < y.u
GROUP BY x.u, y.u
HAVING COUNT(*) >= 2
ORDER BY mutual DESC, a, b;
```

Pairs (1, 4) and (2, 3) share two friends: 1 and 4 both know 2 and 3, and 2 and 3 both know 1 and 4. UNION ALL is used rather than UNION because the two halves cannot overlap and UNION would pay for a needless deduplication.

**Problem 144.11. Friend recommendations: friends of friends who are not yet friends.** Recommend to each user the people two hops away, ranked by the number of mutual friends, excluding the user and existing friends. This is the classic "people you may know" query (Chapter 83 treats the large-scale version).

```sql
WITH f AS (SELECT user_a AS u, user_b AS v FROM friends
           UNION ALL SELECT user_b, user_a FROM friends)
SELECT a.u AS user_id, b.v AS candidate, COUNT(*) AS mutual
FROM f AS a JOIN f AS b ON a.v = b.u
WHERE b.v <> a.u
  AND NOT EXISTS (SELECT 1 FROM f WHERE f.u = a.u AND f.v = b.v)
GROUP BY a.u, b.v
ORDER BY user_id, mutual DESC, candidate;
```

For user 1 (friends 2, 3 and 6), user 4 is a friend of both 2 and 3, so it is recommended with two mutual friends.

## Window functions

### Window functions in one paragraph

A window function is written `f(...) OVER (PARTITION BY p ORDER BY o frame)`. PARTITION BY splits the rows into independent groups (like GROUP BY, but rows are not collapsed); ORDER BY orders rows within each partition and is required by ranking functions, LAG and LEAD, and running aggregates; the frame (`ROWS` or `RANGE BETWEEN ... AND ...`) selects which rows around the current one an aggregate sees. With ORDER BY and no frame, the default is `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`, which includes rows tied with the current one in the ORDER BY key; this surprises people who expect a row-by-row running total over tied dates, and it is a reason to add a unique tiebreaker or an explicit ROWS frame. The section "Window frames, exactly" above states the ROWS, RANGE and GROUPS rules and the LAST_VALUE trap precisely.

**Problem 144.12. Second-highest salary.** A window function computes a value for each row from a set of related rows (its window) without collapsing them as GROUP BY does. Ranking functions differ on ties: ROW_NUMBER numbers rows 1, 2, 3 regardless of ties, RANK gives ties the same rank and skips (1, 2, 2, 4), and DENSE_RANK gives ties the same rank without gaps (1, 2, 2, 3). "Second-highest distinct salary" is DENSE_RANK = 2; the scalar subquery returns NULL when no such salary exists, which is what interviewers ask for.

```sql
SELECT (SELECT DISTINCT salary FROM
          (SELECT salary, DENSE_RANK() OVER (ORDER BY salary DESC) AS r FROM employees)
        WHERE r = 2) AS second_highest;
```

The highest salary is 300 and the second-highest distinct salary is 200. For the $n$-th highest, replace 2 by $n$. A version without window functions is `SELECT MAX(salary) FROM employees WHERE salary < (SELECT MAX(salary) FROM employees)`.

**Problem 144.13. Top two salaries per department, with ties.** Top-N per group is the most frequent window-function question. Partition by the group, order within it, rank, and filter the rank in an outer query (a window function cannot appear in WHERE of the same query, because windows are computed after WHERE).

```sql
SELECT dept, name, salary FROM (
  SELECT dept, name, salary,
         DENSE_RANK() OVER (PARTITION BY dept ORDER BY salary DESC) AS r
  FROM employees)
WHERE r <= 2
ORDER BY dept, salary DESC, name;
```

Engineering returns three people because Kai and Lea tie at 180 for second place under DENSE_RANK; with ROW_NUMBER one of them would be dropped arbitrarily. Which tie rule is right is a product question to ask the interviewer.

**Problem 144.14. Running total and share of total.** An aggregate with OVER becomes a window aggregate. With ORDER BY in the window, the default frame runs from the first row to the current row (and its peers), which gives a running total; with an empty OVER () the window is the whole result, which gives a grand total for computing shares.

```sql
WITH daily AS (SELECT order_date AS day, SUM(amount) AS revenue
               FROM orders WHERE status = 'completed' GROUP BY order_date)
SELECT day, revenue,
       SUM(revenue) OVER (ORDER BY day) AS running,
       ROUND(100.0 * revenue / SUM(revenue) OVER (), 1) AS pct_of_total
FROM daily ORDER BY day;
```

The running total ends at 404, the total completed revenue. Note that the window aggregates are computed over the grouped rows of `daily`, a common pattern: aggregate to the grain you need, then apply windows.

**Problem 144.15. Change from the previous order (LAG).** LAG and LEAD read a value from an earlier or later row of the window, which makes period-over-period changes and gaps between events straightforward.

```sql
SELECT user_id, order_id, order_date, amount,
       amount - LAG(amount) OVER (PARTITION BY user_id ORDER BY order_date) AS change,
       julianday(order_date)
         - julianday(LAG(order_date) OVER (PARTITION BY user_id ORDER BY order_date)) AS days_since_prev
FROM orders WHERE status = 'completed'
ORDER BY user_id, order_date;
```

The first order of each user has no predecessor, so LAG returns NULL and so do the differences. Ana's orders show changes of +15 and +54, 15 and 21 days apart.

**Problem 144.16. Moving average over the last three orders (frames).** A frame clause restricts the window to rows around the current one. ROWS counts physical rows; RANGE counts by the value of the ORDER BY key, so `RANGE BETWEEN 6 PRECEDING AND CURRENT ROW` over a day number covers seven calendar days even when some days are missing, whereas ROWS would cover seven rows.

```sql
SELECT order_id, amount,
       ROUND(AVG(amount) OVER (ORDER BY order_date, order_id
                               ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS avg_last3
FROM orders WHERE status = 'completed'
ORDER BY order_date, order_id;
```

For a seven-day moving average of daily revenue, first make sure every day has a row (problem "Filling missing days" below), then use ROWS BETWEEN 6 PRECEDING AND CURRENT ROW, or use RANGE over the day number.

**Problem 144.17. Median order value.** Not every database has a MEDIAN or PERCENTILE_CONT function. A portable method numbers the rows in order, counts them, and averages the middle one or two.

```sql
WITH r AS (SELECT amount,
                  ROW_NUMBER() OVER (ORDER BY amount) AS rn,
                  COUNT(*) OVER () AS n
           FROM orders WHERE status = 'completed')
SELECT AVG(amount) AS median FROM r
WHERE rn IN ((n + 1) / 2, (n + 2) / 2);
```

With eight completed orders, integer division gives rows 4 and 5, and the median is the mean of 45 and 55, 50. With an odd count both expressions give the same middle row.

**Problem 144.18. Deduplicate, keeping the latest row per key.** Event tables often contain duplicates or several versions of a record. ROW_NUMBER partitioned by the key and ordered by recency, filtered to 1, keeps exactly one row per key; ties need a deterministic secondary order.

```sql
SELECT user_id, order_id, order_date FROM (
  SELECT user_id, order_id, order_date,
         ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY order_date DESC, order_id DESC) AS rn
  FROM orders)
WHERE rn = 1
ORDER BY user_id;
```

This is also how a "current state" table is derived from a change log, and how the latest feature value per entity is selected when building training data (with an as-of time added, as in the point-in-time problem below).

**Problem 144.19. Quartiles of customer spend (NTILE).** NTILE(k) splits the ordered rows into $k$ groups as equal in size as possible, which gives quantile buckets for segmentation.

```sql
WITH spend AS (SELECT user_id, SUM(amount) AS total FROM orders
               WHERE status = 'completed' GROUP BY user_id)
SELECT user_id, total, NTILE(2) OVER (ORDER BY total DESC) AS half
FROM spend ORDER BY total DESC;
```

Five spenders split into halves of three and two: Ana (174), Ben (80) and Chen (70) form the top half. NTILE assigns the extra rows to the first groups.

## Product analytics patterns

**Problem 144.20. Daily and monthly active users.** Active-user counts are distinct counts over a time bucket. DAU counts distinct users per day; MAU counts distinct users in the month, which is not the sum of DAUs.

```sql
SELECT substr(login_date, 1, 7) AS month,
       COUNT(DISTINCT user_id) AS mau,
       ROUND(1.0 * COUNT(*) / COUNT(DISTINCT login_date), 2) AS avg_dau
FROM logins GROUP BY month ORDER BY month;
```

In March there are five distinct users and 13 user-days over 7 active days, so average DAU is about 1.86. The ratio DAU/MAU (here 0.37) measures how habitual the product is. The average DAU here is over days with at least one login; dividing by calendar days would require a date spine (problem "Filling missing days").

**Problem 144.21. Longest streak of consecutive active days (gaps and islands).** For each user, subtract the row number (in date order) from the date: consecutive dates give the same difference, so the difference identifies each run ("island"). Group by it and take the longest. This trick appears in many forms: consecutive logins, consecutive months of growth, uninterrupted machine uptime.

```sql
WITH r AS (
  SELECT user_id, login_date,
         julianday(login_date) - ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY login_date) AS grp
  FROM logins),
islands AS (
  SELECT user_id, MIN(login_date) AS start, MAX(login_date) AS finish, COUNT(*) AS days
  FROM r GROUP BY user_id, grp)
SELECT user_id, MAX(days) AS longest_streak FROM islands
GROUP BY user_id ORDER BY user_id;
```

Ana logged in on March 1, 2 and 3 and then 5 and 6: two islands of three and two days. Ben's longest run is March 4 to 7, four days. The method assumes one row per user per day; deduplicate first if the table can contain several logins a day.

**Problem 144.22. Sessionisation: a new session after 30 minutes of inactivity.** Mark an event as the start of a session when the gap from the user's previous event exceeds the threshold (or there is no previous event), then take a running sum of the start flags to number sessions.

```sql
WITH g AS (
  SELECT user_id, ts, event,
         CASE WHEN LAG(ts) OVER w IS NULL
                OR (julianday(ts) - julianday(LAG(ts) OVER w)) * 1440 > 30
              THEN 1 ELSE 0 END AS is_start
  FROM events WINDOW w AS (PARTITION BY user_id ORDER BY ts)),
s AS (SELECT *, SUM(is_start) OVER (PARTITION BY user_id ORDER BY ts) AS session_no FROM g)
SELECT user_id, COUNT(DISTINCT session_no) AS sessions,
       MAX(session_no) AS check_max
FROM s GROUP BY user_id ORDER BY user_id;
```

Ana's events at 09:00 to 09:20 form one session and the 11:00 view a second; Ben's 10:00 view and 10:50 view are 50 minutes apart, so two sessions (the 11:05 event joins the second). Sessionised events are the input to session-level features and to session-based recommendation models.

**Problem 144.23. An ordered funnel.** Count users who viewed, those who added to cart after any view, and those who then purchased after that cart. Use strict timestamp order across each user's full observed history. Events with equal timestamps cannot establish the required order. If a product requires ordering within a session, a reporting horizon, or matching by product, add that boundary to both the question and query.

```sql
WITH views AS (
    SELECT user_id, MIN(ts) AS view_time
    FROM events WHERE event = 'view'
    GROUP BY user_id
), carts AS (
    SELECT v.user_id, MIN(e.ts) AS cart_time
    FROM views AS v JOIN events AS e
      ON e.user_id = v.user_id AND e.ts > v.view_time
     AND e.event = 'add_to_cart'
    GROUP BY v.user_id
), purchases AS (
    SELECT c.user_id
    FROM carts AS c JOIN events AS e
      ON e.user_id = c.user_id AND e.ts > c.cart_time
     AND e.event = 'purchase'
    GROUP BY c.user_id
)
SELECT (SELECT COUNT(*) FROM views) AS viewed,
       (SELECT COUNT(*) FROM carts) AS carted_after_view,
       (SELECT COUNT(*) FROM purchases) AS bought_after_cart;
```

Use the earliest view because every cart after a later view is also after the earliest view. From the carts that follow that view, take the earliest qualifying cart. It gives the broadest chance to find a later purchase. In the baseline data, five users viewed, Ana and Ben added to cart after viewing, and only Ana bought after the cart step. A separate laboratory case inserts a second cart after Chen's view and then a purchase. Even though Chen's earliest cart preceded the view, the later sequence qualifies. This is the difference between looking for any ordered sequence and demanding that the first-ever occurrence of every event already be in order.

**Problem 144.24. Cohort retention.** Group users by their signup month. For each observed calendar month from signup through March 2026 inclusive, report the share of the cohort who logged in at least once. This example includes the signup month and assumes no login predates signup. Use a complete calendar of observed months so that zero activity and a future month that has yet to be observed have distinct meanings.

```sql
WITH RECURSIVE
months(month) AS (
    SELECT '2026-01-01'
    UNION ALL
    SELECT date(month, '+1 month') FROM months WHERE month < '2026-03-01'
), cohort AS (
    SELECT user_id, date(signup_date, 'start of month') AS cohort
    FROM users
), sizes AS (
    SELECT cohort, COUNT(*) AS cohort_size FROM cohort GROUP BY cohort
), active AS (
    SELECT c.cohort, date(l.login_date, 'start of month') AS month,
           COUNT(DISTINCT l.user_id) AS active_users
    FROM logins AS l JOIN cohort AS c ON c.user_id = l.user_id
    GROUP BY c.cohort, date(l.login_date, 'start of month')
)
SELECT s.cohort, m.month, COALESCE(a.active_users, 0) AS active_users,
       s.cohort_size, 1.0 * COALESCE(a.active_users, 0) / s.cohort_size AS retention
FROM sizes AS s CROSS JOIN months AS m
LEFT JOIN active AS a ON a.cohort = s.cohort AND a.month = m.month
WHERE m.month >= s.cohort
ORDER BY s.cohort, m.month;
```

The `sizes` table has one row per cohort and counts all its signups. Crossing it with the calendar, then keeping months on or after signup, gives one row for each valid cohort-month pair. The `active` table may have no row for a pair. The left join keeps the pair and turns the missing count into zero. The January cohort has 0 of 3 active in January, 0 of 3 in February and 3 of 3 in March. The February cohort has 1 of 2 in February and 2 of 2 in March. Fay is the lone March signup and has no login, so March's cohort appears with retention $0/1=0$. Multiple logins from the same user in a month count once.

**Problem 144.25. Users who bought books but never games.** Questions of the form "did A but not B" combine a semi-join with an anti-join. Writing them with EXISTS and NOT EXISTS keeps them readable and immune to NULL problems.

```sql
SELECT u.name FROM users AS u
WHERE EXISTS (SELECT 1 FROM orders o JOIN order_items i ON i.order_id = o.order_id
              JOIN products p ON p.product_id = i.product_id
              WHERE o.user_id = u.user_id AND o.status = 'completed' AND p.category = 'books')
  AND NOT EXISTS (SELECT 1 FROM orders o JOIN order_items i ON i.order_id = o.order_id
              JOIN products p ON p.product_id = i.product_id
              WHERE o.user_id = u.user_id AND o.status = 'completed' AND p.category = 'games')
ORDER BY u.user_id;
```

Chen and Eli bought books and no games; Ana bought both.

**Problem 144.26. Customers who spend more than the average customer.** A common table expression (WITH) names an intermediate result, which makes multi-step logic readable. Here, compute each customer's total, then compare with the average of those totals (not with the average order value, which is a different quantity).

```sql
WITH spend AS (SELECT user_id, SUM(amount) AS total FROM orders
               WHERE status = 'completed' GROUP BY user_id)
SELECT user_id, total FROM spend
WHERE total > (SELECT AVG(total) FROM spend)
ORDER BY total DESC;
```

Customer totals are 174, 80, 70, 60 and 20, averaging 80.8, so only Ana is above it; Ben at 80 is just below. Comparing with the average order value (404 over eight orders, 50.5) would wrongly include four customers.

**Problem 144.27. A/B test conversion by variant.** Experiment analysis starts with assignment, not with activity: every assigned user is in the denominator, converted or not. Joining conversions to assignments with a LEFT JOIN keeps non-converters.

```sql
SELECT a.variant, COUNT(*) AS users, COUNT(c.user_id) AS converted,
       ROUND(1.0 * COUNT(c.user_id) / COUNT(*), 3) AS rate
FROM assignments AS a LEFT JOIN conversions AS c ON c.user_id = a.user_id
GROUP BY a.variant ORDER BY a.variant;
```

Variant A converts one of three users and B three of three. With three users per arm no conclusion is possible; Chapter 4 explains the test and the sample size needed, and Chapter 96 the experimentation platform. In real data, also check the sample-ratio mismatch (are the arm sizes consistent with the assignment probabilities?) before reading the rates.

**Problem 144.28. Point-in-time join: the price in force when the order was placed.** Joining facts to a history table "as of" the fact's time is the SQL form of the point-in-time correctness that feature stores enforce (Chapter 73): a training example must only see feature values that existed at its timestamp. Join each fact to the history rows that started on or before it, then keep the latest of those.

```sql
WITH lines AS (
  SELECT o.order_id, o.order_date, i.product_id
  FROM orders o JOIN order_items i ON i.order_id = o.order_id
  WHERE i.product_id IN (1, 3)),
cands AS (
  SELECT l.order_id, l.product_id, p.price,
         ROW_NUMBER() OVER (PARTITION BY l.order_id, l.product_id ORDER BY p.valid_from DESC) AS rn
  FROM lines l JOIN prices p
    ON p.product_id = l.product_id AND p.valid_from <= l.order_date)
SELECT order_id, product_id, price FROM cands WHERE rn = 1
ORDER BY order_id, product_id;
```

Order 104 (2026-02-02) pays the game price that started on 2026-02-01 (35), whereas order 108 (2026-02-10) sees the price of 2026-02-08 (50); order 110 in March sees the new book price (12). Joining on the latest price regardless of date (a common bug) would give every order the current price and leak the future into a training set.

## Recursive queries

**Problem 144.29. All reports under a manager (recursive CTE).** A recursive common table expression has an anchor query and a recursive query that refers to the CTE itself; it repeats until no new rows appear. It walks hierarchies (organisation charts, category trees, bill of materials) and graphs of bounded depth.

```sql
WITH RECURSIVE chain(emp_id, name, depth) AS (
  SELECT emp_id, name, 0 FROM employees WHERE name = 'Jon'
  UNION ALL
  SELECT e.emp_id, e.name, c.depth + 1
  FROM employees AS e JOIN chain AS c ON e.manager_id = c.emp_id)
SELECT name, depth FROM chain WHERE depth > 0 ORDER BY depth, name;
```

Jon manages Kai and Lea directly (depth 1) and Max through Kai (depth 2). On graphs with cycles, add a depth limit or track visited nodes, or the recursion never ends.

**Problem 144.30. Filling missing days with a date spine.** Days without orders have no rows, so a daily revenue series has gaps, and a moving average over rows would silently span more days than intended. Generate every date with a recursive CTE and LEFT JOIN the facts to it.

```sql
WITH RECURSIVE days(day) AS (
  SELECT '2026-02-01'
  UNION ALL
  SELECT date(day, '+1 day') FROM days WHERE day < '2026-02-07')
SELECT d.day, COALESCE(SUM(o.amount), 0) AS revenue
FROM days AS d LEFT JOIN orders AS o
  ON o.order_date = d.day AND o.status = 'completed'
GROUP BY d.day ORDER BY d.day;
```

The first week of February has revenue on February 2 (80) and February 3 (55 + 20); the other days appear with zero. Warehouses usually keep a permanent calendar table for this purpose.

## Indexes and query plans

An index is a sorted structure (usually a B-tree, Chapter 70) over one or more columns that lets the database find matching rows without scanning the table. A composite index on `(user_id, order_date)` serves equality on `user_id`, equality on `user_id` with a range or sort on `order_date`, but not a condition on `order_date` alone, because the index is sorted by `user_id` first (the leftmost-prefix rule). An index that contains every column a query needs is a covering index, and the query can be answered from the index alone. Indexes cost write throughput and space, so they are created for the queries that need them.

Interview questions ask candidates to explain why a query is slow. The plan shows it. In SQLite, `EXPLAIN QUERY PLAN` reports whether a table is scanned or searched through an index; the laboratory shows that the per-user lookup `SELECT * FROM orders WHERE user_id = 1 ORDER BY order_date` changes from a full scan with a temporary sort to an index search with no sort once the index `(user_id, order_date)` exists. Other common causes of slow queries are functions applied to indexed columns (`WHERE substr(order_date, 1, 7) = '2026-02'` cannot use an index on `order_date`, while `WHERE order_date >= '2026-02-01' AND order_date < '2026-03-01'` can), leading wildcards in LIKE, implicit type conversions, joins that multiply rows before aggregation, and correlated subqueries that the optimiser cannot turn into joins. In distributed warehouses, the analogous concerns are partition pruning (filter on the partition column), data skew in joins (one key with most rows), and shuffles (Chapter 65).

## Transactions and isolation

A transaction groups statements so that they take effect together or not at all (atomicity), leave constraints satisfied (consistency), are not disturbed by concurrent transactions to a degree set by the isolation level (isolation), and survive crashes once committed (durability). The isolation levels of the SQL standard are defined by the anomalies they prevent:

| Level | Dirty read | Non-repeatable read | Phantom | Typical use |
|---|---|---|---|---|
| Read uncommitted | possible | possible | possible | rarely used |
| Read committed | prevented | possible | possible | default in PostgreSQL and many others |
| Repeatable read | prevented | prevented | possible in the standard (prevented by snapshot isolation in some systems) | default in MySQL InnoDB |
| Serializable | prevented | prevented | prevented | money, inventory, invariants across rows |

A **dirty read** sees another transaction's uncommitted write; a **non-repeatable read** reads the same row twice and sees different values; a **phantom** re-runs a range query and sees new rows. Many databases implement **snapshot isolation**: each transaction reads from a consistent snapshot as of its start. Snapshot isolation prevents the three anomalies above but allows **write skew**: two transactions read overlapping data, each decides based on what it read, and each writes a different row, jointly violating an invariant (two doctors each see that another doctor is on call and both go off call). Serializable isolation, or an explicit lock on the rows the decision depends on (`SELECT ... FOR UPDATE`), prevents it. Lost updates (two read-modify-write cycles overwriting each other) are prevented by atomic updates (`UPDATE accounts SET balance = balance - 10 WHERE ...`), by row locks, or by optimistic concurrency with version numbers. Chapter 143's booking design (Design 18) applies these mechanisms.

The table is the ANSI definition by phenomena, which is what interviewers usually quote, but it has two known defects that Chapter 65 develops. Berenson et al. (1995) showed that the phenomena are ambiguous as written, and that snapshot isolation, which many systems use for their "repeatable read" or even "serializable" level, fits none of the four rows: it prevents all three phenomena yet allows write skew. Adya (1999) redefined the levels by cycles in a graph of dependencies between transactions, which removes the ambiguity. Two further anomalies are asked about. A **lost update** is two read-modify-write cycles on the same row, the second overwriting the first. A **read skew** is a transaction reading two related rows at different times, between which another transaction changed both, so that it sees an inconsistent pair. PostgreSQL's SERIALIZABLE level is serializable snapshot isolation (Cahill, Röhm and Fekete, 2008; Ports and Grittner, 2012). It runs transactions on snapshots and aborts one transaction of any pattern of read–write dependencies that could form a cycle, so applications must retry on serialization failures.

## Schema design

**Normalisation** removes redundancy so that each fact is stored once: a table is in third normal form when every non-key column depends on the key, the whole key, and nothing but the key. The `orders` table stores `user_id`, not the user's country, so a user who moves countries is updated in one place. Operational databases are normalised. **Analytical schemas** are often denormalised into a **star schema**: a central fact table at a fixed grain (one row per order line, per impression, per click) with foreign keys to dimension tables (user, product, date, campaign) that hold descriptive attributes. Queries join the fact table to a few dimensions and aggregate. Dimensions change over time; a **type 2 slowly changing dimension** keeps history by adding a new row with validity dates for each change, as the `prices` table does, so that facts can be joined to the attributes in force at their time (Problem 144.28). For machine learning, the same design gives reproducible training sets: features are joined to labels as of the label's timestamp, never as of today.

## From SQL to dataframes

Data-science interviews often allow pandas instead of SQL, and the correspondence is direct: `merge(how='left')` is a LEFT JOIN; `groupby(...).agg(...)` is GROUP BY; `groupby(...)[col].transform('sum')` is a window aggregate partitioned by the group; `groupby(...)[col].rank(method='dense', ascending=False)` is DENSE_RANK; `shift(1)` within a group is LAG; `cumsum()` is a running total; `drop_duplicates(subset=key, keep='last')` after sorting is the latest-row deduplication. The traps carry over: a many-to-many merge multiplies rows, and NaN behaves like NULL in comparisons but is counted differently by some methods (`size` counts it, `count` does not).

## Implementation laboratory

The laboratory creates the eleven tables, runs every query of the chapter, and compares each result with an independent computation in plain Python over the same rows (shown with each problem in the chapter source). It also shows the effect of an index on a query plan.

```python
import sqlite3, datetime as _dt

USERS = [  # user_id, name, country, signup_date
    (1, 'Ana', 'PT', '2026-01-03'), (2, 'Ben', 'US', '2026-01-03'), (3, 'Chen', 'CN', '2026-01-10'),
    (4, 'Dara', 'US', '2026-02-01'), (5, 'Eli', 'IT', '2026-02-15'), (6, 'Fay', None, '2026-03-01'),
]
ORDERS = [  # order_id, user_id, order_date, amount, status
    (101, 1, '2026-01-05', 30.0, 'completed'), (102, 1, '2026-01-20', 45.0, 'completed'),
    (103, 2, '2026-01-07', 12.5, 'refunded'),  (104, 2, '2026-02-02', 80.0, 'completed'),
    (105, 3, '2026-02-03', 55.0, 'completed'), (106, 4, '2026-02-03', 20.0, 'completed'),
    (107, 4, '2026-02-05', 20.0, 'cancelled'), (108, 1, '2026-02-10', 99.0, 'completed'),
    (109, 3, '2026-03-01', 15.0, 'completed'), (110, 5, '2026-03-02', 60.0, 'completed'),
]
PRODUCTS = [  # product_id, category
    (1, 'books'), (2, 'books'), (3, 'games'), (4, 'music'),
]
ORDER_ITEMS = [  # order_id, product_id, qty
    (101, 1, 1), (101, 2, 1), (102, 3, 1), (104, 3, 2), (105, 1, 1), (105, 4, 1),
    (106, 4, 1), (108, 3, 1), (108, 2, 1), (109, 2, 1), (110, 1, 3),
]
EMPLOYEES = [  # emp_id, name, dept, salary, manager_id
    (1, 'Iris', 'exec', 300, None), (2, 'Jon', 'eng', 200, 1), (3, 'Kai', 'eng', 180, 2),
    (4, 'Lea', 'eng', 180, 2), (5, 'Max', 'eng', 150, 3), (6, 'Noa', 'sales', 120, 1),
    (7, 'Oli', 'sales', 110, 6), (8, 'Pia', 'sales', 110, 6), (9, 'Quinn', 'data', 170, 1),
]
LOGINS = [  # user_id, login_date (one row per user per active day)
    (1, '2026-03-01'), (1, '2026-03-02'), (1, '2026-03-03'), (1, '2026-03-05'), (1, '2026-03-06'),
    (2, '2026-03-02'), (2, '2026-03-04'), (2, '2026-03-05'), (2, '2026-03-06'), (2, '2026-03-07'),
    (3, '2026-03-01'), (4, '2026-02-03'), (4, '2026-03-03'), (5, '2026-03-04'),
]
EVENTS = [  # user_id, ts (YYYY-MM-DD HH:MM), event
    (1, '2026-03-01 09:00', 'view'), (1, '2026-03-01 09:10', 'add_to_cart'), (1, '2026-03-01 09:20', 'purchase'),
    (1, '2026-03-01 11:00', 'view'), (2, '2026-03-01 10:00', 'view'), (2, '2026-03-01 10:50', 'view'),
    (2, '2026-03-01 11:05', 'add_to_cart'), (3, '2026-03-01 08:00', 'add_to_cart'), (3, '2026-03-01 08:05', 'view'),
    (4, '2026-03-01 12:00', 'view'), (4, '2026-03-01 12:01', 'purchase'), (5, '2026-03-01 13:00', 'view'),
]
FRIENDS = [  # undirected friendships, stored once with user_a < user_b
    (1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (4, 5), (1, 6),
]
ASSIGNMENTS = [  # user_id, variant
    (1, 'A'), (2, 'B'), (3, 'A'), (4, 'B'), (5, 'A'), (6, 'B'),
]
CONVERSIONS = [(1,), (2,), (4,), (6,)]  # user_id of users who converted
PRICES = [  # product_id, valid_from (inclusive), price -- a slowly changing price history
    (3, '2026-01-01', 40.0), (3, '2026-02-01', 35.0), (3, '2026-02-08', 50.0),
    (1, '2026-01-01', 10.0), (1, '2026-03-01', 12.0),
]

SCHEMA = """
CREATE TABLE users(user_id INTEGER PRIMARY KEY, name TEXT, country TEXT, signup_date TEXT);
CREATE TABLE orders(order_id INTEGER PRIMARY KEY, user_id INTEGER, order_date TEXT, amount REAL, status TEXT);
CREATE TABLE products(product_id INTEGER PRIMARY KEY, category TEXT);
CREATE TABLE order_items(order_id INTEGER, product_id INTEGER, qty INTEGER);
CREATE TABLE employees(emp_id INTEGER PRIMARY KEY, name TEXT, dept TEXT, salary INTEGER, manager_id INTEGER);
CREATE TABLE logins(user_id INTEGER, login_date TEXT);
CREATE TABLE events(user_id INTEGER, ts TEXT, event TEXT);
CREATE TABLE friends(user_a INTEGER, user_b INTEGER);
CREATE TABLE assignments(user_id INTEGER, variant TEXT);
CREATE TABLE conversions(user_id INTEGER);
CREATE TABLE prices(product_id INTEGER, valid_from TEXT, price REAL);
"""
db = sqlite3.connect(':memory:'); db.executescript(SCHEMA)
for table, rows in [('users', USERS), ('orders', ORDERS), ('products', PRODUCTS), ('order_items', ORDER_ITEMS),
                    ('employees', EMPLOYEES), ('logins', LOGINS), ('events', EVENTS), ('friends', FRIENDS),
                    ('assignments', ASSIGNMENTS), ('conversions', CONVERSIONS), ('prices', PRICES)]:
    db.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(rows[0]))})", rows)

checked = 0
def check(number, sql, expected):
    global checked
    got = db.execute(sql).fetchall()
    assert got == expected, (number, got, expected)
    checked += 1

# Problem 144.1: Revenue per country, for countries with more than one completed order
SQL_1 = """
SELECT u.country, COUNT(*) AS n_orders, SUM(o.amount) AS revenue
FROM orders AS o
JOIN users AS u ON u.user_id = o.user_id
WHERE o.status = 'completed'
GROUP BY u.country
HAVING COUNT(*) > 1
ORDER BY revenue DESC;
"""
country = {u[0]: u[2] for u in USERS}
agg = {}
for oid, uid, d, amt, st in ORDERS:
    if st == 'completed':
        n, s = agg.get(country[uid], (0, 0.0)); agg[country[uid]] = (n + 1, s + amt)
expected = sorted([(c, n, s) for c, (n, s) in agg.items() if n > 1], key=lambda r: -r[2])
check(1, SQL_1, expected)

# Problem 144.2: Three ways of counting
SQL_2 = """
SELECT COUNT(*) AS users, COUNT(country) AS with_country, COUNT(DISTINCT country) AS countries
FROM users;
"""
expected = [(len(USERS), sum(u[2] is not None for u in USERS), len({u[2] for u in USERS if u[2] is not None}))]
check(2, SQL_2, expected)

# Problem 144.3: NULL and three-valued logic
SQL_3 = """
SELECT name FROM users
WHERE country <> 'US' OR country IS NULL
ORDER BY user_id;
"""
expected = [(u[1],) for u in USERS if u[2] != 'US']
check(3, SQL_3, expected)

# Problem 144.4: The NOT IN trap
SQL_4 = """
SELECT name FROM employees
WHERE emp_id NOT IN (SELECT manager_id FROM employees)
ORDER BY emp_id;
"""
expected = []
check(4, SQL_4, expected)

# Problem 144.5: Anti-join with NOT EXISTS
SQL_5 = """
SELECT e.name FROM employees AS e
WHERE NOT EXISTS (SELECT 1 FROM employees AS r WHERE r.manager_id = e.emp_id)
ORDER BY e.emp_id;
"""
managers = {e[4] for e in EMPLOYEES if e[4] is not None}
expected = [(e[1],) for e in EMPLOYEES if e[0] not in managers]
check(5, SQL_5, expected)

# Problem 144.6: Users who never ordered (LEFT JOIN anti-join)
SQL_6 = """
SELECT u.name
FROM users AS u
LEFT JOIN orders AS o ON o.user_id = u.user_id
WHERE o.order_id IS NULL
ORDER BY u.user_id;
"""
ordered = {o[1] for o in ORDERS}
expected = [(u[1],) for u in USERS if u[0] not in ordered]
check(6, SQL_6, expected)

# Problem 144.7: Users with at least one completed order (semi-join)
SQL_7 = """
SELECT u.name FROM users AS u
WHERE EXISTS (SELECT 1 FROM orders AS o
              WHERE o.user_id = u.user_id AND o.status = 'completed')
ORDER BY u.user_id;
"""
c = {o[1] for o in ORDERS if o[4] == 'completed'}
expected = [(u[1],) for u in USERS if u[0] in c]
check(7, SQL_7, expected)

# Problem 144.8: The fan-out trap: summing after a one-to-many join
SQL_8 = """
-- Wrong: amount is repeated for every item of the order.
SELECT SUM(o.amount) FROM orders AS o JOIN order_items AS i ON i.order_id = o.order_id
WHERE o.status = 'completed';
"""
items_per_order = {}
for oid, pid, q in ORDER_ITEMS: items_per_order[oid] = items_per_order.get(oid, 0) + 1
expected = [(sum(o[3] * items_per_order.get(o[0], 0) for o in ORDERS if o[4] == 'completed'),)]
assert expected == [(588.0,)]
check(8, SQL_8, expected)

# Problem 144.9: Pivot with conditional aggregation
SQL_9 = """
SELECT u.name,
       SUM(CASE WHEN o.status = 'completed' THEN 1 ELSE 0 END) AS completed,
       SUM(CASE WHEN o.status <> 'completed' THEN 1 ELSE 0 END) AS other,
       COALESCE(SUM(CASE WHEN o.status = 'completed' THEN o.amount END), 0) AS completed_revenue
FROM users AS u LEFT JOIN orders AS o ON o.user_id = u.user_id
GROUP BY u.user_id, u.name
ORDER BY u.user_id;
"""
expected = []
for uid, name, *_ in USERS:
    mine = [o for o in ORDERS if o[1] == uid]
    expected.append((name, sum(o[4] == 'completed' for o in mine), sum(o[4] != 'completed' for o in mine),
                     sum(o[3] for o in mine if o[4] == 'completed') if any(o[4] == 'completed' for o in mine) else 0))
check(9, SQL_9, expected)

# Problem 144.10: Mutual friends with a self-join
SQL_10 = """
WITH f AS (SELECT user_a AS u, user_b AS v FROM friends
           UNION ALL SELECT user_b, user_a FROM friends)
SELECT x.u AS a, y.u AS b, COUNT(*) AS mutual
FROM f AS x JOIN f AS y ON x.v = y.v AND x.u < y.u
GROUP BY x.u, y.u
HAVING COUNT(*) >= 2
ORDER BY mutual DESC, a, b;
"""
adj = {}
for a, b in FRIENDS: adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
res = []
for a in adj:
    for b in adj:
        if a < b:
            m = len(adj[a] & adj[b])
            if m >= 2: res.append((a, b, m))
expected = sorted(res, key=lambda r: (-r[2], r[0], r[1]))
check(10, SQL_10, expected)

# Problem 144.11: Friend recommendations: friends of friends who are not yet friends
SQL_11 = """
WITH f AS (SELECT user_a AS u, user_b AS v FROM friends
           UNION ALL SELECT user_b, user_a FROM friends)
SELECT a.u AS user_id, b.v AS candidate, COUNT(*) AS mutual
FROM f AS a JOIN f AS b ON a.v = b.u
WHERE b.v <> a.u
  AND NOT EXISTS (SELECT 1 FROM f WHERE f.u = a.u AND f.v = b.v)
GROUP BY a.u, b.v
ORDER BY user_id, mutual DESC, candidate;
"""
adj = {}
for a, b in FRIENDS: adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
res = []
for u in adj:
    cnt = {}
    for v in adj[u]:
        for w in adj[v]:
            if w != u and w not in adj[u]: cnt[w] = cnt.get(w, 0) + 1
    res += [(u, w, c) for w, c in cnt.items()]
expected = sorted(res, key=lambda r: (r[0], -r[2], r[1]))
check(11, SQL_11, expected)

# Problem 144.12: Second-highest salary
SQL_12 = """
SELECT (SELECT DISTINCT salary FROM
          (SELECT salary, DENSE_RANK() OVER (ORDER BY salary DESC) AS r FROM employees)
        WHERE r = 2) AS second_highest;
"""
s = sorted({e[3] for e in EMPLOYEES}, reverse=True)
expected = [(s[1] if len(s) > 1 else None,)]
check(12, SQL_12, expected)

# Problem 144.13: Top two salaries per department, with ties
SQL_13 = """
SELECT dept, name, salary FROM (
  SELECT dept, name, salary,
         DENSE_RANK() OVER (PARTITION BY dept ORDER BY salary DESC) AS r
  FROM employees)
WHERE r <= 2
ORDER BY dept, salary DESC, name;
"""
res = []
for d in sorted({e[2] for e in EMPLOYEES}):
    top = sorted({e[3] for e in EMPLOYEES if e[2] == d}, reverse=True)[:2]
    res += sorted([(d, e[1], e[3]) for e in EMPLOYEES if e[2] == d and e[3] in top], key=lambda r: (-r[2], r[1]))
expected = res
check(13, SQL_13, expected)

# Problem 144.14: Running total and share of total
SQL_14 = """
WITH daily AS (SELECT order_date AS day, SUM(amount) AS revenue
               FROM orders WHERE status = 'completed' GROUP BY order_date)
SELECT day, revenue,
       SUM(revenue) OVER (ORDER BY day) AS running,
       ROUND(100.0 * revenue / SUM(revenue) OVER (), 1) AS pct_of_total
FROM daily ORDER BY day;
"""
daily = {}
for o in ORDERS:
    if o[4] == 'completed': daily[o[2]] = daily.get(o[2], 0) + o[3]
tot = sum(daily.values()); run = 0; expected = []
for d in sorted(daily):
    run += daily[d]; expected.append((d, daily[d], run, round(100.0 * daily[d] / tot, 1)))
check(14, SQL_14, expected)

# Problem 144.15: Change from the previous order (LAG)
SQL_15 = """
SELECT user_id, order_id, order_date, amount,
       amount - LAG(amount) OVER (PARTITION BY user_id ORDER BY order_date) AS change,
       julianday(order_date)
         - julianday(LAG(order_date) OVER (PARTITION BY user_id ORDER BY order_date)) AS days_since_prev
FROM orders WHERE status = 'completed'
ORDER BY user_id, order_date;
"""
expected = []
for uid in sorted({o[1] for o in ORDERS}):
    mine = sorted([o for o in ORDERS if o[1] == uid and o[4] == 'completed'], key=lambda o: o[2])
    prev = None
    for o in mine:
        if prev is None: expected.append((uid, o[0], o[2], o[3], None, None))
        else:
            dd = (_dt.date.fromisoformat(o[2]) - _dt.date.fromisoformat(prev[2])).days
            expected.append((uid, o[0], o[2], o[3], o[3] - prev[3], float(dd)))
        prev = o
check(15, SQL_15, expected)

# Problem 144.16: Moving average over the last three orders (frames)
SQL_16 = """
SELECT order_id, amount,
       ROUND(AVG(amount) OVER (ORDER BY order_date, order_id
                               ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS avg_last3
FROM orders WHERE status = 'completed'
ORDER BY order_date, order_id;
"""
c = sorted([o for o in ORDERS if o[4] == 'completed'], key=lambda o: (o[2], o[0]))
expected = []
for i, o in enumerate(c):
    w = [x[3] for x in c[max(0, i - 2):i + 1]]
    expected.append((o[0], o[3], round(sum(w) / len(w), 2)))
check(16, SQL_16, expected)

# Problem 144.17: Median order value
SQL_17 = """
WITH r AS (SELECT amount,
                  ROW_NUMBER() OVER (ORDER BY amount) AS rn,
                  COUNT(*) OVER () AS n
           FROM orders WHERE status = 'completed')
SELECT AVG(amount) AS median FROM r
WHERE rn IN ((n + 1) / 2, (n + 2) / 2);
"""
v = sorted(o[3] for o in ORDERS if o[4] == 'completed'); n = len(v)
expected = [((v[(n - 1) // 2] + v[n // 2]) / 2,)]
check(17, SQL_17, expected)

# Problem 144.18: Deduplicate, keeping the latest row per key
SQL_18 = """
SELECT user_id, order_id, order_date FROM (
  SELECT user_id, order_id, order_date,
         ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY order_date DESC, order_id DESC) AS rn
  FROM orders)
WHERE rn = 1
ORDER BY user_id;
"""
last = {}
for o in ORDERS:
    if o[1] not in last or (o[2], o[0]) > (last[o[1]][2], last[o[1]][0]): last[o[1]] = o
expected = [(u, last[u][0], last[u][2]) for u in sorted(last)]
check(18, SQL_18, expected)

# Problem 144.19: Quartiles of customer spend (NTILE)
SQL_19 = """
WITH spend AS (SELECT user_id, SUM(amount) AS total FROM orders
               WHERE status = 'completed' GROUP BY user_id)
SELECT user_id, total, NTILE(2) OVER (ORDER BY total DESC) AS half
FROM spend ORDER BY total DESC;
"""
sp = {}
for o in ORDERS:
    if o[4] == 'completed': sp[o[1]] = sp.get(o[1], 0) + o[3]
rows = sorted(sp.items(), key=lambda kv: -kv[1]); n = len(rows)
sizes = [n // 2 + (1 if i < n % 2 else 0) for i in range(2)]
expected = []; k = 0
for g, size in enumerate(sizes, 1):
    for _ in range(size): expected.append((rows[k][0], rows[k][1], g)); k += 1
check(19, SQL_19, expected)

# Problem 144.20: Daily and monthly active users
SQL_20 = """
SELECT substr(login_date, 1, 7) AS month,
       COUNT(DISTINCT user_id) AS mau,
       ROUND(1.0 * COUNT(*) / COUNT(DISTINCT login_date), 2) AS avg_dau
FROM logins GROUP BY month ORDER BY month;
"""
mon = {}
for u, d in LOGINS: mon.setdefault(d[:7], []).append((u, d))
expected = [(m, len({u for u, _ in r}), round(len(r) / len({d for _, d in r}), 2)) for m, r in sorted(mon.items())]
check(20, SQL_20, expected)

# Problem 144.21: Longest streak of consecutive active days (gaps and islands)
SQL_21 = """
WITH r AS (
  SELECT user_id, login_date,
         julianday(login_date) - ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY login_date) AS grp
  FROM logins),
islands AS (
  SELECT user_id, MIN(login_date) AS start, MAX(login_date) AS finish, COUNT(*) AS days
  FROM r GROUP BY user_id, grp)
SELECT user_id, MAX(days) AS longest_streak FROM islands
GROUP BY user_id ORDER BY user_id;
"""
by = {}
for u, d in LOGINS: by.setdefault(u, []).append(_dt.date.fromisoformat(d))
expected = []
for u in sorted(by):
    ds = sorted(set(by[u])); best = cur = 1
    for a, b in zip(ds, ds[1:]):
        cur = cur + 1 if (b - a).days == 1 else 1; best = max(best, cur)
    expected.append((u, best))
check(21, SQL_21, expected)

# Problem 144.22: Sessionisation: a new session after 30 minutes of inactivity
SQL_22 = """
WITH g AS (
  SELECT user_id, ts, event,
         CASE WHEN LAG(ts) OVER w IS NULL
                OR (julianday(ts) - julianday(LAG(ts) OVER w)) * 1440 > 30
              THEN 1 ELSE 0 END AS is_start
  FROM events WINDOW w AS (PARTITION BY user_id ORDER BY ts)),
s AS (SELECT *, SUM(is_start) OVER (PARTITION BY user_id ORDER BY ts) AS session_no FROM g)
SELECT user_id, COUNT(DISTINCT session_no) AS sessions,
       MAX(session_no) AS check_max
FROM s GROUP BY user_id ORDER BY user_id;
"""
by = {}
for u, ts, e in EVENTS: by.setdefault(u, []).append(_dt.datetime.strptime(ts, '%Y-%m-%d %H:%M'))
expected = []
for u in sorted(by):
    t = sorted(by[u]); n = 1
    for a, b in zip(t, t[1:]):
        if (b - a).total_seconds() / 60 > 30: n += 1
    expected.append((u, n, n))
check(22, SQL_22, expected)

# Problem 144.23: An ordered funnel
SQL_23 = """
WITH views AS (
    SELECT user_id, MIN(ts) AS view_time
    FROM events WHERE event = 'view'
    GROUP BY user_id
), carts AS (
    SELECT v.user_id, MIN(e.ts) AS cart_time
    FROM views AS v JOIN events AS e
      ON e.user_id = v.user_id AND e.ts > v.view_time
     AND e.event = 'add_to_cart'
    GROUP BY v.user_id
), purchases AS (
    SELECT c.user_id
    FROM carts AS c JOIN events AS e
      ON e.user_id = c.user_id AND e.ts > c.cart_time
     AND e.event = 'purchase'
    GROUP BY c.user_id
)
SELECT (SELECT COUNT(*) FROM views) AS viewed,
       (SELECT COUNT(*) FROM carts) AS carted_after_view,
       (SELECT COUNT(*) FROM purchases) AS bought_after_cart;
"""
from itertools import product

def funnel_reference(events):
    by_user = {user: [] for user, _, _ in events}
    for user, timestamp, event in events:
        by_user[user].append((timestamp, event))
    viewed = carted = purchased = 0
    for history in by_user.values():
        views = [t for t, e in history if e == 'view']
        carts = [t for t, e in history if e == 'add_to_cart']
        purchases = [t for t, e in history if e == 'purchase']
        viewed += bool(views)
        carted += any(v < c for v, c in product(views, carts))
        purchased += any(v < c < b for v, c, b in product(views, carts, purchases))
    return [(viewed, carted, purchased)]

check(23, SQL_23, funnel_reference(EVENTS))
db_events = [(3, '2026-03-01 08:15', 'add_to_cart'),
             (3, '2026-03-01 08:20', 'purchase')]
db.execute("SAVEPOINT funnel_test")
try:
    db.executemany("INSERT INTO events VALUES (?, ?, ?)", db_events)
    assert db.execute(SQL_23).fetchall() == funnel_reference(EVENTS + db_events) == [(5, 3, 2)]
finally:
    db.execute("ROLLBACK TO funnel_test")
    db.execute("RELEASE funnel_test")

# Problem 144.24: Cohort retention
SQL_24 = """
WITH RECURSIVE
months(month) AS (
    SELECT '2026-01-01'
    UNION ALL
    SELECT date(month, '+1 month') FROM months WHERE month < '2026-03-01'
), cohort AS (
    SELECT user_id, date(signup_date, 'start of month') AS cohort
    FROM users
), sizes AS (
    SELECT cohort, COUNT(*) AS cohort_size FROM cohort GROUP BY cohort
), active AS (
    SELECT c.cohort, date(l.login_date, 'start of month') AS month,
           COUNT(DISTINCT l.user_id) AS active_users
    FROM logins AS l JOIN cohort AS c ON c.user_id = l.user_id
    GROUP BY c.cohort, date(l.login_date, 'start of month')
)
SELECT s.cohort, m.month, COALESCE(a.active_users, 0) AS active_users,
       s.cohort_size, 1.0 * COALESCE(a.active_users, 0) / s.cohort_size AS retention
FROM sizes AS s CROSS JOIN months AS m
LEFT JOIN active AS a ON a.cohort = s.cohort AND a.month = m.month
WHERE m.month >= s.cohort
ORDER BY s.cohort, m.month;
"""
months = ['2026-01-01', '2026-02-01', '2026-03-01']
cohorts = {month: {user[0] for user in USERS if user[3][:7] == month[:7]}
           for month in months}
expected = []
for cohort_month, members in cohorts.items():
    for month in months:
        if members and month >= cohort_month:
            active_members = {user for user, day in LOGINS
                              if user in members and day[:7] == month[:7]}
            count = len(active_members)
            expected.append((cohort_month, month, count, len(members), count / len(members)))
check(24, SQL_24, expected)
assert expected[-1] == ('2026-03-01', '2026-03-01', 0, 1, 0.0)

# Problem 144.25: Users who bought books but never games
SQL_25 = """
SELECT u.name FROM users AS u
WHERE EXISTS (SELECT 1 FROM orders o JOIN order_items i ON i.order_id = o.order_id
              JOIN products p ON p.product_id = i.product_id
              WHERE o.user_id = u.user_id AND o.status = 'completed' AND p.category = 'books')
  AND NOT EXISTS (SELECT 1 FROM orders o JOIN order_items i ON i.order_id = o.order_id
              JOIN products p ON p.product_id = i.product_id
              WHERE o.user_id = u.user_id AND o.status = 'completed' AND p.category = 'games')
ORDER BY u.user_id;
"""
cat = dict(PRODUCTS)
bought = {}
for oid, uid, d, amt, st in ORDERS:
    if st == 'completed':
        for o2, pid, q in ORDER_ITEMS:
            if o2 == oid: bought.setdefault(uid, set()).add(cat[pid])
expected = [(u[1],) for u in USERS if 'books' in bought.get(u[0], set()) and 'games' not in bought.get(u[0], set())]
check(25, SQL_25, expected)

# Problem 144.26: Customers who spend more than the average customer
SQL_26 = """
WITH spend AS (SELECT user_id, SUM(amount) AS total FROM orders
               WHERE status = 'completed' GROUP BY user_id)
SELECT user_id, total FROM spend
WHERE total > (SELECT AVG(total) FROM spend)
ORDER BY total DESC;
"""
sp = {}
for o in ORDERS:
    if o[4] == 'completed': sp[o[1]] = sp.get(o[1], 0) + o[3]
avg = sum(sp.values()) / len(sp)
expected = sorted([(u, t) for u, t in sp.items() if t > avg], key=lambda r: -r[1])
check(26, SQL_26, expected)

# Problem 144.27: A/B test conversion by variant
SQL_27 = """
SELECT a.variant, COUNT(*) AS users, COUNT(c.user_id) AS converted,
       ROUND(1.0 * COUNT(c.user_id) / COUNT(*), 3) AS rate
FROM assignments AS a LEFT JOIN conversions AS c ON c.user_id = a.user_id
GROUP BY a.variant ORDER BY a.variant;
"""
conv = {c[0] for c in CONVERSIONS}
agg = {}
for u, v in ASSIGNMENTS:
    n, k = agg.get(v, (0, 0)); agg[v] = (n + 1, k + (u in conv))
expected = [(v, n, k, round(k / n, 3)) for v, (n, k) in sorted(agg.items())]
check(27, SQL_27, expected)

# Problem 144.28: Point-in-time join: the price in force when the order was placed
SQL_28 = """
WITH lines AS (
  SELECT o.order_id, o.order_date, i.product_id
  FROM orders o JOIN order_items i ON i.order_id = o.order_id
  WHERE i.product_id IN (1, 3)),
cands AS (
  SELECT l.order_id, l.product_id, p.price,
         ROW_NUMBER() OVER (PARTITION BY l.order_id, l.product_id ORDER BY p.valid_from DESC) AS rn
  FROM lines l JOIN prices p
    ON p.product_id = l.product_id AND p.valid_from <= l.order_date)
SELECT order_id, product_id, price FROM cands WHERE rn = 1
ORDER BY order_id, product_id;
"""
res = []
for oid, uid, d, amt, st in ORDERS:
    for o2, pid, q in ORDER_ITEMS:
        if o2 == oid and pid in (1, 3):
            hist = [p for p in PRICES if p[0] == pid and p[1] <= d]
            if hist: res.append((oid, pid, max(hist, key=lambda p: p[1])[2]))
expected = sorted(res)
check(28, SQL_28, expected)

# Problem 144.29: All reports under a manager (recursive CTE)
SQL_29 = """
WITH RECURSIVE chain(emp_id, name, depth) AS (
  SELECT emp_id, name, 0 FROM employees WHERE name = 'Jon'
  UNION ALL
  SELECT e.emp_id, e.name, c.depth + 1
  FROM employees AS e JOIN chain AS c ON e.manager_id = c.emp_id)
SELECT name, depth FROM chain WHERE depth > 0 ORDER BY depth, name;
"""
kids = {}
for e in EMPLOYEES: kids.setdefault(e[4], []).append(e)
name = {e[0]: e[1] for e in EMPLOYEES}
start = [e for e in EMPLOYEES if e[1] == 'Jon'][0][0]
out, frontier, depth = [], [start], 0
while frontier:
    depth += 1; nxt = []
    for m in frontier:
        for e in kids.get(m, []): out.append((e[1], depth)); nxt.append(e[0])
    frontier = nxt
expected = sorted(out, key=lambda r: (r[1], r[0]))
check(29, SQL_29, expected)

# Problem 144.30: Filling missing days with a date spine
SQL_30 = """
WITH RECURSIVE days(day) AS (
  SELECT '2026-02-01'
  UNION ALL
  SELECT date(day, '+1 day') FROM days WHERE day < '2026-02-07')
SELECT d.day, COALESCE(SUM(o.amount), 0) AS revenue
FROM days AS d LEFT JOIN orders AS o
  ON o.order_date = d.day AND o.status = 'completed'
GROUP BY d.day ORDER BY d.day;
"""
expected = []
for k in range(7):
    d = (_dt.date(2026, 2, 1) + _dt.timedelta(days=k)).isoformat()
    expected.append((d, sum(o[3] for o in ORDERS if o[2] == d and o[4] == 'completed') or 0))
check(30, SQL_30, expected)

# The correct form of the fan-out problem (Problem 144.8).
right = db.execute("""WITH items AS (SELECT order_id, SUM(qty) AS units FROM order_items GROUP BY order_id)
SELECT SUM(o.amount), SUM(i.units) FROM orders o JOIN items i ON i.order_id = o.order_id
WHERE o.status = 'completed'""").fetchall()
assert right == [(sum(o[3] for o in ORDERS if o[4] == 'completed'),
                  sum(q for oid, pid, q in ORDER_ITEMS if oid in {o[0] for o in ORDERS if o[4] == 'completed'}))] == [(404.0, 14)]

# Index and query plan.
plan = lambda q: ' | '.join(r[-1] for r in db.execute('EXPLAIN QUERY PLAN ' + q))
q = 'SELECT * FROM orders WHERE user_id = 1 ORDER BY order_date'
before = plan(q)
db.execute('CREATE INDEX idx_orders_user_date ON orders(user_id, order_date)')
after = plan(q)
assert 'SCAN' in before and 'TEMP B-TREE' in before
assert 'SEARCH' in after and 'idx_orders_user_date' in after and 'TEMP B-TREE' not in after
assert 'SCAN' in plan("SELECT * FROM orders WHERE substr(order_date, 1, 7) = '2026-02'")
print("queries checked:", checked)
print("plan before:", before)
print("plan after: ", after)
```

## Interview questions with model answers

**"What is the difference between WHERE and HAVING?"** WHERE filters rows before grouping and cannot use aggregates; HAVING filters groups after aggregation and can. A condition that does not involve an aggregate belongs in WHERE, where it also reduces the work of grouping.

**"Why does my LEFT JOIN behave like an inner join?"** A condition on the right table in the WHERE clause removes the rows where the right side is NULL, that is, the unmatched rows the LEFT JOIN was supposed to keep. Move the condition into the ON clause.

**"ROW_NUMBER, RANK or DENSE_RANK for top-N per group?"** It depends on how ties should count. ROW_NUMBER returns exactly N rows per group and breaks ties arbitrarily unless a tiebreaker is added; RANK returns all tied rows and leaves gaps; DENSE_RANK returns all rows with the N highest distinct values. Ask which the business wants.

**"How do you compute retention?"** Assign each user to a cohort (signup period), count distinct active users per cohort and later period, and divide by the cohort size computed from the cohort table, so that users who never return stay in the denominator.

**"How do you find consecutive-day streaks?"** Number each user's distinct active days in order and subtract the number from the date; rows of one streak share the difference. Group by it and count.

**"Your query double counts revenue. Where do you look?"** At a join from the table with the measure to a table with several rows per key (order to items, user to sessions). Aggregate each side to the join grain before joining, or join to a deduplicated key set.

**"How would you make this query fast?"** Read the plan, find the full scans and sorts on large tables, and add an index matching the filter and sort columns in leftmost-prefix order; avoid functions on indexed columns; in a warehouse, filter on the partition column and watch for skewed join keys.

## Hard interview questions with worked answers

**Q1 (label construction). "Write the SQL that builds a training set for predicting whether a user purchases within seven days of a session, with features computed only from data available at the session start."** Start from sessions (one row per session with `user_id` and `start_ts`). The label is an EXISTS over purchases with `ts > start_ts AND ts <= start_ts + 7 days`. Features are aggregates over events with `ts < start_ts` (and, for windowed features, `ts >= start_ts - 30 days`), joined per session, never over all events of the user, which would include the future. Sessions whose seven-day window extends beyond the end of the data must be dropped or labelled as censored, because a missing purchase may not have happened yet. Finally, split train and test by time, not at random, so that the model is evaluated on the future (Chapter 72).

**Q2 (experiment metric). "Revenue per user went up 5 percent in the treatment group, but revenue per paying user went down. Is that a contradiction, and how would you write the queries?"** It is not: the treatment can convert more low-spending users into payers, raising the share of payers (and revenue per user) while lowering the mean among payers. Revenue per user divides total revenue by all assigned users (a LEFT JOIN from assignments, with zero for non-payers); revenue per paying user divides by payers only and compares different populations across arms, so it is not a randomised comparison. Report both, but base decisions on per-assigned-user metrics.

**Q3 (median by group without percentile functions). "Compute the median order value per country in a database without PERCENTILE_CONT."** Within each country, number orders by amount and count them with window functions partitioned by country, then average the rows whose number is $\lfloor (n+1)/2\rfloor$ or $\lfloor (n+2)/2\rfloor$, grouped by country: the method of Problem 144.17 with PARTITION BY.

**Q4 (write skew). "Two moderators each check that at least one other moderator is on duty and then sign off, at the same time. Both succeed and nobody is on duty. Your database runs snapshot isolation. What happened and how do you fix it?"** Each transaction read a snapshot in which the other moderator was on duty, and each updated a different row, so no write–write conflict was detected: write skew. Fix it by running the transaction at serializable isolation, by locking the rows that the check reads (`SELECT ... FOR UPDATE` on all on-duty moderators), or by materialising the invariant in one row that both transactions must update (a counter of on-duty moderators with a check constraint), which turns the conflict into a detectable write–write conflict.

**Q5 (the COUNT bug). "A colleague rewrote a slow correlated subquery, `WHERE d.target = (SELECT COUNT(*) FROM emp e WHERE e.d = d.d)`, as a join with `SELECT d, COUNT(*) FROM emp GROUP BY d`, and some departments disappeared from the result. Which ones, and why?"** The departments with no employees. In the correlated form, COUNT over no rows is 0, so a department with target 0 and no employees qualifies; in the rewrite, a department with no employees has no row in the grouped table and the inner join removes it. Use a LEFT JOIN and `COALESCE(c, 0)`. The general lesson, first published by Ganski and Wong (1987) about a rewrite proposed by Kim (1982), is that COUNT of an empty set is 0 while a join with an empty set is empty, so any per-entity aggregate joined back to its entities needs an outer join.

**Q6 (LAST_VALUE). "`LAST_VALUE(price) OVER (PARTITION BY product ORDER BY day)` was meant to attach each product's latest price to every row, but it returns each row's own price. Why?"** With ORDER BY and no frame clause, the frame is RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW, so the last row of the frame is the current row (or its last peer). Specify `ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING`, or use `FIRST_VALUE(price) OVER (PARTITION BY product ORDER BY day DESC)`. If several rows share the last day, add a tiebreaker, or the result is nondeterministic.

## Exercises

**Exercise 144.1.** Write a query returning, for each user, the number of distinct product categories they bought in completed orders, including users with none.

*Solution.* `SELECT u.user_id, COUNT(DISTINCT p.category) FROM users u LEFT JOIN orders o ON o.user_id = u.user_id AND o.status = 'completed' LEFT JOIN order_items i ON i.order_id = o.order_id LEFT JOIN products p ON p.product_id = i.product_id GROUP BY u.user_id`. The status condition is in the ON clause so that users without completed orders are kept, and COUNT(DISTINCT) ignores the NULL category of their row, giving 0.

**Exercise 144.2.** Explain the result of `SELECT AVG(country IS NULL) FROM users` in SQLite and give a portable equivalent.

*Solution.* In SQLite a boolean is the integer 0 or 1, so the average is the fraction of users with a missing country, 1/6. Portable SQL: `AVG(CASE WHEN country IS NULL THEN 1.0 ELSE 0.0 END)`.

**Exercise 144.3.** Rewrite the second-highest salary query without window functions, and say what it returns when all employees earn the same.

*Solution.* `SELECT MAX(salary) FROM employees WHERE salary < (SELECT MAX(salary) FROM employees)`. With a single distinct salary, no row satisfies the condition and MAX over an empty set is NULL, which is the conventional expected answer.

**Exercise 144.4.** A daily revenue table has rows only for days with orders. Write a seven-day moving average that treats missing days as zero.

*Solution.* Build a date spine with a recursive CTE or a calendar table (Problem 144.30), LEFT JOIN revenue to it with COALESCE to zero, then `AVG(revenue) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)`. Without the spine, ROWS would average the last seven days that had orders, which may span weeks.

**Exercise 144.5.** Why is `COUNT(*)` after a LEFT JOIN from users to orders wrong for "orders per user", and what is right?

*Solution.* A user without orders still produces one row (with NULL order columns), so COUNT(*) gives 1. COUNT(o.order_id) counts only matched rows and gives 0.

**Exercise 144.6.** Write a query for the share of each user's completed revenue coming from their largest order.

*Solution.* `SELECT user_id, MAX(amount) / SUM(amount) FROM orders WHERE status = 'completed' GROUP BY user_id`. Ana's largest order is 99 of 174, about 0.57. A window version (`MAX(amount) OVER (PARTITION BY user_id)`) is needed only when per-order rows must be kept.

**Exercise 144.7.** In the gaps-and-islands method, why is the difference between the date and the row number constant within a streak, and what goes wrong if a user has two logins on the same day?

*Solution.* Within a streak, each next row is one day later and has a row number one higher, so the difference is unchanged; a gap of $g>1$ days increases the difference by $g-1$, starting a new group. With a duplicate day, the row number increases while the date does not, so the difference decreases by one and the streak is split; deduplicate to one row per user and day first.

**Exercise 144.8.** An interviewer asks for "the top three products by revenue in each category" where revenue is `qty` times the price in force at the order date. Outline the query.

*Solution.* Join order lines of completed orders to the price history as of the order date (Problem 144.28), compute line revenue, aggregate to (category, product), rank with DENSE_RANK (or ROW_NUMBER, depending on the tie rule) partitioned by category ordered by revenue descending, and keep ranks up to three in an outer query.

**Exercise 144.9.** Table `a` has key values with multiplicities 3, 1, 0 for keys x, y, z, and table `b` has multiplicities 2, 0, 4. How many rows do the inner join and the LEFT JOIN from `a` to `b` on the key return? By what factor does `SUM(a.amount)` after the inner join overstate the sum over `a` if every row of `a` has amount 10?

*Solution.* Inner: $3\cdot2+1\cdot0+0\cdot4=6$. Left: $3\cdot2+1\cdot1+0=7$. After the inner join the sum is $6\times10=60$, against $40$ over `a`, but the factor is not uniform: the three x rows are each counted twice and the y row is lost, so the correct comparison is per key, which is why the sum must be computed before the join.

**Exercise 144.10.** Give the PERCENTILE_CONT and PERCENTILE_DISC values of the 0.25 quantile of 10, 20, 30, 40, 50.

*Solution.* CONT: position $h=4\times0.25=1$, so the value is exactly the second, 20. DISC: the smallest value whose cumulative share is at least 0.25; the shares are 0.2, 0.4, …, so it is 20 as well. For 10, 20, 30, 40 they differ: CONT at $h=0.75$ gives $10+0.75\times10=17.5$, DISC gives 20.

## Fundamentals and follow-up

### SQL nulls and joins

**Fundamentals.** A left join yields three user rows, with purchase amounts 10, null and 20. What are `COUNT(*)` and `COUNT(amount)`?

**Follow-up.** You want one row per user, with the number of completed purchases in the last week, including users with none. What goes wrong if the purchase filters are placed in `WHERE` after a left join?

### Worked solutions

**Fundamentals.** The first counts all three rows. The second counts two because it ignores rows where the amount column is null.

**Follow-up.** The null-extended rows for users without matching purchases fail the purchase filters and disappear. Place the filters in the join condition or prefilter the purchase table before joining. Count a non-null purchase identifier at user grain so a user with no matching purchases receives zero.

## Further reading

Markus Winand's *SQL Performance Explained* (2012) and his site *Use The Index, Luke* explain indexes and plans precisely and briefly. Joe Celko's *SQL for Smarties* (5th edition, 2014) collects hard query patterns, including several forms of gaps and islands. The PostgreSQL documentation chapters on window functions and on transaction isolation are clear and authoritative; Hal Berenson et al., "A critique of ANSI SQL isolation levels" (SIGMOD 1995), defines snapshot isolation and write skew. C. J. Date, *SQL and Relational Theory* (3rd edition, 2015), explains bag semantics and NULL precisely; Won Kim, "On optimizing an SQL-like nested query" (ACM TODS, 1982), and Richard Ganski and Harry Wong, "Optimization of nested SQL queries revisited" (SIGMOD 1987), describe decorrelation and the COUNT bug; Albert Atserias, Martin Grohe and Dániel Marx, "Size bounds and query plans for relational joins" (FOCS 2008), prove the join-size bound; Atul Adya's MIT thesis (1999) redefines isolation levels by dependency cycles. Ralph Kimball and Margy Ross, *The Data Warehouse Toolkit* (3rd edition, 2013), is the reference for star schemas and slowly changing dimensions. Chapter 65 covers the conceptual material and data engineering around SQL.
