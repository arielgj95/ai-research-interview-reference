# SQL and data engineering for machine-learning interviews

You want one training row for every prediction a system made last week. The events table has several rows per user, some outcomes are still missing, and a feature was corrected after the prediction. A join can run successfully and still give you the wrong training set. Start by saying what one output row represents, which inputs can match it, and which versions were visible at prediction time.

## Relational contracts, joins and missing values

Consider `users(user_id, signup_day)`, `events(event_id, user_id, event_day, ingested_day, kind)` and `scores(user_id, score)`. Primary keys are promises about uniqueness; foreign keys constrain references; neither promises that every user has an event or a score. SQL normally has bag semantics: duplicate rows survive unless explicitly removed. If a user has three impressions and two purchases, joining those two event tables by user creates six rows. Summing purchase value after that join counts each purchase three times. `DISTINCT` is not a general repair: it can also collapse two legitimate equal-valued purchases. Aggregate to the intended grain before joining, or use `EXISTS` when the question is whether an event exists.

For a left join, the right table supplies a row of nulls when no match exists. Putting `e.kind = 'click'` in `WHERE` subsequently removes those rows; putting it in the join's `ON` clause preserves users with zero clicks. `COUNT(*)` then counts the preserved row, while `COUNT(e.event_id)` counts only matching non-null event identifiers. `COUNT(DISTINCT user_id)` answers a third question. SQL comparisons with null generally yield unknown, so `x = NULL` does not test missingness: use `IS NULL`. `NOT IN` is particularly dangerous if its subquery can contain null; `NOT EXISTS` with an explicit equality predicate is often the clearer anti-join.

**Worked example.** User 1 has two clicks, user 2 has only a view, and user 3 has no events. A correct zero-inclusive click count returns `(1,2), (2,0), (3,0)`. Its denominator is three users. Averaging only the two event-bearing users instead estimates a different quantity. Before calling an absent count zero, ask whether telemetry was functioning; an unavailable observation and a measured zero are different states.

```sql
SELECT u.user_id, COUNT(e.event_id) AS clicks
FROM users AS u
LEFT JOIN events AS e
  ON e.user_id = u.user_id AND e.kind = 'click'
GROUP BY u.user_id
ORDER BY u.user_id;
```

For large monetary totals use an exact decimal type with a specified scale, or integer minor units if the currency contract permits it. Binary floating point is useful for model tensors but does not represent every decimal amount exactly. UTC timestamps should have a documented precision; convert user-local calendar boundaries explicitly, including daylight-saving changes. An integer day in this chapter is a synthetic UTC day, not a recommendation to discard production timestamps.

## Three-valued logic, and why `NOT IN` returns nothing

SQL comparisons with `NULL` evaluate to a third truth value, UNKNOWN, and the connectives follow Kleene's strong three-valued logic: `AND` is the minimum and `OR` the maximum under the order FALSE < UNKNOWN < TRUE, and `NOT` swaps TRUE and FALSE and leaves UNKNOWN fixed. Two rules turn this into query behaviour. `WHERE` and `HAVING` keep a row or group only when the predicate is TRUE. A join predicate in `ON` considers a pair of rows a match only when it evaluates to TRUE. An outer join can still retain an unmatched row, filling unavailable columns with nulls. A `CHECK` constraint rejects a row only when its predicate evaluates to FALSE, so UNKNOWN passes. The asymmetry is deliberate and is the source of most `NULL` bugs.

**The `NOT IN` proof.** `x NOT IN (v_1, ..., v_k)` is defined as `x <> v_1 AND ... AND x <> v_k`. If some $v_j$ is `NULL`, the conjunct `x <> NULL` is UNKNOWN, so the conjunction is at most UNKNOWN for every $x$: it is FALSE when $x$ equals some non-null $v_i$ and UNKNOWN otherwise, never TRUE. A `WHERE id NOT IN (subquery)` therefore returns no rows as soon as the subquery yields one `NULL`, whatever the other values are. `NOT EXISTS` with an equality predicate tests existence of a matching row, which is TRUE or FALSE, and gives the intended anti-join. **Aggregates.** `COUNT(*)` counts rows, `COUNT(x)` counts non-null values, and `SUM`, `AVG`, `MIN` and `MAX` ignore nulls, so `AVG(x)` divides by `COUNT(x)`, not by the number of rows; an average over a column with missing values is an average over the observed subpopulation, which is the denominator question of the previous section in another form. `GROUP BY` and `DISTINCT` treat all nulls as one group although `NULL = NULL` is UNKNOWN; the standard defines grouping by "not distinct", which `IS NOT DISTINCT FROM` exposes as a predicate.

```python
# Laboratory: three-valued logic as SQLite evaluates it, and the NOT IN trap.
import sqlite3
tv_db = sqlite3.connect(":memory:")
vals = {"TRUE": "1", "FALSE": "0", "UNKNOWN": "NULL"}
name = {1: "TRUE", 0: "FALSE", None: "UNKNOWN"}
for op in ("AND", "OR"):
    rows = [[name[tv_db.execute(f"SELECT ({vals[a]}) {op} ({vals[b]})").fetchone()[0]] for b in vals] for a in vals]
    print(op, "table (rows/cols TRUE, FALSE, UNKNOWN):", rows)
print("NOT UNKNOWN =", name[tv_db.execute("SELECT NOT NULL").fetchone()[0]], "| NULL = NULL is", name[tv_db.execute("SELECT NULL = NULL").fetchone()[0]],
      "| NULL IS NULL is", name[tv_db.execute("SELECT NULL IS NULL").fetchone()[0]])
tv_db.executescript("""
CREATE TABLE users(id INTEGER); INSERT INTO users VALUES (1),(2),(3);
CREATE TABLE banned(user_id INTEGER); INSERT INTO banned VALUES (2),(NULL);
CREATE TABLE t(x REAL); INSERT INTO t VALUES (1),(3),(NULL);
""")
not_in = tv_db.execute("SELECT id FROM users WHERE id NOT IN (SELECT user_id FROM banned)").fetchall()
not_exists = tv_db.execute("SELECT id FROM users u WHERE NOT EXISTS (SELECT 1 FROM banned b WHERE b.user_id = u.id)").fetchall()
print("NOT IN with a NULL in the list:", not_in, "| NOT EXISTS:", not_exists)
assert not_in == [] and not_exists == [(1,), (3,)]
print("COUNT(*), COUNT(x), AVG(x), SUM(x)/COUNT(*):", tv_db.execute("SELECT COUNT(*), COUNT(x), AVG(x), SUM(x) * 1.0 / COUNT(*) FROM t").fetchone())
```

SQLite reproduces the Kleene tables (for example, TRUE `AND` UNKNOWN is UNKNOWN and FALSE `AND` UNKNOWN is FALSE). With a banned list `(2, NULL)`, `NOT IN` returned no users and `NOT EXISTS` returned users 1 and 3. On the values `(1, 3, NULL)`, `COUNT(*)` is 3, `COUNT(x)` is 2, `AVG(x)` is 2.0, and the sum divided by all rows is 1.33.

### Practice with a missing value in an outer join

A left table contains customer 7. A right table has a row for customer 7 with an unknown purchase amount. Join on matching customer ID and amount greater than zero. The amount comparison evaluates to UNKNOWN, so the two rows do not match. A left outer join still returns customer 7 with null values for the right-side columns. Now join on customer ID and move the amount comparison to WHERE. The join finds the row, but WHERE removes it because the comparison does not evaluate to TRUE. Customer 7 disappears from the result. Place the predicate in ON if the requirement is to retain customers without a qualifying purchase.

### Filter retrieval candidates without multiplying rows

A retrieval system starts with one row per item. It should mark an item eligible if at least one of its metadata rows says it is public. Item 1 has two public tags. Item 2 has one tag with unknown visibility. Item 3 has no tags. A join to public tags produces two copies of item 1, which could give it two slots in a top-$`k`$ query. The predicate `EXISTS` asks whether any qualifying row exists for the item and therefore never adds copies.

If all candidates must be retained for diagnostics, compute that predicate as a column. Item 1 gets true. Items 2 and 3 get false because neither has a row for which the visibility predicate is true. Add a separate metadata-status column if a product needs to distinguish unknown visibility from absent metadata. Applying `NOT EXISTS` with ordinary equality to a nullable left-hand key retains that row because equality never finds a match for the null key. If unknown item keys are ineligible, require a non-null left key explicitly. [PostgreSQL subquery expressions](https://www.postgresql.org/docs/18/functions-subquery.html).

```python
import sqlite3

with sqlite3.connect(":memory:") as metadata_db:
    metadata_db.executescript("""
        CREATE TABLE candidate(id INTEGER);
        CREATE TABLE tag(item_id INTEGER, visibility TEXT);
        INSERT INTO candidate VALUES (1), (2), (3), (NULL);
        INSERT INTO tag VALUES (1, 'public'), (1, 'public'), (2, NULL), (NULL, 'public');
    """)
    direct_join = metadata_db.execute("""
        SELECT c.id FROM candidate AS c JOIN tag AS t
          ON t.item_id = c.id AND t.visibility = 'public'
    """).fetchall()
    eligibility = metadata_db.execute("""
        SELECT c.id, EXISTS (
            SELECT 1 FROM tag AS t WHERE t.item_id = c.id AND t.visibility = 'public'
        ) FROM candidate AS c ORDER BY c.id
    """).fetchall()
    anti_join = metadata_db.execute("""
        SELECT c.id FROM candidate AS c WHERE c.id IS NOT NULL AND NOT EXISTS (
            SELECT 1 FROM tag AS t WHERE t.item_id = c.id AND t.visibility = 'public'
        ) ORDER BY c.id
    """).fetchall()
metadata_db.close()
assert direct_join == [(1,), (1,)]
assert eligibility == [(None, 0), (1, 1), (2, 0), (3, 0)]
assert anti_join == [(2,), (3,)]
```

## Aggregation, windows and cohort denominators

`GROUP BY` reduces rows; a window function annotates them. To select the most recent event per user, compute `ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY event_day DESC, event_id DESC)` inside a common table expression and filter `rn = 1` outside it. The second ordering key resolves ties deterministically; it does not establish causal ordering unless the source contract says it does. `RANK` preserves ties and can therefore return more than one row at rank one.

For a running total, specify `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` if the intended unit is the ordered row. A default frame with peers can include several equal-timestamp rows at once. For a seven-calendar-day metric on sparse daily events, first aggregate per day and construct the calendar, or use a supported time-range frame. Seven preceding rows are not necessarily seven days. Distinct users in overlapping windows cannot in general be added: one user can appear in several windows.

**Worked retention query.** Define day-one retention as any event exactly one day after signup, and restrict the denominator to users whose entire day-one window is observable. If the snapshot is taken at the beginning of day 6, signups on day 4 are mature and signups on day 5 are not. A user contributes once, irrespective of the number of events. The laboratory contains users signing up on days 1, 1, 2 and 5; only the first three are mature. Two return on their next day, so retention is $2/3$. Including the last user yields $1/2$, a censoring error rather than evidence of worsening retention.

```sql
WITH mature AS (
  SELECT user_id, signup_day FROM users WHERE signup_day + 2 <= :snapshot
)
SELECT AVG(CASE WHEN EXISTS (
  SELECT 1 FROM events AS e
  WHERE e.user_id = m.user_id
    AND e.event_day = m.signup_day + 1
    AND e.ingested_day < :snapshot
) THEN 1.0 ELSE 0.0 END) AS day_one_retention
FROM mature AS m;
```

The use of `ingested_day` makes this an as-observed snapshot. A later restatement with backfilled events is a different metric version. In an experiment, start from randomized assignments and left join outcomes: conditioning the denominator on exposure, purchase or a non-missing model score can select on treatment. Aggregate to the randomization unit before computing uncertainty (Chapter 4). Deduplicate assignment retries by a stable assignment identifier and investigate users assigned to multiple arms; choosing the last arm silently changes the experiment.

## Standard query patterns and their invariants

Interview queries recur in a few shapes, and each has an invariant that makes it correct. **Top-$`k`$ per group**: number the rows within each group in the desired order with `ROW_NUMBER()` and filter the number; the invariant is a total order within the group, so add a tie-breaking key, or use `RANK()` deliberately if ties should all be returned. **Sessionization**: a session boundary is an event whose gap from the previous event of the same user exceeds a threshold; mark boundaries with `LAG`, then a running `SUM` of the boundary flags numbers the sessions. The invariant is that a running sum of indicators is constant exactly within a session. **Gaps and islands**: for consecutive integer days, `day - ROW_NUMBER()` within a user is constant exactly on a run of consecutive days, because both increase by one per row inside a run and the difference jumps at every gap; grouping by that difference gives the islands. **Medians and percentiles** without a built-in function: number the rows and count them per group, and average the row or rows at positions $\lfloor(n+1)/2\rfloor$ and $\lfloor(n+2)/2\rfloor$. **Funnels and retention**: start from the cohort (the denominator), left join each step with its time constraint, and aggregate to one row per user before counting, as in the retention example above. Each pattern should be tested against a direct computation on a small table, which is what the laboratory does.

```python
# Laboratory: standard query patterns, each checked against a direct Python computation.
import sqlite3, numpy as np
qp_rng = np.random.default_rng(6502)
qp_db = sqlite3.connect(":memory:")
qp_db.execute("CREATE TABLE ev(user_id INT, ts INT, amount REAL)")
rows = []
for u in range(40):
    t = 0
    for _ in range(qp_rng.integers(3, 25)):
        t += int(qp_rng.choice([60, 300, 900, 4000, 20000], p=[.35, .3, .2, .1, .05])); rows.append((u, t, float(qp_rng.integers(1, 100))))
qp_db.executemany("INSERT INTO ev VALUES (?,?,?)", rows)
# Top-2 amounts per user (ties broken by timestamp).
top = qp_db.execute("""SELECT user_id, amount FROM (SELECT user_id, amount, ROW_NUMBER() OVER
    (PARTITION BY user_id ORDER BY amount DESC, ts) rn FROM ev) WHERE rn <= 2 ORDER BY user_id, amount DESC""").fetchall()
ref = []
for u in range(40):
    r = sorted([x for x in rows if x[0] == u], key=lambda x: (-x[2], x[1]))[:2]; ref += [(u, x[2]) for x in r]
assert top == ref
# Sessionization: a new session starts after a gap of more than 1,800 s.
sess = qp_db.execute("""WITH g AS (SELECT user_id, ts, CASE WHEN ts - LAG(ts) OVER (PARTITION BY user_id ORDER BY ts) <= 1800
    THEN 0 ELSE 1 END AS new FROM ev), s AS (SELECT user_id, ts, SUM(new) OVER (PARTITION BY user_id ORDER BY ts) AS sid FROM g)
    SELECT COUNT(DISTINCT user_id || '-' || sid) FROM s""").fetchone()[0]
ref_s = 0
for u in range(40):
    ts = [x[1] for x in rows if x[0] == u]; ref_s += 1 + sum(b - a > 1800 for a, b in zip(ts, ts[1:]))
assert sess == ref_s
# Gaps and islands: maximal runs of consecutive active days per user, via day - ROW_NUMBER().
qp_db.execute("CREATE TABLE act(user_id INT, day INT)")
days = {u: sorted(set(qp_rng.choice(30, qp_rng.integers(5, 20), replace=False).tolist())) for u in range(10)}
qp_db.executemany("INSERT INTO act VALUES (?,?)", [(u, d) for u, ds in days.items() for d in ds])
isl = qp_db.execute("""SELECT user_id, MIN(day), MAX(day) FROM (SELECT user_id, day, day - ROW_NUMBER() OVER
    (PARTITION BY user_id ORDER BY day) AS grp FROM act) GROUP BY user_id, grp ORDER BY user_id, MIN(day)""").fetchall()
ref_i = []
for u, ds in days.items():
    start = ds[0]
    for a, b in zip(ds, ds[1:] + [None]):
        if b != a + 1: ref_i.append((u, start, a)); start = b
assert isl == ref_i
# Median per user without a MEDIAN function: average the middle one or two rows.
med = qp_db.execute("""SELECT user_id, AVG(amount) FROM (SELECT user_id, amount, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY amount) r,
    COUNT(*) OVER (PARTITION BY user_id) n FROM ev) WHERE r IN ((n + 1) / 2, (n + 2) / 2) GROUP BY user_id ORDER BY user_id""").fetchall()
assert all(abs(m - np.median([x[2] for x in rows if x[0] == u])) < 1e-9 for u, m in med)
print(f"{len(rows)} events: top-2 per user, {sess} sessions, {len(isl)} islands of consecutive days and per-user medians all match the Python reference")
```

On 523 synthetic events from 40 users, the top-two query, the 120 sessions, the 77 islands of consecutive active days and the per-user medians all agreed with the Python reference.

## Point-in-time joins need two clocks

An event has an occurrence time and an availability time. A feature can describe yesterday but arrive tomorrow. Historical training must reproduce what the serving process could have read, including its ingestion delay. A point-in-time join for prediction at $t$ needs both the event-time condition and the availability condition. Versions may also contain corrections; select the appropriate revision among those available at $t$ under a stated precedence rule.

![An event may precede the prediction while its feature arrives afterwards; only the feature available by the prediction is admissible.](../diagrams/interview-feature-time.pdf)

Let `features(user_id, event_time, available_time, revision, value)` have a unique composite key, and let each prediction have a unique `prediction_id`. In this example a feature is eligible when both times are at most the prediction time; order first by latest event time, then by revision, then by availability time. That is a chosen business rule, not a universal definition of latest. Do not partition the window by user alone: one user may have many predictions at different cutoffs.

```sql
WITH candidates AS (
  SELECT p.prediction_id, f.value,
    ROW_NUMBER() OVER (
      PARTITION BY p.prediction_id
      ORDER BY f.event_time DESC, f.revision DESC, f.available_time DESC
    ) AS rn
  FROM predictions AS p
  LEFT JOIN features AS f ON f.user_id = p.user_id
    AND f.event_time <= p.prediction_time
    AND f.available_time <= p.prediction_time
)
SELECT prediction_id, value FROM candidates WHERE rn = 1;
```

**Worked example.** For a prediction at time 10, a value 4 from event time 8 available at time 9 is eligible. A value 99 from event time 9 available at time 12 is not. An event-time-only join selects 99 and leaks future ingestion. A later prediction at time 13 can use 99. The laboratory checks both cutoffs and a user with no history.

Labels need a related contract. For a seven-day purchase target, only examples whose seven-day observation window has closed can be labelled negative. A late-arrival allowance may be needed after that closure. Fit imputers, normalization, feature selection and vocabularies on the training period only; preserve their versions with the model. Randomly splitting overlapping user histories can leak identities or duplicate documents even if the as-of join is correct. Use the entity and temporal separation appropriate to the deployment question, and test for exact and near duplicates across partitions.

### A late correction withdraws an earlier feature

**Interview prompt.** For one user, an older event at time 7 has feature value 4. An event at time 8 first reports value 9, which becomes available at time 9. A correction available at time 12 withdraws the event-time-8 value. Return one row for each prediction made at times 10 and 12. The product uses the most recent **remaining** event. How do you keep the withdrawn value from returning?

At time 10, value 9 is the newest visible choice. At time 12, the withdrawal is also visible. It removes the event at time 8, so the prediction falls back to value 4. Filtering withdrawals out before choosing a revision would give value 9 again because its earlier revision would be left in the table.

This example stores a distinct event for each pair of user and event time. Every revision of that event keeps the same event time, and the highest available revision number wins. A withdrawal is a revision whose `withdrawn` flag is set. A live revision may have a missing feature value. We keep the event time in the result so the caller can distinguish a selected event with a missing value from the absence of an eligible event.

First join only rows whose event and availability times are on or before the prediction. Then use `ROW_NUMBER()` with a separate partition for every prediction and event time. Rank by revision number within that partition. Remove withdrawn events after picking the winning revision, then rank the remaining events from newest to oldest within each prediction. A final left join keeps predictions with no remaining event. The window ordering determines which row wins. The final ordering controls the rows returned to the caller. [SQLite window function reference](https://www.sqlite.org/windowfunctions.html)

```python
import sqlite3

with sqlite3.connect(":memory:") as database:
    database.executescript("""
      CREATE TABLE predictions (
        prediction_id INTEGER PRIMARY KEY, user_id INTEGER, cutoff INTEGER
      );
      CREATE TABLE revisions (
        user_id INTEGER, event_time INTEGER, available_time INTEGER,
        revision INTEGER, withdrawn INTEGER, value INTEGER,
        PRIMARY KEY (user_id, event_time, revision)
      );
      INSERT INTO predictions VALUES
        (1, 1, 10), (2, 1, 12), (3, 2, 12), (4, 3, 12);
      INSERT INTO revisions VALUES
        (1, 7, 7, 1, 0, 4), (1, 8, 9, 1, 0, 9),
        (1, 8, 12, 2, 1, NULL), (1, 13, 12, 1, 0, 100),
        (3, 8, 12, 1, 0, NULL);
    """)
    result = database.execute("""
      WITH ranked_revisions AS (
        SELECT p.prediction_id, r.event_time, r.withdrawn, r.value,
               ROW_NUMBER() OVER (
                 PARTITION BY p.prediction_id, r.event_time
                 ORDER BY r.revision DESC
               ) AS revision_rank
        FROM predictions AS p
        JOIN revisions AS r ON r.user_id = p.user_id
          AND r.event_time <= p.cutoff AND r.available_time <= p.cutoff
      ),
      ranked_events AS (
        SELECT prediction_id, event_time, value,
               ROW_NUMBER() OVER (
                 PARTITION BY prediction_id ORDER BY event_time DESC
               ) AS event_rank
        FROM ranked_revisions
        WHERE revision_rank = 1 AND withdrawn = 0
      )
      SELECT p.prediction_id, e.event_time, e.value
      FROM predictions AS p
      LEFT JOIN ranked_events AS e
        ON e.prediction_id = p.prediction_id AND e.event_rank = 1
      ORDER BY p.prediction_id
    """).fetchall()

assert result == [(1, 8, 9), (2, 7, 4), (3, None, None), (4, 8, None)]
```

The time-13 row tests a value that was already available but describes a future event, so it remains ineligible at time 12. The last two result rows distinguish a missing event from a live event with a missing value. If your interviewer's schema instead treats withdrawal as a command to clear the entire current feature, ask whether returning no value takes precedence over falling back. That answer changes the query.

This exercise uses the kind of window-function follow-up that appears in candidate reports. [Data engineering interview account](https://www.glassdoor.com/Interview/1-Recursion-2-window-function-3-difference-between-rank-and-row-number-4-sql-with-lead-and-lag-function-QTN_7463531.htm)

## Query plans, indexes and memory

A nested-loop join of two unindexed tables with $n$ and $m$ rows can perform $nm$ comparisons. A hash join has expected linear input work under a suitable hash distribution but needs memory for its build side; a skewed key can dominate the output or spill. A sort-merge join pays for ordering unless usable sorted inputs already exist. These are algorithmic models, not promises that an optimizer selects a particular plan. Inspect estimated versus actual row counts with an execution plan on representative data.

An index on `(user_id, event_time)` supports an equality on user followed by a time range. It does not provide the same ordering as `(event_time, user_id)` for that query. Filtering both event time and availability time is a two-dimensional problem: a single ordered index may narrow candidates without resolving the whole predicate or revision ordering. Partition pruning can reduce scanned data, but partitioning by ingestion date alone does not make an event-date-only query cheap. Verify the actual plan and data distribution.

**Worked memory budget.** Suppose a hash build side has 10 million distinct keys and an assumed 64 bytes per entry including payload and overhead. Its modeled memory is 640 MB in decimal units. A 256 MB budget cannot hold it all; possible responses include preaggregation, building on a smaller side, partitioning the join, or accepting a measured spill. Reducing the payload is different from reducing cardinality. A dimension table with duplicate keys can inflate both the result and the build-side estimate; enforce uniqueness if the model requires it.

**Cost models for joins and sorts.** Database textbooks count page transfers because disk or remote-storage reads dominate. With $M$ and $N$ pages in the two inputs and $B$ pages of memory: a block nested-loop join reads the outer input once and the inner input once per memory-sized chunk of the outer, $M+\lceil M/(B-2)\rceil N$; a hash join that fits the build side in memory costs $M+N$; a grace hash join partitions both inputs and joins each pair of partitions, about $3(M+N)$, provided each partition of the smaller input fits in memory, roughly $B>\sqrt{\min(M,N)}$ (otherwise it repartitions recursively). External merge sort forms $\lceil N/B\rceil$ sorted runs in one pass and merges $B-1$ runs at a time, so it needs $1+\lceil\log_{B-1}\lceil N/B\rceil\rceil$ passes of $2N$ transfers each. A B-tree with fan-out $f$ over $n$ keys has height about $\log_fn$, three or four levels for billions of keys with fan-outs in the hundreds, which is why an index lookup costs a few page reads and a full scan costs all of them. These counts explain plan choices; actual plans also depend on caching, parallelism and columnar compression.

**Cardinality estimation.** An optimizer chooses among plans by estimating intermediate row counts. The standard estimates assume uniform values within a column and independence across columns: the selectivity of `a = c` is $1/V(a)$ for $V(a)$ distinct values, a conjunction multiplies selectivities, and an equijoin of $R$ and $S$ on $a$ is estimated at $\vert R\vert\vert S\vert/\max(V(R,a),V(S,a))$. Correlated predicates break the multiplication: for `city = 7 AND region = 0` where the region is a function of the city, the true selectivity equals that of the city alone, and the estimate is too small by the factor $V(\text{region})$; a contradictory pair is estimated as non-empty. Errors compound multiplicatively through joins, which is why Leis et al. (2015, "How good are query optimizers, really?", VLDB) found cardinality errors of orders of magnitude to be the main cause of bad plans. Multi-column statistics, sampling, and inspecting estimated against actual rows in the plan are the remedies.

```python
# Laboratory: external merge sort passes, and cardinality estimates under the independence assumption.
import numpy as np, math, heapq
qc_rng = np.random.default_rng(6503)
def external_sort_passes(n_pages, buffers, page=4):
    """Simulate run formation (sort B pages at a time) and (B-1)-way merges; count passes over the data."""
    data = qc_rng.random(n_pages * page)
    runs = [sorted(data[i:i + buffers * page]) for i in range(0, len(data), buffers * page)]; passes = 1
    while len(runs) > 1:
        runs = [list(heapq.merge(*runs[i:i + buffers - 1])) for i in range(0, len(runs), buffers - 1)]; passes += 1
    assert runs[0] == sorted(data)
    return passes
for n_pages, B in [(1000, 5), (1000, 50), (100_000, 50)]:
    formula = 1 + math.ceil(math.log(math.ceil(n_pages / B), B - 1)) if n_pages > B else 1
    sim = external_sort_passes(n_pages, B) if n_pages <= 1000 else None
    print(f"N = {n_pages} pages, B = {B} buffers: formula {formula} passes, I/O = 2N x passes = {2 * n_pages * formula:,} page transfers"
          + (f", simulated {sim}" if sim else ""))
# Cardinality: two predicates on correlated columns (city and region), and an independent pair.
n = 1_000_000
city = qc_rng.integers(0, 100, n); region = city // 10                 # region is a function of city
device = qc_rng.integers(0, 10, n)
for label, mask_a, mask_b in [("city = 7 AND region = 0 (correlated)", city == 7, region == 0),
                              ("city = 7 AND region = 3 (contradictory)", city == 7, region == 3),
                              ("city = 7 AND device = 0 (independent)", city == 7, device == 0)]:
    est = n * mask_a.mean() * mask_b.mean(); true = int((mask_a & mask_b).sum())
    print(f"{label}: independence estimate {est:,.0f}, true {true:,}, ratio {true / est if est else float('nan'):.2f}")
```

The simulated external sort needed 5 passes with 5 buffers and 2 with 50 for 1,000 pages, as the formula predicts; 100,000 pages with 50 buffers need 3 passes, 600,000 page transfers. Under independence, the correlated pair was estimated at 1,008 rows against a true 10,057 (a factor of 9.98, the number of regions), the contradictory pair at 1,006 against 0, and the genuinely independent pair at 1,008 against 996.

Exact distinct counting needs state proportional to the distinct population in a straightforward set implementation. Approximate sketches trade memory for error and must be merged using their defined operations, not by summing distinct estimates. Reservoir sampling, stable entity hashing and stratified sampling answer different questions (Chapter 3). If downsampling negative labels, record inclusion probabilities and correct training objectives or calibration when appropriate; a weighted training loss does not automatically repair a changed serving distribution.

## Transactions, retries and reproducible effects

Atomicity means a transaction's changes commit together or roll back together; isolation describes interactions with other transactions. Serializable execution is equivalent to some serial order of committed transactions. Linearizability additionally constrains operations by real-time ordering; serializability alone does not require that. Product names for isolation levels differ in details. PostgreSQL's repeatable read uses a stable transaction snapshot and still admits serialization anomalies; its serializable mode can abort a transaction that must then be retried in full. SQLite in the laboratory is not a simulator for PostgreSQL isolation levels.

**Write-skew counterexample.** Two on-call engineers are initially available. Each transaction reads that the other is available, then marks its own engineer unavailable in a different row. Under a snapshot scheme that permits both commits, the final state has no available engineer; neither serial order of those transactions would do that if each obeyed the original conditional rule. Repeating the read without coordinating writes does not fix it. A serializable transaction with retry, or a correctly designed common locked constraint row, can enforce the invariant. Merely making each individual update atomic cannot enforce a cross-row predicate.

**Serializability, precisely.** Two operations of different transactions *conflict* if they touch the same item and at least one writes. A schedule is *conflict-serializable* if it can be turned into a serial schedule by swapping adjacent non-conflicting operations. Build the *precedence graph*, with an edge $T_i\to T_j$ whenever an operation of $T_i$ conflicts with and precedes an operation of $T_j$. **Theorem.** A schedule is conflict-serializable if and only if its precedence graph is acyclic. *Proof sketch.* Swapping non-conflicting operations never changes the order of a conflicting pair, so every equivalent schedule has the same graph, and a serial schedule's graph is acyclic (edges go only from earlier to later transactions); conversely, a topological order of an acyclic graph is a serial order that keeps every conflicting pair in its original order, and the schedule can be transformed into it by swaps. $\square$ Two-phase locking produces only conflict-serializable schedules, because the lock point of each transaction orders the graph.

**What each isolation level allows.** Berenson et al. (1995, "A critique of ANSI SQL isolation levels") showed that the ANSI definitions by phenomena are ambiguous and described the levels by the anomalies they permit: read uncommitted allows dirty reads; read committed prevents them but allows non-repeatable reads, lost updates and phantoms; repeatable read (lock-based) prevents non-repeatable reads but may allow phantoms; snapshot isolation prevents dirty and non-repeatable reads, phantoms visible to its own snapshot and lost updates (by the first-committer-wins rule on write–write conflicts) but allows *write skew*, because two transactions with disjoint write sets never conflict on writes even when each read what the other wrote. Serializable snapshot isolation (Cahill, Röhm and Fekete 2008; implemented in PostgreSQL, Ports and Grittner 2012) keeps snapshot reads and aborts a transaction when it detects the pattern every snapshot anomaly needs: two consecutive read–write antidependencies through a "pivot" transaction. It may abort transactions that would have been safe, which is why applications must retry. Adya (1999) gives the general, implementation-independent definitions in terms of dependency graphs.

```python
# Laboratory: conflict serializability by the precedence graph, and write skew under snapshot isolation.
import itertools
def precedence_graph(history):
    """history: list of (txn, op, item) with op in {'r', 'w'}. Edge Ti -> Tj for conflicting ops with Ti's first."""
    edges = set()
    for (i, (ti, oi, xi)), (j, (tj, oj, xj)) in itertools.combinations(enumerate(history), 2):
        if ti != tj and xi == xj and "w" in (oi, oj): edges.add((ti, tj))
    return edges
def has_cycle(edges):
    nodes = {a for e in edges for a in e}; color = dict.fromkeys(nodes, 0)
    def dfs(u):
        color[u] = 1
        for a, b in edges:
            if a == u and (color[b] == 1 or (color[b] == 0 and dfs(b))): return True
        color[u] = 2; return False
    return any(color[u] == 0 and dfs(u) for u in nodes)
histories = {
    "serial-equivalent": [("T1", "r", "x"), ("T1", "w", "x"), ("T2", "r", "x"), ("T2", "w", "y")],
    "lost update": [("T1", "r", "x"), ("T2", "r", "x"), ("T1", "w", "x"), ("T2", "w", "x")],
    "write skew": [("T1", "r", "a"), ("T1", "r", "b"), ("T2", "r", "a"), ("T2", "r", "b"), ("T1", "w", "a"), ("T2", "w", "b")]}
for name, h in histories.items():
    e = precedence_graph(h)
    print(f"{name:18s} edges {sorted(e)}: conflict-serializable = {not has_cycle(e)}")
# Snapshot isolation: each transaction reads its start snapshot; commit fails only on a write-write conflict.
def run_si(snapshot_rule):
    db = {"alice": True, "bob": True}; snap1, snap2 = dict(db), dict(db)
    writes = []
    for me, other, snap in (("alice", "bob", snap1), ("bob", "alice", snap2)):
        if snapshot_rule(snap, other): writes.append({me: False})
    keys = [k for w in writes for k in w]
    assert len(keys) == len(set(keys))                       # disjoint write sets: SI's first-committer rule does not fire
    for w in writes: db.update(w)
    return db
final = run_si(lambda snap, other: snap[other])
print(f"write skew under snapshot isolation: final on-call state {final}, invariant 'someone on call' holds = {any(final.values())}")
```

The precedence graph of the lost-update history has the cycle $T_1\to T_2\to T_1$, as does the write-skew history, while the third history has a single edge and is serializable. Simulating snapshot isolation on the on-call example lets both transactions commit (their write sets are disjoint) and leaves nobody on call.

For a single inventory count, combine the check and decrement in one conditional statement and inspect the affected-row count: `UPDATE stock SET quantity = quantity - 1 WHERE sku = ? AND quantity > 0`. A separate read and write can oversell. This does not implement a complete order workflow: payment, expiry, cancellation and inventory release still need explicit state transitions.

Retries create a second problem: a client can time out after a successful commit. Use an idempotency key with a unique constraint, store the request's canonical payload and committed result, and perform both the deduplication record and the effect in the same transaction. A duplicate key with a different payload is a conflict, not a harmless retry. Return the original committed result, rather than a new balance observed later. This gives one durable effect per key within that database boundary. An external payment or message is outside the boundary unless a suitable protocol couples it. A transactional outbox records the intended external event with the business change; its relay may deliver more than once, so consumers must deduplicate or make their effect idempotent too.

The laboratory's balance update is intentionally local and single-process. It tests duplicate effects, conflicting payloads and rollback on an injected failure. It does not establish distributed exactly-once delivery, isolation-level behavior or performance under contention.

### Practice with a retry after a successful commit

A client submits operation r17. The database commits both the balance change and a record for r17, but the response is lost. If retrying r17 adds the amount a second time, the transaction was atomic on each attempt and the API still violated its contract. Store a unique request identifier with the committed result in the same transaction as the balance change. A repeated request with the same identifier and payload reads that result. If the payload differs, report a conflict. The uniqueness constraint must also cover concurrent attempts for the same identifier.

If a serialization failure occurs before commit, start a new transaction and redo the reads as well as the writes. A previous read can be stale in the new snapshot. For a test with an external notification, commit an outbox record with the balance change, crash before dispatch, and verify that dispatch resumes. The external receiver must deduplicate repeated delivery of the outbox event if it promises one business effect. [PostgreSQL, Transaction Isolation](https://www.postgresql.org/docs/current/transaction-iso.html).

## Streams, watermarks and data contracts

A stream processor groups events into windows and keeps state while late data can still change an answer. A watermark estimates progress in event time; it is not proof that no earlier event will arrive. State an allowed-lateness policy and choose whether later arrivals are dropped, side-output, or used to issue corrections. Downstream consumers need to understand whether a record is an append, an upsert, or a retraction. Replaying an append-only count update twice is wrong even if reading the input is reliable.

For an event-time window ending at time 100, suppose the watermark is 105 and allowed lateness is 10. Under the explicit policy “finalize when the watermark exceeds window end plus lateness,” this window is not final yet; at 111 it is. Boundaries vary by implementation, so specify strict versus inclusive comparisons. A late event at time 99 that arrives after finalization requires the declared correction policy. Keep raw immutable input and versioned transformations if the application must restate historical metrics. The system-design treatment of event time, consistent snapshots and exactly-once effects is in Chapters 70 and 72 of the system-design book, and point-in-time feature serving in Chapter 73.

At ingestion, validate schema, ranges, uniqueness and referential integrity. At training, validate label maturity, split separation and feature availability. At serving, validate feature freshness, missingness and model-feature version compatibility. At monitoring, distinguish an upstream outage from a population shift. Schema evolution should have a compatibility plan: changing a field's units without changing its name can be more damaging than adding an optional column. Reproducibility requires a snapshot or pinned immutable object versions, transformation code and dependency versions, not only a SQL string.

## Implementation laboratory

The database is in memory, uses synthetic integer times, and requires SQLite window functions. Each assertion checks a specific failure mode; no network service is required.

```python
import sqlite3
import math

db = sqlite3.connect(':memory:')
db.executescript('''
CREATE TABLE users(user_id INTEGER PRIMARY KEY, signup_day INTEGER NOT NULL);
CREATE TABLE events(event_id INTEGER PRIMARY KEY, user_id INTEGER,
 event_day INTEGER, ingested_day INTEGER, kind TEXT);
INSERT INTO users VALUES (1,1),(2,1),(3,2),(4,5);
INSERT INTO events VALUES
 (1,1,2,2,'click'),(2,1,2,2,'click'),(3,2,1,1,'view'),
 (4,3,3,3,'view');
''')
clicks = db.execute('''SELECT u.user_id, COUNT(e.event_id)
 FROM users u LEFT JOIN events e
 ON e.user_id=u.user_id AND e.kind='click'
 GROUP BY u.user_id ORDER BY u.user_id''').fetchall()
assert clicks == [(1,2),(2,0),(3,0),(4,0)]
retention = db.execute('''WITH mature AS (
 SELECT * FROM users WHERE signup_day+2<=:snapshot)
 SELECT AVG(CASE WHEN EXISTS (SELECT 1 FROM events e
 WHERE e.user_id=m.user_id AND e.event_day=m.signup_day+1
 AND e.ingested_day<:snapshot) THEN 1.0 ELSE 0.0 END)
 FROM mature m''', {'snapshot':6}).fetchone()[0]
assert math.isclose(retention, 2/3)

# Null in NOT IN eliminates even a seemingly unmatched candidate.
db.executescript('CREATE TABLE excluded(id INTEGER); INSERT INTO excluded VALUES(NULL);')
assert db.execute('SELECT 1 WHERE 7 NOT IN (SELECT id FROM excluded)').fetchall() == []
assert db.execute('''SELECT 1 WHERE NOT EXISTS
 (SELECT 1 FROM excluded WHERE id=7)''').fetchall() == [(1,)]

db.executescript('''
CREATE TABLE predictions(prediction_id INTEGER PRIMARY KEY,
 user_id INTEGER, prediction_time INTEGER);
CREATE TABLE features(user_id INTEGER, event_time INTEGER,
 available_time INTEGER, revision INTEGER, value REAL,
 PRIMARY KEY(user_id,event_time,revision));
INSERT INTO predictions VALUES (1,1,10),(2,1,13),(3,9,10);
INSERT INTO features VALUES (1,8,9,1,4),(1,9,12,1,99);
''')
asof = db.execute('''WITH candidates AS (
 SELECT p.prediction_id, f.value, ROW_NUMBER() OVER (
 PARTITION BY p.prediction_id ORDER BY f.event_time DESC,
 f.revision DESC, f.available_time DESC) rn
 FROM predictions p LEFT JOIN features f ON f.user_id=p.user_id
 AND f.event_time<=p.prediction_time
 AND f.available_time<=p.prediction_time)
 SELECT prediction_id,value FROM candidates WHERE rn=1
 ORDER BY prediction_id''').fetchall()
assert asof == [(1,4.0),(2,99.0),(3,None)]
print('SQL: joins, nulls, mature retention and as-of cutoffs pass')
```

```python
db.executescript('''
CREATE TABLE account(id INTEGER PRIMARY KEY, balance INTEGER NOT NULL);
INSERT INTO account VALUES(1,100);
CREATE TABLE effects(key TEXT PRIMARY KEY, delta INTEGER NOT NULL,
 result INTEGER NOT NULL);
''')

def apply_once(key, delta, fail=False):
    # BEGIN IMMEDIATE and the single connection are SQLite-specific here.
    db.execute('BEGIN IMMEDIATE')
    try:
        prior = db.execute('SELECT delta,result FROM effects WHERE key=?',
                           (key,)).fetchone()
        if prior is not None:
            if prior[0] != delta:
                raise ValueError('same key, different payload')
            db.commit()
            return prior[1]
        db.execute('UPDATE account SET balance=balance+? WHERE id=1', (delta,))
        result = db.execute('SELECT balance FROM account WHERE id=1').fetchone()[0]
        db.execute('INSERT INTO effects VALUES(?,?,?)', (key,delta,result))
        if fail:
            raise RuntimeError('injected before commit')
        db.commit()
        return result
    except BaseException:
        db.rollback()
        raise

assert apply_once('a', -7) == 93
assert apply_once('b', 20) == 113
assert apply_once('a', -7) == 93  # The original result, not today's balance.
try:
    apply_once('a', -8)
    raise AssertionError('conflicting retry was accepted')
except ValueError:
    pass
try:
    apply_once('c', -50, fail=True)
    raise AssertionError('injection did not fail')
except RuntimeError:
    pass
assert db.execute('SELECT balance FROM account').fetchone()[0] == 113
assert db.execute("SELECT COUNT(*) FROM effects WHERE key='c'").fetchone()[0] == 0
assert apply_once('c', -50) == 63
assert 10_000_000 * 64 == 640_000_000
# Worked grain and denominator calculations.
purchase_values = [5,5,5,5]
assert sum(v for v in purchase_values for _ in range(3)) == 60
assert sum(set(purchase_values)) == 5 and sum(purchase_values) == 20
assert math.isclose(sum([0,1,4])/3, 5/3)
assert math.isclose(sum([1,4])/2, 5/2)
print('Transaction: duplicate result, payload conflict, rollback and retry pass')
db.close()
```

## Hard interview questions with worked answers

**Q1. A feature join triples the training table and improves AUC. Is the feature useful?** First inspect key multiplicities and the evaluation split. The join may replicate positive entities differently from negatives, change weights or leak repeated examples across splits. Count rows and unique prediction keys before and after, audit unmatched rows, and verify time eligibility. Repair the grain and rerun a frozen evaluation. Better AUC alone cannot distinguish signal from a changed dataset. **Follow-up:** if one-to-many rows are intended, define their aggregation or per-entity loss weighting before training.

**Q2. Why can a correct event-time cutoff still leak?** An event at 9 arrives at 12, while the prediction occurred at 10. It satisfies the occurrence-time predicate but was unavailable. Require availability at or before 10 and reconstruct revisions available then. **Wrong answer:** subtract a fixed delay from every timestamp; delays vary, and that does not reconstruct revisions. **Follow-up:** model a serving cache refreshed every five minutes; its actual refresh snapshot adds another availability constraint.

**Q3. Can `COUNT(DISTINCT user_id)` repair a duplicated revenue join?** It repairs neither revenue attribution nor summation. For one user with purchases 10 and 10 joined to three impressions, the joined sum is 60, while `SUM(DISTINCT amount)` is 10 and the correct purchase total is 20. Aggregate purchases by a genuine transaction key or user before the join. **Follow-up:** if the goal is impression attribution, specify an attribution window and rule instead of treating every joined pair as an attribution.

**Q4. A transaction timed out; should the client retry?** The outcome is uncertain: the commit may have succeeded. Retry under the same idempotency key and payload, and read the stored result. A fresh key risks a duplicate effect. An absent response does not establish rollback. **Follow-up:** if a payment provider is external, explain its idempotency contract and the reconciliation/outbox boundary; the local transaction alone cannot make that external call atomic.

**Q5. Two streaming runs disagree despite reading identical input. What do you inspect?** Compare arrival order, watermark and lateness configuration, deduplication keys, time-zone normalization, checkpoint state and transformation versions. An event-time computation with order-independent aggregation and no drops should agree, subject to floating-point reduction order. An arrival-time finalization policy may intentionally exclude different late events. **Follow-up:** preserve raw inputs and emit versioned corrections if business reporting requires restatement.

**Q6. Why is snapshot isolation insufficient for the on-call invariant?** Both transactions read the initial two available rows, then update different rows. Per-row write conflicts need not occur, yet the cross-row invariant fails. A valid serial order would cause the second transaction to observe only itself available and refuse to leave. Use a serializable transaction with whole-transaction retry or a correctly coordinated constraint check. **Follow-up:** a unique key enforces uniqueness, not an arbitrary aggregate condition such as at least one engineer on call.

## Exercises

**Exercise 65.1.** Two users each have two distinct purchases worth 5 and three impressions. Compute the raw joined revenue, `SUM(DISTINCT amount)`, and correct revenue.

*Solution.* There are twelve joined purchase rows, each worth 5, so raw revenue is 60. Distinct amount sums to 5. The four real purchases total 20. The equality of values does not make purchases duplicates.

**Exercise 65.2.** Three users have 0, 1 and 4 clicks. Compare the mean clicks per registered user and per clicking user.

*Solution.* The first is $5/3$; the second is $5/2$. A zero-inclusive left join with `COUNT(event_id)` followed by an average targets the first. Conditioning on a positive count targets the second.

**Exercise 65.3.** A prediction at 20 has feature versions `(event=18, available=19, revision=1, value=3)` and `(18,21,2,8)`. What is eligible at 20 and at 22?

*Solution.* Value 3 at 20; value 8 at 22 under the chapter's revision-precedence rule. Joining the final corrected feature table to every historical prediction would leak revision 2 into time 20.

**Exercise 65.4.** A window ends at 50, allowed lateness is 5, and finalization requires watermark strictly greater than end plus lateness. Is watermark 55 final? What about 56?

*Solution.* No at 55, yes at 56. The strict inequality is part of this policy. An event arriving after finalization follows the stated drop or correction policy, not an implicit promise of perfect completeness.

**Exercise 65.5.** A key was committed with debit 4. A retried request supplies debit 6 under the same key. Should the system debit another 2?

*Solution.* Reject the conflicting payload. Idempotency identifies the same operation; it is not an instruction to reconcile arbitrary new payloads. A correction needs its own explicit operation and key.

**Exercise 65.6.** Give a counterexample to treating the last seven event rows as seven days.

*Solution.* Seven events on Monday occupy seven rows but only one calendar day. Conversely, seven weekly events span seven weeks. First define the time window, then choose calendar construction or a supported range frame that implements it.

## Fundamentals and follow-up

### SQL joins and row multiplication

**Fundamentals.** One user has two views and three purchases. How many matched rows result from an inner join of views and purchases on the user key alone?

**Follow-up.** Compute views and purchases per user without multiplying either count, including users with no events.

### Worked solutions

**Fundamentals.** The join creates all $2\cdot3=6$ pairs. A user key matches every view from that user to every purchase from that user.

**Follow-up.** Aggregate views to one row per user and independently aggregate purchases the same way. Left-join both aggregates to the user table and replace missing counts with zero. Each join is from one user row to at most one matching aggregate row, which preserves the counts and the user population.

## Further reading

- PostgreSQL's [window-function tutorial](https://www.postgresql.org/docs/18/tutorial-window.html) and [transaction-isolation reference](https://www.postgresql.org/docs/18/transaction-iso.html) specify the SQL behaviors discussed here; other databases need their own contracts.
- SQLite's [transaction reference](https://www.sqlite.org/lang_transaction.html) documents the engine used by the executable examples. The examples are not PostgreSQL concurrency tests.
- Apache Beam's [programming guide on windowing and watermarks](https://beam.apache.org/documentation/programming-guide/) develops streaming time, state and late-data policies.
- Berenson, Bernstein, Gray, Melton, O'Neil and O'Neil, "A critique of ANSI SQL isolation levels" (SIGMOD 1995); Adya, *Weak Consistency* (MIT PhD thesis, 1999); Cahill, Röhm and Fekete, "Serializable isolation for snapshot databases" (SIGMOD 2008); Ports and Grittner, "Serializable snapshot isolation in PostgreSQL" (VLDB 2012); Leis et al., "How good are query optimizers, really?" (VLDB 2015); Ramakrishnan and Gehrke, *Database Management Systems* (3rd edition, 2003), for the cost models; CMU 15-445 *Database Systems* for the syllabus.
- Chapters 4, 11, 43, 54 and 57 connect these contracts to inference, leakage, input pipelines, recommender logging and monitoring.
