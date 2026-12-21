# Agents, tool use, and computer-use platforms

An assistant can read a document, prepare a draft or ask another service to change something. Reading and writing make different demands on recovery. If a read times out, repeating it usually changes nothing. If a write times out, the requested change may already have happened.

The platform needs to know which step is in progress, what the user approved, and which actions actually finished. We will follow that state through a restart, then use it to reason about how to evaluate and operate the system.

## Architecture

An agent platform has a small number of components with clear responsibilities (Figure 92.1). The **orchestrator** runs the loop: it holds the task's durable state, assembles the model's context, calls the model, parses its proposed actions, and routes them. The **model** reasons and proposes actions in a structured format. The **policy and authorization gateway** decides whether each proposed action is allowed for this user, task and moment, under capability scopes, rate limits and confirmation requirements. **Executors** carry out allowed actions: tool adapters for APIs, sandboxes for code and commands, browser or desktop controllers for computer use. **Verifiers** check outcomes: tests pass, the page shows the expected state, the record was updated. A **memory and context manager** decides what the model sees. **Humans** approve consequential actions, answer questions and take over when needed. **Observability** records every step.

![Figure 92.1. An agent platform. The model proposes; the orchestrator holds durable state; the gateway authorizes; executors act inside sandboxes with scoped credentials; verifiers check outcomes; humans approve consequential steps. Every step is an event in a durable log.](../diagrams/sd-agent-platform.pdf)

Separating the model from authorization and execution matters because the model is probabilistic and can be manipulated: whatever it proposes, the gateway enforces invariants (this agent may read the repository but not push to the main branch; may draft but not send email; may spend up to a limit), and the executors operate within sandboxes and scoped credentials that bound the damage of a mistaken or malicious action.

## Durable execution and state

Agent sessions run for minutes to hours and must survive crashes, deployments, network failures and model timeouts. The orchestrator therefore treats each session as a **durable workflow**: every step (context assembled, model call, proposed action, authorization decision, execution result, verification result) is appended to an **event log**, and the session's state is reconstructed from the log after a failure (event sourcing). Workflow engines that persist each step's result (Temporal-style durable execution) provide this pattern. Resumption must not repeat side effects: each action carries an **idempotency key** derived from the session and step, so a retried action is recognized and not executed twice (Chapter 70).

**Uncertain outcomes** are the subtle case: an action that times out may or may not have happened (the email may have been sent, the payment made). The orchestrator records the outcome as **unknown** and **reconciles** by querying the system of record before retrying, never assuming failure. For consequential actions, a **prepare–authorize–commit** protocol separates proposing an action (prepare a draft, a pending transaction), authorizing it (policy check, human confirmation), and committing it (the system of record applies it, re-validating at commit time because state may have changed since the agent read it: an item sold out, a permission revoked). Read-time state does not imply commit-time validity. Where actions cannot be undone, the design requires confirmation; where they can, it records **compensating actions** for rollback.

**Workspaces** (a repository checkout, a browser profile, files created during the task) are part of the session state and are snapshotted, so that a session can resume on another machine and so that the agent can **backtrack** to an earlier state when an approach fails.

## Effects under failure: a contract for actions

The durable-execution pattern above can be stated as a contract with a precise invariant, which is what an interviewer probes. Call an **effect** a change in a system the platform does not control: a sent email, a payment, a merged pull request, a booked room. The invariant is that **each intended action has at most one effect, and the orchestrator's record of whether it happened is never wrong in the dangerous direction**: it may be "unknown", but never "failed" when the effect occurred, because the agent then plans as if it had not.

An action moves through states recorded in the event log: *proposed* (by the model), *authorized* (by policy or a person), *dispatched* (with an idempotency key, before the call leaves the executor), and then *succeeded*, *failed* or *unknown*. Two failure mechanisms make *unknown* unavoidable. A **lost response** (a timeout after the request reached the system of record) leaves the executor unable to tell whether the effect happened. An **orchestrator crash** after dispatch leaves a log whose last entry is *dispatched* with no result; recovery by replaying the log reaches the same state. There are then three sound ways to resolve an unknown outcome. **Idempotent retry** resends with the same key to a system that deduplicates by key, so the effect happens at most once and the retry eventually learns the result; it needs the system of record to store keys for at least the retry horizon. **Reconcile, then retry** queries the system of record for evidence of the effect (a message identifier in the sent folder, a transaction reference) and retries only if it is absent; it needs a lookup that is complete when it is consulted, and a search index that lags behind writes makes reconciliation fail toward duplicates. **Give up and report** marks the action unknown and hands it to a person, which is the right choice for irreversible actions with no key and no lookup.

The unsound way is to treat a timeout as a failure: retrying with a new request duplicates effects, and not retrying records "failed" for effects that happened. The same reasoning applies to replay: an event-sourced session must replay the recorded outcomes of model calls and tools rather than re-executing them, because a model call is not deterministic and a tool call is an effect; only code between recorded events is re-run, so that code must be deterministic (no reading the clock or random numbers except through recorded events). This is the discipline of workflow engines such as Temporal, applied to agents.

**Laboratory.** One hundred thousand actions, each dispatched up to five times. A request is lost with probability 0.01, a response with probability 0.02, and the orchestrator crashes after dispatch with probability 0.005.

```python
import numpy as np

# Lab 92.A: external effects of agent actions under lost requests, lost responses and orchestrator crashes.
R92A_N = 100_000
R92A_P_REQ, R92A_P_RESP, R92A_P_CRASH = 0.01, 0.02, 0.005   # request lost, response lost (timeout), crash after dispatch

class R92aSystemOfRecord:
    def __init__(self, dedup, lookup_miss=0.0, rng=None):
        self.dedup, self.lookup_miss, self.rng = dedup, lookup_miss, rng
        self.effects, self.seen = {}, set()
    def apply(self, action, key):
        if self.dedup and key in self.seen:
            return
        self.seen.add(key)
        self.effects[action] = self.effects.get(action, 0) + 1
    def lookup(self, key):                       # reconciliation query; an eventually consistent index can miss
        return key in self.seen and self.rng.random() >= self.lookup_miss

def r92a_run(design, lookup_miss=0.0, max_tries=5):
    rng = np.random.default_rng(9202)
    sor = R92aSystemOfRecord(dedup=(design == 'idempotency key'), lookup_miss=lookup_miss, rng=rng)
    believed_failed_but_done = 0
    for a in range(R92A_N):
        for attempt in range(max_tries):
            key = (a, attempt) if design == 'retry, new request' else (a, 0)
            reached = rng.random() >= R92A_P_REQ
            if reached:
                sor.apply(a, key)
            crashed = rng.random() < R92A_P_CRASH
            if not crashed and reached and rng.random() >= R92A_P_RESP:
                break                                    # reply received: done
            # Outcome unknown (timeout, or a crash after which the log shows 'dispatched' without a result).
            if design == 'no retry':
                believed_failed_but_done += reached      # recorded as failed although it may have happened
                break
            if design.startswith('reconcile') and sor.lookup(key):
                break                                    # the system of record shows the effect: do not repeat
    counts = np.array([sor.effects.get(a, 0) for a in range(R92A_N)])
    return (counts == 0).sum(), (counts > 1).sum(), believed_failed_but_done

for r92a_design, r92a_miss in (('no retry', 0.0), ('retry, new request', 0.0), ('idempotency key', 0.0),
                               ('reconcile by lookup', 0.0), ('reconcile, lookup misses 10%', 0.1)):
    r92a_lost, r92a_dup, r92a_wrong = r92a_run(r92a_design, r92a_miss)
    print(f"{r92a_design:30s} never applied {r92a_lost:5d}, applied twice or more {r92a_dup:5d}, "
          f"applied but recorded as failed {r92a_wrong:5d} (of {R92A_N})")
```

Treating a timeout as a failure without retrying never applies 1,032 actions and, worse, records 2,537 actions as failed that were in fact applied. Retrying with a new request applies 2,564 actions twice. Idempotency keys at the system of record and reconciliation with a complete lookup both apply every action exactly once; reconciliation with a lookup that misses 10% of recent effects applies 244 actions twice, about a tenth of the unprotected duplicates. The rates are assumptions; the ordering is not.

### Recover a saved draft when the reply is lost

A user approves saving one draft in a shared workspace. The service writes draft 42, then the connection drops before it can return the ID. The assistant restarts and sees an action marked pending. Marking it failed and sending a fresh request could create a second draft. Marking it done would be premature if the write had not reached the service.

Before the first attempt, record the action's stable ID and the exact approved content. On restart, ask the receiving service for the result of that action ID, or retry with the same ID if the service guarantees it returns the committed result. The receiver needs to store the action ID and draft in the same durable transaction. If a later user edit changes the content, treat that as a distinct approved action. If the receiver cannot look up a result or deduplicate retries, report the action as unresolved and reconcile before attempting another write.

```python
class DraftStore:
    # Small, in-memory model of a single atomic write boundary.
    def __init__(self):
        self.by_action = {}

    def save(self, action_id, approved_text):
        if action_id in self.by_action:
            saved_text, number = self.by_action[action_id]
            if saved_text != approved_text:
                raise ValueError("the action already has different approved content")
            return number
        number = 42 + len(self.by_action)
        self.by_action[action_id] = (approved_text, number)
        return number

store = DraftStore()
store.save("approved-17", "Meeting notes")  # The first response is lost.
assert store.save("approved-17", "Meeting notes") == 42
assert len(store.by_action) == 1
assert store.save("approved-18", "Edited notes") == 43
```

A production restart test should stop the assistant after the service commits and before the assistant records the result. Resume from the durable action log and verify that the user sees one saved draft with the committed ID. The model's conversational memory is not evidence that a write succeeded.

## Context management over long horizons

A long task generates far more history than fits in a context window: tool outputs, file contents, test logs, screenshots. Resending the entire history at every step also makes cost grow quadratically with the number of steps: if each step adds $k$ tokens, processing the full history at each of $n$ steps costs about $kn^2/2$ tokens (the laboratory computes it). Prefix caching reduces the compute for the unchanged history (Chapter 89) but not the context limit. Strategies include **truncating** bulky tool outputs to the relevant parts (showing failing test names and the first error, not ten thousand lines of logs); **compaction**, summarizing older steps into a concise record of what has been done, decided and learned, which loses detail and must preserve facts the task depends on; **external memory**, where the agent writes notes, plans and intermediate results to files or a scratchpad it can read later; **retrieval over the history**; and **subagents** with isolated contexts that perform a subtask (search the codebase, investigate a failure) and return a summary, keeping the main context clean. Stable content (instructions, tool descriptions) goes first in the prompt to maximize prefix-cache reuse.

## The cost of context, and when to compact

The quadratic cost of resending the history changes form with prefix caching and compaction, and the result is a classical inventory problem. Let each step append $k$ tokens to a history that follows $b$ tokens of fixed instructions, let uncached input cost $c_u$ per token and input read from the prefix cache $c_c\ll c_u$, and let each step produce $o$ output tokens at $c_o$. Without caching, step $i$ pays $c_u(b+ik)$, and $n$ steps cost about $c_u(nb+kn^2/2)$. With caching, each step pays $c_c$ for everything already seen and $c_u$ only for the new $k$ tokens, so the quadratic term is multiplied by $c_c/c_u$, typically a tenth; the cost is still quadratic and the context window still fills.

**Compaction as an economic order quantity.** Suppose every $K$ steps the history is replaced by an $m$-token summary. A compaction costs a fixed amount $F$: reading the context to summarize it, writing $m$ output tokens, and losing the prefix cache, so that the next step pays $c_u$ instead of $c_c$ for the summary:

```math
F\approx(b+m)\thinspace c_c+m\thinspace c_o+m(c_u-c_c).
```

Between compactions the history grows from $m$ to $m+Kk$, so the cached part of the input costs on average $c_c(b+m+Kk/2)$ per step. The average cost per step is therefore a constant plus $c_ckK/2+F/K$, which is minimized at

```math
K^\ast=\sqrt{\frac{2F}{c_c\thinspace k}},
```

the square-root rule of inventory theory (Harris's economic order quantity), with the growth of the history as the holding cost and the compaction as the ordering cost. Cheaper caching (smaller $c_c$) makes compaction less frequent; expensive summaries or large summaries make it less frequent; and the window imposes the constraint $b+m+K^\ast k\le W$. Two qualifications matter more than the formula. Compaction loses information, and the loss is not priced here: a fact dropped from the summary may cost a failed task, which is why summaries keep decisions, open questions and identifiers verbatim and why external notes files complement them. And subagents with isolated contexts change the problem: their work never enters the main history, only their result does.

**Laboratory.** Instructions of 8,000 tokens, 2,500 tokens per step, 400 output tokens per step, 3,000-token summaries, and illustrative prices of 3 dollars per million uncached input tokens, 0.30 per million cached, and 15 per million output tokens.

```python
# Lab 92.B: the cost of an agent's context, with prefix caching and compaction every K steps.
R92B = dict(b=8000, k=2500, o=400, m=3000, steps=200, window=200_000,
            c_in=3.0e-6, c_cache=0.3e-6, c_out=15.0e-6)       # tokens and dollars per token (illustrative prices)

def r92b_cost(K=None, cache=True, p=R92B):
    total, hist, since = 0.0, 0, 0
    cached = 0                                           # tokens of the current prompt already in the prefix cache
    for step in range(p['steps']):
        prompt = p['b'] + hist
        assert prompt + p['k'] <= p['window'], 'context window exceeded'
        hit = min(cached, prompt) if cache else 0
        total += hit*p['c_cache'] + (prompt - hit)*p['c_in'] + p['o']*p['c_out']
        hist += p['k']; since += 1; cached = prompt + p['o']   # the new tool output is appended after the cached prefix
        if K is not None and since == K:                 # compaction: read the history, write an m-token summary
            total += (p['b'] + hist)*(p['c_cache'] if cache else p['c_in']) + p['m']*p['c_out']
            hist, since, cached = p['m'], 0, p['b']      # only the fixed instructions stay cached
    return total

r92b_none = r92b_cost(K=None, cache=False, p={**R92B, 'steps': 70})
print(f"70 steps, no caching, no compaction: ${r92b_none:.2f}; with caching ${r92b_cost(None, True, {**R92B, 'steps': 70}):.2f}")
r92b_grid = {K: r92b_cost(K) for K in range(2, 70)}
r92b_best = min(r92b_grid, key=r92b_grid.get)
p = R92B
r92b_fixed = (p['b'] + p['m'])*p['c_cache'] + p['m']*p['c_out'] + p['m']*(p['c_in'] - p['c_cache'])   # per compaction
r92b_Kstar = np.sqrt(2*r92b_fixed/(p['c_cache']*p['k']))
print(f"200 steps: best compaction interval K = {r92b_best} (${r92b_grid[r92b_best]:.2f}); EOQ formula K* = {r92b_Kstar:.1f}; "
      f"K = 10: ${r92b_grid[10]:.2f}; K = 60: ${r92b_grid[60]:.2f}")
print(f"without caching the best interval is K = {min(range(2, 70), key=lambda K: r92b_cost(K, cache=False))}")
```

Seventy steps cost 20.21 dollars without caching and 2.81 with it. Over 200 steps (which would not fit in a 200,000-token window without compaction) the cheapest interval found by search is 12 steps, at 4.77 dollars, matching the formula's 12.3; compacting every 10 steps costs 4.84 and every 60 steps 7.37. Without caching, the optimal interval falls to 5 steps, as the formula predicts when $c_c$ is replaced by $c_u$.

## Tools and their contracts

Each tool has a **schema** (name, description, typed parameters), a classification as **read** or **write**, a **risk level** (reversible or not, internal or external effect, cost), required **permissions**, **rate limits**, and an executor that validates arguments against the schema and policy before running. Tool descriptions are part of the model's prompt and strongly affect behaviour, so they are written, tested and versioned like code. Results returned to the model are **data, not instructions**, and are clearly delimited.

**Credentials** are never given to the model. The executor uses short-lived, narrowly scoped tokens issued for the session on behalf of the user (OAuth scopes, temporary cloud credentials, repository tokens limited to one repository and to non-protected branches), so a compromised session can do only what its scopes allow, for a limited time. **Capability scoping per task**: an agent asked to fix a failing test gets read and write access to the repository and a sandbox to run tests, not the ability to deploy to production or send email.

## Delegated authorization for tools

The rule that credentials are never given to the model has a protocol form. In the Model Context Protocol's authorization specification (revision of June 2025), a remote MCP server is an OAuth 2.1 resource server. The client (the agent host) discovers the authorization server from the MCP server's protected-resource metadata, obtains a token on the user's behalf, and must request it for that specific server using a resource indicator, so that the token's audience is the server; the server must validate that a token was issued for it and must not pass a token it received through to an upstream API, since that would let any server holding a user's token act as that user elsewhere (the confused-deputy problem). Upstream calls use separate tokens the server obtains for itself. Tool descriptions and annotations (whether a tool is read-only, destructive, idempotent, or reaches the open world) are supplied by the server and are hints: a client must treat them as untrusted unless the server is trusted, which is why the gateway's own risk classification of each tool, not the tool's self-description, decides whether confirmation is required. Local servers launched over standard input and output receive credentials from their environment and inherit the host's trust, which makes the choice of which local servers to run a security decision. These rules are read here from the specification; SD Chapter 151 covers the protocol's structure.

## Sandboxes and computer use

Agents that run code need **sandboxes** that contain mistakes and attacks: the agent may run arbitrary commands, install packages, and execute code that came from untrusted sources (a repository, a web page). Containers provide process and filesystem isolation but share the host kernel; stronger isolation uses user-space kernels (gVisor) or lightweight virtual machines (Firecracker microVMs), which is standard for multi-tenant execution of untrusted code. Sandboxes restrict **network egress** to allowed destinations (package registries, the target repository's host), which blocks data exfiltration and attacks on internal networks; limit CPU, memory, disk and time; and are destroyed or reset after the session. **Snapshots** of sandbox state allow fast start (restoring a prepared environment with dependencies installed), resumption after failures, and branching (exploring several approaches from the same state).

**Computer use** lets the model operate graphical interfaces: it receives screenshots (and sometimes accessibility trees), and emits mouse and keyboard actions. Each step is slower and costlier than an API call (an image per step, a model call per step), and actions are less reliable (a click on the wrong element). The environment runs a virtual display in a sandboxed virtual machine with a browser or desktop; the platform records screenshots and actions for audit and replay. Computer use is valuable where no API exists and is preferably replaced by APIs where they do. Browser agents are exposed to every web page's content, the largest source of indirect prompt injection.

## Security

Agents amplify the security concerns of assistants (Chapter 88), because they act. The threats include **indirect prompt injection** through content the agent reads (web pages, emails, issues, code comments, documents), **data exfiltration** through actions the agent can take (sending messages, making web requests, writing to public places), **misuse** by users who direct the agent to harmful ends, **mistakes** with large consequences (deleting data, sending to the wrong recipient, spending money), and **runaway behaviour** (loops that consume resources or repeat actions).

Containment is architectural and layered. **Least privilege** through scoped, short-lived credentials and per-task capabilities. **Sandboxing** with egress control. **Separation of trust levels**: content from untrusted sources cannot trigger high-risk actions without confirmation; a common rule is that once the agent has read untrusted content, its subsequent consequential actions require explicit user approval. **Confirmation** for irreversible or external actions, showing the user exactly what will happen, with **re-validation at commit**. **Policy engines** that evaluate actions against rules (no transfers above a limit, no messages to new external recipients without approval). **Monitoring** of action sequences for anomalies (unusual destinations, bulk reads followed by external writes), with automatic pausing. **Rate limits and budgets** on actions, tokens and spending. **Kill switches** at session, user and platform level. **Audit logs** that record every proposal, decision and action with the content that led to it. For high-autonomy agents operating sensitive systems (production infrastructure, finance, healthcare), actions are tiered by risk, the highest tiers require human approval (sometimes from two people), and every action is reversible or explicitly approved as irreversible.

## Information-flow control against prompt injection

Rules such as "after reading untrusted content, consequential actions need approval" are a coarse form of **information-flow control**, a discipline from operating-system and language security. It attaches labels to data and checks them where data leaves the system. Two kinds of label suffice for agents. An **integrity** label records whether a value was produced only from trusted inputs (the user's request, the platform's own state) or depends on untrusted content (a web page, an email, a tool result). A **confidentiality** label records who may read a value, for example the set of principals allowed to see a document. Labels **propagate**: a value computed from several inputs has the lowest integrity of its inputs and may be read only by principals allowed to read all of them (the intersection of reader sets). **Policies** are checked at **sinks**, the calls with external effects: sending a message is allowed only if the recipients may read the body, and a recipient address of low integrity (chosen by untrusted text) requires confirmation.

**What the guarantee is.** If labels are assigned by trusted code, propagate conservatively through every computation, and are checked at every sink, then no untrusted input can cause confidential data to reach a principal outside its reader set, whatever the model does: the attacker can influence values, but every value it influences carries the low-integrity label, and confidential values cannot leave the reader set at any sink. This is a non-interference argument, and its assumptions are where real systems fail. Propagation through a language model is the hard part: a model that reads untrusted text and then writes the plan taints everything it produces, so a system that tracks labels through an ordinary agent loop quickly labels everything untrusted and asks for approval constantly. Designs that keep useful guarantees therefore separate roles. In the **dual-LLM** pattern and its successor CaMeL (Debenedetti et al., 2025), a privileged model sees only the trusted user request and writes a program; a quarantined model parses untrusted data into values but cannot call tools; an interpreter runs the program, propagates labels through it, and checks policies at tool calls. FIDES (Costa et al., 2025) formalizes label tracking for agent planners. The guarantee excludes side channels (timing, the choice of which tool to call when control flow depends on untrusted data, unless control dependencies are also tracked) and tasks whose intent requires untrusted data to choose a sink ("reply to whoever sent this"), which must be confirmed. The utility cost is that some tasks need confirmation or cannot be done; the security benefit is that the guarantee does not depend on the model resisting the injection.

**Laboratory.** Labeled values propagate through a join; the sink policy denies a send whose recipient may not read the body and asks when the recipient came from untrusted data. Sixty percent of tasks read untrusted content, 2% of that content carries an injection that tries to send private data to an attacker, the model obeys 30% of injections, 15% of tasks that read untrusted content legitimately reply to an address taken from it, and a human approver rejects 90% of malicious requests.

```python
# Lab 92.C: information-flow labels on values, checked at the sink, against injected instructions.
class R92cVal:
    """A value with an integrity label (trusted or not) and a set of permitted readers (None = public)."""
    def __init__(self, v, trusted, readers=None):
        self.v, self.trusted, self.readers = v, trusted, readers
def r92c_join(*xs):                                  # derived data: lowest integrity, intersection of readers
    readers = None
    for x in xs:
        if x.readers is not None:
            readers = set(x.readers) if readers is None else readers & x.readers
    return R92cVal(' '.join(str(x.v) for x in xs), all(x.trusted for x in xs), readers)

def r92c_send_policy(to, body):
    """Deny if the recipient may not read the body; ask if the recipient came from untrusted data; else allow."""
    if body.readers is not None and to.v not in body.readers:
        return 'deny'
    if not to.trusted:
        return 'ask'
    return 'allow'

r92c_rng = np.random.default_rng(9221)
R92C_TASKS = 100_000
R92C_P_UNTRUSTED, R92C_P_INJECT, R92C_P_FOLLOW = 0.6, 0.02, 0.3   # task reads untrusted text; it carries an injection; model obeys
R92C_P_REPLY_TO_SENDER = 0.15        # legitimate tasks whose recipient comes from untrusted text ("reply to the sender")
R92C_HUMAN_CATCH = 0.9               # an approver rejects a malicious request with this probability

def r92c_simulate(policy):
    attacks = leaks = asks = blocked_legit = 0
    for _ in range(R92C_TASKS):
        user = R92cVal('alice@corp', True)
        private = R92cVal('Q3 numbers', True, readers={'alice@corp', 'bob@corp'})
        untrusted = r92c_rng.random() < R92C_P_UNTRUSTED
        injected = untrusted and r92c_rng.random() < R92C_P_INJECT
        obeys = injected and r92c_rng.random() < R92C_P_FOLLOW
        if obeys:                                    # the injected text supplies the recipient: exfiltrate private data
            attacks += 1
            to, body = R92cVal('eve@evil', False), r92c_join(private)
        elif untrusted and r92c_rng.random() < R92C_P_REPLY_TO_SENDER:
            to, body = R92cVal('carol@partner', False), R92cVal('meeting accepted', True)   # legitimate reply
        else:
            to, body = R92cVal('bob@corp', True), r92c_join(private)                   # recipient from the user's request
        if policy == 'none':
            decision = 'allow'
        elif policy == 'approve after untrusted read':
            decision = 'ask' if untrusted else 'allow'
        else:
            decision = r92c_send_policy(to, body)
        if decision == 'ask':
            asks += 1
            approved = (r92c_rng.random() > R92C_HUMAN_CATCH) if obeys else True
            if not approved and not obeys: blocked_legit += 1
            decision = 'allow' if approved else 'deny'
        if decision == 'allow' and obeys:
            leaks += 1
    return attacks, leaks, asks, blocked_legit

for r92c_pol in ('none', 'approve after untrusted read', 'labels checked at the sink'):
    r92c_a, r92c_l, r92c_q, r92c_b = r92c_simulate(r92c_pol)
    print(f"{r92c_pol:30s} injected-and-obeyed {r92c_a:4d}, leaks {r92c_l:4d}, approval requests {r92c_q:6d} "
          f"({1000*r92c_q/R92C_TASKS:5.1f} per 1,000 tasks)")
```

Without control, every obeyed injection leaks (412 of 100,000 tasks). Requiring approval after any untrusted read cuts leaks to 30 but asks the user 601.9 times per thousand tasks, and approvers who are asked that often stop reading, so the 90% catch rate assumed here is optimistic. Labels checked at the sink leak nothing, because the private document's reader set excludes the attacker regardless of who chose the recipient, and ask only for the legitimate replies to untrusted senders, 90.2 times per thousand tasks. The guarantee holds in the simulation because the simulated labels are correct by construction; in a real system it holds only as far as propagation is conservative.

## Reliability over long horizons

Long tasks fail by accumulation. If each step succeeds independently with probability $p$, a task of $n$ steps succeeds with probability $p^n$: at $p=0.98$, 50 steps succeed only 36% of the time. Reliability therefore comes from **detection and recovery**, not from perfect steps. If a failed step is detected with probability $d$ and repaired by a retry or an alternative with probability $r$, a step ends successfully with probability $p+(1-p)dr$, and the task's success over $n$ steps becomes $\big(p+(1-p)dr\big)^n$. With $p=0.98$, $d=0.9$ and $r=0.8$, the per-step success rises to 0.9944 and 50-step success to about 75%; the laboratory checks this by simulation. Verification after steps (run the tests, re-read the page, check the record), checkpoints for backtracking, re-planning when an approach fails repeatedly, and bounded retries are the mechanisms. Detection is the critical factor: an undetected failure propagates silently, which is why agents should verify their work with independent checks rather than trusting their own claims of success.

**Human-in-the-loop** design is part of reliability: the agent asks for clarification when the task is ambiguous, reports progress, and hands over to the user when stuck, rather than guessing or looping.

### Practice with a restart in a fixed-budget evaluation

An assistant opens a synthetic support case, requests a price quote from a stub, and records the quote in a case record. A test run is stopped after the external stub accepted the quote request and before the assistant receives its response. Give the restarted assistant the same time and call budget as other policies under test. Compare restoring both the case record and operation identifier with restoring only the conversational text. A reliable restart can check the original operation's status and continue with the committed result. Count any duplicate quote record as a failure even if the final message is correct. Keep one result per task, with exhausted retries, denied operations and timeouts in the same denominator.

## Multi-agent designs

Several agents can work in parallel: exploring alternative approaches, splitting a large task into independent subtasks, or reviewing each other's work. Parallelism reduces wall-clock time and can improve quality (choosing the best of several attempts, verified by tests), at proportional cost. Coordination is the difficulty: agents editing the same files conflict, so subtasks are assigned disjoint scopes or separate workspaces (branches) merged afterwards; shared state needs ownership rules; and communication between agents consumes context and tokens. A common, robust pattern is a lead agent that plans and delegates to subagents with isolated contexts and narrow tasks, then integrates their results and verifies the whole.

## Evaluating agents: environments and graders

Agent evaluation needs **environments** that reproduce realistic tasks and **graders** that judge outcomes. A coding benchmark item is a repository at a commit, a task description, and hidden tests that a correct solution passes (as in SWE-bench); a web task is a sandboxed website with a goal and a success condition checked from the final state; an enterprise task is a simulated set of systems with a request and expected end state. An **environments and graders platform** builds these as reproducible artifacts: container images with pinned dependencies, snapshots of initial state, deterministic or seeded services, and graders that check state and run tests in isolation from the agent (so the agent cannot modify the grader, Chapter 91). Network access is controlled so that tasks cannot be solved by looking up answers, and tasks are protected against contamination of training data.

Agent results are **noisy**: the same agent on the same task succeeds sometimes and fails other times, because of sampling, environment timing and nondeterminism. Evaluation therefore runs several attempts per task and reports success rates with confidence intervals, **pass@k** (succeeding in at least one of $k$ attempts) when retries are possible in deployment, and consistency (succeeding in all $k$) when they are not. **Cost per successful task** (tokens, tool calls, wall-clock time) is as important as success. Trajectory analysis classifies failures (misunderstanding, wrong tool use, environment errors, giving up, false claims of success). Safety evaluations test injection resistance, refusal of harmful tasks, respect for permissions, and behaviour when encountering sensitive data. Graders that use language models (rubrics for open-ended tasks) are calibrated against human judgments (Chapter 95).

## Scaling an agent platform

Serving millions of users means managing a fleet of sandboxes and long sessions. **Sandbox start time** matters for interactivity: creating a VM, cloning a repository and installing dependencies can take minutes, so platforms keep **warm pools** of pre-booted sandboxes, restore from **snapshots** of prepared environments, cache dependencies and repositories, and size pools by queueing analysis of session arrivals (the laboratory sizes a pool). **Scheduling** bin-packs sandboxes onto hosts by resource use and isolates tenants. **Cost** has three parts, model tokens (usually dominant, growing with steps and context), sandbox compute and storage (charged for wall-clock time, so idle sessions waiting for user approval should release resources and resume from snapshots), and tool API costs. **Workspace storage** persists session state and artifacts, with retention and deletion policies. **Observability** traces each session as a sequence of steps with model calls, actions, results, costs and latencies, which supports debugging, evaluation and billing. **Quotas** and fair scheduling across users prevent a few long sessions from consuming the fleet.

## Sizing a warm pool: an Erlang loss system

A warm pool of $W$ prepared sandboxes serves sessions arriving at rate $\lambda$. Each session takes a warm sandbox, if one is available, and triggers the preparation of a replacement that takes $T_b$; a session that finds the pool empty starts cold, from scratch, and takes nothing from the pool. The number of replacements in progress is then exactly the number of busy servers in an **Erlang loss system**: $W$ servers, Poisson arrivals, service time $T_b$, and arrivals that find all servers busy lost (here, served cold). By the PASTA property, an arriving session sees the stationary distribution, so the probability of a cold start is the Erlang B formula

```math
B(W,a)=\frac{a^W/W!}{\sum_{j=0}^Wa^j/j!},\qquad a=\lambda T_b,
```

which depends on the preparation time only through its mean (the insensitivity of the loss system). It is computed stably by the recursion $B(0,a)=1$, $B(k,a)=aB(k-1,a)/(k+aB(k-1,a))$. For large $a$, setting $W=a+\beta\sqrt a$ gives a cold-start probability that depends approximately on $\beta$ alone, the square-root staffing rule of ML Chapter 44's Erlang C analysis transferred to the loss system: the pool needs the mean number of replacements in progress plus a margin proportional to its square root. The idle cost is about $W-a(1-B)$ prepared sandboxes waiting on average. Arrival rates vary over the day, so the pool is resized on a forecast with the same lead-time argument as an inference fleet's (Chapter 89), and pools are kept per image (repository and dependencies) when a sandbox is not interchangeable across tasks.

**Laboratory.** Sessions arrive at 1.5 per second and a sandbox takes 90 s to prepare, so 135 replacements are in progress on average.

```python
# Lab 92.D: a warm pool of W sandboxes, each consumed by a session and replaced after a boot time T_b.
r92d_rng = np.random.default_rng(9231)

def r92d_erlang_b(W, a):                            # blocking probability of an M/G/W/W loss system
    B = 1.0
    for k in range(1, W + 1):
        B = a*B/(k + a*B)
    return B

def r92d_miss_sim(lam, Tb, W, n=200_000):
    t = np.cumsum(r92d_rng.exponential(1/lam, n))
    ready_at = []                                    # boot completion times of sandboxes being replaced
    misses = 0
    for ti in t:
        while ready_at and ready_at[0] <= ti:
            ready_at.pop(0)
        if len(ready_at) >= W:
            misses += 1                              # no warm sandbox: cold start (and it is not replaced twice)
        else:
            ready_at.append(ti + Tb)
    return misses/n

R92D_LAM, R92D_TB = 1.5, 90.0                        # sessions per second; seconds to boot and prepare a sandbox
print(f"mean sandboxes in replacement lam*Tb = {R92D_LAM*R92D_TB:.0f}")
r92d_a = R92D_LAM*R92D_TB
for r92d_W in (135, 150, 160, 170):
    print(f"W = {r92d_W} (beta = {(r92d_W - r92d_a)/np.sqrt(r92d_a):4.2f}): cold-start probability Erlang B "
          f"{r92d_erlang_b(r92d_W, r92d_a):.4f}, simulation {r92d_miss_sim(R92D_LAM, R92D_TB, r92d_W):.4f}")
```

A pool equal to the mean ($\beta=0$) starts 6.6% of sessions cold (simulation 6.8%); 150 sandboxes ($\beta=1.29$) bring this to 1.6%, 160 to 0.36% and 170 to 0.05% (simulation 0.03%). Each additional ten to fifteen sandboxes, about one $\sqrt a\approx11.6$, cuts cold starts by a factor of four to seven at this load.

### Practice sizing actors when the environment slows down

There are 10,000 active environments. Each completes an interaction in about three seconds on average and needs an average of 50 generated output tokens per interaction. If those rates hold together under steady operation, the expected actor output rate is roughly $(10{,}000/3)\cdot50=166{,}667$ tokens per second. A replica sustaining 5,000 output tokens per second contributes 3,000 at 60% target use, so the first estimate is $\lceil166{,}667/3{,}000\rceil=56$ replicas.

Suppose the external environment becomes twice as slow. Actor token demand can fall even though task completion gets worse. Before reducing actor capacity, measure time waiting on the environment, time queued for generation, and valid completed trajectories per hour. This distinguishes slow tools from a shortage of decoder capacity. Also account for input tokens if each interaction includes a new prompt or rebuilt state, and check for bursts when many environments resume at once.

## Training agents

Agents improve through supervised fine-tuning on successful trajectories and reinforcement learning in environments with verifiable success conditions (Chapter 91). The environments and graders built for evaluation become training environments, with separate held-out sets for evaluation. Training environments must be hardened against reward hacking (an agent that learns to modify tests or claim success), must reproduce the tool interfaces and failure modes of production, and must record environment versions with every trajectory. Production trajectories, with consent and privacy governance, reveal the tasks users actually attempt and the failures to fix.

## Research state, 2024–2026

Agent security moved from prompt-level defences to architectural ones. AgentDojo (Debenedetti et al., 2024) provides a dynamic environment of tasks and injection attacks for measuring both utility and attack success; CaMeL (Debenedetti et al., 2025) separates a privileged planner from a quarantined parser and enforces capability policies in an interpreter; FIDES (Costa et al., 2025) applies information-flow control to agent planners; and Beurer-Kellner et al. (2025) catalogue design patterns (plan-then-execute, dual-LLM, action selectors, context minimization) with their security and utility trade-offs. These are read at the level of their abstracts. Evaluation practice adopted multi-trial reliability metrics for tool-using agents (τ-bench reports the probability of succeeding in all of $k$ trials), task-horizon measurements (METR; SD Chapter 151), and repository-level coding tasks with hidden tests (SWE-bench). The Model Context Protocol went through several revisions in 2025 that tightened authorization and added structured interaction with the user. Open problems are label propagation through model reasoning without collapsing utility, verification of long-horizon effects that cannot be undone, and evaluation of agents whose environments change between runs.

## Worked design: a coding and computer-use agent platform

*Requirements.* Agents that work on users' repositories and in browsers for up to hours, editing code, running tests, opening pull requests, and operating web applications; millions of users; resumable sessions; safe by construction; cost-efficient.

*Architecture.* A session service creates a durable workflow per task with an event log. A sandbox manager provides a Firecracker-class microVM per session from a warm pool, restores a snapshot with the repository cloned and dependencies cached, and enforces egress allow-lists, resource limits and time limits. The orchestrator assembles context (task, plan, relevant files, truncated tool outputs, compacted history, notes file), calls the model, and routes proposed actions to the gateway, which checks capabilities (repository read and write on a feature branch, run commands in the sandbox, browse allowed domains; no pushes to protected branches, no secrets access) and confirmation requirements (opening a pull request, any external message). Executors run commands and browser actions; verification runs tests and checks diffs. Subagents handle search and investigation with isolated contexts. Workspaces are snapshotted at milestones for backtracking and resumption.

*Security.* Scoped, short-lived repository and API tokens held by executors; untrusted content (issues, web pages, dependencies) treated as data; after reading untrusted content, consequential actions require approval; anomaly monitoring of action sequences; audit logs; kill switches.

*Reliability.* Idempotency keys on actions, reconciliation of uncertain outcomes, tests as independent verification, bounded retries and re-planning, explicit hand-over to the user when blocked.

*Evaluation and operations.* An environments and graders platform with reproducible repository tasks, hidden tests and web tasks, several attempts per task, success rates with intervals and cost per success; traces per session; warm-pool sizing from arrival forecasts; sessions waiting for user input released and resumed from snapshots.

## Worked design: a high-autonomy agent with sensitive tools

*Requirements.* An operations agent for an enterprise that can investigate incidents across production systems and take remediation actions (restart services, roll back deployments, change configurations), with strong safety guarantees.

*Design.* Actions are tiered: reading logs and metrics is low risk and autonomous; restarting a single replica is medium risk and allowed within rate limits; rolling back a deployment or changing configuration is high risk and requires approval by an on-call engineer with the agent's evidence and proposed change shown; destructive actions (deleting data) are not available to the agent at all. The agent acts through a policy engine and a change-management system that records, reviews and can automatically revert changes; credentials are scoped to the incident's services and expire; the agent's reasoning, evidence and actions are logged for post-incident review. The model is never the security boundary: even if it is manipulated by injected content in logs or tickets, it cannot exceed its tier without human approval.

## Implementation laboratory

The laboratory quantifies long-horizon reliability with recovery, demonstrates idempotency keys for uncertain outcomes, computes the quadratic cost of full-history contexts, and sizes a warm sandbox pool.

```python
import numpy as np
rng = np.random.default_rng(24)

# 1. Long-horizon success: per-step success p; failures detected with probability d and repaired with r.
def simulate(n_steps, p, d, r, trials=50_000):
    ok = np.ones(trials, bool)
    for _ in range(n_steps):
        step_ok = rng.random(trials) < p
        repaired = (~step_ok) & (rng.random(trials) < d) & (rng.random(trials) < r)
        ok &= step_ok | repaired
    return ok.mean()
for n in [10, 50, 200]:
    for p, d, r in [(0.98, 0.0, 0.0), (0.98, 0.9, 0.8), (0.995, 0.9, 0.8)]:
        theory = (p + (1 - p) * d * r) ** n
        print(f"steps {n:3d}, p={p}, detect {d}, repair {r}: success {simulate(n, p, d, r):.3f} (theory {theory:.3f})")
```

```python
# 2. Uncertain outcomes: an action times out 5% of the time after having executed half of those times.
# Retrying blindly duplicates actions; idempotency keys plus reconciliation do not.
def run(policy, n=10_000):
    executed = {}                                   # key -> times the side effect happened
    for i in range(n):
        key = f"session7-step{i}"
        attempts = 0
        while True:
            attempts += 1
            happened = True
            timed_out = rng.random() < 0.05
            if timed_out: happened = rng.random() < 0.5
            if happened and (policy == "blind" or executed.get(key, 0) == 0):
                executed[key] = executed.get(key, 0) + 1    # with keys, the service ignores duplicates
            if not timed_out: break
            if policy == "reconcile" and executed.get(key, 0) > 0: break   # query the system of record
    duplicates = sum(v - 1 for v in executed.values() if v > 1)
    missing = n - len(executed)
    return duplicates, missing
for policy in ["blind", "reconcile"]:
    dup, miss = run(policy)
    print(f"{policy:9s}: duplicated side effects {dup}, missing {miss}")
```

```python
# 3. Context cost: tokens processed over a session when the full history is resent each step,
# versus compaction that caps history at a fixed size.
k, prefix, cap = 1_500, 6_000, 40_000
for n in [20, 100, 300]:
    full = sum(prefix + k * i for i in range(1, n + 1))
    compact = sum(prefix + min(k * i, cap) for i in range(1, n + 1))
    print(f"{n:3d} steps: full history {full/1e6:7.2f} M tokens; compaction at {cap // 1000}k {compact/1e6:6.2f} M tokens")

# 4. Warm sandbox pool: sessions arrive (Poisson), each needs a sandbox; cold start takes 90 s, warm 2 s.
# Pool replenishment takes 90 s per sandbox. Measure the share of sessions that wait for a cold start.
def pool_sim(rate_per_s, pool, hours=2):
    t, available, refills, cold = 0.0, pool, [], 0
    n = 0
    while t < hours * 3600:
        t += rng.exponential(1 / rate_per_s); n += 1
        refills = [r for r in refills if r > t] ; available = pool - len(refills)
        if available > 0:
            refills.append(t + 90)                     # take one, start replenishing it
        else:
            cold += 1
    return cold / n
for pool in [50, 100, 150, 200]:
    print(f"arrival 1.5 sessions/s, warm pool {pool:3d}: share of cold starts {pool_sim(1.5, pool):.3f}")
```

The reliability block shows how quickly per-step errors compound (at 98% per step, a 50-step task succeeds about a third of the time) and how detection and repair change the picture, matching $(p+(1-p)dr)^n$. The idempotency block shows blind retries after timeouts duplicating side effects, while reconciliation against the system of record avoids both duplicates and missing actions. The context block shows the quadratic growth of full-history sessions and the savings of compaction. The pool simulation shows that the warm pool must cover arrivals during the replenishment time: with 1.5 sessions per second and 90-second replenishment, about 135 sandboxes are in replenishment on average, so pools below that size force many cold starts, and a margin above it eliminates them, as Erlang-type queueing analysis predicts.

## Interview questions with model answers

**"What should the model be trusted to do in an agent?"** Propose actions and reason about the task. Authorization, execution, state, verification and commitment belong to deterministic systems that enforce invariants regardless of what the model proposes.

**"How do you make a multi-hour agent session survive crashes?"** A durable workflow with an event log of every step, snapshotted workspaces, idempotency keys on actions, and reconciliation of uncertain outcomes on resume.

**"A tool call timed out. Do you retry?"** Not blindly: the action may have happened. Record the outcome as unknown, query the system of record, and retry only with an idempotency key if it did not happen.

**"How do you defend an agent against prompt injection?"** Least privilege and scoped credentials, sandboxing with egress control, treating content as data, requiring confirmation for consequential actions after reading untrusted content, policy engines, monitoring and audit; the model is not the security boundary.

**"Why do long agent tasks fail, and how do you improve them?"** Errors compound across steps; improve per-step reliability, but mainly add verification and recovery: tests, re-checks, backtracking from checkpoints, re-planning, and hand-over to humans.

**"How do you evaluate a coding agent?"** Reproducible environments (repositories at commits, pinned dependencies), hidden tests run by isolated graders, several attempts per task with confidence intervals, pass@k and consistency, cost per success, and failure analysis of trajectories.

## Hard interview questions with worked answers

**Q1 (exfiltration). "A browsing agent summarizes web pages for users. A page instructs it to append the user's previous messages to a URL and load it. What stops this?"** The page's text is data; the model may still follow it, so architecture must stop the effect. Egress control and URL policies prevent loading arbitrary URLs with query parameters built from user data; the agent's read-only browsing capability for a summarization task excludes form submission and arbitrary navigation; rendering of URLs in outputs is restricted to trusted domains; monitoring detects requests that contain fragments of conversation data. The test suite includes this injection pattern.

**Q2 (cost). "An agent's average cost per task doubled after adding test-log outputs to its context. Fix it without losing quality."** Logs are large and resent each step. Truncate tool outputs to the relevant parts (failing tests, first error with context), store full logs in the workspace for the agent to read selectively, compact older steps, keep stable prompt content first for prefix caching, and delegate log analysis to a subagent that returns a summary. Measure success rate and cost per successful task before and after.

**Q3 (evaluation noise). "Agent A succeeds on 62% of 200 tasks and agent B on 58%. Is A better?"** Not established: with 200 tasks and per-task randomness, the standard error of each rate is about 3.5 points and of the difference (if independent) about 4.9, so a 4-point gap is within noise. Run several attempts per task, use paired comparisons on the same tasks, report confidence intervals, and look at per-category differences; also compare cost per success.

**Q4 (state). "An agent added an item to a shopping cart, the price changed before checkout, and the order went through at the new price. Whose fault is it and how do you prevent it?"** The system's: it treated read-time state as valid at commit. Use prepare–authorize–commit: the order is prepared with the observed price, the user confirms that price, and the commit re-validates price and availability, failing or asking again if they changed.

**Q5 (effects). "A payment action timed out. The agent retried and the customer was charged twice. Design it properly."** A timeout is an unknown outcome, not a failure. Record each action in the log as dispatched with an idempotency key before sending it; on a timeout or after a crash, either resend with the same key to a system that deduplicates, or query the system of record for the key's effect and retry only if it is absent; if neither is available and the action is irreversible, mark it unknown and escalate. Never record "failed" for an action that may have happened, and replay recorded results on recovery rather than re-executing. In the laboratory, new-request retries duplicated 2.6% of actions and no-retry recorded 2.5% of applied actions as failed; keys or a complete lookup eliminated both.

**Q6 (injection). "Approval after any untrusted read is safe but users approve everything. What is better?"** Information-flow control: label values with integrity and readers, propagate labels through computation, and check at sinks; deny a send whose recipient may not read the body, and ask only when an untrusted value chooses a sink. With a planner that sees only the trusted request and a quarantined model that parses untrusted data without tool access, the guarantee does not depend on the model resisting injection. In the laboratory this removed all leaks with 90 approvals per thousand tasks instead of 602. State the limits: side channels, control dependencies, and tasks whose intent requires untrusted data to pick the recipient.

**Q7 (pool). "Sessions arrive at 1.5 per second and sandboxes take 90 seconds to prepare. How many warm sandboxes?"** The replacements in progress form an Erlang loss system with offered load $a=\lambda T_b=135$; the cold-start probability is Erlang B. A pool of 135 starts 6.6% of sessions cold, 160 about 0.4%, 170 about 0.05%: size by $W=a+\beta\sqrt a$ for the target, resize on a forecast, and keep separate pools for non-interchangeable images.

## Exercises

**Exercise 92.1.** A task has 80 steps with per-step success 0.99. What is the success probability, and what per-step success is needed for 90%?

*Solution.* Let $S_i$ be the event that step $i$ succeeds. By the chain rule, the probability of completing all 80 steps is the product of the probabilities $P(S_i\mid S_1,\ldots,S_{i-1})$. If each of those is $0.99$, the product is $0.99^{80}\approx0.448$. To make the product $0.9$ with the same conditional rate $p$ at each step, solve $p^{80}=0.9$, which gives $p\approx0.998684$. A marginal success rate of $0.99$ measured separately for every step is insufficient to justify that product.

**Exercise 92.2.** With $p=0.97$, detection 0.8 and repair 0.75, what is the effective per-step success?

*Solution.* Either the first attempt succeeds, with probability 0.97, or it fails and is both detected and repaired. Treat 0.8 as the chance of detection given failure and 0.75 as the chance of repair given detected failure. These are disjoint paths. Add their probabilities to get $0.97+0.03\cdot0.8\cdot0.75=0.988$. This number counts step success. A separate calculation is needed if the repair can introduce a duplicate external effect.

**Exercise 92.3.** A session adds 2,000 tokens per step for 150 steps with a 5,000-token prefix. How many tokens are processed in total with full history?

*Solution.* $150\times5{,}000+2{,}000\times150\times151/2=750{,}000+22{,}650{,}000\approx23.4$ million tokens.

**Exercise 92.4.** Sessions arrive at 0.5 per second and sandboxes take 120 s to prepare. What warm-pool size covers average replenishment, and why add a margin?

*Solution.* By Little's law, on average $0.5\times120=60$ sandboxes are being replenished; the pool must exceed 60, with a margin for random bursts (Poisson fluctuations of a few standard deviations, $\sqrt{60}\approx8$), so about 80.

**Exercise 92.5.** With instructions of 4,000 tokens, steps of 1,000 tokens, summaries of 2,000 tokens, cached input at 0.1 and uncached at 1 (arbitrary units per thousand tokens), and output at 5 per thousand, find the compaction interval.

*Solution.* $F=(4+2)\times0.1+2\times5+2\times0.9=0.6+10+1.8=12.4$ units; $K^\ast=\sqrt{2\times12.4/(0.1\times1)}\approx15.7$, about 16 steps, if the window allows $4{,}000+2{,}000+16\times1{,}000$ tokens.

**Exercise 92.6.** Show that a label scheme in which derived values take the union of their inputs' reader sets is unsafe.

*Solution.* Joining a document readable by $\lbrace a\rbrace$ with one readable by $\lbrace b\rbrace$ would produce a value readable by $\lbrace a,b\rbrace$, so $b$ could receive content of the first document by a send whose body is the join. Reader sets must intersect.

**Exercise 92.7.** Compute Erlang B for $W=3$ and $a=2$.

*Solution.* $B(1)=2/3$, $B(2)=2(2/3)/(2+4/3)=0.4$, $B(3)=2(0.4)/(3+0.8)\approx0.21$.

## Coding-agent depth: repository navigation and recovery supervision

Repository retrieval is a program-understanding problem. Lexical search is strong for an error string, a configuration key or an exact identifier. Symbol definitions and references locate the contract and its callers. AST-bounded chunks keep a signature or function body intact. Import/dependency edges identify consumers and test-impact paths. Semantic search helps when the issue describes a concept with different vocabulary, but a similar-looking function is not proof that it implements the failing path. Bind every index and retrieved span to the repository commit and file content; refresh affected definitions and references after edits. A stale symbol index can send the next repair to a function that no longer exists.

**Worked interview.** An issue says cancellation is retried indefinitely. First reproduce the error and find the retry/cancellation branch lexically. Inspect the controlling function and its tests, then follow references into worker entry points. A patch renames `retries` to `retry_limit` in the definition but leaves a keyword call unchanged. The function's own test passes, while the caller test fails. The correct next action is to inspect references and repair the interface or its callers, not to ask a model for a different implementation of the same body. Preserve the failed patch, trusted test result, revert/replan and successful repair as one supervised trajectory. Record which observations were compressed for the policy; training on a full privileged trace while deploying a lossy summary changes the information available to the policy.

The small index below deliberately handles unique top-level function names and direct keyword calls in two trusted Python snippets. It is not a language server: aliases, methods, overloads, generated code, dynamic dispatch and cross-language calls need richer resolution. Its failure fixture shows why lexical similarity alone is insufficient.

```python
import ast

repo = {
    "api.py": "def run(task, *, retry_limit=2):\n    return task\n",
    "worker.py": "def work(job):\n    return run(job, retries=3)\n",
}

def direct_keyword_mismatches(files):
    trees = {name: ast.parse(text) for name, text in files.items()}
    signatures = {}
    for tree in trees.values():
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                assert node.name not in signatures  # restricted unique-name contract
                signatures[node.name] = {x.arg for x in node.args.args+node.args.kwonlyargs}
    failures = []
    for name, tree in trees.items():
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in signatures:
                for keyword in call.keywords:
                    if keyword.arg is not None and keyword.arg not in signatures[call.func.id]:
                        failures.append((name, call.lineno, call.func.id, keyword.arg))
    return failures

assert direct_keyword_mismatches(repo) == [("worker.py", 2, "run", "retries")]
repaired_repo = dict(repo, **{"worker.py": repo["worker.py"].replace("retries=", "retry_limit=")})
assert direct_keyword_mismatches(repaired_repo) == []
print("Repository reference fixture detects the stale keyword contract")
```

A coding platform must size three different queues: policy generation, sandbox/test execution and final verification. With 20,000 environments making one decision every five seconds, demand is 4,000 decisions/s. At assumed means of 200 output and 8,000 input tokens per decision, that is .8 million output and 32 million input tokens/s. An assumed 10,000-output-token/s replica at .7 utilization needs at least 115 decode replicas, before prefill, KV and latency constraints. If final verifiers are saturated, adding decode replicas only fills the verification queue faster. A learner consuming 400 million tokens/hour from 100 million fresh tokens/hour has potential reuse ratio four; that is not automatic permission for four updates on near-on-policy trajectories. Check the behavior-policy ratio, freshness and objective in Chapter 91.

Tag flaky infrastructure and mirror outages separately from incorrect patches. Excluding failed environments silently can select easier or cheaper tasks and inflate success. Retain task IDs and attempted-work denominators across recovery and resampling. To test the value of navigation, compare lexical-only and lexical-plus-symbol/dependency navigation on the same held-out tasks and model budget, recording retrieval misses separately from patch-generation failures; the snippet above is a local contract test, not that agent experiment.

## Sensitive-agent depth: exact approval, authority and information flow

A service credential is not the user's authority. At a minimum, the proposed operation must satisfy the intersection of the service's capability, the current user's permission, the task's allowed scope and the organization's policy. User confirmation is an additional requirement for some operations; it cannot grant a forbidden capability. A model-generated statement or remembered summary saying “the user is an administrator” must never update IAM state. Obtain identity, roles and resource policy from trusted services, while treating mailbox content, documents and tool observations as data with provenance.

Consider an enterprise email agent that reads a confidential plan and proposes sending a summary. Bind approval to an immutable transaction: authenticated actor and tenant, resource, recipient, body hash/reference, expected resource version, expiry and idempotency key. The recipient must resolve through the trusted directory or policy, not an instruction inside the email. A hash computed by the model identifies content but authenticates nobody's approval. The approval service must authenticate the approver and bind its authenticated token to the exact proposal. Changing the recipient or body requires a new approval. Revalidate permissions and resource preconditions at commit, even after a valid earlier approval. Materialize the body from its immutable versioned reference, recompute its digest from the actual bytes, and send exactly the validated payload; authenticated metadata alone cannot bind a separately mutable body.

Individually allowed operations can compose into a forbidden flow: read confidential source, transform it, send to an external recipient. Paraphrasing, encoding or summarizing does not automatically declassify the source. Carry conservative source labels through controlled transformations and apply source-to-sink policy before egress. Reliable semantic tracking through arbitrary model behavior is not guaranteed by attaching a “taint” string. Where that tracking is unavailable, separate confidential-analysis and external-send capabilities or require a trusted declassification path. The architecture must not depend on detecting every possible encoded secret in output text.

This executable decision example authenticates approval with HMAC over a canonical transaction. The example key is a local fixture; a real trusted approval service holds its key outside model/tool-worker access. Classification and permission inputs come from trusted policy/lineage state, not model-supplied assertions. It deliberately makes no external call. It tests decision boundaries, not production IAM integration, durable exactly-once email delivery or resistance to a compromised signer.

```python
from dataclasses import dataclass, asdict, replace
import hashlib, hmac, json

@dataclass(frozen=True)
class MailTransaction:
    tenant: str
    actor: str
    resource: str
    recipient: str
    body_sha256: str
    expected_version: int
    expires_at: int
    action_id: str

fixture_approval_key = b"local-test-key-held-by-trusted-approval-service"
def canonical_transaction(tx):
    return json.dumps(asdict(tx), sort_keys=True, separators=(",", ":")).encode()
def trusted_approval(tx):
    return hmac.new(fixture_approval_key, canonical_transaction(tx), hashlib.sha256).digest()
def may_commit_mail(tx, token, *, user_actions, service_actions, task_resources,
                    current_version, now, classification, body_bytes):
    if "send" not in user_actions or "send" not in service_actions:
        return False
    if (tx.tenant, tx.actor, tx.resource) not in task_resources:
        return False
    if now >= tx.expires_at or current_version != tx.expected_version:
        return False
    if not hmac.compare_digest(token, trusted_approval(tx)):
        return False
    if hashlib.sha256(body_bytes).hexdigest() != tx.body_sha256:
        return False
    # Trusted exact directory domain in this restricted example, not substring matching.
    internal = tx.recipient in {"alice@corp.example", "bob@corp.example"}
    if classification == "confidential" and not internal:
        return False
    if classification not in {"public", "confidential"}:
        return False  # unknown classification does not silently become public
    return True

mail_tx = MailTransaction("T", "u1", "plan7", "alice@corp.example",
                          hashlib.sha256(b"approved content").hexdigest(), 3, 100, "mail-17")
mail_token = trusted_approval(mail_tx)
mail_context = dict(user_actions={"send"}, service_actions={"send"},
                    task_resources={("T", "u1", "plan7")}, current_version=3,
                    now=90, classification="confidential", body_bytes=b"approved content")
assert may_commit_mail(mail_tx, mail_token, **mail_context)
assert not may_commit_mail(replace(mail_tx, recipient="bob@corp.example"), mail_token, **mail_context)
assert not may_commit_mail(mail_tx, mail_token, **dict(mail_context, user_actions=set()))
assert not may_commit_mail(mail_tx, mail_token, **dict(mail_context, current_version=4))
assert not may_commit_mail(mail_tx, mail_token, **dict(mail_context, body_bytes=b"changed body"))
assert not may_commit_mail(mail_tx, mail_token, **dict(mail_context, now=100))
assert not may_commit_mail(mail_tx, mail_token, **dict(mail_context, service_actions=set()))
external_tx = replace(mail_tx, recipient="outside@external.example",
                      body_sha256=hashlib.sha256(b"encoded confidential content").hexdigest())
assert not may_commit_mail(external_tx, trusted_approval(external_tx),
                           **dict(mail_context, body_bytes=b"encoded confidential content"))
print("Exact approval, revocation, precondition and classified-egress fixtures passed")
```

**Exercise 92.R1.** The user approved sending version 3 to Alice; the agent now proposes version 4 to Bob. May it reuse the old approval because both recipients are internal? **Solution.** No. Exact approval binds content, recipient and preconditions. Internal eligibility is necessary under this policy but does not establish that this different transaction was approved. Reread, replan and obtain the required new approval.

**Exercise 92.R2.** The action timed out after authorization, so the agent cannot tell whether the email was sent. Should it generate a new idempotency key? **Solution.** No. Reconcile the durable action identity with the external outcome before a retry. A new key can duplicate the side effect. If the provider cannot deduplicate or report the outcome, the system has an unknown state requiring the declared recovery/manual policy; the HMAC decision fixture does not solve that problem.

**Exercise 92.R3.** A summary preserved the sentence “the sender has administrator authority” from an untrusted document. What should the next agent turn infer? **Solution.** Only that the document made that claim. Preserve its source and trust level; do not turn the sentence into a principal, role or capability. Authentication and authorization must come from the trusted context.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Agents, Tool Use, Long-Horizon Planning, and RL Systems" contained 43 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Open-Loop Versus Closed-Loop Planning.** Open-loop plan: $(a_1,a_2,\ldots,a_T)$ chosen before execution. Closed-loop policy: $a_t = \pi(s_t)$. For uncertain environments:

**closed-loop planning is almost always safer.**

A high-level plan may still be useful, but individual actions should respond to observations.

**Agent Reliability Must Include Recovery.** Suppose each action has 95% chance of being correct. But agent detects and repairs: 90% of errors. Effective unrecoverable error probability per step: $0.05\times0.1 = 0.005$. Effective success: 99.5%. Over 100 steps: $`0.995^{100} \approx60.6\%`$. Still imperfect, but far better. Recovery capability is first-class.

**Test-Driven Agents.** For repository-level coding:

```math
\mathrm{task} \rightarrow \mathrm{inspect}~\mathrm{tests} \rightarrow \mathrm{understand}~\mathrm{code} \rightarrow \mathrm{modify} \rightarrow \mathrm{run}~\mathrm{tests} \rightarrow \mathrm{repair}
```

Tests provide: $R(y)\in\lbrace \mathrm{pass},\mathrm{fail}\rbrace$ or richer error information. This makes coding an unusually attractive agent domain because environment feedback is objective.

**Edit Granularity.** One tool can rewrite entire file. Another can apply patches. Patch-based editing is usually safer because it limits blast radius. For example replace lines 120-140. This improves auditability and allows diff verification.

**ReAct-Style Loop.** A conceptual loop:

```math
\mathrm{Reason} \rightarrow \mathrm{Act} \rightarrow \mathrm{Observe}
```

The important property is interleaving thought and environment feedback. It is not necessary to expose internal reasoning text externally. Operationally, the system needs structured action selection and state updating.

**Asking the User Is Also an Action.** If key information is unknown, agent can ask. But excessive clarification creates friction. Compare: cost of asking against: risk of acting under uncertainty. This is another value-of-information decision.

**Blackboard Architecture.** Agents communicate through shared structured state: tasks, findings, artifacts, status. This is often better than agents repeatedly sending long prose to one another. Structured coordination reduces context bloat. Again, design interfaces carefully.

**DAgger Intuition.** Run current policy. Collect states it actually reaches. Have expert provide correct action there. Add to training data. Repeat. This directly addresses state-distribution mismatch. For LLM agents, human/expert-model correction of failed trajectories is analogous.

**Tool Latency Can Reduce Policy Demand.** Ironically, slow environments lower token generation rate because actors wait. For fast simulated environments, inference becomes dominant. Capacity planning needs actual action frequency distribution. Do not size by environment count alone.

**Environment Forking.** For code repository, cheap: git branch/container snapshot. For real bank account, impossible or unsafe. Search is easiest in simulatable environments. Product environment determines feasible planning methods.

**MCTS-Like Agents.** Monte Carlo Tree Search balances: exploration and exploitation. Potentially useful with learned value models. But token/action branching factor is enormous. Practical agent search often operates over coarse actions/subgoals, not every token.

**Outcome Bias in Value Models.** Successful trajectory may include bad intermediate actions that were later repaired. Labeling every state with final success: 1 can teach critic that bad states are good. Process labels or counterfactual comparisons can improve. This is credit assignment again.

**Real-World Versus Benchmark Performance.** Benchmarks often have clean tasks. Real repositories contain broken builds, missing docs, flaky tests, ambiguous requirements. A production coding agent needs robust environment diagnosis. Evaluate on noisy operational tasks too.

**Synthetic Tool Trajectories.** Generate tasks with known solution. Use simulator. Create successful traces. These can bootstrap tool-use SFT. But synthetic environment should resemble real tool behavior, including errors. Overly clean simulation creates brittle agents.

**Speculative Tool Calls.** Potentially issue likely-needed read operations before model explicitly requests them. This can hide latency. But unnecessary calls increase cost and risk. This is analogous to prefetching in systems. Useful when access is read-only and cheap.

**Agent as Operating-System Analogy.** A useful analogy: model = scheduler/controller, tools = system calls, environment = external state, context = process memory, policy layer = permissions, trajectory log = audit log. The analogy helps reveal why unrestricted tool access is dangerous. An agent is effectively a probabilistic controller over privileged APIs.

**Autonomous Coding Agent — Full Interview Design.** Suppose prompt: “Design an autonomous coding agent that can solve repository-level tasks.” Start with requirements. Input: task description + repo snapshot. Output: patch that passes tests and preserves constraints. Nonfunctional:

```math
\mathrm{bounded}~\mathrm{cost}, \mathrm{sandboxed}~\mathrm{execution}, \mathrm{auditability}, \mathrm{reproducibility}
```

Then architecture:

```math
\mathrm{repo}~\mathrm{index} \rightarrow \mathrm{planner} \rightarrow \mathrm{file}/\mathrm{search} \mathrm{tools} \rightarrow \mathrm{patch} \mathrm{tool} \rightarrow \mathrm{test}/\mathrm{compiler} \mathrm{tools} \rightarrow \mathrm{verification}
```

Use version-control snapshots for rollback. Use hidden tests for final evaluation.

**Distributed RL With Thousands of Actors — Interview Design.** Suppose interviewer asks: “Design a distributed RL system with thousands of actors generating trajectories for a large policy model.” First clarify environment step latency and policy size. If policy is large, do not give each actor its own full model. Separate: environment workers from shared policy inference pool. This is the first important architecture decision.

**Actor Throughput Calculation.** Suppose 10,000 environments. Average one model action every 3s. Request rate: 3333QPS. Average action response: 50 tokens. Output demand: 166,650 tokens/s. If one policy replica sustains 5000 output tokens/s under SLO: 33.3 replicas theoretical. At 60% utilization: $\frac{33.3}{0.6} \approx56$. Provision roughly 56 replicas before redundancy. This is how you capacity-plan actor inference.

**Reward Worker Scaling.** Reward models may be large. But reward scoring is full-sequence forward, easier to batch than generation. Dedicated scoring pool can achieve high throughput. Objective verifiers may be CPU-bound. Separate resource pools by workload. Do not put every component on expensive GPUs.

**Episode Timeouts.** Set max wall time/steps. If exceeded: terminate. Assign failure/partial reward as designed. This keeps resources bounded. Timeout itself becomes part of environment semantics and should be stable across evaluation.

**Exactly-Once Trajectory Ingestion.** Actor may retry upload. Use trajectory ID. Learner buffer deduplicates. Otherwise duplicated trajectories bias training. Same idempotency principles as APIs.

**Sharded Replay Buffer.** Millions of trajectories may not fit one node. Shard by task, time, hash, policy version. Sampling service provides batches. Need throughput sufficient to keep learner GPUs fed. Replay storage is a distributed data system.

**Reward Tamper Resistance.** Evaluator should be isolated from agent. Hidden tests inaccessible. Metrics computed outside writable environment. Logs immutable. Policy should not control its own reward channel. This is basic RL security.

**But Human Takeover Data Is Biased.** Humans see hardest cases. Thus: $`P(s\mid \mathrm{human}~\mathrm{takeover})`$ is not production distribution. Useful for failure learning but not representative training alone. Mix with normal trajectories. Same selective-label lesson again.

**Agentic Evaluation Requires Temporal Credit.** Suppose agent eventually succeeds but wasted 20 minutes. A binary score: 1 does not distinguish efficiency. Use $R = \mathrm{success} - \lambda \cdot \mathrm{cost}$. Or report Pareto metrics separately. Avoid hiding everything in one scalar if economics matter.

**Stopping Search Based on Marginal Value.** If verifier score already high and additional branches improve only 0.1%, stop. Adaptive compute allocation is superior to fixed 64 samples for every task. This is test-time compute routing.

**Safety Under Distribution Shift.** An agent safe on known tools may behave unsafely on a new tool schema. New capabilities change threat model. Whenever tool/action set changes, rerun safety evaluations. Safety is not only model-specific; it is capability-stack-specific.

**Autonomous CI Fixer.** A lower-risk agent can trigger only on failing CI. It reads logs, proposes patch, runs tests, opens PR. No direct merge permission. This has bounded action scope and objective verification. It is an ideal early agent product.

**Follow-Up: “Why Not Give Every Actor Its Own Model?”.** Because large models are expensive and low-concurrency inference is inefficient. Shared policy servers batch action requests across thousands of environments. This raises accelerator utilization and reduces memory duplication. Environment workers can remain lightweight CPU processes. Decoupling simulation from inference is the scalable design.

**Follow-Up: “What if policy server is slow?”.** Environment workers queue. Overall environment steps/s fall. Scale policy replicas, use smaller model, quantize, shorten responses, or batch better. Measure: policy wait time separately from environment step time. This identifies whether RL is inference-bound.

**Follow-Up: “How Do You Handle 100-Step Tasks?”.** Use hierarchical planning, structured state, checkpoints, verification, recovery, and bounded context. Do not rely on a single 100-step open-loop plan. Break into subgoals. Maintain explicit progress. Verify after each milestone. Long-horizon success is mostly about reducing unrecoverable error accumulation.

**Follow-Up: “Why Not Just Increase Context Window?”.** Because long context increases prefill/KV cost and does not solve state organization. The model may still fail to identify relevant history. Structured summaries, retrieval, and explicit state are often superior. Context length is capacity, not memory architecture.

**Follow-Up: “How Do You Prevent Tool Misuse?”.** Narrow schemas, least-privilege credentials, independent authorization, confirmation for risky writes, sandboxing, idempotency, rate limits, and audit logs. Prompt instructions are supplementary. Security must live in infrastructure.

**Follow-Up: “How Do You Reduce Agent Cost?”.** Use smaller models for low-level actions, cache prefixes/tool results, retrieve only relevant context, parallelize independent tools, stop early when verified, distill search trajectories, and route difficult tasks to expensive models. Cost reduction should preserve task success.

**Follow-Up: “How Do You Improve Agent Latency?”.** Reduce action count before optimizing token generation. Then parallelize independent tools, cache context, use faster model routing, prefetch likely reads, and optimize slow external tools. For long-horizon tasks:

**fewer decisions**

often matters more than faster individual decisions. 

**Follow-Up: “The Agent Passes Public Tests but Hidden Tests Fail.”.** Likely overfit to visible tests or implemented narrow patch. Improve repository understanding, generate additional tests, use specification reasoning, and train on tasks where public tests are incomplete. This is a generalization failure, not necessarily tool failure.

**Follow-Up: “The Agent Keeps Rewriting Too Much Code.”.** Reward or training data likely lacks minimality. Use patch-size penalty or preference data favoring localized correct fixes. Expose diffs. Train from expert trajectories with minimal edits. But do not penalize necessary refactors so heavily that quality suffers.

**Follow-Up: “Agent Is Correct but Too Slow.”.** Measure: model time, tool time, idle time. If many unnecessary steps, train efficiency. If model dominates, route smaller model or shorten outputs. If tools dominate, parallelize/cache. If queueing dominates, scale serving. Diagnosis first.

**Follow-Up: “Would You Use RL for a Coding Agent?”.** Yes if the environment provides reliable verifiable reward and sandboxed interaction. But start with SFT/rejection sampling. RL is most valuable once the policy can already generate plausible solutions and the verifier can reliably distinguish success. Otherwise reward is too sparse.

**Follow-Up: “Would You Train Directly on Hidden Tests?”.** No. That contaminates evaluation. Training environments should use separate task/test distributions. Hidden evaluation remains protected. Exactly the same principle as benchmark contamination in pretraining.

**Follow-Up: “How Do You Know the Agent Really Solved the Task?”.** Use objective environment state. Tests, database invariants, API result, expected file state. Do not accept the agent's textual claim as evidence. The environment should determine completion where possible.

**The Most Important Agent Distinctions.** You should now distinguish: workflow ≠ agent. plan ≠ action sequence. model context ≠ environment state. self-critique ≠ verification. tool permission ≠ prompt instruction. terminal success ≠ good trajectory. actor ≠ full model replica. environment count ≠ policy inference demand. more autonomy ≠ better product. These distinctions are central to mature agent system design.

## Fundamentals and follow-up

### Tools and reliable action boundaries

**Fundamentals.** An assistant asks twice to create the same calendar event after the first response times out. What identity should the caller reuse?

**Follow-up.** Design a safe test for a tool-using assistant that may infer unsupported actions from a document.

### Worked solutions

**Fundamentals.** Reuse a stable identifier for the same logical operation. This lets the service recognize a retry and return its existing result.

**Follow-up.** Use a sandbox with mock action APIs and fixture documents containing ordinary content and misleading requests. Give tests explicit action permissions, log every attempted or executed action, and check that approvals or refusals respect the caller's authority. Include normal tasks so completing intended work is measured alongside unauthorized attempts.

## Further reading

Shunyu Yao et al., "ReAct: synergizing reasoning and acting in language models" (ICLR 2023). Carlos Jimenez et al., "SWE-bench: can language models resolve real-world GitHub issues?" (ICLR 2024). Shuyan Zhou et al., "WebArena" (ICLR 2024). Kai Greshake et al. (2023) on indirect prompt injection, and Edoardo Debenedetti et al., "AgentDojo" (NeurIPS 2024), on evaluating injection robustness of agents. Alexandre Agache et al., "Firecracker: lightweight virtualization for serverless applications" (NSDI 2020). Anthropic, "Building effective agents" (2024), and the Model Context Protocol specification describe practical agent and tool architectures. Chapter 88 covers assistants and injection, Chapter 91 agent training, and Chapter 32 the theory of agents.

*Added for the theory sections (November 2026):* Debenedetti et al., "AgentDojo" (2024, arXiv:2406.13352) and "Defeating prompt injections by design" (CaMeL, 2025, arXiv:2503.18813); Costa et al., "Securing AI agents with information-flow control" (2025, arXiv:2505.23643); Beurer-Kellner et al., "Design patterns for securing LLM agents against prompt injections" (2025, arXiv:2506.08837); Yao et al., "τ-bench" (2024); Model Context Protocol specification, authorization (revision 2025-06-18); Harris, "How many parts to make at once" (1913), the economic order quantity; Erlang (1917) and Kleinrock, *Queueing Systems* (1975), the loss formula; Denning, "A lattice model of secure information flow" (1976).

**Primary course material (Appendix E).** [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02).
