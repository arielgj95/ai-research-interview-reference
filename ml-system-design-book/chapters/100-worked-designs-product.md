# Worked designs: product machine-learning systems

When an interview asks you to design a product, start with a request the user could make. A guest needs a place that fits their dates and budget. A shopper wants a product that can actually arrive. A notification needs to reach a person at a time when it helps.

The cases in this chapter work from that request toward a system. Each spends time where the prompt requires it. For one design, the difficult part is capacity. For another, it is deciding what to measure when two users compete for the same item.

## How a complete answer is organized

Before the designs, it helps to fix the shape of a complete answer, because a strong design delivered in the wrong order reads as weak. The shape below is the one used throughout.

**Framing.** State the decision the system makes, for whom, how often, and what is shown as a result. State the objective in business terms, the proxy metrics that can be measured quickly, and the guardrails that must not degrade. Ask the two or three clarifying questions whose answers change the architecture (scale, latency, label availability, regulatory constraints), and make a stated assumption for everything else.

**Estimation.** Requests per second at average and peak, the size of the candidate set, the number of model evaluations per request, the latency budget split across stages, storage for features and logs, and training data volume. Round aggressively; the purpose is to find which component dominates.

**Architecture.** Draw the online path (request, candidate generation, features, scoring, policy, response, logging) and the offline path (logs, labels, datasets, training, evaluation, release). Name the stores and their freshness.

**Modelling.** Labels and how they are constructed, the model family at each stage and why, features grouped by entity and freshness, the training objective and loss, and calibration if scores are combined or thresholded.

**Deep dives.** Two or three, chosen for where the difficulty actually lies in this prompt: often the objective, cold start, feedback loops, latency, or the interaction between learning and a downstream optimization.

**Evaluation and launch.** Offline metrics that predict online ones, the online experiment and its unit of randomization, guardrails, and the ramp.

**Failures and operations.** What breaks, how it is detected, and how the system degrades gracefully.

Interviewers rarely let a candidate deliver all of this uninterrupted. The shape is a map to return to after each interruption, so that no part is forgotten.

## Design 1: query autocomplete for a search engine

*The prompt.* "Design the query autocomplete for a large search engine or a large online store: as the user types, show up to ten suggested completions."

**Framing and clarification.** The decision is an ordered list of at most ten completions for a typed prefix, recomputed at every keystroke. The objective is to help users reach a satisfying search faster, measured by the fraction of searches that start from a suggestion, the number of keystrokes saved, and downstream search success (a click or purchase on the results page); guardrails are latency, offensive or harmful suggestions, and suggestions that leak private information. The clarifying questions that change the architecture are: is personalization required (it is usually expected, with a privacy-preserving default), are suggestions limited to queries seen before or can they be generated, how fresh must trending queries be (minutes for news events), and how many languages and scripts are involved (segmentation and transliteration matter for languages without spaces).

**Estimation.** Suppose 100,000 searches per second at peak. Users type about eight characters on average before selecting or submitting, and the client debounces keystrokes so that a request is sent only after a short pause, about one request per two characters, so the autocomplete service receives about 400,000 requests per second at peak. The perceived latency budget is the time between keystrokes, around 100 ms, of which the network takes most; the server-side budget is 10–20 ms at p99. The candidate vocabulary is the set of distinct queries issued by at least $k$ users over a window (for privacy, below), a few hundred million for a global engine; a trie or finite-state transducer over them, with per-node cached top completions, fits in tens of gigabytes and is replicated rather than sharded by prefix.

**Architecture.** The online path is: the client sends the prefix (and, for personalization, a session context); an edge cache keyed by normalized prefix and locale answers the most common prefixes directly (the distribution of prefixes is extremely skewed, so a cache with a modest number of entries serves the large majority of requests); otherwise the suggestion service looks up candidates in an in-memory index, scores them with a light ranker, applies policy filters, and returns the list. The offline path aggregates query logs into counts by time window, region and language, builds the candidate index and its cached top lists, and trains the ranker.

The candidate index is the central data structure. A **trie** maps each prefix to a node, and each node stores a precomputed list of its top $m$ completions (say $m=50$) by a static score, so that lookup costs $O(|p|)$ for the prefix walk plus $O(m)$ to read the list, independent of the size of the subtree. Precomputing top lists at every node multiplies storage by the average depth, which is why production systems compress the trie (as a finite-state transducer or a ternary search tree) and store top lists only at nodes with large subtrees, falling back to a bounded traversal elsewhere. The laboratory builds such a trie and measures the lookup cost.

**Candidate scoring.** The static score of a query $q$ blends long-term popularity with recency:

```math
s(q)=\log\Big(\sum_{t}c_t(q)\thinspace e^{-(T-t)/\tau}\Big),
```

where $c_t(q)$ is the count of $q$ in time bucket $t$, $T$ is now and $\tau$ is a decay constant; two indexes with different $\tau$ (days for the stable index, an hour for the trending index) are merged at query time so that a sudden news event can surface within minutes without rebuilding the stable index. The trending index is fed by a streaming job that counts queries in sliding windows and detects bursts by comparing short-window rates with their expected values (a query whose rate is many standard deviations above its seasonal baseline is trending).

**The ranker.** Among the $m$ candidates, a learned ranker (gradient-boosted trees or a small network) reorders by the probability that the user selects the suggestion and then has a successful search. Features include the static and trending scores, the completion's length relative to the prefix, the user's locale and device, the session's previous queries (embedding similarity between the candidate and the last query captures refinements like "hotels in Rome" followed by "hotels in Rome near"), and for logged-in users with consent, similarity to the user's own past queries. Labels come from autocomplete impressions: a shown suggestion that was selected is a positive; but position bias is severe (users select the top suggestions disproportionately), so training uses inverse-propensity weighting with position propensities estimated from randomized swaps of adjacent positions on a small fraction of traffic (Chapter 79).

**Generated completions.** For rare prefixes the trie has few candidates. A small language model can generate completions, constrained to produce queries whose tokens exist in a vocabulary of known search terms, and only for prefixes with too few logged candidates. Generated suggestions carry more risk (offensive or nonsensical completions), so they pass the same policy filters plus a stricter quality threshold.

**Deep dive: safety and privacy.** Autocomplete has unusual risks because it puts words in front of users who did not type them. Offensive, defamatory or dangerous completions ("[person's name] is a criminal") are a reputational and legal risk; a policy layer applies blocklists, classifiers over the completed query, and stricter rules for prefixes containing names of people. Private information can leak if a rare query typed by one person ("john smith 12 elm street divorce lawyer") becomes a suggestion; the defence is a **$k$-anonymity threshold**, only queries issued by at least $k$ distinct users (for example 50) enter the global index, with stronger guarantees (differentially private counts, Chapter 97) for sensitive categories. Personalized suggestions from a user's own history are shown only to that user and only with consent, and are never mixed into global counts.

**Deep dive: manipulation.** Because suggestions are driven by counts, adversaries can inflate a query's count with bots to promote a brand or a defamatory phrase. Counts are therefore taken over distinct, trustworthy users (deduplicated by account and device, weighted by account trust), and sudden bursts from new or low-trust sources are discounted (Chapter 81).

**Evaluation.** Offline: for logged searches, replay the typing sequence and measure, at each prefix length, whether the eventually submitted query appears in the top $k$ suggestions (success rate at $k$) and the mean keystrokes saved; measure by prefix length, since short prefixes are where suggestions matter most. Online: an experiment randomized by user, with primary metrics suggestion acceptance and keystrokes saved, and guardrails on downstream search success (accepting a suggestion that leads to a worse search is a failure), latency, and the rate of policy violations found by audits.

**Failures.** If the suggestion service is slow, the client shows nothing rather than stale suggestions for a different prefix (requests carry a sequence number and the client discards out-of-order responses). If the trending pipeline fails, the stable index continues to serve. An index build that drops a language is caught by comparing per-locale coverage with the previous build before publication.

The likely follow-ups are "how would you handle misspellings?" (a fuzzy lookup within edit distance one or two on the trie, or a spelling model that maps the prefix to likely intended prefixes, scored with a penalty), "how do you handle a language without spaces?" (segment-aware tokenization and transliteration, so that a Japanese user typing in romaji gets kana or kanji completions), and "how fresh can trending suggestions be?" (minutes, bounded by the streaming window and the safety review of new suggestions, which for trending queries is done by classifiers plus sampled human review).

## Design 2: a notification system

*The prompt.* "Design the system that decides which push notifications to send to users of a large social or content application."

**Framing.** The decision is, for each user and each candidate notification (a friend's post, a comment reply, a live video, a recommended item, a reminder), whether to send it, when, and through which channel (push, in-app, email). The goal is long-term engagement and satisfaction: notifications bring users back, but too many cause users to disable notifications or uninstall the application, which permanently removes the channel. The objective therefore cannot be "maximize clicks on notifications". It is the **incremental** value of each notification (the change in the user's long-term activity caused by sending it) minus the cost of fatigue. Guardrails: notification disables, uninstalls, complaint rates, and a hard cap on volume per user per day.

**Estimation.** With 500 million daily users and an average of 20 candidate notifications per user per day, the system evaluates 10 billion candidates per day, about 115,000 per second on average and several times that at peak (events cluster: a celebrity going live triggers millions of candidates at once). Most candidates are not sent; a typical user receives a few notifications per day. Latency requirements vary by type: a direct message must be delivered within seconds, while a recommendation can be batched.

**Architecture.** Event producers (social graph activity, content events, schedulers) emit candidate notifications into a partitioned log keyed by recipient. A **notification decision service** consumes them per user, maintaining a per-user state (notifications sent today, last open time, recent engagement, channel preferences, quiet hours). For urgent types (messages) it applies only rule-based checks and sends immediately; for others it places candidates in a per-user buffer and decides at **decision points** (periodically, or when a high-value candidate arrives), choosing the best candidates subject to the user's budget. Delivery goes through push gateways (platform push services for mobile operating systems), with retries and deduplication by notification identifier. Every send, open, dismissal and subsequent session is logged for training and measurement.

**Modelling the value of a notification.** A naive model predicts $P(\text{open}\mid\text{send})$. But a user who would have opened the application anyway gains nothing from the notification; what matters is the uplift

```math
\tau(x)=E[Y\mid x,\text{send}]-E[Y\mid x,\text{no send}],
```

where $Y$ is the user's activity (sessions or meaningful actions) over the following day, and $x$ describes the user, the candidate and the context. This is a treatment effect, estimated with the methods of Chapter 96: a two-model approach (separate outcome models for sent and not-sent), or a single model with the treatment as an input, trained on data where sending was randomized. The randomization is essential: historical logs only contain decisions made by the previous policy, which sends to users who are likely to open, so observational estimates confuse the effect of sending with the user's baseline activity. The system therefore holds out a small random fraction of candidates (not sent regardless of score) as an exploration policy that provides unbiased data.

The cost side is modelled with the probability of a negative response: $P(\text{disable or uninstall}\mid x,\text{send})$, which is rare and must be estimated with care (pooling across users, with long label windows). The decision rule sends candidate $i$ if

```math
\hat\tau_i - \lambda\thinspace\hat c_i - \mu\thinspace\hat d_i > \theta,
```

where $\hat c_i$ is the predicted fatigue cost (a function of how many notifications the user has already received recently), $\hat d_i$ the predicted probability of disabling, and $\lambda,\mu,\theta$ are tuned by experiments against the long-term metric. With a daily volume budget $B_u$ per user, the decision is a knapsack: choose the candidates with the highest net value until the budget is spent, which, with unit costs, reduces to sorting by net value. The laboratory compares sending by predicted open probability with sending by uplift and shows how much incremental activity the former wastes on users who would have come anyway.

**Timing and channel.** The value of a notification depends on when it arrives: a notification sent at 3 a.m. is wasted or harmful. A timing model predicts the probability of engagement by hour of day for each user from their activity history, and the decision service schedules non-urgent notifications for the user's high-engagement windows, respecting quiet hours and time zones. Channel choice (push versus email versus in-app only) is a similar uplift problem with different costs.

**Aggregation and deduplication.** Twenty likes on one post should produce one notification ("Anna and 19 others liked your photo"), not twenty. Aggregation windows per notification type collect events before deciding; the window length trades timeliness for annoyance.

**Deep dive: the long-term objective.** A short experiment will show that more notifications increase sessions; the damage (disables, uninstalls, lower satisfaction) appears over weeks. The platform therefore keeps a long-running holdout with lower notification volume and measures long-term retention against it (Chapter 96), and models the disable probability explicitly. Once a user disables notifications, the channel is lost for all future value, so the cost of a disable is the lifetime value of the channel, which is large.

**Failures.** Duplicate sends after retries (deduplicate by identifier at the gateway, idempotent sends); a burst from a viral event overwhelming the decision service (backpressure, priority queues by type, shedding low-value candidates first); a model regression that floods users (a hard per-user daily cap enforced outside the model, and a global send-rate alarm compared with the same hour last week); and time-zone bugs (scheduled sends computed in the user's local time, tested around daylight-saving transitions).

## Design 3: two-sided job matching

*The prompt.* "Design job recommendations for a professional network: show members jobs they should apply to, and show recruiters candidates."

**Framing.** This is a **reciprocal** recommendation problem: a good match requires interest on both sides. Recommending to a member a job they will apply to but for which they will never be considered wastes their time and floods the recruiter with unqualified applicants. The objective is successful matches (an application that leads to a recruiter response, an interview, a hire), with application volume as an intermediate signal; guardrails are application concentration (a few popular jobs receiving thousands of applications while others receive none), fairness across demographic groups (employment is a regulated domain), and member experience.

**Estimation.** With 20 million open jobs and 100 million active job seekers per month, and recommendation requests on the jobs page and in email digests, the system serves thousands of requests per second online and computes daily digests in batch. Labels are delayed and sparse: an application occurs within hours; a recruiter response within days; a hire within weeks and is often unobserved.

**Architecture.** Candidate generation retrieves jobs by several sources: a two-tower model on member profile, history and job content; structured filters (location, remote options, seniority, required work authorization); similar jobs to those the member viewed or applied to; and jobs from companies the member follows. A ranker scores each (member, job) pair with multiple heads: $P(\text{apply})$, $P(\text{recruiter positive response}\mid\text{apply})$, and possibly $P(\text{hire}\mid\text{positive})$. The ranking score combines them as

```math
\text{score}=P(\text{apply})\cdot P(\text{positive}\mid\text{apply})^{\alpha},
```

where $\alpha$ trades the member's interest against the recruiter's; with $\alpha=1$ the score is the probability of a successful two-sided interaction. The second head is trained only on applications, so it is subject to selection bias (Chapter 72): the jobs members applied to are not a random sample, and the head's predictions for jobs they would not have applied to are extrapolations. In practice the bias is modest because the head is used only to reorder jobs the member is already likely to apply to.

**Deep dive: congestion.** If every qualified member is shown the same few attractive jobs, those jobs receive thousands of applications and most applicants are disappointed, while equally good jobs go unseen. The system models **competition**: the expected value of recommending job $j$ to member $u$ decreases with the number of applications job $j$ has already received. A practical approach multiplies the score by a congestion discount $g(n_j)$, where $n_j$ is the job's current application count relative to its expected openings, or solves an allocation with soft capacity constraints by a dual price per job (the shadow price of the job's capacity), recomputed periodically. This is the same Lagrangian construction as budget pacing in ads (Chapter 80): a job's price rises as it fills, lowering its score.

**Deep dive: fairness and compliance.** Job recommendations are subject to anti-discrimination law in many jurisdictions. Protected attributes are not used as features, but proxies (names, schools, gaps in employment) can encode them, so the system measures recommendation and exposure rates across groups (where group information is available with consent or estimated for auditing only), and constrains disparities in exposure to qualified candidates (Chapter 59 and Chapter 97). Explanations ("recommended because you have skill X") help members and support audits.

**Cold start.** New jobs have no interaction history; content features (title, skills, description embeddings) let the two-tower model place them immediately, and an exploration budget guarantees each new job a minimum number of impressions to qualified members. New members get recommendations from their profile and stated preferences, refined quickly by their first views.

**Evaluation.** Offline: ranking metrics against applications and, separately, against positive recruiter responses, with time-based splits. Online: experiments randomized by member, with primary metric confirmed applications (applications that receive a positive response), and guardrails on application concentration (Gini coefficient of applications per job), recruiter satisfaction and fairness metrics. Two-sided experiments have interference, because treated members compete with control members for the same jobs; Chapter 96 discusses marketplace experiment designs (cluster randomization by job market, or randomizing on the job side).

## Design 4: a page of personalized rows

*The prompt.* "Design the home page of a video-streaming service: a vertical list of horizontal rows, each row a themed list of titles."

**Framing.** The decision is a two-dimensional layout: which rows (themes such as "Continue watching", "Because you watched X", "Trending now", genres) appear in which order, and which titles appear in each row in which order. The objective is the member finding something to watch and being satisfied with it (play starts that lead to substantial viewing, and over months, retention of a paid subscription). Guardrails: diversity, the time to find a title, and catalogue coverage (licensed titles that are never shown are wasted cost).

**Why this is not a ranked list.** Users scan pages two-dimensionally, usually from the top-left, and attention decays both down the rows and along each row. Treating the page as a single ranked list ignores that a row's value depends on its theme's coherence and on what other rows already show. A standard approach decomposes the page: first rank titles within each candidate row, then select and order rows, then deduplicate titles that appear in several rows (a title shown in the first row should not reappear in the third).

**Row generation and title ranking.** Candidate rows come from templates: genres and sub-genres, "because you watched" for each recently watched title, continue watching, new releases, trending in your country, and editorial collections. For each row, a ranker orders titles by the member's predicted probability of playing and enjoying the title, using the member's history, title embeddings and context (device, time of day: a television in the evening favours long-form, a phone at lunch favours short episodes).

**Page construction.** Rows are selected greedily: at each step, choose the row with the highest marginal value given the rows already placed, where the value accounts for the attention at that vertical position, the relevance of the row's top titles, and redundancy with rows above (titles already shown contribute nothing). This greedy algorithm is a standard approximation for monotone submodular objectives (a value function with diminishing returns, Chapter 78), with a provable guarantee of at least $1-1/e$ of the optimum under a cardinality constraint.

**Artwork personalization.** The same title can be shown with different artwork; the choice of image affects the click rate and should reflect the member's tastes (a romance fan sees the romantic leads, an action fan sees the explosion). This is a contextual bandit (Chapter 31): the action is the image, the context the member and title, the reward a play that leads to viewing (not merely a click, which would reward misleading images). Netflix described exactly such a system (Chandrashekar et al., 2017). Policy evaluation offline uses the logged propensities with inverse-propensity or doubly robust estimators (Chapter 96), which requires that the logging policy randomize with known probabilities.

**Evaluation.** Offline: page-level metrics (for logged sessions, whether the title eventually played appears in the page and how far down), and counterfactual evaluation for the bandit. Online: member-randomized experiments with retention as the long-term metric (measured over subscription billing cycles, so tests run for weeks), streaming hours per member as a shorter-term proxy, and guardrails.

**Follow-ups.** "How do you avoid showing the same titles every day?" (impression discounting: titles shown repeatedly without a play lose score; rotation within rows); "how do you handle a new original series with a large marketing budget?" (a promotional slot is a business rule outside the model, but its effect on member satisfaction is measured, and its placement can be personalized among members likely to enjoy it).

## Design 5: a results page blending organic and sponsored results

*The prompt.* "Design product search for a large online store, including sponsored products shown alongside organic results." Chapter 79 designs the organic search; the new difficulty is the page that combines it with ads (Chapter 80).

**Framing.** The page shows a ranked list where some slots contain sponsored products, which advertisers pay for per click. Two objectives meet on one page: the shopper's satisfaction (finding and buying the right product) and advertising revenue. Short-term revenue increases with more and higher-bid ads; long-term revenue depends on shoppers trusting the page. Guardrails: shopper conversion and satisfaction, ad relevance, latency (the whole page within about 300 ms at p99 on the server).

**Architecture.** Two pipelines run in parallel after query understanding: organic retrieval and ranking (lexical plus semantic retrieval, a learning-to-rank model on relevance and purchase likelihood) and sponsored retrieval (ads whose keywords or product targeting match the query, filtered by budget and eligibility), with an ad ranker that predicts click-through and conversion rates. A **blender** (or **whole-page allocator**) combines them: it decides how many ads to show, in which slots, and runs the auction for the slots.

**The allocation problem.** For a candidate layout $\ell$ (which ad in which slot, which organic results elsewhere), its value is

```math
V(\ell)=\sum_{s\in\ell}\pi_s\Big(\underbrace{\beta\thinspace b_{a(s)}\thinspace\widehat{\text{ctr}}_{a(s)}}_{\text{ad revenue}}+\underbrace{\gamma\thinspace\widehat{u}_{i(s)}}_{\text{shopper value}}\Big),
```

where $\pi_s$ is the attention (examination probability) of slot $s$, $b$ the advertiser's bid, $\widehat{u}$ the predicted shopper value of the item in the slot (for example the probability of purchase times a satisfaction weight, for both ads and organic items), and $\beta,\gamma$ trade revenue against experience. Showing an ad in slot $s$ displaces an organic result; the ad should be shown only if its total value, including its own shopper value, exceeds that of the organic result it displaces. This yields a **relevance reserve**: ads with low predicted shopper value are not shown no matter how high the bid. Prices are set by a generalized second-price auction or by a VCG-style computation of each advertiser's externality on others (Chapter 80); for a practical system, the allocation is restricted to a small family (for example, ads only in slots 1, 2, 5 and 9, at most four ads) so that it can be computed quickly.

**Deep dive: deduplication and consistency.** The same product often appears both organically and as an ad. Policies vary (show only once, preferring the organic slot if higher; or allow both); in any case the blender sees both pipelines' outputs and resolves it. The organic and ad models should agree on relevance: training both on shared relevance labels and using a shared relevance model as a feature avoids an ad being shown for a product the organic ranker considers irrelevant.

**Deep dive: measurement.** Ad revenue, shopper conversion and long-term value interact. A page-level experiment randomized by shopper is the primary test; the long-term effect of ad load is measured with a long-running holdout at lower ad load, because shoppers adapt to ad load over months (they learn to skip the top slots if they are often irrelevant), which a two-week test misses (Hohnhold, O'Brien and Tang, 2015, measured exactly this kind of learning effect for search ads). Advertiser-side effects (budgets spent faster or slower) are monitored separately because shopper-randomized experiments share advertiser budgets between arms, which biases revenue comparisons (Chapter 96).

**Latency.** Both pipelines run concurrently with separate budgets; the blender waits for both up to a deadline and, if the ads pipeline times out, shows the organic page without ads (losing revenue for that request, never blocking the page).

## Design 6: recommendations across the surfaces of an online store

*The prompt.* "Design recommendations for a large online store across the home page, the product detail page, the cart, and in-session personalization."

**Framing.** The surfaces have different intents. The home page serves exploration and return visits (what might this shopper want today?). The product detail page serves comparison (alternatives to the viewed product) and completion (accessories and complements). The cart serves completion before purchase (items frequently bought together, consumables). In-session personalization adapts to what the shopper is doing now (searching for running shoes means the home page should, for this session, lean towards running). One platform should serve all surfaces with shared components and per-surface objectives.

**Substitutes and complements.** The central modelling distinction is between **substitutes** (products that serve the same need: two running shoes) and **complements** (products used together: shoes and socks). Co-view signals indicate substitutes; co-purchase signals indicate complements; but co-purchase also includes substitutes bought together (two sizes to compare), and complements are asymmetric (a phone case complements a phone, but a phone does not complement a phone case in the same sense). Learned product embeddings with separate relation types (a substitute space and a directional complement relation), trained on co-view and sequential co-purchase data with category constraints, capture this (McAuley, Pandey and Leskovec, 2015, inferred such networks from reviews and co-purchase data).

**Surfaces.** The detail page shows "similar items" from the substitute space, filtered to the same category and ranked by the shopper's predicted preference (price range, brand affinity), and "frequently bought together" from the complement relation, ranked by conditional purchase probability given the viewed item and compatibility (a case must fit the phone model; compatibility is a hard filter from catalogue attributes). The cart uses complements of all cart items, excluding items already owned (purchase history) and preferring consumables with a predicted replenishment time. The home page combines long-term interests, recently viewed categories, replenishment reminders and deals, assembled into rows as in Design 4.

**Session personalization.** A sequence model (a transformer over the session's events: searches, views, add-to-cart) produces a session embedding that is combined with the long-term user embedding; the combination weight increases with session evidence. The session state must update within seconds of each event: events stream into a session store keyed by session identifier, and the next page request reads it (Design 7 treats this platform).

**Objective and measurement.** Recommendation clicks are a poor objective, because a click on a recommendation may cannibalize a purchase the shopper would have made via search anyway. The objective is incremental purchases (and margin), estimated from experiments: shopper-randomized tests of the recommendation surfaces, with total purchases per shopper (not purchases attributed to recommendations) as the primary metric. Attribution that credits recommendations for every purchase that followed a recommendation click overstates their value, a classic pitfall.

## Design 7: a real-time feature, embedding and user-state platform

*The prompt.* "Design the platform that provides real-time user state, features and embeddings to the feed, ads and recommendation models of a large social application." This is the platform underneath Designs 2, 4 and 6, and it appears as a separate prompt at companies where such platforms are core infrastructure.

**Framing.** Consumers are dozens of ranking models across products, each needing features about the user (recent actions, aggregated engagement by topic, embeddings), about items (counts, embeddings, integrity labels), and about the context. Requirements: freshness of seconds for session features and minutes for aggregates; read latency of a few milliseconds at p99 for hundreds of features per request; millions of reads per second; consistency between training and serving (the features a model was trained on must equal those it sees online, Chapter 73); and governance (feature ownership, privacy, deletion).

**Estimation.** At 300,000 ranking requests per second, each reading user features once and item features for 1,000 candidates, the item store serves 300 million feature-vector reads per second, which is only possible because item features are cached in the ranking servers (the same popular items appear in many requests) and fetched in batches. User features: 300,000 reads per second of a few kilobytes each. Writes: 5 million user events per second update user state.

**Architecture.** User events flow into a partitioned log keyed by user. Stream processors maintain per-user state: the sequence of the last $N$ actions (for sequence models), counters by action type and topic over sliding windows (1 hour, 1 day, 7 days), and an embedding updated incrementally. They write to an online key-value store partitioned by user and replicated across regions. Batch jobs compute long-window aggregates and heavy embeddings daily and write both to the offline store (for training) and the online store. The **feature registry** defines each feature once (the computation, its window, owner, freshness tier and privacy class), and both the streaming and the batch computations are generated from the definition so that they agree.

**Sliding-window counters.** Exact sliding windows require storing every event in the window. A standard approximation divides the window into buckets (for a 7-day window, 168 hourly buckets): increment the current bucket, and compute the window total as the sum of buckets, expiring the oldest; memory is per-user times buckets times counters, so bucket granularity is chosen per feature. Exponentially decayed counters ($c\leftarrow c\thinspace e^{-\Delta t/\tau}+1$ on each event, decayed lazily at read time) need a single number per counter and are a common substitute.

**Training–serving consistency.** The model trained on yesterday's logs must see features as they were at decision time. The platform **logs the feature values used for each prediction** (the "log and wait" approach, Chapter 73), so training data uses exactly the served values; for new features, it computes point-in-time-correct values from the event log for backfill, accepting that streaming computation may differ slightly from the backfill (late events, ordering), and measuring that skew.

**Embeddings.** User embeddings from a sequence model can be computed on request (expensive), periodically (stale), or incrementally. A practical split is a daily long-term embedding from batch plus a real-time session embedding computed by a small model at request time from the last $N$ actions read from the state store. Embedding versions must match model versions: a ranker trained with version 7 embeddings must not receive version 8, so embeddings are stored under versioned keys and published with the models that consume them (Chapter 73).

**Failures.** The stream processor falls behind during a traffic spike: consumers see stale features. The platform exposes feature age with every read so that models (trained with feature age as an input) and dashboards can detect staleness, and falls back to batch values when the streaming value is older than its freshness tier. A schema change upstream breaks a counter silently: per-feature distribution monitors compare live values with the training distribution and alert. A region failure: the online store is replicated across regions with asynchronous replication, and reads in the failover region accept slightly stale state.

## Design 8: ranking billions of dynamic candidates under a 100 ms budget

*The prompt.* "You have billions of candidates (posts, products, ads) whose features and eligibility change constantly. Rank the best ten for each request within 100 ms at p99."

**The core argument.** No model can score billions of items per request: at a microsecond per item it would take hours. The design is therefore a cascade, and the interview is about making each stage's recall high enough and its cost low enough. The latency budget is split, for example: 5 ms request parsing and user-state fetch; 20 ms candidate generation (parallel sources); 10 ms feature fetch for about 5,000 candidates; 10 ms pre-ranking to 500; 30 ms ranking of 500 with a large model on accelerators; 10 ms re-ranking and policy; and 15 ms of slack for network and tail effects. The tail matters: with ten parallel retrieval sources, the request waits for the slowest, so each source's p99 must be well below the stage budget, or the system must proceed without late sources (Chapter 69 derives the fan-out tail effect: with $n$ parallel calls each exceeding $t$ with probability $p$, the probability that at least one does is $1-(1-p)^n\approx np$).

**Dynamic candidates.** "Dynamic" means items appear, disappear and change eligibility continuously (new posts, items out of stock, ads whose budgets run out). Approximate nearest-neighbour indexes (Chapter 82) support **streaming inserts** into a mutable segment searched alongside immutable segments, with periodic merges; deletions are handled by **tombstones** checked at query time and removed at merge. Eligibility that changes faster than the index (an ad's budget) is checked by a **filter stage** after retrieval against a fast eligibility store, and the retrieval stage over-fetches to compensate for filtered items. If filters are very selective (only 1% of items eligible for this user), post-filtering wastes retrieval capacity, and the index should support filtered search natively (partitioning the index by the filter attribute, or graph search with filter-aware traversal).

**Recall budgeting.** The end-to-end quality depends on the product of stage recalls: if retrieval keeps 90% of the items the final ranker would place in its top ten, and the pre-ranker keeps 95% of those, the cascade delivers about 85% of the ideal top ten. Each stage is evaluated by its recall against the next stage's ranking on logged traffic, and the candidate counts at each stage are tuned by trading recall against cost (Chapter 78).

**Hardware placement.** The ranking stage runs on accelerators with batching across requests (dynamic batching with a short timeout, a few milliseconds, Chapter 76); retrieval runs on CPU or accelerator-backed ANN servers; features are cached in memory close to the ranker. Each stage scales independently, with headroom for peaks.

**Degradation.** Under overload or partial failure, the system sheds work in a fixed order: drop the slowest retrieval sources, reduce the ranking set from 500 to 200, fall back to the pre-ranker's scores, and finally serve a cached popular list. Each degraded mode is tested regularly so that it works when needed.

## Design 9: ride dispatch and dynamic pricing

*The prompt.* "Design the ML systems for a ride-hailing marketplace: estimated time of arrival, matching riders to drivers, and dynamic pricing."

**Framing.** Three coupled decisions: the ETA shown to the rider (a prediction), the assignment of drivers to requests (an optimization using predictions), and the price (a market-clearing mechanism). The marketplace's objective balances rider wait times and conversion, driver earnings and utilization, and platform revenue; guardrails are reliability (requests that go unfulfilled), fairness across neighbourhoods, and regulatory constraints on pricing.

**ETA.** The ETA model predicts travel time for a route, given the road graph, live traffic, time and weather. A standard architecture computes a routing-engine estimate from road segment speeds and then applies a learned correction model (gradient-boosted trees or a network over route features, the routing estimate, time of day, region and live signals) that predicts the residual; the target is the actual trip time, with a loss chosen to match how ETAs are used (an asymmetric loss if underestimates are costlier than overestimates). Chapter 84 discusses ETA models and their evaluation.

**Matching.** Requests and available drivers arrive continuously. Greedy matching (assign each request to its nearest driver immediately) is simple but myopic: assigning the only nearby driver to a request that another driver could serve almost as quickly may leave a later request unserved. Batched matching collects requests over a short window (a few seconds), builds a bipartite graph with edge costs equal to predicted pickup times, and solves a minimum-cost assignment (the Hungarian algorithm or a min-cost flow, Chapter 125); the window trades a small added wait for globally better assignments. Predictions enter as costs (pickup ETA), as probabilities (the probability the driver accepts), and as future values (the value of the driver's position after the trip, estimated by a learned value function over space and time, as in reinforcement-learning approaches to dispatch).

**Dynamic pricing.** When demand exceeds supply in an area, prices rise to reduce demand and attract drivers. A pricing model predicts demand and supply by area and time (short-horizon forecasts, Chapter 84) and the elasticity of rider conversion and driver supply to price, and sets multipliers to balance them, subject to caps and smoothing (prices should not oscillate between adjacent minutes). Elasticities must be estimated from randomized price variation, since observational price–demand data is confounded (prices are high exactly when demand is high). Marketplace experiments have strong interference (treated riders compete with control riders for the same drivers), so they use switchback designs that alternate treatment by time window within a city (Chapter 96).

## Design 10: search ranking for a lodging marketplace

*The prompt.* "Design search ranking for a marketplace of short-term stays (listings offered by hosts)."

**Framing.** A guest searches with a location, dates and party size; the system returns available listings in a ranked list and on a map. Success is a booking that the host accepts and that leads to a good stay (no cancellation, a good review). The problem has features that differ from product search: each listing is unique and has limited availability (it can be booked by only one guest for given dates), hosts can reject guests, guests search many times over days before booking (the search session is long), and location matters in a way that is not captured by the query text.

**Labels and the long session.** Bookings are rare per search, and a guest typically books after many searches across days. Training labels are assigned at the level of the search: listings booked later by the guest, within the same trip-planning session, are positives for earlier searches as well (with a discount by time), and listings that the guest viewed in detail, saved, or contacted provide intermediate signals. Airbnb described learning-to-rank systems evolving from gradient-boosted trees to neural networks for this problem and the lessons from it (Haldar et al., 2019), including that many "obvious" improvements failed online.

**Embeddings from sessions.** Listing embeddings trained like word embeddings on sequences of listings clicked within sessions, with the booked listing as a global context and negatives sampled from the same market, capture similarity in style, price and neighbourhood (Grbovic and Cheng, 2018). These embeddings drive similar-listing recommendations and real-time personalization within a search session: a guest who clicked three modern apartments near the centre sees similar listings ranked higher in subsequent searches.

**Two-sided constraints.** Hosts may reject a booking request; the ranker includes a host-acceptance model (the probability that this host accepts this guest's request for these dates), and the ranking score multiplies booking probability by acceptance probability. Listings with instant booking avoid the rejection step and are favoured when guests value certainty.

**Location.** The relevance of a listing's location depends on the query: a search for a city should favour central or popular neighbourhoods, while a search for a specific address favours proximity. Learned location preferences from bookings for each searched area (a distribution of booked locations given the query location) provide a feature.

**Evaluation.** Offline: NDCG of booked listings on held-out searches, with the caveat that offline gains often do not transfer because the logged data reflects the previous ranker's positions (counterfactual evaluation, Chapter 96). Online: guest-randomized experiments with bookings per guest as the primary metric and guardrails on cancellations, review scores and host-side metrics. Because listings are shared across arms, a treatment that books the best listings faster takes them away from control guests, inflating the measured effect; the company reported using marketplace-aware experiment designs to correct for this interference.

### Practice with matching and limited supply

Two buyers each see three suitable listings, but both ranking lists put the same limited-stock listing first. Giving each buyer a better-looking page may concentrate demand and increase cancellations. Decide whether the system is making recommendations, temporarily reserving capacity, or committing to an assignment. A listing impression consumes no inventory, while a reservation changes what can be offered to the next buyer.

On a synthetic replay, allow one unit per listing and score both completed matches and cancellations. Keep the same arrival order for the two policies and log candidate availability at decision time. If the policy promises fair exposure to sellers, track the distribution of impressions and completed matches separately. A fair distribution of impressions can coexist with a concentrated distribution of orders when availability differs.

### Check the price and availability of the actual offer

A guest needs one place for nights 12 and 13, with a total budget of 250 dollars. The retriever returns two properties. Property A has an offer for 90 dollars a night with a 40-dollar service fee, but it is free only on night 12. Another offer at the same property is free both nights and costs 120 dollars a night plus 30 dollars. Property B has an offer free both nights at 108 dollars a night plus a 20-dollar fee.

The first offer at A would cost $2\cdot90+40=220$ dollars for the two nights, but cannot provide the requested stay. The second fits the dates and costs $2\cdot120+30=270$, beyond the budget. The offer at B meets both constraints and costs $2\cdot108+20=236$. A property-level feature such as “lowest price 90 dollars” remains useful for finding candidates. It cannot certify that an offer meets the request.

Fetch and check current offers before ranking. Use the same price basis in filtering and display, including any mandatory fees included in the budget. Reserve or revalidate inventory at booking time to account for bookings made after the search. Report how many candidates disappear because of stale prices or dates. That can distinguish an inventory problem from a poor ranking model.

```python
nights = {12, 13}
offers = [("A-short", {12}, 90, 40), ("A-full", {12, 13}, 120, 30),
          ("B-full", {12, 13}, 108, 20)]
eligible = {offer: rate * len(nights) + fee for offer, free, rate, fee in offers
            if nights <= free and rate * len(nights) + fee <= 250}
assert eligible == {"B-full": 236}
```

## The quantitative core of the ten designs

The designs above state architectures and decisions; an expert answer also derives the two or three numbers that decide whether the architecture works. This section supplies them, using the results derived in the rewritten foundation and domain chapters, and the laboratory below recomputes them.

**Design 1 (autocomplete).** A server-side p99 of 20 ms for a request that queries ten prefix shards in parallel is a statement about the slowest of ten: with independent shards, $1-(1-p)^{10}\le0.01$ requires each shard to exceed 20 ms with probability at most 0.001, so the budget applies at each shard's 99.9th percentile, not its 99th (Chapter 69). Shared slowness, such as a garbage-collection pause on a common host, correlates the shards and is handled by replication and hedging rather than by tightening each shard.

**Design 2 (notifications).** Ten billion candidate evaluations a day average about 116,000 per second, about 347,000 at a three-times peak. At 20 ms of single-core scoring per candidate, Little's law gives an offered load of about 6,900 busy cores; the Erlang C formula of Chapter 69 shows that about 7,100 cores keep the probability of queueing below 5%, a utilization near 0.98, because a large pool behind one queue needs only square-root headroom ($a+\beta\sqrt a$ with $\beta\approx1.76$ here). Separate per-shard queues would need far more slack; batching candidates per user changes the service-time distribution and should be modelled with Pollaczek–Khinchine. The decision-quality questions (fatigue as a long-term cost, delayed outcomes) are the proxy and feedback-loop problems of Chapter 68 and the delayed-label statistics of Chapter 72.

**Designs 3, 4, 6, 9 and 10 (marketplaces, pages and rankers).** Job matching and ride dispatch are congestion problems: recommending the same jobs to every seeker or assigning drivers greedily concentrates demand, which Chapter 84 models with matching under capacity, batching windows and pricing, and their evaluation needs the marketplace-interference designs of Chapters 84 and 96 (switchbacks, cluster randomization). The personalized page and the cross-surface recommender are slate problems whose value is not the sum of item scores (Chapter 78). Lodging search is a ranking problem with strong position bias; Chapter 79 derives the click models and shows why interleaving needs far fewer users than an A/B test, which for a 1% relative change in a 2% booking rate needs about 7.7 million users per arm (laboratory below).

**Design 5 (blended results).** The pricing rule and its incentive properties are derived in Chapter 80 (quality-adjusted second price for one slot, the generalized second-price auction and its equilibria, pacing as a dual variable), and this chapter's later section on auctions gives the one-slot calculation.

**Design 7 (feature platform).** 300 million item-feature reads per second are feasible only through caching, and the hit rate is set by the popularity distribution. Under Zipf popularity with exponent 1 over $n$ items, a cache holding the $K$ most popular items serves the fraction $H_K/H_n\approx(\ln K+0.577)/(\ln n+0.577)$ of reads: 0.64, 0.76 and 0.88 for $10^5$, $10^6$ and $10^7$ of $10^8$ items, so even a ten-million-item cache leaves 36 million misses per second for the backing store. The logarithm is why heavy tails make caches less effective than intuition suggests; Chapter 73 treats freshness and consistency of cached features.

**Design 8 (ranking under 100 ms).** Candidate generation fans out to several sources in parallel, so its latency is the maximum over sources, and rare stalls dominate the tail. In the laboratory, eight sources with a median of 8 ms and 2% stalls at five times the latency give a p99 of 59 ms for the slowest source, which alone breaks the 20 ms stage budget; hedging each source after its own p95 brings the p99 to 25 ms at 5% extra source calls (Chapter 69). End-to-end quality is bounded by the product of stage recalls (0.90 × 0.95 × 0.98 = 0.84 of the final ranker's top ten survive), and stage sizes should be set where the marginal recall per unit of cost is equal across stages (Chapter 68).

```python
# Laboratory: the quantitative core of Designs 1, 2, 7 and 8, using formulas derived in Chapters 68-70 and 73.
import math, numpy as np
qd_rng = np.random.default_rng(10001)
# Design 1: a 20 ms p99 for a request that queries 10 shards in parallel requires each shard's tail at 20 ms
# to satisfy 1 - (1 - p)^10 <= 0.01.
p_shard = 1 - 0.99 ** (1 / 10)
print(f"Design 1: per-shard P(latency > 20 ms) must be at most {p_shard:.5f}, i.e. 20 ms at the shard's {100 * (1 - p_shard):.3f}th percentile")
# Design 2: 10 billion candidate scorings a day, peak 3x average; a scorer takes 20 ms per candidate on one core.
avg = 10e9 / 86_400; peak = 3 * avg; S = 0.020
a = peak * S                                                 # offered load in busy cores (Little's law)
def erlang_c(c, a):
    """Probability of waiting in M/M/c with offered load a < c, computed in log space."""
    logs = [k * math.log(a) - math.lgamma(k + 1) for k in range(c)]
    lt = c * math.log(a) - math.lgamma(c + 1) + math.log(c / (c - a)); mx = max(logs + [lt])
    return math.exp(lt - mx) / (sum(math.exp(l - mx) for l in logs) + math.exp(lt - mx))
c = math.ceil(a)
while erlang_c(c, a) > 0.05: c += 1
print(f"Design 2: average {avg:,.0f}/s, peak {peak:,.0f}/s, offered load {a:,.0f} cores; Erlang C needs {c:,} cores for P(wait) <= 5% "
      f"(utilization {a / c:.3f}; square-root staffing a + beta sqrt(a) with beta = {(c - a) / math.sqrt(a):.2f})")
# Design 7: hit rate of a cache holding the K most popular of n items under Zipf(1) popularity.
def zipf_hit(K, n):
    return (math.log(K) + 0.5772) / (math.log(n) + 0.5772)        # H_K / H_n for Zipf exponent 1
n_items = 10 ** 8
for K in (10 ** 5, 10 ** 6, 10 ** 7):
    print(f"Design 7: cache of the top {K:,} of {n_items:,} items under Zipf(1): hit rate {zipf_hit(K, n_items):.3f}; "
          f"misses at 300M reads/s: {300e6 * (1 - zipf_hit(K, n_items)) / 1e6:.0f}M/s")
sample = qd_rng.zipf(1.0001, 2_000_000)                      # empirical check on a truncated Zipf sample
sample = sample[sample <= 10 ** 6]
print(f"  empirical check, n = 10^6 items, top 10^4 cached: hit rate {np.mean(sample <= 10 ** 4):.3f} vs formula {zipf_hit(10 ** 4, 10 ** 6):.3f}")
# Design 8: candidate generation fans out to 8 sources in parallel; each source is lognormal (median 8 ms) with 2% stalls at 5x.
def source(size):
    lat = qd_rng.lognormal(math.log(8), 0.25, size)
    return np.where(qd_rng.random(size) < 0.02, lat * 5, lat)
n_req, fan = 200_000, 8
plain = source((n_req, fan)).max(1)
p95 = np.quantile(source(1_000_000), 0.95)
first = source((n_req, fan)); second = source((n_req, fan)) + p95
hedged = np.where(first > p95, np.minimum(first, second), first).max(1)
extra = np.mean(first > p95)
print(f"Design 8: p99 of the slowest of 8 sources {np.quantile(plain, .99):.1f} ms; hedged after each source's p95 ({p95:.1f} ms): "
      f"{np.quantile(hedged, .99):.1f} ms at {extra:.1%} extra source calls")
print(f"Design 8: cascade recall 0.90 x 0.95 x 0.98 = {0.90 * 0.95 * 0.98:.3f} of the final ranker's top ten survive")
# Design 10: users needed to detect a 1% relative change in booking rate 2% with an A/B test.
p, d = 0.02, 0.0002; z = 2.8016
print(f"Design 10: A/B users per arm for 2.00% -> 2.02%: {2 * z ** 2 * p * (1 - p) / d ** 2:,.0f}")
```

The laboratory reproduces the figures above: a per-shard tail probability of 0.00100; 7,091 cores for 5% queueing at an offered load of 6,944; Zipf hit rates 0.636, 0.758 and 0.879, with an empirical check of 0.681 against 0.680 on a sampled Zipf workload; a fan-out p99 of 58.6 ms reduced to 25.0 ms by hedging at 5.0% extra calls; cascade recall 0.838; and 7,691,983 users per arm for the booking-rate test.

## Implementation laboratory

The laboratory implements two pieces of the designs above: an autocomplete trie with cached top-$`k`$ completions per node (Design 1), and a comparison between sending notifications by predicted open probability and by predicted uplift (Design 2).

```python
import heapq, time
import numpy as np

rng = np.random.default_rng(100)

# 1. Autocomplete trie with cached top-k completions at every node.
class Node:
    __slots__ = ("children", "top")
    def __init__(self):
        self.children, self.top = {}, []        # top: list of (-score, query)

class Autocomplete:
    def __init__(self, k=10):
        self.root, self.k = Node(), k
    def build(self, scores):
        for q, s in scores.items():                  # insert queries
            node = self.root
            for ch in q:
                node = node.children.setdefault(ch, Node())
            node.children.setdefault("$", Node()).top = [(-s, q)]
        self._fill(self.root)
    def _fill(self, node):                           # post-order merge of children's top lists
        merged = list(node.top)
        for ch, child in node.children.items():
            if ch != "$":
                self._fill(child)
            merged.extend(child.top)
        node.top = heapq.nsmallest(self.k, merged)
    def suggest(self, prefix):
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return []
        return [q for _, q in node.top]

# A synthetic query log with Zipf-distributed popularity.
syllables = ["ca", "ro", "me", "li", "to", "sa", "ne", "ma", "ri", "po", "ta", "le"]
queries = {}
for i in range(20000):
    q = "".join(rng.choice(syllables, size=rng.integers(2, 5)))
    queries[q] = queries.get(q, 0.0) + 1.0 / (i + 1) ** 0.8
ac = Autocomplete(k=10); ac.build(queries)

def brute_force(prefix, k=10):
    return [q for _, q in heapq.nsmallest(k, ((-s, q) for q, s in queries.items() if q.startswith(prefix)))]

prefixes = ["ca", "rom", "s", "ma", "lit", "tale"]
for p in prefixes:
    assert ac.suggest(p) == brute_force(p), p
t0 = time.perf_counter(); [ac.suggest(p) for p in prefixes * 2000]; t_trie = (time.perf_counter() - t0) / 12000
t0 = time.perf_counter(); [brute_force(p) for p in prefixes[:2] * 5]; t_scan = (time.perf_counter() - t0) / 10
print(f"{len(queries)} distinct queries; trie lookup {t_trie*1e6:.1f} us, full scan {t_scan*1e3:.2f} ms")
print("suggestions for 'ro':", ac.suggest("ro")[:5])

# 2. Notifications: rank by predicted open probability versus by uplift.
# Each user has a baseline probability of an active day without a notification and an
# uplift from a notification. Users who are already active have high open rates but low uplift.
n = 100_000
baseline = rng.beta(2, 2, size=n)                       # probability of activity without a send
uplift = 0.25 * (1 - baseline) * rng.beta(2, 3, size=n)  # incremental probability from a send
p_open = np.clip(baseline + uplift, 0, 1) * 0.6          # open rate rises with baseline activity
budget = n // 5                                          # we may notify 20% of users

def incremental_actives(selected):
    return uplift[selected].sum()

by_open = np.argsort(-p_open)[:budget]
by_uplift = np.argsort(-uplift)[:budget]
random_sel = rng.choice(n, size=budget, replace=False)
for name, sel in [("random", random_sel), ("top predicted open", by_open), ("top uplift", by_uplift)]:
    print(f"{name:20s} opens {p_open[sel].sum():8.0f}   incremental active users {incremental_actives(sel):7.0f}")
```

In the recorded run (7,516 distinct synthetic queries), the trie answered a prefix in about 0.6 microseconds by walking a few characters and returning a cached list, so lookup time does not depend on how many queries share the prefix; a scan of all queries took about 0.3 milliseconds, roughly 500 times longer, and the gap grows linearly with the vocabulary. The assertions confirm that the cached lists equal the exact top ten. In the notification simulation, with a budget of 20,000 sends among 100,000 users, sending to the users with the highest predicted open probability produced the most opens (about 10,000) but only about 400 incremental active users, fewer than random sending (about 990), because those users are already the most active. Sending by uplift produced about 2,100 incremental active users with fewer than half the opens (about 4,800). The open rate is the wrong objective because it rewards notifying people who would have come anyway; the exact numbers depend on the synthetic assumptions, but the ordering of the three policies follows from the construction (uplift decreasing in baseline activity, opens increasing in it).

## Interview questions with model answers

**"How would you make autocomplete suggestions fresh during a breaking news event?"** Maintain a separate trending index fed by streaming counts with a short decay constant, detect bursts relative to seasonal baselines, apply safety filters and a minimum distinct-user threshold, and merge trending candidates with the stable index at query time; this reaches minutes of freshness without rebuilding the main index.

**"Why is predicted click-through the wrong objective for notifications?"** Because the value of a notification is the change in behaviour it causes. Users likely to click are often those who would have opened the application anyway; ranking by click probability spends the volume budget on them. The objective is uplift minus fatigue and disable costs, estimated from randomized sends.

**"What makes job recommendation different from product recommendation?"** It is reciprocal (both sides must be interested), supply is congested (a job can hire one or a few people), labels are delayed and selective, and fairness is legally regulated. The score combines both sides' probabilities, includes congestion pricing, and is audited for disparate exposure.

**"How do you decide whether to show an ad in a search slot?"** Compare the slot's total value with the ad (bid times predicted click rate plus the ad's predicted shopper value, weighted by the slot's attention) against the value of the organic result it would displace; apply a relevance reserve so that irrelevant ads are not shown regardless of bid; price by a second-price rule.

**"How do you keep features consistent between training and serving in a real-time platform?"** Define each feature once in a registry, generate batch and streaming computations from the definition, log the values used at serving time for training, compute point-in-time-correct backfills, and monitor skew between logged and recomputed values.

**"Why batch requests before matching drivers to riders?"** Greedy immediate assignment is myopic; collecting requests for a few seconds and solving a minimum-cost assignment finds globally better matches, at the cost of a small added wait.

## Hard interview questions with worked answers

**Q1 (autocomplete privacy). "A journalist found that typing a person's name in your autocomplete suggests a private medical condition. How could this happen, and what changes?"** Several mechanisms: a query issued by many distinct accounts (perhaps a coordinated campaign or a viral rumour) passed the $k$-anonymity threshold; or a personalized suggestion leaked into global counts; or generated completions produced it. Immediate action: remove the suggestion and block the pattern. Structural fixes: stricter policies for prefixes that contain person names (only suggestions from an allowlist of safe templates, or none); classifiers over completions for sensitive categories (health, sexuality, criminality) with suppression rather than ranking; distinct-user thresholds weighted by account trust to resist coordinated inflation; strict separation of personal history from global counts; and an audit pipeline that samples suggestions for names. The design principle is that suggestions are statements made by the platform, so the platform needs a positive reason to make them, not merely the absence of a reason not to.

**Q2 (notification experiment). "An experiment that sends 30% more notifications shows +2% daily sessions after two weeks, and the team wants to ship. What do you check?"** Whether the gain persists: notification effects decay as users habituate and the costs (disables, uninstalls, fatigue) accumulate slowly. Check the trend of the effect over the two weeks (a declining effect suggests habituation), disable and uninstall rates in treatment versus control (even small increases remove a channel for the remaining lifetime), session quality (sessions triggered by notifications may be shorter), and whether the effect is concentrated in a segment. Before shipping, keep a long-running holdout and model the lifetime cost of a disable; a 2% short-term gain that causes a 0.3 percentage point increase in disables can be net negative within months.

**Q3 (blended page). "After launching a new ad allocator, ad revenue rose 4% and organic purchase rate fell 1% in a two-week experiment. Do you launch?"** Compute the net value: the revenue gain against the lost purchase margin and the long-term effect of lower relevance. The 1% fall in organic purchases is an immediate cost, and the long-term learning effect (shoppers trusting the page less, Hohnhold et al., 2015) is likely to grow; the experiment also may misstate advertiser-side effects because budgets are shared across arms. Recommended: estimate long-term effects with a holdout at the new ad load, decompose the revenue gain (more ads, higher-priced ads, or better-matched ads; the last is good, the first two may not be), and consider a relevance reserve that recovers organic purchases at a smaller revenue gain.

**Q4 (stale features). "A ranking model's online performance degrades every day between 6 and 8 p.m., then recovers. Features are served from a streaming platform. Hypotheses?"** Peak traffic causes the stream processors to fall behind, so session features become stale exactly at the busiest time; the model, trained mostly on fresh features, misinterprets stale ones. Confirm by plotting feature age by hour and correlating with the degradation. Fixes: scale stream processing for peak with headroom, expose feature age to the model as an input so it learns to discount stale values, fall back to batch values beyond the freshness tier, and prioritize processing for features with the largest impact.

**Q5 (dynamic candidates). "Items sold out still appear in recommendations for up to ten minutes. Why, and how do you fix it?"** The index is updated in batches (or the item store's eligibility is cached), so the sold-out signal reaches the serving path late. Fixes: propagate inventory changes through a streaming path to a fast eligibility store checked after retrieval; set the eligibility cache's time-to-live by the cost of a stale result; tombstone sold-out items in the index; and over-fetch candidates so that filtering does not empty the list. Measure "sold-out impressions" as a guardrail.

## Exercises

**Exercise 100.1.** An autocomplete service receives 400,000 requests per second at peak. The edge cache answers 85% of them. Each origin request costs 2 ms of CPU. How many CPU cores does the origin need at 60% target utilization?

*Solution.* Origin requests: $0.15\times400{,}000=60{,}000$ per second; CPU demand $60{,}000\times0.002=120$ core-seconds per second, so 120 fully busy cores; at 60% utilization, $120/0.6=200$ cores, before replication across regions.

**Exercise 100.2.** A notification decision uses the rule "send if $\hat\tau-\lambda\hat c-\mu\hat d>\theta$". Explain how you would set $\mu$, the weight on the disable probability.

*Solution.* $\mu$ should equal the value lost when a user disables notifications, measured in the same units as $\hat\tau$ (incremental activity). Estimate it as the expected future incremental activity from notifications over the user's remaining lifetime, which is lost permanently on disabling: from the long-term holdout, measure the activity difference between users with and without notifications enabled, adjusted for selection with the experiment, and integrate over the expected lifetime. Then confirm with experiments that vary $\mu$ and measure long-term retention.

**Exercise 100.3.** In the job-matching score $P(\text{apply})\cdot P(\text{positive}\mid\text{apply})^\alpha$, what happens with $\alpha=0$ and with large $\alpha$? Which failure does each cause?

*Solution.* With $\alpha=0$, the system recommends whatever members will apply to, regardless of their chances: popular and aspirational jobs get flooded with unqualified applicants, recruiters stop responding, and members are disappointed. With large $\alpha$, it recommends only jobs where members are sure to be accepted, often jobs below their qualifications that they do not want, so applications fall. The right $\alpha$ is set by experiments on confirmed applications and member satisfaction.

**Exercise 100.4.** A page has three slots with attentions $\pi=(0.5,0.3,0.2)$. Two ads have bid times click rate $1.0$ and $0.4$ (in the same value units) and shopper values $0.1$ and $0.2$; organic results have shopper values $0.6,0.5,0.4$. With $\beta=\gamma=1$ and at most one ad, which layout maximizes $V$, considering placing either ad in any slot? (Organic results shift down when an ad is inserted, and the lowest is dropped.)

*Solution.* No ad: $0.5\cdot0.6+0.3\cdot0.5+0.2\cdot0.4=0.53$. Ad A (total value $1.1$) in slot 1: $0.5\cdot1.1+0.3\cdot0.6+0.2\cdot0.5=0.83$; slot 2: $0.5\cdot0.6+0.3\cdot1.1+0.2\cdot0.5=0.73$; slot 3: $0.30+0.15+0.22=0.67$. Ad B (total $0.6$) in slot 1: $0.30+0.18+0.10=0.58$. The best is ad A in slot 1 with $V=0.83$. With $\beta$ reduced to $0.3$ (weighting revenue less), ad A's total value is $0.4$, and every layout with ad A is worse than no ad in slot 1 ($0.5\cdot0.4+0.18+0.10=0.48<0.53$); in slot 3, $0.30+0.15+0.08=0.53$, a tie. This shows how $\beta$ sets the effective relevance reserve.

**Exercise 100.5.** A two-stage cascade retrieves 2,000 candidates with 92% recall of the final ranker's top ten, and a pre-ranker keeps 300 with 96% recall of what survives. A proposal raises retrieval to 4,000 candidates (recall 95%) at 6 ms more latency, while another proposal raises the pre-ranker's output to 500 (recall 98%) at 4 ms more ranking latency. Which improves end-to-end recall more?

*Solution.* Baseline $0.92\times0.96=0.883$. First proposal $0.95\times0.96=0.912$ (+2.9 points); second $0.92\times0.98=0.902$ (+1.9 points). The first gives more recall but costs more latency; per millisecond, $2.9/6=0.48$ versus $1.9/4=0.48$ points per millisecond, equal. The choice depends on which stage has slack in its budget and on cost (more candidates also means more feature fetches).

**Exercise 100.6.** Write the sliding-window counter with hourly buckets for a 24-hour window, supporting `add(t)` and `count(t)` for non-decreasing times $t$ in seconds, in $O(1)$ amortized time per operation and $O(24)$ memory.

*Solution.*

```python
class HourlyWindow:
    def __init__(self, hours=24):
        self.h, self.buckets, self.last, self.total = hours, [0] * hours, None, 0
    def _advance(self, hour):
        if self.last is None:
            self.last = hour; return
        for step in range(min(hour - self.last, self.h)):       # expire skipped buckets
            idx = (self.last + 1 + step) % self.h
            self.total -= self.buckets[idx]; self.buckets[idx] = 0
        self.last = max(self.last, hour)
    def add(self, t):
        hour = int(t // 3600); self._advance(hour)
        self.buckets[hour % self.h] += 1; self.total += 1
    def count(self, t):
        self._advance(int(t // 3600)); return self.total

w = HourlyWindow()
for t in [0, 10, 3600, 7200, 86000]:
    w.add(t)
assert w.count(86000) == 5          # all within the window (hours 0..23)
assert w.count(86400 + 5) == 3      # hour 24 expires hour 0 (two events)
assert w.count(86400 * 3) == 0      # far in the future: everything expired
```

The window covers the current hour and the previous 23; events in the oldest bucket expire as a block when the hour advances, so the count is exact at hour granularity.


## Worked product decisions and delayed outcomes

### Search: relevance, eligibility, and candidate coverage

State what is searchable, how items enter and leave the corpus, which permissions apply, and what a successful query means. Document search may optimize finding a known document; product search must account for inventory, delivery promise, price and user intent. A relevant unavailable item is not necessarily a usable result. Content deletions and access restrictions need enforcement at retrieval and before presentation, including on cached candidates.

A hybrid retrieval baseline combines lexical matching with dense semantic retrieval. Lexical methods retain exact tokens, rare identifiers and interpretable matching; dense methods can recover paraphrases but may miss precise constraints. BM25 uses term frequency with saturation and length normalization. A typical contribution has the form

```math
\mathrm{IDF}(t)\frac{f(t,d)(k_1+1)}{f(t,d)+k_1(1-b+b|d|/\overline{|d|})}.
```

Increasing term frequency helps less after saturation, while $b$ controls document-length normalization. A dense retrieval score usually compares query and document embeddings with an agreed metric. If embeddings are normalized, cosine and inner-product ordering agree; changing normalization without rebuilding an index can change results. Query understanding may identify language, entities, spelling corrections and structured filters. Corrections must not erase intentional product codes or names; retain the original query as a retrieval branch when needed.

Merge branch candidates by item ID, apply eligibility, and measure retrieval recall against an appropriate reference. Raw lexical and dense scores are not automatically comparable. A rank-based reciprocal-rank fusion score $\sum_j1/(c+r_j)$ avoids treating arbitrary score scales as calibrated probabilities, though its constants and branch coverage still matter. A learned fusion/ranker can exploit branch evidence with labeled evaluation. ANN recall compares approximate search with exact search for the same embeddings; relevance recall compares candidates with relevant items. A model can improve one while harming the other.

A lightweight first-stage ranker reduces thousands of candidates; a more expensive cross-encoder or interaction model reranks a smaller set. Repeatedly increasing final-ranker complexity cannot recover candidates discarded earlier. Reserve explicit budgets for retrieval, filters, features and policy. Measure empty-result rate, permission correctness, latency, relevant-result coverage, and final ranking quality by query class. Query spelling, multilingual inputs, head versus tail queries and cold-start items often expose different failure mechanisms.

#### Clicks are measurements made by a policy

A click depends on examination, relevance, attractiveness, position and prior exposure. A clicked result is not necessarily satisfying; a useful snippet may answer the question without a click. Pair clicks with downstream outcomes, explicit judgments or randomized interventions where feasible. Position-propensity correction requires a model or experiment identifying the probability of examination; a deterministic ranking log alone does not identify it. Chapter 54 derives position-bias estimation and sampled-metric reversals.

For contextual action logs, inverse-propensity weighting estimates the value of a target policy $\pi$ from behavior policy $\mu$ using $\pi(a|x)/\mu(a|x)$ times observed reward, assuming consistency, the relevant absence of unobserved confounding, and support wherever the target chooses actions. Tiny propensities create high variance. Clipping reduces variance but introduces bias; normalized estimators have their own finite-sample bias. Doubly robust estimators combine an outcome model with propensity correction under specific conditions; their name does not repair missing support. For a slate, logging only the top item's marginal propensity may not support evaluation of a policy whose reward depends on the complete slate.

### Advertising: prediction, auction, and budget are coupled

First specify the commercial unit. Under cost per click, expected revenue per impression is predicted click probability times expected price per click. Under cost per conversion, it depends on conversion probability and a different payment event. A rank score such as bid times predicted click probability is meaningful under a stated objective, but quality constraints, reserves, advertiser value and long-term user experience can change allocation. A high AUC does not prove that predicted probabilities are calibrated where auction decisions occur.

For one slot with fixed quality $q_i>0$ and bid $b_i$, a simple quality-adjusted second-price mechanism ranks by $s_i=q_i b_i$. The winner pays the minimum bid needed to beat the larger of the reserve score and the next eligible score: $p_i=\max(r,s_{(2)})/q_i$, assuming this does not exceed its accepted bid under the allocation rule. Here the price is per click in the CPC interpretation. Expected charge per impression is $q_i p_i$. This is a teaching mechanism, not a claim about any particular production auction. Multi-slot generalized second-price auctions and strategic pacing do not inherit a universal truthful-bidding guarantee from the one-slot example.

An ad stack therefore separates candidate eligibility, predicted user response, allocation, price calculation, budget reservation and later settlement. Logging just the winning ad and its prediction loses the counterfactual competition needed to debug a price change. Preserve eligible competitor scores or an auditable summary, reserve rules, policy versions, calibration and allocation identifiers under a declared data-retention policy. Prevent invalid traffic and deduplicate charge events by stable identifiers. A serving retry should return the original allocation when the operation's contract requires one decision per opportunity, rather than running a different auction and spending twice.

#### Pacing and the cost of delayed settlement

An advertiser budget is a time-distributed constraint. Spending an entire daily budget in the first hour can miss later valuable opportunities. A pacer adjusts eligibility or effective bids to track a desired cumulative spending curve, often using a multiplier. Derive the curve from expected opportunity and value, not necessarily uniform clock time. A controller reacting too strongly to delayed spend can oscillate: it raises bids before outstanding clicks settle, then suppresses bids after the delayed charges arrive. Track pending obligations separately from settled spend.

With maximum budget $B$, use an invariant such as `settled + reserved <= B` for a conservative liability model. A reservation has an identifier, maximum possible charge, expiry or completion semantics, and a state transition to settlement or release. Atomic reservation avoids two concurrent auctions each reading the same remaining budget and overspending. Real CPC systems may reserve an estimate and accept bounded overspend; that is a different explicit contract. If a late charge can exceed the reserved amount, state who absorbs the difference and how the ledger reconciles it. A scalar cache of remaining budget is not a financial ledger.

![Allocation, reservation, feedback, and settlement are separate events; the feedback loop learns only from exposed actions.](../../ml-interview-book/diagrams/integrated-product-feedback.pdf)

Delayed conversions complicate both bidding and training. A fresh non-conversion is censored, not a mature negative. Attribution defines which exposure receives credit, the time window, and how multiple exposures interact. A change in attribution can change apparent model performance with no change in user behavior. Calibrate and evaluate within mature cohorts, and separate predicted click probability, conversion conditional on click, and impression-level conversion probability. Multiplying the first two is valid only when their definitions and populations align.

### Marketplaces: the decision changes the environment

A marketplace matches demand and supply. Ranking a scarce seller higher for one buyer changes availability for another; dispatching a driver changes future driver locations. Independent per-request ranking can therefore miss global constraints. Model stock, capacity, geographic feasibility, fairness or service constraints, and the decision horizon. Bipartite matching or min-cost flow may handle a batch assignment; online dispatch may require repeated optimization with forecasts and explicit opportunity costs. Chapter 125 develops the matching and flow certificates.

Separate a forecast from its decision rule. Predicting delivery time is not itself a promise policy. A promise might choose a high quantile to control late-delivery probability, subject to customer utility and operating cost. A demand forecast observed during stockouts is censored by supply: zero sales do not imply zero demand. Evaluate both forecast calibration and realized decision cost. Historical logged outcomes under a previous policy may not represent what a new allocation policy would produce.

Interference changes experimental design. A user-level A/B test can share inventory or advertiser budgets across arms, causing one arm's policy to alter the other's outcomes. Cluster randomization, market-level experiments or time switchbacks may reduce selected interference, but carry trade-offs in effective sample size, carryover and temporal confounding. Specify washout and cluster dependence. A market-level outcome can improve while one participant group worsens; inspect the distributions relevant to the stated constraints rather than only an aggregate revenue metric.

### Fraud and abuse: decisions, scarce review, and selective labels

Define the action and its time limit. Blocking a payment, temporarily holding it, requiring additional authentication and sending it to manual review have different costs and information effects. A risk probability $p$ becomes an action only after costs are specified. If allowing fraud costs $C_{FN}$ and blocking a legitimate transaction costs $C_{FP}$, with zero cost for the other two outcomes, allow has expected loss $pC_{FN}$ and block has expected loss $(1-p)C_{FP}$. Block when

```math
p>\frac{C_{FP}}{C_{FP}+C_{FN}}.
```

This threshold assumes calibrated probabilities on the deployment population and constant costs. Transaction amount, customer value and recoverability can make costs instance-specific. Accuracy is especially misleading under rare fraud: always allowing can be highly accurate while expensive. Precision, recall, cost, review load, false declines and detection delay answer different questions.

With a hypothetical perfectly informative review costing $c$, review is preferable when $c< \min(pC_{FN},(1-p)C_{FP})$. If only $M$ reviews fit in a period and each uses equal capacity, choose the largest positive expected reductions in loss; sorting by risk probability alone can be wrong. Real reviewers make errors and take different amounts of time, so use their expected residual loss and resource consumption. A review queue needs deadlines, aging and overload behavior. Expired decisions cannot silently become safe just because a queue exists.

Fraud labels arrive selectively and late. Blocked transactions do not reveal whether they would have produced a chargeback, and chargeback absence before the reporting window closes is not a definitive negative. Analyst labels may reflect current policy and varying expertise. Keep mature outcomes, review labels, appeals and heuristic flags distinct. A safe audit or exploration design may identify selected uncertainty; inverse weighting requires actual support and a defensible selection model. Do not equate a classifier trained on allowed transactions with a classifier for all attempts.

Adversaries adapt to deployed rules. Features should be available before the decision and resistant to trivial manipulation where practical. Graph features can expose linked accounts and devices, but dynamic graphs can leak future edges, concentrate false positives on shared devices, and propagate deletion obligations. An emergency rules layer can respond quickly, with versioned ownership and backtesting. Track drift in attack prevalence, score distributions, realized loss, appeals and operational latency. Retraining on an attack-corrupted or selection-biased dataset can amplify the failure rather than fix it.

### Implementation laboratory

The checks illustrate an auction price, an idempotent reservation ledger, and cost-sensitive risk decisions. The ledger is a local sequential model: a deployed system must make each check-and-write atomic and define durable recovery. No distributed transaction or real payment integration is claimed.

```python
from math import isclose

def one_slot_auction(ads, reserve_score=0):
    eligible = sorted(((q*b, key, q, b) for key, q, b in ads
                       if q > 0 and b >= 0 and q*b >= reserve_score), reverse=True)
    if not eligible:
        return None
    score, key, quality, bid = eligible[0]
    next_score = eligible[1][0] if len(eligible) > 1 else 0
    price = max(reserve_score, next_score) / quality
    assert price <= bid + 1e-12
    return key, price

key, price = one_slot_auction([('a', .04, 3), ('b', .03, 3)], .02)
assert key == 'a' and isclose(price, 2.25)

class ReservationLedger:
    # Integer minor units avoid binary floating-point money arithmetic.
    def __init__(self, budget):
        self.budget, self.settled, self.reserved = budget, 0, 0
        self.records = {}
    def reserve(self, key, cap):
        if cap < 0:
            raise ValueError('negative reservation')
        if key in self.records:
            if self.records[key]['cap'] != cap:
                raise ValueError('idempotency payload changed')
            return self.records[key]['accepted']
        accepted = self.settled + self.reserved + cap <= self.budget
        self.records[key] = dict(cap=cap, accepted=accepted, final=None)
        if accepted:
            self.reserved += cap
        return accepted
    def settle(self, key, amount):
        rec = self.records[key]
        if not rec['accepted'] or not 0 <= amount <= rec['cap']:
            raise ValueError('invalid settlement')
        if rec['final'] is not None:
            if rec['final'] != amount:
                raise ValueError('settlement changed')
            return
        self.reserved -= rec['cap']
        self.settled += amount
        rec['final'] = amount
        assert self.settled + self.reserved <= self.budget

ledger = ReservationLedger(100)
assert ledger.reserve('x', 70) and ledger.reserve('x', 70)
assert not ledger.reserve('y', 40)
ledger.settle('x', 50)
ledger.settle('x', 50)
assert ledger.settled == 50 and ledger.reserved == 0
assert ledger.reserve('z', 40)
try:
    ledger.reserve('x', 71)
except ValueError:
    pass
else:
    raise AssertionError('changed payload accepted')

def risk_action(p, false_negative=100, false_positive=5, review_cost=1):
    losses = {'allow': p*false_negative,
              'block': (1-p)*false_positive, 'review': review_cost}
    return min(losses, key=losses.get)
assert risk_action(.001) == 'allow'
assert risk_action(.2) == 'review'
assert risk_action(.99) == 'block'
print('Quality-adjusted auction, reservation retries, and three-action risk: pass')
```

### Exercises with solutions

**Exercise 100.R1 (score scales).** A lexical branch produces scores near 20 and a dense branch scores near .8. Why is summing them unjustified? **Solution.** They are not calibrated in a common unit. Lexical magnitude depends on query and corpus statistics; dense magnitude depends on the embedding and normalization. Use a validated normalization or learned fusion, or a rank-based baseline, and evaluate query classes rather than assuming a coefficient repairs every distribution.

**Exercise 100.R2 (auction price).** Quality .02 with bid 8 beats a next score of .12, with reserve score .10. Compute the CPC threshold and expected charge per impression. **Solution.** Price is $.12/.02=6$ per click; expected impression charge under the quality model is $.02\cdot6=.12$. A reserve stated in currency per click would be a different input than the reserve score used here.

**Exercise 100.R3 (concurrency).** Two workers see 50 budget units available and each reserves 40. What invariant fails, and what prevents it? **Solution.** A read followed by independent writes can reserve 80. Check and increment the ledger reservation atomically, or serialize through a single budget owner with a durable log. A retry key prevents duplicate effects from one operation but does not resolve two distinct competing operations by itself.

**Exercise 100.R4 (risk threshold).** Fraud costs 200 and a false decline costs 2. Find the binary threshold and interpret it. **Solution.** Block above $2/202\approx.00990$ under the simplified cost model. The low threshold reflects asymmetric costs, not a requirement for balanced classes. Calibration and the instance's actual costs determine whether the decision is justified.

**Exercise 100.R5 (review priority).** Two transactions have baseline expected losses 20 and 4. Perfect review costs 2 for either and only one review fits. **Solution.** Review the first, which reduces expected loss by 18 rather than 2. If their review durations differ, maximizing total benefit under time capacity becomes a resource-allocation problem and the equal-capacity ordering is no longer generally optimal.

**Exercise 100.R6 (unsupported policy).** A behavior policy never shows item $b$ in a context. Can inverse-propensity weighting evaluate a target that always shows $b$ there? **Solution.** No. Its denominator is zero and the counterfactual reward is unobserved. A modeled extrapolation is possible but rests on additional assumptions; it is not an identified IPS estimate. Collect eligible randomized support or restrict the target policy's scope.

**Exercise 100.R7 (market interference).** A recommendation test gives the treatment access to the same scarce stock as control. Why can a user-level difference be misleading? **Solution.** Treatment changes inventory available to control, violating independent-unit interpretations. The measured effect is for the interacting mixed deployment, potentially different from an all-treatment rollout. Consider market/cluster randomization or a designed switchback and analyze carryover.

**Exercise 100.R8 (selective labels).** Observed chargebacks fall after a policy blocks more transactions. Has the classifier necessarily improved? **Solution.** No. Fewer allowed transactions mechanically reduce observed chargebacks, while false declines and the fraud rate among rejected attempts remain partly unobserved. Evaluate mature loss per eligible population, user harm, decision costs and an appropriate audit strategy, rather than only the count of observed positive labels.

## Fundamentals and follow-up

### Costing product designs

**Fundamentals.** A model call costs one cent. A design serves 100,000 calls daily. Estimate its daily model-call cost.

**Follow-up.** An alternative calls the expensive model on 20% of requests and a cheaper model costing one-tenth as much on every request. Compute daily call cost and describe the quality comparison.

### Worked solutions

**Fundamentals.** The estimate is $100000\cdot0.01=1000$ currency units per day, excluding other costs.

**Follow-up.** The cheap calls cost 100 per day and the expensive calls cost 200, for 300 total. Compare the two systems on paired traffic or a randomized test. Evaluate overall utility and the requests routed away from the expensive model to see which quality changes account for the saving.

## Further reading

Ziv Bar-Yossef and Naama Kraus, "Context-sensitive query auto-completion" (WWW 2011), and Fei Cai and Maarten de Rijke, "A survey of query auto completion in information retrieval" (2016). Ashish Chandrashekar et al., "Artwork personalization at Netflix" (Netflix technology blog, 2017), and Carlos Gomez-Uribe and Neil Hunt, "The Netflix recommender system: algorithms, business value, and innovation" (ACM TMIS, 2015). Henning Hohnhold, Deirdre O'Brien and Diane Tang, "Focusing on the long-term: it's good for users and business" (KDD 2015). Malay Haldar et al., "Applying deep learning to Airbnb search" (KDD 2019), and Mihajlo Grbovic and Haibin Cheng, "Real-time personalization using embeddings for search ranking at Airbnb" (KDD 2018). Julian McAuley, Rahul Pandey and Jure Leskovec, "Inferring networks of substitutable and complementary products" (KDD 2015). Luiz Pizzato et al., "RECON: a reciprocal recommender for online dating" (RecSys 2010), on reciprocal recommendation, and Sahin Cem Geyik, Stuart Ambler and Krishnaram Kenthapadi, "Fairness-aware ranking in search and recommendation systems with application to LinkedIn talent search" (KDD 2019). Xiaocheng Tang et al., "A deep value-network based approach for multi-driver order dispatching" (KDD 2019). Chapters 69, 73, 78–80, 84 and 96 contain the derivations used here.

**Primary course material (Appendix E).** [D03: StaffML: machine-learning systems interview preparation (paper)](source:D03); [D08: Recommendation and ranking systems papers](source:D08).
