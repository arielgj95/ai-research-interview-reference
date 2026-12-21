# Amazon-style system-design mocks and maps of other companies

A shopper can find a relevant product and still be unable to buy it. The offer may be out of stock, the delivery date may have moved, or the seller may serve a different region. Commerce designs have to keep those facts current while still returning results quickly.

These handbook cases follow search, delivery, recommendations and marketplace decisions. For each one, state what promise the customer sees and what data can justify that promise at the moment it is made. The company maps describe practice topics. Check current role guidance with the hiring team. [Amazon’s hiring and interview resources](https://amazon.jobs/content/en-gb/how-we-hire)

| Mock | Prompt | Related chapters |
|---|---|---|
| 1 | Product search | Chapters 34, 79 |
| 2 | Fulfilment, delivery-time prediction and promises | Chapters 53, 84 |
| 3 | Recommendations across home page, product page, cart and session | Chapters 54, 78 |
| 4 | Sponsored products, ads ranking and marketplace auction | Chapter 80 |
| 5 | Real-time fraud, abuse and marketplace risk | Chapter 81 |
| 6 | Shared ML platform for search, recommendations, ads, fraud and fulfilment | Chapter 99 |

## Amazon System Design Track

This track emphasizes commerce search and recommendation, ads, fulfillment, fraud, forecasting, marketplace effects, and operational correctness. Strong answers frequently separate prediction from the downstream optimization or intervention that consumes the prediction.

## Mock 1: Design Amazon-Scale Product Search

Assume the interviewer asks: “Design a product-search system for a global e-commerce marketplace. It must support lexical and semantic retrieval, hundreds of millions to billions of products/offers, real-time price and availability changes, seller quality, personalization, sponsored products, and strict latency. The ranking objective should maximize customer value and purchases without returning unavailable, misleading, or low-quality results.” The central mistake is to treat this as generic document search. For e-commerce:

```math
\text{Relevance} \neq \text{Purchase Utility}
```

A textually perfect result can still be terrible if it is: out of stock, expensive relative to alternatives, slow to arrive, sold by an unreliable seller, the wrong variant, or unlikely to satisfy the user. The correct system is:

**Query Understanding → Multi-source Retrieval → Eligibility → Pre-ranking → Rich Ranking → Offer Selection → Slate Construction**

with inventory, price, seller, delivery, ads, and feedback systems tightly integrated.

**Start with the product/entity model.** I would immediately distinguish:

**Product**

from:

**Offer**

A product may represent a canonical item: “Apple iPhone 17 Pro 256 GB Black.” Several sellers may offer that same product. So:

```math
\mathrm{ProductID} \rightarrow \lbrace \mathrm{Offer}_1,\ldots,\mathrm{Offer}_n\rbrace
```

Offers can differ in: price, seller, shipping method, inventory, delivery promise, condition. This distinction affects almost every subsystem.

**Why product versus offer matters.** If search indexes every offer independently, the user may see: 20 identical iPhones from different sellers. Poor UX. Instead: retrieve/rank products first, then select best eligible offer or compactly expose alternatives. In some categories, offer-level differences matter enough to rank directly. Architecture should support both.

**Define the search objective.** A simplistic objective: $\max P(\mathrm{click})$. Wrong. A stronger conceptual objective:

```math
\mathrm{Score} = f( \mathrm{Relevance}, \mathrm{PurchaseProbability}, \mathrm{ExpectedValue}, \mathrm{Price}, \mathrm{Delivery}, \mathrm{SellerQuality}, \mathrm{Returns}, \mathrm{CustomerSatisfaction} )
```

Could predict P(click), P(addToCart), P(purchase), P(return), P(cancel). Then optimize expected customer utility under business and policy constraints.

**Purchase is not enough either.** Suppose result gets purchases but also: high return rate, bad reviews, late deliveries. Short-term conversion can be misleading. Potential quality-adjusted utility:

```math
U = P(\mathrm{purchase})V - \lambda_rP(\mathrm{return}) - \lambda_cP(\mathrm{cancel}) - \lambda_dP(\mathrm{deliveryFailure})
```

The exact production objective is company-specific. The important interview point is:

**optimize downstream customer outcome, not only click-through.**

**Scale assumptions.** Suppose 1B catalog products globally. Maybe several billion offers. Peak search traffic: 500K queries/s. Candidate corpus per locale/category: tens to hundreds of millions. Server-side latency target: p99 < 200ms or similarly tight depending surface. These numbers are illustrative. The arithmetic tells us exhaustive scoring is impossible.

**High-level architecture.**

```text
                         Search Query
                              |
                              v
                     Query Understanding
                spelling / intent / attributes
                              |
             +----------------+----------------+
             |                |                |
             v                v                v
       Lexical Search    Dense Retrieval    Behavioral Sources
             |                |                |
             +----------------+----------------+
                              |
                              v
                     Candidate Union
                              |
                              v
             Product / Offer Eligibility
                              |
                              v
                         Pre-ranker
                      ~5K -> ~500
                              |
                              v
                       Rich Ranker
                       ~500 -> ~50
                              |
                              v
                Offer / Delivery Resolution
                              |
                              v
             Diversity / Sponsored / Slate
                              |
                              v
                          Results
                              |
                              v
                       Event Logging
                              |
                              v
                   Training / Evaluation
```

Every stage has different latency and freshness constraints.

**Query understanding.** User query may be: “cheap running shoes women waterproof” Need infer: category: running shoes. gender: women. attribute: waterproof. price intent: low price. Potential brand preference: none. Other cases: “iphone case” “red dress wedding” “headphones for gym” Query understanding can include: spelling correction, segmentation, entity recognition, attribute extraction, category classification, query rewrite, intent detection. This improves both retrieval and ranking.

**Why lexical retrieval remains essential.** Dense semantic retrieval is useful. But exact product search contains many high-precision tokens: model numbers, sizes, brands, part numbers, SKUs. Query: “RTX 6090 32GB” should strongly respect exact terms. So retrieval should be hybrid:

```math
C = C_{\mathrm{lexical}} \cup C_{\mathrm{dense}} \cup C_{\mathrm{behavioral}}
```

Do not replace BM25-like lexical search with embeddings wholesale.

**Lexical inverted index.** Index terms: title, brand, description, structured attributes, category. Posting list: $\mathrm{term} \rightarrow \mathrm{ProductIDs}$. Query retrieves matching products. Fields can have different weights. Exact title/brand match may matter more than description.

**Structured attributes.** For e-commerce, structured catalog attributes are enormously valuable. Examples: color, size, material, storage capacity, screen size, compatibility. Query: “256GB black iphone” should map to structured constraints. If user specifies: $\mathrm{storage}=256\mathrm{GB}$, results with: 128GB should likely be strongly demoted or excluded depending confidence.

**Hard versus soft query constraints.** Some query terms are likely hard: “size 42”. Others soft: “cheap”. Query understanding can assign: constraint confidence. Hard: filter. Soft: ranking preference. If extraction uncertain: do not over-filter and destroy recall. This trade-off is important.

**Dense retrieval.** Encode query: $q=f_\theta(\mathrm{query},\mathrm{context})$. Product: $v_i=g_\phi(\mathrm{product})$. Similarity: $s_i=q^\top v_i$. ANN retrieves semantically related products. Useful for: synonyms, long-tail natural language, use-case queries. Example: “shoes for walking in rain” can retrieve waterproof walking shoes even without exact wording.

**Product embedding inputs.** Product encoder can consume: title, description, attributes, image, category, reviews. Multimodal embeddings are useful because catalog quality varies. Some sellers have poor textual descriptions but good images.

**Behavioral retrieval.** Use: query→purchase co-occurrence, item-to-item collaborative signals, session behavior. For query: “gaming mouse” historically purchased products are strong candidates. But behavior alone can create popularity loops. Use as one source.

**Candidate source portfolio.** Example: lexical: 3000. dense: 2000. historical query-product: 1000. personalized session source: 500. Total before dedup: 6500. After overlap: 4500 unique products. Then pre-rank to 500. Heavy rank: 50. Serve: 20-40. Numbers are illustrative.

**Product deduplication.** Same item may have: many sellers, minor catalog duplicates, different language entries. Canonicalization is critical. Duplicate products pollute search. Use: UPC/EAN identifiers, seller metadata, title/image similarity, attribute matching. Catalog quality is part of search quality.

**Variant handling.** One parent product may have variants: size, color, storage. Search may retrieve parent. Then select variant matching query/user. For: “black 256GB phone” select exact child variant. Wrong variant can look relevant at product level but fail conversion. Variant resolution belongs before final display.

**Eligibility stage.** Before expensive ranking remove products/offers violating: region availability, legal restrictions, age restrictions, seller suspension, inventory zero where unavailable, shipping incompatibility. Some constraints may be product-level. Others offer-level. Hard constraints should not merely become low rank scores.

**Inventory is dynamic.** Search index may be minutes old. Inventory changes continuously. If stale index says available but stock reached zero: bad result. Therefore final ranking/offer resolution needs fresher inventory state than main search index. Use: static/slow index plus: fresh inventory lookup/cache.

**But per-candidate live inventory RPC is too expensive.** Suppose: 500K QPS and 500 heavy candidates. That would be 250M inventory lookups/s. Need: packed candidate metadata, batched lookup, regional inventory cache, availability bitsets. Freshness architecture matters.

**Inventory state hierarchy.** Could maintain: catalog search index: minutes-level. regional availability cache: seconds-level. checkout inventory service: authoritative. Search ranking uses fast approximate availability. Checkout revalidates exact inventory. This is a common principle:

**search availability is predictive/cached; checkout is authoritative.**

**Available-to-promise versus physical inventory.** Physical stock: I. But not all inventory is sellable to every user due: reserved units, warehouse assignment, pending orders. Available-to-promise: ATP is more relevant. Search should use ATP-like serving state, not raw warehouse counts.

**Price is dynamic too.** Offers can change price frequently. Price can affect ranking strongly. But search should not require an expensive financial database transaction per candidate. Maintain low-latency price serving cache/version. Checkout revalidates final price. If price changes between search and checkout: product UX must handle it correctly.

**Seller quality.** Potential features: rating, fulfillment reliability, cancellation rate, return rate, shipping performance, account health. A cheap offer from unreliable seller may be worse. Ranker should consider expected downstream outcome. But avoid encoding future labels into historical training examples. Use point-in-time seller statistics.

**Delivery promise.** Delivery time is often critical for purchase. Search user may prefer: arrives tomorrow over: 5% cheaper but arrives next week. Need estimate $P(T\le d)$ or quantiles: $q_{50},q_{90}$. Delivery modeling will get a dedicated Amazon mock later. For search, consume a low-latency estimated-delivery feature.

**Personalization.** Same query: “laptop” for one user: gaming. For another: business ultrabook. Use: historical purchases, browsing, brands, price sensitivity, location, current session. But explicit query intent should dominate when strong. Do not let stale personalization override exact user request.

**Query–user tension.** If user usually buys cheap products but searches: “premium noise cancelling headphones” ranker should respect query. Model needs interaction between: query intent and: user profile. Personalization should be contextual, not global.

**Pre-ranker.** Cheap features: text relevance, dense similarity, category match, rough popularity, price bucket, availability. Goal: maintain high recall of final-ranker winners. If pre-ranker discards a great product: heavy ranker cannot recover. Metric: $\mathrm{Recall}@K$ relative to heavy-ranker top items or online outcomes.

**Heavy ranker.** Use richer cross-features: query-product interactions, user-product affinity, seller metrics, delivery, price competitiveness, reviews, image quality, historical query behavior. Could be DNN/Transformer. The ranker predicts several outcomes instead of directly producing an opaque score.

**Multi-task prediction.** For product i: $p_{\mathrm{click},i}$ $p_{\mathrm{cart},i}$ $p_{\mathrm{purchase},i}$ $p_{\mathrm{return},i}$.
Could also predict: expected margin/revenue if business objective uses it. Then final utility combines these with policy constraints. This decomposes diagnostics.

**Click model is not enough.** Position influences click strongly. A visually attractive but poor product can get clicks and no purchases. Purchases are better but sparser and delayed. Returns are even more delayed. Multi-task learning helps bridge frequency differences.

**Conditional purchase probability.** Could model: $P(\mathrm{purchase}|\mathrm{impression})$ directly. Or:

```math
P(\mathrm{click}|\mathrm{imp}) \times P(\mathrm{purchase}|\mathrm{click})
```

Both have trade-offs. Direct impression-to-purchase avoids click-selection conditioning but has very sparse labels. The interviewer may ask which you'd choose. Answer: likely multi-task/shared representation and evaluate both formulations.

**Purchase funnel modeling.** Conceptually:

```math
P(\mathrm{purchase}|\mathrm{imp}) = P(\mathrm{click}|\mathrm{imp}) P(\mathrm{cart}|\mathrm{click}) P(\mathrm{purchase}|\mathrm{cart})
```

This decomposes funnel. But errors multiply. Also users can buy through different paths. So decomposition is useful but not a law.

**Returns matter.** If product has: high conversion and: high return rate, ranker may over-promote if only purchase optimized. Predict $p_{\mathrm{return}}$. Then utility:

```math
U = p_{\mathrm{purchase}}(1-\lambda p_{\mathrm{return}})
```

or a more principled expected value model. Long-term satisfaction should influence ranking.

**Review quality.** Review stars are not simple truth. Need account for: review count, recency, verified purchases, potential fraud. Use Bayesian smoothing. For rating:

```math
\hat r = \frac{n}{n+m}r + \frac{m}{n+m}\mu
```

where $\mu$ is prior mean. Prevents one 5-star review dominating.

**New-product cold start.** New product has: no clicks, no purchases, no reviews. Use: catalog text/image embeddings, brand/seller priors, category features, price competitiveness. Then controlled exploration. Unknown is not bad. This is especially important in marketplaces.

**Exploration in search.** Search has stronger explicit intent than recommendation, so random exploration must be conservative. Possible: slightly rotate similarly relevant products, reserve small positions for uncertain new products. Never insert irrelevant products just for learning. Relevance floor first.

**Exploration propensities.** If using randomized ranking: log: $\mu(i,\mathrm{pos}|q,u)$. This supports bias correction and OPE. Position bias is severe in search. Without exploration, historical clicks strongly reflect old ranker.

**Position bias.** Observed click:

```math
P(\mathrm{click}) = P(\mathrm{examine}|\mathrm{position}) P(\mathrm{click}|\mathrm{examined},\mathrm{relevance})
```

Top positions get more exposure. Train raw click model naïvely and it reinforces historical ranking. Need: position feature, propensity correction, interleaving/randomization.

**Search abandonment.** No click can mean: nothing relevant, or: answer obtained from page without click, or: user left. Treat carefully. Query reformulation is strong signal: “wireless headphones” then: “wireless headphones sony” Maybe first results insufficiently precise. Search sessions provide richer labels than isolated clicks.

**Query reformulation.** Use transitions: $q_t\rightarrow q_{t+1}$. If user repeatedly refines: potential relevance failure. Could train query rewrite model from successful reformulation chains. This improves retrieval.

**Query spelling correction.** Need low latency. Candidates generated from: dictionary, language model, catalog term statistics. But aggressive correction can be dangerous for brand/model names. Example: rare product code should not be “corrected” into common word. Use confidence thresholds.

**Query expansion.** Expand: “tv” to: television. But expansion can reduce precision. Weighted expansion terms. Dense retrieval already captures some semantics. Lexical expansion should remain controlled.

**Category prediction.** Query: “lego star wars” likely toys. Category narrows search and index fanout. But ambiguous query: “apple” could be fruit or brand. Use soft category probabilities. Search multiple categories when uncertain. Do not over-filter.

**Index partitioning.** Potential partition dimensions: locale, marketplace, category. Benefits: smaller search space, lower fanout. Risks: cross-category queries. Could query top predicted categories plus global fallback. This balances latency and recall.

**Lexical index freshness.** New product listings should appear quickly. Use: base index plus: incremental delta segments. Periodically merge/compact. Same base+delta pattern we've repeatedly seen. Search queries both.

**Dense index freshness.** New product embedding enters delta ANN index. Periodic full rebuild compacts into base. Version: product encoder and: ANN index. Do not mix incompatible spaces.

**Encoder/index migration.** New dense encoder $E_2$. Need rebuild product vectors/index. Could dual-write: v1/v2 embeddings. Build index v2. Shadow. Then switch query encoder + index together. This is a coupled deployment artifact.

**Catalog updates.** Product title/attributes can change. Need incremental reindex. But seller-generated content can be malicious/spammy. Catalog ingestion should validate: schema, prohibited terms, attribute consistency. Search quality begins upstream.

**Catalog normalization.** Different sellers may describe: “1 TB” “1000GB” “1TB”. Normalize units. Similarly: sizes, colors, brand names. Structured normalization greatly improves attribute filtering/ranking.

**Multilingual search.** Query may be Italian. Catalog listing English. Dense multilingual embeddings help. Lexical translation dictionaries also useful. Need localized synonyms and units. Measure per language. Global average hides low-resource failures.

**Personalization and locale.** User in Italy searching: “charger” needs region-compatible plugs/offers. Location influences: availability, delivery, tax/price, compatibility. Some locale constraints are hard filters. Others ranking features.

**Offer selection.** After product ranker chooses product, select best offer. Potential score:

```math
\mathrm{OfferUtility} = \mathrm{PriceUtility} + \mathrm{DeliveryUtility} + \mathrm{SellerQuality} + \mathrm{FulfillmentReliability}
```

If marketplace has a “featured offer” concept, this service determines it. Again, product relevance and offer quality are separate.

**Cheapest is not always best offer.** Seller A: €95, delivery 7 days, weak reliability. Seller B: €99, tomorrow, excellent fulfillment. Many users prefer B. Offer selection should optimize expected purchase/satisfaction, not min price.

**Fulfillment mode.** Fulfilled-by-platform versus seller-fulfilled can affect: delivery accuracy, return handling, trust. Feature in offer ranking. But avoid hardcoding assumptions when data can estimate performance.

**Sponsored products.** Ads appear in search. Important separation: organic relevance and: sponsored auction. Sponsored candidates should satisfy relevance/quality floor. Then auction chooses among eligible ads. Final slate integrates organic + sponsored results. Revenue should not destroy search quality.

**Sponsored ranking.** A simplified score:

```math
\mathrm{AdScore} = \mathrm{Bid} \times \mathrm{pCTR} \times \mathrm{Quality}
```

or objective-specific variant. But organic search ranker and ad auction are separate systems. Final page compositor decides placement. Do not simply mix ad bid into organic ranking score.

**Ad relevance threshold.** If advertiser bids high for unrelated product: should not appear. Hard or strong relevance gate. This protects user experience and advertiser quality. Money cannot override semantic relevance.

**Page/slate construction.** Results should avoid: duplicate variants, same seller repeated excessively, near-identical products. May promote: diverse brands, price points, styles. But excessive diversity can reduce relevance. Slate optimization balances redundancy versus utility.

**Diversity objective.** Could use:

```math
\mathrm{SlateScore} = \sum_iU_i - \lambda\sum_{i\neq j}\mathrm{Sim}(i,j)
```

Use greedy MMR-like construction. For exact item search, diversity less important. For exploratory query: “summer dresses” more valuable. Query intent can control diversity strength.

**Query taxonomy.** Exact navigational: “Sony WH-1000XM8.” Category: “wireless headphones.” Use-case: “headphones for running.” Exploratory: “birthday gift for 10 year old.” Different queries need different retrieval/ranking behavior. One monolithic policy may still work, but query-type features are crucial.

**Long-tail queries.** Many queries are rare. Cannot rely on memorized query-product statistics. Semantic/content models provide generalization. Head queries benefit from strong behavioral signals. Hybrid architecture handles both.

**Query cache.** Head query: “iphone” occurs frequently. Could cache: lexical candidate pool, popular products. But final ranking depends on: user, inventory, price, delivery. Cache reusable candidates, not final personalized result. This reduces retrieval load.

**Candidate caching.** For query q: cache top broad candidates: $C_q$. Request-time rerank using: fresh availability, personalization, seller/price. TTL short enough for catalog freshness. This is especially useful for head queries.

**Personalized query cache.** Full user-query cache has enormous cardinality. Generally not worthwhile. Maybe session-local. Use shared query candidate cache + user-specific rank. This is a better decomposition.

**Feature fanout.** Suppose: 500K QPS and 500 candidates. Even one remote RPC/candidate gives 250M RPC/s. Impossible. Pack product and seller features. Use: candidate-service sidecars, bulk multi-get, caches, precomputed item-side transforms. This is the same systems principle as Meta ranking.

**Item-side precomputation.** If heavy ranker computes $h_i=g(\mathrm{product},\mathrm{seller})$. Precompute slow part. Online compute $`\mathrm{score}=f(q,u,h_i,\mathrm{dynamic}_i)`$. Dynamic: price, inventory, delivery remain request-time. This reduces inference cost substantially.

**Latency budget.** Suppose total backend target: 150ms. Illustratively: query understanding: 15ms. lexical+dense retrieval: 35ms. eligibility/dynamic features: 25ms. pre-rank: 15ms. heavy rank: 35ms. offer/slate: 15ms. slack: 10ms. Run retrieval sources in parallel. The exact numbers matter less than having a stage budget.

**Parallel lexical and dense retrieval.** Total retrieval latency closer to:

```math
\max(T_{\mathrm{lex}},T_{\mathrm{dense}},T_{\mathrm{behavioral}})
```

rather than sum. Use deadlines. If optional dense source misses deadline, lexical can still return. Search should degrade gracefully.

**Which sources are critical?** Lexical retrieval may be essential for exact SKU queries. Dense source optional fallback in some modes. Eligibility/inventory checks critical. Define degraded behavior per stage. This demonstrates reliability thinking.

**Straggler handling.** Search fans out across index shards. p99 may be dominated by slowest shard. Use: replication, hedged requests, early termination, top-k bounds. But hedging increases load. Trigger only after latency threshold.

**Distributed top-k merge.** Each shard returns local top: $k_s$. Coordinator merges global top-K. Need shard scoring calibrated consistently. If scores incomparable across shards: bad global ranking. Lexical scoring normalization across partitions matters.

**Approximate early termination.** If shard upper-bound score cannot beat current global top-K threshold: stop scan. This saves latency. Search engines use such pruning extensively. A strong system answer can mention score upper bounds/WAND-like approaches without needing implementation details.

**Heavy-ranker inference scale.** Suppose: 500K QPS × 500 candidates =: 250M candidate scores/s. Even modest model is enormous compute. Pre-ranker and candidate reduction are essential economically. Maybe heavy rank only top: 100–200.

**Distillation.** Train cheap pre-ranker to mimic heavy ranker plus actual outcomes. This improves recall of good candidates. Teacher labels can make candidate pruning smarter. But teacher bias should not become sole truth. Online outcomes remain necessary.

**Training data.** For every search impression log: query, user/context, candidate/product, position, retrieval sources, scores, price, availability, delivery estimate, model versions. Then later join: click, cart, purchase, return, cancel. Search logs need complete funnel.

**Historical features must be point-in-time correct.** Seller quality today cannot be used for a six-month-old impression. Price today cannot replace price at impression. Inventory today irrelevant. Historical training needs $\mathrm{Feature}(i,t_{\mathrm{impression}})$. This is particularly challenging because marketplace state changes rapidly.

**Price leakage.** If training example uses final discounted price that appeared after user search: future leakage. Offline metrics inflate. Store/resolve price snapshot at decision time. Same for delivery estimates.

**Availability bias.** Products out of stock are rarely shown. Training data underrepresents how they would perform. That's okay because policy shouldn't show unavailable items, but it complicates learning if availability becomes correlated with quality. Keep eligibility separate from preference model where possible.

**Returns are delayed.** Return window may be: weeks. If ranking optimizes return-adjusted utility, labels mature slowly. Use: mature historical examples for return head. Fast click/purchase heads use fresher data. Multi-timescale labels again.

**Cancellation reasons.** Cancellation due: customer change of mind versus: seller couldn't fulfill. Different signal. Seller-caused cancellation should strongly influence seller/offer quality. Outcome taxonomy matters.

**Purchase attribution.** Search query may lead to browse, then purchase much later. Need session attribution window. But avoid attributing every eventual purchase to initial query. Could use: last-search attribution, multi-touch, or sequence models. For ranker labels, define consistent policy.

**Search session modeling.** User may issue: q1, q2, click, back, q3, purchase. Sequence contains valuable intent. Could train query/session encoder. At request time use recent query/click history. This improves refinement queries.

**Session context.** Suppose: q1 = “laptop” then user clicks gaming models. q2 = “asus.” Current q2 should interpret in gaming-laptop context. Session state can disambiguate. Do not treat every query independently.

**Query rewrite using context.** Could expand: “asus” to latent intent: “asus gaming laptop” based on session. But should avoid overcommitting if user changed topic. Confidence-aware rewrite. Use original query as anchor.

**Personalization privacy.** Search intent can be sensitive. Use only permitted historical signals. Retention/purpose controls apply. Some users may expect explicit query to dominate more than background profile. Architecture should support opt-out/policy constraints.

**Cold-start users.** No history. Search itself provides strong intent. So product search cold-start is easier than recommendation. Use: query, location, device, population priors. Personalization can be absent initially without catastrophic quality. This is a useful distinction.

**Fraud/abuse.** Sellers may keyword-stuff titles: “iphone samsung laptop case…” Lexical retrieval can be gamed. Need listing-quality/integrity models. Spammy metadata should not dominate search. Adversarial marketplace means ranking features become targets.

**Keyword stuffing detection.** Signals: title entropy, irrelevant term density, category mismatch, buyer feedback. Potentially penalize or remove listing. This belongs upstream/in integrity layer. Do not expect ranker to solve all catalog abuse.

**Counterfeit risk.** High predicted conversion does not justify unsafe/counterfeit items. Integrity eligibility must remove/suppress. Again: business utility inside policy constraints.

**Seller gaming.** Seller may manipulate: price temporarily, reviews, inventory, clicks. Marketplace systems need fraud signals. A recommendation/search model trained directly on manipulated engagement can amplify abuse. Label provenance/trust weighting matter.

**Popularity bias.** Head products have more exposure, hence more purchases. Then ranker learns they are strong. Feedback loop. Exploration and exposure-aware modeling help long-tail/new products. But search relevance provides stronger grounding than generic feed recommendation.

**New-product exploration.** For query with several highly relevant candidates: occasionally expose promising new listing. Measure outcomes. Need strict quality floor. Use uncertainty-aware exploration. This improves market entry and model identifiability.

**Counterfactual evaluation.** With randomized swaps/propensities: IPS/DR can estimate ranking changes offline. But full page ranking is combinatorial. Variance can be high. Use OPE as screen. Online A/B remains primary evidence.

**Interleaving.** For search, team-draft or other interleaving methods can compare two rankers within same result page. Potentially more sensitive for relative preference than full A/B. But downstream purchases and marketplace interference still require broader experiments. Mention as an option, not universal solution.

**A/B testing unit.** Usually user/customer-level assignment. Sticky across sessions. Metrics: search success, purchase, revenue, returns, latency, customer satisfaction. But marketplace/seller effects can create interference. We'll return to Amazon experimentation later.

**Seller-side interference.** Treatment ranker boosts certain sellers. They change: prices, inventory, ad spend. That affects control users too. Short-term user-randomized experiment may underestimate equilibrium effects. This is analogous to Meta marketplace experiments.

**Inventory interference.** Treatment may increase demand for certain items and deplete inventory. Control users then cannot buy them. Treatment affects control supply. This is a distinctly e-commerce experiment issue. For major ranking changes, consider: regional/category cluster experiments, inventory-aware analysis, switchbacks depending scope.

**Search-quality metrics.** Offline: Recall@K. NDCG. MRR. Query-product relevance. Online: CTR. add-to-cart. purchase rate. GMV/revenue. return/cancel. latency. But no single metric suffices.

**Query success.** Define maybe: successful purchase, qualified click, no reformulation, no immediate back. A composite search-success signal can be useful. But avoid opaque metric that teams cannot diagnose. Keep decomposed components.

**Zero-result rate.** Important basic metric. If retrieval/index changes increase: P(no result), serious regression. But returning irrelevant junk merely to avoid zero results is also bad. Use relevance threshold. Fallback suggestions can help.

**Query coverage.** Head versus tail. Brand. Exact SKU. Natural language. Misspellings. Long queries. Evaluate all separately. Average relevance can hide catastrophic exact-match regression.

**Exact-match guardrail.** For known SKU/model-number query: correct product should rank near top. This can be a deterministic/sentinel regression suite. Neural ranker should not override obvious exact product identity accidentally.

**Price-sensitive users.** Could estimate price elasticity. But beware discriminatory/undesirable pricing implications. Ranking can personalize which products are shown without necessarily changing price. Policy boundaries should be explicit. Do not assume all personalization is permitted.

**Delivery-sensitive users.** User searching shortly before holiday may prioritize fast arrival. Context: date, location, delivery need. Could infer from query: “arrives tomorrow” as hard preference. Delivery estimate should become key ranking feature.

**Inventory-aware candidate generation.** If region has no available offer: don't waste ranking compute. Retrieval index can store coarse availability. Then fresh final check. Two-stage availability filtering reduces candidate volume.

**Regional fulfillment.** Same product may have different delivery in: Milan versus: Genoa. Therefore delivery and availability are user-location specific. Cannot precompute one global score. Need regional fulfillment features.

**Search index sharding by marketplace.** Global catalog may share product identity but: price, inventory, legal eligibility, seller offers differ by country. Use marketplace-specific index overlays. Common product representation + local offer layer can reduce duplication.

**Catalog base + marketplace overlay.** Base: canonical product attributes/images. Marketplace overlay: offers, price, inventory, seller, local restrictions. This is a clean architecture. Search retrieval can mostly use base catalog. Final rank/offer resolution uses local overlay.

**Failure: highly relevant products disappear suddenly.** Potential: eligibility bug, inventory cache stale false-zero, index partition missing. Trace funnel: retrieved? eligible? pre-rank? rank? slate? A stage-by-stage candidate funnel is essential for debugging.

**Failure: exact SKU search returns semantically related alternatives above exact item.** Dense model overpowering lexical exact-match. Add exact-match features/guardrail. Hybrid retrieval/ranking should preserve precision for navigational queries.

**Failure: CTR improves, purchase rate falls.** Model learned clickbait products. Inspect: purchase head, query relevance, price/offer quality. Optimize lower funnel. Do not celebrate clicks.

**Failure: purchase rate rises, return rate rises more.** Ranker promotes attractive but disappointing products. Need return-adjusted utility, quality/seller features. This is classic e-commerce objective mismatch.

**Failure: search relevance good, conversions down in one region.** Check: inventory, delivery promise, price, seller availability. Search model may be fine. Marketplace state can dominate. This is why e-commerce search cannot be debugged only at retrieval layer.

**Failure: fresh products absent for hours.** Delta index pipeline broken. Check: catalog ingestion, embedding generation, base+delta query path. Slice by product age.

**Failure: new dense encoder improves offline semantic relevance but hurts exact queries.** Expected trade-off. Hybrid ranker should query-type condition lexical/dense weight. Protect exact-match suite. One global weight is insufficient.

**Failure: p99 latency spikes for broad queries.** Broad lexical posting lists or too many categories/shards. Use: query planning, posting-list pruning, category routing, early termination. Broad queries are worst-case search load.

**Failure: feature service overloaded after ranker upgrade.** Candidate count or dynamic feature set grew. Compute: QPS × candidates × reads. Move slow/static features upstream/precompute. Do not assume ranker model is bottleneck.

**Failure: results show duplicate products from different sellers.** Canonicalization/offer grouping failed. Fix product-offer entity model. Do not try to teach ranker to suppress duplicates ad hoc.

**Failure: cheapest seller wins but complaints increase.** Offer selection overweights price. Add delivery/reliability/returns. Cheapest != highest customer utility.

**Failure: available item becomes unavailable at checkout.** Search availability stale. Measure: availability-consistency rate. Improve ATP freshness. But checkout must always revalidate. Zero mismatch may be impossible under concurrency. Need graceful handling.

**Failure: product sold out because treatment caused demand spike.** Experiment/interference issue. Inventory is shared resource. Treatment changes supply available to control. This should trigger marketplace-aware analysis.

**Failure: one seller captures huge share after deployment.** Could be legitimate improved offers. Could be seller-quality calibration bug. Inspect: price, delivery, conversion, seller diversity. Concentration shifts should be monitored.

**Failure: long-tail sellers disappear.** Popularity feedback or pre-rank too aggressive. Check cold-start exploration and source recall. Marketplace health matters. But don't force equal exposure regardless of quality.

**Failure: model highly favors sponsored products indirectly.** Organic ranker should not consume bid as relevance feature unless intentionally designed. Keep auction economics separated from organic relevance. Inspect final slate compositor. This is an important governance boundary.

**Failure: offline NDCG improves but online purchase falls.** Potential: offline labels position-biased, delivery/price features stale, objective mismatch, feature leakage. Online randomized experiment wins. Offline retrieval/ranking scores are only proxies.

**Failure: conversion model calibrated globally but poor in high-price segment.** Segment calibration. Economic impact may be concentrated. Monitor by: price band, category, marketplace, new products. Global averages insufficient.

**Failure: seller quality feature unexpectedly predicts future returns too well offline.** Check leakage. Maybe seller return rate includes future data. Point-in-time reconstruction bug. This is exactly the kind of feature that easily leaks.

**Search release bundle.** A production release includes: query-understanding model, lexical config, dense query encoder, product encoder/index version, pre-ranker, heavy ranker, feature schema, offer-selection logic. Not one checkpoint. Compatibility must be explicit.

**Release sequence.** Offline relevance. Exact-query sentinels. Shadow candidate/ranking. Latency/load test. Canary. A/B. Progressive rollout. Rollback must preserve prior: indexes, models, feature versions. Search infrastructure is multi-component.

**Strong 5-minute Amazon-style answer.** A strong answer would sound like: “I would first separate canonical products from marketplace offers because relevance is primarily product-level while price, seller, inventory and delivery are offer-level. The search stack uses hybrid lexical, dense and behavioral retrieval to generate a few thousand product candidates; hard eligibility removes regionally unavailable or policy-ineligible items; a cheap pre-ranker reduces the set; and a richer multi-task ranker predicts click, cart, purchase, return and cancellation outcomes.” Then: “Lexical search remains first-class because e-commerce queries contain exact brands, model numbers and structured attributes, while dense retrieval handles natural-language and semantic intent. Query understanding extracts category and attributes with confidence so exact constraints such as size or storage can filter when certain without destroying recall when ambiguous.” Then: “Marketplace state is much fresher than the main search index. I would use a base catalog plus marketplace-specific overlays, with regional caches for available-to-promise inventory, price, seller quality and estimated delivery. Search uses fast approximate state; checkout remains authoritative. I would never issue one live inventory or feature RPC per candidate because the fanout is prohibitive.” Then: “Training logs the complete search funnel and uses point-in-time-correct price, seller, inventory and delivery features. Unshown products are counterfactual unknowns, not negatives, and position bias requires controlled exploration or propensity-aware learning. New products use content and seller priors plus conservative exploration rather than being permanently suppressed by missing behavioral history.” Finally: “The objective is not CTR. I would optimize purchase and customer utility while penalizing returns, cancellations and poor fulfillment, with hard integrity constraints. I would also treat inventory as a shared marketplace resource in experimentation because a treatment can deplete stock and affect control users. The system has to jointly solve information retrieval, marketplace state freshness and downstream customer value.”

That is the Amazon product-search answer to internalize. 

**What separates a senior answer.** A medium answer says: “Use Elasticsearch/BM25 plus a semantic model, then rank by conversion probability.” A senior answer distinguishes products, variants and offers; keeps lexical exact matching first-class; separates slow catalog state from fast price/inventory/delivery overlays; reasons about available-to-promise rather than raw stock; understands why per-candidate fresh-state RPC fanout is impossible; uses point-in-time marketplace features to prevent leakage; models lower-funnel outcomes including returns and cancellations; treats new products as uncertain rather than bad; preserves organic relevance separately from sponsored auction economics; and recognizes that inventory depletion creates experimental interference between treatment and control.

### Expert check: Mock 1 (product search)

**The cascade sets an upper bound, stage by stage.** If query understanding is right 98% of the time, retrieval finds the wanted product 92% of the time, eligibility filtering wrongly removes 1% and the pre-ranker keeps 95%, at most $0.98\times0.92\times0.99\times0.95=0.85$ of queries can surface the wanted product, whatever the ranker does. The mock's advice to debug search from the first stage follows: the largest loss is usually retrieval, and per-stage recall on a judged query set shows where (Chapter 79; the pre-ranker cut is sized in the expert check of Chapter 137's Mock 1). Exact identifiers belong to the lexical path because dense recall on part numbers is low, and the router that sends a query to each path is itself a stage with its own error.

**Rubric: what fails the bar.** A candidate fails who uses dense retrieval alone, encodes price and stock in the embedding, ranks by relevance without delivery, returns or seller quality, or evaluates offline on clicks without position correction. A candidate passes who separates static index from dynamic offer state, sizes each stage, computes the cascade's recall bound, and measures purchase-level outcomes online.

## Mock 2: Design a Fulfillment, Delivery-Time Prediction, and Promise System

Assume the interviewer asks: “Design the system that predicts when an order will arrive and decides what delivery date to promise the customer. It must account for inventory location, fulfillment-center selection, pick/pack queues, carrier networks, weather, traffic, peak demand, and uncertainty. The promise must be reliable enough to build customer trust while remaining competitive.” The first distinction to make is:

```math
\text{ETA prediction} \neq \text{delivery promise policy}
```

The predictive model asks: “What distribution of arrival times do I expect?” The promise system asks: “Given that uncertainty and the business/customer objective, what date should I commit to?” Those are different layers. A strong answer starts there.

**Do not predict only one arrival timestamp.** A point estimate such as $\hat T = 31.5\text{ hours}$ is insufficient. Operations are stochastic: pick delay, warehouse congestion, truck delay, weather, failed handoff. What we need is a distribution: $P(T\mid x)$ or useful quantiles: $q_{50},q_{80},q_{90},q_{95}$. Then the promise policy can choose its risk level.

**Promise as a reliability constraint.** Suppose we want $P(T\le d)\ge0.95$. Then promise date: $d = \inf \lbrace t:P(T\le t)\ge0.95 \rbrace$. Essentially: $d=q_{95}$. If customer selected premium service maybe threshold differs. The critical point is:

**promise date comes from calibrated uncertainty, not simply mean ETA.**

**High-level architecture.**

```text
Customer / Search / Cart Request
              |
              v
      Product / Offer Candidate
              |
              v
     Available-to-Promise Service
              |
              v
       Fulfillment Planner
    inventory + FC + route options
              |
              v
       ETA Distribution Model
              |
              v
         Promise Policy
              |
              v
     Search / Cart Promise
              |
              v
          Checkout
              |
         revalidation
              |
              v
     Reservation / Allocation
              |
              v
      Fulfillment Execution
              |
              v
      Realized Delivery Events
              |
              v
   Training / Calibration / Ops
```

There are really three systems here:

1. fulfillment-plan generation;
2. ETA estimation;
3. promise selection.
4. Start from order decomposition

A delivery is a sequence of stochastic stages. For order o:

```math
T_{\mathrm{total}} = T_{\mathrm{allocation}} + T_{\mathrm{pick}} + T_{\mathrm{pack}} + T_{\mathrm{handoff}} + T_{\mathrm{linehaul}} + T_{\mathrm{lastmile}}
```

Possibly add: customs, sortation, transfer. Each stage has uncertainty. A useful architecture models either: the stages individually or: the total jointly with stage features.

**Why stage decomposition helps.** Suppose late deliveries spike. A single black-box ETA model only says: predictions got worse. Stage-level structure lets us ask: pick queue? carrier? last-mile? warehouse transfer? Operational diagnosis becomes much easier. Also some stages are already completed at different order lifecycle points. The model should update ETA as uncertainty collapses.

**Search-time versus checkout-time ETA.** At search: we may not know exact selected offer, inventory unit, fulfillment center, or route. Need fast approximate ETA. At checkout: we know destination, quantity, current inventory, selected offer, and more precise capacity state. Therefore use multi-stage prediction. For example: search-time: coarse cached estimate. product-detail/cart: richer estimate. checkout: authoritative planning + revalidation. This is a major system-design principle.

**Search-time requirement.** Search may rank hundreds of products. You cannot run full fulfillment optimization for every product. Suppose 500K search QPS, 200 products ranked. That's: 100M delivery evaluations/s. Need a cheap approximate path. Use: regional cached delivery features, coarse fulfillment zone, top likely source FC, precomputed transit estimates. Only top-K candidates receive richer computation.

**Multi-stage delivery scoring.** For example: Stage 1, all candidates: cheap: $\hat q_{90}^{\mathrm{coarse}}$. Stage 2, top 50: richer route/FC features. Stage 3, cart/checkout: exact inventory + route planning. This is analogous to retrieval/pre-rank/heavy-rank in search. Delivery estimation also benefits from cascaded computation.

**Available-to-promise is not physical inventory.** Physical inventory: $I_{\mathrm{physical}}$. But some units may be: reserved, damaged, allocated, inbound, not reachable by deadline. What matters is:

```math
\mathrm{ATP} = \text{inventory actually allocatable to this order}
```

The promise system must consume ATP-like state. A physical-stock count can be misleading.

**Inventory graph.** Think of fulfillment network as graph: nodes: fulfillment centers, sort centers, delivery stations, carrier hubs, customers. Edges: transportation legs. An item can originate from multiple FCs. The planner asks: which source/path minimizes expected cost and delivery risk subject to inventory and capacity? This is partly operations research, not pure ML.

**Fulfillment-center choice.** For item i, candidate FC set: $F_i$. For FC f, route r: expected delivery utility:

```math
U(f,r) = C_{\mathrm{ship}} + \lambda E[T] + \mu \mathrm{Risk}(T) + \nu \mathrm{CapacityCost}
```

Then choose feasible plan. Exact objective depends business policy. The key is that ETA prediction is embedded inside a constrained planner.

**Why nearest FC is not always best.** Nearest warehouse may be: overloaded, low inventory, carrier capacity constrained. A slightly farther FC could deliver earlier. Therefore fulfillment selection needs: inventory and: queue/network state. Geographic distance alone is insufficient.

**Queueing features.** Important dynamic features: FC pick backlog, pack backlog, labor availability, cutoff time, sort-center congestion, carrier pickup capacity. If FC normally fast but currently saturated: historical average ETA is wrong. Queue state must enter the model/planner.

**Queueing nonlinearities.** As utilization approaches: $\rho\to1$, waiting time can rise sharply. For a simple M/M/1 intuition: $W = \frac{1}{\mu-\lambda}$. Not a literal fulfillment model, but useful intuition: a 5% demand increase near saturation can create far more than 5% delay. This is why capacity state must be explicit.

**Cutoff times.** Order at: 15:55 and carrier cutoff: 16:00 is different from: 16:05. Features must include: time until cutoff, day of week, holiday calendar. Delivery prediction has discontinuities. A model needs temporal features or explicit rules around hard operational cutoffs.

**Carrier network.** Different carriers/routes have: different distributions. Features: origin, destination, service class, weekday, package size, historical lane performance, current disruptions. Could maintain lane-level model:

```math
P(T_{\mathrm{carrier}}\mid \mathrm{origin},\mathrm{destination},\mathrm{carrier},\dots)
```

This can feed total ETA.

**Weather.** Weather affects: airport delays, roads, last-mile delivery. Use forecast features carefully. At search-time for a promise several days away, forecast uncertainty itself matters. Do not use only point forecast. Potential features: precipitation probability, storm alerts, temperature extremes.

**External disruption features.** Examples: strikes, airport closure, major event, natural disaster. These are sparse but high impact. Pure historical model may fail. Need rule/incident override layer. This is important:

**ML ETA should support operational overrides for known disruptions.**

**ETA model choices.** Could use: GBDT for tabular structured features. Deep networks for high-cardinality embeddings: FC, route, ZIP/postcode, carrier, product class. Survival/time-to-event models. Quantile regression. Distributional model. For interview, architecture matters more than choosing one algorithm. A strong baseline might indeed be GBDT with calibrated quantiles.

**Quantile regression.** Train: $\hat q_\tau(x)$ with pinball loss:

```math
L_\tau(y,\hat q) = \max( \tau(y-\hat q), (\tau-1)(y-\hat q) )
```

For $\tau=0.9$, learn 90th percentile ETA directly. Useful because promise policy often cares about tail.

**Quantile crossing.** If independently train: $q_{50},q_{90},q_{95}$, may get: $q_{90}< q_{50}$. Invalid. Use monotonic parameterization or post-processing. This is a nice technical detail to mention.

**Distributional prediction.** Alternative model predicts parameters: $\theta(x)$ of arrival-time distribution. Then derive quantiles. Could use mixture distributions because shipping times are multimodal: same day versus: next day depending cutoff. Again, validate calibration.

**Calibration is more important than point RMSE.** Suppose predicted: $q_{95}=2\text{ days}$. Across similar predictions, approximately 95% should arrive by that time. If only 80% do: promise is overconfident. If 99.9% do: promise may be too conservative. So monitor coverage: $`\mathrm{Coverage}_\tau = P(T\le \hat q_\tau)`$. Target: $`\mathrm{Coverage}_\tau\approx\tau`$. 

**Calibration by slice.** Global 95% coverage can hide: urban 99%, rural 85%. Slice by: region, carrier, FC, service level, product class, weather regime, day of week. Promise reliability should be segment-aware.

**Customer promise policy.** Given distribution, promise date isn't automatically $q_{95}$. Policy may consider: customer expectation, service tier, competitiveness, cost of late promise, cost of overly conservative promise. Conceptually choose:

```math
d^* = \arg\min_d [ C_{\mathrm{late}}P(T>d) + C_{\mathrm{conservative}}(d) ]
```

This makes distinction between prediction and decision explicit.

**Cost of overly conservative promises.** If model could safely promise tomorrow but says three days: customers may not purchase. Search rank may fall. Conversion drops. Therefore always promising very conservatively is not optimal. Need calibrated risk balancing.

**Cost of aggressive promises.** If promise tomorrow but frequently arrive day 3: customer trust suffers, support cost, refunds, future retention. Late promise failure can be nonlinear. The objective must price customer trust.

**Promise tiers.** Could have: same-day, next-day, standard. If estimated distribution doesn't satisfy tier SLA: do not offer that option. Eligibility for service class can be expressed: $P(T\le d_{\mathrm{tier}})\ge \tau_{\mathrm{tier}}$. This is cleaner than forcing every order into every service level.

**Search ranking integration.** Search uses delivery feature. Potential utility:

```math
\mathrm{Score} = \mathrm{Relevance} + \lambda \mathrm{Conversion} + \mu \mathrm{DeliveryUtility}
```

A product arriving tomorrow may outrank slightly cheaper product arriving next week. But ranking should use the customer-specific promise estimate. This ties fulfillment to discovery.

**Dangerous feedback loop.** If faster-delivery products get ranked higher: they receive more demand. More demand loads their FC. Queue grows. Their future delivery slows. Thus:

```math
\mathrm{FastPromise} \rightarrow \mathrm{MoreDemand} \rightarrow \mathrm{MoreCongestion} \rightarrow \mathrm{SlowerETA}
```

This is a closed-loop control problem. A static ETA model will be systematically wrong under ranking-policy changes.

**Capacity-aware promise.** Fulfillment planner should consume: current and forecasted demand. Not only historical averages. Potential: $`\mathrm{QueueForecast}_{f}(t+h)`$ for each FC. Promise model should anticipate incoming load. Otherwise it always reacts late.

**Demand forecasting.** For each FC/product/region: forecast: orders, units, labor demand. This can be separate model. Fulfillment planner combines: current backlog plus: forecasted arrivals. Prediction architecture becomes:

```math
\mathrm{DemandForecast} \rightarrow \mathrm{CapacityState} \rightarrow \mathrm{ETA}
```

This is more robust than using only instantaneous queue.

**Search-policy feedback must enter forecast.** A new ranker may shift demand. Historical demand forecast becomes stale. During ranking experiments, feed treatment allocation into demand/capacity simulation. This is important for Amazon experimentation.

**Authoritative checkout revalidation.** Search-time promise: “Arrives tomorrow.” By checkout: inventory may have changed. Need re-run fulfillment plan. If promise changes: show updated date before purchase. Never commit based on stale search cache. Checkout becomes authoritative transition point.

**Reservation at checkout.** After checkout, reserve: inventory and potentially: capacity slot/fulfillment plan. This reduces later promise invalidation. Order obtains fulfillment plan version: PlanID. Execution may still replan after failures, but customer commitment remains controlled.

**Reservation is not free.** Over-reserving capacity/inventory can reduce utilization. Need reservation TTL and release. Cart is usually not strong enough for hard reservation unless policy says. Checkout is stronger commitment. This is standard inventory economics.

**Split shipments.** Order contains items: A, B, C. Could ship separately. Customer promise may be: all items by one date or: per-shipment dates. Planner may minimize: delivery time, shipping cost, number of boxes. This becomes combinatorial. Need explicit objective.

**Multi-item order optimization.** Suppose A and B in FC1, C in FC2. Options: two shipments quickly or: transfer C to FC1 and ship together later. Objective:

```math
\mathrm{Cost} = \mathrm{shipping} + \mathrm{handling} + \mathrm{customer} \mathrm{delay} + \mathrm{split} \mathrm{penalty}
```

This is operations-research territory. The ML ETA model evaluates route consequences; optimizer chooses plan.

**Why not let neural model choose route directly?** Because feasibility, inventory conservation, capacity, and business constraints need deterministic guarantees. Use: ML for estimates plus: solver/planner for constrained decision. This is an Amazon-specific pattern worth internalizing.

**Fulfillment graph solver.** Inputs: candidate FCs, inventory, capacity, route options, predicted distributions. Outputs: feasible plans. Could use: min-cost flow, mixed integer optimization, heuristics. At massive online scale, exact optimization may be too slow. Use constrained heuristics/precomputation.

**Online versus offline planning.** Offline: precompute likely lane costs, FC-serviceability, routing tables. Online: combine current inventory/capacity. This reduces latency. Same fast/slow decomposition appears again.

**Route graph versioning.** Transit network changes: new FC, carrier lane, service blackout. Version: GraphVersion. ETA prediction must know which graph produced route. A model trained on old network may need retraining/recalibration.

**Product-specific handling.** Large furniture: special carrier. Hazmat: restricted routes. Frozen food: temperature chain. Product features alter feasible route and time distribution. Do not use one generic last-mile model blindly.

**Package dimensions.** Package size affects: sorting, carrier eligibility, vehicle capacity. Catalog dimension errors can cause ETA mistakes. Input-data quality is operationally important. Need fallback/integrity checks for suspicious dimensions.

**Delivery location features.** Destination representation: postal code, urban/rural, distance to station, building type, historical delivery success. But privacy/minimization matters. Use appropriate coarse features if exact address not needed.

**Last-mile complexity.** Last mile often has large variance due: driver route, traffic, customer access, failed attempts. Use route-level features near execution. Search-time promise may model distribution coarsely. As package reaches station, update ETA more precisely.

**Dynamic re-estimation.** At order lifecycle events: picked, packed, departed FC, arrived sort center, out for delivery, recompute: $P(T|\mathrm{latestState})$. This customer-facing ETA can improve over time. But original promise should be tracked separately. Do not rewrite history by changing the promise metric.

**Promise versus ETA after purchase.** Store PromiseDate at checkout. Later show: updated ETA. For reliability evaluation: late if actual > original promise. Do not evaluate against continuously revised ETA. Otherwise system can “cheat” by moving target. This is a very important metric distinction.

**Promise reliability metric.**

```math
\mathrm{OnTimeRate} = P(\mathrm{ActualDelivery}\le \mathrm{PromisedDate})
```

But also measure: how conservative promise was. For example $\mathrm{Slack} = \mathrm{PromisedTime}-\mathrm{ActualTime}$. Large positive slack means you could potentially promise more aggressively. Need both reliability and sharpness.

**Proper scoring perspective.** For probabilistic ETA, evaluate: calibration and: sharpness. A model saying: “sometime in next month” is calibrated but useless. We want narrow distributions that remain calibrated. Could use: CRPS, pinball loss, interval width.

**Search-time cache key.** Delivery estimate depends on: product/offer, destination region, service level, time bucket. Could cache:

```math
(\mathrm{product},\mathrm{region},\mathrm{timeBucket}) \rightarrow \mathrm{ETAFeatures}
```

Not exact per-user address for broad search. Top-K gets precise refinement. This gives scalable ranking feature.

**Coarse zone estimates.** Map destination to fulfillment zone. Precompute: best likely FC, median transit, tail estimate. This lets search score thousands of candidates cheaply. Then refine top candidates using actual postal code. Cascaded accuracy.

**Delivery feature materialization.** For popular products/regions: precompute: next-day eligibility, likely promise. Refresh frequently. Head traffic benefits from cache. Long-tail computes on demand. This is economically efficient.

**Freshness SLOs.** Different components: route topology: hours/days. carrier performance: minutes/hours. FC queue: seconds/minutes. inventory: seconds. weather: minutes. Promise cache: seconds/minutes. Again, don't force one refresh interval.

**Event pipeline.** Execution events: order placed, inventory allocated, pick start/end, pack, carrier handoff, sort arrival/departure, delivery attempt, delivery complete. Each timestamp becomes training evidence. Need high-quality event semantics. If scan events are missing/late, stage durations appear wrong.

**Data quality.** A delivery marked late may really be: missing scan. Train naïvely and model learns incorrect delay. Need event-quality validation. Potentially infer latent stage from neighboring scans. Operational telemetry quality is part of ML quality.

**Censoring.** Orders not yet delivered have unknown final delivery time. Do not label them late prematurely. Use: mature windows or: survival modeling. Same delayed-label principle as before.

**Survival analysis.** If interested in time-to-delivery: hazard: $h(t|x)$. Survival: $S(t|x)=P(T>t|x)$. Handles right-censored orders naturally. Then $P(T\le d)=1-S(d)$. This is a strong modeling option when many in-flight orders exist.

**Training sample weighting.** Peak-period data can dominate. But future normal operations differ. Need representative mixture across: peak/nonpeak, regions, carriers, product types. Potentially upweight rare disruptions for tail modeling. Do not train only on average days.

**Tail-event importance.** Promise failures often come from rare events. Average MAE may ignore them. Use: tail-specific losses, quantile objectives, stratified evaluation. Promise systems care strongly about tails.

**Cold-start FC or route.** New fulfillment center has no historical performance. Use: facility attributes, region, network position, similar FC priors. Hierarchical model can share strength. Then recalibrate as observations accumulate.

**New carrier/service.** Same cold-start issue. Use service-level priors and route characteristics. Do not assign arbitrary high confidence with little data. Uncertainty should widen. Promise policy can become more conservative temporarily.

**Calibration under distribution shift.** Holiday peak: historical calibration may fail. Need: online residual monitoring, fast recalibration. Could maintain per-slice correction:

```math
\hat q_\tau' = \hat q_\tau + \Delta_{\mathrm{slice}}
```

This is lower risk than retraining full ETA model every hour.

**Residual monitoring.** For completed shipments compute $r=T_{\mathrm{actual}}-\hat T$. Track by: FC, carrier, lane, day, weather. If residual shifts positive: system underpredicting. Use alerts and calibration updates.

**Quantile coverage monitor.** For q90 predictions:

```math
\mathrm{Coverage}_{90} = \frac{\text{no. }(T\le q_{90})}{N}
```

If $`\mathrm{Coverage}_{90}=75\%`$, serious undercoverage. If: 99%, possibly too conservative. Monitor continuously.

**Calibration lag.** Completed deliveries give delayed feedback. By the time you detect carrier issue, many promises already made. Supplement with leading operational signals: carrier scan delays, queue growth, weather. Use these for proactive adjustment.

**Incident override.** If snowstorm hits region: could temporarily widen promise: $d \leftarrow d+\Delta$. This can be rule/policy overlay. Do not wait for model to relearn storm from delayed completed orders. Operational systems need override channel.

**Overrides need auditability.** Store: reason, scope, start/end time, operator/system. Otherwise it's impossible to evaluate model separately from manual interventions. Promise outcome should record whether override applied.

**Avoid permanent overrides.** Emergency multiplier can linger after incident. Use TTL/expiry. Similar to incident rules in fraud systems. Temporary operational control should expire unless renewed.

**Search-ranking feedback under congestion.** Suppose fast-delivery product gets ranked higher. Demand shifts to FC1. FC1 congests. ETA worsens. If ranker consumes updated ETA quickly, it shifts demand elsewhere. This forms control loop. Need damping.

**Avoid oscillation.** If ranker reacts instantly to congestion: traffic shifts FC1→FC2. FC2 congests. Then back. Use: smoothed queue forecasts, hysteresis, capacity shadow prices. Same control-system issue as model routing.

**Capacity shadow price.** Represent scarce fulfillment capacity with cost: $\nu_f(t)$. Planner objective:

```math
\mathrm{ExpectedCost} + \nu_f(t)\cdot \mathrm{ResourceDemand}
```

As FC saturates: $\nu_f\uparrow$. This discourages sending marginal orders there. Elegant way to integrate queue pressure.

**But customer promise remains primary constraint.** Don't silently route to a much slower plan just to reduce internal cost if service commitment requires otherwise. Use feasible set: plans satisfying: $P(T\le d_{\mathrm{service}})\ge\tau$. Then optimize cost within feasible plans. Hard service tier first.

**Search versus checkout inconsistency metric.** Measure:

```math
P( \mathrm{Promise}_{\mathrm{checkout}} > \mathrm{Promise}_{\mathrm{search}} )
```

Large rate means search estimates are too stale/aggressive. This directly impacts customer trust. Track by query/region/product.

**Cart aging.** User adds item to cart. Returns hours later. Delivery promise may change. Cart should not indefinitely freeze stale promise unless reservation policy supports it. Clearly communicate updated promise. This is a product semantics decision.

**Inventory race.** Two customers see last item. Both search promise next-day. Only first checkout gets it. Search-time availability is inherently race-prone. Authoritative checkout resolves. You cannot guarantee search snapshot under concurrent purchases without expensive reservation. Design graceful expectation.

**Promise error decomposition.** Late order. Was cause: bad prediction? unexpected execution disruption? planner selected bad route? inventory mismatch? carrier failure? Separate attribution. Do not train ETA model to compensate for a deterministic planner bug without understanding.

**Root-cause taxonomy.** For late deliveries: inventory allocation, FC queue, missed cutoff, linehaul, sort center, last mile, address issue, weather. Track root cause. This informs whether to change: model, planner, operations. A senior answer separates system components.

**Model versus operations.** If carrier SLA collapsed: ML model can adapt estimates. But the better business fix may be changing carrier allocation. Prediction should not merely normalize operational failure forever. Use metrics to surface root cause upstream.

**Marketplace seller-fulfilled orders.** Third-party seller controls fulfillment. Less observability. Use seller historical performance: handling time, shipping reliability. Uncertainty larger. Promise may be more conservative. Platform-fulfilled and seller-fulfilled paths may need separate models.

**Seller handling-time model.** Predict $T_{\mathrm{handling}}$. Seller declares: “ships in 1 day.” But historical behavior may differ. Use actual performance. Potential policy constraints around advertised promises. This is an e-commerce-specific nuance.

**Fulfillment confidence.** For sparse seller history: wide uncertainty. Use hierarchical priors. Promise policy should respond to uncertainty, not only mean. This is exactly why distributional ETA matters.

**Multiple package dependencies.** Customer cares perhaps when all packages arrive. If independent package arrival times $T_i$, complete-order arrival: $T_{\mathrm{order}}=\max_i T_i$. Thus tail worsens with more packages. Promise model must consider multi-package structure.

**Consolidation tradeoff.** Fewer packages: lower cost, simpler UX. But may delay order. Optimization can include:

```math
C= \mathrm{shippingCost} + \lambda \mathrm{numberOfPackages} + \mu \mathrm{customerDelay}
```

This is planner-level decision.

**Training-serving consistency.** Historical feature: FC backlog at order time. Need reconstruct actual point-in-time queue, not today's queue. This can be hard. Store snapshots/event-sourced state. Otherwise offline ETA model leaks future operations.

**Queue feature reconstruction.** Could event-source every queue transition. For historical order at t, reconstruct: $`\mathrm{Queue}_f(t)`$. Or periodically snapshot plus deltas. Same temporal-feature principles as recommendation.

**Forecast feature leakage.** If training uses finalized weather observation for order-time forecast: leakage. Need use: weather forecast version available at order time. Store forecast vintages. This is a sophisticated but important point.

**Demand-forecast leakage.** Similarly, use demand forecast produced at decision time. Not actual future demand. Historical training should reproduce what system knew. Feature versioning must include forecast timestamp.

**Offline metrics.** Prediction: MAE. RMSE. Pinball loss. CRPS. Quantile coverage. Promise: on-time rate. promise slack. search→checkout promise consistency. Operations: shipping cost. split shipments. FC utilization. Need both predictive and decision metrics.

**Why MAE alone is insufficient.** Model A MAE: 5h. Model B MAE: 6h. But B's q95 calibrated and A badly underestimates tails. For promise system B may be far superior. Decision objective matters more than average point error.

**Business metric.** Could measure: conversion uplift at matched: late-delivery rate. Or: late rate reduction at matched promise speed. This produces a Pareto frontier:

```math
\mathrm{PromiseAggressiveness} \leftrightarrow \mathrm{Reliability}
```

A system improvement shifts the frontier.

**A/B testing.** Treatment promise policy may: promise faster. Users purchase more. But resulting demand changes fulfillment load, affecting control orders. Shared capacity creates interference. This is critical.

**Fulfillment experiment interference.** Treatment sends more orders to FC1. FC1 queue worsens. Control orders through FC1 are delayed. Thus treatment harms control. Naïve user-level A/B underestimates congestion cost and violates independence.

**Capacity-isolated experiment.** Where feasible: partition FC capacity or: route control/treatment to separate virtual capacity pools. Often impractical. Alternative: regional/time switchbacks, cluster-level experiments, explicit congestion modeling. The correct design depends on the change.

**Switchback experiments.** For routing/promise policy: alternate entire FC/region between policies by time block. This keeps shared queue under one policy. Need blocks longer than queue settling time. Otherwise carryover. This is often more appropriate for logistics systems.

**Carryover in fulfillment.** If treatment overloads FC during block A: queue persists into control block B. Need washout or sufficiently long blocks. Queueing systems have memory. This is unlike stateless web UI tests. Excellent Amazon-specific experimentation point.

**Cluster randomization.** Randomize by: FC, delivery station, ZIP region. Reduces shared-resource interference. But few clusters → lower power. Use cluster-robust analysis. Again, unit of randomization should match interference structure.

**Ranking experiment interaction.** Search ranker change emphasizing fast delivery may alter fulfillment load. So search ranking experiment can affect logistics. Need cross-system guardrails: FC utilization, late rate, shipping cost. Search team cannot optimize only conversion. This is an important organizational/system insight.

**Capacity simulation before launch.** Replay historical traffic with candidate ranking/promise policy. Estimate: demand by FC, queue, shipping lanes. This predicts whether treatment creates operational hotspots. Simulation won't replace experiment, but it can prevent obvious overload.

**Digital twin / discrete-event simulation.** For major logistics changes, simulate: order arrivals, FC service times, carrier departures. This captures queue feedback. Model parameters learned from historical operations. Useful for capacity planning and policy testing. But simulator fidelity must be validated.

**Simulator is not ground truth.** If simulation omits behavior changes or disruptions: predictions can be wrong. Use as screening/what-if tool. Online controlled experiment remains important. Same principle as shadow systems elsewhere.

**Failure: promises suddenly become too optimistic.** Check: quantile calibration, queue feature freshness, carrier incident, override expired, forecast bug. Do not immediately retrain. Find first broken stage.

**Failure: on-time rate remains high but conversion drops.** Promises may be too conservative. Measure slack. If deliveries arrive two days before promise frequently: tighten promise policy. Prediction may be accurate but decision threshold suboptimal.

**Failure: MAE improves but late-promise rate worsens.** Model improved center but degraded tail. Optimize/evaluate quantile distribution, not mean only. Classic mismatch.

**Failure: search says tomorrow, checkout says 3 days.** Search-time cache or coarse model too optimistic. Inspect top-K refinement and inventory freshness. This directly harms trust.

**Failure: checkout promise good but actual delivery late in one FC.** Operational degradation or FC-specific calibration. Slice. May need fast correction or route away. Global model could still be fine.

**Failure: only orders after 4pm are late.** Cutoff feature/rule bug. Time discontinuity. Check timezone and carrier pickup schedule. This is a common operational class.

**Failure: holiday week collapses calibration.** Distribution shift. Demand and queue state outside training range. Use peak-season data, stress tests, fast recalibration. Capacity planning must accompany ML.

**Failure: treatment improves conversion but late rate rises globally.** Aggressive promises increased demand and congestion. This is closed-loop interference. Need evaluate at scale and include logistics cost/late rate guardrails.

**Failure: one FC shows extreme queue but demand forecast says normal.** Maybe ranking/promise policy shifted traffic unexpectedly. Forecast model missing policy features. Demand forecast should know current traffic allocation policy. System policy is part of environment.

**Failure: fulfillment planner keeps oscillating between FCs.** Capacity signal too reactive. Use smoothing/hysteresis/shadow prices. This is control instability. Do not solve by adding random delay.

**Failure: inventory exists but promise says unavailable.** ATP bug, reservation leakage, or stale inventory cache. Physical inventory and available inventory differ. Trace reservation ledger.

**Failure: inventory looks available but allocations fail.** Race/consistency problem. Search cache stale or reserved inventory not reflected. Checkout must use authoritative atomic allocation. Do not weaken this invariant.

**Failure: third-party seller late rate spikes.** Seller-specific issue. Reduce confidence/adjust promise. Potential seller policy action. Don't penalize whole network model. Hierarchical diagnostics matter.

**Failure: weather model causes excessive conservative promises.** Forecast uncertainty/threshold too aggressive. Check calibration conditional on weather. Could route known storm regions conservatively but avoid global penalty. Segmented policy.

**Failure: carrier feed outage.** Use fallback historical lane estimates plus conservative adjustment. Alert. Do not assume missing delay signal means no delay. Missingness needs explicit semantics.

**Failure: promise service unavailable.** Search can perhaps use cached coarse estimates. Checkout should not commit an unvalidated promise if required. Degraded mode: conservative fallback or disable premium service. Never invent a promise without valid fulfillment state.

**Failure: ETA service p99 spikes.** Could delay search. Use: cached coarse estimate for all. Rich ETA only top-K. Deadline-aware fallback. Search should not block indefinitely. Again, cascade architecture.

**Failure: new ETA model increases CPU/GPU cost dramatically.** Maybe quality gain small. Evaluate: conversion/on-time frontier per compute. Precompute/cache more. Use cheaper model at search, heavy at checkout. System design should optimize total economics.

**Release bundle.** Promise release includes: ETA model, calibration, route graph version, forecast inputs, promise threshold policy, fallback/override rules. Not just one model. Every committed promise should be traceable to ReleaseID. This enables forensic analysis.

**Model release sequence.** Offline backtest. Tail calibration. Peak-season slices. Historical simulation. Shadow. Canary by region/FC. Progressive ramp. Monitor: conversion, on-time rate, slack, queue/capacity, search-checkout consistency. This is the right release path.

**Strong 5-minute Amazon-style answer.** A strong answer would sound like: “I would separate ETA estimation from the customer promise policy. The prediction layer produces a calibrated distribution or quantiles for total arrival time based on inventory source, fulfillment-center queue, cutoff time, carrier lane, destination, weather and service level. The promise policy then selects a date that meets a reliability constraint such as $`P(T\le d)\ge95\%`$, trading competitiveness against late-delivery cost.” Then: “The system is multi-stage. Search cannot run full fulfillment optimization for hundreds of candidates, so it uses cached regional delivery features and a coarse ETA for broad ranking, refines only the top products, and performs authoritative inventory, route and capacity revalidation at checkout. Physical inventory is not enough—I would use available-to-promise state that accounts for reservations and actual serviceability.” Then: “Fulfillment-center selection is a constrained planning problem, not something I would delegate entirely to a neural network. ML estimates stage-time distributions and demand/queue forecasts; a planner chooses feasible routes under inventory, capacity, shipping cost and service-level constraints. As an order progresses, ETA is re-estimated, but the original checkout promise remains fixed for reliability measurement.” Then: “Calibration and tail behavior matter more than mean error. I would monitor quantile coverage, promise slack, late rate, search-to-checkout promise changes and slice them by FC, carrier, region and weather. Known disruptions can trigger audited temporary policy overrides rather than waiting for delayed labels to retrain the model.” Finally: “The hardest systems issue is feedback: faster promises improve ranking and demand, which can overload the same FC and invalidate those promises. I therefore feed queue forecasts and capacity prices into planning, damp policy reactions, simulate expected load before rollout, and use FC/region switchbacks or cluster experiments when shared fulfillment capacity makes user-level A/B testing invalid.”

That is the answer to internalize. 

**What separates a senior answer.** A medium answer says: “Train a model to predict delivery time from distance, warehouse, and carrier, then show the prediction.” A senior answer separates probabilistic ETA from the commitment policy; reasons about available-to-promise rather than raw inventory; uses multi-stage cheap-to-rich inference across search, cart, and checkout; treats fulfillment-center selection as constrained planning with ML-estimated costs rather than unconstrained prediction; evaluates quantile calibration and promise sharpness instead of MAE alone; keeps the original promise immutable for reliability measurement; recognizes that ranking-induced demand changes warehouse queues; and chooses experiment units according to shared fulfillment capacity and queue carryover.

### Expert check: Mock 2 (delivery promise)

**Which quantile to promise.** The mock equates the promise with a quantile of the delivery-time distribution; the costs choose the quantile. If each day late costs $c_L$ and each day of unnecessary slack costs $c_S$ (in lost conversion), the expected cost $c_L E[(T-d)^+]+c_S E[(d-T)^+]$ is minimized where $F(d)=c_L/(c_L+c_S)$, the newsvendor critical ratio (Chapter 84, "Risk pooling and what a service level means"). A 9:1 cost ratio means promising at the 90th percentile. In the laboratory, for a delivery time with mean 48 hours, that promise (80 h) has an expected cost of 49.9, against 62.3 at the 75th percentile and 53.4 at the 95th. Coverage is then tested, not eyeballed: a claimed 95% that delivers 93% on 2,000 orders gives $z=-4.1$, far outside noise.

**Rubric: what fails the bar.** A candidate fails who predicts a point ETA and shows it as a promise, ignores right-censored in-flight orders, evaluates by MAE alone, or tests a promise policy with a user-split experiment while both arms share fulfilment capacity. A candidate passes who models the distribution, chooses the promise quantile from costs, tests coverage by segment with intervals, and designs experiments around capacity interference.

### Check a delivery promise separately for each fulfilment route

A site promises that an order will arrive by the date it shows. Operations wants at least 90% of orders to meet that date. Suppose the date comes from a forecast of the 90th percentile of delivery time. The forecast aims to put at least 90% of realized deliveries on or before the date. Check that coverage on the population where the promise will be used.

Review 1,000 completed orders. A warehouse route handled 900 and delivered 846 on time. A partner route handled 100 and delivered 64 on time. The combined result is $`(846+64)/1000=91\%`$, which clears the fleet target. The warehouse route achieves $`846/900=94\%`$. The partner route achieves $`64/100=64\%`$. If the promise is meant to hold on each route, the partner route fails by 26 percentage points even though it represents only one tenth of the orders.

Check whether the forecast saw the same carrier, inventory and dispatch information available at checkout. Compare observed arrival times with the promised dates at a fixed order age, including still-open, cancelled and lost orders under a declared rule. More conservative dates may reduce late deliveries and also reduce purchases. Measure both before changing the promise policy.

```python
from fractions import Fraction

assert Fraction(846 + 64, 1000) == Fraction("0.91")
assert Fraction(846, 900) == Fraction("0.94")
assert Fraction("0.90") - Fraction(64, 100) == Fraction("0.26")
```

## Mock 3: Design Amazon-Scale Recommendations Across Home Page, Product Detail, Cart, and Session Personalization

> **Interview prompt.** Design Amazon-scale recommendations across home page, “Customers also bought,” and session personalization.

> **What this mock combines.** It differs from the Meta recommendation mocks because the objective is more transactional and catalog/availability constrained. It covers item-to-item collaborative filtering, sequence/session models, purchase versus browse intent, cart-aware recommendations, cold-start products, inventory and price constraints, diversity, complementary versus substitute products, cross-category recommendations, delayed purchases and returns, marketplace feedback loops, and how to prevent the system from recommending products the customer already bought or items that are likely to be returned.

Assume the interviewer asks: “Design a recommendation system for an e-commerce platform. It should support home-page personalization, ‘Customers also bought,’ ‘Frequently bought together,’ product-detail recommendations, and cart-aware recommendations. It must incorporate price, inventory, delivery, returns, and purchase intent, and work for both new customers and new products.” The key distinction from a social-feed recommender is:

```math
\text{engagement} \neq \text{commerce utility}
```

A recommendation can get clicked and still be bad if it is: unlikely to be purchased, redundant with an item already owned, out of stock, too expensive, slow to arrive, frequently returned, or simply a substitute when the customer needs a complement. The architecture should therefore optimize:

**customer purchase utility and long-term satisfaction**

rather than raw CTR.

**Start by separating recommendation surfaces.** I would immediately distinguish the major surfaces because they have different intent. Home page: broad discovery and personalization. Product-detail page: strong anchor item; recommend substitutes or complements. Cart: high transactional intent; usually complements and forgotten accessories. Post-purchase: replenishment or adjacent products. Search result adjuncts: query-conditioned recommendations. A single global model may share representations, but the serving policy should be surface-aware.

**Intent differs dramatically by surface.** For a home-page request: P(intent) is broad and uncertain. For product page: current item gives strong context. For cart: the cart itself is a structured statement of intent. Thus representation can be:

```math
z= f( \mathrm{userHistory}, \mathrm{session}, \mathrm{surface}, \mathrm{anchorItem}, \mathrm{cart}, \mathrm{context} )
```

The same user should receive different recommendations depending on the surface.

**High-level architecture.**

```text
User / Session / Surface
          |
          v
  Intent Representation
          |
   +------+------+------+------+
   |             |             |
   v             v             v
Item-item    User-item      Complement
sources      retrieval      sources
   |             |             |
   +-------------+-------------+
                 |
                 v
          Candidate Union
                 |
                 v
       Eligibility / Inventory
                 |
                 v
            Pre-ranker
                 |
                 v
          Rich Ranker
                 |
                 v
      Diversity / Business Rules
                 |
                 v
        Recommendation Slate
                 |
                 v
              Logging
                 |
                 v
             Training
```

Multiple candidate sources are important because “similar,” “complementary,” and “personalized” are different notions.

**Candidate source families.** I would use several: item-to-item collaborative filtering, user-to-item ANN retrieval, session-sequence retrieval, frequently-bought-together, substitute-product retrieval, replenishment models, popular/trending, cold-start content retrieval. Each source solves a different retrieval problem.

**Item-to-item collaborative filtering.** Classic e-commerce idea: customers who interacted with item i also interacted with item j. Define co-occurrence: $C_{\mathrm{ij}}$. Could normalize by popularity:

```math
\mathrm{sim}(i,j) = \frac{C_{\mathrm{ij}}} {\sqrt{C_iC_j}}
```

This prevents globally popular products from being recommended with everything.

**Why raw co-purchase counts are bad.** A universally popular item has high: $C_{\mathrm{ij}}$ with almost every product. Need normalization or learned embeddings. Possible signals: same order, same session, same user history, view→purchase. Each has different semantic strength.

**“Customers also bought” versus “Frequently bought together”.** These are not identical. “Customers also bought” may capture broad affinity. “Frequently bought together” should capture complementarity. Example: camera and: memory card. Whereas: camera A and: camera B are more likely substitutes. The system should distinguish: Complement(i,j) from Substitute(i,j). This is a valuable Amazon-specific concept.

**Complement versus substitute.** For candidate pair (i,j), useful signals: co-purchase in same order, view one then purchase the other, category relationships, shared specifications, price correlation. Same-category similarity often implies substitute. Cross-category ordered co-purchase often implies complement. But learn from data rather than hardcoding category rules alone.

**Why substitute recommendations still matter.** On product page, the user may dislike current product. Alternative products are useful. So the page can have separate modules: “Similar items” and: “Frequently bought together.” Do not ask one ranking score to simultaneously represent both semantic relationships.

**Bundle modeling.** For a cart: $C=\lbrace i_1,\ldots,i_k\rbrace$. Need recommendation conditioned on the set: $P(j|C,u)$. Naïvely unioning complements of each item can create duplicates or incompatible products. A cart encoder should summarize joint intent.

**Cart representation.** Potential:

```math
z_C = \mathrm{Attention}( e_{i_1},\ldots,e_{i_k} )
```

Then retrieve complementary candidate: $j = \mathrm{ANN}(z_C)$. Or score candidate against each cart item and aggregate. Need avoid recommending: already-carted products, obvious redundant substitutes.

**Existing ownership.** If user purchased a washing machine last week: recommending same washing machine may be low value. But some products are repeatedly purchased: groceries, batteries, cosmetics. Therefore use product repeatability. Define: $P(\mathrm{repurchase}|\mathrm{category},\mathrm{item},\mathrm{user})$. Do not globally suppress previously purchased products.

**Replenishment recommendations.** For consumables, predict next purchase time. If user buys dog food approximately every 30d, recommend near expected depletion. Could model interpurchase interval: $T_{\mathrm{next}}$. This is a survival/time-to-event problem. Useful home-page module: “Buy again.”

**Purchase-history recency.** A purchase yesterday and the same purchase 2 years ago should be treated differently. Use: time since purchase, expected replenishment cycle. A recommendation for durable goods should typically be suppressed shortly after purchase.

**User representation.** Long-term preferences: brands, categories, price bands. Current session: recent views, searches, cart. Represent:

```math
z_u = \mathrm{Combine}( z_{\mathrm{long}}, z_{\mathrm{session}}, z_{\mathrm{cart}} )
```

As in Meta, fast and slow state should be separate. But e-commerce session intent can dominate strongly.

**Example of session overriding long-term preferences.** User usually buys electronics. Today searches: “baby stroller.” Home recommendations should adapt quickly toward current task. Do not overuse historical profile. Explicit recent intent often has higher precision than generic long-term affinity.

**Sequential recommendation.** Input sequence: $x_1,\dots,x_T$ where events include: search, view, cart, purchase. A Transformer/session model can infer current shopping mission. Useful because sequence order matters. Example: view laptop then: USB-C dock then: monitor signals workstation setup.

**Event types matter.** Viewing and purchasing are not equivalent. Event embedding can include: item embedding plus: event-type embedding. For example:

```math
h_t=e(\mathrm{item}_t)+e(\mathrm{action}_t)+e(\mathrm{time}_t)
```

This lets model interpret purchase as stronger than click.

**Time-gap features.** A view 10 seconds ago and a purchase 6 months ago differ. Add: time since event, session boundary. Can use bucketed time embeddings. This helps distinguish current mission from historical preference.

**User-item retrieval.** Two-tower model: $q_u=f(\mathrm{user},\mathrm{session},\mathrm{cart})$ $v_i=g(\mathrm{item})$.
Retrieve: $q_u^\top v_i$. ANN provides scalable personalized candidate generation. But pure ANN may retrieve substitutes when complements are needed, so surface/source conditioning matters.

**Surface-aware retrieval embedding.** Could include surface token: home, PDP, cart. Then $q=f(\mathrm{user},\mathrm{context},\mathrm{surface})$. For cart surface, embedding learns complement intent. For PDP alternative module, learns substitute intent. This is more scalable than separate model for every module if tasks share structure.

**Multi-tower alternative.** Could have specialized towers: user, anchor item, cart. Candidate score: $s= f( z_u, z_{\mathrm{anchor}}, z_{\mathrm{cart}}, v_i )$. This can represent user + current product jointly. Late-stage ranker can use richer interactions even if retrieval is simpler.

**Cold-start products.** New product has no behavior. Use: title, category, attributes, image, brand, price, seller. Generate content embedding immediately. Then exploration gathers interactions. Unknown behavior should not equal poor quality.

**Cold-start users.** Unlike social recommendation, e-commerce often has strong session context. New user may search and browse before recommendations. Use: current query/session, cart, locale, popular category priors. No need invasive user history to produce useful recommendations.

**Inventory filtering.** Never spend heavy compute ranking a product that cannot be sold to the user. Use coarse availability before ranking. Fresh check before display. At least: ATP(i,region)>0. But inventory can change rapidly. Use cached approximate state and final revalidation where appropriate.

**Delivery-aware recommendations.** Two equally relevant products: one arrives tomorrow, one in 10 days. Delivery matters. Input: promise estimate, shipping cost, service level. Could predict $P(\mathrm{purchase}|\text{delivery-promise})$. Recommendation utility should reflect actual customer-specific fulfillment.

**Price awareness.** User has price sensitivity. Candidate utility should consider: absolute price, price relative to category, price relative to current item/cart. For complement, recommendation costing 4× the anchor may be poor. Model interactions:

```math
\mathrm{PriceRatio} = \frac{\mathrm{price}_j}{\mathrm{price}_i}
```

Useful for accessories.

**Complement price relationship.** Laptop: USD 1500. Recommended cable: USD 15–30 plausible. Recommended USD 900 accessory maybe not. Learn price compatibility from purchase bundles. This is a strong e-commerce-specific feature.

**Seller/offer quality.** Same product may have multiple offers. Recommendation candidate should eventually resolve to an offer with: reliable fulfillment, good seller quality, reasonable price. As in search: product recommendation and offer selection should be conceptually separate.

**Multi-task ranker.** Predict $p_{\mathrm{click}}$, $p_{\mathrm{cart}}$, $p_{\mathrm{purchase}}$, $p_{\mathrm{return}}$,
possibly: $p_{\mathrm{reorder}}$. Final score should reflect downstream utility. Home-page recommendation could weight discovery more. Cart recommendation could weight purchase heavily. Surface-specific objective weights.

**Returns are especially important.** A recommendation system can become excellent at persuading users to buy products they later regret. That is not good. Use:

```math
\mathrm{ExpectedSatisfiedPurchase} = p_{\mathrm{purchase}}(1-p_{\mathrm{return}})
```

Or richer customer-value target. Return labels are delayed, so this head uses mature historical data.

**Return reason matters.** Return because: wrong size, poor quality, changed mind, damaged shipment. Different causes imply different recommendation problems. If “wrong size” dominates: fit personalization issue. If “damaged”: fulfillment/seller issue. Do not treat every return identically.

**Sizing recommendations.** Fashion products have strong size/fit effects. A relevant dress in wrong size is useless. Availability and likely fit should enter eligibility/ranking. Could estimate $P(\mathrm{fit}|\mathrm{user},\mathrm{item},\mathrm{size})$. This is a specialized subproblem.

**Category-specific models.** One universal ranker may be inefficient. Fashion cares about: style, size, image. Electronics: compatibility, specs. Grocery: replenishment, brand loyalty. Architecture can share backbone while using category-specific heads/features. Don't necessarily build fully separate systems unless evidence supports it.

**Compatibility constraints.** For accessories: phone case must match phone model. Printer cartridge must match printer. These can be hard structured constraints. Do not rely only on embeddings. If compatibility known:

```math
\mathrm{Compatible}(i,j)=0 \Rightarrow j\notin \mathrm{complementCandidates}
```

This prevents obvious bad recommendations.

**Knowledge graph / structured product relationships.** Potential edges: fits, compatible_with, replacement_for, accessory_of, same_family. These deterministic/curated relations are useful candidate sources. Combine them with learned behavioral signals. This is a strong approach in product recommendation.

**Product graph.** Nodes: products, brands, categories, attributes. Edges: co-view, co-purchase, compatible, substitute, complement. Graph embeddings can provide candidate retrieval. But behavioral and catalog edges have different semantics. Preserve edge types.

**Candidate generation portfolio.** Example for product page: similar-item ANN: 1000. co-view: 500. co-purchase: 500. compatibility graph: 200. personalized: 500. After dedup: ≈1800. Pre-rank: 200. Heavy rank: 50. Serve several modules. Numbers illustrative.

**Module-specific candidate restrictions.** “Frequently bought together”: prefer complement candidates. “Compare similar items”: prefer substitutes. “Recommended for you”: broad personalized. Do not feed identical candidate pool to every module and just change heading. Surface semantics should be real.

**Pre-ranker.** Cheap signals: embedding similarity, co-purchase strength, category relation, price, availability, seller quality. Goal: retain heavy-ranker winners. Especially important because heavy model may be expensive and serving surfaces can have many modules.

**Heavy ranker.** Rich features: user sequence, cart, anchor item, price interaction, compatibility, delivery, seller quality, returns, module context. Could use candidate-conditioned attention over session history. This is where precise personalization happens.

**Slate construction.** If showing 20 recommendations, don't show: 20 nearly identical black cables. Need diversity: brand, price point, sub-category, style. But for exact complement need less diversity than exploratory home page. Slate policy should depend on module.

**Cannibalization.** A recommendation might cause user to buy cheaper substitute instead of more valuable product they were already going to buy. From customer perspective that may be positive. From naive revenue metric, maybe negative. Recommendation causal effect matters. Do not assume every attributed purchase is incremental.

**Incrementality.** Ideal question:

```math
P(\mathrm{purchase}~\mathrm{candidate}|\mathrm{shown}) - P(\mathrm{purchase}~\mathrm{candidate}|\mathrm{not}~\mathrm{shown})
```

But recommendation can also affect purchase of anchor item. Example: showing compatible accessory may increase confidence and boost laptop purchase. Need page-level/customer-level outcomes, not only candidate click.

**Attributed revenue is not causal revenue.** If user would have purchased anyway, recommendation deserves little causal credit. A/B testing is needed to measure module-level incrementality. This is important for business evaluation.

**Recommendation slot experiments.** Randomize: module present vs absent, algorithm A/B. Measure: total purchase, GMV, return, session satisfaction. Not just module CTR. This reveals cannibalization.

**Cross-module interference.** Home page, PDP, cart recommendation systems may all influence same purchase. If each claims attribution: double counting. Need standardized attribution and experiment-level causal measurement. Analytics architecture should treat the whole journey.

**Position bias.** Top recommendation gets more clicks. Training raw clicks can reinforce historical ordering. Use: position features, randomized swaps, propensity logging. Same principles as search/feed.

**Unshown items are unlabeled.** Candidate not displayed: unknown response. Not negative. For retrieval training use sampled negatives carefully. Exposure logs matter.

**Purchase labels are sparse.** Clicks abundant. Purchases much rarer. Multi-task helps. Could train shared backbone using click/cart while purchase head learns sparse lower-funnel signal. But avoid click objective overwhelming purchase objective. Loss weighting matters.

**Positive labels can be deceptive.** Suppose recommended product clicked but not purchased. Maybe user compared it and bought another. Click still provides weak relevance signal. Purchase stronger. Return-adjusted purchase strongest but delayed. Use hierarchy of label strengths.

**Negative feedback.** Explicit: not interested, hide. Implicit: quick back, repeated skip. In commerce, no click is highly ambiguous. Do not overinterpret non-action.

**Post-purchase recommendations.** After buying laptop: recommend accessories rather than another laptop. This uses newly completed purchase as strong session event. Could trigger recommendation-state transition immediately. The architecture should propagate purchase event quickly.

**Cart-aware suppression.** If item already in cart: suppress duplicate. If compatible higher-quality substitute: maybe show under comparison surface, but not as “you may also need.” Module semantics again.

**Household/shared-account issue.** Purchase history may reflect multiple household members. A single long-term user embedding can blend: children's toys, business supplies, personal groceries. Session intent helps disambiguate. Could model latent missions instead of assuming one stable persona.

**Shopping missions.** Cluster recent events into mission: home office, vacation, new baby. Use session/sequence representation. Recommendation conditioned on current mission. This is more useful than generic user affinity.

**Mission boundary detection.** Long inactivity, query-topic change, purchase event may indicate new mission. Can use heuristic or model. Sessionization affects recommendation strongly. Overlong mission blending hurts relevance.

**Home-page recommendation layout.** Several modules: Buy Again. Inspired by browsing. Deals. Recently viewed. Recommended categories. Each has different objective/source. A global page composer should allocate slots/modules. This is a higher-level ranking problem.

**Page-level module allocation.** Suppose user has strong replenishment need and active electronics mission. Page composer chooses modules maximizing total utility. Could model: $\mathrm{Score}(\mathrm{module}|\mathrm{user},\mathrm{context})$. Then each module runs its own item ranking. Hierarchical recommendation.

**Why hierarchical ranking helps.** Ranking 100K items and modules jointly is expensive and opaque. Separate: module selection then: item ranking. But module interaction matters. Could use page-level reranker at final stage. This mirrors search/ads slate construction.

**Promotions/deals.** Discount can improve utility. But system should not recommend irrelevant sale items just because discounted. Treat deal as a feature within relevance/intent constraints. Hard promotional business rules should be transparent and bounded.

**Availability changes.** Recommendation cache may contain sold-out item. Final display stage must recheck. If unavailable: replace from backup candidates. Maintain overfetch: serve top 20 but rank top 30–40 to allow fallback. This is practical serving design.

**Dynamic price changes.** Candidate ranked when price USD 20. Price becomes USD 50. Need fresh price feature or score invalid. Price-sensitive surfaces require tighter freshness. Could rerank top-K after price refresh.

**Recommendation caches.** Can cache: item-to-item neighbors, complement sets, user long-term candidates. But final rank should use: fresh inventory, price, session. Do not cache full final slate too aggressively.

**Item-to-item precomputation.** For each item store top: $K=1000$ neighbors by different relation: similar, also-bought, complement. At billions items this is large: $1B\times1000$ edges. Need sparse storage and only active-catalog coverage. Could store fewer for long tail.

**Dynamic top-K size.** Popular products need rich neighbor lists. Long-tail products maybe: 100. Adaptive storage saves space. Candidate graph can be regenerated from embeddings when needed.

**Co-purchase computation.** Offline MapReduce-style aggregation over orders. But raw pair count per large order is $O(n^2)$. If one business order has 1000 items, pair explosion. Cap/order sampling or category-aware strategies may be required. This is a nice systems detail.

**Same-order does not always mean complement.** Large grocery order contains many unrelated items. Weight by: order size, category relationship, repeat pattern. A pair appearing in small focused orders is more informative. Potential weight:

```math
w_{\mathrm{ij}} = \sum_{\mathrm{orders}~o\ni i,j} \frac{1}{|o|-1}
```

This reduces huge-order domination.

**Temporal co-purchase.** Products bought months apart can indicate lifecycle relation. Example: printer then cartridge. Could model time-lag distribution. For replenishment/accessories: $P(j,\Delta t|i)$. Then recommendation timing matters.

**Complement timing.** Recommend printer cartridge immediately? Maybe one cartridge comes included. Better after expected depletion. So complement relation alone isn't enough. Need time-conditioned need probability. This distinguishes useful recommendation from generic association.

**Purchase frequency model.** For consumable i, estimate customer-specific interpurchase distribution: $P(T_{\mathrm{next}}|\mathrm{history})$. Then recommend when: $P(T_{\mathrm{next}}\le t+\Delta)$ becomes high. This can reduce annoying premature recommendations.

**Returns affect future personalization.** If user repeatedly returns a brand/size: that is negative preference evidence. But be careful: return due fulfillment damage is not brand preference. Use return reason. Data taxonomy matters.

**Review interaction.** User may read reviews but not buy. Could indicate high consideration. Session ranker can use dwell/review interaction. But privacy/data-retention policies apply. This is just another behavioral event.

**Catalog quality.** Recommendation model can only recommend what catalog represents correctly. Duplicate listings, wrong category, bad compatibility metadata cause failures. Recommendation platform should consume catalog-quality score. Bad entities may be excluded.

**Marketplace seller incentives.** Recommendation exposure shifts seller demand. Sellers adapt: price, inventory, promotions. This creates marketplace feedback. Short-run model wins may alter long-run supply. Important for Amazon-style reasoning.

**Popularity loop.** Popular product gets more exposure. More purchases. Becomes even more popular. Need: normalized co-occurrence, exploration, content-based retrieval. Otherwise long-tail/new items never enter.

**Inventory feedback loop.** Recommendation boosts demand. Inventory depletes. Product becomes unavailable. Serving should react quickly. Potential candidate-source system should consider inventory elasticity/capacity if large traffic shift expected. At minimum, fresh availability prevents persistent dead recommendations.

**Price feedback.** Sellers may raise price after recommendation-driven demand. Ranker should consume fresh price, preventing stale high score. Marketplace equilibrium again.

**Training data pipeline.** Events: impression, click, view, cart, purchase, return. Join with: surface, module, position, candidate source, price, inventory, delivery, model version. This produces surface-aware examples.

**Point-in-time correctness.** Historical feature values must reflect: price at impression, inventory state, delivery promise, seller quality then. Using today's values leaks future. Same strict temporal semantics as search.

**Future purchase leakage.** For recommendation at time t, user history must end at t. Do not include purchase that occurs after impression in input sequence. It can be label, not feature. Sequential pipelines are prone to this leakage.

**Delayed purchase window.** Recommendation impression may lead to purchase hours/days later. Define attribution window. Too short: misses conversions. Too long: false attribution. Could train multiple horizons: 1h, 24h, 7d. Different surfaces have different expected decision time.

**Delayed returns.** Return label may arrive weeks later. Train return head on mature cohorts. Do not mark recent purchase as non-return. This is basic but critical.

**Training mixture by surface.** Home page generates huge impressions. Cart surface smaller but high intent. If all pooled naively, home dominates. Use: surface-specific loss weights or: separate heads. Otherwise model underfits valuable high-intent surfaces.

**Multi-task across surfaces.** Shared backbone learns common item/user semantics. Surface-specific heads: home, PDP substitute, PDP complement, cart, replenishment. This balances data sharing with specialized objectives.

**Calibration by surface.** Purchase probability on cart recommendation differs massively from home-page recommendation. A global calibrator is misleading. Calibrate conditional on: surface, category, price band. This matters if scores are compared across modules.

**Page composer needs comparable utility.** If deciding whether to show “Buy Again” versus “Inspired by Browsing,” scores must be normalized/calibrated. Raw model logits from separate modules are not comparable. Use common utility or calibrated downstream-value estimate.

**Offline metrics.** Retrieval: Recall@K. Ranking: NDCG. AUC/log loss. Calibration. Recommendation-specific: coverage, diversity, novelty. But online transaction metrics dominate final decisions.

**Online metrics.** CTR. cart-add. purchase. incremental GMV. return-adjusted GMV. repeat purchase. customer satisfaction. latency. Potential guardrails: cancellation, returns, seller concentration. Do not optimize one metric in isolation.

**Incremental GMV.** Observed recommended purchase may have happened anyway. A/B module off/on estimates incrementality. This is more meaningful than attributed revenue. At scale: $`\mathrm{IncrementalGMV} = \mathrm{GMV}_T-\mathrm{GMV}_C`$ adjusted for experiment design.

**Cannibalization metric.** If recommendation increases candidate product sales by USD 10M but reduces anchor sales by USD 9M: net incremental GMV only USD 1M. Use total page/session customer value. Module-level attribution alone can overstate benefit.

**Customer utility can conflict with GMV.** Cheaper but better-suited product may lower GMV and increase satisfaction. Long-term retention/return rates matter. A mature system should not reduce everything to immediate revenue. This is an important interview nuance.

**A/B unit.** Usually customer/account. Sticky assignment. But shared inventory and seller response create interference. Treatment can deplete item stock, affecting control. For major recommendation-policy changes, monitor inventory and seller-level spillovers.

**Inventory interference.** Treatment recommends product X heavily. Stock falls. Control can no longer buy X. Then $Y_C$ depends on treatment. User-level independence fails. Small experiments may have negligible effect; large ramps may not. Track effect by ramp percentage.

**Marketplace-scale experiments.** For supply-sensitive changes: category-region cluster randomization or: switchbacks can sometimes reduce interference. But power lower. Use only when interference is material. As before, match randomization unit to shared resource.

**Experiment contamination through training.** If treatment-generated impressions feed next-day global recommender: control model indirectly learns from treatment. For important experiments: pin model or: isolate training data. This pattern repeats across online ML systems.

**Cold-start exploration experiments.** For new products, measure: quality-adjusted discovery, not merely exposure. Need monitor: return, complaints, seller quality. Exploration should be bounded by relevance/quality floor.

**Failure: recommendation CTR rises but purchases fall.** Clicky but weak intent. Maybe substitutes shown where complements expected. Inspect surface-specific funnel. CTR is not objective.

**Failure: purchases rise but returns surge.** Model over-promotes products with poor fit/quality. Add return-adjusted target and category-specific fit features. Check seller/catalog quality.

**Failure: home recommendations ignore current session.** Fast session state or retrieval query not updated. Long-term profile dominating. Trace: event → session embedding → candidate generation. Ranking alone may not fix retrieval.

**Failure: cart recommendations show substitutes.** Module semantics/candidate-source bug. Cart should emphasize complements unless explicit alternative module. Check source labels and training objectives.

**Failure: customer just bought item and sees it everywhere.** Purchase event not propagated or suppression logic ignores durable-goods semantics. Update user state quickly. Apply repeatability-aware suppression.

**Failure: grocery item bought yesterday is suppressed incorrectly.** Overgeneralized “already purchased” rule. Consumables need replenishment model. Product lifecycle/category matters.

**Failure: frequently-bought-together recommends incompatible accessory.** Behavioral co-purchase noise. Use structured compatibility constraints. Hard catalog relation should override statistical association.

**Failure: new products get no exposure.** Cold-start loop. Check content retrieval, priors, exploration. Unknown $\ne$ low quality.

**Failure: popular products dominate every module.** Popularity bias. Normalize co-occurrence. Increase content/personalized candidate sources. Monitor catalog coverage.

**Failure: recommendations contain sold-out items.** Availability state stale. Final eligibility stage missing or cache TTL too long. Search/cart request can use backup candidates.

**Failure: conversion good but delivery complaints rise.** Ranker ignored promise quality. Use delivery estimate and fulfillment reliability. Slice by region. Product relevance may be fine.

**Failure: recommendation model suddenly favors one seller.** Could be seller-quality feature drift, price change, or marketplace effect. Inspect: seller share, actual satisfaction, feature calibration. Do not automatically impose arbitrary fairness; first determine cause.

**Failure: candidate retrieval quality good offline but online slate repetitive.** Final reranker/diversity layer missing or candidate sources correlated. Inspect pairwise similarity. Surface-specific diversity strength.

**Failure: pre-ranker saves compute but purchase drops.** Pre-ranker recall too low. Measure recall of heavy-ranker top/purchased items. Distill teacher or increase K. Candidate pruning must preserve value.

**Failure: ranker GPU utilization low.** Likely waiting on dynamic features: price, inventory, delivery. Profile end-to-end. ML compute may not be bottleneck. Same lesson as other ranking systems.

**Failure: recommendation latency spikes only for cart with many items.** Cart encoder complexity may scale with $O(|C|\times \mathrm{candidates})$ or attention quadratic. Bound cart representation. Precompute item embeddings. Use pooled/hierarchical encoding.

**Failure: model does well on head products, poorly on tail.** Behavioral features dominate. Strengthen content representation. Evaluate by item popularity bucket. Tail-specific coverage important.

**Failure: item embedding update breaks ANN quality.** Version mismatch. Ensure query/item encoder/index bundle consistency. Shadow nearest-neighbor overlap before rollout.

**Failure: recommendation module increases sales but total session GMV flat.** Cannibalization. Customers shifted purchase from organic/search result to module. Evaluate total user/session outcome. Module attribution misleading.

**Failure: total GMV rises but customer retention falls.** Aggressive upselling. Check: returns, complaints, long-term satisfaction. Business objective needs long horizon.

**Failure: Buy Again recommends too early.** Replenishment interval miscalibrated. Use user-specific/category-specific interval distribution. Track timing precision.

**Failure: same recommendation appears across multiple modules.** Page composer lacks cross-module dedup. Apply global candidate suppression after module ranking. Preserve module alternatives.

**Failure: experiment wins at 1% but loses at 50%.** Potential inventory depletion or seller response. Check: item availability, price shifts, supply elasticity. Treatment effect is scale-dependent. This is a marketplace-general-equilibrium warning.

**Recommendation release bundle.** Includes: retrieval encoders/indexes, item-item graph version, session encoder, pre-ranker, heavy ranker, feature schema, surface policy, diversity rules. Again, not one checkpoint. Versioned compatibility required.

**Release sequence.** Offline retrieval/ranking. Cold-start slices. Compatibility tests. Shadow. Canary. A/B. Progressive ramp. Monitor: purchase, return, inventory, latency, catalog coverage, seller concentration. Marketplace metrics belong in rollout.

**Strong 5-minute Amazon-style answer.** A strong answer would sound like: “I would treat e-commerce recommendation as a multi-surface transactional system. Home, product-detail, cart and replenishment surfaces have different intent, so I would share user/item representations but use surface-aware retrieval and ranking. Candidate generation combines item-to-item co-purchase, user-item ANN, session-sequence retrieval, explicit compatibility relations, replenishment sources and cold-start content models.” Then: “I would explicitly distinguish substitutes from complements. Product-page alternatives can use similarity, while cart and frequently-bought-together modules emphasize compatibility and complementary purchase patterns. Structured catalog relations such as ‘fits’ or ‘compatible with’ are hard constraints where known, because behavioral co-purchase alone can recommend nonsense.” Then: “The online representation combines long-term preference with current shopping mission, cart and recent events. Inventory, current price, seller quality and delivery promise are refreshed late in the pipeline, because a semantically perfect recommendation that is unavailable or arrives too late has little value. New products enter through content embeddings and bounded exploration rather than waiting to accumulate purchase history.” Then: “The ranker predicts multiple outcomes—click, cart, purchase and return—and the decision objective should emphasize satisfied, incremental purchases rather than CTR or attributed revenue. Historical features are point-in-time correct, and delayed return labels are trained only on mature cohorts. Previously purchased items are suppressed only when repeatability says that makes sense; consumables instead use a replenishment-time model.” Finally: “I would evaluate modules at the customer/session level because recommendation can cannibalize purchases that would have happened elsewhere. A/B testing measures incremental GMV and return-adjusted utility, while large ramps also monitor shared inventory and seller effects because treatment can deplete stock and contaminate control. The central idea is that commerce recommendation is intent- and transaction-aware, not just a feed recommender with products as items.”

**What separates a senior answer.** A medium answer says: “Use collaborative filtering plus a neural recommender and recommend similar products.” A senior answer distinguishes surfaces, substitutes, complements, replenishment, products and offers; uses structured compatibility as a hard constraint where appropriate; lets current shopping mission override stale long-term preference; incorporates inventory, delivery, price and seller quality late in the serving path; understands that already-purchased suppression depends on product repeatability; trains on mature return-adjusted outcomes; measures incrementality rather than attributed revenue; and anticipates inventory/seller feedback as the recommendation system scales.

### Expert check: Mock 3 (recommendations across surfaces)

**Normalize co-purchase counts, or best-sellers win.** The mock's weighting by basket size helps, but popularity still dominates raw co-counts. In the laboratory, 2,000 items with Zipf popularity each have one true complement bought together 3% of the time. Ranking neighbours by raw co-count puts the true complement in the top five for only 42% of mid-popularity items, because best-sellers co-occur with everything. Ranking by lift (co-count divided by the count expected from the two items' popularity), with a minimum support of three co-purchases, finds it for 98%. The minimum support matters because lift is unstable for rare pairs; shrinking toward the prior plays the same role. Chapter 78 adds the slate-level view: diversity across surfaces covers uncertain intent ("Diversity as coverage of uncertain intent").

**Rubric: what fails the bar.** A candidate fails who recommends by raw co-occurrence, shows the same items on every surface, treats delayed returns as non-returns, or recommends incompatible complements. A candidate passes who normalizes association by popularity with a support threshold, separates similar and complementary relations, enforces compatibility as a hard constraint, and evaluates by incremental purchases rather than clicks.

## Mock 4: Design Amazon-Scale Sponsored Products, Ads Ranking, and Marketplace Auction

> **Interview prompt.** Design Amazon's sponsored-product ads and marketplace auction system.

> **What this mock combines.** It differs from the Meta ads mock (Chapter 137, Mock 2) because the advertiser, seller, product catalog, organic search, inventory, Buy Box/offer quality, conversion, and fulfillment systems are tightly coupled. It covers sponsored-search retrieval, pCTR/pCVR, bid normalization, relevance floors, auction/pricing, seller budgets and pacing, inventory-aware ad eligibility, conversion attribution, organic–sponsored slate composition, advertiser ROI, cold-start campaigns, marketplace interference, and what happens when an ad campaign creates enough demand to exhaust the advertised product's inventory.

Assume the interviewer asks: “Design the sponsored-product advertising system for an e-commerce marketplace. Sellers and brands bid to show products in search and recommendation surfaces. The system must maximize useful customer outcomes and advertiser value while respecting relevance, inventory, seller quality, budgets, conversion objectives, and marketplace constraints.” The main difference from a generic ads system is that the advertised object is itself a marketplace product. Therefore advertising is tightly coupled to:

```math
\text{Catalog} \leftrightarrow \text{Search} \leftrightarrow \text{Inventory} \leftrightarrow \text{Offers} \leftrightarrow \text{Fulfillment} \leftrightarrow \text{Seller economics}
```

A winning ad that drives demand into an item that goes out of stock five minutes later is not merely an advertising issue. It changes search quality, fulfillment load, budget delivery, seller outcomes, and the future auction. The core distinction is:

```math
\text{Outcome prediction} \neq \text{auction allocation} \neq \text{pricing} \neq \text{budget pacing}
```

These should be modeled as separate subsystems.

**Start with the advertising entities.** I would distinguish the commercial hierarchy early. A seller or advertiser can create a campaign with a budget and objective. A campaign contains one or more ad groups or targeting configurations, which reference advertised products or offers. Conceptually:

```math
\mathrm{Advertiser} \rightarrow \mathrm{Campaign} \rightarrow \mathrm{Targeting}/\mathrm{Bid} \rightarrow \mathrm{Product} \rightarrow \mathrm{Offer}
```

The canonical product may be relevant to the query while the currently available offer is poor or unavailable. That means ad eligibility cannot stop at “this product matches the query.” It also needs to ask:

**Can we actually deliver a good purchasable offer now?**

**Define the optimization objective.** A weak answer is $\max \mathrm{CTR}$. A slightly better answer is $\max \mathrm{Revenue}$. Neither is sufficient. A commerce-ads system serves at least three constituencies: customer, advertiser/seller, platform. Conceptually:

```math
W = U_{\mathrm{customer}} + \lambda_a U_{\mathrm{advertiser}} + \lambda_p \mathrm{Revenue}
```

subject to hard relevance, policy, inventory, and marketplace constraints. Customer utility includes: relevance, price, delivery, quality, purchase satisfaction. Advertiser utility includes: incremental sales, ROAS, budget delivery. The platform cares about: revenue, marketplace health, long-term customer trust.

**High-level serving architecture.** A strong architecture is:

```text
Search / Browse / Recommendation Opportunity
                     |
                     v
             Context + Query Intent
                     |
                     v
             Ad Eligibility Layer
        policy / targeting / inventory /
        seller / offer / relevance floor
                     |
                     v
             Candidate Retrieval
         lexical / semantic / behavioral
                     |
                     v
                Pre-ranker
                     |
                     v
             Outcome Prediction
       pCTR / pCVR / value / quality
                     |
                     v
              Pacing / Budget
                     |
                     v
                  Auction
                     |
                     v
             Pricing / Billing
                     |
                     v
       Organic + Sponsored Slate Layer
                     |
                     v
                  Display
                     |
                     v
       Click / Purchase / Return Events
                     |
                     v
     Attribution / Training / Measurement
```

The important point is that sponsored retrieval is not the auction, and the auction is not the final page compositor.

**Eligibility before economics.** An advertiser should not be able to purchase their way past core constraints. Before auctioning, require that the candidate satisfies current product and marketplace rules. Examples include query relevance, campaign targeting, regional availability, seller/account health, policy compliance, inventory availability, appropriate offer condition, and potentially delivery or quality floors. Formally:

```math
a\notin \mathrm{Eligible}(x) \Rightarrow P(\mathrm{win})=0
```

No bid should override: $\mathrm{Eligible}=0$. This is a sound principle for any marketplace, because marketplace integrity matters more than auction value.

**Relevance must remain first-class.** Suppose the query is: “wireless noise cancelling headphones.” An advertiser bidding aggressively on: phone chargers should not win simply because expected revenue is high. Ad candidate must first pass a semantic relevance floor: $\mathrm{Rel}(q,p) \ge \tau$. This can come from lexical matching, dense query-product representations, structured category/attribute compatibility, or a learned relevance model. Sponsored search should still feel like search.

**Hybrid sponsored-product retrieval.** Just as in organic search, I would use multiple retrieval mechanisms. Lexical/inverted retrieval handles exact brand, category, model, and keyword targeting. Dense retrieval captures semantic intent. Behavioral retrieval can leverage historical query-product conversion. Campaign-targeting indexes enforce advertiser constraints. The resulting set is something like:

```math
C = C_{\mathrm{keyword}} \cup C_{\mathrm{semantic}} \cup C_{\mathrm{behavioral}}
```

Eligibility then removes campaigns that are inactive, exhausted, unavailable, or otherwise unsuitable.

**Why not score every campaign?** Suppose there are 10M active advertised products/campaign entities and 500K ad opportunities/s. Full scoring would require $5\times10^{12}$ pair evaluations/s. Impossible. The system therefore mirrors search/recommendation: retrieval, pre-ranking, heavy scoring, auction. For example:

```math
5000 \rightarrow 500 \rightarrow 50 \rightarrow \mathrm{auction}
```

The exact numbers are illustrative.

**Outcome prediction.** For candidate product i, useful predictions include: $`\mathrm{pCTR}_i=P(\mathrm{click}|\mathrm{impression})`$, $`\mathrm{pCVR}_i=P(\mathrm{purchase}|\mathrm{click})`$,
and possibly directly: $`\mathrm{pPUR}_i=P(\mathrm{purchase}|\mathrm{impression})`$. We may also predict: expected order value, return probability, cancellation probability, customer-quality signals. The ads system should not treat all clicks as equal. A product that attracts clicks but rarely converts may waste both customer attention and advertiser budget.

**Be precise about conversion probabilities.** If $\mathrm{pCVR}=P(\mathrm{purchase}|\mathrm{click})$ then:

```math
P(\mathrm{purchase}|\mathrm{impression}) = \mathrm{pCTR}\cdot \mathrm{pCVR}
```

But if the model already predicts $P(\mathrm{purchase}|\mathrm{impression})$, do not multiply by pCTR again. This simple distinction often appears in ML interviews because candidates casually mix conditional and marginal probabilities.

**Why calibration is economically critical.** Suppose two ads have the same true CTR, but model A is systematically predicted 2× too high. If ranking uses $\mathrm{Bid} \times \hat{\mathrm{pCTR}}$, the miscalibrated advertiser wins too many auctions. Thus calibration errors directly change economic allocation. AUC may remain excellent while the marketplace becomes distorted. Monitor: $\frac{\mathrm{ObservedCTR}}{\mathrm{PredictedCTR}}$ and equivalent conversion calibration by query type, category, advertiser maturity, device, and placement. For ads:

**calibration is not merely a modeling nicety; it affects money and allocation.**

**Conversion value.** If campaign objective is purchase value rather than click:

```math
\mathrm{ExpectedValue}_i = P(\mathrm{purchase}|\mathrm{imp},i) \times E[\mathrm{orderValue}|\mathrm{purchase},i]
```

If advertiser bids for a conversion:

```math
\mathrm{AdvertiserOpportunityValue} \approx \mathrm{Bid}_{\mathrm{conv}} \times P(\mathrm{conv}|\mathrm{imp})
```

For CPC: $`\approx \mathrm{Bid}_{\mathrm{click}} \times \mathrm{pCTR}`$. A serving layer converts heterogeneous campaign objectives into a comparable opportunity-value scale.

**Illustrative auction score.** An interview-level abstraction might be:

```math
\mathrm{Score}_i = \alpha_i(t) \cdot \mathrm{Bid}_i \cdot \hat P(\mathrm{Action}_i|x) \cdot \mathrm{Quality}_i + \lambda U_{\mathrm{customer},i}
```

Here:

$\alpha_i(t)$ is pacing or delivery adjustment,

$`\mathrm{Quality}_i`$ can represent product/ad quality, and $U_{\mathrm{customer}}$ captures non-revenue customer value. This is intentionally generic. Do not claim an exact proprietary Amazon formula. The important structural idea is:

```math
\text{economic bid} \times \text{predicted outcome} \times \text{quality/pacing adjustments}
```

**Ranking and pricing are separate.** Auction ranking answers: Which candidate wins this opportunity? Pricing answers: What does the winner pay? Those are separate mechanisms. Even if allocation uses a score like $b_iq_i$, payment does not have to equal $b_i$. A second-price-like intuition might charge according to the minimum bid necessary to beat the next candidate, adjusted for quality. Whatever the mechanism, pricing should be deterministic, auditable, and separate from the ML predictor. The ML system should not invent monetary charges.

**Budget pacing.** Each campaign has $B_{\mathrm{daily}}$ or other budget horizon. If a high-performing campaign could win huge traffic in the morning, we should not necessarily spend the entire budget immediately. Define desired cumulative spend: $`S^*(t)`$. Actual spend: S(t). The controller observes: $`e(t)=S^*(t)-S(t)`$. It adjusts participation or effective economic weight. That is a feedback-control problem.

**Why simple uniform pacing can be suboptimal.** Traffic quality changes during the day. Suppose morning traffic converts poorly and evening traffic converts well. A perfectly uniform spend schedule may waste budget. The ideal objective is closer to:

```math
\max \sum_t \mathrm{ExpectedAdvertiserValue}_t
```

subject to $`\sum_t \mathrm{Spend}_t\le B`$. So the controller should balance: budget completion, opportunity quality, future traffic forecast. Pacing is temporal allocation, not merely a throttle.

**Distributed budget control.** At hundreds of thousands or millions of auctions per second, one strongly consistent global budget counter per campaign becomes a bottleneck. Especially for a huge advertiser, that counter becomes a hot key. A scalable architecture allocates local budget reservations or tokens to serving shards. Suppose campaign remaining budget is $\mathrm{USD} 10000$. Regional/shard workers receive bounded spend reservations. They deduct locally and periodically refill. This turns every-auction centralized mutation into occasional coordination.

**Approximate pacing state versus authoritative financial ledger.** This separation is crucial. Hot-path pacing state can tolerate modest staleness. Billing cannot. Therefore keep:

**fast approximate pacing state**

separate from:

**authoritative financial ledger.**

Billing events use durable unique IDs and reconciliation. If retries occur, the same click/purchase should not be charged twice.

**Inventory makes Amazon ads different.** Suppose an advertised item has: 10 units remaining. The campaign starts winning strongly. Within minutes: inventory reaches zero. What should happen? The ad should become ineligible rapidly. Otherwise you keep spending advertising traffic on a product that cannot convert. So campaign eligibility must consume relatively fresh: ATP(product,region) rather than static catalog inventory.

**Advertising can itself exhaust inventory.** This creates a feedback loop:

```math
\mathrm{AdExposure} \rightarrow \mathrm{Demand} \rightarrow \mathrm{InventoryDepletion} \rightarrow \mathrm{LowerEligibility} \rightarrow \mathrm{CampaignUnderdelivery}
```

If the advertising system ignores this, it may over-deliver early and then abruptly stop. A better system can consider projected stockout risk.

**Inventory-aware pacing.** Suppose: remaining inventory: $I=100$. Expected conversion rate: $p=0.1$. A campaign capable of generating 10,000 clicks would massively exceed sellable supply. You may want to reduce advertising intensity before stockout. Conceptually introduce an inventory scarcity factor: $\gamma(I,\hat D)$. Then:

```math
\mathrm{EffectiveParticipation} = \mathrm{Pacing} \times \gamma
```

This prevents spending advertiser budget promoting demand that cannot be fulfilled.

**But don't hardcode inventory naïvely.** Low inventory can mean: stop promoting or: promote now because product is expiring/perishable depending business context. So inventory should feed a policy with explicit objectives. For most durable goods, stockout risk is strong reason to throttle. The key interview point is recognizing that ad allocation affects and is affected by inventory.

**Offer quality.** An advertised canonical product may have multiple offers. Suppose the advertised seller's offer is: expensive, slow, low quality. But another seller has a much better offer. Depending marketplace semantics, an ad may point to the product detail page rather than guarantee the advertising seller wins the final offer. This introduces subtle advertiser-incentive issues. The system should explicitly define what object is being auctioned: product, seller-product offer, or campaign/product pair. Do not leave entity semantics vague.

**Seller quality and fulfillment quality.** Useful eligibility/ranking signals include: seller cancellation rate, on-time fulfillment, returns, customer complaints, account health. A seller should not obtain unlimited exposure merely by bidding aggressively while providing poor post-purchase outcomes. A quality floor can protect both customers and marketplace reputation.

**Delivery-aware ads.** Suppose Ad A is relevant and highly bid but arrives in 8 days. Ad B is slightly lower bid but arrives tomorrow. Customer purchase probability may strongly favor B. Delivery can enter: $P(\mathrm{purchase}|\mathrm{impression})$ or explicit customer-utility adjustment. This is where ads and the fulfillment system connect.

**Organic and sponsored separation.** I would avoid making the organic ranker ingest advertiser bid. Organic ranking should answer: what are the best unpaid results? Sponsored auction answers: which eligible ad should win? Then a page compositor combines them according to: ad load, spacing, relevance, query intent. This preserves clean semantics and debugging.

**Sponsored slot allocation.** Suppose page has: 40 results. Not every query needs the same number of ads. A navigational exact-SKU query may tolerate few sponsored alternatives. A broad query may support more. The compositor can choose sponsored slot count based on: query intent, predicted customer utility, ad candidate quality, product policy. Revenue should not mechanically determine ad load.

**Ad fatigue and repeated exposure.** If same sponsored product repeatedly appears across searches/pages: user can become annoyed. Maintain features such as: impressions to user, time since last exposure, recent clicks/no-clicks. Could use hard frequency caps and soft fatigue penalties. Search intent complicates this: repeated ad can still be useful if user repeatedly issues same query. So frequency policy should be context-aware.

**Cold-start advertisers and products.** A new advertiser has no historical CTR/CVR. Do not assign: $\mathrm{pCTR}=0$ because no data exists. Use: creative/product representation, category priors, seller quality, price, delivery, organic performance as prior information. Then grant controlled exploration. This prevents incumbents from permanently dominating.

**Bayesian smoothing intuition.** If an ad has: 1 click from 1 impression, naïve CTR is: 100%. Use prior:

```math
\hat p = \frac{\mathrm{clicks}+\alpha} {\mathrm{impressions}+\alpha+\beta}
```

The same principle applies to: conversion, seller quality, campaign performance. Sparse campaigns require uncertainty-aware estimates.

**Exploration must respect marketplace quality.** Exploration does not mean showing random ads. Candidate must first pass: relevance, policy, inventory, quality. Then a small fraction of plausible uncertain candidates can receive exposure. This generates information while bounding customer cost.

**Conversion attribution.** A user can: see sponsored result, click, browse organic results, leave, return later, purchase. Who receives credit? Attribution policy can use: last click, multi-touch, windowed attribution. But:

**attribution is not causality.**

The purchase occurring after an ad does not prove the ad caused it.

**Incrementality.** The economically important quantity is closer to:

```math
P(\mathrm{purchase}|\mathrm{show}~\mathrm{ad}) - P(\mathrm{purchase}|\mathrm{do}~\mathrm{not}~\mathrm{show}~\mathrm{ad})
```

This is incremental lift. It may be much smaller than attributed conversion. For a branded query, the user might have purchased organically anyway. Ads can cannibalize organic conversions. This matters enormously in sponsored search.

**Organic cannibalization.** Suppose query: “Brand X running shoe.” Brand X sponsors the exact product already ranked organically #1. Ad gets many attributed purchases. But without ad, customer might click organic listing. The incremental value may be low. A sophisticated system should measure this with experiments. Advertiser ROI based purely on attributed purchases can be misleading.

**Cross-channel attribution.** Customer may encounter: display ad, sponsored search, organic product, recommendation. Do not let every channel claim full credit. Central attribution/reporting pipeline should deduplicate and apply consistent logic. For causal decisions, randomized experiments are stronger.

**Delayed conversions.** Purchase can occur hours or days after click. Recent clicked-but-not-yet-purchased examples must not immediately become negatives. Define maturation window: $W_{\mathrm{conv}}$. For conversion models, either train on mature cohorts or use delayed-feedback/survival methods. This is the same temporal correctness principle from previous mocks.

**Returns and cancellations.** A conversion is not necessarily successful advertiser/customer value. If the advertised product gets high conversion but enormous returns: advertiser may see sales while customer utility is poor. A mature platform can evaluate: return-adjusted conversion, net order value, seller-caused cancellation. For some objectives:

```math
\mathrm{NetValue} = \mathrm{OrderValue} - \mathrm{ExpectedReturnCost} - \mathrm{ExpectedCancellationCost}
```

**Training data.** Every ad opportunity should preserve enough to reconstruct the decision: query/context, eligible candidates or sampled candidate details, retrieval sources, predicted CTR/CVR, bid, pacing multiplier, inventory/offer state, auction winner, price/payment, slot, organic context, release versions. Later join: click, purchase, return, billing. Auction ID becomes a key lineage identifier.

**Unshown ads are counterfactual unknowns.** An ad that lost the auction did not receive an opportunity. Therefore: $\mathrm{label}\neq 0$. It is not a negative click/conversion example. Training needs careful negative sampling and exposure semantics. This is particularly important because historical auction selection creates strong bias.

**Position bias.** A sponsored result at top of search gets more attention. Observed click:

```math
P(\mathrm{click}) = P(\mathrm{examine}|\mathrm{position}) P(\mathrm{click}|\mathrm{examined},\mathrm{relevance})
```

If model trains directly on raw clicks, it learns previous auction placement. Use position features, controlled randomization, or propensity corrections.

**Policy feedback.** Current auction decides which campaigns receive impressions. Those campaigns generate more training data. So:

```math
\mathrm{Auction}_t \rightarrow \mathrm{Exposure}_t \rightarrow \mathrm{Labels}_t \rightarrow \mathrm{Model}_{t+1}
```

Incumbent campaigns can become entrenched. Exploration and exposure-aware learning reduce this.

**Advertising fraud and invalid traffic.** Click farms and fake purchases can: charge advertisers, corrupt pCTR/pCVR, distort bidding. Integrity systems need to classify invalid traffic. Billing may need post-hoc adjustment. Training should use trusted/filtered labels. If fake clicks enter nearline training, the model may amplify the attacked ad.

**Seller strategic behavior.** Sellers can change: price, inventory, creative/title, bid, promotion in response to auction behavior. Thus features are strategic targets. A seller might temporarily lower price to win algorithmic quality, then raise it later. Fresh marketplace state and anti-gaming systems matter. This is a dynamic marketplace, not passive supervised learning.

**Budget and inventory are coupled constraints.** A campaign may have: large remaining ad budget but: low remaining stock. Or: high stock but: almost exhausted budget. The serving policy must consider both. Conceptually:

```math
\mathrm{AdOpportunityFeasible} = \mathrm{BudgetFeasible} \land \mathrm{InventoryFeasible} \land \mathrm{PolicyFeasible}
```

The scarce resource can change over time.

**Stockout forecast.** Rather than waiting for $I=0$, forecast: P(stockout before replenishment). Inputs include: current inventory, organic demand, advertising demand, replenishment ETA. If stockout probability high, throttle sponsored demand. This avoids paying for customer acquisition that cannot be fulfilled.

**Advertising demand should feed inventory forecasting.** Ads system is not exogenous. If campaign launches: expected demand increases. Inventory forecast should know planned ad intensity. Conversely, inventory scarcity should feed campaign pacing. This creates a two-way interface: $\mathrm{Ads}\rightarrow \mathrm{DemandForecast}$ and:

```math
\mathrm{Inventory}\rightarrow \mathrm{AdsEligibility}/\mathrm{Pacing}
```

A senior answer recognizes this loop.

**Latency architecture.** Suppose ad serving has 80-100ms budget inside search. Retrieval sources run in parallel. Eligibility and key marketplace state should ideally be attached/cached before heavy ranking. The hot path cannot perform independent remote calls for: inventory, seller quality, delivery, budget for hundreds of candidates. Use bulk feature hydration or candidate metadata bundles.

**Dynamic state attachment.** The retrieval service can return each candidate with: campaign ID, cached pacing multiplier, coarse inventory eligibility, price band, seller-quality summary. Late stage refreshes only top candidates where necessary. This reduces RPC fanout. Same cascade idea as search-time ETA.

**Why final fresh checks still matter.** A campaign may look eligible from a 30-second-old cache. During those 30 seconds: budget may exhaust, inventory may sell out, seller may be suspended. Before final display/billing-critical actions, perform a bounded fresh eligibility check on top few candidates. The cost is manageable after candidate reduction.

**Failure semantics.** If pCTR model unavailable: fall back to previous stable model or simpler calibrated baseline. If pacing state unavailable: do not assume unlimited spend. Use conservative last-known state or stop high-risk campaign delivery. If inventory state unavailable: avoid aggressively advertising uncertain stock. If billing pipeline delayed: serving may continue under bounded reservation if architecture allows, but financial events must remain durably queued. Different subsystems have different fail-open/fail-closed semantics.

**Seller budget hot-key problem.** A giant campaign can participate in enormous traffic. If every auction writes to one campaign counter: one key becomes bottleneck. Hierarchical budget reservations solve this. This is the same distributed-systems insight as Meta ads, but Amazon adds inventory and offer constraints on top.

**Inventory hot-key problem.** A viral product can also become a hot key. Avoid querying one authoritative inventory row on every ad impression. Use regional cached ATP and aggregate reservation mechanisms. Only purchase/checkout requires authoritative allocation. Ad serving mainly needs: “is promoting this product still reasonable?” not exact unit-level serialization.

**Search page composition.** Suppose sponsored winner has auction score high enough. The compositor still considers: organic result redundancy, sponsored spacing, query relevance, customer experience. If sponsored product is identical to top organic product, showing both adjacent may be wasteful. Could deduplicate or intentionally present sponsored placement depending product policy. This is a page-level decision, not auction-model decision.

**Sponsored versus organic measurement.** Metrics should separate: ad CTR, ad conversion, organic CTR, total page conversion, incremental GMV, customer satisfaction. A sponsored model can improve ad CTR while reducing total page performance. That's not necessarily a win. Always measure total-page impact.

**Advertiser ROI.** For campaign:

```math
\mathrm{ROAS} = \frac{\mathrm{AttributedRevenue}}{\mathrm{AdSpend}}
```

Useful but attribution-dependent. Also track: cost per purchase, incremental ROAS where experiments available, budget utilization, inventory-aware delivery. If advertiser ROI collapses, future budgets decline. Short-term platform revenue may not be sustainable.

**Budget delivery.** A good system should neither: overspend nor: unnecessarily underdeliver. Metric:

```math
\mathrm{BudgetUtilization} = \frac{\mathrm{Spend}}{\mathrm{Budget}}
```

But 100% spend on low-value opportunities is not good. Need quality-adjusted delivery. Pacing must jointly optimize: spend completion and: advertiser value.

**Marketplace concentration.** If one seller/brand suddenly captures huge sponsored share, possible causes include: legitimately superior bids/product, miscalibrated model, pacing bug, retrieval collapse. Monitor: winner concentration, eligible bidder count, price distributions, category-level competition. These are marketplace health metrics.

**Cold-start advertiser fairness versus customer quality.** New advertisers need exposure to learn performance. But customers should not subsidize arbitrary poor ads. Use uncertainty-aware exploration only inside a quality/relevance envelope. For example $`\mathrm{Score}_{\mathrm{explore}} = \mu+\beta\sigma`$ for uncertain but otherwise eligible candidates. The exact bandit method is secondary to the constrained exploration principle.

**Ads model architecture.** A shared model can consume: query, user/session, product, campaign, seller, context. Heads predict: click, purchase, order value, return. Sparse embeddings may include: campaign ID, product ID, query tokens/categories, seller IDs. As with Meta ads, embeddings can dominate model memory. Sparse/dense training architecture matters.

**Training at Amazon-scale.** Large categorical tables require distributed embeddings. Dense interaction network trains on accelerators. Hot campaigns/products can be cached locally. Sparse embedding communication can be more important than dense all-reduce. A strong answer should not simply say: “run DDP on GPUs.” Marketplace ranking systems have distinct sparse parameter behavior.

**Point-in-time feature correctness.** Historical ad impression at time t must use: price at t, inventory estimate at t, seller quality at t, pacing state at t, delivery estimate at t. Using current values creates leakage. This is particularly easy to get wrong because marketplace features mutate continuously. Use temporal snapshots/event-sourced reconstruction.

**Experimentation: shared budgets.** Suppose users are split: control/treatment. Both arms share advertiser campaign budget. Treatment algorithm spends faster. Then less budget remains for control. The treatment alters control inventory of ad opportunities. User-level A/B assumptions break. As in Meta ads, virtual budget splitting is one option.

**Virtual budget splitting.** For campaign budget B: $B_C=\rho B,\qquad B_T=(1-\rho)B$. Each arm paces separately. This reduces budget interference. But now each auction arm sees fewer available dollars and potentially different competition. So even the experimental mechanism has side effects. Still often better than uncontrolled shared budget contamination.

**Inventory interference makes Amazon harder.** Even after budget splitting, both experiment arms share product inventory. Treatment may generate more purchases and stock out product. Control then cannot buy it. Thus budget isolation alone does not restore independence. This is the Amazon-specific twist:

**advertising experiments can interfere through both money and physical inventory.**

**Possible experiment designs for inventory-sensitive changes.** For small tests where ad-driven demand is tiny relative to stock, user-level randomization may be acceptable. For large marketplace changes, use: region/category clusters, seller/product clusters, time switchbacks, inventory-aware causal analysis. No universal design exists. The right randomization unit should correspond to the shared resource.

**Switchbacks.** For a major auction/pacing policy: run whole market/category in control for a time block, then treatment. This prevents simultaneous budget/inventory competition between arms. But inventory and campaign pacing have memory. If treatment drains stock during block A, control block B inherits depleted inventory. So washout/carryover must be modeled. This is similar to fulfillment queue interference.

**Ramp-level effects.** Track treatment effect as rollout goes: 1%, 5%, 25%, 50%. If advertiser ROI or conversion falls as scale increases: could indicate: budget saturation, inventory depletion, auction equilibrium changes. For marketplace systems: Effect(scale) is not necessarily constant. This is a senior-level insight.

**Ghost auctions.** Run candidate auction in shadow. Compute: would-be winner, price, spend, budget utilization. No customer sees it. Useful for: capacity, distribution changes, pacing simulation. But actual click/purchase outcomes for shadow winners remain counterfactual. So ghost auctions cannot replace live experimentation.

**Historical auction replay.** Replay logged auction opportunities through candidate policy. Useful for: ranking sanity, budget simulation, latency/cost. But logged candidates were generated by old policy, so candidate support may be incomplete. Need exploration data for better counterfactual coverage. Same OPE caveat as other ranking systems.

**Incremental ad lift experiments.** To measure true advertiser value, randomize ad eligibility for a controlled sample. Compare purchase behavior with/without exposure. Estimate:

```math
\mathrm{Lift} = P(\mathrm{purchase}|\mathrm{eligible}) - P(\mathrm{purchase}|\mathrm{holdout})
```

This can measure organic cannibalization. However marketplace interference and low base rates make such experiments expensive. Still, the causal distinction is worth mentioning.

**Failure: ad CTR rises, purchases fall.** Likely optimizing clickiness. Check pCVR objective and landing/product quality. Could also indicate click prediction calibration shift. Do not celebrate CTR.

**Failure: purchases rise, returns surge.** Ads may promote attractive but poor-quality products. Include return-adjusted value and seller/product quality. Investigate category-specific issue.

**Failure: campaign spends entire daily budget in 30 minutes.** Pacing failure. Potential: bad target curve, stale spend state, time-zone bug, shard reservation bug. Immediately throttle and reconcile. This is operational, not a ranker retraining problem.

**Failure: campaign underdelivers despite high budget.** Walk the funnel: eligible? retrieved? pre-ranked? won auction? inventory available? budget pacing too conservative? seller/product relevance poor? This candidate-funnel decomposition is the right diagnostic.

**Failure: campaign suddenly stops despite remaining budget.** Possible: inventory exhausted, seller offer lost eligibility, relevance policy change, ATP stale false-zero. Budget is not the only scarce resource. This is an Amazon-specific debugging clue.

**Failure: advertised product goes out of stock repeatedly.** Pacing is ignoring stockout forecast. Ads drive demand faster than replenishment. Introduce inventory-aware throttling and demand forecast coupling. Monitor: ad-attributed demand / available stock.

**Failure: campaign advertises product but checkout shows unavailable.** Inventory cache too stale or regional mismatch. Ad eligibility should be based on region-specific ATP. Still, checkout remains authoritative. Track:

```math
P(\mathrm{ad}~\mathrm{click}\rightarrow \mathrm{unavailable})
```

This is a strong customer-friction metric.

**Failure: pCTR calibration looks good globally but one category overspends.** Global calibration hides segment error. Slice by: category, query type, new campaigns, placement. Economic impact may be concentrated in a niche.

**Failure: advertiser ROAS drops after ranker launch while platform revenue rises.** Auction may be extracting more but delivering lower-quality traffic. Unsustainable. Track: advertiser value, not only platform revenue. Future bids/budgets may decline.

**Failure: organic conversion drops after adding more sponsored slots.** Ad-load/cannibalization problem. Measure total-page conversion, not just sponsored metrics. Potentially reduce ad load for exact/high-intent queries.

**Failure: one seller wins enormous share.** Could result from: high bids, miscalibration, seller feature bug, competitor stockout. Inspect winner-share decomposition. Concentration isn't automatically bad, but sudden unexplained shifts are suspicious.

**Failure: new campaigns receive no traffic.** Cold-start problem. Behavioral model relies too heavily on campaign history. Use product/content priors and exploration. Unknown does not mean bad.

**Failure: treatment wins at 1% but loses at 50%.** Likely marketplace equilibrium effect. Possible: shared budget saturation, product stockouts, seller bid response, ad load changes. This is exactly why staged rollout is critical.

**Failure: treatment improves ad revenue but fulfillment lateness rises.** Ads shifted demand toward constrained products/FCs. Search/ads change created logistics externality. Cross-system guardrails should include: late delivery, stockout, fulfillment capacity for large marketplace changes. This is a distinctly Amazon-wide systems point.

**Release bundle.** A production ads release includes more than a prediction model. It can include: candidate retrieval/index versions, pCTR/pCVR models, calibrators, quality/relevance thresholds, pacing policy, auction configuration, pricing logic, feature schema, inventory eligibility logic, slate configuration. Version the bundle. A pricing change can materially alter behavior even when ML is unchanged.

**Release sequence.** I would use: offline prediction/calibration evaluation, historical auction replay, ghost auction, load testing, small canary, budget/inventory-aware A/B, progressive ramp. At every stage monitor: customer utility, platform revenue, advertiser ROI, budget delivery, inventory impact, latency. No single metric decides launch. Strong 5-minute Amazon-style answer A strong condensed answer would be: “I would treat sponsored products as a constrained marketplace-allocation system. The request first goes through hard relevance, policy, seller and inventory eligibility. Hybrid keyword, semantic and behavioral retrieval produces a few thousand campaign/product candidates, a cheap pre-ranker reduces them, and a richer model predicts click, purchase, order value and quality outcomes. Those predictions are calibrated because auction allocation is directly distorted by probability miscalibration.” Then: “I would normalize campaign objectives into expected value per impression and keep allocation, pricing and pacing separate. Pacing is a feedback controller over a finite campaign budget, but at marketplace scale I would not mutate one globally consistent counter per auction. I would use bounded shard or regional budget reservations for serving while retaining an authoritative idempotent financial ledger for billing.” Then: “Amazon-specific serving also has to consider physical inventory. The advertised product or offer must have region-specific available-to-promise inventory, acceptable seller/offer quality and a credible delivery promise. Since ads themselves create demand, I would feed ad intensity into inventory forecasting and stockout risk back into pacing, rather than waiting until the item reaches zero and abruptly disabling the campaign.” Then: “Training logs the auction, placement, bid, predictions, pacing state, price, inventory and release versions, and joins delayed purchases and returns later. Unshown ads are counterfactual unknowns, not negatives, and position/auction selection bias requires exploration or propensity-aware methods. I would also measure incremental rather than merely attributed conversions because branded sponsored results can cannibalize organic purchases.”

Finally: “Experimentation is difficult because treatment and control share campaign budgets and physical stock. Budget splitting can isolate the financial constraint, but inventory can still create interference, so large changes may need marketplace or time-cluster designs. The system must jointly optimize customer relevance, advertiser ROI, platform revenue and marketplace capacity rather than simply maximizing sponsored CTR.” What separates a senior answer A medium answer says: “Predict CTR and CVR, multiply by bid, and run a second-price auction.” A senior answer keeps relevance and policy outside the economic score; distinguishes conversion-per-click from conversion-per-impression; treats calibration as an economic correctness issue; separates fast pacing state from authoritative billing; recognizes campaign hot keys; couples ad intensity with inventory and stockout forecasting; measures organic cannibalization and incrementality; treats seller/offer quality and delivery as part of ad utility; and immediately notices that Amazon experiments can interfere simultaneously through shared advertiser budgets and physical inventory. That is the Amazon sponsored-products system-design level to target.

### Expert check: Mock 4 (sponsored products)

**Miscalibration moves money.** The mock notes that a 2× overpredicted CTR makes an advertiser win too often. In the laboratory, five advertisers with equal bids and similar true CTRs each win about 20% of auctions when predictions are calibrated. Doubling one advertiser's predicted CTR makes it win 67% of auctions and lowers the realized value per impression by 11%, because the auction now allocates on the error. Calibration per advertiser and per slice is therefore an auction-integrity requirement, and the winner's curse among calibrated but noisy predictions remains (expert check of Integrated Mock 3, Chapter 130; Chapter 80).

**Rubric: what fails the bar.** A candidate fails who lets bids override eligibility, trusts global calibration while per-advertiser calibration drifts, ignores stock when pacing, or measures ads by gross revenue without incrementality. A candidate passes who keeps eligibility deterministic, calibrates by segment, couples pacing to inventory, and measures incremental sales with holdouts.

## Mock 5: Design Amazon's Real-Time Fraud, Abuse, and Marketplace-Risk System

> **Interview prompt.** Design Amazon's real-time fraud, abuse, and marketplace-risk system.

> **What this mock combines.** This mock covers transaction and account risk at very high throughput; buyer, seller, payment, review and promotion abuse; graph and sequence features; streaming feature freshness; cost-sensitive decisions among allow, challenge, hold and decline; delayed/censored fraud labels; seller collusion; review manipulation; calibrated risk; rule/ML hybrids; adversarial adaptation; investigation queues; and the difficult feedback problem that every blocked transaction removes the very label you would otherwise use to learn whether it was fraudulent.

Assume the interviewer asks: “Design a real-time risk platform for an e-commerce marketplace. It must detect fraudulent transactions, account takeover, malicious sellers, payment abuse, review manipulation, promotions abuse, and coordinated fraud at very high throughput while minimizing false declines and customer friction.” The first mistake is to frame this as:

**fraud classifier**

The actual system is:

**Signals → Features → Risk Models → Policy → Intervention → Feedback**

with attackers actively adapting to the policy. The most important principle is:

**Risk prediction and intervention policy are different problems.**

The model estimates something like $P(\mathrm{Fraud}|x)$. The policy decides whether to: allow, challenge, hold, review, limit, or decline. That decision depends on both probability and expected consequence.

**Start by defining the abuse surfaces.** Amazon-like marketplace risk is not one task. Different threats include: payment fraud, stolen cards, account takeover, seller fraud, fake listings, counterfeit products, refund abuse, promotion/coupon abuse, review manipulation, collusive buyer-seller behavior, bot activity, gift-card abuse, reshipping networks. These have different: labels, latency, costs, actors, appropriate interventions. A strong architecture shares infrastructure but does not pretend one model solves everything.

**Define the entities.** Useful graph/entity universe:

```math
V= \lbrace \mathrm{buyer}, \mathrm{seller}, \mathrm{account}, \mathrm{device}, \mathrm{card}, \mathrm{bankAccount}, \mathrm{address}, \mathrm{phone}, \mathrm{email}, \mathrm{IP}, \mathrm{order}, \mathrm{product}, \mathrm{review} \rbrace
```

Relations include: buyer→device, account→card, order→address, seller→product, buyer→review, seller→bank account, account→IP. This is inherently a heterogeneous graph. Fraud often becomes visible through relationships rather than one transaction in isolation.

**High-level architecture.**

```text
                  Transaction / Marketplace Event
                              |
                              v
                     Identity / Context
                              |
             +----------------+----------------+
             |                                 |
             v                                 v
      Real-Time Feature Store             Graph Service
             |                                 |
             +----------------+----------------+
                              |
                              v
                      Fast Risk Models
                              |
                              v
                       Policy Engine
               allow / challenge / hold /
                  review / limit / decline
                              |
                              v
                        Action Service
                              |
             +----------------+----------------+
             |                                 |
             v                                 v
        Event Logging                   Investigation Queue
             |
             v
     Delayed Label / Chargeback /
       Refund / Abuse Outcomes
             |
             v
      Training / Calibration /
      Rules / Graph Updates
```

The low-latency decision path should be separate from slower forensic analysis.

**Capacity assumptions.** Suppose combined marketplace event volume peaks at 2M risk-relevant events/s. Checkout/payment decisions may require p99 < 100ms inside the critical path. Review/seller analysis can often tolerate seconds or minutes. Therefore tier the workloads. Do not run expensive graph traversal and giant ensemble synchronously for every low-risk event.

**First classify by decision latency.** For checkout/payment: 10-100ms budget. For seller listing creation: hundreds of ms or asynchronous hold. For review integrity: seconds/minutes may be fine. For coordinated fraud discovery: offline/nearline graph jobs. This gives us: fast path, escalation path, offline intelligence path.

**Fast path.** The synchronous path should use: cached account/device/payment features, small graph summaries, compact ensemble. Example: GBDT + neural embedding model + rules. Output: $r=P(\mathrm{Fraud}|x)$ or multiple risk heads. Keep this path extremely reliable.

**Escalation path.** For uncertain/high-value cases: invoke: larger graph model, additional device fingerprinting, external payment checks, manual review. Only a small percentage should escalate. Expected cost: $C = C_{\mathrm{fast}} + p_{\mathrm{esc}}C_{\mathrm{deep}}$. If $p_{\mathrm{esc}}$ jumps from 1% to 30% during attack, the expensive tier can collapse. So escalation rate is itself an operational metric.

**Actions are richer than allow/decline.** A binary classifier produces crude interventions. A mature system may choose:

```math
A= \lbrace \mathrm{allow}, \mathrm{stepUpAuth}, \mathrm{hold}, \mathrm{delayPayout}, \mathrm{limitQuantity}, \mathrm{manualReview}, \mathrm{decline} \rbrace
```

Different risks justify different friction. This is crucial because false decline cost can be very high.

**Expected-cost decision.** Suppose estimated fraud probability: p. Fraud loss if allowed: $L_f$. Legitimate-user cost if declined: $L_d$. Naive decision: decline if $`\mathrm{pL}_f>(1-p)L_d`$. Equivalent threshold: $p> \frac{L_d}{L_f+L_d}$. For a USD 5 order and USD 5000 order, optimal threshold may differ. The intervention policy should account for: transaction value, user friction, recoverability, investigation cost.

**Cost-sensitive policy.** More generally: $`a^* = \arg\min_a E[C(a,Y)|x]`$. For each action: allow, challenge, hold, decline, estimate expected cost. This is a decision-theoretic system, not thresholded classification alone.

**False positives can be extremely expensive.** Wrongly decline a legitimate purchase and you can lose: order revenue, customer trust, future lifetime value. Therefore: Accuracy is nearly useless. At low fraud prevalence, even 99.9% accuracy can still produce unacceptable false positives. Focus on: precision-recall, cost, calibration.

**Useful metrics.** For rare fraud: PR-AUC is more useful than ROC-AUC. Also: fraud-dollar recall, false-decline rate, customer friction rate, chargeback dollars, manual-review yield, calibration. For transaction fraud:

```math
\mathrm{DollarRecall} = \frac{\text{fraud dollars caught}} {\text{total fraud dollars}}
```

One USD 50K fraud case can matter more than 100 USD 5 cases.

**Calibration matters.** If model outputs: P(fraud)=0.2, roughly 20% of comparable cases should eventually prove fraudulent. The policy layer can then correctly combine: risk, value, action costs. An uncalibrated score may still rank cases well but produce poor decision thresholds. As in ads, ranking quality and decision quality differ.

**Calibrate by segment.** Fraud base rates differ across: country, payment method, seller age, category, new/returning customer, device trust. Global calibration can hide severe local errors. Monitor: ObservedFraud/PredictedFraud per important slice.

**Transaction features.** Potential features: order amount, basket composition, shipping/billing mismatch, payment type, account age, device age, IP reputation, velocity, historical purchase behavior, merchant/seller trust. No single feature proves fraud. Patterns matter.

**Velocity features.** Examples: orders/account in 10 minutes, cards/device in 1 hour, accounts/IP/day, shipping addresses/card/week. Attackers often generate bursts. Feature: count(entity,window). Need second-level freshness. This is why risk systems require streaming feature infrastructure.

**Multi-window features.** Use: 1 min, 10 min, 1 hour, 1 day, 30 days. A device with: 3 cards in 10 minutes may be suspicious even if 30-day count is normal. Different attack patterns appear at different horizons.

**Distinct-count features.** Examples: unique cards per device, unique accounts per address, unique sellers sharing bank account. Exact sets may be expensive. Use approximate sketches where safe. But for enforcement-critical checks, exact values may sometimes be required.

**Graph signals.** Suppose one account looks normal. But it shares: device, shipping address, payment token with 100 previously banned accounts. That graph context can dominate risk. Graph risk is often where sophisticated fraud becomes visible.

**Graph features.** Useful features include: number of fraud-linked neighbors, shortest distance to known fraud cluster, shared-device count, shared-payment count, cluster risk score, connected-component size. These can be precomputed/streamed. Do not run arbitrary BFS synchronously per checkout.

**Online graph summaries.** Maintain compact per-entity state such as FraudNeighborCount(u)

```math
\mathrm{RiskMass}(u) = \sum_{v\in N(u)} w_{\mathrm{uv}}r_v
```

This makes graph evidence available within milliseconds. Heavy graph computation happens asynchronously.

**Graph neural networks.** A heterogeneous GNN may learn entity representation from: accounts, devices, cards, addresses, seller links. But production inference on massive dynamic graphs is expensive. A practical pattern: periodically compute graph embeddings/risk summaries then consume them in the fast transaction model. Again: slow graph intelligence + fast serving.

**Graph embeddings can become stale.** Fraud networks evolve rapidly. A newly compromised device might not appear in yesterday's embedding. Combine: slow learned graph representation with: fresh streaming graph features. Do not depend on one representation timescale.

**New entities.** A brand-new account/device has no history. Cold start is dangerous because attackers create new identities. Use: device fingerprint, network/IP, payment provenance, seller/product/context, relationship graph. Absence of history is itself informative but should not automatically imply fraud.

**Account takeover.** ATO differs from new-account fraud. The account may have years of good history. Important feature is deviation from personal baseline: new device, unusual location, password reset, different shipping address, high-value purchase, sudden gift-card purchase. So model needs:

```math
P(\mathrm{activity}|\mathrm{historicalUserBehavior})
```

Anomaly relative to self can be stronger than population anomaly.

**Sequence modeling.** Transaction sequence: login, password change, new address, add card, high-value purchase. Individually legitimate. Together suspicious. Sequence model can encode: $e_1,\dots,e_T$. Transformer/RNN or engineered sequence rules. Longitudinal behavior is valuable for ATO.

**Rules remain important.** Examples: known compromised card, sanctioned account, impossible authorization state, explicit regulatory restriction. These should be deterministic. Do not replace every rule with ML. ML handles probabilistic patterns. Rules enforce known invariants and urgent incidents.

**Emergency rules.** When new fraud pattern discovered: analyst may deploy: “block payment token family X” immediately. No need wait for model retraining. This is operationally essential. But every rule needs: owner, reason, scope, TTL, metrics. Otherwise rules accumulate forever.

**Rule TTL.** Incident rule: $\mathrm{expires}=t+\Delta$. If still needed, renew deliberately. Prevents years of stale emergency logic causing unexplained declines. This is a strong risk-platform practice.

**Rule/model ordering.** A reasonable architecture: hard deny rules, hard allow/known-safe where legitimate, ML risk, policy combination. But be cautious with hard allowlists: attackers may compromise trusted identities. Prefer exemptions narrowly scoped.

**Seller fraud.** Seller-side abuse can include: counterfeit goods, non-delivery, fake tracking, identity fraud, payout abuse, listing manipulation. Seller risk evolves over longer horizons than checkout fraud. Actions include: listing hold, reserve payout, reduce selling limits, manual review, suspend. The risk platform should support entity-level policies, not only order decisions.

**Seller payout risk.** Money may be paid to seller before fraud/disputes fully mature. For risky sellers: delay or reserve payout. This can reduce loss without immediately banning seller. Again, intervention menu matters.

**Seller-level expected loss.** Suppose probability seller eventually causes loss: $p_s$. Expected outstanding exposure: $E_s$. Decision may depend on: $p_sE_s$. This leads to dynamic reserve limits and payout controls.

**Review abuse.** Fake-review problem is graph- and sequence-heavy. Signals: review bursts, shared devices/accounts, unusual reviewer-product graph, text similarity, reviewer history, purchase verification. A review can be: allowed, downweighted, held, removed, sent to investigation.

**Verified purchase is useful but insufficient.** Fraudsters can buy product then review. So: verifiedPurchase=1 is not proof of authenticity. Graph/behavior patterns still matter. Avoid one-feature policy.

**Review collusion graph.** Graph: reviewer → product → seller. If the same reviewer cluster repeatedly boosts same seller network: strong signal. Community detection/graph anomaly methods can identify collusion. This is a natural Amazon-specific graph problem.

**Promotion abuse.** Examples: many new accounts redeeming same coupon, referral farming, reshipping. Velocity and graph features again dominate: device, address, payment, IP, household. Policy may limit promotion rather than suspend account.

**Refund abuse.** Customer may repeatedly claim: item not received, empty box, return fraud. Need avoid punishing legitimate customers with unlucky delivery history. Use: longitudinal behavior, delivery evidence, category, value, account tenure. Actions can include: extra verification, refund hold, manual review.

**Label sources.** Transaction fraud labels can come from: chargebacks, confirmed account takeover, investigation, issuer feedback, refund fraud decisions. Seller abuse labels from: customer complaints, counterfeit investigation, payout loss. Review abuse labels from: human moderation, graph investigation. Labels have different quality and delay. Provenance matters.

**Chargebacks are delayed.** Fraud purchase today may charge back weeks later. Recent allowed transaction with no chargeback is not necessarily negative yet. Need maturation window: $W_{\mathrm{cb}}$. Recent transactions are censored/pending. Same temporal principle as conversion/returns.

**Label censoring from declines.** This is one of the hardest fraud-ML problems. Suppose system declines a transaction. We never observe whether it would actually have resulted in fraud. Therefore: Y for declined transactions is missing. Not: fraud=1. Not: fraud=0. This is policy-induced label censorship.

**Selective labels.** Training data is generated primarily from allowed transactions. So: $P(x|\mathrm{observedLabel})$ differs from incoming traffic. The model becomes weak exactly in regions where previous policy declines heavily. This is a major feedback loop.

**Controlled exploration.** For borderline low-risk cases, sometimes allow/challenge rather than decline to obtain labels. But fraud exploration costs real money. So use extremely controlled exploration. Possibilities: randomized step-up authentication, small allow bucket below maximum-loss threshold, manual review. Never “randomly approve” dangerous high-value fraud just for data.

**Propensity logging.** If interventions are randomized or policy-stochastic, log: $\mu(a|x)$. Then causal/off-policy methods may correct some selection bias. But safety constraints and delayed labels make OPE difficult. Still better than opaque deterministic policy.

**Challenge as information-gathering action.** Step-up auth creates additional evidence: OTP success, 3DS challenge, document verification. Thus intervention itself changes knowledge state. The policy can be sequential. Instead of: classify once, choose: $a_1=\text{challenge}$ observe result z, then update: $P(\mathrm{Fraud}|x,z)$. This is more powerful than one-shot thresholding.

**Sequential decision system.** Conceptually:

```math
\mathrm{state}_0 \xrightarrow{\mathrm{challenge}} \mathrm{state}_1 \xrightarrow{\mathrm{policy}} \mathrm{allow}/\mathrm{decline}
```

Actions have: cost, information value, friction. This is similar to active diagnosis. A sophisticated system chooses verification only where its value exceeds friction.

**Value of information.** If risk is: 0.001, challenge probably unnecessary. If risk is: 0.99, decline directly. Challenge is most useful near decision boundary. Formally:

```math
\mathrm{VOI} = E[\min_a C(a|\mathrm{newInfo})] - \min_a E[C(a|\mathrm{currentInfo})]
```

with sign conventions adjusted. The conceptual point is uncertainty can justify information gathering.

**Manual review.** Humans are expensive and limited. Use only cases with high expected value of review. Review queue prioritization can optimize: expected loss avoided per reviewer minute. Not simply highest risk score. A USD 5 order with 90% fraud probability may be less important than a USD 20K order at 30%.

**Investigation priority.** Example score:

```math
\mathrm{Priority} = P(\mathrm{fraud}) \times \mathrm{Exposure} \times \mathrm{Actionability} / \mathrm{ReviewCost}
```

This is a decision allocation problem. Manual review itself is a scarce resource.

**Reviewer labels are not perfect.** Analysts can disagree. Track: reviewer quality, consensus, adjudication. Don't blindly treat every manual-review outcome as gold label. High-risk label pipelines need quality controls.

**Fraud base rate changes.** Holiday season may change: legitimate transaction volume, attack volume, categories. Calibration can drift even if ranking ability stable. Use rapid recalibration. Monitor by traffic slice. Do not retrain the entire model for every base-rate shift.

**Attackers adapt.** If fraudsters discover: new-account high-value order gets blocked, they may age accounts. If device reuse blocked: they rotate devices. This makes adversarial distribution shift fundamental. A fraud system must monitor feature behavior and novel clusters continuously.

**Feature degradation from adaptation.** A previously powerful feature may lose value. Track: feature importance over time, distribution shifts, conditional fraud rate. Do not freeze rule weights forever. Risk systems are nonstationary by design.

**Adversarial robustness through feature diversity.** Avoid relying on one easily manipulated signal. Use: identity, device, payment, graph, behavior, sequence, seller context. Attackers should need to simultaneously spoof many independent signals. Defense in depth applies to ML features too.

**Device fingerprinting caveat.** Device signals can be noisy due: shared devices, privacy controls, mobile resets. Treat probabilistically. One shared device should not automatically ban a household. Graph risk needs weighted evidence.

**IP-address caveat.** Corporate NAT, university Wi-Fi, mobile carriers can share IP across many legitimate users. High degree alone $\ne$ fraud. Use entity semantics and temporal patterns. This is why simple graph heuristics need calibration.

**Graph edge trust.** Edge types differ: same verified card stronger link than: same public IP. Assign weights/confidence. A graph risk score should not count all edges equally. This is analogous to graph recommendation edge semantics.

**Graph propagation danger.** If one false fraud label propagates strongly through graph: many legitimate accounts may get punished. Use bounded propagation. Keep graph features probabilistic rather than hard guilt-by-association. This is important ethically and technically.

**Explainability.** For a declined legitimate customer, internal reasoning should provide structured factors such as: new device, high velocity, payment mismatch, linked risky entity. Not necessarily expose full detection logic to users because attackers could exploit it. Need internal auditability without leaking defense specifics.

**Reason codes.** Policy outputs structured: decision, risk score, rule hits, model version, reason codes. This enables: customer support, debugging, regulatory review, model monitoring. Don't store only one opaque scalar.

**Feature freshness.** Velocity features may require <1s freshness. Account history: minutes. Graph embeddings: hours. Seller reputation: minutes/hours. Policy blocklist: near-immediate. Again, classify state by semantic freshness requirements.

**Online feature-store design.** Need low-latency bulk fetch for: account, device, payment, address. Avoid many serial RPCs. Pack critical risk features. Compute streaming counters close to serving. Fast-path risk model should not depend on dozens of unreliable remote services.

**Missing-feature semantics.** If velocity service unavailable: setting: $\mathrm{count}=0$ would make attacks appear safe. Represent missingness explicitly. For critical features: fallback conservatively or escalate. Never silently interpret infrastructure failure as benign behavior.

**Degraded mode.** Suppose graph service is down. Low-value trusted customer transaction may proceed with fallback model. High-value suspicious transaction may require challenge/hold. Define degraded semantics by risk tier. Risk platform itself must be highly available because fail-closed everywhere can destroy checkout conversion.

**Rules service failure.** Cache signed/validated rule bundle locally. Fast serving should not require synchronous control-plane dependency. Emergency updates propagate quickly, but last known rules remain available during control-plane outage. This improves reliability.

**Model service failure.** Maintain previous stable model locally or lightweight fallback. Do not simply: allow all. Do not simply: decline all. Fallback policy should be prevalidated.

**Hot entities.** One compromised IP/device can generate enormous event volume. Streaming counters for that entity become hot keys. Shard counters or use local partial aggregation: $C(\mathrm{entity})=\sum_k C_k(\mathrm{entity})$. But enforcement needs bounded staleness. Architecture may maintain local rate limiting before global aggregation.

**Rate limiting as hard control.** If one account performs: 1000 payment attempts/minute, do not ask ML to score all. Apply deterministic rate limit. This saves compute and reduces attack surface. ML is not a substitute for basic abuse throttling.

**Pre-model cheap guards.** Examples: malformed request, impossible payment state, rate limit, known banned entity. Filter before expensive model. This protects latency and cost under attack floods.

**Distributed-denial-of-wallet attack.** An attacker may intentionally trigger expensive graph/model escalation repeatedly. Need quotas and adaptive admission. Otherwise fraud defenses become a DoS vector. Monitor: escalation per principal/IP/device.

**Risk-model cascade.** Possible stages: Stage 0: hard rules / rate limit. Stage 1: cheap GBDT. Stage 2: neural/graph ensemble. Stage 3: external verification/manual review. Most traffic exits early. This is economical and resilient.

**Why GBDTs remain strong.** Fraud contains many structured tabular features: counts, time deltas, mismatches, risk summaries. Tree ensembles often provide excellent: latency, interpretability, nonlinear interactions. A deep model isn't automatically better. Strong interview answer chooses model based on feature/task structure.

**Neural models add value for sequences and embeddings.** Use deep models for: long behavioral sequences, text/listing embeddings, graph representations, device/product interactions. Potential ensemble:

```math
r = \mathrm{Calibrate}( w_1r_{\mathrm{GBDT}} + w_2r_{\mathrm{seq}} + w_3r_{\mathrm{graph}} )
```

But latency budget determines whether this runs synchronously or only for escalations.

**Ensemble disagreement.** If GBDT says: 0.01 and graph model: 0.95, that's valuable uncertainty signal. Could trigger: challenge/review. Monitor disagreement distribution. Sudden disagreement spike may indicate drift in one model/input pipeline.

**Model release.** Risk-model rollout should be conservative. Offline: PR-AUC, cost curve, calibration, segment metrics. Shadow: compute decisions without enforcing. Canary: small traffic or limited action severity. Then ramp. Because false declines have immediate customer cost.

**Shadow mode.** New model scores production events. Compare: risk distribution, would-be declines, segment impacts. For allowed transactions, eventual labels can compare. For currently declined cases, labels remain censored. Shadow cannot fully evaluate decision changes. This is important.

**Counterfactual difficulty.** Suppose candidate model would allow cases current model declines. We don't know their fraud outcomes. Historical replay cannot answer safely. This is selective-label problem again. Need: exploration, manual review, challenge outcomes, natural policy changes.

**Champion/challenger with bounded exposure.** For uncertain region: randomly assign a very small safe subset to challenger policy. Cap: transaction value, risk range, exposure dollars. This obtains causal evidence while bounding expected fraud loss. Experiment design must be risk-budgeted.

**Fraud experiment budget.** You can define maximum expected exploration loss: $`E[\mathrm{Loss}_{\mathrm{explore}}] \le B_{\mathrm{risk}}`$. This is stronger than assigning arbitrary 1% traffic. Explore by expected risk exposure, not just request count. A senior answer should mention this.

**Policy experiment versus model experiment.** New model can be evaluated with same policy thresholds. New policy thresholds can be evaluated with same model. Change one dimension at a time when possible. Otherwise attribution becomes difficult. This mirrors model/runtime isolation elsewhere.

**Threshold selection.** Plot: fraud dollars caught versus: false decline dollars/customers. Choose operating point based on cost. Not one globally optimal threshold. Could vary by: transaction value, customer tenure, payment recoverability. But overly complex segmentation can create calibration challenges.

**Challenge thresholds.** Example policy: $r<0.05\Rightarrow \mathrm{allow}$ $0.05\le r<0.3\Rightarrow \mathrm{stepUp}$

```math
0.3\le r<0.7\Rightarrow \mathrm{review}/\mathrm{hold}
```

$r\ge0.7\Rightarrow \mathrm{decline}$ Numbers purely illustrative. The important idea is multi-threshold action mapping.

**High-value low-probability transaction.** Suppose P(fraud)=0.05 but amount: USD 50,000. Expected fraud exposure: USD 2500. Challenge may be justified. Meanwhile a USD 5 transaction with 20% risk has USD 1 expected fraud loss. The policy must combine risk probability with stakes.

**Recoverability.** Some fraud losses can be reversed. Others irreversible. A digital gift card may have near-zero recovery after delivery. Physical shipment can perhaps be stopped before dispatch. Thus intervention depends on: time-to-irreversibility. This enables delayed decisions.

**Hold and re-score.** For risky physical order: accept checkout but hold fulfillment for 15 minutes. Collect more signals. Re-score before shipment. This can reduce false declines. Sequential intervention exploits operational slack.

**Risk changes through lifecycle.** Order risk: at checkout. At shipment: additional evidence. At refund request: more evidence. Risk system should support repeated scoring: $`r_t=P(\mathrm{fraud}|\mathrm{history}_{\le t})`$. Different actions become possible at each stage. This is more powerful than one immutable checkout verdict.

**Fraud as state machine.** Order/account can move: NORMAL → CHALLENGED → HELD → APPROVED or: → DECLINED. Seller: ACTIVE → RESTRICTED → PAYOUT_HOLD → SUSPENDED. Durable state transitions belong to policy runtime.

**Idempotency.** Risk/action systems must be retry-safe. A duplicate review event should not: double-decline, double-refund, duplicate payout hold. Use action IDs. This is standard distributed systems hygiene.

**Manual review capacity.** Suppose 2M decisions/s. Even: 0.01% manual review gives: 200 cases/s or: 17M/day. Impossible. Review rate must be extremely small and prioritized. Human review is for ambiguous, high-value cases—not a general fallback.

**Active learning.** Manual-review outcomes can be used strategically. Select cases with: high uncertainty, model disagreement, high economic impact. This improves label value. But review selection itself biases data; log it.

**Hard-negative mining for fraud.** Interesting negatives are legitimate transactions that look suspicious. Use: challenged then verified, reviewed then cleared. These help reduce false positives. Random legitimate transactions are often too easy.

**Hard-positive mining.** Missed fraud: chargeback despite low risk. Prioritize analysis. Cluster by: device, seller, behavior pattern. These failures often reveal new attack mode. Turn them into regression cases.

**Fraud pattern discovery.** Offline jobs cluster: recent chargebacks, seller suspensions, review rings. Search for: shared entities, novel sequences, feature anomalies. Then generate: new graph features, rules, training labels. Risk research loop should be continuous.

**Analyst tooling.** Investigators need graph visualization: accounts, devices, payments, addresses, orders. Also: timeline, reason codes, model scores. Human tools are part of the system. A great model without effective investigation UX can underperform operationally.

**Case management.** A coordinated fraud ring can involve 1000 events. Don't create 1000 independent cases. Cluster into one investigation. This improves analyst efficiency and label consistency.

**Entity-level interventions.** If seller/device is confirmed malicious: block entity globally. Do not keep evaluating each transaction independently. Fast distributed denylist can prevent repeated model compute. This also changes graph state.

**Model poisoning.** Attackers may deliberately create apparently legitimate behavior before fraud. If all recent activity is trusted training data, they can manipulate model distribution. Use matured outcomes, provenance, trust-weighted data. Do not overfit to very recent unverified success.

**Fraud label correction.** A chargeback may later be reversed. An initially suspicious review may be reinstated. Labels can change. Training dataset should support versioned/adjudicated labels. Don't freeze first operational outcome forever.

**Data leakage risk.** A model predicting chargeback cannot use features created after chargeback. Likewise seller risk cannot use future suspension state. Point-in-time correctness is essential. Risk features are particularly vulnerable because investigation outcomes often get backfilled into entity tables.

**Example leakage.** Historical order from January. Current feature: account_has_chargeback = 1 because chargeback happened in March. Training on January example with this feature reveals future. Need $\mathrm{Feature}(\mathrm{account},t_{\mathrm{order}})$. This is exactly the same temporal principle as search/ads but even more damaging.

**Graph leakage.** If graph snapshot contains fraud labels or edges added after decision time: offline graph model can look impossibly good. Use temporal graph cutoff. Graph version: $G(t_{\mathrm{decision}})$. No future investigation edges.

**Adversarial evaluation.** Don't only evaluate random validation split. Create attack-mechanism slices: ATO, card testing, reshipping, seller collusion, review rings, promo abuse. Also: novel entity, high-value, cross-border. Average PR-AUC can hide total failure on one attack.

**Temporal validation.** Train on: months 1–3. Validate on month 4. Random split leaks attack pattern distribution and duplicate entities. Fraud is temporal/adversarial. Forward validation is much more realistic.

**Entity leakage across splits.** If same fraud ring appears in train and test: model may memorize entities. For generalization evaluation, split by: time, entity cluster, attack campaign. This gives more realistic robustness estimate.

**Fraud score drift.** Monitor: score distribution, action rate, challenge rate, decline rate, fraud prevalence, calibration. A sudden decline-rate increase may be: real attack or: feature pipeline bug. Need raw signal monitoring.

**Feature canaries.** Synthetic account/device transactions with known expected feature values. Run continuously. If: velocity count, device age, graph risk is wrong, alert. Feature correctness can fail while service remains “up.”

**Rule canaries.** Known benign scenarios should not match emergency rule. Known prohibited pattern should. Run rule regression suite before deployment. Rule changes can create enormous immediate blast radius.

**Policy simulation.** Before changing thresholds/rules: replay historical decisions. Estimate: declines, challenges, fraud dollars, false positives. Due selective labels, results are incomplete for previously declined regions. Report coverage uncertainty explicitly. Do not pretend replay is causal.

**Incident: decline rate doubles, fraud labels unchanged.** Possible feature/policy bug. Check: rule deployment, missing feature defaults, score distribution. Do not assume sudden attack without evidence.

**Incident: chargebacks rise but model score distribution unchanged.** Attackers found blind spot. Look for: new entity patterns, graph clusters, sequence behavior. Existing features/model cannot distinguish. This is a model coverage issue.

**Incident: challenge rate spikes, latency also spikes.** Could be risk distribution shift. But expensive verification tier may saturate, increasing checkout latency. Need reserved capacity and rate control. Policy changes and infrastructure capacity interact.

**Incident: graph risk becomes high for many legitimate households.** Potential over-propagation through shared IP/device/address. Review edge weighting. Do not let graph contamination create mass false positives.

**Incident: seller risk spikes after category taxonomy migration.** Feature/schema bug. Seller category priors changed. Check model-feature version compatibility. Data-system changes can masquerade as fraud surge.

**Incident: review-removal rate increases after new model.** Need sample human audit. Could be improved detection. Could be excessive false positives. Automated enforcement metrics alone cannot tell. Maintain human-calibrated precision sample.

**Incident: model catches more fraud but false declines disproportionately affect new customers.** Cold-start issue. New users naturally lack trust history. Strengthen device/payment/context features and challenge path rather than blunt decline. Segment metrics by account age.

**Incident: fraud loss shifts from card payments to gift cards.** Adversary displacement. System successfully hardens one channel, attackers move. Monitor risk across products holistically. Don't declare victory based on one surface.

**Incident: one emergency rule blocks 5% of traffic.** Rule blast radius too large. Kill switch/rollback. Rules need staged rollout where possible. Even deterministic rules should have canary and impact estimate.

**Incident: fraud model unavailable.** Fallback to: rules + previous stable model. High-risk surfaces may tighten challenge thresholds. Avoid global shutdown. Predefine and test this degraded mode.

**Incident: feature store partially stale.** Expose feature age. Policy can become more conservative for high-value transactions. Do not silently score with stale velocity. Freshness is part of feature value.

**Multi-region considerations.** Fraud patterns and regulations differ by country. Keep: region-specific calibration/policies. But cross-region fraud networks matter. Global graph intelligence can surface shared devices/payment entities where legally permitted. Data residency/policy constraints may limit centralization. Architecture should support federated/regional summaries.

**Privacy and access control.** Risk systems handle highly sensitive: payment, identity, device data. Strict: access controls, retention, audit logs. Analysts should see only data necessary for investigation. Feature availability to unrelated ML systems should be restricted. Risk infrastructure is not a general-purpose user-data warehouse.

**Model governance.** For every decision log: model version, feature versions, rules, policy version, risk score, action, reason codes. Then customer-support or risk teams can reconstruct: why was this order challenged? This is essential for high-impact decisions.

**Release bundle.** Risk release is: feature schema, ruleset, model ensemble, calibration, threshold/action policy, graph feature version, fallback behavior. Not merely a checkpoint. Version the entire behavior-producing bundle.

**Release sequence.** Offline temporal validation. Attack-family slices. Calibration/cost curves. Historical policy simulation. Shadow. Human audit of disagreements. Small canary. Bounded-risk experiment. Progressive rollout. Monitor: fraud loss, false declines, friction, latency, review volume, segment calibration. This is the correct production discipline.

**Strong 5-minute Amazon-style answer.** A strong answer would sound like: “I would design the system as a sequential risk-decision platform rather than a binary fraud classifier. The synchronous path uses fresh account, device, payment, velocity and compact graph features to produce calibrated risk estimates, and a separate policy layer maps risk plus transaction value and intervention cost into allow, step-up authentication, hold, manual review or decline.” Then: “At marketplace scale, graph information is crucial because individual transactions can look normal while devices, addresses, bank accounts or sellers connect them to known fraud rings. I would compute expensive graph embeddings and cluster intelligence asynchronously, expose compact graph summaries to the millisecond path, and combine them with second-level streaming velocity features. Hard bans and emergency incident rules remain deterministic and versioned with owners and TTLs.” Then: “The hardest learning problem is selective labels. Allowed transactions eventually produce chargebacks or other outcomes, but declined transactions never reveal what would have happened. I therefore never treat declined traffic as fraudulent labels. For borderline bounded-risk regions I can use randomized challenges, manual review or carefully budgeted exploration, with propensity logging, to recover information without exposing the business to unbounded loss.” Then: “The policy itself should be cost-sensitive. A 5% fraud probability on a USD 50,000 irreversible transaction can justify verification while a 20% probability on a USD 5 order may not justify the same intervention. Challenges are particularly useful near the decision boundary because they produce additional evidence before the final decision.” Finally: “I would evaluate using PR-AUC, calibration, fraud-dollar recall, false-decline rate and customer friction, sliced by attack family, region and customer tenure. Temporal and graph-isolated validation are essential because random splits leak recurring fraud rings. Every decision is reproducible from a versioned bundle of features, graph state, rules, calibration and policy, and the system must remain safe under feature/model outages without defaulting to either ‘allow everything’ or ‘decline everything.’” What separates a senior answer A medium answer says: “Train a fraud classifier using transaction and user features, then decline if the score exceeds a threshold.”

A senior answer treats risk as a multi-action expected-cost decision problem; uses graph and streaming velocity information on separate timescales; recognizes that declined transactions create censored/selective labels; treats challenges as information-gathering interventions; allocates scarce human review by expected economic value rather than raw risk; uses PR-AUC, fraud-dollar recall and calibration instead of accuracy; prevents graph guilt-by-association through weighted evidence; gives emergency rules owners and TTLs; validates temporally and by entity clusters; and designs explicit degraded modes for model, graph, and feature failures. That is the Amazon marketplace-risk system-design level to target.

### Expert check: Mock 5 (marketplace risk)

**Thresholds scale with the stakes.** The mock's example ($p=0.05$ on USD 50,000) is one point of a general rule. With a cost of 15 for wrongly blocking a legitimate customer and a loss equal to the amount for approving a fraud, the intervention threshold $L_{FP}/(L_F+L_{FP})$ is 0.75 for a 5-unit purchase, 0.13 for 100, 0.0074 for 2,000 and 0.0003 for 50,000. One calibrated score therefore supports very different actions by amount, which is why calibration matters more than ranking quality at the decision boundary (Chapter 81; Chapter 141's Mock 15). The label-maturity and review-capacity arithmetic of Chapter 133's Integrated Mock 11 applies unchanged.

**Rubric: what fails the bar.** A candidate fails who uses one threshold for all amounts, labels declines as fraud, treats missing velocity features as zero, or builds training features with information from after the decision. A candidate passes who derives thresholds from costs, keeps a randomized holdout for selective labels, makes missingness explicit, and enforces point-in-time correctness.

## Mock 6: Design a Shared ML Platform for Search, Recommendations, Ads, Fraud, and Fulfillment

> **Interview prompt.** Design Amazon's shared ML platform for search, recommendations, ads, fraud, and fulfillment.

> **What this mock combines.** This mock consolidates the Amazon track at platform level: petabyte-scale training data, point-in-time feature generation, sparse and dense model training, distributed hyperparameter jobs, streaming/nearline learning, model/index deployment, shared online feature serving, tenant isolation and quotas, experiment lineage, cost attribution, workflow scheduling, regional deployment, rollback, monitoring, and the key organizational problem of giving hundreds of ML teams reusable infrastructure without forcing very different workloads—search ranking, recommenders, graph/risk models, and ETA models—into one inflexible abstraction.

Assume the interviewer asks: “Design a company-wide machine-learning platform used by hundreds of teams building search ranking, recommendations, ads, fraud detection, delivery prediction, forecasting, and other models. The platform should support petabyte-scale datasets, online and batch features, distributed training, sparse embeddings, streaming models, deployment, experimentation, observability, governance, and cost controls.” The weakest answer is:

**Build one generic training service and one model-serving service**

because the workloads are fundamentally different. A search ranker may require enormous impression datasets and ANN indexes. A recommender may contain multi-terabyte embedding tables. Fraud requires second-level features and graph state. Delivery models need temporal snapshots and operational forecasts. Some models are GBDTs; others are transformers. The correct principle is:

**standardize interfaces, metadata, lineage, and control planes—not every execution mechanism.**

The goal is not one universal ML implementation. The goal is a common platform with specialized execution backends.

**Start by defining the platform objective.** I would open with: “I would optimize the platform for reliable idea-to-production iteration while preserving reproducibility, temporal correctness, security, and cost visibility. I would standardize dataset, feature, experiment, model and deployment contracts, while allowing different training and serving backends for sparse recommendation models, dense neural models, trees, graph workloads and online models.” Conceptually:

**common control plane + specialized data/compute planes**

rather than:

**one framework forced onto every team.**

**Major workloads the architecture must support.** Search and ads need enormous impression datasets, retrieval indexes, point-in-time marketplace state and high-throughput ranking. Recommendations require huge sparse embedding tables and sequence models. Fraud needs streaming velocity features, graph intelligence and low-latency decisioning. Fulfillment needs forecasting, temporal operational state and distributional regression. Some workloads are: batch. Some: nearline. Some: streaming. Some: GPU-heavy. Some: CPU-heavy. Some: memory-heavy. The scheduler and artifact system must recognize those differences.

**High-level architecture.**

```text
                     ML Developer / Team
                             |
                             v
                     Experiment / Job API
                             |
                    +--------+--------+
                    |                 |
                    v                 v
              Dataset Registry   Feature Registry
                    |                 |
                    +--------+--------+
                             |
                             v
                       Workflow Engine
                             |
        +--------------------+--------------------+
        |                    |                    |
        v                    v                    v
  CPU/GBDT Training     GPU Dense Training   Sparse/Graph Training
        |                    |                    |
        +--------------------+--------------------+
                             |
                             v
                       Evaluation Layer
                             |
                             v
                       Model Registry
                             |
          +------------------+------------------+
          |                                     |
          v                                     v
    Online Serving                       Batch / ANN / Index
          |                                     |
          +------------------+------------------+
                             |
                             v
                      Production Telemetry
                             |
                             v
                 Drift / Quality / Cost / SLO
Alongside it runs the data plane:
Events / Catalog / Orders / Logistics / Risk
                    |
                    v
             Durable Data Lake
                    |
          +---------+---------+
          |                   |
          v                   v
   Batch Feature Jobs   Streaming Processing
          |                   |
          v                   v
 Historical Features     Online Features
          |
          v
 Point-in-Time Training Data
```

The two planes are connected through immutable metadata and versioning.

**Core resources should be first-class objects.** I would expose platform objects such as Dataset Feature TrainingRun ModelArtifact IndexArtifact EvaluationReport Deployment Experiment.
Every object receives: version, owner, lineage, permissions, status. This creates reproducibility across otherwise heterogeneous teams.

**Dataset manifests.** A training job should not say: “Read everything from this S3 prefix.” It should reference: $\mathrm{DatasetVersion}=v$. The manifest defines: source tables/event ranges, filters, label semantics, feature versions, time cutoffs, sampling strategy. This is essential because training data is part of the model. Model provenance becomes:

```math
M = \mathrm{Train}( \mathrm{CodeVersion}, \mathrm{DatasetVersion}, \mathrm{FeatureVersions}, \mathrm{Hyperparameters} )
```

**Point-in-time correctness must be a platform guarantee.** Across all Amazon mocks we repeatedly needed: $\mathrm{Feature}(\mathrm{entity},t_{\mathrm{decision}})$. The platform should therefore provide temporal joins as a primitive. For historical training impression at t: price, seller quality, inventory, fraud state, delivery forecast must reflect information available at t. Not current values. A shared platform is particularly valuable here because otherwise every team independently reimplements—and eventually gets wrong—temporal joins.

**Event-time availability versus occurrence time.** A sophisticated platform may distinguish: $t_{\mathrm{event}}$ from $t_{\mathrm{available}}$. Suppose warehouse scan occurred at 10:00 but arrived in data system at 10:05. A production model making a decision at 10:03 could not have known it. For exact training-serving reproduction, the feature should obey: $t_{\mathrm{available}}\le t_{\mathrm{decision}}$. This is stronger than ordinary event-time correctness. It's a major senior-level ML infrastructure point.

**Feature registry.** Each feature should include metadata:

```math
F= (\mathrm{name}, \mathrm{entity}, \mathrm{type}, \mathrm{transform}, \mathrm{source}, \mathrm{freshness}, \mathrm{temporalSemantics}, \mathrm{defaultPolicy}, \mathrm{owner}, \mathrm{version})
```

Example: feature: seller_cancel_rate_30d entity: seller source: order_outcomes window: 30 days freshness_slo: 15 minutes historical_semantics: as-of decision time version: 8 That definition should feed both training and serving pipelines where practical.

**Online and offline feature consistency.** A dangerous architecture has: Python feature logic in training and: Java feature logic in serving. They drift. Better approaches include shared declarative transformations, generated serving code, or continuous parity tests. Require:

```math
F_{\mathrm{offline}}(x,t) \approx F_{\mathrm{online}}(x,t)
```

For deterministic transformations, this should be nearly exact.

**Feature freshness is part of the contract.** Fraud velocity count: seconds. Inventory: seconds. Seller quality: minutes. Long-term user embedding: hours. Catalog taxonomy: days. A common feature platform should not imply all features need the same storage or consistency. Expose freshness classes. Otherwise either cost explodes or quality becomes stale.

**Streaming feature pipeline.** Real-time path:

```text
Event
  |
  v
Durable Log
  |
  v
Stateful Stream Processor
  |
  v
Online State Store
  |
  v
Model Serving
```

Important semantics: ordering, deduplication, late events, window state, checkpoint/recovery. The feature store should not be the source of truth; the durable event log should allow rebuilding derived state.

**Backfills.** A new feature often needs months of historical values. Platform workflow: define feature, validate transform, launch backfill, measure coverage, start online materialization, compare online/offline parity, promote. Do not expose partially backfilled features as production-ready. A feature could carry state such as:

```math
\mathrm{DRAFT} \rightarrow \mathrm{BACKFILLING} \rightarrow \mathrm{VALIDATING} \rightarrow \mathrm{READY}
```

**Data validation.** Before training, validate: schema, range, null rate, cardinality, volume, distribution. If today's purchase event volume suddenly drops 60%: do not train silently. Data quality gates should stop downstream jobs. Because at large scale, bad data can corrupt multiple models before anyone sees a user-facing metric.

**Shared data infrastructure increases blast radius.** A broken order-event producer could affect: search, recommendation, ads, fraud, forecasting. Therefore ingestion should support: schema compatibility, quarantine, producer-level health, downstream dependency analysis. Centralization improves reuse but magnifies failure domains. The platform must compensate with stronger validation.

**Dependency graph.** If: feature $F_{32}$ depends on: event source $E_7$, and models:

$M_1,M_4,M_9$ consume $F_{32}$, the platform should immediately identify that blast radius. Maintain DAG:

```math
\mathrm{DataSource} \rightarrow \mathrm{Feature} \rightarrow \mathrm{Dataset} \rightarrow \mathrm{Model} \rightarrow \mathrm{Deployment}
```

This is invaluable for incident response.

**Training backends should be specialized.** I would not expose only: train(model.py). Instead the platform schedules into specialized execution pools. CPU/tabular workloads: GBDT, preprocessing. Dense GPU: transformers, rankers. Sparse recommendation: distributed embeddings. Graph: sampling + feature serving + GPU. Forecasting: CPU/GPU depending model. Common job API sits above them.

**Job specification.** A training job could declare: model code, dataset version, hardware class, distributed strategy, checkpoint interval, resource budget, priority. For example: training_backend: sparse_recommender gpu_type: H100 gpus: 256 embedding_memory: 8 TB dataset: search_impressions:v131 checkpoint_interval: 30m max_cost:... The control plane translates to backend-specific scheduler configuration.

**Dense distributed training.** For transformer/ranker: data parallelism, tensor/model parallelism where necessary, FSDP/ZeRO-like sharding. The platform provides: gang scheduling, failure recovery, checkpointing, network topology awareness. Do not make every ML engineer manually construct distributed launch scripts.

**Sparse recommendation training is different.** Multi-terabyte embedding tables cannot simply replicate on every GPU. Use: table-wise, row-wise, column-wise sharding. A batch performs sparse ID exchange: $\mathrm{IDs}\rightarrow \mathrm{EmbeddingShards}$ then embeddings return to compute workers. This produces heavy all-to-all traffic. The scheduler should consider embedding topology and network bandwidth.

**Sparse and dense resources may need separate placement.** Suppose GPU dense model lives on workers:

$G_1,\ldots,G_n$. Embedding servers are: $E_1,\ldots,E_m$. Performance depends on:

network topology, shard placement, hot rows. A platform unaware of sparse memory locality can waste expensive GPUs waiting on network. Recommendation infrastructure needs topology-aware scheduling.

**Hot embedding rows.** Popular products or categories may dominate lookups. Platform could support: GPU cache, host cache, replicated hot rows. But cache coherence depends on update cadence. Embedding backend should expose hit-rate and stale-update metrics. This is a specialized service, not generic object storage.

**Graph-training backend.** GNN workloads need: graph snapshot, neighbor sampler, node feature service, GPU trainer. Pipeline:

```math
\mathrm{Seeds} \rightarrow \mathrm{NeighborSampling} \rightarrow \mathrm{FeatureFetch} \rightarrow \mathrm{GPU}
```

Often the bottleneck is not GPU FLOPs. It's: sampling, network, feature lookup. The platform should schedule sampler and trainer together and expose sampler throughput.

**GPU utilization is insufficient as a training-health metric.** A recommender at 30% GPU utilization may be embedding-bound. A GNN may be sampler-bound. A transformer may be communication-bound. Therefore training observability should expose stage-specific throughput rather than generic accelerator utilization alone. Useful metrics: examples/s, tokens/s, embedding lookups/s, sampler nodes/s, network bytes, checkpoint time.

**Hyperparameter optimization.** Hundreds of teams may launch sweeps. Naïve grid search wastes huge compute. Platform should support: random search, Bayesian optimization, successive halving/ASHA, early stopping. Experiment scheduler can terminate unpromising runs. Cost attribution is essential because automatic sweeps can otherwise consume enormous capacity.

**Trial reuse.** If several hyperparameter trials share preprocessing: don't recompute dataset transformations separately. Materialize common feature/dataset artifacts once. Likewise model warm-start where scientifically valid. The platform should optimize workflow DAG, not treat every trial as isolated shell script.

**Workflow engine.** Typical pipeline:

```text
Validate Data
    |
Build Dataset
    |
Train Model
    |
Offline Eval
    |
Bias/Slice Eval
    |
Package Artifact
    |
Shadow
    |
Canary
    |
A/B Experiment
```

Every stage should be: idempotent, retriable, versioned. A workflow failure should resume from valid artifact rather than recompute everything.

**Checkpointing.** Large jobs are expected to encounter failures. Checkpoint includes: model weights, optimizer state, training step, data cursor, random state, embedding state/shard manifests. For huge distributed models, checkpoint itself can be TBs. Need asynchronous and sharded checkpointing.

**Atomic checkpoint manifests.** Workers write shards. Only after all required pieces are durable: publish manifest: $\mathrm{CheckpointVersion}=v$. Never expose partially written checkpoint as valid. This is the same atomic-manifest principle from frontier-model training.

**Checkpoint storms.** If thousands of jobs checkpoint at exactly every hour: storage/network spike. Platform can jitter checkpoint times. Large jobs may stage: GPU→host/NVMe→object store. Control-plane scheduler should consider checkpoint bandwidth as a cluster resource.

**Failure recovery.** Node failure should not require manual intervention for routine jobs. Depending backend: restart worker group, restore checkpoint, reconstruct stream state. For distributed collectives, gang restart can be simpler than partial repair. The platform should automate expected failure handling.

**Model registry.** A model artifact should include: weights, code/runtime requirements, feature schema, dataset lineage, evaluation report, calibration, dependencies. For retrieval model also include compatibility with: embedding version, ANN index version. For ETA model: route graph/calibration versions. For fraud: rules/policy may be separate but linked.

**Release bundle rather than checkpoint.** Production behavior is often:

```math
R= ( \mathrm{Model}, \mathrm{Features}, \mathrm{Index}, \mathrm{Calibrator}, \mathrm{Policy}, \mathrm{Runtime} )
```

The deployment system should version the behavior-producing bundle. This prevents: model v2 accidentally using: index v1 or: feature v3. Compatibility checks happen before deployment.

**ANN/index artifacts.** Search and recommendation models produce: query/item encoders, product/item vectors, ANN index. The index is a first-class deployment artifact. Build process: generate embeddings, validate counts/norms, construct index, benchmark recall/latency, publish manifest. Do not hide it as “some cache.”

**Dual-index migration.** For new embedding model: build new index in parallel. Shadow queries. Compare: Recall@K, candidate overlap, latency. Then gradually switch. Keep prior index for rollback. The platform should provide this workflow natively because many teams need it.

**Batch scoring.** Some models do not need online serving. Examples: daily seller-risk score, item embeddings, demand forecasts. Platform should support large distributed batch inference. Same model registry artifact can have: online serving target and: batch inference target. But runtime requirements differ.

**Online serving platform.** A generic online serving layer can standardize: deployment, autoscaling, routing, health, versioning, logging. But it should support multiple backend classes: CPU trees, CPU neural, GPU ranking, embedding lookup, specialized ANN. Don't force every model through same process shape.

**Serving contract.** A deployment declares: input schema, output schema, resource profile, latency SLO, fallback policy, max batch size. Example p99<30ms. Autoscaler needs more than QPS. For ranking model, load may scale with $\mathrm{requests}\times \mathrm{candidates}$. For LLM-like model: tokens. For ANN: query fanout. Resource metric should match compute driver.

**Dynamic batching.** GPU ranking services benefit from microbatching. But waiting too long increases latency. Optimize: goodput under deadline. Serving runtime can use: deadline-aware dynamic batching. A common platform primitive, with model-specific scheduler.

**Feature hydration integration.** Many ranking services are feature-bound. Serving platform should integrate bulk feature retrieval, deadline propagation and caching. Model latency:

```math
T_{\mathrm{total}} = T_{\mathrm{features}} + T_{\mathrm{model}} + T_{\mathrm{postprocess}}
```

Optimizing only model compute is incomplete.

**Fallback behavior is part of deployment.** Examples: search heavy ranker unavailable → use pre-ranker. recommendation model unavailable → cached candidates/popularity fallback. fraud model unavailable → previous model + rules. ETA model unavailable → conservative cached estimate. Fallback is workload-specific. Platform should require teams to declare/test one.

**Regional deployments.** Many models need low-latency regional serving. The deployment control plane pushes artifacts to: US, EU, APAC or relevant regions. But data residency may limit: features, training artifacts. Model artifact might be global while feature stores are regional. Architecture needs policy-aware deployment.

**Prewarming.** A huge model or ANN index can take minutes to load. Don't shift traffic immediately after container starts. Lifecycle: download, verify checksum, load, warm caches, health check, then advertise ready. This avoids cold-start latency spikes.

**Model rollback.** Keep previous compatible release warm or easily loadable. Rollback should be: control-plane route change, not retraining. If index + model coupled: rollback bundle atomically. This is why deployment manifests matter.

**Canary.** Roll out to: 0.1% or a constrained region/shard. Monitor: errors, latency, score distributions, feature missingness, business sentinels. Then A/B. Canary tests operational health. A/B tests product effect. Do not confuse them.

**Shadow serving.** Run new model on production requests without affecting users. Useful for: latency, feature compatibility, score differences, load. But cannot reveal causal user behavior. Platform should make shadow easy because it catches many failures cheaply.

**Offline evaluation framework.** Standard framework should support: classification, ranking, regression, probabilistic forecasts, cost metrics. But each team defines domain-specific metrics. Examples: search NDCG. ads calibration. fraud PR-AUC. ETA quantile coverage. The platform provides metric execution and slice infrastructure, not one universal metric.

**Slice evaluation.** Every model should be evaluated across relevant slices: region, device, category, new/returning users, product age, seller age, traffic tier. Average improvement can hide serious regressions. The platform should let teams register mandatory slices.

**Sentinel evaluation.** Maintain small deterministic/high-value test set. Search: exact SKU queries. Fraud: known attack patterns. ETA: known edge-case routes/cutoffs. Recommendation: compatibility constraints. These run on every artifact before expensive evaluation. Fast failure detection saves compute.

**Model comparison.** Promotion pipeline compares: candidate versus: current production champion. Use non-inferiority thresholds for critical metrics. Example: candidate cannot degrade: ReturnRate by more than $\delta$. This is stronger than checking a candidate in isolation.

**Experiment integration.** Deployment should connect directly to experimentation platform. A/B arm references exact: ReleaseBundleID. This ensures analyst knows precisely what ran. Traffic assignments and model versions become part of lineage. No manually maintained spreadsheet of “which model was treatment.”

**Continual learning.** Some models update frequently. Platform supports: event-triggered or scheduled retraining, incremental checkpoints, recent + replay data. But training and publication remain distinct. A continuously trained model is not continuously trusted. Promotion gates still apply.

**Fast and slow parameters.** For recommendation/ads: embeddings/calibration may refresh frequently. Backbone less often. Platform should support partial artifacts. For example:

```math
R_t=(\mathrm{Backbone}_{42},\mathrm{Embeddings}_{198},\mathrm{Calibrator}_{77})
```

Compatibility rules prevent arbitrary mixtures. This improves freshness without deploying entire model continuously.

**Streaming model updates.** For truly online updates, keep blast radius bounded. Examples: incremental counters, calibrators, limited embedding rows. Global deep network updates should generally pass stronger validation. The platform can support online learners but should not make them default.

**Cost attribution.** A shared platform needs to answer: Which team/model consumes: GPU hours, CPU hours, storage, feature QPS, network, online replicas? Without cost attribution, shared systems invite unbounded consumption. Tag every job/deployment with: team, project, model, experiment.

**Cost per model release.** For a model, track: training cost, feature generation, index build, online serving, storage. Then teams can reason about:

```math
\frac{\Delta \mathrm{ProductValue}}{\Delta \mathrm{Cost}}
```

A 0.01% lift that requires 10× serving cost may be inferior to another improvement. At Amazon scale, efficiency is part of system design.

**Quotas.** Use quotas for: GPU hours, concurrent jobs, online QPS, feature-store bandwidth, storage. But static quotas can waste resources. Combine guaranteed reservations with burst capacity. High-priority production incident jobs can preempt low-priority sweeps.

**Scheduler priorities.** Possible classes: production/recovery, launch-critical, interactive experimentation, batch training, sweeps. Frontier/high-cost jobs may use reservations. Backfill/sweeps use spare capacity. Scheduler should optimize overall useful work, not just cluster utilization.

**Backfilling can starve training if unmanaged.** A new feature backfill over petabytes may saturate: storage, network, CPU. Separate resource pools or apply IO quotas. Compute scheduler alone is insufficient. Data-plane bandwidth is a resource.

**Topology-aware scheduling.** Large GPU jobs prefer workers under high-bandwidth fabric. Sparse models may care about embedding-server proximity. Graph jobs may need local graph shards. The scheduler should accept placement constraints/hints. Random node assignment can destroy throughput.

**Heterogeneous hardware.** Platform may offer: CPU, GPU, Trainium-like accelerators, high-memory nodes, NVMe-heavy nodes. Job declares capabilities, not specific host names. Backend compiler/runtime determines compatible hardware. This improves scheduling flexibility.

**Compilation caching.** Repeated training/inference with same graph shapes can reuse compilation artifacts. Useful for accelerator stacks. Cache key includes: model code, shape/config, compiler/runtime version, hardware target. This reduces iteration latency.

**Reproducibility.** A training run should reconstruct: code commit, container image, dataset version, feature versions, seed, hardware/runtime, hyperparameters. Perfect bitwise reproducibility may not be guaranteed under distributed nondeterminism. But semantic reproducibility should be high enough to investigate. Do not promise impossible deterministic equivalence casually.

**Notebook-to-production gap.** Researchers prototype interactively. Production needs declarative jobs. Platform should make transition easy: same dataset API, same feature definitions, same model packaging. Avoid forcing complete rewrite between experimentation and production. This dramatically improves productivity.

**Interactive compute.** Provide small interactive CPU/GPU sessions with quotas. They access registered datasets/features. But do not let notebooks become production pipelines. Production runs go through versioned workflow system. This preserves lineage and reliability.

**Secrets management.** Training/serving jobs may need access to restricted data. Never bake secrets into code or images. Use identity-based short-lived credentials. Dataset access is authorized by job identity. Audit access. ML platform is a major security boundary.

**Data access control.** Search team may access product events. Fraud team may access sensitive payment/device features. Not every team should access everything. Dataset/feature registry enforces: ACL, purpose, region. The feature being technically reusable doesn't imply policy permission.

**Tenant isolation.** Hundreds of teams share compute and serving. One runaway job shouldn't: exhaust cluster, saturate feature store, damage production latency. Use: resource quotas, namespaces, priority isolation, rate limits. Online production workloads should have stronger guarantees than experimentation.

**Multi-tenant feature-store protection.** One new model can accidentally multiply feature QPS 100×. Feature service should enforce per-client budgets. Release load test estimates expected QPS before traffic ramp. Reject dangerous deployment if capacity insufficient. This prevents shared-platform incidents.

**Capacity replay.** Take production request traces. Run candidate model stack against them. Estimate: feature QPS, model compute, candidate counts, memory, latency. This is extremely valuable before launch. It catches hidden amplification.

**Observability hierarchy.** Need four categories: infrastructure health, data/feature health, model behavior, business outcomes. For example: CPU healthy does not mean feature values correct. AUC stable does not mean conversion stable. Business metric stable does not guarantee latency SLO. The dashboard should connect all layers through release IDs.

**Infrastructure metrics.** Examples: QPS, p50/p99 latency, CPU/GPU utilization, memory, network, error rate, queue depth, checkpoint time. These tell you whether the service runs. Not whether it is correct.

**Data/feature metrics.** Track: missingness, freshness, distribution, coverage, schema version, online/offline parity. A large fraction of ML incidents occur here. Feature health should be visible alongside model health.

**Model metrics.** Track: score distribution, calibration, embedding norm, candidate overlap, prediction entropy, OOD indicators. Compare with previous release. Sudden behavior change can trigger automatic canary halt.

**Business metrics.** Search: purchase/return. Ads: revenue/ROAS. Fraud: fraud loss/false declines. ETA: on-time rate/slack. Recommendation: incremental purchase. These are usually delayed. Hence model release monitoring needs both fast proxies and mature outcomes.

**Traceability.** For one prediction request, ideally retrieve: release bundle, feature versions, input feature ages, model output, decision policy. This enables debugging: why did this seller get flagged? why was this product ranked? The exact raw inputs may be access-controlled, but lineage should exist.

**Model drift.** Different forms: input drift, label drift, calibration drift, concept drift. Do not automatically retrain on any drift. Some drift reflects expected seasonality. Use model-performance and business metrics to decide. Retraining is an intervention, not a reflex.

**Label availability delay.** Fraud labels: weeks. Returns: weeks. Retention: days. ETA: days. The monitoring platform should know label maturation. A model deployed today cannot be declared “accurate on return prediction” tomorrow if return window is 30 days. Maturity metadata should be native.

**Data lineage for incident rollback.** Suppose event source corrupted from: 14:00–16:00. The dependency DAG should identify: features built from interval, training runs consuming them, models deployed from those runs. Then mark artifacts contaminated. Without lineage, incident response becomes manual archaeology.

**Model artifact immutability.** Never overwrite: production_model.pkl. Publish: model:v127. References can move: production -> v127. Artifacts themselves remain immutable. This is foundational for rollback and auditability.

**Garbage collection.** Immutable artifacts accumulate. Registry knows: which models deployed, which experiments reference old versions, retention requirements. Unused artifacts eventually expire. But do not delete artifacts required for audit/reproducibility. Storage lifecycle policy should be metadata-driven.

**Feature deprecation.** If no production or candidate model references feature: deprecate. Feature registry dependency graph identifies safe deletion. This reduces streaming cost and complexity. Otherwise shared feature platform accumulates thousands of zombie features.

**Schema compatibility.** Model expects feature: price_ratio:v3 float. Feature service starts returning string or v4 semantics. Prevent at compile/deploy time. Release bundle declares exact feature contract. Serving fails deployment—not user traffic—on incompatibility.

**Model testing.** Unit tests: transformations. Integration tests: dataset + feature. Numerical tests: known inputs/outputs. Load tests: throughput/latency. Shadow tests: real traffic. A model artifact shouldn't go directly from training completion to production.

**Search-specific platform support.** Search teams need: query logs, point-in-time catalog/offer features, lexical-index builds, dense embedding/index builds, ranking datasets, query-level evaluation. The generic platform should expose index artifacts and search-eval plugins. Do not force ANN/index operations into generic online model API.

**Recommendation-specific support.** Recommendation teams need: huge sparse embeddings, session sequences, co-occurrence computation, ANN, continuous candidate freshness. Platform should offer specialized embedding infrastructure and sequence-dataset tools. Shared feature/model registry still applies.

**Ads-specific support.** Ads teams need: auction logs, bid/pacing state, calibration, delayed conversion joins, financial reconciliation. Platform can standardize: prediction training/evaluation, but auction/billing remain domain services. Do not centralize business logic into ML platform.

**Fraud-specific support.** Fraud needs: temporal graph snapshots, streaming velocity, selective-label tracking, manual-review labels, risk-cost evaluation. The platform may provide graph backend and policy simulation. But risk enforcement remains domain-owned. Again: common infrastructure, specialized domain policy.

**Fulfillment-specific support.** ETA/forecasting teams need: time-series datasets, weather forecast vintages, route graph versions, quantile evaluation, simulation integration. A universal classification pipeline would be inappropriate. Metric framework should support probabilistic regression and time-series backtesting.

**The anti-pattern: one universal FeatureStore.get().** If every feature access goes through one generic remote API: high-QPS rankers suffer. Some features should be: attached during retrieval, compiled into local memory, served from dedicated embedding systems. The logical feature registry can be unified. Physical access paths should be optimized. This is a key platform-design distinction:

```math
\text{logical standardization} \neq \text{physical homogenization}.
```

**The anti-pattern: one universal model server.** A 2ms GBDT, a 100GB ranking network and an ANN index have radically different runtime needs. Standardize: deployment API, routing, health, telemetry. Not necessarily: process architecture. Specialized serving engines sit behind one control plane.

**The anti-pattern: platform abstracts away too much.** If teams cannot access: sharding, batch size, index parameters, feature locality, the platform becomes restrictive. Expose safe advanced configuration. Good platform provides: high-level defaults and: escape hatches. But escape hatches remain observable/governed.

**The anti-pattern: every team builds custom infra.** Opposite extreme creates: duplicate pipelines, inconsistent lineage, security risk, high operational burden. Platform should centralize repeated mechanisms: identity, artifact management, workflow, feature lineage, deployment, monitoring. Domain teams own task-specific logic.

**Platform API stability.** Hundreds of teams depend on APIs. Backward compatibility matters. Version feature/dataset/model APIs. Deprecations require migration windows. A platform team should behave like infrastructure product team. Developer experience is part of system reliability.

**Self-service versus governance.** Teams should be able to: create feature, launch training, deploy canary without platform-team ticket. But high-risk actions need gates. For example: production deployment to fraud or financial systems may require stronger approval. Automate policy checks where possible.

**Metadata-first debugging.** Suppose model quality drops after deployment. The platform can answer: What changed? dataset? feature version? runtime? model weights? index? This is only possible if metadata/lineage is rigorous. Without it, “ML debugging” becomes guesswork.

**Failure: every model using one feature regresses.** Likely feature source/definition incident. Dependency graph localizes. Rollback feature version or quarantine source. Do not separately roll back 50 models without understanding shared cause.

**Failure: training job GPUs sit idle.** Inspect backend-specific bottlenecks: data loader, embedding all-to-all, graph sampler, checkpoint IO. Generic GPU-utilization alert isn't enough. Training platform should expose pipeline stage profiles.

**Failure: feature backfill overloads production storage.** Resource isolation failure. Offline workflows need IO quotas. Production feature serving gets reserved capacity. Background jobs should yield. Compute priority alone won't solve storage saturation.

**Failure: new ranker launch overloads feature store.** Capacity estimation missed multiplicative candidate fanout. Stop ramp. Use capacity replay. Pack/cache features. Potentially redesign model. A model that cannot be served within shared resource envelope is not production-ready.

**Failure: model works in shadow but canary errors.** Could be side-effect path not exercised by shadow. For example: auction policy, state update. Shadow only scores. Canary exercises full integration. This is why both are needed.

**Failure: ANN deployment uses old product embeddings.** Bundle compatibility bug. Index manifest should include embedding-model hash. Serving should refuse incompatible pair. Don't rely on humans remembering.

**Failure: online scores differ from offline by 20%.** Training-serving feature skew. Use parity service to compare sampled production features with offline reconstruction. Investigate: timestamp, normalization, missing defaults, versions. This should be a standard platform workflow.

**Failure: rollback restores model but quality still bad.** Maybe: feature version, index, calibrator not rolled back. This proves why production unit must be release bundle, not checkpoint. Rollback bundle atomically.

**Failure: model deploy takes 30 minutes and causes cold latency.** Large artifact/index. Need prewarming and readiness gate. Traffic should shift only after fully loaded. Deployment controller tracks warm capacity.

**Failure: multi-region predictions differ unexpectedly.** Check: feature replication, model version, region-specific calibration, runtime version. Release manifest and regional configuration diff should make this obvious.

**Failure: label metric appears excellent immediately after deployment.** Maybe label window has not matured. Monitoring framework should prevent misleading evaluation. Every delayed metric carries maturity status.

**Failure: training cost grows 10× over six months.** Possible: larger datasets, unused features, inefficient sweeps, duplicate preprocessing. Cost attribution should identify driver. Platform should provide optimization suggestions where possible. Cost regressions are platform quality issues too.

**Failure: low-priority sweep blocks launch-critical training.** Scheduler priority/reservation bug. Use service classes. Large shared ML platforms need explicit resource governance. FIFO is not sufficient.

**Failure: a team accidentally reads sensitive risk features.** Access-control failure. Feature registry should enforce product/team policies at read time. Security must not depend on documentation. All access auditable.

**Failure: event-source bug silently corrupts three days of training.** Data-quality/lineage failure. Mark affected datasets/models contaminated. Stop deployment. Rebuild from clean interval. Automated dependency graph can identify exact affected artifacts.

**Failure: continuous-training system keeps redeploying bad checkpoints.** Separate trainer from publisher. Training can continue producing candidates. Publisher requires health/evaluation gates. On incident: freeze promotion, rollback serving, possibly reset training base. Continual learning without release control is unsafe.

**Capacity planning.** For each service estimate:

```math
\mathrm{Capacity} = \mathrm{QPS} \times \mathrm{CostPerRequest} \times \mathrm{ReplicationFactor} / \mathrm{TargetUtilization}
```

But use workload-specific cost. Ranker: candidates/request × FLOPs/candidate. Embedding service: IDs/request × bytes/vector. ANN: queries × probes. Feature store: multi-get bytes. This avoids misleading “requests per second” abstraction.

**Training capacity planning.** For job:

```math
\mathrm{Time} \approx \frac{\mathrm{TotalWork}} {N_{\mathrm{workers}}\times \mathrm{SustainedThroughput}}
```

But account for: data IO, communication, checkpoint overhead. Scaling efficiency falls. Benchmark at multiple cluster sizes. Scheduler could expose predicted time/cost curve. Then user chooses: faster expensive or: slower cheaper.

**Platform objective.** Do not optimize merely: GPU utilization. An idle GPU could be acceptable if it reduces researcher waiting time. Better global objectives: time from code→reliable experiment, successful training jobs/day, production incidents, cost per shipped improvement. Platform itself should have product metrics.

**Developer productivity metrics.** Potential: time to first training run, median queue delay, experiment reproduction rate, deployment lead time, failure recovery rate. Infrastructure quality affects ML productivity directly. At large organization, shaving hours from common workflow can be enormous leverage.

**Golden paths.** Offer templates for common workloads: tabular binary classifier, ranking model, sparse recommender, forecast model. Each sets sensible defaults: logging, checkpointing, evaluation, deployment. Advanced teams can customize. This balances self-service and safety.

**Reusable components.** Examples: point-in-time join engine, distributed embedding backend, ANN build pipeline, calibration library, A/B integration, feature parity checker. These are higher-value shared abstractions than trying to share one neural architecture.

**Platform evolution.** New workloads will appear. Keep contracts composable. A future foundation model may need: massive distributed training. The existing registry/workflow/security/deployment control plane can remain useful even if execution backend is new. That is a sign of good platform architecture. Strong 5-minute Amazon-style answer A strong answer would sound like: “I would design the platform as a common control plane over several specialized ML execution planes. The common layer owns dataset and feature versioning, point-in-time correctness, workflow orchestration, model and index registries, lineage, access control, evaluation, deployment and cost attribution. Training backends are specialized for CPU/tabular models, dense GPU models, multi-terabyte sparse recommenders and graph workloads rather than forcing all teams through one distributed-training mechanism.” Then: “The data platform uses immutable event sources and dataset manifests. Historical training joins retrieve features as they were actually available at the decision time, while streaming processors maintain second-level online state. Feature definitions carry temporal semantics, freshness SLOs, versions and permissions, and the platform continuously validates offline/online parity. Because shared features create large blast radius, every source-feature-dataset-model dependency is tracked.” Then: “A production artifact is a release bundle rather than a checkpoint. Search or recommendation releases may combine a model, embedding encoder, ANN index, feature schema and calibrator; fulfillment releases may include route-graph and promise-policy versions. The deployment control plane handles prewarming, shadowing, canaries, A/B assignment and atomic rollback of the compatible bundle.” Then: “I would expose specialized serving engines behind a common deployment API: CPU trees, GPU rankers, ANN indexes and embedding services have very different batching, memory and scaling behavior. Capacity planning is based on the real resource driver—for example candidates per request, embedding bytes or ANN probes—not just QPS. Feature and serving quotas protect production from one team's runaway model or backfill.”

Finally: “The main organizational design principle is logical standardization without physical homogenization. Teams get self-service golden paths and consistent lineage, security and observability, but they retain specialized execution mechanisms for their workloads. The platform is successful if it reduces time from idea to reproducible production result while lowering incidents and cost, not simply if GPU utilization is high.” What separates a senior answer A medium answer says: “Use a feature store, training cluster, model registry, and Kubernetes serving.” A senior answer makes point-in-time correctness and data availability semantics platform-level guarantees; separates sparse embedding, graph, tabular and dense training backends; treats indexes and feature schemas as first-class release artifacts; understands that logical feature reuse does not imply one physical online access path; designs capacity and quotas around workload-specific resource drivers; integrates lineage with incident blast-radius analysis; distinguishes training from publication in continual-learning systems; and optimizes the platform for reproducible iteration and production reliability rather than generic cluster utilization.

### Expert check: Mock 6 (shared ML platform)

**Parity checks must be stratified.** The mock's migration and promotion checks compare candidate and production outputs. How the comparisons are sampled decides what they can find. Suppose a bug changes 10% of the outputs in one segment holding 0.1% of traffic. Twenty thousand uniformly sampled comparisons contain about two affected requests and miss the bug with probability 0.14. Five hundred comparisons drawn from that segment contain about fifty. Zero mismatches in $n$ comparisons bound a segment's mismatch rate below about $3/n$, so parity is claimed per segment, with a sample allocated to every segment (Chapter 99, "How much shadow traffic proves parity").

**Rubric: what fails the bar.** A candidate fails who builds one pipeline for every team's problem shape, lets teams bypass lineage and evaluation, schedules first-in-first-out, or migrates on aggregate parity. A candidate passes who provides shared primitives with domain-specific evaluation, enforces governance by default, schedules by priority with reservations, and proves parity per segment before cutover.

### Follow-up on a product with stale offer prices

A product has two sellers. Seller A offers faster delivery, while seller B has a lower price. The product stays in the retrieval index when seller B's stock goes to zero. A cached offer still shows B as eligible. Fetch fresh availability or enforce a documented validity window before displaying a commitment to buy or a promised delivery. Keep product-level recall separate from offer-level eligibility. To catch the bug, replay a stock change between retrieval and final offer selection, then compare the API's answer with an authoritative availability fixture.

Measure candidate survival at each stage using the previous stage's survivors as the denominator. If the probabilities of surviving four consecutive stages are $r_1,r_2,r_3,r_4$ conditional on reaching each stage, total survival is $r_1r_2r_3r_4$ by the chain rule. If each rate came from a separate evaluation of the full candidate set, the product needs a separate dependence assumption. A seller can fail several stages for the same underlying reason.

## Additional Top-Company System-Design Maps

The five detailed tracks cover the broadest interview archetypes, but strong candidates should also be able to map the same system-design grammar onto other major ML organizations. The emphasis below is role-dependent: it identifies durable system families and the follow-ups they naturally create, not a claim that every team uses one fixed interview loop. The maps describe each company's public product domains and the technical questions those domains raise. Where they speak of what interviews probe, they state the handbook authors' expectation (September 2026), not a sourced report; Chapter 103 holds the sourced, dated information.

## Google outside DeepMind: search, ads, YouTube, infrastructure, and Gemini products

For product-facing Google roles, expect the frontier-training depth of DeepMind to coexist with classical large-scale product ML. Search and YouTube questions naturally probe multi-stage retrieval and ranking, freshness, user and creator feedback loops, distributed feature computation, experimentation, abuse resistance, and strict tail-latency budgets. Ads questions add calibration, auctions, attribution, budget pacing, delayed conversion, and marketplace effects. Infrastructure-oriented roles can push toward shared feature/data platforms, accelerator scheduling, distributed training, model release, and serving efficiency. Gemini product questions can combine RAG, tool use, safety, multimodal inputs, model routing, and global inference.

A strong answer should be comfortable moving between statistical quality and distributed-system constraints. If a ranking metric improves but tail latency or freshness regresses, decompose the cascade. If a generative product is proposed, separate model capability from retrieval, policy, safety, and serving. If the question is infrastructure-heavy, quantify accelerator memory, network communication, data throughput, and failure recovery rather than staying at the service-box level.

## Apple: on-device intelligence, privacy, personalization, and multimodal products

Apple-oriented system design often benefits from treating the device as a first-class compute and privacy boundary. Relevant questions include on-device ranking or personalization, speech and audio, computer vision, multimodal assistants, model compression, hybrid device/cloud routing, federated or privacy-preserving learning, and release across a heterogeneous hardware fleet.

The central trade-off is not simply cloud versus edge. It is what state must remain local, what can be synchronized, which model tier fits device memory and power limits, how to support offline behavior, how to roll back a bad model across OS/device versions, and how to evaluate quality by device, locale, language, thermal state, and connectivity. Strong answers explicitly separate private local state from globally distributable model artifacts and explain graceful fallback when cloud services are unavailable.

## Microsoft: copilots, enterprise RAG, Azure ML platforms, and multi-tenant reliability

Microsoft roles can span consumer and enterprise copilots, search, productivity, security, and cloud ML infrastructure. Enterprise RAG and agents introduce tenant isolation, document ACLs, data residency, prompt-injection containment, identity propagation, auditability, and cost-aware model routing. Azure-oriented infrastructure questions naturally probe multi-tenant training and serving, GPU scheduling, quota and admission control, model registries, observability, regional failover, and release governance.

The key distinction is often between model behavior and enterprise system guarantees. Authorization must be enforced outside the model; retrieval must respect tenant and document permissions before context reaches generation; tool calls need scoped credentials and auditable commits; and model or index versions must be reproducible. For large inference fleets, reason in tokens, KV memory, batching, and regional capacity rather than requests per second alone.

## NVIDIA: accelerated computing, distributed training/inference, and performance engineering

NVIDIA builds accelerators and the software around them, so design questions there can be expected to go deep on accelerator utilization, parallelism, collective communication, memory hierarchy, kernel/runtime behavior, topology-aware placement, and end-to-end performance. A reasonable design should distinguish compute-bound, bandwidth-bound, communication-bound, and queueing-bound regimes before proposing an optimization.

Connect model architecture to systems consequences: MoE creates expert-routing and all-to-all pressure; tensor parallelism creates frequent collectives; long-context inference stresses KV capacity; quantization changes memory traffic and kernel availability; recommender embeddings create irregular memory and sharding problems. The strongest answers profile first, identify the limiting resource, and optimize the critical path instead of reflexively adding GPUs.

## Netflix: recommendation, experimentation, media understanding, and resilience

Netflix-like questions emphasize personalized ranking, slate construction, cold start, artwork or media understanding, long-term engagement, and strong experimentation discipline. The system must reason about user-level randomization, novelty effects, delayed outcomes, exploration, regional/catalog differences, and feedback loops created by what content is exposed.

A useful design separates candidate generation from ranking and slate policy, logs every exposure with sufficient context to reconstruct the decision, and evaluates both immediate engagement and longer-term satisfaction or retention. Media embeddings, content metadata, and language/region constraints provide cold-start signals. Reliability matters because personalization is part of a high-availability playback product: cached or popularity-based fallbacks should exist when online personalization state is unavailable.

## Uber: real-time prediction, marketplace optimization, geospatial state, and causal experimentation

Uber-style ML systems frequently couple prediction with an optimizer or marketplace policy. ETA, demand, matching, pricing, fraud, and dispatch all depend on rapidly changing geospatial state. A model that predicts travel time or demand is only one component; the operational objective is the downstream allocation or decision.

Strong answers model freshness explicitly, use event time, reason about spatial partitioning and hot regions, quantify delayed or censored labels, and distinguish forecasts from decisions. Marketplace experiments can have interference because treatment changes supply-demand equilibrium; cluster or switchback designs may be more appropriate than naive user-level A/B tests. Reliability requires degraded modes when live traffic, map, or supply state is stale.

## LinkedIn: feed, people/content recommendation, graph ML, ads, and professional search

LinkedIn combines graph structure with ranking and retrieval. Relevant systems include feed ranking, people recommendation, jobs and candidate matching, professional search, ads, trust/abuse, and graph-derived features. Candidate generation may combine graph neighborhoods, lexical retrieval, learned embeddings, and business constraints before ranking.

Depth in such designs comes from temporal graph correctness, high-degree nodes, sampling, feature freshness, member privacy, marketplace fairness, and experiment interference. Do not let a GNN become the architecture by default: decide which graph computations can be precomputed, which bounded neighborhood queries are safe online, and how graph snapshots or embeddings remain compatible with downstream models.

## TikTok / ByteDance: high-throughput recommendation, real-time feedback, and creator ecosystems

Short-form video recommendation makes feedback extremely fast and policy-dependent. Session state, watch time, skips, replays, follows, creator exposure, and content safety all change quickly. The system therefore benefits from a multi-stage retrieval/ranking cascade with a fast online state path, nearline embedding updates, strong experimentation, and explicit diversity and creator constraints.

The key failure modes are feedback amplification, popularity collapse, stale session intent, creator or content cold start, and safety-policy interaction. Strong answers separate retrieval recall from ranking precision and final slate policy; log exposure and position; maintain exploration; and evaluate user satisfaction, creator ecosystem health, safety, latency, and long-term retention rather than only immediate watch time.

## How to use these maps in an interview

Do not memorize one diagram per company. Start with the prompt and infer which archetype dominates: ranking marketplace, real-time prediction plus optimization, edge/private intelligence, enterprise agent/RAG, accelerator infrastructure, or frontier training. Then reuse the corresponding chapters in this book and deepen the subsystem the interviewer emphasizes. Company awareness should change what you probe first; it should not replace first-principles derivation.

## Laboratory: the numbers in the expert checks

The laboratory recomputes the numbers of the expert checks: the recall bound of the search cascade, the promise quantile chosen by cost ratios and a coverage test, co-purchase neighbours by raw count and by lift, the effect of one advertiser's overpredicted CTR, decision thresholds by transaction amount, and the detection power of uniform and stratified parity checks. It runs on a CPU in under a second.

```python
# Laboratory: the numbers behind the expert checks of the Amazon-style mocks (Chapters 78, 80, 81, 84, 99).
import math, numpy as np
from scipy import stats
m138_rng = np.random.default_rng(13801)
# Mock 1. The cascade's upper bound on finding the right product.
stages = {"query understanding": 0.98, "retrieval recall": 0.92, "eligibility (not wrongly filtered)": 0.99, "pre-rank keep": 0.95}
print("Mock 1: " + " x ".join(f"{v}" for v in stages.values()) + f" = {np.prod(list(stages.values())):.3f} upper bound on reaching the ranker")
# Mock 2. Promise date as a quantile: cost c_late per day late, c_slow per day of unnecessary slack -> F(d*) = c_late/(c_late + c_slow).
for c_late, c_slow in ((9, 1), (19, 1), (3, 1)):
    print(f"Mock 2: lateness costs {c_late}x slack -> promise at the {c_late / (c_late + c_slow):.0%} quantile of delivery time")
T = m138_rng.gamma(4, 12, 200_000)                              # delivery hours, mean 48
for qq in (0.75, 0.90, 0.95):
    d = np.quantile(T, qq)
    print(f"  quantile {qq}: promise {d:.0f} h; expected lateness {np.mean(np.maximum(T - d, 0)):.2f} h, slack {np.mean(np.maximum(d - T, 0)):.1f} h; "
          f"cost (9:1) {9 * np.mean(np.maximum(T - d, 0)) + np.mean(np.maximum(d - T, 0)):.2f}")
n_o, cov = 2000, 0.93
z = (cov - 0.95) / math.sqrt(0.95 * 0.05 / n_o)
print(f"Mock 2: claimed 95% coverage, observed {cov:.0%} on {n_o} orders: z = {z:.2f}, p = {2 * stats.norm.sf(abs(z)):.1e}")
# Mock 3. Co-purchase neighbours: raw co-counts recommend best-sellers; lift recovers true complements.
n_items, n_baskets = 2000, 600_000
pop = 1 / np.arange(1, n_items + 1); pop /= pop.sum()
comp = m138_rng.permutation(n_items).reshape(-1, 2)              # each item has one true complement
partner = np.empty(n_items, int); partner[comp[:, 0]] = comp[:, 1]; partner[comp[:, 1]] = comp[:, 0]
co = np.zeros((n_items, n_items)); cnt = np.zeros(n_items)
for _ in range(n_baskets // 10_000):
    a = m138_rng.choice(n_items, 10_000, p=pop)
    b = np.where(m138_rng.random(10_000) < 0.03, partner[a], m138_rng.choice(n_items, 10_000, p=pop))
    np.add.at(co, (a, b), 1); np.add.at(co, (b, a), 1); np.add.at(cnt, a, 1); np.add.at(cnt, b, 1)
np.fill_diagonal(co, 0)
lift = co / (np.outer(cnt, cnt) / cnt.sum() + 1e-9)
test = np.arange(100, 600)                                       # mid-popularity items
for name, M in (("raw co-count", co), ("lift", lift)):
    M = np.where(co >= 3, M, -1)                                  # require a minimum support of 3 co-purchases
    hit = np.mean([partner[i] in np.argsort(-M[i])[:5] for i in test])
    print(f"Mock 3: {name}: true complement in the top 5 for {hit:.0%} of mid-popularity items")
# Mock 4. A 2x overpredicted CTR for one advertiser: share of auctions won and the efficiency lost.
n_auc, n_ads = 200_000, 5
ctr = m138_rng.lognormal(np.log(0.02), 0.4, (n_auc, n_ads)); bid = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
pred = ctr * np.exp(m138_rng.normal(0, 0.2, ctr.shape)); pred_bad = pred.copy(); pred_bad[:, 0] *= 2
for name, P in (("calibrated", pred), ("ad 0 overpredicted 2x", pred_bad)):
    w = np.argmax(bid * P, 1); value = np.mean(bid[w] * ctr[np.arange(n_auc), w])
    print(f"Mock 4: {name}: ad 0 wins {np.mean(w == 0):.1%} of auctions; realized value per impression {value:.5f}")
# Mock 5. Decline or challenge a transaction: threshold p* = L_FP / (L_F + L_FP) as the amount varies.
L_fp = 15.0                                                       # cost of blocking a legitimate customer
for amount in (5, 100, 2000, 50_000):
    print(f"Mock 5: amount {amount:>6}: intervene when P(fraud) > {L_fp / (amount + L_fp):.4f}")
# Mock 6. Shadow parity: a bug affecting 10% of requests in a segment holding 0.1% of traffic.
for n_cmp, label in ((20_000, "uniform 20,000 comparisons"), (500, "500 comparisons in that segment")):
    expected = n_cmp * (0.001 if n_cmp == 20_000 else 1.0) * 0.1
    print(f"Mock 6: {label}: expected mismatches {expected:.0f}, P(at least one) {1 - math.exp(-expected):.3f}")
```

**Measured output.** The cascade bound is 0.848. Cost ratios of 9, 19 and 3 to 1 give promise quantiles of 90%, 95% and 75%; for a delivery time with mean 48 h, promising at the 75th, 90th and 95th percentiles (61, 80 and 93 h) costs 62.31, 49.87 and 53.40 under a 9:1 ratio. Observed coverage of 93% against a claimed 95% on 2,000 orders gives $z=-4.10$ ($p=4.1\times10^{-5}$). The true complement is in the top five neighbours for 42% of mid-popularity items by raw co-count and 98% by lift. With calibrated predictions ad 0 wins 20.1% of auctions (value per impression 0.03173); overpredicted twofold it wins 66.9% (0.02837). Intervention thresholds are 0.7500, 0.1304, 0.0074 and 0.0003 for amounts 5, 100, 2,000 and 50,000. Uniform parity sampling expects 2 mismatches (detection probability 0.865); stratified sampling expects 50.

## Fundamentals and follow-up

### Applied science metrics

**Fundamentals.** A delivery model predicts delays, and the business operates against a promised arrival window. Give an outcome to evaluate independently from model accuracy.

**Follow-up.** An intervention improves promised-window compliance by widening all windows. How do you prevent the metric from rewarding an unhelpful policy?

### Worked solutions

**Fundamentals.** Measure the fraction of deliveries arriving within the promised window, or use a direct customer outcome such as the rate of follow-up support requests.

**Follow-up.** Report window width and coverage together, along with downstream customer outcomes. Fix a width budget or compare coverage at matched width. A larger interval mechanically covers more outcomes, so a good evaluation measures whether the extra precision or reliability benefits the customer.
