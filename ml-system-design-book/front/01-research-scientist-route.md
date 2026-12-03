# Research Scientist study route

Research interviews ask you to explain a mechanism, establish what the evidence supports, and decide what to measure next. Start with the [worked multimodal case in Chapter 63](../../ml-interview-book/chapters/63-interview-simulations.md#simulation-set-a-research-reasoning). It illustrates how one aggregate score can support several explanations.

1. **Critique a paper.** Use [Chapter 62's paper critique](../../ml-interview-book/chapters/62-research-reasoning-critique-proposals.md#paper-critique) to state one claim, identify the comparison that supports it, and explain what alternative remains. If the uncertainty is hard to interpret, review [confidence intervals and the bootstrap](../../ml-interview-book/chapters/04-statistics-experiments-causality.md#confidence-intervals-and-the-bootstrap).
2. **Design an experiment.** Use [Chapter 67's replication example](../../ml-interview-book/chapters/67-frontier-research-practicum.md#from-a-paper-to-a-defensible-experiment) to specify a baseline, the experimental unit and the result that would change your conclusion. Use the worked cases in [Chapter 63](../../ml-interview-book/chapters/63-interview-simulations.md#simulation-set-a-research-reasoning) for practice.
3. **Implement and check a method.** Choose a worked implementation from [Chapter 60](../../ml-interview-book/chapters/60-implementation-laboratory.md). For numerical code and failure diagnosis, use [Chapter 163's training-script exercise](../chapters/163-ml-coding-debugging-ai-assisted-take-home.md#debugging-a-training-script).
4. **Explain your own work.** Use [Chapter 166's technical talk and worked exercises](../chapters/166-values-research-discussion-technical-talk.md#the-technical-talk) to identify your contribution, the strongest comparison, one limitation and the next experiment.

For a timed review, choose a [worked loop in Chapter 63](../../ml-interview-book/chapters/63-interview-simulations.md#mock-loops). Use the existing solution to check the assumptions, derivation and experimental decision. The [orientation](00-complete-edition.md) maps the full curriculum, specialist subjects and other roles.

## Practice by role

**Research Scientist.** Start with [claims and alternative explanations in Chapter 62](../../ml-interview-book/chapters/62-research-reasoning-critique-proposals.md#fundamentals-and-follow-up). In a 25-minute practice round, specify an alternative explanation, the experimental unit and a result that would change your conclusion.

**Research Engineer.** Start with [numerical coding and tensor shapes in Chapter 163](../chapters/163-ml-coding-debugging-ai-assisted-take-home.md#fundamentals-and-follow-up). Spend 25 minutes implementing a stable softmax over rows. Use an extreme-logit test, a batch with distinct rows and a check written from the mathematical definition.

**Applied Scientist.** Start with [rare positives in Chapter 165](../chapters/165-amazon-applied-scientist-loop.md#fundamentals-and-follow-up). In 25 minutes, define the decision, compare baselines under a fixed capacity, explain the costs of both error types and describe how to collect evidence about missed cases.
