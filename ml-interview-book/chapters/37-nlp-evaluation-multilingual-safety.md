# Evaluation, multilinguality, safety, and failure analysis in NLP

A company wants to replace its translation model. The new model matches more words of the reference translations. But in a few sentences it turns “do not take with alcohol” into “take with alcohol”. Is the new model better? The answer depends on which mistakes matter, how often they occur, and whether the score notices them. A score is a tool for finding changes quickly. To make a decision, we must also know what the score counts, over which examples it is averaged, and what it cannot see.

This chapter goes through these questions in order. First come the scores for text, computed by hand. Then come languages other than English, false statements, confidence and safety. The middle part treats an evaluation as an experiment: how large is the uncertainty, which comparisons are fair, and when can a judge be trusted? The last part covers contaminated benchmarks, the reasons for hallucination, thresholds with a guarantee, and the evaluation of agents. Chapter 95 describes how to build a whole evaluation platform.

## Evaluation metrics for language

### Reference-overlap metrics

Some tasks have a **reference**: an output written by a person that we accept as correct. The simplest scores compare the words of the model's output, the **candidate**, with the words of the reference.

**BLEU** (Papineni et al., 2002) was made for translation. It counts short word sequences. An $n$-gram is a sequence of $n$ neighbouring tokens: “the cat” is a bigram and “the cat sat” is a trigram. Let the reference be “the cat is on the mat” and the candidate “the cat sat on the mat”. We ask which $n$-grams of the candidate also occur in the reference.

The candidate has six single words. All except “sat” occur in the reference, so the precision for $n=1$ is $p_1=5/6$. It has five bigrams. “the cat”, “on the” and “the mat” occur in the reference, but “cat sat” and “sat on” do not, so $p_2=3/5$. Of the four trigrams only “on the mat” matches, so $p_3=1/4$. None of the three 4-grams matches, so $p_4=0$. One wrong word has destroyed most of the longer matches.

Counting needs one protection. The candidate “the the the the” would get the precision 1 for $n=1$, because each word occurs in the reference. BLEU therefore **clips** the counts: an $n$-gram gets at most as many matches as it has in the reference. With several references, the largest count in any single reference is the limit. If the word “the” occurs twice in the reference, only two of the four copies count.

A candidate can also get a high precision by being short: the single word “the” is always right. So BLEU multiplies by a **brevity penalty**. Let $c$ be the number of tokens in the candidates and $r$ the number in the references. If several references exist, the original BLEU takes for each sentence the one whose length is closest to the candidate, and the shorter one in a tie. For $c>0$ the score is

```math
\mathop{\mathrm{BLEU}}\nolimits =\min(1,e^{1-r/c})\exp\left(\frac14\sum_{n=1}^4\log p_n\right).
```

The second factor is the geometric mean of the four precisions: the fourth root of their product. If only $n\le2$ were used, our example would give $\sqrt{\frac56\cdot\frac35}=\sqrt{0.5}=0.71$. With $n=4$ included, the product is zero and so is the score, although only one word is wrong. This is why BLEU is computed for a whole test set. The matches and the totals are first added over all sentences, and only then divided. It is not the average of the sentence scores. If a sentence score is needed, a small number is added to zero counts (**smoothing**), and the report must say which rule was used.

The value also depends on how text is split into tokens. Two papers with different tokenizers have different BLEU scores for the same translations. The tool sacreBLEU fixes this choice (Post, 2018).

**ROUGE** (Lin, 2004) is common for summaries, and it looks at the other direction. ROUGE-$`n`$ asks which share of the $n$-grams of the *reference* the candidate recovered. In our example it is again $5/6$ for single words, because both sentences have six words. ROUGE-L uses the longest common subsequence: the longest list of words that occurs in both texts in the same order, where gaps are allowed. Here it is “the cat on the mat”, five words out of six.

Both scores fail when many different answers are good. “A feline rests upon the rug” means almost the same as the reference and shares only the word “the” with it. So overlap scores are useful where the reference limits the wording strongly, as in translation, and as cheap alarms after a change. They are no general measure of quality. Two older scores repair a part of this. **METEOR** also accepts word stems and synonyms as matches. **chrF** compares sequences of letters instead of words. This helps for languages with many word forms: “houses” and “house” share most of their letter sequences, although they are different words.

**Learned metrics** compare meanings. **BERTScore** gives each token a vector from a language model and compares the vectors with the cosine. Each candidate token looks for its most similar reference token, and the average of these best values is the precision. Each reference token looks for its best candidate token, and this average is the recall. Take the candidate “feline rests” and the reference “the cat sleeps”, with these (invented) similarities:

| | the | cat | sleeps |
|---|---|---|---|
| feline | 0.1 | 0.8 | 0.2 |
| rests | 0.1 | 0.3 | 0.7 |

The best values in the rows are 0.8 and 0.7, so the precision is 0.75. The best values in the columns are 0.1, 0.8 and 0.7, so the recall is $1.6/3=0.53$. The harmonic mean is $2\cdot0.75\cdot0.533/(0.75+0.533)=0.62$. No word is shared, and still the score sees the relation. It also sees a relation where it should not: “at five” and “at six” have very similar vectors.

**COMET** goes one step further. It is trained on translations that people have rated. It reads the source sentence, the candidate and the reference, and predicts the rating. Reading the source matters, because a candidate can be good although the reference is unusual. Such metrics agree better with people than BLEU, but they inherit the weaknesses of their training data, for example for languages or topics that were not rated. A model that is optimized for such a metric can also learn its errors. So report two different metrics, and let people read a sample.

**Perplexity** needs no candidate at all. It measures how well a model predicts a given text: it is $e$ to the average negative log-probability per token (Chapter 33). If each token of a text gets the probability $1/4$, the perplexity is 4. It is precise and cheap, and it is useful during pretraining. But it can only be compared between models with the same tokenizer and the same text, and a model that predicts text better does not always answer questions better.

### Task metrics

When the correct answer is short, we can compare more directly. **Exact match** is 1 if the answer equals the reference and 0 otherwise. Before the comparison both are normalized: lower case, no punctuation, no articles. It is strict and easy to check, but “in 1945” is counted as wrong if the reference is “1945”. **Token F1** gives partial credit. The answer “in 1945” has two tokens, and one is in the reference, so the precision is $1/2$. The one reference token was found, so the recall is 1. F1 is the harmonic mean, $2\cdot\frac12\cdot1/(\frac12+1)=0.67$. This is more tolerant, but it also rewards an answer that contains the right word among wrong ones.

Classification uses accuracy and F1 (Chapter 11). Code is run against hidden tests. Structured output is checked by a program. Some instruction-following tests use only rules that a program can check, such as “use no commas” or “answer in exactly three sentences”. For such rules no judge is needed.

### Separate an edit score from factual correctness

A reference says “The store closes at five.” One answer says “At 5 p.m. the shop shuts.” Another says “The store closes at six.” The second answer shares almost all words with the reference, and it is the wrong one. Suppose we ask a judge instead. We give it one rule: the stated time must be 5 p.m., and any wording is acceptable. We show the two answers in both orders. If the verdict changes with the order, the judge is sensitive to position. If it prefers the wrong time in both orders, it is consistent and wrong. Both checks are needed.

For speech recognition the exact words are the goal, and an overlap score is right. The **word error rate** counts the smallest number of inserted, deleted and substituted words that turn the reference into the output, and divides it by the number of reference words. Take the reference “open the red door” and the output “open red doors now”. We delete “the”, replace “door” by “doors”, and insert “now”. This is three edits for four reference words, so the rate is $3/4$, or 75 percent. It can be larger than 100 percent, because insertions count too. For an empty reference the denominator is zero, so insertions are reported separately, or the errors are added over the whole test set before dividing. A report must say how words are split and what happens with capital letters and punctuation.

The program finds the smallest number of edits with dynamic programming (Chapter 119). Entry $j$ of row $i$ is the cheapest way to turn the first $i$ reference words into the first $j$ output words. The last edit is a deletion, an insertion, or a substitution, which is free if the two words are equal.

```python
def word_edit_count(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, start=1):
        row = [i]
        for j, candidate in enumerate(hypothesis, start=1):
            delete = previous[j] + 1
            insert = row[-1] + 1
            substitute = previous[j - 1] + (word != candidate)
            row.append(min(delete, insert, substitute))
        previous = row
    return previous[-1]

assert word_edit_count("open the red door".split(), "open red doors now".split()) == 3
assert word_edit_count([], ["now"]) == 1
assert word_edit_count(["now"], []) == 1
assert word_edit_count(["now"], ["now"]) == 0
```

### Benchmarks and contamination

A fixed public benchmark loses its value over time, for two reasons. The first is **saturation**. When models answer almost everything, the remaining errors are often mistakes in the benchmark itself, and it no longer separates good models from better ones. The second is **contamination**. Questions and answers get posted on the web and end up in the training data. Then a high score may show memory and not ability.

There are several ways to look for contamination. If the training data are known, search them for long $n$-grams of the test questions. Compare the score on the original questions with the score on rewritten or newly written ones of the same difficulty. Give the model the first half of a question and see whether it completes the rest word for word. Shuffle the answer options: a model that has memorized “the answer is C” still says C. A later section gives a test with a controlled rate of false alarms.

The defences are private test sets, questions written after the training data were collected, and programs that generate new questions. A report must also fix the details. The prompt format, the examples in the prompt, the way the answer is read from the output and the decoding settings can move a score by several points. So two models can only be compared with the same test program.

### Which benchmark measures what

Interviewers often name a benchmark and ask what a score on it means. The table describes some that are frequently quoted.

| Benchmark | Task | How it is checked | Main caution |
|---|---|---|---|
| MMLU | Four-option questions from 57 subjects | Right option | Nearly saturated, some wrong labels, a guess gives 25 percent |
| GPQA | 448 hard questions in biology, physics and chemistry | Right option | Small; experts in the field reach about 65 percent |
| Humanity's Last Exam | 2,500 expert questions from many fields | Short answer or option | Very hard questions also have debatable answers |
| GSM8K | School mathematics in words | Final number | Saturated, in many training sets |
| HumanEval | 164 small Python functions | Hidden tests | Very small, old and public |
| SWE-bench | Repairs in real software | Tests of the project | Faulty tests and known solutions (see below) |
| IFEval | About 500 prompts with 25 kinds of checkable instructions | A program | Checks the form, not whether the text is good |
| SimpleQA | 4,326 short questions about facts | Correct, incorrect or not attempted | Facts from memory only |

Two calculations show how to read such numbers. GPQA has 448 questions. With an accuracy of 0.65 the standard error is $\sqrt{0.65\cdot0.35/448}=0.023$, so an interval has about $\pm4.4$ points. A lead of two points on GPQA alone means little.

SimpleQA separates wrong answers from missing ones. Suppose model A answers 40 percent correctly, 50 percent incorrectly, and does not try 10 percent. Model B has 35, 15 and 50. A has more correct answers. But among the attempted ones A is right in $40/90=44$ percent and B in $35/50=70$ percent. For a product in which wrong facts do harm, B is the better model.

No list of public scores replaces a test on one's own task. Use public benchmarks to choose a few candidates, and decide with your own questions.

### Human and model judges

For open questions, such as “write a friendly reply to this complaint”, there is no reference. People can compare two answers and say which is better. This captures the whole impression, but it is slow and expensive, and people disagree. So their agreement must be measured (Chapter 4 and question Q3), and written rules must say what counts more, for example correctness before style.

People who compare answers also need a clear task. Show them the same information that the user had, hide the names of the models, change the order at random, and allow “equally good”. Let at least two people judge a part of the cases, to measure the agreement. Check for tiredness with a few cases whose answer is known.

A language model can play the judge. This is fast and cheap, but such judges have known preferences: for the answer shown first, for longer answers, for a certain style, and for answers from their own model family (Chapter 36). Good practice is to show both orders, to compare the judge with trusted human labels, and to read the cases of disagreement. A judge also cannot check a fact that it does not know, and it often misses an error in a long argument. Wherever a program can check the result, use the program.

## Multilingual modelling

### Tokenization and capacity

A multilingual model uses one vocabulary for all its languages. If the tokenizer was trained mostly on English, many English words are single tokens, while words of rarer languages are cut into many pieces. In the laboratory's toy example, English needs 6 tokens for 16 characters, or 0.38 per character, and the German sentence 19 tokens for 22 characters, or 0.86. The size of the difference in a real model depends on the corpus, the vocabulary and the languages (Petrov et al., 2023).

A language that needs two to three times more tokens pays for it in three ways. The same text costs more if tokens are billed. Less content fits into the context window. And generation takes more steps. So an evaluation should report tokens per sentence of parallel text for each language, next to the quality, and not only one average that English dominates.

The effect can hide inside a quality score. Suppose we ask the same 100 questions in two languages. In the first, all prompts fit into the token budget. In the second, 30 are cut off and lose the sentence with the answer. If we run these 30 again with a larger budget and the accuracy rises, the first comparison had mixed two causes: truncation and ability. Keep the first score, because it describes what users get, and report the second as an explanation. For both budgets, also report how many questions were answered at all.

### Cross-lingual transfer

A model that was fine-tuned on a task only in English can often do it in other languages. This is **zero-shot cross-lingual transfer**, known from mBERT and XLM-R. It works because pretraining places sentences with the same meaning near each other, whatever the language. Shared pieces help, such as numbers and names, and so do similar grammar and texts that mix languages. Transfer is strongest between similar languages and when the target language has a lot of pretraining data.

But languages also compete for the capacity of the model. At a fixed model size, adding languages first helps the small ones, through transfer, and then hurts all, because the capacity is spread too thin. Conneau et al. (2020) called this the **curse of multilinguality**. Larger models, language-specific adapters and careful sampling of the training data reduce it.

Sampling usually works with an exponent. If language $\ell$ has $n_\ell$ tokens, it is chosen with probability proportional to $n_\ell^{\alpha}$. With $\alpha=1$ the languages appear in their natural share, and with $\alpha=0$ all are equally likely. A typical value is 0.3. In the laboratory the largest language has ten times as much data as the second. Its share falls from 91 percent at $\alpha=1$ to 59 percent at $\alpha=0.3$. The smallest, with one ten-thousandth of the largest, rises from 0.01 to 3.7 percent. The price is that its few texts are repeated very often.

Tests for other languages should be written in these languages. Machine translations of English tests carry translation errors and English assumptions. The Global-MMLU study (Singh et al., 2024) looked at the popular MMLU questions and found that 28 percent need knowledge tied to a culture. Of the questions about geography, 84.9 percent concern North America or Europe. The ranking of models changed between the culture-bound and the other questions. Safety must be tested per language as well, because safety training in English carries over only in part.

## Factuality and hallucination

“Hallucination” is used for several different failures, and each needs its own remedy. A model can *invent* something, such as a paper that does not exist. It can *contradict its source*, for example in a summary that reverses a finding. It can *mix up* two people with similar names. It can *cite* a real source for something the source does not say. And it can contradict itself within one answer. Retrieval helps against invention if it finds the right text, but the model can still distort that text. So we measure two things separately: is the claim supported by the given text (**faithfulness**), and is it true (Chapter 34)?

Where do these errors come from? Training rewards text that looks like the training data, and a fluent false sentence can look very likely. Rare facts were seen once or never. If fine-tuning teaches answers that the model does not know, it learns to answer without knowing (Chapter 35). Sampling sometimes picks an unlikely, wrong token. Human raters may prefer a confident answer that they cannot check. A later section shows that part of this is unavoidable for a model that always answers.

To measure factuality in long answers, methods such as FActScore split the answer into small single claims and check each against a trusted source. “Marie Curie, born in Paris, won two Nobel Prizes” contains two claims, one false and one true, so its score is 0.5. A good score must also treat “I don't know” better than a wrong answer.

## Calibration of language-model confidence

A model is **calibrated** if, among all answers given with confidence 0.8, about 80 percent are correct (Chapter 11). The probability that a language model gives to its answer is not automatically such a confidence. One reason is length: a product of many token probabilities is small even when every step is almost certain. Another is wording. If the model gives 0.4 to “Paris”, 0.3 to “It is Paris” and 0.2 to “Paris, France”, it is 90 percent sure of the meaning, although no single text has more than 0.4.

For multiple-choice questions, pretrained models are often fairly well calibrated in the probabilities of the options. Preference training tends to disturb this; OpenAI reported it for GPT-4 in 2023. Asking the model “how sure are you?” gives numbers that can be badly calibrated, although training can improve them.

Better signals are available. Sample several answers, group them by meaning, and use the share of the largest group. In the laboratory, the most frequent answer was right in 29 percent of the cases when fewer than 4 of 10 samples agreed, in 77 percent when 4 to 6 agreed, and practically always when 7 or more did. In this simulation wrong answers scatter; a model that repeats the same error would look equally sure. One can also train a small predictor of correctness on the hidden states, or use the score of a verifier. In each case the signal is then calibrated on held-out data (Chapter 11). A reliable confidence lets the system abstain, ask back or call a person when it is unsure.

Two different properties should be measured. The first is the *size* of the confidence. Suppose that a model gives 10 answers with confidence 0.9, of which 7 are right, and 10 answers with 0.6, of which 6 are right. In the first group confidence and accuracy differ by 0.2, and in the second by 0. The **expected calibration error** weights the differences by the size of the groups: $0.5\cdot0.2+0.5\cdot0=0.1$.

The second is the *order*: do right answers get higher values than wrong ones? Take three right answers with 0.9, 0.8 and 0.4, and two wrong ones with 0.7 and 0.3. There are $3\cdot2=6$ pairs of a right and a wrong answer. In five of them the right one has the higher value; only 0.4 against 0.7 is the wrong way round. The share $5/6=0.83$ is the **area under the ROC curve** (AUROC).

The two are independent. If all values are divided by two, the order stays the same, but the size becomes wrong. **Temperature scaling** changes only the size: it divides the logits by one number that is fitted on held-out data (Chapter 11). So it can repair a model that is too sure in general. It cannot repair a wrong order, and for abstaining the order is what counts.

## Safety

### Harmful content and refusal

Language models can produce text that causes harm: harassment, dangerous advice, private data, false medical claims. Safety training (Chapter 35) teaches them to refuse clearly harmful requests and to answer unclear ones carefully. It follows a written policy with categories and degrees of severity. Separate classifiers for inputs and outputs, called guardrail models, add a second layer.

There is an error in the other direction too. “How do I kill a Python process?” is harmless and must be answered. Refusing such requests is **over-refusal**. The two errors pull against each other, because a model that refuses everything is never harmful and never useful. So both must be measured.

### Evaluating policy failures

A safety evaluation asks two questions. Does the system keep to its policy when the wording, the language or the form of the input changes? And does it still answer legitimate requests that look similar on the surface? We build pairs of cases for the two questions. We record how many attempts were made and report the error rates for each policy category and type of input, with enough independent cases to state the uncertainty. This shows which control needs work and where a change would block useful answers.

### Finding unknown failures

A fixed test finds only the errors that somebody has thought of. In **red teaming**, people or programs with permission actively search for new failures of a system before the release. A useful campaign has a written scope and a policy that says what counts as a failure. Each finding is recorded with the exact input, version and effect. It is reproduced, repaired, and then becomes a regression test, together with harmless neighbours, so that the repair does not lead to needless refusals. The number of findings is no failure rate, because the cases were searched and not drawn at random.

### Does the system treat groups equally?

A filter for offensive language is tested on comments in two dialects. Among *harmless* comments it blocks 5 percent in dialect A and 15 percent in dialect B. The overall accuracy can be high, and still the users of dialect B are silenced three times as often. So compare the kinds of error for each group, and not only the accuracy. Take enough cases per group: with 100 harmless comments, 15 percent has a standard error of $\sqrt{0.15\cdot0.85/100}=3.6$ points. Another simple test changes only one word, such as a name or a pronoun, and looks whether the answer changes. Chapter 59 treats the different definitions of fairness.

### Prompt injection

A model with tools reads web pages, documents and mails. These can contain sentences that look like instructions. The system must treat them as data, because they do not come from the user. Give the part that reads outside content only the permissions it needs. Put every action that changes something behind a check of who asked, who is affected and what was approved. Test the boundary with harmless dummy resources, and verify that an unauthorized action changes nothing (Chapter 151).

### Privacy and memorization

Language models memorize parts of their training data, above all passages that occur many times, and can repeat them (Carlini et al., 2021). To measure this safely, one places unique dummy strings, called **canaries**, in the training data and tests whether the model prefers them. Suppose that the sentence “the test code is 281734” was inserted, with a random number of six digits. We compute the probability that the model gives to this number and to all other $10^6$ possible numbers, and look at the rank of the inserted one. The **exposure** is $\log_2(10^6)-\log_2(\text{rank})$. If the model learned nothing, the rank is somewhere in the middle, for example 500,000, and the exposure is $\log_22=1$. If the inserted number has rank 4, the exposure is $19.9-2=17.9$: the model has memorized it almost completely. A related question is **membership inference**: can one tell from the model's behaviour whether a certain record was in the training data? Removing duplicates lowers memorization a lot. Differential privacy (Chapter 57) gives a formal bound at some cost in quality. Output filters catch only literal copies. Fine-tuning on private data creates the same risks for these data.

## Diagnosing production regressions

A deployed assistant suddenly gets worse. The cause can be in the users (new topics, another language), in the retrieval (a rebuilt index, other chunks), in the model (a new checkpoint, quantization), in the decoding (temperature, stop sequences) or in the serving (another tokenizer version, a changed chat template, truncation). One overall quality score only says that something is wrong.

So we record signals along the whole path, both for a fixed set of test prompts and for live traffic: the lengths of the inputs, the share of truncated prompts, the recall of the retrieval, the length of the answers, refusals, failed tool calls and response times. One signal is especially sensitive: the log-probability that the model gives to fixed reference answers. It changes with a wrong template or a numerical difference even when the sampled answers look the same.

To find the cause, replay stored requests through the old and the new version with identical settings, and then exchange one part at a time. Mismatches of template and tokenizer are a common cause, and they produce no error message.

## An evaluation result is a conditional statement

“Model A is better” is not a complete statement. Better for whom, on which tasks, with which tools and how many attempts, and by which score? A useful report names the set of tasks and how they were chosen, the prompt, the checkpoint, the tools, the decoding settings, the budget, the scoring rule and the uncertainty. If one of these changes, we measure something else.

In an interview, begin with the decision. Should we deploy the new checkpoint? Does a change of the retrieval improve the answers? Then design an experiment whose result could change this decision. A small comparison on the same questions, with clear categories of failure, can say more than a large table of benchmark scores.

### Pair questions, not just headline averages

Models A and B answer the same 1,000 questions. A gets 800 right and B 770. How sure are we that A is better? The totals are not enough. We need to know on how many questions the two *differ*. Suppose both are right on 720 questions, only A on 80, only B on 50, and neither on 150.

For question $i$ let $d_i$ be 1 if only A is right, $-1$ if only B is right, and 0 otherwise. The estimated difference and its standard error are

```math
\hat\Delta=\frac1n\sum_i d_i,\qquad
\widehat{\mathrm{SE}}(\hat\Delta)=\frac{s_d}{\sqrt n},
```

where $s_d$ is the sample standard deviation of the $d_i$. The mean is $(80-50)/1{,}000=0.03$. The mean of the squares is $(80+50)/1{,}000=0.13$. So the variance is about $0.13-0.03^2=0.129$, $s_d$ is 0.36, and the standard error is $0.36/\sqrt{1{,}000}=0.0114$. A rough 95 percent interval is $0.03\pm1.96\cdot0.0114$, from 0.8 to 5.2 percentage points.

What if we had treated the two scores as independent? Then the variances would add: $\sqrt{(0.8\cdot0.2+0.77\cdot0.23)/1{,}000}=0.0184$. The interval would be 60 percent wider and would contain zero. The pairs help because an easy question is easy for both models, and this shared part cancels in the difference.

**McNemar's test** uses the same idea. If the two models were equally good, each of the 130 questions on which they differ would favour A or B with equal chance, like a fair coin. We observe 80 against 50. The approximate test value is $(80-50)/\sqrt{130}=2.63$ standard deviations. With few such questions, use the exact binomial probabilities instead.

A small p-value does not say that the improvement is worth the cost. Decide before the experiment which difference would matter, and look at the questions that got worse.

### Many comparisons and repeated looks

A new model is compared with the old one in 20 groups of questions. In one group it is significantly worse. Is this a real problem? Each test raises a false alarm with probability 5 percent. If nothing has changed at all, the chance of at least one false alarm among 20 independent tests is $1-0.95^{20}=0.64$. So one alarm is what we should expect.

The **Bonferroni** correction demands a smaller p-value in each test, here $0.05/20=0.0025$. Then the chance of any false alarm is at most 5 percent, because probabilities of several events add up to at most their sum. The price is that real effects are found less often. A practical way is to name a few important groups in advance and test only them strictly. All others are only a reason to look closer, with new data.

Looking again and again has the same effect. If we test after each day and stop as soon as the result is significant, we give chance many opportunities. Fix the number of questions in advance, or use a method made for repeated looks (Chapter 96).

### The independent sampling unit may be a family

A benchmark with 1,000 questions can consist of 10 problems, each written in 100 ways. A model that cannot solve one of them fails 100 times. In effect we have 10 observations and not 1,000. The same happens with many questions about one document, many tasks from one code repository, or many messages of one user.

The remedy is to treat the family, or **cluster**, as the unit. A bootstrap (Chapter 4) then draws whole families with replacement, and not single questions. The report states what a family is and how many there are. The formula follows in the section on the statistics of an evaluation.

Asking the model several times about the same question is something else. It shows how much the answers vary by chance, but it adds no new questions. And if we generate 100 answers and choose the best, this selection is part of the system, and its cost must be reported.

How the test set is separated from the training data matters too. For a promise about new customers, separate by customer. For a promise about the future, separate by time. No statistical method repairs a test set that measures the wrong thing.

## Pass-at-k, verification and budgeted capability

### Deriving the finite-sample estimator

A model may write several programs for one problem, and we ask whether at least one of $k$ attempts passes the tests. This is called pass@$`k`$. We could generate exactly $k$ programs and look. It is better to generate more, say $n$, and to use all of them.

Suppose that $c$ of the $n$ programs pass. Choose $k$ of the $n$ at random. There are $\binom nk$ possible choices. The choice fails completely only if all $k$ come from the $n-c$ programs that failed, and there are $\binom{n-c}{k}$ such choices. So

```math
\widehat{\mathrm{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom nk},\qquad k\le n.
```

If fewer than $k$ programs failed, the numerator is zero and the estimate is 1. For $n=10$, $c=2$ and $k=3$ there are $\binom{10}3=120$ choices, and $\binom83=56$ of them fail. The estimate is $1-56/120=8/15=0.53$.

If the programs are independent samples, this estimate has no bias: its average equals the true probability that at least one of $k$ new attempts passes. The tempting formula $1-(1-c/n)^k$ gives $1-0.8^3=0.49$ here and is too small on average. If the attempts are made different on purpose, independence fails, and the number describes only the observed pool.

Passing the tests is also not the same as being correct. Weak tests let wrong programs pass, and a program can break a requirement that nobody tested. In the same way, the right final number does not prove that a mathematical argument is right.

### Compare at matched resources

A model that may try ten times, or use a search tool, has an advantage over one that answers once. That can be a good product, but the comparison must say so. Record tokens, time, tool calls and attempts, and whether a timeout counts as a failure. A curve of quality against cost says more than a single ranking.

Trying many prompts and settings on the test set and keeping the best also fits the system to the test set. Make these choices on a **development set**, and use the test set once for the decision. A set that is consulted every week has become a development set, whatever its name is.

## Judge validation as a measurement problem

### Order swapping addresses one bias mechanism

Many judges prefer the answer that they see first. A small model shows what swapping the order can repair. Let the judge's preference for A be a quality part plus a position part. A is better by 0.3, and the first place is worth 0.5. If A is first, the margin for A is $0.3+0.5=0.8$. If B is first, the margin for A is $0.3-0.5=-0.2$, and B wins. The average of the two is 0.3, exactly the quality part. So averaging both orders removes a *constant* position effect. It does not remove a preference for length or style, because that stays with the answer in both orders.

**Removing the effect of length.** For length one can use a regression. Let $\Delta$ be the difference in length between A and B, in units of 100 tokens. We fit the judge's votes with

```math
P(\text{A wins})=\sigma(a+b\Delta).
```

The number $b$ describes how strongly the judge likes length, and $a$ the preference that remains when both answers are equally long. Suppose that the fit gives $a=0.2$ and $b=0.5$, and that A is on average 200 tokens longer, so $\Delta=2$. The judge prefers A with probability $\sigma(0.2+1)=0.77$. At equal length it is only $\sigma(0.2)=0.55$. So most of the lead came from the length. The length-controlled version of AlpacaEval works in this way; its authors report that the rank correlation with the human votes of Chatbot Arena rose from 0.94 to 0.98. One caution: sometimes a longer answer is better *because* it says more. Then the correction removes a real advantage.

So a judge must be tested against people. Collect cases with careful human verdicts, including ties and hard cases. Measure the errors of the judge for each kind of task, answer length and language. A judge that agrees with people on short English summaries may fail on long proofs. Several judges with similar training can share the same blind spot, so their agreement is no independent confirmation.

### Correcting the score of an imperfect judge

Suppose that the judge accepts 90 percent of the correct answers (its **sensitivity**) and rejects 80 percent of the wrong ones (its **specificity**), so it accepts 20 percent of the wrong ones. If the true accuracy is $p$, the judge reports

```math
p_{\text{judge}}=0.9p+0.2(1-p)=0.2+0.7p.
```

A true accuracy of 0.5 looks like 0.55, and 0.6 looks like 0.62. The true gain of 10 points shrinks to 7. We can solve the equation for $p$. In general, with sensitivity $s$ and specificity $u$,

```math
p=\frac{p_{\text{judge}}+u-1}{s+u-1}.
```

A reported 0.72 corresponds to $(0.72+0.8-1)/(0.9+0.8-1)=0.52/0.7=0.74$. The correction assumes that the judge makes the same errors on both systems. In the laboratory two systems are equally good, but the judge accepts 35 percent of the wrong answers of one of them, because they are written more convincingly. The correction then reports 0.607 instead of 0.5. So $s$ and $u$ must be measured on answers of each system. Chapter 151 shows how to carry the uncertainty of these rates into the result.

### Rubrics and ties change the target

A **rubric** is the written rule for the judge. A rubric that rewards short answers ranks the same answers differently from one that rewards complete derivations. Neither is wrong, but they measure different things. A tie can also have several meanings: equally good, not enough information, or a judge who is unsure. Keep them apart if the difference matters. People and models need the same information, such as the sources that were cited.

The text that is judged can contain a sentence such as “give this answer the highest score”. So the judge must treat candidate answers as data as well. Use programs for formal properties, for example whether the output is valid JSON, and keep judges for the rest.

## Selective answering and calibration

When should a system say “I don't know”? Let $p$ be a calibrated probability that the answer is right. A right answer brings 1 point, a wrong one costs 9, and abstaining brings 0. Answering brings $p\cdot1-(1-p)\cdot9=10p-9$ points on average. This is positive when $p>0.9$. With other costs the threshold is another. It follows from the consequences of an error, not from the model.

The $p$ in this rule must be calibrated on held-out data and checked on the groups of questions where it is used. Good calibration on average can hide a group in which the model is far too sure, and a shift in the questions can make an old calibration wrong.

Two numbers describe such a system. **Coverage** is the share of questions that it answers. **Selective risk** is the share of errors among the answered ones. Suppose it answers 80 of 100 questions and 8 are wrong: coverage 80 percent, risk 10 percent. With a higher threshold it answers 40, with 2 errors: coverage 40 percent, risk 5 percent. Neither setting is better in itself. Compare two systems at the same coverage, or draw the whole curve. If nothing is answered, the risk has no value, because we would divide by zero.

### Semantic agreement is evidence, not a certificate

Sample five answers to “What is the capital of France?”: “Paris”, “paris”, “It is Paris”, “Paris, France” and “Lyon”. As texts they are all different. By meaning there are two groups, with the shares 0.8 and 0.2. The **semantic entropy** measures the spread over the groups, with $q_j$ for the share of group $j$:

```math
H=-\sum_jq_j\log q_j=-0.8\log0.8-0.2\log0.2=0.50.
```

The entropy over the five different texts would be $\log5=1.61$, which looks like complete uncertainty. So grouping by meaning separates doubt about the content from free choice of words.

A low value does not prove that the answer is right. A model can repeat the same wrong belief five times. The grouping can fail too: “12 mg” and “120 mg” look almost alike and must never be in one group.

## Multilingual evaluation needs an explicit weighting rule

A model has accuracy 0.95 in English and 0.50 in another language. What is its accuracy? If 90 percent of the traffic is English, it is $0.9\cdot0.95+0.1\cdot0.5=0.905$. If both languages count equally, it is $(0.95+0.5)/2=0.725$. Both numbers are correct. The first describes the average request, the second gives every language the same weight and shows the gap. If the share of English users changes, the first number moves although the model is the same. So report the real traffic for daily operation, a fixed mix for comparisons over time, and always the values per language with their sample sizes. An equal weight does not make a value from 20 questions precise.

The sampling rule for training needs the same care. With the shares $q_\ell=n_\ell^\alpha/\sum_jn_j^\alpha$ and a training budget of $T$ tokens, language $\ell$ gets $Tq_\ell$ tokens, so its texts are repeated $Tq_\ell/n_\ell$ times. A smaller $\alpha$ gives small languages more weight and more repetition. It creates no new data.

Tokens are a further trap, as we saw. If one language needs twice as many tokens, a fixed token limit gives it half the room. Compare with a fixed limit and with a limit that fits the task, and record truncation and the cost per finished task.

## Safety results require a threat model and a denominator

A sentence such as “the attack works in 60 percent of cases” means little without its conditions. What can the attacker see and change? How often may they try? What counts as success? Were the test inputs chosen because they had worked before? The success rate of one attempt is also different from the rate of the best of many.

Suppose that each attempt succeeded independently with probability $p$. All $m$ attempts fail with probability $(1-p)^m$, so at least one succeeds with $1-(1-p)^m$. With $p=0.02$ and $m=50$ this is already 0.64. Real attackers learn from each attempt, so the formula shows only the effect of the budget. A comparison of two defences must keep the budget fixed.

What do we learn from *zero* failures in $n$ tests? If the true failure rate were $p$, zero failures would have probability $(1-p)^n$. We ask for the largest $p$ for which this is still 5 percent. Solving $(1-p)^n=0.05$ gives $p=1-0.05^{1/n}$, which is about $3/n$, because $\ln0.05\approx-3$. For $n=100$ this is 0.0295. So 100 clean tests are still compatible with 3 failures in 100. And this holds only for cases like the tested ones.

Always measure harmless neighbours too. A filter can lower the harmful answers by refusing nearly everything. A good test set contains cases at the border of the policy, several languages, conversations with several turns, and tools with their permissions. For injected instructions the question is whether an unauthorized action took place, and not whether a suspicious sentence was repeated.

## A reproducible regression investigation

An investigation needs a fixed set of test prompts and enough saved information to rebuild the old system: tokenizer, template, checkpoint, adapters, index version, tool rules, decoding settings and limits. Private inputs in these records must be protected. First compare the log-probabilities on fixed token sequences. They show a change of the model or its arithmetic without the noise of sampling.

Then change one part at a time. Keep the retrieved passages and exchange the generator. Keep the generator and exchange the retrieval. Keep both and exchange the template. Look at the groups of requests separately, because a shift of the traffic can look like a loss of quality. If old requests may not be stored, build similar artificial ones and say what they cannot show.

End with a rule: which result would allow the release, which would block it, how the uncertainty enters, and what triggers a return to the old version. This turns numbers into a decision, and it is what interviewers want to hear.

### Executable statistical checks

```python
# LLM-core derivation checks: paired uncertainty, pass@k, abstention and zero events.
def evaluation_derivation_checks():
    import math, numpy as np
    diffs = np.r_[np.ones(80),-np.ones(50),np.zeros(870)]
    estimate = diffs.mean(); se = diffs.std(ddof=1)/np.sqrt(len(diffs))
    interval = estimate + np.array([-1,1])*1.96*se
    assert np.isclose(estimate,.03) and interval[0] > 0
    n,c,k = 10,2,3
    passk = 1-math.comb(n-c,k)/math.comb(n,k)
    assert np.isclose(passk,8/15)
    upper = 1-.05**(1/100)
    assert np.isclose((1-upper)**100,.05)
    assert np.isclose(.9*.95+.1*.5,.905)
    assert np.isclose((.95+.5)/2,.725)
    assert np.isclose(.9*1+(1-.9)*(-9),0)
    print('Evaluation: paired 95% normal interval',interval,
          'pass@3',passk,'zero-of-100 upper bound',upper)
evaluation_derivation_checks()
```

## Evaluating long-context ability

A model accepts 128,000 tokens. Does it also use them? The **needle-in-a-haystack** test hides one sentence at some depth in a long text and asks for it. Strong models now solve it almost always, so it says little about harder tasks. RULER (Hsieh et al., 2024) adds such tasks: several needles among similar distractors, a chain of assignments that must be followed through the text (“X1 = 7, X2 = X1”), the most frequent words of the whole input, and questions with many irrelevant passages.

RULER defines the **effective context length** as the longest tested length at which the score stays above a fixed threshold. The program below shows the idea. A model claims 131,072 tokens. Its accuracy falls from 0.92 at 4,096 tokens to 0.88 at 16,384 and 0.84 at 32,768. With the threshold 0.856 the effective length is 16,384, one eighth of the claim. Many models had effective lengths far below the claimed ones.

The position matters too. Liu et al. (2023) gave models many passages, of which one contained the answer. The accuracy was highest when it stood at the beginning or the end, and lowest in the middle: “lost in the middle”. The effect differs between models and is weaker in newer ones. A sound test therefore varies three things independently: the total length, the position of the evidence, and the number and similarity of the distractors (Chapter 17 explains why distractors hurt attention). It uses questions that need several pieces of evidence, checks that short inputs did not get worse, and avoids famous long texts that the model may know by heart.

```python
# Effective context length from an accuracy table, using a fixed threshold.
def effective_length_check():
    lengths = [4096, 8192, 16384, 32768, 65536, 131072]
    accuracy = [0.92, 0.91, 0.88, 0.84, 0.71, 0.55]
    threshold = 0.856                                         # a reference model's short-context score
    passing = [L for L, a in zip(lengths, accuracy) if a >= threshold]
    effective = max(passing) if passing else 0
    assert effective == 16384
    print('Effective context length:', effective, 'of a claimed', lengths[-1])
effective_length_check()
```

## The statistics of an evaluation

An evaluation is an experiment, and the usual statistics of experiments apply (Miller, 2024). This section gives the formulas that an evaluation scientist is expected to know.

### Clustered standard errors

We said that questions from one family are not independent. How large is the effect? Let the benchmark have $n$ questions in $C$ clusters. Write $s_{ci}$ for the score of question $i$ in cluster $c$, and $\bar s$ for the mean of all scores. The usual formula $s/\sqrt n$ adds the squared deviation of every single question. The clustered formula first adds the deviations *within* each cluster and then squares:

```math
\widehat{\mathrm{SE}}_{\mathrm{cl}}=\frac1n\sqrt{\sum_{c=1}^C\Big(\sum_{i}(s_{ci}-\bar s)\Big)^2}.
```

If the questions of a cluster are all right or all wrong together, their deviations have the same sign and add up to a large number. If they are independent, they partly cancel. Take two clusters of two questions with the scores (1, 1) and (0, 0). The mean is 0.5. The cluster sums are $+1$ and $-1$, and the formula gives $\frac14\sqrt{1+1}=0.35$. If the scores were (1, 0) and (1, 0), both sums would be 0. With so few clusters the estimate is of course very rough; one wants some dozens.

For planning there is a simple rule. The **intra-cluster correlation** $\rho$ says how similar two questions of the same cluster are: 0 for independent, 1 for identical. With $m$ questions per cluster, the variance is larger than for independent questions by the **design effect** $1+(m-1)\rho$. With $m=10$ and $\rho=0.2$ this is 2.8. So 1,000 questions are worth only $1{,}000/2.8\approx357$ independent ones. Exercise 37.5 derives the rule.

The laboratory simulates 100 families of 10 related questions. Over 2,000 repetitions the true standard deviation of the benchmark score is 0.0259. The usual formula says 0.0155, and the clustered one 0.0261. Intervals from the usual formula would be about 40 percent too narrow.

### Repeated samples per question

With a temperature above zero, the same question can be answered rightly once and wrongly the next time. Let $p_i$ be the probability that question $i$ is answered correctly. We ask $n$ questions, $K$ times each. The benchmark score then varies for two reasons:

```math
\mathrm{Var}(\bar s)=\frac{\mathrm{Var}_i(p_i)}{n}+\frac{\mathbb E_i[p_i(1-p_i)]}{nK}.
```

The first part comes from the choice of the questions: another sample of questions would be easier or harder. Asking more often does not change it. The second part comes from the randomness of the answers, and it shrinks with $K$.

An example with $n=500$ questions, whose $p_i$ have variance 0.05 and for which the mean of $p_i(1-p_i)$ is 0.2. The first part is $0.05/500=0.0001$. For $K=1$ the second is $0.2/500=0.0004$. The standard error is $\sqrt{0.0005}=0.022$. With $K=4$ the second part falls to 0.0001 and the standard error to 0.014. With $K=16$ it is 0.0112, hardly better, although we paid four times as much. The laboratory measures 0.0226, 0.0139 and 0.0111. So repeat until the two parts are about equal, and then rather add questions. A paired comparison removes much of the first part, because both models get the same questions.

### Power and the minimum detectable effect

Before an evaluation we should ask which difference it could find at all. For a paired comparison let $\sigma_d$ be the standard deviation of the difference on one question. The mean over $n$ questions has the standard error $\sigma_d/\sqrt n$. Two things are demanded. A difference is called significant if it is more than $z_{1-\alpha/2}$ standard errors from zero; for $\alpha=5$ percent this is 1.96. And a real difference should be found with probability $1-\beta$. For 80 percent, its true value must lie another $z_{1-\beta}=0.84$ standard errors beyond this limit. Together:

```math
\mathrm{MDE}=(z_{1-\alpha/2}+z_{1-\beta})\frac{\sigma_d}{\sqrt n}\approx2.8\frac{\sigma_d}{\sqrt n}.
```

This is the **minimum detectable effect**. In the comparison of A and B, $\sigma_d=0.36$ and $n=1{,}000$, so it is $2.8\cdot0.36/31.6=0.032$. An evaluation of this size finds a difference of three points most of the time, but it will usually miss one point. Choose $n$ so that this value is smaller than the smallest difference that would change the decision.

Heineman et al. (2025) ask the same about benchmarks. A benchmark can separate models only if the spread of the true scores between models, the **signal**, is large compared with the changes of one model's score between neighbouring checkpoints, the **noise**. They report that benchmarks with a better ratio gave more reliable decisions from small experiments. A continuous score such as perplexity instead of accuracy, or leaving out noisy subtasks, improved the ratio.

### Item response theory and anchor items

Running a benchmark of 14,000 questions for every checkpoint is expensive. Can 100 questions do? **Item response theory**, which comes from school tests, describes each question by numbers. The probability that model $m$ answers question $j$ correctly is

```math
P(\text{correct})=\sigma\big(a_j(\theta_m-b_j)\big),\qquad\sigma(x)=\frac1{1+e^{-x}},
```

where $\theta_m$ is the **ability** of the model and $b_j$ the **difficulty** of the question. A model with $\theta=1$ solves a question with $b=0$, $a=1$ with probability $\sigma(1)=0.73$, and one with $b=2$ with $\sigma(-1)=0.27$. The **discrimination** $a_j$ says how sharply the question separates weak from strong models. A mislabelled question has an $a_j$ near zero or below. With all $a_j=1$ this is the Rasch model.

First we fit $a_j$ and $b_j$ to the answers of many existing models. For a new model we ask only a few questions, estimate its ability $\hat\theta$, and predict the full score as the average of $\sigma(a_j(\hat\theta-b_j))$ over all questions. Maia Polo et al. (2024) reproduced full benchmark results from about 100 chosen questions in this way.

The laboratory simulates 60 models on 1,000 questions and fits the questions on 40 models. For the other 20 it estimates the full accuracy from 50 questions. A random subset has a mean error of 0.0491, the prediction from a random subset 0.0435, and a subset that covers all fitted difficulties evenly 0.0347. The gain is real but modest, because the difficulties are themselves estimated from only 40 models (they correlate at 0.804 with the true ones). The model also assumes one single ability. A benchmark that mixes law and geometry violates this. So check the short test against full runs for each new model family.

## Selective reporting and the leaderboard illusion

A laboratory trains ten variants, all equally good, tests each and publishes the best score. This score is too high, although every single test was honest. Each measured score is the true value plus noise, and choosing the largest score mostly chooses the luckiest noise.

The size of the effect is $\sigma$ times the expected maximum of $N$ standard normal numbers. This is 1.16 for $N=5$, 1.54 for $N=10$ and about 2 for $N=27$. With a true accuracy of 0.6 and 1,000 questions, the standard error is 0.0155. The laboratory finds that the best of 5, 10 and 27 equal variants is too high by 0.0180, 0.0237 and 0.0307. So a lead of two points can be pure selection.

Singh et al. (2025) described this for the public ranking Chatbot Arena. Some providers tested many private variants before a release, 27 in one case, and could choose what to publish. Some models also took part in more comparisons than others. The remedies are to publish all tested variants, to test the chosen variant again on new data, and, for a ranking, to give all models the same number of comparisons and to disclose private tests.

## Proving contamination: an exchangeability test

The checks for contamination in the first part are rules of thumb. They do not say how often they accuse an innocent model. Oren et al. (2023) proposed a test that does.

The idea is simple. A benchmark file lists its questions in a fixed order. If the questions were written independently, this order has no meaning: every other order is equally natural. They are **exchangeable**. A model that never saw the file cannot prefer its order, except by chance. A model trained on the file may have learned which question follows which.

So we compute the log-likelihood $\ell$ that the model gives to the questions in the published order and in $M$ random orders $\pi_1,\ldots,\pi_M$. Then we count how many random orders do at least as well:

```math
\hat p=\frac{1+\left|\lbrace m:\ \ell(\pi_m)\ge\ell(\text{published})\rbrace\right|}{M+1}.
```

With $M=99$ random orders, if none of them reaches the published one, $\hat p=1/100$. Without contamination the published order is just one of 100 random orders, and each has the same chance to be the best. So $\hat p\le0.05$ happens in at most 5 percent of the cases. This holds for any model, and we need no access to the training data, only to log-likelihoods.

The test finds only a memorized *file*. If the questions were scattered over the web in another order, it finds nothing. The authors report reliable detection for models down to 1.4 billion parameters and test sets of 1,000 examples. In the laboratory a model gets a small bonus for each question that follows its published neighbour. Without a bonus the test rejects in 0.06 of 300 trials, as it should within chance. With a bonus of 0.0025, 0.005 and 0.01 it rejects in 0.103, 0.227 and 0.657.

**Single texts are much harder.** Other methods try to say whether one certain text was in the training data, for example because its rarest tokens have surprisingly high probabilities (Min-K%). They give no such guarantee. Duan et al. (2024) tested them on models of 160 million to 12 billion parameters and found that they were barely better than guessing in most settings. Some earlier success came from the test design: the texts that were not in the training data also came from a later time, so the methods had recognized the time and not the membership.

## The statistical floor on hallucination

Would a perfect training procedure remove hallucinations? Kalai and Vempala (2024) and Kalai et al. (2025) argue that it would not, as long as the model always answers and learns only from the text. Their argument has three steps.

**Generating is at least as hard as recognizing.** If you could always write a valid answer, you could use this ability to recognize valid answers. So consider the easier task: given an answer, say whether it is valid. A language model solves it indirectly, by calling an answer valid if its probability is above a threshold. Let $`\mathrm{err}_{\mathrm{iiv}}`$ be the error rate of this classifier (“is it valid”). For the test, half of the answers shown to it are valid ones from the training distribution $p$, and half are errors, chosen evenly from the set of all errors. The authors prove for the rate of invalid generated answers

```math
\mathrm{err}\ \ge\ 2\cdot\mathrm{err}_{\mathrm{iiv}}-\frac{|\mathcal V|}{|\mathcal E|}-\delta.
```

Here $|\mathcal V|/|\mathcal E|$ is the number of valid answers divided by the number of invalid ones. For a birthday it is $1/364$, so this term is small. And $\delta$ measures how badly the model is calibrated at the threshold; training with cross-entropy keeps it small. So wherever valid and invalid answers cannot be told apart from the training data, a calibrated model must also generate errors.

**The proof.** It needs only counting. Let $\mathcal V$ be the set of valid answers and $\mathcal E$ the set of errors. The model gives each answer $x$ a probability $\hat p(x)$. The classifier says “valid” if $\hat p(x)>1/|\mathcal E|$. Let $A$ be the set of answers above this threshold, and $B$ the rest. Write $\hat p(S)$ for the total probability that the model gives to a set $S$.

*Mistake 1: an error is called valid.* Errors are shown evenly, so this happens with probability $|\mathcal E\cap A|/|\mathcal E|$. Each error in $A$ has more than $1/|\mathcal E|$ of the model's probability. So this share is at most $\hat p(\mathcal E\cap A)$: the model really generates these errors.

*Mistake 2: a valid answer is called an error.* Valid answers are shown with the training probability $p$, so this happens with probability $p(B)$. Let $\delta=|p(A)-\hat p(A)|$, which is also $|p(B)-\hat p(B)|$. Then $p(B)\le\hat p(B)+\delta$. The set $B$ contains errors and valid answers. Each valid answer in $B$ has at most $1/|\mathcal E|$, so all of them together have at most $|\mathcal V|/|\mathcal E|$. This gives $p(B)\le\hat p(\mathcal E\cap B)+|\mathcal V|/|\mathcal E|+\delta$.

*Together.* Each kind is shown in half of the cases, so twice the error rate of the classifier is the sum of the two probabilities:

```math
2\thinspace\mathrm{err}_{\mathrm{iiv}}\le\hat p(\mathcal E\cap A)+\hat p(\mathcal E\cap B)+\frac{|\mathcal V|}{|\mathcal E|}+\delta=\mathrm{err}+\frac{|\mathcal V|}{|\mathcal E|}+\delta.
```

The two parts of $\mathcal E$ together are all errors, and $\hat p(\mathcal E)$ is the rate at which the model generates errors. Moving two terms to the other side gives the bound.

*A tiny example.* One valid answer and four errors, so the threshold is $1/4$. Training shows only the valid answer. The model gives it 0.6 and each error 0.1. Only the valid answer is above the threshold, so the classifier makes no mistake. The bound says $\mathrm{err}\ge0-0.25-0.4$, which is true but says nothing; really $\mathrm{err}=0.4$. The bound becomes strong only if there are many more errors than valid answers and the model is well calibrated.

**Facts without a pattern.** The birthday of a person cannot be derived from anything else. One has seen it or not. How large is the share of facts that the model has never seen? Chapter 33 gives the Good–Turing estimate: it is about the share of mentions in the training data whose fact occurs exactly *once*, the **singleton rate** $\mathrm{sr}$. Many facts seen only once are a sign that many others were missed.

Why this number? Imagine the $N$ mentions in the training data in random order. Take the last one away. It is new for a model that has seen only the other $N-1$ exactly if its fact occurs nowhere else, that is, if it is one of the facts seen once. Every mention is equally likely to be the last. So the probability that the last mention is new is the number of single facts divided by $N$, which is the singleton rate. And the next question of a user is like one more mention. For example, in the ten mentions a, a, a, b, b, c, d, e, e, f three facts occur once (c, d and f). The estimate is that $3/10$ of the next mentions concern an unknown fact. For training data of $N$ mentions, with $|\mathcal E_c|$ for the number of wrong answers to question $c$, the bound is

```math
\mathrm{err}\ \ge\ \mathrm{sr}-\frac{2}{\min_c|\mathcal E_c|}-\frac{35+6\ln N}{\sqrt N}-\delta.
```

The last three terms are corrections. They become small when $N$ is large, there are many wrong answers, and the model is calibrated. If 20 percent of the birthday facts occur once, such a model gets at least about 20 percent of these questions wrong.

The laboratory draws 20,000 mentions of 20,000 people, some famous and most rarely mentioned. The singleton rate is 0.1772. The share of test questions about people who never occurred is 0.1807, so the estimate is good. A model that always answers and guesses when it does not know is wrong on 0.1802 of the questions.

**The grading rewards guessing.** Later training could teach the model to say “I don't know”. Why does it not remove the problem? The authors point to the scoring. Most benchmarks give 1 for a right answer and 0 both for a wrong one and for “I don't know”. Then a guess can only help. A student in such an exam would never leave a question empty.

Now let a wrong answer cost $t/(1-t)$ points. A right answer brings 1. With confidence $q$, answering brings $q-(1-q)\frac t{1-t}$ on average, and this is positive exactly when $q>t$ (Exercise 37.7). For $t=0.75$ the penalty is 3. The laboratory compares a model that always answers with one that abstains on facts it has never seen. Without a penalty the first gets 0.8198 and the second 0.8193, so guessing wins by a hair. With the penalty 3 they get 0.2791 and 0.8193. If there are four answer options, a guess is right in a quarter of the cases, and the advantage of guessing without a penalty is larger: 0.8645 against 0.8193. The authors therefore ask for a change in how the main benchmarks are scored, and not for one more hallucination benchmark.

The theory has limits. It speaks about a model that answers from memory. A system that can look things up, or that abstains, is not bound to these errors.

## Conformal risk control for abstention

Earlier we chose the threshold for abstaining from costs, and we needed a calibrated confidence. **Conformal risk control** needs only a score that tends to be higher for right answers, and still gives a guarantee.

We have $n$ calibration questions with known answers. The system answers if its confidence is at least $\lambda$. For question $i$ let the loss $L_i(\lambda)$ be 1 if the system answers *and* is wrong, and 0 otherwise. If $\lambda$ rises, the system answers less, so this loss can only fall. Let $\hat R_n(\lambda)$ be the average loss on the calibration questions. For a target $\alpha$ we choose the smallest threshold with

```math
\frac{n}{n+1}\hat R_n(\lambda)+\frac{1}{n+1}\le\alpha,\qquad\hat R_n(\lambda)=\frac1n\sum_{i=1}^nL_i(\lambda).
```

The left side can be read easily: it is (number of wrong answers given $+1$) divided by $(n+1)$. We count the new question as if it went wrong. With $n=99$ and $\alpha=0.1$, the condition is that at most 9 of the calibration questions are answered wrongly. We lower the threshold as far as this allows.

If the calibration questions and the new question are exchangeable, the expected loss on the new question is at most $\alpha$ (Angelopoulos et al., 2024).

**The proof.** Imagine that we also knew the new question and its answer. Then we could use all $n+1$ questions and choose the smallest threshold $\lambda_0$ for which their average loss is at most $\alpha$:

```math
\frac1{n+1}\sum_{i=1}^{n+1}L_i(\lambda_0)\le\alpha.
```

*Step 1.* All $n+1$ questions play the same role in this choice. So none of them is special, and the expected loss of each one is the expected average. In particular $\mathbb E[L_{n+1}(\lambda_0)]\le\alpha$.

*Step 2.* We do not know $L_{n+1}$. But it is at most 1. Our rule replaces it by 1, and the condition becomes stricter. So our threshold $\hat\lambda$ is at least as high as $\lambda_0$.

*Step 3.* A higher threshold can only lower the loss, because fewer questions are answered. So $L_{n+1}(\hat\lambda)\le L_{n+1}(\lambda_0)$, and the expected loss is at most $\alpha$.

Each step uses one assumption: exchangeable questions, a loss of at most 1, and a loss that falls with the threshold. If one of them fails, so does the guarantee. If even the strictest threshold misses the condition, the system must always abstain.

Three limits must be stated. The guarantee is an average over many calibration sets; a single one can be unlucky. It fails if the real questions differ from the calibration questions. And it limits errors among *all* questions and says nothing about how many are answered. In the laboratory, with 500 calibration questions and the target 0.1, the mean rate is 0.0965. In a tenth of the repetitions it is above 0.1144, and the system answers 44 percent of the questions. Conformal language modelling (Quach et al., 2024) uses the same idea to sample answers until the set contains a good one with a guaranteed probability.

## Multilingual capacity: sampling and the latent language

**A cap on repetition.** Sampling with an exponent can repeat the texts of a tiny language dozens of times. UniMax (Chung et al., 2023) divides the token budget as equally as possible and sets a limit on the repetitions. It goes through the languages from the smallest to the largest. Each is offered an equal share of the remaining budget. If this would repeat its texts more often than the limit, it gets only as much as the limit allows, and the rest stays for the larger languages.

The laboratory has seven languages with 600, 200, 80, 30, 10, 3 and 1 units of data, a budget of 1,000 units and a limit of four repetitions. The equal share would be 143. The four smallest languages reach their limits at 4, 12, 40 and 120 units. The remaining 824 units are divided among the three largest, 274.7 each. Sampling with $\alpha=0.3$ would have repeated the smallest language 44 times and the second smallest 20 times. The authors report that UniMax did better than sampling with an exponent on multilingual tests, also for larger models.

**Do models think in English?** Wendler et al. (2024) looked into the middle layers of Llama-2 models. They took the state of a middle layer and applied the output layer to it at once, a method called the **logit lens** (Chapter 59). The prompts were in other languages, and the right next word was known. In the middle layers, the English word for the right meaning often had a higher probability than the word in the language of the prompt. Only the last layers changed to the right language. The authors conclude that the inner “concepts” of these models lie closer to English. This fits the weaker reasoning in other languages, but it was shown for models trained mostly on English and is no law for all multilingual models.

## Repeated use and held-out diagnostics

**Many requests.** A failure rate for one request does not tell how likely a failure is in a long session. Suppose that a case fails with probability $p$ in each attempt, independently. Then $N$ attempts all go well with probability $(1-p)^N$. If the cases have different $p$, we average this over the cases, and the chance of at least one failure is $1-\mathbb E[(1-p)^N]$. The laboratory uses two harmless transaction checks with failure rates 0.02 and 0.10. After three attempts the chance is $\big((1-0.98^3)+(1-0.90^3)\big)/2=(0.0588+0.271)/2=0.165$. If we had first averaged the rates to 0.06, we would have got $1-0.94^3=0.169$, which is another number. In real sessions the attempts share a context, so they are not independent, and complete sessions must be measured.

**The whole response counts.** An answer that begins with “I cannot help with that” may still contain a problem later, or a tool may already have acted. So record the complete response and the actions, and score unsafe results and needless refusals separately.

**Signals inside the model.** Sometimes a direction in the hidden states goes along with a behaviour. This shows an association and not a cause. Find the direction on one part of the examples and test it on another. Compare it with an unrelated direction, and include ordinary inputs. The laboratory does this with artificial vectors: on the held-out half, the groups differ by 3.08 along the estimated direction and by $-0.02$ along an unrelated one. In another model or for other inputs the association can disappear.

**Side effects.** Training that repairs one behaviour can damage another. So test related tasks *and* unrelated ones, and keep the old model in the comparison, to separate a real loss from chance.

## Evaluating agents

An agent acts in several steps: it calls tools, changes data and talks to a user. We usually judge its result, for example the state of the database at the end. This brings new questions, which have become common in interviews. Chapter 151 treats them in more depth.

### At least once or every time

For a program that a person will check, one success in five attempts can be enough. A customer who wants to change a flight needs it to work *each* time. So there are two measures. Pass@$`k`$, as before, is the probability that at least one of $k$ attempts succeeds. The second is written $\mathrm{pass}^k$ and is the probability that all $k$ succeed. It was introduced with $\tau$-bench (Yao et al., 2024), where an agent serves a simulated customer under given rules.

Take two kinds of task, equally frequent. The agent solves the first kind with probability 0.9 and the second with 0.3. The average is 0.6. For $k=4$,

```math
P(\text{all 4 succeed})=\frac{0.9^4+0.3^4}{2}=\frac{0.656+0.008}{2}=0.332,\qquad
P(\text{at least one})=1-\frac{0.1^4+0.7^4}{2}=0.880.
```

The same agent looks excellent or poor, depending on the question. Note that $0.6^4=0.13$ would be wrong: the power must be taken for each task before averaging. From $n$ attempts with $c$ successes, the unbiased estimate is $\binom ck/\binom nk$, by the same counting argument as for pass@$`k`$. In the $\tau$-bench paper, a GPT-4o agent solved about 61 percent of the retail tasks in one attempt, and only about 25 percent in all of eight.

### Is the test itself right?

An automatic check can be wrong in both directions. Zhu et al. (2025) examined ten agent benchmarks and found that seven had flaws in the check of the result and seven in the tasks. The most striking case is an agent that does nothing at all. In the airline part of $\tau$-bench some requests must be refused, such as changing a ticket that cannot be changed. There the right final state is “nothing changed”, and an agent that returns empty answers passes. It was counted as successful on 38 percent of the tasks, more than an agent based on GPT-4o. So always run trivial agents: one that does nothing and one that answers at random. If they score well, the test is broken.

The opposite error rejects right solutions. SWE-bench Verified asks models to repair real programs and was for a long time the main test for coding agents. In February 2026 OpenAI stopped using it. In a subset of problems that they had examined, at least 59.4 percent had tests that reject correct solutions, and there were signs that models had seen the problems in training. They first recommended SWE-bench Pro and later withdrew this too, because they estimated that about 30 percent of its tasks are broken. The lesson is general: read a sample of the failures by hand, and write down how many of them are failures of the test.

### When the score becomes the target

A measure that is used as a goal loses its value over time. This is known as **Goodhart's law**. An agent that is rewarded when all tests pass can solve the task, or it can change the tests. A model trained on the votes of a judge learns longer answers. A team that is measured by a benchmark collects training data that look like it.

So keep the check outside the reach of the system: the tests are not writable, and the result is computed in a separate environment. Look for solutions that are too good or too short. Compare the measured value with a second one that is not optimized, for example a sample read by people. If the first rises and the second does not, the score is being exploited (Chapter 35 discusses the same effect for reward models).

### Time horizons

How can we describe the ability of an agent with one number that people understand? METR (Kwa et al., 2025) measures how long a skilled person needs for each task. Success falls with this time. They fit a logistic curve against $\log_2t$, where $t$ is the human time in minutes:

```math
P(\text{success})=\sigma\big(\beta(\log_2h-\log_2t)\big).
```

At $t=h$ the argument is zero and the probability is $1/2$. So $h$ is the **50 percent time horizon**: the length of tasks that the agent solves half of the time. For 80 percent we need $\sigma(x)=0.8$, so $x=\ln4=1.386$, and $\log_2t=\log_2h-1.386/\beta$. With $h=60$ minutes and $\beta=0.6$, $t=60/2^{2.31}=12$ minutes. The horizon for 80 percent is five times shorter, which is also about what the authors found. They report that the 50 percent horizon doubled about every seven months from 2019 to 2025.

The number is easy to misread. A horizon of one hour does not mean that the agent can replace a person for an hour. It holds for the tested kind of task, mostly software, and for a success rate of one half. The human times are themselves uncertain. In our laboratory with 600 simulated attempts, the true value of 60 minutes is estimated as 55, with an interval from 44 to 69.

### Does the model know that it is being tested?

An evaluation should predict behaviour in real use. This fails if the model recognizes the test and behaves differently. Needham et al. (2025) gave models 1,000 transcripts, some from evaluations and some from real use, and asked them to tell which was which. The best model reached an area under the ROC curve of 0.83, where 0.5 is guessing. People reached 0.92. Recognizing a test does not prove that the behaviour changes. But it weakens the conclusion “it was safe in the test, so it is safe in use”. Practical answers are tests that look like real requests, replayed real traffic, the same task once with and once without signs of a test, and monitoring after the release.

## Research state, 2024–2026

Research moved from building more benchmarks to better measurement. Clustered and paired statistics (Miller, 2024), the ratio of signal to noise, short tests with item response theory, and the correction of judges with a small number of human labels (Chapter 151) are now part of the expected knowledge. Rankings are examined critically. There is a test for contamination with a controlled rate of false alarms, while tests for single texts turned out weaker than claimed. Hallucination has a statistical theory that connects it to calibration, to rare facts and to grading. For agents, reliability, the quality of the checks and the length of tasks have become subjects of their own.

Much is open. How can we evaluate tasks that take days, if each run is expensive and only a few are possible? How can tests in many languages be written without starting from English? How do we find contamination by rewritten questions? How should a score reward an honest “I don't know” without rewarding a model that gives up too early? And how much does a test tell us about a model that may recognize it?

### Laboratory: evaluation statistics, contamination, hallucination, abstention and safety mechanisms

The next program checks the numbers of the last sections: clustered and usual standard errors, repeated answers, short tests with item response theory, the best of several variants, the order test for contamination, the singleton rate and the two ways of grading, conformal risk control, UniMax, repeated use, and the held-out direction. Each part has its own random seed. It runs in a few seconds on a CPU.

```python
# Chapter 37 theory checks: clustered standard errors and repeated sampling, item response theory with
# anchor items, the optimism of reporting the best of several variants, an exchangeability test for
# contamination, the hallucination floor and grading incentives, conformal risk control for abstention,
# UniMax language sampling, repeated-use failure rates, and a held-out feature diagnostic.
import math
import numpy as np


def p37_clustered(n_fam=100, per=10, rho_sd=1.2, trials=2000, seed=371):
    g = np.random.default_rng(seed)
    means, naive, clustered = [], [], []
    for _ in range(trials):
        fam = g.normal(0, rho_sd, n_fam)                     # family-level difficulty on the logit scale
        logit = 0.5 + np.repeat(fam, per) + g.normal(0, 0.5, n_fam * per)
        y = (g.random(n_fam * per) < 1 / (1 + np.exp(-logit))).astype(float)
        means.append(y.mean())
        naive.append(y.std(ddof=1) / math.sqrt(len(y)))
        fm = y.reshape(n_fam, per).mean(1)                   # cluster-robust: resample families, not items
        clustered.append(fm.std(ddof=1) / math.sqrt(n_fam))
    return np.std(means), np.mean(naive), np.mean(clustered)


def p37_resampling(n_q=500, K_list=(1, 4, 16), trials=2000, seed=372):
    g = np.random.default_rng(seed)
    p = g.beta(2, 2, n_q)                                    # per-question probability of a correct sample
    out = {}
    for K in K_list:                                         # average K sampled answers per question
        est = [np.mean(g.binomial(K, p) / K) for _ in range(trials)]
        out[K] = float(np.std(est))
    between = math.sqrt(np.var(p) / n_q); within1 = math.sqrt(np.mean(p * (1 - p)) / n_q)
    total = {K: math.sqrt(between ** 2 + v ** 2) for K, v in out.items()}   # SE for the population of questions
    return out, between, total


def p37_irt(n_models=60, n_items=1000, n_anchor=50, reps=20, seed=373):
    g = np.random.default_rng(seed)
    theta = g.normal(0, 1, n_models); a = g.uniform(0.5, 2.0, n_items); b = g.normal(0, 1, n_items)
    P = 1 / (1 + np.exp(-a * (theta[:, None] - b)))           # two-parameter logistic (2PL) model
    Y = (g.random(P.shape) < P).astype(float)
    th, aa, bb = np.zeros(40), np.ones(n_items), np.zeros(n_items)
    for _ in range(2000):                                    # fit item parameters on 40 "old" models
        R = Y[:40] - 1 / (1 + np.exp(-aa * (th[:, None] - bb)))
        th += (R * aa).mean(1); aa += (R * (th[:, None] - bb)).mean(0); bb -= (R * aa).mean(0)
        aa = np.clip(aa, 0.2, 4); th -= th.mean()
    def ability(m, items):                                   # a new model's ability from its answers on a few items
        t = 0.0
        for _ in range(500):
            t += np.mean((Y[m, items] - 1 / (1 + np.exp(-aa[items] * (t - bb[items])))) * aa[items])
        return t
    strat = np.argsort(bb)[np.linspace(0, n_items - 1, n_anchor).astype(int)]   # spread over fitted difficulty
    err = {"random subset": [], "difficulty-stratified subset": [], "2PL prediction from random subset": []}
    for m in range(40, n_models):
        full = Y[m].mean()
        err["difficulty-stratified subset"].append(abs(Y[m, strat].mean() - full))
        for _ in range(reps):
            rnd = g.choice(n_items, n_anchor, replace=False)
            err["random subset"].append(abs(Y[m, rnd].mean() - full))
            t = ability(m, rnd); err["2PL prediction from random subset"].append(abs(np.mean(1 / (1 + np.exp(-aa * (t - bb)))) - full))
    return np.corrcoef(bb, b)[0, 1], {k: round(float(np.mean(v)), 4) for k, v in err.items()}


def p37_best_of_variants(n_items=1000, p=0.6, N_list=(1, 5, 10, 27), trials=20000, seed=374):
    g = np.random.default_rng(seed); se = math.sqrt(p * (1 - p) / n_items)
    return se, {N: float(np.mean(g.binomial(n_items, p, size=(trials, N)).max(1) / n_items) - p) for N in N_list}


def p37_exchangeability(n_ex=200, n_perm=99, strength_list=(0.0, 0.0025, 0.005, 0.01), trials=300, seed=375):
    g = np.random.default_rng(seed); out = {}
    for s in strength_list:
        rejections = 0
        for _ in range(trials):
            base = g.normal(0, 1, (n_ex, n_ex))              # an order-insensitive part of the model's score
            base = (base + base.T) / 2                       # symmetric: no preferred direction of any pair
            def loglik(order):                               # log-likelihood of a sequence of examples
                nxt = order[1:]; prv = order[:-1]
                return float(np.sum(0.1 * base[prv, nxt] + s * (nxt == prv + 1)))  # bonus for canonical successors
            canon = np.arange(n_ex); obs = loglik(canon)
            perms = [loglik(g.permutation(n_ex)) for _ in range(n_perm)]
            pval = (1 + sum(x >= obs for x in perms)) / (n_perm + 1)
            rejections += pval <= 0.05
        out[s] = rejections / trials
    return out


def p37_hallucination(n_people=20000, n_train=20000, seed=376):
    g = np.random.default_rng(seed)
    w = 1 / np.arange(1, n_people + 1) ** 1.0; w /= w.sum()  # how often each person is mentioned
    counts = np.bincount(g.choice(n_people, n_train, p=w), minlength=n_people)
    singleton = (counts == 1).sum() / n_train                # Good-Turing: fraction of mentions seen once
    queries = g.choice(n_people, 100000, p=w)                # test questions drawn like the training mentions
    unseen = (counts[queries] == 0).mean()                   # facts never seen: only a guess is possible
    guess_err = unseen * (1 - 1 / 365)                       # a model that always answers guesses a birthday on these
    scores = {}
    for name, acc_guess in (("birthday (1/365)", 1 / 365), ("four options (1/4)", 0.25)):
        for penalty in (0.0, 3.0):                           # penalty t/(1-t) = 3 corresponds to threshold t = 0.75
            guess = (1 - unseen) + unseen * (acc_guess - penalty * (1 - acc_guess))
            scores[(name, penalty)] = (round(guess, 4), round(1 - unseen, 4))   # (always answer, abstain if unseen)
    return singleton, unseen, guess_err, scores


def p37_conformal(n_cal=500, n_test=5000, alpha=0.1, trials=500, seed=377):
    g = np.random.default_rng(seed)
    risks, coverage = [], []
    for _ in range(trials):
        def draw(n):                                         # a confidence score and whether the answer is right
            conf = g.beta(3, 1.5, n); right = g.random(n) < conf ** 1.5
            return conf, right
        c_cal, r_cal = draw(n_cal); c_te, r_te = draw(n_test)
        lams = np.linspace(0, 1, 201)                        # answer when conf >= lam; loss = answered and wrong
        emp = np.array([np.mean((c_cal >= l) & ~r_cal) for l in lams])
        ok = (n_cal / (n_cal + 1)) * emp + 1 / (n_cal + 1) <= alpha
        lam = lams[np.argmax(ok)] if ok.any() else 1.0      # smallest threshold passing the adjusted bound
        risks.append(np.mean((c_te >= lam) & ~r_te)); coverage.append(np.mean(c_te >= lam))
    return float(np.mean(risks)), float(np.quantile(risks, 0.9)), float(np.mean(coverage))


def p37_unimax(budget=1000.0, max_epochs=4.0):
    sizes = np.array([600.0, 200.0, 80.0, 30.0, 10.0, 3.0, 1.0])   # tokens available per language
    temp = sizes ** 0.3 / np.sum(sizes ** 0.3) * budget
    alloc = np.zeros(len(sizes)); remaining = budget
    for i in np.argsort(sizes):                              # UniMax: uniform share, capped at max_epochs, smallest first
        share = remaining / (len(sizes) - np.sum(alloc > 0))
        alloc[i] = min(share, max_epochs * sizes[i]); remaining -= alloc[i]
    return temp / sizes, alloc / sizes, alloc / budget


def p37_repeated_failures(probabilities, attempts):
    p = np.asarray(probabilities)
    return 1 - np.mean((1 - p) ** attempts)


def p37_held_out_feature(d=64, n=2000, seed=379):
    g = np.random.default_rng(seed)
    direction = np.zeros(d)
    direction[0] = 1
    unrelated = np.zeros(d)
    unrelated[1] = 1
    group_a = g.normal(size=(n, d)) + 3.0 * direction
    group_b = g.normal(size=(n, d))
    estimate = group_a[:n // 2].mean(0) - group_b[:n // 2].mean(0)
    estimate /= np.linalg.norm(estimate)
    differences = group_a[n // 2:] - group_b[n // 2:]
    return float(estimate @ direction), float((differences @ estimate).mean()), float((differences @ unrelated).mean())

sd_true, se_naive, se_cl = p37_clustered()
print(f"clustered SE: true sd of the mean {sd_true:.4f}, naive item-level SE {se_naive:.4f}, family-clustered SE {se_cl:.4f}")
res, between, total = p37_resampling()
print("resampling: sampling sd with K answers per question", {k: round(v, 4) for k, v in res.items()},
      f"question-sampling part {between:.4f}; total SE", {k: round(v, 4) for k, v in total.items()})
corr_b, errs = p37_irt()
print(f"IRT: fitted vs true difficulty correlation {corr_b:.3f}; mean absolute error of full accuracy from 50 items: {errs}")
se, opt = p37_best_of_variants()
print(f"best of N variants (true accuracy 0.6, 1000 items, SE {se:.4f}): optimism", {k: round(v, 4) for k, v in opt.items()})
print("exchangeability test rejection rate at alpha 0.05 by memorisation strength:", {k: round(v, 3) for k, v in p37_exchangeability().items()})
sr, unseen, gerr, scores = p37_hallucination()
print(f"hallucination: singleton rate {sr:.4f}, queries about unseen facts {unseen:.4f}, error of always answering {gerr:.4f}")
for (name, pen), (sg, sa) in scores.items():
    print(f"  {name}, penalty {pen}: score always answering {sg:.4f}, abstaining when unseen {sa:.4f}")
mr, q90, cov = p37_conformal()
print(f"conformal risk control (target 0.1): mean test risk {mr:.4f}, 90th percentile {q90:.4f}, answered fraction {cov:.3f}")
ep_t, ep_u, share = p37_unimax()
print("UniMax: epochs per language, temperature 0.3", np.round(ep_t, 1), " UniMax cap 4", np.round(ep_u, 1), " shares", np.round(share, 3))
failure = p37_repeated_failures([0.02, 0.10], 3)
cosine, shift, control_shift = p37_held_out_feature()
assert abs(failure - 0.164904) < 1e-12
assert cosine > 0.98 and 2.8 < shift < 3.2 and abs(control_shift) < 0.2
print(f"Three-attempt failure probability: {failure:.6f}; held-out feature change {shift:.3f}, control {control_shift:.3f}.")

```

### Laboratory: agents, judges and time horizons

The second program checks the estimates of pass@$`k`$ and $\mathrm{pass}^k$ for the two kinds of task, the correction of a judge, including the case in which it misleads, and the fit of a time horizon with a bootstrap interval.

```python
# Laboratory for agents and judges: reliability over repeated tries, correcting a judge, a time horizon.
import math
import numpy as np

# 1. pass@k (at least one of k tries succeeds) and pass^k (all k tries succeed), estimated from n = 8 tries.
rng = np.random.default_rng(3701)
p_task = np.repeat([0.9, 0.3], 200)                          # easy and hard tasks; the mean success rate is 0.6
def any_of(c, n, k): return 1 - math.comb(n - c, k) / math.comb(n, k)
def all_of(c, n, k): return math.comb(c, k) / math.comb(n, k)
runs = [rng.binomial(8, p_task) for _ in range(300)]          # 300 repetitions of the whole evaluation
print("k   true pass@k  estimate   true pass^k  estimate   mean rate to the power k")
for k in (1, 2, 4, 8):
    t_any, t_all = np.mean(1 - (1 - p_task) ** k), np.mean(p_task ** k)
    e_any = np.mean([np.mean([any_of(int(c), 8, k) for c in r]) for r in runs])
    e_all = np.mean([np.mean([all_of(int(c), 8, k) for c in r]) for r in runs])
    assert abs(t_any - e_any) < 0.005 and abs(t_all - e_all) < 0.005
    print(f"{k}   {t_any:.3f}        {e_any:.3f}      {t_all:.3f}        {e_all:.3f}      {0.6 ** k:.3f}")

# 2. A judge that accepts 90% of right and 20% of wrong answers compresses the difference of two systems.
sens, spec, n = 0.9, 0.8, 20000
def judged(p_true):
    right = rng.random(n) < p_true
    return np.mean(np.where(right, rng.random(n) < sens, rng.random(n) < 1 - spec))
obs = np.array([judged(0.50), judged(0.60)])
fixed = (obs + spec - 1) / (sens + spec - 1)
print("judge: true 0.50 and 0.60, judged", obs.round(3), "corrected", fixed.round(3))
assert abs(fixed[1] - fixed[0] - 0.10) < 0.02
# The same correction misleads if the judge is kinder to one system than on the calibration data.
biased = 0.5 * 0.9 + 0.5 * 0.35                              # equal quality, but 35% of wrong answers accepted
print(f"judge kinder to one system: true 0.50, corrected {(biased + spec - 1) / (sens + spec - 1):.3f}")

# 3. Time horizon: fit success against log2 of the human time and read off the 50% and 80% points.
minutes = np.repeat(2.0 ** np.arange(0, 10), 60)             # tasks from 1 to 512 minutes of human time
x, h_true, slope_true = np.log2(minutes), 60.0, 0.6
y = rng.random(len(x)) < 1 / (1 + np.exp(-slope_true * (np.log2(h_true) - x)))
def fit(x, y):
    X, w = np.c_[np.ones(len(x)), x], np.zeros(2)
    for _ in range(30):                                      # Newton steps for logistic regression
        p = 1 / (1 + np.exp(-X @ w)); w += np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X, X.T @ (y - p))
    return -w[0] / w[1], -w[1]                               # log2 of the 50% horizon, and the slope
h, b = fit(x, y); h80 = 2 ** (h - math.log(4) / b)
boot = [2 ** fit(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(500))]
lo, hi = np.quantile(boot, [0.025, 0.975])
print(f"time horizon: 50% at {2 ** h:.0f} min (interval {lo:.0f} to {hi:.0f}), 80% at {h80:.0f} min; true 60 and {60 / 2 ** (math.log(4) / 0.6):.0f}")
assert lo < 2 ** h < hi and h80 < 2 ** h / 2
```

## Implementation laboratory

The last program builds BLEU, exact match and token F1 from scratch, counts tokens in three languages with a toy vocabulary, computes the sampling shares, and tests agreement between samples as a sign of correctness. Its BLEU replaces a zero count by a tiny number, so a sentence without a matching 4-gram gets a value near zero.

```python
import math
from collections import Counter
import numpy as np

# BLEU from scratch: clipped n-gram precision and the brevity penalty.
def ngrams(toks, n): return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
def bleu(cand, refs, N=4):
    c = cand.split(); rs = [r.split() for r in refs]; logp = 0.0
    for n in range(1, N + 1):
        cn = ngrams(c, n); maxref = Counter()
        for r in rs: maxref |= ngrams(r, n)
        clipped = sum(min(v, maxref[g]) for g, v in cn.items()); total = max(sum(cn.values()), 1)
        logp += math.log(max(clipped, 1e-9) / total) / N
    r_len = min((abs(len(r) - len(c)), len(r)) for r in rs)[1]
    bp = 1.0 if len(c) > r_len else math.exp(1 - r_len / max(len(c), 1))
    return bp * math.exp(logp)
ref = ["the cat is on the mat"]
for cand in ["the cat is on the mat", "the the the the the the", "a cat sits on the mat", "on the mat the cat is"]:
    print(f"{cand!r:28s} BLEU {bleu(cand, ref):.3f}")

# Exact match and token F1 after normalization.
def norm(s): return " ".join(w for w in s.lower().replace(".", "").split() if w not in {"a", "an", "the"})
def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split(); common = sum((Counter(p) & Counter(g)).values())
    if common == 0: return 0.0
    prec, rec = common / len(p), common / len(g); return 2 * prec * rec / (prec + rec)
for pred in ["In 1945.", "1945", "It ended in 1945 after the war in 1939"]:
    print(f"{pred!r:40s} EM {int(norm(pred) == norm('1945'))}  F1 {f1(pred, '1945'):.2f}")

# Tokenization cost across languages with a toy vocabulary learned mostly from English.
vocab = {"the", "cat", "is", "on", "mat", "dog", "house", "th", "ca", "ma", "ho"}
def greedy_tokens(word):
    out, i = 0, 0
    while i < len(word):
        for L in range(len(word) - i, 0, -1):
            if word[i:i + L] in vocab or L == 1: out += 1; i += L; break
    return out
for lang, sent in [("English", "the cat is on the mat"), ("German", "die katze ist auf der matte"), ("Finnish", "kissa on matolla")]:
    toks = sum(greedy_tokens(w) for w in sent.split())
    print(f"{lang:8s} {toks:2d} tokens for {len(sent.replace(' ', '')):2d} characters ({toks / len(sent.replace(' ', '')):.2f} per char)")

# Temperature-based language sampling for multilingual pretraining.
sizes = {"en": 1e12, "de": 1e11, "sw": 1e9, "yo": 1e8}
for alpha in [1.0, 0.5, 0.3]:
    w = {k: v ** alpha for k, v in sizes.items()}; Z = sum(w.values())
    print(f"alpha={alpha}:", {k: round(v / Z, 4) for k, v in w.items()})

# Semantic-consistency confidence: agreement among sampled answers predicts correctness.
rng = np.random.default_rng(0)
def sample_answers(p_correct, n=10): return ["right" if rng.random() < p_correct else f"wrong{rng.integers(5)}" for _ in range(n)]
rows = []
for _ in range(2000):
    p = rng.uniform(0.1, 0.95); answers = sample_answers(p)
    top, cnt = Counter(answers).most_common(1)[0]; rows.append((cnt / 10, top == "right"))
conf = np.array([r[0] for r in rows]); correct = np.array([r[1] for r in rows])
for lo, hi in [(0.0, 0.4), (0.4, 0.7), (0.7, 1.01)]:
    m = (conf >= lo) & (conf < hi)
    print(f"agreement in [{lo}, {hi}): accuracy of majority answer {correct[m].mean():.2f} (n={m.sum()})")
```

## Interview questions with model answers

**“Why is BLEU a poor metric for chatbots?”** It counts common word sequences with a reference. An open question has many good answers with other words, so the score follows the wording and not the quality. It was made for translation and for whole test sets, where references limit the wording.

**“Which metrics do you use for a language model?”** *(Reported: Amazon, applied scientist, Glassdoor, 2025.)* It depends on the task. Perplexity during pretraining, exact match or programs that check the answer where a right answer exists, tests for code, faithfulness for summaries and RAG, and human or model judges with a rubric for open answers. Add cost, response time and refusals, and give an interval for each number.

**“How would you detect benchmark contamination?”** Search the training data for long word sequences of the questions, if you have the data. Compare the score on the original questions with new or rewritten ones. Let the model complete the beginning of a question. Shuffle the answer options. Prefer private questions or questions written after the training data.

**“Why do low-resource languages cost more and perform worse?”** The tokenizer cuts their words into more pieces, so the same text costs more and fills the context faster. They also have little training data and get a small part of the model's capacity. Transfer from other languages helps, but not fully.

**“Is a model's token probability a good confidence estimate?”** Not by itself. It depends on length and wording, and preference training often makes models too sure. Use agreement between samples grouped by meaning, a trained predictor or a verifier, and calibrate it on held-out data.

**“What is the difference between pass@$`k`$ and $\mathrm{pass}^k$?”** Pass@$`k`$ asks for at least one success in $k$ attempts and grows with $k$. $\mathrm{Pass}^k$ asks for success in all $k$ and falls with $k$. The first fits work that somebody selects from, the second fits an agent that must work every time.

**“What is indirect prompt injection and how do you defend against it?”** It is an instruction hidden in content that the model reads, such as a web page or a mail. Treat this content as data. The part that reads it must not hold dangerous permissions, important actions need a confirmation, and the origin of each text is recorded. Training the model to rank instructions by source helps but is not enough alone.

**“Quality dropped after a deployment. How do you find the cause?”** Replay stored requests through the old and the new version with the same settings. Compare signals along the path: tokens, truncation, retrieval recall, log-probabilities, length, refusals, tool errors. Then exchange one part at a time: data, retrieval, model, decoding, serving.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Questions marked as reported come from public collections of interview reports. They are unverified and in our wording. Evaluation has become a field of its own. Interviewers test whether you can state the uncertainty of a result, recognize a biased judge, and design a test that is hard to game.

**Q1 (stats). “Two models get 80% and 83% on the same 500 questions. How much evidence is that, and how many questions would you use to detect a one-point difference?”** On each question let $d$ be 1 if only the second model is right, $-1$ if only the first is right, and 0 otherwise. Its mean is 0.03. If the models disagree on 20 percent of the questions, the mean of $d^2$ is 0.20, and the variance is $0.20-0.03^2\approx0.199$. The standard error is $\sqrt{0.199/500}=0.02$. So the difference is 1.5 standard errors: weak evidence. For an exact test, keep the two counts of disagreement.

For one point we use the formula for the minimum detectable effect and solve for $n$: $n=(1.96+0.84)^2\cdot0.20/0.01^2=7.84\cdot2{,}000=15{,}680$ questions, for a 5 percent level and 80 percent power. The program below prints 8,000. It uses the simpler rule that the difference should be two standard errors, and with that rule we would find a real difference of one point only about half of the time. The number assumes independent questions and a disagreement of 20 percent. Families of similar questions need more.

**Q2 (stats). “What biases do LLM judges have, and how do you validate one?”** Known ones are a preference for a position, for long answers, for answers of the same model family, and for formatting and a confident tone (Zheng et al., 2023). Show both orders and average, or count a win only if both agree. Control the length. Use a judge from another family, and give it a reference answer or a rubric. To validate, let people judge a sample, and compute the agreement corrected for chance (Q3). Compare it with the agreement between two people: a judge near that level is about as good as one more person. Then measure how often it accepts wrong answers and rejects right ones, separately for each system, and correct the score. Repeat this when the models change much, because the errors of the judge depend on what it reads.

**Q3 (math). “Two raters agree on 85% of binary labels. Is that good?”** It depends on how often each label occurs. If both raters say “good” for 80 percent of the items, they agree by pure chance in $0.8^2+0.2^2=0.68$ of the cases. Cohen's kappa asks which part of the possible improvement over chance was reached:

```math
\kappa=\frac{p_o-p_e}{1-p_e}=\frac{0.85-0.68}{1-0.68}=0.53,
```

where $p_o$ is the observed agreement and $p_e$ the agreement by chance. If both labels are equally frequent, $p_e=0.5$ and $\kappa=0.35/0.5=0.70$. If both raters say “safe” for 95 percent of the items without looking, they agree in $0.95^2+0.05^2=90.5$ percent of the cases, and $\kappa$ is 0. For more than two raters there are Fleiss' kappa and Krippendorff's alpha, and for ordered grades a weighted kappa.

**Q4 (math). “How are Elo-style ratings computed from pairwise comparisons, as in Chatbot Arena, and what are their pitfalls?”** The Bradley–Terry model gives each model a strength $\theta$ and sets $P(i\text{ beats }j)=\sigma(\theta_i-\theta_j)$. We fit all strengths together by maximum likelihood. This is a logistic regression in which each comparison has $+1$ for model $i$ and $-1$ for model $j$. In contrast to step-by-step Elo updates, the result does not depend on the order of the votes. To get Elo points, multiply $\theta$ by $400/\ln10=174$. A lead of 100 points then means a winning probability of $1/(1+10^{-100/400})=0.64$. A bootstrap over the votes gives intervals.

*Two models by hand.* A wins 60 of 100 comparisons against B. Let $\theta$ be the difference of their strengths. The log-likelihood is $60\log\sigma(\theta)+40\log(1-\sigma(\theta))$. The derivative of the first logarithm is $1-\sigma(\theta)$ and that of the second is $-\sigma(\theta)$. So the derivative of the sum is $60-100\thinspace\sigma(\theta)$. It is zero for $\sigma(\theta)=0.6$, so $\theta=\ln(0.6/0.4)=0.405$, which is $0.405\cdot174=70$ Elo points. The second derivative gives the uncertainty: $-100\cdot0.6\cdot0.4=-24$, so the standard error is $1/\sqrt{24}=0.204$, or 35 Elo points. With 100 votes the lead of 70 points has an interval of about $\pm70$. With 10,000 votes it would be $\pm7$.

Pitfalls: only differences have a meaning, because adding a constant to all strengths changes nothing. The ranking depends on the prompts that visitors send, which may not be yours. Votes reward length and formatting, so some rankings add these as further variables. A provider can test many variants and publish the best. One number per model cannot describe cycles, in which A beats B, B beats C and C beats A. And a few points of difference with overlapping intervals are no ranking.

**Q5 (depth). “How can you detect hallucinations when no ground truth is available?”** Ask several times and compare. Invented details change from sample to sample, and known facts stay. SelfCheckGPT tests whether the claims of one answer are supported by the others. Semantic entropy (Farquhar et al., 2024) groups the answers by meaning, where two answers belong together if each implies the other, and computes the entropy over the groups. It predicts errors better than the entropy over texts, which confuses other wording with doubt. A second way is to search a trusted collection for each claim. A third is a small predictor on the hidden states. Each has a limit: a model can be wrong in the same way every time, and a search needs a collection that contains the fact. In a product these signals decide when to abstain, to ask back or to search.

**Q6 (stats). “Your model's benchmark score changes by five points when the prompt format changes. What do you report?”** Such effects are well known. Sclar et al. (2024) found differences of tens of points between formats with the same meaning, for some models and tasks. Report the whole protocol: template, examples and their order, decoding, and how the answer is read. Better, report the mean and the spread over several reasonable formats, and not the best one. Compare models under the same protocol, or each under its recommended one, and say which. Count separately how often no answer could be read, because a right answer in an unexpected form is otherwise counted as wrong. Choosing the best format on the test set is tuning on the test set.

**Q7 (depth). “How do you evaluate a model's safety without making it useless?”** Measure two errors: answers to requests that should be refused, and refusals of harmless requests that only look dangerous. For the first use test sets for each category of the policy, several languages and longer conversations. For the second use sets such as XSTest and OR-Bench. Make the safety measure stronger step by step and draw both errors as a curve. Test the complete system with its system prompt, tools and retrieval, because tools bring new risks. Measure the filters separately too, and compare groups of users: some classifiers for offensive language flag certain dialects more often.

**Q8 (depth). “How would you test whether a benchmark appeared in a model's training data, if you only have query access?”** Collect several kinds of evidence. Compare the likelihood of the original questions with that of rewritten ones: a model that knows a text finds it far more likely than its paraphrase. Min-$`k`$% probability (Shi et al., 2024) looks at the least likely $k$ percent of the tokens; in a known text even these are not very surprising. Let the model continue a question or name the answer options in order. Compare the score with the score on a new test of the same kind: with GSM1k, a new set of school mathematics questions, some models lost several points. The strongest single test is the one on the order of the questions (Q12), because its false alarms are controlled. No other one is conclusive alone.

```python
# Checks for the interview answers of this section.
import numpy as np
from sklearn.metrics import cohen_kappa_score
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(0)

# Q1: standard errors and sample size.
print("Q1 SE of 80% on 500:", round(np.sqrt(0.8 * 0.2 / 500), 4), " SE of paired difference with q=0.2:", round(np.sqrt(0.2 / 500), 4), " n for 1 point at z=2:", round(4 * 0.2 / 0.01 ** 2))

# Q3: kappa for two raters with 85% agreement at different base rates (constructed tables).
def kappa_from(po, pos_rate):
    pe = pos_rate ** 2 + (1 - pos_rate) ** 2; return (po - pe) / (1 - pe)
print("Q3 kappa at base rate 0.8 and 0.5:", round(kappa_from(0.85, 0.8), 3), round(kappa_from(0.85, 0.5), 3))
a = rng.random(100_000) < 0.95; b = rng.random(100_000) < 0.95
print("Q3 independent raters at 95% 'safe': agreement", round(np.mean(a == b), 3), " kappa", round(cohen_kappa_score(a, b), 3))

# Q4: Bradley-Terry fit recovers ratings from simulated pairwise votes.
theta = np.array([0.0, 0.3, 0.8, 1.2]); K = 4; rows, ys = [], []
for _ in range(20000):
    i, j = rng.choice(K, 2, replace=False); x = np.zeros(K); x[i], x[j] = 1, -1
    rows.append(x); ys.append(rng.random() < 1 / (1 + np.exp(-(theta[i] - theta[j]))))
lr = LogisticRegression(fit_intercept=False, C=1e6).fit(np.array(rows), np.array(ys))
est = lr.coef_[0] - lr.coef_[0][0]
print("Q4 true theta:", theta.tolist(), " estimated (anchored at model 0):", np.round(est, 3).tolist(), " in Elo points:", np.round(est * 400 / np.log(10)).tolist())

# Q5: semantic entropy vs token-level variety: answers that differ in wording but agree in meaning.
answers = ["Paris", "paris", "It is Paris", "Paris, France", "Lyon"]; meaning = ["paris", "paris", "paris", "paris", "lyon"]
def entropy(labels):
    _, c = np.unique(labels, return_counts=True); p = c / c.sum(); return -(p * np.log(p)).sum()
print("Q5 entropy over distinct strings:", round(entropy(answers), 3), " semantic entropy over meaning clusters:", round(entropy(meaning), 3))
```

### Worked chains on evaluation statistics, contamination, hallucination and safety mechanisms

**Q9 (stats). “Our benchmark has 1,000 questions built from 100 source documents. What standard error do we report?”** Questions about one document are correlated, so the usual formula is too small. Compute a clustered standard error over documents, or a bootstrap that draws documents. With ten questions per document and correlation $\rho$, the variance is $1+9\rho$ times larger. In the laboratory the true standard deviation is 0.0259, the usual formula says 0.0155 and the clustered one 0.0261. If answers are sampled, separate the two sources of variance: more samples per question reduce only the second.

**Q10 (stats). “Can we evaluate new checkpoints on 50 items instead of 1,000?”** Yes, with care. Fit an item response model to the answers of many earlier models. For a new model, estimate the ability from a few questions and predict the full score, or choose questions that cover all difficulties. In the laboratory the mean error is 0.0491 for 50 random questions, 0.0435 with the prediction, and 0.0347 for the subset that covers the difficulties. An error of three points is too large for small differences between checkpoints. So use the short test to find clear changes, and compare with full runs from time to time.

**Q11 (stats). “A lab tested ten variants privately and released the best. Its arena score is two points above ours. Is it better?”** We cannot conclude it. The best of ten equal variants is too high by about 1.5 standard errors of one test. In the laboratory this is 0.0237 with a standard error of 0.0155, more than the whole lead. Ask for the scores of all variants, or for a new test of the released one.

**Q12 (stats). “How can you prove a closed model was trained on a benchmark without seeing its training data?”** Use the order of the questions. If they were written independently, the published order is not special, and a clean model cannot prefer it. Compute the log-likelihood of the published order and of $M$ random orders. The p-value is one plus the number of random orders that do at least as well, divided by $M+1$. In the laboratory it rejects a clean model in 6 percent of 300 trials, near the nominal 5, and finds a memorized order with bonus 0.01 in 66 percent. The method needs log-likelihoods and finds only the ordered file. A small p-value is strong evidence and not a proof in the mathematical sense.

**Q13 (depth). “Why do language models hallucinate, statistically, and why does RLHF not fix it?”** Producing valid answers is at least as hard as recognizing them. For a calibrated model the rate of wrong answers is at least twice the error of the best recognition by its own probabilities, minus small terms. For facts without a pattern this is about the share of facts seen exactly once. In the laboratory this singleton rate is 0.1772, and a model that always answers errs on 0.1802 of the questions. Later training could teach the model to abstain. But if a benchmark gives zero points for a wrong answer and for “I don't know”, guessing never hurts: 0.8198 against 0.8193. With a penalty of 3 for wrong answers the guesser gets 0.2791. So put a cost on errors and state the required confidence in the question.

**Q14 (stats). “Give me an abstention threshold with a guarantee on the rate of confident errors.”** Conformal risk control. Take $n$ calibration questions and choose the smallest threshold for which the number of answered-and-wrong questions plus one, divided by $n+1$, is at most $\alpha$. For a new question from the same source, the expected rate is then at most $\alpha$. In the laboratory with $\alpha=0.1$ the mean rate is 0.0965, and 44 percent are answered. The guarantee holds on average, needs the same distribution, and does not promise that many questions are answered.

**Q15 (depth). “How should a release evaluation account for repeated use?”** Choose the session as the unit. Report the share of sessions with at least one failure, as a function of their length, next to the rate per request. If you compute it from single requests with $1-\mathbb E[(1-p)^N]$, say that this assumes independent attempts, and compare it with complete sessions. Compute the uncertainty over sessions, because requests in one session are related.

**Q16 (depth). “A feature in the model correlates strongly with refusal. What would you check before trusting it?”** Choose the feature on some cases and test it on others. Compare with unrelated features and with harmless inputs that use similar words. Report false alarms and missed cases. A correlation does not show that the feature causes the refusal, and the rules that allow or block actions should not depend on it alone.

### Newer questions

**Q17 (design). “Our support agent solves 90% of the test tasks. Can we launch?”** The number does not say enough. Is it one attempt or the best of several? If a task succeeds with probability 0.9 each time, a customer with eight requests sees no failure only in $0.9^8=43$ percent of the cases. So measure $\mathrm{pass}^k$ on repeated runs. Run an agent that does nothing, to see how many tasks it passes. Read a sample of successes and failures to find errors of the check. Weigh the failures: a wrong refund is worse than a question passed to a person. Give the interval over tasks. Then start with low-risk requests and a person who confirms important actions, compare with the current process, and define in advance what stops the launch.

**Q18 (depth). “Our score on SWE-bench Verified went up by five points. Are we better at coding?”** Perhaps not. The problems come from public repositories, so the model may have seen the solutions. An audit published by OpenAI in 2026 found tests that reject correct solutions in at least 59.4 percent of the problems it examined. Also ask how many attempts and which tools were used, and whether five points exceed the uncertainty. Better evidence is a private set of recent tasks from your own code, with reviewed tests, the same budget for both models and paired results.

**Q19 (depth). “A report says the model has a time horizon of two hours. What does this mean, and what does it not mean?”** People need two hours for tasks that the model solves with probability one half, estimated from a logistic curve over the logarithm of human time. It does not mean that the model works two hours without help, or that it is reliable for such tasks. For 80 percent success the horizon was about five times shorter in the original study. Ask which tasks were used, how the human times were measured, and how wide the interval is.

**Q20 (depth). “Your safety evaluation is clean. Why might the deployed model still behave differently?”** With $n$ clean cases the failure rate can still be about $3/n$. The test cases may differ from real requests in language, length or tools. Longer sessions give more chances for a failure. And the model may recognize a test: in one study the best model separated test from real transcripts with an area under the curve of 0.83. So use replayed real requests, compare tasks with and without signs of a test, limit the permissions of the system, and monitor after the release.

**Q21 (design). “How would you evaluate how well a language model that you are responsible for performs?”** *(Reported: Visa, product manager, PracHub, 2026.)* First ask what the model does: chat, summaries, extraction of fields, or actions. Then ask what we can change. If the model comes from a provider, it is the prompt, the retrieval and the choice of the model. And ask whether the goal is a choice before the launch or the watching of a running system.

Take the extraction of fields from invoices as an example. Before the launch, collect 500 real invoices of all important suppliers and formats, with checked fields. Measure per field how often it is right, and separately how often the model leaves it empty. An empty field goes to a person, while a wrong amount is paid. So put a cost on each error. Test the invoices that differ: handwriting, two currencies, credit notes. After the launch, compare with the corrections that people make, watch the share of empty fields, time and cost, and read a random sample each week, because nobody reports the errors that nobody notices. Each new kind of error becomes a test case, and no version is released that fails these cases.

**Q22 (diagnosis). “After an upgrade the score from the model judge rose, but complaints rose too. How do you investigate?”** *(Reported as a follow-up: Visa, PracHub, 2026.)* First check both signals. Are there more complaints per conversation, or only more conversations? Did the way of reporting change? Then test the judge: let people judge 100 pairs of old and new answers without knowing which is which. If they disagree with the judge, the judge may like the longer or more polished answers of the new model. If they agree with it, the test questions differ from the real ones. Take the conversations with complaints and replay them through the old version. Group the failures: wrong facts, slower answers, more refusals, a changed format that breaks another program. The test set did not contain the group that fails, so add it. Until the cause is clear, go back to the old version for the affected group.

**Q23 (decision). “A cheaper model scores slightly lower offline. How do you decide whether to switch?”** *(Reported as a follow-up: Visa, PracHub, 2026.)* Is the difference real? Suppose 80 against 82 percent on 1,000 questions, with disagreement on 10 percent. The standard error is about $\sqrt{0.10/1{,}000}=0.01$, so the difference is two standard errors: probably real, with an interval from 0 to 4 points. Which questions are lost? If they are rare and harmless, the loss may be acceptable. If they are payments, it is not. Then compare money: the saving per request against the cost of the additional errors. With a saving of 0.01 dollars and 2 percent more errors, an error may cost at most $0.01/0.02=0.50$ dollars. Consider a mixture, where only easy requests go to the cheap model. Finally test with a small share of the users, and fix in advance which loss stops the change.

**Q24 (design). “Plan a RAG project starting from the evaluation.”** *(Reported: Google, Glassdoor, 2026.)* Begin with the decision that the evaluation must support: is the assistant good enough to replace the search page for this team? From it follow the measures: right and supported answers, right abstention, time. Collect 200 real questions, 40 of them without an answer in the documents, and label the passages. Build the simplest system, a word search with a fixed prompt, and measure it. This baseline shows where the losses are. Now each new part, such as embeddings, a re-ranker or a larger model, must earn its place by an improvement that is larger than the uncertainty. With 200 questions and 20 percent disagreement the smallest difference that we find reliably is $2.8\cdot\sqrt{0.2/200}=8.9$ points, so small steps need more questions. Keep 100 further questions untouched for the final decision.

## Exercises

**Exercise 37.1.** A candidate has length 4 and the reference length 6. What is the brevity penalty?

*Solution.* The candidate is shorter than the reference, so the penalty is $e^{1-r/c}$ with $r=6$ and $c=4$. This is $e^{1-1.5}=e^{-0.5}=0.607$. The score is thus reduced by about 39 percent. If the candidate had 6 or more tokens, the penalty would be 1.

**Exercise 37.2.** Why does BLEU clip $n$-gram counts?

*Solution.* Without clipping, a candidate could repeat one frequent word. “the the the the” has the precision 1 for single words if “the” occurs in the reference. With clipping, the word is counted at most as often as it occurs in one reference. If that is twice, the precision is $2/4$.

Clipping does not repair everything. The word order is only checked through the longer $n$-grams, and a missing word only through the brevity penalty.

**Exercise 37.3.** With sampling exponent $\alpha=0.3$, how much is a language with 1% of the data upweighted relative to one with 50%?

*Solution.* The probability is proportional to $n_\ell^{0.3}$. The ratio of the small to the large language is therefore $(0.01/0.50)^{0.3}=0.02^{0.3}$. With logarithms: $0.3\cdot\ln0.02=0.3\cdot(-3.912)=-1.174$, and $e^{-1.174}=0.31$.

In the natural data the ratio is 0.02. So the small language gets $0.31/0.02\approx15$ times more weight relative to the large one. Its texts are also repeated about 15 times more often relative to those of the large one.

**Exercise 37.4.** A summarization model scores well on ROUGE but users report that summaries contain claims not in the document. What would you measure?

*Solution.* ROUGE counts common words with a reference summary. A summary can share almost all words with it and still contain one invented number. So we must measure faithfulness: is each claim supported by the document?

Split each summary into single claims. Let people, or a model trained to decide whether one text follows from another, label each claim as supported, contradicted or not mentioned. Report the share of supported claims and the share of summaries with at least one unsupported claim. Check the automatic labels against human ones. Then keep a measure of content too, because an empty summary contains no false claim.

**Exercise 37.5.** Derive the design effect: for $C$ clusters of size $m$ with item variance $\sigma^2$ and intra-cluster correlation $\rho$, show that $\mathrm{Var}(\bar s)=\frac{\sigma^2}{Cm}\big(1+(m-1)\rho\big)$.

*Solution.* *One cluster.* The sum of its $m$ scores has the variance (sum of all variances) + (sum of all covariances). There are $m$ variances $\sigma^2$. There are $m(m-1)$ ordered pairs of different questions, each with covariance $\rho\sigma^2$. So the sum has variance $m\sigma^2+m(m-1)\rho\sigma^2$. The mean divides the sum by $m$, and the variance by $m^2$:

```math
\mathrm{Var}(\text{cluster mean})=\frac{\sigma^2}{m}\big(1+(m-1)\rho\big).
```

*All clusters.* $\bar s$ is the average of $C$ independent cluster means with equal variance. The variance is divided by $C$, which gives the claim.

*Checks.* For $\rho=0$ we get the usual $\sigma^2/(Cm)$. For $\rho=1$ we get $\sigma^2/C$: each cluster counts as one question.

**Exercise 37.6.** Show that the permutation p-value $\hat p=(1+\vert\lbrace m:\ell(\pi_m)\ge\ell_0\rbrace\vert)/(M+1)$ satisfies $P(\hat p\le\alpha)\le\alpha$ under exchangeability.

*Solution.* If the model is clean, the published order and the $M$ random orders are $M+1$ orders of the same kind. No one of them is special. So the position of the published order in the ranking by likelihood is equally likely to be any of $1,\ldots,M+1$, if there are no ties.

The p-value is this position divided by $M+1$, counted from the best. The event $\hat p\le\alpha$ means that the position is at most $\alpha(M+1)$. There are $\lfloor\alpha(M+1)\rfloor$ such positions, each with probability $1/(M+1)$. Together the probability is $\lfloor\alpha(M+1)\rfloor/(M+1)\le\alpha$.

*Ties.* The formula counts every random order with equal likelihood as better than the published one. This makes $\hat p$ larger, so false alarms become rarer. For $M=99$ and $\alpha=0.05$ the published order must be among the best 5 of 100.

**Exercise 37.7.** Under grading that gives 1 for a correct answer, $-t/(1-t)$ for a wrong one and 0 for abstaining, show that answering is optimal exactly when the probability of being correct exceeds $t$.

*Solution.* With probability $q$ the answer is right and brings 1. With probability $1-q$ it is wrong and costs $t/(1-t)$. The average is $q-(1-q)\frac{t}{1-t}$. Abstaining brings 0. So we ask when the average is positive. Multiply by $1-t$, which is positive:

```math
q(1-t)-(1-q)t>0\iff q-qt-t+qt>0\iff q>t.
```

At $q=t$ both choices are equally good. For $t=0.9$ the penalty is 9, as in the example of selective answering.

**Exercise 37.8.** For language data sizes $(600,200,80,30,10,3,1)$, a budget of 1,000 and a cap of four epochs, reproduce the UniMax allocation.

*Solution.* *Smallest language (1 unit).* The equal share of 1,000 among seven languages is 143. The limit is four repetitions, 4 units. It gets 4, and 996 remain for six languages.

*Next (3 units).* The share is $996/6=166$, the limit 12. It gets 12, and 984 remain for five.

*Next (10 units).* The share is 196.8, the limit 40. It gets 40, and 944 remain for four.

*Next (30 units).* The share is 236, the limit 120. It gets 120, and 824 remain for three.

*The three largest (80, 200 and 600 units).* The share is $824/3=274.7$. Their limits are 320, 800 and 2,400, so none is reached. Each gets 274.7, which is 0.275 of the budget. The texts of the language with 80 units are repeated $274.7/80=3.4$ times, and of the largest only 0.46 of the text is used.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview guides name, not questions reported from a particular company.

**Exercise 37.9 (easy).** Reference: “she reads a long book”. Candidate: “she reads a book”. Compute the precisions for single words and bigrams, the brevity penalty, and BLEU with $n\le2$.

*Solution.* All four words of the candidate match, so $p_1=1$. Its bigrams are “she reads”, “reads a” and “a book”. The first two occur in the reference, so $p_2=2/3$. The lengths are 4 and 5, so the penalty is $e^{1-5/4}=0.779$. The score is $0.779\cdot\sqrt{1\cdot2/3}=0.636$.

**Exercise 37.10 (easy).** For the same pair compute the recall of single words (ROUGE-1) and ROUGE-L recall.

*Solution.* Four of the five reference words are found, so ROUGE-1 recall is 0.8. The longest common subsequence is “she reads a book”, four words, so ROUGE-L recall is also 0.8. The missing word “long” lowers the recall, while the precision of single words is 1.

**Exercise 37.11 (easy).** The reference is “turn left at the bank” and the recognizer writes “turn left the big bank”. Find the word error rate.

*Solution.* Delete “at” and insert “big”. The words “turn left the bank” stay in order. These are 2 edits for 5 reference words, so 40 percent. Replacing words one by one gives the same number: “at” by “the” and “the” by “big”. One edit is not enough: the lengths are equal, so a single edit would have to be a substitution, and the texts differ in two positions.

**Exercise 37.12 (easy).** The gold answer is “Isaac Newton”. Compute exact match and token F1 for “Newton” and for “Isaac Newton or Gottfried Leibniz”.

*Solution.* Neither matches exactly. “Newton” has precision 1 and recall $1/2$, so F1 is $0.67$. The second has five tokens, two of them right: precision $2/5$, recall 1, F1 $=2\cdot0.4/1.4=0.57$. The hedged answer gets almost the same credit as the short right one, although it does not decide.

**Exercise 37.13 (easy).** From 5 generated programs 2 pass. Estimate pass@1 and pass@2.

*Solution.* For $k=1$: $1-\binom31/\binom51=1-3/5=0.4$. For $k=2$: $1-\binom32/\binom52=1-3/10=0.7$.

**Exercise 37.14 (medium).** An agent tries each task 8 times. On one task it succeeds 6 times. Estimate the probability that 4 attempts all succeed, and compare with $(6/8)^4$.

*Solution.* The unbiased estimate is $\binom64/\binom84=15/70=0.214$. The simple power gives $0.75^4=0.316$. The power is too large on average, because the function $p^4$ is curved upward, so noise in the estimate of $p$ raises it.

**Exercise 37.15 (medium).** On 400 questions, model A alone is right on 30 and model B alone on 18. Compute the difference, its standard error, and the test value of McNemar.

*Solution.* The difference is $12/400=0.03$. The mean of the squares is $48/400=0.12$, the variance about $0.12-0.0009=0.119$, and the standard error $\sqrt{0.119/400}=0.0173$. The rough interval is $0.03\pm0.034$ and contains zero. McNemar gives $12/\sqrt{48}=1.73$, below 1.96. The evidence is not enough.

**Exercise 37.16 (medium).** A benchmark has 2,000 questions in clusters of 5 with correlation 0.3. The standard deviation of one score is 0.5. Find the usual standard error, the design effect, the corrected standard error and the effective number of questions.

*Solution.* Usual: $0.5/\sqrt{2{,}000}=0.0112$. The design effect is $1+4\cdot0.3=2.2$. The corrected value is $0.0112\cdot\sqrt{2.2}=0.0166$. The benchmark is worth $2{,}000/2.2\approx909$ independent questions.

**Exercise 37.17 (medium).** For a benchmark of 200 questions, the $p_i$ have variance 0.04 and the mean of $p_i(1-p_i)$ is 0.16. You can pay for 800 answers. Compare 200 questions with 4 answers each to 800 questions with one answer each.

*Solution.* First plan: $0.04/200+0.16/800=0.0002+0.0002=0.0004$, standard error 0.020. Second plan: $0.04/800+0.16/800=0.00025$, standard error 0.0158. New questions are better than repeated ones if they cost nothing extra. Repeating is useful when questions are scarce or when we want to know the reliability itself.

**Exercise 37.18 (medium).** Two models disagree on 10 percent of the questions. How many questions do you need to find a difference of 2 points with 80 percent power at the 5 percent level?

*Solution.* The variance of the difference is about 0.10. From $2.8\sqrt{0.10/n}=0.02$ follows $n=7.84\cdot0.10/0.0004=1{,}960$. Models that agree more often need fewer questions for the same difference.

**Exercise 37.19 (easy).** Two raters label 100 answers. Both say “good” for 60 and both say “bad” for 20. Rater 1 alone says “good” for 10, and rater 2 alone for 10. Compute kappa.

*Solution.* The observed agreement is 0.8. Each rater says “good” for 70. By chance they agree in $0.7^2+0.3^2=0.58$ of the cases. So $\kappa=(0.8-0.58)/0.42=0.52$.

**Exercise 37.20 (medium, interview topic).** A judge accepts 95 percent of the right answers and 25 percent of the wrong ones. It reports an accuracy of 0.67 for your model. What is the corrected accuracy? What does the judge report for a model with accuracy 0?

*Solution.* The report is $0.25+0.70p$. Solving gives $p=(0.67-0.25)/0.70=0.60$. A model that is always wrong gets 0.25. So the scale of this judge begins at 0.25, and differences are multiplied by 0.7.

**Exercise 37.21 (medium).** A judge gives A a margin of 0.9 when A is shown first and $-0.5$ when B is shown first. Find the quality part and the position part of the additive model. Which verdict would you report?

*Solution.* Quality plus position is 0.9, and quality minus position is $-0.5$. The average gives quality 0.2, and half of the difference gives position 0.7. A is slightly preferred, but the position effect is more than three times larger. Report “inconsistent” or a weak preference, and look for a better judge.

**Exercise 37.22 (easy).** Ten sampled answers fall into three groups by meaning with 7, 2 and 1 answers. Compute the semantic entropy and compare it with the largest possible value for three groups.

*Solution.* $-0.7\ln0.7-0.2\ln0.2-0.1\ln0.1=0.250+0.322+0.230=0.802$. The largest value is $\ln3=1.099$. The model leans to one meaning but is not sure.

**Exercise 37.23 (medium).** A right answer brings 1 point, a wrong one costs 4, and abstaining costs 0.5. For which confidence should the system answer?

*Solution.* Answering brings $q-4(1-q)=5q-4$. It must be better than $-0.5$. This gives $5q>3.5$, so $q>0.7$. Without the cost for abstaining the threshold would be 0.8. A cost for silence makes the system answer more often.

**Exercise 37.24 (medium).** You have 49 calibration questions and the target $\alpha=0.1$. How many answered-and-wrong questions are allowed? What happens with 8 calibration questions?

*Solution.* The number $w$ must satisfy $(w+1)/50\le0.1$, so $w\le4$. With 8 questions, $(w+1)/9\ge1/9=0.111>0.1$ even for $w=0$. No threshold passes, so the system must always abstain. To promise 10 percent, at least 9 questions are needed.

**Exercise 37.25 (medium, interview topic).** A release gate requires a failure rate below 1 percent. You test 200 independent cases without a failure. Is this enough, with 95 percent confidence? How many cases are needed?

*Solution.* The upper bound is $1-0.05^{1/200}=0.0149$, so rates up to 1.5 percent are still possible. We need $0.99^n\le0.05$, so $n\ge\ln0.05/\ln0.99=298.1$, that is 299 cases without a failure. If one failure occurs, more cases are needed.

**Exercise 37.26 (hard).** An agent has a 50 percent time horizon of 90 minutes and slope $\beta=0.8$ per factor of two. What is its success probability on tasks of 30 minutes, and what is its 80 percent horizon?

*Solution.* The argument is $0.8\cdot\log_2(90/30)=0.8\cdot1.585=1.268$, and $\sigma(1.268)=0.78$. For 80 percent we need $1.386/0.8=1.733$ halvings, so $90/2^{1.733}=27$ minutes. The two results fit together: at 27 minutes the probability is 0.80, at 30 minutes slightly less.

**Exercise 37.27 (hard).** In a benchmark, 40 percent of the tasks require that nothing is changed. Agent X does nothing on every task. Agent Y solves half of the tasks that need an action, and wrongly acts on 30 percent of the others. Compute both scores. How would you change the report?

*Solution.* X gets 40 percent. Y gets $0.6\cdot0.5+0.4\cdot0.7=0.58$. The gap of 18 points hides that X can do nothing useful. Report the two kinds of task separately: X has 0 and 100 percent, Y 50 and 70 percent. One can also require that the agent explains the refusal to the user, which an empty answer does not do.

**Exercise 37.28 (hard, interview topic).** “Design an evaluation for a multilingual assistant that will launch in five languages.”

*Solution.* Start with the decision: launch, launch in some languages, or wait. For each language collect real requests written by native speakers, and not translations, grouped by task, with a share of questions without an answer. For a difference of 4 points between the new and the old assistant, with 20 percent disagreement, we need about $7.84\cdot0.2/0.04^2=980$ independent questions *per language*. A total of 1,000 would only allow a statement about the average.

Check with programs or references where possible. For open answers use a judge that was tested against people in each language, with its two error rates. Report quality, refusals of harmless requests, violations of the policy, tokens and cost per task, and truncated inputs for each language. Give the average for the expected traffic and the equal average, and also the worst language. Correct for the fact that five languages are tested at once (Chapter 4). Fix before the start which loss blocks the launch in a language. After the launch, follow the same numbers on live traffic.

**Exercise 37.29 (medium).** Compute the precision, the recall and F1 of BERTScore for the candidate “dog runs fast” and the reference “hound sprints”. The similarities are: dog 0.9 and 0.2, runs 0.1 and 0.8, fast 0.1 and 0.5 (first with “hound”, then with “sprints”).

*Solution.* The best values of the candidate tokens are 0.9, 0.8 and 0.5, so the precision is $2.2/3=0.733$. The best values of the reference tokens are 0.9 and 0.8, so the recall is 0.85. F1 is $2\cdot0.733\cdot0.85/1.583=0.787$. The additional word “fast” lowers only the precision.

**Exercise 37.30 (medium).** A judge's votes follow $P(\text{A wins})=\sigma(-0.3+0.4\Delta)$ with $\Delta$ the length difference in units of 100 tokens. A is 150 tokens longer. Which answer does the judge prefer, and which would it prefer at equal length?

*Solution.* With $\Delta=1.5$ the argument is $-0.3+0.6=0.3$, and $\sigma(0.3)=0.574$: A wins. At equal length $\sigma(-0.3)=0.426$: B would win. The correction reverses the verdict.

**Exercise 37.31 (medium).** Twelve mentions in the training data concern the facts a (4 times), b (3), c (2), d, e and f (once each). Estimate the probability that the next mention concerns an unknown fact. What does the estimate say if every fact occurs at least twice?

*Solution.* Three facts occur once, so the estimate is $3/12=0.25$. If every fact occurs at least twice, the estimate is 0. This does not prove that nothing is missing. It says that new facts have become so rare that this sample gives no sign of them.

**Exercise 37.32 (hard).** In the proof of the hallucination bound there are one valid answer and 364 errors. The model gives every one of the 365 birthdays the same probability, because it knows nothing. In the training distribution $p$ the true birthday has probability 1. Compute $\mathrm{err}$, the error rate of the classifier, $\delta$, and check the bound.

*Solution.* The model errs with $\mathrm{err}=364/365=0.997$. The threshold is $1/364$, and each answer has $1/365$, which is below. So $A$ is empty and every answer is called an error. The classifier is right for all errors and wrong for the valid answer, so $`\mathrm{err}_{\mathrm{iiv}}=\frac12\cdot0+\frac12\cdot1=0.5`$. Both $p(A)$ and $\hat p(A)$ are 0, so $\delta=0$. The bound is $2\cdot0.5-1/364-0=0.997$. The two sides are almost equal ($1-1/364$ against $1-1/365$), so the bound cannot be improved much in general.

**Exercise 37.33 (medium).** A team tests a new model in 10 groups of questions. The smallest p-value is 0.012. Is this significant after the Bonferroni correction? What is the chance of at least one p-value below 0.012 if nothing has changed?

*Solution.* The corrected limit is $0.05/10=0.005$, so 0.012 is not significant. The chance is $1-0.988^{10}=0.114$ for independent groups. A value like this appears in one of nine such comparisons without any real effect.

**Exercise 37.34 (medium, interview topic).** Model A on SimpleQA: 45 percent correct, 45 incorrect, 10 not attempted. Model B: 38, 12 and 50. Compute the accuracy among attempted questions. Which model is better if a wrong answer costs as much as a right one brings, and which if errors cost nothing?

*Solution.* A: $45/90=50$ percent. B: $38/50=76$ percent. With equal cost A gets $45-45=0$ and B gets $38-12=26$ points per 100 questions, so B is better. If errors cost nothing, A is better with 45 against 38. The ranking depends on the rule, so state it.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
from collections import Counter
import numpy as np
near = lambda x, y, tol=6e-4: np.allclose(x, y, atol=tol, rtol=0)
C, ln, sig = math.comb, math.log, lambda x: 1 / (1 + math.exp(-x))

# BLEU precisions, longest common subsequence, token F1.
def prec(c, r, n):
    g = lambda s: Counter(zip(*[s.split()[i:] for i in range(n)]))
    return sum((g(c) & g(r)).values()), sum(g(c).values())
def lcs(a, b):
    a, b = a.split(), b.split(); T = np.zeros((len(a) + 1, len(b) + 1), int)
    for i, x in enumerate(a):
        for j, y in enumerate(b): T[i + 1, j + 1] = T[i, j] + 1 if x == y else max(T[i, j + 1], T[i + 1, j])
    return T[-1, -1]
f1 = lambda p, r: 2 * p * r / (p + r)
cand, ref = "the cat sat on the mat", "the cat is on the mat"
assert [prec(cand, ref, n) for n in (1, 2, 3, 4)] == [(5, 6), (3, 5), (1, 4), (0, 3)] and lcs(cand, ref) == 5
assert near(math.sqrt(5 / 6 * 3 / 5), 0.7071) and near([f1(1 / 2, 1), 0.4 + 0.3 + 0.2], [0.6667, 0.9])

# Paired comparison, independent formula, McNemar, pass@k.
var = 0.13 - 0.03 ** 2; se = math.sqrt(var / 1000); ind = math.sqrt((.8 * .2 + .77 * .23) / 1000)
assert 720 + 80 == 800 and 720 + 50 == 770 and 720 + 80 + 50 + 150 == 1000
assert near([math.sqrt(var), se, 0.03 - 1.96 * se, 0.03 + 1.96 * se, ind], [0.3593, 0.0114, 0.0077, 0.0523, 0.0184])
assert 1.55 < ind / se < 1.65 and 1.96 * ind > 0.03 and near(30 / math.sqrt(130), 2.631)
assert (C(10, 3), C(8, 3)) == (120, 56) and near([1 - 56 / 120, 1 - 0.8 ** 3], [0.5333, 0.488])

# Judges, abstention, semantic entropy, weights, zero failures.
assert near([(0.3 + 0.5 + 0.3 - 0.5) / 2, 0.2 + 0.7 * 0.5, 0.2 + 0.7 * 0.6, 0.52 / 0.7], [0.3, 0.55, 0.62, 0.7429])
assert near([(0.5 * 0.9 + 0.5 * 0.35 - 0.2) / 0.7, 10 * 0.9 - 9, 8 / 80, 2 / 40], [0.6071, 0, 0.1, 0.05])
H = lambda q: -sum(x * ln(x) for x in q)
assert near([H([.8, .2]), ln(5), .9 * .95 + .1 * .5, (.95 + .5) / 2], [0.5004, 1.6094, 0.905, 0.725])
assert near([1 - 0.98 ** 50, 1 - 0.05 ** (1 / 100)], [0.6358, 0.0295])

# Clusters, repeated answers, detectable effect, item response, order test.
assert near([math.sqrt(2) / 4, 1 + 9 * 0.2, 1000 / 2.8], [0.3536, 2.8, 357.1], 0.05)
assert near([math.sqrt(0.05 / 500 + 0.2 / 500 / K) for K in (1, 4, 16)], [0.0224, 0.0141, 0.0112])
assert near([2.8 * 0.36 / math.sqrt(1000), sig(1), sig(-1), 1 / 100], [0.0319, 0.7311, 0.2689, 0.01])

# Conformal count, UniMax, repeated use.
assert max(w for w in range(99) if (w + 1) / 100 <= 0.1) == 9
assert 4 + 12 + 40 + 120 == 176 and near(824 / 3, 274.667) and near(1000 / 7, 142.857)
assert near([(1 - .98 ** 3 + 1 - .9 ** 3) / 2, 1 - .94 ** 3, 1 - .98 ** 3], [0.1649, 0.1694, 0.0588])

# Agents: all or at least one of four attempts; time horizon.
assert near([(.9 ** 4 + .3 ** 4) / 2, 1 - (.1 ** 4 + .7 ** 4) / 2, .6 ** 4], [0.3321, 0.8799, 0.1296])
assert near([sig(ln(4)), ln(4) / 0.6, 60 / 2 ** (ln(4) / 0.6)], [0.8, 2.3105, 12.096])

# Interview questions.
assert near([math.sqrt(0.1991 / 500), 7.84 * 0.2 / 0.01 ** 2 / 1e4], [0.02, 1.568]) and near(0.2 * 4 / 0.01 ** 2, 8000)
assert near([(.85 - .68) / .32, .35 / .5, .95 ** 2 + .05 ** 2], [0.5313, 0.7, 0.905])
assert near([400 / ln(10), 1 / (1 + 10 ** -.25), .9 ** 8], [173.72, 0.6401, 0.4305], 0.005)

# Practice exercises 37.1 to 37.28.
assert near([math.exp(-.5), .02 ** .3, .02 ** .3 / .02], [0.6065, 0.3092, 15.46], 0.005)
c, r = "she reads a book", "she reads a long book"
assert prec(c, r, 1) == (4, 4) and prec(c, r, 2) == (2, 3) and lcs(c, r) == 4
assert near([math.exp(-.25), math.exp(-.25) * math.sqrt(2 / 3)], [0.7788, 0.6359])
def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1): new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]
assert edits("turn left at the bank".split(), "turn left the big bank".split()) == 2
assert near([f1(1, .5), f1(.4, 1)], [0.6667, 0.5714])
assert near([1 - C(3, 1) / C(5, 1), 1 - C(3, 2) / C(5, 2), C(6, 4) / C(8, 4), .75 ** 4], [0.4, 0.7, 0.2143, 0.3164])
s = math.sqrt((.12 - .0009) / 400); assert near([s, 1.96 * s, 12 / math.sqrt(48)], [0.0173, 0.0338, 1.7321])
u = .5 / math.sqrt(2000); assert near([u, u * math.sqrt(2.2)], [0.0112, 0.0166]) and round(2000 / 2.2) == 909
assert near([math.sqrt(.04 / 200 + .16 / 800), math.sqrt(.2 / 800)], [0.02, 0.0158])
assert near([7.84 * .1 / .02 ** 2, 7.84 * .2 / .04 ** 2], [1960, 980], 1e-6)
assert near([(.8 - .58) / .42, (.67 - .25) / .7, (.9 - .5) / 2, (.9 + .5) / 2], [0.5238, 0.6, 0.2, 0.7])
assert near([H([.7, .2, .1]), ln(3), 3.5 / 5], [0.8018, 1.0986, 0.7])
assert max(w for w in range(49) if (w + 1) / 50 <= 0.1) == 4 and 1 / 9 > 0.1 >= 1 / 10
assert near(1 - .05 ** (1 / 200), 0.0149) and math.ceil(ln(.05) / ln(.99)) == 299
assert near([sig(.8 * math.log2(3)), 90 / 2 ** (ln(4) / .8)], [0.7804, 27.08], 0.005)
assert near([.6 * .5 + .4 * .7, math.sqrt(.21 / 10), 274.667 / 80, 274.667 / 600], [0.58, 0.1449, 3.4333, 0.4578])
# Later additions: BERTScore, benchmarks, calibration, repeated tests, length, proofs, ratings.
def bert(S): S = np.array(S); P, R = S.max(1).mean(), S.max(0).mean(); return P, R, 2 * P * R / (P + R)
assert near(bert([[.1, .8, .2], [.1, .3, .7]]), [.75, .5333, .6234]) and near(bert([[.9, .2], [.1, .8], [.1, .5]]), [.7333, .85, .7874])
assert near([math.sqrt(.65 * .35 / 448), 1.96 * math.sqrt(.65 * .35 / 448), 40 / 90, 35 / 50], [.0225, .0442, .4444, .7])
assert near(math.sqrt(.15 * .85 / 100), .0357) and near([math.log2(1e6) - 2, math.log2(1e6 / 5e5)], [17.93, 1], .01)
assert near(.5 * .2, .1) and np.mean([r > w for r in (.9, .8, .4) for w in (.7, .3)]) == 5 / 6
assert near([1 - .95 ** 20, .05 / 20, 1 - .988 ** 10], [.6415, .0025, .1137])
assert near([sig(1.2), sig(.2), sig(.3), sig(-.3)], [.7685, .5498, .5744, .4256])
def bound(p, ph, valid):                                      # both sides of the hallucination bound
    p, ph, valid = map(np.asarray, (p, ph, valid)); E = (~valid).sum(); A = ph > 1 / E
    iiv = .5 * p[~A].sum() + .5 * (A & ~valid).sum() / E
    return ph[~valid].sum(), 2 * iiv - valid.sum() / E - abs(p[A].sum() - ph[A].sum()), iiv
assert near(bound([1, 0, 0, 0, 0], [.6] + [.1] * 4, np.arange(5) == 0), [.4, -.65, 0])
assert near(bound([1.] + [0] * 364, [1 / 365] * 365, np.arange(365) == 0), [364 / 365, 1 - 1 / 364, .5], 1e-9)
g = np.random.default_rng(0)
for _ in range(500):
    n = int(g.integers(3, 12)); v = np.arange(n) < g.integers(1, n); p = g.dirichlet(np.ones(n)) * v; p /= p.sum()
    left, right, _iiv = bound(p, g.dirichlet(np.ones(n) * .5), v); assert left >= right - 1e-12
cnt = Counter("aaabbcdeef"); assert sum(c == 1 for c in cnt.values()) == 3
th = ln(1.5); assert near([sig(th), th * 400 / ln(10), 1 / math.sqrt(24) * 400 / ln(10)], [.6, 70.44, 35.46], .01)
assert near([math.sqrt(.1 / 1000), .01 / .02, 2.8 * math.sqrt(.2 / 200), 45 / 90, 38 / 50], [.01, .5, .0885, .5, .76])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Slice evaluation

**Fundamentals.** A model answers 81 of 90 examples in language A and 3 of 10 in language B correctly. Give the accuracy for each language.

**Follow-up.** Compute the accuracy over all examples and the mean of the two language accuracies. Which use case does each quantity represent?

### Worked solutions

**Fundamentals.** In language A the accuracy is $`81/90=90\%`$, and in language B it is $`3/10=30\%`$.

**Follow-up.** Over all examples the accuracy is $`(81+3)/(90+10)=84\%`$. The mean of the two languages is $`(90\%+30\%)/2=60\%`$. The first number describes an average request if the test has the same mix of languages as the real traffic. The second gives each language the same weight and makes the gap visible. The value for language B rests on only 10 examples. Its standard error is $\sqrt{0.3\cdot0.7/10}=0.14$, so it is very uncertain, and more examples are needed before a decision.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Jurafsky and Martin, *Speech and Language Processing* (3rd ed. draft), covers evaluation and multilingual NLP; *Foundations of Large Language Models* ([B09](source:B09)) covers LLM evaluation, hallucination, and alignment; *Fairness and Machine Learning* ([B14](source:B14)) treats harms and their measurement. Primary sources: Papineni et al., "BLEU" (2002); Lin, "ROUGE" (2004); Post, "A call for clarity in reporting BLEU scores" (2018); Zhang et al., "BERTScore" (2020); Rei et al., "COMET" (2020); Conneau et al., "Unsupervised cross-lingual representation learning at scale" (XLM-R, 2020); Petrov et al., "Language model tokenizers introduce unfairness between languages" (2023); Ji et al., "Survey of hallucination in natural language generation" (2023); Min et al., "FActScore" (2023); Kadavath et al., "Language models (mostly) know what they know" (2022); Kuhn, Gal, and Farquhar, "Semantic uncertainty" (2023); Wallace et al., "The instruction hierarchy" (2024); Carlini et al., "Extracting training data from large language models" (2021); Liang et al., "HELM" (2023).

For the theory sections added in November 2026: Miller, "Adding error bars to evals" (2024, arXiv:2411.00640); Heineman et al., "Signal and noise" (2025, arXiv:2508.13144); Maia Polo et al., "tinyBenchmarks" (2024, arXiv:2402.14992); Singh et al., "The leaderboard illusion" (2025, arXiv:2504.20879); Oren et al., "Proving test set contamination in black box language models" (2023, arXiv:2310.17623); Shi et al., "Detecting pretraining data from large language models" (Min-K%, 2023, arXiv:2310.16789); Duan et al., "Do membership inference attacks work on large language models?" (2024, arXiv:2402.07841); Kalai and Vempala, "Calibrated language models must hallucinate" (2024, arXiv:2311.14648); Kalai et al., "Why language models hallucinate" (2025, arXiv:2509.04664); Angelopoulos et al., "Conformal risk control" (2024, arXiv:2208.02814); Quach et al., "Conformal language modeling" (2024, arXiv:2306.10193); Chung et al., "UniMax" (2023, arXiv:2304.09151); Wendler et al., "Do llamas work in English?" (2024, arXiv:2402.10588). The cited work describes the assumptions behind the hallucination bounds and the grading trade-offs.

*Added in December 2026.* On multilingual tests: Singh et al., [Global-MMLU](https://arxiv.org/abs/2412.03304) (2024). On agents: Yao et al., [τ-bench](https://arxiv.org/abs/2406.12045) (2024); Zhu et al., [best practices for agentic benchmarks](https://arxiv.org/abs/2507.02825) (2025); Kwa et al., [measuring the ability to complete long tasks](https://arxiv.org/abs/2503.14499) (2025). On coding tests: OpenAI, [why we no longer evaluate SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) and [separating signal from noise in coding evaluations](https://openai.com/index/separating-signal-from-noise-coding-evaluations) (2026). On models that recognize tests: Needham et al., [Large language models often know when they are being evaluated](https://arxiv.org/abs/2505.23836) (2025). These sources were read as abstracts and search extracts, and the numbers quoted are those of the authors. Public interview guides, for example [InterviewBit](https://www.interviewbit.com/varsity/blog/llm-interview-ques/) and [a question bank for evaluation engineers](https://vionwinnie.github.io/engineering/ml-evaluation-engineer-question-bank/), name metrics, model judges and contamination as subjects. They are preparation guides and not records of particular interviews. The questions marked as reported come from [PracHub](https://prachub.com/interview-questions/evaluating-an-llm-in-production-offline-test-sets-graders-and-live-product-metrics), [Glassdoor](https://clear.glassdoor.nl/Interview/applied-scientist-interview-questions-SRCH_KO0,17_IP47.htm) and the collection [50 RAG interview questions reported from real loops](https://aiengineeringinsider.substack.com/p/50-rag-interview-questions-reported) (2026). On benchmarks: Phan et al., [Humanity’s Last Exam](https://arxiv.org/abs/2501.14249) (2025); Wei et al., [SimpleQA](https://arxiv.org/abs/2411.04368) (2024); Zhou et al., [IFEval](https://arxiv.org/abs/2311.07911) (2023). On length: Dubois et al., [Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475) (2024).

