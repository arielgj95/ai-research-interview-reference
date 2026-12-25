# Company tracks and interview loops

Two people are preparing for interviews. Both know enough about machine learning to do the job. The first one gets a list of “the 200 most asked questions” and works through it from the top. The second one asks three questions first: Which conversations will there be? What does each interviewer have to write down afterwards? And in which of them am I weakest? Then she divides her evenings accordingly. After two months, the first one has solved more problems, and the second one has a better chance.

This chapter is about the second way. It explains how a hiring process works, from the first message to the signed contract, and what each step is meant to find out. It says what is known about particular companies, and how well it is known. Then it shows how to make a plan with real hours, how to speak about your own work, and what to do when something goes wrong. The technical subjects have their own chapters. Here we build the frame around them.

Two invented people go with us. **Mara** has worked for four years as a machine-learning engineer at an online shop, where she improved the product search. She is good at models and slow at coding puzzles. She looks for a job as a machine-learning engineer at a larger company. **Jonas** is finishing a doctorate on training language models efficiently. He would like to become a research engineer at a laboratory that builds such models. All their dates, numbers and sentences are made up for this book.

### Three kinds of statements

Advice about interviews has a problem. Somebody was interviewed once, wrote about it, and a year later ten websites repeat it as a rule. So this chapter keeps three things apart.

An **official** statement comes from a page of the company itself. It tells you what the company wants candidates to know. It is usually general, and it can change overnight. A **report** comes from a candidate, often without a name, or from a preparation site that has collected such reports. It describes one interview in one team, or an average whose origin nobody can check. A **recommendation** is what this book makes of it. When a sentence says “prepare Chapter 78 first”, this is our opinion about what is useful. It is not a prediction of what you will be asked.

All pages about companies were opened on 25 December 2026, unless the text says something else. When you read this, some will have changed. The most important source is always the message from your own recruiter.

## The structure of a technical loop

### The words of the trade

The following words appear in every invitation. They are often used as if everybody knew them.

| Word | What it means |
|---|---|
| Recruiter | An employee of the company who looks for candidates, organizes the interviews and brings you the decision. Recruiters do not decide alone, but they want you to succeed. They are paid to fill the position |
| Hiring manager | The person who would be your boss and who needs somebody for the team |
| **Recruiter screen** | A first call of about half an hour. It checks whether your experience, your wishes, the place, the work permit and the salary fit at all |
| **Technical screen** | A first test of your skill before the company invests a whole day in you. It is a live interview or an online test |
| Online assessment | A timed test on a website, without an interviewer. **CodeSignal** and HackerRank are two such websites. The problems are given there, you write the program in the browser, and tests that you cannot see judge it |
| Take-home | A task that you solve alone at home, in a few hours or days |
| **Loop** | The set of interviews that together lead to the decision, often four to six of them |
| **Onsite** | The same as the loop. The name comes from the time when candidates came to the office for a day. Now it is mostly a series of video calls |
| Round | One interview of the loop |
| Rubric | The list of points that an interviewer has to judge, with a description of what is poor, acceptable and very good |
| Packet | Everything that is written about you: CV, notes and votes of all interviewers |
| **Debrief** | The meeting in which the interviewers compare their notes |
| **Hiring committee** | A group of experienced employees who did not interview you. They read the packet and decide or recommend |
| Bar raiser | Amazon's name for a trained interviewer from another team who takes part in the loop as a neutral person |
| Level | The step on the company's career ladder, such as “L4” or “senior”. It fixes what is expected of you and roughly what you are paid |
| STAR | Situation, task, action, result: an order for telling a story from your work |

### One process from the beginning to the end

Here is Mara's process at one of her companies. The dates show how the pieces follow each other. They are an example, not an average.

| Day | What happens | What the company learns |
|---|---|---|
| 1 | Mara sends an application with a CV that fits this position | Is there a reason to talk to her? |
| 9 | A recruiter calls for 30 minutes | Do wishes, experience, place and level fit? |
| 17 | Technical screen: one coding problem and a few questions about models, 60 minutes | Can she write a working program while somebody is watching? |
| 24 | The recruiter invites her to the loop and explains the five rounds | |
| 38, 39 | Loop: two coding rounds, one design of a machine-learning system, one round on models and her last project, one on how she works with others | A judgement on every point of the rubric |
| 42 | Debrief. The interviewers have written their notes before | Hire or not, and at which level? |
| 46 | The recruiter calls with the result | |
| 48 to 56 | Offer, questions, negotiation, signature | Does she want to come? |

Between day 24 and day 38 there are two weeks. This gap is a gift, and it is often possible to ask for it. A sentence like this is normal: *“Thank you, I am happy to go on. I would like to prepare properly. Would the week of the 14th be possible?”*

The shape is similar in many companies, but the order and the number of rounds differ. **Coding** rounds are one to three. **Design** rounds are one or two. In them you plan a system on a shared drawing board, for example a general distributed system, a machine-learning system, an object-oriented program or a product. Research roles add one or two rounds on machine learning: many short questions (**breadth**), a long conversation about your own work (**depth**), or a discussion of research. And there is always something about behaviour, sometimes as its own round, sometimes as ten minutes of every round. Most interviews last between 45 and 60 minutes.

### What a round leaves behind

After you have left the call, the interviewer writes a note. The decision is made with these notes. People who never met you may read them. So a useful question for every round is: *what can this person write about me?*

The points of the rubric are similar everywhere. For coding, they are problem solving, the quality of the code, testing and communication. For design, they are the requirements, the overall plan, depth in some places, the comparison of alternatives, and the operation of the finished system. For machine learning, they are correctness, understanding and judgement. For behaviour, they are responsibility, cooperation, dealing with conflicts and unclear situations, and effect.

Look at two notes about the same problem. Both candidates wrote the same correct program.

*“Solved it. Was silent for most of the time. When I asked about the running time, he said it was fine. I do not know whether he saw the case of an empty list.”*

*“Asked first whether the list may be empty and whether numbers repeat. Proposed the slow solution with two loops, said why it is too slow for a million entries, and moved to a dictionary. Tested by hand with three examples and found her own mistake with repeated numbers.”*

The second note contains four pieces of evidence. The first contains one. The candidates may be equally good, but the first one kept his good thoughts to himself. This is the whole reason for the advice “think aloud”. It does not mean that you should talk all the time. It means that each important decision should be heard once: what you assume, which way you choose, why not the other one, and how you know that the result is right.

### From the notes to the decision

The interviewers usually vote on a small scale, for example “strong yes, yes, no, strong no”. They write their note *before* they speak to each other. Otherwise the first opinion in the room would colour all others. Chapter 146 shows with a small simulation how much is lost when interviewers talk first.

How the votes are combined differs. In some companies the hiring manager decides after the debrief. In others a committee does, which did not meet you. This is less strange than it sounds: a committee sees many packets and can keep the standard equal between teams. For you it has one practical consequence. A good conversation that leaves no evidence on paper does not help you.

In the same step the **level** is fixed. It depends mostly on the design round and on the stories about your work, because there one sees how large the problems were that you have handled. We return to this in the section on seniority.

### How much does practice change the chance of passing?

Let us calculate. Suppose that a loop has five rounds. For each round you have some chance $p$ of a good result. Suppose further, for the moment, that the rounds do not influence each other, and that all five must be good. Independent chances are multiplied, so the chance of the whole loop is

```math
P(\text{all good})=p\cdot p\cdot p\cdot p\cdot p=p^5.
```

With $p=0.8$, which is a strong candidate, this is $0.8^5\approx0.328$. So somebody who does well in four of five interviews passes only one loop in three. This number comforts many people. A rejection is the normal result, also for good candidates.

Not every company demands that all rounds are good. Suppose that one weak round is forgiven. There are five possibilities for *which* round is weak, and each has the chance $p^4(1-p)$. Therefore

```math
P(\text{at most one weak})=p^5+5p^4(1-p).
```

For $p=0.8$ this gives $0.328+5\cdot0.4096\cdot0.2\approx0.737$. The rule of the company matters as much as your skill, and you usually do not know the rule.

Now to practice. If the rounds have different chances $p_1,\dots,p_5$, the strict rule gives their product. Improving round $i$ from $p_i$ to $p_i'$ multiplies the product by $p_i'/p_i$. The same gain of 0.1 is worth more where the chance is small: from 0.5 to 0.6 the loop improves by the factor 1.2, from 0.9 to 1.0 only by the factor 1.11. This is the arithmetic behind the advice to work on your weakness. And if the loop has *two* coding rounds, the factor for coding counts twice.

Mara estimates her chances honestly after five practice interviews: 0.45 for each of the two coding rounds, 0.60 for design, 0.80 for questions on machine learning and 0.65 for the stories. The product is $0.45\cdot0.45\cdot0.60\cdot0.80\cdot0.65\approx0.063$. Today she would pass one such loop in sixteen.

One assumption is still wrong. The rounds are not independent. You slept badly, or the subject of the position suits you well, and then all rounds move together. The program contains this as a common part of the day, which pushes all five results up or down.

```python
from statistics import NormalDist

normal = NormalDist()


def loop_chance(rounds, allowed=0, same_day=0.0):
    """Chance of a loop with at most `allowed` weak rounds.

    `same_day` between 0 and 1 says how much the rounds rise and fall together.
    """
    steps = 400
    total = 0.0
    for k in range(steps):
        # One possible day out of 400 equally likely ones, from bad to good.
        day = normal.inv_cdf((k + 0.5) / steps)
        # chance[w] = probability of w weak rounds so far on such a day
        chance = [1.0] + [0.0] * len(rounds)
        for p in rounds:
            level = normal.inv_cdf(p) + same_day ** 0.5 * day
            good = normal.cdf(level / (1 - same_day) ** 0.5)
            for w in range(len(rounds), 0, -1):
                chance[w] = chance[w] * good + chance[w - 1] * (1 - good)
            chance[0] *= good
        total += sum(chance[: allowed + 1])
    return total / steps


print("chance per round   all five good   one weak round allowed")
for p in (0.6, 0.7, 0.8, 0.9):
    strict, mild = loop_chance([p] * 5), loop_chance([p] * 5, allowed=1)
    print(f"{p:16.1f}   {strict:13.3f}   {mild:22.3f}")

mara = [0.45, 0.45, 0.60, 0.80, 0.65]
print("Mara today:", round(loop_chance(mara), 3))
better_design = [0.45, 0.45, 0.70, 0.80, 0.65]
better_coding = [0.55, 0.55, 0.60, 0.80, 0.65]
print("design +0.10:", round(loop_chance(better_design), 3))
print("coding +0.10:", round(loop_chance(better_coding), 3))

for same_day in (0.0, 0.3, 0.6):
    one = loop_chance([0.8] * 5, same_day=same_day)
    print(f"rounds at 0.8, common part {same_day}: {one:.3f}")
```

The outputs:

| Question | Result |
|---|---|
| Five rounds with 0.7 each, all must be good | 0.168 |
| The same, one weak round forgiven | 0.528 |
| Five rounds with 0.9 each, all must be good | 0.590 |
| Mara today | 0.063 |
| Mara, design better by 0.10 | 0.074 |
| Mara, both coding rounds better by 0.10 | 0.094 |
| Rounds with 0.8 each, common part 0, 0.3, 0.6 | 0.328, 0.440, 0.550 |

The two lines about Mara show where her hours should go. The same improvement of 0.10 brings much more in coding than in design. The last line shows the effect of the common part. If good and bad rounds come together, more loops are completely good, and more are completely bad. So it is worth a lot to be rested and to interview for positions that suit you, because this helps all rounds at once.

The model also says something about several companies. If one loop is passed with the chance 0.328, then three independent loops all fail with the chance $(1-0.328)^3\approx0.303$. At least one succeeds with 0.697. Two or three processes are therefore much safer than one. But they are independent only in part, because it is always the same person who goes in with the same gaps.

What the model does *not* know is important too. Nobody can measure $p$ exactly. Companies do not publish their rules. And a “weak round” is not a yes or a no. Use the calculation for one purpose: to decide where the next ten hours help most.

A last piece of evidence about luck. The company interviewing.io lets people practise interviews with experienced engineers, who give marks from 1 to 4. In its [own analysis](https://interviewing.io/blog/after-a-lot-more-data-technical-interview-performance-really-is-kind-of-arbitrary) of more than a thousand such interviews, only about 20 percent of the people had steady marks from one interview to the next. The company sells practice interviews, the participants chose themselves, and the text gives no error bars. So take the direction and not the number: the same person has good and bad days.

## Before the first conversation: application, CV and referral

### Read the advertisement like a specification

A job advertisement is a wish list with a few real conditions in it. Take a pen and sort its sentences into three groups: *must be there*, *would be good*, and *what they will do with this person*. The third group is the most valuable one, because the interview questions grow out of it.

Mara reads: “You will improve the ranking of our marketplace search. You have shipped machine-learning models to production. You write good Python and at least one compiled language. Experience with online experiments is a plus.” She notes: must be there, a model in production and good Python. Would be good, the compiled language and experiments. Work, ranking in a marketplace. So the design round may well be about search, ads or recommendations. Chapters 78 to 80 come to the top of her list. She has written C++ only at university. She does not hide this, but she does not put “C++” into her list of strengths either.

If you fulfil the real conditions and about half of the wishes, apply. Leaving out an application because of one missing wish is a common mistake. Google states on its [page about hiring](https://www.google.com/about/careers/applications/how-we-hire/) that the minimum qualifications must be met and visible in the CV. So in that case the minimum list is a hard line.

### What a CV line has to do

Somebody reads your CV for a very short time, and this person may not know your field. Each line should answer three questions: what was better afterwards, how was it measured, and what did *you* do? Google recommends the formula “accomplished X, as measured by Y, by doing Z”. Here are three lines before and after.

| Weak line | Better line | Why |
|---|---|---|
| Responsible for the search ranking | Raised the share of searches that end in a purchase by 1.8 percent (test with 2 million users) by replacing hand-written rules with a gradient-boosted ranker | The effect, the measurement and the method are visible |
| Worked with Python, PyTorch, Spark, Kubernetes, SQL | Built the daily training pipeline (Spark, 400 GB per day) and cut its running time from 9 hours to 2 | The tools appear where they were used, with a size |
| Research on efficient training of transformers | Showed that a third of the attention computations can be left out without measurable loss in 3 of 4 tasks. Paper at a workshop, code used by 2 other groups | A claim, its limits and a sign that others found it useful |

Notice “3 of 4 tasks” in the last line. Jonas names the limit himself. This looks weaker for one second and stronger for the rest of the process, because every interviewer in his field would ask about it.

Some practical points. One page is enough in the first years, two pages later. The strongest and most fitting things stand at the top. Anthropic writes on its [careers page](https://www.anthropic.com/careers) that independent research, blog posts and contributions to open-source projects belong at the top of the CV. A letter is often not needed. Google says that it does not require one. Send a PDF with text that can be copied, because a program may read it before a person does. And everything in the CV is an invitation to ask. If you cannot talk about a line for ten minutes, take it out.

May you write a CV with an AI tool? The official rules of several companies are similar. LinkedIn [allows](https://careers.linkedin.com/Howwehire/ai-usage) help with CVs and letters as long as they describe your real experience. Anthropic's [guidance for candidates](https://www.anthropic.com/candidate-ai-guidance) asks you to write the first draft yourself and then improve it with the tool. It forbids inventing experience. This is also a good rule where nothing is written.

### Referrals

A **referral** is a recommendation by somebody who works at the company. This person enters your name in an internal system. A recruiter then usually looks at your CV earlier. A referral does not replace an interview.

It seems to help. An [economic study](https://econpapers.repec.org/RePEc:oup:qjecon:v:130:y:2015:i:2:p:805-839) with personnel data from nine large firms found that referred applicants are hired more often than others, although their skills look similar. The abstract gives no size of the effect. And it is not a clean experiment for you: people who are recommended also know more about the job.

Google DeepMind's [interview guide](https://storage.googleapis.com/deepmind-media/DeepMind.com/Assets/Docs/interviewing-at-google-deepmind.pdf) explains what is behind it. An employee may refer you if he or she can vouch for your work, for example as a former colleague. Employees cannot refer strangers who write to them on the internet. So do not send fifty messages to people you do not know. Write to five who know your work, and make it easy for them:

*“Hello Lena, I saw that your company is looking for an engineer for marketplace ranking (link). Since we worked together, I have led the new search ranker at our shop. I attach my CV and three sentences that you could use. If you are not comfortable recommending me, please just say so. A few honest words about the team would help me too.”*

The last two sentences are the important ones. They let her refuse without embarrassment, and they ask for something that is easy to give.

### Something that people can look at

For a **portfolio**, one finished thing is better than ten beginnings. A small project with a clear question, a description, one command that runs it, tests and an honest paragraph about what did not work shows more than a long list. For researchers, it is the paper together with code that another person can run. Remove passwords, private data and everything that belongs to your employer before you publish it.

This helps most for people without a direct path. Someone who changes from physics to machine learning can rebuild a known result, measure where it fails, and write two pages about it. In the interview, this becomes the project that is discussed.

### How many applications, and when

If about one application in ten leads to a call, how many do you need? The chance that $n$ applications all fail is $0.9^n$. For $n=20$ it is $0.9^{20}\approx0.122$, so with 20 applications you get at least one call with a chance of 0.878. The one in ten is an assumption. After your first twenty applications you know your own number. If nobody calls after thirty, practising algorithms will not help. The CV, the choice of positions or the way to the company has to change.

Some companies limit the number. The following rules come from their own pages.

| Company | Rule on its page |
|---|---|
| Google | Up to three jobs within 30 days. Usually wait at least a year before applying again for the same kind of role |
| Anthropic | Apply again after 12 months, or earlier if your experience has clearly changed |
| Bending Spoons | One application at a time. At least one year before applying again for a similar job |
| NVIDIA | No official limit. The page recommends the three to five roles that fit best |
| Meta | Several roles are possible if you meet the minimum of each |

This has a consequence for the order. Do not begin with the company that you want most, but also do not leave it to the end. Mara starts with two companies that she finds interesting but not decisive. She learns how the calls feel. Two weeks later she applies to the three that matter. So their loops fall into the same month, and offers, if there are any, come close together.

### Beware of false recruiters

Criminals pretend to be recruiters in order to get data or money. Anthropic warns that its recruiters write only from addresses ending in @anthropic.com and never ask for money or bank details before the first day of work. Use the same test everywhere. Look for the position on the company's own site, answer only to its own address, never pay, and do not install programs that a stranger sends you “for the interview”.

## The first two conversations

### The recruiter screen

The recruiter usually is not an engineer. She has a list with open questions: What do you do now? Why do you want to change? Why us? Which level? Where can you work, and do you need a permit? What salary do you expect? When could you start? If the answers fit, she wants to pass you on.

The most frequent first sentence is “Tell me about yourself.” Prepare an answer of about 90 seconds with three parts: what you do now, one result you are proud of, and why this position is the next step.

*A weak answer:* “I studied computer science in Turin, then I did a master's degree, then I worked for a small company for one year, where I did a bit of everything, then I went to my current employer…” It follows the calendar. After a minute, the recruiter still does not know what Mara is good at.

*A better answer:* “I am a machine-learning engineer at an online shop, and I am responsible for the model that orders the search results. Last year I replaced a set of hand-written rules by a learned ranker. In a test with two million users, 1.8 percent more searches ended in a purchase. I like exactly this kind of work, where a model meets real users. At my present company, the search is now stable, and the next problems there are small. Your marketplace has millions of sellers and very new products, and I would like to work on that.”

It is better for a simple reason. The recruiter can write down three facts: her responsibility, a measured result, and a reason to change that does not complain about anybody.

*Salary.* The question comes early, and you know least at this moment. An honest and calm reply is: *“I would like to understand the level and the task first. Can you tell me the range that is planned for this position?”* In many places, the advertisement must state the range, so read it first. If the recruiter insists, give a range that you have looked up for this place and level, and say what it contains. In some regions employers may not ask what you earn now. Do not invent a number. A false statement can cost you the job later.

*Your questions.* The recruiter is the only person who can tell you how your loop works. Ask directly, and ask for it in writing. Here is a message that Mara sends after the call:

*“Thank you for the conversation. To prepare well, I would like to ask: How many rounds are there, how long are they, and what is the subject of each? Can I run the code in the coding rounds, and in which tool do we work? Is an AI assistant allowed, forbidden or expected? Is the design round about machine learning or general systems? For which level am I considered? And is there anything that candidates for this team often underestimate?”*

These are fair questions, and a good recruiter can answer most of them. Asking them is not a sign of weakness. A company that hides its format learns less about its candidates.

### The call with the hiring manager

Often there is a second call, with the person who leads the team. This is a real interview, even if it is called a chat. The manager wants to know: Can this person do what I need in the next six months? Will he understand the problem, or does he have to be told every step? Candidates for software engineering at OpenAI report a call in which they describe what they have built, what they would like to do next and their latest project in depth. Then the manager presents the team ([PracHub, September 2026](https://prachub.com/interview-questions/hiring-manager-call-walk-through-your-past-work-interests-and-latest-project)).

Prepare one project so well that you can explain it in one minute, in five and in twenty. And have an answer to “What do you want to do next?” that belongs to *this* team. Jonas says: *“In my thesis I made training cheaper on 64 processors. I would like to find out which of these ideas survive on some thousands, and I cannot do this at a university.”* The manager hears a real wish, a limit that he knows himself, and a reason why Jonas needs exactly such a place.

## What is reported about specific companies

For each company there are up to three parts: what its own pages say, what candidates or preparation sites report, and which chapters we recommend. Read your one or two companies and skip the rest. The table gives the official facts at a glance. “Not stated” means that the page we read does not say it. It does not mean that nothing is known inside the company.

| Company | Official steps | Number and length, if stated | How long it takes, if stated |
|---|---|---|---|
| OpenAI | CV, first call, skills test, final interviews, decision | Final: 4 to 6 hours with 4 to 6 people in 1 to 2 days | Up to a week per step |
| Anthropic | Not listed as steps. Live coding in technical interviews, questions on experience and motivation | Not stated | Not stated |
| Google DeepMind | First interviews, skills interviews, final interviews, decision | First call 30 minutes, then two or three skills interviews | 4 to 10 weeks |
| Google | CV, possible assessments, recruiter calls, possible project work, panel of interviews, decision | One or two recruiter calls | About 6 to 8 weeks |
| Meta | Application, recruiter call, interviews, decision | Three rounds of 45 minutes in a text of 2022 | Not stated |
| Amazon (experienced software engineer) | Application, phone screen, loop, decision | Screen 60 minutes, then five interviews of 55 minutes | Result within 5 business days after the loop |
| G-Research (quantitative and ML research) | Application, online quiz, technical interviews, leaders | Usually four interviews of an hour, for ML candidates two | First answer within a week |
| Bending Spoons | CV, a few tasks, interviews. Varies by job | Not stated | A few weeks to a few months |
| NVIDIA | Application, interviews, decision | 30 to 60 minutes each. One interview in person before an offer | Decision in a few weeks |
| Uber (ML and AI engineers) | Recruiter call, technical screen, three interviews, decision | 30 minutes, then four times 60 | Not stated |

**OpenAI.** *Official.* The [interview guide](https://openai.com/interview-guide/) describes a review of the CV, an introductory call, one or more tests of skill that depend on the team, and final interviews. The tests can be pair coding, a task for home or a technical test. The final interviews are virtual unless you prefer the office in San Francisco. They concentrate on your own field and are meant to bring you to the edge of what you know. For engineers, the guide names well-designed solutions, good code, performance and tests. It also looks at how you explain decisions, work with others and take feedback. *Reports.* Candidates describe practical programming tasks that grow in several parts, a presentation of a project with three or four slides and many interruptions, and questions on motivation and on the safety of AI ([PracHub, autumn 2026](https://prachub.com/interview-questions/behavioral-why-openai-ai-safety-views-0-to-1-work-feedback-defining-success)). *Recommendation.* Chapters 60 to 67 for implementation and research reasoning. Chapters 89, 91, 92, 95 and 101 for inference, training after pretraining, agents and evaluation. For coding 105 to 129, above all the practical tasks in 129 and 162. For the project talk Chapter 166, for system design Chapter 135. The problems there are written for this book. They are not a collection of OpenAI's questions.

**Anthropic.** *Official.* The [careers page](https://www.anthropic.com/careers) says that interviews take place over Google Meet. Technical ones use live coding tools such as Colab and CodeSignal. You may look things up, but you should know the basic syntax and the standard library. Interviews also cover your experience and motivation. The page says that engineers do much research and researchers do much engineering, and that about half of the technical staff had no experience in machine learning before. It gives no feedback on CVs or interviews. *Reports.* An early timed test with one project in several levels (Chapter 161), a **concurrent web crawler** that is first written with one thread and then with several ([PracHub, technical screen, October 2026](https://prachub.com/interview-experiences/anthropic-software-engineer-interview-experience-concurrent-web-crawler-single-threaded-then-multi-threaded)), and a conversation about values, with questions about why Anthropic, about a principle kept under pressure and about what the company could do better. *Recommendation.* Chapters 91, 92, 95, 97 and 101 for safeguards, evaluation, secure agents and serving, and Chapter 59 for looking inside models. For practical coding 106, 107, 110 and 129, for concurrency 66 and 127, where the crawler is explained. Chapter 136 has design mocks, and Chapter 166 treats the values round.

**Google DeepMind.** *Official.* The [careers page](https://deepmind.google/careers/) names four stages and says that the exact steps depend on the role. First comes a 30-minute call with a recruiter and perhaps one with the hiring manager. Then follow two or three calls about the skills of the role, with possible future colleagues. In the final stage you meet team leads and leadership. Candidates receive information for their role before each stage. The linked guide recommends the STAR order for answers, asks for data about your effect, and says that you should admit openly when you do not know something. *Reports.* Anonymous reports of several years describe oral quizzes on machine learning, mathematics and statistics, coding, and conversations about papers. Few of them are from 2026. *Recommendation.* Mathematics and statistics from Chapters 1 to 6, the model chapters of your field, research reasoning from 60 to 67, the systems side from 90, 91, 93, 95, 99 and 101, and algorithms from 105 to 129. Chapter 164 trains short oral answers, Chapter 134 has design mocks. This is a route for study. A quiz is not promised to anybody.

**Google.** *Official.* Google's page on [hiring](https://www.google.com/about/careers/applications/how-we-hire/) describes an application, possibly an online questionnaire about your way of working (Google Hiring Assessment) and a coding exercise, one or two short calls with the recruiter, possibly a small project, and a panel of interviews. All candidates for a role are judged with the same rubric. Brain teasers are not asked, because they did not predict success at work. The page on [interviews](https://www.google.com/about/careers/applications/interview-tips/) asks for examples from your work with data, recommends STAR, and says that some roles are again interviewed in person. *Reports.* A [preparation site](https://www.aced.io/guides/google-software-engineer-interview) describes a phone screen, two or three coding rounds, a round on “Googleyness and leadership” (how you deal with unclear situations, with others and with responsibility), a system design round for experienced people, the search for a team, and then the hiring committee. *Recommendation.* Chapters 111 to 126 and 128, because coding problems with changing conditions are the best described part. For products like search, ads and video recommendation Chapters 78 to 80. For stories Chapter 146.

**Meta.** *Official.* The [page on hiring](https://www.metacareers.com/hiring-process/) contains the largest change of this edition. Many technical interviews now have an AI assistant built into the editor (CoderPad), and candidates are expected to use it. You may choose the model. Judged are problem solving, coding, finding errors and cooperation. The design interview uses the same tool with diagrams written as text (Mermaid). Tools from outside are forbidden. In your profile you can try the environment before. An older [post of 2022](https://www.metacareers.com/blog/preparing-for-your-software-engineering-interview-at-meta/) describes the classic form: a screen with two problems in 35 minutes, then three rounds of 45 minutes on coding, on design and on behaviour. The design round is about a system or a product and usually contains no code. *Reports.* A [preparation site](https://www.aced.io/guides/meta-software-engineer-interview) says that the round with the assistant lasts about 60 minutes, replaces one of two coding rounds, and often begins with errors in code that others wrote. *Recommendation.* Fluency in the standard patterns with Chapters 111 to 123 and the timed exercises of 128, then Chapter 163 for work with an assistant. For machine-learning engineers, ranking and recommendation: Chapters 73, 78, 80, 83 and 100, and the mocks of 137.

**Amazon.** *Official.* For [experienced software engineers](https://atoz.amazon/en-us/jobs/hiring-process/interview-prep/software-development-engineer-iii), Amazon describes a phone screen of 60 minutes, half about its Leadership Principles and half about coding and system design. The loop has five interviews of 55 minutes. Each interviewer typically asks two or three questions about your past behaviour. You write real code, not pseudocode. In the design question, you are expected to ask questions back. The [topics page](https://atoz.amazon/en-us/jobs/hiring-process/interview-prep/software-development-topics) lists object-oriented design, databases, distributed computing and others. For [applied scientists](https://atoz.amazon/en-us/jobs/hiring-process/interview-prep/applied-scientist) there are one or two screens and four interviews, with breadth, depth, coding and a technical talk among the subjects. The [page of Amazon Web Services](https://aws.amazon.com/careers/how-we-hire/) describes **bar raisers** as neutral people who look at the long term and not at the urgent need of the team. *Reports.* PracHub lists many questions of autumn 2026 about how candidates use generative AI at work and how they notice its mistakes. *Recommendation.* Chapter 107 for object-oriented design (a parking lot, a file system, a library), Chapters 79 to 81, 84, 99 and 100 for product search, ads, fraud, delivery and platforms, and Chapter 138 for mocks. Prepare stories with numbers for the Leadership Principles, each story for one or two principles. Chapter 165 treats the principles, the bar raiser and the loop for applied scientists in detail, and Chapter 63 has breadth and depth questions.

**G-Research.** *Official.* The [page for quantitative and ML research](https://www.gresearch.com/teams/quantitative-research-machine-learning/) describes an online quiz, either on quantitative thinking in general or on machine learning. Then there are typically four technical interviews of one hour, one of them on mathematics in depth. People with a profile in machine learning have two interviews about it, with mathematics, programming and statistics included. At the end one meets leaders of the firm. For software engineers, we found only an [article of 2018](https://www.gresearch.com/news/what-to-expect-from-a-quant-platform-software-engineering-interview/) with a small task for home, a round in which existing code is made testable and extended, a design round, algorithms, and a talk with a manager. It may be out of date. *Reports.* Candidates describe a written test of ten questions, each with several possible answers. *Recommendation.* For research Chapters 1 to 12, 53 and 61, with the trick questions in Problems 61.84 to 61.139, and the questions of Chapter 63. For implementation 60, 65, 106, 108 to 126 and 129. For reading and improving foreign code Chapter 110, for the quiz Chapter 164.

**Bending Spoons.** *Official.* The [answers to frequent questions](https://opportunities.bendingspoons.com/faq) describe a review of the CV, a few tasks and then interviews. All of it is online, and it varies by job. If your contact gives you no instructions for the preparation, none is needed. AI and help from others are forbidden at every stage unless you are asked to use them. The company says that it has systems to detect AI, and that it excludes people who break the rule. Only candidates in the later stages get feedback. *Reports.* Anonymous reports from 2021 to 2026 speak of tests in logical thinking, puzzles, system design and questions on statistics and programming. *Recommendation.* If you want to train the general skill, take Chapters 61 and 109 for logic and quantities, 108 and 128 for clear arguments, 164 for timed tests, and 70, 71 and 100 for the design of an app and its servers. No particular puzzle is promised.

**Uber.** *Official.* The [guide for ML and AI engineers](https://jobs.uber.com/en/uber-interview-guide/ml-ai-engineering-interview-guide/) is unusually concrete: a call of 30 minutes, a technical screen of 60 with coding and architecture, then three interviews of 60 minutes, on algorithms, on depth in your special field, and on cooperation and leadership. It recommends one or two past projects for each skill that is judged. *Recommendation.* Real-time prediction, arrival times, prices and markets with two sides, and experiments that switch between time periods: Chapters 84, 96 and 100.

**NVIDIA.** *Official.* According to the [hiring page](https://www.nvidia.com/en-eu/about-nvidia/careers/how-we-hire/), you talk with the hiring manager and team members for 30 to 60 minutes each. A coding exercise is possible. Before an offer there must be an interview in person at an office, and you bring a photo identification. Interns are the exception. Tools that were not allowed, such as ChatGPT, lead to exclusion. *Recommendation.* Processors, kernels, distributed training and the speed of inference: Chapters 38, 39, 89 and 98.

**Microsoft.** *Official.* The [page on technical interviews](https://careers.microsoft.com/v2/global/en/hiring-tips/technical-interviewing.html) speaks of short rounds of 45 minutes and four things that are judged: solving problems, design, coding and testing. It asks for real code, not pseudocode. *Recommendation.* Assistants for companies that keep the data of customers apart, and shared platforms: Chapters 88 and 99.

**Apple.** *Official.* The [interview tips](https://apple.com/careers/us/interview_tips.html) mention open questions about past work and, for some roles, a presentation, a case study, or an exercise in writing or coding. They ask you not to share secrets of other employers. *Recommendation.* Models on the device, privacy and personalization without collecting data, and models for images and sound: Chapters 87 and 93.

**Netflix.** *Official.* We found no current page about the steps of the interviews. The [culture memo](https://jobs.netflix.com/culture) explains the “keeper test”: managers ask themselves whether they would fight to keep a person who wants to leave. Read it before you talk about culture there, and form your own opinion. *Reports.* The number of rounds differs between sources, from three stages to six rounds. *Recommendation.* Recommendation, the composition of a page, experiments, and systems that survive failures: Chapters 78, 96 and 100.

**LinkedIn.** *Official.* The [hiring page](https://careers.linkedin.com/Howwehire) names application, conversation, interview and decision. Several team members each look at a different skill. *Recommendation.* The feed, recommendation of people and jobs, networks as graphs, ads and search: Chapters 78, 80, 83 and 100.

**TikTok and ByteDance.** *Official.* TikTok's [page](https://lifeattiktok.com/culture/hiringprocess) names application, interviews and offer, with an additional test for some roles. For technical roles it recommends practising coding challenges and thinking aloud. We found no page of ByteDance itself. *Reports.* Preparation sites disagree about the process. *Recommendation.* Recommendation at high speed with immediate reactions of the viewers, and the side of the creators: Chapter 78.

Chapter 138 contains longer maps of the subjects of these last companies. They are opinions of the authors about likely subjects, not descriptions of interviews.

### Are AI assistants allowed?

For a long time the usual answer was no. Now it depends on the company, on the round, and on the month. The pages say the following.

| Company | In live interviews |
|---|---|
| Meta | An assistant is built into many technical interviews, and you are expected to use it. No tools from outside |
| OpenAI | Some formats allow it, others do not. The preparation material says which |
| Anthropic | Not allowed, unless you are told otherwise. The same holds for tasks at home |
| Google DeepMind | Not allowed in interviews and tasks, unless you are told otherwise |
| Google | The general pages say that AI tools are not permitted |
| LinkedIn | Only if the recruiting team told you so in advance |
| Bending Spoons, NVIDIA | Forbidden without permission. Breaking the rule leads to exclusion |
| Amazon | The pages we read say nothing. In March 2025, [ITPro](https://www.itpro.com/business/careers-and-training/amazon-bans-ai-tools-during-job-interviews) reported internal rules that forbid it without permission |

The case of Google shows why one source is never enough. In May 2026, [the press reported](https://finance.yahoo.com/sectors/technology/articles/asking-kid-math-test-without-151500986.html) a trial for some junior and middle positions in the United States. There the candidates read, repair and improve existing code together with the assistant Gemini. In December, the general page still says that AI is not permitted. Both can be true: a general rule, and an exception about which the affected people are told. So the only safe way is to ask your recruiter, for *each* round, and to keep the answer.

A new kind of question belongs here. Reports of autumn 2026 from Amazon, Meta and Anthropic contain it in many forms: how do you use AI in your daily work, and when was it wrong? *A weak answer* is “I use it for everything, it makes me twice as fast.” *A better one:* “I let it write first versions of tests and of code that I could write myself. Last month it proposed a join that silently doubled some rows. I noticed because I always compare the number of rows before and after. Since then, this comparison is part of my template.” It names a use, a concrete error, how it was found, and what changed.

## Round formats reported in 2025–2026, and where they are practised

The names of the rounds are not protected. “Technical deep dive” means a talk with slides in one company and an oral examination in another. This section describes the formats one after the other, with a small example of each, and says where in the book you can practise. Part XXVII (Chapters 161 to 166) was written for the newer ones. The reports are anonymous, few, and sometimes contradict each other. Each one is a hint about what to practise. None describes every loop.

**Short algorithmic problems.** You get one or two problems with a clear input and output, for example: given the visiting times of customers, how many were in the shop at once at most? You have 20 to 45 minutes. The method is in Chapter 105, the patterns are in 111 to 126, and the timed exercises are in 128. Chapter 147 collects many short problems by pattern.

**Timed multi-level coding projects.** One project grows in four levels, for example a small database. First it stores and reads values. Then it lists them in order. Then values expire after some time. Then one can go back to an earlier state. In the reports, the next level opens when the tests of the present one pass. CodeSignal offers a standard test of this form, with one project, four levels and at most 90 minutes. This is according to [PracHub's summary](https://prachub.com/resources/airbnb-codesignal-industry-coding-assessment-2027-four-levels-90-minutes-scoring-and-what-comes-next) of its rules, because CodeSignal's own page could not be opened for this edition. Reports since 2024 name such a test for Anthropic, also with a banking system: transfers, then a ranking of the biggest spenders, then planned payments, then merged accounts. The danger is a first version that works but cannot grow. Chapter 161 solves three such projects.

**Practical engineering problems.** The task looks like a small piece of real software: a spreadsheet whose cells depend on each other, the command `cd` with links between folders, a store that writes to files of a fixed size, or an iterator that can stop and continue. Reports connect these with OpenAI. Working code with tests counts more than a clever trick. Chapter 162 solves all four. The crawler, which was mentioned above, belongs to this family. You start with one address, visit each page of the same host once, and later do it with several threads. The two difficult points are that checking “have we seen this address?” and marking it must be *one* step, and that an empty queue does not mean that the work is finished, because another thread may still be reading a page with new links.

**Numerical coding and debugging.** You write a part of a model without a library, for example a softmax that does not overflow, the distance between two probability distributions (KL divergence), or a search for the nearest neighbour without a loop. Or you receive a training script that runs but does not learn, and find the errors. Chapter 163 has both, and Chapters 60 and 148 to 150 contain many components to rebuild.

**Coding with an assistant.** This round is described above for Meta. The typical task has several files, and some code is already there, with errors. The interviewer wants to see whether you stay in control. Say what you want before you ask the assistant. Read what it returns. Run the tests after each step. And say when you reject a proposal and why. Chapter 163 gives a procedure.

**Take-homes and paid work trials.** You solve a task alone, or you work some days with the team. Both are reported mainly from young AI companies. Ask how many hours are expected, and respect this number. Write at the top of the README: *“I spent five hours. I left out the web interface and used the time to test the import of broken files, because this seemed to be the largest risk.”* The reader sees a decision and not an unfinished piece of work. Expect to be asked about every line afterwards.

**Quizzes and timed tests.** Many short questions, spoken or on a website: What does a p-value mean? What is the expected value of the larger of two dice? G-Research has an official quiz. Google DeepMind has quizzes according to older reports. Trading firms are known for mental arithmetic, and Bending Spoons for logic according to reports. Chapter 164 has a method for each and questions with checked answers.

**Design interviews.** You plan a system on an empty page in 45 to 60 minutes. The machine-learning form asks for the goal, the data, the model, the serving and the test of the whole. Chapter 68 gives the method, 78 to 101 the systems, 143 the classic ones without machine learning, and 130 to 142 complete mocks. Below you find one rehearsal.

**The project deep dive and the research talk.** You present your own work, and the interviewers dig. For OpenAI, candidates report three or four slides with many interruptions. Amazon lists a technical talk for applied scientists. The purpose is to find the border of your knowledge, and there always is one. Interviewers want to see that you know where it lies. So prepare for each project one page with five answers: What was the problem and for whom? What did *I* decide, and what was the alternative? How do we know that it worked? What did not work? What would I do differently today? Chapter 166 treats the talk with a plan for its minutes, and Chapter 146 has worked deep dives.

**Values and research discussions.** These rounds have no single correct answer, but they have weak ones. “What would you work on here?” needs a problem, a first experiment, and a result that would make you stop. “When did you hold on to a principle although it cost you something?” needs a real price. Chapter 166 prepares for both. The full loop of an applied scientist at Amazon, with the Leadership Principles and science problems, is in Chapter 165.

### A design-round rehearsal with changing requirements

Design interviewers like to change the task in the middle. You can practise this with a friend who needs no technical knowledge. He only has to say one sentence at the right moment.

The task: *“Users upload 20,000 images per day. They want to search them by typing words. A new image should be found within five minutes.”* The numbers are invented.

Begin with the goal and the units. What is found, a single image or an album? What is a good result, and how do we test it? For example with 500 typed queries for which people have marked the fitting images. Then draw four boxes: receiving the image, turning it into an **embedding** (a list of numbers so that similar contents have similar lists), putting it into the **index** (the structure in which the search looks), and answering queries. And say who is allowed to see which image, because a search that shows private pictures is worse than no search.

Now one calculation with units. A day has 86,400 seconds, so 20,000 images are one image every 4.3 seconds on average. If uploads in the busiest hour are five times as frequent, there is one every 0.86 seconds. If one machine needs 0.2 seconds for an embedding, it is busy for $0.2/0.86\approx23$ percent of the time, even in the busiest hour. So one machine is enough, and a second one stands ready in case the first fails. For five minutes of freshness, a simple solution works. Every two minutes, the new images are collected and added to the index.

After ten minutes your friend says: *“The images must be found after five seconds.”* What changes? The collection every two minutes is no longer possible. A common solution is a small second index in memory, which takes each new image at once. The search asks both indexes and merges the answers. At night the small one is emptied into the large one.

But this is only half of the answer. Write down where the five seconds go:

| Step | Time in the calm case | When 20 images wait |
|---|---|---|
| Upload finished, message sent | 0.3 s | 0.3 s |
| Waiting for the machine | about 0 s | $20\cdot0.2=4$ s |
| Embedding | 0.2 s | 0.2 s |
| Writing into the small index | 0.1 s | 0.1 s |
| Search notices the new entry | 1.0 s | 1.0 s |
| **Sum** | **1.6 s** | **5.6 s** |

The fast index does not help when twenty images wait in front of the embedding machine. If somebody uploads the photographs of a holiday, exactly this happens. So the new requirement is really about the queue. Possible answers are a second machine that starts when the queue grows, several images calculated together, or a promise with a percentage, for example “95 of 100 images within five seconds”. The test begins when the upload ends, and it stops when a permitted person finds the image and a person without permission does not. A test that starts later would hide the queue.

After the rehearsal, ask your friend three questions. Which assumptions did I say aloud? Did I notice what the new sentence changes, and what it leaves as it is? Did I still care about quality and permissions at the end?

## In the interview: silence, hints, nerves and honesty

### When you are stuck

It happens to everybody, and it is not the end. The interviewer does not judge the moment in which you stand still. She judges what you do then. Three steps help, in this order.

First, say where you are. *“I can check every pair, and this is correct but takes too long. I am looking for something that saves me the inner loop.”* Now the interviewer knows what works already, and she can help with the right thing. Second, make the problem smaller. Take three numbers instead of a million, solve it by hand, and watch what your hand does. Third, write the slow solution if there is one. A finished slow program is evidence. An unfinished fast one is not.

And if nothing comes, ask for help properly. *A weak question* is “Can you give me a hint?” It leaves all the thinking to the other side. *A better one:* “I see two directions. I could sort first, or I could remember what I have seen in a dictionary. I would try the dictionary, because the order does not matter here. Does this sound reasonable?” A question with a proposal shows how you would work with a colleague.

### Hints

A hint is a gift with a small price. Interviewers note how much help was needed, but they note more strongly what happened afterwards. So stop writing when somebody says “Are you sure about this line?” In most cases this is a hint in the form of a question. Repeat it in your own words: *“You mean the case in which the list is empty. Then the division fails. Yes. I return zero there, and I add a test.”* The worst answer is to defend the line and go on.

### When you do not know something

Google DeepMind's guide says it plainly: tell us when you are not sure, ask, and be open about what you know. There is a good form for this. Say what you do not know, then what you know nearby, then how you would find out.

*“I have never worked with this loss function. I know that it compares pairs of texts with images, so I would expect that it needs many wrong pairs in each batch. I would check first how the result changes with the size of the batch.”*

Somebody who guesses confidently and is wrong loses more than this one answer. Afterwards, the interviewer also doubts the right ones.

### Nerves

A small experiment shows how strong the effect of being watched can be. Forty-eight students of computer science solved a problem at a whiteboard, one half alone in a room and the other half in front of an interviewer who wanted them to think aloud. In front of the interviewer, the performance was [less than half as good](https://par.nsf.gov/biblio/10196170), and stress was higher. The authors themselves say that larger studies are needed ([report of the university](https://news.ncsu.edu/2020/07/tech-job-interviews-anxiety/)).

If watching and speaking are the additional load, then exactly these two must be practised. Twenty problems solved silently on the sofa do not train them. Take a problem that you have solved already, and explain it aloud to another person while you write it again. The content is easy now, so your head has room for the speaking. Next week, take a new problem. DeepMind's guide even recommends a breathing exercise before the call, box breathing: breathe in, hold, breathe out, hold, each for the same few seconds.

You may also say it once: *“I am a bit nervous. Give me half a minute to read the task again.”* Hardly anybody will count this as a mistake. A pause of thirty seconds feels long only to you.

### The technical side of a video call

Test the exact tool the day before, with the exact computer: camera, microphone, sharing the screen, the editor. Work computers of an employer often block one of these. Put the charger, water, paper and the telephone number of the recruiter next to you. If the connection breaks, call or write at once and propose to go on. Close all windows that show messages or notes. If you want to use your own notes, ask first. And say when you look away: *“I am drawing this on paper for a moment.”* Interviewers have become suspicious of eyes that wander, because they may be reading the answer of a hidden program.

One mistake cannot be repaired. Whoever uses a forbidden assistant and is discovered is excluded, and some companies say this openly on their pages. If you are not discovered, you get a position for which somebody else's answers were judged.

### Accommodations

An **accommodation** is a change of the conditions so that an illness or a disability does not distort the result: more time, breaks between the rounds, a sign-language interpreter, questions in writing, a different editor for a screen reader. Google, Google DeepMind, Meta, Apple, Microsoft and Anthropic, among others, offer this on their pages. Ask early, because it takes time to organize. You do not have to explain the diagnosis to your interviewers. A short message is enough: *“Because of a disability I need ten minutes of break between two rounds and the task in writing. Whom should I contact about this?”* Whether and when to speak about it is your decision. In many countries the law protects you, and a local advice centre knows the details.

### Your questions at the end

Almost every round ends with “Do you have questions for me?” “No” is a wasted chance. You have to decide whether you want to work there. Good questions ask for a concrete case, because a concrete case is difficult to embellish.

| Instead of | Ask |
|---|---|
| How is the culture? | When did the team last stop a project? Who decided it, and how? |
| Is there a work-life balance? | How often was somebody called at night in the last month, and what was repaired afterwards? |
| What will I do? | What should the person in this position have finished after six months? |
| Is the team good? | What was the last thing that you changed your mind about because of a colleague? |

Have five questions ready and choose two that fit the person. Ask the manager about decisions, the engineer about the daily work, and the recruiter about the process.

## Matching preparation to the role

The same company runs very different loops for different roles. So the role decides more about your preparation than the name on the door. The table gives a starting point. The shares are the opinion of this book. Change them when you know your loop.

| Role | What usually dominates | Coding | Design | ML, mathematics | Research talk | Stories |
|---|---|---|---|---|---|---|
| Software engineer | Two or three coding rounds, one design round about general systems | 50% | 30% | – | – | 20% |
| Machine-learning engineer | Coding, design of ML systems, fundamentals | 35% | 35% | 20% | – | 10% |
| Research engineer at a frontier laboratory | Practical and numerical coding, depth in models, infrastructure | 30% | 30% | 30% | within ML | 10% |
| Research scientist | Own research, breadth, mathematics | 25% | sometimes | 40% | 25% | 10% |
| Applied scientist | Breadth and depth, a science problem from the business | 25% | 25% | 35% | within ML | 15% |
| Quantitative researcher | Probability, statistics, puzzles | 30% | – | 50% | 20% together with ML | – |

And these are the chapters behind the columns.

**Software engineer (infrastructure or product).** Coding from Chapters 105 to 129. General distributed systems from 70, 71 and 143. Networks, operating systems and memory from 145.

**Machine-learning engineer.** The coding problems are often slightly easier than for pure software roles, but do not rely on it. Design from Chapters 68 to 102, fundamentals from 7 to 18 and 33 to 37, databases from 65 and 144.

**Research engineer at a frontier laboratory.** Here you may have to write attention or a training loop yourself, so take Chapter 60 and Chapters 148 to 150. For depth, transformers, optimization and distributed training from 16 to 18, 5 and 40 to 43. For infrastructure 89 to 95, 98, 99 and 101.

**Research scientist.** Discussion of research from Chapters 62 and 67, the talk from 166, breadth from 1 to 37, probability from 61.

**Applied scientist.** Chapters 63 and 165, then design with a focus on data, model and evaluation. Behaviour counts heavily at Amazon.

**Quantitative researcher or developer.** Chapters 3, 4 and 61 with the trick questions of Problems 61.84 to 61.139, which are grouped by the kind of trap, and the worked questions of Chapter 63. Coding with attention to the running time.

**Specialized roles.** If the advertisement names a field, take its chapter in addition: agents in products 151, reinforcement learning for images 152, long videos 153, human pose 154, position from sensors 155, vision in real time 156, generation of video and three-dimensional scenes 157, multimodal language models 158, speech 159, explanations and robustness 160.

### Rehearse the same project for two different rounds

One good project can serve in several rounds, but not with the same words. Mara's search ranker shows it.

In a conversation about **science**, the question may be: *“Why did the accuracy on your stored test data improve, while the online result stayed flat?”* Now the interviewer wants to hear about evidence. Mara explains how the test set was made. It came from clicks on the old ranking, so products that the old ranking never showed could not appear in it as good results. She says for which queries the numbers moved. And she proposes an experiment that separates two explanations. For a small share of the traffic, the order of some neighbouring results is chosen by chance. There, the old ranking has no influence on which of the two neighbours stands higher. If the new model predicts the clicks better there too, the improvement is real, and the reason for the flat result lies in the display or in the traffic.

In a conversation about **systems**, the same project gives another task. *“Your ranker scores 500 products per query, and there are 2,000 queries per second at the peak.”* So $500\cdot2{,}000=1{,}000{,}000$ scores are needed per second. Suppose that the machines manage only 600,000 per second within the time limit. Then at most $600{,}000/2{,}000=300$ products per query are possible. This is only an upper limit, because at full load every small irregularity builds a queue. Mara tells how she would test what is lost with a shorter list: for a sample of queries, she counts how often the finally best product stood on places 301 to 500 of the first selection. Rare queries may keep the longer list, because the first selection is worse there. And when the queue grows, the service answers with the order of the first selection instead of being late.

Practise it like this. Give yourself five minutes for the first answer. Then your partner changes one thing. For science: “The improvement appears only in German. What now?” For systems: “Half of the machines are gone.” Half of 600,000 is 300,000, so 150 products per query remain, before any reserve. Afterwards, write down one assumption that you named early, one measurement that you would ask for, and one decision that you could defend with a number. Amazon's public [list of topics](https://atoz.amazon/en-us/jobs/hiring-process/interview-prep/software-development-topics) for software engineers is a good example of what a company itself names as preparation.

## Study plans

### First measure, then plan

Most plans fail for one of two reasons. They begin with the subject one likes, or they assume hours that do not exist.

So begin with a measurement. Take one evening for each kind of round, under real conditions. Two coding problems with a clock, aloud. One design of 45 minutes, recorded. Twenty short questions about machine learning. Three stories, told to another person. Give yourself one of four marks for each, such as “would pass clearly, just pass, just fail, fail clearly”. This costs four evenings and saves weeks.

Then count your real hours. Mara writes down her week. She has a full job, sports on Tuesday and a family. There remain four evenings of 90 minutes and four hours on Saturday, so $4\cdot1.5+4=10$ hours. From experience she loses a fifth to tiredness and visitors, which leaves 8 real hours per week. In eight weeks this is 64 hours, not the 120 that the plan of 15 hours per week promised.

### Where do the hours go?

Earlier we saw that the chance of a loop is a product, and that improving the weakest round helps most. But not every subject improves equally fast. Stories become better within a few hours. Coding needs weeks. A simple model for this: with every fixed number of hours, *half* of the remaining gap to your best possible result is closed. For design, Mara stands at 0.60 and could reach 0.85. If the half-time is 12 hours, then after 12 hours she is at 0.725, after 24 hours at 0.7875, and so on. In symbols,

```math
p(h)=b-(b-a)\cdot0.5^{h/H},
```

where $a$ is the chance today, $b$ the best reachable one, $h$ the hours and $H$ the half-time. Check: at $h=0$ this is $a$, and at $h=H$ it is the middle between $a$ and $b$.

Now each hour should go where it raises the product most. The program does exactly this, hour by hour. This simple procedure finds the best plan here, and one can see why. Take the logarithm of the product. It becomes a sum with one term for each subject, and each term depends only on the hours of its own subject. Each further hour in the same subject brings less than the one before, and this remains true after taking the logarithm. Suppose a plan gave an hour to a subject where it brings less than it would bring elsewhere. Then moving this hour would improve the plan. The procedure never leaves such an hour behind, because at each step it took the largest gain, and the gains only shrink afterwards. For a small budget, the program also compares the result with all possible plans.

```python
from itertools import product
from math import prod

# name: (rounds in the loop, chance today, best reachable chance,
#        hours that close half of the gap). All numbers are assumptions.
subjects = {
    "coding": (2, 0.45, 0.85, 30),
    "design": (1, 0.60, 0.85, 12),
    "ML questions": (1, 0.80, 0.92, 10),
    "stories": (1, 0.65, 0.90, 5),
}


def round_chance(name, hours):
    _, today, best, half = subjects[name]
    return best - (best - today) * 0.5 ** (hours / half)


def whole_loop(plan):
    return prod(round_chance(s, h) ** subjects[s][0] for s, h in plan.items())


def plan_hours(budget):
    plan = {s: 0 for s in subjects}
    for _ in range(budget):
        # Give the next hour to the subject where it helps the loop most.
        best = max(plan, key=lambda s: whole_loop({**plan, s: plan[s] + 1}))
        plan[best] += 1
    return plan


nothing = {s: 0 for s in subjects}
equal = {s: 15 for s in subjects}
favourite = {"coding": 10, "design": 20, "ML questions": 28, "stories": 2}
planned = plan_hours(60)
for label, plan in (("no practice", nothing), ("what she likes", favourite),
                    ("equal hours", equal), ("planner", planned)):
    chances = [round(round_chance(s, h), 2) for s, h in plan.items()]
    print(f"{label:15s} {list(plan.values())}  {chances}"
          f"  loop {whole_loop(plan):.3f}")

# Compare with every possible plan in whole hours for a smaller budget.
budget = 24
names = list(subjects)
every = (
    dict(zip(names, (*h, budget - sum(h))))
    for h in product(range(budget + 1), repeat=3)
    if sum(h) <= budget
)
exact = max(every, key=whole_loop)
assert abs(whole_loop(exact) - whole_loop(plan_hours(budget))) < 1e-12
print("24 hours, checked against all plans:", exact)
```

| Plan for 60 hours | Coding | Design | ML questions | Stories | Chance of the loop |
|---|---|---|---|---|---|
| No practice | 0 | 0 | 0 | 0 | 0.063 |
| What she likes | 10 | 20 | 28 | 2 | 0.140 |
| Equal hours | 15 | 15 | 15 | 15 | 0.183 |
| The planner | 39 | 11 | 0 | 10 | 0.227 |

Look at the second line. Mara likes machine learning, and most people would study it for 28 hours. It is her best subject already, so little can be gained there. The planner gives it nothing. For stories, which many people postpone, it gives ten hours, because they improve quickly.

All input numbers are assumptions, and you should not believe the third digit. Try other values. If the same order comes out for all values that seem possible, you can trust the order. And do not follow the zero blindly. An hour per week keeps a strong subject alive, and an unexpected question about it would hurt especially, because everybody expects you to be good there.

### Eight weeks for a machine-learning engineer

This plan is written for somebody with about ten hours per week. The numbers in the second column are the hours that week.

| Week | Hours | Coding | Design and ML | Stories |
|---|---|---|---|---|
| 1 | 10 | Measure. Then arrays, dictionaries, two pointers (111) | Method of design (68) | List twelve events from your work |
| 2 | 10 | Lists, stacks, binary search, sorting (112, 113) | Estimates and time budgets (69) | Write two stories |
| 3 | 10 | Trees, heaps (114, 115) | One design from 78 aloud | Write two stories |
| 4 | 10 | Graphs (116), first practice interview | One design from 79 or 80, questions from 7 to 11 | Tell four stories to a friend |
| 5 | 10 | Dynamic programming (119), old mistakes again | One design from 100, questions from 13 to 18 | Write three stories |
| 6 | 10 | Mixed problems with a clock (128), second practice interview | One design with changing requirements | Follow-up questions to all stories |
| 7 | 10 | One complete practice loop on Saturday | Weak points from the loop | Within the loop |
| 8 | 6 | Easy problems for confidence | The playbook of 104 | Read notes, then rest |

With 15 hours per week, solve three or four problems per day in weeks 1 to 3, and add connected groups, backtracking, greedy methods, strings and bits (117, 118, 121 to 123). In parallel, read one chapter of fundamentals after the other (7 to 18) and answer its questions. In weeks 4 to 6, take the building blocks of design first (68 to 77) and then one complete product design per day (78 to 84 and 100). Keep eight to ten stories ready. In week 7 do two complete loops with Chapters 102, 128 and 129. Python itself is reviewed in Chapter 106.

### Three weeks

Sometimes the invitation comes sooner than expected. Then depth in few things is better than a superficial look at all.

In week 1, take only the most frequent patterns: arrays and dictionaries, two pointers, sliding window, binary search, trees, search in graphs (breadth first and depth first), heaps, and dynamic programming on sequences. Add the design method of Chapter 68. In week 2, do one problem with a clock each day and two designs per day in outline from Chapters 78 to 102, those nearest to the team. Write down five stories. In week 3, do two complete practice loops, repeat the mistakes, and read Chapter 104. Keep the evening before free.

If even this is impossible, ask for a later date. The answer may be no, but the question costs nothing, and two more weeks help more than two weeks of bad sleep.

### Repeating at the right time

You solve a problem on Monday and feel that you understand it. On Friday of the next week, you do not remember the idea. This is normal. **Spaced repetition** means that you come back to the same thing several times with pauses between.

Two results of research are useful here. The first is about pauses. A [review](https://digitalcommons.usf.edu/psy_facpub/1771/) of 317 experiments on remembering words and facts found that the best pause between two sessions becomes longer when the time until the test is longer. The second is about testing yourself. In a [study of 2006](https://source.washu.edu/2006/03/repeated-testtaking-better-for-retention-than-repeated-studying/), students read a text. One group read it again and again, the other group wrote down from memory what they knew. After five minutes, the readers were slightly better, with 81 against 75 percent. After a week, the group that had tested itself remembered 61 percent and the readers only 40. Both were experiments with texts and words, not with programming. But the advice for us is plausible: do not reread the solution. Close the book and solve the problem again.

A small model shows how it works. Let the chance that you still know a pattern halve every $S$ days. We call $S$ the stability, and at the beginning it is 2 days. So after one day the chance is $0.5^{1/2}\approx0.71$. If you then recall it successfully, the stability grows. We assume the factor $1+4(1-0.71)\approx2.17$, so $S$ becomes 4.34 days. The factor is larger when the recall was more difficult. If you repeat immediately, the chance is 1, the factor is $1+4\cdot0=1$, and nothing is gained. If you have forgotten it, you study it again, and $S$ is 2 days again. The numbers 2 and 4 are invented, and that difficult recalls help more is an assumption of the model, not its result.

```python
from itertools import combinations

START = 2.0    # after the first study, half is forgotten in 2 days (assumption)
GAIN = 4.0     # how strongly a successful, difficult recall helps (assumption)


def recall_on(day, reviews, last=0, stability=START):
    """Chance of still knowing the pattern on `day`, given the review days."""
    if not reviews:
        return 0.5 ** ((day - last) / stability)
    today, *later = reviews
    known = 0.5 ** ((today - last) / stability)
    # Known: the memory becomes more stable, the more so the harder it was.
    longer = stability * (1 + GAIN * (1 - known))
    success = recall_on(day, later, today, longer)
    # Not known: study it again and start afresh.
    failure = recall_on(day, later, today, START)
    return known * success + (1 - known) * failure


plans = {
    "never again": [],
    "four times on day 1": [1, 1, 1, 1],
    "days 1, 2, 3, 4": [1, 2, 3, 4],
    "days 1, 3, 8, 18": [1, 3, 8, 18],
    "days 7, 14, 21, 28": [7, 14, 21, 28],
}
print("chance of knowing the pattern   on day 30   on day 60")
for name, reviews in plans.items():
    a, b = recall_on(30, reviews), recall_on(60, reviews)
    print(f"{name:29s}  {a:10.2f}  {b:10.2f}")

# Which four review days are best if only day 30 counts? Try all of them.
choices = combinations(range(1, 30), 4)
best = max(choices, key=lambda days: recall_on(30, days))
print("best for day 30 alone:", best)
print([round(recall_on(day, best), 2) for day in (30, 60)])
```

| Four repetitions | Chance on day 30 | Chance on day 60 |
|---|---|---|
| None at all | 0.00 | 0.00 |
| All on day 1 | 0.01 | 0.00 |
| Days 1, 2, 3, 4 | 0.15 | 0.02 |
| Days 1, 3, 8, 18 | 0.29 | 0.17 |
| Days 7, 14, 21, 28 | 0.58 | 0.07 |
| Days 25, 27, 28, 29 | 0.88 | 0.08 |

The last line is a surprise, and it is honest to look at it. If only *one* day counts and only *one* pattern must be known, then the model recommends the last days before. Why not do everything in the last week then? Because of the hours. Mara has 60 patterns and problems. Four repetitions of each, with ten minutes each, are $60\cdot4\cdot10=2{,}400$ minutes, or 40 hours. They do not fit into the last five days beside her job. And her interviews are spread over a month. Repetitions with growing pauses are the compromise: they survive the longest, as the column for day 60 shows, and they fit into normal weeks.

In practice, a table with three columns is enough: the problem, the day of the next repetition, and the mistake last time. Solved without help? Then the next pause is about twice as long. Needed the solution? Then repeat it the day after tomorrow.

### Principles that hold for every plan

*Practise what will be judged.* Use a clock, speak aloud, write first without running the program, then run and test it. If the real round does not allow running, do not run.

*Keep a list of mistakes by kind.* Mara counts after three weeks: seven times “did not ask about the empty input”, five times “wrong estimate of the running time”, four times “began too late to write”, once “did not know the algorithm”. Before she had counted, she thought that she needed more algorithms. In fact, sixteen of the seventeen mistakes are habits. For the most frequent one she writes a sentence on a card that lies next to the keyboard: “Empty? One element? Equal elements?”

*Practise with people.* Explaining while thinking is an ability of its own. Take a friend, a colleague from another company, or a group on the internet. Give your partner the rubric and ask for *one* note as after a real interview: what did you hear, and what did you not hear? A partner who only says “that was good” does not help. An AI system can play the interviewer as well, and it has time at night. It is good for questions and repetition. But it is often too friendly, it can be wrong about facts, and it does not make you nervous. So use it between the meetings with people, and never with confidential material.

*Stop in time.* On the last evening, one does not learn dynamic programming any more, but one can still ruin one's sleep.

### Two or three processes at the same time

Companies move at different speeds. According to their pages, Google DeepMind needs 4 to 10 weeks and Google about 6 to 8. If all processes begin on the same day, the offers do not come on the same day. So write a table that goes backwards from the date on which you want to decide.

| Company | Expected duration | Begin, if all shall end in week 12 |
|---|---|---|
| D, slow | 9 weeks | Week 3 |
| E, medium | 6 weeks | Week 6 |
| F, fast | 3 weeks | Week 9 |

You control only part of this. But you can speak about it. When one company is already far, tell the others: *“I have a final interview elsewhere on the 20th and expect an answer in the week after. I am very interested in your position. Can we find a date before that?”* This is normal information and not a threat, as long as it is true. Meta even asks candidates on its page to tell the recruiter about other offers and deadlines.

## Behavioural interviews

A **behavioural interview** asks how you have acted in real situations: “Tell me about a time when…” The idea behind it is that what you did last year says more about next year than what you believe you would do. These rounds are scored like the technical ones. At senior levels, they often count as much. Chapter 146 explains what research says about them, has a table of the qualities that are asked for, and complete example answers. Here we build one story from its raw form.

### From an event to a story

Interviewers like the order situation, task, action, result, or **STAR**. Google, Google DeepMind, Amazon, Microsoft and Uber recommend it on their pages.

The *situation* is the background, in two or three sentences, so that a stranger understands why it was difficult. The *task* is what you yourself were responsible for. The *action* is what you did and why, and it takes more than half of the time. The *result* is what came out, with a number if there is one, and what you learned.

Mara remembers an event from last spring. Asked without preparation, she tells it like this:

*“So we had this problem that the search was somehow worse after an update, and there was a lot of stress, and we looked at many things, and in the end we found out that it was the prices, and then we fixed it, and it was fine.”*

What can an interviewer write down? That something happened. Who found it, how, and what would have happened otherwise remains open. The word “we” appears four times and the word “I” not once.

A friend now asks her five questions, and her answers contain the whole story. *What was worse, and by how much?* Purchases after searches had fallen by 6 percent within one day. *What was your job?* She was on duty for the search that week. *What did you do first, and why that?* She switched back to the model of the day before, because customers lose more by waiting than she wins by understanding. *How did you find the cause?* She compared the training data of the two days, one input after the other, and one stood out. The price was in cents instead of euros. The shop itself still sent euros, so the new model had learned on one scale and was used on another. The old model had learned on euros, and this is why going back helped. *What is different today?* The pipeline stops if the median of an input changes by more than a factor of three overnight.

Now she tells it again, in about two minutes:

*“Last spring, purchases after searches fell by 6 percent in one day, right after our nightly update. I was on duty for the search that week, so the decision was mine. I had two choices, to look for the cause at once or to go back to the old model first. I went back first, which took 15 minutes, because every hour cost us sales and I could search for the cause afterwards without pressure. Then I compared the training data of the two days. In the new data the price was in cents, while the shop still sent euros, so the new model misread every price. A colleague from the payment team had changed the export, and he had even announced it, but in a channel that we do not read. The same evening the purchases were back at the normal level. The next week I built a check that stops the update if a typical value changes by more than a factor of three. It has stopped two updates since then. And I learned that I should not wait for announcements. If I depend on somebody's data, I have to check them myself.”*

The friend listens again. There is a decision with its reason, and it is Mara's. There is a second person, and he is not blamed. There are numbers, and she can explain each of them. And the end says what is different today, not only that everything became good.

### Eight to ten stories, used many times

You do not need an answer for every possible question. Eight to ten events are enough, if each can answer several questions. Choose events in which something was at stake and you had to decide. Look for these kinds: a project from beginning to end, a technical decision without enough information, a conflict with a colleague or a superior, a mistake of your own, something that you made simpler, a person whom you helped to grow, a hard deadline, something outside your duties, and a case in which you changed your mind.

| Mara's story | Can answer questions about |
|---|---|
| Prices in cents | Pressure, responsibility, learning from an incident |
| Ranker instead of rules | A large project, convincing others, measuring success |
| The test I stopped too early | Failure, honesty, statistics |
| Discussion about the popularity feature | Disagreement, changing one's mind |
| The new colleague and the first release | Helping others, patience |
| The dashboard that nobody used | Users first, a decision to stop something |

If you tell the same story in two rounds, the interviewers will notice it in the debrief. So note after each round which one you have used.

### The questions behind the question

After two minutes, the real work begins. The interviewer asks further: Why did you not ask the colleague first? What would you have done if the old model had not existed? What did he say afterwards? How do you know that the price was the cause and not the weather? (She trained the model of that night again with corrected prices, and on stored searches it was as good as before.) Invented stories break at this point, and real ones become better. Prepare the four questions that you would like least.

Three kinds of questions are especially difficult.

*A failure.* A disguised strength such as “I am too thorough” is not an answer. Take a real mistake with a real price, name your part without long excuses, and say what you do differently since then. Mara says: *“I stopped an experiment after five days, because it looked good, and I announced the success. After two weeks the effect was gone. I had to take it back in front of forty people. Since then I write down the end of the test before it starts, and I do not look at the significance before that day.”*

*A conflict.* The interviewer wants to know whether you can understand the other side. A good sign is that the listener finds the other person reasonable, too. A bad sign is that only one person in the story was intelligent.

*“What would you do if…?”* This is a **hypothetical** question. Say first what you would want to know, then what you would do and why, and what would change your mind. If you have lived through something similar, say so and tell it.

Two things do not belong in any story: secrets of your employer, and something that did not happen. Percentages instead of absolute numbers are often enough. If you do not remember a number, say “about a tenth, I do not have the exact number any more”. This is far better than a precise invention.

Laboratories that build large models ask in addition about your motivation and about the risks of AI. Learned sentences sound learned. Read one published text of the company that you find convincing, and one criticism of it. Then form your own opinion with its reason. Chapter 166 shows how such a conversation goes.

## Seniority calibration

### What a level means

The **level** says how large the problems are that one gives you without supervision. The names differ from company to company, so compare the descriptions and not the numbers. In simple words: at the beginning of a career, one gets a *task* and solves it with help. In the middle, one gets a *problem* and finds the tasks oneself. A **senior** engineer gets a *goal* and finds the problems. At **staff** level and above, one helps several teams to choose the right goals.

The same question is therefore judged differently. Take the design question “Build a system that recommends articles to readers”, and listen to the first two minutes at three levels.

*Middle:* “I would collect the clicks, train a model that predicts the click, and show the articles with the highest prediction. New articles have no clicks, so I would use their text at the beginning.” This is a correct plan with a sensible component for new articles. The interviewer will have to ask about the load, the test and the failures.

*Senior:* “First I would like to know what a good recommendation is for the publisher. If we count only clicks, we get loud headlines. I assume that they want readers to come back, so I would combine the click with the time of reading and test the whole by the return after a month. Then I would estimate the load. After that I would like to talk mainly about two things, new articles and the test, because I see the greatest risk there. Is that all right for you?” Here the candidate leads. She asks without being asked, chooses where to go deep, and connects the system with a purpose.

*Staff:* In addition to all this: “Is there already another team with recommendations? If yes, I would first find out whether we can use its event data and its test platform. I would begin with a simple list of popular articles per section, because it is ready in two weeks and later serves as the emergency answer. Then I would move one section after the other. And I would leave the video part out this year, because it needs other data and other people.” Now it is about who owns what, how one gets from today's state to the goal, about costs and risks, and about what one does *not* build.

### Ask for your level early, and show evidence for it

The level is often discussed already in the first call, and it is fixed after the loop. If the rounds were good but the problems in your stories small, you may get an offer one level lower. This is called a **downlevel**. It is not an insult. Sometimes it is a sensible start, because one is promoted more easily than one grows into a job that is too large. But it changes the salary for years, so ask: *“What was missing in the evidence for the higher level?”* If the answer is “large projects across teams”, and you have such a project but did not tell it, say so.

The best evidence is a story whose *size* fits the level. Mara's prices in cents show a reliable engineer. For the senior level she needs the ranker: she convinced two other teams, changed the plan in the middle, and decided what was left out. Chapter 68 describes the levels for design answers, and Chapter 104 gives a short list of the signs of seniority.

## After the loop: answer, offer and the next attempt

### The same evening

Write down what was asked, how you answered, and where you hesitated, while you still remember. This is for you alone. Many candidates sign an agreement that they will not publish questions, and Google DeepMind sends such a document to everybody. Then write a short thank-you to the recruiter, and ask when you can expect an answer. If this day passes, ask again politely after two working days.

### When it is a no

A no says: for this position, with this evidence, on this day, the answer was no. The calculation at the beginning shows how often this happens to good candidates.

Ask for reasons, but do not expect much. Anthropic says openly that it gives no feedback, and Bending Spoons gives it only in the late stages. A question that can be answered easily has the best chance: *“Thank you for the decision. If I could improve one thing before I apply again, would it be coding, design, or something else?”* One word is already useful.

Then compare with your own notes. After one loop you know almost nothing, after three you see a pattern. If you always fail at the first call, the story or the position does not fit. If it is always the technical screen, then coding under observation is the problem. If you reach the loops and fail at different places, you are close, and you need repetitions rather than a new plan. Jonas fails twice in the coding rounds of the loop. He does not read a new book. He solves one problem per day in front of his flatmate for four weeks.

Write down when you may apply again. A year is usual in the official rules above. And stay friendly. Recruiters change companies, and they remember polite people.

### When it is a yes

The recruiter calls, is happy with you, and names a few numbers. Say thank you and be happy, too. Do not decide in this call. *“This is great news, thank you. Please send me everything in writing. I will read it carefully and come back to you on Thursday.”*

An offer has several parts:

| Part | What it is | What to ask |
|---|---|---|
| Base salary | Paid every month | How often is it reviewed? |
| Bonus | Paid once a year, usually as a percentage that is a target and not a promise | What was really paid in the last two years? |
| Equity | Shares or options, a part of the company | How many, at which price? Can one sell them? |
| **Vesting** | The schedule in which the shares become yours, for example over four years | Are the parts equal? Is there a **cliff**, a first period after which nothing is left if you leave earlier? |
| Signing bonus | One payment at the beginning | Must I pay it back if I leave in the first year? |
| The rest | Level, place, team, holidays, pension, work permit, notice period | |

Compare offers over four years and not by the first number. Suppose that offer A has a salary of 150,000 euros, a bonus of 15 percent, shares worth 200,000 over four years and a signing bonus of 20,000. Offer B has 165,000, 10 percent, 120,000 in shares and no signing bonus. In the first year A gives $150+22.5+50+20=242.5$ thousand and B gives $165+16.5+30=211.5$ thousand. But 50 and 30 of these are shares, and nobody knows what they will be worth. Let $s$ be the part of the promised value that remains. Then the four years give

```math
A(s)=4(150+22.5+50s)+20=710+200s,\qquad B(s)=4(165+16.5+30s)=726+120s.
```

The two are equal when $200s-120s=726-710$, so $s=16/80=0.2$. If the shares of both companies keep more than a fifth of their value, A pays more. If they lose almost everything, B is better.

```python
# All amounts in thousand euros. Both offers are invented.
offers = {
    "A": dict(salary=150, bonus=0.15, shares=200, signing=20),
    "B": dict(salary=165, bonus=0.10, shares=120, signing=0),
}


def year(offer, n, share_value=1.0):
    """Pay in year n when shares arrive in four equal yearly parts."""
    pay = offer["salary"] * (1 + offer["bonus"])
    pay += offer["shares"] / 4 * share_value
    return pay + (offer["signing"] if n == 1 else 0)


for value in (1.0, 0.5, 0.2, 0.0):
    totals = {k: sum(year(o, n, value) for n in range(1, 5))
              for k, o in offers.items()}
    print(f"shares worth {value:.0%} of the promise: "
          f"A {totals['A']:.0f}, B {totals['B']:.0f} in four years")
print("first year:", {k: round(year(o, 1), 1) for k, o in offers.items()})
```

| Value of the shares | A, four years | B, four years |
|---|---|---|
| 100% | 910 | 846 |
| 50% | 810 | 786 |
| 20% | 750 | 750 |
| 0% | 710 | 726 |

The calculation leaves out much: taxes, prices in two cities, growth of the salary, and the possibility that only one of the two companies does badly. Shares of a young company that is not traded may be impossible to sell for years. For such questions, pay an independent expert for an hour. This book cannot advise you about your money.

### Negotiation

To negotiate means to ask whether something can be improved before you say yes. It is usual, and it can be done kindly. A [field experiment](https://ideas.repec.org/p/nbr/nberwo/33903.html) with more than 2,000 people looking for technology jobs in the United States found that even a light encouragement led to more attempts and to higher gains. According to its abstract, many people fear that the company might withdraw the offer. The authors think that such uncertainty keeps people from asking. The abstract gives no number for how often withdrawals happen, and they are not impossible.

What helps is information and a reason, not pressure. *A weak version:* “I need more money, otherwise I cannot come.” *A better one:* “I would love to join this team. The one thing that I am still thinking about is the total for the first years. I have another offer with about 15,000 more per year in shares. If you can come closer to this, I can sign this week.” It names the wish, one concrete point, a true fact, and what follows if it works.

Some rules. Ask for everything at once and not in five rounds. Never invent another offer. It is a lie, and sometimes somebody asks for the document. If the salary is fixed, the shares, the signing bonus, the starting date or the level may still move. And if the company says that there is no room, you can still accept without losing face, because you only asked.

*A short deadline.* Some offers end after a few days. This is meant to prevent comparison. Ask for what you need: *“I take this decision seriously, and I have a final conversation elsewhere on Tuesday. Could I answer on Friday?”* Anthropic writes on its page that candidates may take their time and finish other processes first. A company that refuses two more days to a future employee has also told you something.

### Say no and say goodbye properly

If you have decided, tell the others on the same day, in two friendly sentences. Do not give notice at your present job before the signed contract is there and the conditions in it, such as a work permit or a background check, are fulfilled.

Mara had three loops. She failed one in the coding rounds, passed two, and was offered the senior level at one of them. She used the question about the missing evidence at the other. Jonas failed two loops, passed the third after four weeks of coding in front of his flatmate, and asked for a start in autumn in order to finish his thesis. Both are invented. But the course is realistic: some failures, a changed plan, and a yes that did not require perfection.

## Interview questions with model answers

The answers are examples for the invented Mara or Jonas. Use their structure and put your own facts in. Whoever learns another person's answer by heart fails at the first follow-up question.

**“Why do you want to work here?”** Name one concrete thing of the company, connect it with something you have done, and say what you want to do with it. Jonas: *“I have read your report on training with less communication between the processors. In my thesis I met the same problem on 64 of them, and my method stopped helping beyond this. I want to understand why, and here are the machines and the people for it.”* General praise such as “You are a leading company” would fit a hundred others.

**“Tell me about a time you disagreed with a technical decision.”** Mara: *“My team lead wanted to put the popularity of a product into the ranker as an input. I was afraid that new products would never appear. I did not only say this. I calculated from old data how many new products would fall out of the first page, and it was a third. He showed me that without popularity, the first page contained many products of poor quality. We were both partly right. We took the popularity in and reserved two places for new products. I would have liked four. But I supported the decision, and after a month we looked at the numbers together.”* It does not matter who won. It matters that there was evidence, that the other side is described fairly, and that a decision was carried by all.

**“What would you do in your first 90 days?”** First learn how the system works, who uses it and what the team is worried about. In the first weeks, bring a small and useful change to production, because this shows you all steps of the way. Then find one larger problem whose solution would matter, and propose it with a number and a first step. Say also what you would *not* do, namely rebuild everything before you know why it is as it is.

**“What is your greatest weakness?”** A real one, with what you do about it. *“I begin to code too early. On a project last year this cost me a week. Now I write half a page first and show it to a colleague. It is better, but under time pressure I still notice the old habit.”*

**“Why are you leaving your present job?”** Look forward and not back. *“The search is stable now, and I have learned most of what I can learn there. I want to work on a marketplace with new products every day.”* Never complain about persons. The listener imagines how you will speak about him.

**“Tell me about negative feedback that you have received.”** *(Reported: OpenAI, PracHub, 2026, in our wording. A similar one is reported for Meta.)* Jonas: *“My supervisor told me that in my talks nobody understands the first five minutes. At first I was offended, because the content was right. Then I recorded a talk and saw that I showed the method before the problem. Since then, a person from another group listens to every first version and tells me what the problem is. If he cannot, I start again.”*

**“How did you define success for your project?”** *(Reported: OpenAI, PracHub, 2026, in our wording.)* Mara: *“Before we built anything, we agreed on three things. The main number was the share of searches that end in a purchase. The page was not allowed to become slower than 200 milliseconds in 95 of 100 cases. And after four weeks, the share of returned products should not have risen, because one can also increase purchases by showing misleading results.”*

**“Tell me about a time when an AI tool gave you a wrong result.”** *(Reported in several forms: Amazon, PracHub, 2026, in our wording.)* Name the task, the error, how you noticed it, and the control that you have used since. The example with the doubled rows in the section on assistants shows this form.

**“Explain your work to somebody in the first year of university.”** *(Reported: Meta, applied scientist, PracHub, 2026, in our wording.)* Jonas: *“Imagine that a thousand people write a book together. After each sentence, all must tell all others what they wrote. Soon they only talk and no longer write. Computers that train a language model have the same problem. I look for sentences that one does not have to tell the others, without the book becoming worse.”* No technical word is needed, and the real difficulty is in it.

**“Do you have questions for me?”** Yes, always. *“You said that the ranking was rebuilt last year. What would you do differently today?”* It refers to what was said before, it asks for a real experience, and the answer helps you to decide.

## Hard interview questions with worked answers

**Your best project failed at the end. Do you use it?** Yes, if the decisions in it were good. Tell the result early and without drama, for example: *“To say it at once, the product was never launched.”* Then the listener does not wait for a triumph. Show what was known when you decided, which warning you saw and when, and what somebody else could use afterwards. Interviewers know that much good work fails. What makes them suspicious is a candidate for whom nothing ever failed.

**“Tell me about a project that you decided not to ship.”** *(Reported: OpenAI, PracHub, 2026, in our wording.)* Mara: *“We had a model that wrote short descriptions of products. In the test, sales rose by 1 percent. But in a sample of 300 texts that I read with a colleague, 9 contained a property that the product did not have. This is 3 percent, and with 400,000 products it means about 12,000 wrong statements. For toys and electrical devices this can be dangerous. I proposed to stop, although the launch had already been announced. We used the model only to propose texts that the sellers must confirm.”* The answer contains a benefit, a harm with a calculation, a price for the speaker, and a smaller solution. A good follow-up is how sure the 3 percent are. With 9 of 300, the 95 percent interval goes from about 1.6 to 5.6 percent, so even the lower end means more than 6,000 wrong texts.

**Two teams work on the same problem without knowing it, and you notice it. What do you do?** *(Reported: Google, PracHub, 2026, in our wording.)* First check whether it is really the same. Often only the title is. I ask both leads for ten minutes, separately, and compare the users, the dates and the data. Suppose that they overlap in half. Then I invite both and bring one page with what is the same and what is different. I do not bring a winner. Possible results are one common part with two applications on top, or one team stops. If they cannot agree, the person who is responsible for both must decide, and I give her the page. At the end somebody should ask why nobody knew. A common list of planned projects costs little.

**“What could our company do better?”** *(Reported: Anthropic, PracHub, 2025, in our wording.)* The question tests whether you can criticize in a friendly and informed way. Take a real decision that was published, say first what speaks for it, then what you see as its price, and what you would try. End with what you do not know from outside. For example: *“You publish long reports about your models. That is good. But I needed two hours to find out which tests were done on the final version and which on an earlier one. One table with this information at the beginning would help. Perhaps there are reasons that I do not see.”* This criticism is invented to show the form. Yours must come from something that you have really read. Flattery (“nothing, all is perfect”) and a general accusation are both weak.

**An interviewer insists on something that you believe is wrong. What do you do?** I first assume that I may have misunderstood. *“Let me test this with a small example.”* The example decides, not the louder voice. If he is right, I say so and correct myself. If I am right, the example shows it without anybody losing face. If we cannot settle it in two minutes, I propose to note both assumptions and go on. *“If the numbers can repeat, we need my version, otherwise yours is simpler.”* Perhaps he is only testing whether I give up a correct solution too quickly.

**You passed four rounds and failed one badly. The recruiter offers you to repeat this one. How do you prepare in a week?** I ask which skill was missing in the notes. Then I use most of the time for exactly this. If it was coding, I solve two problems a day of the kind that failed, aloud and with a clock, and one practice interview on the fifth day. I do not try to learn a new field. I also ask who else will be in the call and in which tool we work. The calculation supports this. If the other four rounds count as passed, my chance is now the chance of this single round, so every hour elsewhere is lost.

**Somebody says: “Practice cannot matter much, since passing is mostly luck.” Answer with numbers.** Luck and practice are both in the calculation. A candidate with 0.8 per round passes five independent rounds with 0.328, so luck decides a single loop. But at 0.7 it is 0.168, and at 0.9 it is 0.590. From 0.7 to 0.9, the chance becomes three and a half times as large. With three loops, the chance of at least one success rises from $1-0.832^3\approx0.42$ to $1-0.41^3\approx0.93$. So a single result says little about you, and practice still moves the total result strongly.

**You have an offer that ends on Friday, but the company you prefer decides next Wednesday. What do you do?** I call both today. I tell the first one that I am happy about the offer and ask for five more days, with the honest reason that I want to finish a process. I tell the second one that I have a written offer with a date, and ask whether they can move the last conversation. Many companies can when they want to. If both say no, I have to decide under uncertainty. Suppose that the offer is worth 8 to me on a scale, the other job 10, and staying where I am 5. Waiting pays only if my chance $p$ satisfies $10p+5(1-p)>8$, so $5p>3$ and $p>0.6$. After good interviews, a chance above 0.6 can be realistic, but candidates often overestimate it. What I do not do is accept the first offer with the intention to break the contract a week later.

**You are asked for a level for which you have no large project. What do you say?** I do not inflate a small one. I show the largest *decision* that I had to make, because responsibility can also be large in a small team. *“We were three people. Nobody told us what to build. I proposed to give up our own search engine and to buy one, although it was my own work. This saved us about half a position per year.”* Then I say honestly what is missing: *“I have not yet led several teams. If this is necessary from the first day, I would be the wrong person. If it should come within a year, I am interested.”*

**You realize in the middle of a story that you have told a number wrongly. What do you do?** I correct it immediately. *“Excuse me, I just said 18 percent. This was the test in the laboratory. In the real test it was 2 percent.”* It costs one uncomfortable second. A silent mistake can cost everything, because the next interviewer may hear the right number, and in the debrief both notes lie next to each other. In addition, whoever corrects himself without being asked gives evidence for honesty that no prepared answer can give.

**How would you find out whether your preparation works, before the real interviews?** I define a measurement before I begin. Every two weeks there is one practice interview with a person who does not know my answers, always with the same rubric of four points from 1 to 4. I write down the marks and the kinds of mistakes. Suppose that I pass 2 of 5 practice rounds at first and 4 of 5 after six weeks. This looks convincing, but with such small numbers it can easily be chance. If my true chance were 0.6 all the time, I would get 2 or fewer of 5 with the probability 0.317, and 4 or more with 0.337. So I look not only at passed and failed, but at the list of mistakes. If “did not ask about empty input” has gone from seven to one, something has changed.

## Exercises

The first three exercises come from the earlier edition. After that they go roughly from easy to hard.

**Exercise 103.1.** You have a loop for a machine-learning engineer role at a large social media company in four weeks, and you are strong at ML but weak at coding. Draft a weekly plan with hours.

*Solution.* Suppose that 15 hours per week are possible. In weeks 1 and 2, 10 hours go to coding: the core patterns from Chapters 111 to 119 with a clock, about 25 problems per week. Then 3 hours go to the design of machine-learning systems (Chapters 68, 78, 80) and 2 hours to stories. In week 3, 7 hours go to coding with mixed exercises (Chapter 128), 6 hours to design, with two complete designs under a clock from Chapters 78 to 83 and 100, and 2 hours to telling the stories aloud. In week 4, there are two complete practice loops in 8 hours, 5 hours for the most frequent kinds of mistakes, and 2 hours for the formula sheet of Chapter 104 and rest. The plan follows the weakness and the composition of the loop. Before starting, ask the recruiter whether one coding round is done with an AI assistant. If so, half of the coding time in week 3 goes to Chapter 163.

**Exercise 103.2.** For each company in this chapter, name one system design prompt from this book that you would practise first and justify it.

*Solution (one reasonable set).* OpenAI: a global platform for the inference of reasoning models (Chapter 89), because it is central to its products. Anthropic: a platform of safeguards (Chapters 97 and 101), which fits its emphasis on safety. Google DeepMind: an evaluation platform for many model versions (Chapter 95). Google: the ranking of a search (Chapter 79). Meta: a feed of short videos (Chapter 78). Amazon: product search with sponsored results (Chapters 79 and 100). G-Research: a service that processes data with a very small delay (Chapters 70 and 71), for engineers. Bending Spoons: recommendations or notifications for an app (Chapter 100). NVIDIA: a cluster for training and inference (Chapters 89 and 98). Uber: the prediction of arrival times (Chapter 84). Netflix: a page of personalized rows (Chapter 100). LinkedIn: matching people and jobs (Chapter 100). TikTok: again the video feed, now with reactions within seconds. Apple: a model that runs on the device (Chapter 87). Microsoft: an assistant for a company with separated customers (Chapter 88). These are choices for practice and not expected questions.

**Exercise 103.3.** Rewrite this weak behavioural answer into a strong one: "We had a problem with our model and the team fixed it quickly; it went well."

*Solution (structure).* Situation: “The false alarms of our fraud model doubled overnight and blocked about 2,000 legitimate payments per hour.” Task: “I was the engineer on duty and responsible for the reaction.” Action: “I first confirmed in the comparison between old and new model that the new one was the cause. After 20 minutes I had switched back. Then I found that another team had changed the conversion of currencies in the data for training, but not in the running service. I added a check of the format and an alarm on the distribution of this input, and I agreed with the payment team that they announce such changes.” Result: “Within an hour, the blocked payments were back at the normal level. In the next quarter the alarm found two similar changes. I learned that an input that does not belong to us needs a written agreement.” The numbers are invented here. In your own story they must be true.

**Exercise 103.4.** Explain in one sentence each: loop, onsite, rubric, debrief, packet, level.

*Solution.* The loop is the set of interviews that lead together to a decision. The onsite is another word for it, from the time when it took place in the office. A rubric is the list of points to be judged, with descriptions of poor and good performance. The debrief is the meeting in which the interviewers compare their notes. The packet is everything that is written about you. The level is the step on the career ladder that fixes expectations and roughly the pay.

**Exercise 103.5.** A loop has four independent rounds with chances 0.9, 0.8, 0.7 and 0.6. All must be good. What is the chance of passing? Which round would you improve by 0.1?

*Solution.* $0.9\cdot0.8\cdot0.7\cdot0.6=0.3024$. An improvement multiplies the result by $p'/p$: 1.11, 1.125, 1.14 and 1.17. So one improves the round with 0.6, and the loop rises to $0.3024\cdot0.7/0.6=0.3528$. This holds if each improvement by 0.1 costs the same time.

**Exercise 103.6.** Sort by reliability and say why: an anonymous report of last month, the company's own page without a date, a website with “the 2026 process”, and the message of your recruiter from yesterday.

*Solution.* The recruiter's message comes first, because it is about your loop and is new. Then comes the company's page. It is official but general, and perhaps old. The anonymous report is new but describes one interview, and nobody can check it. The website comes last unless it names its sources, because it is often built from such reports. For the *style* of tasks, the report may still tell you more than the official page.

**Exercise 103.7.** Improve this CV line: “Worked on fraud detection using machine learning (XGBoost, Python, AWS).”

*Solution.* For example: “Reduced losses by fraud by 14 percent in one year, with unchanged false alarms, by adding features about shared devices to the gradient-boosted model.” It contains an effect, a control quantity (without it, one could simply block more payments), and the own contribution. The tools can stand behind it in brackets.

**Exercise 103.8.** Write a message with which you ask a recruiter for a week more of preparation.

*Solution.* “Thank you for the invitation. I would like to prepare well for the design round, which is new for me. Would dates between the 12th and the 16th also be possible? If this delays the process on your side, please tell me, and we will find another way.” It is short, it has a reason, a concrete proposal, and consideration for the other side.

**Exercise 103.9.** Which of these may you do in a live interview at a company whose page says that AI is forbidden without permission? Ask the interviewer whether you may look up a function. Have a program running that transcribes the conversation “only for notes”. Use the automatic completion of the given editor.

*Solution.* Asking is always allowed. The transcription is an AI tool and records another person, so it needs permission in advance. In many places a secret recording is also illegal. The completion in the editor of the company is part of the given environment. If it writes whole functions, ask briefly whether this is intended. The general rule is to ask before and not to explain afterwards.

**Exercise 103.10.** An interviewer says: “Are you sure that this works for negative numbers?” Give a weak and a strong reaction.

*Solution.* Weak: “Yes, I think so”, and one goes on writing. Strong: “Let me try it with $[-2,-1]$. My maximum starts at zero, so I would return 0, although the right answer is $-1$. I start with the first element instead.” The question was a hint. The strong reaction tests it with an example, finds the error and repairs it.

**Exercise 103.11.** You send 25 applications. The chance of a call is 8 percent each, independently. How large is the chance of at least one call, and how many calls do you expect?

*Solution.* All fail with $0.92^{25}\approx0.124$, so at least one call comes with 0.876. The expected number is $25\cdot0.08=2$. In reality, applications with the same weak CV are not independent. If the CV is the problem, all of them suffer from it.

**Exercise 103.12.** Name three good questions for the end of an interview with an engineer of the team, and say what you can learn from each.

*Solution.* “What was the last thing that broke at night, and what has changed since?” shows how the team deals with failures. “Which part of the code would you like to throw away?” shows honesty and old burdens. “How does an idea of a new colleague get into the plan?” shows who may decide. Questions about holidays or salary are justified, but the recruiter is the right person for them.

**Exercise 103.13.** You have 9 free hours a week, and from experience a fifth is lost. The interview is in 6 weeks. You would like to solve 100 problems of 40 minutes, repeat each once in 15 minutes, and prepare 8 stories of 1.5 hours each. Does this fit?

*Solution.* Available are $9\cdot0.8\cdot6=43.2$ hours. The problems need $100\cdot40/60\approx66.7$ hours, the repetitions 25, the stories 12, together about 103.7. It does not fit. With the stories fixed, 31.2 hours remain. One problem with its repetition costs 55 minutes, so about 34 problems are possible, without a single design. So one has to choose the patterns and not the number.

**Exercise 103.14.** A story takes four minutes, three of them for the background. Cut it.

*Solution.* Ask of every sentence of the background: would the listener misunderstand my decision without it? Names of systems, the history of the team and the organization can usually go. Two sentences remain, for example: “Our payments ran through one old server. In December, twice as many customers were expected.” Then about 80 seconds are for the actions and 30 for the result and the lesson. Details that were removed are good answers for follow-up questions.

**Exercise 103.15.** In the freshness example, 20,000 images arrive per day. How large does the queue become if somebody uploads 300 images at once and the machine needs 0.2 seconds per image? How many machines are needed so that the last one is embedded within 5 seconds?

*Solution.* One machine needs $300\cdot0.2=60$ seconds. For 5 seconds, $60/5=12$ machines working at the same time would be needed, although the average load is only $20{,}000\cdot0.2/86{,}400\approx4.6$ percent of one machine. This is too expensive for a rare case. Better solutions are to calculate many images together in one batch, or to promise five seconds only for single uploads and say so to the user.

**Exercise 103.16.** With one weak round forgiven, what is the chance for four independent rounds with $p=0.7$? Compare it with the strict rule.

*Solution.* Strict: $0.7^4=0.2401$. Exactly one weak round: $4\cdot0.7^3\cdot0.3=0.4116$. Together 0.6517. The mild rule makes the chance 2.7 times as large.

**Exercise 103.17.** Mara's four kinds of mistakes appeared 7, 5, 4 and 1 times. She has time to remove two kinds completely. Which ones, and what share of the mistakes disappears? What is wrong with counting only?

*Solution.* The first two make $12/17\approx71$ percent. But counting ignores the damage. A missing question about the empty input costs a correction, an unknown algorithm costs the round. If the damage is estimated as 1, 1, 2 and 5, the sums are 7, 5, 8 and 5. Then “began too late to write” comes first, followed by the empty input.

**Exercise 103.18.** Explain with the idea of a rubric why two candidates with the same correct program can get different votes.

*Solution.* The rubric has several points: solving the problem, code, testing and communication. The program proves the first and partly the second. For the other two, the interviewer needs something he can hear or see: questions, a test by hand, the comparison of two ways. If one candidate leaves these points empty, the interviewer must write “no evidence”, and this counts less than “good”.

**Exercise 103.19.** Your interviewer is silent, looks bored and writes all the time. What does this say, and what do you do?

*Solution.* It says little. Many interviewers are asked to write as much as possible and to show no reaction. Do not try to win approval. Ask at the natural border of a step: “I would now begin with the code. Or would you like to talk about the running time first?” This is useful for you, and it makes him speak. Your own feeling after an interview is a bad measure of the result.

**Exercise 103.20.** Offer C has a salary of 140,000, shares worth 160,000 over four years in equal parts, and a cliff of one year. What have you earned if you leave after 11 months? And after 18 months, if after the cliff the shares arrive monthly?

*Solution.* After 11 months: $140{,}000\cdot11/12\approx128{,}333$, and no shares, because the cliff has not been reached. After 18 months: $140{,}000\cdot1.5=210{,}000$ and $160{,}000\cdot18/48=60{,}000$ in shares at the promised value. One month can therefore be worth 40,000 at the cliff. Read in the contract how it is calculated.

**Exercise 103.21.** The recruiter asks: “What do you earn at the moment?” Give an answer that is honest and does not weaken you.

*Solution.* “I would prefer to talk about the value of the new position. From advertisements for this level, I expect a total between 170,000 and 200,000 per year. Does this fit your range?” You have refused to answer the question openly, and you have offered something useful instead. If you do give your present salary, the number must be true.

**Exercise 103.22.** Design a practice interview for a friend who fails at “explaining while writing”, although her programs are correct.

*Solution.* Session 1: she explains a problem she already knows, while writing it again. Session 2: a new but easy problem, with the agreement that she says one sentence before each block of code about its purpose. Session 3: a problem of normal difficulty with a clock. The partner writes only what he hears, and after each session she reads this note. The goal is measured in the note: the assumption, the choice between two ways, the running time and the test must appear in it. The difficulty of the problem grows only when the note is complete.

**Exercise 103.23.** Two processes run in parallel. The first ends with an offer with the chance 0.4, the second with 0.3. How large is the chance of at least one offer if they are independent? What happens if both depend on whether you are healthy in this week?

*Solution.* Independent: $1-0.6\cdot0.7=0.58$. If a common cause pushes both in the same direction, successes come together more often and failures, too. The chance of at least one is then smaller than 0.58. In the extreme case, the second succeeds only when the first one does, and only 0.4 remains. So it is better to place important loops in different weeks.

**Exercise 103.24.** In the study plan, the stories have a half-time of 5 hours and coding one of 30. Mara has only 6 hours left before a loop with the chances of the text. Compare 6 hours of stories with 6 hours of coding.

*Solution.* Stories: $0.90-0.25\cdot0.5^{6/5}\approx0.791$, so the factor is $0.791/0.65\approx1.217$. Coding: $0.85-0.40\cdot0.5^{6/30}\approx0.502$. Because there are two coding rounds, the factor is $(0.502/0.45)^2\approx1.243$. The two are almost equal, coding is slightly ahead. A mixture is even better, because each first hour brings the most: with 3 hours each, the factor is about 1.270. All of this holds only for the assumed numbers.

**Exercise 103.25.** Show that repeating a pattern four times on the same day hardly helps in the model of the text. Then say what the model leaves out.

*Solution.* Directly after studying, the chance of knowing it is 1. The factor for the stability is $1+4(1-1)=1$, so $S$ remains 2 days. If the first repetition comes after one day, it helps once and gives $S=4.34$. Three more on the same day change nothing. On day 30, which is 29 days later, the chance is about $0.5^{29/4.34}\approx0.01$. The model leaves out that a repeated solution becomes faster and cleaner, that patterns support each other, and that people differ. It also *assumes* that a difficult recall helps more, so it cannot prove it.

**Exercise 103.26.** You find on the internet exactly the problem that was “asked last week” at your company, with a solution. May you practise with it?

*Solution.* There are two questions, the agreement and the use. If the person who published it had signed a promise of secrecy, he broke it, and you should not take part in collecting such things or pay for them. The use is also limited. The problem may be gone tomorrow, and if you recite a solution, one changed condition is enough to show it. If a known problem does come in an interview, say so: “I have solved this one before. Would you like another?” This costs little and gives strong evidence for honesty. Practise the pattern behind it, for which you do not need the leaked text.

**Exercise 103.27.** A committee sees four votes: strong yes for the research discussion, yes for design, yes for behaviour, no for coding with the note “solution correct, but after three hints and without tests”. Argue for both decisions. What could the candidate have done?

*Solution.* For a hire: the no is about speed and habit, not about understanding, and three other rounds are good. For a scientist whose code is reviewed by others, this may be enough. Against: if the role writes software daily, coding is the central evidence, and a strong yes elsewhere does not replace it. Some committees would ask for another coding round, because it gives new evidence exactly where it is missing. The candidate could have changed the note with one minute of work: a test by hand of two cases, spoken aloud.

**Exercise 103.28.** Write an answer in three parts to “What is the largest risk of advanced AI, in your view?”, without reciting a slogan.

*Solution (one possibility).* “I see a risk that is not spectacular. We give systems more and more tasks and stop checking, because they are right most of the time. I have experienced this on a small scale: a ranking model had an error for three weeks, because nobody looked at good numbers any more. What I do not know is how fast this grows with more capable systems, and there are serious people who consider other risks, such as targeted misuse, to be much larger. In my work this means that every automatic decision needs a sample that a person reads.” The three parts are an opinion with a reason, its uncertainty with another view, and a consequence for one's own work.

**Exercise 103.29.** Extend the planner. A subject has a *minimum* of one hour per week over six weeks so that it is not forgotten. How does this change the plan for 60 hours, and how much does it cost?

*Solution.* The machine-learning questions get at least 6 hours. The remaining 54 are distributed as before, and the planner then gives 36 to coding, 9 to design and 9 to stories. The chance falls only from 0.227 to 0.223. So a small reserve against a wrong assumption costs very little. In general, plans near the best one are almost as good, and this is a reason not to count single hours.

**Exercise 103.30.** After five practice interviews, somebody tells you: “I passed four of five, so my chance is 80 percent, and I pass a loop of five rounds with 33 percent.” Which two steps are uncertain? Estimate the size of the first uncertainty.

*Solution.* First, 4 of 5 is a small sample. A 95 percent interval after Wilson goes from about 0.38 to 0.96. For the loop under the strict rule, this means anything between $0.38^5\approx0.008$ and $0.96^5\approx0.82$. Second, the model itself: independence, the strict rule, and that practice with a friendly partner is as difficult as the real case. The honest sentence is: “I probably pass more often than not, but five rounds do not even prove this.” Ten more practice rounds would help more than a finer calculation.

## Fundamentals and follow-up

### Preparing for role-dependent rounds

**Fundamentals.** A recruiter confirms a research talk and a coding exercise but gives no fixed order. Which facts can a study plan use directly?

**Follow-up.** Plan two practice sessions for a hybrid research-engineering role. Give specific checks for each.

### Worked solutions

**Fundamentals.** Two facts are certain: there will be a talk about research, and there will be a coding exercise. So both go into the plan, each with its own practice sessions. Everything else is open: the order, the length, the tools, further rounds. Nothing in the plan should depend on it. Jonas writes one message with exactly these open points to the recruiter. Until the answer comes, he prepares both formats so that either could be first.

**Follow-up.** In the session for research, Jonas presents one claim, the evidence and one limitation in ten minutes. A listener then attacks the comparison for ten minutes: “Did both methods get the same amount of training?” The checks are whether the listener can repeat the claim afterwards, whether every number had a comparison, and whether Jonas named the limitation himself before he was asked. In the session for engineering, he writes a numerical function with a clock, for example a softmax for a whole table. The checks are whether it handles an empty table and very large values, whether the rows sum to 1, and whether the tests existed before he said that he was finished. After both sessions he writes down at which points he needed help. A few days later, he repeats a *different* task of the same kind. If he repeated the same one, he would only measure his memory.

## Further reading

Chapter 63 treats the machine-learning rounds of several of these companies with practice questions, Chapter 104 contains the playbook and the lists for the day itself, and Chapter 146 describes the research on interviews. Gayle Laakmann McDowell et al., *Beyond Cracking the Coding Interview* (2025), treats the structure of technical loops and the preparation for behavioural rounds. We did not open this book again for the present edition.

**Primary course material (Appendix E).** [D03: StaffML: machine-learning systems interview preparation (paper)](source:D03).

### Source-check note, 25 December 2026

This note replaces the one of 3 November 2026. All pages were opened on 25 December 2026. Most were read through a tool that summarizes a page, not word by word.

**Official pages.** [OpenAI, interview guide](https://openai.com/interview-guide/). [Anthropic, careers](https://www.anthropic.com/careers) and [guidance on AI for candidates](https://www.anthropic.com/candidate-ai-guidance), which carries the date 10 July 2025. [Google DeepMind, careers](https://deepmind.google/careers/) and its [interview guide](https://storage.googleapis.com/deepmind-media/DeepMind.com/Assets/Docs/interviewing-at-google-deepmind.pdf), read completely. Google, [hiring process](https://www.google.com/about/careers/applications/how-we-hire/) and [interview tips](https://www.google.com/about/careers/applications/interview-tips/), read completely. Google's [guide to structured interviewing](https://rework.withgoogle.com/intl/en/guides/a-guide-to-structured-interviewing-for-better-hiring-practices) shows the view of the interviewer. Meta, [hiring process](https://www.metacareers.com/hiring-process/) and the [post of 2022](https://www.metacareers.com/blog/preparing-for-your-software-engineering-interview-at-meta/), which could not be opened in November and could be opened now. Amazon, pages for [experienced software engineers](https://atoz.amazon/en-us/jobs/hiring-process/interview-prep/software-development-engineer-iii), [applied scientists](https://atoz.amazon/en-us/jobs/hiring-process/interview-prep/applied-scientist) and [technical topics](https://atoz.amazon/en-us/jobs/hiring-process/interview-prep/software-development-topics). The old addresses on amazon.jobs lead there now. Amazon Web Services, [how we hire](https://aws.amazon.com/careers/how-we-hire/), a page that still mentions the pandemic and may be old. G-Research, [quantitative and ML research](https://www.gresearch.com/teams/quantitative-research-machine-learning/). Its text and its list of questions do not agree completely about the number of interviews. [Bending Spoons, questions and answers](https://opportunities.bendingspoons.com/faq), at a new address. [NVIDIA](https://www.nvidia.com/en-eu/about-nvidia/careers/how-we-hire/), [Uber](https://jobs.uber.com/en/what-moves-us/how-we-hire/), [Microsoft](https://careers.microsoft.com/v2/global/en/hiring-tips/interview-tips), [Apple](https://apple.com/careers/us/interview_tips.html), [LinkedIn](https://careers.linkedin.com/Howwehire), [TikTok](https://lifeattiktok.com/culture/hiringprocess) and the [culture memo of Netflix](https://jobs.netflix.com/culture).

**Pages that could not be opened.** Amazon's news pages about the bar raiser did not open because of a problem with their certificate, so the text uses the page of Amazon Web Services. That a bar raiser usually comes from another team was read only in an extract of a web search. CodeSignal's page with the rules of its test refused access. An older post of Netflix about interviews no longer exists. For ByteDance we found no official page about the process.

**Preparation sites, press and candidates.** The guides for [Meta](https://www.aced.io/guides/meta-software-engineer-interview) and [Google](https://www.aced.io/guides/google-software-engineer-interview) on aced.io (formerly Exponent) collect reports and do not always say from whom. Statements about Google's trial with an assistant go back to one article in Business Insider, which we read only through other media. The statements about Google DeepMind's quizzes, about the test of G-Research, about Bending Spoons and about Netflix come from extracts of a web search in anonymous reports, not from complete pages. The practical problems connected with OpenAI in Chapter 162 and the banking project in Chapter 161 were taken over from the November edition and not searched again one by one. PracHub lists questions for [OpenAI](https://prachub.com/companies/openai/categories/behavioral-and-leadership), [Anthropic](https://prachub.com/companies/anthropic/categories/behavioral-and-leadership), [Amazon](https://prachub.com/companies/amazon/categories/behavioral-and-leadership), [Meta](https://prachub.com/companies/meta/categories/behavioral-and-leadership) and [Google](https://prachub.com/companies/google/categories/behavioral-and-leadership). Questions marked as reported come from these lists and the pages behind them, in our wording and with our answers. Whether they were really asked was not verified.

**Research.** Read as abstracts: Mahnaz Behroozi et al., [“Does stress impact technical interview performance?”](https://par.nsf.gov/biblio/10196170) (2020). Stephen Burks et al., [“The value of hiring through employee referrals”](https://econpapers.repec.org/RePEc:oup:qjecon:v:130:y:2015:i:2:p:805-839) (2015). Nicholas Cepeda et al., [“Distributed practice in verbal recall tasks”](https://digitalcommons.usf.edu/psy_facpub/1771/) (2006). Zoë Cullen et al., [“Pushing the envelope: the effects of salary negotiations”](https://ideas.repec.org/p/nbr/nberwo/33903.html) (working paper, 2025). For Henry Roediger and Jeffrey Karpicke, “Test-enhanced learning” (2006), the numbers come from the [press release of the university](https://source.washu.edu/2006/03/repeated-testtaking-better-for-retention-than-repeated-studying/).

The numbers in the examples of this chapter were calculated by the four programs or checked by a separate script. The chances, hours, salaries and people in them are invented.
