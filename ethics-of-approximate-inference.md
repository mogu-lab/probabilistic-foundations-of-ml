# The Ethics of Approximate Inference: A View from History

**Context:** In the past few chapters, we've looked under the hood of our approximate inference algorithms, and you've implemented several of them yourselves. Monte Carlo methods have been part of every one of them: we used it to approximate the ELBO in Variational Inference, and to draw samples from the posterior via Metropolis-Hastings (MH). In fact, Monte Carlo algorithms are frequently listed among the [top 10 most influential algorithms of the 20th century](https://amath.colorado.edu/faculty/martinss/Teaching/APPM5720_2016s/top10_algorithms.pdf). They're used in nearly every field of science, as well as in medicine, engineering, and finance. But so far, we haven't told you where they came from. Who developed them, and what for? In this chapter, we'll study their historical context.

**Challenge:** In the chapter on the ethics of machine learning, we saw that the history of our statistical tools can change how we think about them. Here, we ask similar questions about a different set of tools and their history, asking you to wrestle with: what does this history ask of us? As before, some of these topics may be uncomfortable. We ask that you maintain open communication with us about how you're feeling as you make your way through these readings and exercises.

**Outline:**

- What were Monte Carlo algorithms invented for?
- Who bore the consequences of the intended use of Monte Carlo algorithms?
- Who got credited for the invention of Monte Carlo methods?
- What are scientists responsible for?
- What can we learn from this?

## What were Monte Carlo algorithms invented for?

```{admonition} Exercise: The Origins of Monte Carlo
Read, *[Oppenheimer, Ulam and Risk Analytics: The Legacy of WWII Scientists on Contemporary Computing](https://poole.ncsu.edu/thought-leadership/article/oppenheimer-ulam-and-risk-analytics-the-legacy-of-wwii-scientists-on-contemporary-computing/)*.
* What was Monte Carlo originally developed for? Who developed it?
* Why did the scientists need to simulate, instead of running an experiment or solving the problem exactly? How is this similar to the reason we need approximate inference?
* What is Monte Carlo used for today, according to the article? What do these uses have in common with the original one, and what's different?
* The article was published by a business school. How does it present the method's origins? Is there anything you think it should have said, but didn't?
* When we introduced Monte Carlo in this class, we didn't mention any of this. Should we have? Does knowing what it was for change how you think about the method?
```

## Who bore the consequences of the intended use of Monte Carlo algorithms?

So far, we've focused on the development of Monte Carlo methods. Next, you'll read about the people who were impacted by this work.

```{admonition} Exercise: The People Affected
**Content Warning:** The readings in Parts 2 and 3 discuss radiation exposure, illness (including of children), and forced displacement.

In 1949, the US government asked a committee of scientists for advice on an important decision. Its chairman was J. Robert Oppenheimer, and its members included Enrico Fermi and Isidor Rabi. You'll now read what they wrote.

**Part 1:** Read the *[General Advisory Committee's Majority and Minority Reports on Building the H-Bomb](https://www.atomicarchive.com/resources/documents/hydrogen/gac-report.html)*. Focus on the two statements at the end, by the majority and by the minority (Fermi and Rabi).
* What was the decision, and what did they recommend? Which of their arguments are technical, and which are moral?
* How do the majority and the minority differ?
* The members of this committee had expertise that few others had. Did this give them a special responsibility? Did it give them a special right to decide?
* A few months later, President Truman rejected their recommendation. What should a scientist do then? What are the arguments for and against continuing to work on the project?

**Part 2:** Read, *[Castle Bravo: The Largest U.S. Nuclear Explosion](https://www.brookings.edu/articles/castle-bravo-the-largest-u-s-nuclear-explosion)*.
* How did the size of the explosion compare with what the scientists had predicted? What had they assumed?
* Who lived nearby? What happened to them?
* All models make assumptions, and all approximations have errors. Who decided that this one was good enough to act on? Who paid for the error?

**Part 3:** Read, *[Reflections on Nuclear Survivors Day](https://www.kathyjetnilkijiner.com/reflections-on-nuclear-survivors-day/)*, by Kathy Jetñil-Kijiner, a Marshallese poet.
* What does the author want us to remember?
* What does this reading tell you that the previous one doesn't?

**Part 4:** Reflection.
* Who was in the room when the decisions were made, and who wasn't?
* In the last few chapters, you saw approximations that looked confident and were wrong: VI's uncertainty in the gap, and chains that missed parts of the posterior. When we use approximate inference at the IHH, who decides whether an approximation is good enough? Who pays if it isn't? Are they the same people?
```

## Who got credited for the invention of Monte Carlo methods?

The algorithm you implemented was introduced in 1953, in a paper called _Equation of State Calculations by Fast Computing Machines_. It has five authors: Nicholas Metropolis, Arianna Rosenbluth, Marshall Rosenbluth, Augusta Teller, and Edward Teller. In 1970, W. K. Hastings, a statistician, generalized it into the version we use today. It is now known as "Metropolis-Hastings."

```{admonition} Exercise: Whose Algorithm Is It?
**Part 1:** Read, *[This Month in Physics History: the Metropolis Monte Carlo Algorithm](https://www.aps.org/apsnews/2022/03/rosenbluth-metropolis-monte-carlo-algorithm)*.
* Where did the authors work? How does their paper relate to what Monte Carlo was originally developed for?
* What did each of the five authors contribute? How do we know?
* What was Arianna Rosenbluth's role? What did her career look like afterwards, and why?
* Why do you think the algorithm was named after Metropolis?

**Part 2:** Read, *[There at the Creation](https://computerhistory.org/blog/there-at-the-creation/)*, about Klára Dán von Neumann, who programmed some of the first Monte Carlo simulations to run on an electronic computer.
* What was her role in this work?
* Why do so few people know about it?
* What do her story and Arianna Rosenbluth's have in common?

**Part 3:** Reflection.
* Implementing an algorithm is often seen as less important than coming up with it. Having implemented MH yourself, do you agree?
* Whose work is visible in ML today, and whose isn't? (Hint: think back to the readings on the "price" of generative AI.)
* Should we rename the algorithm? What would this accomplish, and what wouldn't it?
* Being credited for a contribution also means being associated with what it's used for. Does this change how you think about any of your answers?
```

## What are scientists responsible for?

You've read about scientists who advised against building a weapon, and were overruled. Next, you'll read about others who faced similar questions, both then and now.

```{admonition} Exercise: The Responsibility of Scientists
**Part 1:** Read, *[A Scientist Rebels](https://www.cs.ucdavis.edu/~rogaway/classes/188/materials/wiener1.pdf)*, by Norbert Wiener. Wiener was a mathematician at MIT. In this letter from 1947, he responds to a request for a copy of a paper he wrote during the war.
* What does Wiener refuse to do, and why?
* Would his refusal have made a difference? Does that matter?
* Wiener was an established professor. Who can afford to refuse, and who can't?

**Part 2:** With your group, choose one of the following readings. Then, teach it to the rest of the class.
* *[Leaving the Bomb Project](https://www.gwern.net/doc/radiance/1985-rotblat.pdf)*, by Joseph Rotblat, a physicist who left the Manhattan Project before it was completed. Why did he leave? Why does he think others stayed?
* *[The Dark Side of Science](https://www.the-scientist.com/opinion-the-dark-side-of-science-41697)*, by Heather Douglas, a philosopher of science. Are you responsible for uses of your work that you didn't intend? What if you could have foreseen them?
* *[The Moral Character of Cryptographic Work](https://www.cs.ucdavis.edu/~rogaway/papers/moral.html)*, by Phillip Rogaway, a computer scientist. Read only the first part, about the social responsibility of scientists. Can technical work be neutral? What does he think that computer scientists should learn from the physicists?
* *[The Implicated Scientist](https://arxiv.org/html/2604.18380)*, about the role of AI researchers in the development of weapons. What does it mean to be "implicated"? What's the strongest argument against the authors' position?

As a class: what would the author of each reading say to Wiener? Who would they say is responsible for how a method is used?

**Part 3:** Does MH have politics? Recall _[Do artifacts have politics?](https://faculty.cc.gatech.edu/~beki/cs4001/Winner.pdf)_, which you read in the chapter on the ethics of machine learning. In it, Langdon Winner distinguishes between technologies whose _design_ settles a political question (like Robert Moses' bridges), and "inherently political technologies," which seem to require particular political relationships.

* Is MH inherently political? Does it matter that it's now used for medicine, climate science, and nearly every other field?
* What argument can you make that MH would not exist, or would look different, without the hydrogen bomb? What does this say about how we choose which problems to work on?
* How is this history similar to the history of eugenics and statistics? How is it different?

**Part 4:** Today.

* Who funds research in ML today? How might this shape which methods get developed?
* An algorithm like MH can be used for nearly anything. Does this make the people who develop it less responsible for how it's used?
* Is there anything you would refuse to work on? How would you know that you've reached that point?
```

## What can we learn from this?

```{admonition} Exercise: Reflection
* Did you find anything surprising about these readings?
* How did they make you feel?
* Will you think differently about Monte Carlo methods the next time you use them? Why or why not?
* How will what you learned inform your approach to science?
* What remaining questions do you have?
```
