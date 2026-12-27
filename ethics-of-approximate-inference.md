# The Ethics of Approximate Inference: A View from History

**Context:** In the past few chapters, we've looked under the hood of our approximate inference algorithms, and you've implemented several of them yourselves. Monte Carlo has been part of every one of them: we used it to approximate the ELBO in Variational Inference, and to draw samples from the posterior in Metropolis-Hastings (MH). In fact, Monte Carlo algorithms are frequently listed among the [top 10 most influential algorithms of the 20th century](https://amath.colorado.edu/faculty/martinss/Teaching/APPM5720_2016s/top10_algorithms.pdf). They're used in nearly every field of science, as well as in medicine, engineering, and finance. But so far, we haven't told you where they came from. Who developed them, and what for? In this chapter, we'll study their historical context.

**Challenge:** In the chapter on the ethics of machine learning, we saw that the history of our statistical tools can change how we think about them. Here, we ask similar questions about a different set of tools, and a different history. We won't tell you what this history is just yet: you'll piece it together from the readings. As you do, ask yourself: what does this history ask of us, when we use these algorithms, and when we develop new ones? As before, some of these topics may be uncomfortable. We ask that you maintain open communication with us about how you're feeling as you make your way through these readings and exercises.

**Outline:** 
* What were Monte Carlo algorithms invented for?
* Who gets the credit for their invention?
* Who bore the consequences of their use?
* What are scientists responsible for?
* What can we learn from this?


## What Were Monte Carlo Algorithms Invented For?

````{admonition} Exercise: The Origins of Monte Carlo
Read, *[Oppenheimer, Ulam and Risk Analytics: The Legacy of WWII Scientists on Contemporary Computing](https://poole.ncsu.edu/thought-leadership/article/oppenheimer-ulam-and-risk-analytics-the-legacy-of-wwii-scientists-on-contemporary-computing/)*. 
* What was Monte Carlo originally developed for? Who developed it?
* Why did the scientists need to simulate, instead of running an experiment or solving the problem exactly? How is this similar to the reason we need approximate inference?
* What is Monte Carlo used for today, according to the article? What do these uses have in common with the original one, and what's different?
* The article was published by a business school. How does it present the method's origins? Is there anything you think it should have said, but didn't?
* When we introduced Monte Carlo in this class, we didn't mention any of this. Should we have? Does knowing what it was for change how you think about the method?
````


## Who Gets the Credit for Their Invention?

The algorithm you implemented was introduced in 1953, in a paper called *Equation of State Calculations by Fast Computing Machines*. It has five authors: Nicholas Metropolis, Arianna Rosenbluth, Marshall Rosenbluth, Augusta Teller, and Edward Teller. In 1970, W. K. Hastings, a statistician, generalized it into the version we use today. We call it "Metropolis-Hastings."

````{admonition} Exercise: Whose Algorithm Is It?
**Part 1:** Read, *[This Month in Physics History: the Metropolis Monte Carlo Algorithm](https://www.aps.org/apsnews/2022/03/rosenbluth-metropolis-monte-carlo-algorithm)*.
* Where did the authors work? How does their paper relate to what Monte Carlo was originally developed for?
* What did each of the five authors contribute? How do we know?
* What was Arianna Rosenbluth's role? What did her career look like afterwards, and why?
* Why do you think the algorithm was named after Metropolis?

**Part 2:** Reflection.
* Implementing an algorithm is often seen as less important than coming up with it. Having implemented MH yourself, do you agree? 
* Whose work is visible in ML today, and whose isn't? (Hint: think back to the readings on the "price" of generative AI.)
* Should we rename the algorithm? What would this accomplish, and what wouldn't it?
* Being credited for a contribution also means being associated with what it's used for. Does this change how you think about any of your answers?
````

````{admonition} (OPTIONAL) Exercise: Programming the First Monte Carlo Simulations
Read, *[There at the Creation](https://computerhistory.org/blog/there-at-the-creation/)*, about Klára Dán von Neumann, who programmed some of the first Monte Carlo simulations to run on an electronic computer.
* What was her role in this work? 
* Why do so few people know about it?
* What do her story and Arianna Rosenbluth's have in common?
````


## Who Bore the Consequences of Their Use?

So far, we've focused on the scientists. Next, you'll read about the people who lived with the consequences of their work.

````{admonition} Exercise: The People Affected
**Content Warning:** These readings discuss radiation exposure, illness (including of children), and forced displacement.

**Part 1:** Read, *[Castle Bravo: The Largest U.S. Nuclear Explosion](https://www.brookings.edu/articles/castle-bravo-the-largest-u-s-nuclear-explosion)*.
* How did the size of the explosion compare with what the scientists had predicted? What had they assumed?
* Who lived nearby? What happened to them?
* All models make assumptions, and all approximations have errors. Who decided that this one was good enough to act on? Who paid for the error?

**Part 2:** Read, *[Reflections on Nuclear Survivors Day](https://www.kathyjetnilkijiner.com/reflections-on-nuclear-survivors-day/)*, by Kathy Jetñil-Kijiner, a Marshallese poet.
* What does the author want us to remember? 
* What does this reading tell you that the previous one doesn't?

**Part 3:** Reflection.
* Who was in the room when the decisions were made, and who wasn't? 
* In the last few chapters, you saw approximations that looked confident and were wrong: VI's uncertainty in the gap, and chains that missed parts of the posterior. When we use approximate inference at the IHH, who decides whether an approximation is good enough? Who pays if it isn't? Are they the same people?
* What would you need to tell the people who rely on your model, so that they can take part in this decision? How would you tell them?
````


## What Are Scientists Responsible For?

In 1949, the US government asked a committee of scientists for advice on an important decision. Its chairman was J. Robert Oppenheimer, and its members included Enrico Fermi and Isidor Rabi. You'll now read what they wrote.

````{admonition} Exercise: Should We Build It?
**Part 1:** Read the *[General Advisory Committee's Majority and Minority Reports on Building the H-Bomb](https://www.atomicarchive.com/resources/documents/hydrogen/gac-report.html)*. Focus on the two statements at the end, by the majority and by the minority (Fermi and Rabi).
* What was the decision, and what did they recommend? Which of their arguments are technical, and which are moral?
* How do the majority and the minority differ?
* The members of this committee had expertise that few others had. Did this give them a special responsibility? Did it give them a special right to decide?
* A few months later, President Truman rejected their recommendation. What should a scientist do then? What are the arguments for and against continuing to work on the project?

**Part 2:** Does MH have politics? Recall *[Do artifacts have politics?](https://faculty.cc.gatech.edu/~beki/cs4001/Winner.pdf)*, which you read in the chapter on the ethics of machine learning. In it, Langdon Winner distinguishes between technologies whose *design* settles a political question (like Robert Moses' bridges), and "inherently political technologies," which seem to require particular political relationships.
* Is MH inherently political? Does it matter that it's now used for medicine, climate science, and nearly every other field?
* What argument can you make that MH would not exist, or would look different, without the hydrogen bomb? What does this say about how we choose which problems to work on?
* How is this history similar to the history of eugenics and statistics? How is it different?

**Part 3:** Today.
* Who funds research in ML today? How might this shape which methods get developed?
* An algorithm like MH can be used for nearly anything. Does this make the people who develop it less responsible for how it's used? 
* Is there anything you would refuse to work on? How would you know that you've reached that point?
````


## What Can We Learn from This?

**Where our tools come from matters.** The needs of a particular project, at a particular time, determined which problems received attention, people, and the fastest computers in the world. MH came out of that. This doesn't mean we should stop using it, but it does mean that it wasn't inevitable. Other needs may have led to other tools.

**An approximation is a decision.** Someone has to decide that it's good enough. This decision is typically made by the people who understand the math, and its consequences are often felt by people who were never asked. Checking your approximations, and being honest about what you couldn't check, is a responsibility you have towards them.

**Excellent science isn't the same as ethical science.** The people in this history were some of the best scientists of their time. Being good at the math didn't tell them what they should do with it, and they didn't agree with one another. As with our discussion of eugenics, we don't expect you to have answers. We hope that you'll keep asking these questions, with other people, and *before* you build something, not only after.

````{admonition} Exercise: Reflection
* Did you find anything surprising about these readings?
* How did they make you feel?
* Will you think differently about MH the next time you use it? Why or why not?
* How will what you learned inform your approach to science?
* What questions do you have?
````
