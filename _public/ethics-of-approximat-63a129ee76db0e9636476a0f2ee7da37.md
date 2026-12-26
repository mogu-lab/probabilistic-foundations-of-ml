# The Ethics of Approximate Inference

**Context:** In the past few chapters, we've learned what happens under the hood of our learning and inference algorithms. We saw that for most models we care about, exact inference is intractable, so we have to rely on approximations. These approximations affect everything downstream: the predictions we make, the uncertainty we report, and ultimately, the decisions our IHH colleagues make about patient care.

**Challenge:** The choices we make when approximating (e.g. which family of distributions to use, how many samples to draw, when to stop optimizing) are typically treated as technical details. As such, they're rarely communicated to the people who rely on our models, or to those affected by them. But when an approximation is poor, who bears the consequences? And whose responsibility is it to notice?

**Outline:** 
1. What's lost when we approximate?
2. Who is affected by errors in our approximations?
3. How do we responsibly communicate the limitations of our approximations?


```{note}
This chapter is under construction.
```
