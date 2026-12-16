# Feedback from Midway Report

## Abstract (2/2)

- Concise and accurate summary of the context/motivation, experiments, results, and takeaways

## Introduction (2/2)

- Clear motivation
- Addresses why the problem is challenging and/or interesting (eg by pointing to baselines or prior work)
- "The introduction may be misaligned with the direction of Parameter Efficient Context Extension, it seems more in the interprettability vein."

## Experiments Section (3.5/4)

- Experiments are sound, but mismatch between main research questions and methods. (1.5/2)

- Datasets, metrics, and important reproducibility details (for example, important hyperparameters) are given (2/2)

- "As the reviews note, there isn't yet a direct test of the main RQ here. Consider prioritizing the experiments for the RQ4 for the final report, and making those results central to the paper. Also, using perplexity as a hyperparameter selection criterion could be contested, given that it doesn't seem to predict performance on needle-in-a-haystack tasks."

## Results (4/4)

- Results presented clearly in tables and/or figures
- Discussion of trends in the results lines up with the numbers. Discusses implications of results, and/or whether they line up with expectations and why
- Discussion is meandering and subpar

## Project Plan (1/1)

- Concrete plan that seems achievable given the time left in the course
- "I would actually recommend prioritizing RQ4, as this is one of the more direct tests of your main question. PoSE and DaRoPE would be nice to have, but you want to make sure you answer the most important questions first. More evals would also be nice and probably pretty cheap."

## References (2/2)

- Cites a sufficient quantity of papers. Datasets and models are cited. References are well integrated throughout the report (not just in the Related Work section).

## Clarity and Formating (1 point deducted)

- "Consistent clarity issues throughout the report, but the manuscript is still largely readable."

- "Everything from Task through Sec. 3 was pretty difficult to parse. The paper has a very dense style, and presumes knowledge of many methods not covered in the course so far. More intuitive language here would be helpful; you can defer the more deeply technical details that are not as essential to the appendix. Sec. 3 onward is largely parseable, but a manual rewrite certainly wouldn't hurt there either."

## More instructions for final report

- The final report should be similar to the midway report, but the final report should be more like a "camera-ready" paper. This means it should contain author names in the PDF. Be sure to remove the line numbers that were in the anonymized versions; camera-readies do not include these.

In addition, make sure you include the following new items:

An author contributions section
This does not count toward the page limit
A link to your code
This does not need to include any large inputs or outputs (e.g., training datasets, trained models), but it should contain any code needed to reproduce your results. If publicly accessible, your repository or README should give instructions for how to download the data needed to reproduce your results.
This should be written as if you were writing for a new batch of students who have not seen the previous version of your report. So, for example, you should not directly mention changes relative to the midway report in your final report. ACL usually requires a limitations section, but you are not required to have one for this report (although ti would be appreciated, and also will not count toward the page limit if you include it).