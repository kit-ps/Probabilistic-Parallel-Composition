# Probabilistic Parallel Composition
This repository includes the complete code for the experiments and plots for the submission to VLDB 2027 titled:

*The Privacy–Utility–Trust Tradeoff in Differential Privacy under Distributed Curators with Probabilistic Parallel Composition*

by Àlex Miranda-Pascual, Felix Morsbach, Javier Parra-Arnau, and Thorsten Strufe.

## Overview

The repository is divided into two parts: 
- *Privacy Profiles*: This code produces the plots in Section 4 of the paper. Parts of this code are based and/or copied from the [Privacy Accounting for DP-SGD with Batch Samplers repository](https://github.com/google-research/google-research/tree/master/dpsgd_batch_sampler_accounting).
	- Executing `GenerateComparison.py` will generate the plots for Figure 2 and 3.
- *Utility Experiments*: This code is used to produce all the results and plots for Section 5 of the paper. 
	- The calculation of the (protected) queries are done with the `calc_results.ipynb` notebook.
	- The numerical approximation of the privacy parameters for the specific Gaussian composition theorem can take a significant amount of time depending on the configuration (on the order of hours). Thus, the `calc_results.ipynb` notebook to calculate the (protected) queries expects these parameters to be precomputed. This precomputation is done with the `pre_calc_optimal_sd_dist.py` and `pre_calc_optimal_sd_equal.py` scripts, which produce *csv* files, which are read by the calculation notebook. For convenience, we add two precomputed results in `optimal_sds_dist.csv` and `optimal_sds_equal.csv`, but additional values can be computed at will.
	- The `calc_results.ipynb` notebook produces three results file in `/results/`: `texas_diff.csv`, `texas_equal.csv`, and `texas_equal_sds.csv`. Again, for convenience, we add the result files we used for the creation of the plots in the paper.
	- The `plots.ipynb` notebook reads in these result files and produces all figures from Section 5 (and the appendix) and saves them also as *pdf* to `/fig`.
	- The Texas100X dataset is based on the [EvaluatingDPML repository](https://github.com/bargavj/EvaluatingDPML), but can be [downloaded already preprocessed](https://drive.google.com/drive/folders/1nDDr8OWRaliIrUZcZ-0I8sEB2WqAXdKZ).
- This repository also contains a long version of our submission as PDF. 
