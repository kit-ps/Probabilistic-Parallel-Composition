# Artifact Appendix

Paper title: **The Privacy–Utility–Trust Tradeoff in Differential Privacy under Distributed Curators with Probabilistic Parallel Composition**

Requested Badge(s):
  - [X] **Available**
  - [X] **Functional**
  - [X] **Reproduced**

This repository includes the complete code for the experiments and plot generation for the paper:

Àlex Miranda-Pascual, Felix Morsbach, Javier Parra-Arnau, and Thorsten Strufe. *The Privacy–Utility–Trust Tradeoff in Differential Privacy under Distributed Curators with Probabilistic Parallel Composition*. In: Proceedings of Privacy Enhancing Technologies (PoPETs 2027.2).

This artifact is available at [our GitHub repository](https://github.com/kit-ps/Probabilistic-Parallel-Composition).

The repository is divided into two experiments (each contained into their specific folder): 
- **E1** *Plots of the Privacy Profiles and Comparison with the State of the Art* (`privacy-profiles` folder): This code produces the plots in Section 4 and Appendix B of the paper. Parts of this code are based and/or copied from the [Privacy Accounting for DP-SGD with Batch Samplers repository](https://github.com/google-research/google-research/tree/master/dpsgd_batch_sampler_accounting).
- **E2** *Evaluation on the Privacy–Utility–Trust Tradeoff* (`utility-experiments` folder): This code is used to produce all the results and plots for Section 5 and Appendix C of the paper. 

In addition, the repository includes the `ViewPaperPlots.html` file that links the Figures of the paper to the corresponding plot in the repository.

### Security/Privacy Issues and Ethical Concerns

Our code consists of Python scripts that require only standard packages and state-of-the-art packages. We are not aware of any malicious content or risks associated with downloading and using our artifact. Our artifact is unable to collect any information from its users. 

## Basic Requirements

### Hardware Requirements

Our experiments do not require any special hardware and can be executed on any modern machine. 
For reference, we ran our experiments on a server equipped with an AMD EPYC 7702P 64-Core Processor.
Experiment **E1** is parallelized with 30 cores.
Experiment **E2** is single-threaded.

### Software Requirements

We run our code on Ubuntu 24.04. 

Unfortunately, our experiments require two distinct Python environments due to dependencies of the code from related work we integrate. Therefore, we describe in the following how to setup two parallel conda environments, one for **E1-privacy profiles** and one for **E2-utility experiments**.

For our experiments, we work with Conda and its environments. We recommend following their user guide to install Conda [https://docs.conda.io/projects/conda/en/stable/user-guide/index.html](https://docs.conda.io/projects/conda/en/stable/user-guide/index.html).

For Experiment **E1**, the code is based on Python 3.14.10. The basic packages required to run the code are `matplotlib`, `numpy`, `pandas`, `scipy`, and `tqdm`. In addition, the following packages are also required to run the state-of-the-art mechanisms we compare to.
* `absl-py` and `dp_accounting` are necessary to run Chua et al.'s functions[^1] (see [Privacy Accounting for DP-SGD with Batch Samplers repository](https://github.com/google-research/google-research/tree/master/dpsgd_batch_sampler_accounting)). Their full repository is downloaded in the `dpsgd_batch_sampler_accounting` folder. 
* Shenfeld and Feldman's functions[^2] are included as the package `random_allocation` (see [Random Allocation for Differential Privacy](https://github.com/moshenfeld/random_allocation/)).
* Feldman and Shenfeld's functions[^3] are included as the package `PLD_accounting` (see [PLD_accounting](https://github.com/moshenfeld/PLD_accounting)).

We can create the Python environment as:
```bash
cd privacy-profiles
conda create -n ppc-exp1 python=3.14.10
conda activate ppc-exp1
pip install -r requirements.txt
```

For Experiment **E2**, to compute the state-of-the-art shuffling mechanisms for Gaussian mechanisms, we use the implementation by Liew et al.[^4] (see [ShuffGauss](https://github.com/spliew/shuffgauss)).
The corresponding `shuffgauss` package requires Python 3.10. We thus create the Python environment as:

```bash
cd utility-experiments
conda create -n ppc-exp2 python=3.10
conda activate ppc-exp2
pip install -r requirements.txt

git clone https://github.com/spliew/shuffgauss
cd shuffgauss
pip install -e .
```

We use three databases in Experiment **E2** (Experiment **E1** does not use databases). These are:
- The Adult database was derived from the US Census Bureau’s 1994–1995 Current Population Survey (CPS) can be downloaded from Becker and Kohavi[^5]. We include this database in the repository.

- The Census database was obtained on July 27, 2000, using the Data Extraction System of the US Bureau of the Census for the Computational Aspects of Statistical Confidentiality (CASC) project, as explained by Brand et al.[^6]. We do not include the database in this repository due to possible copyright issues, but can be downloaded from the project repository (`CASCrefmicrodata.rda` in the [sdcMicro repository](https://github.com/sdcTools/sdcMicro/blob/master/data/CASCrefmicrodata.rda)) (see also https://sdctools.github.io/sdcMicro/reference/CASCrefmicrodata.html). The file is in *.rda* format, but can be transformed into *.csv* by executing the `censusdatabase.py` file (note that `CASCrefmicrodata.rda` must be downloaded into the `data/census` folder): 
```bash
python censusdatabase.py
```

The output `census.csv` database will also be located then in the `data/census` folder.

- The Texas100X database is originally released by the [Texas Department of State Health Services (DSHS)](https://www.dshs.texas.gov/center-health-statistics/texas-health-care-information-collection/download-and-purchase-data/texas-inpatient-public-use-data-file-pudf/hospital-discharge-data-public-use-data-file). We use the version based on the [EvaluatingDPML repository](https://github.com/bargavj/EvaluatingDPML), which can be downloaded following the instructions in the [Texas-100X repository](https://github.com/bargavj/Texas-100X). To run the experiment with this database, it must be included in the `data/Texas-100X` folder.

### Estimated Time and Storage Consumption

Running Experiment **E1** takes 13 compute hours with the default parameters and 30 cores in the parallelization. All plots and CSV files are obtained directly from running the main.py file.

Running all parts of Experiment **E2** from the start takes multiple days. We provide the precomputed values for each stage to ease reproducibility. 

The artifact size is around 15 MB, as it contains the output from one run of each the experiment. Running the experiments again with the default databases and parameters will not require additional disk space.

## Environment

### Accessibility

The repository can be accessed at [our GitHub repository](https://github.com/kit-ps/Probabilistic-Parallel-Composition). 

### Set Up Environment and Testing the Environment

To set up the environment follow the instructions in [Software Requirements](#Software-Requirements).
Conda and pip commands exit successfully. 

## Artifact Evaluation

### Main Results and Claims

#### Main Result 1: Plots of the Privacy Profiles and Comparison with the State of the Art

These results correspond to those of Experiment **E1**. Note that the plots generated in this experiment are matched to the corresponding figures of the paper in the `ViewPaperPlots.html` file.

Section 4.3 provides the plots of the privacy profile of the probabilistic parallel composition of Laplace and Gaussian mechanisms according to the importance sampling approximation method described in the section. We provide approximations of the privacy profile $\delta^{\mathcal{U}}_{\mathcal{M}\circ\Pi}(\varepsilon)$ given $\varepsilon$, the number of mechanisms $k$ and the noise parameter, $\sigma_i$ for the composition of Gaussian mechanisms and $b_i$ for composition of Laplace mechanisms. We test both equal noise parameters (i.e., $\sigma_1=\dots=\sigma_k$) and unequal noise parameters (in this case, $\sigma_i=i\sigma$ for a given $\sigma$ for all $i\in[k]$). We select $500\,000$ Monte Carlo samples for our approximation. While we can compute the privacy profile with high precision in most cases, we acknowledge in the paper the limitations from our approximation method: For example, at $k=100$ and $\sigma=1$, the computed privacy profile suffers from a catastrophic failure for $\varepsilon=2$. 

In addition, we compare the case of equal Gaussian mechanisms with the state-of-the-art computations. In particular, we compare our importance sampling method (at $500\,000$ samples with 99\% confidence intervals) and weighted-average upper bound to 
* Chua et al.'s lower bound, and two approximation methods: an alternative importance sampling method and an order statistic method[^1] (at $500\,000$ samples with a 99\% confidence upper interval; the lower bound serving as their lower bound to ther confidence interval),
* Shenfeld and Feldman's upper bound[^2],
* Feldman and Shenfeld's lower and upper bounds[^3].

We plot the values $\delta^{\mathcal{U}} _ {\mathcal{M}\circ\Pi}(\varepsilon)$ with respect to $\varepsilon$ for fixed $k$ and $\sigma$. We claim that Chua et al.'s and our approximation method perform closely but, by comparing the confidence intervals, our is more accurate at this task for small $\delta$ values (i.e., $\delta<10^{-4}$) and avoids catastrophic failure more frequently. 
We also mention that the lower bounds are quite close to $\delta^{\mathcal{U}} _ {\mathcal{M}\circ\Pi}$. Our weighted average (upper) bounds are usually looser than the state-of-the-art upper bounds, but are more robust and fail less for the smaller $\delta$ (as seen, for example, in the plots for $k=2$ or $k=1\,000$).  

In addition, we provide plots of the necessary $\sigma$ to obtain desired $\varepsilon$ and $\delta$ for varying $k$. This requires inverting the state-of-the-art and our computations, which we do with the same inverse search function (we note that the original authors do not provide an explicit inversion in this sense). Our claims and results follow analogously: Examining the shaded areas (the inversion of the previous confidence intervals) shows that the inverse search for our approximation method is more robust than state-of-the-art approaches. In particular, it has a more concentrated shaded area— barely visible in some cases— and a more stable curve. However, it can overestimate the necessary $\sigma$ for larger $k$ and $\delta$ values due to the inaccuracy inherited from the approximation. Our weighted-average curve remains constant due to the expression of the weighted-average bound for equal mechanisms, showing a more significant overestimation than the alternative upper bounds. However, it remains robust when these bounds fail to compute (as seen in the plots).  

In our work, we also mention that Chua et al.'s approximation have a faster clock-wall runtime than ours. To remove any bias runtime could have, we also test the scenario where we increase the number of iterations of Chua et al.'s approaches so that their runtime is above ours. We claim that the analogous results hold as confirmed by the "equal-runtime" plots.

#### Main Result 2: Evaluation on the Privacy–Utility–Trust Tradeoff

These results correspond to those of Experiment **E2**. Note that the plots generated in this experiment are matched to the corresponding figures of the paper in the `ViewPaperPlots.html` file.

In Section 5, we include our main experiment that shows the effect of the probabilistic parallel composition of Gaussian and Laplace mechanisms on the privacy--utility--trust tradeoff, for both unbounded and bounded DP variants. For this, we compute the error of the query function (utility) with respect to $k$ (trust, which we operationalize as the expected maximum portion of records seen by a single entity) for fixed privacy parameters $\varepsilon$ and $\delta$ (privacy, as in satisfying $(\varepsilon,\delta)$-DP). We test different databases and both count and sum queries. We compare our approach to the central ($k=1$) and shuffle model ($k=n$, only for bounded DP), and to the parallel composition as the current alternative in the state of the art. In some additional plots, we also compare to the state-of-the-art upper and lower bounds. We also evaluate our approach for both equal and unequal noise parameters. 

Since we expect that the error of probabilistic parallel composition to increase with respect to the central model, we are mainly interested on how much does it increases by. We claim that the error values of our tight approximation of the probabilistic parallel composition to remain close to the error values provided by the central model, specifically, we state the there is an error increase of around $1$ miscount from the central to the probabilistic parallel composition in databases of around one-million records (such as the `Texas-100X` database we test). These results are confirmed by our plots.

In addition, our further claim in the paper are directly verified from the results and plots. In particular, we claim that in the bounded case, probabilistic parallel composition (with the weighted average bound) performs better than shuffling at lower $k$. While probabilistic parallel composition at $k=n$ is theoretically equivalent to shuffling, the bounds on the privacy parameters given by our weighted average are larger than those of shuffling, incurring extra error. Also for the bounded case, we claim that our bound circumvents the "times-two" factor present in parallel composition, providing thus less error. Both these claims are verified in our plots. 

Furthermore, we also claim that the unequal noise parameters generally entails more error than the equal noise parameters counterpart, as verified by our plots.

Overall, these results hold across all our databases and query types. 

### Experiments

#### Experiment 1: Plots of the Privacy Profiles and Comparison with the State of the Art
- Time: 15 compute-hours (with parallelization into 30 cores), though there could be a variance of a couple hours due to the randomness of the code.  
- RAM estimate: Under 300 MB. 

The code that generates all plots can be run using the command:
```bash
python main.py
```

The terminal shows a progress bar for each task in the code. The runtimes for each task range from a couple seconds to the estimated 15 compute-hours.  

Results are divided into three folders (see also the file `ViewPaperPlots.html` for the correspondence between the repository plots and the figures in the paper):
* `Plots/PPC` includes all plots of the privacy profile of the probabilistic parallel composition of Laplace and Gaussian mechanisms (Figures 1 and 4–9 of the paper). Plots are printed as soon as the corresponding task finishes, which is usually a couple minutes. 
* `Plots/Comparison` includes the CSV file and all plots of the comparison of our aproximation method to compute the privacy profile with the state of the art approaches (Figures 2, 10, and 11 of the paper). Plots are generated at the end of the execution.
* `Plots/Inverse` includes the CSV file and all plots of the necessary $\sigma$ to obtain $(\varepsilon,\delta)$-DP with respect to $k$ of state-of-the-art and our approaches (Figure 12 of the paper). Plots are generated at the end of the execution. 

In addition, the `Comparison` and `Inverse` folders include the `time_comparison.txt`, which list the runtimes of each method for each parameters, and `warning_SF.txt` that includes the warning messages of Shenfeld and Feldman's upper bound (see Appendix B). These update while the execution is running.

We include the plots used in the paper in the repository. The plots show the advantages and limitations of using our approaches and how they compare with the state of the art, following our results in [Main Result 1](#Main-Result-1-Plots-of-the-Privacy-Profiles-and-Comparison-with-the-State-of-the-Art). We note that running the code again generates other plots due to the code randomness, and the plots might suffer catastrophic failures at different points.  

In addition, the number of samples used number for the importance sampling and order statistics methods (default: `500_000`) can be changed with the command:
```bash
python main.py --MC-samples 500000
```

Furthermore, the variant that increases the compute time of Chua et al.'s approximation method so it surpasses ours can be ran with the following command:
```bash
python main.py --increase-time-chua --main-folder-name PlotsEqualTime
```

Plots and CSV files will then be placed in the folder `PlotsEqualTime`, whose name can be changed in the previous command.

#### Experiment 2: Evaluation on the Privacy–Utility–Trust Tradeoff
The code is split into multiple stages, where each later stage takes as input the output of the previous stage.
- The first stage precomputes the privacy parameters required for the later stages and actual experiments. 
    - The `find_optimal_sd_*.py` scripts calculate noise parameter artifacts (in `precompute/`) for the tight Gaussian cases (PPC-Tight). 
    - The `post_process_sds_search.ipynb` notebook further processes these artifacts and outputs the privacy parameters for our experiments as `optimal_sds_*.csv` files. 
    - Please note that calculating the artifacts across all $k$, databases, and privacy levels can take a significant amount of time. Therefore, we provide the precomputed values we used in our experiment as the `optimal_sds_*.csv` files. Further, by default we limit each script to a small subset of $k$ values and one privacy level (see, e.g., line 16–17 in `find_optimal_sd_equal_general.py`). This way, the script can be run for verification, without requiring excessive compute resources.
    - The `precompute_shuffle_dp.py` script precomputes the noise parameters for the shuffling comparison and outputs them as `optimal_sds_shuffling.csv`.
    - In total, this first stage produces all required `optimal_sds_*.csv` files required for the next stage.
- The calculation of the (protected) queries are done with the `calc_results_<dataset>.ipynb` notebooks. 
    - There is one notebook for each dataset and each notebook calculates our main experiment results, the comparison to shuffling, large $k$ values (i.e., $k\geq1000$), and the comparison to the state of the art (Figure 13). Each notebook produces multiple result files in `results/`.
    - By default, we configured each `calc_results_*.ipynb` notebook to only compute 5 repetitions to verify the code. However, this will make the results naturally noisy. For the precomputed results in the repository, we ran 100 repetitions. Reproducing these results will take multiple hours, as especially the large K experiments with the large datasets take a significant amount of time to compute. 
    - Thus, we also provide the results we used in our production run and as input for the plots in the paper as `results/*.csv`. 
- The `plots_*.ipynb` notebook reads in these result files from the previous stage and produces all figures from Section 5 (and the appendix) and saves them also as *pdf* to `/fig`. The notebook has to be configured by selecting a dataset, privacy level, and query type in the second cell. This experiment generates Figures 3 and 13–45 of the paper, which we include in `/fig`. In the `ViewPaperPlots.html` file, we map each file to its corresponding figure. 

##### Execution

For calculating the noise parameters for the PPC-Tight curves, run the following command with the corresponding `<version>`:
```bash
python find_optimal_sd_diff_dirichlet.py
python find_optimal_sd_diff_geometric.py
python find_optimal_sd_equal_general.py
```
By default, we limit each script to a small subset of $k$ values and one privacy level (see e.g. line 16–17 in `find_optimal_sd_equal_general.py`). This way, the script can be run for verification, without requiring excessive compute resources. However, these scripts are still expected to take multiple hours to complete, even for small subsets of $k$. 

For calculating the shuffle noise parameters:
```bash
python precompute_shuffle_dp.py --dataset-sizes 48842 --input-csv optimal_sds_equal_adult.csv --output-csv optimal_sds_shuffling.csv
python precompute_shuffle_dp.py --dataset-sizes 925128 --input-csv optimal_sds_equal_texas.csv --output-csv optimal_sds_shuffling.csv
python precompute_shuffle_dp.py --dataset-sizes 1080 --input-csv optimal_sds_equal_census.csv --output-csv optimal_sds_shuffling.csv
```

After these precalculation, the actual experiments can be executed via the provided notebooks.
For this notebooks, start a jupyter server with `jupyter notebook` and visit the link displayed. Afterwards they can be executed as common notebooks (or run via papermill in the terminal).

As described above, each stage relies as input on the output of the previous stage, thus, as we provide the precalculated outputs of each stage, the notebooks can be run in arbitrary order. 
However, the natural order to run would be first `calc_results_adult.ipynb` from start to finish, then `plot_ours.ipynb` and/or `plot_sota.ipynb` with the dataset to be set to "adult" in the second cell (EPS and query values to be chosen as desired from eps=[1, 2] and query=['sum', 'count']). 
The same can be done for the other datasets independently. 


## Limitations

All plots and results of our paper are reproducible with our artifact. The Census and Texas-100X databases must be downloaded following the instructions to be able to run the experiments on them. 

## Notes on Reusability

Experiments **E1** and **E2** can be run with different $\varepsilon$, $\delta$, $k$, and $\sigma_i$ distribution by modifying the source code. In addition, Experiment **E2** can also be run with different databases and query functions, as long as these have a logical division into $k$ parts.
However, please note that adapting **E2** to different parameters will require a substantial amount of precomputing.

Performing the experiment for mechanisms other than the Laplace and Gaussian requires adapting the code, and in particular, requires searching expressions on their privacy profiles, which can change significantly between mechanisms. 

## References

[^1]: L. Chua et al., “Balls-and-Bins sampling for DP-SGD,” in Proceedings of The 28th International Conference on Artificial Intelligence and Statistics, PMLR, Apr. 2025, pp. 946–954. Accessed: Apr. 14, 2026. [Online]. Available: https://proceedings.mlr.press/v258/chua25a.html

[^2]: M. Shenfeld and V. Feldman, “Privacy amplification by random allocation,” in Advances in Neural Information Processing Systems, Curran Associates, Inc., 2025, pp. 96188–96230. doi: [10.52202/085713-3215](https://doi.org/10.52202/085713-3215).

[^3]: V. Feldman and M. Shenfeld, “Efficient privacy loss accounting for subsampling and random allocation,” Jul. 06, 2026, arXiv: arXiv:2602.17284. doi: [10.48550/arXiv.2602.17284](https://arxiv.org/abs/2602.17284).

[^4]: S. P. Liew, S. Hasegawa, and T. Takahashi, “Privacy amplification via shuffled check-ins,” Jul. 04, 2023, arXiv: arXiv:2206.03151. doi: [10.48550/arXiv.2206.03151](https://doi.org/10.48550/arXiv.2206.03151).

[^5]: B. Becker and R. Kohavi, “Adult”. UCI Machine Learning Repository, 1996. doi: [10.24432/C5XW20](https://doi.org/10.24432/C5XW20).

[^6]: R. Brand, J. Domingo-Ferrer, and J. M. Mateo-Sanz,  “Reference data sets to test and compare SDC methods for protection of numerical microdata”, Tech. Rep. European project IST-2000-25069 CASC, Apr. 2002. [Online]. Available: https://research.cbs.nl/casc/CASCrefmicrodata.pdf
