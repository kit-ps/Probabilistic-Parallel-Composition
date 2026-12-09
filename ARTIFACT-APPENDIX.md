# Artifact Appendix (Required for all badges)

Paper title: **The Privacy–Utility–Trust Tradeoff in Differential Privacy under Distributed Curators with Probabilistic Parallel Composition**

Requested Badge(s):
  - [X] **Available**
  - [X] **Functional**
  - [X] **Reproduced**

Authors can provide this content _either_ as a separate file in their artifact
_or_ as part of their existing documentation (e.g., `README.md`). In the latter
case, you should have the same section titles as in this template.

This template includes several placeholders. When filling in this template for
their artifact, the authors should:

1. Remove this note.
2. Delete the sections that are _not_ required for the badge(s) they are
   applying for.
3. Omit suffixes of the form "(required/encouraged for badge ...)" from the
   section titles.
4. Authors should not leave the placeholder descriptions initially provided with
   this file into the submitted version with their artifact.

While this template is provided for artifact review, you should write your
instructions for someone trying to reuse your artifact in the future (i.e., not
an artifact reviewer).

## Description (Required for all badges)
Replace this with the following:

1. List the paper that the artifact relates to (i.e., paper title, authors,
   year, or even a BibTex cite).
2. A short description of your artifact and how it is relevant to your paper.

------

This repository includes the complete code for the experiments and plot generation for the paper:

Àlex Miranda-Pascual, Felix Morsbach, Javier Parra-Arnau, and Thorsten Strufe. *The Privacy–Utility–Trust Tradeoff in Differential Privacy under Distributed Curators with Probabilistic Parallel Composition*. In: Proceedings of Privacy Enhancing Technologies (PoPETs 2027.2).

This artifact is available at [our GitHub repository](https://github.com/kit-ps/Probabilistic-Parallel-Composition).

The repository is divided into two experiments (each contained into their specific folder): 
- **E1** *Plots of the Privacy Profiles and Comparison with the State of the Art*: This code produces the plots in Section 4 and Appendix B of the paper. Parts of this code are based and/or copied from the [Privacy Accounting for DP-SGD with Batch Samplers repository](https://github.com/google-research/google-research/tree/master/dpsgd_batch_sampler_accounting).
   - Executing `main.py` will generate the plots for Figure 2 and 3 (and Figures 5 to 13 in the appendix).
- **E2** *Evaluation on the Privacy–Utility–Trust Tradeoff*: This code is used to produce all the results and plots for Section 5 and Appendix C of the paper. 

### Security/Privacy Issues and Ethical Concerns (Required for all badges)

Replace this with a description of security or privacy risks that your artifact
may hold for the machine of the person trying to evaluate or reuse your
artifact. This is especially relevant for artifacts that _disable a security
mechanism_, such as a firewall, ASLR, etc., to demonstrate an attack, as well as
to artifacts that _run vulnerable code_, such as exploits, malware samples,
etc., to demonstrate a vulnerability.

User study artifacts that include anonymized transcripts or survey responses
should list the ethical review / IRB process followed to obtain participants'
consent to publishing this anonymized dataset. They may also list how
participants were compensated.


-----

Our code consists of Python scripts that require only standard packages and state-of-the-art packages. We are not aware of any malicious content or risks associated with downloading and using our artifact. Our artifact is unable to collect any information from its users. 

## Basic Requirements (Required for Functional and Reproduced badges)

For both sections below, if you are giving reviewers remote access to special
hardware (e.g., Intel SGX v2.0) or proprietary software (e.g., Matlab R2025a)
for the purpose of the artifact evaluation, do not provide these instructions
here but rather in the corresponding submission field on HotCRP.

### Hardware Requirements (Required for Functional and Reproduced badges)

Replace this with the following:

1. A list of the _minimal hardware requirements_ to execute your artifact. If no
   specific hardware is needed, then state "Can run on a laptop (No special
   hardware requirements)". You may state how a researcher could gain access to
   that hardware, e.g., by buying, renting, or even emulating it.
2. When applying for the "Reproduced" badge, list _the specifications of the
   hardware_ on which the experiments reported in the paper were performed. This
   is especially relevant in cases were results might be influenced by the
   hardware used (e.g., latency, bandwidth, throughput experiments, etc.).
3. If your experiments require significant hardware resources (e.g., more than 8
   CPU cores, more than 16GB RAM) consider providing experiments with reduced
   scale, especially for the "Functional" badge.

---------

I've just copied what i had for USENIX. I guess a few things change

Our experiments do not require any special hardware and can be executed on any modern machine. 
For reference, we ran our experiments on a server equipped with an AMD EPYC 7702P 64-Core Processor.
Experiment **E1** is parallelized with 30 cores.
Experiment **E2** is single-threaded.

### Software Requirements (Required for Functional and Reproduced badges)

Replace this with the software required to run your artifact and its versions,
as follows.

1. List the OS you used to run your artifact, along with its version (e.g.,
   Ubuntu 22.04). If your artifact can only run on a specific OS or a specific
   OS version, list it and explain why here. In general, your artifact reviewers
   will probably have access to a machine with a different OS or different OS
   version than yours; they should still be able to run appropriately packaged
   artifacts.
2. List the OS packages that your artifact requires, along with their versions.
3. Artifact packaging: If you use a container runtime (e.g., Docker) to run the
   artifact, list the container runtime and its version (e.g., Docker 23.0.3).
   If you use VMs, list the hypervisor (e.g., VirtualBox) to run the artifact.
4. List the programming language compiler or interpreter you used to run your
   artifact (e.g., Python 3.13.7). Your Docker image or VM image should have
   this version of the programming languages installed already. Your Dockerfile
   should start from a base image with this programming language version.
5. List packages that your artifact depends on, along with their versions. For
   example, Python-based privacy-preserving machine learning artifacts typically
   require `numpy`, `scipy`, etc. You may point to a file in your artifact with
   this list, such as a `requirements.txt` file. If you rely on proprietary
   software (e.g. Matlab R2025a), list this here and consider providing access
   to reviewers through HotCRP.
6. List any machine learning models required to run your artifact, along with
   their versions. If your model is hosted on a different repository, such as on
   Zenodo, then your artifact should download it automatically (same for
   datasets). If a required ML model is _not_ in your artifact, provide a dummy
   model to demonstrate the functionality of the rest of your artifact.
7. List any datasets required to run your artifact. If any required dataset is
   not in your artifact, you should provide a synthetic dataset that showcases
   the expected data format.

-----

We run our code on Ubuntu 24.04. 

Unfortunately, our experiments require two distinct python environments due to dependencies of the code from related work we integrate. Therefore, we describe in the following how to setup two parallel conda environments, one for **E1-privacy profiles**and one for **E2-utility experiments**.

For our experiments, we work with Conda and its environments. We recommend following their user guide to install Conda (https://docs.conda.io/projects/conda/en/stable/user-guide/index.html}{https://docs.conda.io/projects/conda/en/stable/user-guide/index.html).

For Experiment **E1**, the code is based on Python 3.14.10. The basic packages required to run the code are `matplotlib`, `numpy`, `pandas`, and `scipy`. In addition, the following packages are also required to run the state-of-the-art mechanisms we compare to.
* `absl-py` and `dp_accounting` are necessary to run Chua et al.'s functions [^1] (see [Privacy Accounting for DP-SGD with Batch Samplers repository](https://github.com/google-research/google-research/tree/master/dpsgd_batch_sampler_accounting)). Their full repository is downloaded in the `dpsgd_batch_samples_accounting` folder. 
* Shenfeld and Feldman's functions [^2] are included as the package `random_allocation` (see [Random Allocation for Differential Privacy](https://github.com/moshenfeld/random_allocation/)).
* Feldman and Shenfeld's functions [^3] are included as the package `PLD_accounting` (see [PLD_accounting](https://github.com/moshenfeld/PLD_accounting)).


For Experiment **E2**, to compute the state-of-the-art shuffling mechanisms for Gaussian mechanisms, we use the implementation by Liew et al. [^4] (see [ShuffGauss](https://github.com/spliew/shuffgauss)).
The corresponding `shuffgauss` package requires Python 3.10. We thus create the python environment as:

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
- The Adult database was derived from the US Census Bureau’s 1994–1995 Current Population Survey (CPS) can be downloaded from Becker and Kohavi [^5]. We include this database in the repository.
- The Census database was obtained on July 27, 2000, using the Data Extraction System of the US Bureau of the Census (http://www.census.gov/DES/www/welcome.html) for the Computational Aspects of Statistical Confidentiality (CASC) project, as explained by Brand et al. [^6]. 
- The Texas100X database is originally released by the Texas Department of State Health Services (DSHS). We use the version based on the [EvaluatingDPML repository](https://github.com/bargavj/EvaluatingDPML), which can also be [downloaded already preprocessed](https://drive.google.com/drive/folders/1nDDr8OWRaliIrUZcZ-0I8sEB2WqAXdKZ).

### Estimated Time and Storage Consumption (Required for Functional and Reproduced badges)

Replace the following with estimated values for:

- The overall human and compute times required to run the artifact.
- The overall disk space consumed by the artifact.

This helps reviewers schedule the evaluation in their time plan and others in
general to see if everything is running as intended. This should also be
specified at a finer granularity for each experiment (see below).

If your experiments require long compute times (e.g., more than 2 days) consider
providing experiments with reduced scale, especially for the "Functional" badge.

------------

Running Experiment **E1** takes XXXX compute hours with the default parameters and 30 cores in the parallelization. All plots and CSV files are obtained directly from running the main.py file.

Running Experiment **E2** takes XXXX computes hours... (and human hours).

The artifact size is around XXXXX GB, as it contains the output from one run of each the experiment. Running the experiments again with the default databases and parameters will not require additional disk space.

## Environment (Required for all badges)

In the following, describe how to access your artifact and all related and
necessary data and software components. Afterward, describe how to set up
everything and how to verify that everything is set up correctly.

### Accessibility (Required for all badges)

Replace the following by a description of how to access your artifact via
persistent sources. Valid hosting options are institutional and third-party
digital repositories (e.g., GitHub, Gitlab, BitBucket, Zenodo, Figshare, etc.).
Please do not use personal web pages or cloud storage services like Google
Drive, Dropbox, etc.

Note that once your artifact evaluation is finalized and a badge decision has
been made, artifact chairs will collect a stable and persistent reference to
your artifact to list on the website. For version-controlled repositories (e.g.,
Git repositories), this will be a specific commit-id or tag.

You _should not_ link to a specific commit here at submission time, as changes
will likely happen during the evaluation process to address the reviewers'
feedback, resulting in the link being out-of-date. Instead, you may link to the
latest commit in your branch (e.g. main) as follows:
https://github.com/PoPETS-AEC/example-docker-python-pip/tree/main

-------------

The repository can be accessed at [our GitHub repository](https://github.com/kit-ps/Probabilistic-Parallel-Composition). 


### Set Up the Environment (Required for Functional and Reproduced badges)

Replace the following by a description of how one should set up the environment
for your artifact, including downloading and installing dependencies and the
installation of the artifact itself (i.e., from the very first download or clone
command one should perform). Be as specific as possible here. If possible, use
code segments to simplify the workflow, e.g.,

```bash
git clone https://github.com/PoPETS-AEC/example-docker-python-pip.git
docker build -t example-docker-python-pip:main .
```

Describe the expected results where it makes sense to do so.

--------------

We provide an `environment.yml` file in the main folder of the artifact to easily set up an environment with all the necessary dependencies. After downloading the artifact, one can set up and activate the environment with the following commands:

```bash
conda env create -f environment.yml
conda activate XXXX
```

### Testing the Environment (Required for Functional and Reproduced badges)

Replace the following by a description of the basic functionality tests to check
if the environment is set up correctly. These tests could be unit tests,
training an ML model on very low training data, etc. If these tests succeed, all
required software should be functioning correctly. Use code segments to simplify
the workflow, e.g.,

Launch the Docker container, attach the current working directory (i.e., run
from the root of the cloned git repository) as a volume, set the context to be
that volume, and provide an interactive bash terminal:

```bash
docker run --rm -it -v ${PWD}:/workspaces/example-docker-python-pip \
    -w /workspaces/example-docker-python-pip \
    --entrypoint bash example-docker-python-pip:main
```

Then within the Docker container, run:

```bash
./test.sh
```

Include the expected output.

------

Not sure what to write here? 

## Artifact Evaluation (Required for Functional and Reproduced badges)

This section should include all the steps required to evaluate your artifact's
functionality and validate your paper's key results and claims. Therefore,
highlight your paper's main results and claims in the first subsection. And
describe the experiments that support your claims in the subsection after that.

### Main Results and Claims

List all your paper's results and claims that are supported by your submitted
artifacts.

#### Main Result 1: Plots of the Privacy Profiles and Comparison with the State of the Art

Describe the results in 1 to 3 sentences. Mention what the independent and
dependent variables are; independent variables are the ones on the x-axes of
your figures, whereas the dependent ones are on the y-axes. By varying the
independent variable (e.g., file size) in a given manner (e.g., linearly), we
expect to see trends in the dependent variable (e.g., runtime, communication
overhead) vary in another manner (e.g., exponentially). Refer to the related
sections, figures, and/or tables in your paper and reference the experiments
that support this result/claim. See example below.

----------------

These results correspond to those of Experiment **E1**.

Section 4.3 provides the plots of the privacy profile of the probabilistic parallel composition of Laplace and Gaussian mechanisms according to the importance sampling approximation method described in the section. We provide approximations of the privacy profile $\delta^{\mathcal{U}}_{\mathcal{M}\circ\Pi}(\varepsilon)$ given $\varepsilon$, the number of mechanisms $k$ and the noise parameter, $\sigma_i$ for the composition of Gaussian mechanisms and $b_i$ for composition of Laplace mechanisms. We test both equal noise parameters (i.e., $\sigma_1=\dots=\sigma_k$) and unequal noise parameters (in this case, $\sigma_i=i\sigma$ for a given $\sigma$ for all $i\in[k]$). We select $500\,000$ Monte Carlo samples for our approximation. While we can compute the privacy profile with high precision in most cases, we acknowledge in the paper the limitations from our approximation method: For example, at $k=100$ and $\sigma=1$, the computed privacy profile suffers from a catastrophic failure for $\varepsilon=2$. 

In addition, we compare the case of equal Gaussian mechanisms with the state-of-the-art computations. In particular, we compare our importance sampling method (at $500\,000$ samples with 99\% confidence intervals) and weighted-average upper bound to 
* Chua et al.'s lower bound, and two approximation methods: an alternative importance sampling method and an order statistic method [^1] (at $500\,000$ samples with a 99\% confidence upper interval; the lower bound serving as their lower bound to ther confidence interval),
* Shenfeld and Feldman's upper bound [^2],
* Feldman and Shenfeld's lower and upper bounds [^3].

We plot the values $\delta^{\mathcal{U}}_{\mathcal{M}\circ\Pi}(\varepsilon)$ with respect to $\varepsilon$ for fixed $k$ and $\sigma$. We claim that Chua et al.'s and our approximation method perform closely but, by comparing the confidence intervals, our is more accurate at this task for small $\delta$ values (i.e., $\delta<10^{-4}$) and avoids catastrophic failure more frequently. We also mention that the ower bounds are quite close to $\delta^{\mathcal{U}}_{\mathcal{M}\circ\Pi}$. Our weighted average (upper) bounds are usually looser than the state-of-the-art upper bounds, but are more robust and fail less for the smaller $\delta$ (as seen, for example, in the plots for $k=2$ or $k=1\,000$).  

In addition, we provide plots of the necessary $\sigma$ to obtain desired $\varepsilon$ and $\delta$ for varying $k$. This requires inverting the state-of-the-art and our computations, which we do with the same inverse search function (we note that the original authors do not provide an explicit inversion in this sense). Our claims and results follow analogously: Examining the shaded areas (the inversion of the previous confidence intervals) shows that the inverse search for our approximation method is more robust than state-of-the-art approaches. In particular, it has a more concentrated shaded area— barely visible in some cases— and a more stable curve. However, it can overestimate the necessary $\sigma$ for larger $k$ and $\delta$ values due to the inaccuracy inherited from the approximation. Our weighted-average curve remains constant due to the expression of the weighted-average bound for equal mechanisms, showing a more significant overestimation than the alternative upper bounds. However, it remains robust when these bounds fail to compute (as seen in the plots).  

In our work, we also mention that Chua et al.'s approximation have a faster clock-wall runtime than ours. To remove any bias runtime could have, we also test the scenario where we increase the number of iterations of Chua et al.'s approaches so that their runtime is above ours. We claim that the analogous results hold as confirmed by the "equal-runtime" plots.

#### Main Result 2: Evaluation on the Privacy–Utility–Trust Tradeoff

Our paper claims that when varying the file size linearly, the runtime also
increases linearly. This claim is reproducible by executing our
[Experiment 2](#experiment-2-example-name). In this experiment, we change the
file size linearly, from 2KB to 24KB, at intervals of 2KB each, and we show that
the runtime also increases linearly, reaching at most 1ms. We report these
results in "Figure 1a" and "Table 3" (Column 3 or Row 2) of our paper.


---------

These results correspond to those of Experiment **E2**.

In Section 5, we include our main experiment that shows the effect of the probabilistic paralell composition of Gaussian and Laplace mechanisms on the privacy--utility--trust tradeoff, for both unbounded and bounded DP variants. For this, we compute the error of the query function (utility) with respect to $k$ (trust, which we operationalize as the expected maximum portion of records seen by a single entity) for fixed privacy parameters $\varepsilon$ and $\delta$ (privacy, as in satisfying $(\varepsilon,\delta)$-DP). We test different databases and both count and sum queries. We compare our approach to the central ($k=1$) and shuffle model ($k=n$, only for bounded DP), and to the parallel composition as the current alternative in the state of the art. In some additional plots, we also compare to the state-of-the-art upper and lower bounds. We also evaluate our approach for both equal and unequal noise parameters. 

Since we expect that the error of probabilistic paralell composition to increase with respect to the central model, we are mainly interested on how much does it increases by. We claim that the error values of our tight approximation of the probabilistic parallel composition to remain close to the error values provided by the central model, specifically, we state the there is an error increase of around $1$ miscount from the central to the probabilistic parallel composition in databases of around one-million records (such as the `Texas-100X` database we test). These results are confirmed by our plots.

In addition, our further claim in the paper are directly verified from the results and plots. In particular, we claim that in the bounded case, probabilistic parallel composition (with the weighted average bound) performs better than shuffling at lower $k$. While probabilistic parallel composition at $k=n$ is theoretically equivalent to shuffling, the bounds on the privacy parameters given by our weighted average are larger than those of shuffling, incurring extra error. Also for the bounded case, we claim that our bound circumvents the "times-two" factor present in parallel composition, providing thus less error. Both these claims are verified in our plots. 

Furthermore, we also claim that the unequal noise parameters generally entails more error than the equal noise parameters counterpart, as verified by our plots.

Overall, these results hold across all our databases and query types. 

### Experiments
List each experiment to execute to reproduce your results. Describe:
 - How to execute it in detailed steps.
 - What the expected result is.
 - How long it takes to execute in human and compute times (approximately).
 - How much space it consumes on disk (approximately) (omit if <10GB).
 - Which claim and results does it support, and how.

#### Experiment 1: Plots of the Privacy Profiles and Comparison with the State of the Art
- Time: replace with estimate in human-minutes/hours + compute-minutes/hours.
- Storage: replace with estimate for disk space used (omit if <10GB).

Provide a short explanation of the experiment and expected results. Describe
thoroughly the steps to perform the experiment and to collect and organize the
results as expected from your paper (see example below). Use code segments to
simplify the workflow, as follows

```bash
python3 experiment_1.py
```

-----------
- Time: ?????.

The code that generates all plots can be run using the command:
```
python main.py
```

Results are divided into three folders:
* `Plots/PPC` includes all plots of the privacy profile of the probabilistic parallel composition of Laplace and Gaussian mechanisms.
* `Plots/Comparison` includes the CSV file and all plots of the comparison of our aproximation method to compute the privacy profile with the state of the art approaches.
* `Plots/Inverse` includes the CSV file and all plots of the necessary $\sigma$ to obtain $(\varepsilon,\delta)$-DP with respect to $k$ of state-of-the-art and our approaches.

In addition, the `Comparison` and `Inverse` folders include the `time_comparison.txt`, which list the runtimes of each method for each parameters, and `warningSF.txt` that includes the warning messages of Shenfeld and Feldman's upper bound (see Appendix B).

The plots show the advantages and limitations of using our approaches and how they compare with the state of the art, following our results in [Main Result 1](#Main-Result-1-Plots-of-the-Privacy-Profiles-and-Comparison-with-the-State-of-the-Art).

In addition, the number of samples used number for the importance sampling and order statistics methods (default: `500_000`) can be changed with the command:
```
python main.py --MC_samples 500000
```

Furthermore, the variant that increases the compute time of Chua et al.'s approximation method so it surpasses ours can be ran with the following command:
```
python main.py --folder-name PlotsEqualTime --increase-time-chua True
```

Plots and CSV files will then be placed in the folder `PlotsEqualTime`, whose name can be changed in the previous command.

#### Experiment 2: Evaluation on the Privacy–Utility–Trust Tradeoff
- Time: ?????

The code is split into multiple stages, where each later stage takes as input the output of the previous stage.
- The first stage precomputes the privacy parameters required for the later stages and actual experiments. 
    - The `find_optimal_sd_*.py` scripts calculate noise parameter artifacts (in `precompute/`) for the tight Gaussian cases (PPC-Tight). 
    - The `post_process_sds_search.ipynb` notebook further processes these artifacts and outputs the privacy parameters for our experiments as `optimal_sds_*.csv` files. 
    - Please note that calculating the artifacts across all $k$, databases, and privacy levels can take a significant amount of time. Therefore, we provide the precomputed values we used in our experiment as the `optimal_sds_*.csv` files. Further, by default we limit each script to a small subset of $k$ values and one privacy level (see, e.g., line 16–17 in `find_optimal_sd_equal_general.py`). This way, the script can be run for verification, without requiring excessive compute resources.
    - The `precompute_shuffle_dp.py` script precomputes the noise parameters for the shuffling comparison and outputs them as `optimal_sds_shuffling.csv`.
    - In total, this first stage produces all required `optimal_sds_*.csv` files required for the next stage.
- The calculation of the (protected) queries are done with the `calc_results_<dataset>.ipynb` notebooks. 
    - There is one notebook for each dataset and each notebook calculates our main experiment results, the comparison to shuffling, large $k$ values (i.e., $k\geq1000$), and the comparison to the state of the art (Figure . Each notebook produces multiple result files in `results/`.
    - By default, we configured each `calc_results_*.ipynb` notebook to only compute 5 repetitions to verify the code. However, this will make the results naturally noisy. For the precomputed results in the repository, we ran 100 repetitions. Reproducing these results will take multiple hours, as especially the large K experiments with the large datasets take a significant amount of time to compute. 
    - Thus, we also provide the results we used in our production run and as input for the plots in the paper as `results/*.csv`. 
- The `plots_*.ipynb` notebook reads in these result files from the previous stage and produces all figures from Section 5 (and the appendix) and saves them also as *pdf* to `/fig`. The notebook has to be configured by selecting a dataset, privacy level, and query type in the second cell. We also provide each figure from our paper/experiment in `/fig` for your convenience.

##### Execution

For calculating the noise parameters for the PPC-Tight curves, run the following command with the corresponding `<version>`:
```bash
python find_optimal_sd_<version>.py
```
By default, we limit each script to a small subset of $k$ values and one privacy level (see e.g. line 16-17 in `find_optimal_sd_equal_general.py`). This way, the script can be run for verification, without requiring excessive compute resources. However, these scripts are still expected to take multiple hours to complete, even for small subsets of $k$. 

For calculating the shuffle noise parameters:
```bash
python precompute_shuffle_dp.py --dataset-sizes 48842 --input-csv optimal_sds_equal_adult.csv --output-csv optimal_sds_shuffling.csv
python precompute_shuffle_dp.py --dataset-sizes 925128 --input-csv optimal_sds_equal_texas.csv --output-csv optimal_sds_shuffling.csv
python precompute_shuffle_dp.py --dataset-sizes 1080 --input-csv optimal_sds_equal_census.csv --output-csv optimal_sds_shuffling.csv
```

For all other notebooks, start a jupyter server with `jupyter notebook` and visit the link displayed. Afterwards they can be executed as common notebooks (or run via papermill in the terminal).

## Limitations (Required for Functional and Reproduced badges)

Describe which steps, experiments, results, graphs, tables, etc. are _not
reproducible_ with the provided artifact. Explain why this is not
included/possible and argue why the artifact should _still_ be evaluated for the
respective badges.

-------

All plots and results of our paper are reproducible with our artifact. 

## Notes on Reusability (Encouraged for all badges)

First, this section might not apply to your artifacts. Describe how your
artifact can be used beyond your research paper, e.g., as a general framework.
The overall goal of artifact evaluation is not only to reproduce and verify your
research but also to help other researchers to re-use and extend your artifacts.
Discuss how your artifacts can be adapted to other settings, e.g., more input
dimensions, other datasets, and other behavior, through replacing individual
modules and functionality or running more iterations of a specific module.

-----

Experiments **E1** and **E2** can be run with different $\varepsilon$, $\delta$, $k$, and $\sigma_i$ distribution by modifying the source code. In addition, Experiment **E2** can also be run with different databases and query functions, as long as these have a logical division into $k$ parts.
However, please note that adapting **E2** to different parameters will require a substantial amount of precomputing.

Performing the experiment for mechanisms other than the Laplace and Gaussian requires adapting the code, and in particular, requires searching expressions on their privacy profiles, which can change significantly between mechanisms. 

## References

[^1]: L. Chua et al., “Balls-and-Bins sampling for DP-SGD,” in Proceedings of The 28th International Conference on Artificial Intelligence and Statistics, PMLR, Apr. 2025, pp. 946–954. Accessed: Apr. 14, 2026. [Online]. Available: https://proceedings.mlr.press/v258/chua25a.html
[^2]: M. Shenfeld and V. Feldman, “Privacy amplification by random allocation,” in Advances in Neural Information Processing Systems, Curran Associates, Inc., 2025, pp. 96188–96230. doi: 10.52202/085713-3215.
[^3]: V. Feldman and M. Shenfeld, “Efficient privacy loss accounting for subsampling and random allocation,” Jul. 06, 2026, arXiv: arXiv:2602.17284. doi: 10.48550/arXiv.2602.17284.
[^4]: S. P. Liew, S. Hasegawa, and T. Takahashi, “Privacy amplification via shuffled check-ins,” Jul. 04, 2023, arXiv: arXiv:2206.03151. doi: 10.48550/arXiv.2206.03151.
[^5]: B. Becker and R. Kohavi, “Adult”. UCI Machine Learning Repository, 1996. doi: 10.24432/C5XW20.
[^6]: R. Brand, J. Domingo-Ferrer, and J. M. Mateo-Sanz,  “Reference data sets to test and compare SDC methods for protection of numerical microdata”, Tech. Rep. European project IST-2000-25069 CASC, Apr. 2002. [Online]. Available: https://research.cbs.nl/casc/CASCrefmicrodata.pdf
