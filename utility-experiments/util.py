import re

import numpy
import numpy as np
import pandas
import pandas as pd

import gaussian_dp
import gaussian_dp as gdp
import laplace_dp
import laplace_dp as dp

import shuffle_dp as sdp


def make_weights_perfect(dataset_size: int, weights):
    counts = np.floor(weights * dataset_size).astype(int)
    remainder = dataset_size - counts.sum()
    if remainder > 0:
        # get the indices in the partitions that have the largest amount of probability left unassigned
        frac_order = np.argsort(-(weights * dataset_size - counts))
        counts[frac_order[:remainder]] += 1

    post_weights = counts / dataset_size
    post_counts = (post_weights * dataset_size).astype(int)
    remainder = dataset_size - post_counts.sum()
    return post_weights, post_counts, remainder

def sample_perfect_weights(dataset_size: int, partition_count=6, limit=1000):

    for i in range(limit):

        weights = np.sort(np.random.dirichlet(np.ones(partition_count)))[::-1]

        post_weights, post_counts, remainder = make_weights_perfect(dataset_size, weights)
        if remainder > 0:
            continue

        # Check whether all partitions will have elments
        if sum(post_counts > 0) == partition_count:
            #update weights to make perfect partitions
            return post_weights

    raise ValueError(f"No suitable weights found for {partition_count} after {limit} attempts, maybe the dataset size is too small?")


def one_diff_count_exp(df, k, eps, noise_weights, optimal_sd, target_delta):
    # Calc plain results
    orig_res = df[[col for col in df.columns if col.startswith('query')]].sum().to_frame().T
    orig_swor_res = df.groupby('swor_assignments', observed=False)[[col for col in df.columns if col.startswith('query')]].sum()
    orig_poisson_res = df.groupby('poisson_assignments', observed=False)[[col for col in df.columns if col.startswith('query')]].sum()
    orig_det_partition_res = df.groupby("det_partition_{}".format(k), observed=False)[
        [col for col in df.columns if col.startswith('query')]].sum()

    equal_importance = [1 / k] * k
    epsilon_weights = [1 / i for i in noise_weights]

    results = pd.DataFrame({
        'true_result': orig_res.T[0],
    })
    results = results.T
    results['rep'] = -1
    results.index.name = 'mechanism'
    results = results.reset_index()

    mechanism_results_dict = {}

    ## LAPLACE
    if True:
        ### Central
        laplace_central_res = orig_res.T + np.random.laplace(0, 1 / eps)

        ### Prop Parallel
        wa_partition_eps_values = eps * (np.array(epsilon_weights) * (1 / (epsilon_weights[-1])))
        laplace_dist_prob_parallel_unbounded_wa_noise = np.random.laplace(0, [1 / e for e in wa_partition_eps_values])
        laplace_dist_prob_parallel_unbounded_wa_res = orig_poisson_res.T + laplace_dist_prob_parallel_unbounded_wa_noise
        laplace_dist_prob_parallel_unbounded_wa_res = laplace_dist_prob_parallel_unbounded_wa_res.T.sum()

        laplace_dist_prob_parallel_bounded_wa_noise = np.random.laplace(0, [1 / e for e in wa_partition_eps_values])
        laplace_dist_prob_parallel_bounded_wa_res = orig_swor_res.T + laplace_dist_prob_parallel_bounded_wa_noise
        laplace_dist_prob_parallel_bounded_wa_res = laplace_dist_prob_parallel_bounded_wa_res.T.sum()

        laplace_dist_prob_parallel_unbounded_rescale_noise = np.random.laplace(0, [1 / eps] * k)
        laplace_dist_prob_parallel_unbounded_rescale_res = orig_poisson_res.T + laplace_dist_prob_parallel_unbounded_rescale_noise
        laplace_dist_prob_parallel_unbounded_rescale_res = laplace_dist_prob_parallel_unbounded_rescale_res.T.sum()

        laplace_dist_prob_parallel_bounded_rescale_noise = np.random.laplace(0, [1 / eps] * k)
        laplace_dist_prob_parallel_bounded_rescale_res = orig_swor_res.T + laplace_dist_prob_parallel_bounded_rescale_noise
        laplace_dist_prob_parallel_bounded_rescale_res = laplace_dist_prob_parallel_bounded_rescale_res.T.sum()


        tight_partition_eps_values = dp.calculate_eps_probparallel_inverse(weights_partition=equal_importance,
                                                                           epsilon_weights=epsilon_weights,
                                                                           target_epsilon=eps)
        laplace_dist_prob_parallel_unbounded_tight_noise = np.random.laplace(0, [1 / e for e in tight_partition_eps_values])
        laplace_dist_prob_parallel_unbounded_tight_res = orig_poisson_res.T + laplace_dist_prob_parallel_unbounded_tight_noise
        laplace_dist_prob_parallel_unbounded_tight_res = laplace_dist_prob_parallel_unbounded_tight_res.T.sum()

        ### Parallel
        laplace_dist_parallel_unbounded_rescale_noise = np.random.laplace(0, [1 / eps] * k)
        laplace_dist_parallel_unbounded_rescale_res = orig_det_partition_res.T + laplace_dist_parallel_unbounded_rescale_noise
        laplace_dist_parallel_unbounded_rescale_res = laplace_dist_parallel_unbounded_rescale_res.T.sum()

        laplace_dist_parallel_bounded_rescale_noise = np.random.laplace(0, [1 / (eps / 2)] * k)
        laplace_dist_parallel_bounded_rescale_res = orig_det_partition_res.T + laplace_dist_parallel_bounded_rescale_noise
        laplace_dist_parallel_bounded_rescale_res = laplace_dist_parallel_bounded_rescale_res.T.sum()

        # take from notebook
        laplace_dist_parallel_bounded_naive_eps_values = eps * (np.array(epsilon_weights) * (1 / (epsilon_weights[-1] + epsilon_weights[-2])))
        laplace_dist_parallel_bounded_naive_noise = np.random.laplace(0, [1 / e for e in laplace_dist_parallel_bounded_naive_eps_values])
        laplace_dist_parallel_bounded_naive_res = orig_det_partition_res.T + laplace_dist_parallel_bounded_naive_noise
        laplace_dist_parallel_bounded_naive_res = laplace_dist_parallel_bounded_naive_res.T.sum()
        assert (laplace_dist_parallel_bounded_naive_eps_values[-1] + laplace_dist_parallel_bounded_naive_eps_values[-2] - eps < 0.001)

        laplace_dist_parallel_unbounded_naive_eps_values = eps * (np.array(epsilon_weights) * (1 / epsilon_weights[-1]))
        laplace_dist_parallel_unbounded_naive_noise = np.random.laplace(0, [1 / e for e in laplace_dist_parallel_unbounded_naive_eps_values])
        laplace_dist_parallel_unbounded_naive_res = orig_det_partition_res.T + laplace_dist_parallel_unbounded_naive_noise
        laplace_dist_parallel_unbounded_naive_res = laplace_dist_parallel_unbounded_naive_res.T.sum()

        mechanism_results_dict['laplace_central'] = laplace_central_res[0]
        mechanism_results_dict['laplace_dist_prob_parallel_unbounded_wa'] = laplace_dist_prob_parallel_unbounded_wa_res
        mechanism_results_dict['laplace_dist_prob_parallel_bounded_wa'] = laplace_dist_prob_parallel_bounded_wa_res
        mechanism_results_dict['laplace_dist_prob_parallel_unbounded_rescale'] = laplace_dist_prob_parallel_unbounded_rescale_res
        mechanism_results_dict['laplace_dist_prob_parallel_bounded_rescale'] = laplace_dist_prob_parallel_bounded_rescale_res
        mechanism_results_dict['laplace_dist_prob_parallel_unbounded_tight'] = laplace_dist_prob_parallel_unbounded_tight_res


        mechanism_results_dict['laplace_dist_parallel_unbounded_rescale'] = laplace_dist_parallel_unbounded_rescale_res
        mechanism_results_dict['laplace_dist_parallel_bounded_rescale'] = laplace_dist_parallel_bounded_rescale_res
        mechanism_results_dict['laplace_dist_parallel_unbounded_naive'] = laplace_dist_parallel_unbounded_naive_res
        mechanism_results_dict['laplace_dist_parallel_bounded_naive'] = laplace_dist_parallel_bounded_naive_res

    # Gaussian Distributed
    if True:
        gaussian_central_noise = np.random.normal(0, gdp.sd_Gaussian(target_delta, epsilon=eps, sensitivity=1))
        gaussian_central_res = orig_res.T + gaussian_central_noise
        gaussian_central_res = gaussian_central_res.T.sum()

        # Prob Parallel
        ## tight
        gaussian_dist_prob_parallel_unbounded_tight_sd, delta = optimal_sd, target_delta
        gaussian_dist_prob_parallel_unbounded_tight_sds = [gaussian_dist_prob_parallel_unbounded_tight_sd * i for i in noise_weights]
        gaussian_dist_prob_parallel_unbounded_tight_noise = np.random.normal(0, gaussian_dist_prob_parallel_unbounded_tight_sds)
        gaussian_dist_prob_parallel_unbounded_tight_res = orig_poisson_res.T + gaussian_dist_prob_parallel_unbounded_tight_noise
        gaussian_dist_prob_parallel_unbounded_tight_res = gaussian_dist_prob_parallel_unbounded_tight_res.T.sum()

        # Prob Parallel
        ## weighted average
        gaussian_dist_prob_parallel_unbounded_wa_sd = gdp.sd_Gaussian_weighted_average(target_delta, eps, equal_importance, weights_noise=noise_weights)
        gaussian_dist_prob_parallel_unbounded_wa_sds = [gaussian_dist_prob_parallel_unbounded_wa_sd * i for i in noise_weights]
        gaussian_dist_prob_parallel_unbounded_wa_noise = np.random.normal(0, gaussian_dist_prob_parallel_unbounded_wa_sds)
        gaussian_dist_prob_parallel_unbounded_wa_res = orig_poisson_res.T + gaussian_dist_prob_parallel_unbounded_wa_noise
        gaussian_dist_prob_parallel_unbounded_wa_res = gaussian_dist_prob_parallel_unbounded_wa_res.T.sum()

        gaussian_dist_prob_parallel_bounded_wa_sd = gdp.sd_Gaussian_weighted_average(target_delta, eps, equal_importance, weights_noise=noise_weights)
        gaussian_dist_prob_parallel_bounded_wa_sds = [gaussian_dist_prob_parallel_bounded_wa_sd * i for i in noise_weights]
        gaussian_dist_prob_parallel_bounded_wa_noise = np.random.normal(0, gaussian_dist_prob_parallel_bounded_wa_sds)
        gaussian_dist_prob_parallel_bounded_wa_res = orig_swor_res.T + gaussian_dist_prob_parallel_bounded_wa_noise
        gaussian_dist_prob_parallel_bounded_wa_res = gaussian_dist_prob_parallel_bounded_wa_res.T.sum()

        # Parallel
        ## Optimal
        gaussian_dist_parallel_unbounded_rescale_sd = gdp.sd_Gaussian(target_delta, epsilon=eps, sensitivity=1) / min(noise_weights)
        gaussian_dist_parallel_unbounded_rescale_sds = [gaussian_dist_parallel_unbounded_rescale_sd * min(noise_weights)] * k  # CARE not weighted, but true value! even though its dist, parallel is still using the max!
        gaussian_dist_parallel_unbounded_rescale_noise = np.random.normal(0, gaussian_dist_parallel_unbounded_rescale_sds)
        gaussian_dist_parallel_unbounded_rescale_res = orig_det_partition_res.T + gaussian_dist_parallel_unbounded_rescale_noise
        gaussian_dist_parallel_unbounded_rescale_res = gaussian_dist_parallel_unbounded_rescale_res.T.sum()

        gaussian_dist_parallel_bounded_rescale_sd = gdp.sd_Gaussian_parallel_bounded(target_delta, target_eps=eps, weights_noise=noise_weights)
        gaussian_dist_parallel_bounded_rescale_sds = [gaussian_dist_parallel_bounded_rescale_sd * np.sqrt(2/sum(sorted([1/((weight)**2) for weight in noise_weights], reverse=True)[:2]))] * k  # CARE not weighted, but true value! even though its dist, parallel is still usingthe max!
        gaussian_dist_parallel_bounded_rescale_noise = np.random.normal(0, gaussian_dist_parallel_bounded_rescale_sds)
        gaussian_dist_parallel_bounded_rescale_res = orig_det_partition_res.T + gaussian_dist_parallel_bounded_rescale_noise
        gaussian_dist_parallel_bounded_rescale_res = gaussian_dist_parallel_bounded_rescale_res.T.sum()

        ## naive
        gaussian_dist_parallel_bounded_naive_sd = gdp.sd_Gaussian_parallel_bounded(target_delta, target_eps=eps, weights_noise=noise_weights)
        gaussian_dist_parallel_bounded_naive_sds = [gaussian_dist_parallel_bounded_naive_sd * i for i in noise_weights]
        gaussian_dist_parallel_bounded_naive_noise = np.random.normal(0, gaussian_dist_parallel_bounded_naive_sds)
        gaussian_dist_parallel_bounded_naive_res = orig_det_partition_res.T + gaussian_dist_parallel_bounded_naive_noise
        gaussian_dist_parallel_bounded_naive_res = gaussian_dist_parallel_bounded_naive_res.T.sum()

        gaussian_dist_parallel_unbounded_naive_sd = gdp.sd_Gaussian(target_delta, epsilon=eps, sensitivity=1) / min(noise_weights)
        gaussian_dist_parallel_unbounded_naive_sds = np.array([gaussian_dist_parallel_unbounded_naive_sd * i for i in noise_weights])
        gaussian_dist_parallel_unbounded_naive_noise = np.random.normal(0, gaussian_dist_parallel_unbounded_naive_sds)
        gaussian_dist_parallel_unbounded_naive_res = orig_det_partition_res.T + gaussian_dist_parallel_unbounded_naive_noise
        gaussian_dist_parallel_unbounded_naive_res = gaussian_dist_parallel_unbounded_naive_res.T.sum()

        mechanism_results_dict['gaussian_central'] = gaussian_central_res
        mechanism_results_dict['gaussian_dist_prob_parallel_unbounded_tight'] = gaussian_dist_prob_parallel_unbounded_tight_res
        mechanism_results_dict['gaussian_dist_prob_parallel_unbounded_wa'] = gaussian_dist_prob_parallel_unbounded_wa_res
        mechanism_results_dict['gaussian_dist_prob_parallel_bounded_wa'] = gaussian_dist_prob_parallel_bounded_wa_res

        mechanism_results_dict['gaussian_dist_parallel_unbounded_rescale'] = gaussian_dist_parallel_unbounded_rescale_res
        mechanism_results_dict['gaussian_dist_parallel_bounded_rescale'] = gaussian_dist_parallel_bounded_rescale_res
        mechanism_results_dict['gaussian_dist_parallel_bounded_naive'] = gaussian_dist_parallel_bounded_naive_res
        mechanism_results_dict['gaussian_dist_parallel_unbounded_naive'] = gaussian_dist_parallel_unbounded_naive_res

    new_results = pd.DataFrame(mechanism_results_dict)
    tmp = new_results.T
    tmp.index.name = 'mechanism'
    tmp = tmp.reset_index()
    results = pd.concat([results, tmp], ignore_index=True)

    results = results.groupby('mechanism').mean()
    results = results.drop(columns='rep')
    err = results - results.loc['true_result']

    err = err.T.drop(columns='true_result').abs().mean()
    err.name = "error"
    err = err.to_frame()
    err['k'] = k
    err['eps'] = eps

    t1 = "w"
    for w in noise_weights:
        t1 = t1 + "_" + str(w)[2:6]
    err['mechanism_importance'] = t1

    err = err.reset_index()

    return err


def one_equal_count_exp(df, k, eps, optimal_sd, target_delta, shuffle_sigma):
    # Calc plain results
    orig_res = df[[col for col in df.columns if col.startswith('query')]].sum().to_frame().T
    orig_swor_res = df.groupby('swor_assignments', observed=False)[[col for col in df.columns if col.startswith('query')]].sum()
    orig_poisson_res = df.groupby('poisson_assignments', observed=False)[[col for col in df.columns if col.startswith('query')]].sum()
    orig_det_partition_res = df.groupby("det_partition_{}".format(k), observed=False)[
        [col for col in df.columns if col.startswith('query')]].sum()
    shuffle_res = df.groupby(df.index)[[col for col in df.columns if col.startswith('query')]].sum()

    equal_partitions = [1 / k] * k

    results = pd.DataFrame({
        'true_result': orig_res.T[0],
    })
    results = results.T
    results['rep'] = -1
    results.index.name = 'mechanism'
    results = results.reset_index()

    mechanism_results_dict = {}

    equal_importance = [1 / k] * k
    epsilon_weights = equal_importance

       ### Central
    laplace_central_res = orig_res.T + np.random.laplace(0, 1 / eps)
    mechanism_results_dict['laplace_central'] = laplace_central_res[0]

    ### Prop Parallel
    wa_partition_eps_values = eps * (np.array(epsilon_weights) * (1 / (epsilon_weights[-1])))
    if not np.isnan(optimal_sd):
        laplace_equal_prob_parallel_unbounded_wa_noise = np.random.laplace(0, [1 / e for e in wa_partition_eps_values])
        laplace_equal_prob_parallel_unbounded_wa_res = orig_poisson_res.T + laplace_equal_prob_parallel_unbounded_wa_noise
        laplace_equal_prob_parallel_unbounded_wa_res = laplace_equal_prob_parallel_unbounded_wa_res.T.sum()
        mechanism_results_dict['laplace_equal_prob_parallel_unbounded_wa'] = laplace_equal_prob_parallel_unbounded_wa_res

    laplace_equal_prob_parallel_bounded_wa_noise = np.random.laplace(0, [1 / e for e in wa_partition_eps_values])
    laplace_equal_prob_parallel_bounded_wa_res = orig_swor_res.T + laplace_equal_prob_parallel_bounded_wa_noise
    laplace_equal_prob_parallel_bounded_wa_res = laplace_equal_prob_parallel_bounded_wa_res.T.sum()
    mechanism_results_dict['laplace_equal_prob_parallel_bounded_wa'] = laplace_equal_prob_parallel_bounded_wa_res

    if not np.isnan(optimal_sd):
        laplace_equal_prob_parallel_unbounded_rescale_noise = np.random.laplace(0, [1 / eps] * k)
        laplace_equal_prob_parallel_unbounded_rescale_res = orig_poisson_res.T + laplace_equal_prob_parallel_unbounded_rescale_noise
        laplace_equal_prob_parallel_unbounded_rescale_res = laplace_equal_prob_parallel_unbounded_rescale_res.T.sum()
        mechanism_results_dict['laplace_equal_prob_parallel_unbounded_rescale'] = laplace_equal_prob_parallel_unbounded_rescale_res

    laplace_equal_prob_parallel_bounded_rescale_noise = np.random.laplace(0, [1 / eps] * k)
    laplace_equal_prob_parallel_bounded_rescale_res = orig_swor_res.T + laplace_equal_prob_parallel_bounded_rescale_noise
    laplace_equal_prob_parallel_bounded_rescale_res = laplace_equal_prob_parallel_bounded_rescale_res.T.sum()
    mechanism_results_dict['laplace_equal_prob_parallel_bounded_rescale'] = laplace_equal_prob_parallel_bounded_rescale_res

    if not np.isnan(optimal_sd):
        tight_partition_eps_values = dp.calculate_eps_probparallel_inverse(weights_partition=equal_importance,
                                                                           epsilon_weights=epsilon_weights,
                                                                           target_epsilon=eps)
        laplace_equal_prob_parallel_unbounded_tight_noise = np.random.laplace(0, [1 / e for e in tight_partition_eps_values])
        laplace_equal_prob_parallel_unbounded_tight_res = orig_poisson_res.T + laplace_equal_prob_parallel_unbounded_tight_noise
        laplace_equal_prob_parallel_unbounded_tight_res = laplace_equal_prob_parallel_unbounded_tight_res.T.sum()
        mechanism_results_dict['laplace_equal_prob_parallel_unbounded_tight'] = laplace_equal_prob_parallel_unbounded_tight_res


    ### Parallel
    if not np.isnan(optimal_sd):
        laplace_equal_parallel_unbounded_rescale_noise = np.random.laplace(0, [1 / eps] * k)
        laplace_equal_parallel_unbounded_rescale_res = orig_det_partition_res.T + laplace_equal_parallel_unbounded_rescale_noise
        laplace_equal_parallel_unbounded_rescale_res = laplace_equal_parallel_unbounded_rescale_res.T.sum()
        mechanism_results_dict['laplace_equal_parallel_unbounded_rescale'] = laplace_equal_parallel_unbounded_rescale_res

    laplace_equal_parallel_bounded_rescale_noise = np.random.laplace(0, [1 / (eps / 2)] * k)
    laplace_equal_parallel_bounded_rescale_res = orig_det_partition_res.T + laplace_equal_parallel_bounded_rescale_noise
    laplace_equal_parallel_bounded_rescale_res = laplace_equal_parallel_bounded_rescale_res.T.sum()
    mechanism_results_dict['laplace_equal_parallel_bounded_rescale'] = laplace_equal_parallel_bounded_rescale_res

    # take from notebook
    laplace_equal_parallel_bounded_naive_eps_values = eps * (np.array(equal_importance) * (1 / (equal_importance[-1] + equal_importance[-2])))
    laplace_equal_parallel_bounded_naive_noise = np.random.laplace(0, [1 / e for e in laplace_equal_parallel_bounded_naive_eps_values])
    laplace_equal_parallel_bounded_naive_res = orig_det_partition_res.T + laplace_equal_parallel_bounded_naive_noise
    laplace_equal_parallel_bounded_naive_res = laplace_equal_parallel_bounded_naive_res.T.sum()
    assert (laplace_equal_parallel_bounded_naive_eps_values[-1] + laplace_equal_parallel_bounded_naive_eps_values[-2] - eps < 0.001)
    mechanism_results_dict['laplace_equal_parallel_bounded_naive'] = laplace_equal_parallel_bounded_naive_res

    if not np.isnan(optimal_sd):
        laplace_equal_parallel_unbounded_naive_eps_values = eps * (np.array(equal_importance) * (1 / equal_importance[-1]))
        laplace_equal_parallel_unbounded_naive_noise = np.random.laplace(0, [1 / e for e in laplace_equal_parallel_unbounded_naive_eps_values])
        laplace_equal_parallel_unbounded_naive_res = orig_det_partition_res.T + laplace_equal_parallel_unbounded_naive_noise
        laplace_equal_parallel_unbounded_naive_res = laplace_equal_parallel_unbounded_naive_res.T.sum()
        mechanism_results_dict['laplace_equal_parallel_unbounded_naive'] = laplace_equal_parallel_unbounded_naive_res

        laplace_shuffle_noise = np.random.laplace(0, [1 / eps] * len(df))
        laplace_shuffle_res = shuffle_res.T + laplace_shuffle_noise
        laplace_shuffle_res = laplace_shuffle_res.T.sum()
        mechanism_results_dict['laplace_shuffle'] = laplace_shuffle_res


    gaussian_equal_prob_parallel_unbounded_tight_sd, delta = optimal_sd, target_delta

    # Central
    gaussian_central_sd = gdp.sd_Gaussian(delta, epsilon=eps, sensitivity=1)
    gaussian_central_noise = np.random.normal(0, gaussian_central_sd)
    gaussian_central_res = orig_res.T + gaussian_central_noise
    gaussian_central_res = gaussian_central_res.T.sum()
    mechanism_results_dict['gaussian_central'] = gaussian_central_res

    # Prob Parallel
    ## tight
    if not np.isnan(optimal_sd):
        gaussian_equal_prob_parallel_unbounded_tight_sds = [gaussian_equal_prob_parallel_unbounded_tight_sd * i for i in equal_importance]
        gaussian_equal_prob_parallel_unbounded_tight_noise = np.random.normal(0, gaussian_equal_prob_parallel_unbounded_tight_sds)
        gaussian_equal_prob_parallel_unbounded_tight_res = orig_poisson_res.T + gaussian_equal_prob_parallel_unbounded_tight_noise
        gaussian_equal_prob_parallel_unbounded_tight_res = gaussian_equal_prob_parallel_unbounded_tight_res.T.sum()
        mechanism_results_dict['gaussian_equal_prob_parallel_unbounded_tight'] = gaussian_equal_prob_parallel_unbounded_tight_res

    # Prob Parallel
    ## weighted average
    if not np.isnan(optimal_sd):
        gaussian_equal_prob_parallel_unbounded_wa_sd = gdp.sd_Gaussian_weighted_average(delta, eps, equal_partitions, weights_noise=equal_importance)
        gaussian_equal_prob_parallel_unbounded_wa_sds = [gaussian_equal_prob_parallel_unbounded_wa_sd * i for i in equal_importance]
        gaussian_equal_prob_parallel_unbounded_wa_noise = np.random.normal(0, gaussian_equal_prob_parallel_unbounded_wa_sds)
        gaussian_equal_prob_parallel_unbounded_wa_res = orig_poisson_res.T + gaussian_equal_prob_parallel_unbounded_wa_noise
        gaussian_equal_prob_parallel_unbounded_wa_res = gaussian_equal_prob_parallel_unbounded_wa_res.T.sum()
        mechanism_results_dict['gaussian_equal_prob_parallel_unbounded_wa'] = gaussian_equal_prob_parallel_unbounded_wa_res

    gaussian_equal_prob_parallel_bounded_wa_sd = gdp.sd_Gaussian_weighted_average(delta, eps, equal_partitions, weights_noise=equal_importance)
    gaussian_equal_prob_parallel_bounded_wa_sds = [gaussian_equal_prob_parallel_bounded_wa_sd * i for i in equal_importance]
    gaussian_equal_prob_parallel_bounded_wa_noise = np.random.normal(0, gaussian_equal_prob_parallel_bounded_wa_sds)
    gaussian_equal_prob_parallel_bounded_wa_res = orig_swor_res.T + gaussian_equal_prob_parallel_bounded_wa_noise
    gaussian_equal_prob_parallel_bounded_wa_res = gaussian_equal_prob_parallel_bounded_wa_res.T.sum()
    mechanism_results_dict['gaussian_equal_prob_parallel_bounded_wa'] = gaussian_equal_prob_parallel_bounded_wa_res

    # Parallel
    ## rescale
    if not np.isnan(optimal_sd):
        gaussian_equal_parallel_unbounded_rescale_sd = gdp.sd_Gaussian(target_delta, epsilon=eps, sensitivity=1) / min(equal_importance)
        gaussian_equal_parallel_unbounded_rescale_sds = [gaussian_equal_parallel_unbounded_rescale_sd * min(equal_importance)] * k  # CARE not weighted, but true value! even though its equal, parallel is still using the max!
        gaussian_equal_parallel_unbounded_rescale_noise = np.random.normal(0, gaussian_equal_parallel_unbounded_rescale_sds)
        gaussian_equal_parallel_unbounded_rescale_res = orig_det_partition_res.T + gaussian_equal_parallel_unbounded_rescale_noise
        gaussian_equal_parallel_unbounded_rescale_res = gaussian_equal_parallel_unbounded_rescale_res.T.sum()
        mechanism_results_dict['gaussian_equal_parallel_unbounded_rescale'] = gaussian_equal_parallel_unbounded_rescale_res

    gaussian_equal_parallel_bounded_rescale_sd = gdp.sd_Gaussian_parallel_bounded(target_delta, target_eps=eps, weights_noise=equal_importance)
    gaussian_equal_parallel_bounded_rescale_sds = [gaussian_equal_parallel_bounded_rescale_sd * np.sqrt(2/sum(sorted([1/((weight)**2) for weight in equal_importance], reverse=True)[:2]))] * k  # CARE not weighted, but true value! even though its equal, parallel is still usingthe max!
    gaussian_equal_parallel_bounded_rescale_noise = np.random.normal(0, gaussian_equal_parallel_bounded_rescale_sds)
    gaussian_equal_parallel_bounded_rescale_res = orig_det_partition_res.T + gaussian_equal_parallel_bounded_rescale_noise
    gaussian_equal_parallel_bounded_rescale_res = gaussian_equal_parallel_bounded_rescale_res.T.sum()
    mechanism_results_dict['gaussian_equal_parallel_bounded_rescale'] = gaussian_equal_parallel_bounded_rescale_res

    ## naive
    gaussian_equal_parallel_bounded_naive_sd = gdp.sd_Gaussian_parallel_bounded(target_delta, target_eps=eps, weights_noise=equal_importance)
    gaussian_equal_parallel_bounded_naive_sds = [gaussian_equal_parallel_bounded_naive_sd * i for i in equal_importance]
    gaussian_equal_parallel_bounded_naive_noise = np.random.normal(0, gaussian_equal_parallel_bounded_naive_sds)
    gaussian_equal_parallel_bounded_naive_res = orig_det_partition_res.T + gaussian_equal_parallel_bounded_naive_noise
    gaussian_equal_parallel_bounded_naive_res = gaussian_equal_parallel_bounded_naive_res.T.sum()
    mechanism_results_dict['gaussian_equal_parallel_bounded_naive'] = gaussian_equal_parallel_bounded_naive_res

    if not np.isnan(optimal_sd):
        gaussian_equal_parallel_unbounded_naive_sd = gdp.sd_Gaussian(target_delta, epsilon=eps, sensitivity=1) / min(equal_importance)
        gaussian_equal_parallel_unbounded_naive_sds = np.array([gaussian_equal_parallel_unbounded_naive_sd * i for i in equal_importance])
        gaussian_equal_parallel_unbounded_naive_noise = np.random.normal(0, gaussian_equal_parallel_unbounded_naive_sds)
        gaussian_equal_parallel_unbounded_naive_res = orig_det_partition_res.T + gaussian_equal_parallel_unbounded_naive_noise
        gaussian_equal_parallel_unbounded_naive_res = gaussian_equal_parallel_unbounded_naive_res.T.sum()
        mechanism_results_dict['gaussian_equal_parallel_unbounded_naive'] = gaussian_equal_parallel_unbounded_naive_res

    if not np.isnan(optimal_sd):
        if shuffle_sigma is not None:
            gaussian_shuffle_sd = shuffle_sigma
        else:
            gaussian_shuffle_sd, _, _ = sdp.find_min_sigma(eps, float(target_delta), len(df))
        gaussian_shuffle_noise = np.random.normal(0, [gaussian_shuffle_sd * 1]* len(df))
        gaussian_shuffle_res = shuffle_res.T + gaussian_shuffle_noise
        gaussian_shuffle_res = gaussian_shuffle_res.T.sum()
        mechanism_results_dict['gaussian_shuffle'] = gaussian_shuffle_res

    new_results = pd.DataFrame(mechanism_results_dict)
    tmp = new_results.T
    tmp.index.name = 'mechanism'
    tmp = tmp.reset_index()
    results = pd.concat([results, tmp], ignore_index=True)

    results = results.groupby('mechanism').mean()
    results = results.drop(columns='rep')
    err = results - results.loc['true_result']

    err = err.T.drop(columns='true_result').abs().mean()
    err.name = "error"
    err = err.to_frame()
    err['k'] = k
    err['eps'] = eps

    err = err.reset_index()

    if not np.isnan(optimal_sd):
        base_sds = {
            "eps": [eps] * k,
            "k": [k] * k,
            "gaussian_central_sd": [gaussian_central_sd] * k,
            "gaussian_equal_prob_parallel_unbounded_tight_sds": gaussian_equal_prob_parallel_unbounded_tight_sds,
            "gaussian_equal_prob_parallel_unbounded_wa_sds": gaussian_equal_prob_parallel_unbounded_wa_sds,
            "gaussian_equal_prob_parallel_bounded_wa_sds": gaussian_equal_prob_parallel_bounded_wa_sds,
            "gaussian_equal_parallel_bounded_rescale_sds": gaussian_equal_parallel_bounded_rescale_sds,
            "gaussian_equal_parallel_unbounded_rescale_sds": gaussian_equal_parallel_unbounded_rescale_sds,
            "gaussian_equal_parallel_bounded_naive_sds": gaussian_equal_parallel_bounded_naive_sds,
            "gaussian_equal_parallel_unbounded_naive_sds": gaussian_equal_parallel_unbounded_naive_sds,
        }
    else:
        base_sds = {
            "eps": [eps] * k,
            "k": [k] * k,
            "gaussian_central_sd": [gaussian_central_sd] * k,
            "gaussian_equal_prob_parallel_bounded_wa_sds": gaussian_equal_prob_parallel_bounded_wa_sds,
            "gaussian_equal_parallel_bounded_rescale_sds": gaussian_equal_parallel_bounded_rescale_sds,
            "gaussian_equal_parallel_bounded_naive_sds": gaussian_equal_parallel_bounded_naive_sds,
        }

    return err, pd.DataFrame(base_sds)



def one_equal_count_exp_sota(df, k, eps, rows: pd.Series):
    # Calc plain results
    orig_res = df[[col for col in df.columns if col.startswith('query')]].sum().to_frame().T
    orig_poisson_res = df.groupby('poisson_assignments', observed=False)[[col for col in df.columns if col.startswith('query')]].sum()


    results = pd.DataFrame({
        'true_result': orig_res.T[0],
    })
    results = results.T
    results['rep'] = -1
    results.index.name = 'mechanism'
    results = results.reset_index()

    mechanism_results_dict = {}

    equal_importance = [1 / k] * k

    ## weighted average

    # Prob Parallel


    for name, value in rows.items():

        if name == 'PPC_MC':
            gaussian_equal_prob_parallel_unbounded_tight_sd = value
            gaussian_equal_prob_parallel_unbounded_tight_sds = [gaussian_equal_prob_parallel_unbounded_tight_sd * i for i in equal_importance]
            gaussian_equal_prob_parallel_unbounded_tight_noise = np.random.normal(0, gaussian_equal_prob_parallel_unbounded_tight_sds)
            gaussian_equal_prob_parallel_unbounded_tight_res = orig_poisson_res.T + gaussian_equal_prob_parallel_unbounded_tight_noise
            gaussian_equal_prob_parallel_unbounded_tight_res = gaussian_equal_prob_parallel_unbounded_tight_res.T.sum()
            mechanism_results_dict[name] = gaussian_equal_prob_parallel_unbounded_tight_res

        else:
            if not np.isinf(value):
                gaussian_equal_prob_parallel_unbounded_wa_sd = value
                gaussian_equal_prob_parallel_unbounded_wa_sds = [gaussian_equal_prob_parallel_unbounded_wa_sd * i for i in equal_importance]
                gaussian_equal_prob_parallel_unbounded_wa_noise = np.random.normal(0, gaussian_equal_prob_parallel_unbounded_wa_sds)
                gaussian_equal_prob_parallel_unbounded_wa_res = orig_poisson_res.T + gaussian_equal_prob_parallel_unbounded_wa_noise
                gaussian_equal_prob_parallel_unbounded_wa_res = gaussian_equal_prob_parallel_unbounded_wa_res.T.sum()
                mechanism_results_dict[name] = gaussian_equal_prob_parallel_unbounded_wa_res


    new_results = pd.DataFrame(mechanism_results_dict)
    tmp = new_results.T
    tmp.index.name = 'mechanism'
    tmp = tmp.reset_index()
    results = pd.concat([results, tmp], ignore_index=True)

    results = results.groupby('mechanism').mean()
    results = results.drop(columns='rep')
    err = results - results.loc['true_result']

    err = err.T.drop(columns='true_result').abs().mean()
    err.name = "error"
    err = err.to_frame()
    err['k'] = k
    err['eps'] = eps

    err = err.reset_index()

    return err



def add_marginal_count_query_masks(df, categorical_cols, cont_cols):

    #rng = np.random.default_rng(42)
    rng = np.random.default_rng()

    query_source_cols = [
        col for col in df.columns
        if col in cont_cols or col in categorical_cols
    ]

    n_queries = 3
    conditions_per_query = 3

    for query_idx in range(1, n_queries + 1):
        selected_cols = rng.choice(
            query_source_cols,
            size=min(conditions_per_query, len(query_source_cols)),
            replace=False
        )

        query_conditions = []
        query_condition_texts = []

        for col in selected_cols:
            values = df[col].dropna()

            if values.empty:
                raise Exception(f"{col} is missing")

            if col in categorical_cols:
                domain_value = rng.choice(values.unique())
                query_conditions.append(df[col] == domain_value)
                query_condition_texts.append(f"{col} == {domain_value}")
            else:
                lower = values.quantile(0.10)
                upper = values.quantile(0.90)

                if pd.api.types.is_numeric_dtype(values):
                    threshold = rng.uniform(lower, upper)
                    operator = rng.choice([">", "<", ">=", "<="])

                    if operator == ">":
                        query_conditions.append(df[col] > threshold)
                    elif operator == "<":
                        query_conditions.append(df[col] < threshold)
                    elif operator == ">=":
                        query_conditions.append(df[col] >= threshold)
                    else:
                        query_conditions.append(df[col] <= threshold)

                    query_condition_texts.append(f"{col} {operator} {threshold:.2f}")
                else:
                    sampled_value = rng.choice(values.unique())
                    query_conditions.append(df[col] == sampled_value)
                    query_condition_texts.append(f"{col} == {sampled_value}")

        df[f"query{query_idx}"] = query_conditions[0]
        for condition in query_conditions[1:]:
            df[f"query{query_idx}"] = df[f"query{query_idx}"] & condition


def add_partition_markers(df, k):
    partitions = [i for i in range(k)]

    swor_assignments = np.array(partitions * ((int(len(df) / k)) + 1))
    swor_assignments = swor_assignments[:len(df)]
    np.random.shuffle(swor_assignments)
    df['swor_assignments'] = pd.Categorical(swor_assignments, categories=partitions)
    #df['swor_assignments'] = df['swor_assignments'].astype('category')

    poisson_assignments = np.random.choice(partitions, len(df))
    df['poisson_assignments'] = pd.Categorical(poisson_assignments, categories=partitions)
    #df['poisson_assignments'] = df['poisson_assignments'].astype('category')


def add_deterministic_partition_marker(df, K: list):
    for k in K:
        idx = []
        for i in range(k):
            idx += [i]*int(np.ceil((len(df) / k)))
        ids = pd.Series(np.random.permutation(idx)[:len(df)])
        df["det_partition_{}".format(k)] = pd.Categorical(ids, categories=range(k))
        #df["det_partition_{}".format(k)] = df["det_partition_{}".format(k)].astype('category')


def parse_mechanism_importance(mi):
    if pd.isna(mi) or mi == -1:
        return np.nan
    if isinstance(mi, (list, tuple, np.ndarray)):
        return [float(x) for x in mi]
    nums = re.findall(r"\d+\.\d+|\d+", str(mi))
    return [float(num) if "." in num else float(f"0.{num}") for num in nums]


def one_equal_sum_exp(df, k, eps, optimal_sd, target_delta, column, sensitivity, shuffle_sigma):
    # Calc plain results
    orig_res = df[df['query1']][column].sum()
    orig_swor_res = df[df['query1']].groupby('swor_assignments', observed=False)[column].sum()
    orig_poisson_res = df[df['query1']].groupby('poisson_assignments', observed=False)[column].sum()
    orig_det_partition_res = df[df['query1']].groupby("det_partition_{}".format(k), observed=False)[column].sum()

    df.index = pd.CategoricalIndex(df.index)
    shuffle_res = df[df['query1']].groupby(level=0, observed=False)[column].sum()

    equal_partitions = [1 / k] * k

    results = pd.DataFrame({
        'true_result': [orig_res],
    })
    results = results.T
    results['rep'] = -1
    results.index.name = 'mechanism'
    results = results.reset_index()

    mechanism_results_dict = {}

    equal_importance = [1 / k] * k
    epsilon_weights = equal_importance

       ### Central
    laplace_central_res = orig_res.T + np.random.laplace(0, sensitivity / eps)
    mechanism_results_dict['laplace_central'] = laplace_central_res


    ### Prop Parallel
    wa_partition_eps_values = eps * (np.array(epsilon_weights) * (1 / (epsilon_weights[-1])))
    if not np.isnan(optimal_sd):
        laplace_equal_prob_parallel_unbounded_wa_noise = np.random.laplace(0, [sensitivity / e for e in wa_partition_eps_values])
        laplace_equal_prob_parallel_unbounded_wa_res = orig_poisson_res.T + laplace_equal_prob_parallel_unbounded_wa_noise
        laplace_equal_prob_parallel_unbounded_wa_res = laplace_equal_prob_parallel_unbounded_wa_res.T.sum()
        mechanism_results_dict['laplace_equal_prob_parallel_unbounded_wa'] = laplace_equal_prob_parallel_unbounded_wa_res

    laplace_equal_prob_parallel_bounded_wa_noise = np.random.laplace(0, [sensitivity / e for e in wa_partition_eps_values])
    laplace_equal_prob_parallel_bounded_wa_res = orig_swor_res.T + laplace_equal_prob_parallel_bounded_wa_noise
    laplace_equal_prob_parallel_bounded_wa_res = laplace_equal_prob_parallel_bounded_wa_res.T.sum()
    mechanism_results_dict['laplace_equal_prob_parallel_bounded_wa'] = laplace_equal_prob_parallel_bounded_wa_res

    if not np.isnan(optimal_sd):
        laplace_equal_prob_parallel_unbounded_rescale_noise = np.random.laplace(0, [sensitivity / eps] * k)
        laplace_equal_prob_parallel_unbounded_rescale_res = orig_poisson_res.T + laplace_equal_prob_parallel_unbounded_rescale_noise
        laplace_equal_prob_parallel_unbounded_rescale_res = laplace_equal_prob_parallel_unbounded_rescale_res.T.sum()
        mechanism_results_dict['laplace_equal_prob_parallel_unbounded_rescale'] = laplace_equal_prob_parallel_unbounded_rescale_res

    laplace_equal_prob_parallel_bounded_rescale_noise = np.random.laplace(0, [sensitivity / eps] * k)
    laplace_equal_prob_parallel_bounded_rescale_res = orig_swor_res.T + laplace_equal_prob_parallel_bounded_rescale_noise
    laplace_equal_prob_parallel_bounded_rescale_res = laplace_equal_prob_parallel_bounded_rescale_res.T.sum()
    mechanism_results_dict['laplace_equal_prob_parallel_bounded_rescale'] = laplace_equal_prob_parallel_bounded_rescale_res

    if not np.isnan(optimal_sd):
        tight_partition_eps_values = dp.calculate_eps_probparallel_inverse(weights_partition=equal_importance,
                                                                           epsilon_weights=epsilon_weights,
                                                                           target_epsilon=eps)
        laplace_equal_prob_parallel_unbounded_tight_noise = np.random.laplace(0, [sensitivity / e for e in tight_partition_eps_values])
        laplace_equal_prob_parallel_unbounded_tight_res = orig_poisson_res.T + laplace_equal_prob_parallel_unbounded_tight_noise
        laplace_equal_prob_parallel_unbounded_tight_res = laplace_equal_prob_parallel_unbounded_tight_res.T.sum()
        mechanism_results_dict['laplace_equal_prob_parallel_unbounded_tight'] = laplace_equal_prob_parallel_unbounded_tight_res


    ### Parallel
    if not np.isnan(optimal_sd):
        laplace_equal_parallel_unbounded_rescale_noise = np.random.laplace(0, [sensitivity / eps] * k)
        laplace_equal_parallel_unbounded_rescale_res = orig_det_partition_res.T + laplace_equal_parallel_unbounded_rescale_noise
        laplace_equal_parallel_unbounded_rescale_res = laplace_equal_parallel_unbounded_rescale_res.T.sum()
        mechanism_results_dict['laplace_equal_parallel_unbounded_rescale'] = laplace_equal_parallel_unbounded_rescale_res

    laplace_equal_parallel_bounded_rescale_noise = np.random.laplace(0, [sensitivity / (eps / 2)] * k)
    laplace_equal_parallel_bounded_rescale_res = orig_det_partition_res.T + laplace_equal_parallel_bounded_rescale_noise
    laplace_equal_parallel_bounded_rescale_res = laplace_equal_parallel_bounded_rescale_res.T.sum()
    mechanism_results_dict['laplace_equal_parallel_bounded_rescale'] = laplace_equal_parallel_bounded_rescale_res

    # take from notebook
    laplace_equal_parallel_bounded_naive_eps_values = eps * (np.array(equal_importance) * (1 / (equal_importance[-1] + equal_importance[-2])))
    laplace_equal_parallel_bounded_naive_noise = np.random.laplace(0, [sensitivity / e for e in laplace_equal_parallel_bounded_naive_eps_values])
    laplace_equal_parallel_bounded_naive_res = orig_det_partition_res.T + laplace_equal_parallel_bounded_naive_noise
    laplace_equal_parallel_bounded_naive_res = laplace_equal_parallel_bounded_naive_res.T.sum()
    assert (laplace_equal_parallel_bounded_naive_eps_values[-1] + laplace_equal_parallel_bounded_naive_eps_values[-2] - eps < 0.001)
    mechanism_results_dict['laplace_equal_parallel_bounded_naive'] = laplace_equal_parallel_bounded_naive_res

    if not np.isnan(optimal_sd):
        laplace_equal_parallel_unbounded_naive_eps_values = eps * (np.array(equal_importance) * (1 / equal_importance[-1]))
        laplace_equal_parallel_unbounded_naive_noise = np.random.laplace(0, [sensitivity / e for e in laplace_equal_parallel_unbounded_naive_eps_values])
        laplace_equal_parallel_unbounded_naive_res = orig_det_partition_res.T + laplace_equal_parallel_unbounded_naive_noise
        laplace_equal_parallel_unbounded_naive_res = laplace_equal_parallel_unbounded_naive_res.T.sum()
        mechanism_results_dict['laplace_equal_parallel_unbounded_naive'] = laplace_equal_parallel_unbounded_naive_res

    if not np.isnan(optimal_sd):
        laplace_shuffle_noise = np.random.laplace(0, [sensitivity / eps] * len(df))
        laplace_shuffle_res = shuffle_res.T + laplace_shuffle_noise
        laplace_shuffle_res = laplace_shuffle_res.T.sum()
        mechanism_results_dict['laplace_shuffle'] = laplace_shuffle_res



    gaussian_equal_prob_parallel_unbounded_tight_sd, delta = optimal_sd, target_delta

    # Central
    gaussian_central_sd = gdp.sd_Gaussian(delta, epsilon=eps, sensitivity=sensitivity)
    gaussian_central_noise = np.random.normal(0, gaussian_central_sd)
    gaussian_central_res = orig_res.T + gaussian_central_noise
    gaussian_central_res = gaussian_central_res.T.sum()
    mechanism_results_dict['gaussian_central'] = gaussian_central_res

    # Prob Parallel
    ## tight
    if not np.isnan(optimal_sd):
        gaussian_equal_prob_parallel_unbounded_tight_sds = [gaussian_equal_prob_parallel_unbounded_tight_sd * i for i in equal_importance]
        gaussian_equal_prob_parallel_unbounded_tight_noise = np.random.normal(0, sensitivity * np.array(gaussian_equal_prob_parallel_unbounded_tight_sds))
        gaussian_equal_prob_parallel_unbounded_tight_res = orig_poisson_res.T + gaussian_equal_prob_parallel_unbounded_tight_noise
        gaussian_equal_prob_parallel_unbounded_tight_res = gaussian_equal_prob_parallel_unbounded_tight_res.T.sum()
        mechanism_results_dict['gaussian_equal_prob_parallel_unbounded_tight'] = gaussian_equal_prob_parallel_unbounded_tight_res

    # Prob Parallel
    ## weighted average
    if not np.isnan(optimal_sd):
        gaussian_equal_prob_parallel_unbounded_wa_sd = gdp.sd_Gaussian_weighted_average(delta, eps, equal_partitions, weights_noise=equal_importance)
        gaussian_equal_prob_parallel_unbounded_wa_sds = [gaussian_equal_prob_parallel_unbounded_wa_sd * i for i in equal_importance]
        gaussian_equal_prob_parallel_unbounded_wa_noise = np.random.normal(0, sensitivity * np.array(gaussian_equal_prob_parallel_unbounded_wa_sds))
        gaussian_equal_prob_parallel_unbounded_wa_res = orig_poisson_res.T + gaussian_equal_prob_parallel_unbounded_wa_noise
        gaussian_equal_prob_parallel_unbounded_wa_res = gaussian_equal_prob_parallel_unbounded_wa_res.T.sum()
        mechanism_results_dict['gaussian_equal_prob_parallel_unbounded_wa'] = gaussian_equal_prob_parallel_unbounded_wa_res

    gaussian_equal_prob_parallel_bounded_wa_sd = gdp.sd_Gaussian_weighted_average(delta, eps, equal_partitions, weights_noise=equal_importance)
    gaussian_equal_prob_parallel_bounded_wa_sds = [gaussian_equal_prob_parallel_bounded_wa_sd * i for i in equal_importance]
    gaussian_equal_prob_parallel_bounded_wa_noise = np.random.normal(0, sensitivity * np.array(gaussian_equal_prob_parallel_bounded_wa_sds))
    gaussian_equal_prob_parallel_bounded_wa_res = orig_swor_res.T + gaussian_equal_prob_parallel_bounded_wa_noise
    gaussian_equal_prob_parallel_bounded_wa_res = gaussian_equal_prob_parallel_bounded_wa_res.T.sum()
    mechanism_results_dict['gaussian_equal_prob_parallel_bounded_wa'] = gaussian_equal_prob_parallel_bounded_wa_res

    # Parallel
    ## rescale
    if not np.isnan(optimal_sd):
        gaussian_equal_parallel_unbounded_rescale_sd = gdp.sd_Gaussian(target_delta, epsilon=eps, sensitivity=sensitivity) / min(equal_importance)
        gaussian_equal_parallel_unbounded_rescale_sds = [gaussian_equal_parallel_unbounded_rescale_sd * min(equal_importance)] * k  # CARE not weighted, but true value! even though its equal, parallel is still using the max!
        gaussian_equal_parallel_unbounded_rescale_noise = np.random.normal(0, np.array(gaussian_equal_parallel_unbounded_rescale_sds))
        gaussian_equal_parallel_unbounded_rescale_res = orig_det_partition_res.T + gaussian_equal_parallel_unbounded_rescale_noise
        gaussian_equal_parallel_unbounded_rescale_res = gaussian_equal_parallel_unbounded_rescale_res.T.sum()
        mechanism_results_dict['gaussian_equal_parallel_unbounded_rescale'] = gaussian_equal_parallel_unbounded_rescale_res

    gaussian_equal_parallel_bounded_rescale_sd = gdp.sd_Gaussian_parallel_bounded(target_delta, target_eps=eps, weights_noise=equal_importance)
    gaussian_equal_parallel_bounded_rescale_sds = [gaussian_equal_parallel_bounded_rescale_sd * np.sqrt(2/sum(sorted([1/((weight)**2) for weight in equal_importance], reverse=True)[:2]))] * k  # CARE not weighted, but true value! even though its equal, parallel is still usingthe max!
    gaussian_equal_parallel_bounded_rescale_noise = np.random.normal(0, sensitivity * np.array(gaussian_equal_parallel_bounded_rescale_sds))
    gaussian_equal_parallel_bounded_rescale_res = orig_det_partition_res.T + gaussian_equal_parallel_bounded_rescale_noise
    gaussian_equal_parallel_bounded_rescale_res = gaussian_equal_parallel_bounded_rescale_res.T.sum()
    mechanism_results_dict['gaussian_equal_parallel_bounded_rescale'] = gaussian_equal_parallel_bounded_rescale_res

    ## naive
    gaussian_equal_parallel_bounded_naive_sd = gdp.sd_Gaussian_parallel_bounded(target_delta, target_eps=eps, weights_noise=equal_importance)
    gaussian_equal_parallel_bounded_naive_sds = [gaussian_equal_parallel_bounded_naive_sd * i for i in equal_importance]
    gaussian_equal_parallel_bounded_naive_noise = np.random.normal(0, sensitivity * np.array(gaussian_equal_parallel_bounded_naive_sds))
    gaussian_equal_parallel_bounded_naive_res = orig_det_partition_res.T + gaussian_equal_parallel_bounded_naive_noise
    gaussian_equal_parallel_bounded_naive_res = gaussian_equal_parallel_bounded_naive_res.T.sum()
    mechanism_results_dict['gaussian_equal_parallel_bounded_naive'] = gaussian_equal_parallel_bounded_naive_res

    if not np.isnan(optimal_sd):
        gaussian_equal_parallel_unbounded_naive_sd = gdp.sd_Gaussian(target_delta, epsilon=eps, sensitivity=sensitivity) / min(equal_importance)
        gaussian_equal_parallel_unbounded_naive_sds = np.array([gaussian_equal_parallel_unbounded_naive_sd * i for i in equal_importance])
        gaussian_equal_parallel_unbounded_naive_noise = np.random.normal(0,  np.array(gaussian_equal_parallel_unbounded_naive_sds))
        gaussian_equal_parallel_unbounded_naive_res = orig_det_partition_res.T + gaussian_equal_parallel_unbounded_naive_noise
        gaussian_equal_parallel_unbounded_naive_res = gaussian_equal_parallel_unbounded_naive_res.T.sum()
        mechanism_results_dict['gaussian_equal_parallel_unbounded_naive'] = gaussian_equal_parallel_unbounded_naive_res

    if not np.isnan(optimal_sd):
        if shuffle_sigma is not None:
            gaussian_shuffle_sd = shuffle_sigma
        else:
            gaussian_shuffle_sd, _, _ = sdp.find_min_sigma(eps, float(target_delta), len(df))
        gaussian_shuffle_noise = np.random.normal(0, [gaussian_shuffle_sd * sensitivity] * len(df))
        gaussian_shuffle_res = shuffle_res.T + gaussian_shuffle_noise
        gaussian_shuffle_res = gaussian_shuffle_res.T.sum()
        mechanism_results_dict['gaussian_shuffle'] = gaussian_shuffle_res


    new_results = pd.Series(mechanism_results_dict)
    tmp = new_results.T
    tmp.index.name = 'mechanism'
    tmp = tmp.reset_index()
    results = pd.concat([results, tmp], ignore_index=True)

    results = results.groupby('mechanism').mean()
    results = results.drop(columns='rep')
    err = results - results.loc['true_result']

    err = err.T.drop(columns='true_result').abs().mean()
    err.name = "error"
    err = err.to_frame()
    err['k'] = k
    err['eps'] = eps

    err = err.reset_index()

    if not np.isnan(optimal_sd):
        base_sds = {
            "eps": [eps] * k,
            "k": [k] * k,
            "gaussian_central_sd": [gaussian_central_sd] * k,
            "gaussian_equal_prob_parallel_unbounded_tight_sds": gaussian_equal_prob_parallel_unbounded_tight_sds,
            "gaussian_equal_prob_parallel_unbounded_wa_sds": gaussian_equal_prob_parallel_unbounded_wa_sds,
            "gaussian_equal_prob_parallel_bounded_wa_sds": gaussian_equal_prob_parallel_bounded_wa_sds,
            "gaussian_equal_parallel_bounded_rescale_sds": gaussian_equal_parallel_bounded_rescale_sds,
            "gaussian_equal_parallel_unbounded_rescale_sds": gaussian_equal_parallel_unbounded_rescale_sds,
            "gaussian_equal_parallel_bounded_naive_sds": gaussian_equal_parallel_bounded_naive_sds,
            "gaussian_equal_parallel_unbounded_naive_sds": gaussian_equal_parallel_unbounded_naive_sds,
        }
    else:
        base_sds = {
            "eps": [eps] * k,
            "k": [k] * k,
            "gaussian_central_sd": [gaussian_central_sd] * k,
            "gaussian_equal_prob_parallel_bounded_wa_sds": gaussian_equal_prob_parallel_bounded_wa_sds,
            "gaussian_equal_parallel_bounded_rescale_sds": gaussian_equal_parallel_bounded_rescale_sds,
            "gaussian_equal_parallel_bounded_naive_sds": gaussian_equal_parallel_bounded_naive_sds,
        }

    return err, pd.DataFrame(base_sds)



def one_diff_sum_exp(df, k, eps, noise_weights, optimal_sd, target_delta, column, sensitivity):
    # Calc plain results
    orig_res = df[df['query1']][column].sum()
    orig_swor_res = df[df['query1']].groupby('swor_assignments', observed=False)[column].sum()
    orig_poisson_res = df[df['query1']].groupby('poisson_assignments', observed=False)[column].sum()
    orig_det_partition_res = df[df['query1']].groupby("det_partition_{}".format(k), observed=False)[column].sum()


    equal_importance = [1 / k] * k
    epsilon_weights = [1 / i for i in noise_weights]

    results = pd.DataFrame({
        'true_result': [orig_res],
    })
    results = results.T
    results['rep'] = -1
    results.index.name = 'mechanism'
    results = results.reset_index()

    mechanism_results_dict = {}

    ## LAPLACE
    if True:
        ### Central
        laplace_central_res = orig_res.T + np.random.laplace(0, 1 / eps)

        ### Prop Parallel
        wa_partition_eps_values = eps * (np.array(epsilon_weights) * (1 / (epsilon_weights[-1])))
        laplace_dist_prob_parallel_unbounded_wa_noise = np.random.laplace(0, [sensitivity / e for e in wa_partition_eps_values])
        laplace_dist_prob_parallel_unbounded_wa_res = orig_poisson_res.T + laplace_dist_prob_parallel_unbounded_wa_noise
        laplace_dist_prob_parallel_unbounded_wa_res = laplace_dist_prob_parallel_unbounded_wa_res.T.sum()

        laplace_dist_prob_parallel_bounded_wa_noise = np.random.laplace(0, [sensitivity / e for e in wa_partition_eps_values])
        laplace_dist_prob_parallel_bounded_wa_res = orig_swor_res.T + laplace_dist_prob_parallel_bounded_wa_noise
        laplace_dist_prob_parallel_bounded_wa_res = laplace_dist_prob_parallel_bounded_wa_res.T.sum()

        laplace_dist_prob_parallel_unbounded_rescale_noise = np.random.laplace(0, [sensitivity / eps] * k)
        laplace_dist_prob_parallel_unbounded_rescale_res = orig_poisson_res.T + laplace_dist_prob_parallel_unbounded_rescale_noise
        laplace_dist_prob_parallel_unbounded_rescale_res = laplace_dist_prob_parallel_unbounded_rescale_res.T.sum()

        laplace_dist_prob_parallel_bounded_rescale_noise = np.random.laplace(0, [sensitivity / eps] * k)
        laplace_dist_prob_parallel_bounded_rescale_res = orig_swor_res.T + laplace_dist_prob_parallel_bounded_rescale_noise
        laplace_dist_prob_parallel_bounded_rescale_res = laplace_dist_prob_parallel_bounded_rescale_res.T.sum()


        tight_partition_eps_values = dp.calculate_eps_probparallel_inverse(weights_partition=equal_importance,
                                                                           epsilon_weights=epsilon_weights,
                                                                           target_epsilon=eps)
        laplace_dist_prob_parallel_unbounded_tight_noise = np.random.laplace(0, [sensitivity / e for e in tight_partition_eps_values])
        laplace_dist_prob_parallel_unbounded_tight_res = orig_poisson_res.T + laplace_dist_prob_parallel_unbounded_tight_noise
        laplace_dist_prob_parallel_unbounded_tight_res = laplace_dist_prob_parallel_unbounded_tight_res.T.sum()

        ### Parallel
        laplace_dist_parallel_unbounded_rescale_noise = np.random.laplace(0, [sensitivity / eps] * k)
        laplace_dist_parallel_unbounded_rescale_res = orig_det_partition_res.T + laplace_dist_parallel_unbounded_rescale_noise
        laplace_dist_parallel_unbounded_rescale_res = laplace_dist_parallel_unbounded_rescale_res.T.sum()

        laplace_dist_parallel_bounded_rescale_noise = np.random.laplace(0, [sensitivity / (eps / 2)] * k)
        laplace_dist_parallel_bounded_rescale_res = orig_det_partition_res.T + laplace_dist_parallel_bounded_rescale_noise
        laplace_dist_parallel_bounded_rescale_res = laplace_dist_parallel_bounded_rescale_res.T.sum()

        # take from notebook
        laplace_dist_parallel_bounded_naive_eps_values = eps * (np.array(epsilon_weights) * (1 / (epsilon_weights[-1] + epsilon_weights[-2])))
        laplace_dist_parallel_bounded_naive_noise = np.random.laplace(0, [sensitivity / e for e in laplace_dist_parallel_bounded_naive_eps_values])
        laplace_dist_parallel_bounded_naive_res = orig_det_partition_res.T + laplace_dist_parallel_bounded_naive_noise
        laplace_dist_parallel_bounded_naive_res = laplace_dist_parallel_bounded_naive_res.T.sum()
        assert (laplace_dist_parallel_bounded_naive_eps_values[-1] + laplace_dist_parallel_bounded_naive_eps_values[-2] - eps < 0.001)

        laplace_dist_parallel_unbounded_naive_eps_values = eps * (np.array(epsilon_weights) * (1 / epsilon_weights[-1]))
        laplace_dist_parallel_unbounded_naive_noise = np.random.laplace(0, [sensitivity / e for e in laplace_dist_parallel_unbounded_naive_eps_values])
        laplace_dist_parallel_unbounded_naive_res = orig_det_partition_res.T + laplace_dist_parallel_unbounded_naive_noise
        laplace_dist_parallel_unbounded_naive_res = laplace_dist_parallel_unbounded_naive_res.T.sum()

        mechanism_results_dict['laplace_central'] = laplace_central_res
        mechanism_results_dict['laplace_dist_prob_parallel_unbounded_wa'] = laplace_dist_prob_parallel_unbounded_wa_res
        mechanism_results_dict['laplace_dist_prob_parallel_bounded_wa'] = laplace_dist_prob_parallel_bounded_wa_res
        mechanism_results_dict['laplace_dist_prob_parallel_unbounded_rescale'] = laplace_dist_prob_parallel_unbounded_rescale_res
        mechanism_results_dict['laplace_dist_prob_parallel_bounded_rescale'] = laplace_dist_prob_parallel_bounded_rescale_res
        mechanism_results_dict['laplace_dist_prob_parallel_unbounded_tight'] = laplace_dist_prob_parallel_unbounded_tight_res


        mechanism_results_dict['laplace_dist_parallel_unbounded_rescale'] = laplace_dist_parallel_unbounded_rescale_res
        mechanism_results_dict['laplace_dist_parallel_bounded_rescale'] = laplace_dist_parallel_bounded_rescale_res
        mechanism_results_dict['laplace_dist_parallel_unbounded_naive'] = laplace_dist_parallel_unbounded_naive_res
        mechanism_results_dict['laplace_dist_parallel_bounded_naive'] = laplace_dist_parallel_bounded_naive_res

    # Gaussian Distributed
    if True:
        gaussian_central_noise = np.random.normal(0, gdp.sd_Gaussian(target_delta, epsilon=eps, sensitivity=sensitivity))
        gaussian_central_res = orig_res.T + gaussian_central_noise
        gaussian_central_res = gaussian_central_res.T.sum()

        # Prob Parallel
        ## tight
        gaussian_dist_prob_parallel_unbounded_tight_sd, delta = optimal_sd, target_delta
        gaussian_dist_prob_parallel_unbounded_tight_sds = [gaussian_dist_prob_parallel_unbounded_tight_sd * i for i in noise_weights]
        gaussian_dist_prob_parallel_unbounded_tight_noise = np.random.normal(0, sensitivity * np.array(gaussian_dist_prob_parallel_unbounded_tight_sds))
        gaussian_dist_prob_parallel_unbounded_tight_res = orig_poisson_res.T + gaussian_dist_prob_parallel_unbounded_tight_noise
        gaussian_dist_prob_parallel_unbounded_tight_res = gaussian_dist_prob_parallel_unbounded_tight_res.T.sum()

        # Prob Parallel
        ## weighted average
        gaussian_dist_prob_parallel_unbounded_wa_sd = gdp.sd_Gaussian_weighted_average(target_delta, eps, equal_importance, weights_noise=noise_weights)
        gaussian_dist_prob_parallel_unbounded_wa_sds = [gaussian_dist_prob_parallel_unbounded_wa_sd * i for i in noise_weights]
        gaussian_dist_prob_parallel_unbounded_wa_noise = np.random.normal(0, sensitivity * np.array(gaussian_dist_prob_parallel_unbounded_wa_sds))
        gaussian_dist_prob_parallel_unbounded_wa_res = orig_poisson_res.T + gaussian_dist_prob_parallel_unbounded_wa_noise
        gaussian_dist_prob_parallel_unbounded_wa_res = gaussian_dist_prob_parallel_unbounded_wa_res.T.sum()

        gaussian_dist_prob_parallel_bounded_wa_sd = gdp.sd_Gaussian_weighted_average(target_delta, eps, equal_importance, weights_noise=noise_weights)
        gaussian_dist_prob_parallel_bounded_wa_sds = [gaussian_dist_prob_parallel_bounded_wa_sd * i for i in noise_weights]
        gaussian_dist_prob_parallel_bounded_wa_noise = np.random.normal(0, sensitivity * np.array(gaussian_dist_prob_parallel_bounded_wa_sds))
        gaussian_dist_prob_parallel_bounded_wa_res = orig_swor_res.T + gaussian_dist_prob_parallel_bounded_wa_noise
        gaussian_dist_prob_parallel_bounded_wa_res = gaussian_dist_prob_parallel_bounded_wa_res.T.sum()

        # Parallel
        ## Optimal
        gaussian_dist_parallel_unbounded_rescale_sd = gdp.sd_Gaussian(target_delta, epsilon=eps, sensitivity=sensitivity) / min(noise_weights)
        gaussian_dist_parallel_unbounded_rescale_sds = [gaussian_dist_parallel_unbounded_rescale_sd * min(noise_weights)] * k  # CARE not weighted, but true value! even though its dist, parallel is still using the max!
        gaussian_dist_parallel_unbounded_rescale_noise = np.random.normal(0, np.array(gaussian_dist_parallel_unbounded_rescale_sds))
        gaussian_dist_parallel_unbounded_rescale_res = orig_det_partition_res.T + gaussian_dist_parallel_unbounded_rescale_noise
        gaussian_dist_parallel_unbounded_rescale_res = gaussian_dist_parallel_unbounded_rescale_res.T.sum()

        gaussian_dist_parallel_bounded_rescale_sd = gdp.sd_Gaussian_parallel_bounded(target_delta, target_eps=eps, weights_noise=noise_weights)
        gaussian_dist_parallel_bounded_rescale_sds = [gaussian_dist_parallel_bounded_rescale_sd * np.sqrt(2/sum(sorted([1/((weight)**2) for weight in noise_weights], reverse=True)[:2]))] * k  # CARE not weighted, but true value! even though its dist, parallel is still usingthe max!
        gaussian_dist_parallel_bounded_rescale_noise = np.random.normal(0, sensitivity * np.array(gaussian_dist_parallel_bounded_rescale_sds))
        gaussian_dist_parallel_bounded_rescale_res = orig_det_partition_res.T + gaussian_dist_parallel_bounded_rescale_noise
        gaussian_dist_parallel_bounded_rescale_res = gaussian_dist_parallel_bounded_rescale_res.T.sum()

        ## naive
        gaussian_dist_parallel_bounded_naive_sd = gdp.sd_Gaussian_parallel_bounded(target_delta, target_eps=eps, weights_noise=noise_weights)
        gaussian_dist_parallel_bounded_naive_sds = [gaussian_dist_parallel_bounded_naive_sd * i for i in noise_weights]
        gaussian_dist_parallel_bounded_naive_noise = np.random.normal(0, sensitivity * np.array(gaussian_dist_parallel_bounded_naive_sds))
        gaussian_dist_parallel_bounded_naive_res = orig_det_partition_res.T + gaussian_dist_parallel_bounded_naive_noise
        gaussian_dist_parallel_bounded_naive_res = gaussian_dist_parallel_bounded_naive_res.T.sum()

        gaussian_dist_parallel_unbounded_naive_sd = gdp.sd_Gaussian(target_delta, epsilon=eps, sensitivity=sensitivity) / min(noise_weights)
        gaussian_dist_parallel_unbounded_naive_sds = np.array([gaussian_dist_parallel_unbounded_naive_sd * i for i in noise_weights])
        gaussian_dist_parallel_unbounded_naive_noise = np.random.normal(0, np.array(gaussian_dist_parallel_unbounded_naive_sds))
        gaussian_dist_parallel_unbounded_naive_res = orig_det_partition_res.T + gaussian_dist_parallel_unbounded_naive_noise
        gaussian_dist_parallel_unbounded_naive_res = gaussian_dist_parallel_unbounded_naive_res.T.sum()

        mechanism_results_dict['gaussian_central'] = gaussian_central_res
        mechanism_results_dict['gaussian_dist_prob_parallel_unbounded_tight'] = gaussian_dist_prob_parallel_unbounded_tight_res
        mechanism_results_dict['gaussian_dist_prob_parallel_unbounded_wa'] = gaussian_dist_prob_parallel_unbounded_wa_res
        mechanism_results_dict['gaussian_dist_prob_parallel_bounded_wa'] = gaussian_dist_prob_parallel_bounded_wa_res

        mechanism_results_dict['gaussian_dist_parallel_unbounded_rescale'] = gaussian_dist_parallel_unbounded_rescale_res
        mechanism_results_dict['gaussian_dist_parallel_bounded_rescale'] = gaussian_dist_parallel_bounded_rescale_res
        mechanism_results_dict['gaussian_dist_parallel_bounded_naive'] = gaussian_dist_parallel_bounded_naive_res
        mechanism_results_dict['gaussian_dist_parallel_unbounded_naive'] = gaussian_dist_parallel_unbounded_naive_res

    new_results = pd.Series(mechanism_results_dict)
    tmp = new_results.T
    tmp.index.name = 'mechanism'
    tmp = tmp.reset_index()
    results = pd.concat([results, tmp], ignore_index=True)

    results = results.groupby('mechanism').mean()
    results = results.drop(columns='rep')
    err = results - results.loc['true_result']

    err = err.T.drop(columns='true_result').abs().mean()
    err.name = "error"
    err = err.to_frame()
    err['k'] = k
    err['eps'] = eps

    t1 = "w"
    for w in noise_weights:
        t1 = t1 + "_" + str(w)[2:6]
    err['mechanism_importance'] = t1

    err = err.reset_index()

    return err

