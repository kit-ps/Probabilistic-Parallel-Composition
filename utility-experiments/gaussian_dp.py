import copy

import numpy as np
import scipy
from scipy.stats import norm
import tqdm


f128 = np.float128


def term_0_in_max_Gaussian_ProbParallel(values, sd, target_eps, weights_partition, weights_noise, correcting_mu):

    list_terms_inside_exp = (f128(2) * sd * weights_noise * values - f128(1)) / (
                f128(2) * (sd * weights_noise) ** f128(2)) + np.log(weights_partition, dtype=f128)
    log_term_inside = scipy.special.logsumexp(list_terms_inside_exp)

    list_terms_inside_exp_correcting_term = values * correcting_mu - f128(0.5) * correcting_mu ** 2 + np.log(
        weights_partition, dtype=f128)
    log_correcting_term = scipy.special.logsumexp(list_terms_inside_exp_correcting_term)

    return max(f128(0), np.exp(log_term_inside, dtype=f128) - np.exp(target_eps, dtype=f128)) / np.exp(
        log_correcting_term, dtype=f128)


def term_1_in_max_Gaussian_ProbParallel(values, sd, target_eps, weights_partition, weights_noise, correcting_mu):
    list_terms_inside_exp = (f128(2) * sd * weights_noise * values - f128(1)) / (
                f128(2) * (sd * weights_noise) ** f128(2)) + np.log(weights_partition, dtype=f128)
    log_term_inside = scipy.special.logsumexp(list_terms_inside_exp)

    list_terms_inside_exp_correcting_term = values * correcting_mu - f128(0.5) * correcting_mu ** 2 + np.log(
        weights_partition, dtype=f128)
    log_correcting_term = scipy.special.logsumexp(list_terms_inside_exp_correcting_term)

    return max(f128(0), f128(1) - np.exp(target_eps + log_term_inside, dtype=f128)) / np.exp(log_correcting_term,
                                                                                             dtype=f128)


def Delta_Gaussian_MonteCarlo(N_MC_iterations, sd, target_eps, weights_partition, weights_noise):
    k = len(weights_partition)

    sd = f128(sd)
    target_eps = f128(target_eps)
    weights_noise = np.array(weights_noise, dtype=f128)

    # mu and sigma for importance sampling
    mu_0 = (f128(2) * (sd * weights_noise) ** 2 * target_eps + f128(1)) / (f128(2) * (sd * weights_noise))
    mu_1 = (-f128(2) * (sd * weights_noise) ** 2 * target_eps + f128(1)) / (f128(2) * (sd * weights_noise))

    # We sample from a mixture distribution: This corresponds from sampling from a standard normal, and then adding mu_0 to the i that was randomly sampled
    values_0 = np.random.normal(loc=0, scale=1, size=(N_MC_iterations, k)).astype(f128)
    values_1 = np.random.normal(loc=0, scale=1, size=(N_MC_iterations, k)).astype(f128)
    list_index = np.random.choice(range(k), p=weights_partition, size=N_MC_iterations)

    rows = range(N_MC_iterations)

    # Add mu to chosen coordinate to simulate the mixture
    values_0[rows, list_index] += mu_0[list_index]
    values_1[rows, list_index] += mu_1[list_index]

    weights_partition = np.array(weights_partition, dtype=f128)

    iteration_MC_0 = term_0_in_max_Gaussian_ProbParallel(values=values_0[0], sd=sd, target_eps=target_eps,
                                                         weights_partition=weights_partition,
                                                         weights_noise=weights_noise, correcting_mu=mu_0)
    iteration_MC_1 = term_1_in_max_Gaussian_ProbParallel(values=values_1[0], sd=sd, target_eps=target_eps,
                                                         weights_partition=weights_partition,
                                                         weights_noise=weights_noise, correcting_mu=mu_1)

    mean_0 = iteration_MC_0
    var_0 = f128(0)

    mean_1 = iteration_MC_1
    var_1 = f128(0)

    for i in range(1, N_MC_iterations):
        iteration_MC_0 = term_0_in_max_Gaussian_ProbParallel(values=values_0[i], sd=sd, target_eps=target_eps,
                                                             weights_partition=weights_partition,
                                                             weights_noise=weights_noise, correcting_mu=mu_0)
        iteration_MC_1 = term_1_in_max_Gaussian_ProbParallel(values=values_1[i], sd=sd, target_eps=target_eps,
                                                             weights_partition=weights_partition,
                                                             weights_noise=weights_noise, correcting_mu=mu_1)

        delta_MC_0 = iteration_MC_0 - mean_0
        mean_0 = mean_0 + f128(1 / i) * delta_MC_0
        var_0 = var_0 + f128((i - 1) / i) * delta_MC_0 ** f128(2)

        delta_MC_1 = iteration_MC_1 - mean_1
        mean_1 = mean_1 + f128(1 / i) * delta_MC_1
        var_1 = var_1 + f128((i - 1) / i) * delta_MC_1 ** f128(2)

    var_0 = var_0 / (N_MC_iterations - 1)
    var_1 = var_1 / (N_MC_iterations - 1)

    confidence_lvl = 0.95
    alpha = 1 - confidence_lvl
    t_value = scipy.stats.t.ppf(1 - alpha / 2, N_MC_iterations - 1)

    sd_MC_0 = t_value * np.sqrt(var_0 / N_MC_iterations, dtype=f128)
    sd_MC_1 = t_value * np.sqrt(var_1 / N_MC_iterations, dtype=f128)

    if mean_0 >= mean_1:
        return [mean_0, var_0, sd_MC_0, 0]
    else:
        return [mean_1, var_1, sd_MC_1, 1]


def calculate_sd_prob_parallel(target_eps, target_delta, partition_weights, mechanism_importance, mc_repititions = 1*10**5, start_sd=10, increase_factor_sd=5):
    sd = start_sd

    gaussian_noise_weights = (1/np.array(mechanism_importance))/sum(1/np.array(mechanism_importance))
    best_delta = 1.0

    with tqdm.tqdm(range(200)) as pbar:
        for i in pbar:
            delta, _, sd_mc_p, _ = Delta_Gaussian_MonteCarlo(mc_repititions, sd=sd, target_eps=target_eps, weights_partition=partition_weights, weights_noise=gaussian_noise_weights)
            if delta < best_delta:
                best_delta = delta
            pbar.set_postfix({"sd":sd, "best_delta":best_delta, "delta":delta, "sd_mc_p":sd_mc_p})
            if delta < target_delta:
                return sd, delta, sd_mc_p, i
            sd += increase_factor_sd
        raise Exception("Did not find a suitable sd to match configuration.")


def delta_Gaussian_parallel(sd,  weights_noise, target_eps):

    min_weight = min(weights_noise)

    mu_pld = 1/(2*(sd * min_weight)**2)
    sd_pld = 1/(sd * min_weight)**2

    return 1/2*(scipy.special.erfc((target_eps-mu_pld)/(np.sqrt(2)*sd_pld)) - np.exp(target_eps)*scipy.special.erfc((target_eps+mu_pld)/(np.sqrt(2)*sd_pld)))


def calculate_sd_parallel(target_eps, target_delta, mechanism_importance):
    sd = 1.0

    gaussian_noise_weights = (1/np.array(mechanism_importance))/sum(1/np.array(mechanism_importance))

    for i in range(10**6):
        delta = delta_Gaussian_parallel(sd=sd, target_eps=target_eps, weights_noise=gaussian_noise_weights)
        if delta < 0:
            sd += 0.1
            continue
        if delta < target_delta:
            return sd, delta
        sd += 0.01
    raise Exception("Did not find a suitable sd to match configuration.")



def invert_mechanism_importances(importances):
    t = copy.deepcopy(importances)
    for k, v in t.items():
        t[k] = 1 / v
    s = sum(t.values())
    for k, v in t.items():
        t[k] = v / s
    return t

"""Noise to add in the Gaussian mechanism
Optimal Gaussian as described in
[1] B. Balle and Y.-X. Wang,
“Improving the Gaussian mechanism for differential privacy: Analytical calibration and optimal denoising,”
Int. Conf. Mach. Learn., May 2018.
https://www.semanticscholar.org/paper/Improving-the-Gaussian-Mechanism-for-Differential-Balle-Wang/7d45ac8d29160103cd0bba76aa99b0f60f23a1cd
"""
tol_gaussian = 1E-20

def sd_Gaussian(delta, epsilon=1, sensitivity=1):
    delta0 = 1/2 - np.exp(epsilon)*norm.cdf(-np.sqrt(2*epsilon)) #norm.cdf(0) = 1/2
    if delta >= delta0:
        ##Maximizing B_plus corresponds to finding the value such that B_plus(x)=delta
        def B_plus(theta):
            if theta[0]<0:
                return 100
            return norm.cdf( np.sqrt(epsilon*theta[0]) ) - np.exp(epsilon)*norm.cdf( -np.sqrt(epsilon*(theta[0]+2)) )

        minimize_output = scipy.optimize.root(lambda x: B_plus(x)-delta, x0 = 0, tol=tol_gaussian)
        minimum_value = minimize_output['x'][0]
        alpha = np.sqrt(1+minimum_value/2)-np.sqrt(minimum_value/2)
    else:
        ##Minimizing B_minus corresponds to finding the value such that B_minus(x)=delta
        def B_minus(theta):
            if theta[0]<0:
                return 100
            return norm.cdf( -np.sqrt(epsilon*theta[0]) ) - np.exp(epsilon)*norm.cdf( -np.sqrt(epsilon*(theta[0]+2)) )

        minimize_output = scipy.optimize.root(lambda x: B_minus(x)-delta, x0 = 0, tol=tol_gaussian)
        minimum_value = minimize_output['x'][0]
        alpha = np.sqrt(1+minimum_value/2)+np.sqrt(minimum_value/2)

    return alpha*sensitivity/np.sqrt(2*epsilon)


def delta_Gaussian_weighted_average(sd, target_eps, weights_partition, weights_noise):
    delta = 0
    for weight_partition, weight_noise in zip(weights_partition,weights_noise):
        delta = delta + weight_partition*1/2*(scipy.special.erfc((-1/(2*sd*weight_noise)+target_eps*sd*weight_noise)/np.sqrt(2))
                                        - np.exp(target_eps)*scipy.special.erfc((1/(2*sd*weight_noise)+target_eps*sd*weight_noise)/np.sqrt(2)))
    return delta

def sd_Gaussian_weighted_average_old(delta, target_eps, weights_partition, weights_noise):
    minimize_output = scipy.optimize.root(lambda x: delta_Gaussian_weighted_average(x,target_eps,weights_partition,weights_noise)-delta, x0=len(weights_partition),
                                          tol=1E-11, method='lm')

    if not minimize_output['success']:
        raise ValueError(f"Optimization failed to converge for delta={delta}, k={len(weights_partition)}, {weights_noise}", minimize_output)

    return minimize_output['x'][0]


def sd_Gaussian_weighted_average(delta, target_eps, weights_partition, weights_noise):
    #objective = lambda x: np.log(delta_Gaussian_weighted_average(x, target_eps, weights_partition, weights_noise)) - np.log(delta)
    objective = lambda x: delta_Gaussian_weighted_average(x, target_eps, weights_partition, weights_noise) - delta
    """
    We use brentq for the optimal value. We need to find the lower and upper parameter.
    We do so with the following lines of code knowing that objective is decreasing with respect to its input sd.
    """
    x0 = 1  # Initial guess
    f0 = objective(x0)

    if f0 >= 0:
        # Delta is too large: increase sd
        lower = x0
        upper = x0 * 10

        for _ in range(100):
            if objective(upper) <= 0:
                break
            upper *= 10
            lower *= 10
        else:
            raise RuntimeError("Could not find an upper bracket")

    else:
        # Delta is too small: decrease sd
        upper = x0
        lower = x0 / 10

        for _ in range(100):
            if objective(lower) >= 0:
                break
            lower /= 10
            upper /= 10
        else:
            raise RuntimeError("Could not find a lower bracket")

    sd = scipy.optimize.brentq(objective, a=lower, b=upper)
    return sd

def sd_Gaussian_parallel_bounded(delta, weights_noise, target_eps):
    delta0 = 1/2 - np.exp(target_eps)*norm.cdf(-np.sqrt(2*target_eps))
    if delta >= delta0:
        ##Maximizing B_plus corresponds to finding the value such that B_plus(x)=delta
        def B_plus(theta):
            if theta[0]<0:
                return 100
            return norm.cdf( np.sqrt(target_eps*theta[0]) ) - np.exp(target_eps)*norm.cdf( -np.sqrt(target_eps*(theta[0]+2)) )

        minimize_output = scipy.optimize.root(lambda x: B_plus(x)-delta, x0 = 0, tol=tol_gaussian)
        minimum_value = minimize_output['x'][0]
        alpha = np.sqrt(1+minimum_value/2)-np.sqrt(minimum_value/2)
    else:
        ##Minimizing B_minus corresponds to finding the value such that B_minus(x)=delta
        def B_minus(theta):
            if theta[0]<0:
                return 100
            return norm.cdf( -np.sqrt(target_eps*theta[0]) ) - np.exp(target_eps)*norm.cdf( -np.sqrt(target_eps*(theta[0]+2)) )

        minimize_output = scipy.optimize.root(lambda x: B_minus(x)-delta, x0 = 0, tol=tol_gaussian)
        minimum_value = minimize_output['x'][0]
        alpha = np.sqrt(1+minimum_value/2)+np.sqrt(minimum_value/2)

    term = np.sqrt(sum(sorted([1/((weight)**2) for weight in weights_noise], reverse=True)[:2]))
    return alpha*term/np.sqrt(2*target_eps)
