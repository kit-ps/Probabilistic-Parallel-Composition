import numpy as np
import scipy

f128 = np.float128

##### Gaussian computation
def term_0_in_max_Gaussian_ProbParallel(values, sd, target_eps, weights_partition, weights_noise, correcting_mu):
    list_terms_inside_exp = (f128(2)*sd*weights_noise*values-f128(1))/(f128(2)*(sd*weights_noise)**f128(2)) + np.log(weights_partition,dtype=f128)
    log_term_inside = scipy.special.logsumexp(list_terms_inside_exp)

    list_terms_inside_exp_correcting_term = values*correcting_mu - f128(0.5)*correcting_mu**2 + np.log(weights_partition,dtype=f128)
    log_correcting_term = scipy.special.logsumexp(list_terms_inside_exp_correcting_term)

    return max(f128(0), np.exp(log_term_inside, dtype=f128) - np.exp(target_eps, dtype=f128))/np.exp(log_correcting_term,dtype=f128)

def term_1_in_max_Gaussian_ProbParallel(values, sd, target_eps, weights_partition, weights_noise, correcting_mu):
    list_terms_inside_exp = (f128(2)*sd*weights_noise*values-f128(1))/(f128(2)*(sd*weights_noise)**f128(2)) + np.log(weights_partition,dtype=f128)
    log_term_inside = scipy.special.logsumexp(list_terms_inside_exp)

    list_terms_inside_exp_correcting_term = values*correcting_mu - f128(0.5)*correcting_mu**2 + np.log(weights_partition,dtype=f128)
    log_correcting_term = scipy.special.logsumexp(list_terms_inside_exp_correcting_term)

    return max(f128(0), f128(1) - np.exp(target_eps + log_term_inside, dtype=f128))/np.exp(log_correcting_term,dtype=f128)

def Delta_Gaussian_MonteCarlo(N_MC_samples, sd, target_eps, weights_partition, weights_noise):   
    k = len(weights_partition)

    sd = f128(sd)
    target_eps = f128(target_eps)
    weights_noise = np.array(weights_noise, dtype=f128)

    #mu and sigma for importance sampling
    mu_0 = (f128(2)*(sd*weights_noise)**2*target_eps+f128(1))/(f128(2)*(sd*weights_noise))
    mu_1 = (-f128(2)*(sd*weights_noise)**2*target_eps+f128(1))/(f128(2)*(sd*weights_noise))

    #Run values beforehand (run normal standard, to scale afterwards)

    #We sample from a mixture distribution: This corresponds from sampling from a standard normal, and then adding mu_0 to the i that was randomly sampled
    values_0 = np.random.normal(loc=0,scale=1,size=(N_MC_samples,k)).astype(f128)
    values_1 = np.random.normal(loc=0,scale=1,size=(N_MC_samples,k)).astype(f128)
    list_index = np.random.choice(range(k), p=weights_partition, size=N_MC_samples) 

    rows = range(N_MC_samples)

    #Add mu to chosen coordinate to simulate the mixture 
    values_0[rows, list_index] += mu_0[list_index]
    values_1[rows, list_index] += mu_1[list_index]

    weights_partition = np.array(weights_partition, dtype=f128)

    iteration_MC_0 = term_0_in_max_Gaussian_ProbParallel(values=values_0[0], sd=sd, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)
    iteration_MC_1 = term_1_in_max_Gaussian_ProbParallel(values=values_1[0], sd=sd, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_1)

    mean_0 = iteration_MC_0
    var_0 = f128(0)

    mean_1 = iteration_MC_1
    var_1 = f128(0)
    
    for i in range(1,N_MC_samples):
        iteration_MC_0 = term_0_in_max_Gaussian_ProbParallel(values=values_0[i], sd=sd, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)
        iteration_MC_1 = term_1_in_max_Gaussian_ProbParallel(values=values_1[i], sd=sd, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_1)

        delta_MC_0 = iteration_MC_0 - mean_0
        mean_0 = mean_0 + f128(1/i)*delta_MC_0
        var_0 = var_0 + f128((i-1)/i)*delta_MC_0**f128(2)

        delta_MC_1 = iteration_MC_1 - mean_1
        mean_1 = mean_1 + f128(1/i)*delta_MC_1
        var_1 = var_1 + f128((i-1)/i)*delta_MC_1**f128(2)

    var_0 = var_0/(N_MC_samples-1)
    var_1 = var_1/(N_MC_samples-1)

    confidence_lvl = 0.99
    alpha = 1 - confidence_lvl
    t_value = scipy.stats.t.ppf(1-alpha/2, N_MC_samples-1)

    sd_MC_0 = t_value*np.sqrt(var_0/N_MC_samples, dtype=f128)
    sd_MC_1 = t_value*np.sqrt(var_1/N_MC_samples, dtype=f128)

    if mean_0>=mean_1:
        return [mean_0,var_0,sd_MC_0,0]
    else:
        return [mean_1,var_1,sd_MC_1,1]

def delta_Gaussian_weighted_average(sd, target_eps, weights_partition, weights_noise):
    delta = 0
    for weight_partition, weight_noise in zip(weights_partition,weights_noise):
        term_1 = (-1/(2*sd*weight_noise)+target_eps*sd*weight_noise)/np.sqrt(2)
        term_2 = (1/(2*sd*weight_noise)+target_eps*sd*weight_noise)/np.sqrt(2)

        term_to_add = weight_partition*1/2*(scipy.special.erfc(term_1) - np.exp(target_eps)*scipy.special.erfc(term_2))

        delta = delta + term_to_add
    return delta




####Fast Gaussian computation
def Fast_term_0_in_max_Gaussian_ProbParallel(values, exp_target_eps, sd_w, half_inv_sd_w, correcting_mu, half_mu_sq, log_weights_partition):
    list_terms_inside_exp = (f128(2)*sd_w*values-f128(1))*half_inv_sd_w + log_weights_partition
    log_term_inside = scipy.special.logsumexp(list_terms_inside_exp, axis=1)

    list_terms_inside_exp_correcting_term = values*correcting_mu - half_mu_sq + log_weights_partition
    log_correcting_term = scipy.special.logsumexp(list_terms_inside_exp_correcting_term, axis=1)

    return np.maximum(f128(0), np.exp(log_term_inside, dtype=f128) - exp_target_eps)/np.exp(log_correcting_term,dtype=f128)

def Fast_term_1_in_max_Gaussian_ProbParallel(values, exp_target_eps, sd_w, half_inv_sd_w, correcting_mu, half_mu_sq, log_weights_partition):
    list_terms_inside_exp = (f128(2)*sd_w*values-f128(1))*half_inv_sd_w + log_weights_partition
    log_term_inside = scipy.special.logsumexp(list_terms_inside_exp, axis=1)

    list_terms_inside_exp_correcting_term = values*correcting_mu - half_mu_sq + log_weights_partition
    log_correcting_term = scipy.special.logsumexp(list_terms_inside_exp_correcting_term, axis=1)

    return np.maximum(f128(0), f128(1) - exp_target_eps*np.exp(log_term_inside, dtype=f128))/np.exp(log_correcting_term,dtype=f128)

def Fast_Delta_Gaussian_MonteCarlo(N_MC_samples, sd, target_eps, weights_partition, weights_noise, target_chunk_elements=4_000_000):   
    k = len(weights_partition)

    sd = f128(sd)
    target_eps = f128(target_eps)
    weights_noise = np.array(weights_noise, dtype=f128)

    ##Precompute some constants
    exp_target_eps = np.exp(target_eps, dtype=f128)
    log_weights_partition = np.log(weights_partition, dtype=f128)
    sd_w = sd*weights_noise
    half_inv_sd_w = f128(0.5)/(sd_w**2)

    #mu and sigma for importance sampling
    mu_0 = (f128(2)*(sd_w)**2*target_eps+f128(1))/(f128(2)*(sd_w))
    mu_1 = (-f128(2)*(sd_w)**2*target_eps+f128(1))/(f128(2)*(sd_w))
    half_mu_0_sq = f128(0.5)*(mu_0**2)
    half_mu_1_sq = f128(0.5)*(mu_1**2)

    #Set optimal batch size
    batch_size = max(1, min(N_MC_samples, target_chunk_elements // k))

    res_0 = np.empty(N_MC_samples, dtype=f128)
    res_1 = np.empty(N_MC_samples, dtype=f128)
    
    for start in range(0,N_MC_samples,batch_size):
        end = min(start + batch_size, N_MC_samples)
        n = end - start
        rows = np.arange(n)

        values_0 = np.random.normal(loc=0,scale=1,size=(n,k)).astype(f128)
        values_1 = np.random.normal(loc=0,scale=1,size=(n,k)).astype(f128)
        list_index = np.random.choice(k, p=weights_partition, size=n) 

        #Add mu to chosen coordinate to simulate the mixture 
        values_0[rows, list_index] += mu_0[list_index]
        values_1[rows, list_index] += mu_1[list_index]

        res_0[start:end] = Fast_term_0_in_max_Gaussian_ProbParallel(values=values_0, exp_target_eps=exp_target_eps, sd_w=sd_w, half_inv_sd_w=half_inv_sd_w, correcting_mu=mu_0, half_mu_sq=half_mu_0_sq, log_weights_partition=log_weights_partition)
        res_1[start:end] = Fast_term_1_in_max_Gaussian_ProbParallel(values=values_1, exp_target_eps=exp_target_eps, sd_w=sd_w, half_inv_sd_w=half_inv_sd_w, correcting_mu=mu_1, half_mu_sq=half_mu_1_sq, log_weights_partition=log_weights_partition)

    mean_0 = np.mean(res_0, dtype=f128)
    var_0 = np.var(res_0, ddof=1, dtype=f128)

    mean_1 = np.mean(res_1, dtype=f128)
    var_1 = np.var(res_1, ddof=1, dtype=f128)

    confidence_lvl = 0.99
    alpha = 1 - confidence_lvl
    t_value = scipy.stats.t.ppf(1-alpha/2, N_MC_samples-1)

    sd_MC_0 = t_value*np.sqrt(var_0/N_MC_samples, dtype=f128)
    sd_MC_1 = t_value*np.sqrt(var_1/N_MC_samples, dtype=f128)

    if mean_0>=mean_1:
        return [mean_0,var_0,sd_MC_0,0]
    else:
        return [mean_1,var_1,sd_MC_1,1]

def Fast_delta_Gaussian_weighted_average(sd, target_eps, weights_partition, weights_noise):
    weights_partition = np.array(weights_partition)
    weights_noise = np.array(weights_noise)

    term_1 = (-1/(2*sd*weights_noise)+target_eps*sd*weights_noise)/np.sqrt(2)
    term_2 = (1/(2*sd*weights_noise)+target_eps*sd*weights_noise)/np.sqrt(2)

    list_of_terms = weights_partition*1/2*(scipy.special.erfc(term_1) - np.exp(target_eps)*scipy.special.erfc(term_2))
    return np.sum(list_of_terms)


####Fast Gaussian computation (case where p_i=1/k and w_i=1)
def Fast_equal_term_0_in_max_Gaussian_ProbParallel(values, exp_target_eps, sd, half_inv_sd, correcting_mu, half_mu_sq, log_k):
    list_terms_inside_exp = (f128(2)*sd*values-f128(1))*half_inv_sd
    log_term_inside = log_k + scipy.special.logsumexp(list_terms_inside_exp, axis=1)

    list_terms_inside_exp_correcting_term = values*correcting_mu - half_mu_sq
    log_correcting_term = log_k + scipy.special.logsumexp(list_terms_inside_exp_correcting_term, axis=1)

    return np.maximum(f128(0), np.exp(log_term_inside, dtype=f128) - exp_target_eps)/np.exp(log_correcting_term,dtype=f128)

def Fast_equal_term_1_in_max_Gaussian_ProbParallel(values, exp_target_eps, sd, half_inv_sd, correcting_mu, half_mu_sq, log_k):
    list_terms_inside_exp = (f128(2)*sd*values-f128(1))*half_inv_sd
    log_term_inside = log_k + scipy.special.logsumexp(list_terms_inside_exp, axis=1)

    list_terms_inside_exp_correcting_term = values*correcting_mu - half_mu_sq
    log_correcting_term = log_k + scipy.special.logsumexp(list_terms_inside_exp_correcting_term, axis=1)

    return np.maximum(f128(0), f128(1) - exp_target_eps*np.exp(log_term_inside, dtype=f128))/np.exp(log_correcting_term,dtype=f128)

def Fast_equal_Delta_Gaussian_MonteCarlo(N_MC_samples, sd, target_eps, k, target_chunk_elements=4_000_000):   
    sd = f128(sd)
    target_eps = f128(target_eps)

    ##Precompute some constants
    exp_target_eps = np.exp(target_eps, dtype=f128)
    log_k = np.log(1/k, dtype=f128)
    half_inv_sd = f128(0.5)/(sd**2)

    #mu and sigma for importance sampling
    mu_0 = (f128(2)*(sd**2)*target_eps+f128(1))/(f128(2)*(sd))
    mu_1 = (-f128(2)*(sd**2)*target_eps+f128(1))/(f128(2)*(sd))
    half_mu_0_sq = f128(0.5)*(mu_0**2)
    half_mu_1_sq = f128(0.5)*(mu_1**2)

    #Set optimal batch size
    batch_size = max(1, min(N_MC_samples, target_chunk_elements // k))

    res_0 = np.empty(N_MC_samples, dtype=f128)
    res_1 = np.empty(N_MC_samples, dtype=f128)
    
    for start in range(0,N_MC_samples,batch_size):
        end = min(start + batch_size, N_MC_samples)
        n = end - start
        rows = np.arange(n)

        values_0 = np.random.normal(loc=0,scale=1,size=(n,k)).astype(f128)
        values_1 = np.random.normal(loc=0,scale=1,size=(n,k)).astype(f128)
        list_index = np.random.randint(0, k, size=n) 

        #Add mu to chosen coordinate to simulate the mixture 
        values_0[rows, list_index] += mu_0
        values_1[rows, list_index] += mu_1

        res_0[start:end] = Fast_equal_term_0_in_max_Gaussian_ProbParallel(values=values_0, exp_target_eps=exp_target_eps, sd=sd, half_inv_sd=half_inv_sd, correcting_mu=mu_0, half_mu_sq=half_mu_0_sq, log_k=log_k)
        res_1[start:end] = Fast_equal_term_1_in_max_Gaussian_ProbParallel(values=values_1, exp_target_eps=exp_target_eps, sd=sd, half_inv_sd=half_inv_sd, correcting_mu=mu_1, half_mu_sq=half_mu_1_sq, log_k=log_k)

    mean_0 = np.mean(res_0, dtype=f128)
    var_0 = np.var(res_0, ddof=1, dtype=f128)

    mean_1 = np.mean(res_1, dtype=f128)
    var_1 = np.var(res_1, ddof=1, dtype=f128)

    confidence_lvl = 0.99
    alpha = 1 - confidence_lvl
    t_value = scipy.stats.t.ppf(1-alpha/2, N_MC_samples-1)

    sd_MC_0 = t_value*np.sqrt(var_0/N_MC_samples, dtype=f128)
    sd_MC_1 = t_value*np.sqrt(var_1/N_MC_samples, dtype=f128)

    if mean_0>=mean_1:
        return [mean_0,var_0,sd_MC_0,0]
    else:
        return [mean_1,var_1,sd_MC_1,1]




####Laplace computation
def term_0_in_max_Laplace_ProbParallel(values, b, target_eps, weights_partition, weights_noise, correcting_mu):
    list_terms_inside_exp = -np.absolute(values-correcting_mu,dtype=f128) + np.absolute(values,dtype=f128) + np.log(weights_partition,dtype=f128)
    log_term_inside = scipy.special.logsumexp(list_terms_inside_exp)

    return max(f128(0), f128(1) - np.exp(target_eps, dtype=f128)/np.exp(log_term_inside))

def term_1_in_max_Laplace_ProbParallel(values, b, target_eps, weights_partition, weights_noise, correcting_mu):
    list_terms_inside_exp = -np.absolute(values-correcting_mu,dtype=f128) + np.absolute(values,dtype=f128) + np.log(weights_partition,dtype=f128)
    log_term_inside = scipy.special.logsumexp(list_terms_inside_exp)

    return max(f128(0), f128(1) - np.exp(target_eps, dtype=f128)*np.exp(log_term_inside))

def Delta_Laplace_MonteCarlo(N_MC_samples, b, target_eps, weights_partition, weights_noise):   
    k = len(weights_partition)

    b = f128(b)
    target_eps = f128(target_eps)
    weights_noise = np.array(weights_noise, dtype=f128)

    #mu and sigma for importance sampling
    mu_0 = (1/(b*weights_noise))

    #Run values beforehand (run normal standard, to scale afterwards)

    #We sample from a mixture distribution: This corresponds from sampling from a laplace Lap(0,1), and then adding mu_0 to the i that was randomly sampled
    values_0 = np.random.laplace(loc=0,scale=1,size=(N_MC_samples,k)).astype(f128)
    values_1 = np.random.laplace(loc=0,scale=1,size=(N_MC_samples,k)).astype(f128)
    list_index = np.random.choice(range(k), p=weights_partition, size=N_MC_samples) 


    rows = range(N_MC_samples)

    #Add mu to chosen coordinate to simulate the mixture to values_0 
    values_0[rows, list_index] += mu_0[list_index]

    weights_partition = np.array(weights_partition, dtype=f128)

    iteration_MC_0 = term_0_in_max_Laplace_ProbParallel(values=values_0[0], b=b, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)
    iteration_MC_1 = term_1_in_max_Laplace_ProbParallel(values=values_1[0], b=b, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)

    mean_0 = iteration_MC_0
    var_0 = f128(0)

    mean_1 = iteration_MC_1
    var_1 = f128(0)
    
    for i in range(1,N_MC_samples):
        iteration_MC_0 = term_0_in_max_Laplace_ProbParallel(values=values_0[i], b=b, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)
        iteration_MC_1 = term_1_in_max_Laplace_ProbParallel(values=values_1[i], b=b, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)

        delta_MC_0 = iteration_MC_0 - mean_0
        mean_0 = mean_0 + f128(1/i)*delta_MC_0
        var_0 = var_0 + f128((i-1)/i)*delta_MC_0**f128(2)

        delta_MC_1 = iteration_MC_1 - mean_1
        mean_1 = mean_1 + f128(1/i)*delta_MC_1
        var_1 = var_1 + f128((i-1)/i)*delta_MC_1**f128(2)

    var_0 = var_0/(N_MC_samples-1)
    var_1 = var_1/(N_MC_samples-1)

    confidence_lvl = 0.99
    alpha = 1 - confidence_lvl
    t_value = scipy.stats.t.ppf(1-alpha/2, N_MC_samples-1)

    sd_MC_0 = t_value*np.sqrt(var_0/N_MC_samples, dtype=f128)
    sd_MC_1 = t_value*np.sqrt(var_1/N_MC_samples, dtype=f128)

    if mean_0>=mean_1:
        return [mean_0,var_0,sd_MC_0,0]
    else:
        return [mean_1,var_1,sd_MC_1,1]


def delta_Laplace_weighted_average(b, target_eps, weights_partition, weights_noise):
    delta = 0
    for weight_partition, weight_noise in zip(weights_partition,weights_noise):
        if target_eps <= -1/(b*weight_noise):
            delta = delta + weight_partition*(1-np.exp(target_eps))
        elif target_eps >= 1/(b*weight_noise):
            delta = delta
        else: 
            delta = delta + weight_partition*(1 - np.exp(target_eps/2 - 1/(2*b*weight_noise)))
    return delta




####Fast Laplace computation
def Fast_term_0_in_max_Laplace_ProbParallel(values, exp_target_eps, log_weights_partition, correcting_mu):
    list_terms_inside_exp = -np.absolute(values-correcting_mu,dtype=f128) + np.absolute(values,dtype=f128) + log_weights_partition
    log_term_inside = -scipy.special.logsumexp(list_terms_inside_exp, axis=1)

    return np.maximum(f128(0), f128(1) - exp_target_eps*np.exp(log_term_inside))

def Fast_term_1_in_max_Laplace_ProbParallel(values, exp_target_eps, log_weights_partition, correcting_mu):
    list_terms_inside_exp = -np.absolute(values-correcting_mu,dtype=f128) + np.absolute(values,dtype=f128) + log_weights_partition
    log_term_inside = scipy.special.logsumexp(list_terms_inside_exp, axis=1)

    return np.maximum(f128(0), f128(1) - exp_target_eps*np.exp(log_term_inside))

def Fast_Delta_Laplace_MonteCarlo(N_MC_samples, b, target_eps, weights_partition, weights_noise, target_chunk_elements=4_000_000):   
    k = len(weights_partition)

    b = f128(b)
    target_eps = f128(target_eps)
    weights_noise = np.array(weights_noise, dtype=f128)

    ##Precompute some constants
    exp_target_eps = np.exp(target_eps, dtype=f128)
    log_weights_partition = np.log(weights_partition, dtype=f128)

    #mu and sigma for importance sampling
    mu_0 = f128(1)/(b*weights_noise)

    #Set optimal batch size
    batch_size = max(1, min(N_MC_samples, target_chunk_elements // k))

    res_0 = np.empty(N_MC_samples, dtype=f128)
    res_1 = np.empty(N_MC_samples, dtype=f128)

    for start in range(0,N_MC_samples,batch_size):
        end = min(start + batch_size, N_MC_samples)
        n = end - start
        rows = np.arange(n)

        values_0 = np.random.laplace(loc=0,scale=1,size=(n,k)).astype(f128)
        values_1 = np.random.laplace(loc=0,scale=1,size=(n,k)).astype(f128)
        list_index = np.random.choice(k, p=weights_partition, size=n) 

        #Add mu to chosen coordinate to simulate the mixture 
        values_0[rows, list_index] += mu_0[list_index]

        res_0[start:end] = Fast_term_0_in_max_Laplace_ProbParallel(values=values_0, exp_target_eps=exp_target_eps, correcting_mu=mu_0, log_weights_partition=log_weights_partition)
        res_1[start:end] = Fast_term_1_in_max_Laplace_ProbParallel(values=values_1, exp_target_eps=exp_target_eps, correcting_mu=mu_0, log_weights_partition=log_weights_partition)

    mean_0 = np.mean(res_0, dtype=f128)
    var_0 = np.var(res_0, ddof=1, dtype=f128)

    mean_1 = np.mean(res_1, dtype=f128)
    var_1 = np.var(res_1, ddof=1, dtype=f128)

    confidence_lvl = 0.99
    alpha = 1 - confidence_lvl
    t_value = scipy.stats.t.ppf(1-alpha/2, N_MC_samples-1)

    sd_MC_0 = t_value*np.sqrt(var_0/N_MC_samples, dtype=f128)
    sd_MC_1 = t_value*np.sqrt(var_1/N_MC_samples, dtype=f128)

    if mean_0>=mean_1:
        return [mean_0,var_0,sd_MC_0,0]
    else:
        return [mean_1,var_1,sd_MC_1,1]


def Fast_delta_Laplace_weighted_average(b, target_eps, weights_partition, weights_noise):
    weights_partition = np.array(weights_partition)
    weights_noise = np.array(weights_noise)

    #delta of Laplace coincides with the maximum of 0, weights_partition*(1-np.exp(target_eps)) and weights_partition*(1 - np.exp(target_eps/2 - 1/(2*b*weights_noise)))
    max_0_and_constantterm = max(0,1-np.exp(target_eps))
    terms_in_sum = weights_partition*np.maximum(max_0_and_constantterm, (1 - np.exp(target_eps/2 - 1/(2*b*weights_noise))))

    return np.sum(terms_in_sum)


## Inverse function (find root of objective)
MAX_ITER_INTERVAL_SEARCH_UPPER = 500
MAX_ITER_INTERVAL_SEARCH_LOWER = 50
def find_sd(objective, name):
    """
    We use brentq for the optimal value. We need to find the lower and upper parameter.
    We do so with the following lines of code knowing that objective is decreasing with respect to its input sd.
    """
    x0 = 1  # Initial guess
    f0 = objective(x0)

    if f0>=0:
        # Delta is too large: increase sd
        lower = x0
        upper = x0*10

        try:
            for _ in range(MAX_ITER_INTERVAL_SEARCH_UPPER):
                if objective(upper)<=0:
                    break
                upper*=10
                lower*=10
            else:
                raise RuntimeError("Could not find an upper bracket")
        except Exception as e:
            #Upper bracket search fails: print sd=inf
            #print(f"Upper bracket fail {name} because {e}")
            sd = np.inf

            return sd

    else:
        # Delta is too small: decrease sd
        upper = x0
        lower = x0/10

        try: 
            for _ in range(MAX_ITER_INTERVAL_SEARCH_LOWER):
                if objective(lower)>=0:
                    break
                lower/=10
                upper/=10
            else:
                raise RuntimeError("Could not find a lower bracket")
        except Exception as e:
            #Lower bracket search fails: print sd=0
            #print(f"Lower bracket fail {name} because {e}")
            sd = 0

            return sd

    try:
        sd = scipy.optimize.brentq(objective, a=lower, b=upper)
    except Exception as e:
        #print(f"Skipping function {name}: {e}")
        sd = np.inf
    return sd