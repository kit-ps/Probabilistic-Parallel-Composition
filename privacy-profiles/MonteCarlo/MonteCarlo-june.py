import numpy as np
import scipy
import time
from scipy.optimize import minimize_scalar
from scipy.stats import norm
#from suppression_algorithm import *
import matplotlib.pyplot as plt

import argparse

N_CORES = 64

"""Generate basic statistics dictionary"""
def generate_basic_statistics_dictionary(df, columns, range_columns, number_elements_partition, weights_noise):
    total_element = df.shape[0]
    
    dictionary = {"columns": columns,
        "range_columns": range_columns,
        "total_element": total_element}

    #Generate weights_noise if none are given
    if weights_noise==None:
        weights_noise = [1/len(columns)]*len(columns)
    else:
        #Normalize just in case
        weights_noise = [weight/sum(weights_noise) for weight in weights_noise]

    dictionary.update({"weights_noise" : weights_noise})


    if number_elements_partition==None:
        ###Try to assign equal-sized partitions
        ##Compute Euclidean division
        b = len(columns)
        q=total_element//b
        r=total_element%b

        if r==0: #Residue is 0
            number_elements = [q]*b
        else:
            number_elements = [ q+1 for _ in range(r)] + [ q for _ in range(r,b)]
    else:
        if sum(number_elements_partition)!=total_element:
            print("ERROR: number_elements_partition introduced does not sum to the total size of database.")
            exit()
        number_elements = number_elements_partition

    weights_partition = [ k/total_element for k in number_elements]

    dictionary.update({"number_elements" : number_elements,
            "weights_partition" : weights_partition})

    #Shuffle database
    df = df.sample(frac=1).reset_index(drop=True)

    cumulative_number_elements=0
    cumulative_number_elements_list=[0]
    for k in number_elements:
        cumulative_number_elements = cumulative_number_elements + k
        cumulative_number_elements_list.append(cumulative_number_elements)

    #For every column, save the basic statistics and generate the subpart and its statistics
    
    for column,index_for_indices_list in zip(columns,range(len(columns))):
        counts=df[column].value_counts()

        dictionary.update({"counts_"+column : counts})

        df_column = []
        for index in range(cumulative_number_elements_list[index_for_indices_list], cumulative_number_elements_list[index_for_indices_list+1]): 
            df_column.append(df[column].iloc[index])
        df_column = pd.DataFrame({column:df_column})

        #Compute statistics
        part_counts=df_column[column].value_counts()

        dictionary.update({"part_counts_"+column : part_counts})

    return dictionary

def Delta_Gaussian_MonteCarlo(N_MC_iterations, sd, target_eps, weights_partition, weights_noise):   
    k = len(weights_partition)

    sd = f128(sd)
    target_eps = f128(target_eps)
    #weights_partition = np.array(weights_partition, dtype=f128)
    weights_noise = np.array(weights_noise, dtype=f128)

    #mu and sigma for importance sampling
    mu_0 = (f128(2)*(sd*weights_noise)**2*target_eps+f128(1))/(f128(2)*(sd*weights_noise))
    mu_1 = (-f128(2)*(sd*weights_noise)**2*target_eps+f128(1))/(f128(2)*(sd*weights_noise))

    #sigma_0 = np.sqrt(f128(10))*sd*np.maximum(f128(0.1),weights_noise) 
    #sigma_1 = np.sqrt(f128(10))*sd*np.maximum(f128(0.1),weights_noise)

    #mu = f128(1)/(sd*weights_noise)

    #Run values beforehand (run normal standard, to scale afterwards)

    #We sample from a mixture distribution: This corresponds from sampling from a standard normal, and then adding mu_0 to the i that was randomly sampled
    values_0 = np.random.normal(loc=0,scale=1,size=(N_MC_iterations,k)).astype(f128)
    values_1 = np.random.normal(loc=0,scale=1,size=(N_MC_iterations,k)).astype(f128)
    list_index = np.random.choice(range(k), p=weights_partition, size=N_MC_iterations) 

    #values_0 = list_values_0.copy()
    #values_1 = list_values_1.copy()

    rows = range(N_MC_iterations)

    #Add mu to chosen coordinate to simulate the mixture 
    values_0[rows, list_index] += mu_0[list_index]
    values_1[rows, list_index] += mu_1[list_index]

    weights_partition = np.array(weights_partition, dtype=f128)

    #Compute first iteration
    #values_0 = list_values[0]
    #values_1 = list_values[0]
    #Add mu to chosen coordinate to simulate the mixture 
    #idx = list_index[0]
    #values_0[idx] = values_0[idx] + mu_0[idx]
    #values_1[idx] = values_1[idx] + mu_1[idx]

    iteration_MC_0 = term_0_in_max_Gaussian_ProbParallel(values=values_0[0], sd=sd, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)
    iteration_MC_1 = term_1_in_max_Gaussian_ProbParallel(values=values_1[0], sd=sd, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_1)

    mean_0 = iteration_MC_0
    var_0 = f128(0)

    mean_1 = iteration_MC_1
    var_1 = f128(0)
    
    #list_MC_0=[]
    #list_MC_1=[]
    for i in range(1,N_MC_iterations):
        #values_0 = list_values[i]
        #values_1 = list_values[i]
        #Add mu to chosen coordinate to simulate the mixture 
        #idx = list_index[i]
        #values_0[idx] = values_0[idx] + mu_0[idx]
        #values_1[idx] = values_1[idx] + mu_1[idx]

        iteration_MC_0 = term_0_in_max_Gaussian_ProbParallel(values=values_0[i], sd=sd, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)
        iteration_MC_1 = term_1_in_max_Gaussian_ProbParallel(values=values_1[i], sd=sd, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_1)

        #list_MC_0.append(iteration_MC[0])
        #list_MC_1.append(iteration_MC[1])

        delta_MC_0 = iteration_MC_0 - mean_0
        mean_0 = mean_0 + f128(1/i)*delta_MC_0
        var_0 = var_0 + f128((i-1)/i)*delta_MC_0**f128(2)

        delta_MC_1 = iteration_MC_1 - mean_1
        mean_1 = mean_1 + f128(1/i)*delta_MC_1
        var_1 = var_1 + f128((i-1)/i)*delta_MC_1**f128(2)

    #mean_0 = np.mean(list_MC_0)
    #mean_1 = np.mean(list_MC_1)
    
    #var_0 = np.var(list_MC_0)
    #var_1 = np.var(list_MC_1)

    var_0 = var_0/(N_MC_iterations-1)
    var_1 = var_1/(N_MC_iterations-1)

    confidence_lvl = 0.95
    alpha = 1 - confidence_lvl
    t_value = scipy.stats.t.ppf(1-alpha/2, N_MC_iterations-1)

    sd_MC_0 = t_value*np.sqrt(var_0/N_MC_iterations, dtype=f128)
    sd_MC_1 = t_value*np.sqrt(var_1/N_MC_iterations, dtype=f128)

    if mean_0>=mean_1:
        return [mean_0,var_0,sd_MC_0,0]
    else:
        return [mean_1,var_1,sd_MC_1,1]


"""Noise to add in the Gaussian mechanism
Optimal Gaussian as described in
[1] B. Balle and Y.-X. Wang, 
“Improving the Gaussian mechanism for differential privacy: Analytical calibration and optimal denoising,” 
Int. Conf. Mach. Learn., May 2018. 
https://www.semanticscholar.org/paper/Improving-the-Gaussian-Mechanism-for-Differential-Balle-Wang/7d45ac8d29160103cd0bba76aa99b0f60f23a1cd
"""
tol_gaussian = 1E-20

#@lru_cache
def sd_Gaussian(delta, weights_noise, target_eps):
    delta0 = 1/2 - np.exp(target_eps)*norm.cdf(-np.sqrt(2*target_eps)) #norm.cdf(0) = 1/2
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

    #weights_noise = statistics_dict.get("weights_noise")

    term = np.sqrt(sum([1/(weight)**2 for weight in weights_noise]))
    return alpha*term/np.sqrt(2*target_eps)

def delta_Gaussian_sequential(sd, weights_noise, target_eps):
    #weights_noise = statistics_dict.get("weights_noise")

    mu_pld = sum([1/(2*(sd*weight)**2) for weight in weights_noise])
    sd_pld = np.sqrt(sum([(1/(sd*weight))**2 for weight in weights_noise]))

    return 1/2*(scipy.special.erfc((target_eps-mu_pld)/(np.sqrt(2)*sd_pld)) - np.exp(target_eps)*scipy.special.erfc((target_eps+mu_pld)/(np.sqrt(2)*sd_pld)))

##Test
#for delta in [10**(-i) for i in range(10)]:
#    sd = sd_Gaussian(delta, [0.1,0.7,0.2], 2)
#    print(delta, delta_Gaussian_sequential(sd, [0.1,0.7,0.2], 2))

noise_mechanism_seq = np.random.gaussian(loc=0, scale=b_seq, size=(MC_iterations))
noise_mechanism_probparallel = np.random.gaussian(loc=0, scale=b_probparallel, size=(MC_iterations))

#Run iteration one time
database = np.random.normal(loc=mean_database,scale=sd_database,size=(n))
iteration_seq = np.abs(noise_mechanism_seq[0])
iteration_probparallel = np.abs(database[:n_parts[j]].mean() + noise_mechanism_probparallel[0] - database.mean())

mean_seq = iteration_seq
var_seq = 0

mean_probparallel = iteration_probparallel
var_probparallel = 0

for i in range(1,MC_iterations):
    database = np.random.normal(loc=mean_database,scale=sd_database,size=(n))

    iteration_seq = np.abs(noise_mechanism_seq[i])
    iteration_probparallel = np.abs(database[:n_parts[j]].mean() + noise_mechanism_probparallel[i] - database.mean())

    delta_seq = iteration_seq - mean_seq
    mean_seq = mean_seq + (1/i)*delta_seq
    var_seq = var_seq + ((i-1)/i)*delta_seq**2

    delta_probparallel = iteration_probparallel - mean_probparallel 
    mean_probparallel = mean_probparallel + (1/i)*delta_probparallel 
    var_probparallel = var_probparallel + ((i-1)/i)*delta_probparallel**2

var_seq=var_seq/(MC_iterations-1)
var_probparallel=var_probparallel/(MC_iterations-1)

expected_value_laplace_mean_bounded_seq = b_seq
expected_value_laplace_mean_bounded_probparallel = expected_value_laplace_mean_bounded(b_probparallel, sd_database)

variance_laplace_mean_bounded_seq = b_seq**2
variance_laplace_mean_bounded_probparallel = 2*b_probparallel**2 + sd_database**2 - expected_value_laplace_mean_bounded_probparallel**2

confidence_lvl = 0.95
alpha = 1 - confidence_lvl
t_value = stats.t.ppf(1-alpha/2, MC_iterations-1)

sd_MC_seq = t_value*np.sqrt(variance_laplace_mean_bounded_seq/MC_iterations)
sd_MC_probparallel = t_value*np.sqrt(variance_laplace_mean_bounded_probparallel/MC_iterations)

