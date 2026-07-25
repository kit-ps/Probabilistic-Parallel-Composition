import numpy as np
import pandas as pd
import scipy
import os
from functools import lru_cache 

"""Sequential composition: Calculate epsilon for mechanism given target epsilon"""
def calculate_eps_sequential_inverse(epsilon_weights, target_epsilon):
    return [target_epsilon*eps_weight for eps_weight in epsilon_weights]

"""Sequential composition: Calculate delta for mechanism given target delta"""
def calculate_delta_sequential_inverse(delta_weights, target_delta):
    return [target_delta*delta_weight for delta_weight in delta_weights] 

"""Parallel composition: Calculate epsilon for mechanism given target epsilon"""
def calculate_eps_parallel_inverse(epsilon_weights, target_epsilon):
    return [target_epsilon*eps_weight/max(epsilon_weights) for eps_weight in epsilon_weights]

"""Parallel composition: Calculate delta for mechanism given target delta"""
def calculate_delta_parallel_inverse(delta_weights, target_delta):
    return [target_delta*delta_weight/max(delta_weights) for delta_weight in delta_weights]

"""Parallel composition (optimal): Calculate epsilon for mechanism given target epsilon"""
def calculate_eps_parallel_inverse_opt(epsilon_weights, target_epsilon):
    return [target_epsilon]*len(epsilon_weights)

"""Parallel composition (optimal): Calculate delta for mechanism given target delta"""
def calculate_delta_parallel_inverse_opt(delta_weights, target_delta):
    return [target_delta]*len(delta_weights)

"""Probabilistic Parallel composition: Calculate epsilon for mechanism given target epsilon"""
def calculate_eps_probparallel_inverse(weights_partition, epsilon_weights, target_epsilon):
    def epsilon_inverse(theta):
        if theta[0]<0:
            return 100
        
        epsilons = [(eps_weight*theta[0]) for eps_weight in epsilon_weights]
        return np.abs(calculate_eps_probparallel(weights_partition=weights_partition, epsilons=epsilons)-target_epsilon)
    
    minimize_output = scipy.optimize.minimize(epsilon_inverse, x0 = target_epsilon, tol=1E-6)
    output_epsilon_list = [(eps_weight*minimize_output['x'][0]) for eps_weight in epsilon_weights]
    return output_epsilon_list

"""Probabilistic Parallel composition: Calculate delta for mechanism given target delta"""
def calculate_delta_probparallel_inverse(weights_partition, delta_weights, target_delta):
    def delta_inverse(theta):
        if theta[0]<0 or theta[0]>1:
            return 100

        deltas = [(delta_weight*theta[0]) for delta_weight in delta_weights]
        return np.abs(calculate_delta_probparallel(weights_partition=weights_partition, deltas=deltas)-target_delta)
    
    minimize_output = scipy.optimize.minimize(delta_inverse, x0 = target_delta, tol=1E-6)
    output_delta_list = [(delta_weight*minimize_output['x'][0]) for delta_weight in delta_weights]
    return output_delta_list

"""Probabilistic Parallel composition: Calculate epsilon for mechanism given target epsilon"""
def calculate_eps_probparallel(weights_partition, epsilons):
    final_eps = 0
    for weight, eps in zip(weights_partition,epsilons):
        final_eps = final_eps + weight*np.exp(eps)
    return np.log(final_eps)

"""Probabilistic Parallel composition: Calculate delta for mechanism given target delta"""
def calculate_delta_probparallel(weights_partition, deltas):
    final_delta = 0
    for weight, delta in zip(weights_partition,deltas):
        final_eps = final_delta + weight*delta
    return final_delta









"""Calculate epsilon after outlier-score suppression"""
@lru_cache
def calculate_eps_suppression(p_sum, eps, eps_weight_0, eps_weight_1):
    return np.log(p_sum*(np.exp(eps*eps_weight_0))+(1-p_sum)*(np.exp(eps*eps_weight_1)))

"""Calculate the inverse epsilon: 
The value such that after applying outlier-score suppression, we obtain the given epsilon"""
@lru_cache
def calculate_eps_suppression_inverse(p_sum, eps, eps_weight_0, eps_weight_1):
    def epsilon_inverse(theta):
        if theta[0]<0:
            return 100
        return np.abs(calculate_eps_suppression(p_sum=p_sum,eps=theta[0]-eps,eps_weight_0=eps_weight_0, eps_weight_1=eps_weight_1))
    
    minimize_output = scipy.optimize.minimize(epsilon_inverse, x0 = eps, tol=1E-6)
    return minimize_output['x'][0]