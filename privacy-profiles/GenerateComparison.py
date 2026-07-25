import numpy as np
import scipy
import os
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype'] = 42  #Embed TTF fonts as Type 42
plt.rcParams['ps.fonttype'] = 42

import argparse

from collections.abc import Sequence
from absl import app
import balls_and_bins
import dpsgd_bounds
import pandas as pd

from multiprocessing import Pool

N_MC_iterations=500_000

f128 = np.float128

folder_name = "Plots"
# If folder does not exist, create the folder
if not os.path.exists(folder_name):
    os.makedirs(folder_name)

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

def Delta_Gaussian_MonteCarlo(N_MC_iterations, sd, target_eps, weights_partition, weights_noise):   
    k = len(weights_partition)

    sd = f128(sd)
    target_eps = f128(target_eps)
    weights_noise = np.array(weights_noise, dtype=f128)

    #mu and sigma for importance sampling
    mu_0 = (f128(2)*(sd*weights_noise)**2*target_eps+f128(1))/(f128(2)*(sd*weights_noise))
    mu_1 = (-f128(2)*(sd*weights_noise)**2*target_eps+f128(1))/(f128(2)*(sd*weights_noise))

    #Run values beforehand (run normal standard, to scale afterwards)

    #We sample from a mixture distribution: This corresponds from sampling from a standard normal, and then adding mu_0 to the i that was randomly sampled
    values_0 = np.random.normal(loc=0,scale=1,size=(N_MC_iterations,k)).astype(f128)
    values_1 = np.random.normal(loc=0,scale=1,size=(N_MC_iterations,k)).astype(f128)
    list_index = np.random.choice(range(k), p=weights_partition, size=N_MC_iterations) 

    rows = range(N_MC_iterations)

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
    
    for i in range(1,N_MC_iterations):
        iteration_MC_0 = term_0_in_max_Gaussian_ProbParallel(values=values_0[i], sd=sd, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)
        iteration_MC_1 = term_1_in_max_Gaussian_ProbParallel(values=values_1[i], sd=sd, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_1)

        delta_MC_0 = iteration_MC_0 - mean_0
        mean_0 = mean_0 + f128(1/i)*delta_MC_0
        var_0 = var_0 + f128((i-1)/i)*delta_MC_0**f128(2)

        delta_MC_1 = iteration_MC_1 - mean_1
        mean_1 = mean_1 + f128(1/i)*delta_MC_1
        var_1 = var_1 + f128((i-1)/i)*delta_MC_1**f128(2)

    var_0 = var_0/(N_MC_iterations-1)
    var_1 = var_1/(N_MC_iterations-1)

    confidence_lvl = 0.99
    alpha = 1 - confidence_lvl
    t_value = scipy.stats.t.ppf(1-alpha/2, N_MC_iterations-1)

    sd_MC_0 = t_value*np.sqrt(var_0/N_MC_iterations, dtype=f128)
    sd_MC_1 = t_value*np.sqrt(var_1/N_MC_iterations, dtype=f128)

    if mean_0>=mean_1:
        return [mean_0,var_0,sd_MC_0,0]
    else:
        return [mean_1,var_1,sd_MC_1,1]

def delta_Gaussian_weighted_average(sd, target_eps, weights_partition, weights_noise):
    delta = 0
    for weight_partition, weight_noise in zip(weights_partition,weights_noise):
        delta = delta + weight_partition*1/2*(scipy.special.erfc((-1/(2*sd*weight_noise)+target_eps*sd*weight_noise)/np.sqrt(2)) 
                                        - np.exp(target_eps)*scipy.special.erfc((1/(2*sd*weight_noise)+target_eps*sd*weight_noise)/np.sqrt(2)))
    return delta



def term_0_in_max_Laplace_ProbParallel(values, b, target_eps, weights_partition, weights_noise, correcting_mu):
    list_terms_inside_exp = -np.absolute(values-correcting_mu,dtype=f128) + np.absolute(values,dtype=f128) + np.log(weights_partition,dtype=f128)
    log_term_inside = scipy.special.logsumexp(list_terms_inside_exp)

    return max(f128(0), f128(1) - np.exp(target_eps, dtype=f128)/np.exp(log_term_inside))

def term_1_in_max_Laplace_ProbParallel(values, b, target_eps, weights_partition, weights_noise, correcting_mu):
    list_terms_inside_exp = -np.absolute(values-correcting_mu,dtype=f128) + np.absolute(values,dtype=f128) + np.log(weights_partition,dtype=f128)
    log_term_inside = scipy.special.logsumexp(list_terms_inside_exp)

    return max(f128(0), f128(1) - np.exp(target_eps, dtype=f128)*np.exp(log_term_inside))

def Delta_Laplace_MonteCarlo(N_MC_iterations, b, target_eps, weights_partition, weights_noise):   
    k = len(weights_partition)

    b = f128(b)
    target_eps = f128(target_eps)
    weights_noise = np.array(weights_noise, dtype=f128)

    #mu and sigma for importance sampling
    mu_0 = (1/(b*weights_noise))

    #Run values beforehand (run normal standard, to scale afterwards)

    #We sample from a mixture distribution: This corresponds from sampling from a laplace Lap(0,1), and then adding mu_0 to the i that was randomly sampled
    values_0 = np.random.laplace(loc=0,scale=1,size=(N_MC_iterations,k)).astype(f128)
    values_1 = np.random.laplace(loc=0,scale=1,size=(N_MC_iterations,k)).astype(f128)
    list_index = np.random.choice(range(k), p=weights_partition, size=N_MC_iterations) 


    rows = range(N_MC_iterations)

    #Add mu to chosen coordinate to simulate the mixture to values_0 
    values_0[rows, list_index] += mu_0[list_index]

    weights_partition = np.array(weights_partition, dtype=f128)

    iteration_MC_0 = term_0_in_max_Laplace_ProbParallel(values=values_0[0], b=b, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)
    iteration_MC_1 = term_1_in_max_Laplace_ProbParallel(values=values_1[0], b=b, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)

    mean_0 = iteration_MC_0
    var_0 = f128(0)

    mean_1 = iteration_MC_1
    var_1 = f128(0)
    
    for i in range(1,N_MC_iterations):
        iteration_MC_0 = term_0_in_max_Laplace_ProbParallel(values=values_0[i], b=b, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)
        iteration_MC_1 = term_1_in_max_Laplace_ProbParallel(values=values_1[i], b=b, target_eps=target_eps, weights_partition=weights_partition, weights_noise=weights_noise, correcting_mu=mu_0)

        delta_MC_0 = iteration_MC_0 - mean_0
        mean_0 = mean_0 + f128(1/i)*delta_MC_0
        var_0 = var_0 + f128((i-1)/i)*delta_MC_0**f128(2)

        delta_MC_1 = iteration_MC_1 - mean_1
        mean_1 = mean_1 + f128(1/i)*delta_MC_1
        var_1 = var_1 + f128((i-1)/i)*delta_MC_1**f128(2)

    var_0 = var_0/(N_MC_iterations-1)
    var_1 = var_1/(N_MC_iterations-1)

    confidence_lvl = 0.99
    alpha = 1 - confidence_lvl
    t_value = scipy.stats.t.ppf(1-alpha/2, N_MC_iterations-1)

    sd_MC_0 = t_value*np.sqrt(var_0/N_MC_iterations, dtype=f128)
    sd_MC_1 = t_value*np.sqrt(var_1/N_MC_iterations, dtype=f128)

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




def plot_gaussian_k(sd, list_k, epsilons):

    #Generate plot
    fig, ax = plt.subplots(figsize=(8,5.33))

    colors = iter(["#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7","#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"])

    for k in list_k:
        PPC_MC_list = []
        PPC_MC_Lower_list = []
        PPC_MC_Upper_list = []
        PPC_WA_list = []

        for eps in epsilons:
            Delta_PPC = Delta_Gaussian_MonteCarlo(N_MC_iterations=N_MC_iterations, sd=sd, target_eps=eps, weights_partition=[1/k]*k, weights_noise=[1]*k)

            PPC_MC_list.append(Delta_PPC[0])
            PPC_MC_Lower_list.append(max(0,Delta_PPC[0]-Delta_PPC[2]))
            PPC_MC_Upper_list.append(Delta_PPC[0]+Delta_PPC[2])

            PPC_WA_list.append(delta_Gaussian_weighted_average(sd=sd, target_eps=eps, weights_partition=[1/k]*k, weights_noise=[1]*k))

        color = next(colors)
        plt.plot(epsilons,PPC_MC_list, color=color, linestyle = "solid", label = "Prob Parallel $k="+str(k)+"$")
        plt.fill_between(epsilons,PPC_MC_Lower_list, PPC_MC_Upper_list, color=color, alpha=0.2)

        plt.plot(epsilons,PPC_WA_list, color=color, linestyle = "dashed")#, label = "Prob. Parallel WA $k="+str(k)+"$")

    #Complete legend
    ax.plot([0], [0], linestyle = "solid", color='none', label=' ')
    ax.plot(np.nan, np.nan, linestyle = "solid", color='black', label='Optimal')
    ax.plot(np.nan, np.nan, linestyle = "dashed", color='black', label='Weighted average')
    
    #Axes and legend
    ax.legend(title="Gaussian mechanism for $\\sigma="+str(sd)+"$")
    ax.set(xlabel='$\\varepsilon$',ylabel='$\\delta$')

    #Grid lines and size
    plt.grid(True, alpha=0.3)

    plt.savefig(os.path.join(folder_name,"plot_Gaussian_sd="+str(sd)+".pdf"), dpi=300, bbox_inches='tight')

    #Log scale
    ax.set_yscale("log")
    plt.savefig(os.path.join(folder_name,"plot_Gaussian_sd="+str(sd)+"_logscale.pdf"), dpi=300, bbox_inches='tight')

    plt.close()


def plot_gaussian_sd(list_sd, k, epsilons, weights_noise=None, title_add_on=""):
    if weights_noise==None:
        weights_noise = [1]*k
        file_name_add_on = ""
    else:
        file_name_add_on = "_weights"+"_".join([str(weight) for weight in weights_noise])


    #Generate plot
    fig, ax = plt.subplots(figsize=(8,5.33))

    colors = iter(["#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7","#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"])

    for sd in list_sd:
        PPC_MC_list = []
        PPC_MC_Lower_list = []
        PPC_MC_Upper_list = []
        PPC_WA_list = []

        for eps in epsilons:
            Delta_PPC = Delta_Gaussian_MonteCarlo(N_MC_iterations=N_MC_iterations, sd=sd, target_eps=eps, weights_partition=[1/k]*k, weights_noise=weights_noise)

            PPC_MC_list.append(Delta_PPC[0])
            PPC_MC_Lower_list.append(max(0,Delta_PPC[0]-Delta_PPC[2]))
            PPC_MC_Upper_list.append(Delta_PPC[0]+Delta_PPC[2])

            PPC_WA_list.append(delta_Gaussian_weighted_average(sd=sd, target_eps=eps, weights_partition=[1/k]*k, weights_noise=weights_noise))

        color = next(colors)
        plt.plot(epsilons,PPC_MC_list, color=color, linestyle = "solid", label = "Prob Parallel $\\sigma="+str(sd)+"$")
        plt.fill_between(epsilons,PPC_MC_Lower_list, PPC_MC_Upper_list, color=color, alpha=0.2)

        plt.plot(epsilons,PPC_WA_list, color=color, linestyle = "dashed")#, label = "Prob. Parallel WA $\\sigma="+str(sd)+"$")

    #Complete legend
    ax.plot([0], [0], linestyle = "solid", color='none', label=' ')
    ax.plot(np.nan, np.nan, linestyle = "solid", color='black', label='Optimal')
    ax.plot(np.nan, np.nan, linestyle = "dashed", color='black', label='Weighted average')

    #Axes and legend
    ax.legend(title="Gaussian mechanism for $k="+str(k)+"$"+title_add_on)
    ax.set(xlabel='$\\varepsilon$',ylabel='$\\delta$')

    #Grid lines and size
    plt.grid(True, alpha=0.3)

    plt.savefig(os.path.join(folder_name,"plot_Gaussian_k="+str(k)+file_name_add_on+".pdf"), dpi=300, bbox_inches='tight')

    #Log scale
    ax.set_yscale("log")
    plt.savefig(os.path.join(folder_name,"plot_Gaussian_k="+str(k)+file_name_add_on+"_logscale.pdf"), dpi=300, bbox_inches='tight')
    
    plt.close()



def plot_laplace_k(b, list_k, epsilons):

    #Generate plot
    fig, ax = plt.subplots(figsize=(8,5.33))

    colors = iter(["#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7","#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"])

    for k in list_k:
        PPC_MC_list = []
        PPC_MC_Lower_list = []
        PPC_MC_Upper_list = []
        PPC_WA_list = []

        for eps in epsilons:
            Delta_PPC = Delta_Laplace_MonteCarlo(N_MC_iterations=N_MC_iterations, b=b, target_eps=eps, weights_partition=[1/k]*k, weights_noise=[1]*k)

            PPC_MC_list.append(Delta_PPC[0])
            PPC_MC_Lower_list.append(max(0,Delta_PPC[0]-Delta_PPC[2]))
            PPC_MC_Upper_list.append(Delta_PPC[0]+Delta_PPC[2])

            PPC_WA_list.append(delta_Laplace_weighted_average(b=b, target_eps=eps, weights_partition=[1/k]*k, weights_noise=[1]*k))

        color = next(colors)
        plt.plot(epsilons,PPC_MC_list, color=color, linestyle = "solid", label = "Prob Parallel $k="+str(k)+"$")
        plt.fill_between(epsilons,PPC_MC_Lower_list, PPC_MC_Upper_list, color=color, alpha=0.2)

        plt.plot(epsilons,PPC_WA_list, color=color, linestyle = "dashed")#, label = "Prob. Parallel WA $k="+str(k)+"$")

    #Complete legend
    ax.plot([0], [0], linestyle = "solid", color='none', label=' ')
    ax.plot(np.nan, np.nan, linestyle = "solid", color='black', label='Optimal')
    ax.plot(np.nan, np.nan, linestyle = "dashed", color='black', label='Weighted average')

    #Axes limits and legend
    ax.legend(title="Laplace mechanism for $b="+str(b)+"$")
    ax.set(xlabel='$\\varepsilon$',ylabel='$\\delta$')

    #Grid lines and size
    plt.grid(True, alpha=0.3)

    plt.savefig(os.path.join(folder_name,"plot_Laplace_b="+str(b)+".pdf"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_laplace_b(list_b, k, epsilons, weights_noise=None, title_add_on=""):
    if weights_noise==None:
        weights_noise = [1]*k
        file_name_add_on = ""
    else:
        file_name_add_on = "_weights"+"_".join([str(weight) for weight in weights_noise])

    #Generate plot
    fig, ax = plt.subplots(figsize=(8,5.33))

    colors = iter(["#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7","#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"])

    for b in list_b:
        PPC_MC_list = []
        PPC_MC_Lower_list = []
        PPC_MC_Upper_list = []
        PPC_WA_list = []

        for eps in epsilons:
            Delta_PPC = Delta_Laplace_MonteCarlo(N_MC_iterations=N_MC_iterations, b=b, target_eps=eps, weights_partition=[1/k]*k, weights_noise=weights_noise)

            PPC_MC_list.append(Delta_PPC[0])
            PPC_MC_Lower_list.append(max(0,Delta_PPC[0]-Delta_PPC[2]))
            PPC_MC_Upper_list.append(Delta_PPC[0]+Delta_PPC[2])

            PPC_WA_list.append(delta_Laplace_weighted_average(b=b, target_eps=eps, weights_partition=[1/k]*k, weights_noise=weights_noise))

        color = next(colors)
        plt.plot(epsilons,PPC_MC_list, color=color, linestyle = "solid", label = "Prob Parallel $b="+str(b)+"$")
        plt.fill_between(epsilons,PPC_MC_Lower_list, PPC_MC_Upper_list, color=color, alpha=0.2)

        plt.plot(epsilons,PPC_WA_list, color=color, linestyle = "dashed")#, label = "Prob. Parallel WA $b="+str(b)+"$")

    #Complete legend
    ax.plot([0], [0], linestyle = "solid", color='none', label=' ')
    ax.plot(np.nan, np.nan, linestyle = "solid", color='black', label='Optimal')
    ax.plot(np.nan, np.nan, linestyle = "dashed", color='black', label='Weighted average')

    #Axes and legend
    ax.legend(title="Laplace mechanism for $k="+str(k)+"$"+title_add_on)
    ax.set(xlabel='$\\varepsilon$',ylabel='$\\delta$')

    #Grid lines and size
    plt.grid(True, alpha=0.3)

    plt.savefig(os.path.join(folder_name,"plot_Laplace_k="+str(k)+file_name_add_on+".pdf"), dpi=300, bbox_inches='tight')

    plt.close()




def csv_and_plot_comparison(sd, k, epsilons):
    num_epochs = 1

    num_steps_per_epoch = k

    PPC_MC_list = []
    PPC_MC_Lower_list = []
    PPC_MC_Upper_list = []
    PPC_WA_list = []
    for eps in epsilons:
        Delta_PPC = Delta_Gaussian_MonteCarlo(N_MC_iterations=N_MC_iterations, sd=sd, target_eps=eps, weights_partition=[1/k]*k, weights_noise=[1]*k)

        PPC_MC_list.append(Delta_PPC[0])
        PPC_MC_Lower_list.append(max(0,Delta_PPC[0]-Delta_PPC[2]))
        PPC_MC_Upper_list.append(Delta_PPC[0]+Delta_PPC[2])

        PPC_WA_list.append(delta_Gaussian_weighted_average(sd=sd, target_eps=eps, weights_partition=[1/k]*k, weights_noise=[1]*k))

    PPC_MC_list = np.array(PPC_MC_list)
    PPC_MC_Lower_list = np.array(PPC_MC_Lower_list)
    PPC_MC_Upper_list = np.array(PPC_MC_Upper_list)
    PPC_WA_list = np.array(PPC_WA_list)

    ##To compute the results for Balls and Bins, we use the authors' code:
    bnb_accountant = balls_and_bins.BnBAccountant()

    BnB_Lower = bnb_accountant.get_deltas_lower_bound(
      sd, epsilons, num_steps_per_epoch, num_epochs
    )

    # (b) Estimate and upper confidence bound using importance sampling.
    sample_size = N_MC_iterations
    error_prob = 0.01
    adjacency_type = balls_and_bins.AdjacencyType.REMOVE
   
    delta_estimates = bnb_accountant.estimate_deltas(
      sd, epsilons, num_steps_per_epoch, sample_size, num_epochs,
      adjacency_type, use_importance_sampling=True,
    )
    BnB_MC = [e.mean for e in delta_estimates]
    BnB_MC_Upper = [
      e.get_upper_confidence_bound(error_prob) for e in delta_estimates
    ]
    # (c) Estimate and upper confidence bound using order statistics sampling.
    sample_size = N_MC_iterations
    order_stats_encoding = None
    #order_stats_encoding = (1, 100, 1, 100, 500, 10, 500, 1000, 50)
    
    order_stats_seq = balls_and_bins.get_order_stats_seq_from_encoding(
      order_stats_encoding, num_steps_per_epoch
    )
    delta_estimates = bnb_accountant.estimate_order_stats_deltas(
      sd, epsilons, num_steps_per_epoch, sample_size, order_stats_seq,
      num_epochs, adjacency_type,
    )
    BnB_OS = [e.mean for e in delta_estimates]
    BnB_OS_Upper = [
      e.get_upper_confidence_bound(error_prob) for e in delta_estimates
    ]

    #Generate CSV file
    new_df = pd.DataFrame({"eps": epsilons, 
                  "PPC_MC": PPC_MC_list,
                  "PPC_MC_Lower": PPC_MC_Lower_list,
                  "PPC_MC_Upper": PPC_MC_Upper_list,
                  "PPC_WA": PPC_WA_list,
                  "BnB_Lower": BnB_Lower,
                  "BnB_MC": BnB_MC,
                  "BnB_MC_Upper": BnB_MC_Upper,
                  "BnB_OS": BnB_OS,
                  "BnB_OS_Upper": BnB_OS_Upper})

    new_df.to_csv(os.path.join(folder_name,"values_k="+str(k)+"_sd="+str(sd)+".csv"), index=False)

    #Generate plot
    fig, ax = plt.subplots(figsize=(8,4))

    colors = iter(["#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7","#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"])

    normalize = np.array([0]*len(epsilons))#np.array(PPC_MC_list)  

    color = next(colors)
    plt.plot(epsilons,BnB_Lower-normalize, color=color, linestyle = "solid", label = "Balls-and-bins (lower)")

    color = next(colors)
    plt.plot(epsilons,BnB_MC-normalize, color=color, linestyle = "solid", label = "Balls-and-bins (Imp. Sampl.)")
    plt.fill_between(epsilons,BnB_Lower-normalize, BnB_MC_Upper-normalize, color=color, alpha=0.2)

    color = next(colors)
    plt.plot(epsilons,BnB_OS-normalize, color=color, linestyle = "solid", label = "Balls-and-bins (Order Stat.)")
    plt.fill_between(epsilons, BnB_Lower-normalize, BnB_OS_Upper-normalize, color=color, alpha=0.2)

    color = next(colors)
    plt.plot(epsilons,PPC_MC_list-normalize, color=color, linestyle = "solid", label = "Prob Parallel (Imp. Sampl.) [ours]")
    plt.fill_between(epsilons,PPC_MC_Lower_list-normalize, PPC_MC_Upper_list-normalize, color=color, alpha=0.2)

    #color = next(colors)
    #plt.plot(epsilons,PPC_WA_list-normalize, color=color, linestyle = "solid", label = "Prob. Parallel (weighted average)") 

    #Axis limits and legend
    ax.set_yscale('log')
    ax.legend(title="Gaussian mechanism for $k="+str(k)+"$ and $\\sigma="+str(sd)+"$")
    ax.set(xlabel='$\\varepsilon$',ylabel='$\\delta$')

    #Grid lines and size
    plt.grid(True, alpha=0.3)

    plt.savefig(os.path.join(folder_name,"plot_comparison_k="+str(k)+"_sd="+str(sd)+".pdf"), dpi=300, bbox_inches='tight')
    plt.close()

np.random.seed(42)
with Pool(36) as p:
    epsilons = np.array([0.25,0.5,1,1.5,2,3,4,5])

    #"Plot Gaussian fixed sigma"
    p.apply_async(plot_gaussian_k,kwds=dict(epsilons=epsilons, sd = 0.25, list_k = [2,6,10,100]))
    p.apply_async(plot_gaussian_k,kwds=dict(epsilons=epsilons, sd = 0.5, list_k = [2,6,10,100]))
    p.apply_async(plot_gaussian_k,kwds=dict(epsilons=epsilons, sd = 1, list_k = [2,6,10,100]))
    p.apply_async(plot_gaussian_k,kwds=dict(epsilons=epsilons, sd = 2, list_k = [2,6,10,100]))
    p.apply_async(plot_gaussian_k,kwds=dict(epsilons=epsilons, sd = 3, list_k = [2,6,10,100]))

    #"Plot Gaussian fixed k"
    p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=2))
    p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=6))
    p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=8))
    p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=10))
    p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=100))

    #"Plot Gaussian fixed k (variable sigma)"
    p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=4, weights_noise=[1,2,3,4], title_add_on=" (with $\\sigma_i=i\\sigma$)"))
    p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=6, weights_noise=[1,2,3,4,5,6], title_add_on=" (with $\\sigma_i=i\\sigma$)"))

    #"Plot Laplace fixed b"
    p.apply_async(plot_laplace_k,kwds=dict(epsilons=epsilons, b = 0.25, list_k = [2,6,10,100]))
    p.apply_async(plot_laplace_k,kwds=dict(epsilons=epsilons, b = 0.5, list_k = [2,6,10,100]))
    p.apply_async(plot_laplace_k,kwds=dict(epsilons=epsilons, b = 1, list_k = [2,6,10,100]))
    p.apply_async(plot_laplace_k,kwds=dict(epsilons=epsilons/(5*2), b = 2, list_k = [2,6,10,100]))
    p.apply_async(plot_laplace_k,kwds=dict(epsilons=epsilons/(5*5), b = 5, list_k = [2,6,10,100]))

    #"Plot Laplace fixed k"
    p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=2))
    p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=6))
    p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=8))
    p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=10))
    p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=100))

    #"Plot Laplace fixed k (variable b)"
    p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=4, weights_noise=[1,2,3,4], title_add_on=" (with $b_i=ib$)"))
    p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=6, weights_noise=[1,2,3,4,5,6], title_add_on=" (with $b_i=ib$)"))

    epsilons = (0.25,0.5,1,1.5,2,2.5)

    #"Comparison plots"
    #sd values correspond to the obtain ones for epsilon=1 in the other experiment (approximated)
    p.apply_async(csv_and_plot_comparison,kwds=dict(epsilons=epsilons, k=2, sd=4))
    p.apply_async(csv_and_plot_comparison,kwds=dict(epsilons=epsilons, k=4, sd=3))
    p.apply_async(csv_and_plot_comparison,kwds=dict(epsilons=epsilons, k=6, sd=2.5))
    p.apply_async(csv_and_plot_comparison,kwds=dict(epsilons=epsilons, k=8, sd=2.3)) #2.3125
    p.apply_async(csv_and_plot_comparison,kwds=dict(epsilons=epsilons, k=10, sd=2)) #2.05

    epsilons = (1,1.5,2,2.5,3,3.5,4,4.5,5)

    p.apply_async(csv_and_plot_comparison,kwds=dict(epsilons=epsilons, k=10, sd=1))
    p.apply_async(csv_and_plot_comparison,kwds=dict(epsilons=epsilons, k=1000, sd=0.5))

    #"State-of-the-art plots"
    p.apply_async(csv_and_plot_comparison,kwds=dict(epsilons=epsilons, k=5000, sd=0.4))
    p.apply_async(csv_and_plot_comparison,kwds=dict(epsilons=epsilons, k=10000, sd=0.35))

    p.close(); p.join()