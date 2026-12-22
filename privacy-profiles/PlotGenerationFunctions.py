import numpy as np
import pandas as pd
import scipy
import os
import sys
import datetime
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
plt.rcParams['pdf.fonttype'] = 42  #Embed TTF fonts as Type 42
plt.rcParams['ps.fonttype'] = 42

#Our PPC
from PPCfunctions import *

#Necessary to run Chua et al. 
import argparse
from collections.abc import Sequence
from absl import app
from dpsgd_batch_sampler_accounting import balls_and_bins, dpsgd_bounds

#Necessary to run ShenfeldFeldman2025
from random_allocation.comparisons.structs import PrivacyParams, SchemeConfig, Direction
from random_allocation.random_allocation_scheme.combined import allocation_delta_combined

#Necessary to run FeldmanShenfeld2026
from PLD_accounting import PrivacyParams, AllocationSchemeConfig, BoundType, ConvolutionMethod, gaussian_allocation_delta_configurable


def plot_gaussian_k(sd, list_k, epsilons, folder_name, N_MC_samples=500_000):
    #Generate plot
    fig, ax = plt.subplots(figsize=(8,5.33))

    colors = iter(["#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7","#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"])

    for k in list_k:
        PPC_MC_list = []
        PPC_MC_Lower_list = []
        PPC_MC_Upper_list = []
        PPC_WA_list = []

        for eps in epsilons:
            Delta_PPC = Fast_Delta_Gaussian_MonteCarlo(N_MC_samples=N_MC_samples, sd=sd, target_eps=eps, weights_partition=[1/k]*k, weights_noise=[1]*k)

            PPC_MC_list.append(Delta_PPC[0])
            PPC_MC_Lower_list.append(max(0,Delta_PPC[0]-Delta_PPC[2]))
            PPC_MC_Upper_list.append(Delta_PPC[0]+Delta_PPC[2])

            PPC_WA_list.append(Fast_delta_Gaussian_weighted_average(sd=sd, target_eps=eps, weights_partition=[1/k]*k, weights_noise=[1]*k))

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


def plot_gaussian_sd(list_sd, k, epsilons, folder_name, weights_noise=None, title_add_on="", N_MC_samples=500_000):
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
            Delta_PPC = Fast_Delta_Gaussian_MonteCarlo(N_MC_samples=N_MC_samples, sd=sd, target_eps=eps, weights_partition=[1/k]*k, weights_noise=weights_noise)

            PPC_MC_list.append(Delta_PPC[0])
            PPC_MC_Lower_list.append(max(0,Delta_PPC[0]-Delta_PPC[2]))
            PPC_MC_Upper_list.append(Delta_PPC[0]+Delta_PPC[2])

            PPC_WA_list.append(Fast_delta_Gaussian_weighted_average(sd=sd, target_eps=eps, weights_partition=[1/k]*k, weights_noise=weights_noise))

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


def plot_laplace_k(b, list_k, epsilons, folder_name, N_MC_samples=500_000):
    #Generate plot
    fig, ax = plt.subplots(figsize=(8,5.33))

    colors = iter(["#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7","#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"])

    for k in list_k:
        PPC_MC_list = []
        PPC_MC_Lower_list = []
        PPC_MC_Upper_list = []
        PPC_WA_list = []

        for eps in epsilons:
            Delta_PPC = Fast_Delta_Laplace_MonteCarlo(N_MC_samples=N_MC_samples, b=b, target_eps=eps, weights_partition=[1/k]*k, weights_noise=[1]*k)

            PPC_MC_list.append(Delta_PPC[0])
            PPC_MC_Lower_list.append(max(0,Delta_PPC[0]-Delta_PPC[2]))
            PPC_MC_Upper_list.append(Delta_PPC[0]+Delta_PPC[2])

            PPC_WA_list.append(Fast_delta_Laplace_weighted_average(b=b, target_eps=eps, weights_partition=[1/k]*k, weights_noise=[1]*k))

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


def plot_laplace_b(list_b, k, epsilons, folder_name, weights_noise=None, title_add_on="", N_MC_samples=500_000):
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
            Delta_PPC = Fast_Delta_Laplace_MonteCarlo(N_MC_samples=N_MC_samples, b=b, target_eps=eps, weights_partition=[1/k]*k, weights_noise=weights_noise)

            PPC_MC_list.append(Delta_PPC[0])
            PPC_MC_Lower_list.append(max(0,Delta_PPC[0]-Delta_PPC[2]))
            PPC_MC_Upper_list.append(Delta_PPC[0]+Delta_PPC[2])

            PPC_WA_list.append(Fast_delta_Laplace_weighted_average(b=b, target_eps=eps, weights_partition=[1/k]*k, weights_noise=weights_noise))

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


def preset_files(folder_name):
    warningfile_path = os.path.join(folder_name,"warning_SF.txt")
    ## Reset the warning_SF.txt file
    with open(warningfile_path,"w"):
        pass

    timefile_name = os.path.join(folder_name,"time_comparison.txt")
    ## Reset the time_comparison.txt file
    with open(timefile_name,"w"):
        pass


def csv_comparison(sd, k, eps, folder_name, csv_file_path, N_MC_samples=500_000, increase_time_chua=False):
    ##### OURS Tight
    start = datetime.datetime.now()

    Delta_PPC = Fast_equal_Delta_Gaussian_MonteCarlo(N_MC_samples=N_MC_samples, sd=sd, target_eps=eps, k=k)

    PPC_MC = Delta_PPC[0]
    PPC_MC_Lower = max(0,Delta_PPC[0]-Delta_PPC[2])
    PPC_MC_Upper = Delta_PPC[0]+Delta_PPC[2]

    end = datetime.datetime.now()
    time_ours_tight = end-start

    ##### OURS WA
    start = datetime.datetime.now()

    PPC_WA = Fast_delta_Gaussian_weighted_average(sd=sd, target_eps=eps, weights_partition=[1/k]*k, weights_noise=[1]*k)

    end = datetime.datetime.now()
    time_ours_WA = end-start


    ###### Chua et al. 
    ###To compute the results for Balls and Bins, we use the authors' code:
    num_epochs = 1
    num_steps_per_epoch = k

    bnb_accountant = balls_and_bins.BnBAccountant()

    ###Chua et al. (lower bound)
    start = datetime.datetime.now()
    BnB_Lower = bnb_accountant.get_deltas_lower_bound(
      sd, (eps), num_steps_per_epoch, num_epochs
    )[0]
    end = datetime.datetime.now()
    time_chua_lower = end-start


    #### Chua et al. (importance sampling)
    # (b) Estimate and upper confidence bound using importance sampling.
    start = datetime.datetime.now()

    if increase_time_chua:
        sample_size = 7*N_MC_samples
        if k>=100:
            sample_size = 2*sample_size
    else: 
        sample_size = N_MC_samples

    error_prob = 0.01
    adjacency_type = balls_and_bins.AdjacencyType.REMOVE
   
    delta_estimates = bnb_accountant.estimate_deltas(
      sd, (eps,), num_steps_per_epoch, sample_size, num_epochs,
      adjacency_type, use_importance_sampling=True,
    )
    BnB_MC = [e.mean for e in delta_estimates][0]
    BnB_MC_Upper = [
      e.get_upper_confidence_bound(error_prob) for e in delta_estimates
    ][0]

    end = datetime.datetime.now()
    time_chua_imp_sampl = end-start


    #### Chuat et al. (order statistic)
    start = datetime.datetime.now()

    # (c) Estimate and upper confidence bound using order statistics sampling.
    if increase_time_chua:
        sample_size = 5*N_MC_samples
        if k>=100:
            sample_size = 2*sample_size
    else: 
        sample_size = N_MC_samples #As in original code

    order_stats_encoding = None
    #order_stats_encoding = (1, 100, 1, 100, 500, 10, 500, 1000, 50)
    
    order_stats_seq = balls_and_bins.get_order_stats_seq_from_encoding(
      order_stats_encoding, num_steps_per_epoch
    )
    delta_estimates = bnb_accountant.estimate_order_stats_deltas(
      sd, (eps,), num_steps_per_epoch, sample_size, order_stats_seq,
      num_epochs, adjacency_type,
    )
    BnB_OS = [e.mean for e in delta_estimates][0]
    BnB_OS_Upper = [
      e.get_upper_confidence_bound(error_prob) for e in delta_estimates
    ][0]

    end = datetime.datetime.now()
    time_chua_order_stat = end-start


    ### Shenfeld and Feldman 2025 (lower)
    start = datetime.datetime.now()
    warningfile_name = os.path.join(folder_name,"warning_SF.txt")

    params = PrivacyParams(sigma=sd, num_steps=k, num_selected=1, num_epochs=1, epsilon=eps, delta=None)
    config = SchemeConfig(discretization=1e-4, delta_tolerance = 1e-15, allocation_direct_alpha_orders=list(range(2, 61)))
    with open(warningfile_name, "a") as stdout:
        oldout = sys.stdout
        sys.stdout = stdout
        print(f"Warning messages of Shenfeld and Feldman 2025 for {sd=}, {k=}, {eps=}")
        delta = allocation_delta_combined(params=params, config=config, direction=Direction.BOTH)
        print("\n")
        sys.stdout = oldout
    SF25 = delta

    end = datetime.datetime.now()
    time_SF2025 = end-start




    ### Feldman and Shenfeld 2026
    # Feldman and Shenfeld 2026 (upper)
    start = datetime.datetime.now()

    params = PrivacyParams(sigma=sd, num_steps=k, num_selected=1, num_epochs=1, epsilon=eps)

    ##Parameters selection. We run for lower parameters for $k>=10$ due to the high computational cost
    if k<=10:
        loss_discretization = 1e-4
        tail_truncation = 1e-60
    else:
        loss_discretization = 1e-2
        tail_truncation = 1e-12

    config_upper = AllocationSchemeConfig(loss_discretization=loss_discretization, tail_truncation=tail_truncation, convolution_method=ConvolutionMethod.FFT)
    delta_upper = gaussian_allocation_delta_configurable(params=params, config=config_upper, bound_type=BoundType.DOMINATES)
    
    FS26_upper = delta_upper

    end = datetime.datetime.now()
    time_FS2026_upper = end-start

    # Feldman and Shenfeld 2026 (lower)
    start = datetime.datetime.now()

    params = PrivacyParams(sigma=sd, num_steps=k, num_selected=1, num_epochs=1, epsilon=eps)

    ##Parameters selection. We run for lower parameters for $k>=10$ due to the high computational cost
    if k<=10:
        loss_discretization = 1e-3
        tail_truncation = 1e-40
    else:
        loss_discretization = 1e-2
        tail_truncation = 1e-12

    # We use ConvolutionMethod.GEOM as per authors' README
    config_lower = AllocationSchemeConfig(loss_discretization=loss_discretization, tail_truncation=tail_truncation, convolution_method=ConvolutionMethod.GEOM)
    delta_lower = gaussian_allocation_delta_configurable(params=params, config=config_lower, bound_type=BoundType.IS_DOMINATED)

    FS26_lower = delta_lower

    end = datetime.datetime.now()
    time_FS2026_lower = end-start

    timefile_name = os.path.join(folder_name,"time_comparison.txt")
    with open(timefile_name,"a") as file:
        print(f"""Time for comparison plots ({sd=}, {k=}, {eps=}). 
                Ours (tight): {time_ours_tight}, 
                Ours (WA): {time_ours_WA},
                Chua et al. (lower): {time_chua_lower}, 
                Chua et al. (imp. sampl.): {time_chua_imp_sampl}, 
                Chua et al. (ord. stat.): {time_chua_order_stat}, 
                Shenfeld and Feldman 2025 (upper): {time_SF2025}, 
                Feldman and Shenfeld 2026 (upper): {time_FS2026_upper},
                Feldman and Shenfeld 2026 (lower): {time_FS2026_lower}.\n""", file=file)

    with open(csv_file_path,"a") as file:
        print(f"{sd},{eps},{k},{PPC_MC},{PPC_MC_Lower},{PPC_MC_Upper},{PPC_WA},{BnB_Lower},{BnB_MC},{BnB_MC_Upper},{BnB_OS},{BnB_OS_Upper},{SF25},{FS26_upper},{FS26_lower}", file=file)

def plots_comparison(file_path, folder_name):
    df = pd.read_csv(file_path)

    list_sd = df["sd"].drop_duplicates()
    for sd in list_sd:
        df_sd = df[df["sd"]==sd].copy()
        list_k = df_sd["k"].drop_duplicates()
        for k in list_k:
            df_k_sd = df_sd[df_sd["k"]==k].copy().sort_values(by="eps")

            epsilons = df_k_sd["eps"].to_numpy()
            PPC_MC_list = df_k_sd["PPC_MC"].to_numpy()
            PPC_MC_Lower_list = df_k_sd["PPC_MC_Lower"].to_numpy()
            PPC_MC_Upper_list = df_k_sd["PPC_MC_Upper"].to_numpy()
            PPC_WA_list = df_k_sd["PPC_WA"].to_numpy()
            BnB_Lower = df_k_sd["BnB_Lower"].to_numpy()
            BnB_MC = df_k_sd["BnB_MC"].to_numpy()
            BnB_MC_Upper = df_k_sd["BnB_MC_Upper"].to_numpy()
            BnB_OS = df_k_sd["BnB_OS"].to_numpy()
            BnB_OS_Upper = df_k_sd["BnB_OS_Upper"].to_numpy()
            SF25_list = df_k_sd["SF25_Upper"].to_numpy()
            FS26_upper_list = df_k_sd["FS26_Upper"].to_numpy()
            FS26_lower_list = df_k_sd["FS26_Lower"].to_numpy()

            #Generate plot
            fig, ax = plt.subplots(figsize=(8,4))

            color = "#999999"
            plt.plot(epsilons,BnB_Lower, color=color, linestyle = "solid", label = "Balls-and-bins (lower)")

            color = "#CC79A7"
            plt.plot(epsilons,BnB_MC, color=color, linestyle = "solid", label = "Balls-and-bins (Imp. Sampl.)")
            plt.fill_between(epsilons,BnB_Lower, BnB_MC_Upper, color=color, alpha=0.2)

            color = "#56B4E9"
            plt.plot(epsilons,BnB_OS, color=color, linestyle = "solid", label = "Balls-and-bins (Order Stat.)")
            plt.fill_between(epsilons, BnB_Lower, BnB_OS_Upper, color=color, alpha=0.2)

            color = "#009E73"
            plt.plot(epsilons,SF25_list, color=color, linestyle = "solid", label = "Shenfeld Feldman 2025 (upper)")

            color = "#F0E442"
            plt.plot(epsilons,FS26_upper_list, color=color, linestyle = "solid", label = "Feldman Shenfeld 2026 (upper)")

            color = "#0072B2"
            plt.plot(epsilons,FS26_lower_list, color=color, linestyle = "solid", label = "Feldman Shenfeld 2026 (lower)")

            color = "#D55E00"
            plt.plot(epsilons,PPC_MC_list, color=color, linestyle = "solid", label = "Prob Parallel (Imp. Sampl.) [ours]")
            plt.fill_between(epsilons,PPC_MC_Lower_list, PPC_MC_Upper_list, color=color, alpha=0.2)

            color = "#E69F00"
            plt.plot(epsilons,PPC_WA_list, color=color, linestyle = "solid", label = "Prob Parallel (WA; upper) [ours]") 

            #Axis limits and legend
            ax.set_yscale('log')
            ax.legend(title=f"Gaussian mechanism for $k={k}$ and $\\sigma={sd:g}$")
            ax.set(xlabel='$\\varepsilon$',ylabel='$\\delta$')

            #Grid lines and size
            plt.grid(True, alpha=0.3)

            plt.savefig(os.path.join(folder_name,f"plot_comparison_k={k}_sd={sd:g}.pdf"), dpi=300, bbox_inches='tight')
            plt.close()







def csv_comparison_inverse(k, eps, delta, folder_name, csv_file_path, N_MC_samples=500_000, increase_time_chua=False):
    ##### OURS Tight
    start = datetime.datetime.now()

    objective = lambda x: Fast_equal_Delta_Gaussian_MonteCarlo(N_MC_samples, x, eps, k)[0] - delta
    PPC_MC = find_sd(objective, f"PPC-tight ({k}, {eps}, {delta})")

    mid = datetime.datetime.now()

    #Obtain upper and lower confidence bounds, and use them to compute the corresponding inverse 
    def objective_upper(sd):
        MC_delta_for_sd = Fast_equal_Delta_Gaussian_MonteCarlo(N_MC_samples, sd, eps, k)
        return MC_delta_for_sd[0] + MC_delta_for_sd[2] - delta

    PPC_MC_Upper = find_sd(objective_upper, f"PPC-tight-upper ({k}, {eps}, {delta})")

    def objective_lower(sd):
        MC_delta_for_sd = Fast_equal_Delta_Gaussian_MonteCarlo(N_MC_samples, sd, eps, k)
        return MC_delta_for_sd[0] - MC_delta_for_sd[2] - delta

    PPC_MC_Lower = find_sd(objective_lower, f"PPC-tight-lower ({k}, {eps}, {delta})")

    end = datetime.datetime.now()
    time_ours_tight = [mid-start, end-start]

    ##### OURS WA
    start = datetime.datetime.now()

    objective = lambda x: Fast_delta_Gaussian_weighted_average(x, eps, [1/k]*k, [1]*k) - delta
    PPC_WA = find_sd(objective, f"PPC-WA ({k}, {eps}, {delta})")

    end = datetime.datetime.now()
    time_ours_WA = end-start



    ###### Chua et al. 
    num_epochs = 1
    num_steps_per_epoch = k

    bnb_accountant = balls_and_bins.BnBAccountant()

    ###Chua et al. (lower bound)
    start = datetime.datetime.now()
    objective = lambda x: bnb_accountant.get_deltas_lower_bound(x, (eps,), num_steps_per_epoch, num_epochs)[0] - delta
    BnB_Lower = find_sd(objective, f"BnB-Lower ({k}, {eps}, {delta})")

    end = datetime.datetime.now()
    time_chua_lower = end-start


    #### Chua et al. (importance sampling)
    # (b) Estimate and upper confidence bound using importance sampling.
    start = datetime.datetime.now()

    if increase_time_chua:
        sample_size = 7*N_MC_samples
        if k>=100:
            sample_size = 2*sample_size
    else: 
        sample_size = N_MC_samples

    error_prob = 0.01
    adjacency_type = balls_and_bins.AdjacencyType.REMOVE

    objective = lambda x: bnb_accountant.estimate_deltas(x, (eps,), num_steps_per_epoch, sample_size, num_epochs, adjacency_type, use_importance_sampling=True)[0].mean - delta
    BnB_MC = find_sd(objective, f"BnB-MC ({k}, {eps}, {delta})")

    mid = datetime.datetime.now()

    objective_upper = lambda x: bnb_accountant.estimate_deltas(x, (eps,), num_steps_per_epoch, sample_size,num_epochs, adjacency_type)[0].get_upper_confidence_bound(error_prob) - delta
    BnB_MC_Upper = find_sd(objective_upper, f"BnB-MC-upper ({k}, {eps}, {delta})")

    end = datetime.datetime.now()
    time_chua_imp_sampl = [mid-start, end-start]


    #### Chuat et al. (order statistic)
    start = datetime.datetime.now()

    # (c) Estimate and upper confidence bound using order statistics sampling.
    if increase_time_chua:
        sample_size = 5*N_MC_samples
        if k>=100:
            sample_size = 2*sample_size
    else: 
        sample_size = N_MC_samples #As in original code

    order_stats_encoding = None
    #order_stats_encoding = (1, 100, 1, 100, 500, 10, 500, 1000, 50)

    order_stats_seq = balls_and_bins.get_order_stats_seq_from_encoding(
      order_stats_encoding, num_steps_per_epoch
    )

    objective = lambda x: bnb_accountant.estimate_order_stats_deltas(x, (eps,), num_steps_per_epoch, sample_size, order_stats_seq,num_epochs, adjacency_type)[0].mean - delta
    BnB_OS = find_sd(objective, f"BnB-OS ({k}, {eps}, {delta})")

    mid = datetime.datetime.now()
    
    objective_upper = lambda x: bnb_accountant.estimate_order_stats_deltas(x, (eps,), num_steps_per_epoch, sample_size, order_stats_seq, num_epochs, adjacency_type)[0].get_upper_confidence_bound(error_prob) - delta
    BnB_OS_Upper = find_sd(objective_upper, f"BnB-OS-Upper ({k}, {eps}, {delta})")

    end = datetime.datetime.now()
    time_chua_order_stat = [mid-start, end-start]


    ### Shenfeld and Feldman 2025 (lower)
    start = datetime.datetime.now()

    config = SchemeConfig(discretization=1e-4, delta_tolerance = 1e-15, allocation_direct_alpha_orders=list(range(2, 61)))

    warningfile_name = os.path.join(folder_name,"warning_SF.txt")
    with open(warningfile_name, "a") as stdout:
        oldout = sys.stdout
        sys.stdout = stdout
        print(f"Warning messages of Shenfeld and Feldman 2025 for {delta=}, {k=}, {eps=}")
        objective = lambda x: allocation_delta_combined(params=PrivacyParams(sigma=x, num_steps=k, num_selected=1, num_epochs=1, epsilon=eps, delta=None), config=config, direction=Direction.BOTH) - delta
        SF25 = find_sd(objective, f"SF25 ({k}, {eps}, {delta})")
        print("\n")
        sys.stdout = oldout

    end = datetime.datetime.now()
    time_SF2025 = end-start


    ### Feldman and Shenfeld 2026
    # Feldman and Shenfeld 2026 (upper)
    start = datetime.datetime.now()

    ##Parameters selection. We run for lower parameters for all $k$ due to runtime
    loss_discretization = 1e-2
    tail_truncation = 1e-12

    config_upper = AllocationSchemeConfig(loss_discretization=loss_discretization, tail_truncation=tail_truncation, convolution_method=ConvolutionMethod.FFT)
    objective = lambda x: gaussian_allocation_delta_configurable(params=PrivacyParams(sigma=x, num_steps=k, num_selected=1, num_epochs=1, epsilon=eps), config=config_upper, bound_type=BoundType.DOMINATES) - delta
    FS26_upper = find_sd(objective, f"FS26-upper ({k}, {eps}, {delta})")

    end = datetime.datetime.now()
    time_FS2026_upper = end-start


    # Feldman and Shenfeld 2026 (lower)
    start = datetime.datetime.now()

    # We use ConvolutionMethod.GEOM as per authors' README
    config_lower = AllocationSchemeConfig(loss_discretization=loss_discretization, tail_truncation=tail_truncation, convolution_method=ConvolutionMethod.GEOM)
    objective = lambda x: gaussian_allocation_delta_configurable(params=PrivacyParams(sigma=x, num_steps=k, num_selected=1, num_epochs=1, epsilon=eps), config=config_lower, bound_type=BoundType.IS_DOMINATED) - delta

    FS26_lower = find_sd(objective, f"FS26-lower ({k}, {eps}, {delta})")

    end = datetime.datetime.now()
    time_FS2026_lower = end-start

    timefile_name = os.path.join(folder_name,"time_comparison.txt")
    with open(timefile_name,"a") as file:
        print(f"""Time for comparison plots ({eps=}, {delta=}, {k=}). 
            Ours (tight): {time_ours_tight[0]} (with shaded areas: {time_ours_tight[1]}), 
            Ours (WA): {time_ours_WA},
            Chua et al. (lower): {time_chua_lower}, 
            Chua et al. (imp. sampl.): {time_chua_imp_sampl[0]} (with shaded areas: {time_chua_imp_sampl[1]}), 
            Chua et al. (ord. stat.): {time_chua_order_stat[0]} (with shaded areas: {time_chua_order_stat[1]}), 
            Shenfeld and Feldman 2025 (upper): {time_SF2025}, 
            Feldman and Shenfeld 2026 (upper): {time_FS2026_upper},
            Feldman and Shenfeld 2026 (lower): {time_FS2026_lower}.\n""", file=file)

    with open(csv_file_path,"a") as file:
        print(f"{eps},{delta},{k},{PPC_MC},{PPC_MC_Lower},{PPC_MC_Upper},{PPC_WA},{BnB_Lower},{BnB_MC},{BnB_MC_Upper},{BnB_OS},{BnB_OS_Upper},{SF25},{FS26_upper},{FS26_lower}", file=file)

    #return [eps, delta, k, PPC_MC, PPC_MC_Lower, PPC_MC_Upper, PPC_WA, BnB_Lower, BnB_MC, BnB_MC_Upper, BnB_OS, BnB_OS_Upper, SF25, FS26_upper, FS26_lower]


def plots_comparison_inverse(file_path, folder_name):
    df = pd.read_csv(file_path)

    list_delta = df["delta"].drop_duplicates()
    for delta in list_delta:
        df_delta = df[df["delta"]==delta].copy()
        list_eps = df_delta["eps"].drop_duplicates()
        for eps in list_eps:
            df_eps_delta = df_delta[df_delta["eps"]==eps].copy().sort_values(by="k")

            list_k = df_eps_delta["k"].to_numpy()
            PPC_MC_list = df_eps_delta["PPC_MC"].to_numpy()
            PPC_MC_Lower_list = df_eps_delta["PPC_MC_Lower"].to_numpy()
            PPC_MC_Upper_list = df_eps_delta["PPC_MC_Upper"].to_numpy()
            PPC_WA_list = df_eps_delta["PPC_WA"].to_numpy()
            BnB_Lower = df_eps_delta["BnB_Lower"].to_numpy()
            BnB_MC = df_eps_delta["BnB_MC"].to_numpy()
            BnB_MC_Upper = df_eps_delta["BnB_MC_Upper"].to_numpy()
            BnB_OS = df_eps_delta["BnB_OS"].to_numpy()
            BnB_OS_Upper = df_eps_delta["BnB_OS_Upper"].to_numpy()
            SF25_list = df_eps_delta["SF25_Upper"].to_numpy()
            FS26_upper_list = df_eps_delta["FS26_Upper"].to_numpy()
            FS26_lower_list = df_eps_delta["FS26_Lower"].to_numpy()

            #Generate plot
            fig, ax = plt.subplots(figsize=(8,4))

            color = "#999999"
            ax.plot(list_k,BnB_Lower, color=color, linestyle = "solid", label = "Balls-and-bins (lower)")

            color = "#CC79A7"
            ax.plot(list_k,BnB_MC, color=color, linestyle = "solid", label = "Balls-and-bins (Imp. Sampl.)")
            ax.fill_between(list_k, np.where(np.isinf(BnB_Lower), 0, BnB_Lower), np.where(np.isinf(BnB_MC_Upper), 1000, BnB_MC_Upper), color=color, alpha=0.2)

            color = "#56B4E9"
            ax.plot(list_k,BnB_OS, color=color, linestyle = "solid", label = "Balls-and-bins (Order Stat.)")
            ax.fill_between(list_k, np.where(np.isinf(BnB_Lower), 0, BnB_Lower), np.where(np.isinf(BnB_OS_Upper), 1000, BnB_OS_Upper), color=color, alpha=0.2)

            color = "#009E73"
            ax.plot(list_k,SF25_list, color=color, linestyle = "solid", label = "Shenfeld Feldman 2025 (upper)")

            color = "#F0E442"
            ax.plot(list_k,FS26_upper_list, color=color, linestyle = "solid", label = "Feldman Shenfeld 2026 (upper)")

            color = "#0072B2"
            ax.plot(list_k,FS26_lower_list, color=color, linestyle = "solid", label = "Feldman Shenfeld 2026 (lower)")

            color = "#D55E00"
            ax.plot(list_k,PPC_MC_list, color=color, linestyle = "solid", label = "Prob Parallel (Imp. Sampl.) [ours]")
            ax.fill_between(list_k, np.where(np.isinf(PPC_MC_Lower_list), 0, PPC_MC_Lower_list), np.where(np.isinf(PPC_MC_Upper_list), 1000, PPC_MC_Upper_list), color=color, alpha=0.2)

            color = "#E69F00"
            ax.plot(list_k,PPC_WA_list, color=color, linestyle = "solid", label = "Prob Parallel (WA; upper) [ours]") 

            #Correct ylim
            all_vals = np.concatenate([BnB_Lower, BnB_MC, BnB_OS, SF25_list, FS26_lower_list, PPC_MC_list, PPC_WA_list])
            all_vals = [x for x in all_vals if not np.isinf(x)]
            ax.set_ylim(bottom=min(all_vals)*0.95, top=max(all_vals)*1.05)

            #Axis limits and legend
            ax.set_yscale('log')
            ax.set_xscale('log')
            delta_label = ticker.ScalarFormatter(useMathText=True).format_data(delta).replace("\\times", "\\cdot")
            ax.legend(title=f"({eps},$\\,{delta_label}$)-DP Gaussian experiment")
            ax.set(xlabel='$k$',ylabel='$\\sigma$')
            ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
            ax.yaxis.set_minor_formatter(ticker.ScalarFormatter())

            default_ticks = [2, 10, 15, 25, 50, 100, 500, 1000]
            ticks = default_ticks
            ax.set_xticks(ticks, labels=[str(t) for t in ticks])

            #Grid lines and size
            ax.grid(True, alpha=0.3)

            fig.savefig(os.path.join(folder_name,f"plot_comparison_eps={eps}_delta={delta}_k=({list_k[0]}-{list_k[-1]}).pdf"), dpi=300, bbox_inches='tight')
            #plt.close()