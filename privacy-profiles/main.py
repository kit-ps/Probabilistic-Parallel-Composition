from multiprocessing import Pool, freeze_support
import sys
import argparse

from PlotGenerationFunctions import *

if len(sys.argv)==1:
    N_MC_samples = 500_000
    increase_time_chua = False
    main_folder_name = "Plots"
else:
    parser = argparse.ArgumentParser()
    parser.add_argument('--MC-samples', required=False, type=int, default=500_000)
    parser.add_argument('--increase-time-chua', required=False, type=bool, default=False)
    parser.add_argument('--main-folder-name', required=False, type=str, default="Plots")

    args = parser.parse_args()
    
    N_MC_samples = args.MC_samples
    increase_time_chua = args.increase_time_chua
    main_folder_name = args.main_folder_name

if __name__ == '__main__':
    freeze_support()

folder_path_PPC = os.path.join(main_folder_name,"PPC")
folder_path_comparison = os.path.join(main_folder_name,"Comparison")
folder_path_inverse = os.path.join(main_folder_name,"Inverse")

# If a folder does not exist, create the folder
for folder_name in [folder_path_PPC, folder_path_comparison, folder_path_inverse]:
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)

csv_file_path_comparison = os.path.join(folder_path_comparison,"comparison_values.csv")
with open(csv_file_path_comparison,"w") as file:
    print("sd,eps,k,PPC_MC,PPC_MC_Lower,PPC_MC_Upper,PPC_WA,BnB_Lower,BnB_MC,BnB_MC_Upper,BnB_OS,BnB_OS_Upper,SF25_Upper,FS26_Upper,FS26_Lower",file=file)

csv_file_path_inverse = os.path.join(folder_path_inverse,"inverse_values.csv")
with open(csv_file_path_inverse,"w") as file:
    print("eps,delta,k,PPC_MC,PPC_MC_Lower,PPC_MC_Upper,PPC_WA,BnB_Lower,BnB_MC,BnB_MC_Upper,BnB_OS,BnB_OS_Upper,SF25_Upper,FS26_Upper,FS26_Lower",file=file)


#Preset files for comparison and inverse comparison
preset_files(folder_name = folder_path_comparison)
preset_files(folder_name = folder_path_inverse)

# Number of CPU cores to use in parallelization. We run with 30 cores as it worked best with respect to time and memory use
N_CORES = 30

if __name__ == "__main__":
    np.random.seed(42)
    with Pool(N_CORES) as p:        
        ######## Privacy Profiles

        epsilons = np.array([0.25,0.5,1,1.5,2,3,4,5])
        #"Plot Gaussian fixed sigma"
        p.apply_async(plot_gaussian_k,kwds=dict(epsilons=epsilons, sd = 0.25, list_k = [2,6,10,100], folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_gaussian_k,kwds=dict(epsilons=epsilons, sd = 0.5, list_k = [2,6,10,100], folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_gaussian_k,kwds=dict(epsilons=epsilons, sd = 1, list_k = [2,6,10,100], folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_gaussian_k,kwds=dict(epsilons=epsilons, sd = 2, list_k = [2,6,10,100], folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_gaussian_k,kwds=dict(epsilons=epsilons, sd = 3, list_k = [2,6,10,100], folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))

        #"Plot Gaussian fixed k"
        p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=2, folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=6, folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=8, folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=10, folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=100, folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))

        #"Plot Gaussian fixed k (variable sigma)"
        p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=4, weights_noise=[1,2,3,4], title_add_on=" (with $\\sigma_i=i\\sigma$)", folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_gaussian_sd,kwds=dict(epsilons=epsilons, list_sd = [0.5,1,1.5,2], k=6, weights_noise=[1,2,3,4,5,6], title_add_on=" (with $\\sigma_i=i\\sigma$)", folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))

        #"Plot Laplace fixed b"
        p.apply_async(plot_laplace_k,kwds=dict(epsilons=epsilons, b = 0.25, list_k = [2,6,10,100], folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_laplace_k,kwds=dict(epsilons=epsilons, b = 0.5, list_k = [2,6,10,100], folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_laplace_k,kwds=dict(epsilons=epsilons, b = 1, list_k = [2,6,10,100], folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_laplace_k,kwds=dict(epsilons=epsilons/(5*2), b = 2, list_k = [2,6,10,100], folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_laplace_k,kwds=dict(epsilons=epsilons/(5*5), b = 5, list_k = [2,6,10,100], folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))

        #"Plot Laplace fixed k"
        p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=2, folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=6, folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=8, folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=10, folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=100, folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))

        #"Plot Laplace fixed k (variable b)"
        p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=4, weights_noise=[1,2,3,4], title_add_on=" (with $b_i=ib$)", folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
        p.apply_async(plot_laplace_b,kwds=dict(epsilons=epsilons, list_b = [0.25,0.33,0.5,1], k=6, weights_noise=[1,2,3,4,5,6], title_add_on=" (with $b_i=ib$)", folder_name=folder_path_PPC, N_MC_samples = N_MC_samples))
         

        ######## Comparison of privacy profiles

        for eps in [0.25,0.5,1,1.5,2,2.5]:
            p.apply_async(csv_comparison,kwds=dict(eps=eps, k=2, sd=4, folder_name=folder_path_comparison, csv_file_path = csv_file_path_comparison, N_MC_samples = N_MC_samples, increase_time_chua=increase_time_chua))
            p.apply_async(csv_comparison,kwds=dict(eps=eps, k=4, sd=3, folder_name=folder_path_comparison, csv_file_path = csv_file_path_comparison, N_MC_samples = N_MC_samples, increase_time_chua=increase_time_chua))
            p.apply_async(csv_comparison,kwds=dict(eps=eps, k=6, sd=2.5, folder_name=folder_path_comparison, csv_file_path = csv_file_path_comparison, N_MC_samples = N_MC_samples, increase_time_chua=increase_time_chua))
            p.apply_async(csv_comparison,kwds=dict(eps=eps, k=8, sd=2.3, folder_name=folder_path_comparison, csv_file_path = csv_file_path_comparison, N_MC_samples = N_MC_samples, increase_time_chua=increase_time_chua)) #2.312
            p.apply_async(csv_comparison,kwds=dict(eps=eps, k=10, sd=2, folder_name=folder_path_comparison, csv_file_path = csv_file_path_comparison, N_MC_samples = N_MC_samples, increase_time_chua=increase_time_chua)) #2.0

        for eps in [1,1.5,2,2.5,3,3.5,4,4.5,5]:
            p.apply_async(csv_comparison,kwds=dict(eps=eps, k=10, sd=1, folder_name=folder_path_comparison, csv_file_path = csv_file_path_comparison, N_MC_samples = N_MC_samples, increase_time_chua=increase_time_chua))
            p.apply_async(csv_comparison,kwds=dict(eps=eps, k=1000, sd=0.5, folder_name=folder_path_comparison, csv_file_path = csv_file_path_comparison, N_MC_samples = N_MC_samples, increase_time_chua=increase_time_chua))

            #"State-of-the-art plots"
            p.apply_async(csv_comparison,kwds=dict(eps=eps, k=5000, sd=0.4, folder_name=folder_path_comparison, csv_file_path = csv_file_path_comparison, N_MC_samples = N_MC_samples, increase_time_chua=increase_time_chua))
            p.apply_async(csv_comparison,kwds=dict(eps=eps, k=10000, sd=0.35, folder_name=folder_path_comparison, csv_file_path = csv_file_path_comparison, N_MC_samples = N_MC_samples, increase_time_chua=increase_time_chua))

        ###### Inverse computation
        #Census
        delta = 3E-5
        for k in [2, 4, 6, 8, 10, 12, 15, 17, 20, 23, 25, 27, 50, 100, 500, 1000]:
            for eps in [1,2]:
                p.apply_async(csv_comparison_inverse,kwds=dict(k=k, eps=eps, delta=delta, folder_name=folder_path_inverse, csv_file_path=csv_file_path_inverse, N_MC_samples=N_MC_samples, increase_time_chua=increase_time_chua))
        #Adult
        delta = 9E-8
        for k in [2, 4, 6, 8, 10, 12, 15, 17, 20, 23, 25, 27, 50, 100, 500]:
            for eps in [1,2]:
                p.apply_async(csv_comparison_inverse,kwds=dict(k=k, eps=eps, delta=delta, folder_name=folder_path_inverse, csv_file_path=csv_file_path_inverse,N_MC_samples=N_MC_samples, increase_time_chua=increase_time_chua))
        #Texas
        delta = 1E-9
        for k in [2, 4, 6, 8, 10, 12, 15, 17, 20, 23, 25, 27, 50, 100]:
            for eps in [1,2]:
                p.apply_async(csv_comparison_inverse,kwds=dict(k=k, eps=eps, delta=delta, folder_name=folder_path_inverse, csv_file_path=csv_file_path_inverse, N_MC_samples=N_MC_samples, increase_time_chua=increase_time_chua))



        p.close(); p.join()

    plots_comparison(file_path=csv_file_path_comparison, folder_name=folder_path_comparison)
    plots_comparison_inverse(file_path=csv_file_path_inverse, folder_name=folder_path_inverse)