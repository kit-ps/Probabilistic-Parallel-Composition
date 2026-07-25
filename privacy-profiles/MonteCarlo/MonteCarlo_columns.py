import numpy as np
import pandas as pd
import time
import scipy
from scipy.stats import norm
from multiprocessing import Pool
from privacy_parameters import *

def expected_value_laplace_mean_bounded(b, sd_database):
	if sd_database/b<=8:
		#erfc = 1-erf
		return b*np.exp(sd_database**2/(2*b**2))*scipy.special.erfc(sd_database/(np.sqrt(2)*b))+np.sqrt(2/np.pi)*sd_database
	else:
		#Use asymptotic approximation b*np.exp(sd_database**2/(2*b**2))*scipy.special.erfc(sd_database/(np.sqrt(2)*b))~sqrt(2/pi)*b^2/S_D
		return np.sqrt(2/np.pi)*(b**2/sd_database+sd_database)


"""Generate basic statistics dictionary"""
def generate_database_statistics_dictionary(database_name, size_database, number_columns, columns_name = None, columns_size = None):
    dictionary = {"database_name": database_name,
        "size_database": size_database,
        "number_columns": number_columns}

    if columns_name!=None:
    	columns_name = ["Col"+str(i) in i in range(number_columns)]
    else:
    	#Cut number columns if too long and add extra if too short
    	if length(columns_name)>number_columns:
    		columns_name = columns_name[:number_columns]
    	elif length(columns_size)<number_columns:
    		for i in range(length(columns_size),number_columns):
    			columns_name.append("Col"+str(i))

    if columns_size!=None:
    	#Divide database equally (or best as possible)
    	##Compute elements in each part (using Euclidean division)
		q=size_database//number_columns
		r=size_database%number_columns

		if r==0: #Residue is 0
		    n_parts = [q]*number_columns
		else:
		    n_parts = [ q+1 for _ in range(r)] + [ q for _ in range(r,number_columns)]

		weights_partition = [n_part/n for n_part in n_parts]
	else:
		#Cut elements if too long, add 0 if too short
		if length(columns_size)>number_columns:
    		columns_size = columns_size[:number_columns]
    	elif length(columns_size)<number_columns:
    		for i in range(length(columns_size),number_columns):
    			columns_size.append(0)

    	if sum(columns_size)>database_name:
    		print("Error: Sizes of parts is larger than whole")
    		return 0

    weights_partition = [n_part/n for n_part in columns_size]

    dictionary.update({"columns_name": columns_name,
    	"columns_size": columns_size,
    	"columns_weights": weights_partition})

    return dictionary

"""Generate basic statistics dictionary"""
def generate_privacy_parameters_dictionary(dict_database, target_epsilon, epsilon_weights, target_delta=None, delta_weights=None):
	columns_size = dict_database.get("columns_size")
	weights_partition = dict_database.get("weights_partition")

	if length(epsilon_weights)<number_columns:
		print("Error: length(epsilon_weights)<number_columns")
		return 0
	elif length(epsilon_weights)>number_columns:
		epsilon_weights = epsilon_weights[:number_columns]

	#Normalize weights
	epsilon_weights = [w/sum(epsilon_weights) for w in epsilon_weights]

	#Compute epsilons
	eps_seq = calculate_eps_sequential_inverse(epsilon_weights=epsilon_weights,target_epsilon=target_epsilon)
	eps_parallel = calculate_eps_parallel_inverse(epsilon_weights=epsilon_weights,target_epsilon=target_epsilon)
	eps_parallel_opt = calculate_eps_parallel_inverse_opt(epsilon_weights=epsilon_weights,target_epsilon=target_epsilon)
	eps_probparallel = calculate_eps_probparallel_inverse(weights_partition=weights_partition,epsilon_weights=epsilon_weights,target_epsilon=target_epsilon)

	dictionary = {"target_epsilon": target_epsilon,
		"epsilon_weights": epsilon_weights,
		"eps_seq": eps_seq,
		"eps_parallel": eps_parallel,
		"eps_parallel_opt": eps_parallel_opt,
		"eps_probparallel": eps_probparallel}

	#If delta selected, compute statistics with delta
	if target_delta!=None:
		#If none selected, select weights as the same that for epsilon
		if delta_weights==None:
			delta_weights=epsilon_weights
		elif length(delta_weights)<number_columns:
			print("Error: length(delta_weights)<number_columns")
			return 0
		elif length(delta_weights)>number_columns:
			delta_weights = delta_weights[:number_columns]

		#Normalize weights
		delta_weights = [w/sum(delta_weights) for w in delta_weights]

		#Compute deltas
		delta_seq = calculate_delta_sequential_inverse(delta_weights=delta_weights,target_delta=target_delta)
		delta_parallel = calculate_delta_parallel_inverse(delta_weights=delta_weights,target_delta=target_delta)
		delta_parallel_opt = calculate_delta_parallel_inverse_opt(delta_weights=delta_weights,target_delta=target_delta)
		delta_probparallel = calculate_delta_probparallel_inverse(weights_partition=weights_partition,epsilon_delta=epsilon_delta,target_delta=target_delta)

		dictionary.update({"target_deta": target_delta,
			"delta_weights": delta_weights,
			"delta_seq": delta_seq,
			"delta_parallel": delta_parallel,
			"delta_parallel_opt": delta_parallel_opt,
			"delta_probparallel": delta_probparallel})

    return dictionary


MonteCarlo(MC_iterations=100000, n_elements_database=100000000, )

def MonteCarlo_iteration()

def MonteCarlo(MC_iterations, dict_database, dict_priv_parameters, function)
	###Bounded mean Laplace
	s=0

	mean_database=0
	sd_database=1
	clip=10
	#database = np.random.normal(loc=mean_database,scale=sd_database,size=(MC_iterations,n))

	sensitivity = 10 #Maximum difference between any two records

	for j in range(dict_database.get({"number_columns"})):
		b_seq = sensitivity/(n*eps_seq[j])
		b_probparallel = sensitivity/(n_parts[j]*eps_probparallel[j])

		noise_mechanism_seq = np.random.laplace(loc=0, scale=b_seq, size=(MC_iterations))
		noise_mechanism_probparallel = np.random.laplace(loc=0, scale=b_probparallel, size=(MC_iterations))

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

		print("Iteration ",j," SEQ: Mean:",mean_seq,"+-",sd_MC_seq," Variance: ",var_seq)
		print("Iteration ",j," SEQ: Mean real:",expected_value_laplace_mean_bounded_seq," Variance real: ",variance_laplace_mean_bounded_seq)
		print("Iteration ",j," ProbParallel: Mean:",mean_probparallel,"+-",sd_MC_probparallel," Variance: ",var_probparallel)
		print("Iteration ",j," ProbParallel: Mean real:",expected_value_laplace_mean_bounded_probparallel," Variance real: ",variance_laplace_mean_bounded_probparallel,"\n")