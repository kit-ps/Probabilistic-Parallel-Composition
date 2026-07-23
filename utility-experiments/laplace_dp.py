import scipy


"""Probabilistic Parallel composition: Calculate epsilon for mechanism given target epsilon"""
def calculate_eps_probparallel_inverse(weights_partition, epsilon_weights, target_epsilon):
    def epsilon_inverse(theta):
        if theta[0]<0:
            return 100

        epsilons = [(eps_weight*theta[0]) for eps_weight in epsilon_weights]
        return calculate_eps_probparallel(weights_partition=weights_partition, epsilons=epsilons)

    minimize_output = scipy.optimize.root(lambda x: epsilon_inverse(x)-target_epsilon, x0 = target_epsilon, tol=1E-6)
    if not minimize_output.success:
        raise Exception('minimize failed')
    output_epsilon_list = [(eps_weight*minimize_output['x'][0]) for eps_weight in epsilon_weights]
    return output_epsilon_list



"""Probabilistic Parallel composition: Calculate epsilon for mechanism given target epsilon"""
def calculate_eps_probparallel(weights_partition, epsilons):
    return scipy.special.logsumexp(epsilons, b=weights_partition)
