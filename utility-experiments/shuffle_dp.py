import shuffgauss as sg

#We select max_lambda=30 as a larger bound to the one in the repository example
def epsilon_for_sigma(sigma, n, delta, max_lambda=30):
    """Compute the shuffled Gaussian epsilon for a given sigma."""
    accountant = sg.ShuffGaussRDPtoDP(sigma, n, max_lambda, verbose=False)

    accountant.get_shuff()

    epsilon, optimal_lambda = accountant.get_eps(delta=delta, coeff=1)

    return epsilon, optimal_lambda


def find_min_sigma(target_epsilon, target_delta, n, max_lambda=30, tol=1e-5, max_iterations=100):
    """
    Find the smallest sigma for which the
    ShuffGauss accountant certifies target (epsilon, delta)-DP.
    """

    # Find a feasible upper bound
    low = 1e-4
    high = 1.0

    eps_high, _ = epsilon_for_sigma(sigma=high, n=n, delta=target_delta, max_lambda=max_lambda)

    while eps_high > target_epsilon:
        high *= 2

        if high > 1e6:
            raise RuntimeError("Could not find feasible sigma")

        eps_high, _ = epsilon_for_sigma(sigma=high, n=n, delta=target_delta, max_lambda=max_lambda)

    # Binary search
    for _ in range(max_iterations):
        mid = (low + high) / 2

        eps_mid, _ = epsilon_for_sigma(sigma=mid, n=n, delta=target_delta, max_lambda=max_lambda)

        if eps_mid <= target_epsilon:
            high = mid
        else:
            low = mid

        if high - low < tol:
            break

    final_epsilon, optimal_lambda = epsilon_for_sigma(sigma=high, n=n, delta=target_delta, max_lambda=max_lambda)

    return high, final_epsilon, optimal_lambda
