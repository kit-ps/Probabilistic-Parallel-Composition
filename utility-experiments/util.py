import numpy as np

def make_weights_perfect(dataset_size: int, weights):
    counts = np.floor(weights * dataset_size).astype(int)
    remainder = dataset_size - counts.sum()
    if remainder > 0:
        # get the indices in the partitions that have the largest amount of probability left unassigned
        frac_order = np.argsort(-(weights * dataset_size - counts))
        counts[frac_order[:remainder]] += 1

    post_weights = counts / dataset_size
    post_counts = (post_weights * dataset_size).astype(int)
    remainder = dataset_size - post_counts.sum()
    return post_weights, post_counts, remainder

def sample_perfect_weights(dataset_size: int, partition_count=6, limit=1000):

    for i in range(limit):

        weights = np.sort(np.random.dirichlet(np.ones(partition_count)))[::-1]

        post_weights, post_counts, remainder = make_weights_perfect(dataset_size, weights)
        if remainder > 0:
            continue

        # Check whether all partitions will have elments
        if sum(post_counts > 0) == partition_count:
            #update weights to make perfect partitions
            return post_weights

    raise ValueError(f"No suitable weights found for {partition_count} after {limit} attempts, maybe the dataset size is too small?")