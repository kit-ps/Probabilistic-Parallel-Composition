import uuid

import numpy as np
import pandas as pd

from gaussian_dp import Delta_Gaussian_MonteCarlo


def cli(eps):

    MC_REPETITIONS = 500000
    start_sd = 1
    sd_increment = 1
    print(eps, start_sd, sd_increment)

    #for k in [2, 4, 6, 8, 10, 12, 15, 17, 20, 23, 25, 27, 50, 100, 250, 500, 1000]:
    for k in [2, 4, 6, 8, 10]:

        uid = str(uuid.uuid4())[:6]
        print(k, uid)

        equal_importance = [1 / k] * k
        mechanism_importance = equal_importance
        partition_weights = equal_importance

        target_delta = 1 / (10 ** 9)
        gaussian_noise_weights = (1/np.array(mechanism_importance))/sum(1/np.array(mechanism_importance))

        sd = start_sd
        i = 0

        Ks, Is, SDs, DELTAS, MC_SDs = [], [], [], [], []

        best_delta = float('inf')
        while True:
            delta, _, sd_mc_p, _ = Delta_Gaussian_MonteCarlo(MC_REPETITIONS, sd=sd, target_eps=eps, weights_partition=partition_weights, weights_noise=gaussian_noise_weights)

            print(f"k={k} - {i:03d} - sd={sd:.1f} - delta={delta} - sd_mc_p={sd_mc_p}")
            Ks.append(k)
            Is.append(i)
            SDs.append(sd)
            DELTAS.append(delta)
            MC_SDs.append(sd_mc_p)

            if delta < target_delta:
                break

            sd += sd_increment
            i += 1

            if i > 100:
                break

            if delta < best_delta:
                best_delta = delta
                df = pd.DataFrame({'eps': [eps] * len(Ks),
                                   'k': [k] * len(Ks),
                                   'target_delta': [target_delta] * len(Ks),
                                   'i': Is,
                                   'sd': SDs,
                                   'delta': DELTAS,
                                   'mc_var': MC_SDs
                                   })

                df.to_csv(f"precompute/{uid}_{k}_optimal_sds_equal.csv", index=False)

        df = pd.DataFrame({'eps': [eps]*len(Ks),
                           'k': [k]*len(Ks),
                           'target_delta': [target_delta]*len(Ks),
                           'i': Is,
                           'sd': SDs,
                           'delta': DELTAS,
                           'mc_var': MC_SDs
                           })

        df.to_csv(f"precompute/{uid}_{k}_optimal_sds_equal.csv", index=False)
        print()


if __name__ == "__main__":
    cli(2.0)