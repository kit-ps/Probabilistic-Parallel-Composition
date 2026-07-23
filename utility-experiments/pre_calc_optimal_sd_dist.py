import uuid

import pandas as pd

import gaussian_dp as gdp
import util

TEXAS_LEN = 925128

minimum_delta = 1 / (10 ** 9)

E, K = [], []
OSD, TD = [], []
MCVAR, ITERS = [], []
START_SDS, MI = [], []

start_sd = 1
mc_repetitions = 5 * 10 ** 5
increase_factor_sd = 0.5

UU = str(uuid.uuid4())[:6]

for eps in [1.0, 2.0]:
    iter_start_sd = start_sd
    for k in [2, 4, 6, 8, 10]:
        equal_importance = [1 / k] * k
        mechanism_importance = util.sample_perfect_weights(TEXAS_LEN, k, limit=10000)
        print(eps, k, mechanism_importance)
        try:
            START_SDS.append(iter_start_sd)
            optimal_sd, target_delta, mc_var, iters = gdp.calculate_sd_prob_parallel(eps,
                                                                                     minimum_delta,
                                                                                     partition_weights=equal_importance,
                                                                                     mechanism_importance=mechanism_importance,
                                                                                     start_sd=iter_start_sd,
                                                                                     mc_repititions=mc_repetitions,
                                                                                     increase_factor_sd=increase_factor_sd)
            E.append(eps)
            K.append(k)
            OSD.append(optimal_sd)
            TD.append(target_delta)
            MCVAR.append(mc_var)
            ITERS.append(iters)

            t1 = "w"
            for w in mechanism_importance:
                t1 = t1 + "_" + str(w)[2:10]
            MI.append(t1)

            iter_start_sd = optimal_sd
        except Exception as e:
            print(e)
            E.append(eps)
            K.append(k)
            OSD.append(-1)
            TD.append(-1)
            MCVAR.append(-1)
            ITERS.append(-1)
            MI.append(-1)

        df = pd.DataFrame({'eps': E,
                           'k': K,
                           'MI': MI,
                           'sd': OSD,
                           'target_delta': TD,
                           'mc_var': MCVAR,
                           'iters': ITERS,
                           'start_sd': START_SDS,
                           'mc_repititions': [mc_repetitions] * len(E),
                           'increase_factor_sd': [increase_factor_sd] * len(E), })

        df.to_csv(f"precompute/{UU}_dist_optimal_sds.csv", index=False)
