import argparse
from pathlib import Path

import pandas as pd

from shuffle_dp import find_min_sigma


def normalize_input_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize expected input column names.

    Accepts either:
    - eps
    - epsilon

    The output always uses:
    - eps
    - k
    - delta
    """
    df = df.copy()

    if "epsilon" in df.columns and "eps" not in df.columns:
        df = df.rename(columns={"epsilon": "eps"})

    required_columns = {"eps", "k", "delta"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Input CSV is missing required columns: {sorted(missing_columns)}"
        )

    return df


def load_existing_results(results_path: Path) -> pd.DataFrame:
    if results_path.exists():
        return pd.read_csv(results_path, float_precision="round_trip")

    return pd.DataFrame(
        columns=[
            "eps",
            "k",
            "delta",
            "n",
            "sigma",
            "certified_epsilon",
            "optimal_lambda",
        ]
    )


def build_missing_jobs(
    input_df: pd.DataFrame,
    existing_results_df: pd.DataFrame,
    dataset_sizes: list[int],
) -> pd.DataFrame:
    combinations_df = (
        input_df[["eps", "k", "delta"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    sizes_df = pd.DataFrame({"n": dataset_sizes})

    jobs_df = combinations_df.merge(sizes_df, how="cross")

    if existing_results_df.empty:
        return jobs_df

    existing_keys_df = existing_results_df[["eps", "k", "delta", "n"]].drop_duplicates()

    merged_df = jobs_df.merge(
        existing_keys_df,
        on=["eps", "k", "delta", "n"],
        how="left",
        indicator=True,
    )

    missing_jobs_df = merged_df[merged_df["_merge"] == "left_only"]
    missing_jobs_df = missing_jobs_df.drop(columns=["_merge"])

    return missing_jobs_df.reset_index(drop=True)


def calculate_missing_results(
    missing_jobs_df: pd.DataFrame,
    max_lambda: int,
    tol: float,
    max_iterations: int,
) -> pd.DataFrame:
    results = []

    total = len(missing_jobs_df)

    for index, row in missing_jobs_df.iterrows():
        eps = float(row["eps"])
        k = row["k"]
        delta = float(row["delta"])
        n = int(row["n"])

        print(
            f"[{index + 1}/{total}] Computing sigma for "
            f"eps={eps}, k={k}, delta={delta}, n={n}"
        )

        sigma, certified_epsilon, optimal_lambda = find_min_sigma(
            target_epsilon=eps,
            target_delta=delta,
            n=n,
            max_lambda=max_lambda,
            tol=tol,
            max_iterations=max_iterations,
        )

        results.append(
            {
                "eps": eps,
                "k": k,
                "delta": delta,
                "n": n,
                "sigma": sigma,
                "certified_epsilon": certified_epsilon,
                "optimal_lambda": optimal_lambda,
            }
        )

    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Precalculate optimal sigma values for eps, k, delta, and dataset size combinations."
    )

    parser.add_argument(
        "--input-csv",
        default="optimal_sds_equal_census.csv",
        help="CSV file containing eps, k, and delta columns.",
    )

    parser.add_argument(
        "--output-csv",
        default="optimal_sds_shuffling.csv",
        help="CSV file where computed sigma values are stored.",
    )

    parser.add_argument(
        "--dataset-sizes",
        nargs="+",
        type=int,
        required=True,
        help="Dataset sizes to evaluate, e.g. --dataset-sizes 1000 5000 10000",
    )

    parser.add_argument(
        "--max-lambda",
        type=int,
        default=30,
        help="Maximum lambda passed to find_min_sigma.",
    )

    parser.add_argument(
        "--tol",
        type=float,
        default=1e-5,
        help="Binary search tolerance passed to find_min_sigma.",
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=100,
        help="Maximum binary search iterations passed to find_min_sigma.",
    )

    args = parser.parse_args()

    input_path = Path(args.input_csv)
    output_path = Path(args.output_csv)

    input_df = pd.read_csv(input_path, float_precision="round_trip")
    input_df = normalize_input_columns(input_df)

    existing_results_df = load_existing_results(output_path)

    missing_jobs_df = build_missing_jobs(
        input_df=input_df,
        existing_results_df=existing_results_df,
        dataset_sizes=args.dataset_sizes,
    )

    if missing_jobs_df.empty:
        print("No missing combinations found. Results CSV is already complete.")
        return

    new_results_df = calculate_missing_results(
        missing_jobs_df=missing_jobs_df,
        max_lambda=args.max_lambda,
        tol=args.tol,
        max_iterations=args.max_iterations,
    )

    combined_results_df = pd.concat(
        [existing_results_df, new_results_df],
        ignore_index=True,
    )

    combined_results_df = combined_results_df.drop_duplicates(
        subset=["eps", "k", "delta", "n"],
        keep="last",
    )

    combined_results_df = combined_results_df.sort_values(
        by=["eps", "k", "delta", "n"],
    )

    combined_results_df.to_csv(output_path, index=False)

    print(f"Saved {len(new_results_df)} new results to {output_path}")
    print(f"Total cached results: {len(combined_results_df)}")


if __name__ == "__main__":
    main()