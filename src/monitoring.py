
import pandas as pd
import numpy as np

from src.data_cleaning import clean_data


NUMERIC_FEATURES = [
    "panel_area_m2",
    "sunshine_hours",
    "temp_c",
    "dust_days",
    "panel_age_yr",
    "cloud_cover_pct",
]


def calculate_psi(expected, actual, bins=10, epsilon=1e-6):
    """Calculate PSI using training-data bin boundaries."""
    expected = pd.Series(expected).dropna()
    actual = pd.Series(actual).dropna()

    if expected.empty or actual.empty:
        raise ValueError("Cannot calculate PSI for empty data.")

    # Use training distribution to establish 10 bin boundaries.
    boundaries = np.unique(
        np.quantile(expected, np.linspace(0, 1, bins + 1))
    )

    if len(boundaries) < 2:
        return 0.0

    boundaries[0] = -np.inf
    boundaries[-1] = np.inf

    expected_counts = pd.cut(
        expected, bins=boundaries, include_lowest=True
    ).value_counts(sort=False)

    actual_counts = pd.cut(
        actual, bins=boundaries, include_lowest=True
    ).value_counts(sort=False)

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    expected_pct = expected_pct.clip(lower=epsilon)
    actual_pct = actual_pct.clip(lower=epsilon)

    return float(
        ((actual_pct - expected_pct) *
         np.log(actual_pct / expected_pct)).sum()
    )


def run_psi_monitoring(
    train_path="data/raw/train.csv",
    later_path="data/raw/later.csv",
):
    train = clean_data(pd.read_csv(train_path))
    later = clean_data(pd.read_csv(later_path))

    results = {}

    for column in NUMERIC_FEATURES:
        results[column] = calculate_psi(
            train[column],
            later[column],
            bins=10,
        )

    most_drifted = max(results, key=results.get)

    return results, most_drifted


if __name__ == "__main__":
    psi_results, most_drifted = run_psi_monitoring()

    print("\nPSI Results:")
    for feature, score in psi_results.items():
        print(f"{feature}: {score:.6f}")

    print(f"\nMost drifted feature: {most_drifted}")
