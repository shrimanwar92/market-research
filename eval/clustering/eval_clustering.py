import json
import os
import sys

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)

from constants import (
    CLUSTER_CENTEROIDS_PATH,
    GOLD_DATASET_PATH,
    GOLD_LABELLED_DATASET_PATH,
    TRAIN_AUDIT_REPORT,
)


def summarize_features(frame, training_features):
    summary = {}

    for feature in training_features:
        values = frame[feature].astype(float)

        summary[feature] = {
            "nonmissing_count": int(values.count()),
            "missing_count": int(values.isna().sum()),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "p25": float(values.quantile(0.25)),
            "p75": float(values.quantile(0.75)),
            "min": float(values.min()),
            "max": float(values.max()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            "zero_pct_of_observed": float(values.eq(0).mean() * 100),
        }

    return summary


def summarize_distances(distances):
    return {
        "mean": float(np.mean(distances)),
        "p90": float(np.percentile(distances, 90)),
        "p95": float(np.percentile(distances, 95)),
    }


def generate_cluster_baseline(cluster_col="Cluster"):
    """Generate descriptive profiles and a distance baseline."""
    print("Loading labelled dataset...")
    df = pd.read_parquet(GOLD_LABELLED_DATASET_PATH)

    print("Loading training audit...")
    with open(TRAIN_AUDIT_REPORT, "r", encoding="utf-8") as file:
        audit = json.load(file)

    training_features = audit["training_features"]
    algorithm = audit["recommended_algorithm"]

    if df.empty:
        raise ValueError("The labelled dataset is empty.")

    if not df.columns.is_unique:
        raise ValueError("The labelled dataset contains duplicate column names.")

    if cluster_col not in df.columns:
        raise ValueError(f"Cluster column {cluster_col!r} was not found.")

    if df[cluster_col].isna().any():
        raise ValueError("Some rows have missing cluster labels.")

    if not training_features:
        raise ValueError("The training feature list is empty.")

    if len(training_features) != len(set(training_features)):
        raise ValueError("The training feature list contains duplicates.")

    if cluster_col in training_features:
        raise ValueError("Cluster labels cannot be included as training features.")

    feat_df = None
    backfilled_features = []

    for feature in training_features:
        needs_backfill = (feature not in df.columns) or (
            not is_numeric_dtype(df[feature])
        )
        if not needs_backfill:
            continue

        if feat_df is None:
            print("Loading feature-engineered dataset for backfill...")
            feat_df = pd.read_parquet(GOLD_DATASET_PATH)
            if feat_df.empty:
                raise ValueError("The feature-engineered dataset is empty.")
            if not feat_df.columns.is_unique:
                raise ValueError(
                    "The feature-engineered dataset contains duplicate column names."
                )

        if feature not in feat_df.columns or not is_numeric_dtype(
            feat_df[feature]
        ):
            raise ValueError(
                f"Feature {feature!r} is missing or non-numeric in both "
                "labelled and feature-engineered datasets."
            )

        if "generated_id" in df.columns and "generated_id" in feat_df.columns:
            if df["generated_id"].is_unique and feat_df["generated_id"].is_unique:
                lookup = feat_df.set_index("generated_id")[feature]
                df[feature] = df["generated_id"].map(lookup)
                backfilled_features.append(feature)
                continue

        if len(df) != len(feat_df):
            raise ValueError(
                f"Cannot backfill {feature!r}: row counts differ "
                f"({len(df)} vs {len(feat_df)}) and no unique ID key is available."
            )

        df[feature] = feat_df[feature].to_numpy()
        backfilled_features.append(feature)

    missing = [feature for feature in training_features if feature not in df.columns]
    if missing:
        raise ValueError(f"Missing training features: {missing}")

    nonnumeric = [
        feature
        for feature in training_features
        if not is_numeric_dtype(df[feature])
    ]
    if nonnumeric:
        raise ValueError(f"Training features must be numeric: {nonnumeric}")

    feature_matrix = df[training_features].to_numpy(
        dtype=float, na_value=np.nan
    )
    invalid_features = [
        feature
        for feature, valid in zip(
            training_features, np.isfinite(feature_matrix).all(axis=0)
        )
        if not valid
    ]
    if invalid_features:
        raise ValueError(
            "Training features contain missing or infinite values: "
            f"{invalid_features}"
        )

    baseline = {
        "algorithm": algorithm,
        "training_features": training_features,
        "cluster_count": int(df[cluster_col].nunique()),
        "n_samples": int(len(df)),
        "profile_metadata": {
            "feature_space": "values_as_stored_in_labelled_dataset",
            "centroid_definition": "arithmetic_mean_of_assigned_rows",
            "distance_definition": "euclidean_distance_to_assigned_group_mean",
            "std_definition": "sample_standard_deviation_ddof_1",
            "backfilled_features": backfilled_features,
        },
        "global_feature_stats": summarize_features(df, training_features),
        "centroids": {},
        "cluster_distribution": {},
        "cluster_profiles": {},
    }

    all_distances = []

    for cluster_id, group in df.groupby(cluster_col):
        cluster_key = str(cluster_id)
        cluster_matrix = group[training_features].to_numpy(dtype=float)
        centroid = cluster_matrix.mean(axis=0)
        distances = np.linalg.norm(cluster_matrix - centroid, axis=1)
        population_fraction = len(group) / len(df)

        baseline["centroids"][cluster_key] = centroid.tolist()
        baseline["cluster_distribution"][cluster_key] = population_fraction
        baseline["cluster_profiles"][cluster_key] = {
            "population": int(len(group)),
            "population_pct": float(population_fraction * 100),
            "feature_stats": summarize_features(group, training_features),
            "distance_stats": summarize_distances(distances),
        }
        all_distances.append(distances)

    baseline["global_distance"] = summarize_distances(
        np.concatenate(all_distances)
    )

    with open(CLUSTER_CENTEROIDS_PATH, "w", encoding="utf-8") as file:
        json.dump(baseline, file, indent=4, allow_nan=False)

    print(f"Clusters: {baseline['cluster_count']}")
    print(f"Samples: {baseline['n_samples']}")
    print(f"Backfilled features: {backfilled_features}")
    print(f"Baseline saved to: {CLUSTER_CENTEROIDS_PATH}")

    return baseline


if __name__ == "__main__":
    generate_cluster_baseline()
