import json
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../..")
    )
)

from constants import CLUSTER_BASELINE_PATH
from utils import Utils


class TrendEngine:

    # ============================================================
    # CONFIGURATION
    # ============================================================

    # Number of nearest-to-centroid candidates retained
    # before semantic deduplication.
    CLUSTER_CANDIDATE_POOL_SIZE = 100

    # Initial minimum review length.
    MIN_REPRESENTATIVE_WORD_COUNT = 60

    # Per-cluster fallback sequence.
    FALLBACK_REVIEW_WORD_COUNTS = [40, 20, 1]

    # Semantic deduplication threshold.
    SEMANTIC_SIMILARITY_THRESHOLD = 0.82

    # Rating direction thresholds.
    RATING_DIRECTION_THRESHOLD = 0.10
    STRONG_RATING_DIRECTION_THRESHOLD = 0.30

    # Sentiment direction threshold.
    SENTIMENT_DIRECTION_THRESHOLD = 0.05

    # Sentiment filtering.
    POSITIVE_SENTIMENT_THRESHOLD = 0.70
    NEGATIVE_SENTIMENT_THRESHOLD = 0.35

    # Duplicate handling.
    REMOVE_GLOBAL_DUPLICATE_REVIEWS = True

    # Product relevance.
    ENABLE_PRODUCT_RELEVANCE_CHECK = False
    PRODUCT_RELEVANCE_THRESHOLD = 0.35

    # Minimum quality.
    MIN_REVIEW_QUALITY_SCORE = 0.15

    # ============================================================
    # INITIALIZATION
    # ============================================================

    def __init__(self, parent):
        self.__dict__.update(parent.__dict__)

        self._cluster_baseline = self._load_cluster_baseline()

        self._cluster_centroids = (
            self._cluster_baseline.get("centroids", {})
        )

        self._cluster_training_features = (
            self._cluster_baseline.get(
                "training_features",
                []
            )
        )

    # ============================================================
    # CLUSTER BASELINE
    # ============================================================

    def _load_cluster_baseline(self) -> dict:

        try:
            with open(
                CLUSTER_BASELINE_PATH,
                "r",
                encoding="utf-8"
            ) as file:

                baseline = json.load(file)

            print(
                f"✅ Cluster baseline loaded from "
                f"{CLUSTER_BASELINE_PATH}"
            )

            return baseline

        except Exception as exc:

            print(
                f"⚠️ Warning: unable to load cluster baseline "
                f"from {CLUSTER_BASELINE_PATH}. "
                f"Error: {exc}"
            )

            return {}

    # ============================================================
    # GENERAL UTILITIES
    # ============================================================

    def weighted_average(
        self,
        df,
        value_col,
        weight_col="reviews"
    ):

        if (
            df.empty
            or weight_col not in df.columns
            or value_col not in df.columns
            or df[weight_col].sum() == 0
        ):
            return 0.0

        return (
            (df[value_col] * df[weight_col]).sum()
            / df[weight_col].sum()
        )

    def _normalize_review_text(self, value) -> str:

        if pd.isna(value):
            return ""

        text = (
            str(value)
            .replace("\x00", " ")
            .strip()
        )

        return " ".join(text.split())

    # ============================================================
    # REVIEW PREPARATION
    # ============================================================

    def _prepare_review_dataframe(
        self,
        reviews_df: pd.DataFrame
    ) -> pd.DataFrame:

        if (
            reviews_df.empty
            or self.review_column not in reviews_df.columns
        ):
            return pd.DataFrame()

        df = reviews_df.copy()

        df[self.review_column] = (
            df[self.review_column]
            .apply(self._normalize_review_text)
        )

        df = df[
            df[self.review_column] != ""
        ].copy()

        if df.empty:
            return df

        # Word count.
        df["word_count"] = (
            df[self.review_column]
            .str.split()
            .str.len()
        )

        # Normalized review used for exact duplicate detection.
        df["_normalized_review_text"] = (
            df[self.review_column]
            .str.lower()
            .str.replace(
                r"[^\w\s]",
                "",
                regex=True
            )
            .str.replace(
                r"\s+",
                " ",
                regex=True
            )
            .str.strip()
        )

        # IMPORTANT:
        # This removes exact duplicate textual reviews.
        #
        # If your dataset contains the same review multiple times
        # because of different CATEGORY_OPELLA rows, this prevents
        # those duplicated rows from dominating the representative
        # selection.
        df = (
            df.drop_duplicates(
                subset=["_normalized_review_text"],
                keep="first"
            )
            .copy()
        )

        return df

    def _remove_global_duplicate_reviews(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        if (
            df.empty
            or not self.REMOVE_GLOBAL_DUPLICATE_REVIEWS
            or "_normalized_review_text" not in df.columns
        ):
            return df

        return (
            df.sort_values(self.date_column)
            .drop_duplicates(
                subset=["_normalized_review_text"],
                keep="last"
            )
            .copy()
        )

    # ============================================================
    # DIRECTION
    # ============================================================

    def _get_directional_reviews(
        self,
        reviews_df: pd.DataFrame,
        direction: str
    ) -> pd.DataFrame:

        if reviews_df.empty:
            return pd.DataFrame()

        df = self._prepare_review_dataframe(
            reviews_df
        )

        if df.empty:
            return df

        if self.sentiment_column not in df.columns:

            return df

        sentiment = (
            pd.to_numeric(
                df[self.sentiment_column],
                errors="coerce"
            )
            .fillna(0.5)
        )

        if direction == "positive":

            return df[
                sentiment >= self.POSITIVE_SENTIMENT_THRESHOLD
            ].copy()

        if direction == "negative":

            return df[
                sentiment <= self.NEGATIVE_SENTIMENT_THRESHOLD
            ].copy()

        if direction in {
            "neutral",
            "baseline"
        }:

            return df

        return pd.DataFrame()

    def _determine_sentiment_direction(
        self,
        sentiment_change: Optional[float]
    ) -> str:

        if (
            sentiment_change is None
            or pd.isna(sentiment_change)
        ):
            return "baseline"

        if (
            sentiment_change
            >= self.SENTIMENT_DIRECTION_THRESHOLD
        ):
            return "positive"

        if (
            sentiment_change
            <= -self.SENTIMENT_DIRECTION_THRESHOLD
        ):
            return "negative"

        return "neutral"

    def _determine_performance_direction(
        self,
        mom_rating_change: Optional[float]
    ) -> str:

        if (
            mom_rating_change is None
            or pd.isna(mom_rating_change)
        ):
            return "baseline"

        if (
            mom_rating_change
            >= self.STRONG_RATING_DIRECTION_THRESHOLD
        ):
            return "strong_positive"

        if (
            mom_rating_change
            <= -self.STRONG_RATING_DIRECTION_THRESHOLD
        ):
            return "strong_negative"

        if (
            mom_rating_change
            >= self.RATING_DIRECTION_THRESHOLD
        ):
            return "positive"

        if (
            mom_rating_change
            <= -self.RATING_DIRECTION_THRESHOLD
        ):
            return "negative"

        return "neutral"

    # ============================================================
    # CLUSTER FEATURES
    # ============================================================

    def _get_valid_cluster_features(
        self,
        df: pd.DataFrame
    ) -> list:

        if not self._cluster_training_features:
            return []

        return [
            feature
            for feature in self._cluster_training_features
            if feature in df.columns
        ]

    # ============================================================
    # CENTROID DISTANCE
    # ============================================================

    def _calculate_centroid_distance(
        self,
        df: pd.DataFrame,
        cluster
    ) -> pd.DataFrame:

        if df.empty:
            return df

        df = df.copy()

        # Normalize cluster key.
        try:
            cluster_key = str(int(cluster))
        except Exception:
            cluster_key = str(cluster)

        centroid = self._cluster_centroids.get(
            cluster_key
        )

        features = self._get_valid_cluster_features(
            df
        )

        if centroid is None:

            print(
                f"⚠️ No centroid found for cluster "
                f"{cluster_key}"
            )

            df["_centroid_distance"] = np.inf
            df["_centroid_proximity"] = 0.0

            return df

        if not features:

            print(
                f"⚠️ No valid training features available "
                f"for cluster {cluster_key}"
            )

            df["_centroid_distance"] = np.inf
            df["_centroid_proximity"] = 0.0

            return df

        centroid_array = np.asarray(
            centroid,
            dtype=np.float32
        )

        if len(centroid_array) != len(features):

            print(
                f"⚠️ Centroid dimensionality mismatch "
                f"for cluster {cluster_key}. "
                f"Centroid={len(centroid_array)}, "
                f"Features={len(features)}"
            )

            df["_centroid_distance"] = np.inf
            df["_centroid_proximity"] = 0.0

            return df

        feature_matrix = (
            df[features]
            .apply(
                pd.to_numeric,
                errors="coerce"
            )
            .fillna(0.0)
            .to_numpy(
                dtype=np.float32
            )
        )

        # Euclidean distance from EACH review
        # to THIS cluster's centroid.
        distances = np.linalg.norm(
            feature_matrix - centroid_array,
            axis=1
        )

        df["_centroid_distance"] = distances

        df["_centroid_proximity"] = (
            1.0 / (1.0 + distances)
        )

        return df

    # ============================================================
    # REVIEW QUALITY
    # ============================================================

    def _calculate_review_quality(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        if df.empty:
            return df

        df = df.copy()

        word_count = (
            pd.to_numeric(
                df["word_count"],
                errors="coerce"
            )
            .fillna(0)
        )

        length_score = np.clip(
            word_count / 150.0,
            0.0,
            1.0
        )

        if self.sentiment_column in df.columns:

            sentiment = (
                pd.to_numeric(
                    df[self.sentiment_column],
                    errors="coerce"
                )
                .fillna(0.5)
            )

            sentiment_strength = (
                np.abs(sentiment - 0.5) * 2.0
            )

        else:

            sentiment_strength = 0.0

        unique_word_ratio = []

        for text in df[self.review_column]:

            words = text.lower().split()

            if words:

                ratio = min(
                    len(set(words))
                    / len(words),
                    1.0
                )

            else:

                ratio = 0.0

            unique_word_ratio.append(
                ratio
            )

        df["_review_quality_score"] = (
            0.40 * length_score
            + 0.30 * np.asarray(
                unique_word_ratio
            )
            + 0.30 * sentiment_strength
        )

        return df

    # ============================================================
    # CLUSTER COVERAGE DIAGNOSTIC
    # ============================================================

    def _print_cluster_coverage(
        self,
        reviews_df: pd.DataFrame,
        label: str = ""
    ):

        if (
            reviews_df.empty
            or self.cluster_column not in reviews_df.columns
        ):
            print(
                f"⚠️ No cluster information available "
                f"for {label}"
            )
            return

        cluster_counts = (
            reviews_df[self.cluster_column]
            .dropna()
            .value_counts()
            .sort_index()
        )

        if cluster_counts.empty:

            print(
                f"⚠️ No clusters found for {label}"
            )

            return

        clusters = []

        for cluster, count in cluster_counts.items():

            try:
                cluster_key = str(int(cluster))
            except Exception:
                cluster_key = str(cluster)

            clusters.append(
                f"{cluster_key}: {count}"
            )

        print(
            f"📊 Cluster coverage {label}: "
            + " | ".join(clusters)
        )

    # ============================================================
    # REPRESENTATIVE CANDIDATES
    # ============================================================

    def _get_cluster_representative_candidates(
        self,
        reviews_df: pd.DataFrame,
        direction: str,
        min_words: Optional[int] = None
    ) -> pd.DataFrame:

        if reviews_df.empty:
            return pd.DataFrame()

        if self.cluster_column not in reviews_df.columns:

            print(
                f"⚠️ Cluster column not found: "
                f"{self.cluster_column}"
            )

            return pd.DataFrame()

        df = self._get_directional_reviews(
            reviews_df,
            direction
        )

        if df.empty:
            return pd.DataFrame()

        df = df[
            df[self.cluster_column].notna()
        ].copy()

        if df.empty:
            return pd.DataFrame()

        min_words = (
            self.MIN_REPRESENTATIVE_WORD_COUNT
            if min_words is None
            else min_words
        )

        representative_frames = []

        # ========================================================
        # IMPORTANT:
        #
        # Every cluster is processed independently.
        #
        # For each cluster:
        #
        #     reviews
        #        ↓
        #     THIS cluster's centroid
        #        ↓
        #     distance
        #        ↓
        #     nearest reviews
        #
        # ========================================================

        for cluster, cluster_df in df.groupby(
            self.cluster_column,
            sort=True
        ):

            cluster_df = cluster_df.copy()

            # Calculate distance to THIS cluster's centroid.
            cluster_df = (
                self._calculate_centroid_distance(
                    cluster_df,
                    cluster
                )
            )

            # Calculate quality.
            cluster_df = (
                self._calculate_review_quality(
                    cluster_df
                )
            )

            # Apply word count for THIS cluster.
            eligible = cluster_df[
                cluster_df["word_count"] >= min_words
            ].copy()

            if eligible.empty:
                continue

            # ====================================================
            # PRIMARY RANKING:
            #     closest to cluster centroid
            #
            # SECONDARY:
            #     review quality
            # ====================================================

            eligible = (
                eligible.sort_values(
                    by=[
                        "_centroid_distance",
                        "_review_quality_score"
                    ],
                    ascending=[
                        True,
                        False
                    ]
                )
                .head(
                    self.CLUSTER_CANDIDATE_POOL_SIZE
                )
                .copy()
            )

            eligible[
                "_representative_cluster"
            ] = cluster

            representative_frames.append(
                eligible
            )

        if not representative_frames:
            return pd.DataFrame()

        return pd.concat(
            representative_frames,
            axis=0,
            ignore_index=True
        )

    # ============================================================
    # SEMANTIC DEDUPLICATION
    # ============================================================

    def _semantic_deduplicate_cluster(
        self,
        cluster_df: pd.DataFrame,
        similarity_threshold: float
    ) -> pd.DataFrame:

        if cluster_df.empty:
            return cluster_df

        # Closest centroid first.
        df = (
            cluster_df.sort_values(
                by=[
                    "_centroid_distance",
                    "_review_quality_score"
                ],
                ascending=[
                    True,
                    False
                ]
            )
            .reset_index(drop=True)
        )

        reviews = (
            df[self.review_column]
            .tolist()
        )

        if len(reviews) <= 1:
            return df

        try:

            embeddings = (
                Utils.execute_onnx_embedding(
                    reviews
                )
            )

            similarity_matrix = (
                cosine_similarity(
                    embeddings
                )
            )

        except Exception as exc:

            print(
                f"⚠️ Semantic deduplication failed. "
                f"Error: {exc}"
            )

            return df

        selected_indices = []

        for i in range(len(reviews)):

            if not selected_indices:

                selected_indices.append(i)
                continue

            # Only compare against reviews already selected
            # from THIS cluster.
            if not any(
                similarity_matrix[i, j]
                >= similarity_threshold
                for j in selected_indices
            ):

                selected_indices.append(i)

        return df.iloc[
            selected_indices
        ].copy()

    # ============================================================
    # REPRESENTATIVE REVIEW SELECTION
    # ============================================================

    def _select_representative_reviews_dataframe(
        self,
        reviews_df: pd.DataFrame,
        direction: str,
        similarity_threshold: float = SEMANTIC_SIMILARITY_THRESHOLD
    ) -> pd.DataFrame:

        if reviews_df.empty:
            return pd.DataFrame()

        if self.cluster_column not in reviews_df.columns:

            print(
                f"⚠️ Cluster column not found: "
                f"{self.cluster_column}"
            )

            return pd.DataFrame()

        # ========================================================
        # First determine which clusters actually belong to the
        # product.
        # ========================================================

        directional_df = (
            self._get_directional_reviews(
                reviews_df,
                direction
            )
        )

        if directional_df.empty:
            return pd.DataFrame()

        directional_df = directional_df[
            directional_df[
                self.cluster_column
            ].notna()
        ].copy()

        if directional_df.empty:
            return pd.DataFrame()

        # Diagnostic.
        self._print_cluster_coverage(
            directional_df,
            label=f"direction={direction}"
        )

        thresholds = list(
            dict.fromkeys(
                [
                    self.MIN_REPRESENTATIVE_WORD_COUNT
                ]
                + self.FALLBACK_REVIEW_WORD_COUNTS
            )
        )

        cluster_frames = []

        # ========================================================
        # CRITICAL CHANGE:
        #
        # Process EACH cluster independently.
        #
        # This means cluster 0 succeeding does NOT prevent
        # cluster 9 from trying its fallback thresholds.
        # ========================================================

        for cluster, cluster_df in directional_df.groupby(
            self.cluster_column,
            sort=True
        ):

            try:
                cluster_key = str(
                    int(cluster)
                )
            except Exception:
                cluster_key = str(cluster)

            print(
                f"🔎 Selecting representatives "
                f"for cluster {cluster_key} "
                f"({len(cluster_df)} reviews)"
            )

            selected_candidates = (
                pd.DataFrame()
            )

            # ====================================================
            # FALLBACK IS NOW PER CLUSTER
            # ====================================================

            for min_words in thresholds:

                candidate_df = (
                    self._get_cluster_representative_candidates(
                        cluster_df,
                        direction="baseline",
                        min_words=min_words
                    )
                )

                # Since cluster_df contains only this cluster,
                # candidate_df is also restricted to this cluster.

                if not candidate_df.empty:

                    selected_candidates = (
                        candidate_df
                    )

                    print(
                        f"   ✓ Cluster {cluster_key}: "
                        f"{len(candidate_df)} candidates "
                        f"using minimum "
                        f"{min_words} words"
                    )

                    break

                print(
                    f"   ↳ Cluster {cluster_key}: "
                    f"no candidates at "
                    f"{min_words} words"
                )

            # No review available even at 1 word.
            if selected_candidates.empty:

                print(
                    f"   ⚠️ Cluster {cluster_key}: "
                    f"no representative candidate found"
                )

                continue

            # ====================================================
            # SEMANTIC DEDUPLICATION
            #
            # Per cluster.
            # ====================================================

            deduped = (
                self._semantic_deduplicate_cluster(
                    selected_candidates,
                    similarity_threshold
                )
            )

            if deduped.empty:
                continue

            cluster_frames.append(
                deduped
            )

            print(
                f"   ✅ Cluster {cluster_key}: "
                f"{len(deduped)} final representative "
                f"reviews"
            )

        if not cluster_frames:

            print(
                "⚠️ No representative reviews "
                "could be selected."
            )

            return pd.DataFrame()

        # ========================================================
        # COMBINE ALL CLUSTERS
        # ========================================================

        result = (
            pd.concat(
                cluster_frames,
                axis=0,
                ignore_index=True
            )
            .sort_values(
                by=[
                    "_representative_cluster",
                    "_centroid_distance",
                    "_review_quality_score"
                ],
                ascending=[
                    True,
                    True,
                    False
                ]
            )
            .reset_index(drop=True)
        )

        # ========================================================
        # FINAL COVERAGE DIAGNOSTIC
        # ========================================================

        selected_clusters = []

        for cluster in (
            result["_representative_cluster"]
            .dropna()
            .unique()
        ):

            try:
                selected_clusters.append(
                    str(int(cluster))
                )
            except Exception:
                selected_clusters.append(
                    str(cluster)
                )

        print(
            "📌 Final representative cluster coverage: "
            + ", ".join(
                sorted(
                    selected_clusters,
                    key=lambda x: int(x)
                    if x.isdigit()
                    else x
                )
            )
        )

        return result

    # ============================================================
    # REPRESENTATIVE REVIEWS WITH CLUSTER
    # ============================================================

    def _select_representative_reviews_with_cluster(
        self,
        reviews_df: pd.DataFrame,
        direction: str,
        similarity_threshold: float = SEMANTIC_SIMILARITY_THRESHOLD
    ) -> dict:

        representative_df = (
            self._select_representative_reviews_dataframe(
                reviews_df,
                direction,
                similarity_threshold
            )
        )

        if representative_df.empty:
            return {}

        clustered_reviews = {}

        for _, row in representative_df.iterrows():

            cluster = (
                row["_representative_cluster"]
            )

            try:
                cluster_key = str(
                    int(cluster)
                )
            except Exception:
                cluster_key = str(cluster)

            review = row[
                self.review_column
            ]

            if review:

                clustered_reviews.setdefault(
                    cluster_key,
                    []
                ).append(
                    review
                )

        return clustered_reviews

    # ============================================================
    # PUBLIC REPRESENTATIVE REVIEW METHODS
    # ============================================================

    def _select_representative_reviews(
        self,
        reviews_df: pd.DataFrame,
        direction: str,
        similarity_threshold: float = SEMANTIC_SIMILARITY_THRESHOLD
    ) -> dict:

        return (
            self._select_representative_reviews_with_cluster(
                reviews_df,
                direction,
                similarity_threshold
            )
        )

    def _select_balanced_reviews(
        self,
        reviews_df: pd.DataFrame,
        similarity_threshold: float = SEMANTIC_SIMILARITY_THRESHOLD
    ) -> dict:

        return self._select_representative_reviews(
            reviews_df,
            direction="neutral",
            similarity_threshold=similarity_threshold
        )

    def _select_baseline_reviews(
        self,
        reviews_df: pd.DataFrame
    ) -> dict:

        return self._select_representative_reviews(
            reviews_df,
            direction="baseline"
        )

    # ============================================================
    # DRIVER VALIDATION
    # ============================================================

    def _is_valid_driver(
        self,
        driver
    ) -> bool:

        if driver is None:
            return False

        driver = str(driver).strip()

        if not driver:
            return False

        if (
            driver.startswith("<")
            and driver.endswith(">")
        ):
            return False

        invalid_patterns = [
            "<why customers choose",
            "<what customers like",
            "<what customers dislike",
            "<customer frustration",
            "<customer satisfaction",
        ]

        normalized = driver.lower()

        if any(
            normalized.startswith(pattern)
            for pattern in invalid_patterns
        ):
            return False

        return len(
            driver.split()
        ) >= 2

    def _extract_driver_list(
        self,
        reviews_df: pd.DataFrame,
        driver_column: str,
        top_n: int = 4
    ) -> list:

        if (
            reviews_df.empty
            or driver_column not in reviews_df.columns
        ):
            return []

        values = (
            reviews_df[driver_column]
            .dropna()
        )

        if values.empty:
            return []

        driver_counts = {}
        driver_display = {}

        def add_driver(driver):

            if not self._is_valid_driver(
                driver
            ):
                return

            driver = str(
                driver
            ).strip()

            normalized = driver.lower()

            driver_counts[
                normalized
            ] = (
                driver_counts.get(
                    normalized,
                    0
                ) + 1
            )

            driver_display[
                normalized
            ] = driver

        for value in values:

            if isinstance(value, list):

                for item in value:

                    if isinstance(
                        item,
                        str
                    ):

                        add_driver(
                            item
                        )

                    elif isinstance(
                        item,
                        dict
                    ):

                        add_driver(
                            item.get(
                                "driver"
                            )
                            or item.get(
                                "name"
                            )
                            or item.get(
                                "label"
                            )
                            or item.get(
                                "text"
                            )
                        )

            elif isinstance(
                value,
                dict
            ):

                for key in value.keys():

                    add_driver(
                        key
                    )

            elif isinstance(
                value,
                str
            ):

                add_driver(
                    value
                )

        if not driver_counts:
            return []

        ranked = sorted(
            driver_counts.items(),
            key=lambda x: (
                x[1],
                driver_display[x[0]]
            ),
            reverse=True
        )

        return [
            driver_display[
                normalized
            ]
            for normalized, _ in ranked[
                :top_n
            ]
        ]

    # ============================================================
    # MONTHLY DIRECTIONAL ANALYSIS
    # ============================================================

    def _build_directional_month(
        self,
        current_df: pd.DataFrame,
        previous_df: pd.DataFrame,
        performance_direction: str,
        top_n_reviews: int = None,
        top_n_drivers: int = 4,
        top_n_clusters: int = 5,
    ) -> dict:

        result = {}

        directional_base = (
            "positive"
            if performance_direction
            in {
                "positive",
                "strong_positive"
            }
            else
            "negative"
            if performance_direction
            in {
                "negative",
                "strong_negative"
            }
            else
            "neutral"
        )

        # ========================================================
        # POSITIVE
        # ========================================================

        if directional_base == "positive":

            directional_reviews = (
                self._get_directional_reviews(
                    current_df,
                    "positive"
                )
            )

            result[
                "representative_reviews"
            ] = (
                self._select_representative_reviews(
                    current_df,
                    direction="positive"
                )
            )

            satisfaction_drivers = (
                self._extract_driver_list(
                    directional_reviews,
                    "satisfaction_drivers",
                    top_n=top_n_drivers
                )
            )

            if satisfaction_drivers:

                result[
                    "satisfaction_drivers"
                ] = satisfaction_drivers

            decision_drivers = (
                self._extract_driver_list(
                    directional_reviews,
                    "decision_drivers",
                    top_n=top_n_drivers
                )
            )

            if decision_drivers:

                result[
                    "decision_drivers"
                ] = decision_drivers

        # ========================================================
        # NEGATIVE
        # ========================================================

        elif directional_base == "negative":

            directional_reviews = (
                self._get_directional_reviews(
                    current_df,
                    "negative"
                )
            )

            result[
                "representative_reviews"
            ] = (
                self._select_representative_reviews(
                    current_df,
                    direction="negative"
                )
            )

            frustration_drivers = (
                self._extract_driver_list(
                    directional_reviews,
                    "frustration_drivers",
                    top_n=top_n_drivers
                )
            )

            if frustration_drivers:

                result[
                    "frustration_drivers"
                ] = frustration_drivers

        # ========================================================
        # NEUTRAL / BASELINE
        # ========================================================

        else:

            result[
                "representative_reviews"
            ] = (
                self._select_representative_reviews(
                    current_df,
                    direction="neutral"
                )
            )

            decision_drivers = (
                self._extract_driver_list(
                    current_df,
                    "decision_drivers",
                    top_n=top_n_drivers
                )
            )

            if decision_drivers:

                result[
                    "decision_drivers"
                ] = decision_drivers

            satisfaction_drivers = (
                self._extract_driver_list(
                    current_df,
                    "satisfaction_drivers",
                    top_n=top_n_drivers
                )
            )

            if satisfaction_drivers:

                result[
                    "satisfaction_drivers"
                ] = satisfaction_drivers

            frustration_drivers = (
                self._extract_driver_list(
                    current_df,
                    "frustration_drivers",
                    top_n=top_n_drivers
                )
            )

            if frustration_drivers:

                result[
                    "frustration_drivers"
                ] = frustration_drivers

        return result

    # ============================================================
    # MAIN ANALYSIS
    # ============================================================

    def analyze(
        self,
        product_df: pd.DataFrame,
        window_months: int = 2,
        top_n_reviews: int = None,
        top_n_drivers: int = 4,
        top_n_clusters: int = 5,
    ) -> dict:

        if product_df.empty:
            return {}

        df = product_df.copy()

        required_columns = [
            self.review_column,
            self.sentiment_column,
            self.cluster_column,
            self.date_column,
            self.rating_column,
        ]

        missing_columns = [
            col
            for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:

            raise ValueError(
                "TrendEngine missing required "
                f"columns: {missing_columns}"
            )

        # ========================================================
        # DATE
        # ========================================================

        df[self.date_column] = (
            pd.to_datetime(
                df[self.date_column],
                errors="coerce"
            )
        )

        df = df.dropna(
            subset=[
                self.date_column
            ]
        ).copy()

        if df.empty:
            return {}

        # ========================================================
        # REVIEW TEXT
        # ========================================================

        df[self.review_column] = (
            df[self.review_column]
            .apply(
                self._normalize_review_text
            )
        )

        df = df[
            df[self.review_column] != ""
        ].copy()

        if df.empty:
            return {}

        # ========================================================
        # PREPARE REVIEWS
        # ========================================================

        df = (
            self._prepare_review_dataframe(
                df
            )
        )

        # ========================================================
        # GLOBAL DUPLICATE REMOVAL
        # ========================================================

        df = (
            self._remove_global_duplicate_reviews(
                df
            )
        )

        if df.empty:
            return {}

        # ========================================================
        # INITIAL PRODUCT CLUSTER COVERAGE
        # ========================================================

        self._print_cluster_coverage(
            df,
            label="product input"
        )

        # ========================================================
        # SORT BY DATE
        # ========================================================

        df = (
            df.sort_values(
                self.date_column
            )
            .reset_index(
                drop=True
            )
        )

        # ========================================================
        # MONTH
        # ========================================================

        df["_period"] = (
            df[self.date_column]
            .dt.to_period("M")
        )

        monthly_groups = [
            {
                "period": str(period),
                "month_df": month_df.copy()
            }
            for period, month_df
            in df.groupby(
                "_period",
                sort=True
            )
        ]

        timeline = []

        # ========================================================
        # MONTHLY LOOP
        # ========================================================

        for i, current in enumerate(
            monthly_groups
        ):

            current_df = (
                current["month_df"]
            )

            previous_df = (
                pd.DataFrame()
                if i == 0
                else monthly_groups[
                    i - 1
                ]["month_df"]
            )

            current_reviews = len(
                current_df
            )

            current_rating = round(
                pd.to_numeric(
                    current_df[
                        self.rating_column
                    ],
                    errors="coerce"
                ).mean(),
                3
            )

            current_sentiment = round(
                pd.to_numeric(
                    current_df[
                        self.sentiment_column
                    ],
                    errors="coerce"
                ).mean(),
                3
            )

            month_result = {
                "period": current["period"],
                "reviews": current_reviews,
                "average_rating": current_rating,
                "average_sentiment": current_sentiment,
            }

            # ====================================================
            # BASELINE MONTH
            # ====================================================

            if i == 0:

                month_result.update(
                    {
                        "sentiment_direction": "baseline",
                        "mom_review_change_pct": None,
                        "mom_rating_change": None,
                        "mom_sentiment_change": None,

                        "representative_reviews":
                            self._select_representative_reviews(
                                current_df,
                                direction="baseline"
                            ),
                    }
                )

                timeline.append(
                    month_result
                )

                continue

            # ====================================================
            # PREVIOUS MONTH
            # ====================================================

            previous_reviews = len(
                previous_df
            )

            previous_rating = (
                pd.to_numeric(
                    previous_df[
                        self.rating_column
                    ],
                    errors="coerce"
                ).mean()
            )

            previous_sentiment = (
                pd.to_numeric(
                    previous_df[
                        self.sentiment_column
                    ],
                    errors="coerce"
                ).mean()
            )

            mom_review_change_pct = (
                None
                if previous_reviews == 0
                else round(
                    (
                        current_reviews
                        - previous_reviews
                    )
                    / previous_reviews
                    * 100,
                    2
                )
            )

            mom_rating_change = round(
                current_rating
                - previous_rating,
                3
            )

            mom_sentiment_change = round(
                current_sentiment
                - previous_sentiment,
                3
            )

            # ====================================================
            # DIRECTIONS
            # ====================================================

            performance_direction = (
                self._determine_performance_direction(
                    mom_rating_change
                )
            )

            sentiment_direction = (
                self._determine_sentiment_direction(
                    mom_sentiment_change
                )
            )

            month_result.update(
                {
                    "sentiment_direction":
                        sentiment_direction,

                    "mom_review_change_pct":
                        mom_review_change_pct,

                    "mom_rating_change":
                        mom_rating_change,

                    "mom_sentiment_change":
                        mom_sentiment_change,
                }
            )

            # ====================================================
            # DIRECTIONAL ANALYSIS
            # ====================================================

            directional_result = (
                self._build_directional_month(
                    current_df,
                    previous_df,
                    performance_direction,
                    top_n_reviews,
                    top_n_drivers,
                    top_n_clusters
                )
            )

            month_result.update(
                directional_result
            )

            timeline.append(
                month_result
            )

        return {
            "timeline": timeline
        }