import pandas as pd
import sys
import os
import json
from copy import deepcopy

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from constants import (
    CLEANED_DATASET_PATH,
    GOLD_LABELLED_DATASET_PATH, 
    GOLD_MAPPED_DATASET_PATH, 
    UNIVERSAL_PERSONAS_PATH,
    AUTO_INC_ID
)
from utils import Utils
from analytics.pipelines.amazon import AmazonReportGenerator

class ClusterAnalysis:
    MODEL_OUTPUT_COLUMNS = ["Cluster", "Certainty", "Feature_Sentiment_Score"]

    @classmethod
    def generate_gold_mapping(cls):
        print("📖 Generating gold mapping dataset...")
        df_labelled = Utils.read_data(GOLD_LABELLED_DATASET_PATH)
        df_clean = Utils.read_data(CLEANED_DATASET_PATH)

        if AUTO_INC_ID not in df_clean.columns or AUTO_INC_ID not in df_labelled.columns:
            raise KeyError(f"Join key {AUTO_INC_ID!r} missing from clean or labelled dataset.")

        available_cols = [
            col for col in cls.MODEL_OUTPUT_COLUMNS
            if col in df_labelled.columns
        ]
        missing_cols = [
            col for col in cls.MODEL_OUTPUT_COLUMNS
            if col not in df_labelled.columns
        ]
        if missing_cols:
            print(f"⚠️ Skipping missing label columns: {missing_cols}")

        # Keep only the join key and requested model output columns from labelled data
        labelled_subset = (
            df_labelled[[AUTO_INC_ID] + available_cols]
            .drop_duplicates(subset=[AUTO_INC_ID], keep="last")
        )

        # Avoid accidental overwrites if a model column already exists in df_clean
        cols_to_add = [col for col in available_cols if col not in df_clean.columns]
        if not cols_to_add:
            print("ℹ️ All model output columns are already present in cleaned dataset.")
            Utils.save_to_parquet(df_clean, GOLD_MAPPED_DATASET_PATH)
            return df_clean

        print(f"🤝 Adding columns {cols_to_add} to cleaned dataset...")
        df_joined = df_clean.merge(
            labelled_subset[[AUTO_INC_ID] + cols_to_add],
            on=AUTO_INC_ID,
            how="left",
        )

        Utils.save_to_parquet(df_joined, GOLD_MAPPED_DATASET_PATH)
        print("✅ Mapping successfully created and stored.")
        return df_joined


    @staticmethod
    def generate_cluster_statistics(df) -> dict:
        """Build deterministic cluster statistics from Gold Mapping dataset."""
        print("📖 Loading Gold Mapping Dataset...")

        clusters = {}
        total_rows = len(df)

        for cluster_id, cluster_df in df.groupby("Cluster"):  
            if "Feature_Sentiment_Score" in cluster_df.columns:
                sentiment = cluster_df["Feature_Sentiment_Score"]
                positive_pct = (sentiment >= 0.70).mean() * 100
                neutral_pct = ((sentiment > 0.35) & (sentiment < 0.70)).mean() * 100
                negative_pct = (sentiment <= 0.35).mean() * 100
            else:
                positive_pct = neutral_pct = negative_pct = 0.0

            clusters[int(cluster_id)] = {
                "cluster_id": int(cluster_id),
                "population": int(len(cluster_df)),
                "population_pct": float(round(len(cluster_df) / total_rows * 100, 2)),
                "certainty": float(round(cluster_df["Certainty"].mean(), 3)),
                "positive_pct": float(round(positive_pct, 2)),
                "neutral_pct": float(round(neutral_pct, 2)),
                "negative_pct": float(round(negative_pct, 2)),
                "avg_rating": (
                    float(round(cluster_df["STAR_RATING"].mean(), 2))
                    if "STAR_RATING" in cluster_df.columns
                    else None
                ),
            }

        print(f"✅ Generated statistics for {len(clusters)} clusters")
        return clusters

if __name__ == "__main__":
    df = ClusterAnalysis.generate_gold_mapping()
    # generator = AmazonReportGenerator(df)
    
    # print("📊 Starting Cluster Analysis Post-Training Routine...")
    # macro_persona = ClusterAnalysis.generate_cluster_statistics(df)
    # product_column = generator.product_name_column

    # if product_column in df.columns:
    #     macro_persona = generator.calculate_brand_distribution(macro_persona)
    # else:
    #     print(
    #         f"Skipping brand distribution: "
    #         f"column {product_column!r} is not available."
    #     )

    # with open(UNIVERSAL_PERSONAS_PATH, 'w') as f:
    #     json.dump(macro_persona, f, indent=4)
    # print(f"🎉 Universal personas stored at: {UNIVERSAL_PERSONAS_PATH}")
