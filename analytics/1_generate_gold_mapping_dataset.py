import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from constants import (
    AUTO_INC_ID,
    CLEANED_DATASET_PATH,
    GOLD_LABELLED_DATASET_PATH,
    GOLD_MAPPED_DATASET_PATH,
)
from utils import Utils

MODEL_OUTPUT_COLUMNS = ["Cluster", "Certainty", "Feature_Sentiment_Score"]


def generate_gold_mapping():
    print("📖 Generating gold mapping dataset...")
    df_labelled = Utils.read_data(GOLD_LABELLED_DATASET_PATH)
    df_clean = Utils.read_data(CLEANED_DATASET_PATH)

    if AUTO_INC_ID not in df_clean.columns or AUTO_INC_ID not in df_labelled.columns:
        raise KeyError(f"Join key {AUTO_INC_ID!r} missing from clean or labelled dataset.")

    available_cols = [col for col in MODEL_OUTPUT_COLUMNS if col in df_labelled.columns]
    missing_cols = [col for col in MODEL_OUTPUT_COLUMNS if col not in df_labelled.columns]
    if missing_cols:
        print(f"⚠️ Skipping missing label columns: {missing_cols}")

    labelled_subset = (
        df_labelled[[AUTO_INC_ID] + available_cols]
        .drop_duplicates(subset=[AUTO_INC_ID], keep="last")
    )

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


if __name__ == "__main__":
    generate_gold_mapping()
