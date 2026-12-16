import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from constants import GOLD_MAPPED_DATASET_PATH, UNIVERSAL_PERSONAS_PATH
from utils import Utils

DEFAULT_SCHEMA = {
    "id_column": "ASIN",
    "product_name_column": "ACCOUNT_PRODUCT_NAME",
    "review_column": "TEXT",
    "rating_column": "STAR_RATING",
    "date_column": "REVIEW_DATE",
    "sentiment_column": "Feature_Sentiment_Score",
    "cluster_column": "Cluster",
    "certainty_column": "Certainty"
}


class AmazonReportGenerator:
    def __init__(self, df, asin=None):
        self.__dict__.update(DEFAULT_SCHEMA)
        self.main_df = df
        self.asin = asin

    def calculate_brand_distribution(self, universal_personas):
        brand_lookup = {}
        for cluster_id, cluster_df in self.main_df.groupby("Cluster"):
            total = len(cluster_df)
            brand_distribution = (
                cluster_df
                .groupby(self.product_name_column)
                .size()
                .sort_values(ascending=False)
            )
            brand_lookup[int(cluster_id)] = {
                brand: {
                    "reviews": int(count),
                    "share": round(count / total * 100, 2),
                }
                for brand, count in brand_distribution.items()
            }
        
        for cluster_id, cluster_data in universal_personas.items():
            cluster_id = int(cluster_id)
            cluster_data["brand_distribution"] = brand_lookup.get(cluster_id, {})

        return universal_personas