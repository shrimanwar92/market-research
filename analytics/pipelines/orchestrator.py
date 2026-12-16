import json
import os
import sys
import pandas as pd
import re

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from analytics.engines.trend_engine import TrendEngine
from constants import PRODUCT_ANALYSIS_PATH


class Orchestrator:
    def __init__(self, parent):
        self.__dict__.update(parent.__dict__)
        self.has_sentiment = self.sentiment_column is not None
        self.has_reviews = self.review_column is not None
        self.has_rating = self.rating_column is not None

        self.trend_engine = TrendEngine(self)

    @staticmethod
    def slugify(text: str, max_length: int = 50) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z0-9]+", "_", text)
        return text.strip("_")[:max_length]

    def generate_asin_reports(self, min_reviews=100):
        import gc

        if self.asin is None:
            raise ValueError(
                "ASIN is required for on-demand report generation."
            )

        asin_df = (
            self.main_df[
                self.main_df[
                    self.id_column
                ]
                .astype(str)
                .str.strip()
                == self.asin
            ]
            .copy()
        )

        if asin_df.empty:

            raise ValueError(
                f"No records found for ASIN: {self.asin}"
            )

        review_count = len(
            asin_df
        )

        if review_count < min_reviews:

            raise ValueError(
                f"ASIN {self.asin} has only "
                f"{review_count} reviews. "
                f"Minimum required is "
                f"{min_reviews}."
            )

        # Everything below this point is your
        # existing single-ASIN generation logic.

        for row in asin_df.itertuples(index=False):
            print(row)
            brand = getattr(row, self.product_name_column)
            asin = getattr(row, self.id_column)
            slug = self.slugify(brand)
            print(f"[BRAND] {brand} --> [ASIN] {asin}")

            save_path = self.run(
                identifier=asin,
                product_name=slug,
                group_by=self.id_column,
                report_type="asin",
            )
            print(f"✓ {save_path}")

            # Explicitly force collection after processing each brand
            gc.collect()

    def generate_brand_reports(self, min_reviews: int = 100):
        import gc
        
        brand_df = (
            self.main_df
            .groupby(self.product_name_column)
            .size()
            .reset_index(name="review_count")
            .query("review_count >= @min_reviews")
            .sort_values("review_count", ascending=False)
            .reset_index(drop=True)
        )

        for row in brand_df.itertuples(index=False):
            brand = getattr(row, self.product_name_column)
            slug = self.slugify(brand)
            print(f"[BRAND] {brand}")

            save_path = self.run(
                identifier=brand,
                product_name=slug,
                group_by=self.product_name_column,
                report_type="brand",
            )
            print(f"✓ {save_path}")

            # Explicitly force collection after processing each brand
            gc.collect()

    def run(
        self,
        identifier,
        product_name,
        group_by,
        report_type,
    ):
        group_by = group_by or self.id_column
        product_df = self._filter(identifier, group_by)

        if product_df.empty:
            raise ValueError(f"No rows found for {group_by}={identifier}")

        print(f"{report_type.upper()} | {group_by}={identifier} | Reviews={len(product_df)}")

        product_summary = self._product_summary(
            product_df,
            identifier,
            group_by,
            report_type,
        )

        trends = self.trend_engine.analyze(product_df)

        filename = f"{report_type}_[{identifier}]_[{product_name}]_analysis.json"
        save_path = PRODUCT_ANALYSIS_PATH.with_name(filename)

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump({"product": product_summary,"trend_analysis": trends}, f, indent=4, ensure_ascii=False)
        print("Product Intelligence Report saved.")

        return save_path

    def _filter(self, identifier, group_by):
        return self.main_df[self.main_df[group_by] == identifier].reset_index(drop=True)

    def _product_summary(
        self,
        df,
        identifier,
        group_by,
        report_type,
    ):
        summary = {
            "report_type": report_type,
            "group_by": group_by,
            "identifier": identifier,
            "belongs_to_cluster": (
                df.groupby(self.cluster_column)
                .size()
                .sort_values(ascending=False)
                .index
                .tolist()
            )
        }

        if group_by == self.id_column:
            summary[self.id_column] = identifier
            summary[self.product_name_column] = df[self.product_name_column].mode().iloc[0]

        elif group_by == self.product_name_column:
            summary[self.product_name_column.lower()] = identifier
            summary["products"] = df[self.id_column].nunique()
            summary[self.id_column.lower()] = df[self.id_column].drop_duplicates().tolist()

        if self.has_reviews:
            summary["reviews"] = len(df)

        if self.has_rating:
            summary["average_rating"] = round(df[self.rating_column].mean(), 2)

        if self.has_sentiment:
            summary["average_sentiment"] = round(df[self.sentiment_column].mean(), 3)

        return summary