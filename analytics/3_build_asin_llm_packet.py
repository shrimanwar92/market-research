#!/usr/bin/env python3
"""Stage 1 (deterministic, ASIN-scoped): build <asin>_llm_packet.json.

    python build_asin_llm_packet.py \
        --asin B00QJDU3KY \
        --sentiment gold_mapping_with_sentiment.parquet \
        --centroids cluster_centeroids.json \
        --out packets
"""
from __future__ import annotations

import argparse
import json
import math
import re
from enum import Enum
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
# Add repo root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from constants import GOLD_MAPPED_DATASET_WITH_SENTIMENT_PATH, CLUSTER_CENTEROIDS_PATH, PRODUCT_REPORTS_PATH

class DatasetColumns(str, Enum):
    ID = "generated_id"
    ASIN = "asins"
    NAME = "name"
    TEXT = "reviews.text"
    TITLE = "reviews.title"
    RATING = "reviews.rating"
    HELPFUL = "reviews.numHelpful"
    DATE = "reviews.date"
    CLUSTER = "Cluster"
    SENTIMENT = "twitter_sentiment_label"
    FEATURE_SENTIMENT_SCORE = "Feature_Sentiment_Score"


PROMPT_TEMPLATE = """Write a product-feedback brief from this frozen packet (<asin>_llm_packet.json).
Rules:
1. Use only numbers from `facts`.
2. Cite review IDs like [#123] from `monthly_representatives` or `evidence`.
3. Do not treat clusters as topics.
"""


def _slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip()).strip("_") or "unknown"


def _to_month(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    return dt.dt.to_period("M").astype(str).where(dt.notna(), None)


def _polarity(label: object, score: object, rating: object) -> str:
    if isinstance(label, str) and label.strip():
        low = label.strip().lower()
        if low.startswith("neg"):
            return "negative"
        if low.startswith("pos"):
            return "positive"
        if low.startswith("neu"):
            return "neutral"
    if pd.notna(score):
        s = float(score)
        if s < 0.4:
            return "negative"
        if s > 0.6:
            return "positive"
        return "neutral"
    if pd.notna(rating):
        r = float(rating)
        if r <= 2.0:
            return "negative"
        if r >= 4.0:
            return "positive"
    return "neutral"


def _centroid_distances(df: pd.DataFrame, centroids_payload: dict, cols: type[DatasetColumns]) -> pd.Series:
    centroids = centroids_payload.get("centroids", {})
    features = centroids_payload.get("training_features", [])
    stats = centroids_payload.get("global_feature_stats", {})

    shared = [c for c in features if c in df.columns]
    if not centroids or not shared or cols.CLUSTER.value not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=np.float64)

    idx = [features.index(c) for c in shared]
    scale = np.array([max(float(stats.get(c, {}).get("std", 1.0)), 1e-12) for c in shared], dtype=np.float64)
    X = df[shared].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) / scale

    dists = np.full(len(df), np.nan, dtype=np.float64)
    clusters = df[cols.CLUSTER.value].astype(str).tolist()
    for i, ck in enumerate(clusters):
        vec = centroids.get(ck)
        if vec is not None and len(vec) > max(idx):
            c_sub = np.asarray(vec, dtype=np.float64)[idx] / scale
            dists[i] = float(np.linalg.norm(X[i] - c_sub))
    return pd.Series(dists, index=df.index, dtype=np.float64)


def _quote(row: pd.Series, cols: type[DatasetColumns]) -> dict:
    text = " ".join(str(row[cols.TEXT.value]).split())
    rating = row[cols.RATING.value]
    dist = row["_dist"]
    score = row[cols.FEATURE_SENTIMENT_SCORE.value]
    return {
        "review_id": row[cols.ID.value],
        "rating": None if pd.isna(rating) else float(rating),
        "sentiment": row["_sentiment"],
        "feature_sentiment_score": None if pd.isna(score) else round(float(score), 4),
        "month": row["_month"],
        "cluster": int(row[cols.CLUSTER.value]),
        "centroid_distance": None if pd.isna(dist) else round(float(dist), 4),
        "helpful_votes": int(row[cols.HELPFUL.value]),
        "title": str(row[cols.TITLE.value]).strip(),
        "text": text[:360] + ("…" if len(text) > 360 else ""),
    }


def build_llm_packet(
    df: pd.DataFrame,
    asin: str,
    centroids_payload: dict,
    cols: type[DatasetColumns] = DatasetColumns,
    per_month_sentiment: int = 2,
) -> dict:
    asin_col = cols.ASIN.value
    target = df[df[asin_col].astype(str) == str(asin)].copy()
    if target.empty:
        raise ValueError(f"No rows found for ASIN '{asin}' in column '{asin_col}'.")

    target[cols.TEXT.value] = target[cols.TEXT.value].fillna("").astype(str)
    target[cols.TITLE.value] = target[cols.TITLE.value].fillna("").astype(str)
    target[cols.RATING.value] = pd.to_numeric(target[cols.RATING.value], errors="coerce")
    target[cols.HELPFUL.value] = pd.to_numeric(target[cols.HELPFUL.value], errors="coerce").fillna(0.0)
    target[cols.FEATURE_SENTIMENT_SCORE.value] = pd.to_numeric(
        target[cols.FEATURE_SENTIMENT_SCORE.value], errors="coerce"
    )
    target[cols.CLUSTER.value] = pd.to_numeric(target[cols.CLUSTER.value], errors="coerce").fillna(-1).astype(int)
    target["_month"] = _to_month(target[cols.DATE.value])
    target["_sentiment"] = [
        _polarity(lbl, scr, rat)
        for lbl, scr, rat in zip(
            target[cols.SENTIMENT.value],
            target[cols.FEATURE_SENTIMENT_SCORE.value],
            target[cols.RATING.value],
        )
    ]
    target["_dist"] = _centroid_distances(target, centroids_payload, cols)
    target = target.sort_values(["_dist", cols.HELPFUL.value], ascending=[True, False], na_position="last")

    # Representative reviews per (month, sentiment) using centroid distance
    monthly_reps: dict[str, dict[str, list[dict]]] = {}
    dated = target[target["_month"].notna()]
    for month, m_grp in dated.groupby("_month", sort=True):
        bucket: dict[str, list[dict]] = {}
        for sent in ("negative", "neutral", "positive"):
            s_grp = m_grp[m_grp["_sentiment"] == sent].head(per_month_sentiment)
            if not s_grp.empty:
                bucket[sent] = [_quote(r, cols) for _, r in s_grp.iterrows()]
        if bucket:
            monthly_reps[str(month)] = bucket

    r = target[cols.RATING.value]
    scores = target[cols.FEATURE_SENTIMENT_SCORE.value]
    neg_rows = target[target["_sentiment"] == "negative"].head(6)
    pos_rows = target[target["_sentiment"] == "positive"].head(6)

    return {
        "asin": str(asin),
        "prompt": PROMPT_TEMPLATE,
        "facts": {
            "product_name": target[cols.NAME.value].dropna().mode().iloc[0] if target[cols.NAME.value].notna().any() else str(asin),
            "review_count": int(len(target)),
            "avg_rating": None if not r.notna().any() else round(float(r.mean()), 4),
            "avg_feature_sentiment_score": None if not scores.notna().any() else round(float(scores.mean()), 4),
            "sentiment_counts": target["_sentiment"].value_counts().to_dict(),
            "cluster_counts": {str(k): int(v) for k, v in target[cols.CLUSTER.value].value_counts().items()},
            "months": sorted(dated["_month"].unique().tolist()),
        },
        "monthly_representatives": monthly_reps,
        "evidence": {
            "negative": [_quote(r, cols) for _, r in neg_rows.iterrows()],
            "positive": [_quote(r, cols) for _, r in pos_rows.iterrows()],
        },
    }


def main() -> None:
    asin = "B00QJDU3KY"
    per_month_sentiment = 5

    df = pd.read_parquet(GOLD_MAPPED_DATASET_WITH_SENTIMENT_PATH)
    centroids_payload = json.loads(Path(CLUSTER_CENTEROIDS_PATH).read_text(encoding="utf-8"))

    packet = build_llm_packet(
        df=df,
        asin=asin,
        centroids_payload=centroids_payload,
        cols=DatasetColumns,
        per_month_sentiment=per_month_sentiment,
    )

    out_path = PRODUCT_REPORTS_PATH / f"{_slugify(asin)}_llm_packet.json"
    out_path.write_text(json.dumps(packet, indent=4), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()