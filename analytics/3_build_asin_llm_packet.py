#!/usr/bin/env python3
"""Stage 1 (deterministic, ASIN-scoped): build <asin>_llm_packet.json."""
from __future__ import annotations

import json
import os
import re
import sys
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

# Add repo root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from constants import (
    CLUSTER_CENTEROIDS_PATH,
    GOLD_MAPPED_DATASET_WITH_SENTIMENT_PATH,
    PRODUCT_REPORTS_PATH,
)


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


REQUIRED_COLUMNS = (
    DatasetColumns.ASIN,
    DatasetColumns.TEXT,
    DatasetColumns.CLUSTER,
    DatasetColumns.SENTIMENT,
)

SCRAPE_RESIDUE = re.compile(
    r"(\b(read more|see more|show more)\b|\d+\s+people found this helpful\.?.*$)",
    re.IGNORECASE,
)

PROMPT_TEMPLATE = """Write a product-feedback brief from this frozen packet (<asin>_llm_packet.json).
Rules:
1. Use only numbers from `facts`.
2. Cite review IDs like [#123] from `monthly_representatives` or `evidence`.
3. Do not treat clusters as topics.
"""


def _col_name(cols: type[DatasetColumns], member: str) -> str | None:
    entry = getattr(cols, member, None)
    return entry.value if isinstance(entry, Enum) else entry


def _slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip()).strip("_") or "unknown"


def _clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    cleaned = SCRAPE_RESIDUE.sub("", str(value))
    return " ".join(cleaned.split()).strip()


def _to_month(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    return dt.dt.to_period("M").astype(str).where(dt.notna(), None)


def _normalize_sentiment(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    low = str(value).strip().lower()
    if not low:
        return "unknown"
    if low.startswith("neg") or low in {"-1", "0"}:
        return "negative"
    if low.startswith("pos") or low in {"1", "2"}:
        return "positive"
    if low.startswith("neu"):
        return "neutral"
    return low


def _centroid_distances(
    df: pd.DataFrame,
    centroids_payload: dict,
    cluster_col: str,
) -> pd.Series:
    centroids = centroids_payload.get("centroids", {})
    features = centroids_payload.get("training_features", [])
    stats = centroids_payload.get("global_feature_stats", {})

    shared = [c for c in features if c in df.columns]
    if not centroids or not shared or cluster_col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=np.float64)

    idx = [features.index(c) for c in shared]
    scale = np.array(
        [max(float(stats.get(c, {}).get("std", 1.0)), 1e-12) for c in shared],
        dtype=np.float64,
    )
    X = df[shared].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) / scale

    dists = np.full(len(df), np.nan, dtype=np.float64)
    clusters = df[cluster_col].astype(str).tolist()
    for i, ck in enumerate(clusters):
        vec = centroids.get(ck)
        if vec is not None and len(vec) > max(idx):
            c_sub = np.asarray(vec, dtype=np.float64)[idx] / scale
            dists[i] = float(np.linalg.norm(X[i] - c_sub))
    return pd.Series(dists, index=df.index, dtype=np.float64)


def _quote(row: pd.Series, has_rating: bool, has_helpful: bool) -> dict:
    dist = row["_dist"]
    return {
        "review_id": row["_id"],
        "rating": None if (not has_rating or pd.isna(row["_rating"])) else float(row["_rating"]),
        "sentiment": row["_sentiment"],
        "month": row["_month"],
        "cluster": int(row["_cluster"]),
        "centroid_distance": None if pd.isna(dist) else round(float(dist), 4),
        "helpful_votes": 0 if not has_helpful else int(row["_helpful"]),
        "title": row["_title"],
        "text": row["_text"][:360] + ("…" if len(row["_text"]) > 360 else ""),
    }


def build_llm_packet(
    df: pd.DataFrame,
    asin: str,
    centroids_payload: dict,
    cols: type[DatasetColumns] = DatasetColumns,
    per_month_sentiment: int = 2,
) -> dict:
    for req in REQUIRED_COLUMNS:
        if req.value not in df.columns:
            raise KeyError(f"Required column '{req.value}' is missing from DataFrame.")

    asin_col = cols.ASIN.value
    text_col = cols.TEXT.value
    cluster_col = cols.CLUSTER.value
    sentiment_col = cols.SENTIMENT.value

    id_col = _col_name(cols, "ID")
    name_col = _col_name(cols, "NAME")
    title_col = _col_name(cols, "TITLE")
    rating_col = _col_name(cols, "RATING")
    helpful_col = _col_name(cols, "HELPFUL")
    date_col = _col_name(cols, "DATE")

    has_id = bool(id_col and id_col in df.columns)
    has_name = bool(name_col and name_col in df.columns)
    has_title = bool(title_col and title_col in df.columns)
    has_rating = bool(rating_col and rating_col in df.columns)
    has_helpful = bool(helpful_col and helpful_col in df.columns)
    has_date = bool(date_col and date_col in df.columns)

    target = df[df[asin_col].astype(str) == str(asin)].copy()
    if target.empty:
        raise ValueError(f"No rows found for ASIN '{asin}' in column '{asin_col}'.")

    target["_id"] = target[id_col] if has_id else np.arange(len(target), dtype=np.int64)
    target["_name"] = target[name_col].fillna(str(asin)).astype(str) if has_name else str(asin)
    target["_text"] = target[text_col].map(_clean_text)
    target["_title"] = target[title_col].map(_clean_text) if has_title else ""
    target["_cluster"] = pd.to_numeric(target[cluster_col], errors="coerce").fillna(-1).astype(int)
    target["_sentiment"] = target[sentiment_col].map(_normalize_sentiment)
    target["_rating"] = pd.to_numeric(target[rating_col], errors="coerce") if has_rating else np.nan
    target["_helpful"] = pd.to_numeric(target[helpful_col], errors="coerce").fillna(0.0) if has_helpful else 0.0
    target["_month"] = _to_month(target[date_col]) if has_date else None
    target["_dist"] = _centroid_distances(target, centroids_payload, cluster_col)

    # Deduplicate across the ASIN so near-identical scraped copies don't eat evidence slots.
    target["_dedup_key"] = target["_text"].str.lower().str[:160]
    target = target.sort_values(["_dist", "_helpful", "_id"], ascending=[True, False, True], na_position="last")
    unique_target = target.drop_duplicates(subset=["_dedup_key"], keep="first").copy()

    # Representative reviews per (month, sentiment) using centroid distance.
    monthly_reps: dict[str, dict[str, list[dict]]] = {}
    dated = unique_target[unique_target["_month"].notna()]
    for month, m_grp in dated.groupby("_month", sort=True):
        bucket: dict[str, list[dict]] = {}
        for sent in sorted(m_grp["_sentiment"].unique()):
            s_grp = m_grp[m_grp["_sentiment"] == sent].head(per_month_sentiment)
            if not s_grp.empty:
                bucket[sent] = [_quote(r, has_rating, has_helpful) for _, r in s_grp.iterrows()]
        if bucket:
            monthly_reps[str(month)] = bucket

    evidence: dict[str, list[dict]] = {}
    for sent in sorted(unique_target["_sentiment"].unique()):
        s_rows = unique_target[unique_target["_sentiment"] == sent].head(6)
        if not s_rows.empty:
            evidence[sent] = [_quote(r, has_rating, has_helpful) for _, r in s_rows.iterrows()]

    name_series = unique_target["_name"].dropna()
    facts: dict = {
        "product_name": name_series.mode().iloc[0] if not name_series.empty else str(asin),
        "review_count": int(len(unique_target)),
        "raw_row_count": int(len(target)),
        "sentiment_counts": unique_target["_sentiment"].value_counts().to_dict(),
        "cluster_counts": {str(k): int(v) for k, v in unique_target["_cluster"].value_counts().items()},
        "months": sorted(dated["_month"].unique().tolist()),
    }
    if has_rating and unique_target["_rating"].notna().any():
        facts["avg_rating"] = round(float(unique_target["_rating"].mean()), 4)

    return {
        "asin": str(asin),
        "prompt": PROMPT_TEMPLATE,
        "facts": facts,
        "monthly_representatives": monthly_reps,
        "evidence": evidence,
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

    out_dir = Path(PRODUCT_REPORTS_PATH)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{_slugify(asin)}_llm_packet.json"
    out_path.write_text(json.dumps(packet, indent=4), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
