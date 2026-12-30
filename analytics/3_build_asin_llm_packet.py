#!/usr/bin/env python3
"""Stage 1 (deterministic, entity-scoped): build <entity>_llm_packet.json."""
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

try:
    import constants as _C
except ImportError:  # pragma: no cover
    _C = None


def _const(*names: str, default=None):
    for n in names:
        if _C is not None and hasattr(_C, n):
            return getattr(_C, n)
    return default


SCHEMA_VERSION = "3.1"
TEXT_LIMIT = 900
MIN_TEXT_CHARS = 40
LOW_SAMPLE_N = 30
NEAR_DUP_JACCARD = 0.6


class DatasetColumns(str, Enum):
    id_col = "asins"
    review_col = "reviews.text"
    sentiment_col = "twitter_sentiment_label"
    cluster_col = "Cluster"
    rating_col = "reviews.rating"


PROMPT_TEMPLATE = """Write a feedback brief from this frozen packet (<entity>_llm_packet.json).
Rules:
1. Use only numbers from `facts` verbatim.
2. Cite review IDs like [#123] from `monthly_representatives`, `evidence`, or `extra_contrast_snippets`.
3. Do not treat clusters as topics.
4. Read `data_quality` first and call out low samples, missing negatives, or truncated quotes.
"""

_RESIDUE = re.compile(
    r"(?:\s*(?:\.\.\.|…)?\s*(?:read more|see more|show more)\s*$"
    r"|\s*\d[\d,]*\s+(?:of\s+\d[\d,]*\s+)?(?:people|persons?|customers?)\s+found.*$"
    r"|\s*was this (?:review )?helpful.*$"
    r"|\s*report abuse.*$)",
    re.IGNORECASE | re.DOTALL,
)
_CONTRAST = re.compile(
    r"\b(but|however|although|though|unfortunately|wish|miss(?:ing)?|hate[sd]?|problems?|issues?|glitch\w*|disappoint\w*|"
    r"annoying|doesn'?t|does not|didn'?t|can'?t|cannot|won'?t|broke\w*|stopped|expensive|pricey|downsides?|drawbacks?|"
    r"complain\w*|only (?:complaint|con))\b",
    re.IGNORECASE,
)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _col_name(cols: type[DatasetColumns], member: str) -> str | None:
    entry = getattr(cols, member, None)
    return entry.value if isinstance(entry, Enum) else entry


def _slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip()).strip("_") or "unknown"


def _clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return " ".join(_RESIDUE.sub("", str(value)).split()).strip()


def _norm_key(text: str, n: int = 300) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()[:n]


def _normalize_sentiment(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    low = str(value).strip().lower()
    if not low:
        return "unknown"
    if low.startswith("neg") or low in {"-1", "0", "label_0"}:
        return "negative"
    if low.startswith("pos") or low in {"1", "2", "label_2"}:
        return "positive"
    if low.startswith("neu") or low in {"label_1"}:
        return "neutral"
    return low


def _contrast_sentences(text: str, visible: str, k: int = 2) -> list[str]:
    snippets = []
    for s in _SENT_SPLIT.split(text):
        s = s.strip()
        if 25 <= len(s) <= 400 and _CONTRAST.search(s) and s not in visible:
            snippets.append(s[:260] + ("…" if len(s) > 260 else ""))
        if len(snippets) >= k:
            break
    return snippets


def _find_date_col(df: pd.DataFrame) -> str | None:
    for candidate in ("reviews.date", "reviews_date", "create_time", "created_at", "date", "dateAdded"):
        if candidate in df.columns:
            return candidate
    return None


def _to_month(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce", utc=True, format="ISO8601")
    return dt.dt.tz_localize(None).dt.to_period("M").astype(str).where(dt.notna(), None)


def load_inputs(
    sentiment_path: str | os.PathLike,
    centroids_payload: dict,
    features_path: str | os.PathLike | None = None,
    join_key: str | None = None,
) -> tuple[pd.DataFrame, bool]:
    df = pd.read_parquet(sentiment_path)
    features = centroids_payload.get("training_features", [])
    umap_cols = [f for f in features if "UMAP_" in f.upper()]
    missing = [f for f in umap_cols if f not in df.columns]

    if not missing:
        return df, bool(umap_cols)
    key = join_key or "generated_id"
    if not features_path or key not in df.columns:
        return df, False

    fe = pd.read_parquet(features_path, columns=[key] + missing)
    if df[key].duplicated().any() or fe[key].duplicated().any():
        raise ValueError(f"Duplicate '{key}' values; join would multiply rows.")
    merged = df.merge(fe, on=key, how="left", validate="one_to_one")
    if merged[missing].isna().any().any():
        raise ValueError(f"Some rows have no UMAP features after joining on '{key}'.")
    return merged, True


def _centroid_distances(
    df: pd.DataFrame,
    centroids_payload: dict,
    cluster_col: str,
    use_umap_only: bool,
) -> tuple[pd.Series, str]:
    centroids = centroids_payload.get("centroids", {})
    features = centroids_payload.get("training_features", [])
    stats = centroids_payload.get("global_feature_stats", {})

    if use_umap_only:
        shared = [f for f in features if "UMAP_" in f.upper() and f in df.columns]
        space = "umap_standardized"
    else:
        shared = [f for f in features if f in df.columns]
        space = "shared_features_standardized" if shared else "none"

    if not centroids or not shared or cluster_col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=np.float64), "none"

    idx = [features.index(c) for c in shared]
    scale = np.array([max(float(stats.get(c, {}).get("std", 1.0)), 1e-12) for c in shared], dtype=np.float64)
    X = df[shared].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) / scale

    clusters = pd.to_numeric(df[cluster_col], errors="coerce").fillna(-1).astype(int).astype(str).to_numpy()
    dists = np.full(len(df), np.nan, dtype=np.float64)
    for ck, vec in centroids.items():
        mask = clusters == str(ck)
        if mask.any() and len(vec) > max(idx):
            c_sub = np.asarray(vec, dtype=np.float64)[idx] / scale
            dists[mask] = np.linalg.norm(X[mask] - c_sub, axis=1)
    return pd.Series(dists, index=df.index, dtype=np.float64), space


def _tokens(s: str) -> frozenset[str]:
    return frozenset(w for w in s.split() if len(w) > 3)


def _diverse_head(df: pd.DataFrame, k: int) -> pd.DataFrame:
    chosen, seen = [], []
    ranked = df.sort_values(["_score", "_row_id"], ascending=[True, True], na_position="last")
    for idx, row in ranked.iterrows():
        toks = _tokens(row["_text_norm"])
        if all(len(toks & prev) / max(1, len(toks | prev)) < NEAR_DUP_JACCARD for prev in seen):
            chosen.append(idx)
            seen.append(toks)
        if len(chosen) >= k:
            break
    return df.loc[chosen]


def _quote(row: pd.Series, has_rating: bool, text_limit: int = TEXT_LIMIT) -> dict:
    text = row["_text"]
    truncated = len(text) > text_limit
    visible = text[:text_limit]
    quote = {
        "review_id": int(row["_row_id"]),
        "rating": None if (not has_rating or pd.isna(row["_rating"])) else float(row["_rating"]),
        "sentiment": row["_sentiment"],
        "month": row["_month"] if isinstance(row["_month"], str) else None,
        "cluster": int(row["_cluster"]),
        "centroid_distance": None if pd.isna(row["_dist"]) else round(float(row["_dist"]), 4),
        "copies_merged": int(row["_dup"]),
        "text": visible + ("…" if truncated else ""),
        "text_truncated": truncated,
    }
    extra = _contrast_sentences(text, visible) if truncated else []
    if extra:
        quote["extra_contrast_snippets"] = extra
    return quote


def prepare_dataframe(
    df: pd.DataFrame,
    centroids_payload: dict,
    cols: type[DatasetColumns] = DatasetColumns,
    use_umap_only: bool = False,
) -> tuple[pd.DataFrame, str]:
    for col in (cols.id_col, cols.review_col, cols.sentiment_col, cols.cluster_col):
        if col.value not in df.columns:
            raise KeyError(f"Required column '{col.value}' is missing from DataFrame.")

    rating_col = _col_name(cols, "rating_col")
    has_rating = bool(rating_col and rating_col in df.columns)
    date_col = _find_date_col(df)

    d = pd.DataFrame(index=df.index)
    d["_row_id"] = df.index.astype("int64")
    d["_entity_id"] = df[cols.id_col.value].astype(str)
    d["_text"] = df[cols.review_col.value].map(_clean_text)
    d["_cluster"] = pd.to_numeric(df[cols.cluster_col.value], errors="coerce").fillna(-1).astype(int)
    d["_sentiment"] = df[cols.sentiment_col.value].map(_normalize_sentiment)
    d["_rating"] = pd.to_numeric(df[rating_col], errors="coerce") if has_rating else np.nan
    d["_month"] = _to_month(df[date_col]) if date_col else None

    dists, distance_space = _centroid_distances(df, centroids_payload, cols.cluster_col.value, use_umap_only)
    d["_dist"] = dists
    d["_text_norm"] = d["_text"].map(_norm_key)

    raw_rows = d.groupby("_entity_id").size()
    empty_mask = d["_text_norm"] == ""
    empty_rows = d[empty_mask].groupby("_entity_id").size()
    d = d[~empty_mask].copy()

    d["_key"] = d["_entity_id"] + "||" + d["_text_norm"]
    d = d.sort_values(["_dist", "_row_id"], ascending=[True, True], na_position="last")
    agg = d.groupby("_key", sort=False).agg(
        _dup=("_row_id", "size"),
        _rating_mean=("_rating", "mean"),
    )
    u = d.drop_duplicates("_key", keep="first").set_index("_key").join(agg).reset_index(drop=True)
    u["_rating"] = u["_rating_mean"]

    med = u.groupby("_cluster")["_dist"].transform("median").replace(0, 1.0).fillna(1.0)
    u["_score"] = u["_dist"] / med
    u["_entity_raw_rows"] = u["_entity_id"].map(raw_rows).fillna(0).astype(int)
    u["_entity_empty_rows"] = u["_entity_id"].map(empty_rows).fillna(0).astype(int)
    u.attrs["has_rating"] = has_rating
    return u, distance_space


def build_llm_packet(
    prepared: pd.DataFrame,
    entity_id: str,
    distance_space: str = "none",
    per_month: int = 3,
    text_limit: int = TEXT_LIMIT,
) -> dict:
    exact = prepared["_entity_id"] == str(entity_id)
    p = prepared[exact] if exact.any() else prepared[
        prepared["_entity_id"].map(lambda s: str(entity_id) in [x.strip() for x in s.split(",")])
    ]
    if p.empty:
        raise ValueError(f"No rows found for '{entity_id}'.")

    n = len(p)
    dated = p[p["_month"].notna()]
    months = sorted(dated["_month"].unique()) if len(dated) else []
    has_rating = bool(prepared.attrs.get("has_rating", False) and p["_rating"].notna().any())

    monthly_summary = []
    if len(dated):
        msum = (
            dated.groupby("_month")
            .agg(
                n=("_row_id", "size"),
                avg_rating=("_rating", "mean"),
                negative=("_sentiment", lambda s: int((s == "negative").sum())),
                neutral=("_sentiment", lambda s: int((s == "neutral").sum())),
                positive=("_sentiment", lambda s: int((s == "positive").sum())),
            )
            .reset_index()
            .sort_values("_month")
        )
        monthly_summary = [
            {
                "month": m,
                "n": int(cnt),
                "avg_rating": None if (not has_rating or pd.isna(avg)) else round(float(avg), 4),
                "negative": int(neg),
                "neutral": int(neu),
                "positive": int(pos),
            }
            for m, cnt, avg, neg, neu, pos in msum[
                ["_month", "n", "avg_rating", "negative", "neutral", "positive"]
            ].itertuples(index=False)
        ]

    facts = {
        "entity_id": str(entity_id),
        "review_count": int(n),
        "raw_row_count": int(p["_entity_raw_rows"].iloc[0]),
        "copies_merged": int(p["_dup"].sum() - n),
        "empty_text_rows_dropped": int(p["_entity_empty_rows"].iloc[0]),
        "avg_rating": round(float(p["_rating"].mean()), 4) if has_rating else None,
        "sentiment_counts": {k: int(v) for k, v in p["_sentiment"].value_counts().items()},
        "cluster_counts": {str(k): int(v) for k, v in p["_cluster"].value_counts().sort_index().items()},
        "months": months,
        "monthly_summary": monthly_summary,
    }

    data_quality = {
        "low_sample": bool(n < LOW_SAMPLE_N),
        "no_negative_reviews": bool(int((p["_sentiment"] == "negative").sum()) == 0),
        "undated_reviews_share_high": bool(len(dated) < 0.5 * n),
        "quotes_truncated_possible": bool((p["_text"].str.len() > text_limit).any()),
        "distance_space": distance_space,
    }

    eligible = p[p["_text"].str.len() >= MIN_TEXT_CHARS]
    if eligible.empty:
        eligible = p

    evidence: dict[str, list[dict]] = {}
    for sent in sorted(eligible["_sentiment"].unique()):
        rows = _diverse_head(eligible[eligible["_sentiment"] == sent], 6)
        if not rows.empty:
            evidence[sent] = [_quote(row, has_rating, text_limit) for _, row in rows.iterrows()]

    monthly_reps: dict[str, dict[str, list[dict]]] = {}
    dated_elig = dated[dated["_text"].str.len() >= MIN_TEXT_CHARS]
    if dated_elig.empty:
        dated_elig = dated
    for month, mg in dated_elig.groupby("_month", sort=True):
        bucket = {}
        for sent in sorted(mg["_sentiment"].unique()):
            rows = _diverse_head(mg[mg["_sentiment"] == sent], per_month)
            if not rows.empty:
                bucket[sent] = [_quote(row, has_rating, text_limit) for _, row in rows.iterrows()]
        if bucket:
            monthly_reps[str(month)] = bucket

    return {
        "schema_version": SCHEMA_VERSION,
        "entity_id": str(entity_id),
        "prompt": PROMPT_TEMPLATE,
        "data_quality": data_quality,
        "facts": facts,
        "monthly_representatives": monthly_reps,
        "evidence": evidence,
    }


def main() -> None:
    entity_id = "B00QJDU3KY"
    per_month_sentiment = 5
    features_path = _const(
        "GOLD_FEATURE_ENGINEERED_DATASET_PATH",
        "GOLD_FEATURE_ENGINEERED_DATA_LABELED_PATH",
        "GOLD_FEATURE_ENGINEERED_LABELED_PATH",
    )
    join_key = _const("CENTROID_JOIN_KEY", default="generated_id")

    centroids_payload = json.loads(Path(CLUSTER_CENTEROIDS_PATH).read_text(encoding="utf-8"))
    df, has_umap = load_inputs(
        GOLD_MAPPED_DATASET_WITH_SENTIMENT_PATH,
        centroids_payload,
        features_path=features_path,
        join_key=join_key,
    )
    prepared, distance_space = prepare_dataframe(
        df=df,
        centroids_payload=centroids_payload,
        cols=DatasetColumns,
        use_umap_only=has_umap,
    )
    packet = build_llm_packet(
        prepared=prepared,
        entity_id=entity_id,
        distance_space=distance_space,
        per_month=per_month_sentiment,
    )

    out_dir = Path(PRODUCT_REPORTS_PATH)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{_slugify(entity_id)}_llm_packet.json"
    out_path.write_text(json.dumps(packet, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
