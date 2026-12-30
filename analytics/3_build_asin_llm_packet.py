#!/usr/bin/env python3
"""Stage 1 (deterministic, ASIN-scoped): build <asin>_llm_packet.json."""
from __future__ import annotations

import json
import math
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


SCHEMA_VERSION = "2.1"
TEXT_LIMIT = 900
MIN_TEXT_CHARS = 40
LOW_SAMPLE_N = 30
HELPFUL_WEIGHT = 0.15
NEAR_DUP_JACCARD = 0.6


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

PROMPT_TEMPLATE = """Write a product-feedback brief from this frozen packet (<asin>_llm_packet.json).
Rules:
1. Use only numbers from `facts` verbatim.
2. Cite review IDs like [#123] from `monthly_representatives`, `evidence`, or `extra_contrast_snippets`.
3. `polarity` (when rating is present) is the sentiment of record; `model_sentiment` is the raw label.
4. Do not treat clusters as topics.
5. Read `data_quality` first and call out low samples, missing negatives, or truncated quotes.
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
_TOKEN = re.compile(r"[a-z][a-z']+")
_STOP = set(
    "the and for with this that was are have has not but you your its it's they them from out all can get one just very "
    "would could will been were had when than then their there which what more some also only into over after about because like really"
    .split()
)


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


def _to_month(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce", utc=True, format="ISO8601")
    return dt.dt.tz_localize(None).dt.to_period("M").astype(str).where(dt.notna(), None)


def _normalize_model_sentiment(value: object) -> str:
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


def _reconcile_polarity(rating: pd.Series, model: pd.Series, has_rating: bool) -> pd.Series:
    if not has_rating or rating.isna().all():
        return model
    pol = np.select(
        [rating <= 2, rating >= 4.5],
        ["negative", "positive"],
        default=np.select(
            [model == "negative", model == "positive"],
            ["negative", "positive"],
            default="neutral",
        ),
    )
    out = pd.Series(pol, index=rating.index)
    out[(rating >= 4) & (model == "negative")] = "positive"
    mid = rating == 3
    out[mid] = np.where(model[mid] == "negative", "negative", "neutral")
    return out.where(rating.notna(), model)


def _contrast_sentences(text: str, visible: str, k: int = 2) -> list[str]:
    snippets = []
    for s in _SENT_SPLIT.split(text):
        s = s.strip()
        if 25 <= len(s) <= 400 and _CONTRAST.search(s) and s not in visible:
            snippets.append(s[:260] + ("…" if len(s) > 260 else ""))
        if len(snippets) >= k:
            break
    return snippets


def load_inputs(
    sentiment_path: str | os.PathLike,
    centroids_payload: dict,
    features_path: str | os.PathLike | None = None,
    id_col: str | None = None,
) -> tuple[pd.DataFrame, bool]:
    df = pd.read_parquet(sentiment_path)
    features = centroids_payload.get("training_features", [])
    umap_cols = [f for f in features if "UMAP_" in f.upper()]
    missing = [f for f in umap_cols if f not in df.columns]

    if not missing:
        return df, bool(umap_cols)
    if not features_path or not id_col or id_col not in df.columns:
        return df, False

    fe = pd.read_parquet(features_path, columns=[id_col] + missing)
    if df[id_col].duplicated().any() or fe[id_col].duplicated().any():
        raise ValueError(f"Duplicate '{id_col}' values; join would multiply rows.")
    merged = df.merge(fe, on=id_col, how="left", validate="one_to_one")
    if merged[missing].isna().any().any():
        raise ValueError(f"Some rows have no UMAP features after joining on '{id_col}'.")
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
    ranked = df.sort_values(["_score", "_helpful_max", "_id"], ascending=[True, False, True], na_position="last")
    for idx, row in ranked.iterrows():
        toks = _tokens(row["_text_norm"])
        if all(len(toks & prev) / max(1, len(toks | prev)) < NEAR_DUP_JACCARD for prev in seen):
            chosen.append(idx)
            seen.append(toks)
        if len(chosen) >= k:
            break
    return df.loc[chosen]


def _quote(row: pd.Series, text_limit: int = TEXT_LIMIT) -> dict:
    text = row["_text"]
    truncated = len(text) > text_limit
    visible = text[:text_limit]
    quote = {
        "review_id": row["_id"],
        "rating": None if pd.isna(row["_rating_final"]) else float(row["_rating_final"]),
        "polarity": row["_polarity"],
        "model_sentiment": row["_model"],
        "month": row["_month"] if isinstance(row["_month"], str) else None,
        "cluster": int(row["_cluster"]),
        "centroid_distance": None if pd.isna(row["_dist"]) else round(float(row["_dist"]), 4),
        "helpful_votes": int(row["_helpful_max"]),
        "copies_merged": int(row["_dup"]),
        "rating_conflict": bool(row["_rating_conflict"]),
        "title": row["_title"],
        "text": visible + ("…" if truncated else ""),
        "text_truncated": truncated,
    }
    if row["_score_val"] is not None and not pd.isna(row["_score_val"]):
        quote["feature_sentiment_score"] = round(float(row["_score_val"]), 4)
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
    for req in REQUIRED_COLUMNS:
        if req.value not in df.columns:
            raise KeyError(f"Required column '{req.value}' is missing from DataFrame.")

    id_col = _col_name(cols, "ID")
    name_col = _col_name(cols, "NAME")
    title_col = _col_name(cols, "TITLE")
    rating_col = _col_name(cols, "RATING")
    helpful_col = _col_name(cols, "HELPFUL")
    date_col = _col_name(cols, "DATE")
    score_col = _col_name(cols, "FEATURE_SENTIMENT_SCORE")

    has_id = bool(id_col and id_col in df.columns)
    has_name = bool(name_col and name_col in df.columns)
    has_title = bool(title_col and title_col in df.columns)
    has_rating = bool(rating_col and rating_col in df.columns)
    has_helpful = bool(helpful_col and helpful_col in df.columns)
    has_date = bool(date_col and date_col in df.columns)
    has_score = bool(score_col and score_col in df.columns)

    d = pd.DataFrame(index=df.index)
    d["_id"] = df[id_col] if has_id else np.arange(len(df), dtype=np.int64)
    d["_asin"] = df[cols.ASIN.value].astype(str)
    d["_name"] = df[name_col].fillna("").astype(str) if has_name else ""
    d["_text"] = df[cols.TEXT.value].map(_clean_text)
    d["_title"] = df[title_col].map(_clean_text) if has_title else ""
    d["_title_had_residue"] = (
        df[title_col].fillna("").astype(str).map(lambda s: bool(_RESIDUE.search(s))) if has_title else False
    )
    d["_cluster"] = pd.to_numeric(df[cols.CLUSTER.value], errors="coerce").fillna(-1).astype(int)
    d["_model"] = df[cols.SENTIMENT.value].map(_normalize_model_sentiment)
    d["_rating"] = pd.to_numeric(df[rating_col], errors="coerce") if has_rating else np.nan
    d["_helpful"] = pd.to_numeric(df[helpful_col], errors="coerce").fillna(0.0).clip(lower=0) if has_helpful else 0.0
    d["_score_val"] = pd.to_numeric(df[score_col], errors="coerce") if has_score else np.nan
    d["_month"] = _to_month(df[date_col]) if has_date else None

    dists, distance_space = _centroid_distances(df, centroids_payload, cols.CLUSTER.value, use_umap_only)
    d["_dist"] = dists
    d["_text_norm"] = d["_text"].map(_norm_key)

    raw_rows = d.groupby("_asin").size()
    empty_mask = d["_text_norm"] == ""
    empty_rows = d[empty_mask].groupby("_asin").size()
    d = d[~empty_mask].copy()

    d["_key"] = d["_asin"] + "||" + d["_text_norm"]
    d = d.sort_values(["_dist", "_helpful", "_id"], ascending=[True, False, True], na_position="last")
    agg = d.groupby("_key", sort=False).agg(
        _dup=("_id", "size"),
        _r_min=("_rating", "min"),
        _r_max=("_rating", "max"),
        _rating_final=("_rating", "median"),
        _helpful_max=("_helpful", "max"),
    )
    u = d.drop_duplicates("_key", keep="first").set_index("_key").join(agg).reset_index(drop=True)
    u["_rating_conflict"] = ((u["_r_max"] - u["_r_min"]) >= 2).fillna(False)
    u["_polarity"] = _reconcile_polarity(u["_rating_final"], u["_model"], has_rating)
    u["_sent_conflict"] = (
        ((u["_model"] == "negative") & (u["_rating_final"] >= 4))
        | ((u["_model"] == "positive") & (u["_rating_final"] <= 2))
    ).fillna(False)

    med = u.groupby("_cluster")["_dist"].transform("median").replace(0, 1.0).fillna(1.0)
    hp = u.groupby("_cluster")["_helpful_max"].rank(pct=True).fillna(0.0)
    u["_score"] = u["_dist"] / med - HELPFUL_WEIGHT * hp
    u["_asin_raw_rows"] = u["_asin"].map(raw_rows).fillna(0).astype(int)
    u["_asin_empty_rows"] = u["_asin"].map(empty_rows).fillna(0).astype(int)
    u.attrs["has_rating"] = has_rating
    u.attrs["has_score"] = has_score
    return u, distance_space


def build_llm_packet(
    prepared: pd.DataFrame,
    asin: str,
    distance_space: str = "none",
    per_month: int = 3,
    text_limit: int = TEXT_LIMIT,
) -> dict:
    exact = prepared["_asin"] == str(asin)
    p = prepared[exact] if exact.any() else prepared[
        prepared["_asin"].map(lambda s: str(asin) in [x.strip() for x in s.split(",")])
    ]
    if p.empty:
        raise ValueError(f"No rows found for ASIN '{asin}'.")

    n = len(p)
    r = p["_rating_final"]
    dated = p[p["_month"].notna()]
    names = p["_name"][p["_name"] != ""].value_counts()
    has_rating = bool(prepared.attrs.get("has_rating", False) and r.notna().any())
    has_score = bool(prepared.attrs.get("has_score", False) and p["_score_val"].notna().any())

    months = sorted(dated["_month"].unique()) if len(dated) else []
    monthly_summary = []
    if len(dated):
        msum = (
            dated.groupby("_month")
            .agg(
                n=("_id", "size"),
                avg_rating=("_rating_final", "mean"),
                negative=("_polarity", lambda s: int((s == "negative").sum())),
            )
            .reset_index()
            .sort_values("_month")
        )
        monthly_summary = [
            {
                "month": m,
                "n": int(cnt),
                "avg_rating": None if (not has_rating or pd.isna(avg)) else round(float(avg), 4),
                "negative_count": int(neg),
            }
            for m, cnt, avg, neg in msum[["_month", "n", "avg_rating", "negative"]].itertuples(index=False)
        ]

    facts: dict = {
        "product_name": names.index[0] if len(names) else str(asin),
        "review_count": int(n),
        "raw_row_count": int(p["_asin_raw_rows"].iloc[0]),
        "copies_merged": int(p["_dup"].sum() - n),
        "empty_text_rows_dropped": int(p["_asin_empty_rows"].iloc[0]),
        "polarity_counts": {k: int(v) for k, v in p["_polarity"].value_counts().items()},
        "model_sentiment_counts": {k: int(v) for k, v in p["_model"].value_counts().items()},
        "cluster_counts": {str(k): int(v) for k, v in p["_cluster"].value_counts().sort_index().items()},
        "months": months,
        "monthly_summary": monthly_summary,
    }
    if has_rating:
        facts["avg_rating"] = round(float(r.mean()), 4)
        facts["rating_distribution"] = {
            str(int(k)): int(v) for k, v in r.dropna().round().value_counts().sort_index().items()
        }
    if has_score:
        facts["avg_feature_sentiment_score"] = round(float(p["_score_val"].mean()), 4)

    data_quality = {
        "low_sample": bool(n < LOW_SAMPLE_N),
        "no_negative_reviews": bool(int((p["_polarity"] == "negative").sum()) == 0),
        "undated_reviews_share_high": bool(len(dated) < 0.5 * n),
        "sentiment_vs_rating_conflicts": int(p["_sent_conflict"].sum()),
        "rating_conflicts_after_dedupe": int(p["_rating_conflict"].sum()),
        "titles_with_scrape_residue": int(p["_title_had_residue"].sum()),
        "quotes_truncated_possible": bool((p["_text"].str.len() > text_limit).any()),
        "distance_space": distance_space,
    }

    eligible = p[(p["_text"].str.len() >= MIN_TEXT_CHARS) & (~p["_rating_conflict"])]
    if eligible.empty:
        eligible = p

    evidence: dict[str, list[dict]] = {}
    for pol in ("negative", "neutral", "positive"):
        rows = _diverse_head(eligible[eligible["_polarity"] == pol], 6)
        if not rows.empty:
            evidence[pol] = [_quote(row, text_limit) for _, row in rows.iterrows()]

    monthly_reps: dict[str, dict[str, list[dict]]] = {}
    dated_elig = dated[(dated["_text"].str.len() >= MIN_TEXT_CHARS) & (~dated["_rating_conflict"])]
    if dated_elig.empty:
        dated_elig = dated
    for month, mg in dated_elig.groupby("_month", sort=True):
        bucket = {}
        for pol in sorted(mg["_polarity"].unique()):
            rows = _diverse_head(mg[mg["_polarity"] == pol], per_month)
            if not rows.empty:
                bucket[pol] = [_quote(row, text_limit) for _, row in rows.iterrows()]
        if bucket:
            monthly_reps[str(month)] = bucket

    return {
        "schema_version": SCHEMA_VERSION,
        "asin": str(asin),
        "prompt": PROMPT_TEMPLATE,
        "data_quality": data_quality,
        "facts": facts,
        "monthly_representatives": monthly_reps,
        "evidence": evidence,
    }


def main() -> None:
    asin = "B00QJDU3KY"
    per_month_sentiment = 5
    features_path = _const(
        "GOLD_FEATURE_ENGINEERED_DATASET_PATH",
        "GOLD_FEATURE_ENGINEERED_DATA_LABELED_PATH",
        "GOLD_FEATURE_ENGINEERED_LABELED_PATH",
    )

    centroids_payload = json.loads(Path(CLUSTER_CENTEROIDS_PATH).read_text(encoding="utf-8"))
    id_col = _col_name(DatasetColumns, "ID")
    df, has_umap = load_inputs(
        GOLD_MAPPED_DATASET_WITH_SENTIMENT_PATH,
        centroids_payload,
        features_path=features_path,
        id_col=id_col,
    )
    prepared, distance_space = prepare_dataframe(
        df=df,
        centroids_payload=centroids_payload,
        cols=DatasetColumns,
        use_umap_only=has_umap,
    )
    packet = build_llm_packet(
        prepared=prepared,
        asin=asin,
        distance_space=distance_space,
        per_month=per_month_sentiment,
    )

    out_dir = Path(PRODUCT_REPORTS_PATH)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{_slugify(asin)}_llm_packet.json"
    out_path.write_text(json.dumps(packet, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
