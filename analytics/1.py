import pandas as pd
import numpy as np
import re
import json
import os
import sys
from typing import Dict, List, Any, Optional
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.feature_extraction.text import TfidfVectorizer


def _detect_asin_col(df: pd.DataFrame, asin_col: Optional[str] = None) -> Optional[str]:
    """Find the ASIN / product identifier column if present."""
    if asin_col and asin_col in df.columns:
        return asin_col
    for candidate in ("asin", "ASIN", "product_id", "item_id"):
        if candidate in df.columns:
            return candidate
    return None


def build_asin_cluster_slices(
    df: pd.DataFrame,
    asin_col: str,
    cluster_col: str = "Cluster",
    text_cols: Optional[List[str]] = None,
    top_n_keywords: int = 5,
    min_rows: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Build per-ASIN x Cluster slices on top of the global cluster taxonomy.
    Returns a mapping: asin -> list of cluster slice dicts.
    """
    rating_col = "reviews.rating" if "reviews.rating" in df.columns else None
    sentiment_col = "Feature_Sentiment_Score" if "Feature_Sentiment_Score" in df.columns else None
    helpful_col = "reviews.numHelpful" if "reviews.numHelpful" in df.columns else None

    asin_totals = df.groupby(asin_col)[cluster_col].transform("count")
    work = df.copy()
    work["_asin_total"] = asin_totals

    slices_by_asin: Dict[str, List[Dict[str, Any]]] = {}

    for aid, asin_df in work.groupby(asin_col, dropna=False):
        asin_key = str(aid)
        asin_total = int(len(asin_df))
        asin_slices: List[Dict[str, Any]] = []

        # Optional local TF-IDF keywords within this ASIN (only when >= 2 clusters meet min_rows)
        local_keywords: Dict[Any, List[str]] = {}
        valid_text_cols = [c for c in (text_cols or []) if c in asin_df.columns]
        if valid_text_cols:
            cluster_counts = asin_df[cluster_col].value_counts()
            eligible_clusters = cluster_counts[cluster_counts >= min_rows].index.tolist()
            if len(eligible_clusters) >= 2:
                combined = asin_df[valid_text_cols].fillna("").agg(" ".join, axis=1)
                sub = asin_df[asin_df[cluster_col].isin(eligible_clusters)].copy()
                sub["_doc"] = combined.loc[sub.index]
                grouped_docs = sub.groupby(cluster_col)["_doc"].apply(" ".join)
                try:
                    vec = TfidfVectorizer(
                        max_features=200,
                        stop_words="english",
                        ngram_range=(1, 2),
                        min_df=1,
                    )
                    mat = vec.fit_transform(grouped_docs)
                    terms = np.array(vec.get_feature_names_out())
                    for idx, cid in enumerate(grouped_docs.index):
                        scores = mat[idx].toarray().flatten()
                        top_idx = scores.argsort()[-top_n_keywords:][::-1]
                        local_keywords[cid] = [t for t in terms[top_idx] if t.strip()]
                except ValueError:
                    pass

        for cid, grp in asin_df.groupby(cluster_col, dropna=False):
            n_reviews = int(len(grp))
            entry: Dict[str, Any] = {
                "cluster_id": str(cid),
                "n_reviews": n_reviews,
                "asin_total": asin_total,
                "share_of_asin_pct": round((n_reviews / asin_total) * 100, 2) if asin_total else 0.0,
                "is_low_confidence": n_reviews < min_rows,
                "local_keywords": local_keywords.get(cid, []),
            }
            if rating_col:
                val = grp[rating_col].mean()
                entry["avg_rating"] = round(float(val), 4) if pd.notna(val) else None
            if sentiment_col:
                val = grp[sentiment_col].mean()
                entry["avg_sentiment"] = round(float(val), 4) if pd.notna(val) else None
            if helpful_col:
                val = grp[helpful_col].mean()
                entry["avg_helpful"] = round(float(val), 4) if pd.notna(val) else None

            asin_slices.append(entry)

        asin_slices.sort(key=lambda x: x["n_reviews"], reverse=True)
        slices_by_asin[asin_key] = asin_slices

    return slices_by_asin


def auto_profile_clusters(
    df: pd.DataFrame,
    cluster_col: str = "Cluster",
    asin_col: Optional[str] = None,
    exclude_cols: List[str] = None,
    top_n_features: int = 5,
    min_cluster_size: int = 5,
    max_categorical_cardinality: int = 15,
    training_metrics: Optional[Dict[str, Any]] = None,
    output_json_path: Optional[str] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Automatically profiles global clusters across numeric, categorical, and text
    columns, and builds hybrid per-ASIN x Cluster slices for LLM persona wording.
    """
    data = df.copy()

    # ==========================================================================
    # 0. VALIDATION
    # ==========================================================================

    if cluster_col not in data.columns:
        raise ValueError(
            f"Cluster column '{cluster_col}' not found. "
            f"Available columns: {list(data.columns)}"
        )

    if data[cluster_col].nunique() < 2:
        print("⚠️  Only one cluster found — profiling skipped.")
        return {"error": "insufficient_clusters", "n_clusters": 1}

    detected_asin_col = _detect_asin_col(data, asin_col)

    # ==========================================================================
    # 1. DYNAMIC COLUMN FILTERING
    # ==========================================================================

    auto_ignore_patterns = re.compile(
        r"(^id$|_id$|^asin|umap|pca|tsne|date|prices|certainty|_onnx_|embedding)",
        re.IGNORECASE
    )
    ignore_set = set(exclude_cols or [])
    ignore_set.add(cluster_col)
    if detected_asin_col:
        ignore_set.add(detected_asin_col)

    valid_cols = [
        c for c in data.columns
        if c not in ignore_set and not auto_ignore_patterns.search(c)
    ]

    # ==========================================================================
    # 2. COLUMN TYPE CLASSIFICATION (Fixed Order)
    # ==========================================================================

    num_cols, cat_cols, text_cols = [], [], []

    for col in valid_cols:
        if data[col].isna().all():
            continue

        if pd.api.types.is_bool_dtype(data[col]):
            cat_cols.append(col)

        elif pd.api.types.is_numeric_dtype(data[col]):
            if data[col].nunique() > 1:
                num_cols.append(col)

        elif pd.api.types.is_object_dtype(data[col]) or pd.api.types.is_string_dtype(data[col]):
            n_unique = data[col].nunique()
            avg_len = data[col].dropna().astype(str).str.len().mean()

            if n_unique > 50 and avg_len > 40:
                text_cols.append(col)
            elif 1 < n_unique <= max_categorical_cardinality:
                cat_cols.append(col)

    if verbose:
        print(
            f"📊 Classified columns: {len(num_cols)} numeric, "
            f"{len(cat_cols)} categorical, {len(text_cols)} text"
            + (f" | ASIN col: '{detected_asin_col}'" if detected_asin_col else "")
        )

    # ==========================================================================
    # 3. NUMERIC FEATURE ANALYSIS (Fixed Division by Zero)
    # ==========================================================================

    global_means = data[num_cols].mean() if num_cols else pd.Series(dtype=float)
    cluster_means = data.groupby(cluster_col)[num_cols].mean() if num_cols else pd.DataFrame()

    if num_cols:
        index_scores = cluster_means.div(global_means.replace(0, np.nan)) * 100
        index_scores = index_scores.fillna(0).clip(0, 500)
    else:
        index_scores = pd.DataFrame()

    # ==========================================================================
    # 4. TEXT ANALYSIS (Fixed Small Cluster Handling)
    # ==========================================================================

    cluster_keywords: Dict[Any, List[str]] = {
        c: [] for c in sorted(data[cluster_col].unique())
    }

    cluster_sizes_series = data[cluster_col].value_counts()
    valid_clusters = cluster_sizes_series[cluster_sizes_series >= min_cluster_size].index.tolist()

    if text_cols and len(valid_clusters) >= 2:
        combined_text = data[text_cols].fillna("").agg(" ".join, axis=1)
        data["_combined_text"] = combined_text

        tfidf_data = data[data[cluster_col].isin(valid_clusters)]
        grouped_docs = tfidf_data.groupby(cluster_col)["_combined_text"].apply(" ".join)

        try:
            vectorizer = TfidfVectorizer(
                max_features=500,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=2
            )
            tfidf_matrix = vectorizer.fit_transform(grouped_docs)
            feature_names = np.array(vectorizer.get_feature_names_out())

            for idx, cid in enumerate(grouped_docs.index):
                row_scores = tfidf_matrix[idx].toarray().flatten()
                top_indices = row_scores.argsort()[-top_n_features:][::-1]
                cluster_keywords[cid] = list(feature_names[top_indices])

        except ValueError as e:
            if verbose:
                print(f"⚠️  TF-IDF failed: {e} — skipping keyword extraction")

    # ==========================================================================
    # 5. SURROGATE DECISION TREE (Fixed Cardinality Explosion)
    # ==========================================================================

    tree_rules = "Not enough numeric/categorical variance for decision tree."
    tree_feature_importance: Dict[str, float] = {}

    if (num_cols or cat_cols) and len(data) >= 20:
        cat_for_tree = []
        for col in cat_cols:
            if data[col].nunique() <= max_categorical_cardinality:
                cat_for_tree.append(col)
            elif verbose:
                print(f"⚠️  Excluding high-cardinality column '{col}' from decision tree")

        X_tree = pd.get_dummies(
            data[num_cols + cat_for_tree],
            drop_first=False,
            dummy_na=True
        ).fillna(0)

        y_tree = data[cluster_col]

        if X_tree.shape[1] > 200:
            if verbose:
                print(f"⚠️  Too many features ({X_tree.shape[1]}) — using top numeric only")
            X_tree = data[num_cols].fillna(0)

        try:
            clf = DecisionTreeClassifier(
                max_depth=3,
                min_samples_leaf=max(5, len(data) // 100),
                random_state=42
            )
            clf.fit(X_tree, y_tree)
            tree_rules = export_text(clf, feature_names=list(X_tree.columns))

            tree_feature_importance = {
                k: float(v)
                for k, v in zip(X_tree.columns, clf.feature_importances_)
                if v > 0
            }
        except Exception as e:
            tree_rules = f"Decision tree failed: {str(e)}"

    # ==========================================================================
    # 6. TRAINING SUMMARY & ALIGNMENT CHECK
    # ==========================================================================

    actual_sizes = {int(k): int(v) for k, v in data[cluster_col].value_counts().items()}
    training_summary: Dict[str, Any] = {}

    if training_metrics:
        expected_sizes = {
            int(k): int(v) for k, v in training_metrics.get("cluster_sizes", {}).items()
        }
        if expected_sizes and expected_sizes != actual_sizes and verbose:
            print(
                f"⚠️  Cluster size mismatch vs training report: "
                f"expected {expected_sizes}, got {actual_sizes}"
            )
        training_summary = {
            "algorithm": training_metrics.get("algorithm"),
            "estimated_clusters": training_metrics.get("estimated_clusters"),
            "silhouette_score": training_metrics.get("silhouette_score"),
            "calinski_harabasz_index": training_metrics.get("calinski_harabasz_index"),
            "n_valid_samples": training_metrics.get("n_valid_samples"),
            "n_merged_samples": training_metrics.get("n_merged_samples"),
            "cluster_sizes": expected_sizes or actual_sizes,
        }

    # ==========================================================================
    # 7. BUILD GLOBAL CLUSTER PROFILES
    # ==========================================================================

    total_rows = len(data)
    cluster_profiles: Dict[str, Any] = {}

    for cid, group in data.groupby(cluster_col):
        cluster_id = str(cid)
        pct = (len(group) / total_rows) * 100

        profile: Dict[str, Any] = {
            "size": len(group),
            "pct": round(pct, 2),
            "is_small": len(group) < min_cluster_size,
            "over_indexed": {},
            "under_indexed": {},
            "dominant_categories": {},
            "keywords": cluster_keywords.get(cid, [])
        }

        if num_cols:
            c_idx = index_scores.loc[cid].dropna().sort_values(ascending=False)
            over = c_idx[c_idx > 115].head(top_n_features)
            under = c_idx[c_idx < 85].tail(top_n_features)

            profile["over_indexed"] = {
                col: {
                    "value": round(float(cluster_means.loc[cid, col]), 4),
                    "index": round(float(val), 1)
                }
                for col, val in over.items()
            }
            profile["under_indexed"] = {
                col: {
                    "value": round(float(cluster_means.loc[cid, col]), 4),
                    "index": round(float(val), 1)
                }
                for col, val in under.items()
            }

        for col in cat_cols:
            mode_vals = group[col].mode()
            if not mode_vals.empty:
                top_val = mode_vals[0]
                c_share = (group[col] == top_val).mean() * 100
                g_share = (data[col] == top_val).mean() * 100

                if c_share > g_share + 10:
                    profile["dominant_categories"][col] = {
                        "value": str(top_val),
                        "cluster_pct": round(c_share, 1),
                        "global_pct": round(g_share, 1)
                    }

        cluster_profiles[cluster_id] = profile

    # ==========================================================================
    # 7B. HYBRID PER-ASIN x CLUSTER SLICES
    # ==========================================================================

    asin_cluster_slices: Dict[str, List[Dict[str, Any]]] = {}
    if detected_asin_col:
        asin_cluster_slices = build_asin_cluster_slices(
            data,
            asin_col=detected_asin_col,
            cluster_col=cluster_col,
            text_cols=text_cols,
            top_n_keywords=top_n_features,
            min_rows=min_cluster_size,
        )

    # ==========================================================================
    # 8. FORMATTED OUTPUT
    # ==========================================================================

    if verbose:
        print("\n" + "=" * 70)
        print("AUTOMATED CLUSTER PROFILING REPORT (HYBRID GLOBAL + PER-ASIN)")
        print("=" * 70)

        if training_summary:
            sil = training_summary.get("silhouette_score")
            ch = training_summary.get("calinski_harabasz_index")
            algo = training_summary.get("algorithm", "unknown")
            sil_str = f"{sil:.4f}" if isinstance(sil, (int, float)) else "n/a"
            ch_str = f"{ch:.2f}" if isinstance(ch, (int, float)) else "n/a"
            print(f"\n📈 Training Summary ({algo}): Silhouette={sil_str}, CH={ch_str}")

        for cid_str in sorted(cluster_profiles.keys(), key=lambda x: int(x) if x.isdigit() else x):
            profile = cluster_profiles[cid_str]
            size = profile["size"]
            pct = profile["pct"]

            warning = " ⚠️ SMALL CLUSTER" if profile["is_small"] else ""
            print(f"\n>>> CLUSTER {cid_str}  |  Size: {size} rows ({pct:.1f}%){warning}")
            print("-" * 70)

            if profile["over_indexed"]:
                traits = [
                    f"{col} ({d['value']:.2f} | Index: {d['index']:.0f})"
                    for col, d in profile["over_indexed"].items()
                ]
                print(f"  [+] Over-indexes on : {', '.join(traits)}")

            if profile["under_indexed"]:
                traits = [
                    f"{col} ({d['value']:.2f} | Index: {d['index']:.0f})"
                    for col, d in profile["under_indexed"].items()
                ]
                print(f"  [-] Under-indexes on: {', '.join(traits)}")

            for col, d in profile["dominant_categories"].items():
                print(f"  [*] Dominant {col}: '{d['value']}' ({d['cluster_pct']:.0f}% vs {d['global_pct']:.0f}% overall)")

            if profile["keywords"]:
                print(f"  [T] Key Themes: {', '.join(profile['keywords'])}")

        if asin_cluster_slices:
            print(f"\n📦 Hybrid Slices built for {len(asin_cluster_slices)} ASINs ({detected_asin_col})")

        print("\n" + "=" * 70)
        print("SURROGATE DECISION TREE BOUNDARIES")
        print("=" * 70)
        print(tree_rules)

        if tree_feature_importance:
            print("\n" + "=" * 70)
            print("TOP DECISION FEATURES")
            print("=" * 70)
            sorted_imp = sorted(tree_feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
            for feat, imp in sorted_imp:
                print(f"  {feat}: {imp:.3f}")

    # ==========================================================================
    # 9. JSON EXPORT
    # ==========================================================================

    results = {
        "metadata": {
            "n_samples": int(total_rows),
            "n_clusters": int(data[cluster_col].nunique()),
            "asin_col": detected_asin_col,
            "n_asins": len(asin_cluster_slices),
            "n_numeric_features": len(num_cols),
            "n_categorical_features": len(cat_cols),
            "n_text_features": len(text_cols),
            "training_metrics": training_summary,
        },
        "feature_lists": {
            "numeric": num_cols,
            "categorical": cat_cols,
            "text": text_cols
        },
        "cluster_profiles": cluster_profiles,
        "asin_cluster_slices": asin_cluster_slices,
        "decision_tree_rules": tree_rules,
        "feature_importance": tree_feature_importance
    }

    if output_json_path:
        with open(output_json_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        if verbose:
            print(f"\n💾 Results exported to: {output_json_path}")

    return results


# ==============================================================================
# USAGE
# ==============================================================================

if __name__ == "__main__":
    sys.path.append(
        os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    )

    from constants import GOLD_MAPPED_DATASET_PATH, MODEL_METRICS_REPORT, CLUSTER_PROFILE_PATH

    df = pd.read_parquet(GOLD_MAPPED_DATASET_PATH)
    training_metrics = None
    if os.path.exists(MODEL_METRICS_REPORT):
        with open(MODEL_METRICS_REPORT, "r") as f:
            training_metrics = json.load(f)

    results = auto_profile_clusters(
        df,
        cluster_col="Cluster",
        top_n_features=5,
        min_cluster_size=5,
        training_metrics=training_metrics,
        output_json_path=CLUSTER_PROFILE_PATH,
        verbose=True,
        asin_col="asins"
    )
