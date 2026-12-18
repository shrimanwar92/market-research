import pandas as pd
import numpy as np
import re
import json
import os
import sys
from typing import Dict, List, Any, Optional
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.feature_extraction.text import TfidfVectorizer


def auto_profile_clusters(
    df: pd.DataFrame,
    cluster_col: str = "Cluster",
    exclude_cols: List[str] = None,
    top_n_features: int = 5,
    min_cluster_size: int = 5,
    max_categorical_cardinality: int = 15,
    training_metrics: Optional[Dict[str, Any]] = None,
    output_json_path: Optional[str] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Automatically profiles clusters across numeric, categorical, and text columns
    without hardcoding column names.
    
    Args:
        df: Input dataframe with cluster labels
        cluster_col: Name of the cluster column
        exclude_cols: Additional columns to exclude from analysis
        top_n_features: Number of top features/keywords to display
        min_cluster_size: Minimum cluster size for reliable TF-IDF analysis
        max_categorical_cardinality: Max unique values for categorical treatment
        training_metrics: Optional metrics dictionary loaded from training report
        output_json_path: If provided, exports results to JSON
        verbose: If True, prints formatted report
        
    Returns:
        Dictionary with cluster profiles and metadata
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
    
    # ==========================================================================
    # 1. DYNAMIC COLUMN FILTERING
    # ==========================================================================
    
    auto_ignore_patterns = re.compile(
        r"(^id$|_id$|^asin|umap|pca|tsne|date|prices|certainty|_onnx_|embedding)",
        re.IGNORECASE
    )
    ignore_set = set(exclude_cols or [])
    ignore_set.add(cluster_col)
    
    valid_cols = [
        c for c in data.columns 
        if c not in ignore_set and not auto_ignore_patterns.search(c)
    ]

    # ==========================================================================
    # 2. COLUMN TYPE CLASSIFICATION (Fixed Order)
    # ==========================================================================
    
    num_cols, cat_cols, text_cols = [], [], []
    
    for col in valid_cols:
        # Skip columns with all NaN
        if data[col].isna().all():
            continue
            
        if pd.api.types.is_bool_dtype(data[col]):
            # Keep booleans as categorical for interpretability
            cat_cols.append(col)
            
        elif pd.api.types.is_numeric_dtype(data[col]):
            # Ignore constant columns (zero variance)
            if data[col].nunique() > 1:
                num_cols.append(col)
                
        elif pd.api.types.is_object_dtype(data[col]) or pd.api.types.is_string_dtype(data[col]):
            n_unique = data[col].nunique()
            avg_len = data[col].dropna().astype(str).str.len().mean()
            
            # Check cardinality FIRST to avoid misclassification
            if n_unique > 50 and avg_len > 40:
                # High cardinality + long text = free-form text
                text_cols.append(col)
            elif 1 < n_unique <= max_categorical_cardinality:
                # Low/medium cardinality = categorical
                cat_cols.append(col)
            # else: high cardinality short strings (IDs) — ignore

    if verbose:
        print(f"📊 Classified columns: {len(num_cols)} numeric, {len(cat_cols)} categorical, {len(text_cols)} text")

    # ==========================================================================
    # 3. NUMERIC FEATURE ANALYSIS (Fixed Division by Zero)
    # ==========================================================================
    
    global_means = data[num_cols].mean()
    cluster_means = data.groupby(cluster_col)[num_cols].mean()
    
    # Safe division with explicit handling
    index_scores = cluster_means.div(global_means.replace(0, np.nan)) * 100
    index_scores = index_scores.fillna(0).clip(0, 500)  # Cap extreme values
    
    # ==========================================================================
    # 4. TEXT ANALYSIS (Fixed Small Cluster Handling)
    # ==========================================================================
    
    cluster_keywords: Dict[Any, List[str]] = {
        c: [] for c in sorted(data[cluster_col].unique())
    }
    
    # Identify valid clusters for TF-IDF (avoid noise from tiny clusters)
    cluster_sizes = data[cluster_col].value_counts()
    valid_clusters = cluster_sizes[cluster_sizes >= min_cluster_size].index.tolist()
    
    if text_cols and len(valid_clusters) >= 2:
        combined_text = data[text_cols].fillna("").agg(" ".join, axis=1)
        data["_combined_text"] = combined_text
        
        # Only use valid clusters for TF-IDF
        tfidf_data = data[data[cluster_col].isin(valid_clusters)]
        grouped_docs = tfidf_data.groupby(cluster_col)["_combined_text"].apply(" ".join)
        
        try:
            vectorizer = TfidfVectorizer(
                max_features=500,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=2  # Require term to appear in at least 2 clusters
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
        # Limit categorical cardinality before encoding
        cat_for_tree = []
        for col in cat_cols:
            if data[col].nunique() <= max_categorical_cardinality:
                cat_for_tree.append(col)
            else:
                if verbose:
                    print(f"⚠️  Excluding high-cardinality column '{col}' from decision tree")
        
        X_tree = pd.get_dummies(
            data[num_cols + cat_for_tree],
            drop_first=False,
            dummy_na=True  # Explicit NaN handling
        ).fillna(0)
        
        y_tree = data[cluster_col]
        
        # Ensure we don't have too many features
        if X_tree.shape[1] > 200:
            if verbose:
                print(f"⚠️  Too many features ({X_tree.shape[1]}) — using top numeric only")
            X_tree = data[num_cols].fillna(0)
        
        try:
            clf = DecisionTreeClassifier(
                max_depth=3,
                min_samples_leaf=max(5, len(data) // 100),  # Scale with data size
                random_state=42
            )
            clf.fit(X_tree, y_tree)
            tree_rules = export_text(clf, feature_names=list(X_tree.columns))
            
            # Extract feature importance
            tree_feature_importance = dict(zip(
                X_tree.columns,
                clf.feature_importances_
            ))
            # Filter to non-zero importance
            tree_feature_importance = {
                k: v for k, v in tree_feature_importance.items() if v > 0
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
    # 7. BUILD CLUSTER PROFILES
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
        
        # --- Numeric traits ---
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
        
        # --- Categorical modes (Fixed NaN handling) ---
        for col in cat_cols:
            mode_vals = group[col].mode()
            if not mode_vals.empty:
                top_val = mode_vals[0]
                # Handle NaN in comparison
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
    # 8. FORMATTED OUTPUT
    # ==========================================================================
    
    if verbose:
        print("\n" + "=" * 70)
        print("AUTOMATED CLUSTER PROFILING REPORT")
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
            
            # Over-indexed numeric
            if profile["over_indexed"]:
                traits = [
                    f"{col} ({d['value']:.2f} | Index: {d['index']:.0f})"
                    for col, d in profile["over_indexed"].items()
                ]
                print(f"  [+] Over-indexes on : {', '.join(traits)}")
            
            # Under-indexed numeric
            if profile["under_indexed"]:
                traits = [
                    f"{col} ({d['value']:.2f} | Index: {d['index']:.0f})"
                    for col, d in profile["under_indexed"].items()
                ]
                print(f"  [-] Under-indexes on: {', '.join(traits)}")
            
            # Dominant categories
            for col, d in profile["dominant_categories"].items():
                print(f"  [*] Dominant {col}: '{d['value']}' ({d['cluster_pct']:.0f}% vs {d['global_pct']:.0f}% overall)")
            
            # Keywords
            if profile["keywords"]:
                print(f"  [T] Key Themes: {', '.join(profile['keywords'])}")
        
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
        verbose=True
    )
