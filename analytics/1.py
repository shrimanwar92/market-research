import pandas as pd
import numpy as np
import re
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.feature_extraction.text import TfidfVectorizer

def auto_profile_clusters(
    df: pd.DataFrame,
    cluster_col: str = "Cluster",
    exclude_cols: list = None,
    top_n_features: int = 5
):
    """
    Automatically profiles clusters across numeric, categorical, and text columns
    without hardcoding column names.
    """
    data = df.copy()
    
    # 1. Dynamically filter out IDs, timestamps, JSON blobs, and embedding noise
    auto_ignore_patterns = re.compile(
        r"(^id$|_id$|^asin|umap|pca|tsne|date|prices|certainty)", re.IGNORECASE
    )
    ignore_set = set(exclude_cols or [])
    ignore_set.add(cluster_col)
    
    valid_cols = [
        c for c in data.columns 
        if c not in ignore_set and not auto_ignore_patterns.search(c)
    ]

    # 2. Classify remaining columns by data type & cardinality
    num_cols, cat_cols, text_cols = [], [], []
    
    for col in valid_cols:
        if pd.api.types.is_bool_dtype(data[col]):
            data[col] = data[col].astype(int)
            num_cols.append(col)
        elif pd.api.types.is_numeric_dtype(data[col]):
            # Ignore constant columns (zero variance)
            if data[col].nunique() > 1:
                num_cols.append(col)
        elif pd.api.types.is_object_dtype(data[col]) or pd.api.types.is_string_dtype(data[col]):
            avg_len = data[col].dropna().astype(str).str.len().mean()
            # Long strings -> Free-form text (e.g., reviews.text, reviews.title)
            if avg_len > 40:
                text_cols.append(col)
            # Low/medium cardinality strings -> Categories (e.g., name, brand)
            elif 1 < data[col].nunique() <= 30:
                cat_cols.append(col)

    # 3. Compute Global Means & Relative Lift (Index Scores) for Numeric Features
    global_means = data[num_cols].mean()
    cluster_means = data.groupby(cluster_col)[num_cols].mean()
    # Avoid division by zero
    index_scores = (cluster_means.div(global_means.replace(0, np.nan))) * 100

    # 4. Extract Defining Keywords per Cluster for Text Columns (TF-IDF)
    cluster_keywords = {c: [] for c in sorted(data[cluster_col].unique())}
    if text_cols:
        combined_text = data[text_cols].fillna("").agg(" ".join, axis=1)
        data["_combined_text"] = combined_text
        
        # Group all text per cluster into one document to find distinctive terms
        grouped_docs = data.groupby(cluster_col)["_combined_text"].apply(" ".join)
        
        vectorizer = TfidfVectorizer(
            max_features=500, stop_words="english", ngram_range=(1, 2), min_df=1
        )
        tfidf_matrix = vectorizer.fit_transform(grouped_docs)
        feature_names = np.array(vectorizer.get_feature_names_out())
        
        for idx, cid in enumerate(grouped_docs.index):
            row_scores = tfidf_matrix[idx].toarray().flatten()
            top_indices = row_scores.argsort()[-top_n_features:][::-1]
            cluster_keywords[cid] = list(feature_names[top_indices])

    # 5. Train a Shallow Surrogate Decision Tree for Plain-English Rules
    tree_rules = "Not enough numeric/categorical variance for decision tree."
    if num_cols or cat_cols:
        X_tree = pd.get_dummies(data[num_cols + cat_cols], drop_first=False).fillna(0)
        y_tree = data[cluster_col]
        
        clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=42)
        clf.fit(X_tree, y_tree)
        tree_rules = export_text(clf, feature_names=list(X_tree.columns))

    # 6. Print Actionable Cluster Persona Cards
    total_rows = len(data)
    print("=" * 70)
    print("AUTOMATED CLUSTER PROFILING REPORT")
    print("=" * 70)
    
    for cid, group in data.groupby(cluster_col):
        pct = (len(group) / total_rows) * 100
        print(f"\n>>> CLUSTER {cid}  |  Size: {len(group)} rows ({pct:.1f}%)")
        print("-" * 70)
        
        # Top Over-Indexing Numeric Traits
        c_idx = index_scores.loc[cid].dropna().sort_values(ascending=False)
        over = c_idx[c_idx > 115].head(top_n_features)
        under = c_idx[c_idx < 85].tail(top_n_features)
        
        if not over.empty:
            traits = [f"{col} ({cluster_means.loc[cid, col]:.2f} | Index: {val:.0f})" for col, val in over.items()]
            print(f"  [+] Over-indexes on : {', '.join(traits)}")
        if not under.empty:
            traits = [f"{col} ({cluster_means.loc[cid, col]:.2f} | Index: {val:.0f})" for col, val in under.items()]
            print(f"  [-] Under-indexes on: {', '.join(traits)}")
            
        # Top Categorical Modes (vs Global %)
        for col in cat_cols:
            top_val = group[col].mode()[0]
            c_share = (group[col] == top_val).mean() * 100
            g_share = (data[col] == top_val).mean() * 100
            if c_share > g_share + 10:  # Only show if meaningfully higher than baseline
                print(f"  [*] Dominant {col}: '{top_val}' ({c_share:.0f}% vs {g_share:.0f}% overall)")
                
        # Top Text Keywords
        if cluster_keywords[cid]:
            print(f"  [T] Key Review Themes: {', '.join(cluster_keywords[cid])}")

    print("\n" + "=" * 70)
    print("SURROGATE DECISION TREE BOUNDARIES (HOW CLUSTERS SEPARATE)")
    print("=" * 70)
    print(tree_rules)

# --- Usage ---
import os
import sys
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

from constants import (
    GOLD_MAPPED_DATASET_PATH,
)

df = pd.read_parquet(GOLD_MAPPED_DATASET_PATH)
auto_profile_clusters(df, cluster_col="Cluster")
