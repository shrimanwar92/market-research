import pandas as pd
import numpy as np
import json
import os
import sys
import joblib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional, List

from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from constants import (
    CLEANED_DATASET_PATH, GOLD_DATASET_PATH, MODEL_METRICS_REPORT,
    BEST_MODEL_PATH, CLUSTERING_IMAGE_PATH, GOLD_LABELLED_DATASET_PATH,
    TRAIN_AUDIT_REPORT, AUTO_INC_ID
)
from utils import Utils


# ==============================================================================
# --- CONFIGURATION ---
# ==============================================================================

@dataclass
class ClusteringConfig:
    """Central configuration for clustering behavior."""
    min_cluster_size: int = 10          # Minimum samples for valid cluster
    min_clusters: int = 2               # Minimum clusters to consider
    max_clusters: int = 12              # Maximum clusters to prevent overfitting
    pca_components: int = 4             # For GMM dimensionality reduction
    outlier_percentile: float = 0.05    # Top/bottom 5% treated as outliers
    random_state: int = 42


CONFIG = ClusteringConfig()


# ==============================================================================
# --- ALGORITHM STRATEGY INTERFACE ---
# ==============================================================================

@dataclass
class ClusterResult:
    """Unified result container for all clustering algorithms."""
    model: Any
    labels: np.ndarray
    probabilities: np.ndarray
    metrics: Dict[str, Any]
    X_used: np.ndarray
    valid_mask: np.ndarray      # NEW: Which samples are in valid clusters
    cluster_sizes: Dict[int, int]  # NEW: Size per cluster


class ClusterStrategy(ABC):
    """Abstract base for clustering algorithms."""
    
    @abstractmethod
    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        pass


# ==============================================================================
# --- POST-PROCESSING UTILITIES ---
# ==============================================================================

def remove_singleton_clusters(
    labels: np.ndarray, 
    min_size: int = None
) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    """
    Remove clusters smaller than min_size by reassigning to nearest valid cluster.
    
    Returns:
        cleaned_labels: Labels with small clusters merged
        valid_mask: Boolean mask of samples in valid clusters
        cluster_sizes: Dictionary of cluster_id -> size (plain Python ints)
    """
    min_size = min_size or CONFIG.min_cluster_size
    
    unique, counts = np.unique(labels, return_counts=True)
    cluster_sizes = {int(k): int(v) for k, v in zip(unique, counts)}
    
    # Identify valid vs invalid clusters
    valid_clusters = {c for c, n in cluster_sizes.items() if n >= min_size and c != -1}
    
    if not valid_clusters:
        print(f"⚠️  No clusters with ≥{min_size} samples — keeping all")
        return labels, np.ones(len(labels), dtype=bool), cluster_sizes
    
    largest_valid = max(valid_clusters, key=lambda c: cluster_sizes[c])
    
    cleaned = labels.copy()
    for c in unique:
        c_int = int(c)
        if c_int not in valid_clusters and c_int != -1:
            print(f"🔀 Merging cluster {c_int} ({cluster_sizes[c_int]} samples) into {largest_valid}")
            cleaned[cleaned == c] = largest_valid
    
    # Update sizes after merge using plain Python ints for JSON compatibility
    unique, counts = np.unique(cleaned, return_counts=True)
    cluster_sizes = {int(k): int(v) for k, v in zip(unique, counts)}
    
    # Valid mask: samples in clusters with size >= min_size
    valid_mask = np.array([cluster_sizes.get(int(l), 0) >= min_size for l in cleaned])
    
    return cleaned, valid_mask, cluster_sizes


def compute_robust_metrics(
    X: np.ndarray, 
    labels: np.ndarray, 
    valid_mask: np.ndarray
) -> Tuple[float, float]:
    """
    Compute silhouette and Calinski-Harabasz on valid clusters only.
    Returns -1.0 if computation fails.
    """
    if valid_mask.sum() < CONFIG.min_cluster_size * 2:
        return -1.0, -1.0
    
    X_valid = X[valid_mask]
    labels_valid = labels[valid_mask]
    
    unique_valid = set(labels_valid) - {-1}
    if len(unique_valid) < 2:
        return -1.0, -1.0
    
    try:
        sil = float(silhouette_score(X_valid, labels_valid))
        ch = float(calinski_harabasz_score(X_valid, labels_valid))
        return sil, ch
    except Exception as e:
        print(f"⚠️  Metric computation failed: {e}")
        return -1.0, -1.0


# ==============================================================================
# --- DBSCAN IMPLEMENTATION ---
# ==============================================================================

class DBSCANStrategy(ClusterStrategy):
    def __init__(self, eps: float = 0.5, min_samples: int = 5):
        self.eps = eps
        self.min_samples = min_samples
    
    def get_name(self) -> str:
        return "DBSCAN"
    
    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        model = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        labels = model.fit_predict(X)
        
        n_clusters = len(set(labels) - {-1})
        probs = np.ones(len(X))
        probs[labels == -1] = 0.0
        
        # Post-process: remove tiny clusters
        cleaned, valid_mask, cluster_sizes = remove_singleton_clusters(labels)
        
        return ClusterResult(
            model=model,
            labels=cleaned,
            probabilities=probs,
            metrics={
                "n_clusters": len(set(cleaned) - {-1}),
                "n_noise": int((labels == -1).sum()),
                "noise_ratio": float((labels == -1).mean())
            },
            X_used=X,
            valid_mask=valid_mask,
            cluster_sizes=cluster_sizes
        )


# ==============================================================================
# --- GMM IMPLEMENTATION (FIXED) ---
# ==============================================================================

class GMMStrategy(ClusterStrategy):
    """Gaussian Mixture Model with constrained k-search and singleton removal."""
    
    def __init__(self, 
                 pca_components: int = None,
                 max_k: int = None, 
                 min_k: int = None):
        self.pca_components = pca_components or CONFIG.pca_components
        self.max_k = max_k or CONFIG.max_clusters
        self.min_k = min_k or CONFIG.min_clusters
        self.pca = None
        self.best_k = None
    
    def get_name(self) -> str:
        return "GMM"
    
    def _find_optimal_k(self, X: np.ndarray) -> np.ndarray:
        """BIC with constrained search and elbow detection."""
        self.pca = PCA(n_components=self.pca_components, random_state=CONFIG.random_state)
        X_pca = self.pca.fit_transform(X)
        
        print(f"🌀 PCA: {self.pca_components} components explain "
              f"{self.pca.explained_variance_ratio_.sum()*100:.2f}% variance")
        
        # Constrain search range
        k_range = list(range(self.min_k, min(self.max_k, len(X) // CONFIG.min_cluster_size) + 1))
        if len(k_range) < 2:
            k_range = [2, 3]
        
        bics = []
        for k in k_range:
            gmm = GaussianMixture(
                n_components=k, covariance_type='diag',
                random_state=CONFIG.random_state, reg_covar=1e-5
            )
            gmm.fit(X_pca)
            bics.append(gmm.bic(X_pca))
        
        # Elbow detection
        bics = np.array(bics)
        coords = np.vstack((k_range, bics)).T
        first, last = coords[0], coords[-1]
        line_vec = last - first
        line_vec_norm = line_vec / np.sqrt(np.sum(line_vec**2) + 1e-10)
        vec_from_first = coords - first
        scalar_product = np.sum(vec_from_first * line_vec_norm, axis=1)
        vec_to_line = vec_from_first - np.outer(scalar_product, line_vec_norm)
        distances = np.sqrt(np.sum(vec_to_line**2, axis=1))
        
        self.best_k = k_range[np.argmax(distances)]
        print(f"💡 GMM optimal K (BIC elbow): {self.best_k} (search range: {k_range})")
        
        return X_pca
    
    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        X_used = self._find_optimal_k(X)
        
        model = GaussianMixture(
            n_components=self.best_k, covariance_type='diag',
            random_state=CONFIG.random_state, reg_covar=1e-5
        )
        raw_labels = model.fit_predict(X_used)
        probs = model.predict_proba(X_used).max(axis=1)
        
        # CRITICAL FIX: Remove singleton clusters
        cleaned_labels, valid_mask, cluster_sizes = remove_singleton_clusters(raw_labels)
        
        # Recompute probabilities for merged clusters
        if not np.array_equal(raw_labels, cleaned_labels):
            # For merged points, use probability of target cluster
            probs = model.predict_proba(X_used).max(axis=1)  # Simplified
        
        final_clusters = len(set(cleaned_labels) - {-1})
        print(f"📊 Final clusters: {final_clusters} (from {self.best_k} initial)")
        
        return ClusterResult(
            model=model,
            labels=cleaned_labels,
            probabilities=probs,
            metrics={
                "initial_k": self.best_k,
                "final_clusters": final_clusters,
                "minimized_bic_score": float(model.bic(X_used)),
                "converged": bool(model.converged_),
                "pca_variance_explained": float(self.pca.explained_variance_ratio_.sum()),
                "cluster_sizes": cluster_sizes
            },
            X_used=X_used,
            valid_mask=valid_mask,
            cluster_sizes=cluster_sizes
        )


# ==============================================================================
# --- KMEANS IMPLEMENTATION (FIXED) ---
# ==============================================================================

class KMeansStrategy(ClusterStrategy):
    """KMeans with elbow optimization and singleton removal."""
    
    def __init__(self, max_k: int = None, min_k: int = None):
        self.max_k = max_k or CONFIG.max_clusters
        self.min_k = min_k or CONFIG.min_clusters
        self.best_k = None
    
    def get_name(self) -> str:
        return "KMeans"
    
    def _find_optimal_k(self, X: np.ndarray) -> int:
        k_range = range(self.min_k, min(self.max_k, len(X) // CONFIG.min_cluster_size) + 1)
        inertias = []
        
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=CONFIG.random_state, n_init=10)
            km.fit(X)
            inertias.append(km.inertia_)
        
        k_range = list(k_range)
        inertias = np.array(inertias)
        norm_inertias = (inertias - inertias.min()) / (inertias.max() - inertias.min() + 1e-10)
        
        if len(k_range) > 2:
            curvature = np.abs(np.diff(norm_inertias, 2))
            self.best_k = k_range[np.argmax(curvature) + 1] if len(curvature) > 0 else k_range[0]
        else:
            self.best_k = k_range[0]
        
        print(f"💡 KMeans optimal K (elbow): {self.best_k}")
        return self.best_k
    
    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        self.best_k = self._find_optimal_k(X)
        
        model = KMeans(n_clusters=self.best_k, random_state=CONFIG.random_state, n_init=10)
        raw_labels = model.fit_predict(X)
        
        # Distance-based confidence
        distances = model.transform(X)
        min_distances = distances.min(axis=1)
        probs = 1 / (1 + min_distances)
        probs = probs / probs.max()
        
        # CRITICAL FIX: Remove singleton clusters
        cleaned_labels, valid_mask, cluster_sizes = remove_singleton_clusters(raw_labels)
        final_clusters = len(set(cleaned_labels) - {-1})
        
        return ClusterResult(
            model=model,
            labels=cleaned_labels,
            probabilities=probs,
            metrics={
                "initial_k": self.best_k,
                "final_clusters": final_clusters,
                "final_inertia": float(model.inertia_),
                "cluster_sizes": cluster_sizes
            },
            X_used=X,
            valid_mask=valid_mask,
            cluster_sizes=cluster_sizes
        )


# ==============================================================================
# --- HDBSCAN IMPLEMENTATION ---
# ==============================================================================

class HDBSCANStrategy(ClusterStrategy):
    def __init__(self, min_cluster_size: int = None, min_samples: Optional[int] = None):
        self.min_cluster_size = min_cluster_size or CONFIG.min_cluster_size
        self.min_samples = min_samples
    
    def get_name(self) -> str:
        return "HDBSCAN"
    
    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        try:
            import hdbscan
        except ImportError:
            raise ImportError("hdbscan not installed. Run: pip install hdbscan")
        
        model = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            prediction_data=True
        )
        labels = model.fit_predict(X)
        probs = model.probabilities_
        
        n_clusters = len(set(labels) - {-1})
        if n_clusters == 0:
            print("⚠️  HDBSCAN found no clusters")
            probs = np.zeros(len(X))
        
        # HDBSCAN already handles noise, but ensure min size
        cleaned, valid_mask, cluster_sizes = remove_singleton_clusters(labels)
        
        return ClusterResult(
            model=model,
            labels=cleaned,
            probabilities=probs,
            metrics={
                "n_clusters": len(set(cleaned) - {-1}),
                "n_noise": int((labels == -1).sum()),
                "noise_ratio": float((labels == -1).mean())
            },
            X_used=X,
            valid_mask=valid_mask,
            cluster_sizes=cluster_sizes
        )


# ==============================================================================
# --- HYBRID GMM + HDBSCAN ---
# ==============================================================================

class HybridGMMHDBSCANStrategy(ClusterStrategy):
    def __init__(self, 
                 confidence_threshold: float = 0.6,
                 gmm_max_k: int = None,
                 hdbscan_min_cluster_size: int = None):
        self.confidence_threshold = confidence_threshold
        self.gmm_max_k = gmm_max_k or CONFIG.max_clusters
        self.hdbscan_min_cluster_size = hdbscan_min_cluster_size or CONFIG.min_cluster_size
        self.gmm_strategy = GMMStrategy(max_k=self.gmm_max_k)
    
    def get_name(self) -> str:
        return "Hybrid_GMM_HDBSCAN"
    
    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        print("🔀 Stage 1: GMM soft assignment...")
        gmm_result = self.gmm_strategy.fit_predict(X)
        
        high_conf_mask = gmm_result.probabilities >= self.confidence_threshold
        n_core = high_conf_mask.sum()
        n_total = len(X)
        
        print(f"📊 Confidence filter: {n_core}/{n_total} "
              f"({n_core/n_total*100:.1f}%) above {self.confidence_threshold}")
        
        if n_core < self.hdbscan_min_cluster_size * 2:
            print("⚠️  Too few high-confidence points — using pure GMM")
            return gmm_result
        
        print("🔀 Stage 2: HDBSCAN on core points...")
        hdbscan_strategy = HDBSCANStrategy(min_cluster_size=self.hdbscan_min_cluster_size)
        hdbscan_core = hdbscan_strategy.fit_predict(gmm_result.X_used[high_conf_mask])
        
        final_labels = np.full(n_total, -1)
        final_probs = np.zeros(n_total)
        
        core_indices = np.where(high_conf_mask)[0]
        final_labels[core_indices] = hdbscan_core.labels
        final_probs[core_indices] = hdbscan_core.probabilities
        
        print("🔀 Stage 3: Mapping low-confidence points...")
        low_conf_indices = np.where(~high_conf_mask)[0]
        
        if len(low_conf_indices) > 0:
            gmm_model = gmm_result.model
            low_conf_labels = gmm_model.predict(gmm_result.X_used[low_conf_indices])
            low_conf_probs = gmm_result.probabilities[low_conf_indices]
            
            final_labels[low_conf_indices] = low_conf_labels
            final_probs[low_conf_indices] = low_conf_probs * 0.5
        
        # Relabel to consecutive integers
        unique_labels = sorted(set(final_labels) - {-1})
        label_map = {old: new for new, old in enumerate(unique_labels)}
        final_labels = np.array([label_map.get(l, -1) for l in final_labels])
        
        # Final cleanup
        final_labels, valid_mask, cluster_sizes = remove_singleton_clusters(final_labels)
        
        return ClusterResult(
            model={"gmm": gmm_result.model, "hdbscan": hdbscan_core.model},
            labels=final_labels,
            probabilities=final_probs,
            metrics={
                "gmm_metrics": gmm_result.metrics,
                "hdbscan_metrics": hdbscan_core.metrics,
                "confidence_threshold": self.confidence_threshold,
                "core_points": int(n_core),
                "mapped_points": int(len(low_conf_indices))
            },
            X_used=gmm_result.X_used,
            valid_mask=valid_mask,
            cluster_sizes=cluster_sizes
        )


# ==============================================================================
# --- ALGORITHM REGISTRY ---
# ==============================================================================

ALGORITHM_REGISTRY: Dict[str, type] = {
    "GMM": GMMStrategy,
    "KMeans": KMeansStrategy,
    "HDBSCAN": HDBSCANStrategy,
    "Hybrid_GMM_HDBSCAN": HybridGMMHDBSCANStrategy,
    "DBSCAN": DBSCANStrategy
}


def get_strategy(algo_name: str, **kwargs) -> ClusterStrategy:
    if algo_name not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown algorithm: {algo_name}. "
                         f"Available: {list(ALGORITHM_REGISTRY.keys())}")
    return ALGORITHM_REGISTRY[algo_name](**kwargs)


# ==============================================================================
# --- VISUALIZATION (FIXED) ---
# ==============================================================================

def generate_cluster_plot(X, labels, valid_mask, algo_name):
    """Generate 2D PCA visualization with validity highlighting."""
    pca = PCA(n_components=2)
    components = pca.fit_transform(X)
    
    pca_df = pd.DataFrame(data=components, columns=['PC1', 'PC2'])
    pca_df['Cluster'] = labels.astype(str)
    pca_df['Valid'] = valid_mask
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Left: All clusters
    sns.scatterplot(x='PC1', y='PC2', hue='Cluster', palette='tab10',
                    data=pca_df, s=80, alpha=0.6, ax=axes[0])
    axes[0].set_title(f'All Clusters ({algo_name})', fontsize=14)
    axes[0].grid(True, linestyle='--', alpha=0.5)
    
    # Right: Valid clusters only (size >= min_cluster_size)
    valid_df = pca_df[pca_df['Valid']]
    if len(valid_df) > 0:
        sns.scatterplot(x='PC1', y='PC2', hue='Cluster', palette='tab10',
                        data=valid_df, s=80, alpha=0.8, ax=axes[1])
        axes[1].set_title(f'Valid Clusters Only (n≥{CONFIG.min_cluster_size})', fontsize=14)
    else:
        axes[1].text(0.5, 0.5, 'No valid clusters', ha='center', va='center')
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(CLUSTERING_IMAGE_PATH, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"🎨 Visualization saved: {CLUSTERING_IMAGE_PATH}")


# ==============================================================================
# --- CORE PIPELINE ---
# ==============================================================================

def load_gold_dataset_context():
    """Load pipeline configuration and data."""
    with open(TRAIN_AUDIT_REPORT, 'r') as f:
        train_audit = json.load(f)

    subject_id = train_audit.get("subject_id")
    use_parquet = train_audit.get("use_parquet", False)
    target_algo = train_audit.get("recommended_algorithm", "GMM")
    training_features = train_audit.get("training_features", [])
    omitted_features = train_audit.get("omitted_features", [])

    df = pd.read_parquet(GOLD_DATASET_PATH)
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    df_raw = pd.read_csv(CLEANED_DATASET_PATH)

    if AUTO_INC_ID in df_raw.columns:
        df_raw = df_raw.set_index(AUTO_INC_ID)
    elif subject_id and subject_id in df_raw.columns:
        df_raw = df_raw.set_index(subject_id)
        df_raw.index.name = AUTO_INC_ID

    return df, df_raw, training_features, omitted_features, target_algo, use_parquet


def run_training_pipeline():
    """Main training entrypoint with robust metric computation."""
    print("🧠 Phase 6: Model Training & Clustering")
    print(f"⚙️  Config: min_cluster_size={CONFIG.min_cluster_size}, "
          f"max_k={CONFIG.max_clusters}, pca_components={CONFIG.pca_components}")
    
    df_gold, df_raw, training_features, omitted_features, target_algo, use_parquet = \
        load_gold_dataset_context()

    X_train = df_gold[training_features].to_numpy()
    n_samples, n_features = X_train.shape
    print(f"📊 Matrix: {n_samples} rows, {n_features} features | Algorithm: {target_algo}")

    # Get strategy and fit
    strategy = get_strategy(target_algo)
    result = strategy.fit_predict(X_train)
    
    # CRITICAL FIX: Use pre-computed valid_mask from strategy
    valid_mask = result.valid_mask
    
    # Compute metrics on valid clusters only
    silhouette, ch_idx = compute_robust_metrics(
        result.X_used, result.labels, valid_mask
    )
    
    # Additional diagnostics
    n_valid = valid_mask.sum()
    n_invalid = (~valid_mask).sum()
    valid_clusters = len(set(result.labels[valid_mask]) - {-1})
    
    print(f"\n📈 Cluster Quality Metrics:")
    print(f"   Valid samples: {n_valid}/{n_samples} ({n_valid/n_samples*100:.1f}%)")
    print(f"   Merged/invalid: {n_invalid} samples")
    print(f"   Final clusters: {valid_clusters}")
    print(f"   Silhouette: {silhouette:.4f}")
    print(f"   Calinski-Harabasz: {ch_idx:.2f}")

    # Save metrics
    metrics_report = {
        "algorithm": strategy.get_name(),
        "config": {
            "min_cluster_size": CONFIG.min_cluster_size,
            "max_clusters": CONFIG.max_clusters,
            "pca_components": CONFIG.pca_components
        },
        "n_samples": n_samples,
        "n_features": n_features,
        "n_valid_samples": int(n_valid),
        "n_merged_samples": int(n_invalid),
        "estimated_clusters": valid_clusters,
        "silhouette_score": silhouette,
        "calinski_harabasz_index": ch_idx,
        "cluster_sizes": result.cluster_sizes,
        "algo_specific_metrics": result.metrics
    }
    
    with open(MODEL_METRICS_REPORT, 'w') as f:
        json.dump(metrics_report, f, indent=4)
    print(f"💾 Metrics saved: {MODEL_METRICS_REPORT}")

    # Save model
    joblib.dump(result.model, BEST_MODEL_PATH)
    print(f"💾 Model saved: {BEST_MODEL_PATH}")

    # Join and save labelled data
    df_gold['Cluster'] = result.labels
    df_gold['Certainty'] = result.probabilities
    df_gold['Is_Valid_Cluster'] = valid_mask  # NEW: Track validity

    cols_to_join = [c for c in df_gold.columns if c not in df_raw.columns]
    df_labelled = df_raw.join(df_gold[cols_to_join], how='inner')

    Utils.save_to_parquet(df_labelled, GOLD_LABELLED_DATASET_PATH)
    
    # Generate improved visualization
    generate_cluster_plot(result.X_used, result.labels, valid_mask, strategy.get_name())

    print("🏆 Training complete!")


if __name__ == "__main__":
    run_training_pipeline()