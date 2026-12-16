import pandas as pd
import numpy as np
import json
import os
import sys
import joblib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional

from sklearn.cluster import KMeans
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
# --- ALGORITHM STRATEGY INTERFACE ---
# ==============================================================================

@dataclass
class ClusterResult:
    """Unified result container for all clustering algorithms."""
    model: Any                    # Fitted model object
    labels: np.ndarray           # Cluster labels
    probabilities: np.ndarray    # Confidence scores (soft assignment or distance-based)
    metrics: Dict[str, Any]      # Algorithm-specific metrics
    X_used: np.ndarray          # Feature matrix actually used for clustering


class ClusterStrategy(ABC):
    """Abstract base for clustering algorithms."""
    
    @abstractmethod
    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        """Fit model and return unified result."""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        pass

# ==============================================================================
# --- DBSCAN IMPLEMENTATION ---
# ==============================================================================

from sklearn.cluster import DBSCAN

class DBSCANStrategy(ClusterStrategy):
    def __init__(self, eps: float = 0.5, min_samples: int = 5):
        self.eps = eps
        self.min_samples = min_samples
    
    def get_name(self) -> str:
        return "DBSCAN"
    
    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        model = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        labels = model.fit_predict(X)
        
        # DBSCAN doesn't provide probabilities — use distance-based proxy
        n_clusters = len(set(labels) - {-1})
        probs = np.ones(len(X))
        probs[labels == -1] = 0.0  # Noise points get 0 confidence
        
        return ClusterResult(
            model=model,
            labels=labels,
            probabilities=probs,
            metrics={
                "n_clusters": n_clusters,
                "n_noise": int((labels == -1).sum()),
                "noise_ratio": float((labels == -1).mean())
            },
            X_used=X
        )


# ==============================================================================
# --- GMM IMPLEMENTATION ---
# ==============================================================================

class GMMStrategy(ClusterStrategy):
    """Gaussian Mixture Model with PCA + BIC elbow optimization."""
    
    def __init__(self, pca_components: int = 4, max_k: int = 15, min_k: int = 2):
        self.pca_components = pca_components
        self.max_k = max_k
        self.min_k = min_k
        self.pca = None
        self.best_k = None
    
    def get_name(self) -> str:
        return "GMM"
    
    def _find_optimal_k(self, X: np.ndarray) -> Tuple[int, np.ndarray]:
        """BIC elbow method with PCA preprocessing."""
        self.pca = PCA(n_components=self.pca_components, random_state=42)
        X_pca = self.pca.fit_transform(X)
        
        print(f"🌀 PCA: {self.pca_components} components explain "
              f"{self.pca.explained_variance_ratio_.sum()*100:.2f}% variance")
        
        k_range = list(range(self.min_k, min(self.max_k, len(X)) + 1))
        bics = []
        
        for k in k_range:
            gmm = GaussianMixture(
                n_components=k, covariance_type='diag',
                random_state=42, reg_covar=1e-5
            )
            gmm.fit(X_pca)
            bics.append(gmm.bic(X_pca))
        
        # Elbow detection via distance from line
        bics = np.array(bics)
        coords = np.vstack((k_range, bics)).T
        first, last = coords[0], coords[-1]
        line_vec = last - first
        line_vec_norm = line_vec / np.sqrt(np.sum(line_vec**2))
        vec_from_first = coords - first
        scalar_product = np.sum(vec_from_first * line_vec_norm, axis=1)
        vec_to_line = vec_from_first - np.outer(scalar_product, line_vec_norm)
        distances = np.sqrt(np.sum(vec_to_line**2, axis=1))
        
        self.best_k = k_range[np.argmax(distances)]
        print(f"💡 GMM optimal K (BIC elbow): {self.best_k}")
        
        return X_pca
    
    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        X_used = self._find_optimal_k(X)
        
        model = GaussianMixture(
            n_components=self.best_k, covariance_type='diag',
            random_state=42, reg_covar=1e-5
        )
        labels = model.fit_predict(X_used)
        probs = model.predict_proba(X_used).max(axis=1)
        
        return ClusterResult(
            model=model,
            labels=labels,
            probabilities=probs,
            metrics={
                "minimized_bic_score": float(model.bic(X_used)),
                "converged": bool(model.converged_),
                "best_k": self.best_k,
                "pca_variance_explained": float(self.pca.explained_variance_ratio_.sum())
            },
            X_used=X_used
        )


# ==============================================================================
# --- KMEANS IMPLEMENTATION ---
# ==============================================================================

class KMeansStrategy(ClusterStrategy):
    """KMeans with proper elbow optimization and distance-based confidence."""
    
    def __init__(self, max_k: int = 20, min_k: int = 2):
        self.max_k = max_k
        self.min_k = min_k
        self.best_k = None
    
    def get_name(self) -> str:
        return "KMeans"
    
    def _find_optimal_k(self, X: np.ndarray) -> int:
        """Elbow method on inertia."""
        k_range = range(self.min_k, min(self.max_k, len(X)) + 1)
        inertias = []
        
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(X)
            inertias.append(km.inertia_)
        
        # Simple elbow: max curvature
        k_range = list(k_range)
        inertias = np.array(inertias)
        
        # Normalize for scale invariance
        norm_inertias = (inertias - inertias.min()) / (inertias.max() - inertias.min() + 1e-10)
        
        # Find max second derivative (curvature)
        if len(k_range) > 2:
            curvature = np.abs(np.diff(norm_inertias, 2))
            self.best_k = k_range[np.argmax(curvature) + 1] if len(curvature) > 0 else k_range[0]
        else:
            self.best_k = k_range[0]
        
        print(f"💡 KMeans optimal K (elbow): {self.best_k}")
        return self.best_k
    
    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        self.best_k = self._find_optimal_k(X)
        
        model = KMeans(n_clusters=self.best_k, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        
        # Distance-based confidence: closer to centroid = higher confidence
        distances = model.transform(X)
        min_distances = distances.min(axis=1)
        # Convert to similarity score (inverse distance, normalized)
        probs = 1 / (1 + min_distances)
        probs = probs / probs.max()  # Normalize to [0, 1]
        
        return ClusterResult(
            model=model,
            labels=labels,
            probabilities=probs,
            metrics={
                "final_inertia": float(model.inertia_),
                "best_k": self.best_k
            },
            X_used=X
        )


# ==============================================================================
# --- HDBSCAN IMPLEMENTATION ---
# ==============================================================================

class HDBSCANStrategy(ClusterStrategy):
    """HDBSCAN for density-based clustering with noise detection."""
    
    def __init__(self, min_cluster_size: int = 5, min_samples: Optional[int] = None):
        self.min_cluster_size = min_cluster_size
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
        
        # HDBSCAN membership probabilities (0 for noise points)
        probs = model.probabilities_
        
        # Handle case where all points are noise
        n_clusters = len(set(labels) - {-1})
        if n_clusters == 0:
            print("⚠️  HDBSCAN found no clusters — all points labeled as noise")
            probs = np.zeros(len(X))
        
        return ClusterResult(
            model=model,
            labels=labels,
            probabilities=probs,
            metrics={
                "n_clusters": n_clusters,
                "n_noise": int((labels == -1).sum()),
                "noise_ratio": float((labels == -1).mean())
            },
            X_used=X
        )


# ==============================================================================
# --- HYBRID GMM + HDBSCAN (Your Requested Logic) ---
# ==============================================================================

class HybridGMMHDBSCANStrategy(ClusterStrategy):
    """
    Two-stage clustering:
    1. GMM for soft assignment and outlier detection
    2. HDBSCAN on high-confidence core points
    3. Map low-confidence points to nearest GMM cluster
    """
    
    def __init__(self, 
                 confidence_threshold: float = 0.6,
                 gmm_max_k: int = 15,
                 hdbscan_min_cluster_size: int = 5):
        self.confidence_threshold = confidence_threshold
        self.gmm_max_k = gmm_max_k
        self.hdbscan_min_cluster_size = hdbscan_min_cluster_size
        self.gmm_strategy = GMMStrategy(max_k=gmm_max_k)
    
    def get_name(self) -> str:
        return "Hybrid_GMM_HDBSCAN"
    
    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        print("🔀 Stage 1: GMM soft assignment...")
        gmm_result = self.gmm_strategy.fit_predict(X)
        
        # Identify high-confidence core points
        high_conf_mask = gmm_result.probabilities >= self.confidence_threshold
        n_core = high_conf_mask.sum()
        n_total = len(X)
        
        print(f"📊 Confidence filter: {n_core}/{n_total} points "
              f"({n_core/n_total*100:.1f}%) above threshold {self.confidence_threshold}")
        
        if n_core < self.hdbscan_min_cluster_size * 2:
            print("⚠️  Too few high-confidence points — falling back to pure GMM")
            return gmm_result
        
        print("🔀 Stage 2: HDBSCAN on core points...")
        hdbscan_strategy = HDBSCANStrategy(min_cluster_size=self.hdbscan_min_cluster_size)
        hdbscan_core = hdbscan_strategy.fit_predict(gmm_result.X_used[high_conf_mask])
        
        # Map HDBSCAN clusters back to full dataset
        final_labels = np.full(n_total, -1)
        final_probs = np.zeros(n_total)
        
        # Copy HDBSCAN labels for core points
        core_indices = np.where(high_conf_mask)[0]
        final_labels[core_indices] = hdbscan_core.labels
        final_probs[core_indices] = hdbscan_core.probabilities
        
        # Map low-confidence points to nearest GMM cluster
        print("🔀 Stage 3: Mapping low-confidence points...")
        low_conf_indices = np.where(~high_conf_mask)[0]
        
        if len(low_conf_indices) > 0:
            # Use GMM's predict for low-confidence points
            gmm_model = gmm_result.model
            low_conf_labels = gmm_model.predict(gmm_result.X_used[low_conf_indices])
            low_conf_probs = gmm_result.probabilities[low_conf_indices]
            
            final_labels[low_conf_indices] = low_conf_labels
            final_probs[low_conf_indices] = low_conf_probs * 0.5  # Discount for uncertain assignment
        
        # Relabel to consecutive integers (HDBSCAN may have non-consecutive labels)
        unique_labels = sorted(set(final_labels) - {-1})
        label_map = {old: new for new, old in enumerate(unique_labels)}
        final_labels = np.array([label_map.get(l, -1) for l in final_labels])
        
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
            X_used=gmm_result.X_used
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
    """Factory function to get algorithm strategy."""
    if algo_name not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown algorithm: {algo_name}. "
                         f"Available: {list(ALGORITHM_REGISTRY.keys())}")
    
    strategy_class = ALGORITHM_REGISTRY[algo_name]
    return strategy_class(**kwargs)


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


def generate_cluster_plot(X, labels, algo_name):
    """Generate 2D PCA visualization."""
    pca = PCA(n_components=2)
    components = pca.fit_transform(X)

    pca_df = pd.DataFrame(data=components, columns=['PC1', 'PC2'])
    pca_df['Cluster'] = labels.astype(str)  # Convert to string for categorical hue

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='PC1', y='PC2', hue='Cluster', palette='tab10',
                    data=pca_df, s=80, alpha=0.6)
    plt.title(f'Cluster Distribution ({algo_name})', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(CLUSTERING_IMAGE_PATH)
    plt.close()
    print(f"🎨 Visualization saved.")


def run_training_pipeline():
    """Main training entrypoint."""
    print("🧠 Phase 6: Model Training & Clustering")
    
    df_gold, df_raw, training_features, omitted_features, target_algo, use_parquet = \
        load_gold_dataset_context()

    X_train = df_gold[training_features].to_numpy()
    n_samples, n_features = X_train.shape
    print(f"📊 Matrix: {n_samples} rows, {n_features} features | Algorithm: {target_algo}")

    # Get strategy from registry
    strategy = get_strategy(target_algo)
    result = strategy.fit_predict(X_train)

    # Calculate generic metrics
    valid_mask = result.labels != -1
    unique_labels = set(result.labels) - {-1}

    if len(unique_labels) > 1:
        silhouette = float(silhouette_score(result.X_used[valid_mask],
                                            result.labels[valid_mask]))
        ch_idx = float(calinski_harabasz_score(result.X_used[valid_mask],
                                               result.labels[valid_mask]))
    else:
        silhouette, ch_idx = -1.0, -1.0

    # Save metrics
    metrics_report = {
        "algorithm": strategy.get_name(),
        "n_samples": n_samples,
        "n_features": n_features,
        "estimated_clusters": len(unique_labels),
        "silhouette_score": silhouette,
        "calinski_harabasz_index": ch_idx,
        "algo_specific_metrics": result.metrics
    }
    with open(MODEL_METRICS_REPORT, 'w') as f:
        json.dump(metrics_report, f, indent=4)

    # Save model
    joblib.dump(result.model, BEST_MODEL_PATH)
    print(f"💾 Model saved: {BEST_MODEL_PATH}")

    # Join and save labelled data
    df_gold['Cluster'] = result.labels
    df_gold['Certainty'] = result.probabilities

    cols_to_join = [c for c in df_gold.columns if c not in df_raw.columns]
    df_labelled = df_raw.join(df_gold[cols_to_join], how='inner')

    Utils.save_to_parquet(df_labelled, GOLD_LABELLED_DATASET_PATH)
    generate_cluster_plot(result.X_used, result.labels, strategy.get_name())

    print("🏆 Training complete!")


if __name__ == "__main__":
    run_training_pipeline()