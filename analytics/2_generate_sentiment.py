from enum import Enum
import json
import os
from pathlib import Path
import re
import sys
from typing import List, Optional

import numpy as np
import pandas as pd

# Add repo root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from constants import GOLD_MAPPED_DATASET_PATH, GOLD_MAPPED_DATASET_WITH_SENTIMENT_PATH, get_twitter_sentiment_model
from utils import Utils

from enum import Enum


class SentimentLabel(str, Enum):
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"

    @property
    def short_name(self) -> str:
        return {
            SentimentLabel.NEGATIVE: "neg",
            SentimentLabel.NEUTRAL: "neu",
            SentimentLabel.POSITIVE: "pos",
        }[self]


ID_TO_SENTIMENT = {
    0: SentimentLabel.NEGATIVE,
    1: SentimentLabel.NEUTRAL,
    2: SentimentLabel.POSITIVE,
}

RAW_LABEL_TO_SENTIMENT = {
    "LABEL_0": SentimentLabel.NEGATIVE,
    "LABEL_1": SentimentLabel.NEUTRAL,
    "LABEL_2": SentimentLabel.POSITIVE,
    "negative": SentimentLabel.NEGATIVE,
    "neutral": SentimentLabel.NEUTRAL,
    "positive": SentimentLabel.POSITIVE,
}

def resolve_sentiment(idx: int, label_map: dict | None = None) -> SentimentLabel | None:
    if idx in ID_TO_SENTIMENT:
        return ID_TO_SENTIMENT[idx]

    if label_map:
        raw = str(label_map.get(idx, "")).strip()
        if raw in RAW_LABEL_TO_SENTIMENT:
            return RAW_LABEL_TO_SENTIMENT[raw]
        if raw.upper() in RAW_LABEL_TO_SENTIMENT:
            return RAW_LABEL_TO_SENTIMENT[raw.upper()]

    return None


class TwitterSentimentAnalyzer:
    """
    ONNX Twitter sentiment analyzer for review text.
    """

    def __init__(self, model_dir: Optional[Path] = None):
        """Initialize with model directory."""
        self.tokenizer, self.session, self.label_map = get_twitter_sentiment_model(model_dir)
        self.input_names = [i.name for i in self.session.get_inputs()]
        print(f"📥 Model inputs: {self.input_names}")

    def _preprocess(self, text: str) -> str:
        """Clean text for Twitter sentiment model."""
        if pd.isna(text):
            return ""
        text = str(text)
        # Twitter-specific cleaning
        text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # URLs
        text = re.sub(r"@\w+", "", text)  # Mentions
        text = re.sub(r"#\w+", lambda m: m.group(0)[1:], text)  # Hashtags -> words
        text = " ".join(text.split())  # Normalize whitespace
        return text

    def predict(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Run sentiment prediction on texts.

        Returns:
            probabilities: Array of shape (n_samples, n_classes)
        """
        all_probs = []

        for i in range(0, len(texts), batch_size):
            batch = [self._preprocess(t) for t in texts[i : i + batch_size]]

            # Tokenize
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="np",
            )

            # Build inputs dynamically based on model requirements
            ort_inputs = {}
            if "input_ids" in self.input_names:
                ort_inputs["input_ids"] = encoded["input_ids"].astype(np.int64)
            if "attention_mask" in self.input_names:
                ort_inputs["attention_mask"] = encoded["attention_mask"].astype(np.int64)
            if "token_type_ids" in self.input_names and "token_type_ids" in encoded:
                ort_inputs["token_type_ids"] = encoded["token_type_ids"].astype(np.int64)

            # Run inference
            outputs = self.session.run(None, ort_inputs)
            logits = outputs[0]

            # Softmax to probabilities
            exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            all_probs.append(probs)

            if (i // batch_size + 1) % 10 == 0:
                print(f"  Processed {min(i + batch_size, len(texts))}/{len(texts)}")

        return np.vstack(all_probs)

    def add_sentiment_columns(
        self,
        df: pd.DataFrame,
        text_col: str,
        prefix: str = "twitter",
    ) -> pd.DataFrame:
        """
        Add sentiment columns to dataframe.

        Columns added:
        - {prefix}_sentiment_label: negative/neutral/positive
        - {prefix}_sentiment_score: confidence (max probability)
        """
        text_col = text_col.value if isinstance(text_col, Enum) else text_col
        df = df.copy()

        if text_col not in df.columns:
            raise ValueError(f"Column '{text_col}' not found. Available: {list(df.columns)}")

        print(f"\n🔍 Analyzing {len(df)} rows from '{text_col}'...")

        # Get predictions
        texts = df[text_col].tolist()
        probs = self.predict(texts)

        # Extract predictions
        pred_indices = probs.argmax(axis=1)
        pred_scores = probs.max(axis=1)

        labels = []
        for idx in pred_indices:
            sentiment = resolve_sentiment(int(idx), self.label_map)
            labels.append(
                sentiment.value if sentiment else str(self.label_map.get(int(idx), f"class_{idx}"))
            )

        df[f"{prefix}_sentiment_label"] = labels
        df[f"{prefix}_sentiment_score"] = pred_scores

        # Summary
        print(f"\n📊 Sentiment Distribution:")
        print(df[f"{prefix}_sentiment_label"].value_counts().to_string())
        print(f"\nAverage confidence: {pred_scores.mean():.4f}")

        return df


def run_twitter_sentiment_enrichment(df: pd.DataFrame, text_col: str, title_col: Optional[str]):
    """
    Main pipeline: Add Twitter sentiment to gold mapped dataset.
    """
    text_col = text_col.value if isinstance(text_col, Enum) else text_col
    title_col = title_col.value if isinstance(title_col, Enum) else title_col
    
    print("🐦 Twitter Sentiment Enrichment Pipeline")
    print("=" * 60)

    # Initialize analyzer
    analyzer = TwitterSentimentAnalyzer()

    # Add sentiment for configured text column
    if text_col in df.columns:
        df = analyzer.add_sentiment_columns(df, text_col=text_col, prefix="twitter")
    else:
        print(f"⚠️  '{text_col}' not found — searching for alternatives...")
        text_cols = [c for c in df.columns if "text" in c.lower() and "review" in c.lower()]
        if text_cols:
            print(f"   Found: {text_cols[0]}")
            df = analyzer.add_sentiment_columns(df, text_col=text_cols[0], prefix="twitter")
        else:
            raise ValueError("No suitable text column found")

    # Optional: Analyze titles too
    if title_col and title_col in df.columns:
        print("\n🔍 Also analyzing review titles...")
        df = analyzer.add_sentiment_columns(df, text_col=title_col, prefix="twitter_title")

    # Save enriched dataset
    Utils.save_to_parquet(df, GOLD_MAPPED_DATASET_WITH_SENTIMENT_PATH)
    print(f"\n💾 Saved: {GOLD_MAPPED_DATASET_WITH_SENTIMENT_PATH}")

    # Save summary
    summary = {
        "n_rows": len(df),
        "model": "twitter_sentiment_onnx",
        "text_column": text_col,
        "sentiment_columns": [c for c in df.columns if "twitter" in c],
        "distribution": df["twitter_sentiment_label"].value_counts().to_dict(),
        "avg_confidence": float(df["twitter_sentiment_score"].mean()),
    }

    summary_path = GOLD_MAPPED_DATASET_WITH_SENTIMENT_PATH.replace(".parquet", "_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"💾 Summary: {summary_path}")

    print("\n✅ Complete!")
    return df


if __name__ == "__main__":
    class ReviewColumn(str, Enum):
        TEXT = "reviews.text"
        TITLE = "reviews.title"

    # Load gold mapped dataset (has Cluster from training)
    df = pd.read_parquet(GOLD_MAPPED_DATASET_PATH)
    print(f"📂 Loaded data. Shape: {df.shape}")
    
    run_twitter_sentiment_enrichment(
        df,
        ReviewColumn.TEXT, 
        ReviewColumn.TITLE
    )