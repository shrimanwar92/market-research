import argparse
import json
import logging
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from constants import (
    GOLD_LABELLED_DATASET_PATH,
    MODEL_ID,
    UNIVERSAL_PERSONAS_PATH,
    get_bedrock_client,
)
from utils import Utils

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class BrandTrendAggregator:
    """Deterministic brand/trend rollup + optional Bedrock universe persona synthesis."""

    def __init__(
        self,
        cluster_col: str = "Cluster",
        asin_col: str = "asins",
        brand_col: str = "brand",
        date_col: str = "reviews.date",
        rating_col: str = "reviews.rating",
        sentiment_col: str = "Feature_Sentiment_Score",
        review_col: str = "reviews.text",
        share_shift_threshold: float = 10.0,
        sentiment_drop_threshold: float = -0.15,
        min_confidence_rows: int = 5,
    ):
        self.cluster_col = cluster_col
        self.asin_col = asin_col
        self.brand_col = brand_col
        self.date_col = date_col
        self.rating_col = rating_col
        self.sentiment_col = sentiment_col
        self.review_col = review_col
        self.share_shift_threshold = share_shift_threshold
        self.sentiment_drop_threshold = sentiment_drop_threshold
        self.min_confidence_rows = min_confidence_rows

    # ------------------------------------------------------------------
    # Math helpers (mirrors your existing momentum/acceleration logic)
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_momentum(velocities: List[Optional[float]], window: int = 3) -> List[Optional[float]]:
        scores: List[Optional[float]] = []
        for i in range(len(velocities)):
            if i < window - 1:
                scores.append(None)
                continue
            recent = [v for v in velocities[i - window + 1 : i + 1] if v is not None]
            if len(recent) < 2:
                scores.append(None)
                continue
            avg_vel = statistics.mean(recent)
            signs = {1 if v > 0 else -1 for v in recent if v != 0}
            bonus = 1.5 if len(signs) <= 1 else 0.7
            scores.append(round(avg_vel * bonus, 4))
        return scores

    @staticmethod
    def _difference(values: List[Optional[float]]) -> List[Optional[float]]:
        out: List[Optional[float]] = [None]
        for i in range(1, len(values)):
            curr, prev = values[i], values[i - 1]
            out.append(round(curr - prev, 4) if curr is not None and prev is not None else None)
        return out

    def _enrich_timeline(self, timeline: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not timeline:
            return timeline
        timeline = sorted(timeline, key=lambda x: x["period"])

        mom_rev = [p.get("mom_review_change_pct") for p in timeline]
        mom_rat = [p.get("mom_rating_change") for p in timeline]
        mom_sen = [p.get("mom_sentiment_change") for p in timeline]

        mom_v = self._compute_momentum(mom_rev)
        mom_r = self._compute_momentum(mom_rat)
        mom_s = self._compute_momentum(mom_sen)

        acc_v = self._difference(mom_v)
        acc_r = self._difference(mom_r)
        acc_s = self._difference(mom_s)

        for i, row in enumerate(timeline):
            s_mom = mom_s[i]
            health = "unknown" if s_mom is None else ("green" if s_mom >= 0.05 else "red" if s_mom <= -0.05 else "yellow")
            row.update({
                "momentum_volume": mom_v[i],
                "momentum_rating": mom_r[i],
                "momentum_sentiment": s_mom,
                "accel_review_pct": acc_v[i],
                "accel_rating": acc_r[i],
                "accel_sentiment": acc_s[i],
                "sentiment_health": health,
            })
        return timeline

    # ------------------------------------------------------------------
    # Stage 1: Deterministic ASIN & Brand Trends
    # ------------------------------------------------------------------

    def build_trends(self, df: pd.DataFrame, profile_data: Dict[str, Any]) -> Dict[str, Any]:
        work = df.copy()
        if self.date_col not in work.columns:
            raise ValueError(f"Missing date column '{self.date_col}'")

        work[self.date_col] = pd.to_datetime(work[self.date_col], errors="coerce")
        work = work.dropna(subset=[self.date_col, self.cluster_col]).copy()
        work["_period"] = work[self.date_col].dt.to_period("M").astype(str)
        work["_cluster_str"] = work[self.cluster_col].apply(lambda c: str(int(c)) if str(c).isdigit() else str(c))

        asin_col = self.asin_col if self.asin_col in work.columns else None
        brand_col = self.brand_col if self.brand_col in work.columns else None

        asin_trends: Dict[str, Any] = {}
        if asin_col:
            for aid, adf in work.groupby(asin_col, dropna=False):
                timeline: List[Dict[str, Any]] = []
                periods = sorted(adf["_period"].unique())
                prev_counts: Dict[str, int] = {}
                prev_total = 0
                prev_rating: Optional[float] = None
                prev_sentiment: Optional[float] = None

                for period in periods:
                    mdf = adf[adf["_period"] == period]
                    total = int(len(mdf))
                    avg_rating = round(float(mdf[self.rating_col].mean()), 3) if self.rating_col in mdf else None
                    avg_sentiment = round(float(mdf[self.sentiment_col].mean()), 3) if self.sentiment_col in mdf else None

                    counts = mdf["_cluster_str"].value_counts().to_dict()
                    cluster_mix: Dict[str, Any] = {}
                    anomalies: List[Dict[str, Any]] = []

                    for cid, cnt in sorted(counts.items()):
                        share = round((cnt / total) * 100, 2) if total else 0.0
                        prev_share = round((prev_counts.get(cid, 0) / prev_total) * 100, 2) if prev_total else None
                        share_delta = round(share - prev_share, 2) if prev_share is not None else None

                        cdf = mdf[mdf["_cluster_str"] == cid]
                        c_sent = float(cdf[self.sentiment_col].mean()) if self.sentiment_col in cdf else None
                        exemplars = (
                            cdf[self.review_col].dropna().astype(str).str.strip().head(3).tolist()
                            if self.review_col in cdf else []
                        )

                        cluster_mix[cid] = {
                            "count": int(cnt),
                            "share_pct": share,
                            "share_delta_pct": share_delta,
                            "avg_sentiment": round(c_sent, 3) if c_sent is not None else None,
                            "low_confidence": cnt < self.min_confidence_rows,
                        }

                        if share_delta is not None and abs(share_delta) >= self.share_shift_threshold:
                            anomalies.append({
                                "cluster_id": cid,
                                "reason": "cluster_share_shift",
                                "share_delta_pct": share_delta,
                                "exemplars": exemplars,
                            })
                        if prev_sentiment is not None and c_sent is not None:
                            s_delta = c_sent - prev_sentiment
                            if s_delta <= self.sentiment_drop_threshold:
                                anomalies.append({
                                    "cluster_id": cid,
                                    "reason": "sentiment_drop",
                                    "sentiment_delta": round(s_delta, 3),
                                    "exemplars": exemplars,
                                })

                    entry: Dict[str, Any] = {
                        "period": period,
                        "reviews": total,
                        "average_rating": avg_rating,
                        "average_sentiment": avg_sentiment,
                        "mom_review_change_pct": round((total - prev_total) / prev_total * 100, 2) if prev_total else None,
                        "mom_rating_change": round(avg_rating - prev_rating, 3) if (avg_rating is not None and prev_rating is not None) else None,
                        "mom_sentiment_change": round(avg_sentiment - prev_sentiment, 3) if (avg_sentiment is not None and prev_sentiment is not None) else None,
                        "cluster_mix": cluster_mix,
                        "anomalies": anomalies,
                    }
                    timeline.append(entry)
                    prev_counts, prev_total = counts, total
                    prev_rating, prev_sentiment = avg_rating, avg_sentiment

                asin_trends[str(aid)] = {
                    "total_reviews": int(len(adf)),
                    "brands": sorted(adf[brand_col].dropna().astype(str).unique().tolist()) if brand_col else [],
                    "timeline": self._enrich_timeline(timeline),
                }

        brand_rollups: Dict[str, Any] = {}
        if brand_col:
            total_catalog = len(work)
            for bname, bdf in work.groupby(brand_col, dropna=False):
                b_total = int(len(bdf))
                dist = {}
                for cid, cdf in bdf.groupby("_cluster_str"):
                    dist[cid] = {
                        "reviews": int(len(cdf)),
                        "share_of_brand_pct": round(len(cdf) / b_total * 100, 2) if b_total else 0.0,
                        "avg_rating": round(float(cdf[self.rating_col].mean()), 3) if self.rating_col in cdf else None,
                        "avg_sentiment": round(float(cdf[self.sentiment_col].mean()), 3) if self.sentiment_col in cdf else None,
                    }
                brand_rollups[str(bname)] = {
                    "total_reviews": b_total,
                    "share_of_catalog_pct": round(b_total / total_catalog * 100, 2) if total_catalog else 0.0,
                    "avg_rating": round(float(bdf[self.rating_col].mean()), 3) if self.rating_col in bdf else None,
                    "avg_sentiment": round(float(bdf[self.sentiment_col].mean()), 3) if self.sentiment_col in bdf else None,
                    "cluster_distribution": dist,
                }

        return {
            "metadata": {
                "n_rows": int(len(work)),
                "n_asins": len(asin_trends),
                "n_brands": len(brand_rollups),
                "training_metrics": profile_data.get("metadata", {}).get("training_metrics", {}),
            },
            "brand_rollups": brand_rollups,
            "asin_trends": asin_trends,
        }

    # ------------------------------------------------------------------
    # Stage 2: Universe Personas (safe init + optional Bedrock synthesis)
    # ------------------------------------------------------------------

    def build_universe_personas(
        self,
        profile_data: Dict[str, Any],
        trends_data: Dict[str, Any],
        use_llm: bool = False,
    ) -> Dict[str, Any]:
        global_profiles = profile_data.get("cluster_profiles", {})
        brand_rollups = trends_data.get("brand_rollups", {})

        universe: Dict[str, Any] = {}
        for cid, gprof in global_profiles.items():
            brand_dist: Dict[str, Any] = {}
            for bname, binfo in brand_rollups.items():
                cinfo = binfo.get("cluster_distribution", {}).get(cid)
                if cinfo:
                    brand_dist[bname] = {
                        "reviews": cinfo["reviews"],
                        "share_of_brand_pct": cinfo["share_of_brand_pct"],
                        "avg_rating": cinfo["avg_rating"],
                        "avg_sentiment": cinfo["avg_sentiment"],
                    }
            universe[str(cid)] = {
                "size": gprof.get("size"),
                "pct": gprof.get("pct"),
                "keywords": gprof.get("keywords", []),
                "over_indexed": gprof.get("over_indexed", {}),
                "under_indexed": gprof.get("under_indexed", {}),
                "brand_distribution": brand_dist,
            }

        if not use_llm:
            return universe

        client = get_bedrock_client()
        system_prompt = [{
            "text": (
                "You are a Consumer Insights Analyst. Synthesize each global cluster_id from its "
                "keywords, index scores, and brand_distribution into a concise persona_name (2-5 words) "
                "and description (1-2 sentences). Do not invent metrics not present in the input."
            )
        }]
        tool_config = {
            "tools": [{
                "toolSpec": {
                    "name": "save_persona_analysis",
                    "description": "Returns synthesized persona analysis for each cluster ID.",
                    "inputSchema": {
                        "json": {
                            "type": "object",
                            "properties": {
                                "analysis": {
                                    "type": "object",
                                    "additionalProperties": {
                                        "type": "object",
                                        "properties": {
                                            "persona_name": {"type": "string"},
                                            "description": {"type": "string"},
                                        },
                                        "required": ["persona_name", "description"],
                                    },
                                }
                            },
                            "required": ["analysis"],
                        }
                    },
                }
            }],
            "toolChoice": {"tool": {"name": "save_persona_analysis"}},
        }

        try:
            resp = client.converse(
                modelId=MODEL_ID,
                system=system_prompt,
                messages=[{"role": "user", "content": [{"text": json.dumps({"universe_personas": universe}, ensure_ascii=False)}]}],
                toolConfig=tool_config,
                inferenceConfig={"temperature": 0.0, "maxTokens": 4096},
            )
            for block in resp.get("output", {}).get("message", {}).get("content", []):
                if "toolUse" in block and block["toolUse"].get("name") == "save_persona_analysis":
                    analysis = block["toolUse"].get("input", {}).get("analysis", {})
                    for k, v in analysis.items():
                        universe.setdefault(str(k), {}).update(v)
                    break
        except Exception as exc:
            logging.error(f"Bedrock universe persona synthesis failed: {exc}")

        return universe


def main():
    parser = argparse.ArgumentParser(description="Deterministic brand trends & universe personas.")
    parser.add_argument("--profiles", type=str, default="cluster_profiles.json")
    parser.add_argument("--dataset", type=str, default=str(GOLD_LABELLED_DATASET_PATH))
    parser.add_argument("--trends-out", type=str, default="brand_trends.json")
    parser.add_argument("--personas-out", type=str, default=str(UNIVERSAL_PERSONAS_PATH))
    parser.add_argument("--use-llm", action="store_true")
    args = parser.parse_args()

    with open(args.profiles, "r", encoding="utf-8") as f:
        profile_data = json.load(f)

    df = Utils.read_data(args.dataset)
    agg = BrandTrendAggregator(asin_col=profile_data.get("metadata", {}).get("asin_col") or "asins")

    trends = agg.build_trends(df, profile_data)
    with open(args.trends_out, "w", encoding="utf-8") as f:
        json.dump(trends, f, indent=2, ensure_ascii=False)
    logging.info(f"Wrote {args.trends_out}")

    personas = agg.build_universe_personas(profile_data, trends, use_llm=args.use_llm)
    Path(args.personas_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.personas_out, "w", encoding="utf-8") as f:
        json.dump(personas, f, indent=2, ensure_ascii=False)
    logging.info(f"Wrote {args.personas_out}")


if __name__ == "__main__":
    main()