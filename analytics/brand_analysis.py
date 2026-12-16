import argparse
from datetime import datetime
import glob
import json
import logging
import os
from pathlib import Path
import statistics
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from analytics.pipelines.amazon import AmazonReportGenerator
from analytics.pipelines.orchestrator import Orchestrator
from constants import (
    GOLD_MAPPED_DATASET_PATH,
    MODEL_ID,
    PRODUCT_REPORTS_PATH,
    get_bedrock_client,
)
from utils import Utils

MAX_WORKERS = 1
INVALID_VALUES = {"", "<UNKNOWN>", "UNKNOWN", "NONE", "N/A", "NA", "NULL", "NIL"}
RATING_NEUTRAL_THRESHOLD = 0.02
SENTIMENT_NEUTRAL_THRESHOLD = 0.02
MIN_REVIEWS = 100

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class BrandAnalysis:

    def __init__(self, max_workers: int = MAX_WORKERS):
        self.max_workers = max_workers
        self.bedrock_client = get_bedrock_client()

    @staticmethod
    def _safe_float(value) -> float | None:
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _compute_momentum(velocities: list[float | None], window: int = 3) -> list[float | None]:
        scores = []
        for i in range(len(velocities)):
            if i < window - 1:
                scores.append(None)
                continue
            recent_vel = [v for v in velocities[i - window + 1 : i + 1] if v is not None]
            if len(recent_vel) < 2:
                scores.append(None)
                continue

            avg_vel = statistics.mean(recent_vel)
            non_zero_signs = [1 if v > 0 else -1 for v in recent_vel if v != 0]
            bonus = 1.5 if len(set(non_zero_signs)) <= 1 else 0.7
            scores.append(round(avg_vel * bonus, 4))
        return scores

    @staticmethod
    def _difference(values: list[float | None]) -> list[float | None]:
        res = [None]
        for i in range(1, len(values)):
            curr, prev = values[i], values[i - 1]
            res.append(round(curr - prev, 4) if curr is not None and prev is not None else None)
        return res

    def _enrich_timeline(self, timeline: list[dict]) -> list[dict]:
        if not timeline:
            return timeline

        timeline = sorted(timeline, key=lambda x: x.get("period", ""))

        mom_review = [self._safe_float(p.get("mom_review_change_pct")) for p in timeline]
        mom_rating = [self._safe_float(p.get("mom_rating_change")) for p in timeline]
        mom_sentiment = [self._safe_float(p.get("mom_sentiment_change")) for p in timeline]

        momentum_volume = self._compute_momentum(mom_review, window=3)
        momentum_rating = self._compute_momentum(mom_rating, window=3)
        momentum_sentiment = self._compute_momentum(mom_sentiment, window=3)

        accel_review = self._difference(momentum_volume)
        accel_rating = self._difference(momentum_rating)
        accel_sentiment = self._difference(momentum_sentiment)

        for i, period in enumerate(timeline):
            period.update({
                "accel_review_pct": accel_review[i],
                "accel_rating": accel_rating[i],
                "accel_sentiment": accel_sentiment[i],
                "momentum_volume": momentum_volume[i],
                "momentum_rating": momentum_rating[i],
                "momentum_sentiment": momentum_sentiment[i],
            })

            s_mom = momentum_sentiment[i]
            if s_mom is None:
                period["sentiment_health"] = "unknown"
            elif s_mom >= 0.05:
                period["sentiment_health"] = "green"
            elif s_mom <= -0.05:
                period["sentiment_health"] = "red"
            else:
                period["sentiment_health"] = "yellow"

        return timeline

    def generate_product_cluster_profiles(self, timeline: list) -> dict:
        cluster_reviews_map = {}
        for month in timeline:
            rep_reviews = month.get("representative_reviews", {})
            if isinstance(rep_reviews, dict):
                for cid, reviews in rep_reviews.items():
                    if isinstance(reviews, list):
                        valid_revs = [str(r).strip() for r in reviews if r and str(r).strip()]
                        cluster_reviews_map.setdefault(str(cid), []).extend(valid_revs)

        cluster_profiles = {}
        tool_config = {
            "tools": [{
                "toolSpec": {
                    "name": "profile_cluster",
                    "description": "Generates descriptive name and summary.",
                    "inputSchema": {
                        "json": {
                            "type": "object",
                            "properties": {
                                "cluster_name": {"type": "string", "description": "Concise 2-4 word name."},
                                "cluster_summary": {"type": "string", "description": "1-2 sentence summary."}
                            },
                            "required": ["cluster_name", "cluster_summary"]
                        }
                    }
                }
            }],
            "toolChoice": {"tool": {"name": "profile_cluster"}}
        }

        for cluster_id, reviews in cluster_reviews_map.items():
            unique_reviews = list(dict.fromkeys(reviews))[:30]
            payload = {"cluster_id": cluster_id, "review_count": len(unique_reviews), "reviews": unique_reviews}

            try:
                response = self.bedrock_client.converse(
                    modelId=MODEL_ID,
                    system=[{"text": "You are a Senior Consumer Research Analyst. Analyze customer reviews and generate a concise cluster_name (2-4 words) and cluster_summary (1-2 sentences). Use evidence strictly from reviews."}],
                    messages=[{"role": "user", "content": [{"text": json.dumps(payload, ensure_ascii=False)}]}],
                    toolConfig=tool_config,
                    inferenceConfig={"temperature": 0.0, "maxTokens": 512}
                )
                for block in response.get("output", {}).get("message", {}).get("content", []):
                    if "toolUse" in block and block["toolUse"].get("name") == "profile_cluster":
                        cluster_profiles[cluster_id] = block["toolUse"].get("input", {})
                        break
            except Exception as exc:
                logging.error(f"Error profiling cluster {cluster_id}: {exc}")

        return cluster_profiles

    def analyze_month(self, month: dict) -> dict:
        period = month.get("period", "Unknown")
        rating_change = self._safe_float(month.get("mom_rating_change"))
        sentiment_change = self._safe_float(month.get("mom_sentiment_change"))
        rep_reviews = month.get("representative_reviews", {})

        reviews = []
        if isinstance(rep_reviews, dict):
            for cid, r_list in rep_reviews.items():
                if isinstance(r_list, list):
                    for r in r_list:
                        if r and str(r).strip():
                            reviews.append({"cluster_id": str(cid), "review": str(r).strip()})

        # Direction determination
        if rating_change is None and sentiment_change is None:
            direction = "baseline"
        else:
            r_neg = rating_change is not None and rating_change < -RATING_NEUTRAL_THRESHOLD
            s_neg = sentiment_change is not None and sentiment_change < -SENTIMENT_NEUTRAL_THRESHOLD
            r_pos = rating_change is not None and rating_change > RATING_NEUTRAL_THRESHOLD
            s_pos = sentiment_change is not None and sentiment_change > SENTIMENT_NEUTRAL_THRESHOLD

            if (r_neg or s_neg) and not (r_pos or s_pos):
                direction = "negative"
            elif (r_pos or s_pos) and not (r_neg or s_neg):
                direction = "positive"
            elif (r_pos and s_neg) or (r_neg and s_pos):
                combined = (rating_change or 0.0) + (sentiment_change or 0.0)
                direction = "positive" if combined > 0 else ("negative" if combined < 0 else "neutral")
            else:
                direction = "neutral"

        if not reviews:
            return {
                "performance_direction": direction,
                "performance_drivers": [{
                    "type": direction if direction != "baseline" else "neutral",
                    "keywords": ["insufficient feedback"],
                    "reason": "Not enough representative customer feedback available.",
                    "evidence": "No representative reviews were available for this month."
                }]
            }

        instructions = {
            "baseline": ("This is the baseline month. Return both positive AND negative drivers.", ["positive", "negative"]),
            "positive": ("Identify ONLY positive drivers for this improved month.", ["positive"]),
            "negative": ("Identify ONLY negative drivers causing deterioration.", ["negative"]),
            "neutral": ("Identify ONLY neutral/stable drivers for this stable month.", ["neutral"])
        }
        driver_instruction, allowed_types = instructions[direction]

        system_prompt = f"""You are an expert Consumer Insights Analyst.
PERFORMANCE DIRECTION: {direction}
{driver_instruction}

RULES:
1. Use ONLY supplied reviews.
2. Keywords must come from customer feedback.
3. Allowed driver types: {allowed_types}"""

        payload = {
            "period": period,
            "rating": month.get("average_rating"),
            "sentiment": month.get("average_sentiment"),
            "mom_rating_change": rating_change,
            "mom_sentiment_change": sentiment_change,
            "performance_direction": direction,
            "representative_reviews": reviews
        }

        tool_config = {
            "tools": [{
                "toolSpec": {
                    "name": "extract_performance_drivers",
                    "description": "Extract performance drivers from reviews.",
                    "inputSchema": {
                        "json": {
                            "type": "object",
                            "properties": {
                                "performance_drivers": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "type": {"type": "string", "enum": ["positive", "negative", "neutral"]},
                                            "keywords": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 5},
                                            "reason": {"type": "string"},
                                            "evidence": {"type": "string"}
                                        },
                                        "required": ["type", "keywords", "reason", "evidence"]
                                    }
                                }
                            },
                            "required": ["performance_drivers"]
                        }
                    }
                }
            }],
            "toolChoice": {"tool": {"name": "extract_performance_drivers"}}
        }

        try:
            logging.info(f"Analyzing performance drivers via LLM: {period} ({direction})")
            response = self.bedrock_client.converse(
                modelId=MODEL_ID,
                system=[{"text": system_prompt}],
                messages=[{"role": "user", "content": [{"text": json.dumps(payload, ensure_ascii=False)}]}],
                toolConfig=tool_config,
                inferenceConfig={"temperature": 0.0, "maxTokens": 4096}
            )

            drivers = []
            for block in response.get("output", {}).get("message", {}).get("content", []):
                if "toolUse" in block and block["toolUse"].get("name") == "extract_performance_drivers":
                    drivers = block["toolUse"].get("input", {}).get("performance_drivers", [])
                    break

            validated = []
            for d in drivers:
                if not isinstance(d, dict):
                    continue
                d_type = d.get("type")
                if d_type not in allowed_types:
                    continue
                
                kw = [str(k).strip() for k in d.get("keywords", []) if str(k).strip()][:5]
                reason = str(d.get("reason", "")).strip()
                evidence = str(d.get("evidence", "")).strip()

                if kw and reason and evidence:
                    validated.append({"type": d_type, "keywords": kw, "reason": reason, "evidence": evidence})

            if not validated:
                validated = [{
                    "type": direction if direction != "baseline" else "neutral",
                    "keywords": ["insufficient feedback"],
                    "reason": "Available reviews do not provide enough specific evidence.",
                    "evidence": "Supplied reviews contained insufficient evidence."
                }]

            return {"performance_direction": direction, "performance_drivers": validated}

        except Exception as exc:
            logging.error(f"Error calling Bedrock API for {period}: {exc}")
            return {
                "performance_direction": direction,
                "performance_drivers": [{
                    "type": direction if direction != "baseline" else "neutral",
                    "keywords": ["analysis unavailable"],
                    "reason": "Performance driver analysis could not be completed.",
                    "evidence": str(exc)
                }],
                "_analysis_failed": True
            }

    def _find_asin_report(self, asin: str) -> Path | None:
        asin = str(asin).strip()
        json_files = sorted(PRODUCT_REPORTS_PATH.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)

        for file_path in json_files:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                product = data.get("product", {})
                report_asin = str(product.get("ASIN", product.get("identifier", ""))).strip()
                if report_asin == asin:
                    return file_path
            except Exception:
                continue
        return None

    def enrich_selected_report(self, asin: str) -> Path | None:
        report_path = self._find_asin_report(asin)
        if not report_path:
            logging.error(f"Could not locate generated report for ASIN {asin}")
            return None

        logging.info(f"Enriching selected ASIN report: {report_path.name}")
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if "trend_analysis" not in data or "timeline" not in data["trend_analysis"]:
                logging.warning(f"No timeline found in {report_path.name}")
                return None

            enriched_timeline = self._enrich_timeline(data["trend_analysis"]["timeline"])
            for month in enriched_timeline:
                month.update(self.analyze_month(month))

            cluster_profiles = self.generate_product_cluster_profiles(enriched_timeline)

            data["trend_analysis"]["timeline"] = enriched_timeline
            data["cluster_profiles"] = cluster_profiles

            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            logging.info(f"Successfully enriched ASIN {asin}")
            return report_path
        except Exception as exc:
            logging.error(f"Failed enriching ASIN {asin}: {exc}")
            return None

    @staticmethod
    def find_products(df, search_term: str):
        search_term = str(search_term).strip()
        if not search_term:
            return df.iloc[0:0]

        mask = df["ACCOUNT_PRODUCT_NAME"].fillna("").astype(str).str.contains(search_term, case=False, regex=False)
        return df.loc[mask, ["ASIN", "ACCOUNT_PRODUCT_NAME"]].dropna(subset=["ASIN"]).drop_duplicates(subset=["ASIN"]).reset_index(drop=True)

    @staticmethod
    def display_products(matches):
        print("\n" + "=" * 75 + "\nMATCHING PRODUCTS\n" + "=" * 75)
        for idx, row in matches.iterrows():
            print(f"{idx + 1}. {row['ACCOUNT_PRODUCT_NAME']} - {row['ASIN']}")
        print("=" * 75)

    @staticmethod
    def select_product(matches):
        while True:
            selection = input("\nSelect product number (or 'q' to quit): ").strip()
            if selection.lower() == "q":
                return None
            try:
                selected_index = int(selection) - 1
                if 0 <= selected_index < len(matches):
                    selected = matches.iloc[selected_index]
                    return {
                        "asin": str(selected["ASIN"]).strip(),
                        "product_name": str(selected["ACCOUNT_PRODUCT_NAME"]).strip()
                    }
            except ValueError:
                pass
            print("Invalid selection. Please enter a valid number.")

    def generate_selected_asin(self, df, asin: str) -> Path | None:
        logging.info(f"Generating report for ASIN: {asin}")
        
        report_generator = AmazonReportGenerator(df, asin)
        orchestrator = Orchestrator(report_generator)
        orchestrator.generate_asin_reports(min_reviews=MIN_REVIEWS)

        report_path = self._find_asin_report(asin)
        if not report_path:
            logging.error(f"Report was generated but could not be located for ASIN {asin}")
            return None

        logging.info(f"Generated report: {report_path}")
        return report_path

    @staticmethod
    def load_gold_data():
        logging.info("Loading gold dataset...")
        df = Utils.read_data(GOLD_MAPPED_DATASET_PATH)
        logging.info(f"Loaded gold dataset: {len(df):,} rows")
        return df

    def run_cli(self):
        print("\n" + "=" * 75 + "\nON-DEMAND PRODUCT CONSUMER ANALYSIS\n" + "=" * 75)
        df = self.load_gold_data()

        while True:
            search_term = input("\nEnter product name (or 'q' to quit): ").strip()
            if search_term.lower() == "q":
                return

            matches = self.find_products(df, search_term)
            if matches.empty:
                print(f"\nNo matching products found for '{search_term}'.")
                continue

            self.display_products(matches)
            selection = self.select_product(matches)
            if not selection:
                return

            asin, product_name = selection["asin"], selection["product_name"]
            print(f"\n{'='*75}\nSELECTED PRODUCT\n{'='*75}\nProduct : {product_name}\nASIN    : {asin}\n{'='*75}")

            report_path = self.generate_selected_asin(df, asin)
            if not report_path:
                print("\nCould not generate the ASIN report.")
                continue

            enriched_path = self.enrich_selected_report(asin)
            if not enriched_path:
                print("\nReport generation succeeded, but enrichment failed.")
                continue

            print(f"\n{'='*75}\nANALYSIS COMPLETE\n{'='*75}\nProduct : {product_name}\nASIN    : {asin}\nReport  : {enriched_path}\n{'='*75}")

            if input("\nAnalyze another product? [y/N]: ").strip().lower() != "y":
                return


def parse_args():
    parser = argparse.ArgumentParser(description="On-demand ASIN consumer performance analysis.")
    parser.add_argument("--product", "-p", type=str, default=None, help="Product name search substring.")
    parser.add_argument("--asin", "-a", type=str, default=None, help="Direct ASIN to analyze.")
    return parser.parse_args()


def main():
    args = parse_args()
    processor = BrandAnalysis(max_workers=1)
    df = processor.load_gold_data()

    if args.asin:
        asin = args.asin.strip()
        if processor.generate_selected_asin(df, asin) and (path := processor.enrich_selected_report(asin)):
            print(f"\nAnalysis complete:\n{path}")
        else:
            raise RuntimeError(f"Execution failed for ASIN {asin}")
        return

    if args.product:
        matches = processor.find_products(df, args.product.strip())
        if matches.empty:
            print(f"No products found for '{args.product}'.")
            return
        processor.display_products(matches)
        selection = processor.select_product(matches)
        if selection and processor.generate_selected_asin(df, selection["asin"]):
            if path := processor.enrich_selected_report(selection["asin"]):
                print(f"\nAnalysis complete:\n{path}")
        return

    processor.run_cli()


if __name__ == "__main__":
    main()