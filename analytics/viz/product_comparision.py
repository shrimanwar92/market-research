import json
import os
import sys
import textwrap
import unicodedata
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from ftfy import fix_text

# Adjust project imports as per your directory structure
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from constants import PRODUCT_REPORTS_PATH


# ============================================================
# TEXT & DATA HELPERS
# ============================================================
def normalize_text(value) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    try:
        value = fix_text(value)
    except Exception:
        pass
    return unicodedata.normalize("NFKC", value).strip()


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def wrap_bullets(items, width=50):
    res = []
    for item in items:
        w = textwrap.wrap(normalize_text(item), width=width, break_long_words=False)
        if w:
            res.append("• " + w[0])
            res.extend("  " + c for c in w[1:])
    return "\n".join(res)


# ============================================================
# COMPARISON ENGINE CLASS
# ============================================================
class ProductComparisonEngine:
    def __init__(self, reports_dir: Path):
        self.reports_dir = reports_dir

    def _load_product_json(self, brand_snippet: str) -> tuple[Path, dict]:
        matching_files = [
            f for f in self.reports_dir.glob("*.json")
            if brand_snippet.lower() in f.name.lower()
        ]
        if not matching_files:
            raise FileNotFoundError(f"No JSON report found matching brand snippet: '{brand_snippet}'")

        path = matching_files[0]
        return path, load_json(path)

    def _prepare_product_dataframe(self, product_data: dict) -> pd.DataFrame:
        timeline = product_data.get("trend_analysis", {}).get("timeline", [])
        if not timeline:
            return pd.DataFrame()

        df = pd.DataFrame(timeline)
        df["period_dt"] = pd.to_datetime(df["period"], errors="coerce")

        numeric_cols = [
            "reviews", "average_rating", "average_sentiment",
            "mom_rating_change", "mom_sentiment_change",
            "accel_rating", "accel_sentiment", "momentum_rating", "momentum_sentiment"
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Sort ascending (oldest first)
        df = df.dropna(subset=["period_dt", "reviews", "average_rating", "average_sentiment"]).sort_values("period_dt", ascending=True).reset_index(drop=True)
        return df

    def run_comparison(self, our_snippet: str, comp_snippet: str, exclude_current_month: bool = True) -> dict:
        path_a, data_a = self._load_product_json(our_snippet)
        path_b, data_b = self._load_product_json(comp_snippet)

        name_a = normalize_text(data_a.get("product", {}).get("brand_name", our_snippet.capitalize()))
        name_b = normalize_text(data_b.get("product", {}).get("brand_name", comp_snippet.capitalize()))

        df_a = self._prepare_product_dataframe(data_a)
        df_b = self._prepare_product_dataframe(data_b)

        # Merge on timeline period
        merged = pd.merge(df_a, df_b, on="period", suffixes=("_our", "_comp"), how="inner")
        merged["period_dt"] = pd.to_datetime(merged["period"], errors="coerce")
        
        # Explicitly enforce chronological ascending order (oldest first)
        merged = merged.sort_values("period_dt", ascending=True).reset_index(drop=True)
        merged["period_label"] = merged["period_dt"].dt.strftime("%b %Y")

        merged["rating_diff"] = merged["average_rating_our"] - merged["average_rating_comp"]
        merged["sentiment_diff"] = merged["average_sentiment_our"] - merged["average_sentiment_comp"]

        analysis_df = merged.iloc[:-1].copy() if (exclude_current_month and len(merged) > 1) else merged.copy()
        
        # Enforce ascending order on the 6-month slice
        last_6 = analysis_df.tail(6).sort_values("period_dt", ascending=True).reset_index(drop=True)

        return {
            "our_brand": name_a,
            "comp_brand": name_b,
            "full_df": merged,
            "last_6_df": last_6,
            "our_json_path": path_a,
            "comp_json_path": path_b,
        }


# ============================================================
# PLOTTING & VISUALIZATION ENGINE
# ============================================================
def generate_comparison_plot(comp_data: dict) -> Path:
    our_brand = comp_data["our_brand"]
    comp_brand = comp_data["comp_brand"]
    df = comp_data["full_df"]
    last_6 = comp_data["last_6_df"]

    # Colors
    c_our = "#1f77b4"
    c_comp = "#ff7f0e"
    c_pos = "#2e7d32"
    c_neg = "#c62828"
    c_text = "#202020"
    c_muted = "#666666"
    c_border = "#cccccc"

    fig = plt.figure(figsize=(16, 22), dpi=150)
    grid = fig.add_gridspec(
        nrows=4,
        ncols=1,
        height_ratios=[3.0, 3.0, 0.3, 3.8],
        hspace=0.28
    )

    x = list(range(len(df)))

    # CHART 1: RATING COMPARISON
    ax1 = fig.add_subplot(grid[0])
    ax1.plot(x, df["average_rating_our"], color=c_our, marker="o", lw=2.5, label=f"{our_brand} Rating")
    ax1.plot(x, df["average_rating_comp"], color=c_comp, marker="s", lw=2.5, linestyle="--", label=f"{comp_brand} Rating")

    ax1.set_xticks(x)
    ax1.set_xticklabels(df["period_label"], rotation=35, ha="right", fontsize=8)
    ax1.set_ylabel("Average Rating (1.0 - 5.0)", color=c_text, fontweight="bold", fontsize=9)
    ax1.set_title(f"PRODUCT RATING COMPARISON: {our_brand.upper()} vs {comp_brand.upper()}", fontsize=12, fontweight="bold", pad=12)
    ax1.grid(axis="y", alpha=0.15)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    # CHART 2: MOMENTUM & ACCELERATION COMPARISON
    ax2 = fig.add_subplot(grid[1])
    m1 = ax2.plot(x, df["momentum_sentiment_our"], color=c_our, marker="o", lw=2.0, label=f"{our_brand} Momentum")
    m2 = ax2.plot(x, df["momentum_sentiment_comp"], color=c_comp, marker="s", lw=2.0, label=f"{comp_brand} Momentum")
    a1 = ax2.plot(x, df["accel_sentiment_our"], color=c_our, marker="^", lw=1.2, linestyle="--", alpha=0.7, label=f"{our_brand} Acceleration")
    a2 = ax2.plot(x, df["accel_sentiment_comp"], color=c_comp, marker="v", lw=1.2, linestyle="--", alpha=0.7, label=f"{comp_brand} Acceleration")

    ax2.axhline(0, color="gray", linewidth=1.0, linestyle=":", alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(df["period_label"], rotation=35, ha="right", fontsize=8)
    ax2.set_ylabel("Momentum / Acceleration", fontsize=8, fontweight="bold")
    ax2.set_title("SENTIMENT MOMENTUM & ACCELERATION COMPARISON", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="y", alpha=0.15)

    lines_sec2 = m1 + m2 + a1 + a2
    labels_sec2 = [l.get_label() for l in lines_sec2]
    ax2.legend(lines_sec2, labels_sec2, loc="upper left", fontsize=8, frameon=True, ncol=2)

    # Spacer
    fig.add_subplot(grid[2]).axis("off")

    # SECTION 3: 6-MONTH MONTH-BY-MONTH STEP ANALYSIS (OLDEST TO NEWEST)
    ax3 = fig.add_subplot(grid[3])
    ax3.axis("off")

    ax3.text(0.0, 1.0, "3. EXECUTIVE SUMMARY & MOMENTUM DIAGNOSTICS (LAST 6 FULL MONTHS)", 
             fontsize=11, fontweight="bold", color=c_text, va="top")
    ax3.text(0.0, 0.95, "Diagnostic analysis of month-over-month trajectory dynamics and root cause drivers (Oldest to Newest).", 
             fontsize=7.8, color=c_muted, va="top")

    # CHRONOLOGICAL STEP EVALUATION (ASCENDING ORDER)
    def evaluate_chronological_steps(last_6_df, brand_suffix):
        rating_col = f"average_rating_{brand_suffix}"
        mom_col = f"momentum_sentiment_{brand_suffix}"
        accel_col = f"accel_sentiment_{brand_suffix}"

        # Ratings are strictly ordered: [Month 1 (Oldest), Month 2, ..., Month 6 (Newest)]
        ratings = last_6_df[rating_col].tolist()
        
        # Consecutive step deltas: (M2-M1), (M3-M2), (M4-M3), (M5-M4), (M6-M5)
        step_changes = [ratings[i] - ratings[i-1] for i in range(1, len(ratings))]
        
        up_steps = sum(1 for delta in step_changes if delta > 0.02)
        down_steps = sum(1 for delta in step_changes if delta < -0.02)
        
        # Net change from 6 months ago to latest month: M6 - M1
        total_delta = ratings[-1] - ratings[0]
        
        # Recent trend: Last 2 step transitions (e.g., M4->M5 and M5->M6)
        recent_two_steps = sum(step_changes[-2:]) if len(step_changes) >= 2 else total_delta
        
        avg_mom = last_6_df[mom_col].mean() if mom_col in last_6_df else 0
        avg_accel = last_6_df[accel_col].mean() if accel_col in last_6_df else 0

        # Trajectory Rule:
        # A brand is flagged as Softening/Negative if recent 2 steps dropped, OR down steps > up steps, OR net change is negative
        is_positive = (recent_two_steps >= -0.05) and (up_steps >= down_steps) and (total_delta >= -0.05)

        return {
            "total_delta": total_delta,
            "recent_two_steps": recent_two_steps,
            "up_steps": up_steps,
            "down_steps": down_steps,
            "avg_mom": avg_mom,
            "avg_accel": avg_accel,
            "is_positive": is_positive
        }

    eval_our = evaluate_chronological_steps(last_6, "our")
    eval_comp = evaluate_chronological_steps(last_6, "comp")

    def extract_typed_reasons(last_6_df, brand_suffix, is_positive_trend):
        key = f"sentiment_reasons_{brand_suffix}"
        pos_list, neg_list, raw_list = [], [], []

        for _, row in last_6_df.iterrows():
            items = row.get(key, [])
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        text = item.get("reason", "")
                        r_type = item.get("type", "positive" if is_positive_trend else "negative")
                        if r_type == "positive":
                            pos_list.append(text)
                        else:
                            neg_list.append(text)
                    elif isinstance(item, str):
                        raw_list.append(item)

        pos_clean = list(dict.fromkeys([normalize_text(x) for x in pos_list if x]))
        neg_clean = list(dict.fromkeys([normalize_text(x) for x in neg_list if x]))

        if is_positive_trend:
            return pos_clean[:2] if pos_clean else ["No specific positive drivers recorded."]
        else:
            return neg_clean[:2] if neg_clean else ["Negative drivers recorded in recent customer reviews."]

    def format_brand_summary(brand_name, eval_data, brand_suffix):
        is_pos = eval_data["is_positive"]
        t_delta = eval_data["total_delta"]
        r_two = eval_data["recent_two_steps"]
        up_s = eval_data["up_steps"]
        down_s = eval_data["down_steps"]
        avg_acc = eval_data["avg_accel"]

        if not is_pos:
            mom_str = f"Softening / Downtrend ({down_s} down months in 6-mo sequence, recent drop: {r_two:+.2f} pts)"
        else:
            mom_str = f"Positive / Upward trajectory ({up_s} gain months, net rating change: {t_delta:+.2f} pts)"

        if avg_acc > 0.01:
            accel_str = "Accelerating rate of change"
        elif avg_acc < -0.01:
            accel_str = "Decelerating / Losing velocity"
        else:
            accel_str = "Steady trajectory"

        reasons = extract_typed_reasons(last_6, brand_suffix, is_pos)
        main_summary = f"{brand_name} displays {mom_str}. Month-over-month rate of change: {accel_str} (Avg Accel: {avg_acc:+.3f})."
        title_hdr = "PRIMARY POSITIVE DRIVERS:" if is_pos else "PRIMARY NEGATIVE DRIVERS / PAIN POINTS:"
        reasons_txt = wrap_bullets(reasons, width=52)

        return main_summary, title_hdr, reasons_txt, is_pos

    sum_our, hdr_our, txt_our, pos_our = format_brand_summary(our_brand, eval_our, "our")
    sum_comp, hdr_comp, txt_comp, pos_comp = format_brand_summary(comp_brand, eval_comp, "comp")

    # Box 1: Our Brand Card
    ax3.add_patch(plt.Rectangle((0.0, 0.32), 0.47, 0.58, fill=True, facecolor="#f8fafc", lw=0.8, edgecolor=c_border))
    ax3.text(0.015, 0.86, f"• {our_brand.upper()} TRAJECTORY", fontsize=8.5, fontweight="bold", color=c_our, va="top")
    ax3.text(0.015, 0.77, textwrap.fill(sum_our, width=54), fontsize=6.8, color=c_text, va="top", linespacing=1.2)
    ax3.text(0.015, 0.62, hdr_our, fontsize=7.0, fontweight="bold", color=c_pos if pos_our else c_neg, va="top")
    ax3.text(0.015, 0.54, txt_our, fontsize=6.3, color=c_text, va="top", linespacing=1.15)

    # Box 2: Competitor Brand Card
    ax3.add_patch(plt.Rectangle((0.51, 0.32), 0.47, 0.58, fill=True, facecolor="#f8fafc", lw=0.8, edgecolor=c_border))
    ax3.text(0.525, 0.86, f"• {comp_brand.upper()} TRAJECTORY", fontsize=8.5, fontweight="bold", color=c_comp, va="top")
    ax3.text(0.525, 0.77, textwrap.fill(sum_comp, width=54), fontsize=6.8, color=c_text, va="top", linespacing=1.2)
    ax3.text(0.525, 0.62, hdr_comp, fontsize=7.0, fontweight="bold", color=c_pos if pos_comp else c_neg, va="top")
    ax3.text(0.525, 0.54, txt_comp, fontsize=6.3, color=c_text, va="top", linespacing=1.15)

    # Executive Watch-Out
    ax3.add_patch(plt.Rectangle((0.0, -0.02), 0.98, 0.28, fill=True, facecolor="#fff8e1", lw=0.8, edgecolor="#ffe082"))
    ax3.text(0.015, 0.22, "⚠️ EXECUTIVE WATCH-OUT & KEY TAKEAWAYS (6-MONTH STEP ANALYSIS):", fontsize=7.8, fontweight="bold", color="#b78103", va="top")

    leader = our_brand if eval_our["is_positive"] and not eval_comp["is_positive"] else (comp_brand if eval_comp["is_positive"] else ("Neither brand" if not eval_our["is_positive"] and not eval_comp["is_positive"] else our_brand))
    watchout_text = (
        f"1. Sequence Momentum Advantage: {leader} demonstrates superior month-over-month step stability in ratings. "
        f"2. Customer Drivers: Directly address negative pain points listed in red to reverse multi-month rating declines. "
        f"3. Velocity Early Warning: Consecutive negative monthly step shifts lead long-term average score degradation."
    )
    ax3.text(0.015, 0.14, textwrap.fill(watchout_text, width=115), fontsize=6.5, color=c_text, va="top", linespacing=1.2)

    # Save PNG
    out_filename = f"comparison_{our_brand.lower()}_vs_{comp_brand.lower()}.png"
    out_path = PRODUCT_REPORTS_PATH / out_filename
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return out_path


# ============================================================
# ENTRY POINT
# ============================================================
def compare_and_plot(our_brand: str, competitor_brand: str):
    engine = ProductComparisonEngine(PRODUCT_REPORTS_PATH)
    comparison_results = engine.run_comparison(our_brand, competitor_brand, exclude_current_month=True)

    saved_image_path = generate_comparison_plot(comparison_results)
    print(f"✅ Comparison visualization successfully generated and saved to:\n   -> {saved_image_path}")


if __name__ == "__main__":
    compare_and_plot("dulcolax", "fleet")