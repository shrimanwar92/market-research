from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from constants import PRODUCT_REPORTS_PATH

EXECUTIVE_MONTHS = 6
NEGLIGIBLE_RATING_CHANGE = 0.02
NEGLIGIBLE_SENTIMENT_CHANGE = 0.02

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        val = float(value)
        return None if math.isnan(val) or math.isinf(val) else val
    except (TypeError, ValueError):
        return None


def clean_text(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def format_value(value: Optional[float], decimals: int = 3) -> str:
    return f"{value:.{decimals}f}" if value is not None else "N/A"


def format_change(value: Optional[float], decimals: int = 3) -> str:
    if value is None:
        return "N/A"
    return f"+{value:.{decimals}f}" if value > 0 else f"{value:.{decimals}f}"


def month_name(period: str) -> str:
    try:
        return datetime.strptime(period, "%Y-%m").strftime("%B %Y")
    except Exception:
        return period


def current_month() -> str:
    return datetime.now().strftime("%Y-%m")


def sort_timeline(timeline: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(timeline, key=lambda x: x.get("period", ""))


def get_last_six_completed_months(
    timeline: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Return up to the last 6 completed months.

    The current calendar month is always excluded.
    If fewer than 6 completed months exist, return whatever is available.
    """
    completed = [
        month
        for month in sort_timeline(timeline)
        if month.get("period") and month.get("period") < current_month()
    ]

    return completed[-EXECUTIVE_MONTHS:]


def determine_direction(month: Dict[str, Any]) -> str:
    rating_change = safe_float(month.get("mom_rating_change"))
    sentiment_change = safe_float(month.get("mom_sentiment_change"))

    if rating_change is None and sentiment_change is None:
        return "baseline"

    changes = [v for v in (rating_change, sentiment_change) if v is not None]
    if not changes:
        return "neutral"

    positive = sum(v > NEGLIGIBLE_RATING_CHANGE for v in changes)
    negative = sum(v < -NEGLIGIBLE_RATING_CHANGE for v in changes)

    if positive > negative:
        return "positive"
    if negative > positive:
        return "negative"
    return "neutral"


def get_drivers(month: Dict[str, Any], driver_type: Optional[str] = None) -> List[Dict[str, Any]]:
    drivers = month.get("performance_drivers", [])
    if not isinstance(drivers, list):
        return []
    valid = [d for d in drivers if isinstance(d, dict)]
    return valid if driver_type is None else [d for d in valid if d.get("type") == driver_type]


def driver_keywords(drivers: List[Dict[str, Any]]) -> List[str]:
    result = []
    for driver in drivers:
        keywords = driver.get("keywords", [])
        if isinstance(keywords, list):
            for kw in keywords:
                cleaned = clean_text(kw)
                if cleaned and cleaned not in result:
                    result.append(cleaned)
    return result


def driver_reasons(drivers: List[Dict[str, Any]]) -> List[str]:
    result = []
    for driver in drivers:
        reason = clean_text(driver.get("reason"))
        if reason and reason not in result:
            result.append(reason)
    return result


def analyze_month(month: Dict[str, Any]) -> Dict[str, Any]:
    direction = determine_direction(month)
    if direction == "positive":
        drivers = get_drivers(month, "positive")
    elif direction == "negative":
        drivers = get_drivers(month, "negative")
    elif direction == "neutral":
        drivers = get_drivers(month, "neutral") or get_drivers(month)
    else:
        drivers = get_drivers(month)

    return {
        "period": month.get("period", ""),
        "direction": direction,
        "rating": safe_float(month.get("average_rating")),
        "sentiment": safe_float(month.get("average_sentiment")),
        "rating_change": safe_float(month.get("mom_rating_change")),
        "sentiment_change": safe_float(month.get("mom_sentiment_change")),
        "momentum_rating": safe_float(month.get("momentum_rating")),
        "momentum_sentiment": safe_float(month.get("momentum_sentiment")),
        "accel_rating": safe_float(month.get("accel_rating")),
        "accel_sentiment": safe_float(month.get("accel_sentiment")),
        "drivers": drivers,
        "keywords": driver_keywords(drivers),
        "reasons": driver_reasons(drivers),
    }


def build_six_month_rollup(monthly_analysis: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    positive, negative, neutral = [], [], []
    for month in monthly_analysis:
        target = positive if month["direction"] == "positive" else (negative if month["direction"] == "negative" else neutral)
        for kw in month["keywords"]:
            if kw not in target:
                target.append(kw)
    return {"positive": positive, "negative": negative, "neutral": neutral}


def generate_executive_brief(monthly_analysis: List[Dict[str, Any]]) -> str:
    if not monthly_analysis:
        return "No completed-month data is available."

    first, last = monthly_analysis[0], monthly_analysis[-1]
    paragraphs = []

    f_rat, l_rat = first["rating"], last["rating"]
    f_sent, l_sent = first["sentiment"], last["sentiment"]

    rating_delta = (l_rat - f_rat) if f_rat is not None and l_rat is not None else None
    sentiment_delta = (l_sent - f_sent) if f_sent is not None and l_sent is not None else None

    period = f"{month_name(first['period'])} to {month_name(last['period'])}"

    if rating_delta is not None and sentiment_delta is not None:
        if rating_delta > NEGLIGIBLE_RATING_CHANGE and sentiment_delta > NEGLIGIBLE_SENTIMENT_CHANGE:
            paragraphs.append(
                f"From {period}, the product showed an overall improvement in customer perception. "
                f"Rating increased from {f_rat:.2f} to {l_rat:.2f}, while sentiment increased from {f_sent:.3f} to {l_sent:.3f}."
            )
        elif rating_delta < -NEGLIGIBLE_RATING_CHANGE and sentiment_delta < -NEGLIGIBLE_SENTIMENT_CHANGE:
            paragraphs.append(
                f"From {period}, the product showed an overall deterioration in customer perception. "
                f"Rating declined from {f_rat:.2f} to {l_rat:.2f}, while sentiment declined from {f_sent:.3f} to {l_sent:.3f}."
            )
        else:
            paragraphs.append(
                f"From {period}, customer perception remained broadly stable. "
                f"Rating moved from {f_rat:.2f} to {l_rat:.2f}, while sentiment moved from {f_sent:.3f} to {l_sent:.3f}."
            )

    pos_m = [m for m in monthly_analysis if m["direction"] == "positive"]
    neg_m = [m for m in monthly_analysis if m["direction"] == "negative"]
    neu_m = [m for m in monthly_analysis if m["direction"] == "neutral"]

    paragraphs.append(f"The six-month period contains {len(pos_m)} improving month(s), {len(neg_m)} declining month(s), and {len(neu_m)} stable month(s).")

    if pos_m:
        str_pos = max(pos_m, key=lambda m: ((m["rating_change"] or 0) + (m["sentiment_change"] or 0)))
        if str_pos["keywords"]:
            paragraphs.append(f"The strongest positive movement occurred in {month_name(str_pos['period'])}, when customer feedback was primarily driven by {', '.join(str_pos['keywords'][:5])}.")

    if neg_m:
        str_neg = min(neg_m, key=lambda m: ((m["rating_change"] or 0) + (m["sentiment_change"] or 0)))
        if str_neg["keywords"]:
            paragraphs.append(f"The strongest negative movement occurred in {month_name(str_neg['period'])}, when customer dissatisfaction centered on {', '.join(str_neg['keywords'][:5])}.")

    pos_kw = list(dict.fromkeys([kw for m in pos_m for kw in m["keywords"]]))
    if pos_kw:
        paragraphs.append("Across improving months, the main factors supporting product performance were " + ", ".join(pos_kw[:8]) + ".")

    neg_kw = list(dict.fromkeys([kw for m in neg_m for kw in m["keywords"]]))
    if neg_kw:
        paragraphs.append("Across declining months, the main factors hurting product performance were " + ", ".join(neg_kw[:8]) + ".")

    return "\n\n".join(paragraphs)


def momentum_statement(month: Dict[str, Any]) -> str:
    mom_vals = [v for v in (month["momentum_rating"], month["momentum_sentiment"]) if v is not None]
    acc_vals = [v for v in (month["accel_rating"], month["accel_sentiment"]) if v is not None]
    statements = []

    if mom_vals:
        avg_mom = sum(mom_vals) / len(mom_vals)
        if avg_mom > 0.02:
            statements.append("Momentum is pointing upward, meaning recent customer perception is generally improving.")
        elif avg_mom < -0.02:
            statements.append("Momentum is pointing downward, meaning recent customer perception is generally weakening.")
        else:
            statements.append("Momentum is broadly flat, indicating stable recent customer perception.")

    if acc_vals:
        avg_acc = sum(acc_vals) / len(acc_vals)
        if avg_acc > 0.02:
            statements.append("Acceleration is positive, meaning improvement is gaining strength.")
        elif avg_acc < -0.02:
            statements.append("Acceleration is negative, meaning deterioration is gaining strength.")
        else:
            statements.append("Acceleration is relatively flat.")

    return " ".join(statements)


def build_six_month_analysis(
    monthly_analysis: List[Dict[str, Any]]
) -> str:

    if not monthly_analysis:
        return (
            "# 📈 2. SIX-MONTH PRODUCT PERFORMANCE ANALYSIS\n\n"
            "> ⚠️ No completed-month data is available for this product.\n"
        )

    lines = [
        "# 📈 2. SIX-MONTH PRODUCT PERFORMANCE ANALYSIS",
        "",
        "> 💡 **Note:** The analysis covers up to the last six completed months. "
        "The current month is excluded.",
        "",
        "---",
        ""
    ]

    for month in monthly_analysis:
        direction = month["direction"]
        
        # Color badge for month status
        status_badge = {
            "positive": "🟢 **POSITIVE**",
            "negative": "🔴 **DECLINING**",
            "baseline": "🔵 **BASELINE**",
            "neutral": "🟡 **STABLE**"
        }.get(direction, "⚪ **NEUTRAL**")

        lines.append(f"### 📅 {month_name(month['period'])} &nbsp;&nbsp;|&nbsp;&nbsp; {status_badge}\n")

        # Visual arrows & trend badges
        r_change = month["rating_change"] or 0
        s_change = month["sentiment_change"] or 0

        r_icon = "📈 🟢" if r_change > 0 else ("📉 🔴" if r_change < 0 else "➡️ 🟡")
        s_icon = "📈 🟢" if s_change > 0 else ("📉 🔴" if s_change < 0 else "➡️ 🟡")

        # Styled Table for Metrics
        lines.extend([
            "| Metric | Current Value | MoM Change | Trend |",
            "| :--- | :---: | :---: | :---: |",
            f"| **Rating** | `{format_value(month['rating'], 2)}` | `{format_change(month['rating_change'])}` | {r_icon} |",
            f"| **Sentiment** | `{format_value(month['sentiment'], 3)}` | `{format_change(month['sentiment_change'])}` | {s_icon} |",
            ""
        ])

        # Direction-specific driver rendering
        if direction == "baseline":
            lines.append("> ℹ️ **Baseline Month:** Establishes initial customer perception reference point.\n")
            pos = get_drivers({"performance_drivers": month["drivers"]}, "positive")
            neg = get_drivers({"performance_drivers": month["drivers"]}, "negative")

            if pos:
                lines.append("#### 🟢 POSITIVE DRIVERS")
                for d in pos:
                    lines.append(f"* ✨ **{', '.join(d.get('keywords', []))}**")
                    if reason := clean_text(d.get("reason")):
                        lines.append(f"  > 💬 *{reason}*")
                lines.append("")

            if neg:
                lines.append("#### 🔴 NEGATIVE DRIVERS")
                for d in neg:
                    lines.append(f"* ⚠️ **{', '.join(d.get('keywords', []))}**")
                    if reason := clean_text(d.get("reason")):
                        lines.append(f"  > 💬 *{reason}*")
                lines.append("")

            lines.extend([
                "#### 🔍 PRODUCT IMPACT",
                "> Establishes the baseline customer perception. Both positive and negative feedback are shown because there is no previous month against which to measure change.\n"
            ])

        elif direction == "positive":
            pos = get_drivers({"performance_drivers": month["drivers"]}, "positive")
            
            lines.append("#### 🟢 POSITIVE DRIVERS")
            if pos:
                for d in pos:
                    lines.append(f"* ✨ **{', '.join(d.get('keywords', []))}**")
                    if reason := clean_text(d.get("reason")):
                        lines.append(f"  > 💬 *{reason}*")
                lines.append("")
            else:
                lines.append("*⚪ No specific positive drivers identified in feedback.*\n")

            lines.extend([
                "#### 🔴 NEGATIVE DRIVERS",
                "*🟢 None identified as performance-reducing drivers for this month.*\n",
                "#### 🔍 PRODUCT IMPACT"
            ])

            if pos:
                kw = driver_keywords(pos)
                lines.append(
                    f"> 🚀 **Key Insight:** Positive customer experiences around **{', '.join(kw[:6])}** coincided with the increase in rating and sentiment. "
                    "Feedback suggests these strong positives outweighed minor negative experiences.\n"
                )
            else:
                lines.append("> ℹ️ Rating and sentiment improved, but representative reviews lack specific driver data.\n")

        elif direction == "negative":
            lines.extend([
                "#### 🟢 POSITIVE DRIVERS",
                "*🔴 None identified as dominant drivers for this month.*\n",
                "#### 🔴 NEGATIVE DRIVERS"
            ])
            neg = get_drivers({"performance_drivers": month["drivers"]}, "negative")
            if neg:
                for d in neg:
                    lines.append(f"* ⚠️ **{', '.join(d.get('keywords', []))}**")
                    if reason := clean_text(d.get("reason")):
                        lines.append(f"  > 💬 *{reason}*")
                lines.append("")
            else:
                lines.append("*⚪ No negative drivers identified in available feedback.*\n")

            lines.append("#### 🔍 PRODUCT IMPACT")
            if neg:
                kw = driver_keywords(neg)
                lines.append(
                    f"> 🚨 **Warning:** Negative customer experiences around **{', '.join(kw[:6])}** coincided with the decline in rating and sentiment. "
                    "These represent the dominant customer concerns.\n"
                )
            else:
                lines.append("> ℹ️ Rating and sentiment declined, but representative reviews lack specific driver data.\n")

        else:
            lines.append("#### 🟡 NEUTRAL DRIVERS")
            if neutral := month["drivers"]:
                for d in neutral:
                    lines.append(f"* 🔹 **{', '.join(d.get('keywords', []))}**")
                    if reason := clean_text(d.get("reason")):
                        lines.append(f"  > 💬 *{reason}*")
                lines.append("")
            else:
                lines.append("*⚪ No meaningful driver identified.*\n")

            lines.extend([
                "#### 🔍 PRODUCT IMPACT",
                "> ⚖️ Rating and sentiment changed only marginally. No major positive or negative shift in perception.\n"
            ])

        if traj := momentum_statement(month):
            lines.append(f"⚡ **Momentum / Acceleration:** `{traj}`\n")
            
        lines.append("---")
        lines.append("")

    # Six Month Performance Rollup Section
    rollup = build_six_month_rollup(monthly_analysis)
    
    lines.extend([
        "## 📊 SIX-MONTH EXECUTIVE SUMMARY",
        "",
        "### 🟢 WHAT IS HELPING THE PRODUCT"
    ])

    if rollup["positive"]:
        lines.extend([f"* ✅ `{kw}`" for kw in rollup["positive"]])
    else:
        lines.append("*⚪ No recurring positive drivers identified.*")

    lines.extend(["", "### 🔴 WHAT IS HURTING THE PRODUCT"])

    if rollup["negative"]:
        lines.extend([f"* 🚨 `{kw}`" for kw in rollup["negative"]])
    else:
        lines.append("*⚪ No recurring negative drivers identified.*")

    lines.extend(["", "### 📋 OVERALL ASSESSMENT", ""])

    if pos_kw := rollup["positive"]:
        lines.append(f"✨ **Key Strengths:** The strongest performance drivers were **{', '.join(pos_kw[:8])}**.\n")
    if neg_kw := rollup["negative"]:
        lines.append(f"⚠️ **Key Risks:** The primary performance risks were **{', '.join(neg_kw[:8])}**.\n")

    first, last = monthly_analysis[0], monthly_analysis[-1]
    if all(v is not None for v in (first["rating"], last["rating"], first["sentiment"], last["sentiment"])):
        r_delta = last["rating"] - first["rating"]
        s_delta = last["sentiment"] - first["sentiment"]

        if r_delta > NEGLIGIBLE_RATING_CHANGE and s_delta > NEGLIGIBLE_SENTIMENT_CHANGE:
            lines.append("> 🎯 **Final Conclusion:** Overall, the product finished the six-month period with **stronger customer perception** than at the beginning.")
        elif r_delta < -NEGLIGIBLE_RATING_CHANGE and s_delta < -NEGLIGIBLE_SENTIMENT_CHANGE:
            lines.append("> 🎯 **Final Conclusion:** Overall, the product finished the six-month period with **weaker customer perception** than at the beginning.")
        else:
            lines.append("> 🎯 **Final Conclusion:** Overall, customer perception remained **broadly stable** across the six-month period.")

    return "\n".join(lines)


def plot_product_performance(data: Dict[str, Any], output_path: Path):
    product = data.get("product", {})
    timeline = sort_timeline(data.get("trend_analysis", {}).get("timeline", []))

    if not timeline:
        raise ValueError("No timeline available.")

    periods = [x.get("period", "") for x in timeline]
    ratings = [safe_float(x.get("average_rating")) for x in timeline]
    sentiments = [safe_float(x.get("average_sentiment")) for x in timeline]
    r_mom = [safe_float(x.get("momentum_rating")) for x in timeline]
    s_mom = [safe_float(x.get("momentum_sentiment")) for x in timeline]
    r_acc = [safe_float(x.get("accel_rating")) for x in timeline]
    s_acc = [safe_float(x.get("accel_sentiment")) for x in timeline]

    fig, axes = plt.subplots(4, 1, figsize=(16, 15), sharex=True)
    fig.suptitle(f"{product.get('ACCOUNT_PRODUCT_NAME', 'Product')}\nProduct Performance Journey", fontsize=20, fontweight="bold")

    # Rating
    axes[0].plot(periods, ratings, marker="o", linewidth=3, markersize=7)
    axes[0].set_ylim(0, 5.2)
    axes[0].set_ylabel("Rating")
    axes[0].set_title("1. CUSTOMER RATING — Higher = Better", loc="left", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    for i, val in enumerate(ratings):
        if val is not None:
            axes[0].annotate(f"{val:.2f}", (periods[i], val), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8)

    # Sentiment
    axes[1].plot(periods, sentiments, marker="o", linewidth=3, markersize=7)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Sentiment")
    axes[1].set_title("2. CUSTOMER FEELING — Higher = Better", loc="left", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    for i, val in enumerate(sentiments):
        if val is not None:
            axes[1].annotate(f"{val:.3f}", (periods[i], val), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8)

    # Momentum
    axes[2].axhline(0, linewidth=1)
    axes[2].plot(periods, r_mom, marker="o", linewidth=2.5, label="Rating momentum")
    axes[2].plot(periods, s_mom, marker="s", linewidth=2.5, label="Sentiment momentum")
    axes[2].set_ylabel("Momentum")
    axes[2].set_title("3. MOMENTUM — Which Way Are We Going?", loc="left", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(frameon=False)
    axes[2].text(0.99, 0.80, "Above 0 = improving\nBelow 0 = worsening", transform=axes[2].transAxes, ha="right", va="top", fontsize=10, fontweight="bold")

    # Acceleration
    axes[3].axhline(0, linewidth=1)
    axes[3].plot(periods, r_acc, marker="o", linewidth=2.5, label="Rating acceleration")
    axes[3].plot(periods, s_acc, marker="s", linewidth=2.5, label="Sentiment acceleration")
    axes[3].set_ylabel("Acceleration")
    axes[3].set_title("4. ACCELERATION — Is The Change Getting Stronger?", loc="left", fontweight="bold")
    axes[3].grid(axis="y", alpha=0.25)
    axes[3].legend(frameon=False)
    axes[3].text(0.99, 0.80, "Above 0 = improvement strengthening\nBelow 0 = decline strengthening", transform=axes[3].transAxes, ha="right", va="top", fontsize=10, fontweight="bold")

    axes[-1].set_xlabel("Month")
    plt.xticks(rotation=45, ha="right")
    fig.text(0.01, 0.01, "Rating + sentiment = how customers feel | Momentum = where perception is going | Acceleration = whether that direction is strengthening", fontsize=10)

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logging.info("Chart generated: %s", output_path)


def generate_markdown(data: Dict[str, Any], monthly_analysis: List[Dict[str, Any]], output_path: Path, chart_path: Path):
    product = data.get("product", {})
    p_name = product.get("ACCOUNT_PRODUCT_NAME", "Product")
    asin = product.get("ASIN", "")

    analysis_period = (
        f"{month_name(monthly_analysis[0]['period'])} "
        f"to {month_name(monthly_analysis[-1]['period'])}"
        if monthly_analysis
        else "No completed-month data available"
    )

    lines = [
        "# Product Performance Executive Brief\n",
        f"## {p_name}\n",
        f"**ASIN:** `{asin}`\n",
        f"**Analysis period:** {analysis_period}\n",
        f"**Current month excluded:** {month_name(current_month())}\n",
        f"![Product Performance Timeline]({chart_path.name})\n",
        "# 1. EXECUTIVE BRIEF\n",
        generate_executive_brief(monthly_analysis),
        "\n---\n",
        build_six_month_analysis(monthly_analysis)
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    logging.info("Markdown generated: %s", output_path)


def main():
    input_path = "asin_[B0CW2XQNZT]_[allegra_24hr_adult_non_drowsy_antihistamine_tablet]_analysis.json"
    asin = input_path.split("[")[1].split("]")[0]
    
    with open(f"{PRODUCT_REPORTS_PATH}/{input_path}", "r", encoding="utf-8") as f:
        data = json.load(f)

    timeline = data.get("trend_analysis", {}).get("timeline", [])
    six_months = get_last_six_completed_months(timeline)

    monthly_analysis = [analyze_month(m) for m in six_months]
    chart_path = PRODUCT_REPORTS_PATH / f"{asin}.png"
    markdown_path = PRODUCT_REPORTS_PATH / f"{asin}.md"

    plot_product_performance(data, chart_path)
    generate_markdown(data, monthly_analysis, markdown_path, chart_path)

    p_name = data.get("product", {}).get("ACCOUNT_PRODUCT_NAME", "Unknown")
    print("\n" + "=" * 70 + "\nPRODUCT EXECUTIVE REPORT GENERATED\n" + "=" * 70)
    print(f"Product : {p_name}")
    print(f"ASIN    : {data.get('product', {}).get('ASIN', '')}")
    if six_months:
        month_range = (
            f"{month_name(six_months[0]['period'])} "
            f"→ {month_name(six_months[-1]['period'])}"
        )
    else:
        month_range = "No completed months available"

    print(f"Months  : {month_range}\n")
    print(f"Chart   : {chart_path}")
    print(f"Report  : {markdown_path}\n")
    print("No additional LLM call was made.\nNo additional JSON file was created.")
    print("=" * 70)


if __name__ == "__main__":
    main()