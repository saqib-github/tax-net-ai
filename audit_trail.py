"""
audit_trail.py
Computes a Tax Compliance Deviation Score (0–100) for every person
and generates human-readable XAI audit trails.

Score breakdown (raw points → normalised to 0-100):
  +30  monthly electricity bill > 50,000 PKR
  +25  vehicle engine CC > 1,800
  +20  property value > 5,000,000 PKR
  +15  tax return not filed
  +10  declared income < 500,000 but any luxury flag is active

SHAP per-feature importances from anomaly_scores.csv are embedded in each
report where available, giving auditors a ranked evidence list.

Run:  python audit_trail.py   (after gnn_model.py)
Out:  output/audit_report.json   output/audit_report.csv
"""

import os
import json
import pandas as pd
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────────────────

_MAX_RAW = 100  # sum of all point categories

def _to_float(val, default: float = 0.0) -> float:
    try:
        return float(val) if pd.notna(val) else default
    except (TypeError, ValueError):
        return default


def _tax_not_filed(row: pd.Series) -> bool:
    """Return True when the taxpayer has NOT filed a return."""
    val = str(row.get("tax_filed", "False")).strip().lower()
    return val not in ("true", "1", "yes")


def compute_deviation_score(row: pd.Series) -> tuple[float, list[dict]]:
    """
    Returns (normalised_score_0_to_100, red_flags_list).
    Each flag: { flag, evidence, points }
    """
    bill  = _to_float(row.get("monthly_electricity_bill"))
    cc    = _to_float(row.get("cc_engine"))
    pval  = _to_float(row.get("estimated_property_value"))
    inc   = _to_float(row.get("declared_annual_income"))
    paid  = _to_float(row.get("tax_paid"))
    unfiled = _tax_not_filed(row)

    raw   = 0
    flags = []

    if bill > 50_000:
        raw += 30
        flags.append({
            "flag":     "High Electricity Consumption",
            "evidence": f"Monthly bill = PKR {bill:,.0f}  (threshold > 50,000)",
            "points":   30,
        })

    if cc > 1_800:
        raw += 25
        flags.append({
            "flag":     "Luxury Vehicle Ownership",
            "evidence": f"Engine CC = {cc:.0f} cc  (threshold > 1,800 cc)",
            "points":   25,
        })

    if pval > 5_000_000:
        raw += 20
        flags.append({
            "flag":     "High-Value Real Estate",
            "evidence": f"Property value = PKR {pval:,.0f}  (threshold > 5,000,000)",
            "points":   20,
        })

    if unfiled:
        raw += 15
        flags.append({
            "flag":     "Tax Return Not Filed",
            "evidence": "No FBR tax return found in system",
            "points":   15,
        })

    any_luxury = bill > 50_000 or cc > 1_800 or pval > 5_000_000
    if inc < 500_000 and any_luxury:
        raw += 10
        flags.append({
            "flag":     "Income–Lifestyle Mismatch",
            "evidence": (
                f"Declared income PKR {inc:,.0f} is inconsistent "
                f"with detected luxury assets"
            ),
            "points":   10,
        })

    score = min(round((raw / _MAX_RAW) * 100, 1), 100.0)
    return score, flags


def risk_tier(score: float) -> str:
    if score >= 70:
        return "HIGH"
    if score >= 40:
        return "MEDIUM"
    return "LOW"


# ─────────────────────────────────────────────────────────────────────────────
# SHAP evidence (from anomaly_scores.csv if columns exist)
# ─────────────────────────────────────────────────────────────────────────────

_SHAP_COLS = {
    "shap_electricity_bill":  "Electricity Bill",
    "shap_vehicle_count":     "Vehicle Count",
    "shap_engine_cc":         "Engine CC",
    "shap_properties":        "Properties Owned",
    "shap_property_value":    "Property Value",
    "shap_declared_income":   "Declared Income",
    "shap_tax_paid":          "Tax Paid",
}


def extract_shap_summary(row: pd.Series) -> list[dict]:
    """Return top SHAP features sorted by magnitude, if columns present."""
    items = []
    for col, label in _SHAP_COLS.items():
        if col in row and pd.notna(row[col]):
            items.append({"feature": label, "shap_value": float(row[col])})
    items.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
    return items


# ─────────────────────────────────────────────────────────────────────────────
# Plain-English explanation
# ─────────────────────────────────────────────────────────────────────────────

_ACTIONS = {
    "HIGH":   "Refer immediately to FBR Enforcement Division for full field audit.",
    "MEDIUM": "Issue formal compliance notice; request documentation within 30 days.",
    "LOW":    "Flag for passive monitoring; reassess at next annual review.",
}

def build_explanation(row: pd.Series, score: float, flags: list[dict],
                      shap_items: list[dict]) -> str:
    tier   = risk_tier(score)
    name   = row.get("name", "Unknown")
    cnic   = row.get("cnic", "N/A")
    city   = row.get("city", "Unknown")

    lines = [
        f"{'─'*62}",
        f"  AUDIT REPORT",
        f"  Name   : {name}",
        f"  CNIC   : {cnic}",
        f"  City   : {city}",
        f"  Score  : {score}/100   Risk Tier: {tier}",
        f"{'─'*62}",
        "",
        "  WHY FLAGGED:",
    ]
    if flags:
        for f in flags:
            lines.append(f"    [{f['points']:>2} pts]  {f['flag']}")
            lines.append(f"             {f['evidence']}")
    else:
        lines.append("    No red flags triggered.")

    if shap_items:
        lines += ["", "  ML FEATURE IMPORTANCE (SHAP — top drivers):"]
        for item in shap_items[:4]:
            direction = "↑ increases" if item["shap_value"] > 0 else "↓ decreases"
            lines.append(
                f"    {item['feature']:<22}  {direction} risk  "
                f"(SHAP={item['shap_value']:+.4f})"
            )

    lines += [
        "",
        f"  RECOMMENDED ACTION:",
        f"    {_ACTIONS[tier]}",
        "",
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  FBR Tax Net — Audit Trail Generator")
    print("=" * 60)

    print("\n[1/4] Loading master_persons.csv …")
    master = pd.read_csv("output/master_persons.csv")

    print("[2/4] Loading anomaly_scores.csv …")
    anomaly = pd.read_csv("output/anomaly_scores.csv")

    merged = master.merge(
        anomaly.drop(columns=["name"], errors="ignore"),
        on="cnic", how="left",
    )

    print("[3/4] Computing deviation scores + building audit trails …")
    records = []
    for _, row in merged.iterrows():
        score, flags  = compute_deviation_score(row)
        shap_items    = extract_shap_summary(row)
        explanation   = build_explanation(row, score, flags, shap_items)

        records.append({
            "cnic":                     row.get("cnic"),
            "name":                     row.get("name"),
            "city":                     row.get("city"),
            "deviation_score":          score,
            "risk_tier":                risk_tier(score),
            "anomaly_score_gnn":        round(_to_float(row.get("anomaly_score")), 4),
            "predicted_anomaly":        int(_to_float(row.get("predicted_label"))),
            "red_flags":                flags,
            "shap_top_features":        shap_items[:4],
            "explanation":              explanation,
            # Evidence values
            "monthly_electricity_bill":    row.get("monthly_electricity_bill"),
            "cc_engine":                   row.get("cc_engine"),
            "estimated_property_value":    row.get("estimated_property_value"),
            "tax_filed":                   row.get("tax_filed"),
            "declared_annual_income":      row.get("declared_annual_income"),
            "tax_paid":                    row.get("tax_paid"),
        })

    audit_df = (
        pd.DataFrame(records)
        .sort_values("deviation_score", ascending=False)
        .reset_index(drop=True)
    )

    os.makedirs("output", exist_ok=True)

    # JSON — full detail
    with open("output/audit_report.json", "w", encoding="utf-8") as f:
        json.dump(audit_df.to_dict(orient="records"), f, indent=2, default=str)

    # CSV — flat (drop nested list columns)
    flat_df = audit_df.drop(columns=["red_flags", "shap_top_features", "explanation"])
    flat_df.to_csv("output/audit_report.csv", index=False)

    # ── Risk tier distribution ────────────────────────────────────────────
    tier_counts = audit_df["risk_tier"].value_counts()

    print("\n── Risk Tier Distribution ──────────────────────────────")
    total = len(audit_df)
    for tier in ["HIGH", "MEDIUM", "LOW"]:
        cnt = tier_counts.get(tier, 0)
        bar = "█" * (cnt // 5)
        print(f"  {tier:<8}: {cnt:>4} / {total}  {bar}")

    # ── Top 10 terminal output ───────────────────────────────────────────
    print("\n[4/4] Top 10 Highest-Risk Individuals:\n")
    for _, row in audit_df.head(10).iterrows():
        print(row["explanation"])

    print("✓ audit_report.json and audit_report.csv saved to output/")


if __name__ == "__main__":
    main()
