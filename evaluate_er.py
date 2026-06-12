"""
evaluate_er.py
Scores the pipeline against the synthetic ground truth.

1. Entity resolution — the hackathon's first evaluation criterion:
   precision / recall / F1 of predicted WAPDA→person links vs truth,
   reported separately for:
     • exact-CNIC joins (sanity check, should be perfect)
     • the hard fuzzy subset (CNIC missing; Urdu script; typos)
2. Detection — do the Deviation Score and the GNN actually recover the
   seeded high-net-worth non-compliant individuals?

The resolver never reads the ground truth; this script only grades it.

Run:  python evaluate_er.py    (after audit_trail.py — ER metrics alone
                                work right after entity_resolution.py)
Out:  output/er_metrics.json
"""

import json
import os
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score


def prf(tp: int, n_pred: int, n_true: int) -> dict:
    precision = tp / n_pred if n_pred else 0.0
    recall    = tp / n_true if n_true else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "true_positives": tp,
        "predicted":      n_pred,
        "actual":         n_true,
        "precision":      round(precision, 4),
        "recall":         round(recall, 4),
        "f1":             round(f1, 4),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 1. Entity-resolution metrics
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_entity_resolution() -> dict:
    truth = pd.read_csv("data/ground_truth_links.csv", dtype=str)
    truth = truth[truth["source_db"] == "wapda"]
    # Orphan records (renters/shops) have an empty truth CNIC — they have
    # no counterpart, so any link the resolver makes is a false positive.
    truth_map = {
        rid: (cnic if isinstance(cnic, str) and cnic else None)
        for rid, cnic in zip(truth["record_id"], truth["cnic"])
    }

    wapda_raw = pd.read_csv("data/wapda.csv", dtype=str)
    hard_ids  = set(wapda_raw.loc[wapda_raw["cnic"].isna(), "record_id"])

    pred = pd.read_csv("output/er_links.csv", dtype=str)
    pred_pairs = {
        (rid, cnic)
        for rid, cnic in zip(pred["wapda_record_id"], pred["predicted_cnic"])
    }

    def subset_metrics(record_ids: set) -> dict:
        true_pairs = {
            (rid, truth_map[rid]) for rid in record_ids if truth_map.get(rid)
        }
        sub_pred = {(rid, c) for rid, c in pred_pairs if rid in record_ids}
        tp = len(sub_pred & true_pairs)
        m  = prf(tp, len(sub_pred), len(true_pairs))
        m["decoys_in_subset"] = sum(1 for rid in record_ids if not truth_map.get(rid))
        return m

    easy_ids = set(truth_map) - hard_ids
    return {
        "exact_cnic_join":    subset_metrics(easy_ids),
        "fuzzy_missing_cnic": subset_metrics(hard_ids),
        "overall_wapda":      subset_metrics(set(truth_map)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. Detection metrics (flags vs seeded non-compliant HNW individuals)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_detection() -> dict | None:
    if not os.path.exists("output/audit_report.csv"):
        return None

    gt    = pd.read_csv("data/ground_truth_persons.csv", dtype={"cnic": str})
    audit = pd.read_csv("output/audit_report.csv", dtype={"cnic": str})
    df    = gt.merge(audit, on="cnic", how="inner")

    y_true = df["is_hnw"].astype(bool).astype(int)

    def scored(y_pred) -> dict:
        y_pred = pd.Series(y_pred).astype(int)
        return {
            "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
            "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
            "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
            "flagged":   int(y_pred.sum()),
        }

    out = {
        "n_evaluated":            len(df),
        "n_true_non_compliant":   int(y_true.sum()),
        "deviation_score_medium_plus": scored(df["deviation_score"] >= 40),
        "deviation_score_high_only":   scored(df["risk_tier"] == "HIGH"),
    }
    if "predicted_anomaly" in df.columns:
        out["gnn_predicted_anomaly"] = scored(df["predicted_anomaly"].fillna(0))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def _print_block(title: str, m: dict):
    print(f"\n  {title}")
    print(f"    precision : {m['precision']:.2%}")
    print(f"    recall    : {m['recall']:.2%}")
    print(f"    F1        : {m['f1']:.2%}")


def main():
    print("=" * 60)
    print("  FBR Tax Net — Pipeline Evaluation vs Ground Truth")
    print("=" * 60)

    print("\n[1/2] Entity-resolution precision & recall …")
    er = evaluate_entity_resolution()
    _print_block("Exact CNIC joins (sanity check)", er["exact_cnic_join"])
    hard = er["fuzzy_missing_cnic"]
    _print_block(
        f"Fuzzy linkage — missing CNIC, Urdu script, typos, honorifics "
        f"({hard['actual']} linkable + {hard['decoys_in_subset']} decoys)", hard)
    _print_block("Overall WAPDA linkage", er["overall_wapda"])

    print("\n[2/2] Detection quality vs seeded non-compliant HNW …")
    det = evaluate_detection()
    if det is None:
        print("  audit_report.csv not found — run audit_trail.py first "
              "for detection metrics.")
    else:
        print(f"  Evaluated persons        : {det['n_evaluated']}")
        print(f"  True non-compliant (HNW) : {det['n_true_non_compliant']}")
        _print_block("Deviation score ≥ 40 (MEDIUM+HIGH)",
                     det["deviation_score_medium_plus"])
        _print_block("Risk tier HIGH only", det["deviation_score_high_only"])
        if "gnn_predicted_anomaly" in det:
            _print_block("GNN predicted anomaly", det["gnn_predicted_anomaly"])

    metrics = {"entity_resolution": er, "detection": det}
    os.makedirs("output", exist_ok=True)
    with open("output/er_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n✓ er_metrics.json saved to output/")


if __name__ == "__main__":
    main()
