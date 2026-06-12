"""
entity_resolution.py
Cross-database entity resolution using the recordlinkage library.

Strategy
────────
1. Normalise unstructured Urdu/English mixed text:
     • transliterate Urdu script → Latin   ("احمد خان" → "ahmed khan")
     • token-sort names so word order stops mattering
       ("Khan, Ahmed" and "Ahmed Khan" → "ahmed khan")
2. Records with a CNIC present → exact CNIC join (deterministic match).
3. WAPDA records with missing CNIC → probabilistic linkage:
     block on city, Jaro-Winkler on token-sorted name (≥ threshold),
     address similarity as tie-breaker, one-to-one best-match assignment.
4. Merge all four databases into one unified master_persons.csv and
   export the predicted links for precision/recall evaluation.

Run:  python entity_resolution.py   (after generate_data.py)
Out:  output/master_persons.csv
      output/er_links.csv           (predicted WAPDA links + scores)
"""

import os
import re
import pandas as pd
import recordlinkage

from urdu_text import transliterate, contains_urdu, HONORIFIC_STOPWORDS

JW_THRESHOLD = 0.90          # min token-sorted-name similarity to accept a link
NAME_WEIGHT, ADDR_WEIGHT = 0.7, 0.3   # tie-breaker blend


# ─────────────────────────────────────────────────────────────────────────────
# Text normalisation (Urdu/English mixed → canonical Latin)
# ─────────────────────────────────────────────────────────────────────────────

def normalize_text(text) -> str:
    """
    Transliterate Urdu, lowercase, strip punctuation, drop honorifics
    ("Haji"/"Syed"/"Mian"/… add no identity signal, only noise).
    """
    if pd.isna(text):
        return ""
    latin = transliterate(str(text)).lower()
    latin = re.sub(r"[^a-z0-9 ]+", " ", latin)
    tokens = [t for t in latin.split() if t not in HONORIFIC_STOPWORDS]
    return " ".join(tokens)


def token_sort(text: str) -> str:
    """Alphabetically sort tokens → word order becomes irrelevant."""
    return " ".join(sorted(text.split()))


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise CNIC and city; add canonical name/address columns."""
    df = df.copy()
    df["cnic"] = df["cnic"].astype(str).str.strip()
    df.loc[df["cnic"].isin(["nan", "None", ""]), "cnic"] = pd.NA
    df["city"]        = df["city"].str.strip().str.lower()
    df["name_norm"]   = df["name"].map(normalize_text)
    df["name_sorted"] = df["name_norm"].map(token_sort)
    if "address" in df.columns:
        df["address_norm"] = df["address"].map(normalize_text)
    else:
        df["address_norm"] = ""
    return df


def load_databases():
    excise = _prep(pd.read_csv("data/excise.csv",   dtype=str))
    fbr    = _prep(pd.read_csv("data/fbr.csv",      dtype=str))
    wapda  = _prep(pd.read_csv("data/wapda.csv",    dtype=str))
    prop   = _prep(pd.read_csv("data/property.csv", dtype=str))
    return excise, fbr, wapda, prop


# ─────────────────────────────────────────────────────────────────────────────
# recordlinkage fuzzy match: left ↔ right on name (+ address tie-break)
# ─────────────────────────────────────────────────────────────────────────────

def fuzzy_link(
    left: pd.DataFrame,
    right: pd.DataFrame,
    jw_threshold: float = JW_THRESHOLD,
) -> dict:
    """
    Block on city, score candidate pairs with Jaro-Winkler on the
    token-sorted name plus address similarity as a tie-breaker.
    Returns {left_row_idx: (right_row_idx, name_sim, addr_sim)} —
    one-to-one, each row assigned to its highest-scoring counterpart.
    """
    indexer = recordlinkage.Index()
    indexer.block("city")
    candidate_pairs = indexer.index(left, right)

    if len(candidate_pairs) == 0:
        return {}

    compare = recordlinkage.Compare()
    compare.string("name_sorted",  "name_sorted",  method="jarowinkler", label="name_sim")
    compare.string("address_norm", "address_norm", method="jarowinkler", label="addr_sim")
    features = compare.compute(candidate_pairs, left, right)

    features["combined"] = (
        NAME_WEIGHT * features["name_sim"] + ADDR_WEIGHT * features["addr_sim"]
    )
    matched = features[features["name_sim"] >= jw_threshold]
    if matched.empty:
        return {}

    # Greedy one-to-one assignment: best combined score wins each row
    matched = matched.sort_values("combined", ascending=False)
    matched = matched[~matched.index.get_level_values(0).duplicated(keep="first")]
    matched = matched[~matched.index.get_level_values(1).duplicated(keep="first")]

    return {
        int(li): (int(ri), float(r["name_sim"]), float(r["addr_sim"]))
        for (li, ri), (_, r) in zip(matched.index, matched.iterrows())
    }


# ─────────────────────────────────────────────────────────────────────────────
# Unified master builder
# ─────────────────────────────────────────────────────────────────────────────

def build_master(excise, fbr, wapda, prop):
    """
    Anchor on excise (always has CNIC).
    For each other DB:
      - CNIC present  → exact join
      - CNIC missing  → recordlinkage fuzzy name match (WAPDA only)
    Returns (master_df, er_links_df).
    """

    # ── Index each DB by CNIC for O(1) lookups ──────────────────────────────
    fbr_by_cnic   = fbr.set_index("cnic")
    wapda_by_cnic = wapda.dropna(subset=["cnic"]).set_index("cnic")
    prop_by_cnic  = prop.set_index("cnic")

    # ── Pre-compute fuzzy match for WAPDA rows that lack CNIC ───────────────
    wapda_no_cnic = wapda[wapda["cnic"].isna()].reset_index(drop=True)
    n_urdu = wapda_no_cnic["name"].map(contains_urdu).sum()
    print(f"  Fuzzy-linking {len(wapda_no_cnic)} WAPDA records missing CNIC "
          f"({n_urdu} in Urdu script) …")
    fuzzy_map = fuzzy_link(excise.reset_index(drop=True), wapda_no_cnic)
    print(f"  Fuzzy links accepted: {len(fuzzy_map)}")

    # fuzzy_map: excise row idx → (wapda_no_cnic row idx, name_sim, addr_sim)
    fuzzy_cnic_to_wapda: dict = {}
    for exc_idx, (wapda_idx, name_sim, addr_sim) in fuzzy_map.items():
        exc_cnic = excise.iloc[exc_idx]["cnic"]
        fuzzy_cnic_to_wapda[exc_cnic] = (wapda_no_cnic.iloc[wapda_idx], name_sim, addr_sim)

    # ── Build one row per unique CNIC ────────────────────────────────────────
    rows, link_rows = [], []
    for _, e in excise.iterrows():
        cnic = e["cnic"]
        if pd.isna(cnic):
            continue

        r = {
            "cnic":                    cnic,
            "name":                    e["name"],
            "city":                    e["city"].title(),
            "address":                 e.get("address", ""),
            "vehicle_registration_no": e.get("vehicle_registration_no", ""),
            "cc_engine":               e.get("cc_engine"),
            "vehicle_count":           e.get("vehicle_count"),
        }

        # FBR
        if cnic in fbr_by_cnic.index:
            f = fbr_by_cnic.loc[cnic]
            r["declared_annual_income"] = f.get("declared_annual_income")
            r["tax_filed"]              = f.get("tax_filed")
            r["tax_paid"]               = f.get("tax_paid")
            r["src_fbr"]                = True
        else:
            r["declared_annual_income"] = None
            r["tax_filed"]              = None
            r["tax_paid"]               = None
            r["src_fbr"]                = False

        # WAPDA — exact CNIC first, then fuzzy fallback
        if cnic in wapda_by_cnic.index:
            w = wapda_by_cnic.loc[cnic]
            r["monthly_electricity_bill"] = w.get("monthly_electricity_bill")
            r["wapda_link_method"]        = "exact_cnic"
            r["src_wapda"]                = True
            link_rows.append({
                "wapda_record_id": w.get("record_id"),
                "predicted_cnic":  cnic,
                "method":          "exact_cnic",
                "name_sim":        1.0,
                "addr_sim":        1.0,
                "wapda_name_raw":  w.get("name"),
            })
        elif cnic in fuzzy_cnic_to_wapda:
            w, name_sim, addr_sim = fuzzy_cnic_to_wapda[cnic]
            r["monthly_electricity_bill"] = w.get("monthly_electricity_bill")
            r["wapda_link_method"]        = "fuzzy_name"
            r["src_wapda"]                = True
            link_rows.append({
                "wapda_record_id": w.get("record_id"),
                "predicted_cnic":  cnic,
                "method":          "fuzzy_name",
                "name_sim":        round(name_sim, 4),
                "addr_sim":        round(addr_sim, 4),
                "wapda_name_raw":  w.get("name"),
            })
        else:
            r["monthly_electricity_bill"] = None
            r["wapda_link_method"]        = "none"
            r["src_wapda"]                = False

        # Property
        if cnic in prop_by_cnic.index:
            p = prop_by_cnic.loc[cnic]
            r["properties_owned"]         = p.get("properties_owned")
            r["estimated_property_value"] = p.get("estimated_property_value")
            r["src_property"]             = True
        else:
            r["properties_owned"]         = None
            r["estimated_property_value"] = None
            r["src_property"]             = False

        # Summarise linked sources
        sources = ["excise"]
        if r["src_fbr"]:      sources.append("fbr")
        if r["src_wapda"]:    sources.append("wapda")
        if r["src_property"]: sources.append("property")
        r["data_sources_matched"] = "|".join(sources)

        rows.append(r)

    master = pd.DataFrame(rows).drop(columns=["src_fbr", "src_wapda", "src_property"])

    # Cast numeric columns
    num_cols = [
        "cc_engine", "vehicle_count", "declared_annual_income",
        "tax_paid", "monthly_electricity_bill",
        "properties_owned", "estimated_property_value",
    ]
    for col in num_cols:
        master[col] = pd.to_numeric(master[col], errors="coerce")

    # Normalise tax_filed boolean
    master["tax_filed"] = (
        master["tax_filed"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )

    return master, pd.DataFrame(link_rows)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  FBR Tax Net — Entity Resolution")
    print("=" * 60)

    print("\n[1/3] Loading databases …")
    excise, fbr, wapda, prop = load_databases()
    for tag, df in [("Excise", excise), ("FBR", fbr), ("WAPDA", wapda), ("Property", prop)]:
        n_urdu = df["name"].map(contains_urdu).sum()
        extra  = f"  ({n_urdu} Urdu/mixed-script names)" if n_urdu else ""
        print(f"  {tag:<10}: {len(df)} rows{extra}")

    print("\n[2/3] Resolving entities …")
    master, er_links = build_master(excise, fbr, wapda, prop)

    print("\n[3/3] Saving master_persons.csv + er_links.csv …")
    os.makedirs("output", exist_ok=True)
    master.to_csv("output/master_persons.csv", index=False)
    er_links.to_csv("output/er_links.csv", index=False)

    # Report
    total     = len(master)
    full_link = (master["data_sources_matched"].str.count(r"\|") == 3).sum()  # all 4 DBs
    wapda_any = master["data_sources_matched"].str.contains("wapda").sum()
    fuzzy_n   = (master["wapda_link_method"] == "fuzzy_name").sum()

    print("\n── Entity Resolution Summary ───────────────────────────")
    print(f"  Unique resolved persons : {total}")
    print(f"  Linked to all 4 DBs     : {full_link} ({full_link/total:.0%})")
    print(f"  WAPDA linked (any)      : {wapda_any}  (fuzzy: {fuzzy_n})")

    src_dist = master["data_sources_matched"].str.split("|").apply(len).value_counts().sort_index()
    for n_src, cnt in src_dist.items():
        bar = "▓" * (cnt // 5)
        print(f"    {n_src} sources : {cnt:>4}  {bar}")

    # Show transliteration doing real work
    fuzzy_urdu = er_links[
        (er_links["method"] == "fuzzy_name")
        & er_links["wapda_name_raw"].map(contains_urdu)
    ]
    if not fuzzy_urdu.empty:
        print(f"\n  Urdu-script records linked WITHOUT a CNIC ({len(fuzzy_urdu)}):")
        print(fuzzy_urdu.head(5)[["wapda_record_id", "wapda_name_raw",
                                  "predicted_cnic", "name_sim"]].to_string(index=False))

    print("\n  Top 5 rows:")
    print(master.head(5)[["cnic", "name", "city", "data_sources_matched"]].to_string(index=False))
    print("\n✓ master_persons.csv + er_links.csv saved to output/")


if __name__ == "__main__":
    main()
