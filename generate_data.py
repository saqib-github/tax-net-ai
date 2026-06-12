"""
generate_data.py
Synthetic Pakistani civic data generator for FBR Tax Net Broadening.

Produces 500 citizens with linked records across 4 government databases.
30% are seeded as high-net-worth but deliberately non-compliant.

Realism injected on purpose (the entity-resolution pipeline must undo it):
  • Each database spells the same person's name differently
    ("Ahmed Khan" / "A. Khan" / "Khan, Ahmed" …).
  • ~25% of WAPDA names and ~15% of Property names are written in Urdu
    script or mixed Urdu/English — like scanned paper records.
  • ~12% of WAPDA records are missing the CNIC entirely.
  • Addresses are unstructured free text, sometimes Urdu-mixed.

Ground truth (true record→person mapping) is exported separately so the
entity-resolution step can be scored with precision/recall — the resolver
itself never reads it.

Run:  python generate_data.py
Out:  data/excise.csv  data/fbr.csv  data/wapda.csv  data/property.csv
      data/ground_truth_persons.csv  data/ground_truth_links.csv
"""

import os
import random
import numpy as np
import pandas as pd

from urdu_text import (
    FIRST_NAMES_URDU, LAST_NAMES_URDU, ADDRESS_WORDS_URDU, HONORIFICS_URDU,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

N_PERSONS    = 500
HNW_FRACTION = 0.30
CITIES = [
    "Lahore", "Karachi", "Islamabad", "Rawalpindi",
    "Peshawar", "Quetta", "Multan", "Faisalabad",
]
AREAS = [
    "Gulberg", "DHA Phase 5", "Model Town", "Johar Town", "Bahria Town",
    "Satellite Town", "F-7 Markaz", "Clifton Block 2", "Hayatabad Phase 1",
    "Cantt", "Wapda Town", "Garden Town",
]

# Share of records rendered in Urdu / mixed script per database
WAPDA_URDU_FRACTION     = 0.25  # full Urdu name  e.g. "احمد خان"
PROPERTY_MIXED_FRACTION = 0.15  # mixed script    e.g. "Ahmed خان"
WAPDA_MISSING_CNIC      = 0.12  # old paper records → name-only linkage
WAPDA_TYPO_FRACTION     = 0.12  # clerk transcription errors e.g. "Ahemd Khan"
WAPDA_HONORIFIC_FRACTION = 0.08 # prefix noise e.g. "Haji Ahmed Khan" / "حاجی احمد خان"
N_ORPHAN_WAPDA          = 25    # bills with NO counterpart in any other DB
                                # (renters, shops) — linking one is a false positive

# ── Pakistani name pools (Latin spellings; Urdu via urdu_text gazetteer) ─────
FIRST_NAMES = list(FIRST_NAMES_URDU.keys())
LAST_NAMES  = list(LAST_NAMES_URDU.keys())

# Six distinct ways to spell the same person's name across databases
_VARIANTS = [
    lambda fn, ln: f"{fn} {ln}",           # Ahmed Khan  — canonical
    lambda fn, ln: f"{fn[0]}. {ln}",       # A. Khan
    lambda fn, ln: f"{ln}, {fn}",          # Khan, Ahmed
    lambda fn, ln: f"{fn} {ln[0]}.",       # Ahmed K.
    lambda fn, ln: f"{ln} {fn}",           # Khan Ahmed
    lambda fn, ln: f"{fn.lower()} {ln}",   # ahmed Khan
]


def name_variant(fn: str, ln: str, slot: int) -> str:
    """Return the deterministic name variant for database `slot` (0-5)."""
    return _VARIANTS[slot % len(_VARIANTS)](fn, ln)


def name_urdu(fn: str, ln: str) -> str:
    """Full Urdu-script rendering, e.g. 'احمد خان'."""
    return f"{FIRST_NAMES_URDU[fn]} {LAST_NAMES_URDU[ln]}"


def name_mixed(fn: str, ln: str) -> str:
    """Mixed-script rendering, e.g. 'Ahmed خان'."""
    return f"{fn} {LAST_NAMES_URDU[ln]}"


def inject_typo(name: str) -> str:
    """1–2 random character edits — clerk transcription errors."""
    def one_edit(s: str) -> str:
        alpha = [i for i, ch in enumerate(s) if ch.isalpha()]
        if len(alpha) < 3:
            return s
        op = random.choice(["transpose", "delete", "duplicate"])
        if op == "transpose":
            pos = [i for i in alpha[:-1] if i + 1 < len(s) and s[i + 1].isalpha()]
            if not pos:
                return s
            i = random.choice(pos)
            return s[:i] + s[i + 1] + s[i] + s[i + 2:]
        i = random.choice(alpha)
        if op == "delete":
            return s[:i] + s[i + 1:]
        return s[:i] + s[i] + s[i:]          # duplicate

    name = one_edit(name)
    if random.random() < 0.40:               # sometimes two errors
        name = one_edit(name)
    return name


def maybe_honorific(name: str, urdu: bool) -> str:
    """Occasionally prefix an honorific — matching noise the resolver strips."""
    if random.random() >= WAPDA_HONORIFIC_FRACTION:
        return name
    if urdu:
        return f"{random.choice(list(HONORIFICS_URDU.values()))} {name}"
    return f"{random.choice(list(HONORIFICS_URDU.keys()))} {name}"


# ── Address renderers (same home, different clerks) ──────────────────────────

def address_full(p) -> str:
    return f"House {p['house_no']}, Street {p['street_no']}, {p['area']}, {p['city']}"


def address_abbrev(p) -> str:
    return f"H.No {p['house_no']}, St {p['street_no']}, {p['area']}"


def address_urdu(p) -> str:
    """Urdu structural words, Latin area/city — typical scanned utility record."""
    house  = ADDRESS_WORDS_URDU["House"]
    number = ADDRESS_WORDS_URDU["Number"]
    street = ADDRESS_WORDS_URDU["Street"]
    return f"{house} {number} {p['house_no']}، {street} {p['street_no']}، {p['area']}، {p['city']}"


# ── CNIC generator — real FBR display format: PPDDD-SSSSSSS-G ────────────────
_used_cnics: set = set()

def generate_cnic() -> str:
    """
    13-digit Pakistani CNIC in the dashed display format, e.g. 35201-1234567-1.
    Layout: PP (province 01-07) + DDD (district) — SSSSSSS (serial) — G (gender).
    Keeping the dashes also forces every downstream CSV reader to treat the
    CNIC as a string (no leading-zero loss).
    """
    while True:
        province = random.randint(1, 7)
        district = random.randint(100, 999)
        serial   = random.randint(1_000_000, 9_999_999)
        gender   = random.choice([1, 2])
        cnic = f"{province:02d}{district:03d}-{serial:07d}-{gender}"
        digits = cnic.replace("-", "")
        assert len(digits) == 13, f"CNIC length error: {cnic}"
        if cnic not in _used_cnics:
            _used_cnics.add(cnic)
            return cnic


# ── Unique vehicle registration numbers (no accidental node merges) ──────────
_used_regs: set = set()

def generate_reg(city: str) -> str:
    code = city[:3].upper()
    while True:
        reg = f"{code}-{random.randint(1000, 9999)}"
        if reg not in _used_regs:
            _used_regs.add(reg)
            return reg


# ── Realistic income distribution ────────────────────────────────────────────
def sample_income(is_hnw: bool) -> int:
    """
    Log-normal income: realistic right-skewed distribution.
    HNW actual income is 2-20M but they declare only a fraction.
    """
    if is_hnw:
        # Real income 2M–20M; we record what they *declare* later in fbr
        return int(np.random.lognormal(mean=14.8, sigma=0.6))  # ~2.9M median
    return int(np.random.lognormal(mean=13.0, sigma=0.7))      # ~440k median


# ─────────────────────────────────────────────────────────────────────────────
# Person spine
# ─────────────────────────────────────────────────────────────────────────────

def build_persons(n: int) -> pd.DataFrame:
    records = []
    for i in range(n):
        fn, ln  = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
        is_hnw  = i < int(n * HNW_FRACTION)
        records.append({
            "person_id":    i,
            "cnic":         generate_cnic(),
            "first_name":   fn,
            "last_name":    ln,
            "city":         random.choice(CITIES),
            "area":         random.choice(AREAS),
            "house_no":     random.randint(1, 999),
            "street_no":    random.randint(1, 60),
            "is_hnw":       is_hnw,
            "true_income":  sample_income(is_hnw),  # ground truth, not given to resolver
        })
    df = pd.DataFrame(records).sample(frac=1, random_state=SEED).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Database generators
# ─────────────────────────────────────────────────────────────────────────────

def generate_excise(persons: pd.DataFrame) -> pd.DataFrame:
    """
    Excise & Taxation DB — vehicle registrations.
    HNW: 2-4 vehicles, ≥1 high-CC. Others: 0-2 economy vehicles.
    """
    rows = []
    for i, (_, p) in enumerate(persons.iterrows()):
        if p["is_hnw"]:
            count   = random.randint(2, 4)
            cc_pool = [1800, 2000, 3000]
        else:
            count   = random.randint(0, 2)
            cc_pool = [800, 1000, 1300]

        # Max engine CC across all vehicles owned
        cc  = random.choice(cc_pool) if count > 0 else 0
        reg = generate_reg(p["city"]) if count > 0 else ""

        rows.append({
            "record_id":               f"EXC-{i:04d}",
            "cnic":                    p["cnic"],
            "name":                    name_variant(p["first_name"], p["last_name"], 0),
            "address":                 address_full(p),
            "city":                    p["city"],
            "vehicle_registration_no": reg,
            "cc_engine":               cc,
            "vehicle_count":           count,
            "_true_cnic":              p["cnic"],
            "_true_person_id":         p["person_id"],
        })
    return pd.DataFrame(rows)


def generate_fbr(persons: pd.DataFrame) -> pd.DataFrame:
    """
    FBR DB — tax declarations.
    HNW non-compliant: low declared income, usually not filed or zero paid.
    """
    rows = []
    for i, (_, p) in enumerate(persons.iterrows()):
        if p["is_hnw"]:
            # Under-declare drastically — or don't file at all
            declared = random.randint(150_000, 500_000)
            filed    = random.choices([False, True], weights=[0.70, 0.30])[0]
            paid     = 0 if not filed else random.randint(0, 3_000)
        else:
            declared = int(p["true_income"] * random.uniform(0.85, 1.05))  # mostly honest
            filed    = random.choices([True, False], weights=[0.80, 0.20])[0]
            rate     = random.uniform(0.05, 0.20)
            paid     = int(declared * rate) if filed else 0

        rows.append({
            "record_id":              f"FBR-{i:04d}",
            "cnic":                   p["cnic"],
            "name":                   name_variant(p["first_name"], p["last_name"], 1),
            "address":                address_abbrev(p),
            "city":                   p["city"],
            "declared_annual_income": declared,
            "tax_filed":              filed,
            "tax_paid":               paid,
            "_true_cnic":             p["cnic"],
            "_true_person_id":        p["person_id"],
        })
    return pd.DataFrame(rows)


def generate_wapda(persons: pd.DataFrame) -> pd.DataFrame:
    """
    WAPDA electricity DB — the messy one.
    HNW: 80k–400k PKR/month.  Normal: 5k–50k.
    ~12% of records missing CNIC (old paper records → name-only linkage)
    ~25% of names in Urdu script, plus typos, honorific prefixes, and
    orphan accounts (renters/shops with no counterpart anywhere else).
    """
    rows = []
    for i, (_, p) in enumerate(persons.iterrows()):
        bill = (
            random.randint(80_000, 400_000) if p["is_hnw"]
            else random.randint(5_000, 50_000)
        )
        cnic_val = None if random.random() < WAPDA_MISSING_CNIC else p["cnic"]

        urdu = random.random() < WAPDA_URDU_FRACTION
        if urdu:
            name    = name_urdu(p["first_name"], p["last_name"])
            address = address_urdu(p)
        else:
            name    = name_variant(p["first_name"], p["last_name"], 2)
            if random.random() < WAPDA_TYPO_FRACTION:
                name = inject_typo(name)
            address = address_full(p)
        name = maybe_honorific(name, urdu)

        rows.append({
            "record_id":                f"WPD-{i:04d}",
            "cnic":                     cnic_val,
            "name":                     name,
            "address":                  address,
            "city":                     p["city"],
            "monthly_electricity_bill": bill,
            "_true_cnic":               p["cnic"],
            "_true_person_id":          p["person_id"],
        })

    # Orphan accounts — consumers outside the excise/FBR/property universe.
    # The resolver must leave these unlinked; matching one is a false positive.
    n = len(persons)
    for j in range(N_ORPHAN_WAPDA):
        fake = {
            "house_no":  random.randint(1, 999),
            "street_no": random.randint(1, 60),
            "area":      random.choice(AREAS),
            "city":      random.choice(CITIES),
        }
        fn, ln = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
        urdu   = random.random() < WAPDA_URDU_FRACTION
        if urdu:
            name, address = name_urdu(fn, ln), address_urdu(fake)
        else:
            name, address = name_variant(fn, ln, 2), address_full(fake)

        rows.append({
            "record_id":                f"WPD-{n + j:04d}",
            "cnic":                     generate_cnic() if random.random() < 0.40 else None,
            "name":                     name,
            "address":                  address,
            "city":                     fake["city"],
            "monthly_electricity_bill": random.randint(5_000, 60_000),
            "_true_cnic":               "",      # no true counterpart
            "_true_person_id":          -1,
        })
    return pd.DataFrame(rows)


def generate_property(persons: pd.DataFrame) -> pd.DataFrame:
    """
    Property Registration DB.
    HNW: 2-6 properties, value 5M–50M PKR.  Others: 0-2 properties.
    ~15% of names in mixed Urdu/English script.
    """
    rows = []
    for i, (_, p) in enumerate(persons.iterrows()):
        if p["is_hnw"]:
            count = random.randint(2, 6)
            value = random.randint(5_000_000, 50_000_000)
        else:
            count = random.randint(0, 2)
            value = random.randint(300_000, 5_000_000)

        if random.random() < PROPERTY_MIXED_FRACTION:
            name = name_mixed(p["first_name"], p["last_name"])
        else:
            name = name_variant(p["first_name"], p["last_name"], 3)

        rows.append({
            "record_id":                f"PRP-{i:04d}",
            "cnic":                     p["cnic"],
            "name":                     name,
            "address":                  address_abbrev(p),
            "city":                     p["city"],
            "properties_owned":         count,
            "estimated_property_value": value,
            "_true_cnic":               p["cnic"],
            "_true_person_id":          p["person_id"],
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Ground truth exporters (for evaluation only — never read by the resolver)
# ─────────────────────────────────────────────────────────────────────────────

def export_ground_truth(persons: pd.DataFrame, dbs: dict) -> None:
    gt_persons = persons[[
        "person_id", "cnic", "first_name", "last_name",
        "city", "is_hnw", "true_income",
    ]].copy()
    gt_persons["full_name"] = gt_persons["first_name"] + " " + gt_persons["last_name"]
    gt_persons.to_csv("data/ground_truth_persons.csv", index=False)

    link_rows = []
    for source, df in dbs.items():
        for _, row in df.iterrows():
            link_rows.append({
                "record_id": row["record_id"],
                "source_db": source,
                "cnic":      row["_true_cnic"],     # "" → orphan, no counterpart
                "person_id": row["_true_person_id"],
            })
    pd.DataFrame(link_rows).to_csv("data/ground_truth_links.csv", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  FBR Tax Net — Synthetic Data Generator")
    print("=" * 60)

    print(f"\n[1/6] Building {N_PERSONS} person records …")
    persons = build_persons(N_PERSONS)
    hnw_n = persons["is_hnw"].sum()
    print(f"  Total : {len(persons)}  |  HNW (non-compliant seed) : {hnw_n} ({hnw_n/len(persons):.0%})")

    print("[2/6] Generating Excise DB …")
    excise_df = generate_excise(persons)

    print("[3/6] Generating FBR DB …")
    fbr_df = generate_fbr(persons)
    unfiled = (fbr_df["tax_filed"] == False).sum()
    print(f"  Tax not filed : {unfiled} persons ({unfiled/len(fbr_df):.0%})")

    print("[4/6] Generating WAPDA DB …")
    wapda_df = generate_wapda(persons)
    missing_cnic = wapda_df["cnic"].isna().sum()
    urdu_names   = wapda_df["name"].str.contains(r"[؀-ۿ]").sum()
    print(f"  Missing CNIC     : {missing_cnic} records (need fuzzy linkage)")
    print(f"  Urdu-script names: {urdu_names} records (need transliteration)")
    print(f"  Orphan accounts  : {N_ORPHAN_WAPDA} records (no counterpart — "
          f"linking one is a false positive)")

    print("[5/6] Generating Property DB …")
    property_df = generate_property(persons)
    mixed_names = property_df["name"].str.contains(r"[؀-ۿ]").sum()
    print(f"  Mixed-script names: {mixed_names} records")

    os.makedirs("data", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    hidden = ["_true_cnic", "_true_person_id"]
    excise_df.drop(columns=hidden).to_csv("data/excise.csv",     index=False)
    fbr_df.drop(columns=hidden).to_csv("data/fbr.csv",           index=False)
    wapda_df.drop(columns=hidden).to_csv("data/wapda.csv",       index=False)
    property_df.drop(columns=hidden).to_csv("data/property.csv", index=False)

    print("[6/6] Exporting ground truth (for evaluation only) …")
    export_ground_truth(persons, {
        "excise":   excise_df,
        "fbr":      fbr_df,
        "wapda":    wapda_df,
        "property": property_df,
    })

    print("\n── Output Summary ──────────────────────────────────────")
    for name, df in [("excise.csv", excise_df), ("fbr.csv", fbr_df),
                     ("wapda.csv", wapda_df), ("property.csv", property_df)]:
        print(f"  {name:<18} → {len(df):>4} rows  ×  {len(df.columns) - len(hidden)} cols")

    cnic0 = persons["cnic"].iloc[0]
    print(f"\n  CNIC sample: {cnic0}  (13 digits, FBR display format)")
    print("\n  WAPDA sample (Urdu-script record):")
    urdu_sample = wapda_df[wapda_df["name"].str.contains(r"[؀-ۿ]")].head(2)[
        ["record_id", "cnic", "name", "address", "monthly_electricity_bill"]
    ]
    print(urdu_sample.to_string(index=False))
    print("\n  FBR sample (HNW non-compliant):")
    sample = fbr_df[fbr_df["tax_paid"] == 0].head(3)[
        ["cnic", "name", "declared_annual_income", "tax_filed", "tax_paid"]
    ]
    print(sample.to_string(index=False))
    print("\n✓ All CSVs saved to data/")


if __name__ == "__main__":
    main()
