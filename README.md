# Graph AI for Broadening the National Tax Net — Pakistan FBR

> **CUST Hackathon — Problem #2** · Repo: <https://github.com/saqib-github/tax-net-ai>

End-to-end pipeline that detects tax non-compliance using **Entity Resolution**,
**Knowledge Graphs**, and **Graph Neural Networks** on synthetic Pakistani civic
data — with an **explainable audit trail** and a **precision/recall evaluation
harness** scored against ground truth.

## How this maps to the problem statement

| Requirement | Where it lives |
|---|---|
| Synthetic localized Pakistani civic datasets | `generate_data.py` — Excise, FBR, WAPDA, Property (500 citizens, realistic CNICs `35201-1234567-1`, PKR amounts, 8 cities) |
| Entity Resolution across data silos | `entity_resolution.py` — exact CNIC joins + probabilistic name/address linkage (`recordlinkage`, Jaro-Winkler) |
| Urdu/English mixed text in name/address fields | `urdu_text.py` — gazetteer + character-level transliteration; ~25% of WAPDA names are Urdu script (e.g. `احمد خان`), addresses Urdu-mixed (`مکان نمبر 42، گلی 7`) |
| Knowledge Graph | `build_graph.py` — typed NetworkX graph (Person/Vehicle/Property/UtilityBill/TaxReturn + SAME_FAMILY edges) |
| GNN anomaly detection | `gnn_model.py` — 3-layer GraphSAGE on k-NN financial-similarity edges |
| Tax Compliance Deviation Score | `audit_trail.py` — transparent 0–100 rule-based score |
| Explainable audit trail | `audit_trail.py` — per-person red flags with evidence + SHAP feature attributions |
| **Evaluation: precision & recall of ER** | `evaluate_er.py` — scores predicted links against exported ground truth, incl. decoy accounts |
| Dashboard | `dashboard.py` — Streamlit UI with KPI cards, eval panel, interactive 1-hop graph |

## Pipeline

```
generate_data.py     →  data/*.csv  +  data/ground_truth_*.csv
entity_resolution.py →  output/master_persons.csv  +  output/er_links.csv
build_graph.py       →  output/tax_graph.gpickle
gnn_model.py         →  output/anomaly_scores.csv   (GNN + SHAP)
audit_trail.py       →  output/audit_report.{json,csv}
evaluate_er.py       →  output/er_metrics.json      (precision/recall vs truth)
dashboard.py         →  Streamlit web UI
```

## Setup

### Prerequisites

- **Git** and **Python ≥ 3.10** (3.12 recommended).
  No suitable Python? Install [uv](https://docs.astral.sh/uv/) once —
  `curl -LsSf https://astral.sh/uv/install.sh | sh` — and the run script
  will download Python 3.12 and build the environment for you.
- ~2 GB disk for the virtualenv (PyTorch CPU build). No GPU needed.
- All data is synthetic and generated locally — no datasets to download,
  no API keys, no internet needed after `pip install`.

### 1. Clone

```bash
git clone https://github.com/saqib-github/tax-net-ai.git
cd tax-net-ai
```

### 2. Run — macOS / Linux (one command)

```bash
./run_pipeline.sh            # creates .venv, runs all 6 steps, opens dashboard
./run_pipeline.sh --no-dash  # pipeline only, skip the dashboard
```

The script provisions `.venv` automatically (via `uv` if installed, otherwise
`python3 -m venv`) and then runs every stage in order. First run takes a few
minutes (dependency download); the pipeline itself finishes in well under a minute.

### 2′. Run — Windows

```powershell
powershell -ExecutionPolicy Bypass -File run_pipeline.ps1
```

### 2″. Run — manual steps (any OS)

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python generate_data.py        # 1. synthetic civic databases + ground truth
python entity_resolution.py    # 2. link records across the 4 silos
python build_graph.py          # 3. knowledge graph
python gnn_model.py            # 4. GraphSAGE anomaly detection + SHAP
python audit_trail.py          # 5. deviation scores + XAI audit reports
python evaluate_er.py          # 6. precision/recall vs ground truth
streamlit run dashboard.py     # → http://localhost:8501
```

### 3. Open the dashboard

Streamlit prints a local URL — normally **<http://localhost:8501>** — with
KPI cards, the evaluation panel, a filterable person table, risk charts, and a
per-person drill-down (red flags + SHAP drivers + interactive 1-hop knowledge
graph). Stop it with `Ctrl-C`.

This repo ships with pre-generated `data/` and `output/` (seed 42), so the
dashboard works straight after cloning — even before you re-run the pipeline.

## The hard part: messy, mixed-script identity data

The generator deliberately corrupts the data the way real Pakistani civic
records are corrupted — and the resolver has to undo every one of these:

| Noise source | Example | Counter-technique |
|---|---|---|
| Different name order per DB | `Ahmed Khan` vs `Khan, Ahmed` | token-sort normalization |
| Urdu script (~25% of WAPDA) | `احمد خان` | gazetteer + char-level transliteration |
| Mixed script (~15% of Property) | `Ahmed خان` | per-token transliteration |
| Clerk typos (1–2 char edits) | `Ansari, Waaseem` | Jaro-Winkler ≥ 0.90 on sorted tokens |
| Honorific prefixes | `Haji Ahmed Khan` / `حاجی احمد خان` | honorific stopword removal |
| Missing CNIC (~12% of WAPDA) | `cnic = ∅` | name+address probabilistic linkage |
| Urdu-mixed addresses | `مکان نمبر 42، گلی 7، Gulberg` | address transliteration, used as tie-breaker |
| **Decoy accounts (25 orphans)** | renter with no excise/FBR record | similarity threshold + one-to-one assignment + exact-join precedence |

Same-name homonyms in the same city are disambiguated by address similarity;
decoys that survive name matching are suppressed because the true person's
record wins the one-to-one assignment.

## Results (seed 42, scored against ground truth)

**Entity resolution** — `evaluate_er.py`, hard subset = records with no CNIC
(48 linkable + 19 decoys, including Urdu-script and typo'd names):

| Subset | Precision | Recall | F1 |
|---|---|---|---|
| Exact CNIC joins (sanity) | 100% | 100% | 100% |
| Fuzzy (no CNIC, Urdu, typos, decoys) | 100% | 100% | 100% |

**Detection** — does the system recover the 150 seeded non-compliant HNW
individuals out of 500 citizens?

| Flag | Precision | Recall | F1 |
|---|---|---|---|
| Deviation score ≥ 40 | 100% | 100% | 100% |
| Risk tier HIGH only | 100% | 89.3% | 94.4% |
| GNN predicted anomaly | 100% | 100% | 100% |

> The GNN's internal test report measures agreement with its rule-derived
> training labels; the table above is the honest benchmark — recovery of the
> *seeded ground truth* the model never saw.

## Deviation Score (explainable by construction)

| Flag | Points |
|------|--------|
| Monthly electricity bill > PKR 50,000 | +30 |
| Vehicle engine > 1,800 cc | +25 |
| Property value > PKR 5,000,000 | +20 |
| Tax return not filed | +15 |
| Income < PKR 500,000 but luxury assets present | +10 |

Risk tiers: **LOW** (0–39) · **MEDIUM** (40–69) · **HIGH** (70–100).
Every flagged person gets a plain-English audit report (JSON + CSV) listing
each triggered rule with its evidence values, the SHAP top drivers from the
ML model, and a recommended enforcement action.

## GNN Architecture

- Graph: person nodes connected to k=10 nearest neighbours in normalised
  financial-feature space (guilt-by-association propagation)
- Model: 3-layer GraphSAGE (`SAGEConv` 7→64→64→2), dropout 0.3
- Class-weighted cross-entropy for the ~30/70 imbalance, Adam lr=0.005, 200 epochs
- XAI: SHAP `TreeExplainer` on a companion RandomForest over the same
  features → per-person feature attributions embedded in every audit report

## Project Structure

```
tax_net_ai/
├── data/                          # generated synthetic inputs
│   ├── excise.csv                 # vehicle registrations
│   ├── fbr.csv                    # tax declarations
│   ├── wapda.csv                  # electricity bills (messy: Urdu, typos, orphans)
│   ├── property.csv               # real-estate holdings
│   ├── ground_truth_persons.csv   # seeded truth (evaluation only)
│   └── ground_truth_links.csv     # true record→person mapping (evaluation only)
├── output/
│   ├── master_persons.csv         # unified, entity-resolved records
│   ├── er_links.csv               # predicted links + similarity scores
│   ├── er_metrics.json            # precision/recall report
│   ├── tax_graph.gpickle          # NetworkX knowledge graph
│   ├── graph_nodes.csv / graph_edges.csv
│   ├── anomaly_scores.csv         # GNN predictions + SHAP values
│   └── audit_report.json / .csv   # full XAI audit trails
├── urdu_text.py                   # Urdu⇄Latin gazetteer + transliteration
├── generate_data.py
├── entity_resolution.py
├── build_graph.py
├── gnn_model.py
├── audit_trail.py
├── evaluate_er.py
├── dashboard.py
├── run_pipeline.sh                # macOS/Linux one-shot
└── run_pipeline.ps1               # Windows one-shot
```
