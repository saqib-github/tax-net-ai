"""
dashboard.py
Streamlit dashboard for FBR Tax Net Broadening.

Run:  streamlit run dashboard.py

Features
────────
- KPI cards: total persons, risk tier counts, avg deviation score
- Sortable / filterable table of all flagged persons
- Bar chart: risk tier distribution
- Scatter plot: GNN score vs Deviation score
- Network graph (pyvis) centred on selected person
- Per-person drill-down: red flags, SHAP feature importances, audit text
"""

import json
import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st
from pyvis.network import Network

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FBR Tax Net — Graph AI",
    page_icon="🇵🇰",
    layout="wide",
    initial_sidebar_state="expanded",
)

_TIER_COLOR  = {"HIGH": "#c0392b", "MEDIUM": "#e67e22", "LOW": "#27ae60"}
_TIER_EMOJI  = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}
_NODE_COLORS = {
    "Person":      "#4A90D9",
    "Vehicle":     "#E67E22",
    "Property":    "#27AE60",
    "UtilityBill": "#8E44AD",
    "TaxReturn":   "#E74C3C",
}


# ─────────────────────────────────────────────────────────────────────────────
# Data loaders
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def load_audit_csv() -> pd.DataFrame:
    df = pd.read_csv("output/audit_report.csv")
    for col in ("deviation_score", "anomaly_score_gnn"):
        df[col] = pd.to_numeric(df.get(col, 0), errors="coerce").fillna(0)
    return df.sort_values("deviation_score", ascending=False).reset_index(drop=True)


@st.cache_data
def load_audit_json() -> list[dict]:
    with open("output/audit_report.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_graph() -> nx.DiGraph:
    with open("output/tax_graph.gpickle", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_metrics() -> dict | None:
    """Pipeline evaluation vs ground truth (run evaluate_er.py to produce)."""
    if not os.path.exists("output/er_metrics.json"):
        return None
    with open("output/er_metrics.json", encoding="utf-8") as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar filters
# ─────────────────────────────────────────────────────────────────────────────

def sidebar(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.markdown("# 🇵🇰")
    st.sidebar.title("FBR Tax Net AI")
    st.sidebar.markdown("---")

    search = st.sidebar.text_input("🔍  Search CNIC or Name", "")
    tiers  = st.sidebar.multiselect(
        "Risk Tier", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM", "LOW"]
    )
    min_score = st.sidebar.slider("Min Deviation Score", 0, 100, 0)

    cities = ["All"] + sorted(df["city"].dropna().unique().tolist())
    city   = st.sidebar.selectbox("City", cities)

    filtered = df[df["risk_tier"].isin(tiers) & (df["deviation_score"] >= min_score)]
    if city != "All":
        filtered = filtered[filtered["city"] == city]
    if search:
        mask = (
            filtered["cnic"].astype(str).str.contains(search, case=False, na=False)
            | filtered["name"].astype(str).str.contains(search, case=False, na=False)
        )
        filtered = filtered[mask]

    return filtered.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# pyvis graph for one person (1-hop subgraph)
# ─────────────────────────────────────────────────────────────────────────────

def render_graph(G: nx.DiGraph, cnic: str) -> str | None:
    pid = f"PERSON_{cnic}"
    if pid not in G:
        return None

    neighbours = list(G.successors(pid)) + list(G.predecessors(pid))
    sub = G.subgraph([pid] + neighbours)

    # in_line embeds vis-network JS/CSS into the HTML itself — self-contained
    # file (works inside st.iframe, no internet, no stray lib/ folder)
    net = Network(height="430px", width="100%", bgcolor="#0f172a",
                  font_color="white", cdn_resources="in_line")
    net.toggle_physics(True)

    for nid, attrs in sub.nodes(data=True):
        ntype = attrs.get("node_type", "?")
        color = _NODE_COLORS.get(ntype, "#95a5a6")
        size  = 28 if nid == pid else 14
        label = attrs.get("name", ntype) if ntype == "Person" else ntype
        tip   = "<br>".join(f"<b>{k}</b>: {v}" for k, v in attrs.items())
        net.add_node(nid, label=label, color=color, size=size, title=tip)

    for src, dst, attrs in sub.edges(data=True):
        net.add_edge(src, dst, label=attrs.get("edge_type", ""), color="#64748b", width=1.5)

    out_dir = os.path.join("output", "person_graphs")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"graph_{cnic.replace('-', '')}.html")
    net.save_graph(path)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────────────────────────────────────

_BG = "#0f172a"
_FG = "white"


def tier_bar_chart(df: pd.DataFrame):
    counts = (
        df["risk_tier"].value_counts()
        .reindex(["HIGH", "MEDIUM", "LOW"], fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(4.5, 3))
    bars = ax.bar(
        counts.index, counts.values,
        color=[_TIER_COLOR[t] for t in counts.index],
        edgecolor="white", linewidth=0.6, width=0.55,
    )
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            str(val), ha="center", va="bottom", color=_FG, fontsize=10,
        )
    ax.set_facecolor(_BG)
    fig.patch.set_facecolor(_BG)
    ax.tick_params(colors=_FG, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.set_ylabel("Persons", color=_FG, fontsize=9)
    ax.set_title("Risk Tier Distribution", color=_FG, fontsize=10, pad=8)
    ax.set_ylim(0, counts.max() + counts.max() * 0.15 + 1)
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def scatter_chart(df: pd.DataFrame):
    if "anomaly_score_gnn" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(4.5, 3))
    colors = [_TIER_COLOR.get(t, "#64748b") for t in df["risk_tier"]]
    ax.scatter(
        df["anomaly_score_gnn"], df["deviation_score"],
        c=colors, alpha=0.7, s=18, edgecolors="none",
    )
    ax.set_xlabel("GNN Anomaly Score", color=_FG, fontsize=9)
    ax.set_ylabel("Deviation Score", color=_FG, fontsize=9)
    ax.set_title("GNN Score vs Deviation Score", color=_FG, fontsize=10, pad=8)
    ax.set_facecolor(_BG)
    fig.patch.set_facecolor(_BG)
    ax.tick_params(colors=_FG, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    st.pyplot(fig, width="stretch")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Per-person drill-down
# ─────────────────────────────────────────────────────────────────────────────

def person_drilldown(json_data: list[dict], G: nx.DiGraph, selected_cnic: str):
    record = next((r for r in json_data if str(r.get("cnic")) == selected_cnic), None)
    if not record:
        st.warning("Audit record not found for this CNIC.")
        return

    score  = record.get("deviation_score", 0)
    tier   = record.get("risk_tier", "LOW")
    emoji  = _TIER_EMOJI.get(tier, "⚪")

    left, right = st.columns([5, 6])

    with left:
        st.markdown(
            f"### {emoji} {record.get('name')}  `{selected_cnic}`  —  {record.get('city')}"
        )
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Deviation Score", f"{score}/100")
        col_b.metric("Risk Tier", tier)
        col_c.metric("GNN Score", f"{record.get('anomaly_score_gnn', 'N/A')}")

        st.markdown("#### 🚩 Red Flags")
        flags = record.get("red_flags", [])
        if flags:
            for flag in flags:
                st.error(f"**{flag['flag']}** (+{flag['points']} pts)  \n{flag['evidence']}")
        else:
            st.success("No red flags triggered.")

        shap_items = record.get("shap_top_features", [])
        if shap_items:
            st.markdown("#### 🧠 Top SHAP Drivers")
            for item in shap_items:
                direction = "⬆ raises risk" if item["shap_value"] > 0 else "⬇ lowers risk"
                st.markdown(
                    f"- **{item['feature']}** — {direction} "
                    f"(SHAP `{item['shap_value']:+.4f}`)"
                )

        with st.expander("📋 Raw Evidence Values"):
            evidence_keys = [
                ("monthly_electricity_bill", "Electricity Bill (PKR/mo)"),
                ("cc_engine",                "Engine CC"),
                ("estimated_property_value", "Property Value (PKR)"),
                ("tax_filed",                "Tax Filed"),
                ("declared_annual_income",   "Declared Income (PKR)"),
                ("tax_paid",                 "Tax Paid (PKR)"),
            ]
            for key, label in evidence_keys:
                val = record.get(key, "N/A")
                if isinstance(val, float):
                    val = f"{val:,.0f}"
                st.markdown(f"- **{label}**: `{val}`")

        with st.expander("📄 Full Audit Text"):
            st.text(record.get("explanation", ""))

    with right:
        st.markdown("#### 🕸️ Knowledge Graph — 1-Hop View")
        html_path = render_graph(G, selected_cnic)
        if html_path:
            if hasattr(st, "iframe"):
                st.iframe(Path(html_path), height=445)
            else:  # streamlit < 1.52 fallback
                with open(html_path, encoding="utf-8") as f:
                    st.components.v1.html(f.read(), height=445, scrolling=False)
        else:
            st.info("No graph node found for this CNIC.")


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation panel (precision / recall vs synthetic ground truth)
# ─────────────────────────────────────────────────────────────────────────────

def evaluation_panel(metrics: dict):
    er  = metrics.get("entity_resolution") or {}
    det = metrics.get("detection") or {}
    with st.expander("🎯 Pipeline Evaluation — precision & recall vs ground truth", expanded=False):
        left, right = st.columns(2)

        with left:
            st.markdown("**Entity Resolution — fuzzy linkage** "
                        "(missing CNIC · Urdu script · typos · honorifics · decoys)")
            hard = er.get("fuzzy_missing_cnic", {})
            c1, c2, c3 = st.columns(3)
            c1.metric("Precision", f"{hard.get('precision', 0):.1%}")
            c2.metric("Recall",    f"{hard.get('recall', 0):.1%}")
            c3.metric("F1",        f"{hard.get('f1', 0):.1%}")
            st.caption(
                f"{hard.get('actual', 0)} linkable records + "
                f"{hard.get('decoys_in_subset', 0)} decoy accounts with no true counterpart"
            )

        with right:
            st.markdown("**Detection — seeded non-compliant HNW recovered**")
            d = det.get("deviation_score_medium_plus", {})
            g = det.get("gnn_predicted_anomaly", {})
            c1, c2, c3 = st.columns(3)
            c1.metric("Score≥40 Precision", f"{d.get('precision', 0):.1%}")
            c2.metric("Score≥40 Recall",    f"{d.get('recall', 0):.1%}")
            c3.metric("GNN F1",             f"{g.get('f1', 0):.1%}")
            st.caption(
                f"{det.get('n_true_non_compliant', 0)} truly non-compliant out of "
                f"{det.get('n_evaluated', 0)} persons"
            )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Load data ─────────────────────────────────────────────────────────
    try:
        df        = load_audit_csv()
        json_data = load_audit_json()
        G         = load_graph()
    except FileNotFoundError as exc:
        st.error(f"⚠️  Missing output file: `{exc.filename}`.  Run the full pipeline first.")
        st.code("python generate_data.py\npython entity_resolution.py\n"
                "python build_graph.py\npython gnn_model.py\npython audit_trail.py\n"
                "python evaluate_er.py")
        return

    # ── Sidebar / filters ─────────────────────────────────────────────────
    filtered = sidebar(df)

    # ── Header ────────────────────────────────────────────────────────────
    st.title("🇵🇰  FBR Tax Net Broadening — Graph AI Dashboard")
    st.caption(
        "GNN-powered anomaly detection · Knowledge Graph · Explainable AI audit trails"
    )

    # ── KPI row ───────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Persons",    len(df))
    k2.metric("🔴 HIGH Risk",     int((df["risk_tier"] == "HIGH").sum()))
    k3.metric("🟡 MEDIUM Risk",   int((df["risk_tier"] == "MEDIUM").sum()))
    k4.metric("🟢 LOW Risk",      int((df["risk_tier"] == "LOW").sum()))
    k5.metric("Avg Score",        f"{df['deviation_score'].mean():.1f} / 100")

    metrics = load_metrics()
    if metrics:
        evaluation_panel(metrics)

    st.divider()

    # ── Table + Charts ────────────────────────────────────────────────────
    table_col, chart_col = st.columns([3, 2])

    with table_col:
        st.subheader("📋 All Persons — Sorted by Deviation Score")
        display_cols = ["cnic", "name", "city", "deviation_score",
                        "risk_tier", "anomaly_score_gnn"]
        available = [c for c in display_cols if c in filtered.columns]

        def _color_tier(val: str) -> str:
            return f"color: {_TIER_COLOR.get(val, 'white')}"

        styled = (
            filtered[available]
            .style
            .map(_color_tier, subset=["risk_tier"])
            .format({"deviation_score": "{:.1f}", "anomaly_score_gnn": "{:.4f}"})
        )
        st.dataframe(styled, width="stretch", height=380)
        st.caption(f"Showing {len(filtered)} of {len(df)} persons")

    with chart_col:
        st.subheader("📊 Analytics")
        tab1, tab2 = st.tabs(["Risk Tiers", "GNN vs Score"])
        with tab1:
            tier_bar_chart(filtered if not filtered.empty else df)
        with tab2:
            scatter_chart(filtered if not filtered.empty else df)

    st.divider()

    # ── Individual audit trail ────────────────────────────────────────────
    st.subheader("🔎  Individual Audit Trail")
    options = filtered["cnic"].astype(str) + "  —  " + filtered["name"].astype(str)
    if options.empty:
        st.info("No persons match the current filter.")
        return

    selected = st.selectbox("Select a person to inspect:", options.tolist())
    selected_cnic = selected.split("  —  ")[0].strip()

    person_drilldown(json_data, G, selected_cnic)


if __name__ == "__main__":
    main()
