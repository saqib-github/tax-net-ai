"""
build_graph.py
Builds a multi-type Knowledge Graph from master_persons.csv.

Node types  : Person · Vehicle · Property · UtilityBill · TaxReturn
Edge types  : OWNS_VEHICLE · OWNS_PROPERTY · HAS_BILL · FILED_RETURN
              SAME_FAMILY   (same surname + same city — tax-sheltering proxy)

Run:  python build_graph.py   (after entity_resolution.py)
Out:  output/tax_graph.gpickle
      output/graph_nodes.csv
      output/graph_edges.csv
"""

import os
import pickle
import pandas as pd
import networkx as nx


# ─────────────────────────────────────────────────────────────────────────────
# Node builders — each returns the node-id string
# ─────────────────────────────────────────────────────────────────────────────

def _add_person(G: nx.DiGraph, r: pd.Series) -> str:
    nid = f"PERSON_{r['cnic']}"
    G.add_node(nid,
               node_type="Person",
               cnic=str(r["cnic"]),
               name=str(r.get("name", "")),
               city=str(r.get("city", "")))
    return nid


def _add_vehicle(G: nx.DiGraph, r: pd.Series) -> str | None:
    count = r.get("vehicle_count", 0)
    if pd.isna(count) or int(float(count)) == 0:
        return None
    reg = r.get("vehicle_registration_no") or f"UNK_{r['cnic']}"
    nid = f"VEHICLE_{reg}"
    G.add_node(nid,
               node_type="Vehicle",
               registration=str(reg),
               cc_engine=float(r.get("cc_engine") or 0),
               vehicle_count=int(float(count)))
    return nid


def _add_property(G: nx.DiGraph, r: pd.Series) -> str | None:
    count = r.get("properties_owned", 0)
    value = r.get("estimated_property_value", 0)
    if pd.isna(count) or int(float(count)) == 0:
        return None
    nid = f"PROPERTY_{r['cnic']}"
    G.add_node(nid,
               node_type="Property",
               properties_owned=int(float(count)),
               estimated_property_value=float(value or 0))
    return nid


def _add_bill(G: nx.DiGraph, r: pd.Series) -> str | None:
    bill = r.get("monthly_electricity_bill")
    if pd.isna(bill):
        return None
    nid = f"BILL_{r['cnic']}"
    G.add_node(nid,
               node_type="UtilityBill",
               monthly_electricity_bill=float(bill))
    return nid


def _add_tax(G: nx.DiGraph, r: pd.Series) -> str | None:
    income = r.get("declared_annual_income")
    if pd.isna(income):
        return None
    nid = f"TAX_{r['cnic']}"
    G.add_node(nid,
               node_type="TaxReturn",
               declared_annual_income=float(income or 0),
               tax_filed=bool(r.get("tax_filed", False)),
               tax_paid=float(r.get("tax_paid") or 0))
    return nid


# ─────────────────────────────────────────────────────────────────────────────
# Family-network edges (same surname + same city → SAME_FAMILY)
# Proxies for tax-sheltering within extended families — a real FBR use-case
# ─────────────────────────────────────────────────────────────────────────────

def _add_family_edges(G: nx.DiGraph, master: pd.DataFrame):
    master = master.copy()
    master["surname"] = master["name"].str.strip().str.split().str[-1].str.lower()
    grouped = master.groupby(["surname", "city"])
    for (_, _), group in grouped:
        if len(group) < 2:
            continue
        ids = [f"PERSON_{cnic}" for cnic in group["cnic"]]
        # Connect each pair once (undirected family link)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                if ids[i] in G and ids[j] in G:
                    G.add_edge(ids[i], ids[j], edge_type="SAME_FAMILY")
                    G.add_edge(ids[j], ids[i], edge_type="SAME_FAMILY")


# ─────────────────────────────────────────────────────────────────────────────
# Main graph builder
# ─────────────────────────────────────────────────────────────────────────────

def build_knowledge_graph(master: pd.DataFrame) -> nx.DiGraph:
    G = nx.DiGraph()

    for _, row in master.iterrows():
        pid = _add_person(G, row)

        vid = _add_vehicle(G, row)
        if vid:
            G.add_edge(pid, vid, edge_type="OWNS_VEHICLE")

        prop_id = _add_property(G, row)
        if prop_id:
            G.add_edge(pid, prop_id, edge_type="OWNS_PROPERTY")

        bid = _add_bill(G, row)
        if bid:
            G.add_edge(pid, bid, edge_type="HAS_BILL")

        tid = _add_tax(G, row)
        if tid:
            G.add_edge(pid, tid, edge_type="FILED_RETURN")

    _add_family_edges(G, master)
    return G


# ─────────────────────────────────────────────────────────────────────────────
# CSV exporters
# ─────────────────────────────────────────────────────────────────────────────

def export_nodes(G: nx.DiGraph, path: str):
    rows = [{"node_id": nid, **attrs} for nid, attrs in G.nodes(data=True)]
    pd.DataFrame(rows).to_csv(path, index=False)


def export_edges(G: nx.DiGraph, path: str):
    rows = [{"source": s, "target": t, **attrs} for s, t, attrs in G.edges(data=True)]
    pd.DataFrame(rows).to_csv(path, index=False)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  FBR Tax Net — Knowledge Graph Builder")
    print("=" * 60)

    print("\n[1/4] Loading master_persons.csv …")
    master = pd.read_csv("output/master_persons.csv")
    print(f"  Persons loaded : {len(master)}")

    print("[2/4] Building Knowledge Graph …")
    G = build_knowledge_graph(master)

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    degrees = [d for _, d in G.degree()]
    avg_deg = sum(degrees) / len(degrees) if degrees else 0

    type_counts: dict[str, int] = {}
    for _, attrs in G.nodes(data=True):
        t = attrs.get("node_type", "?")
        type_counts[t] = type_counts.get(t, 0) + 1

    edge_type_counts: dict[str, int] = {}
    for _, _, attrs in G.edges(data=True):
        t = attrs.get("edge_type", "?")
        edge_type_counts[t] = edge_type_counts.get(t, 0) + 1

    print(f"\n── Graph Summary ───────────────────────────────────────")
    print(f"  Total nodes  : {n_nodes}")
    print(f"  Total edges  : {n_edges}")
    print(f"  Avg degree   : {avg_deg:.2f}")
    print("  Node types:")
    for t, c in sorted(type_counts.items()):
        print(f"    {t:<15}: {c:>4}")
    print("  Edge types:")
    for t, c in sorted(edge_type_counts.items()):
        print(f"    {t:<20}: {c:>4}")

    print("\n[3/4] Saving tax_graph.gpickle …")
    os.makedirs("output", exist_ok=True)
    with open("output/tax_graph.gpickle", "wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("[4/4] Exporting graph_nodes.csv + graph_edges.csv …")
    export_nodes(G, "output/graph_nodes.csv")
    export_edges(G, "output/graph_edges.csv")

    print("\n✓ Graph saved to output/")


if __name__ == "__main__":
    main()
