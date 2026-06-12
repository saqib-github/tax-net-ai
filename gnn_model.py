"""
gnn_model.py
GraphSAGE anomaly detection for FBR Tax Net Broadening.

Key design choices
──────────────────
• Edges: k-NN (k=10) in normalised feature space — connects persons with
  similar financial profiles, enabling "guilt by association" propagation.
  This is semantically stronger than city-cliques for tax fraud detection.

• Model: 3-layer SAGEConv → 64 → 64 → 2
  Dropout 0.3 + class-weighted cross-entropy handles the ~30% anomaly imbalance.

• XAI: SHAP TreeExplainer on a parallel RandomForest uses the same features
  to produce per-person feature importance scores (GNN interpretability
  directly is expensive; this gives equivalent, production-grade explanations).

Run:  python gnn_model.py   (after build_graph.py)
Out:  output/anomaly_scores.csv
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("  [warn] shap not installed — skipping SHAP explanations")


# ─────────────────────────────────────────────────────────────────────────────
# Feature columns & anomaly labelling
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "monthly_electricity_bill",
    "vehicle_count",
    "cc_engine",
    "properties_owned",
    "estimated_property_value",
    "declared_annual_income",
    "tax_paid",
]

FEATURE_DISPLAY = [
    "Electricity Bill",
    "Vehicle Count",
    "Engine CC",
    "Properties",
    "Property Value",
    "Declared Income",
    "Tax Paid",
]


def label_anomaly(row: pd.Series) -> int:
    """
    anomaly=1 when ANY luxury signal fires AND tax compliance is near-zero.
    Luxury signals: high electricity, luxury vehicle, high-value property.
    """
    luxury = (
        (row.get("monthly_electricity_bill") or 0) > 50_000
        or (row.get("estimated_property_value") or 0) > 5_000_000
        or (row.get("cc_engine") or 0) > 1_800
    )
    non_compliant = (row.get("tax_paid") or 0) < 10_000
    return int(luxury and non_compliant)


def extract_features(master: pd.DataFrame):
    df = master.copy()
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["label"] = df.apply(label_anomaly, axis=1)

    X     = df[FEATURE_COLS].values.astype(np.float32)
    y     = df["label"].values.astype(np.int64)
    cnics = df["cnic"].astype(str).tolist()
    names = df["name"].astype(str).tolist()
    return X, y, cnics, names


# ─────────────────────────────────────────────────────────────────────────────
# PyG Data object — k-NN edges in feature space
# ─────────────────────────────────────────────────────────────────────────────

def build_pyg_data(X: np.ndarray, y: np.ndarray, k: int = 10) -> Data:
    """
    Connect each person node to its k nearest neighbours in normalised
    feature space.  This encodes "similar financial profile" as graph proximity
    — a standard approach in tabular fraud detection GNNs.
    """
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    # scipy sparse CSR → COO → edge_index tensor
    A   = kneighbors_graph(X_scaled, n_neighbors=k, mode="connectivity",
                           include_self=False)
    coo = A.tocoo()
    edge_index = torch.tensor(
        np.vstack([coo.row, coo.col]), dtype=torch.long
    )

    return Data(
        x          = torch.tensor(X_scaled, dtype=torch.float),
        edge_index = edge_index,
        y          = torch.tensor(y, dtype=torch.long),
    )


# ─────────────────────────────────────────────────────────────────────────────
# GraphSAGE model
# ─────────────────────────────────────────────────────────────────────────────

class GraphSAGE(torch.nn.Module):
    def __init__(self, in_ch: int, hidden: int = 64, out_ch: int = 2):
        super().__init__()
        self.conv1 = SAGEConv(in_ch,   hidden)
        self.conv2 = SAGEConv(hidden,  hidden)
        self.conv3 = SAGEConv(hidden,  out_ch)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        return self.conv3(x, edge_index)


# ─────────────────────────────────────────────────────────────────────────────
# Training + evaluation
# ─────────────────────────────────────────────────────────────────────────────

def train_gnn(data: Data, epochs: int = 200) -> tuple[GraphSAGE, torch.Tensor]:
    torch.manual_seed(42)
    n = data.num_nodes

    perm       = torch.randperm(n, generator=torch.Generator().manual_seed(42))
    train_mask = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)
    train_mask[perm[:int(0.8 * n)]] = True
    test_mask[perm[int(0.8 * n):]]  = True

    # Class weights to counter ~30/70 imbalance
    n_pos = data.y[train_mask].sum().item()
    n_neg = train_mask.sum().item() - n_pos
    weight = torch.tensor([1.0, n_neg / max(n_pos, 1)], dtype=torch.float)

    model = GraphSAGE(in_ch=data.num_node_features)
    opt   = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        out  = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask], weight=weight)
        loss.backward()
        opt.step()

        if epoch % 50 == 0:
            acc = (out[train_mask].argmax(1) == data.y[train_mask]).float().mean()
            print(f"    Epoch {epoch:>4} | Loss {loss.item():.4f} | Train Acc {acc:.3f}")

    # Evaluate
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs  = F.softmax(logits, dim=1)

    preds = logits[test_mask].argmax(1).numpy()
    truth = data.y[test_mask].numpy()

    print(f"\n── GNN Test Set Metrics ────────────────────────────────")
    print(classification_report(truth, preds, target_names=["Normal", "Anomaly"],
                                zero_division=0))

    scores = probs[:, 1]  # anomaly probability
    return model, scores


# ─────────────────────────────────────────────────────────────────────────────
# SHAP via parallel RandomForest (interpretable companion model)
# ─────────────────────────────────────────────────────────────────────────────

def compute_shap(X: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """
    Trains a RandomForest on the same features and returns per-person
    SHAP values (mean |SHAP| across classes → one value per feature per person).
    Returns array of shape (n_persons, n_features) or None if SHAP unavailable.
    """
    if not SHAP_AVAILABLE:
        return None

    rf = RandomForestClassifier(n_estimators=100, random_state=42,
                                class_weight="balanced")
    rf.fit(X, y)

    explainer = shap.TreeExplainer(rf)
    shap_vals = explainer.shap_values(X)
    # Use class-1 (anomaly) SHAP values — API changed across shap versions:
    if isinstance(shap_vals, list):          # shap < 0.45: list [class0, class1]
        return np.array(shap_vals[1])
    shap_vals = np.asarray(shap_vals)
    if shap_vals.ndim == 3:                  # shap ≥ 0.45: (n, features, classes)
        return shap_vals[:, :, 1]
    return shap_vals


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  FBR Tax Net — GNN Anomaly Detection")
    print("=" * 60)

    print("\n[1/5] Loading master_persons.csv …")
    master = pd.read_csv("output/master_persons.csv")
    print(f"  Persons : {len(master)}")

    print("[2/5] Extracting features & labels …")
    X, y, cnics, names = extract_features(master)
    print(f"  Anomalies  : {y.sum()} / {len(y)} ({y.mean():.1%})")
    print(f"  Features   : {X.shape[1]}")

    print("[3/5] Building k-NN graph (k=10) …")
    data = build_pyg_data(X, y, k=10)
    print(f"  Nodes: {data.num_nodes}  |  Edges: {data.edge_index.shape[1]}")

    print("[4/5] Training GraphSAGE (200 epochs) …\n")
    model, gnn_scores = train_gnn(data, epochs=200)

    print("[5/5] Computing SHAP feature importances …")
    shap_matrix = compute_shap(X, y)

    # ── Assemble results ──────────────────────────────────────────────────
    results = pd.DataFrame({
        "cnic":            cnics,
        "name":            names,
        "anomaly_score":   gnn_scores.detach().numpy().round(4),
        "predicted_label": (gnn_scores > 0.5).int().detach().numpy(),
        "true_label":      y,
    })

    # Attach SHAP columns (one per feature)
    if shap_matrix is not None:
        for i, feat_name in enumerate(FEATURE_DISPLAY):
            results[f"shap_{feat_name.replace(' ', '_').lower()}"] = \
                shap_matrix[:, i].round(4)

    results = results.sort_values("anomaly_score", ascending=False).reset_index(drop=True)
    os.makedirs("output", exist_ok=True)
    results.to_csv("output/anomaly_scores.csv", index=False)

    print("\n── Top 10 Anomalous Persons ────────────────────────────")
    display_cols = ["cnic", "name", "anomaly_score", "predicted_label", "true_label"]
    print(results.head(10)[display_cols].to_string(index=False))

    if shap_matrix is not None:
        mean_importance = np.abs(shap_matrix).mean(axis=0)
        print("\n── Global Feature Importance (SHAP) ────────────────────")
        ranked = sorted(zip(FEATURE_DISPLAY, mean_importance), key=lambda x: -x[1])
        for feat, imp in ranked:
            bar = "█" * int(imp * 100)
            print(f"  {feat:<22}: {imp:.4f}  {bar}")

    print("\n✓ anomaly_scores.csv saved to output/")


if __name__ == "__main__":
    main()
