"""Figures for the interface: the retrieved subgraph and the local SHAP plot."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

LABEL_COLORS = {"Driver": "#2a9d8f", "Constructor": "#e76f51", "Circuit": "#8d6e63", "Race": "#264653",
                "Season": "#6c757d", "Status": "#adb5bd", "Result": "#e9c46a", "Qualifying": "#f4a261",
                "PitStop": "#9b5de5"}


def graph_figure(graph: dict):
    """Plotly drawing of a subgraph {nodes, edges} with arrows and labels."""
    import networkx as nx
    import plotly.graph_objects as go

    G = nx.DiGraph()
    for n in graph["nodes"]:
        G.add_node(n["id"], **n)
    for e in graph["edges"]:
        G.add_edge(e["source"], e["target"], type=e["type"])
    if not G.number_of_nodes():
        return None
    pos = nx.spring_layout(G, seed=7, k=1.4 / math.sqrt(max(G.number_of_nodes(), 1)), iterations=200)
    fig = go.Figure()
    ann = []
    for u, v, d in G.edges(data=True):
        (x0, y0), (x1, y1) = pos[u], pos[v]
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(width=1.2, color="#999"),
                                 hoverinfo="skip", showlegend=False))
        ann.append(dict(ax=x0 + 0.85 * (x1 - x0), ay=y0 + 0.85 * (y1 - y0), x=x0 + 0.9 * (x1 - x0),
                        y=y0 + 0.9 * (y1 - y0), xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                        arrowhead=2, arrowsize=1.2, arrowwidth=1.2, arrowcolor="#777"))
        ann.append(dict(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=d["type"], showarrow=False,
                        font=dict(size=9, color="#555"), bgcolor="rgba(255,255,255,0.7)"))
    for label in sorted({d["label"] for _, d in G.nodes(data=True)}):
        ids = [n for n, d in G.nodes(data=True) if d["label"] == label]
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in ids], y=[pos[n][1] for n in ids], mode="markers+text", name=label,
            text=[G.nodes[n]["caption"][:28] for n in ids], textposition="top center", textfont=dict(size=10),
            marker=dict(size=16, color=LABEL_COLORS.get(label, "#999"), line=dict(width=1, color="#333")),
            hovertext=[f"{label} ({G.nodes[n]['key']})<br>{G.nodes[n]['caption']}" for n in ids], hoverinfo="text"))
    fig.update_layout(annotations=ann, height=460, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False), plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.05))
    return fig


def node_table(graph: dict) -> pd.DataFrame:
    return pd.DataFrame([{"node": n["caption"], "label": n["label"], "key": n["key"],
                          "properties": ", ".join(f"{k}={v}" for k, v in list(n["properties"].items())[:8])}
                         for n in graph["nodes"]])


def edge_table(graph: dict) -> pd.DataFrame:
    by_id = {n["id"]: n for n in graph["nodes"]}
    return pd.DataFrame([{"source": f"{by_id[e['source']]['label']}: {by_id[e['source']]['caption']}",
                          "relationship": e["type"],
                          "target": f"{by_id[e['target']]['label']}: {by_id[e['target']]['caption']}"}
                         for e in graph["edges"]])


def shap_figure(pred, labels: dict, shown_values: dict, max_display: int = 12):
    """SHAP waterfall (Milestone 1 style) over the 28 named inputs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    feats = list(pred.contributions)
    vals = np.array([pred.contributions[f] for f in feats])
    data = np.array([np.nan if shown_values.get(f) is None else float(shown_values[f]) for f in feats])
    exp = shap.Explanation(values=vals, base_values=pred.base_value, data=data,
                           feature_names=[labels.get(f, f) for f in feats])
    plt.figure()
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 6)
    plt.tight_layout()
    return fig
