import json, sqlite3, time
import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from qaoa import cut_values, expectation, best_angles
from model.gnn import AngleGNN, graph_to_data

app = FastAPI(title="QAOA angle predictor")

# Load the trained model once, when the server starts
ckpt = torch.load("model/model.pt")
model = AngleGNN()
model.load_state_dict(ckpt["state"])
model.eval()
with torch.no_grad():
    model(graph_to_data(3, [[0, 1], [1, 2]]))   # warm-up: the very first run is slow

# Day 6: a small database that logs every prediction
DB = "data/predictions.db"

def db():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn

with db() as conn:
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created TEXT DEFAULT CURRENT_TIMESTAMP,
        n INTEGER, edges TEXT,
        gnn_ratio REAL, optimal_ratio REAL, baseline_ratio REAL,
        gnn_ms REAL, search_ms REAL)""")


class Graph(BaseModel):
    n: int
    edges: list[list[int]]


@app.post("/predict")
def predict(graph: Graph):
    n, edges = graph.n, graph.edges
    if not 2 <= n <= 12:
        raise HTTPException(400, "n must be between 2 and 12")
    if not edges or any(len(e) != 2 or not (0 <= e[0] < n and 0 <= e[1] < n) or e[0] == e[1] for e in edges):
        raise HTTPException(400, "edges must be pairs of different node numbers from 0 to n-1")

    cuts = cut_values(n, edges)
    max_cut = float(cuts.max())

    t0 = time.perf_counter()
    with torch.no_grad():
        gamma, beta = model(graph_to_data(n, edges)).squeeze().tolist()
    gnn_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    opt_gamma, opt_beta, opt_cut, _ = best_angles(n, edges)
    search_ms = (time.perf_counter() - t0) * 1000

    gnn_cut = expectation(gamma, beta, n, cuts)
    base_cut = expectation(ckpt["base_gamma"], ckpt["base_beta"], n, cuts)

    result = {
        "max_cut": max_cut,
        "gnn": {"gamma": gamma, "beta": beta, "expected_cut": gnn_cut,
                "ratio": gnn_cut / max_cut, "time_ms": gnn_ms},
        "optimal": {"gamma": opt_gamma, "beta": opt_beta, "expected_cut": opt_cut,
                    "ratio": opt_cut / max_cut, "time_ms": search_ms},
        "baseline": {"gamma": ckpt["base_gamma"], "beta": ckpt["base_beta"],
                     "expected_cut": base_cut, "ratio": base_cut / max_cut},
    }

    with db() as conn:
        conn.execute("""INSERT INTO predictions
            (n, edges, gnn_ratio, optimal_ratio, baseline_ratio, gnn_ms, search_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (n, json.dumps(edges), result["gnn"]["ratio"], result["optimal"]["ratio"],
             result["baseline"]["ratio"], gnn_ms, search_ms))
    return result


@app.get("/history")
def history():
    with db() as conn:
        rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 10").fetchall()
        stats = conn.execute("""SELECT COUNT(*) AS count,
            AVG(gnn_ratio) AS gnn, AVG(optimal_ratio) AS optimal, AVG(baseline_ratio) AS baseline,
            AVG(gnn_ms) AS gnn_ms, AVG(search_ms) AS search_ms FROM predictions""").fetchone()
    return {"stats": dict(stats), "recent": [dict(r) for r in rows]}


# Serve the web page. This line must stay last, below all the routes above.
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")