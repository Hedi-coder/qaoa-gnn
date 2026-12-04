import json, random
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from qaoa import cut_values, expectation
from model.gnn import AngleGNN, graph_to_data, canonical

torch.manual_seed(0)
random.seed(0)

# 1. Load the dataset and put every label on the same branch
samples = json.load(open("data/dataset.json"))
for s in samples:
    s["gamma"], s["beta"] = canonical(s["gamma"], s["beta"])
random.shuffle(samples)
train, val, test = samples[:800], samples[800:900], samples[900:]

to_data = lambda ss: [graph_to_data(s["n"], s["edges"], s["gamma"], s["beta"]) for s in ss]
train_loader = DataLoader(to_data(train), batch_size=32, shuffle=True)
val_loader = DataLoader(to_data(val), batch_size=100)

# 2. Baseline: always predict the average training angles
base_gamma = float(np.mean([s["gamma"] for s in train]))
base_beta = float(np.mean([s["beta"] for s in train]))

# 3. Train
model = AngleGNN()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = torch.nn.MSELoss()
best_val, best_state = float("inf"), None
for epoch in range(1, 151):
    model.train()
    for batch in train_loader:
        opt.zero_grad()
        loss = loss_fn(model(batch), batch.y)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        val_loss = sum(loss_fn(model(b), b.y).item() for b in val_loader)
    if val_loss < best_val:
        best_val, best_state = val_loss, {k: v.clone() for k, v in model.state_dict().items()}
    if epoch % 25 == 0:
        print(f"epoch {epoch:3d}  val MSE {val_loss:.5f}")

model.load_state_dict(best_state)
torch.save({"state": best_state, "base_gamma": base_gamma, "base_beta": base_beta},
           "model/model.pt")

# 4. The test that matters: how good are the cuts with each set of angles?
model.eval()
r_opt, r_gnn, r_base = [], [], []
for s in test:
    cuts = cut_values(s["n"], s["edges"])
    with torch.no_grad():
        g, b = model(graph_to_data(s["n"], s["edges"])).squeeze().tolist()
    mc = s["max_cut"]
    r_opt.append(s["expected_cut"] / mc)
    r_gnn.append(expectation(g, b, s["n"], cuts) / mc)
    r_base.append(expectation(base_gamma, base_beta, s["n"], cuts) / mc)

print(f"\nbaseline angles: gamma={base_gamma:.3f}, beta={base_beta:.3f}")
print(f"approximation ratio on 100 unseen graphs")
print(f"  optimal angles : {np.mean(r_opt):.4f}")
print(f"  GNN prediction : {np.mean(r_gnn):.4f}")
print(f"  fixed baseline : {np.mean(r_base):.4f}")