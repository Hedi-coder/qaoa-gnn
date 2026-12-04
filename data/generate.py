import json, random
import networkx as nx
from qaoa import best_angles

random.seed(0)
samples = []
while len(samples) < 1000:
    n = random.randint(6, 10)
    p = random.uniform(0.3, 0.7)
    G = nx.erdos_renyi_graph(n, p, seed=random.randint(0, 10**9))
    if not nx.is_connected(G):
        continue
    edges = [list(e) for e in G.edges()]
    gamma, beta, f, maxcut = best_angles(n, edges)
    samples.append({"n": n, "edges": edges, "gamma": gamma, "beta": beta,
                    "expected_cut": f, "max_cut": maxcut, "ratio": f / maxcut})
    if len(samples) % 100 == 0:
        print(len(samples), "graphs done")

with open("data/dataset.json", "w") as fh:
    json.dump(samples, fh)

ratios = [s["ratio"] for s in samples]
print("mean approximation ratio:", sum(ratios) / len(ratios))
print("gamma range:", min(s["gamma"] for s in samples), max(s["gamma"] for s in samples))
print("beta range: ", min(s["beta"] for s in samples), max(s["beta"] for s in samples))    