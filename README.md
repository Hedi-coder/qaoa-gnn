QAOA angle predictor

A graph neural network that predicts the two angles (γ, β) of depth-1 QAOA for MaxCut, so the usual angle search can be skipped.

Live demo: hedi-coder.github.io/qaoa-gnn. Draw a graph, get the predicted angles, and compare them with a full search and a fixed default. It runs entirely in your browser.

Results

On 100 random graphs (6–10 nodes) that the model never saw during training:

Angles from	Mean approximation ratio
Full search (grid + L-BFGS-B)	0.8073
GNN prediction	0.8071
Fixed average angles	0.7996

The GNN closes about 97% of the gap between fixed angles and the optimum, with no search.

Limitations:

Depth 1 only (two angles).
Small graphs (6–10 nodes), simulated exactly on a classical computer.
Fixed angles are already a strong baseline here, because optimal depth-1 angles concentrate across similar graphs. The gap the GNN closes is real but small.
At this size the full search is still fast. The case for prediction is scaling: the search needs many simulations, each costing 2ⁿ, while the GNN does no simulation at all.
How it works
Data. A numpy statevector simulator of depth-1 QAOA for MaxCut. For 1,000 random connected Erdős–Rényi graphs, the best (γ, β) is found with a coarse grid search followed by L-BFGS-B.
A label symmetry. On graphs where every node has even degree, every cut is even, so (γ, β) and (π−γ, π/2−β) give the same result. Left alone, these mirrored optima would give the model two different "right answers" for similar graphs. All labels are mapped to one branch before training.
Model. A 3-layer GIN (PyTorch Geometric) with degree-based node features, mean + max pooling and an MLP head, trained with MSE on the angles.
Serving.
backend/ is a FastAPI service with a /predict endpoint and SQLite logging. The trained weights are exported to numpy, so the server runs without PyTorch.
docs/ is the live site. The simulator, optimiser and GNN forward pass are ported to JavaScript and run client-side, verified against the Python versions to machine precision.
Run it yourself
bash
pip install numpy scipy networkx torch torch_geometric fastapi uvicorn
python -m data.generate        # build the dataset
python -m model.train          # train and evaluate
python -m model.export         # weights -> numpy
python -m model.export_json    # weights -> JSON for the browser
uvicorn backend.main:app       # full-stack version at localhost:8000
Related work

Predicting QAOA parameters with graph neural networks is an active research topic. This project is a small end-to-end version of the idea, built to learn. See for example:

Liang et al., Graph Learning for Parameter Prediction of Quantum Approximate Optimization Algorithm (2024), arXiv:2403.03310
Jiang et al., QSeer: A Quantum-Inspired Graph Neural Network for Parameter Initialization in QAOA Circuits (2025), arXiv:2505.06810
Brandão et al., For fixed control parameters the quantum approximate optimization algorithm's objective function value concentrates for typical instances (2018), arXiv:1812.04170
Built by

Hedieh Mostowfi · LinkedI
