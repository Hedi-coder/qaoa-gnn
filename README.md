QAOA angle predictor

A graph neural network that predicts the two angles (γ, β) of depth-1 QAOA for MaxCut, replacing the "classic" optimization stage of the "hybrid" QAOA algortithm. 

Live demo: hedi-coder.github.io/qaoa-gnn. Draw a graph, get the predicted angles, and compare them with a full search and a fixed default.

The idea in a nutshell: QAOA (quantum approximate optimization algorithm) is a hybrid quantum-classical algorithm designed for combinatorial optimization problems, for example the popular Max-Cut problem. Max-Cut itself is already a problem with graph structure. So in this project I replaced the classical approach (conventional paramater optimizer) with GNN (graph neural network) i.e. applied a machine learning approach that predicts promising QAOA parameters (β and γ) - instead of relying on iterative classical optimization to fine-tune the parameters, guiding the quantum circuit toward better solutions.

The idea in more detail: QAOA is a quantum algorithm for problems like MaxCut: split the nodes of a network into two groups so that as many edges as possible cross between them. QAOA's core idea is to manipulate γ and β to steer the quantum circuit toward better solutions to the optimization problem.

The usual way to find good settings (γ and β) is trial and error. You run the algorithm, adjust, and run it again, hundreds of times. that's also the classic part of this hybrid solution.

But the right settings aren't random. They depend on the shape of the network. Networks are what graph neural networks are built to read. So the question was: can a GNN look at a network and predict the settings directly, skipping the search?
I'd been working with quantum algorithms on one side and graph neural networks on the other, and was curious as to see whether they could overlap. This is the catch: the input to QAOA is a graph. Delving a little deeper into the subject, this small roject was created. 

Others working on this
This isn't a new/un-thought idea. Researchers have been using GNNs and other models to predict QAOA settings. Some of the work in this area:

Liang et al., Graph Learning for Parameter Prediction of Quantum Approximate Optimization Algorithm (2024), arXiv:2403.03310
Jiang et al., QSeer: A Quantum-Inspired Graph Neural Network for Parameter Initialization in QAOA Circuits (2025), arXiv:2505.06810
Brandão et al., For fixed control parameters the quantum approximate optimization algorithm's objective function value concentrates for typical instances (2018), arXiv:1812.04170

How it's built

1. Making the training data. There's no quantum computer involved. A small simulator, written in numpy, reproduces exactly what QAOA would do on these networks. For 1,000 random networks, it finds the best settings the slow way. Those are the answers the model learns from.

2. Training the model. A graph neural network (built in PyTorch Geometric) reads each network node by node, passing information between neighbours, and outputs the two settings. It's trained in PyTorch on 800 networks, checked on 100, and tested on the last 100.

3. Backend. A FastAPI service (backend/) takes a network, returns the GNN's settings next to the full search and the default, and logs every request in SQLite. To keep it light, the trained model is exported out of PyTorch and rewritten in plain numpy, so the server doesn't need PyTorch at all.

4. Frontend. A plain HTML, CSS and JavaScript page (frontend/). You enter or pick a network, it's drawn on screen, and the results appear in a table, with a running history.

5. Running it in the browser. For the live site (docs/), everything moved into JavaScript: the simulator, the search and the trained model.

Developed by Hêdî Mostowfi
