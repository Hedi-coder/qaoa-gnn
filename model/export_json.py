import json
import numpy as np

# Turn the exported weights into JSON, which a web browser can read.
W = np.load("model/weights.npz")
out = {k: W[k].tolist() for k in W.files}
with open("docs/weights.json", "w") as fh:
    json.dump(out, fh)
print("saved docs/weights.json with", len(out), "entries")
