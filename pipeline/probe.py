"""Linear probes on frozen features: logistic regression for the visual type and one classifier per function.
The regularisation C is chosen by 4-fold cross-validation grouped by paper on the training split, never on the test split.

Usage: probe.py image|image+text OUT.jsonl --work WORK_DIR     (features from probe_features.py for train and test)"""
import argparse, json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize
HERE = os.path.dirname(os.path.abspath(__file__)); BENCH = os.path.join(HERE, "..", "benchmark"); sys.path.insert(0, HERE)
from annotate import FN

ap = argparse.ArgumentParser(); ap.add_argument("feats"); ap.add_argument("out"); ap.add_argument("--work", required=True)
a = ap.parse_args()
G = {r["fig_id"]: r for r in map(json.loads, open(os.path.join(BENCH, "train.jsonl")))}; IDS = list(G)
HIDS = [json.loads(l)["fig_id"] for l in open(os.path.join(BENCH, "test.jsonl"))]
X, XH = (np.concatenate([normalize(np.load(os.path.join(a.work, f"feat_{f}_{split}.npy"))) for f in a.feats.split("+")], 1)
         for split in ("train", "test"))
assert len(X) == len(IDS) and len(XH) == len(HIDS)
y = np.array([G[i]["vt"] for i in IDS])
g = np.array([i.rsplit("-", 1)[0] for i in IDS]); sc = {}
for c in (0.3, 1, 3, 10, 30, 100):
    sc[c] = np.mean([(LogisticRegression(C=c, max_iter=5000).fit(X[tr], y[tr]).predict(X[te]) == y[te]).mean()
                     for tr, te in GroupKFold(4).split(X, y, g)])
C = max(sc, key=sc.get); print("CV accuracy by C:", {k: round(v, 3) for k, v in sc.items()}, "-> C =", C)
vt = LogisticRegression(C=C, max_iter=5000).fit(X, y).predict(XH)
P = np.zeros((len(HIDS), len(FN)))
for j, f in enumerate(FN):
    yf = np.array([f in G[i]["fn"] for i in IDS])
    if yf.sum() >= 2:
        P[:, j] = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(X, yf).predict_proba(XH)[:, 1]
with open(a.out, "w") as o:
    for k, i in enumerate(HIDS):
        f = [FN[j] for j in np.where(P[k] > 0.5)[0]] or [FN[int(np.argmax(P[k]))]]
        o.write(json.dumps({"fig_id": i, "vt": str(vt[k]), "fn": f, "tasks": [], "methods": [], "datasets": [],
                            "metrics": [], "panels": [], "kw": []}) + "\n")
print(a.out, len(HIDS))
