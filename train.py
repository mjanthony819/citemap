"""Train on features vs features + Relate-queried neighbourhood. Metrics: official OGB time-split TEST only."""
import numpy as np, pandas as pd, relate, time, json, torch, torch.nn as nn
D = "data/arxiv"; torch.manual_seed(0); np.random.seed(0)
rd = lambda p: pd.read_csv(f"{D}/{p}", header=None)
X = rd("raw/node-feat.csv.gz").values.astype(np.float32)
y = rd("raw/node-label.csv.gz")[0].values
split = {s: rd(f"split/time/{s}.csv.gz")[0].values for s in ["train", "valid", "test"]}
# --- graph comes from the Relate store via Cypher ---
c = relate.connect("store/citemap.relate", read_only=True); t = time.time()
rows = c.execute("MATCH (a:Paper)-[:CITES]->(b:Paper) RETURN a.idx AS a, b.idx AS b").fetchall()
nodes = np.array([r["i"] for r in c.execute("MATCH (p:Paper) RETURN p.idx AS i").fetchall()])
E = np.array([[r["a"], r["b"]] for r in rows]); c.close(); del rows; import gc; gc.collect()
print("edges from Relate:", len(E), round(time.time() - t, 1), "s")
n = len(X); inn = np.zeros(n, bool); inn[nodes] = True
split = {k: v[inn[v]] for k, v in split.items()}; print({k: len(v) for k, v in split.items()})
def mean_agg(src, dst):
    s = np.zeros_like(X); deg = np.zeros(n, np.float32)
    np.add.at(s, src, X[dst]); np.add.at(deg, src, 1)
    return s / np.maximum(deg, 1)[:, None], deg
out_m, out_d = mean_agg(E[:, 0], E[:, 1])   # papers I cite
in_m, in_d = mean_agg(E[:, 1], E[:, 0])     # papers citing me (up to 2020 only)
feats = {"features only": X,
         "features + Relate neighbourhood": np.hstack([X, out_m, in_m, np.log1p(out_d)[:, None], np.log1p(in_d)[:, None]])}
feats = {k: v[nodes] for k, v in feats.items()}; y = y[nodes]
pos = -np.ones(n, int); pos[nodes] = np.arange(len(nodes)); split = {k: pos[v] for k, v in split.items()}
del X, out_m, in_m; gc.collect()
def fit(F, ep=60):
    mu, sd = F[split["train"]].mean(0), F[split["train"]].std(0) + 1e-6
    F = torch.tensor((F - mu) / sd); yy = torch.tensor(y)
    m = nn.Sequential(nn.Linear(F.shape[1], 512), nn.ReLU(), nn.Dropout(0.5), nn.Linear(512, 40))
    opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-5); tr = torch.tensor(split["train"]); best = (0, None)
    for e in range(ep):
        m.train(); p = tr[torch.randperm(len(tr))]
        for i in range(0, len(p), 1024):
            b = p[i:i+1024]; opt.zero_grad(); nn.functional.cross_entropy(m(F[b]), yy[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): va = (m(F[split["valid"]]).argmax(1) == yy[split["valid"]]).float().mean().item()
        if va > best[0]: best = (va, {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[1]); m.eval()
    with torch.no_grad(): P = torch.softmax(m(F), 1).numpy()
    del F; return m, P, best[0], (mu, sd)
res = {}
for name, F in feats.items():
    m, P, va, norm = fit(F); pr = P.argmax(1); conf = P.max(1)
    # abstain threshold picked on VALID: smallest conf giving >=80% valid accuracy on answered papers
    v = split["valid"]; ths = np.linspace(0.3, 0.99, 70); thr = 0.99
    for th in ths:
        k = conf[v] >= th
        if k.sum() > 200 and (pr[v][k] == y[v][k]).mean() >= 0.80: thr = th; break
    te = split["test"]; k = conf[te] >= thr
    res[name] = dict(valid_acc=round(va, 4), test_acc=round(float((pr[te] == y[te]).mean()), 4), abstain_threshold=round(float(thr), 3),
                     test_coverage=round(float(k.mean()), 4), test_acc_when_answering=round(float((pr[te][k] == y[te][k]).mean()), 4))
    print(name, res[name], flush=True)
    if name.startswith("features +"):
        torch.save({"state": m.state_dict(), "mu": norm[0], "sd": norm[1], "thr": thr}, "model.pt"); np.save("pred_nodes.npy", nodes); np.save("pred_probs.npy", P.astype(np.float16))
json.dump(res, open("results.json", "w"), indent=2)
