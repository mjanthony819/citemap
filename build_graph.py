"""Build the Relate graph store (store/citemap.relate) from an ogbn-arxiv subgraph."""
import gzip, numpy as np, pandas as pd, relate, os, sys, time
D = "data/arxiv"; N_SUB = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
rd = lambda p, **k: pd.read_csv(f"{D}/{p}", header=None, **k)
edges = rd("raw/edge.csv.gz").values; year = rd("raw/node_year.csv.gz")[0].values
label = rd("raw/node-label.csv.gz")[0].values
cats = rd("mapping/labelidx2arxivcategeory.csv.gz", skiprows=1)[1].values
pid = rd("mapping/nodeidx2paperid.csv.gz", skiprows=1)[1].values
split = {s: rd(f"split/time/{s}.csv.gz")[0].values for s in ["train", "valid", "test"]}
rng = np.random.default_rng(0)
# random-walk-free subgraph: sample a random node set, keep induced edges
keep = np.sort(rng.choice(len(year), N_SUB, replace=False))
inb = np.zeros(len(year), bool); inb[keep] = True
e = edges[inb[edges[:, 0]] & inb[edges[:, 1]]]
sp = np.empty(len(year), object)
for s, ix in split.items(): sp[ix] = s
print("nodes", len(keep), "edges", len(e))
os.makedirs("store", exist_ok=True)
import shutil; shutil.rmtree("store/citemap.relate", ignore_errors=True)
c = relate.connect("store/citemap.relate"); t = time.time()
c.execute("CREATE INDEX paper_idx FOR (p:Paper) ON (p.idx)")
rows = [dict(idx=int(i), year=int(year[i]), area=str(cats[label[i]]), label=int(label[i]), split=str(sp[i]), arxiv_mag_id=int(pid[i])) for i in keep]
for k in range(0, len(rows), 2000):
    c.execute("UNWIND $r AS x CREATE (:Paper {idx:x.idx, year:x.year, area:x.area, label:x.label, split:x.split, mag_id:x.arxiv_mag_id})", {"r": rows[k:k+2000]})
print("nodes loaded", time.time() - t)
er = [dict(a=int(a), b=int(b)) for a, b in e]
for k in range(0, len(er), 1000):
    c.execute("UNWIND $r AS x MATCH (a:Paper {idx:x.a}), (b:Paper {idx:x.b}) CREATE (a)-[:CITES]->(b)", {"r": er[k:k+1000]})
    if k % 10000 == 0: print(k, time.time() - t, flush=True)
c.commit() if not c.autocommit else None
c.close(); print("done", time.time() - t, sum(f.stat().st_size for f in __import__("pathlib").Path("store").rglob("*") if f.is_file()))
