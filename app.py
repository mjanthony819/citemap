"""CiteMap UI: look up a paper, see its citation neighbourhood (live Cypher on the Relate store) and the model's area guess (abstains when unsure)."""
import json, numpy as np, pandas as pd, relate
from flask import Flask, request, render_template_string
app = Flask(__name__)
db = relate.connect("store/citemap.relate")  # opened writable only so the engine can create its WAL; app never writes
cats = json.load(open("categories.json"))
nodes = np.load("pred_nodes.npy"); P = np.load("pred_probs.npy").astype(np.float32); pos = {int(v): i for i, v in enumerate(nodes)}
THR = json.load(open("results.json"))["features + Relate neighbourhood"]["abstain_threshold"]
Q = lambda q, **p: db.execute(q, p).fetchall()
PAGE = """<!doctype html><title>CiteMap</title><style>
body{background:#1c1f1c;color:#e6e8e3;font:16px system-ui;max-width:860px;margin:30px auto;padding:0 16px}
h1{color:#b6f23a;margin:0}small,.m{color:#9aa095}input{background:#262a26;color:#e6e8e3;border:1px solid #3a3f3a;padding:8px;width:160px}
button{background:#b6f23a;color:#1c1f1c;border:0;padding:9px 14px;font-weight:700}.c{background:#262a26;border:1px solid #3a3f3a;padding:14px;margin:14px 0;border-radius:6px}
.l{color:#b6f23a;font-weight:700}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:4px 8px;border-bottom:1px solid #3a3f3a}a{color:#b6f23a}</style>
<h1>CiteMap</h1><small>Citation graph in a Relate file store &middot; ogbn-arxiv subgraph ({{n}} papers)</small>
<form class=c>Paper id (idx) <input name=idx value="{{idx}}"> <button>Look up</button> <a href="/?idx={{rnd}}">random test paper</a></form>
{% if p %}<div class=c><b>Paper #{{p.idx}}</b> &middot; {{p.year}} &middot; split: {{p.split}} <span class=m>(arXiv/MAG id {{p.mag}})</span><br>
True area: <span class=l>{{p.area}}</span><br>
Model: {% if p.pred %}<span class=l>{{p.pred}}</span> ({{p.conf}}% confidence){% else %}<span class=l>abstains</span> (top guess {{p.top}} at {{p.conf}}%, below the {{thr}} threshold){% endif %}</div>
<div class=c><b>Cites ({{out|length}})</b><table>{% for r in out %}<tr><td><a href="/?idx={{r.i}}">#{{r.i}}</a></td><td>{{r.y}}</td><td>{{r.a}}</td></tr>{% endfor %}</table></div>
<div class=c><b>Cited by ({{inn|length}})</b><table>{% for r in inn %}<tr><td><a href="/?idx={{r.i}}">#{{r.i}}</a></td><td>{{r.y}}</td><td>{{r.a}}</td></tr>{% endfor %}</table></div>
<div class=c><b>Neighbour areas (Cypher)</b>: {% for k,v in mix %}{{k}} &times;{{v}}{{", " if not loop.last}}{% endfor %}</div>
{% elif idx %}<div class=c>Paper not in this subgraph.</div>{% endif %}
<small>Test-split accuracy numbers are in the README. Not every paper is answered: low-confidence ones are abstained.</small>"""
@app.route("/")
def home():
    idx = request.args.get("idx", "").strip(); rnd = int(np.random.choice(nodes)); ctx = dict(idx=idx, n=len(nodes), rnd=rnd, p=None, thr=THR)
    if idx.isdigit():
        r = Q("MATCH (p:Paper {idx:$i}) RETURN p.idx AS idx, p.year AS year, p.area AS area, p.split AS split, p.mag_id AS mag", i=int(idx))
        if r:
            pr = P[pos[int(idx)]]; k = int(pr.argmax()); conf = round(float(pr[k]) * 100, 1); p = dict(r[0].items()) if hasattr(r[0], "items") else dict(zip(r[0].keys(), r[0].values()))
            p.update(pred=cats[k] if pr[k] >= THR else None, top=cats[k], conf=conf); ctx["p"] = p
            ctx["out"] = Q("MATCH (p:Paper {idx:$i})-[:CITES]->(q:Paper) RETURN q.idx AS i, q.year AS y, q.area AS a ORDER BY q.year", i=int(idx))
            ctx["inn"] = Q("MATCH (q:Paper)-[:CITES]->(p:Paper {idx:$i}) RETURN q.idx AS i, q.year AS y, q.area AS a ORDER BY q.year", i=int(idx))
            ctx["mix"] = [(r["a"], r["n"]) for r in Q("MATCH (p:Paper {idx:$i})-[:CITES]-(q:Paper) RETURN q.area AS a, count(*) AS n ORDER BY n DESC LIMIT 5", i=int(idx))]
    return render_template_string(PAGE, **ctx)
if __name__ == "__main__": app.run(port=5055, threaded=False)
