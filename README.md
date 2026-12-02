# CiteMap

CiteMap puts a citation graph into a [Relate](https://relatedb.ai) store and uses the graph to guess a paper's arXiv subject area, abstaining when it is not confident. Built for the Relate by Neo4j Hackathon.

- Data: a random 60,000-paper subgraph of **ogbn-arxiv** (OGB, license **ODC-BY**, https://ogb.stanford.edu/docs/nodeprop/) with its 156,253 citation edges between those papers. Raw data is not in this repo.
- Task: predict a paper's subject area (40 classes) from its 128-d text embedding plus what it cites and what cites it.

## How Relate is used, and why

- **Mode: directory.** Relate keeps the graph as a persistent store directory at `store/citemap.relate/` (parquet files plus manifest, committed to this repo, about 3 MB, so judges can open it without rebuilding). `relate.connect("store/citemap.relate")` opens it.
- `build_graph.py` writes `(:Paper {idx, year, area, label, split, mag_id})-[:CITES]->(:Paper)` with `UNWIND` batch `CREATE` and an index on `Paper.idx`.
- `train.py` does **not** read edges from the raw OGB files. It reads the graph back out of Relate with Cypher (`MATCH (a:Paper)-[:CITES]->(b:Paper)`), builds neighbourhood features from those results, then trains.
- `app.py` runs live Cypher per request: outgoing citations, incoming citations, and a count of neighbour areas (`MATCH (p)-[:CITES]-(q) RETURN q.area, count(*)`).
- Why a graph DB: the useful signal is relational (what a paper cites and who cites it). Querying that in Cypher keeps the model input and the UI on the same source of truth.

## Results (official OGB time split, test set only, 17,358 papers in this subgraph)

Train = papers up to 2017, valid = 2018, test = 2019 onward. Model chosen on valid; test touched once.

| Model | Test accuracy | Test coverage at abstain threshold | Accuracy when answering |
|---|---|---|---|
| Features only (MLP) | 54.4% | 35.2% | 78.4% |
| Features + Relate neighbourhood (MLP) | **60.0%** | 50.0% | 78.5% |

The abstain threshold is picked on valid (lowest confidence where answered accuracy is at least 80%). On test it lands at about 78%, slightly under the 80% target. So the graph lifts accuracy by 5.6 points, and the same answered-accuracy lets the model answer more papers (50% vs 35%).

Limits, stated plainly:
- It is a 60k-paper random subgraph, so papers have about 5 links on average instead of 14 in the full graph. Full-graph numbers would differ. I used a subgraph because the full graph did not fit in the memory of the machine I built on.
- Neighbour features use text embeddings of neighbours, never their labels.
- Not a state-of-the-art result; published OGB models using the full graph score higher. This is a working graph + ML demo, not a benchmark entry.
- Single seed, no confidence intervals.
- The area label is the arXiv category the paper was filed under. The model gives a guess, not a judgment of the paper.

## Run it

```bash
pip install -r requirements.txt
python app.py            # open http://localhost:5055 (uses the committed store and predictions)
```
Open `http://localhost:5055/?idx=682` for a test-split paper whose abstention you can inspect. Use "random test paper" for others.

To rebuild everything:
```bash
mkdir data && cd data && curl -O https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip && unzip arxiv.zip && cd ..
python build_graph.py 60000   # builds store/citemap.relate (~6 s)
python train.py               # writes results.json, model.pt, pred_*.npy (~1 min, CPU, needs ~2 GB RAM)
```
No API keys or paid services are used.

## AI disclosure
This project was built by an AI agent (Instinct) working for the hackathon participant. The AI wrote the code, ran the training and wrote this README. Relate/Neo4j libraries, PyTorch, Flask, pandas and numpy are used as libraries. The dataset is ogbn-arxiv (ODC-BY), used with attribution to OGB (Hu et al., 2020) and the Microsoft Academic Graph.

Started Dec 2, 2026 (within the contest period).
