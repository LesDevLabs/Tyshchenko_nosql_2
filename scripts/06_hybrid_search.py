import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)

corpus_tokens = [(row["title"] + " " + row["abstract"]).lower().split() for _, row in df.iterrows()]
bm25 = BM25Okapi(corpus_tokens)

def bm25_search(query, top_k=TOP_K):
    scores = bm25.get_scores(query.lower().split())
    return [{"idx": int(i), "score": float(scores[i]), "title": df.iloc[i]["title"],
             "category": df.iloc[i]["category"], "year": int(df.iloc[i]["year"]), "rank": r + 1}
            for r, i in enumerate(np.argsort(scores)[::-1][:top_k])]

def vector_search(query, top_k=TOP_K):
    res = index.query(vector=model.encode(query, normalize_embeddings=True).tolist(), top_k=top_k, include_metadata=True)
    results = []
    for rank, m in enumerate(res["matches"], 1):
        meta = m["metadata"]
        local = df.index[df["id"] == meta.get("arxiv_id", "")]
        results.append({"idx": int(local[0]) if len(local) > 0 else -1, "pinecone_id": m["id"],
                        "score": float(m["score"]), "title": meta.get("title", ""),
                        "category": meta.get("category", ""), "year": meta.get("year", 0), "rank": rank})
    return results

def rrf(*lists, k=60, top_k=TOP_K):
    scores, meta = {}, {}
    for lst in lists:
        for item in lst:
            uid = str(item.get("idx", item.get("pinecone_id", item["title"])))
            scores[uid] = scores.get(uid, 0.0) + 1.0 / (k + item["rank"])
            meta[uid] = item
    return [{**meta[uid], "rrf_score": s} for uid, s in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]]

def show(results, label, rrf_mode=False):
    print(f"  {label}")
    for i, r in enumerate(results[:3], 1):
        score = f"rrf={r['rrf_score']:.4f}" if rrf_mode else f"{r.get('score', 0):.4f}"
        print(f"    #{i} {score} {r['title'][:55]}")

QUERIES = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text",
]

for q in QUERIES:
    print(f"\n{q} ")
    bm = bm25_search(q)
    vc = vector_search(q)
    hy = rrf(bm, vc)
    show(bm, "BM25")
    show(vc, "Векторний")
    show(hy, "Гібридний RRF", rrf_mode=True)
