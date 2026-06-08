import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")

def encode(query):
    return model.encode(query, normalize_embeddings=True).tolist()

def show(matches, label):
    print(f"\n{label}")
    for i, m in enumerate(matches, start=1):
        meta = m["metadata"]
        print(f"  #{i} [{meta.get('category')}] {meta.get('year')} score={m['score']:.4f} {meta.get('title','')[:60]}")
        print(f"      {meta.get('abstract','')[:100]}...")

QUERY = "teaching machines to recognize objects in pictures"
QUERY_RL = "reinforcement learning policy optimization"

# Семантичний пошук топ-5
show(index.query(vector=encode(QUERY), top_k=TOP_K, include_metadata=True)["matches"],
     f"Семантичний: \"{QUERY[:45]}...\"")

# Фільтр A — cs.LG, 2021+
show(index.query(vector=encode(QUERY_RL), top_k=TOP_K, include_metadata=True,
    filter={"year": {"$gte": 2021}, "category": {"$eq": "cs.LG"}})["matches"],
     "Фільтр A: cs.LG 2021+")

# Фільтр B — до 2015
show(index.query(vector=encode(QUERY_RL), top_k=TOP_K, include_metadata=True,
    filter={"year": {"$lt": 2015}})["matches"],
     "Фільтр B: до 2015")

# Порівняння метрик локально — топ-5 для кожної
embeddings = np.load("embeddings/embeddings.npy")
query_vec = np.array(encode(QUERY))
cosine = embeddings @ query_vec
dot = embeddings @ query_vec
l2 = np.linalg.norm(embeddings - query_vec, axis=1)

def show_local(indices, scores, label):
    print(f"\n{label}")
    for i, idx in enumerate(indices, 1):
        print(f"  #{i} score={scores[idx]:.4f} [{df.iloc[idx]['category']}] {df.iloc[idx]['year']} {df.iloc[idx]['title'][:60]}")

show_local(np.argsort(cosine)[::-1][:TOP_K], cosine, "Cosine similarity")
show_local(np.argsort(dot)[::-1][:TOP_K], dot, "Dot product")
show_local(np.argsort(l2)[:TOP_K], -l2, "L2 distance")
