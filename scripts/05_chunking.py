import os
import re
import time
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
BATCH_SIZE = 100
N_PAPERS = 30
FIXED_WORDS = 80
FIXED_OVERLAP = 20
SEMANTIC_MAX_WORDS = 100

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")

def fixed_size_chunks(text, chunk_words=FIXED_WORDS, overlap=FIXED_OVERLAP):
    words, chunks, step = text.split(), [], chunk_words - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start: start + chunk_words])
        if chunk.strip():
            chunks.append(chunk)
        if start + chunk_words >= len(words):
            break
    return chunks

def semantic_chunks(text, max_words=SEMANTIC_MAX_WORDS):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, current, current_len = [], [], 0
    for sent in sentences:
        sent_len = len(sent.split())
        if current_len + sent_len > max_words and current:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sent)
        current_len += sent_len
    if current:
        chunks.append(" ".join(current))
    return chunks

df["abstract_len"] = df["abstract"].str.split().str.len()
top_papers = df.nlargest(N_PAPERS, "abstract_len").reset_index(drop=True)

fixed_all, semantic_all = [], []
for _, row in top_papers.iterrows():
    text = row["title"] + " [SEP] " + row["abstract"]
    for ci, chunk in enumerate(fixed_size_chunks(text)):
        fixed_all.append({"arxiv_id": row["id"], "title": row["title"], "chunk": chunk,
                          "chunk_no": ci, "year": int(row["year"]), "category": row["category"]})
    for ci, chunk in enumerate(semantic_chunks(text)):
        semantic_all.append({"arxiv_id": row["id"], "title": row["title"], "chunk": chunk,
                             "chunk_no": ci, "year": int(row["year"]), "category": row["category"]})

print(f"Fixed: {len(fixed_all)} чанків | Semantic: {len(semantic_all)} чанків")

def get_or_create_index(name):
    if name not in [idx.name for idx in pc.list_indexes()]:
        pc.create_index(name=name, dimension=VECTOR_DIM, metric="cosine",
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)
    return pc.Index(name)

def upload_chunks(chunks_list, index_name):
    idx = get_or_create_index(index_name)
    texts = [c["chunk"] for c in chunks_list]
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    for start in range(0, len(chunks_list), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(chunks_list))
        batch = [{"id": f"{c['arxiv_id']}_chunk_{c['chunk_no']}", "values": embeddings[i].tolist(),
                  "metadata": {"arxiv_id": c["arxiv_id"], "title": c["title"], "chunk": c["chunk"][:500],
                               "chunk_no": c["chunk_no"], "year": c["year"], "category": c["category"]}}
                 for i, c in enumerate(chunks_list[start:end])]
        idx.upsert(vectors=batch)
    print(f"{index_name}: {idx.describe_index_stats()['total_vector_count']} векторів")

upload_chunks(fixed_all, "arxiv-chunks-fixed")
upload_chunks(semantic_all, "arxiv-chunks-semantic")

def search_chunks(query, index_name, top_k=5):
    idx = pc.Index(index_name)
    res = idx.query(vector=model.encode(query, normalize_embeddings=True).tolist(),
                    top_k=top_k, include_metadata=True)
    print(f"\n[{index_name}] «{query[:45]}»")
    for i, m in enumerate(res["matches"], 1):
        meta = m["metadata"]
        print(f"  #{i} {m['score']:.4f} {meta['title'][:50]}")
        print(f"       {meta['chunk'][:80]}...")

for q in ["deep learning image classification", "natural language processing transformers"]:
    search_chunks(q, "arxiv-chunks-fixed")
    search_chunks(q, "arxiv-chunks-semantic")
