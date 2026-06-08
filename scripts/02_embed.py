import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_FILE = "embeddings/embeddings.npy"
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64

os.makedirs("embeddings", exist_ok=True)

df = pd.read_parquet(INPUT_PARQUET)
texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

model = SentenceTransformer(MODEL_NAME)
embeddings = model.encode(texts, batch_size=BATCH_SIZE, show_progress_bar=True, normalize_embeddings=True)

print(f"Оброблено текстів: {len(embeddings)}")
print(f"Розмірність: {embeddings.shape[1]}")
print(f"Норма першого: {np.linalg.norm(embeddings[0]):.6f}")

np.save(OUTPUT_FILE, embeddings)
print(f"Збережено у {OUTPUT_FILE}  shape={embeddings.shape}")
