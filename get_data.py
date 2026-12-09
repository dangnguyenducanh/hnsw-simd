"""Fetch / build the two benchmark datasets into data/ (gitignored, never redistributed).

  python get_data.py agnews     # 120,000 AG News train texts + 500 test texts -> MiniLM embeddings (CPU, ~15 min)
  python get_data.py glove      # glove-100-angular.hdf5 from ann-benchmarks (485 MB)
  python get_data.py agnews --n-docs 2000   # smoke test of the embedding recipe only (writes data/agnews_minilm_small.npz)

The AG News recipe is the one that made the file used for every number in results/ (the original repo's
real_benchmark.embeddings()): all-MiniLM-L6-v2, L2-normalized, float32. Re-embedding with another library version
changes the vectors in the last digits, so recall and QPS can move slightly; the ranking of the engines should not.
Needs for agnews only: pip install sentence-transformers datasets
"""
import argparse
import os
import urllib.request

import numpy as np

MODEL, QUERIES = "sentence-transformers/all-MiniLM-L6-v2", 500
GLOVE_URL = "http://ann-benchmarks.com/glove-100-angular.hdf5"
GLOVE_BYTES = 485_413_888  # Content-Length of the server's file, checked 2026-12-09


def agnews(n_docs):
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    ds = load_dataset("fancyzhx/ag_news")
    docs, queries = ds["train"]["text"][: n_docs or None], ds["test"]["text"][:QUERIES]
    model = SentenceTransformer(MODEL, device="cpu")

    def enc(texts):
        return model.encode(texts, batch_size=256, show_progress_bar=True, normalize_embeddings=True).astype(np.float32)

    path = "data/agnews_minilm_small.npz" if n_docs else "data/agnews_minilm.npz"
    np.savez(path, docs=enc(docs), queries=enc(queries))
    z = np.load(path)
    print(path, {k: z[k].shape for k in z}, "row norms", float(np.linalg.norm(z["docs"], axis=1).min()), "to",
          float(np.linalg.norm(z["docs"], axis=1).max()))


def glove():
    path = "data/glove-100-angular.hdf5"
    urllib.request.urlretrieve(GLOVE_URL, path)
    size = os.path.getsize(path)
    assert size == GLOVE_BYTES, f"{path}: {size} bytes, expected {GLOVE_BYTES}"
    print(path, size, "bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("agnews", "glove"))
    ap.add_argument("--n-docs", type=int, help="agnews only: embed just the first N docs (smoke test)")
    a = ap.parse_args()
    os.makedirs("data", exist_ok=True)
    agnews(a.n_docs) if a.dataset == "agnews" else glove()
