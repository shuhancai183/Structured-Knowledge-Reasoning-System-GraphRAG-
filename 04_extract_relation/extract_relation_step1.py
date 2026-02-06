
from __future__ import annotations
import os
import time
from typing import List, Dict, Any, Tuple, Set

import numpy as np
import torch
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer


MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = "ai_tutor"

SRC_COLLECTION = "final_concepts_full"
REL_COLLECTION = "final_relation"

EMBED_FIELD = "embedding"
INFERRED_FIELD = "inferred_related_concepts"

EMBED_MODEL = "/root/autodl-tmp/bge-base-en-v1.5"

SIM_THRESHOLD = 0.70

EMB_BATCH_SIZE = 64  
TOP_K = 1

try:
    torch.set_num_threads(16)
    torch.set_num_interop_threads(16)
except Exception:
    pass

client = MongoClient(MONGO_URI)
db = client[DB_NAME]

concepts = db[SRC_COLLECTION]
relations = db[REL_COLLECTION]

print("[INFO] Loading embedding model: bge-base-en-v1.5 (CPU)")
EMBEDDER = SentenceTransformer(EMBED_MODEL, device="cpu")


def _fmt(x: Any) -> str:
    if x is None:
        return ""
    return str(x)


def _normalize_surface(s: str) -> str:
    return (s or "").strip().lower()


def ensure_embeddings():
    missing = list(concepts.find(
        {EMBED_FIELD: {"$exists": False}},
        {"_id": 1, "name": 1}
    ))
    print(f"[EMB] Missing embeddings: {len(missing)}")

    if not missing:
        print("[EMB] All embeddings ready.")
        return

    names = [_fmt(doc["name"]) for doc in missing]
    ids = [doc["_id"] for doc in missing]

    print("[EMB] Encoding names using bge-base ...")
    emb_matrix = EMBEDDER.encode(
        names,
        normalize_embeddings=True,
        batch_size=EMB_BATCH_SIZE,
        show_progress_bar=True
    )

    for _id, emb in zip(ids, emb_matrix):
        concepts.update_one(
            {"_id": _id},
            {"$set": {EMBED_FIELD: emb.tolist()}}
        )

    print("[EMB] Done generating name embeddings.")


def load_embeddings():
    docs = list(concepts.find(
        {EMBED_FIELD: {"$exists": True}},
        {"_id": 1, "name": 1, EMBED_FIELD: 1}
    ))

    if not docs:
        raise RuntimeError("No embeddings found. Run ensure_embeddings() first.")

    emb_matrix = np.array([d[EMBED_FIELD] for d in docs], dtype="float32")
    print(f"[EMB] Loaded {len(docs)} concept embeddings, dim={emb_matrix.shape[1]}")
    return docs, emb_matrix


def embedding_batch_top1(query_texts: List[str], all_docs, all_embs):
    if not query_texts:
        return [], []

    q_embs = EMBEDDER.encode(
        query_texts,
        normalize_embeddings=True,
        batch_size=EMB_BATCH_SIZE,
        show_progress_bar=False
    )

    q_embs = np.array(q_embs, dtype="float32")
    sims = q_embs @ all_embs.T

    idx = np.argmax(sims, axis=1)
    best_sims = sims[np.arange(len(idx)), idx]

    best_docs = [all_docs[int(i)] for i in idx]
    return best_docs, [float(s) for s in best_sims]


def build_relations():
    ensure_embeddings()
    all_docs, all_embs = load_embeddings()

    print("[REL] Resetting final_relation ...")
    relations.drop()
    relations.create_index([("source_id", 1), ("target_id", 1)], unique=True)

    cursor = concepts.find(
        {INFERRED_FIELD: {"$exists": True}},
        {"_id": 1, "name": 1, INFERRED_FIELD: 1}
    )

    seen: Set[tuple] = set()
    kept = 0
    dropped = 0

    total = concepts.count_documents({INFERRED_FIELD: {"$exists": True}})
    print(f"[REL] Concepts with inferred_related_concepts: {total}")

    for c in cursor:
        src_id = c["_id"]
        src_name = c["name"]
        lst = c.get(INFERRED_FIELD, []) or []

        print(f"\n[REL] Source: {src_name} ({src_id}), inferred={len(lst)}")

        surface_forms = []
        query_texts = []

        for w in lst:
            surface = (w or "").strip()
            if not surface:
                continue

            norm = surface
            if not norm:
                continue
            qtext = norm
            surface_forms.append(surface)
            query_texts.append(qtext)

        if not query_texts:
            continue

        best_docs, best_sims = embedding_batch_top1(query_texts, all_docs, all_embs)

        for surface, tgt_doc, sim in zip(surface_forms, best_docs, best_sims):

            if sim < SIM_THRESHOLD:
                print(f"[REL] dropped: '{surface}' best={tgt_doc['name']} sim={sim}")
                dropped += 1
                continue

            tgt_id = tgt_doc["_id"]

            if str(tgt_id) == str(src_id):
                continue

            key = (str(src_id), str(tgt_id))
            if key in seen:
                continue
            seen.add(key)

            edge = {
                "source_id": src_id,
                "source_name": src_name,
                "target_id": tgt_id,
                "target_name": tgt_doc.get("name", ""),
                "relation": "related_to",
                "similarity": sim,
                "surface_form": surface,
                "created_at": time.time(),
            }

            try:
                relations.insert_one(edge)
                kept += 1
            except Exception as e:
                print("[REL WARNING] insert failed:", e)

    print("\n[REL] Completed.")
    print(f"[REL] kept={kept}, dropped={dropped}")
    print(f"[REL] total edges={relations.count_documents({})}")


if __name__ == "__main__":
    build_relations()
