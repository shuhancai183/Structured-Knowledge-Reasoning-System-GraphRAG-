import os
import json
from typing import List, Dict, Any, Tuple

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from neo4j import GraphDatabase
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from bson import ObjectId

# ======================================================
# CONFIG
# ======================================================

MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "ai_tutor"
CONCEPT_COL = "final_concepts_full"
CHUNK_COL = "clean_chunks_v4"

NEO4J_URI = "bolt://0.0.0.0:6008"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "12345678"

EMBED_MODEL_PATH = "/root/autodl-tmp/bge-base-en-v1.5"

# ==== NOW USING QWEN 2.5 14B ====
QWEN_MODEL = "qwen/qwen2.5-14b-instruct"
qwen = OpenAI(
    api_key="",
    base_url=""
)

# GraphRAG Settings
TOP_K = 8
PER_PHRASE_TOP = 5
MAX_NODES_FOR_LLM = 60
MAX_EDGES_FOR_LLM = 200
SUBGRAPH_MAX_NODES = 400
SUBGRAPH_MAX_RELS = 1200
BATCH_FILTER_SIZE = 20

# ======================================================
# INIT DB + Neo4J + Embedding
# ======================================================

client = MongoClient(MONGO_URI)
db = client[DB_NAME]

concept_col = db[CONCEPT_COL]
chunks_col = db[CHUNK_COL]

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

embedder = SentenceTransformer(EMBED_MODEL_PATH)

# Load concept list + embeddings
_ALL_CONCEPTS = list(concept_col.find({}, {"name": 1}))
if not _ALL_CONCEPTS:
    raise RuntimeError("No concepts found in final_concepts_full.")

_ALL_CONCEPT_NAMES = [c["name"] for c in _ALL_CONCEPTS]
_ALL_CONCEPT_EMB = embedder.encode(_ALL_CONCEPT_NAMES, convert_to_numpy=True)
_ALL_CONCEPT_EMB = np.asarray(_ALL_CONCEPT_EMB)

if _ALL_CONCEPT_EMB.ndim == 1:
    _ALL_CONCEPT_EMB = _ALL_CONCEPT_EMB.reshape(1, -1)

norms = np.linalg.norm(_ALL_CONCEPT_EMB, axis=1, keepdims=True)
norms[norms == 0] = 1
_ALL_CONCEPT_EMB = _ALL_CONCEPT_EMB / norms

# ======================================================
# UTILITIES
# ======================================================

def _safe_parse_concept_list(content: str) -> List[str]:
    content = (content or "").strip()

    try:
        data = json.loads(content)
        if isinstance(data, list):
            return [str(x) for x in data]
    except:
        pass

    if "[" in content and "]" in content:
        try:
            sub = content[content.index("["): content.rindex("]") + 1]
            data = json.loads(sub)
            if isinstance(data, list):
                return [str(x) for x in data]
        except:
            pass

    parts = []
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        if line[0].isdigit() and "." in line[:4]:
            line = line.split(".", 1)[1].strip()
        for p in line.split(","):
            p = p.strip()
            if p:
                parts.append(p)

    seen = set()
    res = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            res.append(p)
    return res


def _to_object_id(x):
    if isinstance(x, ObjectId):
        return x
    if isinstance(x, str) and ObjectId.is_valid(x):
        return ObjectId(x)
    return x

# ======================================================
# STEP 1 — EXTRACT CONCEPTS (QWEN 14B)
# ======================================================

def extract_concepts_gpt(q: str) -> List[str]:
    prompt = f"""
Extract key conceptual phrases (AI/ML only).
Return ONLY a JSON list of strings.

Question:
{q}
"""
    rsp = qwen.chat.completions.create(
        model=QWEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    phrases = _safe_parse_concept_list(rsp.choices[0].message.content)
    if not phrases:
        phrases = [q]
    return phrases

# ======================================================
# STEP 2 — EMBEDDING SEARCH
# ======================================================

def embed_search_concepts(phrases: List[str]) -> List[Dict[str, Any]]:
    if not phrases:
        return []

    hits = []
    for ph in phrases:
        emb_q = embedder.encode([ph], convert_to_numpy=True)
        q = emb_q[0] / (np.linalg.norm(emb_q[0]) + 1e-9)
        scores = _ALL_CONCEPT_EMB @ q

        k = min(PER_PHRASE_TOP, len(scores))
        idx = scores.argsort()[::-1][:k]
        for i in idx:
            hits.append((_ALL_CONCEPT_NAMES[i], float(scores[i])))

    best = {}
    for n, s in hits:
        if n not in best or s > best[n]:
            best[n] = s

    final_names = sorted(best.items(), key=lambda x: x[1], reverse=True)
    final_names = [n for n, _ in final_names[:TOP_K]]
    return [{"name": n} for n in final_names]

# ======================================================
# STEP 3 — FETCH SUBGRAPH
# ======================================================

def fetch_subgraph(matched):
    names = [m["name"] for m in matched]

    with driver.session() as session:
        res = session.run("MATCH (c:Concept) WHERE c.name IN $names RETURN c.id AS cid",
                          names=names)
        ids = [r["cid"] for r in res]

    if not ids:
        return [], []

    with driver.session() as session:
        result = session.run("""
            MATCH (c:Concept)
            WHERE c.id IN $ids
            WITH collect(c) AS starts

            CALL apoc.path.subgraphAll(
              starts,
              {
                maxLevel: 1,
                relationshipFilter: "RELATED_TO|PREREQ_OF",
                labelFilter: "+Concept"
              }
            )
            YIELD nodes, relationships

            RETURN nodes, relationships
        """, ids=ids)

        rec = result.single()
        raw_nodes = rec["nodes"] or []
        raw_rels = rec["relationships"] or []

        id_to_name = {}
        nodes = []
        for n in raw_nodes:
            d = dict(n)
            d["labels"] = list(n.labels)
            nodes.append(d)
            id_to_name[n.element_id] = d["name"]

        rels = []
        for r in raw_rels:
            rel = dict(r)
            rel["type"] = r.type
            rel["start_name"] = id_to_name[r.start_node.element_id]
            rel["end_name"] = id_to_name[r.end_node.element_id]
            rels.append(rel)

        return nodes, rels

# ======================================================
# STEP 4 —  BATCH FILTER (NOW QWEN)
# ======================================================

FILTER_SYSTEM_PROMPT = """
You are filtering nodes in a knowledge graph subgraph for an AI tutor.
YES = prerequisite or core concept.
NO  = loosely related or irrelevant.
Output MUST be a JSON dict.
"""

def gpt_filter_batch(candidate_list: List[str], target_concepts: List[str]) -> Dict[str, bool]:
    if not candidate_list:
        return {}

    prompt = f"""
Target concepts:
{json.dumps(target_concepts, ensure_ascii=False)}

Candidate list:
{json.dumps(candidate_list, ensure_ascii=False)}

Output STRICT JSON:
{"<concept>": "YES" or "NO"}
"""

    rsp = qwen.chat.completions.create(
        model=QWEN_MODEL,
        messages=[
            {"role": "system", "content": FILTER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0
    )

    raw = rsp.choices[0].message.content.strip()

    try:
        data = json.loads(raw)
    except:
        print("[WARN] Qwen output invalid JSON:", raw)
        return {c: False for c in candidate_list}

    out = {}
    for c in candidate_list:
        out[c] = str(data.get(c, "NO")).upper() == "YES"
    return out


def filter_subgraph_with_gpt_batch(matched, nodes, rels, batch_size=BATCH_FILTER_SIZE):
    matched_names = {m["name"] for m in matched}
    all_nodes = {n["name"] for n in nodes if n.get("name")}

    candidates = [c for c in all_nodes if c not in matched_names]
    keep = set(matched_names)

    for i in range(0, len(candidates), batch_size):
        group = candidates[i:i+batch_size]
        result = gpt_filter_batch(group, list(matched_names))
        for cname, ok in result.items():
            if ok:
                keep.add(cname)

    filtered_nodes = [n for n in nodes if n["name"] in keep]
    filtered_rels = [
        r for r in rels if r["start_name"] in keep and r["end_name"] in keep
    ]

    return filtered_nodes, filtered_rels

# ======================================================
# STEP 5 — COLLECT RESOURCE URLs
# ======================================================

def collect_resource_urls(nodes):
    names = [n["name"] for n in nodes]

    cypher = """
    MATCH (c:Concept)-[:EXPLAINS]->(r:Resource)
    WHERE c.name IN $names
    RETURN DISTINCT r.chunk_mongo_id AS cid
    """

    chunk_ids = []
    with driver.session() as session:
        for row in session.run(cypher, names=names):
            chunk_ids.append(row["cid"])

    urls = set()
    for cid in chunk_ids:
        doc = chunks_col.find_one({"_id": _to_object_id(cid)})
        if doc and "url" in doc:
            urls.add(doc["url"])

    return sorted(urls)

# ======================================================
# STEP 6 — ANSWER WITH SUBGRAPH (QWEN 14B)
# ======================================================

def answer_with_subgraph(q, nodes, rels):
    j = {"concepts": nodes[:MAX_NODES_FOR_LLM], "edges": rels[:MAX_EDGES_FOR_LLM]}
    sub = json.dumps(j, ensure_ascii=False)

    prompt = f"""
You are an AI tutor.

Question:
{q}

Here is the knowledge subgraph:
{sub}

Instructions:
- Use ONLY this subgraph.
- Explain from simpler → more complex concepts.
- Provide structured reasoning and references.
"""

    rsp = qwen.chat.completions.create(
        model=QWEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )

    return rsp.choices[0].message.content

# ======================================================
# MAIN QUERY PIPELINE
# ======================================================

def query_graphrag(q: str):
    print("STEP 1 — Extract Concepts")
    phrases = extract_concepts_gpt(q)

    print("STEP 2 — Embedding Search")
    matched = embed_search_concepts(phrases)
    matched_names = [m["name"] for m in matched]

    print("STEP 3 — Fetch Subgraph")
    nodes, rels = fetch_subgraph(matched)

    print("STEP 4 — Filter Subgraph")
    nodes_f, rels_f = filter_subgraph_with_gpt_batch(matched, nodes, rels)
    n_name = [n["name"] for n in nodes_f]

    print("STEP 5 — Collect URLs")
    urls = collect_resource_urls(nodes_f)

    print("STEP 6 — Qwen Answer")
    ans = answer_with_subgraph(q, nodes_f, rels_f)

    return {
        "answer": ans,
        "urls": urls,
        "matched": n_name,
        "phrases": phrases,
        "nodes_count": len(nodes_f),
        "rels_count": len(rels_f),
    }

# ======================================================
# RUN EXAMPLE
# ======================================================

if __name__ == "__main__":
    q = "Can you explain the variational lower bound and how it relates to Jensen’s inequality?"
    result = query_graphrag(q)

    print("\n===== FINAL ANSWER =====\n")
    print(result["answer"])

    driver.close()
    client.close()
