from pymongo import MongoClient
from neo4j import GraphDatabase
from bson import ObjectId
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import math

WORKERS = 16
BATCH_SIZE = 2000  

MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "ai_tutor"
COL_CHUNKS = "clean_chunks_v4"

NEO4J_URI = "bolt://0.0.0.0:6008"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "12345678"

mongo = MongoClient(MONGO_URI)[DB_NAME]
chunks_col = mongo[COL_CHUNKS]
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def load_concept_chunks():
    print("=== Loading Concept → chunk ids from Neo4j ===")

    concept_chunks = {}
    with driver.session(database="neo4j") as session:
        result = session.run("""
            MATCH (c:Concept)-[:EXPLAINS]->(r:Resource)
            RETURN c.id AS cid, r.chunk_mongo_id AS chunk_id
        """)

        for row in result:
            cid = row["cid"]
            chunk_id_str = row["chunk_id"]

            try:
                chunk_oid = ObjectId(chunk_id_str)
            except Exception:
                continue

            concept_chunks.setdefault(cid, set()).add(chunk_oid)

    print(f"[INFO] Concepts loaded: {len(concept_chunks)}")
    return concept_chunks


def resolve_chunk_urls(chunk_ids):
    if not chunk_ids:
        return set()

    cursor = chunks_col.find(
        {"_id": {"$in": list(chunk_ids)}},
        {"url": 1}
    )

    url_set = set()
    for doc in cursor:
        url = doc.get("url")
        if url:
            url_set.add(url)
    return url_set


def build_concept_url_map(concept_chunks):
    concept_urls = {}

    print("=== Building Concept → URL mappings (parallel) ===")
    items = list(concept_chunks.items())

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(resolve_chunk_urls, chunk_ids): cid
            for cid, chunk_ids in items
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="URL lookups"):
            cid = futures[future]
            concept_urls[cid] = future.result()

    print("[INFO] URL mapping completed.")
    return concept_urls

def compute_edge_weight(edge, concept_urls):
    aid, bid, rid = edge
    urls_a = concept_urls.get(aid, set())
    urls_b = concept_urls.get(bid, set())

    if not urls_a or not urls_b:
        return rid, 0.0

    shared = urls_a.intersection(urls_b)
    if not shared:
        return rid, 0.0

    weight = len(shared) / math.sqrt(len(urls_a) * len(urls_b))
    return rid, weight


def write_weights_batch(pairs):
    """
    pairs: list of (rid, weight)
    """
    if not pairs:
        return

    rows = [{"rid": rid, "weight": weight} for rid, weight in pairs]

    with driver.session(database="neo4j") as session:
        session.run(
            """
            UNWIND $rows AS row
            MATCH ()-[r]->()
            WHERE id(r) = row.rid
            SET r.co_weight = row.weight
            """,
            rows=rows,
        )


def compute_all_co_weights(concept_urls):
    print("=== Fetching all RELATED_TO edges ===")

    with driver.session(database="neo4j") as session:
        result = session.run("""
            MATCH (a:Concept)-[r:RELATED_TO]->(b:Concept)
            RETURN a.id AS aid, b.id AS bid, id(r) AS rid
        """)
        edges = [(row["aid"], row["bid"], row["rid"]) for row in result]

    print(f"[INFO] Total edges: {len(edges)}")
    print("=== Computing co_weight (parallel) ===")

    weights = []
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(compute_edge_weight, edge, concept_urls): edge
            for edge in edges
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="Computing weights"):
            rid, weight = future.result()
            weights.append((rid, weight))

    print("=== Writing co_weight to Neo4j (batched) ===")
    for i in tqdm(range(0, len(weights), BATCH_SIZE), desc="Updating edges"):
        batch = weights[i:i + BATCH_SIZE]
        write_weights_batch(batch)

    print("\n All co_weights computed & written.\n")


if __name__ == "__main__":
    try:
        concept_chunks = load_concept_chunks()
        concept_urls = build_concept_url_map(concept_chunks)
        compute_all_co_weights(concept_urls)
    finally:
        driver.close()
        mongo.client.close()
