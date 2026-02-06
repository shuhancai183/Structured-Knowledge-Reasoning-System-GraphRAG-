from pymongo import MongoClient
from neo4j import GraphDatabase
from bson import ObjectId
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "ai_tutor"

COL_CONCEPTS = "final_concepts_full"
COL_RAW = "raw_concepts"
COL_CHUNKS = "clean_chunks_v4"

NEO4J_URI = "bolt://0.0.0.0:6008"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "12345678"

MAX_WORKERS = 16 


mongo = MongoClient(MONGO_URI)[DB_NAME]
concepts_col = mongo[COL_CONCEPTS]
raw_col = mongo[COL_RAW]
chunks_col = mongo[COL_CHUNKS]


driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def clear_old_data():
    print("[CLEAN] Removing old Resource nodes & EXPLAINS edges...")
    with driver.session(database="neo4j") as session:
        session.run("MATCH ()-[e:EXPLAINS]->() DELETE e")
        session.run("MATCH (r:Resource) DELETE r")
    print("[CLEAN] Done.\n")

def create_constraints():
    print("[INFO] Creating constraints...")
    with driver.session(database="neo4j") as session:
        session.run("""
            CREATE CONSTRAINT resource_id_unique IF NOT EXISTS
            FOR (r:Resource) REQUIRE r.id IS UNIQUE
        """)
    print("[INFO] Constraints OK.\n")


def upsert_resource(session, mongo_chunk_id):
    rid = f"chunk:{mongo_chunk_id}"

    session.run(
        """
        MERGE (r:Resource {id: $rid})
        SET  r.chunk_mongo_id = $cid
        """,
        rid=rid,
        cid=str(mongo_chunk_id),
    )

    return rid


def link_explains(session, concept_id, resource_id):
    session.run(
        """
        MATCH (c:Concept {id: $cid})
        MATCH (r:Resource {id: $rid})
        MERGE (c)-[:EXPLAINS]->(r)
        """,
        cid=concept_id,
        rid=resource_id,
    )


def process_job(concept_id, chunk_id):
    """每个任务只需要 concept_id + chunk_id"""
    try:
        with driver.session(database="neo4j") as session:
            rid = upsert_resource(session, chunk_id)
            link_explains(session, concept_id, rid)
    except Exception as e:
        print(f"[ERROR] Job failed: concept={concept_id}, chunk={chunk_id}, err={e}")

def build_jobs():
    print("[INFO] Building jobs...")

    jobs = []
    seen_pairs = set()

    cursor = concepts_col.find({}, {"_id": 1, "raw_ids": 1})

    for doc in tqdm(cursor, desc="Scan concepts"):
        concept_id = str(doc["_id"])
        raw_ids = doc.get("raw_ids", [])

        for raw_id in raw_ids:

        
            if not isinstance(raw_id, ObjectId):
                try:
                    raw_id = ObjectId(raw_id)
                except:
                    continue

            raw_doc = raw_col.find_one({"_id": raw_id})
            if not raw_doc:
                continue

            chunk_id = raw_doc.get("chunk_id")
            if not chunk_id:
                continue

            
            key = (concept_id, chunk_id)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)

            jobs.append((concept_id, chunk_id))

    print(f"[INFO] Total unique jobs: {len(jobs)}\n")
    return jobs


def import_all_parallel():
    jobs = build_jobs()
    print(f"[INFO] Running parallel import ({MAX_WORKERS} threads)...\n")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(process_job, cid, chunk_id)
            for cid, chunk_id in jobs
        ]

        for _ in tqdm(as_completed(futures), total=len(futures), desc="Neo4j writes"):
            pass

    print("\n COMPLETED: All EXPLAINS relationships imported!\n")

if __name__ == "__main__":
    clear_old_data()
    create_constraints()
    import_all_parallel()
