

from neo4j import GraphDatabase
from pymongo import MongoClient
from tqdm import tqdm

MONGO_URI = "mongodb://localhost:27017"
MONGO_DB = "ai_tutor"
COL_NODES = "final_concepts_full"
COL_EDGES = "final_relation_cleaned"

NEO4J_URI = "bolt://0.0.0.0:6008"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "12345678"

print("[INFO] Connecting to MongoDB...")
mongo = MongoClient(MONGO_URI)
db = mongo[MONGO_DB]
nodes_col = db[COL_NODES]
edges_col = db[COL_EDGES]

print("[INFO] Connecting to Neo4j...")
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def create_constraints():
    constraint_query = """
    CREATE CONSTRAINT concept_id_unique IF NOT EXISTS
    FOR (c:Concept) REQUIRE c.id IS UNIQUE
    """
    with driver.session() as session:
        session.run(constraint_query)
    print("[INFO] Created uniqueness constraint on :Concept(id)")

def import_nodes():
    print("[STEP] Importing concept nodes...")

    cursor = nodes_col.find(
        {},
        {
            "_id": 1,
            "name": 1,
            "aliases": 1,
            "definition": 1,
            "explanation": 1,
            "formulas": 1
        }
    )

    with driver.session() as session:
        for doc in tqdm(cursor):
            cid = str(doc["_id"]) 
            name = doc.get("name", "")
            aliases = doc.get("aliases", [])
            definition = doc.get("definition", "")
            explanation = doc.get("explanation", "")
            formulas = doc.get("formulas", [])

            session.run(
                """
                MERGE (c:Concept {id: $id})
                SET c.name = $name,
                    c.aliases = $aliases,
                    c.definition = $definition,
                    c.explanation = $explanation,
                    c.formulas = $formulas
                """,
                id=cid,
                name=name,
                aliases=aliases,
                definition=definition,
                explanation=explanation,
                formulas=formulas,
            )
    print("[INFO] Node import complete.")


def import_edges():
    print("[STEP] Importing relations...")

    cursor = edges_col.find(
        {},
        {
            "source_id": 1,
            "target_id": 1,
            "relation": 1,
            "similarity": 1,
            "surface_form": 1
        }
    )

    with driver.session() as session:
        for doc in tqdm(cursor):
            sid = str(doc["source_id"])
            tid = str(doc["target_id"])
            rel = doc.get("relation", "related_to")
            sim = float(doc.get("similarity", 0))
            surface = doc.get("surface_form", "")

            session.run(
                """
                MATCH (a:Concept {id: $sid})
                MATCH (b:Concept {id: $tid})
                MERGE (a)-[r:RELATED_TO]->(b)
                SET r.similarity = $sim,
                    r.surface_form = $surface
                """,
                sid=sid,
                tid=tid,
                sim=sim,
                surface=surface
            )

    print("[INFO] Relation import complete.")

if __name__ == "__main__":
    create_constraints()
    import_nodes()
    import_edges()
    print("\n All data imported successfully from MongoDB → Neo4j!")
