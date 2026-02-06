import os
import time
from typing import Dict, List, Any
from neo4j import GraphDatabase
from pymongo import MongoClient
from bson import ObjectId
from tqdm import tqdm

MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "ai_tutor"

COL_CONCEPTS = "final_concepts_full"
COL_CHUNKS = "clean_chunks_v4"
COL_CLUSTER_REPORTS = "cluster_reports"

NEO4J_URI = "bolt://0.0.0.0:6008"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "12345678"

GPT_MODEL = "gpt-5.1"

MIN_WEIGHT = 0.02

mongo = MongoClient(MONGO_URI)
db = mongo[DB_NAME]
concepts_col = db[COL_CONCEPTS]
cluster_reports_col = db[COL_CLUSTER_REPORTS]

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

try:
    from openai import OpenAI
    gpt_client = OpenAI(
        api_key="",
        base_url="",
    )
except Exception as e:
    print("[WARN] Failed to init OpenAI client:", e)
    gpt_client = None


def run_louvain():
    with driver.session(database="neo4j") as session:
        print("=== Dropping old graph if exists ===")
        session.run("CALL gds.graph.drop('conceptGraph', false) YIELD graphName RETURN graphName")

        print("=== Projecting graph with co_weight filter ===")
        session.run(
            """
            CALL gds.graph.project.cypher(
              'conceptGraph',
              'MATCH (c:Concept) RETURN id(c) AS id',
              '
                MATCH (a:Concept)-[r:RELATED_TO]->(b:Concept)
                WHERE r.co_weight > $min_weight
                RETURN id(a) AS source, id(b) AS target, r.co_weight AS weight
              ',
              {parameters: {min_weight: $min_weight}}
            )
            """,
            min_weight=MIN_WEIGHT,
        )

        print("=== Running Louvain ===")
        result = session.run(
            """
            CALL gds.louvain.write(
              'conceptGraph',
              {
                writeProperty: 'cluster_id',
                relationshipWeightProperty: 'weight'
              }
            )
            YIELD communityCount, modularity
            RETURN communityCount, modularity
            """
        )
        row = result.single()
        print(f"✔ Louvain done: clusters={row['communityCount']}, modularity={row['modularity']:.4f}")


def load_clusters_from_neo4j() -> Dict[int, List[Dict[str, Any]]]:
    clusters = {}

    with driver.session(database="neo4j") as session:
        result = session.run(
            """
            MATCH (c:Concept)
            WHERE c.cluster_id IS NOT NULL
            RETURN c.cluster_id AS cid, c.id AS mongo_id, c.name AS name
            """
        )

        for row in result:
            cluster_id = row["cid"]
            concept_id = row["mongo_id"]
            name = row["name"]

            clusters.setdefault(cluster_id, []).append(
                {"cid": concept_id, "name": name}
            )

    print(f"[INFO] Loaded {len(clusters)} clusters")
    return clusters


def enrich_concepts(concepts):
    enriched = []
    for c in concepts:
        cid = c["cid"]
        name = c["name"]

        try:
            oid = ObjectId(cid)
            doc = concepts_col.find_one({"_id": oid})
        except:
            doc = None

        desc = (
            (doc.get("definition") if doc else None)
            or (doc.get("description") if doc else None)
            or (doc.get("short_summary") if doc else None)
        )

        enriched.append({
            "cid": cid,
            "name": name,
            "description": desc
        })

    return enriched


def build_prompt(cluster_id, concepts):
    lines = [f"Cluster {cluster_id}", "", "Concepts:"]

    for c in concepts[:80]:  
        line = f"- {c['name']}"
        if c.get("description"):
            line += f": {c['description']}"
        lines.append(line)

    lines.append("")
    lines.append(
        "Write a concise community report describing:\n"
        "1) The central topic\n"
        "2) Main subtopics\n"
        "3) How this community fits in an AI/ML curriculum\n"
        "4) Recommended learning order\n"
        "Write in 1–3 paragraphs."
    )

    return "\n".join(lines)


def generate_summary(cluster_id, concepts):
    prompt = build_prompt(cluster_id, concepts)

    resp = gpt_client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert ML educator. Given a cluster of related concepts, "
                    "write a coherent community summary."
                )
            },
            {
                "role": "user",
                "content": prompt,
            }
        ],
        max_tokens=700,
        temperature=0.4,
    )

    return resp.choices[0].message.content.strip()


def save_report(cluster_id, concepts, text):
    cluster_reports_col.update_one(
        {"cluster_id": cluster_id},
        {"$set": {
            "cluster_id": cluster_id,
            "concepts": concepts,
            "summary": text,
            "created_at": time.time(),
        }},
        upsert=True
    )


def main():
   
    run_louvain()

   
    clusters = load_clusters_from_neo4j()

    
    print("=== Generating summaries ===")
    for cid, concepts in tqdm(clusters.items(), desc="Clusters"):
        enriched = enrich_concepts(concepts)

        try:
            summary = generate_summary(cid, enriched)
        except Exception as e:
            print(f"[ERROR] cluster {cid}: {e}")
            continue

        save_report(cid, concepts, summary)
        time.sleep(0.2)

    print("\n All cluster reports saved.\n")


if __name__ == "__main__":
    main()
