import os
import json
import time
import re
from collections import defaultdict
from pymongo import MongoClient
from openai import OpenAI

MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "ai_tutor"

CHUNKS = "clean_chunks_v4"         
RAW = "raw_concepts"      
CANONICAL = "concepts"    

OPENAI_MODEL = "gpt-4.1"
TEMPERATURE = 0
GROUP_SIZE = 60
SLEEP = 0.25
RETRY = 3             

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
chunks_col = db[CHUNKS]
raw_col = db[RAW]
canonical_col = db[CANONICAL]

oa = OpenAI(api_key="",base_url="")


def try_load_json(text):
    if not text or not isinstance(text, str):
        return None

    try:
        return json.loads(text)
    except:
        pass

    text = re.sub(r"```[a-zA-Z]*", "", text).replace("```", "").strip()

    try:
        return json.loads(text)
    except:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except:
            pass

    print("[WARN] JSON parse failed. Returning None.")
    return None

def call_gpt(messages):
    for attempt in range(RETRY):
        try:
            resp = oa.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                temperature=TEMPERATURE,
            )
            return resp.choices[0].message.content
        except Exception as e:
            print(f"[ERROR] GPT call failed (attempt {attempt+1}/{RETRY}): {e}")
            time.sleep(1)

    print("[FATAL] GPT repeatedly failed, returning empty result.")
    return ""



def build_extract_prompt(text, section_path):
    return f"""
Extract clean academic concepts from the following text.
Return JSON list.

TEXT:
{text}

SECTION_PATH:
{section_path}

OUTPUT FORMAT:
[
  {{
    "name": "...",
    "aliases": [...],
    "definition": "...",
    "formulas": ["..."],
    "explanation": "..."
  }}
]
"""


def extract_concepts_from_chunk(c):
    text = c.get("text", "")
    section_path = c.get("section_path", [])
    url = c.get("url")

    messages = [
        {"role": "system", "content": "You extract academic concepts."},
        {"role": "user", "content": build_extract_prompt(text, section_path)},
    ]

    raw = call_gpt(messages)
    data = try_load_json(raw)

    if not data:
        return []  
    if not isinstance(data, list):
        return []

    clean_items = []
    for item in data:
        if not isinstance(item, dict):
            continue
        name = item.get("name", "").strip()
        if not name:
            continue

        clean_items.append({
            "name": name,
            "aliases": item.get("aliases", []),
            "definition": item.get("definition", "").strip(),
            "formulas": item.get("formulas", []),
            "explanation": item.get("explanation", "").strip(),
            "chunk_id": c["_id"],
            "url": url,
            "section_path": section_path,
        })

    return clean_items


def extract_all():
    raw_col.drop()

    chunks = list(chunks_col.find({}))
    print(f"[INFO] Loaded chunks: {len(chunks)}")

    count = 0
    for c in chunks:
        concepts = extract_concepts_from_chunk(c)
        if concepts:
            raw_col.insert_many(concepts)
            count += len(concepts)
        time.sleep(SLEEP)

    print(f"[DONE] Extracted raw concepts: {count}")


def group_by_url(raw_list):
    groups = defaultdict(list)
    for r in raw_list:
        groups[r["url"]].append(r)
    return groups


def build_merge_prompt(concepts):
    items = []
    for i, c in enumerate(concepts):
        items.append({
            "idx": i,
            "name": c["name"],
            "aliases": c["aliases"],
            "definition": c["definition"][:200],
            "formulas": c["formulas"][:3],
            "explanation": c["explanation"][:150],
        })

    return f"""
You are merging concepts extracted from the SAME page.

CANDIDATES:
{json.dumps(items, ensure_ascii=False, indent=2)}

Create clusters of identical concepts.

OUTPUT JSON:
{{
  "clusters": [
    {{
      "canonical_name": "...",
      "member_indices": [...],
      "merged_aliases": [...],
      "merged_definition": "...",
      "merged_formulas": [...],
      "merged_explanation": "..."
    }}
  ]
}}
"""


def gpt_merge_batch(batch):
    messages = [
        {"role": "system", "content": "You merge and cluster academic concepts."},
        {"role": "user", "content": build_merge_prompt(batch)},
    ]

    raw = call_gpt(messages)
    data = try_load_json(raw)
    if not data:
        return []  
    clusters = data.get("clusters", [])
    if not isinstance(clusters, list):
        return []

    return clusters


def update_chunk_concept(chunk_id, cid):
    chunks_col.update_one({"_id": chunk_id}, {"$addToSet": {"concept_ids": cid}})


def merge_all():
    canonical_col.drop()

    raw = list(raw_col.find({}))
    print("[INFO] Raw concepts:", len(raw))

    groups = group_by_url(raw)
    print("[INFO] URL groups:", len(groups))

    total = 0

    for url, items in groups.items():
        print(f"\n=== URL {url} | {len(items)} concepts ===")

        batches = [items[i:i+GROUP_SIZE] for i in range(0, len(items), GROUP_SIZE)]

        for bidx, batch in enumerate(batches):
            print(f"[Batch {bidx+1}/{len(batches)}] size={len(batch)}")

            clusters = gpt_merge_batch(batch)

            for cl in clusters:
                cname = cl.get("canonical_name", "").strip()
                idxs = cl.get("member_indices", [])
                if not cname or not idxs:
                    continue

                aliases = set(cl.get("merged_aliases", []))
                definition = cl.get("merged_definition", "")
                formulas = cl.get("merged_formulas", [])
                explanation = cl.get("merged_explanation", "")

                raw_ids = []
                chunk_ids = set()

                for i in idxs:
                    r = batch[i]
                    raw_ids.append(r["_id"])
                    chunk_ids.add(r["chunk_id"])
                    aliases.add(r["name"])

                canonical_id = f"concept:{cname.lower().replace(' ', '_')}"

                canonical_col.update_one(
                    {"_id": canonical_id},
                    {
                        "$set": {
                            "name": cname,
                            "definition": definition,
                            "formulas": formulas,
                            "explanation": explanation,
                        },
                        "$addToSet": {
                            "aliases": {"$each": list(aliases)},
                            "raw_ids": {"$each": raw_ids},
                            "source_urls": url
                        }
                    },
                    upsert=True
                )

                for cid in chunk_ids:
                    update_chunk_concept(cid, canonical_id)

                total += 1

            time.sleep(SLEEP)

    print("\n==============================")
    print("[DONE] Canonical concepts:", total)
    print("==============================")


if __name__ == "__main__":
    print("===== PHASE A: Extract concepts =====")
    extract_all()

    print("\n===== PHASE B: Merge concepts =====")
    merge_all()
