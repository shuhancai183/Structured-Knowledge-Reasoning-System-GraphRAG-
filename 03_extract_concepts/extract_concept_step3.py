from pymongo import MongoClient
import os
import time
from typing import Dict, Any, List

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = "ai_tutor"

SRC_COLLECTION = "final_concepts"         
DST_COLLECTION = "final_concepts_full"     

GPT_MODEL = "gpt-5.1"
SLEEP = 0.15

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
src_col = db[SRC_COLLECTION]
dst_col = db[DST_COLLECTION]

dst_col.drop()
print("[PH1-FULL] Created new collection final_concepts_full")

try:
    from openai import OpenAI
    gpt = OpenAI(
        api_key="sk-LGtbpsP7sFt4kVeJcJmoTANpFasujpf4VKaGc40441U6llAY",
        base_url="https://api.chatanywhere.tech/v1",
    )
except Exception as e:
    print("[ERROR] GPT 初始化失败:", e)
    gpt = None



PHASE1_SYSTEM = """
You are an expert AI tutor building a *local prerequisite graph* for ONE machine-learning concept.

Your goal is to return a **small set of closely related concepts** that satisfy BOTH of:

1. **Teaching prerequisites (direct parents)**:
   Concepts that are typically taught *immediately before* this concept in an ML / probability / optimization course,
   and are actually used in the main definitions, formulas, or standard derivations for this concept.

2. **Near neighbors / near-transfer concepts (close siblings)**:
   Concepts that are *tightly coupled* with this concept in practice:
   - are used in the same derivation,
   - or are the "other side" of a standard identity,
   - or are the canonical special case / generalization / reformulation of this concept.

You are building a **local, low-degree graph**, NOT an encyclopedic list.

STRICT RULES:

- Return **between 5 and 25 concepts**.
- Prefer 8–15 concepts if possible.
- Only include concepts that:
  - are directly used in the *standard derivation or definition* of this concept, OR
  - are immediate teaching prerequisites, OR
  - are very close near-transfer siblings (students who understand them can almost immediately
    transfer that understanding to this concept).

- Do **NOT** include:
  - Very general background math (e.g. "real numbers", "basic algebra", "calculus", "probability theory"),
    unless the queried concept itself *is* one of these foundations.
  - Very broad areas like "machine learning", "optimization", "information theory", "statistical learning theory".
  - Vague meta-concepts (e.g. "data preprocessing", "ethics", "reproducibility").
  - Implementation details or engineering practices.
  - Long phrases or sentences; each item must be a *short standalone concept name*.

- When choosing among many possible prerequisites, choose the **most central / standard ones**
  that appear in typical ML textbooks or lecture notes.

This is **not** keyword extraction.
This is **local pedagogical prerequisite and near-transfer inference** for a knowledge graph.

Return only SHORT concept names.
Do NOT explain or justify.
Do NOT invent irrelevant or overly generic concepts.
"""

PHASE1_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "related_concepts": {
            "type": "array",
            "items": {
                "type": "string",
                "minLength": 2
            },
            "minItems": 3,
            "maxItems": 25
        }
    },
    "required": ["related_concepts"],
    "additionalProperties": False
}


def build_prompt(concept: Dict[str, Any]) -> str:
    """构造 user prompt，给 GPT 足够上下文"""
    name = concept.get("name", "")
    name = str(name).strip()
    aliases = concept.get("aliases", "")
    definition = str(concept.get("definition", "")).strip()
    explanation = str(concept.get("explanation", "")).strip()
    formulas = concept.get("formulas", "")

    if isinstance(aliases, list):
        aliases_text = "\n".join([str(a).strip() for a in aliases if a])
    else:
        aliases_text = str(aliases).strip()

    if isinstance(formulas, list):
        formulas_text = "\n".join(str(f).strip() for f in formulas if f)
    else:
        formulas_text = str(formulas).strip()

    return f"""
Concept: {name}
Aliases: {aliases_text}

Definition:
{definition}

Explanation:
{explanation}

Formulas:
{formulas_text}

Task:
You are given ONE concept: **{name}**.

Return a SMALL set of concepts (ideally 8–15, and always between 5 and 25) that are:

- Direct TEACHING PREREQUISITES for **{name}** (students usually must learn them just before {name}),
  and are actually used in the standard derivation, definition, or loss/objective related to {name};
- Or very CLOSE NEAR-TRANSFER concepts that are tightly coupled with {name} in typical ML derivations
  (e.g., the inequality, divergence, or identity that directly appears in the derivation of {name},
  or its canonical special case / generalization).

Do NOT include:
- Very generic foundations like "real numbers", "basic algebra", "calculus", "probability theory",
  unless **{name}** itself *is* one of those.
- Very broad topics like "machine learning", "optimization", "information theory", "statistical learning theory".
- Implementation or engineering topics.

Each item must be a short standalone concept name.

Only output the concept names as a JSON array in the 'related_concepts' field, with 5–25 items.
"""


def gpt_extract(prompt: str) -> List[str]:
    """调用 GPT schema，返回推导链概念列表"""
    if gpt is None:
        raise RuntimeError("GPT 未初始化")

    resp = gpt.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {"role": "system", "content": PHASE1_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "phase1_full_derivation",
                "schema": PHASE1_JSON_SCHEMA,
                "strict": True,
            },
        },
        temperature=0,
    )

    import json
    msg = resp.choices[0].message.content
    if not msg:
        return []

    if isinstance(msg, dict):
        data = msg
    else:
        try:
            data = json.loads(msg)
        except Exception:
            print("[WARN] Invalid JSON:", msg)
            return []

    print(data)  
    return data["related_concepts"]



def run_phase1_full():
    docs = list(src_col.find({}))
    print(f"[PH1-FULL] Concepts to process: {len(docs)}")

    for c in docs:
        cid = c["_id"]
        cname = c.get("name", "UNKNOWN")
        print(f"\n[PH1-FULL] Processing {cname} ({cid})")

        prompt = build_prompt(c)

        try:
            related = gpt_extract(prompt)
        except Exception as e:
            print("[ERROR] GPT failed:", e)
            related = []

        
        cleaned = []
        seen = set()
        for w in related:
            if not isinstance(w, str):
                continue
            t = w.strip()
            if len(t) < 2:
                continue
            if t.lower() in seen:
                continue
            seen.add(t.lower())
            cleaned.append(t)

        new_doc = c.copy()
        new_doc["inferred_related_concepts"] = cleaned
        dst_col.insert_one(new_doc)

        print(f"[PH1-FULL] → {len(cleaned)} inferred concepts")
        time.sleep(SLEEP)

    print("\n[PH1-FULL] Completed")


if __name__ == "__main__":
    run_phase1_full()
