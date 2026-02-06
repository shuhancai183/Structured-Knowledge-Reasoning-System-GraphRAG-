import os
import time
from pymongo import MongoClient
from openai import OpenAI

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = "ai_tutor"

SRC_REL = "final_relation"
DST_REL = "final_relation_cleaned"

client = MongoClient(MONGO_URI)
db = client[DB_NAME]

src_col = db[SRC_REL]
dst_col = db[DST_REL]

dst_col.drop()
print("[INFO] created new collection final_relation_cleaned")

gpt = OpenAI(
    api_key="sk-LGtbpsP7sFt4kVeJcJmoTANpFasujpf4VKaGc40441U6llAY",
    base_url="https://api.chatanywhere.tech/v1",
)
GPT_MODEL = "gpt-5.1"


SYSTEM_PROMPT = """You are evaluating edges in an educational machine learning knowledge graph.

This is NOT a prerequisite-only graph.

An edge should be considered valid and KEPT if ANY of the following are true:

1. is-a relationship (X is a type/kind/example of Y)
2. part-of / component / submodule relationship
3. specialization or generalization
4. conceptual similarity or strong co-occurrence in ML workflows
5. X is used by Y, enables Y, or appears inside Y
6. X and Y frequently appear together in ML/AI tasks
7. X is an instance, example, or specific case of Y
8. Knowledge of X helps understand Y (near-transfer)

Only DROP an edge if:
- X and Y are unrelated in ML/AI, OR
- the relationship would clearly mislead a student.

Return exactly one word:
    KEEP
    DROP
"""
def gpt_judge_edge(src, tgt, surface, sim):

    user_prompt = f"""
Evaluate this candidate relationship from a concept graph.

Source concept: {src}
Target concept: {tgt}
Surface form used to link them: "{surface}"
Embedding similarity: {sim:.4f}

Respond ONLY with KEEP or DROP.
""".strip()

    def _call():
        r = gpt.chat.completions.create(
            model=GPT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0
        )
        return r.choices[0].message.content.strip().upper()


    try:
        ans = _call()
    except Exception as e:
        print("[GPT ERROR] first attempt:", e)
        time.sleep(0.4)

        try:
            ans = _call()
        except Exception as e:
            print("[GPT ERROR] second attempt:", e)
            return False 

    return ans == "KEEP"


def run_cleaning():
    cursor = src_col.find({})
    total = src_col.count_documents({})

    kept = 0
    dropped = 0
    judged = 0

    print(f"[INFO] Total edges: {total}")

    for edge in cursor:
        sim = edge.get("similarity", 0)

    
        if sim < 0.84:
            dropped += 1
            continue

        src_name = edge.get("source_name", "")
        tgt_name = edge.get("target_name", "")

 
        surface = edge.get("surface_form","")


        if sim >= 0.86:
            dst_col.insert_one({**edge, "cleaned": True})
            kept += 1
            continue


        judged += 1
        ok = gpt_judge_edge(src_name, tgt_name, surface, sim)

        if ok:
            dst_col.insert_one({**edge, "cleaned": True})
            kept += 1
        else:
            dropped += 1

        print(f"[JUDGE] {src_name} → {tgt_name} | sim={sim:.4f} | {'KEEP' if ok else 'DROP'}")

        time.sleep(0.05)  

    print("\n[SUMMARY]")
    print("Kept edges:", kept)
    print("Dropped edges:", dropped)
    print("GPT judged:", judged)
    print("New collection:", DST_REL)


if __name__ == "__main__":
    run_cleaning()
