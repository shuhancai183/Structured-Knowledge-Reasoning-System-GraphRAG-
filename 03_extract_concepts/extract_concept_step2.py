from openai import OpenAI
from pymongo import MongoClient

oa = OpenAI(
    api_key="",
    base_url=""
)

client = MongoClient("mongodb://localhost:27017")
db = client["ai_tutor"]

SOURCE = db["concepts"]
DEST = db["final_concepts"]

SYSTEM_PROMPT = """
You are an AI curriculum expert.

Task:
Determine if a concept is a *teaching-relevant concept* (y)
or a *non-teaching/noise concept* (n) in an AI/ML/NLP/CV/Robotics
university-level course.

A concept is NOT relevant (answer "n") if it belongs to:
- engineering/tooling (Docker, WSL2, VSCode, GitHub…)
- execution environment (EC2, CUDA installation…)
- variables / hyperparameters / math symbols (index, epsilon, random seed…)
- project-specific tasks (player detection, car dent segmentation…)
- internal KG structure (resource_node, prerequisite_edge…)
- trivial or excessively granular math constructs

A concept IS relevant (answer "y") if it belongs to:
- ML theory, DL, CNN, RNN, Transformers, LLMs
- Reinforcement Learning
- NLP tokenization, language modeling
- Computer Vision fundamentals
- Robotics / SLAM / state estimation
- Probability, linear algebra, calculus used in ML
- Variational inference, ELBO, KL divergence, Bayes…

Output rules:
- Output ONLY a single character: y or n
- No explanation, no punctuation, no spaces.
"""

def ask_gpt(concept_doc):

    filtered = {
        k: v for k, v in concept_doc.items()
        if k not in ["raw_ids", "_id"]
    }

    user_prompt = f"Evaluate the following concept:\n\n{filtered}"

    resp = oa.chat.completions.create(
        model="gpt-5.1",
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
    )

    return resp.choices[0].message.content.strip().lower()


def is_relevant_double_check(doc):
    first = ask_gpt(doc)
    second = ask_gpt(doc)
    return not (first == "n" and second == "n")


def normalize_aliases(doc):
    """
    Lower-case + de-duplicate aliases
    """
    aliases = doc.get("aliases", [])

    if not isinstance(aliases, list):
        return doc  

    lower_aliases = list({a.lower().strip() for a in aliases if isinstance(a, str)})

    doc["aliases"] = lower_aliases
    return doc


for doc in SOURCE.find():

    if is_relevant_double_check(doc):

        
        doc = normalize_aliases(doc)

        
        DEST.insert_one(doc)

        print("KEPT:", doc["_id"])

    else:
        print("SKIPPED:", doc["_id"])
