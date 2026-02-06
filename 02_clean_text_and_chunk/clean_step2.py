from openai import OpenAI
from pymongo import MongoClient
from tqdm import tqdm
import time
import json
import traceback

API_KEY = ""
BASE_URL = ""
MODEL = "gpt-4.1-mini"

PRICE_IN = 0.00175
PRICE_OUT = 0.014

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

mongo = MongoClient("mongodb://localhost:27017")
db = mongo["ai_tutor"]
source_col = db["clean_chunks_v2"]
target_col = db["clean_chunks_v3"]

SYSTEM_PROMPT = """
Extract only meaningful educational or instructional knowledge.
Keep explanations, definitions, formulas, algorithms, and instructional code.
Remove UI/navigation/menus/repeated boilerplate/installation commands without explanation.

Copy useful text exactly. Do not rewrite.
If the content contains no educational value, output an empty string.
"""

USER_TEMPLATE = """
Text:
{TEXT}
"""

def call_gpt_safe(text: str, max_retries=3):

    user_msg = USER_TEMPLATE.replace("{TEXT}", text)

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0,
                max_tokens=600,
            )

            if not response or not response.choices:
                print("WARNING: Empty response or choices, retrying...")
                continue

            choice = response.choices[0]
            if not choice or not choice.message:
                print("WARNING: Got empty message, retrying...")
                continue

            content = choice.message.content
            if content is None:
                print("WARNING: content None, retrying...")
                continue

            cleaned = content.strip()

            
            usage = response.usage or None
            tok_in = usage.prompt_tokens if usage else 0
            tok_out = usage.completion_tokens if usage else 0

            return cleaned, tok_in, tok_out

        except Exception as e:
            print(f"GPT error on attempt {attempt+1}: {e}")
            traceback.print_exc()
            time.sleep(1)

   
    print("ERROR: GPT failed after retries. Returning empty text.")
    return "", 0, 0


def main():
    docs = list(source_col.find({}, {"_id": 0}))
    print(f"Total documents: {len(docs)}")

    total_in = 0
    total_out = 0
    start_time = time.time()

    saved = 0

    for doc in tqdm(docs):
        text = doc.get("text", "")

        cleaned_text, tok_in, tok_out = call_gpt_safe(text)

        total_in += tok_in
        total_out += tok_out

        if cleaned_text.strip() == "":
            continue

        new_doc = dict(doc)
        new_doc["text"] = cleaned_text
        target_col.insert_one(new_doc)
        saved += 1

    elapsed = time.time()
    cost_rmb = (total_in / 1000) * PRICE_IN + (total_out / 1000) * PRICE_OUT

    print("\n========== Summary ==========")
    print("Time elapsed:", f"{elapsed:.2f} seconds")
    print("Input tokens:", total_in)
    print("Output tokens:", total_out)
    print("Estimated cost:", f"¥{cost_rmb:.4f} RMB")
    print("Saved documents:", saved)
    print("==============================")


if __name__ == "__main__":
    main()
