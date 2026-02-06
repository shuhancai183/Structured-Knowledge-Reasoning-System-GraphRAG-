
import re
import time
from pymongo import MongoClient

MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "ai_tutor"

SRC = "clean_chunks"      
DST = "clean_chunks_v2"      

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
src_col = db[SRC]
dst_col = db[DST]


PROGRESS_PAT = re.compile(
    r"(\.{3,}|={3,}|={10,}|----|\d+%\s|\d+M|\d+K|it/s|\d+ms/step|\[\d+/\d+\])"
)

TRAINING_PAT = re.compile(
    r"(epoch\s*\d+|loss[:=]|accuracy[:=]|val_loss|val_accuracy)"
)

KERAS_PAT = re.compile(
    r"\[\s*={3,}.*?step\]"
)


def is_sidebar_block(text):

    lines = [l.strip() for l in text.split("\n") if l.strip()]

    if len(lines) < 6:
        return False

    title_like = 0
    for l in lines:
       
        if len(l) < 40 and re.match(r"^[A-Z][A-Za-z0-9 ()\-]+$", l) and "." not in l:
            title_like += 1

    if title_like >= len(lines) * 0.8:
        return True

    return False


def looks_like_code(t):
    return any(k in t for k in ["def ", "class ", "import ", "{", "}", "return"])

def fix_code_block(t):
    if not looks_like_code(t):
        return t

    
    t = re.sub(r"(class [A-Za-z0-9_()]+:)", r"\1\n", t)
    t = re.sub(r"(def [A-Za-z0-9_()]+:)", r"\1\n", t)

    
    t = re.sub(r";\s*", ";\n", t)
    t = re.sub(r"\)\s*", ")\n", t)


    t = re.sub(r"\n\s*\n+", "\n", t)

    return t


def dedupe_lines(text):
    seen = set()
    out = []
    for line in text.split("\n"):
        l = line.strip()
        if not l:
            continue
        if l in seen:
            continue
        seen.add(l)
        out.append(l)
    return "\n".join(out)


def refine_text(t):

   
    if PROGRESS_PAT.search(t):
        return None
    if TRAINING_PAT.search(t):
        return None
    if KERAS_PAT.search(t):
        return None

    
    if is_sidebar_block(t):
        return None

   
    t = fix_code_block(t)

    
    t = dedupe_lines(t)

  
    t = re.sub(r"\n{3,}", "\n\n", t).strip()

    return t if t else None



def build_clean_v3():
    print(f"[INFO] Source: {SRC}")
    print(f"[INFO] Destination: {DST}")

    dst_col.drop()

    count_in = 0
    count_out = 0
    removed = 0

    for doc in src_col.find():
        count_in += 1
        text = doc.get("text", "")

        refined = refine_text(text)
        if refined is None:
            removed += 1
            continue

        new_doc = dict(doc)
        new_doc["text"] = refined
        new_doc.pop("_id", None)

        dst_col.insert_one(new_doc)
        count_out += 1

    print("\n[DONE]")
    print(f"Input chunks:  {count_in}")
    print(f"Kept chunks:   {count_out}")
    print(f"Removed chunks:{removed}")


if __name__ == "__main__":
    build_clean_v3()
