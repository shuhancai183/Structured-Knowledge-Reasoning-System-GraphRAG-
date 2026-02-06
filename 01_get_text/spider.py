import os, re, time, requests
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
from pymongo import MongoClient
from readability import Document

MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "ai_tutor"

RAW_HTML = "raw_html"
CLEAN_CHUNKS = "clean_chunks"

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
raw_col = db[RAW_HTML]
final_col = db[CLEAN_CHUNKS]

HEADERS = {"User-Agent": "ai-tutor-bot/1.0 (+pantelis github crawler)"}

IMG_SAVE_DIR = "downloaded_images"
os.makedirs(IMG_SAVE_DIR, exist_ok=True)

IMAGE_TYPES = ("image/png", "image/jpeg", "image/jpg",
               "image/webp", "image/gif", "image/svg+xml")
HTML_TYPES = ("text/html", "application/xhtml+xml")

SKIP_TYPES = (
    "application/json", "text/json",
    "application/octet-stream", "application/pdf",
    "application/zip", "application/x-ipynb+json"
)

USELESS_PATTERNS = [
    r"BOOK", r"Foundations", r"Training Deep Networks",
    r"Perception$", r"Kinematics$", r"State Estimation$",
    r"Large Language Models$", r"Task Planning$", r"Global Planning$",
    r"Local Planning$", r"Markov Decision Processes$",
    r"Reinforcement Learning$", r"VLA Agents$",

    r"COURSES", r"MEDIA", r"ABOUT ME",
    r"Edit this page", r"View source", r"Report an issue",
    r"Page Not Found", r"The page you requested cannot be found"
]

NAV_TRASH = set([
    "Multimodal Reasoning", "Introduction To Ai", "Ai For Robotics",
    "Deep Learning For Computer Vision",
    "Data Mining - Being Ported", "Assignments", "Project",
    "Assignment 1", "Assignment 2", "Assignment 3",
    "Assignment 4", "Assignment 5", "Sensor Models",
    "Your Programming Environment", "Learn Python",
    "Submitting Your Assignment / Project", "On This Page"
])

def is_useless(text):
    t = text.strip()
    if t in NAV_TRASH:
        return True
    for pat in USELESS_PATTERNS:
        if re.search(pat, t, flags=re.IGNORECASE):
            return True
    return False


def is_training_log(t):
    t_low = t.lower()
    if re.search(r"epoch\s*\d+", t_low): return True
    if "loss:" in t_low: return True
    if re.search(r"\d+%\|", t): return True
    if re.search(r"\d+\.\d+it/s", t_low): return True
    if re.search(r"\[\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}", t): return True
    if "detectron2" in t_low: return True
    if "coco" in t_low and "eval" in t_low: return True
    if len(re.findall(r"\d", t)) > len(t) * 0.45: return True
    return False

def normalize(t):
    return re.sub(r"\s+", " ", t).strip()



def infer_section_path(url: str, title: str = None):
    parsed = urlparse(url)
    parts = [p for p in parsed.path.split("/") if p]

    clean = []
    for p in parts:
        p = p.replace(".html", "").replace(".htm", "")
        if p == "index":
            continue
        p = p.replace("-", " ").title()
        if p:
            clean.append(p)

    if title:
        title_clean = title.strip().replace("-", " ").title()
        clean.append(title_clean)

    return clean


def download_image(url):
    try:
        name = os.path.basename(urlparse(url).path)
        if not name:
            name = f"img_{int(time.time()*1000)}.png"
        local_path = os.path.join(IMG_SAVE_DIR, name)

        r = requests.get(url, headers=HEADERS, stream=True, timeout=15)
        if r.status_code == 200:
            with open(local_path, "wb") as f:
                for chunk in r.iter_content(8192):
                    f.write(chunk)
            return local_path
        return None
    except Exception:
        return None


def extract_semantic_blocks(html):
    soup = BeautifulSoup(html, "html.parser")
    blocks = []

    targets = ["h1", "h2", "h3", "p", "li", "pre"]
    for tag in soup.find_all(targets):
        text = tag.get_text().strip()
        if text:
            blocks.append({"type": tag.name, "text": text})

    block_formula = re.findall(r"\$\$(.*?)\$\$", html, flags=re.DOTALL)
    for f in block_formula:
        blocks.append({"type": "formula", "text": f.strip()})

    inline_formula = re.findall(r"\\\((.*?)\\\)", html)
    for f in inline_formula:
        blocks.append({"type": "formula", "text": f.strip()})

    return blocks


def semantic_theme_chunks(blocks):

    chunks = []
    current = []
    current_title = None

    def flush():
        nonlocal current, current_title
        if current:
            text = "\n".join(current).strip()
            if text:
                chunks.append(text)
        current = []
        current_title = None

    for b in blocks:
        text = normalize(b["text"])
        if not text:
            continue

        tag = b["type"]


        if tag in ("h1", "h2", "h3"):
            flush()
            current_title = text
            current.append(f"# {text}")
            continue


        if current_title is None:
            current_title = "Introduction"
            current.append(f"# Introduction")

        current.append(text)

    flush()
    return chunks

def crawl(start_url, max_pages=2000):
    visited = set()
    queue = [start_url]

    while queue and len(visited) < max_pages:
        url = queue.pop(0)
        if url in visited:
            continue

        try:
            resp = requests.get(url, headers=HEADERS, timeout=20)
            ctype = resp.headers.get("Content-Type", "").lower()

            if any(t in ctype for t in IMAGE_TYPES):
                local = download_image(url)
                raw_col.update_one(
                    {"url": url},
                    {"$set": {"type": "image", "local_path": local,
                              "semantic_blocks": [], "crawl_date": time.time()}},
                    upsert=True
                )
                visited.add(url)
                continue

            if any(t in ctype for t in SKIP_TYPES):
                visited.add(url)
                continue

            if any(t in ctype for t in HTML_TYPES):
                html = resp.text
                soup = BeautifulSoup(html, "html.parser")
                title = soup.title.string.strip() if soup.title else ""

                blocks = extract_semantic_blocks(html)

                images = []
                for img in soup.find_all("img"):
                    src = img.get("src")
                    if not src or src.startswith("data:image"):
                        continue
                    abs_url = urljoin(url, src)
                    local = download_image(abs_url)
                    images.append({"url": abs_url, "local_path": local})

                raw_col.update_one(
                    {"url": url},
                    {"$set": {
                        "type": "html",
                        "url": url,
                        "title": title,
                        "semantic_blocks": blocks,
                        "images": images,
                        "crawl_date": time.time(),
                    }},
                    upsert=True
                )

                for a in soup.find_all("a", href=True):
                    nxt = urljoin(url, a["href"]).split("#")[0]
                    if urlparse(nxt).netloc == urlparse(start_url).netloc:
                        if nxt not in visited:
                            queue.append(nxt)

                visited.add(url)
                continue

            visited.add(url)

        except Exception:
            visited.add(url)
            continue


def build_clean_chunks():
    final_col.drop()

    for doc in raw_col.find({"type": "html"}):
        url = doc["url"]
        title = doc.get("title")
        images = doc.get("images", [])
        blocks = doc.get("semantic_blocks", [])

        if not blocks:
            continue

        clean_blocks = []
        for b in blocks:
            t = b["text"]
            if is_useless(t):
                continue
            if is_training_log(t):
                continue

            clean_blocks.append(b)

        if not clean_blocks:
            continue
        chunks = semantic_theme_chunks(clean_blocks)

        for i, text in enumerate(chunks):
            final_col.insert_one({
                "url": url,
                "chunk_id": i,
                "text": text,
                "title": title,
                "images": images,
                "crawl_date": doc.get("crawl_date"),

                "section_path": infer_section_path(url, title),
                "concept_ids": [],
                "kg_processed": False
            })

        print(f"[CHUNK OK] {url} → {len(chunks)} chunks")



if __name__ == "__main__":
    START = "https://pantelis.github.io/"
    print("== Crawling website ==")
    crawl(START)

    print("== Building clean chunks for KG pipeline ==")
    build_clean_chunks()

    print("== Done ==")
