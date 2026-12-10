"""Site agent for emmayg0722.github.io.

Runs on a GitHub Actions runner with a free open model served by Ollama.

  python scripts/site_agent.py brief   -> writes data/ai-brief.json
  python scripts/site_agent.py health  -> writes health-report.md

Only the standard library is used, so the runner needs no pip install.
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("SITE_AGENT_MODEL", "qwen2.5:7b")
MODEL_LABEL = os.environ.get("SITE_AGENT_MODEL_LABEL", "Qwen 2.5 7B")
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
UA = "emmayg-site-agent/1.0 (+https://github.com/emmayg0722/emmayg0722)"


def http_get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


BRIEF_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "items": {
            "type": "array",
            "minItems": 3,
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "why": {"type": "string"}},
                "required": ["id", "why"],
            },
        },
    },
    "required": ["summary", "items"],
}


def ask_model(system, user, as_json=False):
    body = {
        "model": MODEL,
        "stream": False,
        "options": {"temperature": 0.3, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if as_json:
        body["format"] = as_json if isinstance(as_json, dict) else "json"
    req = urllib.request.Request(
        OLLAMA + "/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["message"]["content"]


# ---------- daily brief ----------


def tidy(text):
    text = re.sub(r"\bai\b", "AI", text.strip())
    text = re.sub(r"\bllms?\b", lambda m: m.group(0).upper().replace("S", "s"), text)
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    if text and text[-1] not in ".!?":
        text += "."
    return text

AI_WORDS = re.compile(
    r"\b(AI|A\.I\.|LLMs?|GPT|Claude|Gemini|Llama|Qwen|Mistral|DeepSeek|OpenAI|Anthropic|"
    r"Hugging ?Face|model|agents?|machine learning|neural|transformer|inference|RAG)\b",
    re.I,
)


def fetch_stories():
    since = int(time.time()) - 36 * 3600
    url = (
        "https://hn.algolia.com/api/v1/search?tags=story&hitsPerPage=100"
        f"&numericFilters=created_at_i>{since},points>40"
    )
    hits = json.loads(http_get(url))["hits"]
    stories = []
    for h in hits:
        title = (h.get("title") or "").strip()
        if not title or not AI_WORDS.search(title):
            continue
        link = h.get("url") or f"https://news.ycombinator.com/item?id={h['objectID']}"
        stories.append(
            {
                "id": str(len(stories) + 1),
                "title": title,
                "url": link,
                "points": h.get("points") or 0,
                "comments": h.get("num_comments") or 0,
                "source": urllib.parse.urlparse(link).netloc.replace("www.", ""),
            }
        )
    stories.sort(key=lambda s: s["points"], reverse=True)
    return stories[:12]


BRIEF_SYSTEM = (
    "You write a short daily AI brief for Emma Gao's website. Emma works in AI product "
    "and governance. Write in plain, calm English. No hype, no emoji. Start every sentence with a capital "
    "letter and keep names and acronyms like AI, OpenAI and EU in their usual capitals. "
    "Only use facts that are in the headlines you are given; never invent details."
)


def make_brief():
    stories = fetch_stories()
    if len(stories) < 3:
        print("Too few AI stories today, keeping the previous brief.")
        return
    listing = "\n".join(
        f"[{s['id']}] {s['title']} ({s['source']}, {s['points']} points)" for s in stories
    )
    prompt = (
        "Here are today's most discussed AI stories on Hacker News:\n\n"
        f"{listing}\n\n"
        "Pick the 3 to 5 stories that matter most for people building or governing AI "
        "products. Return JSON shaped exactly like this:\n"
        '{"summary": "one sentence on the overall theme of the day, max 30 words",\n'
        ' "items": [{"id": "story id from the list", "why": "one plain sentence on why it '
        'matters, max 25 words"}]}'
    )
    by_id = {s["id"]: s for s in stories}
    by_title = {s["title"].lower(): s for s in stories}

    def match(it):
        raw = str(it.get("id", "") or it.get("title", ""))
        digits = re.findall(r"\d+", raw)
        if digits and digits[0] in by_id:
            return by_id[digits[0]]
        return by_title.get(raw.strip().lower())

    data, items = {}, []
    for attempt in range(3):
        answer = ask_model(BRIEF_SYSTEM, prompt, as_json=BRIEF_SCHEMA)
        try:
            data = json.loads(answer)
        except json.JSONDecodeError:
            print("Answer was not JSON, retrying:", answer[:300])
            continue
        raw_items = data.get("items") or data.get("stories") or []
        items = []
        for it in raw_items if isinstance(raw_items, list) else []:
            if not isinstance(it, dict):
                continue
            s = match(it)
            why = tidy(str(it.get("why", "")))
            if s and len(why) > 1 and s not in [i["story"] for i in items]:
                items.append({"story": s, "why": why})
        if items:
            break
        print("No usable items, retrying. Model said:", answer[:300])
    if not items:
        print("The model gave no usable items today; keeping the previous brief.")
        return
    out = {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": MODEL_LABEL,
        "summary": tidy(str(data.get("summary", ""))),
        "items": [
            {
                "title": i["story"]["title"],
                "url": i["story"]["url"],
                "source": i["story"]["source"],
                "why": i["why"],
            }
            for i in items[:5]
        ],
    }
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    with open(os.path.join(ROOT, "data", "ai-brief.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


# ---------- weekly health check ----------


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if k in ("href", "src") and v and v.startswith("http"):
                self.links.add(v.split("#")[0])


def check(url):
    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(url, method=method, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status
        except urllib.error.HTTPError as e:
            if method == "GET" or e.code not in (403, 405, 429):
                return e.code
        except Exception as e:  # timeouts, DNS, TLS
            if method == "GET":
                return type(e).__name__
    return "unknown"


def health():
    html = open(os.path.join(ROOT, "public", "portfolio.html"), encoding="utf-8").read()
    p = LinkParser()
    p.feed(html.split("<script", 1)[0])
    js_links = re.findall(r"https?://[^\s'\"`<>\\]+", html.split("<script", 1)[1])

    def clean(u):
        u = u.rstrip(".,;")
        while u.endswith(")") and u.count(")") > u.count("("):
            u = u[:-1].rstrip(".,;")
        return u

    links = sorted({clean(u) for u in p.links | set(js_links)} - {""})
    links = [u for u in links if "${" not in u and "api." not in u and "fonts.g" not in u]
    broken = []
    for u in links:
        code = check(u)
        ok = isinstance(code, int) and code < 400
        # many big sites block bots with 403/429; report them separately
        if not ok:
            broken.append((u, code))
    blocked = [(u, c) for u, c in broken if c in (401, 403, 429, 999)]
    dead = [(u, c) for u, c in broken if (u, c) not in blocked]

    facts = (
        f"Links checked: {len(links)}\n"
        f"Dead or failing: {len(dead)}\n"
        + "\n".join(f"- {u} -> {c}" for u, c in dead[:40])
        + f"\nBlocked by the site for bots (probably fine): {len(blocked)}"
    )
    note = ask_model(
        "You help Emma maintain her personal website. Write short, plain notes. No emoji.",
        "Here are this week's link check results for her site:\n\n"
        + facts
        + "\n\nWrite 2 to 4 short sentences for Emma: is the site healthy, and what, if "
        "anything, should she fix first? Do not repeat the full list.",
    ).strip()
    report = (
        f"_Weekly check by the site agent, model {MODEL_LABEL} (open model, Apache 2.0)._\n\n"
        f"{note}\n\n### Dead or failing links ({len(dead)})\n"
        + ("\n".join(f"- {u} → `{c}`" for u, c in dead) or "None.")
        + f"\n\n<details><summary>Blocked for bots, likely fine ({len(blocked)})</summary>\n\n"
        + ("\n".join(f"- {u} → `{c}`" for u, c in blocked) or "None.")
        + f"\n\n</details>\n\nChecked {len(links)} links."
    )
    with open(os.path.join(ROOT, "health-report.md"), "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "brief"
    {"brief": make_brief, "health": health}[mode]()
