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


# Only these newsrooms and official sources may appear in the brief. Social posts, forums and personal blogs may not.
TRUSTED = (
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "ft.com", "bloomberg.com", "nytimes.com", "wsj.com",
    "washingtonpost.com", "economist.com", "theguardian.com", "cnbc.com", "axios.com", "theverge.com",
    "techcrunch.com", "arstechnica.com", "wired.com", "technologyreview.com", "spectrum.ieee.org", "nature.com",
    "science.org", "openai.com", "anthropic.com", "blog.google", "deepmind.google", "ai.meta.com", "mistral.ai",
    "blogs.microsoft.com", "azure.microsoft.com", "news.microsoft.com", "github.blog", "nist.gov", "europa.eu", "gov.uk",
)


def trusted(host):
    host = host.lower().split(":")[0]
    return any(host == d or host.endswith("." + d) for d in TRUSTED) and not host.startswith(("community.", "forum."))


def fetch_stories():
    """Today's AI stories from trusted sources. On a quiet day, look back up to a week."""
    stories = []
    for hours, points in ((36, 20), (72, 20), (168, 20)):
        since = int(time.time()) - hours * 3600
        url = (
            "https://hn.algolia.com/api/v1/search?tags=story&hitsPerPage=1000"
            f"&numericFilters=created_at_i>{since},points>{points}"
        )
        stories = []
        for h in json.loads(http_get(url))["hits"]:
            title, link = (h.get("title") or "").strip(), h.get("url") or ""
            host = urllib.parse.urlparse(link).hostname or ""
            if not title or not AI_WORDS.search(title) or not trusted(host):
                continue
            stories.append(
                {
                    "id": "",
                    "title": title,
                    "url": link,
                    "points": h.get("points") or 0,
                    "comments": h.get("num_comments") or 0,
                    "source": host.replace("www.", ""),
                }
            )
        if len(stories) >= 3:
            break
    stories.sort(key=lambda s: s["points"], reverse=True)
    stories = stories[:12]
    for n, s in enumerate(stories, 1):
        s["id"] = str(n)
    return stories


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
        "Here are recent AI stories from trusted news and official sources:\n\n"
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


# ---------- daily skills catalogue (no model needed) ----------

GH_API = "https://api.github.com"
SKILL_GROUPS = {
    "Documents": ["docx", "pdf", "pptx", "xlsx", "doc-coauthoring"],
    "Design": ["algorithmic-art", "canvas-design", "theme-factory", "brand-guidelines",
               "frontend-design", "slack-gif-creator"],
    "Development": ["mcp-builder", "webapp-testing", "web-artifacts-builder", "skill-creator", "claude-api"],
    "Enterprise": ["internal-comms"],
    "Learning": ["academy-guide", "discernment-nudge"],
}


def gh_get(url, raw=False):
    headers = {"User-Agent": UA, "Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith(GH_API):
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read().decode("utf-8", "replace")
    return body if raw else json.loads(body)


def frontmatter(md):
    m = re.match(r"^---\s*\n(.*?)\n---", md, re.S)
    out = {}
    if not m:
        return out
    key = None
    literal = set()
    for line in m.group(1).splitlines():
        kv = re.match(r"^([A-Za-z_-]+):\s*(.*)$", line)
        if kv:
            key = kv.group(1).lower()
            value = kv.group(2).strip()
            # a YAML block scalar (">", "|-", ...) starts its text on the next lines
            block = re.fullmatch(r"[>|][+-]?\d*", value)
            if block and value.startswith("|"):
                literal.add(key)
            out[key] = "" if block else value.strip('"').strip("'")
        elif key and line.startswith((" ", "\t")):
            joiner = "\n" if key in literal else " "
            out[key] = (out[key] + joiner + line.strip()).strip()
    return out


def short(text, limit=170):
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(",;:")
    return cut + "…"


def compact_stars(n):
    if n >= 10000:
        return f"{round(n / 1000)}k stars"
    if n >= 1000:
        return f"{n / 1000:.1f}k stars"
    return f"{n} stars"


def skills_catalog():
    items = []
    try:
        entries = gh_get(GH_API + "/repos/anthropics/skills/contents/skills")
        for e in entries:
            if e.get("type") != "dir":
                continue
            slug = e["name"]
            try:
                md = gh_get(f"https://raw.githubusercontent.com/anthropics/skills/main/skills/{slug}/SKILL.md", raw=True)
            except urllib.error.HTTPError:
                continue
            fm = frontmatter(md)
            group = next((g for g, names in SKILL_GROUPS.items() if slug in names), "Other")
            items.append({
                "name": fm.get("name") or slug,
                "category": group,
                "description": short(fm.get("description", "").split("\n")[0]),
                "url": f"https://github.com/anthropics/skills/tree/main/skills/{slug}",
                "source": "Anthropic",
            })
    except Exception as exc:
        print("Official skills not reachable:", exc)
    order = list(SKILL_GROUPS) + ["Other"]
    items.sort(key=lambda x: (order.index(x["category"]), x["name"]))
    official = len(items)

    seen = {"anthropics/skills"}
    community = []
    for topic in ("agent-skills", "claude-skills"):
        try:
            q = urllib.parse.quote(f"topic:{topic}")
            res = gh_get(f"{GH_API}/search/repositories?q={q}&sort=stars&order=desc&per_page=15")
            for r in res.get("items", []):
                if r["full_name"].lower() in seen or r.get("archived") or r.get("fork"):
                    continue
                seen.add(r["full_name"].lower())
                community.append(r)
        except Exception as exc:
            print(f"Community search for {topic} failed:", exc)
    community.sort(key=lambda r: r.get("stargazers_count", 0), reverse=True)
    for r in community[:12]:
        stars = r.get("stargazers_count", 0)
        items.append({
            "name": r["full_name"],
            "category": "Community",
            "description": short(r.get("description") or "Agent skills collection."),
            "url": r["html_url"],
            "source": compact_stars(stars),
        })

    if official == 0 and not community:
        sys.exit("No skills could be fetched; keeping the previous catalogue.")
    out = {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": ["https://github.com/anthropics/skills", "GitHub topics agent-skills, claude-skills"],
        "items": items,
    }
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    with open(os.path.join(ROOT, "data", "skills.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Skills catalogue: {official} official, {len(items) - official} community")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "brief"
    {"brief": make_brief, "health": health, "skills": skills_catalog}[mode]()
