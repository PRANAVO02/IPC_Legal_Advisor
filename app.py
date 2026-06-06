"""
IPC Legal Advisor — Flask Backend
===================================
Run:  python app.py
Open: http://localhost:5000
"""

import json
import re
import string
from pathlib import Path
from collections import defaultdict

from flask import Flask, request, jsonify, render_template
from rapidfuzz import fuzz

# ── App Setup ──────────────────────────────────────────────────────────────
app = Flask(__name__)

# ── Load Dataset ──────────────────────────────────────────────────────────
DATASET_PATH = Path(__file__).parent / "dataset.json"
with open(DATASET_PATH, encoding="utf-8") as f:
    raw = json.load(f)

# Clean dataset on load (strip trailing dots from punishment)
for entry in raw:
    entry["punishment"] = entry.get("punishment", "").strip().rstrip(".")

DATASET = raw
print(f"[IPC] Loaded {len(DATASET)} sections.")

# ── NLP Config ────────────────────────────────────────────────────────────
STOP_WORDS = {
    "a","an","the","is","are","was","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","i","me","my","we","our","you","your","he","she","it","they",
    "them","their","this","that","these","those","who","what","where","when",
    "how","why","which","and","or","but","not","no","for","from","in","on",
    "at","to","of","with","by","as","up","out","if","then","so","than","its",
    "about","into","after","before","over","under","someone","person","people",
    "thing","things","some","can","get","got","go","went","come","came","him",
    "her","us","am","also","just","very","really","kind","like","want","need",
}

SYNONYMS = {
    # Violence
    "killed":      "murder",
    "killing":     "murder",
    "kill":        "murder",
    "dead":        "murder",
    "death":       "murder",
    # Theft/Robbery
    "stole":       "theft",
    "steal":       "theft",
    "stolen":      "theft",
    "rob":         "robbery",
    "robbed":      "robbery",
    "looted":      "robbery",
    # Assault/Hurt
    "punch":       "hurt",
    "beat":        "hurt",
    "hit":         "hurt",
    "beating":     "hurt",
    "slapped":     "hurt",
    "attacked":    "hurt",
    # Sexual
    "rape":        "sexual assault",
    "molest":      "sexual assault",
    "groped":      "sexual assault",
    "harassment":  "sexual harassment",
    # Bribe/Corruption
    "bribe":       "corruption",
    "bribery":     "corruption",
    "corrupt":     "corruption",
    # Fraud/Cheat
    "cheat":       "fraud",
    "cheating":    "fraud",
    "deceive":     "fraud",
    "scam":        "fraud",
    "bogus":       "fraud",
    "swindle":     "fraud",
    # Threat
    "threat":      "intimidation",
    "threaten":    "intimidation",
    "threatening": "intimidation",
    "blackmail":   "intimidation",
    "extort":      "extortion",
    "extorting":   "extortion",
    # Stalking
    "stalk":       "stalking",
    "stalker":     "stalking",
    "following":   "stalking repeatedly",
    # Acid
    "acid":        "acid attack",
    "burn":        "acid attack",
    # Documents
    "forge":       "forgery",
    "forged":      "forgery",
    # Impersonation
    "impersonate": "personating",
    "pretend":     "personating",
    "pretending":  "personating",
    "impersonation": "personating",
    # Riots
    "riot":        "rioting",
    "mob":         "rioting",
    # Kidnap
    "kidnap":      "kidnapping",
    "abduct":      "kidnapping",
    "abducted":    "kidnapping",
    "ransom":      "kidnapping",
    # Domestic
    "dowry":       "dowry death",
    "domestic":    "cruelty",
    # Suicide
    "suicide":     "suicide attempt",
    "self harm":   "suicide attempt",
    # Traffic
    "drove":       "rash driving",
    "reckless":    "rash driving",
    "accident":    "rash driving",
    # Currency
    "counterfeit": "counterfeiting",
    # Defamation
    "defame":      "defamation",
    "slander":     "defamation",
    "libel":       "defamation",
    # Trafficking
    "trafficking": "trafficking",
    "slave":       "trafficking",
    # Trespass
    "trespass":    "criminal trespass",
    "break in":    "house breaking",
    # Negligence
    "negligent":   "negligence",
    "negligently": "negligence",
}

# Bigram synonyms (two-word phrases)
BIGRAM_SYNONYMS = {
    "fake police":      "personating public servant officer",
    "fake officer":     "personating public servant impersonation",
    "online fraud":     "fraud cheating",
    "fake currency":    "counterfeiting",
    "fake money":       "counterfeiting",
    "acid attack":      "acid grievous hurt",
    "break in":         "house breaking trespass",
    "rash driving":     "negligent driving",
    "road accident":    "rash driving negligence",
    "dowry death":      "dowry murder cruelty",
    "gang rape":        "rape sexual assault",
    "sexual harassment":"harassment modesty",
    "domestic violence":"cruelty wife husband",
    "child labour":     "unlawful compulsory labour",
    "human trafficking":"trafficking kidnapping",
}


# ── Core NLP Functions ────────────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split, remove stop words."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = [t for t in text.split() if len(t) > 1 and t not in STOP_WORDS]
    return tokens


def expand_synonyms(tokens: list[str]) -> list[str]:
    """Add synonym expansions and bigram matches."""
    expanded = list(tokens)

    # Single-word synonyms
    for t in tokens:
        if t in SYNONYMS:
            expanded += SYNONYMS[t].split()

    # Bigrams from original token list
    for i in range(len(tokens) - 1):
        bigram = tokens[i] + " " + tokens[i + 1]
        if bigram in BIGRAM_SYNONYMS:
            expanded += BIGRAM_SYNONYMS[bigram].split()

    return list(dict.fromkeys(expanded))  # deduplicate, preserve order


def score_entry(entry: dict, query_tokens: list[str]) -> tuple[float, list[str]]:
    """
    Score a dataset entry against query tokens.
    Returns (score, matched_keywords).
    """
    all_tokens = expand_synonyms(query_tokens)
    score = 0.0
    matched_kws = []

    keywords_lower = [k.lower() for k in entry.get("keywords", [])]
    offence_lower  = entry.get("offence", "").lower()
    desc_lower     = entry.get("description", "").lower()
    section_lower  = entry.get("section", "").lower()

    for qt in all_tokens:
        # Direct section number match (highest weight)
        if qt in (section_lower, "section" + section_lower,
                  "ipc" + section_lower, section_lower + "ipc"):
            score += 20
            continue

        for kw in keywords_lower:
            kw_words = kw.split()
            # Exact full-keyword match
            if kw == qt:
                score += 6
                if kw not in matched_kws:
                    matched_kws.append(kw)
            # Token is one word in multi-word keyword
            elif qt in kw_words:
                score += 3
                if kw not in matched_kws:
                    matched_kws.append(kw)
            # Substring / prefix
            elif kw.startswith(qt) or qt.startswith(kw):
                score += 1.5

        # Offence name match
        if qt in offence_lower.split():
            score += 5
        elif qt in offence_lower:
            score += 2

        # Description match (light weight)
        if qt in desc_lower.split():
            score += 1

        # Fuzzy fallback for typos (only for tokens ≥ 5 chars)
        if score == 0 and len(qt) >= 5:
            best_ratio = max(
                (fuzz.ratio(qt, kw) for kw in keywords_lower),
                default=0
            )
            if best_ratio >= 82:
                score += best_ratio / 40  # partial credit

    return round(score, 2), matched_kws[:6]


def search_ipc(query: str, top_n: int = 5) -> dict:
    """Full search pipeline. Returns structured result."""
    if not query or not query.strip():
        return {"error": "Empty query", "results": []}

    tokens = tokenize(query)
    if not tokens:
        return {"error": "No meaningful keywords found", "results": []}

    scored = []
    for entry in DATASET:
        s, kws = score_entry(entry, tokens)
        if s > 0:
            scored.append({**entry, "_score": s, "_matched_kws": kws})

    scored.sort(key=lambda x: x["_score"], reverse=True)

    if not scored:
        return {
            "query": query,
            "tokens": tokens,
            "results": [],
            "message": "No matching legal provision found.",
        }

    best = scored[0]
    max_score = best["_score"]
    confidence = min(100, round((max_score / max(len(tokens) * 6 + 5, 1)) * 100))

    result = {
        "query":      query,
        "tokens":     tokens,
        "expanded":   expand_synonyms(tokens),
        "confidence": confidence,
        "best_match": {
            "offence":       best["offence"],
            "act":           best["act"],
            "section":       best["section"],
            "punishment":    best["punishment"],
            "description":   best["description"],
            "rule_id":       best["rule_id"],
            "related":       best.get("related", []),
            "note":          best.get("note", ""),
            "score":         best["_score"],
            "matched_kws":   best["_matched_kws"],
        },
        "other_matches": [
            {
                "offence":    e["offence"],
                "section":    e["section"],
                "punishment": e["punishment"],
                "rule_id":    e["rule_id"],
                "score":      e["_score"],
                "rel_score":  round(e["_score"] / max_score * 100),
            }
            for e in scored[1:top_n]
        ],
    }
    return result


# ── Routes ────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", total_sections=len(DATASET))


@app.route("/api/search", methods=["GET", "POST"])
def api_search():
    """
    GET  /api/search?q=someone+pretending+to+be+police
    POST /api/search  JSON body: {"query": "..."}
    """
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        query = data.get("query", "").strip()
    else:
        query = request.args.get("q", "").strip()

    if not query:
        return jsonify({"error": "Missing query parameter 'q'"}), 400

    result = search_ipc(query)
    return jsonify(result)


@app.route("/api/section/<section_id>")
def api_section(section_id):
    """GET /api/section/302  — lookup by section number"""
    entry = next(
        (e for e in DATASET if e["section"].lower() == section_id.lower()),
        None
    )
    if not entry:
        return jsonify({"error": f"Section {section_id} not found"}), 404
    return jsonify(entry)


@app.route("/api/sections")
def api_all_sections():
    """GET /api/sections  — list all section numbers and offences"""
    return jsonify([
        {"section": e["section"], "offence": e["offence"], "rule_id": e["rule_id"]}
        for e in DATASET
    ])


@app.route("/api/stats")
def api_stats():
    """GET /api/stats  — dataset statistics"""
    punishments = [e["punishment"] for e in DATASET]
    return jsonify({
        "total_sections":    len(DATASET),
        "total_keywords":    sum(len(e.get("keywords", [])) for e in DATASET),
        "avg_keywords":      round(sum(len(e.get("keywords", [])) for e in DATASET) / len(DATASET), 1),
        "section_range":     {"min": min(e["section"] for e in DATASET),
                               "max": max(e["section"] for e in DATASET)},
        "unique_punishments": len(set(punishments)),
    })


# ── Run ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*50)
    print("  IPC Legal Advisor — Flask Backend")
    print("  Open: http://localhost:5000")
    print("  API:  http://localhost:5000/api/search?q=your+query")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
