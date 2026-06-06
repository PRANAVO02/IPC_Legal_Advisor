# IPC Legal Advisor — Flask Backend

Natural language legal query system for the Indian Penal Code.

## Project Structure

```
ipc_app/
├── app.py              ← Flask backend + matching engine
├── dataset.json        ← IPC dataset (385 sections)
├── requirements.txt    ← Python dependencies
├── templates/
│   └── index.html      ← Frontend UI (served by Flask)
└── README.md
```

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the server
python app.py

# 3. Open in browser
http://localhost:5000
```

## REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET/POST | `/api/search?q=your+query` | Search by natural language |
| POST | `/api/search` (JSON body) | Same, with `{"query":"..."}` |
| GET | `/api/section/302` | Lookup by section number |
| GET | `/api/sections` | List all sections |
| GET | `/api/stats` | Dataset statistics |

### Example API Call

```bash
curl "http://localhost:5000/api/search?q=someone+pretending+to+be+police"
```

```json
{
  "query": "someone pretending to be police",
  "tokens": ["pretending", "police"],
  "expanded": ["pretending", "police", "impersonation", "officer"],
  "confidence": 72,
  "best_match": {
    "offence": "personating a public servant",
    "act": "Indian Penal Code",
    "section": "170",
    "punishment": "2 Years or Fine or Both",
    "description": "Under Section 170...",
    "matched_kws": ["ipc 170", "personating", "public", "officer"],
    "related": [{"offence": "cheating by personation", "section": "419 IPC"}]
  },
  "other_matches": [...]
}
```

## Matching Algorithm

1. **Tokenize** — lowercase, remove stop words
2. **Synonym expand** — maps 60+ synonyms & 15 bigrams
3. **Score each entry:**
   - Section number match → +20 pts
   - Exact keyword match → +6 pts
   - Token in keyword → +3 pts
   - Offence name hit → +5 pts
   - Description hit → +1 pt
   - Fuzzy match (rapidfuzz, ≥82%) → partial credit
4. **Rank** — sort descending, return top 5
