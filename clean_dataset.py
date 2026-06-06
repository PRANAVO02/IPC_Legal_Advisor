import json

# Load dataset
with open("ipc_dataset_v3.json", "r", encoding="utf-8") as f:
    data = json.load(f)

cleaned = []
seen_sections = set()

for entry in data:
    
    # 1. Remove empty or invalid entries
    if not entry.get("offence") or not entry.get("section"):
        continue

    # 2. Remove duplicates (based on section)
    section = entry["section"]
    if section in seen_sections:
        continue
    seen_sections.add(section)

    # 3. Clean text fields
    entry["offence"] = entry["offence"].strip().lower()
    entry["description"] = entry["description"].strip()

    # 4. Fix keywords (remove useless ones)
    keywords = entry.get("keywords", [])
    
    cleaned_keywords = []
    for k in keywords:
        k = k.strip().lower()
        
        # Remove useless words
        if k in ["the", "a", "an", "his", "her", "which", "that"]:
            continue
        
        # Remove very short words
        if len(k) < 3:
            continue
        
        cleaned_keywords.append(k)

    # 5. Add offence itself as keyword (important!)
    cleaned_keywords.append(entry["offence"])

    # Remove duplicates in keywords
    entry["keywords"] = list(set(cleaned_keywords))

    # 6. Ensure related exists
    if "related" not in entry:
        entry["related"] = []

    # 7. Fix punishment (fallback)
    if not entry.get("punishment"):
        entry["punishment"] = "As per law"

    cleaned.append(entry)

# Save cleaned dataset
with open("ipc_dataset_cleaned.json", "w", encoding="utf-8") as f:
    json.dump(cleaned, f, indent=4)

print("✅ Dataset cleaned successfully!")
print(f"Total entries: {len(cleaned)}")