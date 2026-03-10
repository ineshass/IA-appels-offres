import csv
from llm.gemini_service import extract_requirements

res = extract_requirements("data/raw/cctp3.pdf")
reqs = res["requirements"]

with open("requirements_extracted.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "text", "evidence_snippet", "confidence"])
    for r in reqs:
        w.writerow([r["id"], r["text"], r.get("evidence_snippet", ""), r.get("confidence", 0)])

print("✅ Export OK -> requirements_extracted.csv")