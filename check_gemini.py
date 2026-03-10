from llm.gemini_service import extract_requirements

result = extract_requirements("data/raw/cctp3.pdf")  # mets ici ton fichier
print("SOURCE:", result["source"])
print("NBR:", len(result["requirements"]))
print(result["requirements"][:3])