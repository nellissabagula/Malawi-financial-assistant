# prepare_phi2_dataset.py
import json

def main():
    with open("data/malawi_financial_dataset.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    with open("phi2_train.txt", "w", encoding="utf-8") as out:
        for item in data["data"]:
            # English instruction
            out.write(f"Question: {item['english_question']}\n")
            out.write(f"Answer: {item['english_answer']}\n\n")
            # Chichewa instruction
            out.write(f"Funso: {item['chichewa_question']}\n")
            out.write(f"Yankho: {item['chichewa_answer']}\n\n")

    print(f"✅ Phi-2 dataset ready: {len(data['data']) * 2} examples")

if __name__ == "__main__":
    main()