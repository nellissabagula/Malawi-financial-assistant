# inference.py
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

# 🔽 Replace with your model path or Hugging Face repo
MODEL_NAME = "./malawi-financial-finetuned"  # or "Nellissa/Malawi-Financial-model"

print("📥 Loading fine-tuned model...")
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)

# Set padding token (critical!)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def generate_response(prompt, max_length=200):
    inputs = tokenizer(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            pad_token_id=tokenizer.eos_token_id,
            temperature=0.7,
            top_k=50,
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

# 💬 Test examples
if __name__ == "__main__":
    print("\n💬 Malawi Financial Assistant (English & Chichewa)")
    print("=" * 50)

    # English test
    eng_prompt = "Question: How can I start saving money in Malawi?\nAnswer:"
    print("\n[English]")
    print(generate_response(eng_prompt))

    # Chichewa test
    chi_prompt = "Funso: Ndikukonza makiyndi bwanji ku Malawi?\nYankho:"
    print("\n[Chichewa]")
    print(generate_response(chi_prompt))