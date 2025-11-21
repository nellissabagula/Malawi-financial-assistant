# quick_eval.py
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

def quick_evaluation():
    MODEL_PATH = "./malawi-financial-finetuned-v2"
    
    print("🚀 Quick Model Evaluation")
    print("=" * 40)
    
    # Load model
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
    model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
    model.eval()
    
    # Quick test
    test_prompts = [
        "Question: What is banking?",
        "Funso: Nchiyani banki?",
        "Question: How to save money?",
        "Funso: Ndingasunge bwanji ndalama?"
    ]
    
    print("Testing model responses...\n")
    
    for prompt in test_prompts:
        inputs = tokenizer(prompt, return_tensors='pt', padding=True, truncation=True)
        
        with torch.no_grad():
            outputs = model.generate(
                inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=len(inputs['input_ids'][0]) + 50,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        input_text = tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)
        answer = response[len(input_text):].strip()
        
        print(f"Q: {prompt}")
        print(f"A: {answer}")
        print("-" * 50)

if __name__ == "__main__":
    quick_evaluation()