# quick_eval.py
import os
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

def quick_evaluation():
    MODEL_PATH = "./malawi-bilingual-model"
    
    print("🚀 Quick Bilingual Evaluation")
    print("=" * 40)
    
    if not os.path.exists(MODEL_PATH):
        print("❌ Model not found")
        return
    
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
    model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
    model.eval()
    
    # Quick test of both languages
    quick_tests = [
        ("What is banking?", "english"),
        ("Nchiyani banki?", "chichewa"),
        ("Save money?", "english"), 
        ("Kusunga ndalama?", "chichewa")
    ]
    
    for question, lang in quick_tests:
        print(f"\n{lang.upper()}: {question}")
        
        if lang == "english":
            prompt = f"English Question: {question} English Answer:"
        else:
            prompt = f"Chichewa Question: {question} Chichewa Answer:"
        
        inputs = tokenizer(prompt, return_tensors='pt', truncation=True, padding=True)
        
        with torch.no_grad():
            outputs = model.generate(
                inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=150,
                temperature=0.3,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=2.0
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        input_text = tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)
        answer = response[len(input_text):].strip()
        
        # Truncate long responses
        if len(answer) > 100:
            answer = answer[:100] + "..."
        
        print(f"→ {answer}")

if __name__ == "__main__":
    quick_evaluation()