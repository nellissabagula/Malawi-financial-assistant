# test_corrected.py
import os
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

def test_model():
    MODEL_PATH = "./malawi-financial-corrected"
    
    print("🧪 Testing CORRECTED Model")
    print("=" * 50)
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model directory not found: {MODEL_PATH}")
        print("Please run train_corrected.py first!")
        return
    
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
        model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
        model.eval()
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Test with proper attention masks
    test_questions = [
        "Question: What is microfinance?",
        "Question: How can I save money?", 
        "Question: What is interest rate?",
        "Funso: Nchiyani microfinance?",
        "Funso: Ndingasunge bwanji ndalama?",
        "Funso: Nchiyani mtengo wa ulandi?"
    ]
    
    print("\n🤖 Testing Model Responses:")
    print("=" * 50)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n--- Test {i} ---")
        print(f"Input: {question}")
        
        try:
            # Tokenize with attention mask
            inputs = tokenizer(
                question, 
                return_tensors='pt', 
                max_length=128, 
                truncation=True, 
                padding=True
            )
            
            # Generate with better parameters
            with torch.no_grad():
                outputs = model.generate(
                    inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],  # Important!
                    max_length=200,
                    num_return_sequences=1,
                    temperature=0.3,  # Lower temperature for more focused responses
                    do_sample=True,
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id,
                    repetition_penalty=1.5,  # Stronger repetition penalty
                    no_repeat_ngram_size=3,
                    early_stopping=True
                )
            
            # Decode response
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the generated part
            input_text = tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)
            answer = response[len(input_text):].strip()
            
            print(f"Response: {answer}")
            
            # Quality check
            if len(answer) < 10:
                print("⚠️ Response too short")
            elif answer.lower().startswith(('answer:', 'yankho:')):
                print("✅ Good format")
                
        except Exception as e:
            print(f"❌ Generation error: {e}")
        
        print("-" * 40)

def quality_evaluation():
    """Evaluate model quality"""
    MODEL_PATH = "./malawi-financial-corrected"
    
    print("\n📊 Quality Evaluation")
    print("=" * 50)
    
    if not os.path.exists(MODEL_PATH):
        print("❌ Model not found")
        return
    
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
        model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
        model.eval()
    except Exception as e:
        print(f"❌ Error: {e}")
        return
    
    # Test specific knowledge from your dataset
    test_cases = [
        {
            "question": "Question: What is the currency used in Malawi?",
            "expected": "Malawian Kwacha",
            "language": "english"
        },
        {
            "question": "Funso: Ndalama imene imagwiritsidwa ntchito ku Malawi ndi yotani?",
            "expected": "Kwacha",
            "language": "chichewa"
        }
    ]
    
    print("Testing specific knowledge...")
    
    for test in test_cases:
        print(f"\nQ: {test['question']}")
        print(f"Expected: {test['expected']}")
        
        inputs = tokenizer(test['question'], return_tensors='pt', truncation=True, padding=True)
        
        with torch.no_grad():
            outputs = model.generate(
                inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=150,
                temperature=0.3,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.5
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        input_text = tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)
        answer = response[len(input_text):].strip()
        
        print(f"Model: {answer}")
        
        # Check if expected content is in response
        if test['expected'].lower() in answer.lower():
            print("✅ CORRECT - Model learned from dataset!")
        else:
            print("❌ INCORRECT - Model is hallucinating")

if __name__ == "__main__":
    test_model()
    quality_evaluation()