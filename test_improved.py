# test_improved.py
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

def test_improved_model():
    MODEL_PATH = "./malawi-financial-finetuned-improved"
    
    print("🧪 Testing Improved Model")
    print("=" * 50)
    
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
        model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
        model.eval()
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Test cases with expected keywords
    test_cases = [
        {
            "prompt": "Question: What is microfinance?",
            "expected_keywords": ["financial", "services", "small", "businesses", "loans"]
        },
        {
            "prompt": "Funso: Nchiyani microfinance?",
            "expected_keywords": ["ndalama", "ntchito", "business", "zachingono"]
        },
        {
            "prompt": "Question: How can I save money?",
            "expected_keywords": ["budget", "save", "expenses", "bank", "account"]
        },
        {
            "prompt": "Funso: Ndingasunge bwanji ndalama?",
            "expected_keywords": ["kusunga", "ndalama", "budget", "banki"]
        },
        {
            "prompt": "Question: What is the currency of Malawi?",
            "expected_keywords": ["Kwacha", "MWK", "Malawian", "currency"]
        },
        {
            "prompt": "Funso: Ndalama ya Malawi ndi yotani?",
            "expected_keywords": ["Kwacha", "ndalama", "Malawi"]
        }
    ]
    
    print("\n🤖 Testing Responses:")
    print("=" * 50)
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n--- Test {i} ---")
        print(f"Prompt: {test['prompt']}")
        
        response = generate_quality_response(model, tokenizer, test['prompt'])
        print(f"Response: {response}")
        
        # Check for expected keywords
        found_keywords = []
        for keyword in test['expected_keywords']:
            if keyword.lower() in response.lower():
                found_keywords.append(keyword)
        
        if found_keywords:
            print(f"✅ Found relevant keywords: {found_keywords}")
        else:
            print(f"⚠️ Missing expected keywords: {test['expected_keywords']}")
        
        print("-" * 40)

def generate_quality_response(model, tokenizer, prompt, max_new_tokens=100):
    """Generate response with better parameters"""
    inputs = tokenizer(
        prompt, 
        return_tensors='pt', 
        max_length=256, 
        truncation=True, 
        padding=True
    )
    
    with torch.no_grad():
        outputs = model.generate(
            inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            max_length=inputs['input_ids'].shape[1] + max_new_tokens,
            num_return_sequences=1,
            temperature=0.8,
            do_sample=True,
            top_p=0.92,
            top_k=50,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.3,
            no_repeat_ngram_size=3,
            early_stopping=True
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    input_text = tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)
    generated_response = response[len(input_text):].strip()
    
    return generated_response

def interactive_chat():
    """Interactive chat with the model"""
    MODEL_PATH = "./malawi-financial-finetuned-improved"
    
    print("\n💬 Interactive Chat Mode")
    print("Type 'quit' to exit, 'english' or 'chichewa' to switch languages")
    print("=" * 50)
    
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
        model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
        model.eval()
        print("✅ Chat ready!")
    except Exception as e:
        print(f"❌ Error: {e}")
        return
    
    current_language = "english"
    
    while True:
        user_input = input(f"\nYou ({current_language}): ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if user_input.lower() == 'english':
            current_language = "english"
            print("🌍 Switched to English")
            continue
            
        if user_input.lower() == 'chichewa':
            current_language = "chichewa"
            print("🇲🇼 Switched to Chichewa")
            continue
            
        if not user_input:
            continue
        
        if current_language == "english":
            prompt = f"Question: {user_input}\nAnswer:"
        else:
            prompt = f"Funso: {user_input}\nYankho:"
        
        try:
            response = generate_quality_response(model, tokenizer, prompt, max_new_tokens=120)
            print(f"Assistant: {response}")
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_improved_model()
    interactive_chat()