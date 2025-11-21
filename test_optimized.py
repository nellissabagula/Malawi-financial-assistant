# test_optimized.py
import os
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import re

def detect_language(text):
    """Improved language detection"""
    text_lower = text.lower()
    
    # Chichewa indicators
    chichewa_words = [
        'ndi', 'kuti', 'kwa', 'pa', 'ali', 'mwa', 'ngati', 'nchiyani', 'bwanji',
        'yankho', 'funso', 'ndalama', 'banki', 'kugula', 'kusunga', 'zachuma',
        'mtengo', 'ulandi', 'microfinance', 'zachilendo', 'kodi', 'monga'
    ]
    
    # English indicators  
    english_words = [
        'what', 'how', 'why', 'when', 'where', 'which', 'can', 'explain',
        'question', 'answer', 'banking', 'finance', 'money', 'save', 'interest'
    ]
    
    chichewa_score = sum(1 for word in chichewa_words if word in text_lower)
    english_score = sum(1 for word in english_words if word in text_lower)
    
    if chichewa_score > english_score:
        return "chichewa"
    elif english_score > chichewa_score:
        return "english"
    else:
        return "english"

def generate_concise_response(model, tokenizer, prompt, language):
    """Generate concise, focused responses"""
    inputs = tokenizer(
        prompt, 
        return_tensors='pt', 
        max_length=128, 
        truncation=True, 
        padding=True
    )
    
    # Different parameters for different languages
    if language == "english":
        generation_params = {
            'max_length': inputs['input_ids'].shape[1] + 80,  # Shorter responses
            'temperature': 0.3,
            'do_sample': True,
            'top_p': 0.85,
            'repetition_penalty': 2.0,  # Stronger penalty
            'no_repeat_ngram_size': 4,
            'early_stopping': True,
            'pad_token_id': tokenizer.eos_token_id,
        }
    else:  # chichewa
        generation_params = {
            'max_length': inputs['input_ids'].shape[1] + 60,  # Even shorter for Chichewa
            'temperature': 0.2,  # Lower temperature for more focused responses
            'do_sample': True,
            'top_p': 0.9,
            'repetition_penalty': 2.2,  # Strongest penalty for Chichewa
            'no_repeat_ngram_size': 3,
            'early_stopping': True,
            'pad_token_id': tokenizer.eos_token_id,
        }
    
    with torch.no_grad():
        outputs = model.generate(
            inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            **generation_params
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    input_text = tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)
    answer = response[len(input_text):].strip()
    
    # Clean up the response
    answer = clean_response(answer, language)
    
    return answer

def clean_response(response, language):
    """Clean and format the response"""
    # Remove any numbers in brackets like [1], [2], etc.
    response = re.sub(r'\[\d+\]', '', response)
    
    # Remove excessive punctuation
    response = re.sub(r'\.{2,}', '.', response)
    
    # Truncate if too long
    if language == "english" and len(response) > 150:
        # Find a good stopping point
        sentences = response.split('.')
        if len(sentences) > 1:
            response = '.'.join(sentences[:2]) + '.'
        else:
            response = response[:150] + '...'
    
    elif language == "chichewa" and len(response) > 100:
        # Be more aggressive with Chichewa truncation
        sentences = response.split('.')
        if len(sentences) > 1:
            response = sentences[0] + '.'
        else:
            response = response[:100] + '...'
    
    return response.strip()

def test_optimized_model():
    MODEL_PATH = "./malawi-bilingual-model"
    
    print("🧪 Testing OPTIMIZED Bilingual Model")
    print("=" * 60)
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model directory not found: {MODEL_PATH}")
        return
    
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
        model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
        model.eval()
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Focused test cases
    test_cases = [
        # English - Simple questions
        "What is microfinance?",
        "How to save money?",
        "Malawi currency?",
        "Open bank account?",
        "What is interest?",
        
        # Chichewa - Simple questions
        "Nchiyani microfinance?",
        "Kusunga ndalama?",
        "Ndalama ya Malawi?",
        "Kutsegula akaunti?",
        "Mtengo wa ulandi?"
    ]
    
    print("\n🤖 Optimized Responses:")
    print("=" * 60)
    
    for i, question in enumerate(test_cases, 1):
        print(f"\n--- Test {i} ---")
        print(f"Input: {question}")
        
        language = detect_language(question)
        print(f"Language: {language.upper()}")
        
        if language == "english":
            prompt = f"English Question: {question} English Answer:"
        else:
            prompt = f"Chichewa Question: {question} Chichewa Answer:"
        
        try:
            response = generate_concise_response(model, tokenizer, prompt, language)
            print(f"Response: {response}")
            
            # Quality assessment
            if language == "chichewa":
                valid_chichewa = ['ndalama', 'banki', 'kwa', 'ndi', 'ku', 'pa', 'mtengo', 'ulandi', 'microfinance']
                found = [word for word in valid_chichewa if word in response.lower()]
                if found:
                    print(f"✅ Valid Chichewa: {len(found)} words")
                else:
                    print("⚠️ Limited Chichewa content")
            
            # Length check
            if len(response) < 20:
                print("⚠️ Very short response")
            elif 20 <= len(response) <= 120:
                print("✅ Good response length")
            else:
                print("📏 Response length OK")
                
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("-" * 50)

def accuracy_test():
    """Test specific knowledge from the dataset"""
    MODEL_PATH = "./malawi-bilingual-model"
    
    print("\n🎯 Accuracy Test - Specific Knowledge")
    print("=" * 50)
    
    if not os.path.exists(MODEL_PATH):
        return
    
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
        model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
        model.eval()
    except:
        return
    
    # Test specific facts that should be in the training data
    accuracy_tests = [
        {
            "question": "What is the currency of Malawi?",
            "expected": ["kwacha", "mwk"],
            "language": "english"
        },
        {
            "question": "Ndalama ya Malawi ndi yotani?",
            "expected": ["kwacha"],
            "language": "chichewa" 
        },
        {
            "question": "What is microfinance?",
            "expected": ["financial", "services", "small", "business"],
            "language": "english"
        }
    ]
    
    correct = 0
    total = len(accuracy_tests)
    
    for test in accuracy_tests:
        print(f"\nQ: {test['question']}")
        print(f"Expected: {test['expected']}")
        
        if test['language'] == "english":
            prompt = f"English Question: {test['question']} English Answer:"
        else:
            prompt = f"Chichewa Question: {test['question']} Chichewa Answer:"
        
        try:
            response = generate_concise_response(model, tokenizer, prompt, test['language'])
            print(f"Got: {response}")
            
            # Check if expected words are in response
            response_lower = response.lower()
            matches = sum(1 for word in test['expected'] if word in response_lower)
            
            if matches > 0:
                print(f"✅ Correct! ({matches}/{len(test['expected'])} keywords)")
                correct += 1
            else:
                print(f"❌ Missing expected content")
                
        except Exception as e:
            print(f"❌ Error: {e}")
    
    accuracy = (correct / total) * 100
    print(f"\n📊 Accuracy Score: {correct}/{total} ({accuracy:.1f}%)")

def interactive_chat_optimized():
    """Optimized interactive chat"""
    MODEL_PATH = "./malawi-bilingual-model"
    
    print("\n💬 Optimized Bilingual Chat")
    print("Type in English or Chichewa")
    print("Type 'quit' to exit")
    print("=" * 50)
    
    if not os.path.exists(MODEL_PATH):
        print("❌ Model not found")
        return
    
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
        model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
        model.eval()
        print("✅ Chat ready!")
    except Exception as e:
        print(f"❌ Error: {e}")
        return
    
    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Zikomo! Goodbye!")
            break
            
        if not user_input:
            continue
        
        language = detect_language(user_input)
        
        if language == "english":
            prompt = f"English Question: {user_input} English Answer:"
        else:
            prompt = f"Chichewa Question: {user_input} Chichewa Answer:"
        
        try:
            response = generate_concise_response(model, tokenizer, prompt, language)
            print(f"Assistant ({language}): {response}")
            
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_optimized_model()
    accuracy_test()
    interactive_chat_optimized()