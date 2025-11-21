#!/usr/bin/env python3
"""
Test the model quality before full training
"""

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

def test_base_model():
    """Test if base model works before fine-tuning"""
    print("🧪 Testing Base Model Quality...")
    
    try:
        # Test with base GPT-2 first
        generator = pipeline(
            "text-generation",
            model="gpt2",
            max_length=200,
            temperature=0.7
        )
        
        test_questions = [
            "How to open a bank account in Malawi?",
            "Kuti mutsegule akaunti ya banki ku Malawi?",
            "Best ways to save money in Malawi?"
        ]
        
        for question in test_questions:
            print(f"\n📝 Question: {question}")
            print("-" * 50)
            
            # Simple prompt
            if any(word in question.lower() for word in ['kodi', 'bwanji', 'ndalama', 'ngongole']):
                prompt = f"Perekani malangizo a ndalama: {question}"
            else:
                prompt = f"Provide financial advice: {question}"
            
            response = generator(prompt, max_new_tokens=100)[0]['generated_text']
            answer = response.replace(prompt, "").strip()
            
            print(f"💡 Answer: {answer}")
            print("-" * 50)
            
    except Exception as e:
        print(f"❌ Test failed: {e}")

if __name__ == "__main__":
    test_base_model()