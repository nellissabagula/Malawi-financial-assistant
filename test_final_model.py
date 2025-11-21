# test_final_model.py
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

print("🧪 FINAL MODEL TEST")
print("=" * 50)

try:
    # Test 1: Using pipeline (simplest)
    print("1. Testing with pipeline...")
    financial_assistant = pipeline(
        "text-generation",
        model="Nellissa/Malawi-Financial-model",
        max_length=300,
        temperature=0.7
    )
    
    test_questions = [
        "How to open a bank account in Malawi?",
        "What are good savings strategies?",
        "Explain mobile money in Malawi:"
    ]
    
    for question in test_questions:
        response = financial_assistant(question)
        print(f"📝 Q: {question}")
        print(f"💡 A: {response[0]['generated_text']}")
        print("-" * 50)
    
    # Test 2: Using model directly
    print("\n2. Testing direct model loading...")
    tokenizer = AutoTokenizer.from_pretrained("Nellissa/Malawi-Financial-model")
    model = AutoModelForCausalLM.from_pretrained("Nellissa/Malawi-Financial-model")
    print("✅ Model loads successfully!")
    
    print("\n🎉 ALL TESTS PASSED! Your model is ready!")

except Exception as e:
    print(f"❌ Test failed: {e}")