from transformers import pipeline

try:
    print("🧪 Testing complete model...")
    financial_assistant = pipeline(
        "text-generation",
        model="Nellissa/Malawi-Financial-model",
        max_length=200,
        temperature=0.7
    )
    
    response = financial_assistant("How to save money in Malawi?")
    print("✅ Model is working!")
    print(f"💡 Response: {response[0]['generated_text']}")
    
except Exception as e:
    print(f"❌ Error: {e}")