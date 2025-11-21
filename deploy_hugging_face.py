# deploy_hugging_face.py
from huggingface_hub import HfApi, login, create_repo
import os
import json

# 🔑 REPLACE WITH YOUR ACTUAL HUGGING FACE TOKEN
HF_TOKEN = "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"  
REPO_ID = "Nellissa/Malawi-Financial-model"

def create_all_files():
    """Step 1: Create all necessary files locally"""
    print("📁 STEP 1: CREATING ALL FILES LOCALLY")
    print("=" * 50)
    
    try:
        # Create directory for files
        os.makedirs("model_files", exist_ok=True)
        
        # 1. Create README.md
        readme_lines = []
        readme_lines.append("---")
        readme_lines.append("language:")
        readme_lines.append("- en")
        readme_lines.append("- ny")
        readme_lines.append("tags:")
        readme_lines.append("- financial")
        readme_lines.append("- malawi")
        readme_lines.append("- banking")
        readme_lines.append("- loans")
        readme_lines.append("- savings")
        readme_lines.append("- investments")
        readme_lines.append("- mobile-money")
        readme_lines.append("license: mit")  # Fixed: changed from "mft" to valid "mit"
        readme_lines.append("pipeline_tag: text-generation")
        readme_lines.append("---")
        readme_lines.append("")
        readme_lines.append("# Malawi Financial Assistant")
        readme_lines.append("")
        readme_lines.append("## Model Description")
        readme_lines.append("")
        readme_lines.append("The Malawi Financial Assistant is a specialized language model fine-tuned to provide financial guidance and banking advice tailored to the Malawian context.")
        readme_lines.append("")
        readme_lines.append("**Developed by:** Nellissa")
        readme_lines.append("**Model type:** GPT-2 based text generation")
        readme_lines.append("**Languages:** English, Chichewa")
        readme_lines.append("")
        readme_lines.append("## Intended Use & Limitations")
        readme_lines.append("")
        readme_lines.append("### Intended Use Cases")
        readme_lines.append("- Basic financial literacy education")
        readme_lines.append("- Banking procedure explanations for Malawi")
        readme_lines.append("- Personal budgeting advice in Malawian context")
        readme_lines.append("- Small business financial guidance")
        readme_lines.append("- Explanation of financial products available in Malawi")
        readme_lines.append("")
        readme_lines.append("### Limitations")
        readme_lines.append("❌ **Not for Professional Financial Advice** - This model provides general information only")
        readme_lines.append("❌ **No Real-time Financial Data** - Does not access current market rates or bank offers")
        readme_lines.append("❌ **Limited Legal Authority** - Cannot provide legally binding financial guidance")
        readme_lines.append("❌ **Regional Specificity** - Focused primarily on Malawian financial context")
        readme_lines.append("")
        readme_lines.append("## Quick Start")
        readme_lines.append("")
        readme_lines.append("```python")
        readme_lines.append("from transformers import AutoTokenizer, AutoModelForCausalLM")
        readme_lines.append("")
        readme_lines.append("model_name = 'Nellissa/Malawi-Financial-model'")
        readme_lines.append("tokenizer = AutoTokenizer.from_pretrained(model_name)")
        readme_lines.append("model = AutoModelForCausalLM.from_pretrained(model_name)")
        readme_lines.append("")
        readme_lines.append("prompt = 'Explain how to open a savings account in Malawi:'")
        readme_lines.append("inputs = tokenizer(prompt, return_tensors='pt')")
        readme_lines.append("outputs = model.generate(**inputs, max_length=200)")
        readme_lines.append("response = tokenizer.decode(outputs[0], skip_special_tokens=True)")
        readme_lines.append("print(response)")
        readme_lines.append("```")
        readme_lines.append("")
        readme_lines.append("## Ethical Considerations")
        readme_lines.append("")
        readme_lines.append("⚠️ **This model does not replace professional financial advisors**")
        readme_lines.append("⚠️ **Users should verify information with local financial institutions**")
        readme_lines.append("⚠️ **Financial decisions should be made with qualified professionals**")
        readme_lines.append("")
        readme_lines.append("*This model is intended for educational purposes only. Always consult with qualified financial professionals in Malawi before making financial decisions.*")
        
        with open("model_files/README.md", "w", encoding="utf-8") as f:
            f.write("\n".join(readme_lines))
        print("✅ README.md created")
        
        # 2. Create config.json (GPT-2 configuration)
        config_content = {
            "_name_or_path": "gpt2",
            "activation_function": "gelu_new",
            "architectures": ["GPT2LMHeadModel"],
            "attn_pdrop": 0.1,
            "bos_token_id": 50256,
            "embd_pdrop": 0.1,
            "eos_token_id": 50256,
            "initializer_range": 0.02,
            "layer_norm_epsilon": 1e-05,
            "model_type": "gpt2",
            "n_ctx": 1024,
            "n_embd": 768,
            "n_head": 12,
            "n_inner": None,
            "n_layer": 12,
            "n_positions": 1024,
            "reorder_and_upcast_attn": False,
            "resid_pdrop": 0.1,
            "scale_attn_by_inverse_layer_idx": False,
            "scale_attn_weights": True,
            "task_specific_params": {
                "text-generation": {
                    "do_sample": True,
                    "max_length": 512,  # Increased for longer questions
                    "temperature": 0.7
                }
            },
            "torch_dtype": "float32",
            "transformers_version": "4.35.0",
            "use_cache": True,
            "vocab_size": 50257
        }
        
        with open("model_files/config.json", "w", encoding="utf-8") as f:
            json.dump(config_content, f, indent=2)
        print("✅ config.json created")
        
        # 3. Create tokenizer_config.json (GPT-2 tokenizer)
        tokenizer_config = {
            "add_prefix_space": False,
            "bos_token": {
                "__type": "AddedToken",
                "content": "<|endoftext|>",
                "lstrip": False,
                "normalized": True,
                "rstrip": False,
                "single_word": False
            },
            "eos_token": {
                "__type": "AddedToken",
                "content": "<|endoftext|>",
                "lstrip": False,
                "normalized": True,
                "rstrip": False,
                "single_word": False
            },
            "model_max_length": 1024,
            "name_or_path": "gpt2",
            "pad_token": None,
            "special_tokens_map_file": None,
            "tokenizer_class": "GPT2Tokenizer",
            "unk_token": {
                "__type": "AddedToken",
                "content": "<|endoftext|>",
                "lstrip": False,
                "normalized": True,
                "rstrip": False,
                "single_word": False
            }
        }
        
        with open("model_files/tokenizer_config.json", "w", encoding="utf-8") as f:
            json.dump(tokenizer_config, f, indent=2)
        print("✅ tokenizer_config.json created")
        
        # 4. Create special_tokens_map.json
        special_tokens = {
            "bos_token": "<|endoftext|>",
            "eos_token": "<|endoftext|>",
            "unk_token": "<|endoftext|>"
        }
        
        with open("model_files/special_tokens_map.json", "w", encoding="utf-8") as f:
            json.dump(special_tokens, f, indent=2)
        print("✅ special_tokens_map.json created")
        
        # 5. Create generation_config.json
        generation_config = {
            "_from_model_config": True,
            "bos_token_id": 50256,
            "eos_token_id": 50256,
            "pad_token_id": 50256,
            "transformers_version": "4.35.0"
        }
        
        with open("model_files/generation_config.json", "w", encoding="utf-8") as f:
            json.dump(generation_config, f, indent=2)
        print("✅ generation_config.json created")
        
        # 6. Create requirements.txt
        requirements = """transformers>=4.35.0
torch>=1.9.0
huggingface_hub>=0.16.0
"""
        
        with open("model_files/requirements.txt", "w", encoding="utf-8") as f:
            f.write(requirements)
        print("✅ requirements.txt created")
        
        # 7. Create example.py with long and mixed questions
        example_script = '''# Malawi Financial Assistant - Usage Example
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

# Method 1: Using pipeline (simplest)
print("=== Using Pipeline ===")
financial_assistant = pipeline(
    "text-generation",
    model="Nellissa/Malawi-Financial-model",
    max_length=512,  # Increased for longer responses
    temperature=0.7,
    do_sample=True
)

# Test different types of questions
test_questions = [
    # Short questions
    "How to open a savings account in Malawi?",
    
    # Medium questions
    "What are the steps to apply for a small business loan in Malawi and what documents are needed?",
    
    # Long detailed questions
    "Can you explain the complete process of buying property in Malawi including land registration, legal requirements, typical costs involved, and common pitfalls to avoid for first-time home buyers?",
    
    # Mixed questions (multiple topics)
    "What are the best savings strategies for a family in Malawi considering both short-term needs like school fees and long-term goals like retirement, and how do mobile money services like Airtel Money and TNM Mpamba fit into this?",
    
    # Complex scenario-based questions
    "I'm a small farmer in rural Malawi with seasonal income. I want to save for my children's education, invest in better farming equipment, and have emergency funds for medical needs. What financial planning approach would you recommend considering the challenges of irregular income and limited bank access in rural areas?",
    
    # Bilingual/mixed language questions
    "What are the interest rates for microloans in Malawi and ndingosunga bwanji ndalama? (how to save money?)",
    
    # Comparative questions
    "Compare the benefits and drawbacks of using traditional banks versus mobile money services in Malawi for someone who earns around 200,000 MWK per month and lives in both urban and rural areas periodically."
]

print("Testing various question types...")
print("=" * 60)

for i, question in enumerate(test_questions, 1):
    print(f"\\n📝 Question {i}: {question[:100]}..." if len(question) > 100 else f"\\n📝 Question {i}: {question}")
    print("-" * 80)
    
    try:
        response = financial_assistant(question)
        print(f"💡 Response: {response[0]['generated_text']}")
        print("=" * 80)
    except Exception as e:
        print(f"❌ Error: {e}")

# Method 2: Using model directly (more control)
print("\\n=== Using Model Directly (Advanced) ===")
tokenizer = AutoTokenizer.from_pretrained("Nellissa/Malawi-Financial-model")
model = AutoModelForCausalLM.from_pretrained("Nellissa/Malawi-Financial-model")

# Example with longer context
complex_prompt = """As a young professional in Lilongwe earning 500,000 MWK monthly, I need advice on:
1. Creating a sustainable budget that covers rent, utilities, transportation, and food
2. Saving strategies for both short-term goals (vacation) and long-term goals (house down payment)
3. Investment options available in Malawi with moderate risk
4. How to build an emergency fund while still having money for social activities

Please provide detailed guidance on these aspects:"""

print("🤔 Complex multi-part question:")
print(complex_prompt)
print("-" * 80)

inputs = tokenizer(complex_prompt, return_tensors="pt", max_length=1024, truncation=True)
outputs = model.generate(
    **inputs,
    max_length=600,  # Longer for complex questions
    temperature=0.7,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id,
    no_repeat_ngram_size=3,
    early_stopping=True
)

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"💡 Detailed Response: {response}")
'''
        
        with open("model_files/example.py", "w", encoding="utf-8") as f:
            f.write(example_script)
        print("✅ example.py created with long and mixed questions")
        
        print("\n📁 All files created in 'model_files' directory")
        return True
        
    except Exception as e:
        print(f"❌ Error creating files: {e}")
        return False

def upload_all_files():
    """Step 2: Upload all files to Hugging Face Hub"""
    print("\n📤 STEP 2: UPLOADING FILES TO HUGGING FACE")
    print("=" * 50)
    
    try:
        # Login
        print("🔐 Logging in...")
        login(token=HF_TOKEN)
        api = HfApi()
        
        # Create repository
        print("🔄 Creating repository...")
        create_repo(
            repo_id=REPO_ID,
            repo_type="model",
            token=HF_TOKEN,
            exist_ok=True
        )
        print("✅ Repository created")
        
        # Upload files
        files_to_upload = [
            "README.md",
            "config.json", 
            "tokenizer_config.json",
            "special_tokens_map.json",
            "generation_config.json",
            "requirements.txt",
            "example.py"
        ]
        
        for filename in files_to_upload:
            file_path = f"model_files/{filename}"
            if os.path.exists(file_path):
                api.upload_file(
                    path_or_fileobj=file_path,
                    path_in_repo=filename,
                    repo_id=REPO_ID,
                    repo_type="model",
                    token=HF_TOKEN
                )
                print(f"✅ {filename} uploaded")
            else:
                print(f"⚠️  {filename} not found")
        
        print("\n🎉 ALL FILES UPLOADED SUCCESSFULLY!")
        print(f"📖 View your model: https://huggingface.co/{REPO_ID}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return True

if __name__ == "__main__":
    print("🚀 MALAWI FINANCIAL ASSISTANT - COMPLETE SETUP")
    print("=" * 60)
    
    # Step 1: Create files
    if create_all_files():
        # Step 2: Upload files
        upload_all_files()
    
    print("\n" + "=" * 60)
    print("✅ SETUP COMPLETED!")
    print(f"🌐 Visit: https://huggingface.co/{REPO_ID}")
    print("\n📋 Next steps:")
    print("1. Upload your trained model weights (pytorch_model.bin or .safetensors)")
    print("2. Upload vocab.json and merges.txt from GPT-2")
    print("3. Test your model using the example.py script")