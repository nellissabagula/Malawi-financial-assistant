#!/usr/bin/env python3
"""
Malawi Financial Assistant - Enhanced with Fine-tuned GPT-2 Fallback & Friendly Greetings
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import json
import os
from difflib import SequenceMatcher

# Import Hugging Face utilities for model inference
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

app = Flask(__name__)
CORS(app)

class SimpleFinancialAssistant:
    def __init__(self):
        print("🚀 Starting Malawi Financial Assistant...")
        self.qa_data = self.load_qa_data()
        print(f"✅ Loaded {len(self.qa_data)} QA pairs")

        # Load fine-tuned model for fallback generation
        self.use_fallback_model = False
        self.model = None
        self.tokenizer = None
        self.load_fallback_model()

    def load_fallback_model(self):
        model_path = "./malawi-financial-finetuned-improved"
        if os.path.exists(model_path):
            try:
                print("🧠 Loading fine-tuned GPT-2 model...")
                self.tokenizer = GPT2Tokenizer.from_pretrained(model_path)
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                self.model = GPT2LMHeadModel.from_pretrained(model_path)
                self.model.eval()
                self.use_fallback_model = True
                print("✅ Fine-tuned model loaded successfully.")
            except Exception as e:
                print(f"⚠️  Failed to load fine-tuned model: {e}")
        else:
            print("⚠️  Fine-tuned model not found at ./malawi-financial-finetuned-improved")

    def load_qa_data(self):
        """Load and combine all QA data"""
        qa_pairs = []

        default_pairs = [
            {
                "question": "How to open a bank account?",
                "answer": "To open a bank account in Malawi, you need: 1) Valid ID (passport/driver's license/national ID), 2) Proof of address, 3) Initial deposit, 4) Passport photos. Visit banks like National Bank of Malawi, Standard Bank, or FDH Bank.",
                "language": "en"
            },
            {
                "question": "What is mobile money?",
                "answer": "Mobile money services like Airtel Money and TNM Mpamba allow you to send/receive money, pay bills, buy airtime, and withdraw cash at agents. Register with your ID at any authorized agent.",
                "language": "en"
            },
            {
                "question": "Kodi ndingatsegule bwanji akaunti ya banki?",
                "answer": "Kuti mutsegule akaunti ya banki ku Malawi, mufunika: 1) Chitupa chovomerezeka, 2) Umboni wa malo, 3) Ndalama zoyambira, 4) Zithunzi zapasipoti. Pitani ku mabanki monga National Bank of Malawi, Standard Bank, kapena FDH Bank.",
                "language": "ny"
            },
            # Optional: explicit greeting pairs (handled dynamically anyway)
            {
                "question": "Hi",
                "answer": "Hello! How can I help you with banking, mobile money, savings, or loans today? 💰",
                "language": "en"
            },
            {
                "question": "Hello",
                "answer": "Hello! How can I help you with banking, mobile money, savings, or loans today? 💰",
                "language": "en"
            },
            {
                "question": "Moni",
                "answer": "Mwadziwana! Ndingakuthandize bwanji pa ndalama, akaunti, ngongole, kapena kusunga ndalama? 💰",
                "language": "ny"
            },
            {
                "question": "Mwadziwana",
                "answer": "Mwadziwana! Ndingakuthandize bwanji pa ndalama, akaunti, ngongole, kapena kusunga ndalama? 💰",
                "language": "ny"
            }
        ]
        qa_pairs.extend(default_pairs)

        json_files = [
            'data/chich_qa_pairs.json',
            'data/eng_qa_pairs.json',
            'data/enhanced_qa_pairs.json'
        ]

        for file_path in json_files:
            try:
                if os.path.exists(file_path):
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        for item in data:
                            if isinstance(item, dict):
                                question = item.get('question') or item.get('chichewa_question') or item.get('english_question')
                                answer = item.get('answer') or item.get('chichewa_answer') or item.get('english_answer')
                                if question and answer:
                                    qa_pairs.append({
                                        'question': str(question).strip(),
                                        'answer': str(answer).strip(),
                                        'language': item.get('language', 'en')
                                    })
                            elif isinstance(item, list) and len(item) >= 2:
                                qa_pairs.append({
                                    'question': str(item[0]).strip(),
                                    'answer': str(item[1]).strip(),
                                    'language': 'en'
                                })
                    print(f"✅ Loaded data from {file_path}")
            except Exception as e:
                print(f"⚠️  Could not load {file_path}: {e}")

        return qa_pairs

    def generate_with_model(self, prompt, max_length=128):
        if not self.use_fallback_model or self.model is None:
            return "I'm sorry, I couldn't find specific information on that. Please consult a bank representative or financial advisor in Malawi."

        try:
            # Prepare input in the format your model expects
            input_text = f"Question: {prompt}\nAnswer:"
            inputs = self.tokenizer(
                input_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            )

            with torch.no_grad():
                outputs = self.model.generate(
                    inputs.input_ids,
                    max_length=max_length,
                    num_return_sequences=1,
                    pad_token_id=self.tokenizer.eos_token_id,
                    do_sample=True,
                    top_p=0.9,
                    temperature=0.7,
                    repetition_penalty=1.2
                )

            generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            if "Answer:" in generated:
                answer = generated.split("Answer:", 1)[1].strip()
            else:
                answer = generated.strip()

            answer = answer.split("\n")[0].strip()
            return answer if answer else "I'm not sure. Please contact your local bank for assistance."
        except Exception as e:
            print(f"⚠️ Model generation error: {e}")
            return "I'm sorry, I couldn't generate a response at this time."

    def find_best_answer(self, question):
        """Handle greetings first, then regular QA lookup, then model fallback."""
        if not question or not question.strip():
            return "Hello! How can I help you with your finances today? "

        question_lower = question.lower().strip()

        # === GREETING DETECTION ===
        english_greetings = {'hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening', 'how are you', 'howdy'}
        chichewa_greetings = {'moni', 'mwadziwana', 'uli bwanji', 'uli', 'uli ndi', 'muli bwanji', 'mwaswera bwanji', 'uli?', 'bwanji'}

        is_english_greeting = any(greet in question_lower for greet in english_greetings)
        is_chichewa_greeting = any(greet in question_lower for greet in chichewa_greetings)

        if is_english_greeting or is_chichewa_greeting:
            if is_chichewa_greeting:
                return "Mwadziwana! Ndingakuthandize bwanji pa ndalama, akaunti, ngongole, kapena kusunga ndalama? "
            else:
                return "Hello! How can I help you with banking, mobile money, savings, or loans today? "

        # === REGULAR QA MATCHING ===
        best_match = None
        best_score = 0

        for qa in self.qa_data:
            db_question = qa['question'].lower().strip()
            if question_lower == db_question:
                return qa['answer']
            elif question_lower in db_question or db_question in question_lower:
                score = 0.8
                if score > best_score:
                    best_score = score
                    best_match = qa['answer']
            else:
                score = SequenceMatcher(None, question_lower, db_question).ratio()
                if score > best_score and score > 0.6:
                    best_score = score
                    best_match = qa['answer']

        if best_match:
            print(f"✅ Found match (score: {best_score:.2f})")
            return best_match

        # === FALLBACK TO MODEL ===
        print("🔍 No high-confidence match. Generating with fine-tuned model...")
        return self.generate_with_model(question)

# Initialize assistant
assistant = SimpleFinancialAssistant()

@app.route('/')
def serve_index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('.', path)

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'Invalid JSON'}), 400

        user_message = data.get('message', '').strip()

        if not user_message:
            return jsonify({'error': 'No message provided'}), 400

        print(f"💬 User: {user_message}")
        response = assistant.find_best_answer(user_message)

        return jsonify({
            'response': response
            # Note: We omit 'language' since frontend handles UI language separately
        })

    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({
            'response': "I'm sorry, I couldn't process your request. Please try again or visit your nearest bank branch for assistance."
        }), 500

@app.route('/api/health')
def health_check():
    return jsonify({
        'status': 'healthy',
        'qa_pairs_loaded': len(assistant.qa_data),
        'model_available': assistant.use_fallback_model,
        'version': 'Enhanced AI Assistant (JSON + GPT-2)'
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🇲🇼 MALAWI FINANCIAL ASSISTANT (ENHANCED)")
    print("✅ Friendly greetings • Bilingual support")
    print("✅ Prioritizes verified QA pairs")
    print("🧠 Falls back to fine-tuned GPT-2 when needed")
    print("🌐 http://localhost:5000")
    print("="*60)
    app.run(debug=True, host='0.0.0.0', port=5000)