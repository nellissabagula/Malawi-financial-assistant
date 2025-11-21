#!/usr/bin/env python3
# production_assistant.py
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline
import torch
import os
import re

app = Flask(__name__)
CORS(app)

class ProductionFinancialAssistant:
    def __init__(self):
        print("🚀 Loading Production Malawi Financial Assistant...")
        self.model_loaded = False
        self.knowledge_base = self._build_knowledge_base()
        self.greetings = self._build_greetings()
        
        # Try to load fine-tuned model
        model_path = "./malawi-financial-working"
        if os.path.exists(model_path):
            try:
                self.generator = pipeline(
                    "text-generation",
                    model=model_path,
                    max_length=400,
                    temperature=0.7,
                    do_sample=True
                )
                self.model_loaded = True
                print("✅ Fine-tuned model loaded successfully!")
            except Exception as e:
                print(f"❌ Model loading failed: {e}")
                print("🔄 Using knowledge base only")
        else:
            print("🔄 Model not found, using knowledge base only")
    
    def _build_greetings(self):
        return {
            "en": {
                "hi": "Hello! I'm your Malawi Financial Assistant 💰 How can I help you with savings, loans, mobile money, or any financial questions today?",
                "hello": "Hello! Ready to discuss financial opportunities in Malawi?",
                "hey": "Hey there! Need financial advice for Malawi?",
                "thanks": "You're welcome! Feel free to ask more questions.",
            },
            "ny": {
                "moni": "Moni! Ndine Malawi Financial Assistant 💰 Ndingakuthandizirani bwanji pa kusunga, ngongole, ndalama zam'manja lero?",
                "zikomo": "Wachisoni! Nthawi zonse funsani mafunso ena.",
            }
        }
    
    def _build_knowledge_base(self):
        return {
            "en": {
                "bank_account": "To open a bank account in Malawi: Visit any bank branch with National ID, proof of address, passport photos, and K5,000 minimum deposit. Major banks: National Bank, Standard Bank, NBS Bank. Process takes 20-30 minutes.",
                "savings": "Best savings in Malawi: Mobile money (Airtel/TNM), bank accounts (5-8% interest), SACCOs (8-12%), village banking. Start with K1,000 weekly. Save before spending!",
                "mobile_money": "Mobile money: Register with Airtel Money or TNM Mpamba at agents with National ID. Send/receive money, pay bills, buy airtime. Daily limit: K50,000. Fees: K30 per K1,000.",
                "business_loan": "Business loans: Need business plan, bank statements, collateral. Lenders: MRFC, NECORD, PRIDE Malawi, banks. Amounts: K50,000-K5,000,000. Interest: 18-30%.",
                "family_budget": "Family budget K150,000: Food K75,000, Rent K30,000, School K22,500, Transport K15,000, Savings K7,500. Buy local, use public transport, save first.",
                "investment": "Safe investments: Bank fixed deposits (8-12%), Treasury bills (12-15%), SACCO shares (8-15%), small business. Start with K10,000.",
                "general": "I can help with: bank accounts, savings, loans, mobile money, budgeting in Malawi. Ask me specific questions!"
            },
            "ny": {
                "bank_account": "Kutsegula akaunti ya banki: Pitani ku banki ndi Chiphaso, umboni wa adilesi, zithunzi, K5,000. Mabanki: National Bank, Standard Bank, NBS Bank. Nthawi: mphindi 20-30.",
                "savings": "Kusunga ku Malawi: Ndalama zam'manja (Airtel/TNM), maakaunti a banki (5-8%), SACCOs (8-12%), banki ya mudzi. Yambani ndi K1,000 pa sabata.",
                "mobile_money": "Ndalama zam'manja: Lembetsani ku Airtel Money kapena TNM Mpamba ndi Chiphaso. Tumizani/pezeni ndalama, lipirani mabill. Malire: K50,000 pa tsiku. Ndalama: K30 pa K1,000.",
                "business_loan": "Ngongole ya bizinesi: Funika plan ya bizinesi, ma statement, chowoloka. Ogulitsa: MRFC, NECORD, PRIDE Malawi, mabanki. Ndalama: K50,000-K5,000,000. Ngongole: 18-30%.",
                "family_budget": "Budget ya banja K150,000: Chakudya K75,000, Kukhalako K30,000, Mapunziro K22,500, Mayendedwe K15,000, Kusunga K7,500. Gulani kumadera, gwiritsani ntchito magalimoto a boma.",
                "investment": "Zogulira zotetezeka: Ndalama za banki (8-12%), Ma Treasury bill (12-15%), Ma share a SACCO (8-15%), bizinesi yaching'ono. Yambani ndi K10,000.",
                "general": "Ndingathandize pa: maakaunti a banki, kusunga, ngongole, ndalama zam'manja, budget ku Malawi. Funsani mafunso!"
            }
        }
    
    def check_greeting(self, message, language):
        message_lower = message.lower().strip()
        greetings = self.greetings.get(language, {})
        for key, response in greetings.items():
            if key in message_lower:
                return response
        return None
    
    def detect_language(self, text):
        text_lower = text.lower()
        chichewa_words = ["kodi", "bwanji", "ndalama", "ngongole", "sunga", "moni", "zikomo"]
        if any(word in text_lower for word in chichewa_words):
            return "ny"
        return "en"
    
    def detect_intent(self, text, language):
        text_lower = text.lower()
        intents = {
            "bank_account": ["bank account", "open account", "akaunti", "banki", "tsegule"],
            "savings": ["save", "saving", "savings", "sunga", "kusunga"],
            "mobile_money": ["mobile money", "airtel", "mpamba", "ndalama zam'manja"],
            "business_loan": ["loan", "business loan", "ngongole", "bizinesi"],
            "family_budget": ["family", "budget", "household", "banja", "150,000"],
            "investment": ["invest", "investment", "gulira", "zogulira"],
        }
        
        for intent, keywords in intents.items():
            if any(keyword in text_lower for keyword in keywords):
                return intent
        return "general"
    
    def generate_response(self, user_input, selected_language=None):
        # Detect language
        language = selected_language if selected_language in ["en", "ny"] else self.detect_language(user_input)
        
        # Check greetings
        greeting = self.check_greeting(user_input, language)
        if greeting:
            return greeting, language
        
        # Try model first for complex questions
        if self.model_loaded and self._is_complex_question(user_input):
            try:
                model_response = self._generate_with_model(user_input, language)
                if self._is_good_response(model_response):
                    return model_response, language
            except Exception as e:
                print(f"❌ Model generation failed: {e}")
        
        # Use knowledge base
        intent = self.detect_intent(user_input, language)
        response = self.knowledge_base[language][intent]
        
        return response, language
    
    def _generate_with_model(self, user_input, language):
        if language == "ny":
            prompt = f"Perekani malangizo a ndalama ku Malawi: {user_input}"
        else:
            prompt = f"Provide financial advice for Malawi: {user_input}"
        
        response = self.generator(prompt, max_new_tokens=200)[0]['generated_text']
        answer = response.replace(prompt, "").strip()
        
        # Clean response
        answer = re.sub(r'\b1-800-\d+-\d+\b', '', answer)
        answer = re.sub(r'www\..*?\.com', '', answer)
        
        return answer
    
    def _is_complex_question(self, text):
        # Questions with multiple aspects are complex
        complexity_indicators = ["and", "also", "both", "multiple", "several", "komanso", "ndi", "pamwamba"]
        return any(indicator in text.lower() for indicator in complexity_indicators)
    
    def _is_good_response(self, response):
        # Check if response is reasonable
        if not response or len(response) < 20:
            return False
        if "Malawi ndi Malawi" in response:  # Common repetition pattern
            return False
        return True

# Initialize assistant
assistant = ProductionFinancialAssistant()

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        selected_language = data.get('language', 'auto')
        
        if not user_message:
            return jsonify({'error': 'No message provided'}), 400
        
        print(f"💬 Received: {user_message}")
        
        response, language = assistant.generate_response(user_message, selected_language)
        
        return jsonify({
            'response': response,
            'language': language,
            'model_used': assistant.model_loaded
        })
        
    except Exception as e:
        return jsonify({
            'response': "I can help with financial questions about Malawi. Please ask about banking, savings, loans, or mobile money.",
            'language': 'en'
        })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🇲🇼 MALAWI FINANCIAL ASSISTANT - PRODUCTION")
    print("="*60)
    print(f"🤖 Model: {'LOADED' if assistant.model_loaded else 'KNOWLEDGE BASE'}")
    print("🌍 Languages: English & Chichewa")
    print("💰 Topics: Banking, Savings, Loans, Mobile Money")
    print("🚀 http://localhost:5000")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)