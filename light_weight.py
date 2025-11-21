# lightweight_assistant.py - WORKS ON ANY COMPUTER
from transformers import pipeline
import time

def print_welcome():
    """Display welcome message"""
    print("=" * 60)
    print("🎓 MALAWI FINANCIAL LITERACY ASSISTANT")
    print("=" * 60)
    print("🇬🇧 Ask in English or 🇲🇼 Chichewa")
    print("💡 Examples: savings, loans, mobile money, banking")
    print("Type 'quit' to exit")
    print("=" * 60)

def detect_language(text):
    """Simple language detection"""
    chichewa_words = ['ndi', 'kuti', 'bwanji', 'zikomo', 'ndalama', 'kusunga', 'banki', 'akaunti', 'malipiro']
    text_lower = text.lower()
    
    chichewa_count = sum(1 for word in chichewa_words if word in text_lower)
    return 'chichewa' if chichewa_count > 1 else 'english'

def get_predefined_responses(question, language):
    """Use predefined responses for common questions"""
    question_lower = question.lower()
    
    # Financial knowledge base
    responses = {
        'savings': {
            'english': """**SAVING MONEY IN MALAWI:**

1. **Bank Savings Accounts** (5-10% interest per year)
   - National Bank of Malawi, Standard Bank, FDH Bank
   - Start with MKW 5,000

2. **Mobile Money Savings**
   - Airtel Money, TNM Mpamba
   - Save small amounts daily/weekly

3. **Village Savings Groups** (VSLA)
   - Community-based savings
   - Good for rural areas

4. **Fixed Deposit Accounts**
   - Higher interest rates
   - Lock money for 3-12 months""",
            
            'chichewa': """**KUSUNGA NDALAMA KU MALAWI:**

1. **Maakaunti Osungira M'Mabanki** (malipiro 5-10% pa chaka)
   - National Bank of Malawi, Standard Bank, FDH Bank
   - Yambani ndi MKW 5,000

2. **Kusunga Ndalama M'Manja**
   - Airtel Money, TNM Mpamba
   - Sungani ndalama zaching'ono tsiku lililonse/sabata

3. **Magulu Osungira M'Midzi** (VSLA)
   - Kusunga m'banja
   - Zabwino kwambiri m'midzi

4. **Maakaunti Oti Ndalama Zikale**
   - Malipiro apamwamba
   - Gwiritsani ntchito ndalama kwa miyezi 3-12"""
        },
        
        'loans': {
            'english': """**GETTING LOANS IN MALAWI:**

1. **Bank Loans** (15-25% interest)
   - Need: ID, proof of income, bank statements
   - Amounts: MKW 50,000 to 5 million

2. **Mobile Money Loans**
   - Airtel Money, Mpamba loans
   - Small amounts, quick access

3. **SACCOs** (Savings and Credit Cooperatives)
   - Lower interest rates
   - For members only

4. **Microfinance Institutions**
   - Smaller loans for businesses
   - Less paperwork required""",
            
            'chichewa': """**KUPEMPHERA MALIPIRO KU MALAWI:**

1. **Malipiro A Mabanki** (malipiro 15-25%)
   - Zofunika: Chiphaso, chizindikiro cha mapeto, ma statement a banki
   - Ndalama: MKW 50,000 mpaka 5 miliyoni

2. **Malipiro A Ndalama M'Manja**
   - Malipiro a Airtel Money, Mpamba
   - Ndalama zazing'ono, kupereka msanga

3. **SACCOs** (Magulu Osungira Ndi Kupereka Malipiro)
   - Malipiro otsika
   - Kwa mamembala okha

4. **Makampani Opereka Malipiro Ang'onoang'ono**
   - Malipiro ang'onoang'ono a bizinesi
   - Mapepala ochepa"""
        },
        
        'mobile_money': {
            'english': """**MOBILE MONEY IN MALAWI:**

1. **Airtel Money**
   - Send/receive money
   - Pay bills
   - Buy airtime
   - Save money

2. **TNM Mpamba**
   - Same services as Airtel Money
   - Widely available

3. **Benefits:**
   - No bank account needed
   - Works even without internet
   - Available in rural areas
   - 24/7 service""",
            
            'chichewa': """**NDALAMA M'MANJA KU MALAWI:**

1. **Airtel Money**
   - Tumizani/landirani ndalama
   - Lipirani mabill
   - Gulani airtime
   - Sungani ndalama

2. **TNM Mpamba**
   - Ntchito zofanana ndi Airtel Money
   - Zopezeka m'malo ambiri

3. **Zabwino:**
   - Simukufuna akaunti ya banki
   - Imagwira ntchito popanda intaneti
   - Zopezeka m'midzi
   - Ntchito 24/7"""
        },
        
        'banking': {
            'english': """**BANKING IN MALAWI:**

1. **Opening an Account:**
   - National ID required
   - Proof of address
   - Small opening deposit (MKW 2,000-5,000)

2. **Types of Accounts:**
   - Savings accounts (earn interest)
   - Current accounts (for business)
   - Fixed deposit accounts (higher interest)

3. **Major Banks:**
   - National Bank of Malawi
   - Standard Bank Malawi
   - FDH Bank
   - NBS Bank""",
            
            'chichewa': """**KUGWIRITSA NTCHITO MABANKI KU MALAWI:**

1. **Kutsegula Akaunti:**
   - Chiphaso chofunika
   - Chizindikiro cha malo
   - Deposit yoyambira yaching'ono (MKW 2,000-5,000)

2. **Mitundu Ya Maakaunti:**
   - Maakaunti osungira (amalipira malipiro)
   - Maakaunti azachitidwe (za bizinesi)
   - Maakaunti oti ndalama zikale (malipiro apamwamba)

3. **Mabanki Akulu:**
   - National Bank of Malawi
   - Standard Bank Malawi
   - FDH Bank
   - NBS Bank"""
        }
    }
    
    # Detect question category
    if any(word in question_lower for word in ['save', 'saving', 'kusunga', 'ndalama']):
        category = 'savings'
    elif any(word in question_lower for word in ['loan', 'borrow', 'malipiro', 'kupempha']):
        category = 'loans'
    elif any(word in question_lower for word in ['mobile money', 'airtel', 'mpamba', 'm\'manja']):
        category = 'mobile_money'
    elif any(word in question_lower for word in ['bank', 'account', 'banki', 'akaunti']):
        category = 'banking'
    else:
        return None
    
    return responses[category][language]

def load_simple_model():
    """Load a very small model that works on any computer"""
    print("🔄 Loading Lightweight Financial Assistant...")
    print("💡 Using fast, small model...")
    
    try:
        # Use a very small model that works everywhere
        chat_ai = pipeline(
            "text-generation",
            model="microsoft/DialoGPT-small",  # Very small model
            torch_dtype="auto",
            device=-1  # Use CPU instead of GPU
        )
        print("✅ Assistant loaded successfully!")
        return chat_ai
    except Exception as e:
        print(f"❌ Error: {e}")
        print("🔧 Using built-in knowledge base instead...")
        return None

def generate_response(question, language, ai_model=None):
    """Generate response using AI or predefined knowledge"""
    
    # First try predefined responses
    predefined = get_predefined_responses(question, language)
    if predefined:
        return predefined
    
    # If no predefined response and AI is available, use it
    if ai_model:
        try:
            if language == 'chichewa':
                prompt = f"Provide financial advice for Malawi in Chichewa and English: {question}"
            else:
                prompt = f"Provide financial advice for Malawi in English and Chichewa: {question}"
            
            response = ai_model(
                prompt,
                max_length=200,
                temperature=0.7,
                do_sample=True
            )[0]['generated_text']
            
            return response
        except:
            return "I understand your question but need more specific financial knowledge. Try asking about savings, loans, mobile money, or banking."
    
    # Fallback response
    return """I can help you with financial topics like:
• Saving money in Malawi
• Getting loans
• Mobile money services  
• Banking information

Please ask a specific financial question in English or Chichewa."""

def main():
    """Main function to run the financial assistant"""
    print_welcome()
    
    # Load the simple model
    financial_ai = load_simple_model()
    
    print("\n🎉 Ready! Ask your financial questions...")
    print("💡 Try: 'How to save money?' or 'Ndingasunge ndalama bwanji?'")
    
    # Main chat loop
    while True:
        try:
            print("\n" + "─" * 40)
            user_input = input("💬 You: ").strip()
            
            # Check for exit commands
            if user_input.lower() in ['quit', 'exit', 'bye', 'stop', 'pitani']:
                print("🇬🇧 Thank you for using Malawi Financial Assistant!")
                print("🇲🇼 Zikomo kwambiri!")
                break
                
            if user_input.lower() in ['help', 'menu', 'thandizo']:
                print_welcome()
                continue
                
            if not user_input:
                print("⚠️ Please enter a question.")
                continue
            
            # Process the question
            language = detect_language(user_input)
            lang_display = "🇲🇼 Chichewa" if language == 'chichewa' else "🇬🇧 English"
            print(f"🔍 Detected: {lang_display}")
            print("💭 Thinking...")
            
            # Small delay for better user experience
            time.sleep(1)
            
            # Generate response
            response = generate_response(user_input, language, financial_ai)
            
            # Display the response
            print(f"\n🤖 Financial Assistant:")
            print("─" * 40)
            print(response)
            
        except KeyboardInterrupt:
            print("\n\n🛑 Program stopped by user.")
            print("🇲🇼 Zikomo! Till next time!")
            break
        except Exception as e:
            print(f"\n❌ Sorry, there was an error: {e}")
            print("💡 Please try asking your question again.")

if __name__ == "__main__":
    main()