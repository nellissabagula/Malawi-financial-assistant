# enhance_training_data.py
import json

def enhance_financial_dataset():
    with open('data/malawi_financial_dataset.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    enhanced_data = []
    
    # Enhanced Q&A pairs with better, more specific answers
    enhanced_qa = [
        {
            "english_question": "How can I save money?",
            "english_answer": "You can save money by: 1) Setting a monthly budget, 2) Opening a savings account at banks like National Bank of Malawi or FDH Bank, 3) Using mobile money services like Airtel Money or TNM Mpamba to set aside small amounts daily, 4) Joining a village savings group (VSLA), 5) Reducing unnecessary expenses like eating out frequently.",
            "chichewa_question": "Ndingasunge bwanji ndalama?",
            "chichewa_answer": "Mungasunge ndalama mwa: 1) Kukhaziksa badget ya mwezi, 2) Kutsegula akaunti yosungira ndalama m'mabanki monga National Bank of Malawi kapena FDH Bank, 3) Kugwiritsa ntchito ndalama zam'manja monga Airtel Money kapena TNM Mpamba kusunga ndalama zachingono tsiku lililonse, 4) Kujoinira gulu losunga ndalama m'mudzi (VSLA), 5) Kuchepetsa zogula zosafunikira monga kudya kunja kanthawi zonse."
        },
        {
            "english_question": "Where can I save money?",
            "english_answer": "In Malawi, you can save money at: 1) Commercial banks (National Bank, Standard Bank, FDH Bank), 2) Microfinance institutions (Opportunity Bank, MyBucks), 3) Mobile money accounts (Airtel Money, TNM Mpamba), 4) SACCOs (Savings and Credit Cooperatives), 5) Village Savings and Loan Associations (VSLAs).",
            "chichewa_question": "Ndingasunge ndalama kuti?",
            "chichewa_answer": "Ku Malawi, mungasunge ndalama: 1) M'mabanki akuluakulu (National Bank, Standard Bank, FDH Bank), 2) M'makampani a microfinance (Opportunity Bank, MyBucks), 3) Mu akaunti za ndalama zam'manja (Airtel Money, TNM Mpamba), 4) Mu maSACCO (Magulu osunga ndalama), 5) Mu magulu osunga ndalama m'midzi (VSLAs)."
        },
        {
            "english_question": "What is mobile money?",
            "english_answer": "Mobile money is a digital payment service that allows you to store, send, and receive money using your mobile phone. In Malawi, popular services include Airtel Money and TNM Mpamba. You can use it to pay bills, buy airtime, transfer money to others, and save small amounts.",
            "chichewa_question": "Ndalama zam'manja ndi chiyani?",
            "chichewa_answer": "Ndalama zam'manja ndi ntchito yolipirira dijitali yomwe imakulolani kusunga, kutumiza, ndi kulandira ndalama pogwiritsa ntchito foni yam'manja. Ku Malawi, ntchito zotchuka zimatenga Airtel Money ndi TNM Mpamba. Mungagwiritse ntchito kulipira ma bill, kugula airtime, kutumiza ndalama kwa eni, ndi kusunga ndalama zaching'ono."
        }
    ]
    
    # Add enhanced Q&A to your existing data
    enhanced_data.extend(enhanced_qa)
    
    # Save enhanced dataset
    with open('data/malawi_financial_dataset_enhanced.json', 'w', encoding='utf-8') as f:
        json.dump(enhanced_data, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Enhanced dataset created with {len(enhanced_data)} Q&A pairs")

if __name__ == "__main__":
    enhance_financial_dataset()