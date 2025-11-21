# create_comprehensive_dataset.py
import json

def create_comprehensive_dataset():
    """Create a comprehensive Malawi financial dataset"""
    
    comprehensive_data = [
        # Banking Questions
        {
            "english_question": "How to open a bank account in Malawi?",
            "english_answer": "To open a bank account in Malawi, you need: 1) Valid identification (passport, driver's license, or national ID), 2) Proof of address (utility bill or rental agreement), 3) Initial deposit amount (varies by bank), 4) Recent passport-sized photos. Visit any bank like National Bank of Malawi, Standard Bank, or FDH Bank with these documents. The process usually takes 30-60 minutes.",
            "chichewa_question": "Kuti mutsegule akaunti ya banki ku Malawi?",
            "chichewa_answer": "Kuti mutsegule akaunti ya banki ku Malawi, mufunika: 1) Chitupa chovomerezeka (pasipoti, laisansi ya woyendetsa galimoto, kapena chiphaso cha dziko), 2) Umboni wa malo omwe mukhalapo (bill ya magetsi kapena mgwirizano wokwerenta), 3) Ndalama zoyambira (zimasiyana malinga ndi banki), 4) Zithunzi zapasipoti zaposachedwa. Pitani ku banki iliyonse monga National Bank of Malawi, Standard Bank, kapena FDH Bank ndi zolemba izi. Njira imatenga mphindi 30-60."
        },
        {
            "english_question": "What documents do I need to open a bank account?",
            "english_answer": "You typically need: 1) Valid photo ID (passport, driver's license, or national ID), 2) Proof of residence (recent utility bill or rental agreement), 3) Tax PIN number, 4) Two recent passport photos, 5) Initial deposit cash. Some banks may require additional documents like employment confirmation.",
            "chichewa_question": "Zolemba ziti zimafunika kutsegula akaunti ya banki?",
            "chichewa_answer": "Mumafunika: 1) Chitupa chovomerezeka chophatikizira chithunzi (pasipoti, laisansi ya woyendetsa galimoto, kapena chiphaso), 2) Umboni wa kukhala (bill ya magetsi yaposachedwa kapena mgwirizano wokwerenta), 3) Nambala ya PIN ya msonkho, 4) Zithunzi ziwiri zapasipoti zaposachedwa, 5) Ndalama zoyambira. Mabanki ena angafune zolemba zowonjezera monga umboni wa ntchito."
        },
        
        # Mobile Money Questions
        {
            "english_question": "What is mobile money?",
            "english_answer": "Mobile money is a digital payment service that allows you to store, send, and receive money using your mobile phone. In Malawi, popular services include Airtel Money and TNM Mpamba. You can use it to pay bills, buy airtime, transfer money to others, save small amounts, and pay for goods and services at registered merchants.",
            "chichewa_question": "Ndalama zam'manja ndi chiyani?",
            "chichewa_answer": "Ndalama zam'manja ndi ntchito yolipirira dijitali yomwe imakulolani kusunga, kutumiza, ndi kulandira ndalama pogwiritsa ntchito foni yam'manja. Ku Malawi, ntchito zotchuka zimatenga Airtel Money ndi TNM Mpamba. Mungagwiritse ntchito kulipira ma bill, kugula airtime, kutumiza ndalama kwa eni, kusunga ndalama zaching'ono, ndi kulipira zogulitsa ndi ntchito kwa ogulitsa olembetsedwa."
        },
        {
            "english_question": "How does mobile money work?",
            "english_answer": "Mobile money works by: 1) Registering with a mobile network provider (Airtel or TNM), 2) Creating a mobile money account linked to your phone number, 3) Depositing money at authorized agents (like shops or banks), 4) Using USSD codes or mobile app to send money, pay bills, or buy airtime, 5) Withdrawing cash at agents when needed. It's secure and convenient for everyday transactions.",
            "chichewa_question": "Ndalama zam'manja zimagwira ntchito bwanji?",
            "chichewa_answer": "Ndalama zam'manja zimagwira ntchito mwa: 1) Kulembetsa ndi kampani yamafoni (Airtel kapena TNM), 2) Kupanga akaunti ya ndalama zam'manja yolumikizidwa ndi nambala yanu yafoni, 3) Kusiya ndalama kwa ogwira ntchito olembetsedwa (monga masitolo kapena mabanki), 4) Kugwiritsa ntchito ma USSD code kapena pulogalamu yafoni kutumiza ndalama, kulipira ma bill, kapena kugula airtime, 5) Kutulutsa ndalama kwa ogwira ntchito mukafuna. Ndiyotetezeka ndi yabwinodi pazochita tsiku ndi tsiku."
        },
        
        # Saving Money Questions
        {
            "english_question": "How can I save money in Malawi?",
            "english_answer": "You can save money in Malawi by: 1) Opening a savings account at commercial banks, 2) Using mobile money savings features (Airtel Money or TNM Mpamba), 3) Joining SACCOs (Savings and Credit Cooperatives), 4) Participating in village savings groups (VSLAs), 5) Investing in microfinance institutions, 6) Setting up automatic transfers from your salary account to savings.",
            "chichewa_question": "Ndingasunge bwanji ndalama ku Malawi?",
            "chichewa_answer": "Mungasunge ndalama ku Malawi mwa: 1) Kutsegula akaunti yosungira ndalama m'mabanki akuluakulu, 2) Kugwiritsa ntchito makina osunga ndalama zam'manja (Airtel Money kapena TNM Mpamba), 3) Kujoinira maSACCO (Magulu Osunga Ndalama), 4) Kugwirizana ndi magulu osunga ndalama m'midzi (VSLAs), 5) Kuyika ndalama m'makampani a microfinance, 6) Kukhaziksa kutumiza ndalama zokha kuchokera ku akaunti yanu yamphotho kupita kusunga."
        },
        {
            "english_question": "What are the best ways to save money?",
            "english_answer": "The best ways to save money include: 1) Set clear savings goals, 2) Create a monthly budget, 3) Use automatic transfers to savings account, 4) Reduce unnecessary expenses (eating out, impulse buys), 5) Track your spending, 6) Use mobile money for small daily savings, 7) Join group savings schemes, 8) Avoid high-interest loans for unnecessary purchases.",
            "chichewa_question": "Njira zabwino zosungira ndalama ndi ziti?",
            "chichewa_answer": "Njira zabwino zosungira ndalama zimatenga: 1) Kukhaziksa zolinga zosunga zodziwika, 2) Kupanga badget ya mwezi, 3) Kugwiritsa ntchito kutumiza zokha kupita ku akaunti yosungira, 4) Kuchepetsa zogula zosafunikira (kudya kunja, kugula mwadzidzidzi), 5) Kutsatira zomwe mugulitsa, 6) Kugwiritsa ntchito ndalama zam'manja kusunga zachingono tsiku lililonse, 7) Kujoinira mapangidwe osunga ndalama pagulu, 8) Kupanda kugwiritsa ntchito ngongole zopanda funso la zogula zosafunikira."
        },
        
        # Currency Questions
        {
            "english_question": "What is the currency of Malawi?",
            "english_answer": "The official currency of Malawi is the Malawian Kwacha (MWK). It is subdivided into 100 tambala. Current banknotes include 20, 50, 100, 200, 500, 1000, 2000, and 5000 Kwacha. Coins include 1, 5, and 10 Kwacha. The Reserve Bank of Malawi issues and regulates the currency.",
            "chichewa_question": "Ndalamazi Malawi ndi yatani?",
            "chichewa_answer": "Ndalama yovomerezeka ya Malawi ndi Kwacha ya Malawi (MWK). Imagawika kukhala 100 tambala. Ndalama zaposachedwa zimatenga 20, 50, 100, 200, 500, 1000, 2000, ndi 5000 Kwacha. Ndalama zachitsulo zimatenga 1, 5, ndi 10 Kwacha. Reserve Bank of Malawi imatulutsa ndi kulonda ndalamayi."
        },
        
        # Loan Questions
        {
            "english_question": "How can I get a loan in Malawi?",
            "english_answer": "You can get a loan in Malawi from: 1) Commercial banks (need good credit history and collateral), 2) Microfinance institutions (smaller loans with fewer requirements), 3) SACCOs (for members only), 4) Mobile money lenders (small short-term loans), 5) Village savings groups. Requirements typically include identification, proof of income, and sometimes collateral.",
            "chichewa_question": "Ndingapeze bwanji ngongole ku Malawi?",
            "chichewa_answer": "Mungapeze ngongole ku Malawi kuchokera: 1) Mabanki akuluakulu (mufunika mbiri yabwino ya ngongole ndi chitsimikizo), 2) Makampani a microfinance (ngongole zachingono zopereka zofunika zochepa), 3) MaSACCO (kwa ojoyina okha), 4) Opatsa ngongole pa ndalama zam'manja (ngongole zachingono zapafupipafupi), 5) Magulu osunga ndalama m'midzi. Zofunika mwachizolowezi zimatenga chitupa, umboni wa ndalama zomwe mumalanda, ndi nthawi zina chitsimikizo."
        },
        
        # Bank Questions
        {
            "english_question": "What banks are available in Malawi?",
            "english_answer": "Major banks in Malawi include: 1) National Bank of Malawi, 2) Standard Bank Malawi, 3) FDH Bank, 4) NBS Bank, 5) Ecobank Malawi, 6) First Capital Bank, 7) CDH Investment Bank, 8) MyBucks Banking Corporation. These banks offer various services including savings accounts, loans, and mobile banking.",
            "chichewa_question": "Mabanki ati alipo ku Malawi?",
            "chichewa_answer": "Mabanki akuluakulu ku Malawi amatenga: 1) National Bank of Malawi, 2) Standard Bank Malawi, 3) FDH Bank, 4) NBS Bank, 5) Ecobank Malawi, 6) First Capital Bank, 7) CDH Investment Bank, 8) MyBucks Banking Corporation. Mabanki awa amapereka ntchito zosiyanasiyana kuphatikiza akaunti zosungira ndalama, ngongole, ndi banki zam'manja."
        }
    ]
    
    # Save the dataset
    with open('data/comprehensive_malawi_financial_dataset.json', 'w', encoding='utf-8') as f:
        json.dump(comprehensive_data, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Created comprehensive dataset with {len(comprehensive_data)} Q&A pairs")
    print(f"📊 Total training examples: {len(comprehensive_data) * 2} (both languages)")

if __name__ == "__main__":
    create_comprehensive_dataset()