#!/usr/bin/env python3
# create_excellent_dataset.py
import json

def create_excellent_dataset():
    """Create high-quality, diverse training data"""
    
    training_data = []
    
    # Comprehensive Malawi financial Q&A pairs
    financial_qa = [
        # Banking
        {
            "en_question": "How to open a bank account in Malawi?",
            "en_answer": "To open a bank account in Malawi, visit any bank branch with your National ID, proof of address like a utility bill, two passport photos, and minimum deposit of K5,000. Popular banks include National Bank of Malawi, Standard Bank, NBS Bank, and FDH Bank. The process takes about 30 minutes during banking hours 8:00 AM to 2:00 PM Monday to Friday.",
            "ny_question": "Kuti mutsegule akaunti ya banki ku Malawi?",
            "ny_answer": "Kuti mutsegule akaunti ya banki ku Malawi, pitani ku banki iliyonse ndi Chiphaso chanu, umboni wa adilesi monga bill ya madzi, zithunzi ziwiri za pasipoti, ndi ndalama zoyambira za K5,000. Mabanki ofalawa ndi National Bank of Malawi, Standard Bank, NBS Bank, ndi FDH Bank. Njira imatha mphindi 30 pa nthawi ya mabanki 8:00 AM mpaka 2:00 PM Lolemba mpaka Lachisanu."
        },
        {
            "en_question": "What documents are needed for bank account?",
            "en_answer": "Required documents for bank account in Malawi: 1) Valid National ID or passport 2) Proof of address utility bill or tenancy agreement 3) Two recent passport-sized photos 4) Minimum deposit amount K5,000 5) Tax PIN number from Malawi Revenue Authority. Some banks may require employment confirmation letter.",
            "ny_question": "Zolemba zotani zomwe zimafunika pa akaunti ya banki?",
            "ny_answer": "Zolemba zofunika pa akaunti ya banki ku Malawi: 1) Chiphaso chovomerezeka kapena pasipoti 2) Umboni wa adilesi bill ya madzi kapena chibvumiriro cha kukhalako 3) Zithunzi ziwiri zaposachedwa za pasipoti 4) Ndalama zoyambira K5,000 5) Nambala ya PIN ya msonkho kuchokera ku Malawi Revenue Authority. Mabanki ena angafune kalata yotsimikiza ntchito."
        },
        
        # Savings
        {
            "en_question": "Best ways to save money in Malawi?",
            "en_answer": "Top savings methods in Malawi: 1) Mobile money Airtel Money and TNM Mpamba for instant access 2) Bank savings accounts offering 5-8% annual interest 3) SACCOs Savings and Credit Cooperatives with 8-12% returns 4) Village banking groups for community support 5) Fixed deposits in banks with 10-15% interest for 3-12 months. Start with small regular amounts like K1,000 weekly and always save before spending.",
            "ny_question": "Njira zabwino zosungira ndalama ku Malawi?",
            "ny_answer": "Njira zapamwamba zosungira ku Malawi: 1) Ndalama zam'manja Airtel Money ndi TNM Mpamba pa kufikira mwamsanga 2) Maakaunti osungira a mabanki okhala ndi 5-8% ndalama zowonjezera pa chaka 3) SACCOs ndi 8-12% kubweza 4) Magulu a banki ya mudzi pa chithandizo cha mudzi 5) Ndalama zokhazikika m'mabanki ndi 10-15% ndalama zowonjezera kwa miyezi 3-12. Yambani ndi ndalama zochepa monga K1,000 pa sabata ndikusunga nthawi zonse musanagwiritse ntchito."
        },
        
        # Mobile Money
        {
            "en_question": "How does mobile money work in Malawi?",
            "en_answer": "Mobile money in Malawi works through Airtel Money and TNM Mpamba. Register at authorized agents with your National ID. You can send and receive money instantly, pay bills for electricity and water, buy airtime and data bundles, and save money securely. Daily transaction limit is K50,000. Fees are approximately K30 for sending K1,000. Always use a secure 4-digit PIN and never share it with anyone.",
            "ny_question": "Ndalama zam'manja zimagwira ntchito bwanji ku Malawi?",
            "ny_answer": "Ndalama zam'manja ku Malawi zimagwira ntchito kudzera Airtel Money ndi TNM Mpamba. Lembetsani ku ogulitsa ovomerezeka ndi Chiphaso chanu. Mungatume ndikupeza ndalama mwamsanga, lipire mabill a magetsi ndi madzi, gulire airtime ndi ma data bundle, ndikusunga ndalama motetezeka. Malire otumizira pa tsiku ndi K50,000. Ndalama zotumizira ndi pafupifupi K30 pa K1,000. Gwiritsani ntchito PIN yotetezeka ya manambala 4 ndipo musagawane ndi aliyense."
        },
        
        # Loans
        {
            "en_question": "How to get a small business loan in Malawi?",
            "en_answer": "For small business loans in Malawi, prepare a detailed business plan with financial projections, have 3-6 months of bank statements, provide collateral like property or get guarantors, register your business, and maintain good credit history. Options include MRFC Malawi Rural Finance Corporation, NECORD, commercial banks, and microfinance institutions like PRIDE Malawi. Loan amounts range from K50,000 to K5,000,000 with interest rates typically 18-30% annually.",
            "ny_question": "Kuti mupeze ngongole ya bizinesi yaching'ono ku Malawi?",
            "ny_answer": "Pa ngongole ya bizinesi yaching'ono ku Malawi, konzani plan ya bizinesi yathunthu ndi zotsatira za ndalama, khalani ndi ma statement a banki a miyezi 3-6, perekani chowoloka monga katundu kapena pezani otsimikiza, lembani bizinesi yanu, ndikusunga mbiri yabwino ya ngongole. Njira zilipo MRFC Malawi Rural Finance Corporation, NECORD, mabanki, ndi ma microfinance monga PRIDE Malawi. Ndalama za ngongole zimatengera K50,000 mpaka K5,000,000 ndi mitengo ya ngongole 18-30% pa chaka."
        },
        
        # Budgeting
        {
            "en_question": "How to create a family budget with 150,000 MWK monthly?",
            "en_answer": "With K150,000 monthly for a family, allocate: Food K75,000 (50% buy from local markets in bulk), Rent K30,000 (20% consider shared accommodation), School fees K22,500 (15% pay termly for discounts), Transport K15,000 (10% use minibuses and walk short distances), Savings K7,500 (5% start with mobile money automatic transfers). Track all expenses daily in a notebook and review your budget weekly to make adjustments.",
            "ny_question": "Kupanga budget ya banja ndi 150,000 MWK pa mwezi?",
            "ny_answer": "Pa K150,000 pa mwezi kwa banja, gawanani: Chakudya K75,000 (50% gulani kumadera mng'ono mng'ono), Kukhalako K30,000 (20% yang'anani kukhalako pamodzi), Mapunziro K22,500 (15% lipirani term pa chidwi), Mayendedwe K15,000 (10% gwiritsani ntchito magalimoto ndi kupita pafupi pafupi), Kusunga K7,500 (5% yambani ndi kusunga zokha za ndalama zam'manja). Yang'anani zogulitsa zonse tsiku lililonse m'bukhu ndikuyang'ananso budget yanu sabata lililonse kuti musinthe."
        }
    ]
    
    # Convert to training format
    for qa in financial_qa:
        # English training examples
        training_data.append({
            "prompt": f"Provide financial advice for Malawi: {qa['en_question']}",
            "completion": f" {qa['en_answer']}"
        })
        
        # Chichewa training examples
        training_data.append({
            "prompt": f"Perekani malangizo a ndalama ku Malawi: {qa['ny_question']}",
            "completion": f" {qa['ny_answer']}"
        })
    
    # Add complex/long questions
    complex_questions = [
        {
            "prompt": "Provide comprehensive financial advice for Malawi: I earn 150,000 MWK monthly with family of 4. How to budget for food, school fees, rent, and savings? Also what investment options are safe for beginners?",
            "completion": " With K150,000 monthly for family of 4: BUDGET - Food K75,000 (buy bulk from local markets, cook at home), Rent K30,000 (consider locations, shared accommodation), School K22,500 (public schools, pay termly), Transport K15,000 (minibuses, walking), Savings K7,500 (mobile money automatic). INVESTMENTS - Bank fixed deposits 8-12%, SACCO shares 8-15%, Treasury bills 12-15%. Start with K10,000 in fixed deposits. Track expenses daily, save first before spending, avoid unnecessary debt."
        },
        {
            "prompt": "Perekani malangizo a ndalama ku Malawi: Ndili ndi banja la 4 ndikupatsa 150,000 MWK pa mwezi. Ndingapange bwanji budget pa chakudya, mapunziro, kukhalako, ndi kusunga? Komanso zogulira zotetezeka zoyambirira ndi zotani?",
            "completion": " Pa K150,000 pa mwezi kwa banja la 4: BUDGET - Chakudya K75,000 (gula mng'ono mng'ono kumadera, pika kunyumba), Kukhalako K30,000 (yang'anani malo, kukhalako pamodzi), Mapunziro K22,500 (sukulu za boma, lipirani term), Mayendedwe K15,000 (magalimoto, kupita pafupi), Kusunga K7,500 (kusunga zokha za ndalama zam'manja). ZOGULIRA - Ndalama zokhazikika za banki 8-12%, Ma share a SACCO 8-15%, Ma Treasury bill 12-15%. Yambani ndi K10,000 mu ndalama zokhazikika. Yang'anani zogulitsa tsiku lililonse, sungani koyamba musanagwiritse ntchito, pewani ngongole zosafunika."
        }
    ]
    
    training_data.extend(complex_questions)
    
    # Save the dataset
    with open('malawi_financial_excellent.json', 'w', encoding='utf-8') as f:
        json.dump(training_data, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Created {len(training_data)} excellent training examples")
    print("📁 Saved to: malawi_financial_excellent.json")
    
    # Show sample
    print("\n📋 Sample training data:")
    for i, item in enumerate(training_data[:2]):
        print(f"\nSample {i+1}:")
        print(f"Prompt: {item['prompt'][:80]}...")
        print(f"Completion: {item['completion'][:80]}...")

if __name__ == "__main__":
    create_excellent_dataset()