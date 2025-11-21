# dataset_loader.py
import json

class MalawiFinancialDataset:
    def __init__(self, dataset_path):
        with open(dataset_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
    
    def get_training_pairs(self):
        """Format data for model training"""
        training_pairs = []
        for item in self.data['data']:
            # English training pair
            eng_text = f"Question: {item['english_question']} Answer: {item['english_answer']}"
            # Chichewa training pair  
            chi_text = f"Funso: {item['chichewa_question']} Yankho: {item['chichewa_answer']}"
                     
            # Bilingual pair
            bilingual_text = f"English: {item['english_question']} Chichewa: {item['chichewa_question']} Answer: {item['english_answer']} / {item['chichewa_answer']}"
            
            training_pairs.extend([eng_text, chi_text, bilingual_text])
        
        return training_pairs
    
    def get_by_category(self, category):
        """Get questions by category"""
        return [item for item in self.data['data'] if item['category'] == category]

# Usage
dataset = MalawiFinancialDataset('malawi_financial_dataset.json')
training_data = dataset.get_training_pairs()

print(f"Total training examples: {len(training_data)}")
print("Sample training texts:")
for i, text in enumerate(training_data[:3]):
    print(f"{i+1}. {text[:100]}...")