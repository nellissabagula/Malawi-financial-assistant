# train_complete.py
import os
import json
import torch
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from torch.utils.data import Dataset, random_split

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

class MalawiFinancialDataset(Dataset):
    def __init__(self, tokenizer, file_path, max_length=256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, dict) and 'data' in data:
            data_list = data['data']
        else:
            data_list = data
        
        self.texts = []
        for item in data_list:
            if not isinstance(item, dict):
                continue
                
            required = ['english_question', 'english_answer', 'chichewa_question', 'chichewa_answer']
            if not all(field in item and item[field] for field in required):
                continue

            eng_text = f"Question: {item['english_question']}\nAnswer: {item['english_answer']}"
            chi_text = f"Funso: {item['chichewa_question']}\nYankho: {item['chichewa_answer']}"
            
            self.texts.append(eng_text)
            self.texts.append(chi_text)
        
        print(f"✅ Loaded {len(self.texts)} training examples")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': encoding['input_ids'].flatten().clone()
        }

def main():
    # Use a reliable base model
    BASE_MODEL = "distilgpt2"  # More stable than custom models
    DATASET_PATH = "data/malawi_financial_dataset.json"
    OUTPUT_DIR = "./malawi-financial-model"
    
    print("🚀 Starting COMPLETE Fine-tuning...")
    
    # Load tokenizer and model
    print("📥 Loading model and tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained(BASE_MODEL)
    model = GPT2LMHeadModel.from_pretrained(BASE_MODEL)
    
    # Fix tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    
    # Load dataset
    print("📊 Preparing dataset...")
    dataset = MalawiFinancialDataset(tokenizer, DATASET_PATH)
    
    if len(dataset) == 0:
        raise ValueError("No training data found!")
    
    # Split dataset
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    # Simple training arguments (compatible with all versions)
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=3,  # Start with fewer epochs
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        save_steps=500,
        save_total_limit=2,
        logging_steps=100,
        learning_rate=5e-5,
        prediction_loss_only=True,
        remove_unused_columns=False,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )
    
    # Train
    print("🎯 Starting training...")
    trainer.train()
    
    # Save model
    print("💾 Saving model...")
    trainer.save_model()
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print(f"✅ Training complete! Model saved to: {OUTPUT_DIR}")
    
    # Verify the model was saved
    if os.path.exists(OUTPUT_DIR):
        files = os.listdir(OUTPUT_DIR)
        print(f"📁 Saved files: {len(files)}")
        for file in files[:5]:  # Show first 5 files
            print(f"  - {file}")

if __name__ == "__main__":
    main()