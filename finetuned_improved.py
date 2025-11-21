# finetune_improved.py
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
import os

class MalawiFinancialDataset(Dataset):
    def __init__(self, tokenizer, file_path, max_length=384):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, dict) and 'data' in data:
            data_list = data['data']
        elif isinstance(data, list):
            data_list = data
        else:
            raise ValueError("Invalid dataset format")
        
        self.texts = self.prepare_training_texts(data_list)
        print(f"✅ Loaded {len(self.texts)} training examples")

    def prepare_training_texts(self, data_list):
        texts = []
        skipped = 0
        
        for item in data_list:
            if not isinstance(item, dict):
                skipped += 1
                continue
                
            required = ['english_question', 'english_answer', 'chichewa_question', 'chichewa_answer']
            if not all(field in item and item[field] for field in required):
                skipped += 1
                continue

            eng_question = item['english_question'].strip()
            eng_answer = item['english_answer'].strip()
            chi_question = item['chichewa_question'].strip()
            chi_answer = item['chichewa_answer'].strip()
            
            eng_text = f"Question: {eng_question}\nAnswer: {eng_answer}"
            chi_text = f"Funso: {chi_question}\nYankho: {chi_answer}"
            
            texts.append(eng_text)
            texts.append(chi_text)
        
        if skipped > 0:
            print(f"⚠️ Skipped {skipped} invalid items")
        
        return texts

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
    # Configuration
    BASE_MODEL = "Nellissa/Malawi-Financial-model"
    DATASET_PATH = "data/malawi_financial_dataset.json"
    OUTPUT_DIR = "./malawi-financial-finetuned-improved"
    
    print("🚀 Starting IMPROVED Fine-tuning...")
    print(f"Using dataset with 75 items → {75*2} training examples")
    
    # Load model and tokenizer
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
        raise ValueError("No valid training examples!")
    
    # Split dataset
    train_size = int(0.85 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    # Try both parameter names for compatibility
    try:
        # Try new parameter name first
        training_args = TrainingArguments(
            output_dir=OUTPUT_DIR,
            overwrite_output_dir=True,
            num_train_epochs=10,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=1,
            warmup_steps=50,
            logging_steps=20,
            eval_steps=100,
            save_steps=200,
            eval_strategy="steps",  # NEW parameter name
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            learning_rate=5e-5,
            weight_decay=0.01,
            fp16=False,
            dataloader_pin_memory=False,
            remove_unused_columns=False,
            prediction_loss_only=True,
            logging_dir='./logs',
        )
    except TypeError:
        # Fallback to old parameter name
        training_args = TrainingArguments(
            output_dir=OUTPUT_DIR,
            overwrite_output_dir=True,
            num_train_epochs=10,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=1,
            warmup_steps=50,
            logging_steps=20,
            eval_steps=100,
            save_steps=200,
            evaluation_strategy="steps",  # OLD parameter name
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            learning_rate=5e-5,
            weight_decay=0.01,
            fp16=False,
            dataloader_pin_memory=False,
            remove_unused_columns=False,
            prediction_loss_only=True,
            logging_dir='./logs',
        )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
    )
    
    # Train
    print("🎯 Starting training...")
    print("This may take 30-60 minutes...")
    trainer.train()
    
    # Save
    trainer.save_model()
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"✅ Model saved to: {OUTPUT_DIR}")
    
    # Final evaluation
    print("\n📊 Final Evaluation:")
    eval_results = trainer.evaluate()
    print(f"Final loss: {eval_results['eval_loss']:.4f}")

if __name__ == "__main__":
    main()