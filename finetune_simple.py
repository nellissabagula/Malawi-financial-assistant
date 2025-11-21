# finetune_simple.py
import json
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, TextDataset, DataCollatorForLanguageModeling
from transformers import Trainer, TrainingArguments
import os

def main():
    BASE_MODEL = "Nellissa/Malawi-Financial-model"
    DATASET_PATH = "data/malawi_financial_dataset.json"
    OUTPUT_DIR = "./malawi-financial-simple"
    
    print("🚀 Simple Fine-tuning Approach")
    
    # Load model and tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained(BASE_MODEL)
    model = GPT2LMHeadModel.from_pretrained(BASE_MODEL)
    
    # Fix tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load and prepare dataset
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Create training text file
    with open('training_text.txt', 'w', encoding='utf-8') as f:
        for item in data['data']:
            f.write(f"Question: {item['english_question']}\nAnswer: {item['english_answer']}\n\n")
            f.write(f"Funso: {item['chichewa_question']}\nYankho: {item['chichewa_answer']}\n\n")
    
    # Create dataset
    train_dataset = TextDataset(
        tokenizer=tokenizer,
        file_path="training_text.txt",
        block_size=128
    )
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    # Simple training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=8,
        per_device_train_batch_size=2,
        save_steps=500,
        save_total_limit=2,
        prediction_loss_only=True,
        remove_unused_columns=False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
    )
    
    trainer.train()
    trainer.save_model()
    print(f"✅ Model saved to: {OUTPUT_DIR}")
    
    # Clean up
    if os.path.exists('training_text.txt'):
        os.remove('training_text.txt')

if __name__ == "__main__":
    main()