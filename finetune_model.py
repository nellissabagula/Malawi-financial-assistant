# finetune.py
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

# ----------------------------
# Dataset Class
# ----------------------------
class MalawiFinancialDataset(Dataset):
    def __init__(self, tokenizer, file_path, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load dataset
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset not found: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON file: {e}")
        
        self.texts = self.prepare_training_texts(data)
        print(f"✅ Loaded {len(self.texts)} training examples")

    def prepare_training_texts(self, data):
        texts = []
        
        # Handle both 'data' key and direct list formats
        if isinstance(data, dict) and 'data' in data:
            data_list = data['data']
        elif isinstance(data, list):
            data_list = data
        else:
            raise ValueError("Dataset should be a list or contain a 'data' key with a list")
        
        for item in data_list:
            # Skip if not a dictionary
            if not isinstance(item, dict):
                continue
                
            # Skip if any required field is missing or empty
            required = ['english_question', 'english_answer', 'chichewa_question', 'chichewa_answer']
            if not all(field in item and item[field] for field in required):
                print(f"⚠️ Skipping item with missing fields: {item}")
                continue

            # Format 1: English Q&A
            eng = f"Question: {item['english_question']}\nAnswer: {item['english_answer']}"
            texts.append(eng)
            
            # Format 2: Chichewa Q&A
            chi = f"Funso: {item['chichewa_question']}\nYankho: {item['chichewa_answer']}"
            texts.append(chi)
        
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
        input_ids = encoding['input_ids'].flatten()
        attention_mask = encoding['attention_mask'].flatten()
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': input_ids.clone()  # For causal LM
        }

# ----------------------------
# Main Training Function
# ----------------------------
def main():
    # 🔽 CONFIGURATION
    BASE_MODEL = "Nellissa/Malawi-Financial-model"  # Your existing fine-tuned model
    DATASET_PATH = "data/malawi_financial_dataset.json"
    OUTPUT_DIR = "./malawi-financial-finetuned-v2"

    print("🚀 Starting FINE-TUNING of your Hugging Face model...")
    print(f"Base model: {BASE_MODEL}")
    print(f"Dataset: {DATASET_PATH}")
    print("=" * 60)

    # Load tokenizer and model
    print("📥 Loading tokenizer and model...")
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(BASE_MODEL)
        model = GPT2LMHeadModel.from_pretrained(BASE_MODEL)
    except Exception as e:
        print(f"❌ Error loading model/tokenizer: {e}")
        return

    # Fix pad token (critical for GPT-2)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    # Load dataset
    print("📊 Preparing dataset...")
    try:
        dataset = MalawiFinancialDataset(tokenizer, DATASET_PATH)
        if len(dataset) == 0:
            raise ValueError("No valid training examples found!")
    except Exception as e:
        print(f"❌ Dataset error: {e}")
        return

    # Split: 90% train, 10% validation
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # Causal LM
    )

    # Training arguments - FIXED: evaluation_strategy -> eval_strategy
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=5,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,  # Simulate larger batch size
        warmup_steps=50,
        logging_steps=25,
        save_steps=200,
        eval_steps=200,
        eval_strategy="steps",  # CHANGED: evaluation_strategy -> eval_strategy
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        learning_rate=3e-5,  # Lower LR for continued fine-tuning
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),  # Auto-enable if GPU available
        report_to="none",
        dataloader_pin_memory=False,  # Can help with memory issues
        remove_unused_columns=False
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

    # Start training
    print("🎯 Beginning fine-tuning...")
    try:
        trainer.train()
        
        # Save final model
        print("💾 Saving fine-tuned model...")
        trainer.save_model()
        tokenizer.save_pretrained(OUTPUT_DIR)

        print(f"✅ Fine-tuning complete! Model saved to: {OUTPUT_DIR}")
        print("\n💡 Next steps:")
        print("1. Test with `test_model.py`")
        print("2. Update your Flask app to use `./malawi-financial-finetuned-v2`")
        print("3. (Optional) Push to Hugging Face Hub")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return

# ----------------------------
# Run if executed directly
# ----------------------------
if __name__ == "__main__":
    main()