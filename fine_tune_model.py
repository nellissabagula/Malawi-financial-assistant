
# fine_tune_model.py
from transformers import GPT2LMHeadModel, GPT2Tokenizer, Trainer, TrainingArguments

# Load your current model
model = GPT2LMHeadModel.from_pretrained("Nellissa/Malawi-Financial-model")
tokenizer = GPT2Tokenizer.from_pretrained("Nellissa/Malawi-Financial-model")

# Fine-tune on Malawian financial data
# (You'll need a dataset of Malawian financial Q&A pairs)