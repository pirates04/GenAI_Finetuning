from datasets import load_dataset
from transformers import AutoTokenizer

def load_and_tokenize_dataset(dataset_path, model_name, max_length=512):
    dataset = load_dataset("json", data_files=dataset_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    def tokenize(example):
        return tokenizer(
            example["instruction"] + " " + example["input"],
            text_pair=example["output"],
            padding="max_length",
            truncation=True,
            max_length=max_length
        )

    tokenized_dataset = dataset.map(tokenize, batched=True, remove_columns=dataset["train"].column_names)
    return tokenized_dataset, tokenizer
