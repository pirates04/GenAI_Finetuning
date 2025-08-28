# QLoRA Fine-tuning Notebook

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, Trainer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Load model in 4-bit quantization
model_name = "decapoda-research/llama-7b-hf"  # or smaller model like "huggyllama/llama-7b"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# Prepare model for LoRA training
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, peft_config)

# Load dataset 
dataset = load_dataset("tatsu-lab/mini_alpaca.jsonl")

def format_instruction(example):
    if example["input"]:
        return f"Instruction: {example['instruction']}\nInput: {example['input']}\nOutput: {example['output']}"
    else:
        return f"Instruction: {example['instruction']}\nOutput: {example['output']}"

dataset = dataset.map(lambda x: {"text": format_instruction(x)})

def tokenize(example):
    return tokenizer(example["text"], truncation=True, padding="max_length", max_length=512)

dataset = dataset.map(tokenize, batched=True)

# Training arguments
training_args = TrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    warmup_steps=10,
    max_steps=200,  
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    output_dir="qlora-alpaca",
    save_total_limit=2,
    save_steps=100
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    tokenizer=tokenizer,
)

trainer.train()

# Save adapter
model.save_pretrained("qlora-alpaca")
tokenizer.save_pretrained("qlora-alpaca")

# Inference function
def generate(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.7,
        top_p=0.9
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

print(generate("Instruction: What is the capital of India?\nOutput:"))
