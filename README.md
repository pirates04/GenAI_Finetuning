# LLM Fine-Tuning with LoRA & QLoRA 🚀

This project demonstrates **parameter-efficient fine-tuning** of Large Language Models (LLMs) using **LoRA (Low-Rank Adaptation)** and **QLoRA (Quantized LoRA)**. The experiments were conducted on the **Mini-Alpaca dataset**, showcasing efficient methods to adapt pretrained models for instruction-following tasks while minimizing compute and memory requirements.  

---

## 🔑 Key Highlights
- Implemented **LoRA fine-tuning** on `facebook/opt-350m`.  
- Developed **QLoRA training pipeline** using `bitsandbytes` for 4-bit quantization.  
- Designed reusable **training, inference, and utility scripts**.  
- Achieved **strong instruction-following behavior** after fine-tuning.  
- Focused on **low-resource training setups** for practical deployment.  

---

## ⚙️ Installation
```bash
git clone https://github.com/pirates04/llm-finetuning-project.git
cd llm-finetuning-project
pip install -r requirements.txt


🔹 LoRA Training

--bash
python src/lora_training.py

Results:

LoRA adapters enabled efficient training with reduced parameters.
Improved generation quality compared to the base model.


🔹 QLoRA Training

--bash
python src/qlora_training.py

Results:

4-bit quantization reduced GPU memory usage significantly.
Achieved performance close to LoRA while being more hardware-friendly.


👨‍💻 Author

Shikhar Bhargava (pirates04)
Generative AI | LLM Fine-Tuning | MLOps | Instruction-Tuned Models