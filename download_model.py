import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "croissantllm/CroissantLLMBase"
save_dir = "./croissant_model"

token = "YOUR_TOKEN_HERE"  

# Download the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)

# Save the tokenizer locally
tokenizer.save_pretrained(save_dir)

# Download the model
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16, 
    token=token
)

# Save the model locally
model.save_pretrained(save_dir)
