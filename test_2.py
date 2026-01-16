

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

current_rank = 0
model_name = "croissantllm/CroissantLLMBase"



tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
tokenizer.add_special_tokens({'pad_token': '<pad>'})  # pour le padding si nécessaire

if current_rank == 0:
    print("Tokeniseur chargé.")

# Charge le modèle en bfloat16 si tu es sur A100
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    token=token  # place automatiquement sur les GPU disponibles
)
print(model.model.layers)