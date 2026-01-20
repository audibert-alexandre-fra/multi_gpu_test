import os
from xml.parsers.expat import model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.distributed as dist
import idr_torch 
from torch.distributed.fsdp import fully_shard
from torch.utils.data.distributed import DistributedSampler
import logging

logging.basicConfig(level=logging.INFO)


def setup_distributed():
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        world_size=idr_torch.size,
        rank=idr_torch.rank,
    )
    local_rank = idr_torch.local_rank
    torch.cuda.set_device(local_rank)
    return torch.device(f"cuda:{local_rank}")

def cleanup():
    # Termine le processus distribué
    dist.destroy_process_group()


def main():
    device = setup_distributed()
    current_rank = idr_torch.rank

    if current_rank == 0:
        logging.info("Processus distribué initialisé.")
    # Choisis un modèle plus petit pour le test
    model_name = "croissant_model"

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    tokenizer.add_special_tokens({'pad_token': '<pad>'})  # pour le padding si nécessaire

    if current_rank == 0:
        logging.info("Tokeniseur chargé.")

    # Charge le modèle en bfloat16 si tu es sur A100
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
	local_files_only=True
    )

    if current_rank == 0:
        logging.info("Modèle chargé.")

    for layer in model.model.layers:
        fully_shard(layer)
    fully_shard(model)

    if current_rank == 0:
        logging.info("Modèle sharded avec FSDP.")

    optim = torch.optim.AdamW(model.parameters(), lr=1e-5)

    texts = [
        "FSDP est très efficace pour les LLM.",
        "Ceci est un test multi GPU avec PyTorch.",
        "JeanZay aime les A100.",
    ] * 100

    if current_rank == 0:
        logging.info("Préparation des données.")

    encodings = tokenizer(
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    input_ids = encodings["input_ids"]
    labels = input_ids.clone()
    attention_mask = encodings["attention_mask"]

    dataset = torch.utils.data.TensorDataset(input_ids, attention_mask, labels)
    sampler = DistributedSampler(
        dataset,
        num_replicas=idr_torch.size,
        rank=idr_torch.rank
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=2,
        sampler=sampler
    )
    model.train()
    for epochs in range(3):
        sampler.set_epoch(epochs)
        for data in dataloader:
            input_ids, attention_mask, labels = [t.to(device) for t in data]
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss
            loss.backward()
            optim.step()
            optim.zero_grad()
            if idr_torch.rank == 0:
                logging.info(f"Loss: {loss.item()}")
    cleanup()   


if __name__ == "__main__":
    main()
