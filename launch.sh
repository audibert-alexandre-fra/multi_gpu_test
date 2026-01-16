#!/bin/bash
#SBATCH --job-name=FSDP-Test-4GPU          # Nom du job
#SBATCH --constraint=a100                   # Contrainte GPU A100
#SBATCH --ntasks=4                          # Nombre total de taches MPI (= GPU)
#SBATCH --ntasks-per-node=4                 # Nombre de taches MPI par noeud (= GPU par noeud)
#SBATCH --gres=gpu:4                        # Nombre de GPU par nœud
#SBATCH --cpus-per-task=8                   # Nombre de CPU par tache
#SBATCH --hint=nomultithread                # Désactive hyperthreading
#SBATCH --time=04:00:00                     # Temps max d’execution
#SBATCH --output=./logs_slurm/fsdp_%j.out  # Fichier de sortie
#SBATCH --error=./logs_slurm/fsdp_%j.err   # Fichier d’erreur
#SBATCH --account=XXX                        # Remplacer par ton compte
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END   # Envoi de mails

# -------------------------------
# Nettoyage et modules
# -------------------------------
module purge
module load cpuarch/amd
module load pytorch-gpu/py3/2.0.1

# -------------------------------
# Echo des commandes pour debug
# -------------------------------
set -x -e

# -------------------------------
# Variables d'environnement
# -------------------------------
export OMP_NUM_THREADS=10
export CUDA_LAUNCH_BLOCKING=1
export NCCL_ASYNC_ERROR_HANDLING=1

# -------------------------------
# Lancement du training
# -------------------------------
srun -l python -u fsdp_test.py \
    --model_name="croissantllm/CroissantLLMBase" \
    --epochs=3 \
    --batch_size=2 \
    --learning_rate=1e-5
