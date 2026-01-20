  GNU nano 5.6.1                                                                                      launch.slurm                                                                                                 
#!/bin/bash
#SBATCH --job-name=FSDP-Test-4GPU          # Job name
#SBATCH --constraint=a100                   # GPU constraint A100
#SBATCH --ntasks=4                          # Total number of MPI tasks (= GPUs)
#SBATCH --ntasks-per-node=4                 # Number of MPI tasks per node (= GPUs per node)
#SBATCH --gres=gpu:4                        # Number of GPUs per node
#SBATCH --cpus-per-task=8                   # Number of CPUs per task
#SBATCH --hint=nomultithread                # Disable hyperthreading
#SBATCH --time=04:00:00                     # Max execution time
#SBATCH --output=./logs_slurm/fsdp_%j.out  # Output file
#SBATCH --error=./logs_slurm/fsdp_%j.err   # Error file
#SBATCH --account=YOUR_ACCOUNT              # Replace with your account
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END   # Email notifications

# ----------------------------
# Cleanup and modules
# ----------------------------
module purge
module load cpuarch/amd
module load pytorch-gpu/py3/2.0.1

# -------------------------------
# Echo des commandes pour debug
# -------------------------------
set -x -e

# -------------------------------
# Environement Variable
# -------------------------------
export OMP_NUM_THREADS=10
export CUDA_LAUNCH_BLOCKING=1
export NCCL_ASYNC_ERROR_HANDLING=1

# -------------------------------
# launch training
# -------------------------------
source .venv/bin/activate
srun python -u train.py 

