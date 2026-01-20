# FSDP Training on Jean-Zay

This repository implements best practices for **Fully Sharded Data Parallel (FSDP)** training, following the official [PyTorch FSDP tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html).

> ⚠️ **Note**: This code is designed specifically for Jean-Zay and uses the [idr_torch library](http://www.idris.fr/jean-zay/gpu/jean-zay-gpu-torch-multi.html).

## Setup

### 1. Download the Croissant Model

First, configure your Hugging Face token in `download_model.py`:

```python
token = "YOUR_TOKEN_HERE"
```

Then download the model locally:

```bash
python download_model.py
```

### 2. Configure Your Account

Edit `launch.slurm` and replace the account placeholder with your Jean-Zay account:

```bash
#SBATCH --account=YOUR_ACCOUNT
```

### 3. Launch Training

Submit the training job:

```bash
sbatch launch.slurm
```

---

## Understanding FSDP

### The Problem with DDP

In **Distributed Data Parallel (DDP)** training, each rank maintains its own copy of the model, optimizer, and gradients. These are synchronized using `all_reduce` with `dist.ReduceOp.SUM`. While simple, this approach leads to **memory redundancy** across all processes.

### FSDP Solution

**Fully Sharded Data Parallel (FSDP2)** reduces memory footprint by sharding parameters, gradients, and optimizer states across ranks.

#### Training Flow

**Initialization:**
- Parameters and optimizer states are fully sharded across processes

**Forward Pass:**
1. All-Gather weights (each process receives missing weights)
2. Compute forward pass locally
3. Free weights

**Backward Pass:**
1. All-Gather weights
2. Compute backward pass locally
3. Gradient scatter (each process distributes gradients to the appropriate owner)
4. Local gradient reduction
5. Local optimizer update

### FSDP2 vs FSDP1

The main advantage of FSDP2 is its use of **DTensor** (introduced in PyTorch 2.0), which enables efficient tensor sharding along specified dimensions.

---

## Implementation Details

### Process Group Initialization

Initialize the distributed process group for GPU communication:

```python
dist.init_process_group(
    backend="nccl",  # Best backend for GPU (recommended on Jean-Zay)
    init_method="env://",
    world_size=idr_torch.size,  # Total number of processes
    rank=idr_torch.rank,  # Global rank across all GPUs
)
```

### Device Configuration

Set the device based on the local rank:

```python
torch.cuda.set_device(idr_torch.local_rank)
```

**Important:** `local_rank` is node-specific (index within the current node), while `rank` is global (index across all nodes).

### Model Sharding

Shard submodules first, then shard the entire model:

```python
for layer in model.layers:
    fully_shard(layer)
fully_shard(model)
```

This creates multiple communication groups, allowing you to rebuild individual layers without reconstructing the entire model.

**Critical:** `fully_shard` automatically moves weights to the correct device. The optimizer must be initialized **after** sharding.

### Data Distribution

Use a `DistributedSampler` to properly distribute data across processes:

```python
sampler = DistributedSampler(
    dataset,
    num_replicas=idr_torch.size,
    rank=idr_torch.rank
)
```

**Note:** In this implementation, the effective batch size is `2 × world_size`.

To maintain consistency across epochs:

```python
sampler.set_epoch(epoch)  # Call at the beginning of each epoch
```

### Saving Checkpoints

To save the model, gather sharded parameters and save only on rank 0:

```python
sharded_sd = model.state_dict()
cpu_state_dict = {}

for param_name, sharded_param in sharded_sd.items():
    full_param = sharded_param.full_tensor()
    if torch.distributed.get_rank() == 0:
        cpu_state_dict[param_name] = full_param.cpu()
    else:
        del full_param

if torch.distributed.get_rank() == 0:
    torch.save(cpu_state_dict, "checkpoints/model_state_dict.pt")
```

---

## Resources

- [PyTorch FSDP Tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [Jean-Zay GPU Documentation](http://www.idris.fr/jean-zay/gpu/jean-zay-gpu-torch-multi.html)