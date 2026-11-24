#!/usr/bin/env bash
#SBATCH --job-name=merlin-arthur-fsdp
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --partition=gpu-h100
#SBATCH --output=outputs/slurm_%j.out

set -euo pipefail

HEAD_NODE_IP=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29500
NUM_MACHINES=$SLURM_NNODES
NUM_PROCESSES=$((SLURM_NNODES * 8))

export OMP_NUM_THREADS=8
export NCCL_IB_DISABLE=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 bash -c "
  uv run accelerate launch \
    --config_file configs/fsdp_multinode.yaml \
    --num_machines ${NUM_MACHINES} \
    --num_processes ${NUM_PROCESSES} \
    --machine_rank \$SLURM_NODEID \
    --main_process_ip ${HEAD_NODE_IP} \
    --main_process_port ${MASTER_PORT} \
    -m scripts.09_train_attn_1pass_ma \
    --model_id meta-llama/Llama-3.1-70B-Instruct \
    --max_steps 500 \
    --skip_completed
"
