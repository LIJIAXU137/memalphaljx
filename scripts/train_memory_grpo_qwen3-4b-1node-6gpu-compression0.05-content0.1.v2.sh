#!/usr/bin/env bash
# Single-node 6-GPU training script (uses GPUs 1,2,3,4,5,6)
# Preserves the style and functionality of the multi-node script, adapted for 1 node.

set -xeuo pipefail

# Select GPUs 1-6 explicitly
export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6

# Bypass proxy for localhost calls to avoid Squid/HTTP proxy interference
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

# # Start memory server (Qwen via OpenAI-compatible endpoint). Adjust --server_url to your backend.
# # The memory server itself will expose HTTP endpoints on port 5005 by default.
# # Logs are redirected to server_outputs.log.
# python memory_server.py \
#   --server_url http://localhost:8081/v1 \
#   > server_outputs.log 2>&1 &

# --- Experiment knobs ---
compression_ratio_weight=0.05
function_content_reward_weight=0.1
sub_sample_question_ratio=0.2

# Project and experiment configuration
project_name='Mem-alpha'
exp_name="qwen3-4b-1node-6gpu-compression${compression_ratio_weight}-content${function_content_reward_weight}"

# Memory-specific configurations
export WANDB_API_KEY="177bd00544c4560df97144c0c417eabf7bd1cc07"
export WANDB_PROJECT="${project_name}"
export WANDB_NAME="${exp_name}"
export BASE_MODEL='/gemini/space/model_zoo/Qwen3-4B'
export EXPERIMENT_NAME="${exp_name}"

# Data paths (adjust to your environment)
export DATA_DIR='/gemini/space/wangqiyi/Mem-alpha/data/memalpha'
export ROLLOUT_DATA_DIR="${DATA_DIR}/${exp_name}"
TRAIN_DATA_DIR='/gemini/space/wangqiyi/Mem-alpha/data/memalpha_debug/'
TEST_DATA_DIR='/gemini/space/wangqiyi/Mem-alpha/data/memalpha_debug/'

# Algorithm parameters
adv_estimator=grpo
use_kl_loss=true
kl_loss_coef=0.001
kl_loss_type=low_var_kl
use_kl_in_reward=False
kl_coef=0.0

# Memory-specific parameters
max_prompt_length=4096
max_response_length=2048
max_start_length=2048
max_obs_length=500
enable_thinking=false
max_turns=5
respond_url="http://127.0.0.1:5005/batch_process"
analyze_function_url="http://127.0.0.1:5005/analyze_function"
use_memory_mode=true
do_search=true
customized_grpo_rollout_n=2

# Batch sizes (must be divisible by minimal batch size = n_gpus * micro_batch_per_gpu = 6*1=6)
train_batch_size=6
val_batch_size=6

# Ray configuration (single node)
RAY_ADDRESS=${RAY_ADDRESS:-""}
WORKING_DIR="/gemini/space/wangqiyi/Mem-alpha"
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}
NNODES=1  # single node

# Model and checkpoint paths
MODEL_PATH=${MODEL_PATH:-"${BASE_MODEL}"}
CKPTS_DIR=${CKPTS_DIR:-"/gemini/space/wangqiyi/ckpt/${exp_name}"}

# Training parameters
temperature=1.0
top_p=1.0
top_k=-1
offload=true

# Important environment variables
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export VLLM_ATTENTION_BACKEND=XFORMERS

# Ray head always on the single node
echo "Starting Ray head on single node"
# Stop any existing Ray processes
ray stop || true

# 清理上一次的临时 session 目录（确保不被旧包污染）
rm -rf /tmp/ray/session_latest || true

# 可选：如果你怀疑 runtime_env 包缓存影响，也可以清理本地 ray 缓存（会重新打包，稍慢）
# rm -rf ~/.cache/ray || true

# 打开更完整的异常栈（Hydra）
export HYDRA_FULL_ERROR=1

# Start Ray head (dashboard on 8265)
ray start --head --dashboard-host=0.0.0.0 --dashboard-port=8265

# Give Ray a moment to settle
sleep 10

# Submit the PPO job via Ray Job API
ray job submit --no-wait --runtime-env="${RUNTIME_ENV}" \
  --working-dir "${WORKING_DIR}" \
  -- python3 -m verl.trainer.main_ppo \
  data.train_files="${TRAIN_DATA_DIR}/train.parquet" \
  data.val_files="${TEST_DATA_DIR}/test.parquet" \
  data.train_data_num=null \
  data.val_data_num=null \
  data.train_batch_size=${train_batch_size} \
  data.val_batch_size=${val_batch_size} \
  data.max_prompt_length=${max_prompt_length} \
  data.max_response_length=${max_response_length} \
  data.max_start_length=${max_start_length} \
  data.max_obs_length=${max_obs_length} \
  data.shuffle_train_dataloader=True \
  algorithm.adv_estimator=${adv_estimator} \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.05 \
  actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
  actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
  actor_rollout_ref.actor.kl_loss_type=${kl_loss_type} \
  actor_rollout_ref.actor.ppo_mini_batch_size=6 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
  actor_rollout_ref.rollout.temperature=${temperature} \
  actor_rollout_ref.rollout.top_p=${top_p} \
  actor_rollout_ref.rollout.top_k="${top_k}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
  trainer.logger=['"console"','"wandb"'] \
  trainer.rollout_data_dir="${ROLLOUT_DATA_DIR}" \
  trainer.val_only=false \
  trainer.val_before_train=false \
  trainer.validation_data_dir="${ROLLOUT_DATA_DIR}/validation" \
  trainer.default_hdfs_dir=null \
  trainer.n_gpus_per_node=6 \
  trainer.nnodes="${NNODES}" \
  trainer.save_freq=1 \
  trainer.test_freq=50 \
  trainer.project_name="${project_name}" \
  trainer.experiment_name="${exp_name}" \
  trainer.total_epochs=5 \
  trainer.default_local_dir="${CKPTS_DIR}" \
  trainer.resume_mode=auto \
  reward_model.compression_ratio_weight=${compression_ratio_weight} \
  reward_model.function_content_reward_weight=${function_content_reward_weight} \
  enable_thinking=${enable_thinking} \
  max_turns=${max_turns} \
  respond_url="${respond_url}" \
  analyze_function_url="${analyze_function_url}" \
  sub_sample_question_ratio=${sub_sample_question_ratio} \
  use_memory_mode=${use_memory_mode} \
  do_search=${do_search} \
  customized_grpo_rollout_n=${customized_grpo_rollout_n}

# Keep the script alive to maintain Ray head (and observe logs)
while true; do
  echo "$(date): Single-node Ray head running (6 GPUs: $CUDA_VISIBLE_DEVICES)"
  sleep 60
done
