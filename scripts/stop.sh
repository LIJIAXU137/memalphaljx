#!/usr/bin/env bash
# Script to stop all programs started by train_memory_grpo_qwen3-4b-1node-4gpu-compression0.05-content0.1.sh

set -xeuo pipefail

# Stop Ray cluster
echo "Stopping Ray cluster..."
ray stop || true

# Kill any remaining processes related to the training job
echo "Killing any remaining training processes..."
pkill -f "verl.trainer.main_ppo" || true

# Kill the training script itself if still running
echo "Killing the training script..."
pkill -f "train_memory_grpo_qwen3-4b-1node-4gpu-compression0.05-content0.1_zh4o.sh" || true

# Clean up Ray session directory
echo "Cleaning up Ray session..."
rm -rf /tmp/ray/session_latest || true

echo "All programs stopped."