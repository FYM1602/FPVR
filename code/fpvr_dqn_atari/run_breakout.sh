#!/bin/bash
# Quick start script for Breakout

python main.py \
    --env_name ALE/MontezumaRevenge-v5 \
    --total_timesteps 5000000 \
    --learning_starts 10000 \
    --buffer_size 100000 \
    --train_freq 4 \
    --batch_size 32 \
    --policy_alpha 0.001 \
    --phi_dim 256 \
    --sf_gamma 0.9 \
    --sf_target uniform_policy \
    --whitening_update_every 1000 \
    --whitening_ema_alpha 0.01 \
    --interval 500 \
    --save_interval 50000 \
    --gif_interval 10000 \
    --gif_length 500

