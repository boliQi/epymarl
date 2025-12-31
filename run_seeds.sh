#!/bin/bash

# 设置你想要的地图和算法
MAP="2s3z"
ALGO="qmix"
GPU_ID=0

# 循环运行 3 个种子
for SEED in 1 2 3
do
    echo "Starting ${ALGO} on ${MAP} with seed ${SEED}..."
    
    # 注意命令最后的 '&' 符号
    CUDA_VISIBLE_DEVICES=${GPU_ID} python src/main.py \
        --config=${ALGO} \
        --env-config=sc2 \
        with \
        env_args.map_name=${MAP} \
        seed=${SEED} \
        > "results/log_${ALGO}_${MAP}_seed${SEED}.txt" 2>&1 &
    
    # [重要] 暂停 10 秒，防止 SC2 客户端同时启动导致端口冲突或崩溃
    sleep 10
done

echo "All runs started in background. Waiting for them to finish..."

# 等待所有后台任务结束
wait

echo "All experiments finished!"