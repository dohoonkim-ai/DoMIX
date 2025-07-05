#!/bin/bash

seed=(0 1 2 3 4 5 6 7 8 9)

pt_task=5

for ft_task in 0 1 2 3 4 5;
do
  for idrandom in 0;
  do
    for round in 0 1 2 3 4 5 6 7 8 9;
      do
        CUDA_VISIBLE_DEVICES=0 python finetune.py \
        --max_seq_length 164 \
        --pt_task 5 \
        --ft_task ${ft_task} \
        --idrandom ${idrandom} \
        --ntasks 6 \
        --seed ${seed[$round]} \
        --baseline 'lora' \
        --finetune_type 'DoMIX' \
        --epoch 15 \
        --mergeratio_lr 3e-4 \
        --lr 3e-4 \
        --Mixer_weight_decay 0.0 \
        --ngpu 4 \
        --per_device_train_batch_size 16 \
        --learning_rate 5e-4 \
        --project_name 'ContinualDAP_Finetune' \
        --wandb
    done
  done
done
