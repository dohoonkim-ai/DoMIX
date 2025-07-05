#!/bin/bash

seed=(0 1 2 3 4 5 6 7 8 9)

pt_task=5

baseline=('ncl' 'das' 'ewc' 'distill')

for idrandom in 0;
do
  for ft_task in 0 1 2 3 4 5;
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
        --baseline 'ncl' \
        --finetune_type 'lora' \
        --lora_r 48 \
        --lora_alpha 96 \
        --epoch 15 \
        --lr 5e-5 \
        --ngpu 4 \
        --per_device_train_batch_size 64 \
        --learning_rate 1e-4 \
        --project_name 'ContinualDAP_Finetune' \
        --wandb
    done
  done
done
