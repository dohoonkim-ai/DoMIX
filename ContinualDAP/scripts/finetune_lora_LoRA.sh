#!/bin/bash

seed=(0 1 2 3 4 5 6 7 8 9)

pt_task=5

baseline=('lora' 'lora_comb')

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
        --baseline 'lora_comb' \
        --finetune_type 'lora48' \
        --epoch 15 \
        --lr 5e-5 \
        --ngpu 4 \
        --per_device_train_batch_size 16 \
        --learning_rate 5e-4 \
        --project_name 'ContinualDAP_Finetune' \
        --wandb
    done
  done
done
