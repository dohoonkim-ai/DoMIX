#!/bin/bash

baseline=('ncl' 'das' 'ewc' 'distill')

for idrandom in 0
do
  for pt_task in 0 1 2 3 4 5
  do
    python -m torch.distributed.launch --nproc_per_node 4 --use_env posttrain.py \
    --base_model_name_or_path "roberta-base" \
    --per_device_train_batch_size 64 \
    --max_seq_length 164 \
    --idrandom ${idrandom} \
    --ntasks 6 \
    --pt_task ${pt_task} \
    --baseline 'das' \
    --learning_rate 1e-4 \
    --ngpu 4 \
    --wandb
  done
done
