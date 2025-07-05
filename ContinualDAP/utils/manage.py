import torch
import numpy as np
from typing import Optional, Any
from copy import deepcopy


def copy_weights(model, model_pretrained, data_idx=0):
    # Copy weights of pretrained model
    module_list = list(model_pretrained.modules())
    i = 0

    for module in model.roberta.modules():
        if 'Pooler' in str(type(module_list[i])):
            break

        if 'Linear' in str(type(module)):
            while True:
                i += 1
                if 'Linear' in str(type(module_list[i])):
                    break
            module.weight.data.copy_(module_list[i].weight.data)
            module.bias.data.copy_(module_list[i].bias.data)

        elif 'Embedding' in str(type(module)) and 'Roberta' not in str(type(module)):
            while True:
                i += 1
                if 'Embedding' in str(type(module_list[i])) and 'Roberta' not in str(type(module_list[i])):
                    break
            module.weight.data.copy_(module_list[i].weight.data)

        elif 'LayerNorm' in str(type(module)):
            while True:
                i += 1
                if 'LayerNorm' in str(type(module_list[i])):
                    break
            module.weight.data.copy_(module_list[i].weight.data)
            module.bias.data.copy_(module_list[i].bias.data)
            module.eval()