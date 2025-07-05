import torch
import math
import torch.nn as nn
import avalanche.models as am
import torch.nn.functional as F

from torch.autograd import Variable
from torch import Tensor
from torch.nn import init
from torch.nn.parameter import Parameter
from typing import Optional
from avalanche.benchmarks.scenarios import CLExperience

class PretrainingMultiTaskClassifier(am.MultiTaskModule):

    def __init__(self, in_features, initial_out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.bias_ = bias
        self.initial_out_features = initial_out_features
        self.classifiers = nn.ModuleDict({'0': nn.Linear(
            in_features=in_features, out_features=initial_out_features, bias=bias)})

    def adaptation(self, num_class, task_label):
        if str(task_label) not in self.classifiers:
            self.classifiers[str(task_label)] = nn.Linear(
                in_features=self.in_features, out_features=self.initial_out_features, bias=self.bias_)

    def forward_single_task(self, x: Tensor, task_label: int) -> Tensor:
        return self.classifiers[str(task_label)](x.to(dtype=torch.float32))


class MultiTaskClassifier(am.MultiTaskModule):

    def __init__(self, in_features, initial_out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.bias = bias
        self.classifiers = nn.ModuleDict({'0': nn.Linear(
            in_features=in_features, out_features=initial_out_features, bias=bias)})

    def adaptation(self, num_class, task_label):
        if str(task_label) not in self.classifiers:
            self.classifiers[str(task_label)] = nn.Linear(
                in_features=self.in_features, out_features=num_class, bias=self.bias)

    def forward_single_task(self, x: Tensor, task_label: int) -> Tensor:
        return self.classifiers[str(task_label)](x)


class LoRALinear(am.MultiTaskModule):
    # LoRA implemented in a dense layer
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.,
        # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        config=None,
        **kwargs
    ):
        super().__init__()
        self.lora_alpha = lora_alpha
        # Optional dropout
        if lora_dropout > 0.:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = nn.Identity()
        # Mark the weight as unmerged
        self.merged = False
        self.loadFirst = False
        self.merge_weights = merge_weights

        self.weight = Parameter(torch.Tensor(
            out_features, in_features), requires_grad=False)
        self.bias = Parameter(torch.Tensor(out_features), requires_grad=False)

        self.fan_in_fan_out = fan_in_fan_out
        self.r = r
        self.in_features = in_features
        self.out_features = out_features
        self.config = config

        # Actual trainable parameters
        if self.r > 0:
            self.lora_As = nn.ParameterDict(
                {'0': nn.Parameter(self.weight.new_zeros((r, in_features)))})
            self.lora_Bs = nn.ParameterDict({'0': nn.Parameter(
                self.weight.new_zeros((out_features, r)))})
            self.scaling = self.lora_alpha / self.r
            # Freezing the pre-trained weight matrix
        else:
            self.lora_As = {}
            self.lora_Bs = {}
        self.init_lora('0')
        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)

    def reset_parameters(self, task_label):
        nn.Linear.reset_parameters(self)
        self.init_lora(task_label)

    def init_lora(self, task_label):
        if hasattr(self, 'lora_As'):
            # initialize A the same way as the default for nn.Linear and B to zero
            nn.init.kaiming_uniform_(self.lora_As[task_label], a=math.sqrt(5))
            nn.init.zeros_(self.lora_Bs[task_label])

    def adaptation(self, num_class, task_label):
        if str(task_label) not in self.lora_As:
            self.lora_As[str(task_label)] = nn.Parameter(
                self.weight.new_zeros((self.r, self.in_features)))
            self.lora_Bs[str(task_label)] = nn.Parameter(
                self.weight.new_zeros((self.out_features, self.r)))
            self.init_lora(str(task_label))


class MyLoRALinear(LoRALinear):
    def __init__(self,
                 in_features: int,
                 out_features: int,
                 r: int = 0,
                 lora_alpha: int = 1,
                 lora_dropout: float = 0,
                 fan_in_fan_out: bool = False,
                 merge_weights: bool = True,
                 config=None,
                 bias=True,
                 **kwargs):
        super().__init__(in_features, out_features, r, lora_alpha,
                         lora_dropout, fan_in_fan_out, merge_weights, config, **kwargs)
        self.in_features = in_features
        self.out_features = out_features

    def adaptation(self, num_class, task_label):
        super().adaptation(num_class, task_label)
                
    def forward_single_task(self, x: Tensor, task_label: int) -> Tensor:
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        if self.r > 0:
            if self.config.training_type == 'posttrain':
                result = F.linear(x, T(self.weight), bias=self.bias)
                result += (self.lora_dropout(x) @ self.lora_As[str(task_label)].transpose(0, 1)
                           @ self.lora_Bs[str(task_label)].transpose(0, 1)) * self.scaling
            elif self.config.training_type == 'finetune':
                if self.config.finetune_type == 'full':
                    if self.r > 0 and not self.merged:
                        if self.config.select_LoRA is not None:
                            self.weight.data += T(self.lora_Bs[str(self.config.select_LoRA)] @
                                            self.lora_As[str(self.config.select_LoRA)]) * self.scaling

                        else:
                            self.weight.data += T(self.lora_Bs[str(task_label)] @
                                            self.lora_As[str(task_label)]) * self.scaling
                        self.merged = True
                    result = F.linear(x, T(self.weight), bias=self.bias)
                elif self.config.finetune_type == 'lora48':
                    if self.r > 0 and not self.merged:
                        self.weight.data += T(self.lora_Bs_before[str(task_label)] @
                                            self.lora_As_before[str(task_label)]) * self.scaling
                        self.merged = True
                    result = F.linear(x, T(self.weight), bias=self.bias)
                    result = result + (self.lora_dropout(x) @ self.lora_As[str(task_label)].transpose(0, 1)
                            @ self.lora_Bs[str(task_label)].transpose(0, 1)) * self.scaling
                elif self.config.finetune_type == 'lora':
                    result = F.linear(x, T(self.weight), bias=self.bias)
                    result = result + (self.lora_dropout(x) @ self.lora_As[str(task_label)].transpose(0, 1)
                            @ self.lora_Bs[str(task_label)].transpose(0, 1)) * self.scaling
                elif 'DoMIX' in self.config.finetune_type:
                    result += (((self.lora_dropout(x) @ self.lora_As_cat.T) @ self.lora_Mixer.T) @ self.lora_Bs_cat.T) * self.scaling
                    return result
                        

            return result
        else:
            return F.linear(x, T(self.weight), bias=self.bias)



    def _apply(self, fn):
        for module in self.children():
            module._apply(fn)

        for param in self._parameters.values():
            if param is not None:
                # Variables stored in modules are graph leaves, and we don't
                # want to create copy nodes, so we have to unpack the data.
                param.data = fn(param.data)
                if param._grad is not None:
                    param._grad.data = fn(param._grad.data)

        for key, buf in self._buffers.items():
            if buf is not None:
                self._buffers[key] = fn(buf)

        self.weight.data = fn(self.weight.data)
        self.bias.data = fn(self.bias.data)
