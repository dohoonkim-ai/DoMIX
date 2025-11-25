# DoMIX: Exploiting Domain Knowledge in Fine-Tuning

Official repository for the paper:  
[**"DoMIX: An Efficient Framework for Exploiting Domain Knowledge in Fine-Tuning" (ACL 2025 Main)**](https://arxiv.org/abs/2507.02302)

---

## Overview

DoMIX is a unified framework that enables efficient domain-adaptive pretraining and effective end-task fine-tuning by:

- Separately accumulating domain-specific knowledge using LoRA modules
- Exploiting domain knowledge via a diagonal bridge module during fine-tuning
- Achieving **state-of-the-art performance** in both continual domain adaptation and standard LLM fine-tuning

<p align="center">
  <img src="overallmethod.png" alt="DoMIX Framework" width="700"/>
</p>

---

## Project Structure

```
.
├── ContinualDAP/           # RoBERTa-based continual domain-adaptive pretraining
│   ├── posttrain.py        # DAP stage
│   ├── finetune.py         # End-task finetuning (DoMIX / Full / LoRA)
│   ├── scripts/            # Shell scripts for experiments
│   ├── environment.yml     # Clean environment
│   ├── environment_full.yml
│   └── requirements.txt
│
├── LLMFinetuning/          # LLaMA3, Gemma2-based LLM fine-tuning
│   ├── generate.py         # Generation script
│   ├── finetune.py         # Fine-tuning with DoMIX
│   ├── scripts/            # Shell scripts for experiments
│   ├── environment.yml
│   ├── environment_full.yml
│   └── requirements.txt
│
└── overallmethod.png       # DoMIX method illustration
```

---

## Installation

Each subproject has a separate environment.

### For Continual DAP (RoBERTa)

```bash
cd ContinualDAP
conda env create -f environment.yml        # or environment_full.yml 
conda activate domix_dap
```

### For LLM Fine-tuning (LLaMA3 / Gemma2)

```bash
cd LLMFinetuning
conda env create -f environment.yml         # or environment_full.yml
conda activate domix_llm
```

---

## Run Experiments

### Continual DAP (RoBERTa-based)

1. **Domain-Adaptive Pre-training**  
   (Separate LoRA modules per domain)

```bash
bash scripts/posttrain_lora.sh
```

2. **End-task Fine-tuning with DoMIX**

```bash
bash scripts/finetune_DoMIX.sh
```

---

### Standard LLM Fine-tuning (LLaMA3-based)

1. **Pre-train Math LoRA module**

```bash
bash scripts/llama3_MathLoRA.sh
```

2. **Fine-tune with DoMIX (2-step)**

```bash
bash scripts/llama3_DoMIX_fist2epochs.sh
bash scripts/llama3_DoMIX_last1epoch.sh
```

> Same flow applies for `Gemma2`, using corresponding scripts in `scripts/`.

---

## Results (Highlights)

| Setting         | Accuracy ↑ | Memory ↓ | Time ↓ |
|----------------|------------|----------|--------|
| Continual DAP  | ✅ Best    | -87%     | -58%   |
| LLM Fine-tuning| ✅ Best    | -18%     | -36%   |

(See full results in the [paper](https://arxiv.org/abs/2507.02302))

---

## Built Upon

This codebase is built upon the following open-source implementations:

- [DAS (ContinualLM)](https://github.com/UIC-Liu-Lab/ContinualLM)
- [LoRA-Dash (Subspace-Tuning)](https://github.com/Chongjie-Si/Subspace-Tuning)

We thank the authors for their great contributions.

---

<!-- ## Citation

```bibtex
@inproceedings{kim2025domix,
  title     = {DoMIX: An Efficient Framework for Exploiting Domain Knowledge in Fine-Tuning},
  author    = {Dohoon Kim and Donghun Kang and Taesup Moon},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL)},
  year      = {2025}
}
```

--- -->

## Contact

If you have any questions or issues, feel free to contact:  
[dohoon.kim@snu.ac.kr](mailto:dohoon.kim@snu.ac.kr)
