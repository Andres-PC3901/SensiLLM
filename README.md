# SensiLLM — Sensitivity-Aware LLM Pruning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow)
![Status](https://img.shields.io/badge/Status-Experimental-orange)

**SensiLLM** is an experimental framework for pruning Large Language Models (LLMs) without retraining, based on weight magnitude, input activation and output sensitivity.

The objective is to identify and remove parameters that contribute the least to the model's predictive behavior while preserving its original capabilities as much as possible.

Unlike conventional magnitude-based pruning, SensiLLM considers not only the numerical value of a weight but also its activity and estimated influence on the model's output distribution.

## Features

- Unstructured weight pruning.
- No retraining or fine-tuning required.
- No updates to surviving weights.
- Activation-aware importance scoring.
- Fisher-inspired sensitivity estimation.
- Global parameter importance ranking.
- Automatic sparsity search.
- Original vs. pruned model evaluation.
- Hugging Face model export.
- CUDA support (a CPU path exists but has not been tested).
- Interactive command-line interface.

## Methodology

SensiLLM assigns an importance score to each eligible weight using three components:

$$
S_{ij}=|W_{ij}|\cdot A_j\cdot G_i
$$

Where:

- $W_{ij}$: original weight.
- $A_j$: root mean square (RMS) activation of the input channel.
- $G_i$: estimated sensitivity of the output channel.
- $S_{ij}$: resulting importance score.

Weights with the lowest importance scores are set to zero.

### Input activation

Input activity is estimated using a calibration dataset:

$$
A_j=\sqrt{\mathbb{E}[x_j^2]}
$$

This helps distinguish frequently active input channels from those with limited contribution.

### Output sensitivity

Output sensitivity is estimated through gradients obtained by sampling from the model's predicted probability distribution:

$$
G_i=\sqrt{\mathbb{E}\left[
\left(
\frac{\partial \log p_\theta(\tilde{y}|x)}
{\partial h_i}
\right)^2
\right]}
$$

Where sampled targets follow the original model distribution:

$$
\tilde{y}\sim p_\theta(y|x)
$$

This provides a Fisher-inspired approximation of output sensitivity without requiring labeled training data.

Gradients are used exclusively to measure sensitivity. No optimizer is involved, and no gradient-based parameter updates are performed.

### Theoretical interpretation

The importance score can be interpreted as a factorized approximation of diagonal Fisher-based weight saliency:

$$
F_{ij}\approx
\mathbb{E}[x_j^2]\,
\mathbb{E}[g_i^2]
$$

Therefore:

$$
S_{ij}\approx |W_{ij}|\sqrt{F_{ij}}
$$

This approximation does not explicitly model correlations between input activations and output gradients or interactions between different parameters.

## Pruning pipeline

```mermaid
flowchart TD
    A[Original LLM] --> B[Baseline evaluation]
    A --> C[Calibration dataset]
    C --> D[Input activation measurement]
    C --> E[Output sensitivity estimation]
    D --> F[Importance scoring]
    E --> F
    A --> F
    F --> G[Global threshold selection]
    G --> H[Zero low-importance weights]
    H --> I[Evaluate pruned model]
    B --> I
    I --> J{Quality requirements met?}
    J -->|Yes| K[Accept pruning level]
    J -->|No| L[Reduce pruning level]
    L --> G
    K --> M[Export model]
```

Importance statistics are calculated once from the original model and reused during the sparsity search.

Each pruning attempt starts from the original weights, avoiding cumulative modifications between experiments.

## Comparison with existing approaches

| Method | Weight magnitude | Input activity | Output sensitivity |
|---|---|---|---|
| Magnitude Pruning | Yes | No | No |
| Wanda | Yes | Yes | No |
| SensiLLM | Yes | Yes | Yes |

SensiLLM explores a combination of activation-aware pruning and Fisher-inspired sensitivity estimation. Its theoretical foundations are related to established approaches such as Optimal Brain Damage and Fisher-based parameter importance estimation.

The potential methodological novelty and advantages of this specific formulation remain subject to further experimental validation and comparison with existing approaches.

## Installation

### Requirements

- Python
- PyTorch
- Hugging Face Transformers
- Sufficient RAM or VRAM to load and evaluate the selected model
- CUDA-compatible GPU recommended

On Windows with an NVIDIA GPU, run `install.bat` once (creates `.venv` from `requirements.txt`, about 3 GB of downloads). On other systems:

```bash
pip install -r requirements.txt
```

Tested with Python 3.13, PyTorch 2.11 (CUDA 12.8) and Transformers 5.27.

## Project structure

```text
.
├── sensillm.py
├── SensiLLM.bat
├── install.bat
├── requirements.txt
├── questions.json
├── texts/        (add your own .txt files)
├── models/       (local and exported models, not versioned)
├── results/    (experiment history, not versioned)
├── LICENSE
└── README.md
```

The `questions.json` file is optional.

## Usage

### Interactive mode

```bash
python sensillm.py
```

On Windows, if the batch launcher is available:

```bat
SensiLLM.bat
```

The interactive interface allows users to:

1. Select a model.
2. Apply a specific pruning percentage.
3. Automatically search for an acceptable pruning level.
4. Save the pruned model.
5. Compare original and pruned text generation.
6. Configure evaluation requirements.

### Apply a specific pruning percentage

```bash
python sensillm.py --model HuggingFaceTB/SmolLM2-135M --pct 10   # downloads the model
```

### Automatic pruning search

```bash
python sensillm.py --model Qwen/Qwen2.5-0.5B --auto
```

### Save a pruned model

```bash
python sensillm.py --model Qwen/Qwen2.5-0.5B --pct 10 --save
```

### Configure evaluation requirements

```bash
python sensillm.py --model Qwen/Qwen2.5-0.5B --auto --min-agreement 98 --tolerance 0
```

## Command-line arguments

| Argument | Description | Default |
|---|---|---|
| `--model` | Local model path or Hugging Face model ID | Interactive selection |
| `--pct` | Target pruning percentage | 10% |
| `--auto` | Enable automatic pruning search | Disabled |
| `--save` | Export the pruned model | Disabled |
| `--min-agreement` | Minimum token prediction agreement | 95% |
| `--tolerance` | Maximum permitted loss of question accuracy counts | 0 |

## Calibration dataset

Place one or more plain-text (UTF-8) files of at least 100,000 characters inside the `texts/` directory. **No texts are distributed with this repository**, so your numbers will differ from the ones below.

```text
texts/
├── general.txt
├── mathematics.txt
├── programming.txt
└── reasoning.txt
```

A diverse calibration corpus is recommended to capture different activation patterns and model behaviors.

The current implementation extracts calibration and evaluation sequences from different positions within the supplied text files.

For rigorous benchmarking, independent calibration, validation and test datasets should be used.

## Model evaluation

SensiLLM evaluates the pruned model against the original model using multiple criteria.

| Metric | Default acceptance criterion |
|---|---|
| Top-1 token prediction agreement | At least 95% |
| Mean relative cross-entropy increase | At most 0.5% |
| Maximum relative cross-entropy increase | At most 1% |
| Question accuracy count losses | 0 |

Question-based evaluation is performed when the optional `questions.json` file is available.

A pruning configuration is accepted only when all evaluation segments satisfy the configured requirements.

These metrics measure behavioral preservation on the selected evaluation data. They do not guarantee that all original model capabilities are preserved.

## Automatic sparsity search

SensiLLM includes a binary-search mechanism to estimate the highest acceptable pruning percentage within the configured search interval.

The current implementation searches between 0% and 40%.

This approach reduces the number of evaluations required compared with an exhaustive search.

However, it assumes approximately monotonic quality degradation and does not guarantee finding the global maximum acceptable sparsity.

## Experimental results

Measured on an RTX 3060 (12 GB). "Agreement" is the share of positions where the pruned model predicts the same next token as the original, on three held-out text segments. Test texts: about 1 MB each of English science, Spanish science, code, Spanish encyclopedia and Spanish novels.

| Model | Pruned | Agreement (3 segments) | Passes default criteria |
|---|---:|---|---|
| SmolLM2-135M | 10% | 95.69 / 95.46 / 95.48 | Yes |
| SmolLM2-135M | 20% | about 86.6 (worst) | No |
| Qwen2.5-0.5B | 10% | 96.01 / 95.79 / 95.94 | No: loses 1 concept question in one segment |
| Qwen2.5-7B (A100, separate script, masked in memory) | 15% | 95.80 / 95.84 / 95.92 | Yes |

**The result depends on the texts.** With the same program and model, using a single novel file for calibration and testing, SmolLM2 at 10% failed (agreement 94.98–95.69%, 1–3 concept questions lost).

### Comparison on SmolLM2-135M only (worst segment agreement)

| Pruned | SensiLLM score | Wanda | SparseGPT |
|---:|---:|---:|---:|
| 5% | 98.4 | 97.6 | 97.8 |
| 10% | 95.5 | 93.4 | 94.0 |
| 20% | 86.6 | 81.9 | 84.0 |
| 30% | 74.6 | 66.7 | 70.8 |

Read this table with care: Wanda and SparseGPT were **re-implemented for this experiment** (not the official code, not included here), only one model was compared, the calibration set was small (about 5k tokens; SparseGPT with 80k tokens reached 94.5 at 10%), and the metric is the one this project optimizes for. It is not evidence of superiority in general.

## Model export

Pruned models are exported using the standard Hugging Face Transformers format:

```text
models/
└── model-name-pruned-10.0/
    ├── config.json
    ├── model.safetensors
    └── tokenizer files
```

Exported models retain their original architecture and tensor dimensions.

They can be loaded using standard Transformers interfaces.

## Important limitations

SensiLLM currently implements **unstructured sparsity**, not structural model compression.

Setting parameters to zero does not automatically reduce:

- Model file size.
- GPU memory consumption.
- Dense matrix multiplication cost.
- Inference latency.

Actual computational and storage improvements require compatible sparse representations, specialized kernels or additional compression techniques.

Other limitations include:

- The automatic search accepts a percentage using the same segments it reports, so the maximum it finds is optimistic.
- Sensitivity estimates depend on the calibration dataset.
- The importance metric uses a factorized approximation.
- Parameter interactions are not explicitly modeled.
- Model architecture compatibility is limited.
- Sensitivity estimation requires backward passes.
- Preserving token predictions does not guarantee preservation of reasoning or instruction-following capabilities.

## Roadmap

- [x] Magnitude-aware importance scoring.
- [x] Input activation measurement.
- [x] Fisher-inspired output sensitivity.
- [x] Global unstructured pruning.
- [x] Automatic sparsity search.
- [x] Hugging Face model export.
- [x] Original vs. pruned model comparison.
- [ ] Independent benchmark datasets.
- [ ] Perplexity and downstream task benchmarking.
- [ ] Comparison against official Wanda and SparseGPT implementations on several models.
- [ ] Importance metric ablation studies.
- [ ] Layer-wise sparsity analysis.
- [ ] Structured pruning.
- [ ] N:M sparsity support.
- [ ] Sparse model serialization.
- [ ] Sparse inference acceleration.
- [ ] Integration with quantization.
- [ ] Multi-GPU support.
- [ ] Technical research paper.

## Related research

SensiLLM is related to established research in neural network pruning and second-order parameter importance estimation.

- [Optimal Brain Damage — LeCun et al.](https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Paper.pdf)
- [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774)
- [Wanda: A Simple and Effective Pruning Approach for Large Language Models](https://arxiv.org/abs/2306.11695)
- [Optimizing Neural Networks with Kronecker-factored Approximate Curvature](https://arxiv.org/abs/1503.05671)

## Research status

SensiLLM is an experimental research project investigating how activation statistics and probabilistic sensitivity estimation can be combined to identify redundant parameters in pretrained language models.

Its central research question is:

> Can language model parameters be removed based on their estimated functional importance, without retraining or modifying the surviving weights?

Further experiments are required to establish its effectiveness, scalability and potential advantages over existing methods.

## Author

**Juan Andres Gutierrez Martinez**

Independent research and development in artificial intelligence, neural networks and large language model optimization.

---

**SensiLLM — Preserve behavior. Remove redundancy.**

## License

Code is released under the MIT License (see `LICENSE`).