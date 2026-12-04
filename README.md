# NumPy Neural Network Forward Pass

A modular implementation of two-layer neural network inference from scratch using Python and NumPy, without deep learning frameworks.

## Overview

The project demonstrates batched inference, affine transformations, nonlinear activation, numerically stable probability normalization, input validation and automated testing. The example uses four input features, three hidden neurons and two output classes. The implementation also supports other compatible layer widths and batch sizes.

## Architecture

```text
Input X (3, 4)
    -> Dense: X @ W1 + b1 (3, 3)
    -> ReLU (3, 3)
    -> Dense: H @ W2 + b2 (3, 2)
    -> Stable Softmax (3, 2)
    -> Class predictions and confidence (3,)
```

Softmax subtracts the maximum logit in each row before exponentiation, preventing exponential overflow for ordinary finite logits. `keepdims=True` preserves dimensions for broadcasting.

## Project structure

```text
numpy-neural-network-forward-pass/
├── neural_network.py       # Core inference functions
├── test_neural_network.py  # Unit and integration tests
├── example.py              # Reproducible inference example
├── requirements.txt        # NumPy dependency
├── README.md
└── .gitignore
```

## Getting started

With Python 3.10+ installed, run these commands from the repository directory:

```bash
python3 -m venv .venv
source .venv/bin/activate  # macOS/Linux; Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python example.py
python -m unittest test_neural_network -v
```

## Example results

| Sample | Class 0 probability | Class 1 probability | Predicted class |
|---|---:|---:|---:|
| 1 | 0.276878 | 0.723122 | 1 |
| 2 | 0.188467 | 0.811533 | 1 |
| 3 | 0.340740 | 0.659260 | 1 |

The example uses fixed illustrative weights, not learned parameters. These probabilities are demonstration outputs, not evidence of predictive accuracy or calibration.

## Automated testing

18 unittest test methods cover array conversion, shape checks, empty and nonfinite inputs, layer compatibility, dense computation, ReLU, stable Softmax, class selection (including ties), complete forward-pass values, list inputs, invalid inputs and nonmutation. Run the command above to reproduce the checks.

## Scope and limitations

This is an educational inference-only implementation. It does not implement training, backpropagation, loss functions, optimization, or evaluation on a real dataset. Input validation checks finite input arrays, but extremely large finite values can still overflow in affine transformations; intermediate overflow is not explicitly handled. Confidence scores are maximum Softmax probabilities, not calibrated certainty estimates.
