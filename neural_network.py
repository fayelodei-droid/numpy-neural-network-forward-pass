import numpy as np


def validate_network_inputs(X, W1, b1, W2, b2):
    X = np.asarray(X, dtype=float)
    W1 = np.asarray(W1, dtype=float)
    b1 = np.asarray(b1, dtype=float)
    W2 = np.asarray(W2, dtype=float)
    b2 = np.asarray(b2, dtype=float)

    if X.ndim != 2 or W1.ndim != 2 or W2.ndim != 2:
        raise ValueError("X and weight matrices must be two-dimensional.")
    if b1.ndim != 1 or b2.ndim != 1:
        raise ValueError("Bias vectors must be one-dimensional.")
    if X.size == 0 or W1.size == 0 or W2.size == 0 or b1.size == 0 or b2.size == 0:
        raise ValueError("Inputs must not be empty.")

    X_finite = np.all(np.isfinite(X))
    W1_finite = np.all(np.isfinite(W1))
    b1_finite = np.all(np.isfinite(b1))
    W2_finite = np.all(np.isfinite(W2))
    b2_finite = np.all(np.isfinite(b2))
    if not all([X_finite, W1_finite, b1_finite, W2_finite, b2_finite]):
        raise ValueError("Inputs must contain finite values.")

    if X.shape[1] != W1.shape[0]:
        raise ValueError("Incompatible input dimensions.")
    if W1.shape[1] != b1.shape[0]:
        raise ValueError("Incompatible hidden bias dimensions.")
    if W1.shape[1] != W2.shape[0]:
        raise ValueError("Incompatible hidden layer dimensions.")
    if W2.shape[1] != b2.shape[0]:
        raise ValueError("Incompatible output bias dimensions.")
    return X, W1, b1, W2, b2


def dense_layer(X, W, b):
    matrix_product = X @ W
    output = matrix_product + b
    return output


def relu(Z):
    relu_activation = np.maximum(Z, 0)
    return relu_activation


def softmax(Z):
    max_value = np.max(Z, axis=1, keepdims=True)
    exp = np.exp(Z - max_value)
    sum_exp = np.sum(exp, axis=1, keepdims=True)
    exp_normalized = exp / sum_exp
    return exp_normalized


def predict_classes(probabilities):
    max_index = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)
    result = {
        "predictions": max_index,
        "confidence": confidence
    }
    return result


def forward_pass(X, W1, b1, W2, b2):
    X, W1, b1, W2, b2 = validate_network_inputs(X, W1, b1, W2, b2)
    dense_Z1 = dense_layer(X, W1, b1)
    relu_H = relu(dense_Z1)
    dense_Z2 = dense_layer(relu_H, W2, b2)
    probability = softmax(dense_Z2)
    predictions = predict_classes(probability)
    result = {
        "input_shape": X.shape,
        "hidden_linear_output": dense_Z1,
        "hidden_activation": relu_H,
        "logits": dense_Z2,
        "probabilities": probability,
        "predictions": predictions["predictions"],
        "confidence": predictions["confidence"],
        "output_shape": probability.shape
    }
    return result
