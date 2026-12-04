import numpy as np
from neural_network import forward_pass


def main():
    X = np.array([[1., 2., 3., 4.], [2., 1., 4., 3.], [3., 2., 1., 5.]])
    W1 = np.array([[.2, -.3, .5], [.4, .1, -.2], [-.5, .6, .3], [.1, -.4, .2]])
    b1 = np.array([.1, .2, -.1])
    W2 = np.array([[.3, -.2], [.5, .4], [-.1, .6]])
    b2 = np.array([.1, -.1])
    result = forward_pass(X, W1, b1, W2, b2)
    for key, value in result.items():
        print(f"{key}:\n{value}\n")


if __name__ == "__main__":
    main()
