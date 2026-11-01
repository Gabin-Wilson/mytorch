import numpy as np

DTYPE = np.float32
PREDICT_BATCH_SIZE = 4096

DENSE_INIT = "xavier_uniform"
BIAS_INIT = "zeros"
# Weight initializer of a dense layer when the config does not give one, by following activation.
ACTIVATION_INITS = {
    "relu": "he_normal",
    "leaky_relu": "he_normal",
    "elu": "he_normal",
    "tanh": "xavier_uniform",
    "sigmoid": "xavier_uniform",
    "identity": "xavier_uniform",
}
NORMAL_STD = 0.01
UNIFORM_LIMIT = 0.05

LEAKY_RELU_ALPHA = 0.01
ELU_ALPHA = 1.0
