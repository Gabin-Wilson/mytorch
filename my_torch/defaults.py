import numpy as np

DTYPE = np.float32
PREDICT_BATCH_SIZE = 4096
# Array libraries a network can compute with. cupy (GPU) is optional and only used when asked.
BACKENDS = ("numpy", "cupy")
DEFAULT_BACKEND = "numpy"
# Smallest probability used by the log loss, so that a confident mistake costs a finite amount.
PROBA_FLOOR = 1e-12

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

SGD_MOMENTUM = 0.0
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8

# Training entries that a config may leave out. An empty early stopping table disables it.
VAL_RATIO = 0.1
LOSS = {"type": "softmax_cross_entropy"}
SCHEDULE = {"type": "constant"}
EARLY_STOPPING: dict[str, object] = {}
# Values of loss.class_weights resolved by the trainer from the training labels.
CLASS_WEIGHT_MODES = ("none", "balanced")
# Early stopping options when the table is not empty. Without a validation set, the training
# loss is monitored instead of a validation metric.
STOP_MONITOR = "val_loss"
STOP_MIN_DELTA = 0.0
STOP_RESTORE_BEST = True
FALLBACK_MONITOR = "train_loss"

# Version of the training checkpoint file: a checkpoint of another version is refused.
CHECKPOINT_FORMAT = 1

STEP_EVERY = 10
STEP_FACTOR = 0.5
PLATEAU_FACTOR = 0.5
PLATEAU_PATIENCE = 2
MIN_LR = 0.0
