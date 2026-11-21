import pickle
import numpy as np
import torch

latent = 64
conv_len = 32
emb_len = 12
fea_len = 0
half_length = 500
length = 2 * half_length + 1
max_t = 32


def save(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def load(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    return obj


def isna(x):
    return x != x


def isnotna(x):
    return x == x


def notnaor(x, y):
    if x == x: return x
    else: return y


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
