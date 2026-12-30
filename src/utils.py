import logging
import os
import random
import sys
import time

import numpy as np
import torch
from prettytable import PrettyTable

# The training entry points import these names from src.utils.
__all__ = ['logging', 'os', 'sys', 'time', 'torch', 'PrettyTable', 'same_seeds']


def same_seeds(seed):
    '''Set seed for reproduction'''
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_fact(path):
    '''
    Load (sub, rel, obj) from file 'path'.
    :param path: xxx.txt
    :return: fact list: [(s, r, o)]
    '''
    facts = []
    with open(path, 'r') as f:
        for line in f:
            line = line.split()
            s, r, o = line[0], line[1], line[2]
            facts.append((s, r, o))
    return facts


def triple_tensor(facts, device):
    return torch.as_tensor(facts, dtype=torch.long, device=device).reshape(-1, 3)


def training_edges(triples):
    h, r, t = triples.T
    return torch.stack((torch.cat((h, t)), torch.cat((t, h)))), torch.cat((r, r + 1))
