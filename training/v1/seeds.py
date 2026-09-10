"""Single seed entry point extends the existing research seed helper."""
import random
import numpy as np
import torch
from training.data import set_seed


def seed_worker(worker_id):
    seed=torch.initial_seed()%2**32
    np.random.seed(seed);random.seed(seed)


def seed_everything(seed, env=None):
    if not isinstance(seed,int) or not 0<=seed<2**32:raise ValueError('Invalid seed')
    set_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    generator=torch.Generator().manual_seed(seed)
    if env is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return dict(generator=generator,worker_init_fn=seed_worker)


def seed_list(values):
    seeds=[int(x) for x in values]
    if not seeds or len(set(seeds))!=len(seeds) or any(not 0<=s<2**32 for s in seeds):
        raise ValueError('Seeds must be unique nonnegative 32-bit integers')
    return seeds
