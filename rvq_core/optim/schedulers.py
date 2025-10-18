import numpy as np


def get_warmup_cosine_schedule_fn(warmup_steps, total_steps, min_lr_scale=0.5, max_lr_scale=1.0):
    def lr_lambda(step):
        if step < warmup_steps:
            return max_lr_scale * (float(step) / float(max(1, warmup_steps)))
        else:
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
            return min_lr_scale + (max_lr_scale - min_lr_scale) * cosine
    return lr_lambda

