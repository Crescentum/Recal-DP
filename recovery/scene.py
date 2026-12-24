"""Isolate LIBERO scene sampling from previous episodes, resume order and condition."""

import hashlib
import random

import numpy as np
import torch


def new_visual_env(task, perturbation):
    # LIBERO changes model.body_pos on reset. mjSTATE_INTEGRATION omits these
    # static fixture transforms. Reuse the networks but never the simulator.
    from recal_dp.env.libero_adapter import LiberoRecoveryWrapper

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    return LiberoRecoveryWrapper(
        suite_name="libero_10",
        task_id=int(task[-1]),
        camera_size=128,
        use_camera_obs=True,
        perturbation=perturbation,
        perturb_duration=8,
        seed=0,
    )


def scene_hash(env):
    model = env.env.env.sim.model._model
    h = hashlib.sha256()
    for field in ("body_pos", "body_quat", "geom_pos", "geom_quat", "cam_pos", "cam_quat"):
        h.update(np.ascontiguousarray(getattr(model, field)).tobytes())
    return h.hexdigest()
