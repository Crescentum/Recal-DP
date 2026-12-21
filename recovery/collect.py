"""Primitives for real and counterfactual policy rollouts."""
from collections import deque
import json

import numpy as np
import torch

KS = (1, 4, 8)


def write_json(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def sample(policy, hist, device):
    frames = [o if isinstance(o, dict) else {"obs": o} for o in hist]
    batch = {k: torch.as_tensor(np.stack([o[k] for o in frames]), device=device,
                                dtype=torch.float32)[None] for k in frames[0]}
    pred = policy.predict_action(batch)
    pred = pred["action"] if isinstance(pred, dict) else pred
    acts = pred[0].cpu().numpy().copy()
    if acts.shape != (8, 7) or not np.isfinite(acts).all():
        raise ValueError("Invalid policy output")
    return acts


def features(obs, encoder, device):
    if encoder is None:
        return obs[:-9].astype(np.float32), obs[-9:].astype(np.float32)
    from recal_dp.train_world_model import extract_visual_keypoints_batch
    images = [torch.from_numpy(obs[k])[None].to(device)
              for k in ("agentview_rgb", "eye_in_hand_rgb")]
    v = extract_visual_keypoints_batch(encoder, *images)[0].cpu().numpy()
    return v, obs["proprio"]


def step(env, cmd, visual):
    if visual:
        _, _, done, info = env.step(cmd.copy())
        return env.extract_visual_obs(info["obs_dict"]), bool(done), bool(info["success"])
    obs, reward, done, _ = env.step(cmd.copy())
    return obs, bool(done), bool(reward >= 1.)


def branch(env, policy, hist, initial, tail_rng, limit, encoder, device, capture):
    h = deque(hist, maxlen=2)
    q = deque(initial)
    torch.cuda.set_rng_state(tail_rng)
    targets = {}
    for j in range(1, limit+1):
        if not q:
            q.extend(sample(policy, h, device))
        obs, done, ok = step(env, q.popleft(), encoder is not None)
        h.append(obs)
        if capture and j in KS:
            targets[j] = np.concatenate(features(obs, encoder, device))
        if done or ok:
            break
    return dict(success=ok, steps_from_fork=j), targets
