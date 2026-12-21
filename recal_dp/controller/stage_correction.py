"""Independent intervention controls for the Stage-DP recovery ablation."""
from collections import deque

import numpy as np
import torch

from recal_dp.controller.hierarchical_controller import (
    HierarchicalController, VisualHierarchicalController,
)


class SurpriseGate:
    """A rising edge on causal k=8 surprise, with a refractory period."""

    def __init__(self, threshold, cooldown=24):
        self.threshold = threshold
        self.cooldown = cooldown
        self.above = False
        self.ready = 0

    def update(self, t, score):
        if not np.isfinite(score):
            raise ValueError("Non-finite WM surprise")
        # k=8 requires ten observations and eight past commands.
        high = t >= 9 and score >= self.threshold
        fire = high and not self.above and t >= self.ready
        self.above = high
        if fire:
            self.ready = t + self.cooldown
        return fire


def oracle_time(t, slip_step, remaining, duration=8):
    """The first decision after the last forced action, exactly once per slip."""
    return slip_step >= 0 and t == slip_step + duration and remaining == 0


class RecoveryMixin:
    """Intercept the existing FSM after its update, before the chunk is sampled."""

    def _query_high_level(self, *inputs):
        prediction = super()._query_high_level(*inputs)
        self.floor_probs = prediction[2]
        return prediction

    def decide(self, obs, t, fire, correct, min_mass, *, force_one=False):
        self.force_one = force_one
        self.fire = fire
        self.correct = correct
        self.min_mass = min_mass
        self.intervention = None
        action, _ = self.step(obs, t)
        return action, self.intervention

    def _update_stage_and_check_abort(self, obs, t):
        s, progress, event = super()._update_stage_and_check_abort(obs, t)
        if not self.fire:
            return s, progress, event

        dropped = len(self.action_queue)
        self.action_queue.clear()
        floor = self.stage_floor
        prior = np.asarray(self.floor_probs[floor:s])
        mass = float(prior.sum())
        candidate = int(floor + prior.argmax()) if prior.size and mass >= self.min_mass else s
        if self.force_one:
            candidate = max(floor, s - 1)
        target = candidate if self.correct else s
        self.intervention = dict(t=t, dropped=dropped, before=s, after=target,
                                 floor=floor, prior_mass=mass, candidate=candidate,
                                 floor_probs=np.asarray(self.floor_probs).tolist(),
                                 fsm_event=event)
        if target != s:
            self.current_stage = target
            self.completed_mask[target:] = 0
            self.mask_history[-1] = self.completed_mask.copy()
            self.stage_timer = self.drop_counter = 0
            self.peak_progress_in_stage = 0.
            self.ema_progress = 0.05
            if hasattr(self, "min_gw_in_stage"):
                self.min_gw_in_stage = 1.
            self.retry_count += 1
            event = "reanchor"
        else:
            event = "abort"
        self.episode_log[-1].update(stage=target, event=event, ema_progress=self.ema_progress)
        return target, self.ema_progress, event


class LowdimRecovery(RecoveryMixin, HierarchicalController):
    pass


class VisualRecovery(RecoveryMixin, VisualHierarchicalController):
    pass


class VanillaController:
    """Use the baseline's native sampler with the same two frames and FIFO."""

    def __init__(self, policy, device):
        self.policy = policy
        self.device = device
        self.history = deque(maxlen=2)
        self.action_queue = deque()

    def reset(self):
        self.history.clear()
        self.action_queue.clear()

    def decide(self, obs, t, fire, correct, min_mass):
        if correct:
            raise ValueError("Vanilla DP has no stage to correct")
        frame = obs if isinstance(obs, dict) else {"obs": obs}
        if not self.history:
            self.history.append(frame)
        self.history.append(frame)
        intervention = None
        if fire:
            intervention = dict(t=t, dropped=len(self.action_queue), before=None, after=None)
            self.action_queue.clear()
        if not self.action_queue:
            batch = {k: torch.as_tensor(np.stack([f[k] for f in self.history]),
                                        device=self.device, dtype=torch.float32)[None]
                     for k in frame}
            pred = self.policy.predict_action(batch)
            chunk = pred["action"] if isinstance(pred, dict) else pred
            self.action_queue.extend(chunk.squeeze(0).cpu().numpy())
        return self.action_queue.popleft(), intervention
