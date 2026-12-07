# -*- coding: utf-8 -*-
"""
[Member D - Task D1]
MuJoCo Physical Perturbation Wrapper for Closed-Loop Failure Recovery Evaluation.
Supports two deterministic, seed-reproducible mid-trajectory perturbations during Stage 2 (Transport):
  1. 'slip'    : Forces gripper open (action[-1] = -1.0) for K_slip=8 steps after object is lifted,
                 causing the nut/can to drop back onto the table.
  2. 'impulse' : Applies a horizontal displacement impulse (dx, dy) to the object when lifted.
"""
import gym
import numpy as np


class PerturbationEnvWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        mode: str = "none",
        slip_duration: int = 8,
        lift_thresh_dz: float = 0.035,
        impulse_xy: float = 0.035,
        obj_z_index: int = 2,
    ):
        super().__init__(env)
        assert mode in ("none", "slip", "impulse"), f"Unknown perturbation mode: {mode}"
        self.mode = mode
        self.slip_duration = slip_duration
        self.lift_thresh_dz = lift_thresh_dz
        self.impulse_xy = impulse_xy
        self.obj_z_index = int(obj_z_index)

        self.init_obj_z = None
        self.perturbed_this_ep = False
        self.slip_steps_remaining = 0
        self.perturbation_step = -1
        self.step_count = 0

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self.init_obj_z = float(obs[self.obj_z_index])  # obs[0:3] is object xyz in RobomimicLowdimWrapper
        self.perturbed_this_ep = False
        self.slip_steps_remaining = 0
        self.perturbation_step = -1
        self.step_count = 0
        return obs

    def step(self, action: np.ndarray):
        action = np.array(action, dtype=np.float32, copy=True)
        self.step_count += 1

        # Override gripper to open + gentle upward release during active slip window
        # (simulates clean grip loss so object drops onto table rather than being batted off-table)
        if self.slip_steps_remaining > 0:
            action[:3] = np.array([0.0, 0.0, 0.20], dtype=np.float32)
            action[3:6] = 0.0
            action[-1] = -1.0  # Open gripper in robosuite OSC_POSE
            self.slip_steps_remaining -= 1

        obs, reward, done, info = self.env.step(action)
        obj_z = float(obs[self.obj_z_index])

        # Trigger once per episode when the object has been lifted well above table during Stage 2
        if (
            self.mode != "none"
            and not self.perturbed_this_ep
            and self.init_obj_z is not None
            and (obj_z - self.init_obj_z) >= self.lift_thresh_dz
        ):
            self.perturbed_this_ep = True
            self.perturbation_step = self.step_count
            if self.mode == "slip":
                self.slip_steps_remaining = self.slip_duration
            elif self.mode == "impulse":
                # Nudge object horizontally in MuJoCo qpos if accessible, else via open-gripper jolt
                try:
                    sim = self.env.env.sim
                    sim.data.qpos[-7] += self.impulse_xy
                    sim.data.qpos[-6] -= self.impulse_xy * 0.5
                    sim.forward()
                    obs = self.env.get_observation()
                except Exception:
                    self.slip_steps_remaining = max(3, self.slip_duration // 2)

        info = dict(info) if info is not None else {}
        info["perturbed"] = self.perturbed_this_ep
        info["perturbation_step"] = self.perturbation_step
        info["slip_active"] = self.slip_steps_remaining > 0
        return obs, reward, done, info
