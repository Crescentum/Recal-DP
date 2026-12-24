# -*- coding: utf-8 -*-
"""
MuJoCo Physical Perturbation Wrapper for Closed-Loop Failure Recovery Evaluation.
Supports deterministic, seed-reproducible physics-defined perturbations (zero controller-state dependency):
  1. 'slip'       : Early intra-stage lift slip — forces gripper open for K_slip=8 steps once target object
                    rises >= 3.5 cm above initial elevation.
  2. 'late_slip'  : Post-transition pre-insertion slip — triggers after stage transition into precision
                    transport/hanging:
                      * ToolHang (len(obs)>=50): after frame is assembled (obs[42]>0.5) AND tool (obs[30])
                        is lifted >= 10 cm toward the elevated frame hook (Stage 3).
                      * Square/Can (len(obs)<50): after nut/can is lifted >= 3.5 cm above settled table height
                        AND transported >= 16 cm horizontally toward the target peg (Stage 3).
  3. 'multi_slip' : Compound two-drop perturbation within the same episode:
                      * ToolHang: frame slip (>=3.5 cm lift) in Subgoal 1 + tool slip (>=10 cm lift) in Subgoal 2.
                      * Square/Can: early lift slip (>=3.5 cm) + second transport slip (>=10 cm xy travel after re-grasp).
  4. 'impulse'    : Horizontal displacement impulse (dx, dy) when lifted.
"""

from typing import List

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
        assert mode in ("none", "slip", "late_slip", "multi_slip", "impulse"), (
            f"Unknown perturbation mode: {mode}"
        )
        self.mode = mode
        self.slip_duration = int(slip_duration)
        self.lift_thresh_dz = float(lift_thresh_dz)
        self.impulse_xy = float(impulse_xy)
        self.obj_z_index = int(obj_z_index)

        self.init_obj_z = None
        self.min_obj_z = None
        self.init_obj_xy = None
        self.min_tool_z = None
        self.perturbed_this_ep = False
        self.second_perturbed = False
        self.slip_steps_remaining = 0
        self.perturbation_step = -1
        self.perturbation_steps: List[int] = []
        self.step_count = 0

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self.init_obj_z = float(obs[self.obj_z_index])
        self.min_obj_z = float(obs[self.obj_z_index])
        self.init_obj_xy = np.array(obs[0:2], dtype=np.float64)
        self.min_tool_z = float(obs[30]) if len(obs) >= 50 else None
        self.perturbed_this_ep = False
        self.second_perturbed = False
        self.slip_steps_remaining = 0
        self.perturbation_step = -1
        self.perturbation_steps = []
        self.step_count = 0
        return obs

    def _trigger_slip(self):
        self.perturbed_this_ep = True
        if self.perturbation_step < 0:
            self.perturbation_step = self.step_count
        self.perturbation_steps.append(self.step_count)
        self.slip_steps_remaining = self.slip_duration

    def step(self, action: np.ndarray):
        action = np.array(action, dtype=np.float32, copy=True)
        self.step_count += 1

        if self.slip_steps_remaining > 0:
            action[:3] = np.array([0.0, 0.0, 0.20], dtype=np.float32)
            action[3:6] = 0.0
            action[-1] = -1.0  # Open gripper in robosuite OSC_POSE
            self.slip_steps_remaining -= 1

        obs, reward, done, info = self.env.step(action)
        obj_z = float(obs[self.obj_z_index])
        if self.min_obj_z is not None and self.step_count <= 20:
            self.min_obj_z = min(self.min_obj_z, obj_z)
        is_tool_hang = len(obs) >= 50
        if is_tool_hang and self.min_tool_z is not None and obs[42] < 0.5:
            self.min_tool_z = min(self.min_tool_z, float(obs[30]))

        if self.mode == "slip":
            if (
                (not self.perturbed_this_ep)
                and self.init_obj_z is not None
                and (obj_z - self.init_obj_z) >= self.lift_thresh_dz
            ):
                self._trigger_slip()

        elif self.mode == "impulse":
            if (
                (not self.perturbed_this_ep)
                and self.init_obj_z is not None
                and (obj_z - self.init_obj_z) >= self.lift_thresh_dz
            ):
                self.perturbed_this_ep = True
                self.perturbation_step = self.step_count
                self.perturbation_steps.append(self.step_count)
                try:
                    sim = self.env.env.sim
                    sim.data.qpos[-7] += self.impulse_xy
                    sim.data.qpos[-6] -= self.impulse_xy * 0.5
                    sim.forward()
                    obs = self.env.get_observation()
                except Exception:
                    self.slip_steps_remaining = max(3, self.slip_duration // 2)

        elif self.mode == "late_slip":
            if not self.perturbed_this_ep:
                if is_tool_hang:
                    # Stage 3: Frame assembled on stand + Tool lifted >= 10 cm toward frame hook
                    frame_assembled = float(obs[42]) > 0.5
                    tool_dz = float(obs[30]) - float(
                        self.min_tool_z if self.min_tool_z is not None else obs[30]
                    )
                    if frame_assembled and tool_dz >= 0.10:
                        self._trigger_slip()
                else:
                    # Stage 3: Nut lifted above settled table height + transported >= 16 cm horizontally toward peg
                    base_z = self.min_obj_z if self.min_obj_z is not None else self.init_obj_z
                    xy_travel = float(
                        np.linalg.norm(np.asarray(obs[0:2], dtype=np.float64) - self.init_obj_xy)
                    )
                    if base_z is not None and (obj_z - base_z) >= 0.035 and xy_travel >= 0.16:
                        self._trigger_slip()

        elif self.mode == "multi_slip":
            if not self.perturbed_this_ep:
                # 1st slip: initial early lift (identical to 'slip')
                if self.init_obj_z is not None and (obj_z - self.init_obj_z) >= self.lift_thresh_dz:
                    self._trigger_slip()
            elif (
                (not self.second_perturbed)
                and self.slip_steps_remaining == 0
                and (self.step_count - self.perturbation_steps[-1]) >= 45
            ):
                # 2nd slip: Subgoal-2 tool lift on ToolHang, or post-regrasp transport on Square
                if is_tool_hang:
                    frame_assembled = float(obs[42]) > 0.5
                    tool_dz = float(obs[30]) - float(
                        self.min_tool_z if self.min_tool_z is not None else obs[30]
                    )
                    if frame_assembled and tool_dz >= 0.10:
                        self.second_perturbed = True
                        self._trigger_slip()
                else:
                    base_z = self.min_obj_z if self.min_obj_z is not None else self.init_obj_z
                    xy_travel = float(
                        np.linalg.norm(np.asarray(obs[0:2], dtype=np.float64) - self.init_obj_xy)
                    )
                    if base_z is not None and (obj_z - base_z) >= 0.035 and xy_travel >= 0.14:
                        self.second_perturbed = True
                        self._trigger_slip()

        info = dict(info) if info is not None else {}
        info["perturbed"] = self.perturbed_this_ep
        info["perturbation_step"] = self.perturbation_step
        info["perturbation_steps"] = list(self.perturbation_steps)
        info["num_perturbations"] = len(self.perturbation_steps)
        info["slip_active"] = self.slip_steps_remaining > 0
        return obs, reward, done, info
