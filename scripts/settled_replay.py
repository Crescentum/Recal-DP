"""Save and restore the state needed to branch a LIBERO rollout."""

import random
from copy import deepcopy

import numpy as np


class ForkState:
    def __init__(self, env):
        import mujoco as mj

        self.source = env
        visual = hasattr(env, "extract_visual_obs")
        base = env.env.env if visual else env.env.env.env
        sim = base.sim
        model, data = sim.model._model, sim.data._data
        spec = mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mj.mj_stateSize(model, spec), dtype=np.float64)
        mj.mj_getState(model, data, state, spec)
        self.physics = model, data, state, spec
        self.fields = []

        def remember(obj, keys):
            self.fields.append((obj, {k: deepcopy(getattr(obj, k)) for k in keys}))

        if visual:
            remember(
                env,
                (
                    "step_count",
                    "perturb_triggered",
                    "perturbation_step",
                    "slip_steps_remaining",
                    "init_obj_z",
                    "target_pos_keys",
                ),
            )
        else:
            remember(
                env,
                (
                    "step_count",
                    "perturbed_this_ep",
                    "second_perturbed",
                    "perturbation_step",
                    "perturbation_steps",
                    "slip_steps_remaining",
                    "init_obj_z",
                    "init_obj_xy",
                    "min_tool_z",
                    "min_obj_z",
                ),
            )
        remember(base, ("timestep", "cur_time", "done", "_obs_cache"))
        for obs in base._observables.values():
            remember(
                obs, ("_time_since_last_sample", "_current_delay", "_sampled", "_current_observed_value")
            )
        for robot in base.robots:
            remember(robot.gripper, ("current_action",))
            ctrl = robot.controller
            if any(getattr(ctrl, k, None) is not None for k in ("interpolator_pos", "interpolator_ori")):
                raise RuntimeError("Unsupported joint interpolator")
            remember(
                ctrl,
                [
                    k
                    for k, v in vars(ctrl).items()
                    if isinstance(v, (np.ndarray, int, float, bool, np.number))
                ],
            )
        self.rng = (random.getstate(), np.random.get_state())
        self.rgba = model.site_rgba.copy()

    def read_state(self):
        import mujoco as mj

        model, data, state, spec = self.physics
        live = np.empty_like(state)
        mj.mj_getState(model, data, live, spec)
        return live.tobytes()

    def restore(self):
        import mujoco as mj

        py_state, np_state = self.rng
        model, data, state, spec = self.physics
        mj.mj_setState(model, data, state, spec)
        # robosuite's step starts with sim.forward(). Avoid a redundant extra
        # forward here, which could change the solver warm start.
        for obj, attrs in self.fields:
            for key, value in attrs.items():
                setattr(obj, key, deepcopy(value))
        random.setstate(py_state)
        np.random.set_state(np_state)
        model.site_rgba[:] = self.rgba
        if self.read_state() != state.tobytes():
            raise RuntimeError("MuJoCo state failed exact restore")


class SettledReplay:
    """Original full episode diagnostic mode."""

    def __init__(self, env):
        self.source = env
        self.saved = None

    def __getattr__(self, name):
        return getattr(self.source, name)

    def reset(self, init_state_idx):
        if self.saved is None:
            initial = self.source.reset(init_state_idx=init_state_idx)
            self.saved = init_state_idx, deepcopy(initial), ForkState(self.source)
        idx, initial, snapshot = self.saved
        if idx != init_state_idx:
            raise ValueError("New initial state requires a fresh snapshot")
        snapshot.restore()
        return deepcopy(initial)
