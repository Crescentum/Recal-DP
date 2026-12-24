"""Policy loading, development thresholds and the low-dimensional simulator."""

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

# Frozen from Gate 1 win_after_override / wm_exo_k8 / rec_75.
# Never switch calibration according to the test perturbation.
TASKS = {
    "tool_hang": ("late_slip", 700, 25.8454),
    "square": ("slip", 400, 40.2888),
    "libero2": ("slip", 520, 11.5334),
    "libero3": ("slip", 520, 5.7062),
    "libero4": ("slip", 520, 11.7853),
    "libero8": ("slip", 520, 15.1679),
}


def create_lowdim_env(task, pert, limit):
    """Build a fresh simulator without loading policy weights."""
    import robomimic.utils.file_utils as files
    from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper
    from diffusion_policy.env_runner.robomimic_lowdim_runner import create_env

    from recal_dp.env.perturbation_wrapper import PerturbationEnvWrapper

    ds = str(ROOT / f"data/robomimic/datasets/{task}/ph/low_dim.hdf5")
    keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
    base = create_env(env_meta=files.get_env_metadata_from_dataset(ds), obs_keys=keys, enable_render=False)
    if hasattr(base, "horizon"):
        base.horizon = max(int(base.horizon), limit)
    env = PerturbationEnvWrapper(
        RobomimicLowdimWrapper(env=base, obs_keys=keys),
        mode=pert,
        obj_z_index=16 if task == "tool_hang" else 2,
    )
    return env


def load_libero_b1(suite: str, task_id: int, root: Path, device: torch.device):
    from recal_dp.models.visual_encoder import MultiViewVisualObsEncoder
    from recal_dp.train_libero_baseline_dp import VanillaDiffusionPolicyLibero

    ckpt_path = root / f"checkpoints/baseline1_dp_{suite}_task{task_id}_visual/best.pt"
    data = torch.load(ckpt_path, map_location=device, weights_only=False)
    c_args = data.get("args", {})
    obs_enc = MultiViewVisualObsEncoder(
        camera_names=("agentview_rgb", "eye_in_hand_rgb"),
        proprio_dim=8,
        num_kp=int(c_args.get("num_kp", 32)),
        out_dim=int(c_args.get("obs_feat_dim", 256)),
        share_rgb_backbone=False,
        pretrained=False,
        use_group_norm=True,
        crop_size=(116, 116),
    )
    policy = VanillaDiffusionPolicyLibero(
        modality="visual",
        obs_dim=8,
        action_dim=7,
        horizon=int(c_args.get("horizon", 16)),
        n_obs_steps=int(c_args.get("n_obs_steps", 2)),
        n_action_steps=int(c_args.get("n_action_steps", 8)),
        num_inference_steps=16,
        obs_encoder=obs_enc,
    )
    policy.load_state_dict(data["ema_policy_state_dict"], strict=True)
    policy.to(device).eval()
    return policy


def load_tool_hang_policy(path, device):
    from recal_dp.train_fair_vanilla_dp import FairVanillaDiffusionLowdimPolicy

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("obs_norm") != "per_dim":
        raise ValueError(f"Expected per_dim checkpoint: {path}")
    policy = FairVanillaDiffusionLowdimPolicy(
        obs_dim=int(ckpt["obs_dim"]),
        action_dim=7,
        horizon=16,
        n_action_steps=8,
        n_obs_steps=2,
        num_inference_steps=16,
    )
    policy.load_state_dict(ckpt["ema_policy_state_dict"], strict=True)
    return policy.to(device).eval()
