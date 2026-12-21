import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from recovery import phase1_a1_action_sensitivity as a1
from hs_dp.models.forward_world_model import ActionConditionedWorldModel
from recovery import phase1_a3_horizon as a3
from recovery import phase1_cache as cache


def fixtures():
    rng = np.random.default_rng(1)
    def matrix(d):
        return rng.normal(size=(32, d)).astype(np.float32)
    clean = [dict(exo=matrix(4), prop=matrix(2), action=matrix(7)) for _ in range(10)]
    segments = []
    for seed in range(5):
        for i in range(2):
            e, p = matrix(4), matrix(2)
            e[0], p[0] = seed, seed
            segments.append(dict(exo=e, prop=p, action=matrix(7), prev_exo=e[0]-1,
                                 prev_prop=p[0]-1, seed=seed))
    return clean, segments


def loader(*args, **kwargs):
    kwargs.update(num_workers=0, pin_memory=False)
    return torch.utils.data.DataLoader(*args, **kwargs)


class Phase1Repair(unittest.TestCase):
    def test_strata_and_bounds(self):
        groups = a1.cohort_rows("libero4", "eef_impulse", [{"seed": i} for i in range(25, 50)])
        self.assertEqual([len(x) for x in groups.values()], [16, 25])
        for start, n in [(24, 5), (25, 26), (25, 0)]:
            with self.assertRaises(ValueError):
                a3.validate_cohort("libero2", start, n)
        self.assertTrue(a3.complete_diagnostics({}))
        self.assertFalse(a3.complete_diagnostics({"data": {"div12_target8": np.array([np.nan])}}))

    def test_fork_history_and_actions(self):
        _, segs = fixtures()
        item = cache.ForkTransitions(segs, (8, 16))[0]
        for k in (8, 16):
            np.testing.assert_equal(item[f"v_next_{k}"].numpy(), segs[0]["exo"][k])
            np.testing.assert_equal(item[f"v_prev_{k}"].numpy(), segs[0]["prev_exo"])

            torch.testing.assert_close(item[f"acts_{k}"], torch.from_numpy(segs[0]["action"][:k]))

    def test_training_entrypoints(self):
        clean, segs = fixtures()
        model = ActionConditionedWorldModel(4, 2, 7, hidden_dim=16)
        meta = dict(hidden_dim=16)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            z = dict(n_segments=len(segs), segment_seeds=np.array([s["seed"] for s in segs]),
                     config_json=json.dumps(["libero2", *cache.config("libero2")]), protocol="phase1_frozen_dp_v3")
            for i, s in enumerate(segs):
                for k in ("prev_exo","prev_prop","exo","prop","action"):
                    z[f"{'act' if k == 'action' else k}_{i}"] = s[k]
                z[f"branch_{i}"] = i%2
            np.savez(path/"v3.npz", **z)
            for field in ("prev_prop_1", "exo_1"):
                corrupted = z[field].copy()
                corrupted.flat[0] += 1
                np.savez(path/"bad.npz", **{**z, field: corrupted})
                with self.assertRaises(ValueError):
                    cache.load_cached_post_slip_segments(path/"bad.npz", "libero2")
            args = SimpleNamespace(task="libero2",cache_path=path/"v3.npz",ckpt_dir=path,
                device="cpu",epochs=1,seed=42,batch_size=32,ood_ratio=.15)
            with patch.object(a3,"DataLoader",loader), patch.object(a3,"load_world_model",return_value=(model,meta)), patch.object(a3,"load_clean_episodes",return_value=(clean,4,2)):
                a3.train_k16_models(args)
            arms = json.loads((path/"train_k16_summary.json").read_text())["arms"]
            self.assertEqual(arms["ood"]["updates"],arms["clean"]["updates"])
            init_hashes = set()
            for arm in arms.values():
                for key in ("best_ckpt","final_ckpt"):
                    _, md = a3.load_k16_world_model(arm[key],torch.device("cpu"))
                    self.assertEqual(md["updates"], 4)
                    init_hashes.add(md["init_sha256"])
            self.assertEqual(len(init_hashes), 1)


    def test_collector_continuation(self):
        from recovery import gate3_ood_wm as g
        class Env:
            def __init__(self):
                self.env = SimpleNamespace(seed_state_map={})
            def seed(self, seed):
                pass
            def reset(self):
                self.perturbation_step = -1
                self.slip_steps_remaining = 0
                return np.zeros(13, np.float32)
        def step(env, cmd, visual):
            env.perturbation_step = 0
            return np.ones(13, np.float32), False, False
        dp = np.full((8,7), 0.123, np.float32)
        with tempfile.TemporaryDirectory() as t, patch.object(g,"load_lowdim",return_value=(
                Env(),SimpleNamespace(policy=None),None,"unused")), patch.object(g,"load_world_model",
                return_value=(SimpleNamespace(act_std=torch.ones(7)),{})), patch.object(g,"sample",return_value=dp), \
                patch.object(g,"ForkState"), patch.object(g,"step",side_effect=step), patch("builtins.print"):
            path = Path(t)/"v3.npz"
            data = cache.prepare_cache("tool_hang", path, torch.device("cpu"))
            self.assertEqual(len(data),80)
            for seg in data:
                np.testing.assert_array_equal(seg["action"][8:16],dp)
                np.testing.assert_array_equal(seg["prev_exo"],0)
                np.testing.assert_array_equal(seg["exo"][0],1)
            with self.assertRaises(ValueError):
                cache.load_cached_post_slip_segments(path,"libero2")

    def test_partial_diagnostic_does_not_impute_fifo(self):
        base = ActionConditionedWorldModel(4, 2, 7, hidden_dim=16).eval()
        wm = a3.LongHorizonWorldModel(4, 2, 7, hidden_dim=16).eval()
        def row(missing):
            d = {"context":np.zeros(12,np.float32), "pending":np.zeros((8,7),np.float32),
                 "div12_actions":np.zeros((12,8,7),np.float32),
                 "div12_actions16":np.zeros((12,16,7),np.float32)}
            for k in (8,16):
                d[f"scale{k}"] = np.ones(6,np.float32)
                d[f"div12_target{k}"] = np.zeros((12,6),np.float32)
            if missing:
                d["div12_target16"][0,0] = np.nan
            return dict(seed=25+int(missing), data=d, baseline=int(missing), queue=1, override_remaining=0,
                        y_div12=np.array([0]*11+[1]))
        with tempfile.TemporaryDirectory() as t, patch.object(a3,"load_world_model",return_value=(base,{})), \
                patch.object(a3,"load_k16_world_model",return_value=(wm,{"task":"libero2"})), \
                patch.object(a3,"build_expert_bank",return_value={"exo":torch.randn(20,4)}), \
                patch.object(a3,"load_row",side_effect=[row(False),row(True)]), patch("builtins.print"):
            path = Path(t)
            (path/"config.json").write_text(json.dumps(dict(task="libero2",mode="slip",start=25,n=2)))
            args = SimpleNamespace(device="cpu",k16_dir=path,k_nn=5,k16_models=["model=fake"],out=path/"report.json")
            a3.eval_k16_comparison(args)
            result=json.loads(args.out.read_text())
            self.assertEqual(result["diagnostic_missing_seeds"],[26])
            self.assertEqual(result["factual_real_states"]["real_k8"]["n"],1)
            model=result["models"]["model"]
            self.assertEqual(model["wm_k16_causal_a8"]["n"],2)
            self.assertEqual(model["wm_k16_oracle_a16"]["n"],1)
