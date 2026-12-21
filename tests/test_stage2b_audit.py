"""Regression checks for old rollouts, split guards, paired training and reporting."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from recovery.stage2b_protocol import (read_segments, check_train_range, observed_event,
    record_event, apply_event_sidecar, digest, check_cohort, check_checkpoint)
from recovery.stage2_eval import evaluate_condition, select_primary_cohort
from recovery.stage2b_summary import summarize, BASELINES
from recovery.stage2b_audit import validate_pair
from recovery import gate3_ood_wm as g
from tests.test_stage2b import _DummyWM


def config(task):
    cross = task == "libero4"
    mode = "eef_impulse" if cross else "slip"
    return dict(protocol="stage2b_cross_task_perturbation_v1", task=task,
                start=25, n=25, modes=[mode,"clean"], cross_perturbation=cross,
                perturbation=mode, frozen_threshold=g.TASKS[task][2], trigger="falling_edge")


def fork():
    return dict(mode="slip", seed=25, task="libero3", baseline=0, onset=40,
                intervention=40, first_alarm=39, override_remaining=8, queue=0,
                continued=dict(steps_from_fork=20), y_div12=np.zeros(12,dtype=int),
                y_dp12=np.zeros(12,dtype=int), div12_candidates=[dict(family="dp")]*12,
                data=dict(context=np.zeros(12),scale8=np.ones(6),div12_target8=np.zeros((12,6)),
                          pending=np.zeros((8,7)),dp12_actions=np.zeros((12,8,7)),
                          div12_actions=np.zeros((12,8,7))))


def evaluate(row):
    return evaluate_condition([row], _DummyWM(), _DummyWM(),
        {"exo":torch.zeros(8,4),"joint":torch.zeros(8,6)},torch.device("cpu"),
        primary_model="ood_wm")


def fake_report(task):
    cfg = config(task)
    def cond(n, wins=0):
        return dict(n_episodes=n,primary_rule_exo_k8_table=[],wm_diagnostics={},
                    recovery_utilization_primary=None,oracle_headroom_diverse12_pp=20,
                    fifo_event_unknown_seeds=[],post_pert_trigger_recall=None,
                    key_paired_ablations={k:dict(wins_losses=[wins,0]) for k in BASELINES.values()})
    def pair(n,w):
        return {cfg["perturbation"]:cond(n,w),"clean":cond(n)}
    return dict(config=cfg,complete=True,analysis="primary",
                frozen_scoring=dict(primary=dict(space="exo", horizon=8, criterion="global_knn",
                    k_nn=5,pool=13,margin=0.0,model="ood_wm")),
                conditions=pair(25,0 if task=="libero4" else 3), stage3_readiness_checklist={"n":25},
                strata={"primary_25_40":dict(conditions=pair(16,2),checklist={"n":16})}
                       if task=="libero4" else {})


class TestStage2BAudit(unittest.TestCase):
    def test_cache_rejects_test_ids(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)/"test.npz"
            np.savez(p,n_segments=2,segment_seeds=np.array([0,25]))
            with self.assertRaisesRegex(ValueError,"Out-of-range"):
                g.collect_post_slip_rollouts("libero2",0,20,25,4,32,p,torch.device("cpu"))
        for lo,hi in [(-1,25),(0,26),(21,20)]:
            with self.assertRaises(ValueError):
                check_train_range("libero3",lo,hi)

    def test_config(self):
        for task in ("libero2","libero3","libero4"):
            cfg=config(task)
            check_cohort(cfg)
            with self.assertRaises(ValueError):
                check_cohort(dict(cfg,start=24))
            with self.assertRaises(ValueError):
                check_checkpoint(cfg,dict(tag=task+"_post_slip_ood_dyn",ood_seeds=[10,27]),None)

    def test_applied_action_boundary(self):
        for steps,expected in [(40,-1),(41,40)]:
            out={}
            record_event(SimpleNamespace(perturbation_step=40,step_count=steps),out)
            self.assertEqual(out["actual_perturbation_step"],expected)
        self.assertEqual(evaluate(fork())["post_pert_trigger_recall"],0.)
        self.assertEqual(evaluate(dict(fork(),intervention=41))["post_pert_trigger_recall"],1.)

    def test_censored_and_replayed(self):
        r=dict(fork(),onset=-1)
        self.assertIsNone(observed_event(r))
        self.assertIsNone(evaluate(r)["actual_perturbation_rate"])
        with TemporaryDirectory() as folder:
            root=Path(folder)
            (root/"fifo_events").mkdir()
            src=root/"25_slip.json"
            src.write_text("{}")
            side=root/"fifo_events"/src.name
            side.write_text(json.dumps(dict(source_sha256=digest(src),event={"actual_perturbation_step":50})))
            apply_event_sidecar(root,r)
            res=evaluate(r)
            self.assertEqual(res["actual_perturbation_rate"],1.)
            self.assertEqual(res["post_pert_trigger_recall"],0.)
            self.assertEqual(res["false_triggers"],1)
            src.write_text("changed")
            with self.assertRaises(ValueError):
                apply_event_sidecar(root,dict(fork(),onset=-1))

    def test_primary_and_summary(self):
        rs=[fake_report("libero"+str(i)) for i in (2,3,4)]
        select_primary_cohort(rs[-1])
        self.assertEqual(rs[-1]["stage3_readiness_checklist"]["n"],16)
        self.assertEqual(rs[-1]["full_cohort_checklist"]["n"],25)
        result=summarize(rs)
        self.assertTrue(result["cross_perturbation"]["passed"])
        self.assertEqual(result["cross_task"]["comparisons"]["vanilla"]["delta_pp"],12)
        self.assertEqual(result["cross_task"]["comparisons"]["vanilla"]["n"],50)
        self.assertTrue(result["cross_task"]["passed"])
        with self.assertRaises(ValueError):
            summarize(rs[1:])
        rs[0]["complete"]=False
        with self.assertRaises(ValueError):
            summarize(rs)

    def test_paired_training_small_cpu(self):
        rng=np.random.default_rng(7)
        def episode(i):
            return {k:rng.normal(size=(15,d)).astype("f") for k,d in
                    [("exo",4),("prop",2),("action",7)]} | {"seed":i}
        clean=[episode(i) for i in range(10)]
        ood=[episode(i) for i in range(6)]
        base=g.ActionConditionedWorldModel(exo_dim=4,prop_dim=2,action_dim=7,
                                           horizons=g.HORIZONS,hidden_dim=16)
        loader=torch.utils.data.DataLoader
        def cpu_loader(*args,**kwargs):
            kwargs.update(num_workers=0,pin_memory=False)
            return loader(*args,**kwargs)
        with TemporaryDirectory() as td, patch.object(g,"DataLoader",cpu_loader), \
                patch.object(g,"load_world_model",return_value=(base,{"hidden_dim":16})), \
                patch.object(g,"load_libero_visual_episodes",return_value=(clean,4,2,None)):
            meta=[]
            for arm in ("clean","ood"):
                p=g.train_ood_wm("libero2",ood,Path(td)/(arm+".pt"),torch.device("cpu"),
                                 epochs=2,batch_size=16,matched_arm=arm)
                meta.append(torch.load(p,map_location="cpu",weights_only=False))
            a,b=meta
            self.assertEqual(a["updates"],b["updates"])
            self.assertEqual(a["epoch"],2)
            self.assertEqual(a["init_sha256"],b["init_sha256"])
            self.assertEqual(a["train_ood_seeds"],[])
            self.assertGreater(b["ood_ratio"],0)
            with self.assertRaises(ValueError):
                validate_pair("libero2",a,b)  # miniature run cannot pass for production

    def test_fifo_only_replay_verifies_prefix_and_result(self):
        from recovery import stage2_collect as c
        from unittest.mock import MagicMock
        for trigger_t in (10,16):
            obs={"proprio":np.zeros(2)}
            env=MagicMock()
            env.reset.return_value=(None, obs)
            env.extract_visual_obs.return_value=obs
            env.perturbation_step=-1
            env.slip_steps_remaining=0
            trigger=MagicMock(first_alarm=trigger_t-1)
            trigger.update.side_effect=lambda t,s: t==trigger_t
            monitor=MagicMock()
            monitor.observe.return_value={"wm_exo_k8":0.0}
            snap=MagicMock()
            snap.read_state.return_value=b"fixed"
            def do_branch(*args,**kwargs):
                env.step_count=32
                env.perturbation_step=18
                return {"success":True,"steps_from_fork":32-trigger_t}, {}
            args=("libero3","slip","falling_edge",25,env,None,object(),None,torch.device("cpu"))
            with patch.object(c,"CausalTrigger",return_value=trigger), \
                    patch.object(c,"CausalWorldModelMonitor",return_value=monitor), \
                    patch.object(c,"features",return_value=(None,None)), \
                    patch.object(c,"sample",return_value=np.zeros((8,7))), \
                    patch.object(c,"step",return_value=(obs,False,False)), \
                    patch.object(c,"fork_stage2",return_value={}), \
                    patch.object(c,"ForkState",return_value=snap), \
                    patch.object(c.torch.cuda,"get_rng_state",return_value=None), \
                    patch.object(c,"branch",side_effect=do_branch):
                row,_=c.collect_one(*args)
                import hashlib
                row.update(queue=(-trigger_t)%8,state_sha256=hashlib.sha256(b"fixed").hexdigest(),
                           continued={"success":True,"steps_from_fork":32-trigger_t})
                new,_=c.collect_one(*args,fifo_replay=row)
                self.assertEqual(observed_event(new),18)
                with self.assertRaisesRegex(ValueError,"prefix"):
                    c.collect_one(*args,fifo_replay=dict(row,prefix="wrong"))

