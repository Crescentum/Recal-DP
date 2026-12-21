import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
from recovery.analyze import concordance, score, summary, features, run, load
from recovery.collect import Alarm


def make(seed, mode="oracle"):
    rng = np.random.default_rng(seed)
    y = np.array([0,1,0,0,0,1,1,0])
    data = dict(context=rng.normal(size=12), actions=rng.normal(size=(8,8,7)),
                pending=rng.normal(size=(8,7)))
    for k in (1,4,8):
        for label in ("target","mu","lv"):
            data[f"{label}{k}"] = rng.normal(size=(8,6))
    return dict(data=data, y=y, seed=seed, queue=3, baseline=0, mode=mode,
                onset=12, intervention=20, surprise=[2.]*9, first_alarm=12,
                verified=True, override_remaining=0, task="tool_hang", alarm_delay=8,
                continued=dict(success=False),
                candidates=[dict(success=bool(ok)) for ok in y])


class Tests(unittest.TestCase):
    def test_detector(self):
        a=Alarm(5.)
        fired=[t for t in range(35) if a.update(t,10. if t in (0,8,12,13,22) else 0.)]
        self.assertEqual(fired,[20])

    def test_metric(self):
        self.assertEqual(concordance(np.array([1,0]), [1.,1.]),.5)
        self.assertEqual(concordance(np.array([0,1]), [1.,2.]),1.)
        self.assertIsNone(concordance(np.ones(8), np.arange(8)))

    def test_no_future_features(self):
        r=make(3)
        x=features(r,True,True)
        r["data"]["target8"][:]=10000
        r["baseline"]=1
        r["y"][:]=1
        r["onset"]=100
        np.testing.assert_array_equal(x,features(r,True,True))

    def test_leave_all_modes_out(self):
        rows=[make(i,m) for i in range(4) for m in ("oracle","wm")]
        score(rows)
        keys=("q_plain","q_wm","gain_plain","gain_wm")
        old=[rows[0][k] for k in keys]
        rows[1]["y"][:]=1
        rows[1]["baseline"]=1
        score(rows)
        np.testing.assert_array_equal(old,[rows[0][k] for k in keys])

    def test_no_trigger(self):
        r=dict(first_alarm=None, baseline=1)
        out=summary([make(1), r])
        self.assertEqual(out["best_of_k_successes"],{"1":1,"2":2,"4":2,"8":2})
        self.assertEqual(out["continued_successes"],1)
        self.assertIsNone(out["critic"])

    def test_continue_as_a_candidate(self):
        a,b,c = [make(i) for i in range(3)]
        b["baseline"] = 1
        b["y"][:] = 0
        c["y"][:] = 0
        for r in (a,b,c):
            for suffix in ("plain","wm"):
                r["q_"+suffix] = [0,1,0,0,0,0,0,0]
                r["gain_"+suffix] = [-1]*8
        out=summary([a,b,c])
        self.assertEqual(out["counterfactual"]["some_candidate_rescues"],1)
        self.assertEqual(out["counterfactual"]["every_candidate_loses_to_fifo"],1)
        self.assertEqual(out["counterfactual"]["best_of_8_or_continue"],2)
        self.assertEqual(out["critic"]["wm"]["gate_prevented_losses"],1)
        self.assertEqual(out["critic"]["wm"]["gate_missed_rescues"],1)

    def test_io(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/"config.json").write_text(json.dumps(dict(start=0,n=4,modes=["oracle"],task="tool_hang")))
            for i in range(4):
                r=make(i)
                np.savez(p/f"{i}_oracle.npz",**r.pop("data"))
                r.pop("y")
                (p/f"{i}_oracle.json").write_text(json.dumps(r))
            run(p,False)
            a=json.loads((p/"report.json").read_text())
            self.assertTrue(a["complete"])
            self.assertEqual(a["conditions"]["oracle"]["critic"]["wm"]["mixed_states"],4)
            (p/"1_oracle.json").unlink()
            with self.assertRaises(FileNotFoundError):
                load(p)
