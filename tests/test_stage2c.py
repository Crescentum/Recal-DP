import unittest
import numpy as np
from recovery.stage2c import choose, summarize, outcomes, NAMES


class TestStage2C(unittest.TestCase):
    def test_gate(self):
        d=np.ones(13)
        self.assertEqual(choose(d,d)["13"],12)
        d[0]=0.99
        d[1]=3
        self.assertEqual(choose(d,np.ones(13))["13"],0)
        self.assertEqual(choose(d,np.ones(13))["margin"],12)
        d[0]=0
        d[1:]=1
        self.assertEqual(choose(d,d)["risk"],0)
        d[0]=np.nan
        with self.assertRaises(ValueError):
            choose(d,d)

    def test_risk(self):
        d=np.ones(13)
        d[0],d[1]=0,0.01
        u=np.zeros(13)
        u[0]=1
        self.assertEqual(choose(d,u)["margin"],0)
        self.assertEqual(choose(d,u)["risk"],1)

    def test_cohort(self):
        r=dict(seed=1,fifo=1,fork=False)
        s=summarize([r])
        self.assertEqual(s["mixed12"],0)
        self.assertIsNone(s["diagnostics"]["real_8"]["pair_acc12"])
        self.assertIsNone(s["methods"]["ood_13"]["net_utilization"])
        self.assertTrue(all(v["successes"]==1 for v in s["methods"].values()))

    def test_separate_oracle_and_real(self):
        r=dict(seed=1,fifo=1,fork=True,y=[0]*12,dp=[0]*12,choices={"real_8":0,"ood_13":12})
        y=outcomes([r])
        self.assertEqual(y["oracle12"][0],0)
        self.assertEqual(y["oracle13"][0],1)
        self.assertEqual(y["real_8"][0],0)
        self.assertEqual(y["ood_13"][0],1)
        r["y"][NAMES.index("prim_reverse_cmd")]=1
        self.assertEqual(outcomes([r])["prim_reverse_cmd"][0],1)

