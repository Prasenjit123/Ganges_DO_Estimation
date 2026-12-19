import sys
import unittest
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from core import load,mask,cutoff,KEY
from sacre_v33 import NAME,estimate
from report33 import signed_rank

class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw,_=load()
        cls.p=pd.read_csv(ROOT/'results'/'predictions.csv')

    def test_panel(self):
        self.assertEqual(len(self.raw),384)
        self.assertFalse(self.raw.duplicated(KEY).any())
        self.assertEqual(self.raw.Station_Code.nunique(),16)

    def test_cutoff(self):
        self.assertEqual([cutoff(y) for y in range(2017,2025)],list(range(2016,2023))+[2022])
        x=mask(self.raw,2023)
        self.assertEqual(x.Year.max(),2023)
        self.assertTrue(x.loc[x.Year==2023,'DO'].isna().all())

    def test_target_isolation(self):
        a=estimate(self.raw,2023,(1042,))
        r=self.raw.copy()
        r.loc[r.Year>=2023,'DO']=9999.
        r.loc[r.Year>2023,'BOD']=9999.
        pd.testing.assert_frame_equal(a,estimate(r,2023,(1042,)))

    def test_persistence(self):
        lag=self.raw[KEY+['DO']].copy()
        lag.Year+=1
        x=self.p.query("Model=='Persistence'").merge(lag,on=KEY,validate='many_to_one')
        self.assertEqual(len(x),2560)
        np.testing.assert_allclose(x.pred,x.DO)

    def test_metrics(self):
        m=pd.read_csv(ROOT/'results'/'metrics.csv')
        for name in ['Persistence','SA-CRE v3.1',NAME]:
            q=self.p[self.p.Model==name].merge(self.raw[KEY+['DO']],on=KEY,validate='many_to_one')
            self.assertEqual(len(q),2560)
            for period,start in [('2017-24',2017),('2023-24',2023)]:
                z=q[q.Year>=start]
                err=z.pred-z.DO
                ref=m.query("Model==@name and Period==@period and Subset=='All' and Endpoint=='Both'").iloc[0]
                self.assertAlmostEqual(ref.RMSE,np.sqrt((err**2).groupby(z.Seed).mean()).mean())
                self.assertAlmostEqual(ref.MAE,err.abs().mean())

    def test_signed_rank(self):
        self.assertEqual(signed_rank(np.zeros(4)),1)
        self.assertEqual(signed_rank(np.ones(5)),.0625)
