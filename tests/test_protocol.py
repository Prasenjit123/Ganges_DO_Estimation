import unittest,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from src.data import read_data,fold,KEY
from src.calibration import fit,apply,forward_predictions
from src.reporting import signrank,statistics,metrics
from src.models import fit_predict,MODELS
ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'configs/experiment.json').read_text())
class Tests(unittest.TestCase):
    def test_split_and_mask(self):
        d=read_data(ROOT/CFG['dataset'],CFG); X,m,sy,_=fold(d,CFG,2022,range(2013,2025)); self.assertEqual(X.shape,(352,2,4)); self.assertEqual((m.Year<=2022).sum(),288); self.assertEqual((m.Year==2023).sum(),32); self.assertEqual((m.Year==2024).sum(),32); self.assertTrue(m.loc[m.Year==2024,'DO'].isna().all())
    def test_target_isolation(self):
        src=pd.read_csv(ROOT/CFG['dataset']); src.loc[src.Year==2024,'DO']=9999
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'data.csv'; src.to_csv(p,index=False); a=read_data(p,CFG); b=read_data(ROOT/CFG['dataset'],CFG)
            X,m,sy,_=fold(a,CFG,2022,range(2013,2025)); X2,m2,sy2,_=fold(b,CFG,2022,range(2013,2025)); np.testing.assert_array_equal(X,X2); pd.testing.assert_frame_equal(m,m2); np.testing.assert_array_equal(sy.data_max_,sy2.data_max_)
    def test_forward_calibration(self):
        d=pd.DataFrame({'Station_Code':[1,1,1],'Year':[2021,2022,2023],'Extrema_Type':['MIN_MAX']*3,'pred':[1.,1.,1.],'DO':[2.,4.,100.]}); rule={'bias':1.,'slope':'identity','penalty':0.,'kappa':None}; p=forward_predictions(d,rule); np.testing.assert_allclose(p.pred,[2,3]); d.loc[d.Year==2023,'DO']=999.; np.testing.assert_allclose(forward_predictions(d,rule).pred,[2,3])
    def test_signed_rank(self):
        self.assertEqual(signrank([1,2,3,4,5]),(0.,.0625,5)); self.assertEqual(signrank([0,0]),(0.,1.,0)); self.assertEqual(signrank([1,1,-1])[2],3)
    def test_metrics(self): self.assertAlmostEqual(metrics([2,4],[1,3])['PBIAS'],100/3)
if __name__=='__main__': unittest.main()
