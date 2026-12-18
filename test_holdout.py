import unittest
import torch
from src.holdout import Direct, median_width
import numpy as np


class HoldoutTests(unittest.TestCase):
    def test_no_target_values(self):
        model = Direct().eval()
        x,y = torch.randn(2,10,5), torch.randn(2,30,3)
        self.assertEqual(sum(p.numel() for p in model.parameters()),333315)
        torch.testing.assert_close(model(x,y.fill_(float('nan'))), model.predict(x,30))
        model.predict(x,30).sum().backward()
        self.assertTrue((model.tgt_proj.weight.grad.abs().sum(0)>0).all())

    def test_median(self):
        x=np.zeros((101,10))
        y=np.arange(101.)[:,None].repeat(30,axis=1)
        y[-1]=500
        np.testing.assert_allclose(median_width(x,y,x[:2]),50.,atol=.05)

    def test_boundaries(self):
        import pandas as pd
        from src.holdout_score import indices
        f=pd.DataFrame(dict(Date=pd.bdate_range("2005-01-03","2025-12-31")))
        end,tr,va,te=indices(f,2024)
        self.assertEqual(tr[-1]+30,end-1)
        self.assertEqual(va[0]-9,end)
        self.assertEqual(va[-1]+30,te[0]-1)
        self.assertEqual(te[-1]+30,len(f)-1)
