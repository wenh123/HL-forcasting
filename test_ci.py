import unittest
import torch

from src.ci_fit import GapControl, tasks, history_start


class DesignTests(unittest.TestCase):
    def test_gap_controls(self):
        mean = torch.tensor([.01, -.01, 0.])
        std = torch.full((3,), .01)
        z = torch.tensor([[-4., -4., 0.], [0., 0., 0.], [1000., -1000., 1000.]], requires_grad=True)
        for name in ('signed', 'project', 'exponential'):
            layer = GapControl(mean, std, name)
            r = layer(z) * std + mean
            self.assertEqual(bool(r[0, 0] < r[0, 2]), name == 'signed')
            self.assertAlmostEqual(float(r[1, 0].detach()), torch.expm1(mean[0]).item(), places=6)
            if name != 'signed':
                self.assertTrue(((r[:, 0] >= r[:, 2]) & (r[:, 2] >= r[:, 1])).all())
            self.assertTrue(torch.isfinite(torch.autograd.grad(r.square().sum(), z)[0]).all())

    def test_grid(self):
        self.assertEqual(len(set(tasks())), 133)
        self.assertEqual(history_start(2012, 'rolling'), '2005-01-01')
        self.assertEqual(history_start(2024, 'common'), '2004-11-18')


class RangeTests(unittest.TestCase):
    def test_recursion(self):
        import numpy as np
        from src.ci_ranges import carr
        paths = carr(np.array([2., 4., 100.]), (.2, .3, .5), 1.)
        np.testing.assert_allclose(paths[:2, 0], [1.3, 2.05])
        self.assertAlmostEqual(paths[1, 1], .2 + .8*2.05)

    def test_holm(self):
        import numpy as np
        from src.ci_analysis import holm
        np.testing.assert_allclose(holm(np.array([.2,.01,.015,.9])), [.4,.04,.045,.9])

    def test_future_prices_do_not_affect_first_origin(self):
        import numpy as np
        import pandas as pd
        from src.ci_ranges import forecasts, RANGES
        d = pd.bdate_range("2008-01-01", "2013-12-31")
        r = np.random.default_rng(123).uniform(1., 3., len(d))
        f = pd.DataFrame(dict(Date=d, High=100+r, Low=100-r, Close=100.))
        a, p = forecasts(f,2012)
        f.loc[f.Date>a['dates'][0], 'High'] += 10
        b, q = forecasts(f,2012)
        self.assertEqual(p,q)
        for m in RANGES:
            np.testing.assert_array_equal(a[m][0],b[m][0])


class PairedTests(unittest.TestCase):
    def test_matched_head_at_zero(self):
        from src.model import OrderedReturns
        mean, std = torch.tensor([.01,-.01,0.]), torch.full((3,),.01)
        z = torch.zeros(1,3,requires_grad=True)
        original = OrderedReturns(mean,std)
        jac = torch.autograd.functional.jacobian
        for name in ('signed','project','exponential'):
            model = GapControl(mean,std,name)
            torch.testing.assert_close(model(z),original(z))
            torch.testing.assert_close(jac(model,z),jac(original,z))
