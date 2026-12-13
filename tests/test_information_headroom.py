import numpy as np
import pytest
from scipy.optimize import linprog

from aca.information_headroom import acquisition_frontier, decomposition, restricted_frontier


def test_constant_cost_formulas():
    # 3 shared successes, 3 shared failures, 3 rescues, 1 harm.
    ys = np.array([1]*3+[0]*3+[0]*3+[1])
    yt = np.array([1]*3+[0]*3+[1]*3+[0])
    small, strong = np.full(10, .5), np.full(10, 2.)
    p = np.linspace(0, 1, 21)
    budget = .5+1.5*p
    expected = [
        (np.zeros(10), .4+.2*p),
        (ys, .4+.5*np.minimum(p,.6)),
        (yt, .4+.5*np.minimum(p,.6)),
        (ys != yt, .4+.5*np.minimum(p,.4)),
        ((ys == 0)&(yt == 1), .4+np.minimum(p,.3)),
        (np.arange(10), .4+np.minimum(p,.3)),
    ]
    for signal, value in expected:
        curve = restricted_frontier(ys,yt,small,strong,signal)
        np.testing.assert_allclose(curve.at(budget),value)
        assert np.isnan(curve.at(.49))


def test_empirical_cell_means_and_individual_cost_match_independent_lp():
    ys = np.array([0,0,1,1,0,0])
    yt = np.array([1,1,0,1,0,1])
    small = np.array([.4,.2,.3,.5,.5,.4])
    strong = np.array([3.,1.,1.4,.8,1.1,2.1])
    for signal in [ys,yt,ys!=yt,(ys==0)&(yt==1),np.arange(len(ys))]:
        onehot = np.stack([signal==i for i in np.unique(signal)],axis=1)
        gain = onehot.T@(yt-ys)/len(ys)
        cost = onehot.T@(strong-small)/len(ys)
        front = restricted_frontier(ys,yt,small,strong,signal)
        for extra in np.linspace(0,cost.sum(),13):
            lp = linprog(-gain,A_ub=cost[None,:],b_ub=[extra],bounds=(0,1))
            assert lp.success
            assert front.at(small.mean()+extra) == pytest.approx(ys.mean()-lp.fun)
    rescue = (ys == 0)&(yt == 1)
    grouped = restricted_frontier(ys,yt,small,strong,rescue)
    full = restricted_frontier(ys,yt,small,strong,np.arange(len(ys)))
    assert full.at(.6) > grouped.at(.6)
    assert full.accuracy[-1] == grouped.accuracy[-1]


def test_decomposition_randomized_actions_and_clipping():
    rng = np.random.default_rng(42)
    ys = rng.binomial(1,.4,100)
    yt = rng.binomial(1,.7,100)
    s = rng.uniform(.1,.4,100)
    t = rng.uniform(1,3,100)
    a = rng.uniform(0,.5,100)
    duplicate,probe,ic = a*s,np.full(100,.003),rng.uniform(0,.07,100)
    v = decomposition(ys,yt,s,t,a,duplicate,probe,ic)
    direct_cost = np.mean(s+probe+ic+a*t)
    p = (direct_cost-s.mean())/(t-s).mean()
    direct_gain = np.mean(ys+a*(yt-ys))-np.mean((1-p)*ys+p*yt)
    assert v["exact_match"] and v["cost"] == pytest.approx(direct_cost)
    assert v["exact_gain"] == pytest.approx(direct_gain)
    assert sum(v["terms"].values()) == pytest.approx(direct_gain)
    clipped = decomposition(ys,yt,s,t,a,duplicate,probe,ic+4)
    assert not clipped["exact_match"] and clipped["exact_gain"] is None
    assert clipped["gain_vs_clipped"] == pytest.approx(np.mean(ys+a*(yt-ys)-yt))


def test_acquisition_gate_cost_saving_and_no_harm_matches_lp():
    cheap_y = np.array([0,1,0,0,0,1])
    ic_y = np.array([1,0,1,0,1,1])
    cheap_c = np.array([1,1,1,2,1,1],float)
    ic_c = np.array([2,.5,.8,1,1.5,1.2],float)
    eligible = np.array([True,True,True,True,False,True])
    f = acquisition_frontier(cheap_y,cheap_c,ic_y,ic_c,eligible)
    dy,dc = (ic_y-cheap_y)/6,(ic_c-cheap_c)/6
    permitted = eligible & (dy>=0)
    assert f.cost[0] == pytest.approx(cheap_c.mean()-.2/6-1/6)
    assert f.accuracy[-1] == pytest.approx(4/6)
    assert np.isnan(f.at(f.cost[0]-.01))
    for b in np.linspace(f.cost[0],cheap_c.mean()+1,9):
        lp = linprog(-dy,A_ub=dc[None,:],b_ub=[b-cheap_c.mean()],
                     bounds=[(0,int(enabled)) for enabled in permitted])
        assert lp.success
        assert f.at(b) == pytest.approx(cheap_y.mean()-lp.fun)
