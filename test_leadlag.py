import unittest

import numpy as np
import pandas as pd

from leadlag.data import membership
from leadlag.signals import build, links, strongest, targets, BASE, GRAPH, EXTRA, area, residualize
from leadlag.evaluate import split_dates, rank_ic
from leadlag.uncertainty import paired_interval
from leadlag.backtest import orders, permissions, simulate, schedule
from leadlag.replay import rebuild
from leadlag.network import direction, sparse, neutral, factors, demean, FACTORS, RECEPTION
from leadlag.network_eval import (daily_beta, nw, prior_window, directions, orthogonalize,
                                  trailing_ic, columns, KINDS, WINDOW)
from leadlag.network_book import performance
from leadlag.network_variants import variants, smooth_centrality, turnover
from leadlag.network_single import network_scores, choose, SIGNALS, FEATURES, measurements
from leadlag import signature as sig
from leadlag.signature_check import contrast, open_schedule
from leadlag import signature_opt as opt
from leadlag import signature_placebo
from leadlag import peer, aligned, spillover, correction


class LeadLagTest(unittest.TestCase):
    def test_correction_retains_net_ranking_and_reverses_on_transpose(self):
        rng = np.random.default_rng(110)
        n = 48
        x = rng.normal(size=n)
        g = np.arange(n)%4
        c = rng.normal(size=n)
        a = np.triu(rng.normal(size=(n,n)),1)
        p = np.stack([np.arange(n),rng.permutation(n)])
        scores = correction.adjusted(x,a,g,c,p)
        reverse = correction.adjusted(x,a.T,g,c,p)
        net = aligned.project(a,x,g,c)-aligned.project(a.T,x,g,c)
        np.testing.assert_allclose(scores[:,1],net/net.std())
        np.testing.assert_allclose(scores[:,2],scores[:,5])
        np.testing.assert_allclose(scores[:,3],reverse[:,2])
        np.testing.assert_allclose(scores[:,4],reverse[:,4])

    def test_directed_strength_symmetry_and_scale(self):
        rng = np.random.default_rng(45)
        x,y = rng.normal(size=(2,60,12))
        f = spillover.strength(x,y)
        rev = spillover.strength(y,x)
        np.testing.assert_allclose(f[:,0],rev[:,1],atol=1e-12)
        np.testing.assert_allclose(f[:,2],-rev[:,2],atol=1e-12)
        np.testing.assert_allclose(f,spillover.strength(x*np.arange(1,13),y),atol=1e-12)

    def test_aligned_target_and_unobserved_labels(self):
        rng = np.random.default_rng(72)
        opening,closing = rng.uniform(9.,11.,(2,61,12))
        fields,response = aligned.history(closing,opening)
        self.assertEqual(len(response),58)
        for i in range(58):
            np.testing.assert_allclose(response[i],opening[i+3]/opening[i+2]-1)
            np.testing.assert_allclose(fields["close"][i],closing[i+1]/closing[i]-1)
        a = aligned.links(fields["close"],response)
        fields["close"][-2:] = 1e5
        b = aligned.links(fields["close"],response)
        for k in a:
            np.testing.assert_allclose(a[k],b[k])
            np.testing.assert_allclose(np.diag(a[k]),0)

    def test_peer_graph_orientation_and_no_self_edges(self):
        rng = np.random.default_rng(11)
        r = rng.normal(size=(60,8))
        r[1:,1] = .7*r[:-1,0]+.3*r[1:,0]
        graphs = list(peer.edges(r,r,r))
        self.assertEqual([name for name,_,_ in graphs],list(peer.GRAPHS))
        self.assertGreater(graphs[0][2][0,1],0)
        for name,kernel,w in graphs:
            self.assertTrue((w>=0).all())
            self.assertTrue((np.diag(w)==0).all())
            self.assertTrue((w*w.T==0).all())

    def test_peer_operators_and_relabeling(self):
        rng = np.random.default_rng(22)
        w = rng.random((17,17))
        np.fill_diagonal(w,0)
        w[:,0] = 0
        x = rng.normal(size=(17,len(peer.FIELDS)))
        perms = np.stack([rng.permutation(len(w)) for _ in range(3)])
        batched = peer.sides(w,x)
        for j,side in enumerate(peer.SIDES):
            a = peer.operator(w,side)
            np.testing.assert_allclose(a.T@x,np.split(batched,3,axis=1)[j],atol=1e-12)
            altered = x.copy()
            altered[4] += 1000
            np.testing.assert_allclose((a.T@x)[4],(a.T@altered)[4])
            expected = np.stack([x[:,0]@a[np.ix_(p,p)] for p in perms])
            np.testing.assert_allclose(peer.shuffled(a,x[:,0],perms).T,expected,atol=1e-12)
        np.testing.assert_allclose(peer.operator(w+w.T,"net"),0,atol=1e-12)
        np.testing.assert_allclose(peer.operator(w.T,"net"),-peer.operator(w,"net"),atol=1e-12)

    def test_peer_selection_rejects_evaluation_dates(self):
        rows = [dict(pool=p,date=pd.Timestamp(y,1,3),**dict.fromkeys(peer.KEYS,.01))
                for p in peer.POOLS for y in peer.TRAIN]
        dev = pd.DataFrame(rows)
        table = peer.screen(dev)
        self.assertEqual(set(table[table.selected].family),{"level","net"})
        dev.loc[0,"date"] = pd.Timestamp("2023-01-03")
        with self.assertRaises(ValueError):
            peer.screen(dev)

    def test_peer_rank_ic_matches_spearman(self):
        x = np.array([[2,9],[2,8],[1,2],[4,1],[0,3]])
        y = np.array([1.,2.,np.nan,4.,-1.])
        expected = pd.DataFrame(x).corrwith(pd.Series(y),method="spearman")
        np.testing.assert_allclose(peer.ic(x,y),expected)

    def test_batched_placebo_matches_original_schedule(self):
        rng = np.random.default_rng(14)
        names = np.arange(40)
        ids = np.sort(rng.choice(names,35,replace=False))
        old = np.stack([rng.choice(names,30,replace=False) for _ in range(12)])
        scores = rng.normal(size=(len(old),len(ids)))
        for cap in opt.CAPS:
            batch = signature_placebo.targets(scores,ids,old,len(names),cap)
            for i,row in enumerate(batch):
                ordered = ids[np.argsort(-scores[i])]
                self.assertEqual(set(row),set(opt.choose_names(ordered,set(old[i]),cap)))

    def test_signal_screen_ignores_secondary_horizon(self):
        records=[]
        for pool in opt.POOLS:
            for yr in opt.TRAIN:
                for h in (1,5):
                    for k in opt.NAMES:
                        val = .01 if (h==1 and k=="margin") else (1. if h==5 and k=="base" else 0.)
                        records.append(dict(date=pd.Timestamp(yr,1,3),pool=pool,horizon=h,signal=k,ic=val))
        picked = opt.select_signal(pd.DataFrame(records))
        self.assertEqual(picked.loc[picked.selected,"signal"].item(),"margin")

    def test_stable_edges_need_both_sign_and_identity(self):
        old = np.array([[0.,-.5,.2],[0.,0.,0.],[.3,0.,0.]])
        w = np.array([[0.,0.,-.1],[.4,0.,0.],[0.,-.2,0.]])
        frozen = opt.stable(w,np.array([4,8,6]),(np.array([8,4,6]),old))
        # The 8 -> 4 link changed sign, the 6 -> 8 link also changed sign.
        np.testing.assert_array_equal(frozen,np.zeros_like(w))
        w[1,0] = -.4
        frozen = opt.stable(w,np.array([4,8,6]),(np.array([8,4,6]),old))
        self.assertEqual(np.count_nonzero(frozen),1)
        self.assertEqual(frozen[1,0],-.4)

    def test_turnover_cap_allows_reentry_and_forced_exits(self):
        ids = np.array([4,5,6,2,1,3,7])
        self.assertEqual(set(opt.choose_names(ids,{1,2,3},1,3)),{1,2,4})
        self.assertEqual(set(opt.choose_names(ids,{2,4,5},1,3)),{4,5,6})
        self.assertEqual(set(opt.choose_names(ids,{2,8,9},1,3)),{4,5,6})
        self.assertEqual(set(opt.choose_names(ids,{4,5,6},1,3)),{4,5,6})
        self.assertEqual(set(opt.choose_names(ids,set(),1,3)),{4,5,6})

    def test_smoothing_does_not_fill_missing_history(self):
        past = [np.array([[1.],[np.nan],[5.]]),np.array([[3.],[4.],[2.]])]
        np.testing.assert_allclose(opt.smooth(past,[2,1,0],3),[[3.5],[4.],[2.]])

    def test_opt_screen_rejects_evaluation_data(self):
        with self.assertRaises(ValueError):
            opt.select_signal(pd.DataFrame({"date":pd.to_datetime(["2023-01-03"])}))
        with self.assertRaises(ValueError):
            opt.select_cap(pd.DataFrame({"last_date":["2023-12-31"]}))

    def test_signature_contrast(self):
        h = np.random.default_rng(13).normal(size=(61,24))
        sector,cap = np.arange(24)%4,np.log(np.arange(1,25))
        batch,rev,_,w = sig.signals(h,sector,202611)
        up,down = contrast(h[1:],sector,cap,11)
        np.testing.assert_allclose(up,neutral(batch[:,:,1].T,sector,cap),atol=1e-10)
        np.testing.assert_allclose(down[:,0],neutral(rev[:,1:2],sector,cap)[:,0],atol=1e-10)

    def test_signature_book_next_open_and_exit(self):
        dates = pd.bdate_range("2024-01-02",periods=6)
        stocks = pd.Index([str(i) for i in range(40)])
        frame = pd.DataFrame(dict(date=dates[0],stock=stocks,score=np.arange(40)))
        targets = open_schedule(frame,"score",dates,stocks)
        self.assertEqual(set(targets),{1,2})
        self.assertEqual(set(targets[1]),set(range(10,40)))
        self.assertEqual(len(targets[2]),0)

    def test_signature_negative_lead_and_top_fraction(self):
        h = np.random.default_rng(2).normal(size=(60,15))
        h[1:,1] = -h[:-1,0]
        m = sig.ordered(h)
        self.assertAlmostEqual(m[0,1],-1.)
        self.assertEqual(m[1,0],0)
        self.assertFalse(np.any(m*m.T))
        self.assertFalse(np.diag(m).any())
        w = sig.strongest(m,10)
        self.assertAlmostEqual(w[0,1],-1.)
        self.assertLessEqual(np.count_nonzero(w,axis=0).max(),2)
        for j in range(len(w)):
            np.testing.assert_allclose(np.sort(abs(w[:,j]))[-2:],np.sort(abs(m[:,j]))[-2:])

    def test_signature_sources_and_permutations(self):
        rng = np.random.default_rng(33)
        h = rng.normal(size=(61,17))
        sector = np.arange(17)%3
        x,rev,_,w = sig.signals(h,sector,99)
        np.testing.assert_allclose(x[0,:,1],h[-1]@w)
        np.testing.assert_allclose(rev[:,1],h[-1]@w.T)
        p = np.random.default_rng(99).permutation(17)
        np.testing.assert_allclose(x[1,:,1],h[-1]@w[np.ix_(p,p)])
        np.testing.assert_allclose(x[0,:,3],h[-1]@sig.strongest(sig.ordered(h[:-1]),10))
        np.testing.assert_allclose(x[0,:,8].sum(),0.,atol=1e-12)

    def test_signature_labels(self):
        op = np.arange(10.,20.).reshape(-1,1)
        close = op+.5
        y = sig.labels(op,close,1,np.array([0]))[0]
        np.testing.assert_allclose(y,[12.5/11.5-1,12/11.5-1,12.5/12-1,13/12-1,17/12-1])
        self.assertAlmostEqual(1+y[0],(1+y[1])*(1+y[2]))

    def test_single_factor_directed_paths(self):
        # A, B -> C -> D. C's leader mean is 3, follower mean is 9.
        edges = np.zeros((4,4))
        edges[0,2],edges[1,2],edges[2,3] = .1,.3,.5
        z = np.array([[0.,4.,7.,9.]])
        f = network_scores(z,edges)
        np.testing.assert_allclose(f[:,0],[0,0,-4,-2])
        np.testing.assert_allclose(f[:,1],[0,0,-6,0])
        z[0,2] += 10
        self.assertAlmostEqual(network_scores(z,edges)[2,1],-6)
        self.assertAlmostEqual(network_scores(z,edges.T)[2,1],6)

    def test_single_metric_alignment(self):
        prev = np.ones((20,2))
        c = prev.copy()
        c[-1] = [1.10,.8]
        metrics = measurements([prev,prev,c,c,prev,prev,prev])
        np.testing.assert_allclose(metrics[FEATURES.index("abs_20")],[.005,.01])
        np.testing.assert_allclose(metrics[FEATURES.index("vwap_5")],[.02,-.04])

    def test_selection_excludes_later_years_and_unstable_signs(self):
        frame = pd.DataFrame(.001,columns=SIGNALS,index=range(3))
        frame["pool"] = "hs300"
        frame["date"] = pd.to_datetime(["2020-01-02","2021-01-04","2022-01-04"])
        frame["gap_abs_20"] = -.03
        frame["gap_vwap_5"] = [.10,.10,-.001]
        picked = choose(frame).query("selected and family=='gap'").iloc[0]
        self.assertEqual((picked.signal,picked.sign),("gap_abs_20",-1))
        frame.loc[2,"date"] = pd.Timestamp("2023-01-03")
        with self.assertRaises(ValueError):
            choose(frame)

    def test_smooth_aligns_stocks_and_excludes_future(self):
        frame = pd.DataFrame({"date":list(range(22))+[0,19,21],
                              "stock":["a"]*22+["b"]*3,
                              "dynamic_leader_rank":list(range(22))+[8.,4.,2.]})
        score = smooth_centrality(frame)
        self.assertEqual(score[20],-10.5)
        self.assertEqual(score[-2],-6.)
        self.assertEqual(score[-1],-3.)
        past = frame.date<21
        np.testing.assert_allclose(score[past],smooth_centrality(frame[past]))
        self.assertAlmostEqual(turnover({1,2},{2,3,4}),2/3)

    def test_variant_gate_uses_source_volume_and_existing_weights(self):
        a = np.array([[0.,.4,.3,0.],[0.,0.,.1,.6],[.2,0.,0.,.1],[.2,0.,0.,0.]])
        cap = np.zeros(4)
        sector = np.zeros(4)
        rev = np.array([2.,1.,-1.,-2.])
        center = np.array([-.5,1.,.5,-1.])
        x = variants(rev,center,a,np.array([.1,.5,.2,.3]),
                     np.array([1.5,1.49,2.,.9]),sector,cap)
        expected = np.array([.1,.1,.075,.2/7])
        np.testing.assert_allclose(x["burst"],neutral(expected[:,None],sector,cap).ravel())
        tilt = np.array([1.125,.625,.875,1.375])
        np.testing.assert_allclose(x["periphery"],neutral((rev*tilt)[:,None],sector,cap).ravel())
        np.testing.assert_allclose(x["blend"],(x["reversal"]-center)/2)

    def test_no_source_satisfies_volume_gate(self):
        u = np.ones(5)
        x = variants(u,u,np.eye(5),u,u,u,u)
        np.testing.assert_array_equal(x["burst"],np.zeros(5))

    def test_raw_strength_and_normalized_concentration(self):
        a = np.array([[0.,3.,2.],[0.,0.,2.],[0.,1.,0.]])
        def reception(raw):
            x = factors(raw,np.arange(3),None,np.ones((61,3)),np.ones(3))
            self.assertEqual(x.shape,(3,len(FACTORS)))
            return x[:,[FACTORS.index(k) for k in RECEPTION]].T
        strength,hhi,net = reception(a)
        np.testing.assert_allclose(strength,[0.,4.,4.])
        np.testing.assert_allclose(hhi,[0.,.625,.5])
        np.testing.assert_allclose(net,[5.,-2.,-3.])
        np.testing.assert_allclose(reception(a*.1),[strength*.1,hhi,net*.1])

    def test_single_incoming_edge_and_symmetric_network(self):
        a = np.array([[0.,.2,0.],[.2,0.,0.],[0.,0.,0.]])
        x = factors(a,np.arange(3),None,np.zeros((61,3)),np.ones(3))
        np.testing.assert_array_equal(x[:,FACTORS.index("net_influence")],0.)
        np.testing.assert_array_equal(x[:,FACTORS.index("in_concentration")],[1.,1.,0.])

    def test_only_mature_ic_available(self):
        dates = pd.Series(pd.bdate_range("2020-01-01",periods=WINDOW+15))
        cols = [x for kind in KINDS for x in columns(kind)]
        frame = pd.DataFrame(np.random.default_rng(27).normal(size=(len(dates)*8,len(cols)+1)),
                             columns=cols+["y5"])
        frame["date"] = np.repeat(dates.to_numpy(),8)
        now = dates.iloc[-2]
        hist = prior_window(trailing_ic(frame,dates),now)
        self.assertEqual(hist.index[-1],dates.iloc[-3])
        self.assertEqual(len(hist),WINDOW)
        frame.loc[frame.date>=dates.iloc[-8],"y5"] *= -1
        pd.testing.assert_frame_equal(hist,prior_window(trailing_ic(frame,dates),now))

    def test_composite_rules(self):
        vals = np.random.default_rng(9).normal(size=(252,len(FACTORS)))
        vals[:,1] = vals[:,0]
        a,b,c = directions(vals)
        for w in [a,b,c]:
            self.assertAlmostEqual(abs(w).sum(),1)
            self.assertGreater(w@vals.mean(0),0)
        np.testing.assert_allclose(abs(a),1/len(FACTORS))
        np.testing.assert_allclose(b,vals.mean(0)/abs(vals.mean(0)).sum())
        reg = .75*np.cov(vals.T)+.25*np.diag(vals.var(0,ddof=1))+1e-8*np.eye(len(FACTORS))
        ratio = reg@c/vals.mean(0)
        np.testing.assert_allclose(ratio,ratio[0])

    def test_exposure_removal(self):
        rng = np.random.default_rng(4)
        controls = rng.normal(size=(120,7))
        sectors = np.arange(120)%8
        clean = orthogonalize(rng.normal(size=(120,len(FACTORS))),controls,sectors)
        c = np.clip(controls,*np.percentile(controls,[1,99],axis=0))
        np.testing.assert_allclose(c.T@clean,0,atol=1e-10)
        np.testing.assert_allclose(demean(clean.T,sectors),clean.T,atol=1e-10)

    def test_multilag_and_sparsity(self):
        x = np.random.default_rng(5).normal(size=(60,35))
        x[2:,1] = x[:-2,0]
        d = direction(x)
        score = sum((np.corrcoef(x[:-k,0],x[k:,1])[0,1] -
                     np.corrcoef(x[:-k,1],x[k:,0])[0,1])/k for k in (1,2,3))/(1+.5+1/3)
        self.assertAlmostEqual(d[0,1],score)
        np.testing.assert_allclose(d,-d.T,atol=1e-12)
        w = sparse(d)
        self.assertFalse(np.diagonal(w).any())
        self.assertFalse((w<0).any())
        self.assertLessEqual((w>0).sum(0).max(),10)
        u = np.maximum(w,w.T)
        np.testing.assert_array_equal(u,u.T)

    def test_sector_size_projection(self):
        rng = np.random.default_rng(8)
        sector = np.arange(80)%8
        cap = rng.normal(size=80)
        x = rng.normal(size=(80,len(FACTORS)))
        v = neutral(x,sector,cap)
        np.testing.assert_allclose(v.T@cap,0,atol=1e-10)
        np.testing.assert_allclose(demean(v.T,sector),v.T,atol=1e-10)
        np.testing.assert_allclose(v.std(axis=0),1)

    def test_edge_identity_and_leader_direction(self):
        ids = np.array([11,12,13])
        x = np.zeros((3,3))
        x[0,1:] = 1.
        old = x.copy()
        old[2,1] = 1.
        a = factors(x,ids,(np.array([11,12,99]),old),np.ones((61,3)),np.ones(3),True)
        self.assertGreater(a[0,8],a[1,8])
        self.assertAlmostEqual(a[1,9],.5)
        self.assertAlmostEqual(a[1,10],1/np.sqrt(2))
        self.assertAlmostEqual(a[2,9],0.)
        self.assertAlmostEqual(a[1,11],1.)
        self.assertAlmostEqual(a[2,11],0.)

    def test_fama_macbeth_projection_and_hac(self):
        rng = np.random.default_rng(9)
        c = rng.normal(size=(100,3))
        x = rng.normal(size=(100,1))
        g = np.arange(100)%4
        y = g + np.clip(c,*np.percentile(c,[1,99],axis=0)).sum(1)+.04*x[:,0]/x.std()
        self.assertAlmostEqual(daily_beta(x,y,c,g)[0],.04)
        b = rng.normal(size=200)
        z = b-b.mean()
        v = z@z+2*sum((1-k/5)*(z[k:]@z[:-k]) for k in range(1,5))
        self.assertAlmostEqual(nw(b,4)[0],np.sqrt(v/(200*199)))

    def test_relative_performance(self):
        nav = np.linspace(1,1.20,253)
        bench = np.linspace(1,1.10,253)
        summary = performance(nav,bench)
        self.assertAlmostEqual(summary["excess_cagr"],.10)
        self.assertAlmostEqual(summary["relative_cagr"],1.2/1.1-1)
        active = pd.Series(nav).pct_change()-pd.Series(bench).pct_change()
        self.assertAlmostEqual(summary["ir"],active.mean()/active.std()*np.sqrt(252))

    def test_rebuild_fills_and_detect_corruption(self):
        dates = pd.bdate_range("2023-08-25", periods=2)
        codes = pd.Index(["x"])
        px = np.array([[2.], [4.]])
        ledger = pd.DataFrame(dict(date=dates, stock=["x"]*2, before=[0., 1.],
                                   buy=[.5, 0], sell=[0, 1.], cost=[.0004, .0013]))
        match = rebuild(ledger, dates, codes, px, px)
        np.testing.assert_allclose(match, [.9996, 1.4983])
        ledger.loc[1, "before"] = .9
        with self.assertRaises(AssertionError):
            rebuild(ledger, dates, codes, px, px)
        ledger.loc[1, "before"] = 1.
        ledger.loc[1, "cost"] = .0018
        with self.assertRaises(AssertionError):
            rebuild(ledger, dates, codes, px, px)

    def test_halts_and_limits(self):
        codes = ["sh.600001", "sz.300123", "sh.600003", "sz.000001", "sh.688001"]
        buy, sell = permissions(codes, np.array([11, 11, 9, 10, 8.]),
                                np.full(5, 10.), np.zeros(5), np.array([1,1,1,0,1], bool))
        self.assertEqual(buy.tolist(), [False, True, True, False, True])
        self.assertEqual(sell.tolist(), [True, True, False, False, False])

    def test_cash_and_fee_budget(self):
        buy, _, cash = orders(np.ones(1), -1e-16, np.zeros(1), True, False, 0, 0)
        self.assertEqual((buy[0], cash), (0, 0))
        pos = np.array([1., 0., 0.])
        buy, sell, cash = orders(pos, 0, np.array([0., 0.5, 0.5]), True, True, .01, .02)
        np.testing.assert_allclose(buy, [0, .49/1.01, .49/1.01])
        self.assertEqual(sell.sum(), 1)
        self.assertAlmostEqual(cash, 0)

    def test_execution_timing_and_retry(self):
        d = pd.bdate_range("2023-01-03", periods=8)
        codes = pd.Index(["a", "b"])
        frame = pd.DataFrame(dict(date=[d[0]]*2, stock=codes, score=[1., 0.],
                                  open5=[np.nan, 1.]))
        target = schedule(frame, "score", d, codes, top=1)
        self.assertEqual(target[1].tolist(), [0])
        op = np.ones((8, 2))
        op[1, 0] = 2
        op[7, 0] = 3
        allow = np.ones_like(op, bool)
        sell = allow.copy()
        sell[6, 0] = False
        daily, ledger = simulate((d, codes, op, op, allow, sell, np.ones(8)), target, 0, True)
        self.assertTrue(ledger.blocked_sell.any())
        self.assertEqual(daily.nav.iloc[-1], 1.5)
        self.assertEqual(daily.positions.iloc[-1], 0)
        self.assertEqual(daily.nav.iloc[1], 1)

    def test_signature_matrix_matches_direct_sum(self):
        h = np.random.default_rng(19).normal(size=(60, 7))
        scores = area(h)
        for i in range(7):
            for j in range(7):
                value = sum(a[i]*b[j] - a[j]*b[i] for a, b in zip(h, h[1:])) / 2
                self.assertAlmostEqual(value, scores[i, j])
        np.testing.assert_allclose(area(h[::-1]), -scores, atol=1e-12)

    def test_neutrality(self):
        h = np.random.default_rng(21).normal(size=(8, 15))
        groups = np.arange(15) % 3
        cap = np.arange(1, 16)
        r = residualize(h, groups, cap)
        for j in range(3):
            np.testing.assert_allclose(r[:, groups == j].sum(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(r @ np.log(cap), 0, atol=1e-12)
        sector_only = residualize(h, groups, np.full(len(cap), np.nan))
        for j in range(3):
            sub = h[:, groups == j]
            np.testing.assert_allclose(sector_only[:, groups == j], sub - sub.mean(1, keepdims=True))

    def test_missing_signal_day_cannot_shift_schedule(self):
        days = pd.bdate_range("2025-01-02", periods=12)
        frame = pd.DataFrame(dict(date=days[[0, 2]], stock=["a", "a"], score=[1., 0.]))
        with self.assertRaises(ValueError):
            schedule(frame, "score", days, pd.Index(["a"]), top=1)

    def test_pairing_preserves_constant_difference(self):
        dates = pd.bdate_range("2023-11-01", "2024-02-28")
        delta = pd.Series(0.006, index=dates)
        np.testing.assert_allclose(paired_interval(delta, repeats=100), [0.006, 0.006])

    def test_interval_inclusive_after_snapshot(self):
        days = pd.date_range("2020-01-01", periods=4)
        frame = pd.DataFrame([dict(index="hs300", code="x", start=days[1], end=days[2],
                                   snapshot_query_date=days[0])])
        mask = membership(frame, days, pd.Index(["x"]), "hs300")
        self.assertEqual(mask.ravel().tolist(), [False, True, True, False])
        frame["start"] = days[0]
        with self.assertRaises(ValueError):
            membership(frame, days, pd.Index(["x"]), "hs300")

    def test_direction(self):
        x = np.random.default_rng(7).normal(size=300)
        direction, _ = links(np.column_stack([x, np.roll(x, 1)]))
        self.assertGreater(direction[0, 1], 0.8)
        np.testing.assert_allclose(direction, -direction.T)
        nodes, weights = strongest(direction, 1)
        self.assertEqual(nodes[0, 1], 0)
        self.assertEqual(weights[0, 1], 1)
        self.assertTrue(np.isnan(weights[0, 0]))

    def test_targets_and_embargo(self):
        prices = pd.DataFrame(np.arange(1., 12.))
        self.assertAlmostEqual(targets(prices, prices)["open5"].iloc[0, 0], 7 / 2 - 1)
        days = pd.Series(pd.bdate_range("2021-01-01", "2024-01-31"))
        train, test = split_dates(days, 2023)
        self.assertLess(days[train.index[-1] + 6], test.iloc[0])
        self.assertEqual(days[test.index[-1] + 6].year, 2023)

    def test_future_and_suspension(self):
        n, m = 80, 16
        rng = np.random.default_rng(17)
        panel = dict(dates=pd.bdate_range("2020-01-01", periods=n).values,
                     stocks=np.arange(m), hs300=np.ones((n, m), bool),
                     float_cap_proxy=np.ones((n, m)), industry=np.ones((n, m)),
                     tradestatus=np.ones((n, m)), is_st=np.zeros((n, m)),
                     open=rng.uniform(9, 10, (n, m)), close=rng.uniform(9, 10, (n, m)),
                     volume=rng.uniform(1, 100, (n, m)), turn=np.ones((n, m)))
        first = build(panel, "hs300", k=3)
        panel["tradestatus"][70, 0] = 0
        panel["open"][70:] *= 3
        panel["close"][70:] *= 2
        second = build(panel, "hs300", k=3)
        cutoff = panel["dates"][70]
        fields = ["date", "stock", *BASE, *EXTRA, *GRAPH]
        pd.testing.assert_frame_equal(first.loc[first.date < cutoff, fields],
                                      second.loc[second.date < cutoff, fields])
        self.assertFalse(((second.stock == 0) & (second.date >= cutoff)).any())

    def test_daily_average_ranks(self):
        frame = pd.DataFrame(dict(date=[1]*4 + [2]*4, x=[0, 0, 1, 2]*2,
                                  y=[1, 1, 2, 3, 4, 4, 2, 1]))
        np.testing.assert_allclose(rank_ic(frame, ["x"], "y").x, [1, -1])


if __name__ == "__main__":
    unittest.main()
