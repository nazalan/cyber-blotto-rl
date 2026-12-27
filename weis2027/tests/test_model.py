import numpy as np
import pandas as pd
from weis_blotto.game import (Day, History, REGIMES, make_view, candidates, integer_allocation,
                              turnover, solve, payoff_matrices, days_from_data)
from weis_blotto.data import cvss_score, vulnerable_vendors
from weis_blotto.agents import create
from weis_blotto.experiment import DEFAULT, split_days, train_agent, evaluate


def day(raw=(1.,2.,3.), fields=("a","b","c"), date="2025-01-01"):
    return Day(pd.Timestamp(date),fields,np.array([4.,5.,6.]),np.array(raw),np.array([3.,2.,1.]),"fixture","synthetic")


def test_budget_and_integer():
    for budget in (1,5,20,101):
        a=integer_allocation(np.array([.2,.3,.5]),budget)
        assert a.sum()==budget and (a>=0).all()
        assert a.dtype.kind=="i"
        v=make_view(day(),History(),0,REGIMES["R0"],(budget,20),.1,(0.,0.))
        assert np.all(candidates(v).sum(axis=1)==budget)


def test_no_hidden_epss_or_history_leakage():
    history=History()
    history.update(("a","b","c"),np.array([2,5,3]),np.array([3,5,2]),.8)
    other=History()
    other.update(("a","b","c"),np.array([0,10,0]),np.array([3,5,2]),.8)
    # D under R2 sees only severity and own previous action.
    x=make_view(day(),history,1,REGIMES["R2"],(10,10),.1,(0.,0.))
    y=make_view(day(raw=(99.,1.,0.)),other,1,REGIMES["R2"],(10,10),.1,(0.,0.))
    np.testing.assert_array_equal(x.features(),y.features())
    np.testing.assert_array_equal(candidates(x),candidates(y))
    # R3 exposes opponent history, so both variants now differ.
    x=make_view(day(),history,1,REGIMES["R3"],(10,10),.1,(0.,0.))
    y=make_view(day(),other,1,REGIMES["R3"],(10,10),.1,(0.,0.))
    assert not np.array_equal(x.features(),y.features())


def test_public_roster():
    frame=pd.DataFrame([dict(date=t,field=f,count=c,severity=1.,risk=r,model="x",source="synthetic")
                        for t in pd.date_range("2025-01-01",periods=3)
                        for f,c,r in [("a",10,1.),("b",5,0.01),("c",1,100.)]])
    a,_=days_from_data(frame,2)
    assert a[0].fields==("a","b")


def test_turnover_tracks_departure():
    h=History()
    h.update(("a","b","c"),np.array([2,3,5]),np.array([2,3,5]),.8)
    v=make_view(day(fields=("a","b","d")),h,1,REGIMES["R0"],(10,10),.1,(0.,0.05))
    assert np.isclose(turnover(np.array([[2,3,5]]),v)[0],.5)
    assert np.isclose(turnover(np.array([[10,0,0]]),v)[0],.8)


def test_saddle_and_ties():
    p,q=solve(np.array([[1.,-1.],[-1.,1.]]))
    np.testing.assert_allclose(p,[.5,.5],atol=1e-8)
    np.testing.assert_allclose(q,[.5,.5],atol=1e-8)
    a=np.array([[3,2],[5,0]])
    d=np.array([[3,2],[2,3]])
    gross,pot,real,M,_=payoff_matrices(a,d,np.array([.4,.6]),.1,np.zeros(2),np.zeros(2))
    assert gross[0,0]==0 and not pot[0,0] and real[0,0]==0
    assert np.isclose(gross[0,1],.36) and np.isclose(real[0,1],.9)
    np.testing.assert_array_equal(M,gross)


def test_data_parser():
    cve={"metrics":{"cvssMetricV31":[{"type":"Secondary","cvssData":{"baseScore":7}},
                                    {"type":"Primary","cvssData":{"baseScore":8}}]},
         "configurations":[{"nodes":[{"cpeMatch":[
             {"criteria":"cpe:2.3:a:vendor:product:*:*:*:*:*:*:*:*","vulnerable":True},
             {"criteria":"cpe:2.3:o:ignored:os:*:*:*:*:*:*:*:*","vulnerable":False}]}]}]}
    assert cvss_score(cve)==8
    assert vulnerable_vendors(cve)==["vendor"]


def test_chronological_split():
    ds=[day(date=t) for t in pd.date_range("2025-01-01",periods=20)]
    train,val,test=split_days(ds,DEFAULT)
    assert train[-1].date<val[0].date<test[0].date


def test_small_training_and_cross_play():
    ds=[day(date=t) for t in pd.date_range("2025-01-01",periods=12)]
    cfg={**DEFAULT,"batch":4,"width":16,"target_sync":4,"learn_every":1}
    agents={}
    for role in (0,1):
        agents[(role,"dqn")]=train_agent("dqn",role,ds[:8],REGIMES["R0"],(10,10),.1,(0.,.05),2,7,cfg)
    records=evaluate("dqn/dqn",agents,ds[8:],REGIMES["R0"],(10,10),.1,(0.,.05),1,7,cfg)
    assert len(records)==4
    for row in records:
        assert 0<=row["gross_loss"]<=1 and row["defender_cost"]>=row["gross_loss"]
        assert np.isclose(row["defender_retained"]+row["gross_loss"],1)
    oracle=evaluate("oracle/oracle",{},ds[8:],REGIMES["R0"],(10,10),.1,(0.,.05),1,7,cfg)
    assert max(x["stage_exploitability"] for x in oracle)<1e-6


def test_parallel_matches_sequential(tmp_path):
    import json
    from weis_blotto.data import synthetic
    from weis_blotto.experiment import run

    source=tmp_path/"fixture.csv"
    synthetic(source,days=15,seed=11)
    config=tmp_path/"tiny.json"
    config.write_text(json.dumps({
        "n_fields":[3],"budgets":[[5,5]],"regimes":["R0","R2"],
        "train_interactions":[1],"seeds":[1,2],"batch":2,"width":8,
        "learn_every":1,"target_sync":2,"save_models":False,
        "matches":["mixed/dqn","ref_dqn/dqn","oracle/oracle"]
    }))
    seq=tmp_path/"sequential"; parallel=tmp_path/"parallel"
    run(source,config,seq,"test",workers=1)
    run(source,config,parallel,"test",workers=2)
    a=pd.read_csv(seq/"daily.csv").drop(columns=["policy_ms"])
    b=pd.read_csv(parallel/"daily.csv").drop(columns=["policy_ms"])
    pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1e-7,atol=1e-9)
    # A worker-count change must not invalidate an otherwise identical run.
    run(source,config,parallel,"test",workers=1)
    c=pd.read_csv(parallel/"daily.csv").drop(columns=["policy_ms"])
    pd.testing.assert_frame_equal(b,c)


def test_group_keys_unique():
    from weis_blotto.experiment import _task_keys
    task=(5,[10,10],.1,[0.,.05],1,7)
    keys=_task_keys(task,DEFAULT)
    assert len(set(keys))==len(DEFAULT["regimes"])


def test_model_versions_ignore_archive_dates():
    from weis_blotto.analysis import model_versions
    headers=pd.Series(["#model_version:v2025.03.14,score_date:2025-04-01T12:00:00Z",
                       "#model_version:v2025.03.14,score_date:2025-04-02T12:00:00Z",
                       "#model_version:v2026.06.15,score_date:2026-06-15T12:00:00Z",
                       "synthetic"])
    assert model_versions(headers).tolist()==["v2025.03.14","v2025.03.14","v2026.06.15","synthetic"]


def test_paired_information_capacity(tmp_path):
    from weis_blotto.analysis import information_capacity
    rows=[]
    for date in ("2026-01-01","2026-01-02","2026-01-03"):
        for seed in (1,2):
            for budget,regime,cost in ((15,"R0",.3),(25,"R2",.45)):
                rows.append(dict(n_fields=10,budget_a=20,budget_d=budget,failure=.1,
                  switch_a=0,switch_d=.05,train_interactions=10,eval_interactions=1,
                  phase="validation",match="mixed/dqn",regime=regime,
                  seed=seed,date=date,defender_cost=cost))
    information_capacity(pd.DataFrame(rows),tmp_path,100,2)
    result=pd.read_csv(tmp_path/"information_capacity.csv")
    assert len(result)==1
    assert np.isclose(result.difference.iloc[0],.15)
    assert np.isclose(result.ci_low.iloc[0],.15)
    assert result.budget_informed.iloc[0]==15
    assert result.budget_uninformed.iloc[0]==25
