"""Recompute article results and Figures 2–4 from the archived window-level data."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY=['cohort_batch','chamber','period','phase_idx','datetime']
COUNTS={'first':3647,'second':2768}
CASES=[('first_to_first','first_native','first'),('first_to_second','first_to_second','second'),
       ('second_to_first','second_to_first','first'),('second_to_second','second_native','second'),
       ('pooled_to_first','pooled','first'),('pooled_to_second','pooled','second'),('pooled_all','pooled',None)]
MODES=['full','no_ecg','no_imu','no_ecg_no_imu']


def read(p): return pd.read_csv(p,encoding='utf-8-sig',float_precision='round_trip')


def write(d,p): d.to_csv(p,index=False,encoding='utf-8-sig')


def equal(a,b): np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-10,equal_nan=True)


def score(d,pred):
    y=d.observed.to_numpy();e=d[pred].to_numpy()-y
    assert np.isfinite(e).all()
    return dict(windows=len(d),pigs=d.pig.nunique(),units=d.experimental_unit.nunique(),
                r2=1-(e@e)/np.sum((y-y.mean())**2),mae=np.abs(e).mean(),
                rmse=np.sqrt(np.mean(e**2)),bias=e.mean())


def calibrate(d, methods):
    cv=pd.DataFrame({c:d[c].copy() for c in methods}).rename(columns=lambda x:x+'_cal')
    cv['any_early']=False;cv['both_early']=False
    for _,s in d.groupby(['cohort_batch','pig','experimental_unit']):
        f=s[s.phase_idx.isin([2,3,4])];e=s[s.phase_idx.isin([0,1])]
        if len(f):e=e[e.datetime+30<=f.datetime.min()]
        cv.loc[s.index,'any_early']=bool(len(e));cv.loc[s.index,'both_early']=set(e.phase_idx)=={0,1}
        into=f.index[f.phase_idx.isin([2,3])]
        for m in methods:
            avg=e[m].mean(); factor=1+.5*(e.observed.mean()/avg-1) if np.isfinite(avg) and avg>0 else 1.
            cv.loc[into,m+'_cal']*=factor
    return cv


def groups(d):
    f=d.phase_idx.isin([2,3,4]); a=f&d.any_early; b=f&d.both_early
    return {'all_direct':d,'followup_policy':d[f],'followup_any_early':d[a],
            'followup_both_early':d[b],'fed_both_early':d[b&d.phase_idx.isin([2,3])],
            'fasting_both_early':d[b&d.phase_idx.eq(4)]}


def ablation(data, ref):
    records=[]
    for method in MODES:
        z=score(data,method)
        pairs=data.assign(a=(data[method]-data.observed).abs(),b=(data.full-data.observed).abs())
        pairs=pairs.groupby(['cohort_batch','pig'])[['a','b']].mean()
        delta=pairs.a-pairs.b; bounds=[np.nan,np.nan]
        if method!='full':
            rng=np.random.default_rng(20261127)
            boot=[rng.choice(q.to_numpy(),size=(20000,len(q))) for _,q in delta.groupby(level=0)]
            bounds=np.quantile(np.column_stack(boot).mean(axis=1),[.025,.975])
        records.append(dict(model=method,**z,pig_equal_mae=pairs.a.mean(),delta_mae_equal_pig=delta.mean(),ci95_low=bounds[0],ci95_high=bounds[1]))
    results=pd.DataFrame(records)
    for k in ['windows','pigs','units','r2','mae','rmse','pig_equal_mae','delta_mae_equal_pig','ci95_low','ci95_high']:
        equal(results[k],ref[k]);
    equal(results.bias,ref.signed_bias)
    return results


def fit_fold_check(d,fold):
    a=fold[(fold.inner==0)&(fold.side=='test')]; tr=fold[(fold.inner==0)&(fold.side=='train')]
    assert a.pig.is_unique and set(a.pig)==set(d.pig)
    assert (d.pig.map(a.set_index('pig').outer)==d.outer_fold).all()
    for n in a.outer.unique():
        assert set(a[a.outer==n].pig).isdisjoint(tr[tr.outer==n].pig)
        inner=fold[(fold.outer==n)&(fold.inner>0)]
        outer_train=set(tr[tr.outer==n].pig)
        for _,g in inner.groupby('inner'):
            train=set(g[g.side=='train'].pig)
            hold=set(g[~g.side.eq('train')].pig)
            assert train.isdisjoint(hold) and train|hold==outer_train


def validate_second(p):
    d=read(p/'windows.csv'); v=read(p/'visits.csv'); f=read(p/'sample_flow_by_phase.csv')
    assert not d.duplicated(KEY).any() and len(d)==2768 and d.pig.nunique()==12
    assert set(d.cohort_batch)=={'second'} and d.experimental_unit.nunique()==len(v)==24
    assert len(read(p/'data_dictionary.csv'))==len(d.columns) and d.valid_coverage_seconds.ge(1710).all()
    assert f.main_n.sum()==2768 and f.previous_n.sum()==2859
    equal(d.target_equivalent_kcal30,d.observed_energy_on_valid_coverage_kcal/d.valid_coverage_seconds*1800)
    return dict(windows=len(d),pigs=d.pig.nunique(),visits=len(v),candidate_windows=int(f.previous_n.sum()))


def run(p,out,figures):
    panel=read(p/'windows.csv'); assert not panel.duplicated(KEY).any() and panel.groupby('cohort_batch').size().to_dict()==COUNTS
    assert panel.pig.nunique()==24 and panel.experimental_unit.nunique()==48 and panel.valid_coverage_seconds.ge(1710).all()
    equal(panel.target_equivalent_kcal30,panel.observed_energy_on_valid_coverage_kcal/panel.valid_coverage_seconds*1800)
    gold=panel.set_index(KEY).sort_index(); arms={}
    methods=['full','reference','hr','imu','both']
    for arm in ('pooled','first_native','second_native','first_projected','second_projected','first_to_second','second_to_first'):
        d=read(p/'predictions'/f'{arm}.csv').sort_values(KEY).reset_index(drop=True)
        g=gold.loc[pd.MultiIndex.from_frame(d[KEY])]; assert not d.duplicated(KEY).any()
        assert d.pig.tolist()==g.pig.tolist();equal(d.observed,g.target_equivalent_kcal30)
        if '_to_' not in arm: fit_fold_check(d,read(p/'folds'/f'{arm}.csv'))
        else:
            source,target=arm.split('_to_'); assert set(d.cohort_batch)=={target}
            assert set(d.pig).isdisjoint(panel.loc[panel.cohort_batch.eq(source),'pig'])
            equal(d.full,d[[f'source_fold_{i}' for i in range(1,6)]].mean(axis=1))
        c=calibrate(d,methods)
        for x in c:
            if x in ('any_early','both_early'): assert c[x].equals(d[x])
            else: equal(c[x],d[x])
        arms[arm]=d
    rows=[]; directs=[]
    for case,arm,test in CASES+[('first_projected','first_projected','first'),('second_projected','second_projected','second')]:
        d=arms[arm] if test is None else arms[arm][arms[arm].cohort_batch.eq(test)]
        if test: assert len(d)==COUNTS[test]
        for scope,z in groups(d).items():
            if scope=='all_direct' and case in {a for a,_,_ in CASES[:6]}: directs.append(z)
            for m in ['full'] if scope=='all_direct' else ('full','full_cal'):
                rows.append(dict(case=case,scope=scope,model=m,**score(z,m)))
    q=pd.DataFrame(rows); expected=read(p/'reference'/'main_pooled_and_cross_batch_metrics.csv')
    cols=['case','scope','model']; nums=['windows','pigs','units','r2','mae','rmse','bias']
    observed=q.set_index(cols); exp=expected[(expected.model.isin(['full','full_cal'])) & expected.case.isin(q.case)].set_index(cols)
    assert len(exp)>0 and exp.index.is_unique and set(exp.index)<=set(observed.index)
    equal(observed.loc[exp.index,nums],exp[nums]);
    abl=read(p/'ablation/predictions.csv'); assert not abl.duplicated(KEY).any() and len(abl)==6415
    refs=arms['pooled'].set_index(KEY).loc[pd.MultiIndex.from_frame(abl[KEY])]; assert abl.pig.tolist()==refs.pig.tolist()
    equal(abl.observed,refs.observed); equal(abl.full,refs.full)
    ab=ablation(abl,read(p/'reference'/'main_ablation_4_rows_verified.csv'))
    pair=[]
    for b,proj in [('first','first_projected'),('second','second_projected')]:
        m=arms['pooled'][arms['pooled'].cohort_batch.eq(b)].merge(arms[proj],on=KEY,validate='one_to_one',suffixes=('_pool','_single'))
        assert len(m)==COUNTS[b] and m.pig_pool.equals(m.pig_single) and m.outer_fold_pool.equals(m.outer_fold_single)
        equal(m.observed_pool,m.observed_single)
        for scope,f in [('all_direct',m.index==m.index),('followup_policy',m.phase_idx.isin([2,3,4])),
                        ('followup_both_early',m.phase_idx.isin([2,3,4])&m.both_early_pool&m.both_early_single)]:
            d=m.loc[f];
            for method in ['full'] if scope=='all_direct' else ['full','full_cal']:
                e=(d[method+'_pool']-d.observed_pool).abs()-(d[method+'_single']-d.observed_single).abs()
                delta=e.groupby(d.pig_pool).mean()
                pair.append(dict(target=b,scope=scope,model=method,windows=len(d),pigs=len(delta),delta_pool_minus_single=delta.mean()))
    paired=pd.DataFrame(pair); archived=read(p/'reference'/'pooled_vs_single_same_fold_paired.csv').set_index(['target','scope','model']); px=paired.set_index(archived.index.names)
    equal(px[['windows','pigs','delta_pool_minus_single']],archived.loc[px.index,['windows','pigs','delta_pool_minus_single']])
    out.mkdir(); write(q,out/'prediction_metrics.csv');write(ab,out/'main_ablation.csv');write(paired,out/'same_fold_point_comparison.csv')
    if figures:
        from figures import design, direct, transfer
        design(panel,out);direct(directs,out);transfer(arms,out)
    return dict(status='VERIFIED',windows=len(panel),pigs=panel.pig.nunique(),prediction_metric_rows_verified=len(exp),
                ablation_rows_verified=len(ab),same_fold_rows_verified=len(px),figures=figures)


def main():
    a=argparse.ArgumentParser(description=__doc__);s=a.add_subparsers(dest='action',required=True)
    x=s.add_parser('verify-cohort2'); x.add_argument('--data',type=Path,required=True)
    y=s.add_parser('reproduce'); y.add_argument('--data',type=Path,required=True);y.add_argument('--out',type=Path,required=True);y.add_argument('--no-figures',action='store_true')
    q=a.parse_args(); result=validate_second(q.data) if q.action=='verify-cohort2' else run(q.data,q.out,not q.no_figures)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
