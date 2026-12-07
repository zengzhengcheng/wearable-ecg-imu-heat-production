"""Train the paper pipeline on the audited analysis-ready data. No raw-data access."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(name,'1')

import numpy as np
import pandas as pd

import actual_core as core
import actual_helpers as helper

HERE=Path(__file__).resolve().parent
KEY=['cohort_batch','chamber','period','phase_idx','datetime']
ID=KEY+['pig','experimental_unit']
HPO='target_equivalent_kcal30'
ARMS={'pooled':None,'first_native':'first','second_native':'second',
      'first_projected':'first','second_projected':'second'}
COUNTS={'first':3647,'second':2768}
DROP={'no_ecg':{'ECG'},'no_imu':{'IMU'},'no_ecg_no_imu':{'ECG','IMU'}}
BLOCK={'cohort_batch','pig','period','experimental_unit','datetime','bin_end','phase_idx','diet_code',
       'outer_fold_pooled','outer_fold_native','outer_fold_projected',HPO,'observed',
       'observed_energy_on_valid_coverage_kcal','valid_coverage_seconds',core.TARGET,core.RAW_TARGET}


def read(p): return pd.read_csv(p,encoding='utf-8-sig',float_precision='round_trip')


def obj(p): return json.loads(p.read_text(encoding='utf-8-sig'))


def js(p,d): p.write_text(json.dumps(core.to_builtin(d),indent=2,ensure_ascii=False)+'\n',encoding='utf8')


def write(d,p): d.to_csv(p,index=False,encoding='utf-8-sig')


def get_input(data):
    windows=read(data/'windows.csv')
    assert windows.groupby('cohort_batch').size().to_dict()==COUNTS
    assert len(windows)==6415 and windows.pig.nunique()==24 and windows.experimental_unit.nunique()==48
    assert not windows.duplicated(KEY).any() and windows.valid_coverage_seconds.ge(1710).all()
    assert (windows.bin_end-windows.datetime).eq(30).all() and windows.weight.gt(0).all()
    np.testing.assert_allclose(windows[HPO],1800*windows.observed_energy_on_valid_coverage_kcal/windows.valid_coverage_seconds,
                               rtol=1e-11,atol=1e-10)
    assert windows[HPO].gt(0).all()
    contract=obj(HERE/'model_spec.json'); deps=contract['modality_dependencies']; specs=contract['features']
    used={k for s in specs.values() for k in s['numeric']+s['categorical']}
    assert set(deps)==used and used<=set(windows) and not used&BLOCK
    assert all('target' not in f.lower() and 'hp_' not in f.lower() and 'ear_tag' not in f.lower() for f in used)
    mapping=read(data/'feature_mapping.csv')
    assert not mapping.duplicated(['branch','encoding','model_field']).any()
    for label,s in specs.items():
        for kind in ('numeric','categorical'):
            e=mapping[(mapping.branch==label)&(mapping.encoding==kind)]
            assert e.model_field.tolist()==e.analysis_ready_field.tolist()==s[kind]
    assert {k:sum(map(len,v.values())) for k,v in specs.items()}=={
        'compact_base':123,'compact_feed_event':153,'full_motion':243,'full_motion_feed_event':273}
    cats={c for s in specs.values() for c in s['categorical']}
    for c in cats:
        windows[c]=windows[c].astype('string').fillna('__MISSING__')
    windows[core.RAW_TARGET]=windows[HPO]/6
    windows[core.TARGET]=windows[core.RAW_TARGET]/windows.weight.pow(.75)
    windows['_outer_group']=windows.pig
    candidates=helper.confirm_candidates('evaluate'); assert candidates==contract['candidates']
    assert list(core.SEEDS)==contract['seeds'] and core.SELECTION_SEED==contract['selection_seed']
    work=[(k,s,c) for k,s in specs.items() for c in candidates if core.candidate_allowed(c,k)]
    assert len(work)==66 and len(candidates)==17
    return windows,specs,deps,work,candidates


def roles(data,panel,arm):
    batch=ARMS[arm]
    frame=(panel if batch is None else panel[panel.cohort_batch.eq(batch)]).reset_index(drop=True)
    fold=read(data/'folds'/f'{arm}.csv')
    assert sorted(fold.outer.unique())==list(range(1,6))
    test=fold[(fold.inner==0)&fold.side.eq('test')]
    assert test.pig.is_unique and set(test.pig)==set(frame.pig)
    base=frame.pig.map(test.set_index('pig').outer)
    fold_name=('outer_fold_pooled' if arm=='pooled' else 'outer_fold_native' if arm.endswith('_native') else 'outer_fold_projected')
    assert base.eq(frame[fold_name]).all()
    if arm.endswith('_projected'): assert base.eq(frame.outer_fold_pooled).all()
    counts=frame.groupby('pig').size(); assert fold.windows.eq(fold.pig.map(counts)).all()
    splits={i:helper.parse_split(frame,fold,i) for i in range(1,6)}
    assert sum(len(test) for _,test,_ in splits.values())==len(frame)
    return frame,splits


def fitted(choices,specs,train,targets,seeds):
    y=train[core.TARGET].to_numpy(); output=[{} for _ in targets]
    for i,ch in enumerate(choices,1):
        spec=specs[ch['variant']]; c=ch['candidate']
        x=helper.x_fields(train,spec); val=[helper.x_fields(z,spec) for z in targets]
        for seed in seeds:
            model=core.make_estimator(c,spec,seed)
            model.fit(x,y)
            for d,z in zip(output,val):
                pred=np.asarray(model.predict(z),dtype=float)
                assert pred.shape==(len(z),) and np.isfinite(pred).all()
                d[f'norm_component_{i}_seed_{seed}']=pred
    return output


def pred_frame(frame,parts,fold):
    d=frame[ID].assign(observed=frame[HPO],outer_fold=fold,weight=frame.weight)
    for k,v in parts.items():d[k]=v
    d['full']=np.column_stack(list(parts.values())).mean(axis=1)*6*frame.weight.pow(.75)
    return d.reset_index(drop=True)


def ranking(train,inner,work,workers):
    def one(q):
        variant,spec,c=q
        pred=core.fit_oof(train,spec,c,inner,seed=core.SELECTION_SEED)
        m=core.metrics(train,pred)
        return dict(variant=variant,candidate=c,selection_score=float(m['r2_norm_pool']),metrics=m)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        result=list(pool.map(one,work))
    result.sort(key=lambda r:r['selection_score'] if np.isfinite(r['selection_score']) else -np.inf,reverse=True)
    return result


def calibration(rows,out):
    d=rows.copy().reset_index(drop=True); minute=d.datetime.copy()
    # Use an arbitrary epoch to adapt study-relative minutes to the archived
    # timedelta logic. Units remain separated by cohort and visit.
    d['datetime']=pd.Timestamp('2000-01-01')+pd.to_timedelta(minute,unit='min')
    c=helper.calibrated(d,['full',*helper.SIGNALS],'observed',out)
    c['datetime']=minute
    audit=read(out/'calibration_by_unit.csv')
    for f in ('first_early','last_early','first_followup'):
        t=pd.to_datetime(audit.pop(f),errors='coerce')
        audit[f+'_relative_min']=(t-pd.Timestamp('2000-01-01')).dt.total_seconds()/60
    write(audit,out/'calibration_by_unit.csv')
    return c


def smoke_work(specs):
    return [('compact_base',specs['compact_base'],dict(name='ridge_smoke',family='ridge',params={'alpha':10})),
            ('compact_base',specs['compact_base'],dict(name='elastic_smoke',family='elastic',params={'alpha':.01,'l1_ratio':.2,'max_iter':20000})),
            ('compact_base',specs['compact_base'],dict(name='xgb_smoke',family='xgb',params={'n_estimators':8,'max_depth':2,'learning_rate':.1}))]


def summary(d,cols):
    out=[]
    for scope,sub,methods in [('all_direct',d,cols)]+([
        ('phases_2_to_4',d[d.phase_idx.isin([2,3,4])],['full','full_cal']),
        ('phases_2_to_4_both_early',d[d.phase_idx.isin([2,3,4])&d.both_early],['full','full_cal'])] if 'full_cal' in d else []):
        for m in methods:
            err=sub[m]-sub.observed
            pig=err.abs().groupby(sub.pig).mean()
            out.append(dict(scope=scope,model=m,windows=len(sub),pigs=len(pig),r2=core.safe_r2(sub.observed.to_numpy(),sub[m].to_numpy()),
                mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),signed_bias=err.mean(),pig_equal_mae=pig.mean()))
    return pd.DataFrame(out)


def train(a,panel,specs,work):
    frame,splits=roles(a.data,panel,a.arm)
    assert not a.transfer or a.arm in ('first_native','second_native'), 'Only native source models can transfer'
    dest=None
    if a.transfer:
        b='second' if a.arm=='first_native' else 'first'
        dest=panel[panel.cohort_batch.eq(b)].reset_index(drop=True)
        assert set(dest.pig).isdisjoint(frame.pig)
    selection=smoke_work(specs) if a.smoke else work
    seeds=(42,) if a.smoke else core.SEEDS
    chosen_folds=[a.fold] if a.smoke else list(splits)
    o=a.out;o.mkdir(parents=False)
    reports=[];held=[];cross={}
    for n in chosen_folds:
        tr,te,inner=splits[n];q=o/f'fold_{n}';q.mkdir()
        ranks=ranking(tr,inner,selection,a.workers)
        picks=core.diverse_top(ranks,count=3); assert len(picks)==3
        y=fitted(picks,specs,tr,[te] if dest is None else [te,dest],seeds)
        pr=pred_frame(te,y[0],n)
        for name in helper.SIGNALS:pr[name]=helper.baseline_fit(tr,te,name,HPO)
        write(pr,q/'direct_oof.csv');js(q/'inner_ranking.json',ranks);js(q/'blend_components.json',picks)
        held.append(pr)
        if dest is not None: cross[f'source_fold_{n}']=pred_frame(dest,y[1],n).full
        reports.append(dict(fold=n,inner_splits=len(inner),training_windows=len(tr),held_windows=len(te),
                            train_pigs=tr.pig.nunique(),held_pigs=te.pig.nunique(),selection_pairs=len(ranks),components=len(picks)*len(seeds)))
    df=pd.concat(held,ignore_index=True);assert not df.duplicated(KEY).any()
    if a.smoke:
        write(df,o/'smoke_direct_oof.csv')
    else:
        assert len(df)==len(frame)
        cal=calibration(df,o);write(cal,o/'window_predictions.csv');write(summary(cal,['full']),o/'metrics.csv')
    if dest is not None:
        d=dest[ID].assign(observed=dest[HPO],weight=dest.weight)
        for name,v in cross.items():d[name]=v
        d['full']=d[list(cross)].mean(axis=1)
        for name in helper.SIGNALS:d[name]=helper.baseline_fit(frame,dest,name,HPO)
        t=o/'transfer';t.mkdir()
        if a.smoke:write(d,t/'smoke_direct_transfer.csv')
        else:
            cal=calibration(d,t);write(cal,t/'window_predictions.csv');write(summary(cal,['full']),t/'metrics.csv')
    info=dict(status='SMOKE_NOT_FULL_RUN' if a.smoke else 'COMPLETED',arm=a.arm,folds=reports,
              transfer_rows=0 if dest is None else len(dest),full_hyperparameter_search=not a.smoke)
    js(o/'RUN_RESULTS.json',info);return info


def ablation(a,panel,specs,deps,candidates):
    _,splits=roles(a.data,panel,'pooled')
    c=read(a.data/'reference'/'frozen_component_parameters.csv').query("arm == 'pooled'")
    assert len(c)==15 and not c.duplicated(['outer_fold','component']).any()
    lookup={x['name']:x for x in candidates}
    old=read(a.data/'predictions'/'pooled.csv')[ID+['outer_fold','observed','full']]
    assert len(old)==6415 and not old.duplicated(KEY).any()
    o=a.out;o.mkdir(); retained=[];pieces=[]
    seeds=(42,) if a.smoke else core.SEEDS
    for n in [a.fold] if a.smoke else list(splits):
        tr,te,_=splits[n];d=te[ID].reset_index(drop=True)
        d=d.merge(old,on=ID,validate='one_to_one',sort=False)
        assert len(d)==len(te) and d.outer_fold.eq(n).all()
        # The merge may coerce pandas StringDtype on chamber to object.
        # Check row order by values, not dtype metadata.
        for k in KEY:np.testing.assert_array_equal(d[k].to_numpy(),te[k].to_numpy(),err_msg=k)
        np.testing.assert_allclose(d.observed,te[HPO],rtol=1e-12,atol=1e-10)
        picks=[]
        f=c[c.outer_fold.eq(n)].sort_values('component')
        for q in f.itertuples(index=False):
            cand=lookup[q.name];assert q.family==cand['family'] and json.loads(q.parameters)==cand['params'];assert q.seeds=='13;42;2026'
            picks.append(dict(variant=q.variant,candidate=cand))
        assert len(picks)==3 and len({ch['candidate']['family'] for ch in picks})==3
        for label,remove in DROP.items():
            spec={k:{kind:[v for v in cols if set(deps[v].split('+')).isdisjoint(remove)] for kind,cols in s.items()}
                  for k,s in specs.items()}
            for ch in picks:
                v=ch['variant']
                for kind,cols in specs[v].items():
                    retained.extend(dict(fold=n,arm=label,variant=v,algorithm=ch['candidate']['name'],field=x,
                        encoding=kind,dependency=deps[x],included=x in spec[v][kind]) for x in cols)
            parts=fitted(picks,spec,tr,[te],seeds)[0]
            d[label]=pred_frame(te,parts,n).full
        pieces.append(d)
    out=pd.concat(pieces,ignore_index=True)
    assert not out.duplicated(KEY).any()
    if not a.smoke: assert len(out)==6415
    write(out,o/('smoke_ablation.csv' if a.smoke else 'window_predictions.csv'))
    write(pd.DataFrame(retained),o/'component_feature_membership.csv')
    if not a.smoke:
        metrics=summary(out,['full',*DROP]); ref=(out.full-out.observed).abs()
        for model in DROP:
            err=(out[model]-out.observed).abs()-ref
            d=err.groupby([out.cohort_batch,out.pig],sort=True).mean()
            rng=np.random.default_rng(20261127)
            sample=np.column_stack([rng.choice(q.to_numpy(),size=(20000,len(q))) for _,q in d.groupby(level=0,sort=True)])
            lo,hi=np.quantile(sample.mean(axis=1),[.025,.975]); who=metrics.model.eq(model)
            metrics.loc[who,['delta_mae_equal_pig','ci95_low','ci95_high']]=[d.mean(),lo,hi]
        metrics.loc[metrics.model.eq('full'),'delta_mae_equal_pig']=0.
        write(metrics,o/'main_ablation_metrics.csv')
    info=dict(status='SMOKE_NOT_FULL_RUN' if a.smoke else 'COMPLETED',rows=len(out),pigs=out.pig.nunique(),
              reference='stored direct full-model OOF',no_reselection=True,changed_arms_refit_with_seeds=len(pieces)*3*3*len(seeds),
              modes=list(DROP),seeds=list(seeds))
    js(o/'RUN_RESULTS.json',info);return info


def main():
    p=argparse.ArgumentParser(description=__doc__); cmds=p.add_subparsers(dest='command',required=True)
    for action in ('validate','train','ablate'):
        q=cmds.add_parser(action);q.add_argument('--data',type=Path,required=True)
        if action!='validate':
            q.add_argument('--out',type=Path,required=True);q.add_argument('--smoke',action='store_true');q.add_argument('--fold',type=int)
        if action=='train':
            q.add_argument('--arm',choices=ARMS,required=True);q.add_argument('--workers',type=int,choices=[1,2,3],default=1)
            q.add_argument('--transfer',action='store_true')
    a=p.parse_args()
    if a.command!='validate':
        if a.smoke and a.fold is None:a.fold=4
        if a.fold is not None and (not a.smoke or a.fold not in range(1,6)):p.error('--fold is allowed only in smoke mode, from 1 to 5')
        if a.out.exists():p.error('Output already exists; refuse to overwrite')
    panel,specs,deps,work,cand=get_input(a.data)
    if a.command=='validate':
        for arm in ARMS:roles(a.data,panel,arm)
        result=dict(status='VALIDATED_NOT_TRAINED',windows=len(panel),pigs=panel.pig.nunique(),arms=list(ARMS),
                    splits_each='5 outer x 3 inner',feature_branches=list(specs),feature_union=len(deps),candidate_library=len(cand),inner_pairs_per_outer=len(work))
    elif a.command=='train':result=train(a,panel,specs,work)
    else:result=ablation(a,panel,specs,deps,cand)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
