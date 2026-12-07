"""Source-derived library extension, fold parser, Ridge contrasts and calibration."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import actual_core as core

NEW_CANDIDATES = [{'name': 'cat_d4', 'family': 'cat', 'params': {'iterations': 600, 'depth': 4, 'learning_rate': 0.05}}, {'name': 'cat_d8', 'family': 'cat', 'params': {'iterations': 650, 'depth': 8, 'learning_rate': 0.03}}, {'name': 'lgb_deep', 'family': 'lgb', 'params': {'n_estimators': 900, 'learning_rate': 0.03, 'num_leaves': 63}}, {'name': 'xgb_d5', 'family': 'xgb', 'params': {'n_estimators': 700, 'learning_rate': 0.04, 'max_depth': 5}}]

SMOKE_CANDIDATE_NAMES = {'ridge_a10', 'cat_d5', 'cat_d8', 'lgb_medium', 'xgb_d3', 'xgb_d5'}

def confirm_candidates(mode: str) -> list[dict[str, object]]:
    """Frozen thirteen plus the four exploration winners (17 total)."""
    candidates = [{**candidate, 'params': dict(candidate['params'])} for candidate in core.candidate_library('evaluate')]
    candidates += [{**candidate, 'params': dict(candidate['params'])} for candidate in NEW_CANDIDATES]
    if mode == 'smoke':
        kept = [candidate for candidate in candidates if str(candidate['name']) in SMOKE_CANDIDATE_NAMES]
        missing = SMOKE_CANDIDATE_NAMES - {str(candidate['name']) for candidate in kept}
        if missing:
            raise ValueError(f'smoke candidates missing: {sorted(missing)}')
        return kept
    return candidates

def parse_split(frame, folds, j):
    test = set(folds.loc[(folds.outer == j) & (folds.side == 'test'), 'pig'])
    train = set(folds.loc[(folds.outer == j) & (folds.inner == 0) & (folds.side == 'train'), 'pig'])
    assert test and train == set(frame.pig) - test
    a = frame[frame.pig.isin(train)].reset_index(drop=True)
    b = frame[frame.pig.isin(test)].reset_index(drop=True)
    inner = []
    for i in range(1, 4):
        g = folds[(folds.outer == j) & (folds.inner == i)]
        tv = set(g.loc[g.side == 'validation', 'pig'])
        tr = set(g.loc[g.side == 'train', 'pig'])
        assert tv and tv.isdisjoint(test) and (tr == train - tv)
        inner.append((np.flatnonzero(a.pig.isin(tr)), np.flatnonzero(a.pig.isin(tv))))
    assert sorted(np.concatenate([v for _, v in inner])) == list(range(len(a)))
    return (a, b, inner)

def x_fields(frame, spec):
    return frame[spec['numeric'] + spec['categorical']].replace([np.inf, -np.inf], np.nan)

WINDOW = pd.Timedelta(minutes=30)

SIGNALS = {'reference': [], 'hr': ['HR_mean', 'SDNN'], 'imu': ['ODBA_mean', 'VeDBA_RMS_mean'], 'both': ['HR_mean', 'SDNN', 'ODBA_mean', 'VeDBA_RMS_mean']}

def write(frame, output, name):
    frame.to_csv(output / name, encoding='utf-8-sig', index=False)

def baseline_fit(train, test, domain, target):
    fields = ['weight', 'sin_hour', 'cos_hour', *SIGNALS[domain]]
    train_x = train[fields].assign(**{f'phase{i}': train.phase_idx.eq(i).astype(float) for i in range(5)})
    test_x = test[fields].assign(**{f'phase{i}': test.phase_idx.eq(i).astype(float) for i in range(5)})
    model = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), Ridge(alpha=30))
    model.fit(train_x.replace([np.inf, -np.inf], np.nan), train[target] / train.weight.pow(0.75))
    return model.predict(test_x.replace([np.inf, -np.inf], np.nan)) * test.weight.pow(0.75)

def calibrated(rows, methods, target, output):
    rows = rows.copy()
    rows['any_early'] = False
    rows['both_early'] = False
    rows['early_mean_only'] = np.nan
    for method in methods:
        rows[method + '_cal'] = rows[method]
    audit = []
    for key, sub in rows.groupby(['cohort_batch', 'chamber', 'period', 'pig', 'experimental_unit']):
        follow = sub[sub.phase_idx.isin([2, 3, 4])]
        early = sub[sub.phase_idx.isin([0, 1]) & np.isfinite(sub[target])]
        first_follow = follow.datetime.min()
        valid = early[(early.datetime + WINDOW).le(first_follow)] if len(follow) else early
        fed = follow[follow.phase_idx.isin([2, 3])]
        counts = valid.phase_idx.value_counts()
        rows.loc[sub.index, 'any_early'] = bool(len(valid))
        rows.loc[sub.index, 'both_early'] = bool(counts.get(0, 0) and counts.get(1, 0))
        truth = valid[target].mean()
        rows.loc[follow.index, 'early_mean_only'] = truth
        info = dict(zip(['cohort_batch', 'chamber', 'period', 'pig', 'experimental_unit'], key))
        info.update(phase0=int(counts.get(0, 0)), phase1=int(counts.get(1, 0)), invalid_time=len(early) - len(valid), fed=len(fed), fasting=len(follow) - len(fed), first_early=valid.datetime.min(), last_early=valid.datetime.max(), first_followup=first_follow)
        for method in methods:
            mean_pred = valid[method].mean()
            scale = 1 + 0.5 * (truth / mean_pred - 1) if np.isfinite(mean_pred) and mean_pred > 0 else 1.0
            rows.loc[fed.index, method + '_cal'] *= scale
            info[method + '_factor'] = scale
            info[method + '_factor_available'] = bool(np.isfinite(mean_pred) and mean_pred > 0)
        audit.append(info)
    write(pd.DataFrame(audit), output, 'calibration_by_unit.csv')
    return rows
