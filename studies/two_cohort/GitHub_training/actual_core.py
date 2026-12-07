"""Fitting primitives extracted from the model core used for the audited study."""
from __future__ import annotations
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

SEEDS = (13, 42, 2026)

SELECTION_SEED = 42

TARGET = 'HP_per_W075'

RAW_TARGET = 'HP_kcal'

def candidate_library(mode: str) -> list[dict[str, object]]:
    full = [{'name': 'ridge_a10', 'family': 'ridge', 'params': {'alpha': 10.0}}, {'name': 'ridge_a100', 'family': 'ridge', 'params': {'alpha': 100.0}}, {'name': 'elastic', 'family': 'elastic', 'params': {'alpha': 0.01, 'l1_ratio': 0.2, 'max_iter': 20000}}, {'name': 'svr_rbf', 'family': 'svr', 'params': {'C': 10.0, 'epsilon': 0.05, 'gamma': 'scale'}, 'exclude_full': True}, {'name': 'extra_leaf1', 'family': 'extra', 'params': {'n_estimators': 600, 'min_samples_leaf': 1, 'max_features': 0.75}}, {'name': 'extra_leaf3', 'family': 'extra', 'params': {'n_estimators': 600, 'min_samples_leaf': 3, 'max_features': 0.75}}, {'name': 'rf_leaf3', 'family': 'rf', 'params': {'n_estimators': 500, 'min_samples_leaf': 3, 'max_features': 0.7}}, {'name': 'histgb', 'family': 'histgb', 'params': {'max_iter': 400, 'learning_rate': 0.04, 'max_leaf_nodes': 20, 'l2_regularization': 2.0}}, {'name': 'lgb_small', 'family': 'lgb', 'params': {'n_estimators': 600, 'learning_rate': 0.025, 'num_leaves': 8, 'min_child_samples': 25, 'reg_lambda': 3.0}}, {'name': 'lgb_medium', 'family': 'lgb', 'params': {'n_estimators': 600, 'learning_rate': 0.025, 'num_leaves': 20, 'min_child_samples': 20, 'reg_lambda': 2.0}}, {'name': 'xgb_d3', 'family': 'xgb', 'params': {'n_estimators': 600, 'learning_rate': 0.025, 'max_depth': 3, 'min_child_weight': 3, 'reg_lambda': 3.0}}, {'name': 'cat_d5', 'family': 'cat', 'params': {'iterations': 600, 'depth': 5, 'learning_rate': 0.035, 'l2_leaf_reg': 5.0}}, {'name': 'cat_d7', 'family': 'cat', 'params': {'iterations': 650, 'depth': 7, 'learning_rate': 0.03, 'l2_leaf_reg': 8.0}}]
    if mode == 'smoke':
        wanted = {'ridge_a10', 'extra_leaf3', 'lgb_small', 'cat_d5'}
        smoke = [{**candidate, 'params': dict(candidate['params'])} for candidate in full if candidate['name'] in wanted]
        for candidate in smoke:
            params = candidate['params']
            if 'n_estimators' in params:
                params['n_estimators'] = 80
            if 'iterations' in params:
                params['iterations'] = 100
        return smoke
    return full

def candidate_allowed(candidate: dict[str, object], variant_name: str) -> bool:
    return not (bool(candidate.get('exclude_full', False)) and variant_name.startswith('full_'))

def make_preprocessor(spec: dict[str, list[str]]) -> ColumnTransformer:
    transformers: list[tuple[str, object, list[str]]] = [('numeric', SimpleImputer(strategy='median', add_indicator=True), spec['numeric'])]
    if spec['categorical']:
        categorical = Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
        transformers.append(('categorical', categorical, spec['categorical']))
    return ColumnTransformer(transformers, remainder='drop', verbose_feature_names_out=False)

def make_estimator(candidate: dict[str, object], spec: dict[str, list[str]], seed: int) -> Pipeline:
    family = str(candidate['family'])
    params = dict(candidate['params'])
    if family == 'ridge':
        model = Ridge(**params)
        scaler: object | None = StandardScaler()
    elif family == 'elastic':
        model = ElasticNet(**params, random_state=seed)
        scaler = RobustScaler()
    elif family == 'svr':
        model = SVR(**params)
        scaler = StandardScaler()
    elif family == 'extra':
        model = ExtraTreesRegressor(**params, n_jobs=4, random_state=seed)
        scaler = None
    elif family == 'rf':
        model = RandomForestRegressor(**params, n_jobs=4, random_state=seed)
        scaler = None
    elif family == 'histgb':
        model = HistGradientBoostingRegressor(**params, random_state=seed)
        scaler = None
    elif family == 'lgb':
        model = LGBMRegressor(**params, subsample=0.85, colsample_bytree=0.85, verbosity=-1, n_jobs=4, random_state=seed)
        scaler = None
    elif family == 'xgb':
        model = XGBRegressor(**params, subsample=0.85, colsample_bytree=0.8, objective='reg:squarederror', tree_method='hist', n_jobs=4, random_state=seed)
        scaler = None
    elif family == 'cat':
        model = CatBoostRegressor(**params, loss_function='RMSE', verbose=False, thread_count=4, random_seed=seed, allow_writing_files=False)
        scaler = None
    else:
        raise ValueError(f'unknown family: {family}')
    steps: list[tuple[str, object]] = [('preprocess', make_preprocessor(spec))]
    if scaler is not None:
        steps.append(('scale', scaler))
    steps.append(('model', model))
    return Pipeline(steps)

def safe_r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    if len(truth) < 2 or np.var(truth) <= 0:
        return float('nan')
    return float(r2_score(truth, prediction))

def hierarchical_r2(truth: np.ndarray, prediction: np.ndarray, groups: np.ndarray) -> tuple[float, int]:
    values: list[float] = []
    for group in pd.unique(groups):
        mask = groups == group
        score = safe_r2(truth[mask], prediction[mask])
        if np.isfinite(score):
            values.append(score)
    return (float(np.mean(values)) if values else float('nan'), int(len(values)))

def metrics(frame: pd.DataFrame, prediction_norm: np.ndarray, indices: np.ndarray | None=None) -> dict[str, float | int]:
    if indices is None:
        indices = np.arange(len(frame))
    subset = frame.iloc[indices]
    truth_norm = pd.to_numeric(subset[TARGET], errors='coerce').to_numpy(float)
    truth_hp = pd.to_numeric(subset[RAW_TARGET], errors='coerce').to_numpy(float)
    factor = pd.to_numeric(subset['weight'], errors='coerce').to_numpy(float) ** 0.75
    prediction_norm = np.asarray(prediction_norm, dtype=float)[indices]
    prediction_hp = prediction_norm * factor
    valid = np.isfinite(truth_norm) & np.isfinite(truth_hp) & np.isfinite(prediction_norm) & np.isfinite(prediction_hp)
    truth_norm = truth_norm[valid]
    truth_hp = truth_hp[valid]
    prediction_norm = prediction_norm[valid]
    prediction_hp = prediction_hp[valid]
    pigs = subset['pig'].astype(str).to_numpy()[valid]
    outer_groups = subset['_outer_group'].astype(str).to_numpy()[valid]
    pig_r2, n_pig = hierarchical_r2(truth_hp, prediction_hp, pigs)
    group_mae = [mean_absolute_error(truth_hp[outer_groups == group], prediction_hp[outer_groups == group]) for group in pd.unique(outer_groups)]
    mae_hp = float(mean_absolute_error(truth_hp, prediction_hp))
    return {'r2_norm_pool': safe_r2(truth_norm, prediction_norm), 'mae_norm': float(mean_absolute_error(truth_norm, prediction_norm)), 'rmse_norm': float(mean_squared_error(truth_norm, prediction_norm) ** 0.5), 'r2_HP_pool': safe_r2(truth_hp, prediction_hp), 'r2_HP_hier_pig': pig_r2, 'n_hier_pigs': n_pig, 'mae_HP': mae_hp, 'rmse_HP': float(mean_squared_error(truth_hp, prediction_hp) ** 0.5), 'mae_pct_mean_HP': float(mae_hp / np.mean(truth_hp) * 100.0), 'outer_group_macro_mae_HP': float(np.mean(group_mae)), 'n': int(valid.sum())}

def fit_oof(frame: pd.DataFrame, spec: dict[str, list[str]], candidate: dict[str, object], splits: Iterable[tuple[np.ndarray, np.ndarray]], seed: int) -> np.ndarray:
    features = spec['numeric'] + spec['categorical']
    x = frame[features].replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(frame[TARGET], errors='coerce').to_numpy(float)
    prediction = np.full(len(frame), np.nan)
    for train, test in splits:
        estimator = make_estimator(candidate, spec, seed)
        estimator.fit(x.iloc[train], y[train])
        prediction[test] = np.asarray(estimator.predict(x.iloc[test]), dtype=float).reshape(-1)
    if not np.isfinite(prediction).all():
        raise ValueError(f"non-finite OOF predictions: {candidate['name']}")
    return prediction

def diverse_top(results: list[dict[str, object]], count: int=3) -> list[dict[str, object]]:
    """Select inner-ranked candidates from distinct model families."""
    selected: list[dict[str, object]] = []
    families: set[str] = set()
    for row in results:
        family = str(row['candidate']['family'])
        if family in families:
            continue
        selected.append(row)
        families.add(family)
        if len(selected) == count:
            break
    if len(selected) < min(count, len(results)):
        raise ValueError('could not construct a diverse inner-selected blend')
    return selected

def to_builtin(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return [to_builtin(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value
