#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
多目标重金属含量回归预测脚本
数据来源: 重金属处理数据.xlsx
目标变量: Y_As, Y_Mn, Y_Cd, Y_Cr, Y_Ni, Y_Cu, Y_Zn, Y_Pb (农作物中各种重金属含量)
输入变量: 除 Y_ 前缀列之外的所有列
模型: RandomForest, XGBoost, GBDT, LightGBM (多目标回归)
"""

# 必须在所有 matplotlib 导入前设置非交互式后端
import matplotlib
matplotlib.use('Agg')

from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.impute import SimpleImputer

from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical
from skopt.utils import use_named_args

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import xgboost as xgb
from lightgbm import LGBMRegressor
import pickle
import logging
import os

# ─── 全局设置 ────────────────────────────────────────────────────────────────
plt.rcParams['font.family'] = 'Times New Roman'
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR   = 'output_regression'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'shap'), exist_ok=True)

RANDOM_STATE = 42
N_BAYES_ITER = 15   # 贝叶斯优化迭代次数（可按需调大）
N_CV_FOLDS   = 10  # 交叉验证折数
TARGET_NAMES = ['Y_As', 'Y_Mn', 'Y_Cd', 'Y_Cr', 'Y_Ni', 'Y_Cu', 'Y_Zn', 'Y_Pb']
MODEL_NAMES  = ['RandomForest', 'XGBoost', 'GBDT', 'LightGBM']

# 存储每个模型贝叶斯优化找到的最佳超参数（供交叉验证复用）
best_params_store = {}

##########################################
# 1. 数据加载与预处理
##########################################
logger.info("加载数据...")
data = pd.read_excel('heavy_metal_dataset.xlsx')
logger.info(f"数据形状: {data.shape}")

# 清洗列名中的特殊字符
data.columns = data.columns.str.strip().str.replace('\xa0', ' ', regex=False)

# 区分目标变量列和输入变量列
target_cols  = [c for c in data.columns if c.startswith('Y_')]
feature_cols = [c for c in data.columns if not c.startswith('Y_')]
logger.info(f"目标变量 ({len(target_cols)}): {target_cols}")
logger.info(f"输入变量 ({len(feature_cols)}): {feature_cols}")

##########################################
# 2. 分类列编码（LabelEncoder）
##########################################
object_columns = data[feature_cols].select_dtypes(include=['object']).columns.tolist()
logger.info(f"分类列 (LabelEncoder): {object_columns}")

category_mappings = {}
for col in object_columns:
    le = LabelEncoder()
    data[col] = data[col].fillna('Missing')
    data[col] = le.fit_transform(data[col].astype(str)).astype('float64')
    category_mappings[col] = le

with open(os.path.join(OUTPUT_DIR, 'category_mappings.pkl'), 'wb') as f:
    pickle.dump(category_mappings, f)

##########################################
# 3. 构造 X / Y，删除 Y 中含 NaN 的行
##########################################
X_raw = data[feature_cols].copy().astype('float64')
Y_raw = data[target_cols].copy().astype('float64')

valid_mask = Y_raw.notnull().all(axis=1)
X_raw = X_raw[valid_mask].reset_index(drop=True)
Y_raw = Y_raw[valid_mask].reset_index(drop=True)
logger.info(f"有效样本数: {X_raw.shape[0]}  X缺失值总数: {X_raw.isnull().sum().sum()}")

##########################################
# 4. 数据集划分（训练70% / 验证15% / 测试15%）
##########################################
X_tv, X_test, Y_tv, Y_test = train_test_split(
    X_raw, Y_raw, test_size=0.15, random_state=RANDOM_STATE)
X_train, X_val, Y_train, Y_val = train_test_split(
    X_tv, Y_tv, test_size=0.1765, random_state=RANDOM_STATE)

logger.info(f"训练集: {X_train.shape[0]}  验证集: {X_val.shape[0]}  测试集: {X_test.shape[0]}")

##########################################
# 5. 缺失值填充（用训练集均值填充）
##########################################
imputer = SimpleImputer(strategy='mean')
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=feature_cols)
X_val_imp   = pd.DataFrame(imputer.transform(X_val),       columns=feature_cols)
X_test_imp  = pd.DataFrame(imputer.transform(X_test),      columns=feature_cols)
X_tv_imp    = pd.DataFrame(imputer.transform(X_tv),        columns=feature_cols)

with open(os.path.join(OUTPUT_DIR, 'imputer.pkl'), 'wb') as f:
    pickle.dump(imputer, f)

##########################################
# 6. 评估函数：逐目标计算 R²、RMSE、MAE
##########################################
def evaluate_regression(y_true, y_pred, target_names=TARGET_NAMES):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    results = {}
    for i, name in enumerate(target_names):
        yt, yp = y_true[:, i], y_pred[:, i]
        mask = ~np.isnan(yt) & ~np.isnan(yp)
        results[name] = {
            'R2':   r2_score(yt[mask], yp[mask]),
            'RMSE': np.sqrt(mean_squared_error(yt[mask], yp[mask])),
            'MAE':  mean_absolute_error(yt[mask], yp[mask]),
        }
    results['AVG'] = {
        'R2':   np.mean([v['R2']   for v in results.values()]),
        'RMSE': np.mean([v['RMSE'] for v in results.values()]),
        'MAE':  np.mean([v['MAE']  for v in results.values()]),
    }
    return results


def print_metrics(metrics_dict, prefix=''):
    for name, m in metrics_dict.items():
        logger.info(
            f"  {prefix}{name:12s}  R²={m['R2']:.4f}  "
            f"RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}"
        )

##########################################
# 7. 贝叶斯优化 — RandomForest
##########################################
def optimize_rf(X_train, Y_train):
    logger.info("RandomForest 贝叶斯优化...")
    param_space = [
        Integer(50, 300, name='n_estimators'),
        Integer(5,  30,  name='max_depth'),
        Integer(2,  20,  name='min_samples_split'),
        Integer(1,  10,  name='min_samples_leaf'),
        Categorical(['sqrt', 'log2'], name='max_features'),
    ]

    @use_named_args(param_space)
    def objective(**params):
        m = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1, **params)
        m.fit(X_train, Y_train)
        return -r2_score(Y_train, m.predict(X_train), multioutput='uniform_average')

    result = gp_minimize(objective, param_space,
                         n_calls=N_BAYES_ITER, random_state=RANDOM_STATE, verbose=False)
    best_params = {param_space[i].name: result.x[i] for i in range(len(param_space))}
    logger.info(f"RF 最佳参数: {best_params}")
    best_params_store['RandomForest'] = best_params

    model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1, **best_params)
    model.fit(X_train, Y_train)
    return model

##########################################
# 8. 贝叶斯优化 — XGBoost
##########################################
def optimize_xgb(X_train, Y_train):
    logger.info("XGBoost 贝叶斯优化...")
    param_space = [
        Integer(50,  300, name='n_estimators'),
        Real(0.01, 0.3, 'log-uniform', name='learning_rate'),
        Integer(3,   10,  name='max_depth'),
        Real(0.5,  1.0,  name='subsample'),
        Real(0.5,  1.0,  name='colsample_bytree'),
        Real(0.0,  5.0,  name='gamma'),
        Integer(1,  10,  name='min_child_weight'),
    ]

    @use_named_args(param_space)
    def objective(**params):
        m = MultiOutputRegressor(
            xgb.XGBRegressor(random_state=RANDOM_STATE, tree_method='hist',
                             verbosity=0, **params), n_jobs=1)
        m.fit(X_train, Y_train)
        return -r2_score(Y_train, m.predict(X_train), multioutput='uniform_average')

    result = gp_minimize(objective, param_space,
                         n_calls=N_BAYES_ITER, random_state=RANDOM_STATE, verbose=False)
    best_params = {param_space[i].name: result.x[i] for i in range(len(param_space))}
    logger.info(f"XGBoost 最佳参数: {best_params}")
    best_params_store['XGBoost'] = best_params

    model = MultiOutputRegressor(
        xgb.XGBRegressor(random_state=RANDOM_STATE, tree_method='hist',
                         verbosity=0, **best_params), n_jobs=1)
    model.fit(X_train, Y_train)
    return model

##########################################
# 9. 贝叶斯优化 — GBDT
##########################################
def optimize_gbdt(X_train, Y_train):
    logger.info("GBDT 贝叶斯优化...")
    param_space = [
        Integer(50,  300, name='n_estimators'),
        Real(0.01, 0.3, 'log-uniform', name='learning_rate'),
        Integer(3,   10,  name='max_depth'),
        Integer(2,   20,  name='min_samples_split'),
        Integer(1,   10,  name='min_samples_leaf'),
        Real(0.5,  1.0,  name='subsample'),
    ]

    @use_named_args(param_space)
    def objective(**params):
        m = MultiOutputRegressor(
            GradientBoostingRegressor(random_state=RANDOM_STATE, **params), n_jobs=1)
        m.fit(X_train, Y_train)
        return -r2_score(Y_train, m.predict(X_train), multioutput='uniform_average')

    result = gp_minimize(objective, param_space,
                         n_calls=N_BAYES_ITER, random_state=RANDOM_STATE, verbose=False)
    best_params = {param_space[i].name: result.x[i] for i in range(len(param_space))}
    logger.info(f"GBDT 最佳参数: {best_params}")
    best_params_store['GBDT'] = best_params

    model = MultiOutputRegressor(
        GradientBoostingRegressor(random_state=RANDOM_STATE, **best_params), n_jobs=1)
    model.fit(X_train, Y_train)
    return model

##########################################
# 10. 贝叶斯优化 — LightGBM
##########################################
def optimize_lgbm(X_train, Y_train):
    logger.info("LightGBM 贝叶斯优化...")
    param_space = [
        Integer(50,  300, name='n_estimators'),
        Real(0.01, 0.3, 'log-uniform', name='learning_rate'),
        Integer(20,  100, name='num_leaves'),
        Integer(3,   10,  name='max_depth'),
        Integer(10,  50,  name='min_child_samples'),
        Real(0.5,  1.0,  name='subsample'),
        Real(0.5,  1.0,  name='colsample_bytree'),
    ]

    @use_named_args(param_space)
    def objective(**params):
        m = MultiOutputRegressor(
            LGBMRegressor(random_state=RANDOM_STATE, verbosity=-1, **params), n_jobs=1)
        m.fit(X_train, Y_train)
        return -r2_score(Y_train, m.predict(X_train), multioutput='uniform_average')

    result = gp_minimize(objective, param_space,
                         n_calls=N_BAYES_ITER, random_state=RANDOM_STATE, verbose=False)
    best_params = {param_space[i].name: result.x[i] for i in range(len(param_space))}
    logger.info(f"LightGBM 最佳参数: {best_params}")
    best_params_store['LightGBM'] = best_params

    model = MultiOutputRegressor(
        LGBMRegressor(random_state=RANDOM_STATE, verbosity=-1, **best_params), n_jobs=1)
    model.fit(X_train, Y_train)
    return model

##########################################
# 11. 可视化：预测值 vs 真实值散点图
##########################################
def plot_pred_vs_true(y_true, y_pred, target_names, model_name, path):
    n = len(target_names)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4))
    axes = axes.flatten()
    for i, name in enumerate(target_names):
        yt, yp = np.array(y_true)[:, i], np.array(y_pred)[:, i]
        r2 = r2_score(yt, yp)
        axes[i].scatter(yt, yp, alpha=0.3, s=10, color='steelblue')
        mn = min(yt.min(), yp.min())
        mx = max(yt.max(), yp.max())
        axes[i].plot([mn, mx], [mn, mx], 'r--', lw=1)
        axes[i].set(xlabel='True', ylabel='Predicted',
                    title=f'{name}  R²={r2:.3f}')
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle(f'{model_name} — Predicted vs True', fontsize=14)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"散点图已保存: {path}")

##########################################
# 12. 可视化：模型对比（热力图 + 柱状图）
##########################################
def plot_model_comparison(all_metrics, metric='R2', path=None):
    model_names = list(all_metrics.keys())
    matrix = np.array([
        [all_metrics[m]['test'][name][metric] for name in TARGET_NAMES]
        for m in model_names
    ])
    avg_vals = matrix.mean(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 左：均值柱状图
    x = np.arange(len(model_names))
    bars = axes[0].bar(x, avg_vals, color='steelblue', width=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names, rotation=20, ha='right')
    axes[0].set(ylabel=metric, title=f'Average {metric} (Test Set)')
    for bar, val in zip(bars, avg_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.005,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    # 右：逐目标热力图
    sns.heatmap(matrix, annot=True, fmt='.3f',
                xticklabels=TARGET_NAMES, yticklabels=model_names,
                cmap='YlOrRd', ax=axes[1])
    axes[1].set_title(f'{metric} per Target (Test Set)')

    plt.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        logger.info(f"模型对比图已保存: {path}")
    plt.close(fig)

##########################################
# 13. 可视化：交叉验证箱线图
##########################################
def plot_cv_results(cv_results, path):
    model_names = list(cv_results.keys())
    fig, ax = plt.subplots(figsize=(10, 6))
    bp = ax.boxplot(
        [cv_results[m] for m in model_names],
        labels=model_names,
        patch_artist=True
    )
    colors = ['steelblue', 'tomato', 'seagreen', 'gold']
    for patch, color in zip(bp['boxes'], colors[:len(model_names)]):
        patch.set_facecolor(color)
    ax.set(ylabel='R² (Cross-Validation)',
           title=f'{N_CV_FOLDS}-Fold Cross-Validation R² Comparison')
    plt.xticks(rotation=10)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"交叉验证对比图已保存: {path}")

##########################################
# 14. SHAP 特征重要性分析
##########################################
def run_shap_analysis(model, X_test_df, model_name, target_names, save_dir):
    logger.info(f"SHAP 分析: {model_name}...")
    try:
        n_shap = min(500, X_test_df.shape[0])
        X_shap = X_test_df.iloc[:n_shap]

        if isinstance(model, MultiOutputRegressor):
            # 逐目标分析
            for i, t_name in enumerate(target_names):
                try:
                    sub_model = model.estimators_[i]
                    explainer  = shap.TreeExplainer(sub_model)
                    shap_vals  = explainer.shap_values(X_shap)
                    fig = plt.figure(figsize=(10, 7))
                    shap.summary_plot(shap_vals, X_shap,
                                      show=False, max_display=15)
                    plt.title(f'SHAP — {model_name} — {t_name}')
                    plt.tight_layout()
                    fig.savefig(
                        os.path.join(save_dir,
                                     f'shap_{model_name}_{t_name}.png'),
                        dpi=150, bbox_inches='tight'
                    )
                    plt.close(fig)
                except Exception as e:
                    logger.warning(f"  SHAP {t_name} 失败: {e}")
        else:
            # RandomForest 原生多输出
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_shap)
            if isinstance(shap_vals, list):
                for sv, t_name in zip(shap_vals, target_names):
                    fig = plt.figure(figsize=(10, 7))
                    shap.summary_plot(sv, X_shap, show=False, max_display=15)
                    plt.title(f'SHAP — {model_name} — {t_name}')
                    plt.tight_layout()
                    fig.savefig(
                        os.path.join(save_dir,
                                     f'shap_{model_name}_{t_name}.png'),
                        dpi=150, bbox_inches='tight'
                    )
                    plt.close(fig)
            else:
                # shap_vals shape: (n_samples, n_features, n_outputs)
                for i, t_name in enumerate(target_names):
                    fig = plt.figure(figsize=(10, 7))
                    shap.summary_plot(shap_vals[:, :, i], X_shap,
                                      show=False, max_display=15)
                    plt.title(f'SHAP — {model_name} — {t_name}')
                    plt.tight_layout()
                    fig.savefig(
                        os.path.join(save_dir,
                                     f'shap_{model_name}_{t_name}.png'),
                        dpi=150, bbox_inches='tight'
                    )
                    plt.close(fig)
        logger.info(f"  SHAP 图已保存至: {save_dir}")
    except Exception as e:
        logger.warning(f"SHAP 分析失败 ({model_name}): {e}")

##########################################
# 15. 主训练流程
##########################################
logger.info("=" * 60)
logger.info("多目标回归模型训练开始")
logger.info("=" * 60)

all_metrics = {}
all_cv      = {}
kf = KFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

# ── 15.1 RandomForest ────────────────────────────────────────
logger.info("\n[1/4] RandomForest")
rf_model = optimize_rf(X_train_imp, Y_train)

rf_pred_train = rf_model.predict(X_train_imp)
rf_pred_test  = rf_model.predict(X_test_imp)
all_metrics['RandomForest'] = {
    'train': evaluate_regression(Y_train.values, rf_pred_train),
    'test':  evaluate_regression(Y_test.values,  rf_pred_test),
}
print_metrics(all_metrics['RandomForest']['test'], '[Test] ')
plot_pred_vs_true(Y_test.values, rf_pred_test, TARGET_NAMES,
                  'RandomForest',
                  os.path.join(OUTPUT_DIR, 'pred_vs_true_RandomForest.png'))

rf_params = best_params_store['RandomForest']
_rf_cv_r2 = []
for tr_idx, va_idx in kf.split(X_tv_imp):
    m = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1, **rf_params)
    m.fit(X_tv_imp.iloc[tr_idx], Y_tv.iloc[tr_idx])
    _rf_cv_r2.append(
        r2_score(Y_tv.iloc[va_idx].values,
                 m.predict(X_tv_imp.iloc[va_idx]),
                 multioutput='uniform_average'))
all_cv['RandomForest'] = _rf_cv_r2
logger.info(f"  RF 10-Fold CV R²: "
            f"{np.mean(_rf_cv_r2):.4f} ± {np.std(_rf_cv_r2):.4f}")

with open(os.path.join(OUTPUT_DIR, 'RandomForest_model.pkl'), 'wb') as f:
    pickle.dump(rf_model, f)

# ── 15.2 XGBoost ─────────────────────────────────────────────
logger.info("\n[2/4] XGBoost")
xgb_model = optimize_xgb(X_train_imp, Y_train)

xgb_pred_train = xgb_model.predict(X_train_imp)
xgb_pred_test  = xgb_model.predict(X_test_imp)
all_metrics['XGBoost'] = {
    'train': evaluate_regression(Y_train.values, xgb_pred_train),
    'test':  evaluate_regression(Y_test.values,  xgb_pred_test),
}
print_metrics(all_metrics['XGBoost']['test'], '[Test] ')
plot_pred_vs_true(Y_test.values, xgb_pred_test, TARGET_NAMES,
                  'XGBoost',
                  os.path.join(OUTPUT_DIR, 'pred_vs_true_XGBoost.png'))

xgb_params = best_params_store['XGBoost']
_xgb_cv_r2 = []
for tr_idx, va_idx in kf.split(X_tv_imp):
    m = MultiOutputRegressor(
        xgb.XGBRegressor(random_state=RANDOM_STATE, tree_method='hist',
                         verbosity=0, **xgb_params), n_jobs=1)
    m.fit(X_tv_imp.iloc[tr_idx], Y_tv.iloc[tr_idx])
    _xgb_cv_r2.append(
        r2_score(Y_tv.iloc[va_idx].values,
                 m.predict(X_tv_imp.iloc[va_idx]),
                 multioutput='uniform_average'))
all_cv['XGBoost'] = _xgb_cv_r2
logger.info(f"  XGB 10-Fold CV R²: "
            f"{np.mean(_xgb_cv_r2):.4f} ± {np.std(_xgb_cv_r2):.4f}")

with open(os.path.join(OUTPUT_DIR, 'XGBoost_model.pkl'), 'wb') as f:
    pickle.dump(xgb_model, f)

# ── 15.3 GBDT ────────────────────────────────────────────────
logger.info("\n[3/4] GBDT")
gbdt_model = optimize_gbdt(X_train_imp, Y_train)

gbdt_pred_train = gbdt_model.predict(X_train_imp)
gbdt_pred_test  = gbdt_model.predict(X_test_imp)
all_metrics['GBDT'] = {
    'train': evaluate_regression(Y_train.values, gbdt_pred_train),
    'test':  evaluate_regression(Y_test.values,  gbdt_pred_test),
}
print_metrics(all_metrics['GBDT']['test'], '[Test] ')
plot_pred_vs_true(Y_test.values, gbdt_pred_test, TARGET_NAMES,
                  'GBDT',
                  os.path.join(OUTPUT_DIR, 'pred_vs_true_GBDT.png'))

gbdt_params = best_params_store['GBDT']
_gbdt_cv_r2 = []
for tr_idx, va_idx in kf.split(X_tv_imp):
    m = MultiOutputRegressor(
        GradientBoostingRegressor(random_state=RANDOM_STATE, **gbdt_params),
        n_jobs=1)
    m.fit(X_tv_imp.iloc[tr_idx], Y_tv.iloc[tr_idx])
    _gbdt_cv_r2.append(
        r2_score(Y_tv.iloc[va_idx].values,
                 m.predict(X_tv_imp.iloc[va_idx]),
                 multioutput='uniform_average'))
all_cv['GBDT'] = _gbdt_cv_r2
logger.info(f"  GBDT 10-Fold CV R²: "
            f"{np.mean(_gbdt_cv_r2):.4f} ± {np.std(_gbdt_cv_r2):.4f}")

with open(os.path.join(OUTPUT_DIR, 'GBDT_model.pkl'), 'wb') as f:
    pickle.dump(gbdt_model, f)

# ── 15.4 LightGBM ────────────────────────────────────────────
logger.info("\n[4/4] LightGBM")
lgbm_model = optimize_lgbm(X_train_imp, Y_train)

lgbm_pred_train = lgbm_model.predict(X_train_imp)
lgbm_pred_test  = lgbm_model.predict(X_test_imp)
all_metrics['LightGBM'] = {
    'train': evaluate_regression(Y_train.values, lgbm_pred_train),
    'test':  evaluate_regression(Y_test.values,  lgbm_pred_test),
}
print_metrics(all_metrics['LightGBM']['test'], '[Test] ')
plot_pred_vs_true(Y_test.values, lgbm_pred_test, TARGET_NAMES,
                  'LightGBM',
                  os.path.join(OUTPUT_DIR, 'pred_vs_true_LightGBM.png'))

lgbm_params = best_params_store['LightGBM']
_lgbm_cv_r2 = []
for tr_idx, va_idx in kf.split(X_tv_imp):
    m = MultiOutputRegressor(
        LGBMRegressor(random_state=RANDOM_STATE, verbosity=-1, **lgbm_params),
        n_jobs=1)
    m.fit(X_tv_imp.iloc[tr_idx], Y_tv.iloc[tr_idx])
    _lgbm_cv_r2.append(
        r2_score(Y_tv.iloc[va_idx].values,
                 m.predict(X_tv_imp.iloc[va_idx]),
                 multioutput='uniform_average'))
all_cv['LightGBM'] = _lgbm_cv_r2
logger.info(f"  LGBM 10-Fold CV R²: "
            f"{np.mean(_lgbm_cv_r2):.4f} ± {np.std(_lgbm_cv_r2):.4f}")

with open(os.path.join(OUTPUT_DIR, 'LightGBM_model.pkl'), 'wb') as f:
    pickle.dump(lgbm_model, f)

##########################################
# 16. 汇总可视化
##########################################
for metric in ['R2', 'RMSE', 'MAE']:
    plot_model_comparison(
        all_metrics, metric=metric,
        path=os.path.join(OUTPUT_DIR, f'model_comparison_{metric}.png'))

plot_cv_results(all_cv, os.path.join(OUTPUT_DIR, 'cv_comparison.png'))

##########################################
# 17. SHAP 特征重要性分析
##########################################
shap_dir = os.path.join(OUTPUT_DIR, 'shap')
run_shap_analysis(rf_model,   X_test_imp, 'RandomForest', TARGET_NAMES, shap_dir)
run_shap_analysis(xgb_model,  X_test_imp, 'XGBoost',      TARGET_NAMES, shap_dir)
run_shap_analysis(lgbm_model, X_test_imp, 'LightGBM',     TARGET_NAMES, shap_dir)

##########################################
# 18. 保存汇总指标到 Excel
##########################################
rows = []
for mname, mdata in all_metrics.items():
    for split_name, metrics in mdata.items():
        for target, vals in metrics.items():
            rows.append({
                'Model':  mname,
                'Split':  split_name,
                'Target': target,
                'R2':     vals['R2'],
                'RMSE':   vals['RMSE'],
                'MAE':    vals['MAE'],
            })
metrics_df = pd.DataFrame(rows)
metrics_df.to_excel(
    os.path.join(OUTPUT_DIR, 'all_model_metrics.xlsx'), index=False)
logger.info(f"指标汇总已保存: {OUTPUT_DIR}/all_model_metrics.xlsx")

##########################################
# 19. 终端打印最终汇总
##########################################
logger.info("\n" + "=" * 60)
logger.info("最终测试集性能汇总（8目标均值）")
logger.info("=" * 60)
logger.info(f"{'模型':<15} {'R²':>8} {'RMSE':>10} {'MAE':>10}")
logger.info("-" * 47)
for mname in MODEL_NAMES:
    if mname in all_metrics:
        avg = all_metrics[mname]['test']['AVG']
        logger.info(
            f"{mname:<15} {avg['R2']:>8.4f} "
            f"{avg['RMSE']:>10.4f} {avg['MAE']:>10.4f}"
        )
logger.info("=" * 60)
logger.info(f"所有文件已保存至: {OUTPUT_DIR}/")
