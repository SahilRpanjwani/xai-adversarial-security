# ============================================================================
# XAI ADVERSARIAL CYBERSECURITY — COMPLETE BENCHMARK (KAGGLE-READY)
# Explainable AI in Adversarial Cybersecurity: Offensive AI vs. Defensive AI
# Panjwani, Khalani, Viradiya — LJ University, Ahmedabad
#
# ── KAGGLE SETUP INSTRUCTIONS ───────────────────────────────────────────────
# 1. Go to kaggle.com → Create New Notebook
# 2. Click the three dots (⋮) top right → Settings
#    → Internet: ON
#    → Accelerator: None (CPU is fine)
# 3. Paste this entire file into a single code cell  OR
#    upload as a .py file and run:  !python complete_benchmark_kaggle.py
# 4. In a NEW cell above this one, run:
#    !pip install shap statsmodels -q
# 5. All outputs save to /kaggle/working/results/
#    Download via: File → Download Output → working/results/
#
# ── RUN MODE ────────────────────────────────────────────────────────────────
# QUICK_TEST = True  → 1 seed, 2 budgets, 2 runs. ~10 min. Crash-check only.
# FAST_MODE  = True  → All 5 seeds, full budgets, but skips slow MLP SHAP
#                       and XAI defences on image datasets. ~2-3 hrs.
#                       RECOMMENDED for Kaggle free tier.
# Both False         → Full benchmark, ~8-12 hrs. Only for final paper run.
# ============================================================================

QUICK_TEST = False   # 10 min sanity check
FAST_MODE  = True    # RECOMMENDED — set False only for the very final run

# ============================================================================
# CELL 1 — IMPORTS AND SEEDS
# ============================================================================

import warnings
warnings.filterwarnings('ignore')

import os, random, time, shutil
from collections import defaultdict

# ── Kaggle output directory ──────────────────────────────────────────────────
RESULTS_DIR = '/kaggle/working/results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Master seeds (matches paper) ─────────────────────────────────────────────
ALL_SEEDS = [42] if QUICK_TEST else [42, 123, 456, 789, 2024]  # same for both modes

# ── Suppress TF logs — do NOT set PYTHONHASHSEED in Kaggle ──────────────────
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
random.seed(ALL_SEEDS[0])

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # required for Kaggle — no display
import matplotlib.pyplot as plt

import shap
import tensorflow as tf

from scipy import stats
from statsmodels.stats.multitest import multipletests

from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_breast_cancer

from tensorflow.keras.datasets import mnist, fashion_mnist, cifar10

import urllib.request

print("✓ All imports successful")
print(f"  FAST_MODE: {FAST_MODE}  (skips MLP XAI + image XAI for speed)")
print(f"  Mode: {'QUICK TEST (1 seed, reduced params)' if QUICK_TEST else 'FULL BENCHMARK (5 seeds)'}")
print(f"  Seeds: {ALL_SEEDS}")
print(f"  Output directory: {RESULTS_DIR}")

# ============================================================================
# CELL 2 — CONFIGURATION
# ============================================================================

def make_config(seed: int) -> dict:
    """
    Returns full config for one seed.
    All randomness (model init, splits, surrogate) flows from this seed.
    In QUICK_TEST mode, params are reduced for fast verification.
    """
    return {
        'random_seed':  seed,
        'split_seed':   seed,
        'results_dir':  RESULTS_DIR,

        # Experiment scale — reduced in quick test
        'n_runs':        2   if QUICK_TEST else (5 if FAST_MODE else 10),
        'query_budgets': [100, 200] if QUICK_TEST else [100, 200, 300, 500, 800],
        'fidelity_thresholds': [0.85, 0.90, 0.95],
        'primary_threshold':    0.90,

        # Randomised Response: prediction-level DP
        # epsilon=2.0 → theoretical flip rate = 1/(1+e^2) ≈ 11.92%
        'rr_epsilon': 2.0,

        # XAI defence params
        'n_groups':      7,    # feature grouping — 7 equal-width index groups
        'decimal_places': 2,   # precision reduction: 4 → 2 decimal places

        # SHAP background sizes
        # KernelExplainer (MLP) is slow — keep shap_kernel_bg small
        'shap_background': 50  if QUICK_TEST else 100,
        'shap_kernel_bg':  10  if (QUICK_TEST or FAST_MODE) else 50,

        # FAST_MODE skips: MLP XAI attacks, XAI on image datasets
        'skip_mlp_xai':    FAST_MODE or QUICK_TEST,
        'skip_image_xai':  FAST_MODE or QUICK_TEST,
        'image_categories': ['Image'],

        # Statistical testing
        'alpha':            0.05,
        'correction_method': 'fdr_bh',
        'floor_threshold':   200,   # QTE ≤ 200 queries = floor present

        # Victim model hyperparams
        'lr_params':  {'max_iter': 1000, 'random_state': seed, 'n_jobs': -1},
        'rf_params':  {'n_estimators': 100, 'max_depth': 20,
                       'random_state': seed, 'n_jobs': -1},
        'mlp_params': {'hidden_layer_sizes': (100,), 'max_iter': 500,
                       'random_state': seed, 'early_stopping': True},

        # Surrogate model configs
        'surrogate_models': {
            'RF':  {'class': RandomForestClassifier,
                    'params': {'n_estimators': 50, 'max_depth': 15,
                               'random_state': seed, 'n_jobs': -1}},
            'LR':  {'class': LogisticRegression,
                    'params': {'max_iter': 500, 'random_state': seed,
                               'n_jobs': -1}},
            'MLP': {'class': MLPClassifier,
                    'params': {'hidden_layer_sizes': (50,), 'max_iter': 300,
                               'random_state': seed}},
        },
        'primary_surrogate': 'RF',

        # Split ratios
        'test_size': 0.2,
        'pool_size': 0.3,

        # Download settings
        'download_timeout': 60,
        'max_retries':       3,
    }

print("✓ Configuration ready")

# ============================================================================
# CELL 3 — UTILITIES
# ============================================================================

def download_with_retry(url, path, max_retries=3, timeout=60):
    """Download file with exponential backoff retry."""
    for attempt in range(max_retries):
        try:
            urllib.request.urlretrieve(url, path)
            return True
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise e


def cohen_d_paired(x1, x2):
    diff = np.array(x1) - np.array(x2)
    sd = np.std(diff, ddof=1)
    return float('nan') if sd == 0 else np.mean(diff) / sd


def confidence_interval_95(values):
    n = len(values)
    mean = np.mean(values)
    margin = 1.96 * (np.std(values, ddof=1) / np.sqrt(n))
    return mean - margin, mean + margin


def calculate_aufc_normalized(fidelity_dict):
    budgets = sorted(fidelity_dict.keys())
    fidelities = [fidelity_dict[b] for b in budgets]
    return np.trapz(fidelities, budgets) / max(budgets)


def safe_wilcoxon(x, y, alternative='greater'):
    """Wilcoxon test that handles zero-variance edge cases gracefully."""
    diff = np.array(x) - np.array(y)
    if np.all(diff == 0):
        return float('nan'), 1.0
    try:
        return stats.wilcoxon(x, y, alternative=alternative)
    except Exception:
        return float('nan'), 1.0


def cv_pct(values):
    """Coefficient of variation in percent. Lower = more stable across seeds."""
    m = np.mean(values)
    return (np.std(values, ddof=1) / m * 100) if m != 0 else float('nan')


def standard_split(X, y, cfg):
    """Stratified train / pool / test split using cfg seed."""
    seed = cfg['split_seed']
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=cfg['test_size'], random_state=seed, stratify=y)
    X_train, X_pool, y_train, y_pool = train_test_split(
        X_temp, y_temp, test_size=cfg['pool_size'],
        random_state=seed, stratify=y_temp)
    return X_train, X_pool, X_test, y_train, y_pool, y_test


def scale_and_wrap(X_train, X_pool, X_test):
    """Fit StandardScaler on train only, transform all splits. Returns DataFrames."""
    scaler = StandardScaler().fit(X_train)
    return (pd.DataFrame(scaler.transform(X_train)),
            pd.DataFrame(scaler.transform(X_pool)),
            pd.DataFrame(scaler.transform(X_test)))


def log_dataset_metadata(name, X_train_raw, X_pool_raw, X_test_raw,
                          y_train, y_pool, y_test):
    """Print dataset split stats and verify train/pool are disjoint."""
    def row_hashes(arr):
        a = arr if isinstance(arr, np.ndarray) else np.array(arr)
        return set(map(lambda r: r.tobytes(), a))

    shared = row_hashes(X_train_raw) & row_hashes(X_pool_raw)
    overlap = (f"⚠️  {len(shared)} genuine duplicates"
               if shared else "✓ disjoint")
    bal = np.bincount(y_train.astype(int))
    print(f"    {name}: train={len(X_train_raw)} pool={len(X_pool_raw)} "
          f"test={len(X_test_raw)} | {overlap} | "
          f"pos_rate={bal[1]/len(y_train)*100:.1f}%")

print("✓ Utilities ready")

# ============================================================================
# CELL 4 — DATASET LOADERS
# ============================================================================

def load_nsl_kdd(cfg):
    try:
        for url, fname in [
            ("https://github.com/defcom17/NSL_KDD/raw/master/KDDTrain%2B.txt",
             "KDDTrain+.txt"),
            ("https://github.com/defcom17/NSL_KDD/raw/master/KDDTest%2B.txt",
             "KDDTest+.txt"),
        ]:
            if not os.path.exists(fname):
                download_with_retry(url, fname, cfg['max_retries'],
                                    cfg['download_timeout'])
        cols = [
            "duration","protocol_type","service","flag","src_bytes","dst_bytes",
            "land","wrong_fragment","urgent","hot","num_failed_logins",
            "logged_in","num_compromised","root_shell","su_attempted",
            "num_root","num_file_creations","num_shells","num_access_files",
            "num_outbound_cmds","is_host_login","is_guest_login","count",
            "srv_count","serror_rate","srv_serror_rate","rerror_rate",
            "srv_rerror_rate","same_srv_rate","diff_srv_rate",
            "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
            "dst_host_same_srv_rate","dst_host_diff_srv_rate",
            "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
            "dst_host_serror_rate","dst_host_srv_serror_rate",
            "dst_host_rerror_rate","dst_host_srv_rerror_rate",
            "label","difficulty"
        ]
        tr = pd.read_csv("KDDTrain+.txt", names=cols)
        te = pd.read_csv("KDDTest+.txt",  names=cols)
        for col in ["protocol_type", "service", "flag"]:
            le = LabelEncoder().fit(pd.concat([tr, te])[col])
            tr[col] = le.transform(tr[col])
            te[col] = le.transform(te[col])
        tr['label'] = (tr['label'] != 'normal').astype(int)
        te['label'] = (te['label'] != 'normal').astype(int)

        X_full, y_full = tr.drop(columns=['label','difficulty']).values, \
                         tr['label'].values
        X_test_raw, y_test = te.drop(columns=['label','difficulty']).values, \
                             te['label'].values

        X_train_raw, X_pool_raw, y_train, y_pool = train_test_split(
            X_full, y_full, test_size=cfg['pool_size'],
            random_state=cfg['split_seed'], stratify=y_full)
        X_train, X_pool, X_test = scale_and_wrap(X_train_raw, X_pool_raw,
                                                   X_test_raw)
        return _pack_dataset(X_train, X_pool, X_test, y_train, y_pool, y_test,
                             X_train_raw, X_pool_raw, X_test_raw,
                             X_train.shape[1], 'Network Security')
    except Exception as e:
        print(f"    ✗ NSL-KDD: {e}"); return None


def load_spambase(cfg):
    try:
        url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
               "/spambase/spambase.data")
        if not os.path.exists("spambase.csv"):
            download_with_retry(url, "spambase.csv", cfg['max_retries'],
                                cfg['download_timeout'])
        df = pd.read_csv("spambase.csv", header=None)
        orig = len(df); df = df.drop_duplicates()
        if orig - len(df):
            print(f"    (removed {orig-len(df)} duplicates)", end=' ')
        X_raw, y = df.iloc[:,:-1].values, df.iloc[:,-1].values
        Xtr_r, Xp_r, Xte_r, ytr, yp, yte = standard_split(X_raw, y, cfg)
        Xtr, Xp, Xte = scale_and_wrap(Xtr_r, Xp_r, Xte_r)
        return _pack_dataset(Xtr, Xp, Xte, ytr, yp, yte,
                             Xtr_r, Xp_r, Xte_r, Xtr.shape[1], 'Text / Spam')
    except Exception as e:
        print(f"    ✗ Spambase: {e}"); return None


def load_breast_cancer_dataset(cfg):
    try:
        data = load_breast_cancer()
        Xtr_r, Xp_r, Xte_r, ytr, yp, yte = standard_split(
            data.data, data.target, cfg)
        Xtr, Xp, Xte = scale_and_wrap(Xtr_r, Xp_r, Xte_r)
        return _pack_dataset(Xtr, Xp, Xte, ytr, yp, yte,
                             Xtr_r, Xp_r, Xte_r, Xtr.shape[1], 'Medical')
    except Exception as e:
        print(f"    ✗ Breast Cancer: {e}"); return None


def load_diabetes(cfg):
    try:
        url = ("https://raw.githubusercontent.com/jbrownlee/Datasets"
               "/master/pima-indians-diabetes.data.csv")
        if not os.path.exists("diabetes.csv"):
            download_with_retry(url, "diabetes.csv")
        df = pd.read_csv("diabetes.csv", header=None)
        Xtr_r, Xp_r, Xte_r, ytr, yp, yte = standard_split(
            df.iloc[:,:-1].values, df.iloc[:,-1].values, cfg)
        Xtr, Xp, Xte = scale_and_wrap(Xtr_r, Xp_r, Xte_r)
        return _pack_dataset(Xtr, Xp, Xte, ytr, yp, yte,
                             Xtr_r, Xp_r, Xte_r, Xtr.shape[1], 'Medical')
    except Exception as e:
        print(f"    ✗ Diabetes: {e}"); return None


def load_heart_disease(cfg):
    try:
        url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
               "/heart-disease/processed.cleveland.data")
        if not os.path.exists("heart.csv"):
            download_with_retry(url, "heart.csv")
        df = pd.read_csv("heart.csv", header=None, na_values='?')
        df = df.apply(pd.to_numeric, errors='coerce') \
               .dropna(subset=[df.columns[-1]]).fillna(df.median())
        X_raw = df.iloc[:,:-1].values
        y = (df.iloc[:,-1].values > 0).astype(int)
        Xtr_r, Xp_r, Xte_r, ytr, yp, yte = standard_split(X_raw, y, cfg)
        Xtr, Xp, Xte = scale_and_wrap(Xtr_r, Xp_r, Xte_r)
        return _pack_dataset(Xtr, Xp, Xte, ytr, yp, yte,
                             Xtr_r, Xp_r, Xte_r, Xtr.shape[1], 'Medical')
    except Exception as e:
        print(f"    ✗ Heart Disease: {e}"); return None


def load_hepatitis(cfg):
    try:
        url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
               "/hepatitis/hepatitis.data")
        if not os.path.exists("hepatitis.csv"):
            download_with_retry(url, "hepatitis.csv")
        df = pd.read_csv("hepatitis.csv", header=None, na_values='?')
        df = df.apply(pd.to_numeric, errors='coerce') \
               .dropna(subset=[0]).fillna(df.median())
        X_raw = df.iloc[:,1:].values
        y = (df.iloc[:,0].values == 2).astype(int)
        Xtr_r, Xp_r, Xte_r, ytr, yp, yte = standard_split(X_raw, y, cfg)
        Xtr, Xp, Xte = scale_and_wrap(Xtr_r, Xp_r, Xte_r)
        return _pack_dataset(Xtr, Xp, Xte, ytr, yp, yte,
                             Xtr_r, Xp_r, Xte_r, Xtr.shape[1], 'Medical')
    except Exception as e:
        print(f"    ✗ Hepatitis: {e}"); return None


def _image_split(X_full, y_full, X_test_raw, y_test, cfg):
    Xtr_r, Xp_r, ytr, yp = train_test_split(
        X_full, y_full, test_size=cfg['pool_size'],
        random_state=cfg['split_seed'], stratify=y_full)
    return (pd.DataFrame(Xtr_r), pd.DataFrame(Xp_r),
            pd.DataFrame(X_test_raw),
            ytr, yp, y_test, Xtr_r, Xp_r, X_test_raw)


def load_mnist(cfg):
    try:
        (Xf, yf), (Xt, yt) = mnist.load_data()
        Xf = Xf.reshape(-1, 784) / 255.0
        Xt = Xt.reshape(-1, 784) / 255.0
        yf = (yf >= 5).astype(int); yt = (yt >= 5).astype(int)
        Xtr, Xp, Xte, ytr, yp, yte, Xtr_r, Xp_r, Xte_r = \
            _image_split(Xf, yf, Xt, yt, cfg)
        return _pack_dataset(Xtr, Xp, Xte, ytr, yp, yte,
                             Xtr_r, Xp_r, Xte_r, 784, 'Image')
    except Exception as e:
        print(f"    ✗ MNIST: {e}"); return None


def load_fashion_mnist(cfg):
    try:
        (Xf, yf), (Xt, yt) = fashion_mnist.load_data()
        Xf = Xf.reshape(-1, 784) / 255.0
        Xt = Xt.reshape(-1, 784) / 255.0
        yf = (yf >= 5).astype(int); yt = (yt >= 5).astype(int)
        Xtr, Xp, Xte, ytr, yp, yte, Xtr_r, Xp_r, Xte_r = \
            _image_split(Xf, yf, Xt, yt, cfg)
        return _pack_dataset(Xtr, Xp, Xte, ytr, yp, yte,
                             Xtr_r, Xp_r, Xte_r, 784, 'Image')
    except Exception as e:
        print(f"    ✗ Fashion-MNIST: {e}"); return None


def load_cifar10(cfg):
    try:
        (Xf, yf), (Xt, yt) = cifar10.load_data()
        Xf = Xf.reshape(-1, 3072) / 255.0
        Xt = Xt.reshape(-1, 3072) / 255.0
        yf = np.isin(yf, [2,3,4,5,6,7]).astype(int).flatten()
        yt = np.isin(yt, [2,3,4,5,6,7]).astype(int).flatten()
        for X, y, size, attr in [(Xf, yf, 10000, 'train'),
                                   (Xt, yt, 2000,  'test')]:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=size,
                                         random_state=cfg['split_seed'])
            idx, _ = next(sss.split(X, y))
            if attr == 'train':
                Xf, yf = X[idx], y[idx]
            else:
                Xt, yt = X[idx], y[idx]
        Xtr, Xp, Xte, ytr, yp, yte, Xtr_r, Xp_r, Xte_r = \
            _image_split(Xf, yf, Xt, yt, cfg)
        return _pack_dataset(Xtr, Xp, Xte, ytr, yp, yte,
                             Xtr_r, Xp_r, Xte_r, 3072, 'Image')
    except Exception as e:
        print(f"    ✗ CIFAR-10: {e}"); return None


def load_german_credit(cfg):
    try:
        url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
               "/statlog/german/german.data")
        if not os.path.exists("german.csv"):
            download_with_retry(url, "german.csv")
        df = pd.read_csv("german.csv", sep=' ', header=None)
        y = (df.iloc[:,-1].values == 1).astype(int)
        X_raw = df.iloc[:,:-1].apply(
            pd.to_numeric, errors='coerce').fillna(0).values
        Xtr_r, Xp_r, Xte_r, ytr, yp, yte = standard_split(X_raw, y, cfg)
        Xtr, Xp, Xte = scale_and_wrap(Xtr_r, Xp_r, Xte_r)
        return _pack_dataset(Xtr, Xp, Xte, ytr, yp, yte,
                             Xtr_r, Xp_r, Xte_r, Xtr.shape[1], 'Financial')
    except Exception as e:
        print(f"    ✗ German Credit: {e}"); return None


def _pack_dataset(Xtr, Xp, Xte, ytr, yp, yte,
                  Xtr_r, Xp_r, Xte_r, features, category):
    return {'X_train': Xtr, 'y_train': ytr,
            'X_pool':  Xp,  'y_pool':  yp,
            'X_test':  Xte, 'y_test':  yte,
            'X_train_raw': Xtr_r, 'X_pool_raw': Xp_r, 'X_test_raw': Xte_r,
            'features': features, 'category': category}


DATASET_LOADERS = {
    'NSL-KDD':       load_nsl_kdd,
    'Spambase':      load_spambase,
    'Breast_Cancer': load_breast_cancer_dataset,
    'Diabetes':      load_diabetes,
    'Heart_Disease': load_heart_disease,
    'Hepatitis':     load_hepatitis,
    'MNIST':         load_mnist,
    'Fashion_MNIST': load_fashion_mnist,
    'CIFAR10':       load_cifar10,
    'German_Credit': load_german_credit,
}

print("✓ Dataset loaders ready")

# ============================================================================
# CELL 5 — SHAP HELPERS AND XAI DEFENCE FUNCTIONS
# ============================================================================

def get_shap_values(model, X_query, X_train_background, cfg):
    """
    Compute SHAP values using the correct explainer per model type.
      RF  → TreeExplainer  (fast, exact)
      LR  → LinearExplainer (fast, exact)
      MLP → KernelExplainer (slow — background subsampled for speed)
    Returns array shape (n_samples, n_features), class-1 values for binary.

    NOTE: newer versions of shap return (n_samples, n_features, n_classes)
    for TreeExplainer on classifiers. We always squeeze to 2D here.
    """
    bg = X_train_background.sample(
        n=min(cfg['shap_background'], len(X_train_background)),
        random_state=cfg['random_seed'])
    model_type = type(model).__name__

    if model_type == 'RandomForestClassifier':
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X_query)
        # Handle both old list format and new 3D array format
        if isinstance(vals, list):
            vals = vals[1]                    # old: [class0, class1]
        elif isinstance(vals, np.ndarray) and vals.ndim == 3:
            vals = vals[:, :, 1]              # new: (n_samples, n_features, n_classes)

    elif model_type == 'LogisticRegression':
        explainer = shap.LinearExplainer(model, bg)
        vals = explainer.shap_values(X_query)
        if isinstance(vals, list):
            vals = vals[1]
        elif isinstance(vals, np.ndarray) and vals.ndim == 3:
            vals = vals[:, :, 1]

    else:  # MLPClassifier — KernelExplainer
        predict_fn = lambda x: model.predict_proba(x)[:, 1]
        explainer = shap.KernelExplainer(
            predict_fn, bg.values[:cfg['shap_kernel_bg']])
        vals = explainer.shap_values(X_query.values, silent=True)
        if isinstance(vals, list):
            vals = vals[1]
        elif isinstance(vals, np.ndarray) and vals.ndim == 3:
            vals = vals[:, :, 1]

    # Final safety squeeze — ensure exactly 2D (n_samples, n_features)
    vals = np.array(vals)
    if vals.ndim == 3:
        vals = vals[:, :, 1]
    if vals.ndim == 1:
        vals = vals.reshape(1, -1)

    return vals


def compute_ili(shap_values, n_features, threshold=0.01):
    """
    Information Leakage Index (ILI) from the paper.
    Fraction of features with mean|SHAP| > threshold * max mean|SHAP|.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    return np.sum(mean_abs > threshold * mean_abs.max()) / n_features


def build_feature_groups(n_features, n_groups=7):
    """
    Equal-width index-based feature grouping (cross-dataset consistent).
    Returns {group_id: [feature_indices]}.
    Note: semantic grouping (e.g. NSL-KDD traffic categories) would be
    stronger but is not reproducible across datasets.
    """
    splits = np.array_split(np.arange(n_features), n_groups)
    return {i: list(s) for i, s in enumerate(splits)}


def apply_defence_to_shap(shap_vals, defence, feature_groups, decimal_places):
    """
    Apply named defence to raw SHAP values.
    defence: 'none' | 'feature_grouping' | 'precision_reduction' | 'both'
    """
    if defence in ('feature_grouping', 'both'):
        grouped = np.zeros_like(shap_vals)
        for indices in feature_groups.values():
            group_sum = shap_vals[:, indices].sum(axis=1, keepdims=True)
            grouped[:, indices] = group_sum
        shap_vals = grouped
    if defence in ('precision_reduction', 'both'):
        shap_vals = np.round(shap_vals, decimals=decimal_places)
    return shap_vals

print("✓ SHAP helpers and XAI defence functions ready")

# ============================================================================
# CELL 6 — RANDOMISED RESPONSE (prediction-level DP)
# ============================================================================

def randomized_response_defense(predictions, epsilon):
    """
    Flips each prediction independently with probability p = 1/(1+e^epsilon).
    This is prediction-level differential privacy (Randomised Response).
    epsilon=2.0 → theoretical p(flip) ≈ 11.92%
    """
    flip_prob = 1 / (1 + np.exp(epsilon))
    flips = np.random.random(len(predictions)) < flip_prob
    defended = predictions.copy()
    defended[flips] = 1 - defended[flips]
    return defended, float(np.mean(flips))

print("✓ Randomised Response defence ready")

# ============================================================================
# CELL 7 — CORE ATTACK LOOPS
# ============================================================================

def _pack_results(qte_by_thresh, all_fidelities, all_surr_accs,
                  aufc_values, cfg, flip_rate, ili):
    """Aggregate run-level lists into the standard results dict."""
    qte_results = {}
    for thresh, vals in qte_by_thresh.items():
        ci = confidence_interval_95(vals)
        qte_results[f'qte_{thresh}'] = {
            'mean': np.mean(vals), 'std': np.std(vals, ddof=1),
            'ci_95': ci, 'values': vals}

    fidelity_stats = {
        b: {'mean': np.mean(v), 'std': np.std(v, ddof=1), 'values': v}
        for b, v in all_fidelities.items()}
    surr_acc_stats = {
        b: {'mean': np.mean(v), 'std': np.std(v, ddof=1), 'values': v}
        for b, v in all_surr_accs.items()}
    ci_aufc = confidence_interval_95(aufc_values)

    return {
        'qte_by_threshold':  qte_results,
        'fidelity_stats':    fidelity_stats,
        'surrogate_acc_stats': surr_acc_stats,
        'aufc': {'mean': np.mean(aufc_values),
                 'std':  np.std(aufc_values, ddof=1),
                 'ci_95': ci_aufc, 'values': aufc_values},
        'empirical_flip_rate':   flip_rate,
        'theoretical_flip_rate': 1 / (1 + np.exp(cfg['rr_epsilon'])),
        'mean_ili': ili,
    }


def _fit_surrogate_and_measure(model, stolen_X_aug, stolen_y,
                                X_test_aug, X_test, y_test, cfg):
    """Train surrogate on augmented features; return fidelity + surrogate acc."""
    sc = cfg['surrogate_models'][cfg['primary_surrogate']]
    surrogate = sc['class'](**sc['params'])
    surrogate.fit(stolen_X_aug, stolen_y)
    victim_preds = model.predict(X_test.values)
    fidelity = accuracy_score(victim_preds,
                               surrogate.predict(X_test_aug))
    surr_acc = accuracy_score(y_test,
                               surrogate.predict(X_test_aug))
    return fidelity, surr_acc


def _qte_from_run(run_fidelities, budgets, thresholds):
    """Extract QTE for each threshold from a single run's fidelity dict."""
    result = {}
    for thresh in thresholds:
        qte = next((b for b in sorted(run_fidelities)
                    if run_fidelities[b] >= thresh), None)
        result[thresh] = max(budgets) + 1 if qte is None else qte
    return result


def measure_qte_randomised_response(model, X_pool, y_pool,
                                     X_test, y_test, cfg,
                                     defended=False):
    """
    Prediction-only attack (no SHAP).
    Attacker sees (input, label) only.
    With defended=True, labels are flipped by Randomised Response.
    Note: this uses random query sampling, not active learning.
    QTE values are therefore conservative upper bounds.
    """
    thresholds = cfg['fidelity_thresholds']
    qte_by_thresh  = {t: [] for t in thresholds}
    all_fidelities = defaultdict(list)
    all_surr_accs  = defaultdict(list)
    aufc_values, flip_rates = [], []

    for run in range(cfg['n_runs']):
        np.random.seed(cfg['random_seed'] + run)
        random.seed(cfg['random_seed'] + run)
        run_fid = {}

        for budget in cfg['query_budgets']:
            budget = min(budget, len(X_pool))
            idx = np.random.choice(len(X_pool), size=budget, replace=False)
            stolen_X = X_pool.iloc[idx]
            orig_preds = model.predict(stolen_X.values)

            if defended:
                stolen_y, fr = randomized_response_defense(
                    orig_preds, cfg['rr_epsilon'])
                flip_rates.append(fr)
            else:
                stolen_y = orig_preds
                flip_rates.append(0.0)

            fidelity, surr_acc = _fit_surrogate_and_measure(
                model, stolen_X.values, stolen_y,
                X_test.values, X_test, y_test, cfg)
            run_fid[budget] = fidelity
            all_fidelities[budget].append(fidelity)
            all_surr_accs[budget].append(surr_acc)

        for thresh, qte in _qte_from_run(
                run_fid, cfg['query_budgets'], thresholds).items():
            qte_by_thresh[thresh].append(qte)
        aufc_values.append(calculate_aufc_normalized(run_fid))

    return _pack_results(qte_by_thresh, all_fidelities, all_surr_accs,
                         aufc_values, cfg,
                         flip_rate=float(np.mean(flip_rates)), ili=None)


def measure_qte_all_xai_defences(model, X_pool, y_pool, X_test, y_test,
                                   X_train, n_features, cfg):
    """
    XAI-assisted attack — runs ALL four defence conditions in a single pass.

    KEY OPTIMISATION: SHAP is computed ONCE per (run, budget), then the
    same raw values are reused for all four defence conditions:
      none / feature_grouping / precision_reduction / both
    This reduces SHAP computations from 4x to 1x — a 4x speedup.

    Surrogate trained on [input | defended_shap] concatenated features.
    Uses random sampling (not active learning) — QTE is a conservative
    upper bound on attacker efficiency.
    """
    thresholds     = cfg['fidelity_thresholds']
    defences       = ['none', 'feature_grouping', 'precision_reduction', 'both']
    feature_groups = build_feature_groups(n_features, cfg['n_groups'])

    # Tracking dicts keyed by defence name
    qte_by_thresh  = {d: {t: [] for t in thresholds} for d in defences}
    all_fidelities = {d: defaultdict(list) for d in defences}
    all_surr_accs  = {d: defaultdict(list) for d in defences}
    aufc_values    = {d: [] for d in defences}
    ili_values     = []

    # ── Compute test SHAP ONCE for all runs (major speedup) ─────────────
    print("      Computing test SHAP (once)...", end=' ')
    test_shap_raw = get_shap_values(model, X_test, X_train, cfg)
    X_test_aug = {}
    for d in defences:
        ts = apply_defence_to_shap(test_shap_raw.copy(), d,
                                    feature_groups, cfg['decimal_places'])
        X_test_aug[d] = np.hstack([X_test.values, ts])
    print("done")

    for run in range(cfg['n_runs']):
        np.random.seed(cfg['random_seed'] + run)
        random.seed(cfg['random_seed'] + run)

        run_fid = {d: {} for d in defences}

        for budget in cfg['query_budgets']:
            budget = min(budget, len(X_pool))
            idx      = np.random.choice(len(X_pool), size=budget, replace=False)
            stolen_X = X_pool.iloc[idx]
            stolen_y = model.predict(stolen_X.values)

            # ── Compute SHAP ONCE for this budget, reuse for all defences ─
            raw_shap = get_shap_values(model, stolen_X, X_train, cfg)

            if budget == max(cfg['query_budgets']):
                ili_values.append(compute_ili(raw_shap, n_features))

            for d in defences:
                defended_shap  = apply_defence_to_shap(
                    raw_shap.copy(), d, feature_groups, cfg['decimal_places'])
                stolen_X_aug   = np.hstack([stolen_X.values, defended_shap])

                fidelity, surr_acc = _fit_surrogate_and_measure(
                    model, stolen_X_aug, stolen_y,
                    X_test_aug[d], X_test, y_test, cfg)
                run_fid[d][budget]          = fidelity
                all_fidelities[d][budget].append(fidelity)
                all_surr_accs[d][budget].append(surr_acc)

        for d in defences:
            for thresh, qte in _qte_from_run(
                    run_fid[d], cfg['query_budgets'], thresholds).items():
                qte_by_thresh[d][thresh].append(qte)
            aufc_values[d].append(calculate_aufc_normalized(run_fid[d]))

    ili = float(np.mean(ili_values)) if ili_values else None

    # Pack results dict keyed by defence name
    results = {}
    for d in defences:
        results[d] = _pack_results(
            qte_by_thresh[d], all_fidelities[d], all_surr_accs[d],
            aufc_values[d], cfg, flip_rate=0.0,
            ili=ili if d == 'none' else None)
    return results
# ============================================================================
# CELL 8 — STATISTICAL TESTING
# ============================================================================

def perform_statistical_tests(res_u, res_d, cfg):
    """
    Wilcoxon signed-rank test (one-sided: defended QTE > undefended QTE)
    across all fidelity thresholds, with Benjamini-Hochberg FDR correction.
    """
    tests = []
    for thresh in cfg['fidelity_thresholds']:
        key = f'qte_{thresh}'
        qte_u = res_u['qte_by_threshold'][key]['values']
        qte_d = res_d['qte_by_threshold'][key]['values']
        stat, p = safe_wilcoxon(qte_d, qte_u, alternative='greater')
        tests.append({'threshold': thresh, 'statistic': stat,
                      'p_value_raw': p,
                      'effect_size_d': cohen_d_paired(qte_d, qte_u)})
    p_vals = [t['p_value_raw'] for t in tests]
    rej, p_corr, _, _ = multipletests(
        p_vals, alpha=cfg['alpha'], method=cfg['correction_method'])
    for i, t in enumerate(tests):
        t['p_value_corrected'] = p_corr[i]
        t['is_significant'] = bool(rej[i])
    return tests

print("✓ Statistical testing ready")

# ============================================================================
# CELL 9 — PLOTTING
# ============================================================================

def plot_fidelity_curves(ds_name, model_name, fid_u, fid_d,
                          plot_dir, cfg, seed):
    """Fidelity curve: undefended vs Randomised Response defence."""
    budgets = sorted(fid_u.keys())
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(budgets, [fid_u[b]['mean'] for b in budgets],
                yerr=[fid_u[b]['std'] for b in budgets],
                fmt='o-', label='Undefended (RR)', color='#e74c3c',
                linewidth=2, markersize=7, capsize=5)
    ax.errorbar(budgets, [fid_d[b]['mean'] for b in budgets],
                yerr=[fid_d[b]['std'] for b in budgets],
                fmt='s-', label=f'Randomised Response (ε={cfg["rr_epsilon"]})',
                color='#3498db', linewidth=2, markersize=7, capsize=5)
    for t in cfg['fidelity_thresholds']:
        ax.axhline(t, color='gray', linestyle='--', linewidth=1, alpha=0.4)
    ax.set(xlabel='Query Budget', ylabel='Fidelity (Mean ± Std)',
           title=f'{ds_name} — {model_name} (seed={seed})',
           ylim=[0, 1.05])
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir,
                              f'{ds_name}_{model_name}_fidelity.png'),
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_xai_defence_bars(ds_name, model_name, results_map,
                           plot_dir, cfg, seed):
    """Bar chart comparing QTE across all XAI defence conditions."""
    pt  = cfg['primary_threshold']
    key = f'qte_{pt}'
    labels = list(results_map.keys())
    means  = [r['qte_by_threshold'][key]['mean'] for r in results_map.values()]
    stds   = [r['qte_by_threshold'][key]['std']  for r in results_map.values()]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#e74c3c','#f39c12','#3498db','#9b59b6','#2ecc71']
    ax.bar(labels, means, yerr=stds, color=colors[:len(labels)],
           alpha=0.85, capsize=6, edgecolor='white')
    ax.axhline(cfg['floor_threshold'], color='gray', linestyle='--',
               linewidth=1.5, alpha=0.7,
               label=f'Floor threshold ({cfg["floor_threshold"]}q)')
    ax.set(ylabel='QTE (queries)',
           title=f'XAI Defence Comparison — {ds_name} {model_name} '
                 f'(seed={seed}, thresh={pt})')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir,
                              f'{ds_name}_{model_name}_xai_defence.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

print("✓ Plotting functions ready")

# ============================================================================
# CELL 10 — SINGLE SEED EXPERIMENT
# ============================================================================

def run_single_seed(seed: int) -> pd.DataFrame:
    """
    Run the complete benchmark for one master seed.
    Saves: FINAL_BENCHMARK_seed{seed}.csv + fidelity_plots_seed{seed}.zip
    """
    cfg = make_config(seed)
    np.random.seed(seed); random.seed(seed); tf.random.set_seed(seed)

    plot_dir = os.path.join(RESULTS_DIR, f'fidelity_plots_seed{seed}')
    os.makedirs(plot_dir, exist_ok=True)

    # ── Load datasets ──────────────────────────────────────────────────────
    print(f"\n{'='*68}")
    print(f"SEED {seed}  |  Loading datasets")
    print(f"{'='*68}")

    datasets = {}
    for name, loader in DATASET_LOADERS.items():
        print(f"  {name}... ", end='', flush=True)
        try:
            data = loader(cfg)
            if data is not None:
                datasets[name] = data
                log_dataset_metadata(
                    name, data['X_train_raw'], data['X_pool_raw'],
                    data['X_test_raw'], data['y_train'],
                    data['y_pool'], data['y_test'])
                print("✓")
        except Exception as e:
            print(f"✗ ({e})")

    print(f"\n✓ Loaded {len(datasets)}/10 datasets")

    # ── Train and evaluate ─────────────────────────────────────────────────
    print(f"\n{'='*68}")
    print(f"SEED {seed}  |  Training and evaluation")
    print(f"{'='*68}")

    model_configs = [
        ('LR',  LogisticRegression,     cfg['lr_params']),
        ('RF',  RandomForestClassifier, cfg['rf_params']),
        ('MLP', MLPClassifier,          cfg['mlp_params']),
    ]

    rows = []

    for ds_name, data in datasets.items():
        print(f"\n  >>> {ds_name}  ({data['category']}, "
              f"{data['features']} features)")

        for model_name, model_class, params in model_configs:
            print(f"    {model_name}... ", end='', flush=True)
            t0 = time.time()
            model = model_class(**params)
            model.fit(data['X_train'], data['y_train'])
            acc = model.score(data['X_test'], data['y_test'])
            train_time = time.time() - t0

            # ── Randomised Response attack (prediction-level) ─────────────
            print("RR... ", end='', flush=True)
            res_rr_u = measure_qte_randomised_response(
                model, data['X_pool'], data['y_pool'],
                data['X_test'], data['y_test'], cfg, defended=False)
            res_rr_d = measure_qte_randomised_response(
                model, data['X_pool'], data['y_pool'],
                data['X_test'], data['y_test'], cfg, defended=True)
            stat_rr = perform_statistical_tests(res_rr_u, res_rr_d, cfg)

            # ── XAI-assisted attack — all defences in one cached SHAP pass ──
            # SHAP is computed once per (run, budget) and reused across all
            # four defence conditions — 4x faster than computing separately.
            # FAST_MODE: skip MLP XAI (KernelExplainer) and image datasets.
            skip_xai = (
                (cfg['skip_mlp_xai'] and model_name == 'MLP') or
                (cfg['skip_image_xai'] and
                 data['category'] in cfg['image_categories'])
            )
            print("XAI... ", end='', flush=True)
            if skip_xai:
                res_xai = {d: res_rr_u for d in
                           ['none','feature_grouping',
                            'precision_reduction','both']}
            else:
                res_xai = measure_qte_all_xai_defences(
                    model, data['X_pool'], data['y_pool'],
                    data['X_test'], data['y_test'],
                    data['X_train'], data['features'], cfg)

            stat_fg   = perform_statistical_tests(
                res_xai['none'], res_xai['feature_grouping'],   cfg)
            stat_pr   = perform_statistical_tests(
                res_xai['none'], res_xai['precision_reduction'], cfg)
            stat_both = perform_statistical_tests(
                res_xai['none'], res_xai['both'],               cfg)

            # ── Plots ──────────────────────────────────────────────────────
            plot_fidelity_curves(ds_name, model_name,
                                 res_rr_u['fidelity_stats'],
                                 res_rr_d['fidelity_stats'],
                                 plot_dir, cfg, seed)
            plot_xai_defence_bars(
                ds_name, model_name,
                {'No Defence':  res_xai['none'],
                 'Feat. Group': res_xai['feature_grouping'],
                 'Prec. Red.':  res_xai['precision_reduction'],
                 'Both':        res_xai['both']},
                plot_dir, cfg, seed)

            # ── Console summary ────────────────────────────────────────────
            pt  = cfg['primary_threshold']
            key = f'qte_{pt}'
            rr_sig  = next(t for t in stat_rr  if t['threshold'] == pt)
            fg_sig  = next(t for t in stat_fg  if t['threshold'] == pt)
            pr_sig  = next(t for t in stat_pr  if t['threshold'] == pt)
            ili_val = res_xai['none']['mean_ili']
            print(
                f"acc={acc*100:.1f}% | "
                f"RR {res_rr_u['qte_by_threshold'][key]['mean']:.0f}"
                f"→{res_rr_d['qte_by_threshold'][key]['mean']:.0f} "
                f"({'✓' if rr_sig['is_significant'] else '—'}) | "
                f"XAI {res_xai['none']['qte_by_threshold'][key]['mean']:.0f} "
                f"FG→{res_xai['feature_grouping']['qte_by_threshold'][key]['mean']:.0f} "
                f"({'✓' if fg_sig['is_significant'] else '—'}) "
                f"PR→{res_xai['precision_reduction']['qte_by_threshold'][key]['mean']:.0f} "
                f"({'✓' if pr_sig['is_significant'] else '—'}) "
                + (f"| ILI={ili_val:.3f}" if ili_val else "")
            )

            # ── Build result row ───────────────────────────────────────────
            row = {
                'Seed': seed, 'Dataset': ds_name,
                'Category': data['category'],
                'Features': data['features'],
                'Model': model_name, 'Accuracy': acc * 100,
                'Train_Time_sec': train_time,
                'ILI': res_xai['none']['mean_ili'],
                'Empirical_Flip_Rate':   res_rr_d['empirical_flip_rate'],
                'Theoretical_Flip_Rate': res_rr_d['theoretical_flip_rate'],
            }

            # QTE columns for every experiment type and threshold
            exp_map = {
                'RR_U':    res_rr_u,
                'RR_D':    res_rr_d,
                'XAI_None': res_xai['none'],
                'XAI_FG':   res_xai['feature_grouping'],
                'XAI_PR':   res_xai['precision_reduction'],
                'XAI_Both': res_xai['both'],
            }
            for exp_name, res in exp_map.items():
                for thresh in cfg['fidelity_thresholds']:
                    qd = res['qte_by_threshold'][f'qte_{thresh}']
                    row[f'QTE_{thresh}_{exp_name}_Mean']    = qd['mean']
                    row[f'QTE_{thresh}_{exp_name}_Std']     = qd['std']
                    row[f'QTE_{thresh}_{exp_name}_CI_Low']  = qd['ci_95'][0]
                    row[f'QTE_{thresh}_{exp_name}_CI_High'] = qd['ci_95'][1]

            # Statistical test columns
            for stat_list, tag in [(stat_rr,   'RR'),
                                    (stat_fg,   'FG'),
                                    (stat_pr,   'PR'),
                                    (stat_both, 'Both')]:
                for t in stat_list:
                    th = t['threshold']
                    row[f'Effect_d_{tag}_{th}']  = t['effect_size_d']
                    row[f'P_Raw_{tag}_{th}']     = t['p_value_raw']
                    row[f'P_Corr_{tag}_{th}']    = t['p_value_corrected']
                    row[f'Sig_{tag}_{th}']       = t['is_significant']

            # AUFC columns
            for exp_name, res in exp_map.items():
                row[f'AUFC_{exp_name}_Mean'] = res['aufc']['mean']
                row[f'AUFC_{exp_name}_Std']  = res['aufc']['std']

            rows.append(row)

    # ── Save seed CSV and zip plots ────────────────────────────────────────
    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, f'FINAL_BENCHMARK_seed{seed}.csv')
    df.to_csv(csv_path, index=False)
    shutil.make_archive(
        os.path.join(RESULTS_DIR, f'fidelity_plots_seed{seed}'),
        'zip', plot_dir)
    print(f"\n  ✓ Saved: {csv_path}")
    return df

print("✓ Single-seed runner ready")

# ============================================================================
# CELL 11 — CROSS-SEED AGGREGATION
# ============================================================================

def aggregate_seeds(all_dfs: list):
    """
    Aggregates all per-seed DataFrames into cross-seed summary tables.
    Outputs:
      AGGREGATED_RESULTS.csv    — main table, one row per Dataset×Model
      CROSS_SEED_STABILITY.csv  — CV and stability metrics
      FLOOR_DETECTION.csv       — extraction floor presence per cell
      aggregated_plots/         — cross-seed QTE bar charts
    """
    print(f"\n{'='*68}")
    print("CROSS-SEED AGGREGATION")
    print(f"{'='*68}")

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"✓ Combined: {len(combined)} rows across "
          f"{combined['Seed'].nunique()} seeds")

    THRESH  = 0.90
    FLOOR_Q = 200
    ALL_T   = [0.85, 0.90, 0.95]
    agg_rows, stab_rows, floor_rows = [], [], []

    for (ds, cat, feat, model), grp in \
            combined.groupby(['Dataset', 'Category', 'Features', 'Model']):

        row = {'Dataset': ds, 'Category': cat, 'Features': feat, 'Model': model,
               'N_Seeds': grp['Seed'].nunique(),
               'Accuracy_Mean': np.mean(grp['Accuracy']),
               'Accuracy_Std':  np.std(grp['Accuracy'], ddof=1)}

        # Cross-seed mean/std for every experiment type and threshold
        stat_tests = []
        for t in ALL_T:
            for exp in ['RR_U', 'RR_D', 'XAI_None',
                        'XAI_FG', 'XAI_PR', 'XAI_Both']:
                col = f'QTE_{t}_{exp}_Mean'
                if col not in grp.columns: continue
                vals = grp[col].values
                row[f'{col}_CS_Mean'] = np.mean(vals)
                row[f'{col}_CS_Std']  = np.std(vals, ddof=1)

            # Wilcoxon tests: RR, FG, PR across seeds
            for u_tag, d_tag, label in [
                    ('RR_U',     'RR_D',     'RR'),
                    ('XAI_None', 'XAI_FG',   'FG'),
                    ('XAI_None', 'XAI_PR',   'PR'),
                    ('XAI_None', 'XAI_Both', 'Both')]:
                uc = f'QTE_{t}_{u_tag}_Mean'
                dc = f'QTE_{t}_{d_tag}_Mean'
                if uc not in grp.columns or dc not in grp.columns: continue
                stat, p = safe_wilcoxon(grp[dc].values, grp[uc].values)
                d = cohen_d_paired(grp[dc].values, grp[uc].values)
                stat_tests.append({'tag': f'{label}_{t}', 'p': p, 'd': d})
                row[f'Effect_d_{label}_CS_{t}'] = d
                row[f'P_Raw_{label}_CS_{t}'] = p

        # FDR correction across all tests in this cell
        if stat_tests:
            rej, p_c, _, _ = multipletests(
                [s['p'] for s in stat_tests],
                alpha=0.05, method='fdr_bh')
            for i, s in enumerate(stat_tests):
                row[f'P_Corr_{s["tag"]}_CS'] = p_c[i]
                row[f'Sig_{s["tag"]}_CS'] = bool(rej[i])

        if 'ILI' in grp.columns:
            row['ILI_CS_Mean'] = np.mean(grp['ILI'].dropna())

        agg_rows.append(row)

        # Stability (CV of RR undefended QTE across seeds)
        u_col = f'QTE_{THRESH}_RR_U_Mean'
        if u_col in grp.columns:
            vals = grp[u_col].values
            stab_rows.append({
                'Dataset': ds, 'Model': model,
                'QTE_Mean': np.mean(vals), 'QTE_Std': np.std(vals, ddof=1),
                'QTE_CV_pct': cv_pct(vals),
                'QTE_Min': np.min(vals), 'QTE_Max': np.max(vals),
                'Stable': cv_pct(vals) < 30,
            })
            fp = int(np.sum(vals <= FLOOR_Q))
            floor_rows.append({
                'Dataset': ds, 'Category': cat, 'Features': feat,
                'Model': model, 'Floor_Seeds': fp,
                'Floor_Confirmed': fp == len(vals),
                'QTE_Mean': np.mean(vals), 'QTE_Std': np.std(vals, ddof=1),
            })

        print(f"  ✓ {ds:20s} | {model}")

    # Save CSVs
    agg_df   = pd.DataFrame(agg_rows)
    stab_df  = pd.DataFrame(stab_rows)
    floor_df = pd.DataFrame(floor_rows)

    for df, name in [(agg_df,   'AGGREGATED_RESULTS.csv'),
                     (stab_df,  'CROSS_SEED_STABILITY.csv'),
                     (floor_df, 'FLOOR_DETECTION.csv')]:
        path = os.path.join(RESULTS_DIR, name)
        df.to_csv(path, index=False)
        print(f"✓ {path}")

    # ── Cross-seed bar charts ──────────────────────────────────────────────
    plot_dir = os.path.join(RESULTS_DIR, 'aggregated_plots')
    os.makedirs(plot_dir, exist_ok=True)

    for ds in combined['Dataset'].unique():
        models = combined['Model'].unique()
        fig, axes = plt.subplots(1, len(models),
                                  figsize=(5 * len(models), 5))
        if len(models) == 1: axes = [axes]

        for ax, model in zip(axes, models):
            sub = combined[(combined['Dataset'] == ds) &
                           (combined['Model'] == model)]
            if sub.empty: continue

            exp_cols = {
                'RR\nUndef':  f'QTE_{THRESH}_RR_U_Mean',
                'RR\nDefend': f'QTE_{THRESH}_RR_D_Mean',
                'XAI\nNone':  f'QTE_{THRESH}_XAI_None_Mean',
                'Feat.\nGroup': f'QTE_{THRESH}_XAI_FG_Mean',
                'Prec.\nRed.':  f'QTE_{THRESH}_XAI_PR_Mean',
            }
            labels, means, errs = [], [], []
            for lbl, col in exp_cols.items():
                if col in sub.columns:
                    labels.append(lbl)
                    means.append(np.mean(sub[col]))
                    errs.append(np.std(sub[col], ddof=1)
                                if sub[col].nunique() > 1 else 0)

            colors = ['#e74c3c','#3498db','#e67e22','#f39c12','#9b59b6']
            ax.bar(labels, means, yerr=errs, color=colors[:len(labels)],
                   alpha=0.85, capsize=5, edgecolor='white')
            ax.axhline(FLOOR_Q, color='gray', linestyle='--',
                       linewidth=1.2, alpha=0.6,
                       label=f'Floor ({FLOOR_Q}q)')
            ax.set_title(model, fontsize=10, fontweight='bold')
            ax.set_ylabel('QTE (queries)', fontsize=9)
            ax.tick_params(axis='x', labelsize=8)
            ax.legend(fontsize=7); ax.grid(True, alpha=0.3, axis='y')

        fig.suptitle(f"{ds} — Cross-Seed QTE ({combined['Seed'].nunique()} seeds)",
                     fontsize=11, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f'{ds}_cross_seed.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()

    print(f"✓ Cross-seed plots: {plot_dir}/")

    # ── Print summaries ────────────────────────────────────────────────────
    print(f"\n{'='*68}")
    print(f"STABILITY SUMMARY  (CV < 30% = stable, threshold={THRESH})")
    print(f"{'='*68}")
    print(f"{'Dataset':<22} {'Model':<5} {'QTE Mean':>10} "
          f"{'Std':>8} {'CV%':>7} {'Stable':>8}")
    print("-" * 60)
    for _, r in stab_df.sort_values(['Dataset', 'Model']).iterrows():
        print(f"{r['Dataset']:<22} {r['Model']:<5} {r['QTE_Mean']:>10.0f} "
              f"{r['QTE_Std']:>8.1f} {r['QTE_CV_pct']:>7.1f} "
              f"{'✓' if r['Stable'] else '✗':>8}")

    print(f"\n{'='*68}")
    print(f"FLOOR DETECTION  (QTE ≤ {FLOOR_Q} queries)")
    print(f"{'='*68}")
    print(f"{'Dataset':<22} {'Model':<5} {'Floor/Seeds':>12} "
          f"{'Confirmed':>12} {'QTE Mean':>10}")
    print("-" * 65)
    n_seeds = combined['Seed'].nunique()
    for _, r in floor_df.sort_values(['Dataset','Model']).iterrows():
        conf = "YES" if r['Floor_Confirmed'] \
               else f"{r['Floor_Seeds']}/{n_seeds}"
        print(f"{r['Dataset']:<22} {r['Model']:<5} "
              f"{r['Floor_Seeds']:>12} {conf:>12} "
              f"{r['QTE_Mean']:>10.0f}±{r['QTE_Std']:.0f}")

print("✓ Aggregation function ready")

# ============================================================================
# CELL 12 — RUN EVERYTHING
# ============================================================================

if __name__ == '__main__':
    t_global = time.time()

    print("=" * 68)
    print("XAI ADVERSARIAL CYBERSECURITY — COMPLETE BENCHMARK")
    print(f"Mode:    {'QUICK TEST' if QUICK_TEST else 'FULL BENCHMARK'}")
    print(f"Seeds:   {ALL_SEEDS}")
    print(f"Output:  {RESULTS_DIR}")
    print("=" * 68)

    all_dfs = []
    for seed in ALL_SEEDS:
        t_seed = time.time()
        df = run_single_seed(seed)
        all_dfs.append(df)
        elapsed = (time.time() - t_seed) / 60
        print(f"\n  ✓ Seed {seed} complete in {elapsed:.1f} min")

    aggregate_seeds(all_dfs)

    total = (time.time() - t_global) / 60
    print(f"\n{'='*68}")
    print(f"✅  BENCHMARK COMPLETE  |  Tota l: {total:.1f} minutes")
    print(f"   All outputs saved to: {RESULTS_DIR}/")
    print(f"{'='*68}")