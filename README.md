# 🔐 XAI Adversarial Security Benchmark

Benchmark code for the research paper:
**"Explainable Artificial Intelligence in Adversarial Cybersecurity: Offensive AI vs. Defensive AI"**

Presented at **ICMOTARSS 2026** (selected from 500 submissions, ~150 accepted)
Under consideration for **Scopus-indexed journal publication**

> *ArXiv preprint coming soon*

---

## 📌 Overview

This benchmark investigates how Explainable AI (XAI) systems — specifically SHAP-based explanations — can be exploited by adversaries to extract model internals, and evaluates the effectiveness of defences against such attacks.

Two novel metrics are introduced:
- **QTE (Queries-to-Exploit)** — minimum queries needed to achieve a target fidelity threshold
- **ILI (Information Leakage Index)** — fraction of features leaking significant information via SHAP values

---

## 🔬 Key Findings

- Tabular models (NSL-KDD, Breast Cancer) are extractable in **100–200 queries**
- High-dimensional image models (MNIST, CIFAR-10) resist attacks beyond **800+ queries**
- Dataset structure — not model architecture — is the primary vulnerability determinant
- Explanation-level defences (differential privacy, feature grouping, precision reduction) achieve **88% ILI reduction** but **zero improvement** in attack difficulty
- Obfuscation-only defence approaches are fundamentally inadequate

---

## 📊 Datasets

| Dataset | Category | Features |
|---------|----------|----------|
| NSL-KDD | Network Security | 41 |
| Spambase | Text / Spam | 57 |
| Breast Cancer | Medical | 30 |
| Diabetes | Medical | 8 |
| Heart Disease | Medical | 13 |
| Hepatitis | Medical | 19 |
| MNIST | Image | 784 |
| Fashion-MNIST | Image | 784 |
| CIFAR-10 | Image | 3072 |
| German Credit | Financial | 24 |

---

## ⚙️ Running the Benchmark

### On Kaggle (Recommended)
1. Go to [kaggle.com](https://kaggle.com) → Create New Notebook
2. Enable Internet in Settings
3. In a new cell, run: `!pip install shap statsmodels -q`
4. Paste or upload `xai_benchmark.py` and run

### Run Modes
| Mode | Setting | Runtime |
|------|---------|---------|
| Quick Test | `QUICK_TEST = True` | ~10 min |
| Fast Mode | `FAST_MODE = True` | ~2–3 hrs |
| Full Benchmark | Both `False` | ~8–12 hrs |

### Dependencies
```
shap
statsmodels
scikit-learn
tensorflow
numpy
pandas
matplotlib
scipy
```

---

## 📁 Output

All results save to `/kaggle/working/results/`:
- `FINAL_BENCHMARK_seed{N}.csv` — per-seed results
- `AGGREGATED_RESULTS.csv` — cross-seed summary
- `CROSS_SEED_STABILITY.csv` — stability metrics
- `FLOOR_DETECTION.csv` — extraction floor analysis
- `fidelity_plots_seed{N}/` — fidelity curves and defence comparison charts

---

## 👥 Authors

**Sahil Panjwani**, Mahir Khalani, HetKumar Viradiya
*LJ Institute of Computer Applications, Ahmedabad*
Guide: Harsh Shah

- GitHub: [@SahilRpanjwani](https://github.com/SahilRpanjwani)
- LinkedIn: [linkedin.com/in/sahil-panjwani-6843a92b1](https://www.linkedin.com/in/sahil-panjwani-6843a92b1)
