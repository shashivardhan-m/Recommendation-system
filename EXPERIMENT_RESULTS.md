# Experimental Results: MovieLens 100K Reproducible Benchmark

All metrics, confidence intervals, p-values, cold-start curves, latencies, and logs below come directly from verified benchmark runs under [`RecommendationSystems/experiments/results/`](RecommendationSystems/experiments/results/).

---

## 1. Execution Summary

| Run | Command | Cohort | Status | Output Directory |
|---|---|---|---|---|
| **Full Automated Test Suite** | `pytest -v` | 78 tests (ML, Leakage, Stratified Sampling, Pricing, Scheduler, Global Split, Adaptive Cold-Start, Security, E2E) | **PASS (78/78)** | [`tests/`](RecommendationSystems/tests/) & [`users/tests.py`](RecommendationSystems/users/tests.py) |
| **Smoke Experiment (25 users)** | `python3 experiments/run_benchmark.py --seed 42 --num-users 25 --cold-start-users 20 --output-dir experiments/results/smoke --gemini-budget 0` | 25 test users, 20 cold-start | **Completed** | [`results/smoke/`](RecommendationSystems/experiments/results/smoke/) |
| **Smoke Experiment (10 users)** | `python3 experiments/run_benchmark.py --seed 42 --num-users 10 --methods M1,M2,M3,M4,M5 --cold-start-users 10 --output-dir /tmp/repro_smoke_bench` | 10 test users, 10 cold-start | **Completed (`M1..M5`)** | `/tmp/repro_smoke_bench` |
| **Complete Non-LLM Benchmark (Preserved Baseline)** | `python3 experiments/run_benchmark.py --seed 42 --cold-start-users 100 --output-dir experiments/results/full_non_llm --methods M1,M2,M3,M4,M5,M6 --gemini-budget 0` | **887 eligible test users** (`56` zero-relevant excluded), 100 cold-start | **Preserved (`M1..M5`; `C=20`)** | [`results/full_non_llm/`](RecommendationSystems/experiments/results/full_non_llm/) |
| **Per-User v2 (Pool Sensitivity + Fixed Cold-Start + Adaptive)** | `python3 experiments/run_benchmark.py --seed 42 --split-protocol per_user --methods M1,M2,M3,M4,M5 --candidate-pool-sizes 20,50,100,200 --select-pool-on-validation --cold-start-users 100 --cold-start-levels 0,1,3,5 --include-adaptive-cold-start --output-dir experiments/results/per_user_v2` | **887 test users**, `val_df`-excluded cold-start (`100` users) + `A1..A3` | **Completed (`C=100, λ=0.5` frozen)** | [`results/per_user_v2/`](RecommendationSystems/experiments/results/per_user_v2/) |
| **Global Temporal Split (Supplementary)** | `python3 experiments/run_benchmark.py --seed 42 --split-protocol global_temporal --methods M1,M2,M3,M4,M5 --candidate-pool-sizes 20,50,100,200 --select-pool-on-validation --cold-start-users 100 --cold-start-levels 0,1,3,5 --include-adaptive-cold-start --output-dir experiments/results/global_temporal` | **212 test users** (`155` cold / `57` warm), `56` cold-start users | **Completed (`C=50, λ=0.7` frozen)** | [`results/global_temporal/`](RecommendationSystems/experiments/results/global_temporal/) |
| **Live Gemini Smoke Benchmark (`M6`)** | `python3 experiments/run_benchmark.py --seed 42 --num-users 5 --methods M4,M5,M6 --gemini-budget 5 --gemini-model gemini-3.5-flash-lite --max-api-cost 0.15 --skip-cold-start --output-dir experiments/results/gemini_smoke_5` | 5 test users (`Candidate Recall@20 = 0.2016`) | **Completed (`5/5` live successes, `$0.0027`)** | [`results/gemini_smoke_5/`](RecommendationSystems/experiments/results/gemini_smoke_5/) |
| **Live Gemini Controlled Benchmark (`M6`)** | `python3 experiments/run_benchmark.py --seed 42 --num-users 100 --methods M4,M5,M6 --gemini-budget 100 --gemini-model gemini-3.5-flash-lite --max-api-cost 0.50 --skip-cold-start --output-dir experiments/results/gemini_100` | 100 first-sorted users (`86` live successes, `14` rate-limit fallbacks, `C=20`) | **Completed (`$0.0481` legacy / `$0.1168` verified paid-eq / `$0` Free Tier)** | [`results/gemini_100/`](RecommendationSystems/experiments/results/gemini_100/) |
| **Stratified Validation-Selected Gemini (`gemini_randomized_v2`)** | `python3 experiments/run_benchmark.py --seed 42 --num-users 100 --user-sampling stratified_random --sampling-strata 4 --top-k 5,10 --methods M4,M5,M6 --candidate-pool-sizes 20,50,100,200 --select-pool-on-validation --skip-cold-start --gemini-budget 100 --max-api-cost 0.50 --gemini-model gemini-3.5-flash-lite --gemini-rpm 12 --gemini-tpm 200000 --gemini-max-retries 3 --gemini-billing-tier free_tier --output-dir experiments/results/gemini_randomized_v2` | 100 history-stratified users (`C=100, λ=0.50`, `Candidate Recall=0.2011`) | **Completed (`70` live + `2` cache + `28` fallbacks, `$0.3541` Paid Tier eq. / `$0` Free Tier)** | [`results/gemini_randomized_v2/`](RecommendationSystems/experiments/results/gemini_randomized_v2/) |

---

## 2. Full Non-LLM Benchmark Results (`N = 887` Eligible Users)

Frozen validation-tuned configuration: `SVD(n_factors=50, n_epochs=20, reg_all=0.02)`, `Hybrid(alpha=0.75, weighting='alpha')`, `MMR(lambda=0.3)`, `candidate_pool_size=20` (`Candidate Recall@20 = 0.0763`).

### 2.1 Accuracy & Rating Prediction

| Method | P@5 | R@5 | NDCG@5 | HR@5 | P@10 | R@10 | NDCG@10 [95% CI] | HR@10 | MAP@10 | MRR@10 | RMSE / MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **M1: Popularity** | 0.0320 | 0.0190 | 0.0373 | 0.1240 | 0.0352 | 0.0419 | 0.0443 [0.0375, 0.0520] | 0.2277 | 0.0202 | 0.0850 | N/A |
| **M2: SVD** | 0.0383 | 0.0190 | 0.0411 | 0.1432 | 0.0364 | 0.0395 | 0.0439 [0.0374, 0.0508] | 0.2345 | 0.0187 | 0.0892 | **1.0049 / 0.7986** |
| **M3: Content-Based** | 0.0178 | 0.0105 | 0.0216 | 0.0834 | 0.0145 | 0.0174 | 0.0208 [0.0169, 0.0253] | 0.1251 | 0.0086 | 0.0547 | N/A |
| **M4: Hybrid** | 0.0476 | 0.0249 | 0.0512 | 0.1714 | 0.0413 | 0.0467 | 0.0519 [0.0449, 0.0587] | 0.2672 | 0.0222 | 0.1093 | N/A |
| **M5: Hybrid+MMR** | **0.0503** | **0.0284** | **0.0542** | **0.1973** | **0.0417** | **0.0476** | **0.0535 [0.0468, 0.0604]** | **0.2807** | **0.0225** | **0.1169** | N/A |
| **M6: Hybrid+Gemini** | *Pending in full_non_llm* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *See Section 5 for live `N=100` cohort* | *Pending* | *Pending* | *Pending* | N/A |

### 2.2 Beyond-Accuracy & Operational Latency (`@10`)

| Method | Coverage@10 (%) | ILD@10 [95% CI] | Novelty@10 (bits) | Popularity Bias (ARP) | Mean Latency (ms) | Median (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M1: Popularity** | 3.21% | **0.7581** [0.7548, 0.7614] | 8.8486 | 180.43 | **0.083** | 0.083 | 0.100 |
| **M2: SVD** | 11.24% | 0.7476 [0.7434, 0.7517] | 9.0402 | 162.36 | 1.197 | 1.057 | 1.535 |
| **M3: Content-Based** | **26.93%** | 0.1350 [0.1269, 0.1427] | **11.1813** | **65.33** | 0.803 | 0.769 | 0.881 |
| **M4: Hybrid** | 13.26% | 0.3987 [0.3879, 0.4090] | 9.1873 | 155.22 | 2.975 | 2.879 | 3.440 |
| **M5: Hybrid+MMR** | 12.84% | 0.5221 [0.5126, 0.5325] | 9.0935 | 164.36 | 3.162 | 3.065 | 3.626 |

---

## 3. Paired Statistical Comparisons (`N = 887`, Holm-Bonferroni Adjusted)

From [`statistical_comparisons.csv`](RecommendationSystems/experiments/results/full_non_llm/statistical_comparisons.csv) ($\Delta = \text{Method}_B - \text{Method}_A$):

| Comparison | Metric | Mean Diff ($\Delta$) | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{t}}$ (Holm) | $p_{\text{Wilcoxon}}$ (Holm) |
|---|---|---:|---|---:|---:|---:|
| `M1 -> M4` | `ndcg@10` | `+0.0075` | `[+0.0005, +0.0140]` | `+0.071` | `0.0690` | **`0.0126`** |
| `M2 -> M4` | `ndcg@10` | `+0.0080` | `[+0.0026, +0.0136]` | `+0.101` | **`0.0080`** | **`0.0038`** |
| `M3 -> M4` | `ndcg@10` | `+0.0311` | `[+0.0241, +0.0383]` | `+0.279` | **`1.60e-15`** | **`8.90e-15`** |
| `M4 -> M5` | `ndcg@10` | `+0.0017` | `[-0.0013, +0.0048]` | `+0.035` | `0.2952` | `0.6690` |
| `M2 -> M4` | `mrr@10` | `+0.0201` | `[+0.0067, +0.0348]` | `+0.098` | **`0.0112`** | **`0.0020`** |
| `M4 -> M5` | `mrr@10` | `+0.0076` | `[+0.0014, +0.0141]` | `+0.079` | **`0.0196`** | `0.0788` |
| `M2 -> M4` | `ild@10` | `-0.3490` | `[-0.3607, -0.3372]` | `-2.008` | **`9.35e-313`** | **`9.06e-146`** |
| `M4 -> M5` | `ild@10` | `+0.1234` | `[+0.1185, +0.1287]` | **`+1.591`** | **`4.56e-245`** | **`1.89e-143`** |
| `M2 -> M4` | `novelty@10` | `+0.1471` | `[+0.1201, +0.1731]` | `+0.378` | **`3.28e-27`** | **`1.37e-22`** |
| `M4 -> M5` | `novelty@10` | `-0.0938` | `[-0.1124, -0.0757]` | `-0.341` | **`4.91e-23`** | **`1.03e-20`** |

---

## 4. Controlled Cold-Start Results (`N = 100` Identical Users, Corrected & Original)

### 4.1 Preserved Original Protocol (`full_non_llm/`, `val_df` unexcluded)

From [`results/full_non_llm/cold_start_results.csv`](RecommendationSystems/experiments/results/full_non_llm/cold_start_results.csv):

| $k_{\text{obs}}$ | M1 Popularity (`NDCG@10` / `ILD`) | M2 SVD (`NDCG@10` / `ILD`) | M3 Content (`NDCG@10` / `Cov`) | M4 Hybrid (`NDCG@10` / `ILD`) | M5 Hybrid+MMR (`NDCG@10` / `ILD`) |
|---:|---|---|---|---|---|
| **0** | **0.0484** / 0.7537 | 0.0363 / 0.7398 | 0.0000 / 0.00% | 0.0363 / 0.7398 | 0.0445 / **0.7836** |
| **1** | **0.0485** / 0.7518 | 0.0345 / 0.7587 | 0.0118 / 8.44% | 0.0319 / 0.4746 | 0.0290 / 0.5789 |
| **3** | **0.0485** / 0.7504 | 0.0349 / 0.7595 | 0.0176 / 17.42% | 0.0308 / 0.4136 | 0.0346 / 0.5434 |
| **5** | **0.0486** / 0.7483 | 0.0320 / 0.7582 | 0.0379 / 18.25% | 0.0307 / 0.4143 | 0.0341 / 0.5215 |

### 4.2 Corrected `val_df`-Excluded Cold-Start + Adaptive Variants (`per_user_v2/`, `N = 100`)

Validation-only frozen parameters (`n_val_users = 100`, `val_df` only): `SVD-FoldIn` (`reg_fold = 25.0`), `Pop+Content` (`w_cb_max = 0.20`, `tau_cb = 2.0`), `Adaptive-Hybrid` (`reg_fold = 5.0`, `w_cf_max = 0.20`, `w_cb_max = 0.35`, `tau_cf = 20.0`, `tau_cb = 3.0`). From [`results/per_user_v2/cold_start_results.csv`](RecommendationSystems/experiments/results/per_user_v2/cold_start_results.csv):

| $k_{\text{obs}}$ | Method | P@10 `[95% CI]` | R@10 `[95% CI]` | NDCG@10 `[95% CI]` | HR@10 | MRR@10 | ILD@10 `[95% CI]` | Cov@10 |
|---:|---|---|---|---:|---:|---:|---|---:|
| **0** | **M1: Popularity** | **0.0320** `[0.0210, 0.0440]` | **0.0465** `[0.0269, 0.0694]` | **0.0490** `[0.0306, 0.0705]` | **0.2700** | **0.1284** | 0.7496 `[0.7460, 0.7530]` | 0.77% |
| **0** | `M2: SVD` | 0.0250 `[0.0150, 0.0360]` | 0.0323 `[0.0165, 0.0513]` | 0.0370 `[0.0203, 0.0564]` | 0.2100 | 0.0834 | 0.7472 `[0.7440, 0.7509]` | 0.77% |
| **0** | `M3: Content-Based` | 0.0000 `[0.0000, 0.0000]` | 0.0000 `[0.0000, 0.0000]` | 0.0000 `[0.0000, 0.0000]` | 0.0000 | 0.0000 | 0.0000 `[0.0000, 0.0000]` | 0.00% |
| **0** | `M4: Hybrid` | 0.0250 `[0.0150, 0.0360]` | 0.0323 `[0.0165, 0.0513]` | 0.0370 `[0.0203, 0.0564]` | 0.2100 | 0.0834 | 0.7472 `[0.7440, 0.7509]` | 0.77% |
| **0** | `M5: Hybrid+MMR` | 0.0280 `[0.0170, 0.0400]` | 0.0328 `[0.0175, 0.0512]` | 0.0386 `[0.0221, 0.0586]` | 0.2200 | 0.0869 | **0.9521** `[0.9511, 0.9528]` | **1.13%** |
| **0** | `A1: Pop+Content` | **0.0320** `[0.0210, 0.0440]` | **0.0465** `[0.0269, 0.0694]` | **0.0490** `[0.0306, 0.0705]` | **0.2700** | **0.1284** | 0.7496 `[0.7460, 0.7530]` | 0.77% |
| **0** | `A2: SVD-FoldIn` | **0.0320** `[0.0210, 0.0440]` | **0.0465** `[0.0269, 0.0694]` | **0.0490** `[0.0306, 0.0705]` | **0.2700** | **0.1284** | 0.7496 `[0.7460, 0.7530]` | 0.77% |
| **0** | `A3: Adaptive-Hybrid` | **0.0320** `[0.0210, 0.0440]` | **0.0465** `[0.0269, 0.0694]` | **0.0490** `[0.0306, 0.0705]` | **0.2700** | **0.1284** | 0.7496 `[0.7460, 0.7530]` | 0.77% |
| **1** | **M1: Popularity** | **0.0320** `[0.0210, 0.0440]` | **0.0465** `[0.0269, 0.0694]` | **0.0490** `[0.0307, 0.0705]` | **0.2700** | **0.1280** | 0.7476 `[0.7435, 0.7516]` | 0.77% |
| **1** | `M2: SVD` | 0.0310 `[0.0200, 0.0430]` | 0.0334 `[0.0206, 0.0480]` | 0.0359 `[0.0223, 0.0507]` | 0.2500 | 0.0823 | 0.7587 `[0.7493, 0.7683]` | 2.97% |
| **1** | `M3: Content-Based` | 0.0110 `[0.0050, 0.0180]` | 0.0139 `[0.0054, 0.0242]` | 0.0122 `[0.0051, 0.0205]` | 0.1000 | 0.0245 | 0.0778 `[0.0550, 0.1040]` | **8.68%** |
| **1** | `M4: Hybrid` | 0.0260 `[0.0160, 0.0370]` | 0.0332 `[0.0153, 0.0584]` | 0.0319 `[0.0183, 0.0470]` | 0.2100 | 0.0699 | 0.4728 `[0.4224, 0.5239]` | 7.07% |
| **1** | `M5: Hybrid+MMR` | 0.0310 `[0.0200, 0.0440]` | 0.0287 `[0.0174, 0.0421]` | 0.0318 `[0.0196, 0.0452]` | 0.2400 | 0.0677 | 0.7479 `[0.7119, 0.7819]` | 6.00% |
| **1** | `A1: Pop+Content` | 0.0300 `[0.0190, 0.0420]` | 0.0395 `[0.0226, 0.0605]` | 0.0428 `[0.0261, 0.0626]` | 0.2500 | 0.1094 | 0.7284 `[0.7175, 0.7381]` | 1.31% |
| **1** | `A2: SVD-FoldIn` | 0.0260 `[0.0160, 0.0370]` | 0.0348 `[0.0186, 0.0544]` | 0.0407 `[0.0241, 0.0599]` | 0.2200 | 0.1076 | **0.7691** `[0.7643, 0.7739]` | 0.83% |
| **1** | `A3: Adaptive-Hybrid` | 0.0280 `[0.0170, 0.0410]` | 0.0338 `[0.0182, 0.0529]` | 0.0372 `[0.0217, 0.0566]` | 0.2200 | 0.0896 | 0.7057 `[0.6897, 0.7208]` | 1.55% |
| **3** | **M1: Popularity** | 0.0320 `[0.0210, 0.0440]` | 0.0465 `[0.0269, 0.0694]` | **0.0491** `[0.0308, 0.0706]` | **0.2700** | **0.1281** | 0.7464 `[0.7424, 0.7504]` | 0.77% |
| **3** | `M2: SVD` | 0.0310 `[0.0200, 0.0430]` | 0.0334 `[0.0206, 0.0480]` | 0.0363 `[0.0227, 0.0510]` | 0.2500 | 0.0831 | 0.7608 `[0.7511, 0.7704]` | 2.97% |
| **3** | `M3: Content-Based` | 0.0140 `[0.0060, 0.0250]` | 0.0167 `[0.0060, 0.0310]` | 0.0182 `[0.0070, 0.0320]` | 0.1100 | 0.0345 | 0.1448 `[0.1192, 0.1718]` | **17.36%** |
| **3** | `M4: Hybrid` | 0.0250 `[0.0150, 0.0360]` | 0.0354 `[0.0157, 0.0616]` | 0.0326 `[0.0186, 0.0489]` | 0.2100 | 0.0722 | 0.4157 `[0.3781, 0.4526]` | 8.44% |
| **3** | `M5: Hybrid+MMR` | **0.0340** `[0.0230, 0.0480]` | 0.0435 `[0.0252, 0.0660]` | 0.0394 `[0.0248, 0.0565]` | **0.2700** | 0.0806 | 0.6792 `[0.6455, 0.7085]` | 6.42% |
| **3** | `A1: Pop+Content` | 0.0320 `[0.0200, 0.0460]` | **0.0548** `[0.0301, 0.0857]` | 0.0449 `[0.0277, 0.0652]` | 0.2500 | 0.0915 | 0.6636 `[0.6364, 0.6853]` | 1.84% |
| **3** | `A2: SVD-FoldIn` | 0.0260 `[0.0160, 0.0370]` | 0.0348 `[0.0186, 0.0544]` | 0.0414 `[0.0244, 0.0607]` | 0.2200 | 0.1099 | **0.7719** `[0.7667, 0.7775]` | 0.89% |
| **3** | `A3: Adaptive-Hybrid` | 0.0310 `[0.0200, 0.0440]` | 0.0483 `[0.0249, 0.0773]` | 0.0421 `[0.0257, 0.0618]` | 0.2500 | 0.0893 | 0.5936 `[0.5607, 0.6233]` | 2.44% |
| **5** | `M1: Popularity` | 0.0320 `[0.0210, 0.0440]` | 0.0465 `[0.0269, 0.0694]` | **0.0491** `[0.0309, 0.0706]` | 0.2700 | **0.1283** | 0.7463 `[0.7418, 0.7504]` | 0.77% |
| **5** | `M2: SVD` | 0.0290 `[0.0180, 0.0410]` | 0.0347 `[0.0196, 0.0513]` | 0.0351 `[0.0215, 0.0498]` | 0.2300 | 0.0776 | 0.7587 `[0.7484, 0.7688]` | 3.15% |
| **5** | `M3: Content-Based` | 0.0270 `[0.0160, 0.0410]` | 0.0385 `[0.0192, 0.0611]` | 0.0384 `[0.0223, 0.0591]` | 0.1900 | 0.0713 | 0.1559 `[0.1299, 0.1811]` | **18.37%** |
| **5** | `M4: Hybrid` | 0.0280 `[0.0170, 0.0410]` | 0.0312 `[0.0170, 0.0490]` | 0.0314 `[0.0188, 0.0467]` | 0.2100 | 0.0596 | 0.4153 `[0.3764, 0.4541]` | 7.43% |
| **5** | `M5: Hybrid+MMR` | 0.0380 `[0.0270, 0.0510]` | 0.0498 `[0.0293, 0.0740]` | 0.0408 `[0.0275, 0.0555]` | 0.3000 | 0.0744 | 0.6375 `[0.6039, 0.6711]` | 6.12% |
| **5** | `A1: Pop+Content` | 0.0360 `[0.0240, 0.0510]` | 0.0481 `[0.0285, 0.0721]` | 0.0460 `[0.0291, 0.0663]` | 0.2700 | 0.0922 | 0.5997 `[0.5653, 0.6331]` | 2.02% |
| **5** | `A2: SVD-FoldIn` | 0.0260 `[0.0160, 0.0370]` | 0.0348 `[0.0186, 0.0544]` | 0.0399 `[0.0233, 0.0582]` | 0.2200 | 0.1026 | **0.7739** `[0.7683, 0.7794]` | 0.95% |
| **5** | **A3: Adaptive-Hybrid** | **0.0410** `[0.0280, 0.0560]` | **0.0504** `[0.0311, 0.0738]` | 0.0461 `[0.0309, 0.0644]` | **0.3200** | 0.0903 | 0.5194 `[0.4826, 0.5588]` | 2.97% |

Paired Holm-Bonferroni highlights ([`cold_start_comparisons.csv`](RecommendationSystems/experiments/results/per_user_v2/cold_start_comparisons.csv)):
- At $k=0$, `A3: Adaptive-Hybrid` reduces cleanly to Popularity and significantly beats `M2`/`M4` (`Recall@10 Δ=+0.0142, p_w_holm=0.0391`; `NDCG@10 Δ=+0.0120, p_w_holm=0.0409`).
- At $k=1$ (negative accuracy result), `M1: Popularity` still significantly beats `Adaptive-Hybrid` on `NDCG@10` (`Δ=-0.0118, p_w_holm=0.0134`), while `Adaptive-Hybrid` recovers diversity over `M4` (`ILD@10 +0.2329, p_w_holm=7.64e-11`).
- At $k=5$, `Adaptive-Hybrid` reaches the highest `P@10` (`0.0410`), `R@10` (`0.0504`), and `HR@10` (`0.320`), beating `SVD-FoldIn` on `P@10` (`p_t_holm=0.0515`) and `Recall@10` (`p_w_holm=0.0323`), while remaining statistically tied with `M1` on `NDCG@10` (`p_w_holm=1.0`) and trading off diversity (`ILD@10 0.5194 vs 0.7463`).

---

## 4B. Candidate Pool Sensitivity Analysis & Supplementary Global Temporal Benchmark

### 4B.1 Validation-Only Candidate Pool Sensitivity (`per_user_v2/`, `N_val = 898`)

Why was `Candidate Recall@20 = 0.0763` (`full_non_llm`)? Across `~1,592` unseen catalog items per user, users average `8.04` relevant test targets (`median=6.0`, `max=74`, `oracle Recall@20=0.9834`), with only `26 / 7,132` (`0.36%`) unseen items in `train_df`; explicit-MSE SVD (`M2`, `R@20 = 0.0749`) and hybrid (`M4`, `0.0763`) behave similarly to Bayesian popularity (`M1`, `0.0743`) at top-20. Validation sensitivity ([`validation_pool_sensitivity.csv`](RecommendationSystems/experiments/results/per_user_v2/validation_pool_sensitivity.csv)):

| Pool $C$ | Val `CandRecall` | `M5` Val `NDCG@10` (`λ=0.3` / best `λ`) | `M5` Val `ILD@10` | `M5` Mean Lat (ms) | Mean Prompt Chars | Est. Tokens/Req (`~4 ch/tok` / cal. `2.71`) | Est. Cost (`100u` / `887u`) |
|---:|---:|---|---:|---:|---:|---|---|
| **20** | 0.0768 | 0.0539 / 0.0539 (`λ=0.3`) | 0.5230 | 5.13 | 6,988 | 1,905 / ~2,735* | `$0.0357` / `$0.3165` |
| **50** | 0.1461 | 0.0548 / 0.0548 (`λ=0.3`) | 0.6414 | 5.32 | 13,317 | 3,637 / ~5,222 | `$0.0684` / `$0.6069` |
| **100** | 0.2252 | 0.0549 / **0.0554 (`λ=0.5`)** | 0.6194 | 5.64 | 23,807 | 6,510 / ~9,343 | `$0.1228` / `$1.0888` |
| **200** | 0.3461 | 0.0532 / 0.0550 (`λ=0.5`) | 0.6899 | 6.33 | 44,787 | 12,255 / ~17,585 | `$0.2314` / `$2.0528` |

*\*Empirically calibrated from `gemini_100` (`C=20`, `257,745` prompt + `15,801` completion = `2,735.5` actual tokens/req).*
**Test Outcome with Frozen Validation Config (`C = 100, mmr_lambda = 0.50`, [`per_user_v2/summary_metrics.csv`](RecommendationSystems/experiments/results/per_user_v2/summary_metrics.csv)):** `Candidate Recall@100` jumped to **`0.2099`**, lifting `M5: Hybrid+MMR` (`N = 887`) to **`P@10 = 0.0445`**, **`R@10 = 0.0506`**, **`NDCG@10 = 0.0557`** (`[0.0487, 0.0625]`), **`HR@10 = 0.2943`**, and **`ILD@10 = 0.6214`** at **`3.60 ms`** mean latency (`M4 -> M5` `P@10 p_w_holm = 0.0371`, `ILD@10 p_w_holm = 9.64e-146`).

### 4B.2 Supplementary Global Wall-Clock Temporal Split (`global_temporal/`, `N = 212` Eligible Users)

Strict non-overlapping UTC windows (`train <= 1998-02-09`, `test >= 1998-03-27`; `155 / 212` (`73.1%`) test users unseen in `train_df`, `57` warm users). Validation frozen at **`C = 50, mmr_lambda = 0.70`** (`Candidate Recall@50 = 0.1687`):

| Method | P@10 | R@10 | NDCG@10 [95% CI] | HR@10 | ILD@10 [95% CI] | Cov@10 | RMSE / MAE | Mean Latency (ms) |
|---|---:|---:|---|---:|---|---:|---|---:|
| **M1: Popularity** | **0.2000** | 0.0731 | 0.1875 `[0.1589, 0.2183]` | 0.7170 | 0.7235 `[0.7177, 0.7289]` | 2.62% | N/A | **0.086** |
| **M2: SVD** | 0.1802 | 0.0694 | 0.1692 `[0.1428, 0.1970]` | 0.7075 | **0.7614** `[0.7548, 0.7670]` | 3.15% | **1.0411 / 0.8335** | 2.398 |
| **M3: Content-Based** | 0.0142 | 0.0141 | 0.0179 `[0.0080, 0.0298]` | 0.0660 | 0.0397 `[0.0278, 0.0522]` | **8.03%** | N/A | 0.278 |
| **M4: Hybrid** | 0.1844 | 0.0741 | 0.1792 `[0.1524, 0.2078]` | 0.7217 | 0.6853 `[0.6620, 0.7067]` | 4.52% | N/A | 4.192 |
| **M5: Hybrid+MMR** | 0.1967 | **0.0771** | **0.1901** `[0.1629, 0.2201]` | **0.7264** | 0.7140 `[0.6945, 0.7319]` | 4.82% | N/A | 4.616 |

- **Leakage Contrast Finding:** Eliminating cross-user temporal leakage raises SVD error (`RMSE: 1.0049 -> 1.0411`, `MAE: 0.7986 -> 0.8335`) and shifts test composition to `73.1%` cold users, where `M1` leads `M4` on `P@10` (`p_w_holm = 0.00038`) and `M5` recovers to lead all methods on `NDCG@10` (`0.1901`, `M4->M5 p_w_holm = 0.00077`).
- **Global-Temporal Cold-Start (`N = 56`, `val_df` excluded, [`global_temporal/cold_start_results.csv`](RecommendationSystems/experiments/results/global_temporal/cold_start_results.csv)):** With validation-frozen `Adaptive-Hybrid` (`reg_fold=10.0, w_cf_max=0.65, w_cb_max=0.20, tau_cf=5.0, tau_cb=3.0`), at $k_{\text{obs}}=5$ **`Adaptive-Hybrid`** reaches **`NDCG@10 = 0.0865`** `[0.0504, 0.1302]`, `HR@10 = 0.3393`, `R@10 = 0.0812` vs `M1: Popularity` (`0.0728`, `p_w_holm = 0.153`, non-significant) and significantly beats `M2: SVD` (`0.0662`, `p_w_holm = 0.0446`).

---

## 5. Controlled Live Gemini Benchmark (`M4` vs. `M5` vs. `M6`)

Live Gemini evaluation was executed using `models/gemini-3.5-flash-lite` (after probing `gemini-2.5-flash` and `gemini-2.5-flash-lite`, which Google AI Studio returned as `404 NOT_FOUND` for new API projects) over frozen `M4` top-20 hybrid candidates constructed strictly from `train_df` (`0` held-out leakage; `0` cache hits; `0` mocked responses). Non-LLM baselines in [`results/full_non_llm/`](RecommendationSystems/experiments/results/full_non_llm/) were preserved untouched.

### 5.1 5-User Live API Smoke Test (`gemini_smoke_5`)

From [`results/gemini_smoke_5/summary_metrics.csv`](RecommendationSystems/experiments/results/gemini_smoke_5/summary_metrics.csv) and [`api_telemetry.json`](RecommendationSystems/experiments/results/gemini_smoke_5/api_telemetry.json) (`N = 5`, `Candidate Recall@20 = 0.2016`):
- **API Integrity:** **`5 / 5` (`100%`) live successes**, `0` fallbacks, `0` schema/ID validation errors, `5` attempts total, mean API latency `1.7281 s` (`total = 8.6407 s`), `15,392` tokens (`14,491` prompt, `901` completion, `0` thinking), legacy pre-correction estimate **`$0.002714`** (`$0.15/$0.60`), **verified Paid Tier equivalent `$0.006600`** (at `$0.30/$2.50`), **`$0.00` Free Tier billed**. All 5 `reranked_ranking` lists in [`gemini_per_user_responses.json`](RecommendationSystems/experiments/results/gemini_smoke_5/gemini_per_user_responses.json) were verified as exact 20-item permutations.
- **Metrics (`@10`):** `M4` (`P@10=0.1200`, `R@10=0.1404`, `NDCG@10=0.1953`, `HR@10=0.60`, `MRR@10=0.4400`, `ILD@10=0.4349`, `3.24 ms`), `M5` (`P@10=0.1200`, `R@10=0.1440`, `NDCG@10=0.1895`, `HR@10=0.80`, `MRR@10=0.4917`, `ILD@10=0.5543`, `3.45 ms`), `M6` (`P@10=0.1200`, `R@10=0.1404`, `NDCG@10=0.1851`, `HR@10=0.60`, `MRR@10=0.4400`, `ILD@10=0.4723`, `1731.39 ms`).

### 5.2 Controlled 100-User Live Evaluation (`gemini_100`)

From [`results/gemini_100/gemini_subset_summary.csv`](RecommendationSystems/experiments/results/gemini_100/gemini_subset_summary.csv), [`gemini_subset_cis.json`](RecommendationSystems/experiments/results/gemini_100/gemini_subset_cis.json), and [`api_telemetry.json`](RecommendationSystems/experiments/results/gemini_100/api_telemetry.json) (`Candidate Recall@20 = 0.0976`, `max_api_cost = $0.50`, legacy `first_sorted` slice `user_id 1..104`):
- **API Operational Summary:** `100` requests issued, **`86 / 100` (`86.0%`) live successes**, **`14 / 100` (`14.0%`) deterministic fallbacks** (`failures_by_type: {"rate_limit": 14}` from HTTP `429 RESOURCE_EXHAUSTED`, alongside transient `503` retries across `144` total attempts), `0` cache hits, `0` mocks, mean API latency **`2.7414 s`** (`total = 274.1391 s`), **`273,546` total tokens** (`257,745` prompt, `15,801` completion, `0` thoughts). Preserved artifact telemetry computed **`$0.048142`** using legacy pre-correction defaults (`$0.15/$0.60` per 1M); under verified Google AI Studio `gemini-3.5-flash-lite` Paid Tier pricing (`$0.30` input / `$2.50` output per 1M tokens), the **paid-tier equivalent estimate is `$0.116826`** (`$0.077324` input + `$0.039503` output), while **actual Free Tier billed cost is `$0.00`**.

| Cohort / Method | $N$ | P@10 [95% CI] | R@10 [95% CI] | NDCG@10 [95% CI] | HR@10 | MAP@10 | MRR@10 | ILD@10 [95% CI] | Novelty@10 | Cov@10 | Mean / Median / P95 (ms) |
|---|---:|---|---|---|---|---:|---:|---:|---|---:|---:|---|
| **M4: Hybrid (E2E)** | 100 | 0.0530 `[0.0370, 0.0700]` | 0.0619 `[0.0410, 0.0861]` | 0.0775 `[0.0539, 0.1046]` | 0.3500 | 0.0368 | 0.1784 | 0.4178 `[0.3896, 0.4479]` | 9.1891 | 7.43% | 2.75 / 2.73 / 2.94 |
| **M5: Hybrid+MMR (E2E)** | 100 | **0.0580** `[0.0410, 0.0760]` | **0.0667** `[0.0461, 0.0898]` | **0.0801** `[0.0567, 0.1055]` | **0.3800** | **0.0360** | **0.1855** | **0.5378** `[0.5124, 0.5628]` | 9.0982 | 6.84% | 2.93 / 2.91 / 3.11 |
| **M6_e2e: Hybrid+Gemini (All)** | 100 | 0.0520 `[0.0350, 0.0700]` | 0.0616 `[0.0408, 0.0859]` | 0.0739 `[0.0499, 0.1003]` | 0.3300 | 0.0346 | 0.1641 | 0.4775 `[0.4532, 0.5014]` | 9.1099 | 7.31% | 2744.14 / 2510.45 / 4621.24 |
| **M4_succ: Hybrid (Live Subset)** | 86 | 0.0535 `[0.0349, 0.0721]` | 0.0653 `[0.0412, 0.0922]` | 0.0815 `[0.0537, 0.1110]` | 0.3488 | **0.0394** | 0.1876 | 0.4038 `[0.3711, 0.4365]` | 9.1967 | 7.13% | 2.75 / — / — |
| **M5_succ: Hybrid+MMR (Live Subset)** | 86 | **0.0593** `[0.0407, 0.0779]` | **0.0705** `[0.0465, 0.0967]` | **0.0840** `[0.0566, 0.1119]` | **0.3837** | 0.0385 | **0.1904** | **0.5300** `[0.4990, 0.5585]` | 9.0966 | 6.54% | 2.93 / — / — |
| **M6_succ: Hybrid+Gemini (Live Subset)** | 86 | 0.0523 `[0.0337, 0.0698]` | 0.0649 `[0.0400, 0.0926]` | 0.0773 `[0.0502, 0.1060]` | 0.3256 | 0.0368 | 0.1710 | 0.4733 `[0.4456, 0.5001]` | 9.1047 | 7.07% | 2570.70 / 2264.23 / 5437.40 |

### 5.3 Paired Statistical Comparisons for Live `M6` (`gemini_paired_comparisons.csv`)

| Comparison | Cohort ($N$) | Metric | Mean Diff ($\Delta$) | 95% Bootstrap CI | Cohen's $d_z$ | $p_t$ (Holm) | $p_{\text{Wilcoxon}}$ (Holm) |
|---|---:|---|---:|---|---:|---:|---:|
| `M4 -> M6_e2e` | 100 | `ndcg@10` | `-0.0036` | `[-0.0112, +0.0038]` | `-0.097` | `1.0000` | `1.0000` |
| `M5 -> M6_e2e` | 100 | `ndcg@10` | `-0.0062` | `[-0.0163, +0.0032]` | `-0.128` | `1.0000` | `1.0000` |
| `M4_succ -> M6_succ` | 86 | `ndcg@10` | `-0.0042` | `[-0.0131, +0.0041]` | `-0.104` | `1.0000` | `1.0000` |
| `M5_succ -> M6_succ` | 86 | `ndcg@10` | `-0.0067` | `[-0.0180, +0.0033]` | `-0.131` | `1.0000` | `1.0000` |
| `M4 -> M6_e2e` | 100 | `precision@10` | `-0.0010` | `[-0.0080, +0.0050]` | `-0.030` | `1.0000` | `1.0000` |
| `M5 -> M6_e2e` | 100 | `precision@10` | `-0.0060` | `[-0.0150, +0.0020]` | `-0.135` | `0.7925` | `0.1728` |
| `M4 -> M6_e2e` | 100 | `recall@10` | `-0.0003` | `[-0.0047, +0.0043]` | `-0.015` | `1.0000` | `1.0000` |
| `M5 -> M6_e2e` | 100 | `recall@10` | `-0.0051` | `[-0.0133, +0.0027]` | `-0.122` | `1.0000` | `1.0000` |
| `M4 -> M6_e2e` | 100 | `ild@10` | **`+0.0598`** | `[+0.0439, +0.0759]` | **`+0.730`** | **`7.46e-11`** | **`1.04e-09`** |
| `M5 -> M6_e2e` | 100 | `ild@10` | **`-0.0603`** | `[-0.0725, -0.0490]` | **`-0.972`** | **`1.75e-15`** | **`2.70e-13`** |
| `M4_succ -> M6_succ` | 86 | `ild@10` | **`+0.0695`** | `[+0.0518, +0.0877]` | **`+0.823`** | **`6.19e-11`** | **`1.04e-09`** |
| `M5_succ -> M6_succ` | 86 | `ild@10` | **`-0.0567`** | `[-0.0701, -0.0435]` | **`-0.906`** | **`2.59e-12`** | **`5.46e-11`** |

### 5.4 Stratified Validation-Selected Benchmark (`gemini_randomized_v2`, `N = 100`, `C = 100`, `λ = 0.50`)

To eliminate `gemini_100`'s `first_sorted` slice bias (`user_ids 1..104`, where `M4` had `NDCG@10 = 0.0775` vs. `0.0486` on remaining `787` users) and align with the frozen validation configuration (`C = 100, mmr_lambda = 0.50`), [`results/gemini_randomized_v2/`](RecommendationSystems/experiments/results/gemini_randomized_v2/) samples `100` eligible users reproducibly (`seed = 42`) via `4` observed training-history quantile strata (`25` users per quartile, population mean `77.08` / median `49.0` vs. sample mean `74.71` / median `48.5`; full ID list in [`sampling_procedure.json`](RecommendationSystems/experiments/results/gemini_randomized_v2/sampling_procedure.json)):

- **Validation Cost Scaling (Verified `gemini-3.5-flash-lite` Paid Tier Rates: `$0.30 / 1M` input, `$2.50 / 1M` output, [`validation_pool_sensitivity.csv`](RecommendationSystems/experiments/results/gemini_randomized_v2/validation_pool_sensitivity.csv)):**
  - `C = 20`: `est_100u = $0.0919`, `est_887u = $0.8152`
  - `C = 50`: `est_100u = $0.1769`, `est_887u = $1.5689`
  - **`C = 100` (Frozen Validation Config):** `est_100u = $0.3181` (`~6,510` est. tok/req at 4 chars/tok; `~$0.39–$0.48` empirically calibrated at ~2.7 chars/tok), `est_887u = $2.8211` (`est. ~2.8x` higher than pre-correction `$0.15/$0.60` estimates)
  - `C = 200`: `est_100u = $0.6004` *(exceeds `$0.50` cap)*, `est_887u = $5.3256`
- **API Operational Summary (`api_telemetry.json`):** `status = "completed"`, `budget_halted = False`, `100` requests (`197` attempts), **`72` validated successes (`70` fresh `gemini_live` + `2` matched `gemini_cache`, `26/72` reordered from `M4`)**, **`28` deterministic fallbacks** (`failures_by_type: {"validation_error": 14, "server_error": 14}` — out-of-pool hallucinations/missing IDs and transient `503` demand spikes exceeding 3 retries), `0` mocks, mean API latency **`12.1196 s`** (`1,211.96 s` total incl. `603.73 s` scheduler waits), **`839,589` total tokens** (`793,132` prompt + `46,457` completion, `0` thoughts), **`$0.354082` verified Paid Tier equivalent** (`$0.30/$2.50` per 1M), and **`$0.00` actual Free Tier billed**.
- **Completed Stratified Cohort Table (`N = 100` E2E & `N = 72` Success-Only, `Candidate Recall@100 = 0.2011`, [`gemini_subset_summary.csv`](RecommendationSystems/experiments/results/gemini_randomized_v2/gemini_subset_summary.csv)):**

| Cohort / Method | $N$ | P@5 | P@10 `[95% CI]` | R@10 | NDCG@10 `[95% CI]` | HR@10 | MAP@10 | MRR@10 | ILD@10 `[95% CI]` | Mean / Median / P95 (ms) |
|---|---:|---:|---|---:|---|---:|---:|---:|---|---|
| **M4: Hybrid (E2E)** | 100 | 0.0500 | **0.0400** `[0.0260, 0.0570]` | **0.0519** | **0.0524** `[0.0328, 0.0748]` | 0.2600 | **0.0229** | 0.1132 | 0.4056 `[0.3744, 0.4382]` | 3.24 / 3.22 / 3.54 |
| **M5: Hybrid+MMR (E2E)** | 100 | 0.0360 | 0.0370 `[0.0240, 0.0530]` | 0.0492 | 0.0452 `[0.0281, 0.0652]` | **0.2800** | 0.0177 | 0.0992 | **0.6262** `[0.5998, 0.6518]` | 4.08 / 4.05 / 4.48 |
| **M6_e2e: Hybrid+Gemini (All)** | 100 | **0.0520** | 0.0380 `[0.0240, 0.0550]` | 0.0500 | 0.0508 `[0.0312, 0.0735]` | 0.2600 | 0.0222 | **0.1143** | 0.4293 `[0.3978, 0.4608]` | 12122.87 / 8661.75 / 29849.63 |
| **M4_succ (Successful Subset)** | 72 | 0.0472 | **0.0389** `[0.0222, 0.0597]` | 0.0513 | **0.0491** `[0.0274, 0.0737]` | 0.2639 | **0.0207** | 0.1059 | 0.4281 `[0.3920, 0.4637]` | 3.23 / 3.19 / 3.50 |
| **M5_succ (Successful Subset)** | 72 | 0.0333 | **0.0389** `[0.0236, 0.0584]` | **0.0517** | 0.0463 `[0.0258, 0.0690]` | **0.2917** | 0.0182 | 0.0963 | **0.6376** `[0.6086, 0.6661]` | 4.06 / 4.02 / 4.49 |
| **M6_succ (Successful Only)** | 72 | **0.0500** | 0.0361 `[0.0208, 0.0556]` | 0.0488 | 0.0468 `[0.0258, 0.0711]` | 0.2639 | 0.0197 | **0.1074** | 0.4611 `[0.4246, 0.4953]` | 9535.46 / 6373.04 / 24678.01 |

- **Paired Holm-Bonferroni Comparisons ([`gemini_paired_comparisons.csv`](RecommendationSystems/experiments/results/gemini_randomized_v2/gemini_paired_comparisons.csv)):**
  - `M4 -> M6_e2e` (`N=100`): `ndcg@10 Δ = -0.0016` `[-0.0067, +0.0030]` ($p_t = 1.0, p_w = 1.0$); `precision@10 Δ = -0.0020` ($p_w = 1.0$); `ild@10 Δ = +0.0238` `[+0.0104, +0.0395]` ($d_z = +0.320$, **$p_t = 0.0034$**, **$p_w = 0.0024$**).
  - `M5 -> M6_e2e` (`N=100`): `ndcg@10 Δ = +0.0056` `[-0.0029, +0.0139]` ($p_t = 0.817, p_w = 0.554$, non-significant); `ndcg@5 Δ = +0.0173` ($p_t = 0.213$, non-significant); `ild@10 Δ = -0.1968` `[-0.2188, -0.1741]` ($d_z = -1.655$, **$p_t = 1.15 \times 10^{-29}$**).
  - `M4_succ -> M6_succ` (`N=72`): `ndcg@10 Δ = -0.0023` `[-0.0089, +0.0045]` ($p = 1.0$); `ild@10 Δ = +0.0330` (**$p_t = 0.0034$**). `M5_succ -> M6_succ`: `ndcg@10 Δ = +0.0005` ($p = 1.0$); `ild@10 Δ = -0.1765` (**$p_t = 3.22 \times 10^{-18}$**).

---

## 6. Smoke Run Reference (`N = 25` Non-LLM Users)

From [`results/smoke/summary_metrics.csv`](RecommendationSystems/experiments/results/smoke/summary_metrics.csv):
- `M1`: `P@10=0.1000`, `NDCG@10=0.1177`, `ILD=0.7502`
- `M2`: `P@10=0.1000`, `NDCG@10=0.1071`, `ILD=0.7533` (`RMSE=1.0506`, `MAE=0.8421`)
- `M3`: `P@10=0.0160`, `NDCG@10=0.0168`, `ILD=0.0947`
- `M4`: `P@10=0.0920`, `NDCG@10=0.1319`, `ILD=0.4225` (`Candidate Recall@20=0.1083`)
- `M5`: `P@10=0.0920`, `NDCG@10=0.1285`, `ILD=0.5452`

---

## 7. Research Question Conclusions (Verified Results Only)

- **RQ1 (Hybrid vs. Standalone):** **Yes for accuracy, with a diversity tradeoff.** `M4: Hybrid` (`alpha=0.75`) significantly outperforms `M2: SVD` on `NDCG@10` (`+0.0080`, `p_w_holm = 0.0038`) and `MRR@10` (`+0.0201`, `p_w_holm = 0.0020`), and outperforms `M3: Content-Based` across all accuracy metrics (`p_holm < 1e-7`). However, `M4` reduces genre diversity (`ILD@10` drops from `0.7476` to `0.3987`, `p_holm < 1e-145`) relative to pure `SVD`. Post-hoc MMR (`M5`) recovers substantial diversity (`ILD@10 = 0.5221`, `d_z = +1.591`) without hurting accuracy (`NDCG@10 = 0.0535`, `p_w_holm = 0.669`).
- **RQ2 (Gemini Relevance — Negative Result):** **No improvement.** Across both legacy `C = 20` (`gemini_100`) and stratified validation-selected `C = 100` (`gemini_randomized_v2`), `M6` (`gemini-3.5-flash-lite`) shows zero statistically demonstrated accuracy advantage over `M4` or `M5` in either E2E (`NDCG@10` `0.0508` vs. `0.0524`/`0.0452` in `v2`; `0.0739` vs. `0.0775`/`0.0801` in `gemini_100`) or live-success cohorts (`0.0468` vs. `0.0491`/`0.0463` in `v2`; all Holm accuracy $p \ge 0.21$).
- **RQ3 (Gemini Diversity):** **Small gain over `M4`, strongly outperformed by MMR (`M5`).** `M6` raises `ILD@10` slightly over `M4` (`+0.0598` at `C=20`, `+0.0238` at `C=100`, `p_t_holm = 0.0034`), yet deterministic MMR (`M5`) remains much more diverse (`0.5378` vs. `0.4775` at `C=20`; `0.6262` vs. `0.4293` at `C=100`, `p_t_holm = 1.15e-29`).
- **RQ4 (Cold-Start & Adaptive Weighting):** Under `0–5` observed interactions, `M1: Popularity` dominates `M2`/`M4`/`M5` because top-10 Bayesian popular items hit `19%` of users directly while `38.2%` of users have zero positive (`>= 4`) ratings at `k_obs=1`. With validation-tuned history gating, `A3: Adaptive-Hybrid` matches `M1` exactly at `k_obs=0` (`0.0490`), catches up on `P@10`/`R@10`/`HR@10` at `k_obs=5` (`0.0410`/`0.0504`/`0.320` in `per_user_v2`, and `NDCG@10 = 0.0865` vs `M1` `0.0728` in `global_temporal`), yet retains honest negative bounds at `k_obs=1` (`M1` leads `p_w_holm=0.0134`) and non-significant `NDCG@10` separation vs. `M1` at `k_obs ∈ {3, 5}` (`p_w_holm >= 0.15`).
- **RQ5 (API Cost, Latency & Reliability):** At `C = 20` (`gemini_100`), `M6` incurred `2,741.4 ms` API latency (`~936x` slower than `M5`), `273,546` tokens (`$0.048142` legacy pre-correction / `$0.116826` Paid Tier eq. / `$0.00` Free Tier), and `14.0%` `429` fallbacks. Scaling to stratified `C = 100` (`gemini_randomized_v2`) increased latency to **`12,122.87 ms/user`** (`~2,973x` slower than `M5`'s `4.08 ms`, incl. `603.73 s` scheduler waits), consumed **`839,589` tokens** (`$0.354082` Paid Tier eq. / `$0.00` Free Tier), and increased fallbacks to **`28.0%`** (`14` transient `503`s + `14` out-of-pool/missing-ID hallucinations rejected by permutation validation). Traditional `M1..M5` execute in `0.08–4.08 ms` at `$0` external cost.

---

## 8. Saved Artifacts & Charts

Full-run non-LLM baseline artifacts (`N = 887`, preserved) under [`RecommendationSystems/experiments/results/full_non_llm/`](RecommendationSystems/experiments/results/full_non_llm/):
- [`config.json`](RecommendationSystems/experiments/results/full_non_llm/config.json)
- [`per_user_metrics.csv`](RecommendationSystems/experiments/results/full_non_llm/per_user_metrics.csv)
- [`summary_metrics.csv`](RecommendationSystems/experiments/results/full_non_llm/summary_metrics.csv)
- [`statistical_comparisons.csv`](RecommendationSystems/experiments/results/full_non_llm/statistical_comparisons.csv)
- [`confidence_intervals.json`](RecommendationSystems/experiments/results/full_non_llm/confidence_intervals.json)
- [`cold_start_results.csv`](RecommendationSystems/experiments/results/full_non_llm/cold_start_results.csv)
- [`api_telemetry.json`](RecommendationSystems/experiments/results/full_non_llm/api_telemetry.json)
- `benchmark.log` *(generated locally at runtime; excluded from git via `*.log` in `.gitignore`)*
- Charts: [`accuracy_comparison.png`](RecommendationSystems/experiments/results/full_non_llm/charts/accuracy_comparison.png), [`diversity_novelty_tradeoff.png`](RecommendationSystems/experiments/results/full_non_llm/charts/diversity_novelty_tradeoff.png), [`cold_start_curves.png`](RecommendationSystems/experiments/results/full_non_llm/charts/cold_start_curves.png), [`latency_comparison.png`](RecommendationSystems/experiments/results/full_non_llm/charts/latency_comparison.png)

Live Gemini evaluation artifacts under [`RecommendationSystems/experiments/results/gemini_smoke_5/`](RecommendationSystems/experiments/results/gemini_smoke_5/) (`N=5`) and [`RecommendationSystems/experiments/results/gemini_100/`](RecommendationSystems/experiments/results/gemini_100/) (`N=100`):
- [`gemini_per_user_responses.json`](RecommendationSystems/experiments/results/gemini_100/gemini_per_user_responses.json)
- [`gemini_subset_summary.csv`](RecommendationSystems/experiments/results/gemini_100/gemini_subset_summary.csv) & [`gemini_subset_cis.json`](RecommendationSystems/experiments/results/gemini_100/gemini_subset_cis.json)
- [`gemini_paired_comparisons.csv`](RecommendationSystems/experiments/results/gemini_100/gemini_paired_comparisons.csv)
- [`api_telemetry.json`](RecommendationSystems/experiments/results/gemini_100/api_telemetry.json) & [`summary_metrics.csv`](RecommendationSystems/experiments/results/gemini_100/summary_metrics.csv)

Frozen pool sensitivity, fixed cold-start + adaptive hybrid, and supplementary global temporal artifacts under [`results/per_user_v2/`](RecommendationSystems/experiments/results/per_user_v2/) and [`results/global_temporal/`](RecommendationSystems/experiments/results/global_temporal/):
- [`validation_pool_sensitivity.csv`](RecommendationSystems/experiments/results/per_user_v2/validation_pool_sensitivity.csv) & [`validation_pool_sensitivity.json`](RecommendationSystems/experiments/results/per_user_v2/validation_pool_sensitivity.json)
- [`cold_start_cis.json`](RecommendationSystems/experiments/results/per_user_v2/cold_start_cis.json) & [`cold_start_comparisons.csv`](RecommendationSystems/experiments/results/per_user_v2/cold_start_comparisons.csv)
- [`global_temporal/summary_metrics.csv`](RecommendationSystems/experiments/results/global_temporal/summary_metrics.csv) & [`global_temporal/cold_start_results.csv`](RecommendationSystems/experiments/results/global_temporal/cold_start_results.csv)
