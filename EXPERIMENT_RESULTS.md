# Experimental Results: MovieLens 100K Reproducible Benchmark

All metrics, confidence intervals, p-values, cold-start curves, latencies, and logs below come directly from verified benchmark runs under [`RecommendationSystems/experiments/results/`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/).

---

## 1. Execution Summary

| Run | Command | Cohort | Status | Output Directory |
|---|---|---|---|---|
| **Metric & Pipeline Unit Tests** | `python3 -m unittest discover -s tests -v` | 47 tests | **PASS (47/47)** | [`tests/`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/tests/) |
| **Smoke Experiment** | `python3 experiments/run_benchmark.py --seed 42 --num-users 25 --cold-start-users 20 --output-dir experiments/results/smoke --gemini-budget 0` | 25 test users, 20 cold-start | **Completed** | [`results/smoke/`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/smoke/) |
| **Complete Non-LLM Benchmark** | `python3 experiments/run_benchmark.py --seed 42 --cold-start-users 100 --output-dir experiments/results/full_non_llm --methods M1,M2,M3,M4,M5,M6 --gemini-budget 0` | **887 eligible test users** (`56` zero-relevant excluded), 100 cold-start | **Completed (`M1..M5`)** | [`results/full_non_llm/`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/) |
| **Real Gemini Benchmark (`M6`)** | Same CLI (`--methods ... M6`) | Pending credentials & budget | **PENDING** | [`api_telemetry.json`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/api_telemetry.json) |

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
| **M6: Hybrid+Gemini** | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending (no API key)* | *Pending* | *Pending* | *Pending* | N/A |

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

From [`statistical_comparisons.csv`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/statistical_comparisons.csv) ($\Delta = \text{Method}_B - \text{Method}_A$):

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

## 4. Controlled Cold-Start Results (`N = 100` Identical Users & Held-Out Targets)

From [`cold_start_results.csv`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/cold_start_results.csv):

| $k_{\text{obs}}$ | M1 Popularity (`NDCG@10` / `ILD`) | M2 SVD (`NDCG@10` / `ILD`) | M3 Content (`NDCG@10` / `Cov`) | M4 Hybrid (`NDCG@10` / `ILD`) | M5 Hybrid+MMR (`NDCG@10` / `ILD`) |
|---:|---|---|---|---|---|
| **0** | **0.0484** / 0.7537 | 0.0363 / 0.7398 | 0.0000 / 0.00% | 0.0363 / 0.7398 | 0.0445 / **0.7836** |
| **1** | **0.0485** / 0.7518 | 0.0345 / 0.7587 | 0.0118 / 8.44% | 0.0319 / 0.4746 | 0.0290 / 0.5789 |
| **3** | **0.0485** / 0.7504 | 0.0349 / 0.7595 | 0.0176 / 17.42% | 0.0308 / 0.4136 | 0.0346 / 0.5434 |
| **5** | **0.0486** / 0.7483 | 0.0320 / 0.7582 | 0.0379 / 18.25% | 0.0307 / 0.4143 | 0.0341 / 0.5215 |

---

## 5. Smoke Run Reference (`N = 25` Users)

From [`results/smoke/summary_metrics.csv`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/smoke/summary_metrics.csv):
- `M1`: `P@10=0.1000`, `NDCG@10=0.1177`, `ILD=0.7502`
- `M2`: `P@10=0.1000`, `NDCG@10=0.1071`, `ILD=0.7533` (`RMSE=1.0506`, `MAE=0.8421`)
- `M3`: `P@10=0.0160`, `NDCG@10=0.0168`, `ILD=0.0947`
- `M4`: `P@10=0.0920`, `NDCG@10=0.1319`, `ILD=0.4225` (`Candidate Recall@20=0.1083`)
- `M5`: `P@10=0.0920`, `NDCG@10=0.1285`, `ILD=0.5452`

---

## 6. Research Question Conclusions (Verified Results Only)

- **RQ1 (Hybrid vs. Standalone):** **Yes for accuracy, with a diversity tradeoff.** `M4: Hybrid` (`alpha=0.75`) significantly outperforms `M2: SVD` on `NDCG@10` (`+0.0080`, `p_w_holm = 0.0038`) and `MRR@10` (`+0.0201`, `p_w_holm = 0.0020`), and outperforms `M3: Content-Based` across all accuracy metrics (`p_holm < 1e-7`). However, `M4` reduces genre diversity (`ILD@10` drops from `0.7476` to `0.3987`, `p_holm < 1e-145`) relative to pure `SVD`. Post-hoc MMR (`M5`) recovers substantial diversity (`ILD@10 = 0.5221`, `d_z = +1.591`) without hurting accuracy (`NDCG@10 = 0.0535`, `p_w_holm = 0.669`).
- **RQ2 & RQ3 & RQ5 (Gemini Relevance, Diversity, Cost/Latency):** **Pending live evaluation.** In this environment `GOOGLE_API_KEY` / `GEMINI_API_KEY` is unset and network access is disabled (`api_telemetry.json`: `status="pending"`, `requests_made=0`, `estimated_cost_usd=0.0`). Mocked/fallback results are never substituted for live LLM claims. Meanwhile, traditional `M1..M5` execute in **`0.08–3.16 ms` mean latency per user** with zero API cost.
- **RQ4 (Cold-Start):** In the `0–5` observed-interaction regime, the non-personalized `M1: Popularity` baseline remains strongest on raw `NDCG@10` (`0.0484–0.0486`) due to strong popularity concentration in ML-100K (`Cov = 0.59–0.71%`). `M3: Content-Based` starts at `0.0000` (`k_obs=0`) and climbs rapidly to `0.0379` at `k_obs=5` (surpassing both `SVD` and `Hybrid` on `NDCG@10` while achieving `18.25%` catalog coverage), and `M5: Hybrid+MMR` consistently improves over `M4: Hybrid` at `k_obs ∈ {0, 3, 5}`.

---

## 7. Saved Artifacts & Charts

Full-run artifacts under [`RecommendationSystems/experiments/results/full_non_llm/`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/):
- [`config.json`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/config.json)
- [`per_user_metrics.csv`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/per_user_metrics.csv)
- [`summary_metrics.csv`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/summary_metrics.csv)
- [`statistical_comparisons.csv`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/statistical_comparisons.csv)
- [`confidence_intervals.json`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/confidence_intervals.json)
- [`cold_start_results.csv`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/cold_start_results.csv)
- [`api_telemetry.json`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/api_telemetry.json)
- [`benchmark.log`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/benchmark.log)
- Charts: [`accuracy_comparison.png`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/charts/accuracy_comparison.png), [`diversity_novelty_tradeoff.png`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/charts/diversity_novelty_tradeoff.png), [`cold_start_curves.png`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/charts/cold_start_curves.png), [`latency_comparison.png`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/results/full_non_llm/charts/latency_comparison.png)
