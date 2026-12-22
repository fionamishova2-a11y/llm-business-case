# Thesis extension (November 2026): evaluation and robustness

Scripts added on top of the thesis code. No data, no API keys, no event sequences are in this repository
(the Brussels Airport event log is confidential; run everything inside the approved environment).

Fixed settings: frozen sample n=1000, seed 42 (`llm_sample_ids.csv`); demonstrations balanced/nested, seed 42, k=8;
temperature 0; strict JSON parsing (invalid = wrong); 2,000 bootstrap resamples; exact McNemar with Holm.
Training split = cases starting 1-15 Feb 2018 (277,763 cases, 1,197,078 events); validation 16 Feb; test 17-20 Feb.

## Layout
| Folder | File | Purpose |
|---|---|---|
| lstm | `lstm_baseline_guarded.py` | thesis LSTM with split/count guards |
| lstm | `lstm_leadtime.py` | LSTM + lead time |
| lstm | `lstm_loc.py` | LSTM + lead time + location (extension; location availability in real time is unconfirmed) |
| llm | `llm_predictor_patched.py` | LLM runner (Gemini, DeepSeek, workers, atomic cache + lock, retrieval, local statistics) |
| llm | `retrieval_demos.py` | training-only demonstration retrieval used by the runner |
| llm | `build_dfg_text.py` | global directly-follows text for the DFG prompt |
| llm | `build_local_stats.py` | transition statistics by last activity / lead bucket / location, plus last location per sample id |
| llm | `make_lookup_predictions.py` | lookup baselines (`lookup_last`, `lookup_loc`) in LLM answer format |
| llm | `make_markov_predictions.py` | majority and Markov order 1-3 baselines in LLM answer format |
| analysis | `score_ksweep.py` | choice of k on the tuning set (one-standard-error rule) |
| analysis | `score_tuning_conds.py` | compare prompt conditions on the tuning set |
| analysis | `analyze_llm_v2.py` | main tables, confirmatory McNemar + Holm (12 tests), bootstrap CIs |
| analysis | `paired_lstm_vs_llm.py` | exploratory paired tests of LSTM / Markov references against LLM conditions |
| prompts | `domain_description.txt` | Descriptive condition text (author-written, not expert-validated) |

Inject and Control rule texts are `domain_rules_time.txt` and `domain_rules_irrelevant.txt` in the repository root.

## Order of use (all paths are relative to the working directory)
1. Train the LSTMs; they write `test_predictions.csv` (sample_id, case_id, y_true_label, y_pred_label, lead_bucket, is_rare).
2. `python build_dfg_text.py --log cleaned_log.csv --out dfg_global.txt --expect-train-cases 277763 --expect-train-events 1197078`
3. k-sweep on the tuning set (Base prompt, k in 2 4 8 16 32, `--tag k<k>`), then `python score_ksweep.py --dir tuning_out --ks 2 4 8 16 32`.
4. LLM runs on the frozen sample, one process at a time (the cache is locked per backend and model):
   `python llm_predictor_patched.py --out-dir lstm_real_out --backend gemini --model <model> --demo-mode balanced --shots 8 --sample 1000 --workers 8 --tag <cond> [--inject-context --rules-file ...]`
   DeepSeek: `--backend deepseek --model deepseek-flash --deepseek-thinking off --tag ds_<cond>`.
5. `python build_local_stats.py --log log_with_dep.csv --out local_stats.json --expect-train-cases 277763 --expect-train-events 1197078 --check-test-buckets --sample-ids lstm_real_out/llm_sample_ids.csv --sample-out lstm_real_out/sample_last_location.csv`
   then `make_lookup_predictions.py` and `make_markov_predictions.py` (offline, no API calls).
6. `python analyze_llm_v2.py --dir lstm_real_out --conds base control inject descriptive dfg --pred-pattern "llm_predictions_{cond}.csv" --tag gemini --lstm2 lstm_loc_out/test_predictions.csv --lstm2-name "LSTM+lead+loc" --split-early-at 4`
   (DeepSeek: `--pred-pattern "llm_predictions_ds_{cond}.csv" --tag deepseek`).
7. `python paired_lstm_vs_llm.py ...` for the exploratory LSTM and Markov comparisons.

Confirmatory family: Inject vs Control and Inject vs Base, on all prefixes and the five lead-time buckets (12 tests per model). Everything else is exploratory.

## December update: weighted evaluation, lookup test, remaining time
No data, API keys, sample ids or predictions are in this repository; every command below runs inside the approved environment.

| Folder | File | Purpose |
|---|---|---|
| preprocessing | `preprocess_bhs.py` | builds `cleaned_log.csv` from the raw log |
| lstm | `lstm_loc_x.py` | context-aware LSTM (`--time --lead --loc --case --eng`, optional class weights) |
| lstm | `mt_lstm.py` | multi-task LSTM (next activity + remaining time) |
| llm | `lookup_sample.py` | lookup tables (last activity, +previous, +lead, +airline, +airport, ...) trained on 1-15 Feb only; asserts that the sample labels equal those in `test_predictions.csv`; writes `llm_predictions_lk_<scheme>.csv` |
| llm | `build_flight_stats.py`, `build_llm_inputs.py`, `make_flight_context.py` | airport statistics block and flight-context inputs for the LLM prompts |
| llm | `nap_error_analysis.py` | error analysis of the next-activity predictions |
| analysis | `nap_weighted.py` | population-weighted accuracy (weight N_s/n_s per stratum) with a stratified, case-clustered bootstrap and paired differences |
| analysis | `agreement_check.py` | copying check: share of LLM answers (e.g. DeepSeek with airport statistics) that equal the answer of the count-based lookup built from the same statistics, overall and for prompts without fallback; prints aggregates only |
| analysis | `chute_audit.py` | chute check (Section 6.8.1): how well the flight, airport or airline predicts the first chute of a bag, leave-one-out (the most common first chute of the other bags with the same key); prints counts and shares only, runs inside Kaggle on the raw log |
| analysis | `tie_check.py` | timestamp ties in the raw log: share of tied rows, tied groups with different activities (which pairs, in how many cases), and the order-dependent cleaning counts; prints counts and shares only |
| analysis | `swap_check.py` | counterfactual copying test: run `llm_predictor_patched.py --local-swap-top` (the two most common next activities exchange their names in the statistics block) and compare with the run on the correct block; prints aggregates only |
| remaining_time | `rt_*.py`, `test_eng_causal.py` | remaining-time task: prefix table, baselines, LSTM, LLM runner (`rt_llm.py`, incl. lead-aware demonstrations `--demo-mode last_lead --k K`), weighted scoring (`rt_weighted.py`), causality test of the engineered features |

Order of use for the weighted tables:
1. `python lookup_sample.py --log cleaned_log.csv --dir <folder with test_predictions.csv and llm_sample_ids.csv> --out-dir <same>`
2. `python nap_weighted.py ...` with `--models "Lookup=llm_predictions_lk_{c}.csv" "DeepSeek=llm_predictions_ds_{c}.csv" --conds ...` (run `python nap_weighted.py --help` for all arguments).
3. Remaining time: `python rt_demopool.py --log cleaned_log.csv --out-dir rt_out --n 30000`, then `python rt_llm.py --backend deepseek --model deepseek-flash --cond base --lead --demo-mode last_lead --k 32 --tag <tag>`, then `python rt_weighted.py --log cleaned_log.csv --out-dir rt_out --systems "name=file" ... --ref <name> --n-boot 1000 --seed 42`.

Strata for the weights: rare (True/False) x lead bucket (after_dep <= 0 h, tight (0,1], normal (1,3], early (3,6], very_early > 6 h); the population counts are computed from the test split by the scripts and cached in `rt_pop_strata.json`.
The scripts that were updated in December replace earlier copies; `lstm_loc.py` is kept for the November results.

### Correction (December): airport / airline statistics and flight context in the LLM runner
`llm/llm_predictor_patched.py` now includes `--local-mode last_airport|last_airline` (with `--local-flight`, from `build_flight_stats.py --sample-out`) and `--flight-context` (CSV from `make_flight_context.py`). Example for the airport-statistics condition:
`python llm_predictor_patched.py --out-dir nap_w_all --backend deepseek --model deepseek-flash --deepseek-thinking off --sample 1000 --demo-mode balanced --shots 8 --workers 8 --local-stats flight_stats.json --local-mode last_airport --local-flight sample_flight.csv --tag ds_airport`
(the exact file names written by `build_flight_stats.py` are printed by the script). `rules_inject.txt` is the original Inject text (6 h threshold) and `rules_inject_v2.txt` the corrected rule (4-5 h).
Note: `lstm/mt_lstm.py` in this repository contains the model/training block once; a copy of the script that was edited in the Kaggle notebook contained it twice (the notebook then trained twice and the second run overwrote the outputs). Re-run from this version for a clean result.

Copying check: `python agreement_check.py --lookup llm_predictions_lk_last_airport.csv --llm llm_predictions_ds_airport.csv --truth test_predictions.csv --prompts prompts_ds_airport.jsonl`. `rules_control.txt` holds the irrelevant statements of the Control condition (reconstructed from the prompt difference between Control and Inject).
