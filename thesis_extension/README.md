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
