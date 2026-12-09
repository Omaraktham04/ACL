### Intent classifiers (v1)

| approach           |   labelled acc |   labelled macro-F1 |   unsure |   hold-out acc |   hold-out macro-F1 |   QA-set acc |   ms/question |
|:-------------------|---------------:|--------------------:|---------:|---------------:|--------------------:|-------------:|--------------:|
| rules              |         0.7067 |              0.7743 |   0.2133 |         0.8    |              0.86   |       0.8974 |          0.03 |
| embedding          |         0.76   |              0.8378 |   0.2    |         0.7333 |              0.7654 |       0.8462 |          3.05 |
| embedding_unmasked |         0.6533 |              0.7426 |   0.3333 |         0.5111 |              0.6016 |       0.8718 |          3.12 |
| hybrid             |         0.84   |              0.8604 |   0.0667 |         0.9111 |              0.9283 |       0.9487 |          0.66 |

### Intent classifiers (final)

| approach           |   labelled acc |   labelled macro-F1 |   unsure |   hold-out acc |   hold-out macro-F1 |   QA-set acc |   ms/question |
|:-------------------|---------------:|--------------------:|---------:|---------------:|--------------------:|-------------:|--------------:|
| rules              |         0.9867 |              0.9926 |   0.0133 |         0.9111 |              0.921  |       1      |          0.03 |
| embedding          |         0.9333 |              0.9491 |   0.04   |         0.8222 |              0.8483 |       0.7949 |          3.17 |
| embedding_unmasked |         0.64   |              0.7151 |   0.3067 |         0.4889 |              0.5756 |       0.8462 |          3.28 |
| hybrid             |         1      |              1      |   0      |         0.9556 |              0.9543 |       1      |          0.07 |

### Per-intent F1 (hybrid, labelled set)

| intent                   |   precision |   recall |   f1 |
|:-------------------------|------------:|---------:|-----:|
| driver_season_stats      |           1 |        1 |    1 |
| driver_circuit_record    |           1 |        1 |    1 |
| constructor_season_stats |           1 |        1 |    1 |
| constructor_reliability  |           1 |        1 |    1 |
| head_to_head             |           1 |        1 |    1 |
| race_result              |           1 |        1 |    1 |
| circuit_info             |           1 |        1 |    1 |
| qualifying_stats         |           1 |        1 |    1 |
| grid_gains               |           1 |        1 |    1 |
| pit_stops                |           1 |        1 |    1 |
| season_summary           |           1 |        1 |    1 |
| team_changes             |           1 |        1 |    1 |
| driver_teams             |           1 |        1 |    1 |
| podium_prediction        |           1 |        1 |    1 |
| out_of_scope             |           1 |        1 |    1 |

### System metrics (baseline)

|   items |   kind_accuracy |   intent_accuracy |   oos_refusal_rate |   false_refusals |   clarification_accuracy |   empty_result_accuracy |   answer_items |   retrieval_accuracy_on_answer_items |
|--------:|----------------:|------------------:|-------------------:|-----------------:|-------------------------:|------------------------:|---------------:|-------------------------------------:|
|      45 |               1 |                 1 |                  1 |                0 |                        1 |                       1 |             31 |                                    1 |

### LLM comparison (baseline)

| model | prompt                 |   answers |   correctness |   fully_correct |   faithfulness |   insufficient_context_refusal |   false_refusal |   prompt_echo |   api_errors |   mean_latency_s |   mean_input_tokens |   mean_output_tokens |
|:-------------------------------|----------:|--------------:|----------------:|---------------:|-------------------------------:|----------------:|--------------:|-------------:|-----------------:|--------------------:|---------------------:|
| local/qwen3-0.6b | zero-v1     |        31 |         0.916 |           0.871 |          1     |                          0.333 |           0     |         0     |            0 |             4.89 |               482.3 |                 59   |
| local/smollm2-135m | zero-v1   |        31 |         0.376 |           0.29  |          0.419 |                          0     |           0.129 |         0.097 |            0 |             2.74 |               518.8 |                168.2 |
| local/tinyllama-1.1b | zero-v1 |        31 |         0.702 |           0.613 |          0.839 |                          0.167 |           0.032 |         0.871 |            0 |            27.59 |               544.3 |                246.4 |
| local/qwen3-0.6b | few-v1      |        31 |         0.837 |           0.806 |          0.935 |                          0     |           0     |         0     |            0 |            18.89 |              1925.3 |                 59.9 |
| local/smollm2-135m | few-v1    |        31 |         0.445 |           0.355 |          0.032 |                          0     |           0     |         0.29  |            0 |             7.92 |              2097.8 |                142.1 |
| local/tinyllama-1.1b | few-v1  |        31 |         0.194 |           0.194 |          0.613 |                          0     |           0     |         0     |            3 |            32.39 |              1969.5 |                 79.7 |
| direct-reading (no LLM) | none |        31 |         1     |           1     |          1     |                        nan     |           0     |         0     |            0 |             0    |                 0   |                  0   |

### System metrics (improved)

|   items |   kind_accuracy |   intent_accuracy |   oos_refusal_rate |   false_refusals |   clarification_accuracy |   empty_result_accuracy |   answer_items |   retrieval_accuracy_on_answer_items |
|--------:|----------------:|------------------:|-------------------:|-----------------:|-------------------------:|------------------------:|---------------:|-------------------------------------:|
|      45 |               1 |                 1 |                  1 |                0 |                        1 |                       1 |             31 |                                    1 |

### LLM comparison (improved)

| model | prompt                 |   answers |   correctness |   fully_correct |   faithfulness |   insufficient_context_refusal |   false_refusal |   prompt_echo |   api_errors |   mean_latency_s |   mean_input_tokens |   mean_output_tokens |
|:-------------------------------|----------:|--------------:|----------------:|---------------:|-------------------------------:|----------------:|--------------:|-------------:|-----------------:|--------------------:|---------------------:|
| local/qwen3-0.6b | zero-v2     |        31 |         0.909 |           0.839 |          1     |                          0.333 |           0     |         0     |            0 |             5    |               555.7 |                 59.9 |
| local/smollm2-135m | zero-v2   |        31 |         0.376 |           0.323 |          0.387 |                          0.167 |           0.161 |         0.161 |            0 |             2.33 |               588.5 |                198.7 |
| local/tinyllama-1.1b | zero-v2 |        31 |         0.761 |           0.645 |          0.839 |                          0.333 |           0.065 |         0.935 |            0 |            25.92 |               617   |                249.6 |
| local/qwen3-0.6b | few-v2      |        31 |         0.952 |           0.871 |          0.968 |                          0.167 |           0     |         0     |            0 |             9.53 |              1113.3 |                 69.5 |
| local/smollm2-135m | few-v2    |        31 |         0.516 |           0.419 |          0.129 |                          0.167 |           0.065 |         0.419 |            0 |             3.74 |              1187.5 |                141.2 |
| local/tinyllama-1.1b | few-v2  |        31 |         0.547 |           0.484 |          0.258 |                          0     |           0     |         0.29  |            0 |            21.43 |              1241.7 |                122.5 |
| direct-reading (no LLM) | none |        31 |         1     |           1     |          1     |                        nan     |           0     |         0     |            0 |             0    |                 0   |                  0   |

### LLM comparison, all runs

| model                   | prompt   |   correctness |   fully correct |   faithfulness |   insufficient-context refusal |   false refusal |   prompt echo |   API errors |   latency s |   input tokens |   output tokens |
|:------------------------|:---------|--------------:|----------------:|---------------:|-------------------------------:|----------------:|--------------:|-------------:|------------:|---------------:|----------------:|
| local/qwen3-0.6b        | zero-v1  |         0.916 |           0.871 |          1     |                          0.333 |           0     |         0     |            0 |        4.89 |          482.3 |            59   |
| local/smollm2-135m      | zero-v1  |         0.376 |           0.29  |          0.419 |                          0     |           0.129 |         0.097 |            0 |        2.74 |          518.8 |           168.2 |
| local/tinyllama-1.1b    | zero-v1  |         0.702 |           0.613 |          0.839 |                          0.167 |           0.032 |         0.871 |            0 |       27.59 |          544.3 |           246.4 |
| local/qwen3-0.6b        | few-v1   |         0.837 |           0.806 |          0.935 |                          0     |           0     |         0     |            0 |       18.89 |         1925.3 |            59.9 |
| local/smollm2-135m      | few-v1   |         0.445 |           0.355 |          0.032 |                          0     |           0     |         0.29  |            0 |        7.92 |         2097.8 |           142.1 |
| local/tinyllama-1.1b    | few-v1   |         0.194 |           0.194 |          0.613 |                          0     |           0     |         0     |            3 |       32.39 |         1969.5 |            79.7 |
| direct-reading (no LLM) | none     |         1     |           1     |          1     |                        nan     |           0     |         0     |            0 |        0    |            0   |             0   |
| local/qwen3-0.6b        | zero-v2  |         0.909 |           0.839 |          1     |                          0.333 |           0     |         0     |            0 |        5    |          555.7 |            59.9 |
| local/smollm2-135m      | zero-v2  |         0.376 |           0.323 |          0.387 |                          0.167 |           0.161 |         0.161 |            0 |        2.33 |          588.5 |           198.7 |
| local/tinyllama-1.1b    | zero-v2  |         0.761 |           0.645 |          0.839 |                          0.333 |           0.065 |         0.935 |            0 |       25.92 |          617   |           249.6 |
| local/qwen3-0.6b        | few-v2   |         0.952 |           0.871 |          0.968 |                          0.167 |           0     |         0     |            0 |        9.53 |         1113.3 |            69.5 |
| local/smollm2-135m      | few-v2   |         0.516 |           0.419 |          0.129 |                          0.167 |           0.065 |         0.419 |            0 |        3.74 |         1187.5 |           141.2 |
| local/tinyllama-1.1b    | few-v2   |         0.547 |           0.484 |          0.258 |                          0     |           0     |         0.29  |            0 |       21.43 |         1241.7 |           122.5 |

### Before and after

| model                | shots   | metric                       |   first run (v1) |   improved (v2) |
|:---------------------|:--------|:-----------------------------|-----------------:|----------------:|
| local/qwen3-0.6b     | zero    | correctness                  |            0.916 |           0.909 |
| local/qwen3-0.6b     | zero    | faithfulness                 |            1     |           1     |
| local/qwen3-0.6b     | zero    | insufficient_context_refusal |            0.333 |           0.333 |
| local/qwen3-0.6b     | zero    | false_refusal                |            0     |           0     |
| local/smollm2-135m   | zero    | correctness                  |            0.376 |           0.376 |
| local/smollm2-135m   | zero    | faithfulness                 |            0.419 |           0.387 |
| local/smollm2-135m   | zero    | insufficient_context_refusal |            0     |           0.167 |
| local/smollm2-135m   | zero    | false_refusal                |            0.129 |           0.161 |
| local/tinyllama-1.1b | zero    | correctness                  |            0.702 |           0.761 |
| local/tinyllama-1.1b | zero    | faithfulness                 |            0.839 |           0.839 |
| local/tinyllama-1.1b | zero    | insufficient_context_refusal |            0.167 |           0.333 |
| local/tinyllama-1.1b | zero    | false_refusal                |            0.032 |           0.065 |
| local/qwen3-0.6b     | few     | correctness                  |            0.837 |           0.952 |
| local/qwen3-0.6b     | few     | faithfulness                 |            0.935 |           0.968 |
| local/qwen3-0.6b     | few     | insufficient_context_refusal |            0     |           0.167 |
| local/qwen3-0.6b     | few     | false_refusal                |            0     |           0     |
| local/smollm2-135m   | few     | correctness                  |            0.445 |           0.516 |
| local/smollm2-135m   | few     | faithfulness                 |            0.032 |           0.129 |
| local/smollm2-135m   | few     | insufficient_context_refusal |            0     |           0.167 |
| local/smollm2-135m   | few     | false_refusal                |            0     |           0.065 |
| local/tinyllama-1.1b | few     | correctness                  |            0.194 |           0.547 |
| local/tinyllama-1.1b | few     | faithfulness                 |            0.613 |           0.258 |
| local/tinyllama-1.1b | few     | insufficient_context_refusal |            0     |           0     |
| local/tinyllama-1.1b | few     | false_refusal                |            0     |           0     |

### Failure stages (baseline, 217 answers)

| stage                                        |   failures |   local/tinyllama-1.1b |   local/smollm2-135m |   local/qwen3-0.6b |
|:---------------------------------------------|-----------:|-----------------------:|---------------------:|-------------------:|
| degenerate output (prompt echo / repetition) |         52 |                     28 |                   24 |                  0 |
| hallucination (extra number/name)            |         40 |                     11 |                   27 |                  2 |
| model misread rows / incomplete              |         31 |                     15 |                    6 |                 10 |
| api                                          |          3 |                      3 |                    0 |                  0 |

### Failure stages (improved, 217 answers)

| stage                                        |   failures |   local/smollm2-135m |   local/tinyllama-1.1b |   local/qwen3-0.6b |
|:---------------------------------------------|-----------:|---------------------:|-----------------------:|-------------------:|
| degenerate output (prompt echo / repetition) |         65 |                   27 |                     38 |                  0 |
| hallucination (extra number/name)            |         47 |                   26 |                     20 |                  1 |
| model misread rows / incomplete              |         15 |                    6 |                      0 |                  9 |

### Explanation fidelity

| model                |   cases |   explanation_fidelity |   precision_at_5 |   recall_top3 |   causal_language_rate |   mean_latency_s |   mean_input_tokens |   mean_output_tokens |
|:---------------------|--------:|-----------------------:|-----------------:|--------------:|-----------------------:|-----------------:|--------------------:|---------------------:|
| template (no LLM)    |       7 |                  0.809 |            0.619 |         1     |                  0     |             0    |                 0   |                  0   |
| local/qwen3-0.6b     |       7 |                  0.717 |            0.624 |         0.81  |                  0     |            16.47 |              1099.7 |                201.1 |
| local/smollm2-135m   |       7 |                  0.252 |            0.314 |         0.19  |                  0.286 |             3.61 |              1147.1 |                176.4 |
| local/tinyllama-1.1b |       7 |                  0.459 |            0.395 |         0.524 |                  0.429 |            40.7  |              1201   |                338.7 |

### Explanation cases

| driver          | race                          |   P(podium) | predicted   |   actual | top SHAP inputs                                  |
|:----------------|:------------------------------|------------:|:------------|---------:|:-------------------------------------------------|
| Max Verstappen  | 2023 Belgian Grand Prix       |      0.6579 | podium      |        1 | quali_pos, quali_gap_pct, grid_pos               |
| Charles Leclerc | 2024 Abu Dhabi Grand Prix     |      0.2008 | no podium   |        3 | grid_pos, quali_pos, con_pts_share               |
| Lando Norris    | 2024 Miami Grand Prix         |      0.2574 | no podium   |        1 | quali_gap_pct, drv_podium_rate_5, drv_avg_grid_5 |
| Lewis Hamilton  | 2024 British Grand Prix       |      0.5155 | podium      |        1 | grid_pos, quali_pos, quali_gap_pct               |
| Fernando Alonso | 2023 Bahrain Grand Prix       |      0.0789 | no podium   |        3 | quali_pos, con_pts_share, drv_podium_rate_5      |
| Sergio Pérez    | 2023 Saudi Arabian Grand Prix |      0.7687 | podium      |        1 | grid_pos, quali_pos, quali_gap_pct               |
| Valtteri Bottas | 2024 Monaco Grand Prix        |      0.0034 | no podium   |       13 | grid_pos, quali_pos, quali_gap_pct               |
