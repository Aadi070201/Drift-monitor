# Results (high severity, abrupt onset)

| scenario | monitor | detection_rate | mean_delay_days | miss_rate | mean_perf_drop_at_alarm |
| --- | --- | --- | --- | --- | --- |
| contrast_shift | mean_prob | 1.0 | 0.2 | 0.0 | 0.0413 |
| contrast_shift | pos_rate | 1.0 | 0.1 | 0.0 | 0.0408 |
| contrast_shift | mean_confidence | 1.0 | 4.9 | 0.0 | 0.0303 |
| contrast_shift | mean_entropy | 1.0 | 3.8 | 0.0 | 0.0335 |
| contrast_shift | ks_score | 1.0 | 0.0 | 0.0 | 0.0397 |
| contrast_shift | intensity_shift | 1.0 | 0.0 | 0.0 | 0.0397 |
| contrast_shift | sharpness | 1.0 | 0.0 | 0.0 | 0.0397 |
| contrast_shift | embedding_maha | 1.0 | 0.0 | 0.0 | 0.0397 |
| contrast_shift | auroc | 1.0 | 7.7 | 0.0 | 0.0319 |
| contrast_shift | sensitivity | 1.0 | 10.0 | 0.0 | 0.0348 |
| noise | mean_prob | 1.0 | 0.0 | 0.0 | 0.4275 |
| noise | pos_rate | 1.0 | 0.0 | 0.0 | 0.4275 |
| noise | mean_confidence | 1.0 | 0.0 | 0.0 | 0.4275 |
| noise | mean_entropy | 1.0 | 0.0 | 0.0 | 0.4275 |
| noise | ks_score | 1.0 | 0.0 | 0.0 | 0.4275 |
| noise | intensity_shift | 1.0 | 1.0 | 0.0 | 0.4213 |
| noise | sharpness | 1.0 | 0.0 | 0.0 | 0.4275 |
| noise | embedding_maha | 1.0 | 0.0 | 0.0 | 0.4275 |
| noise | auroc | 1.0 | 6.6 | 0.0 | 0.4346 |
| noise | sensitivity | 1.0 | 11.25 | 0.0 | 0.4385 |
| blur_resolution | mean_prob | 1.0 | 0.0 | 0.0 | 0.0836 |
| blur_resolution | pos_rate | 1.0 | 0.0 | 0.0 | 0.0836 |
| blur_resolution | mean_confidence | 1.0 | 0.0 | 0.0 | 0.0836 |
| blur_resolution | mean_entropy | 1.0 | 0.0 | 0.0 | 0.0836 |
| blur_resolution | ks_score | 1.0 | 0.0 | 0.0 | 0.0836 |
| blur_resolution | intensity_shift | 0.45 | 13.11 | 0.55 | 0.0792 |
| blur_resolution | sharpness | 1.0 | 0.0 | 0.0 | 0.0836 |
| blur_resolution | embedding_maha | 1.0 | 0.0 | 0.0 | 0.0836 |
| blur_resolution | auroc | 1.0 | 6.6 | 0.0 | 0.0814 |
| blur_resolution | sensitivity | 1.0 | 11.25 | 0.0 | 0.0878 |
| compression | mean_prob | 1.0 | 0.0 | 0.0 | 0.0338 |
| compression | pos_rate | 1.0 | 0.0 | 0.0 | 0.0338 |
| compression | mean_confidence | 1.0 | 8.53 | 0.0 | 0.0425 |
| compression | mean_entropy | 1.0 | 10.11 | 0.0 | 0.0462 |
| compression | ks_score | 1.0 | 0.0 | 0.0 | 0.0338 |
| compression | intensity_shift | 0.474 | 8.56 | 0.526 | 0.034 |
| compression | sharpness | 1.0 | 0.0 | 0.0 | 0.0338 |
| compression | embedding_maha | 1.0 | 0.0 | 0.0 | 0.0338 |
| compression | auroc | 1.0 | 7.37 | 0.0 | 0.0342 |
| compression | sensitivity | 1.0 | 11.16 | 0.0 | 0.0369 |
| prevalence_shift | mean_prob |  |  |  |  |
| prevalence_shift | pos_rate |  |  |  |  |
| prevalence_shift | mean_confidence |  |  |  |  |
| prevalence_shift | mean_entropy |  |  |  |  |
| prevalence_shift | ks_score |  |  |  |  |
| prevalence_shift | intensity_shift |  |  |  |  |
| prevalence_shift | sharpness |  |  |  |  |
| prevalence_shift | embedding_maha |  |  |  |  |
| prevalence_shift | auroc |  |  |  |  |
| prevalence_shift | sensitivity |  |  |  |  |


# False alarms on no-drift runs (per monitor)

| monitor | false_alarms_per_60d | cusum_h |
| --- | --- | --- |
| mean_prob | 0.9 | 3.5 |
| pos_rate | 0.95 | 3.25 |
| mean_confidence | 0.85 | 3.0 |
| mean_entropy | 1.0 | 3.0 |
| ks_score | 0.95 | 2.75 |
| intensity_shift | 0.85 | 3.25 |
| sharpness | 0.8 | 3.25 |
| embedding_maha | 0.7 | 3.0 |
| auroc | 0.95 | 3.25 |
| sensitivity | 0.95 | 3.0 |



## Findings

- **contrast_shift**: AUROC dropped; `ks_score` caught it in 0 day(s), while the label-based AUROC monitor took 7.7 days.
- **noise**: AUROC dropped; `mean_prob` caught it in 0 day(s), while the label-based AUROC monitor took 6.6 days.
- **blur_resolution**: AUROC dropped; `mean_prob` caught it in 0 day(s), while the label-based AUROC monitor took 6.6 days.
- **compression**: AUROC dropped; `mean_prob` caught it in 0 day(s), while the label-based AUROC monitor took 7.37 days.
- **prevalence_shift**: AUROC did not drop, yet 9/10 monitors still flagged the shift; least sensitive was `auroc` (alarm rate 0.4).
- Most false-alarm-prone monitor on no-drift runs: `mean_entropy` (1/60 days).
