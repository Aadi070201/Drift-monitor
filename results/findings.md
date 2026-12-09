## Findings

- **contrast_shift**: AUROC dropped; `ks_score` caught it in 0 day(s), while the label-based AUROC monitor took 7.7 days.
- **noise**: AUROC dropped; `mean_prob` caught it in 0 day(s), while the label-based AUROC monitor took 6.6 days.
- **blur_resolution**: AUROC dropped; `mean_prob` caught it in 0 day(s), while the label-based AUROC monitor took 6.6 days.
- **compression**: AUROC dropped; `mean_prob` caught it in 0 day(s), while the label-based AUROC monitor took 7.37 days.
- **prevalence_shift**: AUROC did not drop, yet 9/10 monitors still flagged the shift; least sensitive was `auroc` (alarm rate 0.4).
- Most false-alarm-prone monitor on no-drift runs: `mean_entropy` (1/60 days).
