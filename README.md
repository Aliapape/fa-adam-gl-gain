# FA-Adam: gain analysis of truncated Grünwald–Letnikov gradients and a controlled evaluation

Code and per-run results for the manuscript *"Fractional Memory in Adam-Type Optimizers: Gain Analysis of Truncated Grünwald–Letnikov Gradients and a Controlled Evaluation of FA-Adam"* (Ali Sahib Radhi).

## Protocol (summary)
* **Data and models:** MNIST with an MLP (512-256, batch norm, dropout 0.2); CIFAR-10 and CIFAR-100 with ResNet-18 adapted to 32×32 inputs. 5,000 training images per dataset are held out for validation (fixed permutation, seed 2026).
* **Training:** batch 128, cosine schedule, float16 mixed precision; 20 epochs (MNIST) and 40 epochs (CIFAR). The reported test accuracy is that of the epoch with the best validation accuracy.
* **Optimizers (8):** FA-Adam, FA-Adam-unsigned and FA-Adam-fixed (ablations), AdaGL (published order 1.5), AdaGL-0.9, Adam, AdamW, SGD with momentum.
* **Learning-rate tuning:** CIFAR-10, seed 0, 15 epochs; grid {3e-4, 1e-3, 3e-3} for adaptive methods and {0.01, 0.03, 0.1} for SGD-M. The selected rates are used for all datasets with five seeds (0–4).
* **Supplementary runs (specified after the tuning results were known):** extended grid, Adam at the effective learning rate of FA-Adam, a 40-epoch Adam control, and re-tuned main runs for FA-Adam, FA-Adam-fixed and AdaGL-0.9. The re-tuned runs are reported separately and do not replace the main protocol.
* **Statistics:** paired differences against Adam over seeds, t-based 95% CI, paired t-test with Holm correction.

## Reproduce
The experiments were run as Kaggle notebooks (2 × NVIDIA T4). `FA_Adam_kaggle.ipynb` is the notebook used; it writes `fa_lib.py`, `run_all.py` and `analyse.py` (identical to the files here) and resumes from a previous version's output.
```bash
pip install -r requirements.txt
python smoke_test.py                                   # CPU check of the whole pipeline on random tensors (a few minutes)
python run_all.py --phase all --retuned --hours 11.3 --out fa_adam_out --data data
python analyse.py fa_adam_out
```
About 21 GPU-hours on two T4 GPUs for the full protocol (it stops starting new runs after `--hours` and resumes on the next call).

Tables and figures of the paper from the stored results (no GPU needed):
```bash
cp results/curves_mean_sd.txt .
python scripts/csv_to_json.py results/per_run_all.csv fa_adam_out
python scripts/make_results.py fa_adam_out res          # Tables 2–6; fig2_curves.png and fig3_alpha.png = Figures 3 and 4 of the paper
python scripts/make_results_supp.py fa_adam_out res     # supplementary runs (Section 6.6)
cd scripts && python table8_stats.py                    # re-tuned runs (Table 8)
python gl_gain.py; python fig2_effective_lr.py          # Figures 1 and 2
```

## Files
* `fa_lib.py` – optimizers (FA-Adam and variants, AdaGL), models, data and training loop
* `run_all.py` – experiment runner (one worker per GPU, checkpointing and resume)
* `analyse.py` – summaries and paired tests
* `smoke_test.py` – end-to-end test on random data
* `scripts/` – scripts that build the tables and figures of the paper
* `results/per_run_all.csv` – scalar results of all 163 main, tuning, extended-grid and control runs (best validation epoch, validation and test Top-1/Top-5, final test Top-1, epoch time, divergence flag)
* `results/per_run_retuned.csv` – the 45 re-tuned runs
* `results/curves_mean_sd.txt` – per-epoch mean and SD of validation Top-1 over seeds, and the epoch-mean order α of FA-Adam
* `results/tuning_val_top1.csv`, `results/table8_stats.csv` – tuning accuracies and the statistics of Table 8

Per-epoch histories of individual runs were not exported from Kaggle; the per-epoch curves are given as means and SDs over seeds.

License: MIT.
