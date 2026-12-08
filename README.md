# Perioperative outcome prediction

Build a surgery-level table from INSPIRE and estimate postoperative risk using four predictor sets: preoperative variables, preoperative variables plus operating-room duration, preoperative variables plus intraoperative monitoring summaries, and all three combined.

Use Python 3.10 and install the dependencies with `python -m pip install -r requirements.txt`. Use LightGBM 4.6.0 when loading the study checkpoints. Training uses its OpenCL GPU learner and six CPU threads per fit. Set `device` to `cpu` in `config.json` for a CPU-only training run; fitted-model evaluation works on CPU.

## Prepare the data

Download [INSPIRE v1.3 from PhysioNet](https://physionet.org/content/inspire/1.3/) and place the operations, labs, diagnosis, ward_vitals and vitals tables together in one directory (`.csv` or `.csv.gz`).

```sh
python prepare.py --raw data/inspire --out work/inspire.csv
```

The table contains one row per operation, the patient and operation identifiers, 256 predictors, and a label and an eligibility flag for each of the five outcomes. The predictor sets are defined in `config.json`. Both postoperative ICU care and postoperative ICU stay ≥72 h use the outcome-eligible surgical population.

## Evaluate the study models

Place the model bundle obtained from the corresponding author in `models/published/`. The directory layout is `<outcome>/<predictor set>/fold_0.ckp` through `fold_4.ckp`. Each checkpoint includes its fitted preprocessing and probability calibration.

```sh
python evaluate.py --data work/inspire.csv --models models/published --out results/external
```

The study's INSPIRE external validation uses all eligible operations for each outcome. Add `--save-predictions` to save operation-level probabilities. The score is the mean of the five calibrated fold probabilities.

To reproduce the INSPIRE panel of Figure 2, run the following command with the study bundle including `physiology_only` checkpoints. It evaluates Preop (`baseline`), Intraop (`physiology_only`) and Periop (`baseline_physiology`) for each outcome. OR duration is excluded from all three models. The paired table gives Periop minus Preop, with exploratory two-sided P values unadjusted for multiple comparisons. Reference tables use aggregate results from the external validation.

```sh
python evaluate.py --figure2 --data work/inspire.csv --models models/published --out results/figure2
```

## Train and evaluate on INSPIRE

```sh
python train.py --data work/inspire.csv --out results/inspire
```

Within each outcome, 20% of eligible patients form the held-out test set. The four models share the same patients and folds. On the remaining patients, training selects LightGBM hyperparameters by mean five-fold AUROC (100 Optuna trials, seed 101) and fits beta calibration on each fold's validation predictions. Preprocessing is fitted on the training patients of each fold. The optional `--workers` argument runs independent outcomes concurrently. The fitted models and outcome-specific test patient IDs are saved in `results/inspire/models/`. Evaluating that directory again uses its saved holdout.

With three outcomes trained concurrently on GPU, the first five fits using preoperative inputs with or without operating-room duration took approximately 3–6 hours per outcome and predictor set, from the start of tuning through the fifth saved fold.

## Output

Both evaluation paths write two tables:

- `performance.csv` — eligible operations, patients and events, AUROC, trapezoidal area under the precision–recall curve, 95% intervals, calibration-in-the-large, calibration slope and expected calibration error (10 bins).
- `performance_differences.csv` — paired differences for baseline + physiology versus baseline, and integrated versus baseline + duration. The AUROC and AUPRC columns give the first model minus its comparator. Intervals use 5,000 paired patient-level bootstrap draws (seed 101). Repeated operations are sampled together. The Figure 2 option uses the same draws for its intervals and P values.

Use a new output directory for each evaluation or training run. The models trained on INSPIRE have their own held-out results.
