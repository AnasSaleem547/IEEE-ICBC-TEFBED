# Bitcoin wallet features and licit/illicit predictions (Elliptic++ wallets)

This release has five parts. Values are in **BTC** (not satoshis). All features are cumulative to **block 963000**. Labels come from the Elliptic++ wallet set: `illicit`, `licit`, and `unknown` (= not labelled; the true class is not known).

| Folder | What it is |
|---|---|
| `01_all_wallets_features/` | Main address list: all 819,644 wallets with all 130 computed features and the original label |
| `02_binary_classification_wallets/` | The 264,029 labelled (licit/illicit) wallets used in the binary experiments, with features |
| `03_unknown_wallet_predictions/` | Predicted labels for the 557,588 unknown wallets (address, previous label, predicted label) |
| `04_experiment_notebook/` | One Jupyter notebook that runs the LightGBM experiment end to end |
| `05_model/` | The final trained LightGBM model (10 features): `lightgbm_10feature_final.txt` (native LightGBM format, load with `lightgbm.Booster(model_file=...)`) and `lightgbm_10feature_final.joblib` (load with `joblib.load`; needs a matching Python and lightgbm version, only open files you trust) |

Large tables are split into `*_partNNofMM.csv` files of under 90 MB each so they fit GitHub's file size limit (every part has the header). Read them all and concatenate:

```python
import pandas as pd, glob
df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob('01_all_wallets_features/*.csv'))], ignore_index=True)
```

## 01_all_wallets_features
One row per wallet (819,644 rows: 14,240 illicit, 249,789 licit, 555,615 unknown).

- `address`: Bitcoin address.
- `class`: original label (`illicit`, `licit`, `unknown`).
- `address_script_type`: `pubkeyhash` or `scripthash`.
- `first_tx_time`, `last_tx_time`: first and last transaction time (UTC).
- 130 numeric features: `spend_tx_*` (transactions the wallet spends in), `receive_tx_*` (transactions that pay it), `unique_tx_*` (all its distinct transactions), balances and per-day rates. Amounts are in BTC.
- Empty cells are structural missing values: the feature is undefined for that wallet (for example, no spending transaction, so no spend statistics). They are real `NaN`, not zero. Tree models can use them as they are.

## 02_binary_classification_wallets
The 264,029 labelled wallets (249,789 licit, 14,240 illicit) used in the licit-vs-illicit experiments, with the same columns as file 01. The grouped 70/15/15 train/validation/locked-test split (224,425 train+val and 39,604 test wallets) and the 5 cross-validation folds are not stored in the file: the notebook in `04_experiment_notebook` rebuilds them from fixed seeds.

## 03_unknown_wallet_predictions
`unknown_wallet_predictions.csv`, one row per unknown wallet.

- `address`
- `previous_label`: always `unknown`.
- `predicted_label`: `illicit` or `licit`, **predicted** by the final model (score at least 0.6797, the F1-optimal threshold from cross-validation). Blank for the 1,973 wallets that have no prediction.
- `not_predicted_reason`: filled only when `predicted_label` is blank (more than 5000 transactions, empty features, or invalid address).

These are model predictions. They are **not ground truth**: nobody knows the true class of these wallets. Use them as a screening ranking. Unknown wallets behave differently from labelled ones, so the model extrapolates there.

## 04_experiment_notebook
`lightgbm_end_to_end.ipynb` runs the headline experiment from these files: grouped split (rebuilt from fixed seeds), permutation-based feature selection down to 10 features, nested cross-validation, locked-test evaluation, and the unknown-wallet prediction (checked against file 03). Needs numpy, pandas, scikit-learn, lightgbm, xgboost, matplotlib. Run it from inside its folder. Set the environment variable `QUICK=1` for a short run.

## Model
LightGBM on 10 features chosen by permutation-based recursive feature elimination (trained on train+val only):
`spend_tx_avg_recipient_count`, `spend_tx_avg_input_address_count`, `spend_tx_max_input_address_count`, `spend_tx_avg_external_btc`, `spend_tx_total_gross_input_btc`, `spend_tx_total_fee_btc`, `receive_tx_total_gross_input_btc`, `receive_tx_total_fee_btc`, `unique_tx_avg_recipient_count`, `unique_tx_avg_gap_seconds`.

## Limitations
Features run to 2026 while labels are about 2019, wallets with more than 5000 transactions are not included, and labels and predictions describe addresses, not verified owners.
