# Bike Rental ML Project — Final Report

## Project outcome

**Tuned Gradient Boosting** won by minimum validation RMSE (**93.31178 rentals**). After refitting on the full 12,165-row original training partition, it achieved final test **MAE 52.34776**, **RMSE 75.29359** and **R² 0.88327** on 5,214 observations. The fitted encoder and regressor are saved at `D:\Bike_Rental_ML_Project\Models\bike_rental_pipeline.joblib`. [Final metrics](./final_test_metrics.csv) · [Pipeline metadata](../Models/bike_rental_model_metadata.json)

## Project phases and data

The project predicts total hourly Capital Bikeshare rentals (`cnt`) from 17,379 records. Setup, data inspection and Phase 6 EDA were followed by Phase 7 data checks, time feature engineering, leakage checks, chronological splitting, encoding and scaling. Phase 8 established the mean baseline. Phase 9 trained Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, SVR and Gradient Boosting. Phases 10–14 covered tuning, model selection, generalization and feature analysis, visualization, final testing, residual analysis and saving the pipeline. [Executed notebook](../Code/ML_Project.ipynb) · [Dataset information](../Dataset/Dataset_Information.txt)

Model development used 9,732 training and 2,433 validation rows in chronological order. Tuning used three expanding `TimeSeriesSplit` folds inside model training. SVR's scaler was fitted separately inside each fold. The final holdout was excluded from tuning and selection. The notebook contains a historical Phase 8 holdout baseline score and a separate validation baseline used in the selection table. The selected model was refit before it predicted the holdout.

## Model comparison on validation

MAE is the average absolute error. RMSE gives larger errors more weight. MAPE is sensitive to small actual counts. Gradient Boosting had the lowest RMSE and MAE. Random Forest had the lowest MAPE. [Complete validation table](./validation_model_comparison.csv) · [Initial validation metrics](./initial_validation_metrics.csv)

| Model | Version | MAE | MSE | RMSE | R² | MAPE |
|---|---|---:|---:|---:|---:|---:|
| Gradient Boosting | Tuned | 63.11 | 8,707.09 | 93.31 | 0.7825 | 58.16% |
| Random Forest | Initial | 71.73 | 11,390.65 | 106.73 | 0.7155 | 38.28% |
| Decision Tree | Initial | 73.12 | 12,351.03 | 111.14 | 0.6915 | 42.17% |
| SVR | Tuned | 79.10 | 17,407.46 | 131.94 | 0.5652 | 73.89% |
| Linear Regression | Initial | 109.37 | 23,375.27 | 152.89 | 0.4161 | 333.74% |
| Ridge Regression | Initial | 109.35 | 23,383.02 | 152.92 | 0.4159 | 333.40% |
| Lasso Regression | Initial | 109.16 | 23,498.64 | 153.29 | 0.4130 | 328.65% |
| Mean Baseline | Reference | 163.10 | 47,426.22 | 217.78 | −0.1847 | 562.25% |

### Hyperparameter tuning

| Model | Tuned CV RMSE | Initial validation RMSE | Tuned validation RMSE | Best CV parameters |
|---|---:|---:|---:|---|
| Decision Tree | 85.77 | 111.14 | 113.48 | `max_depth=12`, `min_samples_leaf=1` |
| Random Forest | 77.29 | 106.73 | 108.29 | `max_depth=12`, `max_features=1.0`, `min_samples_leaf=1` |
| SVR | 112.26 | 192.15 | 131.94 | `C=150`, `gamma=0.1`, `epsilon=1.0` |
| Gradient Boosting | 71.46 | 117.19 | 93.31 | `n_estimators=200`, `max_depth=5`, `learning_rate=0.1` |

The initial Decision Tree and Random Forest scored better than their tuned versions on the separate validation partition. Tuning improved SVR and Gradient Boosting. [Complete tuning results](./tuning_comparison.csv)

## Final test and error analysis

| Rows | MAE | MSE | RMSE | R² | MAPE |
|---:|---:|---:|---:|---:|---:|
| 5,214 | 52.34776 | 5,669.12413 | 75.29359 | 0.88327 | 52.31463% |

The holdout covers **2012-05-27 02:00 through 2012-12-31 23:00**. The mean residual (actual minus predicted) was **+22.01 rentals**, indicating average underprediction over this period. The export contains **76 negative predictions**. These raw values are included in the reported metrics. [Final metrics](./final_test_metrics.csv) · [Row-level predictions](./final_test_predictions.csv) · [Hourly errors](./final_test_errors_by_hour.csv) · [Largest errors](./final_test_largest_errors.csv)

## Feature importance and generalization

Shuffling `hour_sin` increased validation RMSE by **92.14**, followed by `hour_cos` (**89.05**), `workingday` (**35.74**), `temp` (**19.19**) and `hum` (**10.73**). The two hour features encode the same daily cycle. Their scores describe model reliance and are not additive. Lasso retained **17 of 20** nonzero coefficients and converged in **49 of 10,000** iterations. [Permutation importance](./validation_permutation_importance.csv) · [Tree importance](./tree_feature_importances.csv) · [Regression coefficients](./regression_coefficients.csv)

Decision Tree had the clearest overfitting signal with a training RMSE of **0.36**, validation RMSE of **111.14** and maximum depth **32**. Random Forest also had a wide gap (**12.76 to 106.73**). Gradient Boosting had the best validation RMSE but still showed a gap (**26.09 to 93.31**). Linear, Ridge and Lasso had higher errors on both partitions, consistent with underfitting relative to the ensembles. Differences between chronological periods can also affect these gaps. [Generalization results](./generalization_analysis.csv)

## Evaluation graphs

The following nine figures are embedded from the existing PNG files in this folder.

#### Final test scatterplot with a diagonal reference line

![Final test scatterplot with a diagonal reference line.](./final_test_actual_vs_predicted.png)

#### Final test MAE for each hour of the day

![Final test MAE for each hour of the day.](./final_test_mae_by_hour.png)

#### Histogram of holdout residuals

![Histogram of holdout residuals.](./final_test_residual_distribution.png)

#### Holdout residuals plotted against predictions

![Holdout residuals plotted against predictions.](./final_test_residuals_vs_predicted.png)

#### Training and validation RMSE by model

![Training and validation RMSE by model.](./training_vs_validation_rmse.png)

#### Gradient Boosting validation permutation importance

![Gradient Boosting validation permutation importance.](./validation_feature_importance.png)

#### Validation MAE comparison

![Validation MAE comparison.](./validation_mae.png)

#### Validation R² comparison

![Validation R² comparison.](./validation_r2.png)

#### Validation RMSE comparison used to select the winner

![Validation RMSE comparison used to select the winner.](./validation_rmse.png)

## Reproducibility and limitations

The saved metadata records Python **3.11.9** and successful pipeline reload verification. To reproduce the workflow, open `Code/ML_Project.ipynb` in VS Code, select `.venv\Scripts\python.exe` and run the notebook from top to bottom. The historical dataset loading cell uses the project's existing absolute path. The README documents the standalone raw CSV prediction command. [Run instructions](../README.md) · [Pinned requirements](../Code/requirements.txt)

The saved notebook contains a Pandas warning about rounding a datetime column for a diagnostic display. Lasso reports no convergence warning. The 76 negative raw holdout predictions are a model limitation. No required coding deliverable was missing from the inspected inventory. This report was assembled from existing saved outputs and notebook results without model execution.

## Complete deliverable inventory

The 30 files below include the four requested folders, this report, the project README and the generated dataset documentation. The source dataset is an input to the workflow.

| Filename | Full Windows path | Type | Contents |
|---|---|---|---|
| ML_Project.ipynb | `D:\Bike_Rental_ML_Project\Code\ML_Project.ipynb` | IPYNB | Executed notebook with project code and saved results, including final test metrics. |
| predict_rentals.py | `D:\Bike_Rental_ML_Project\Code\predict_rentals.py` | PY | Takes raw hourly CSV input, builds features and calls the saved pipeline. |
| requirements.txt | `D:\Bike_Rental_ML_Project\Code\requirements.txt` | TXT | Pinned versions of the Python packages used by the project. |
| FINAL_PROJECT_REPORT.md | `D:\Bike_Rental_ML_Project\Outputs\FINAL_PROJECT_REPORT.md` | MD | Consolidated results, graphs, limitations and deliverable inventory. |
| final_test_actual_vs_predicted.png | `D:\Bike_Rental_ML_Project\Outputs\final_test_actual_vs_predicted.png` | PNG | Final test scatterplot with a diagonal reference line. |
| final_test_errors_by_hour.csv | `D:\Bike_Rental_ML_Project\Outputs\final_test_errors_by_hour.csv` | CSV | Holdout observation counts, MAE and mean residual for each hour. |
| final_test_largest_errors.csv | `D:\Bike_Rental_ML_Project\Outputs\final_test_largest_errors.csv` | CSV | Ten holdout rows with the largest absolute errors. |
| final_test_mae_by_hour.png | `D:\Bike_Rental_ML_Project\Outputs\final_test_mae_by_hour.png` | PNG | Final test MAE for each hour of the day. |
| final_test_metrics.csv | `D:\Bike_Rental_ML_Project\Outputs\final_test_metrics.csv` | CSV | Official holdout summary for the selected model, including MAE, MSE, RMSE, R² and MAPE. |
| final_test_predictions.csv | `D:\Bike_Rental_ML_Project\Outputs\final_test_predictions.csv` | CSV | 5,214 holdout records with timestamps, actual values, predictions and errors. |
| final_test_residual_distribution.png | `D:\Bike_Rental_ML_Project\Outputs\final_test_residual_distribution.png` | PNG | Histogram of holdout residuals. |
| final_test_residuals_vs_predicted.png | `D:\Bike_Rental_ML_Project\Outputs\final_test_residuals_vs_predicted.png` | PNG | Holdout residuals plotted against predictions. |
| generalization_analysis.csv | `D:\Bike_Rental_ML_Project\Outputs\generalization_analysis.csv` | CSV | Training and validation errors, error gaps and model complexity. |
| initial_validation_metrics.csv | `D:\Bike_Rental_ML_Project\Outputs\initial_validation_metrics.csv` | CSV | Validation scores for all seven initial algorithms and the baseline. |
| regression_coefficients.csv | `D:\Bike_Rental_ML_Project\Outputs\regression_coefficients.csv` | CSV | Feature coefficients for Linear Regression, Ridge and Lasso. |
| training_vs_validation_rmse.png | `D:\Bike_Rental_ML_Project\Outputs\training_vs_validation_rmse.png` | PNG | Training and validation RMSE by model. |
| tree_feature_importances.csv | `D:\Bike_Rental_ML_Project\Outputs\tree_feature_importances.csv` | CSV | Split-based feature importance for Decision Tree, Random Forest and Gradient Boosting. |
| tuning_comparison.csv | `D:\Bike_Rental_ML_Project\Outputs\tuning_comparison.csv` | CSV | Initial and tuned validation metrics, CV RMSE and selected settings. |
| validation_feature_importance.png | `D:\Bike_Rental_ML_Project\Outputs\validation_feature_importance.png` | PNG | Gradient Boosting validation permutation importance. |
| validation_mae.png | `D:\Bike_Rental_ML_Project\Outputs\validation_mae.png` | PNG | Validation MAE comparison. |
| validation_model_comparison.csv | `D:\Bike_Rental_ML_Project\Outputs\validation_model_comparison.csv` | CSV | Final validation ranking for the seven algorithms and the baseline. |
| validation_permutation_importance.csv | `D:\Bike_Rental_ML_Project\Outputs\validation_permutation_importance.csv` | CSV | Change in the winner’s validation RMSE after shuffling each feature. |
| validation_r2.png | `D:\Bike_Rental_ML_Project\Outputs\validation_r2.png` | PNG | Validation R² comparison. |
| validation_rmse.png | `D:\Bike_Rental_ML_Project\Outputs\validation_rmse.png` | PNG | Validation RMSE comparison used to select the winner. |
| bike_rental_model_metadata.json | `D:\Bike_Rental_ML_Project\Models\bike_rental_model_metadata.json` | JSON | Winner, hyperparameters, input schema, library versions, validation and test metrics. |
| bike_rental_pipeline.joblib | `D:\Bike_Rental_ML_Project\Models\bike_rental_pipeline.joblib` | JOBLIB | Fitted categorical encoder and final Gradient Boosting regressor. |
| ML_Project_before_remaining_work_20261120_212206_240532.ipynb | `D:\Bike_Rental_ML_Project\Backups\ML_Project_before_remaining_work_20261120_212206_240532.ipynb` | IPYNB | Notebook snapshot after Lasso and before remaining model development. |
| ML_Project_before_Step_9_4.ipynb | `D:\Bike_Rental_ML_Project\Backups\ML_Project_before_Step_9_4.ipynb` | IPYNB | Notebook snapshot before Lasso was added. |
| README.md | `D:\Bike_Rental_ML_Project\README.md` | MD | Run instructions, saved results, raw CSV prediction example and viva notes. |
| Dataset_Information.txt | `D:\Bike_Rental_ML_Project\Dataset\Dataset_Information.txt` | TXT | Dataset source, columns, target, chronological splits and citation. |

