# Bike Rental Demand Prediction

Yeh project Capital Bikeshare ke historical data se har ghante ki total rentals, yani `cnt`, predict karta hai. Main notebook [Code/ML_Project.ipynb](Code/ML_Project.ipynb) mein data inspection, preprocessing, model comparison aur final evaluation maujood hain.

## Project chalana

1. VS Code mein project ka root folder kholein.
2. Notebook open karein aur `.venv\Scripts\python.exe` wala Python 3.11.9 kernel select karein.
3. **Run All** se notebook upar se neeche chalayein. Tuning mein waqt lag sakta hai. Phases 9–14 CSV tables aur plots `Outputs` mein, aur verified pipeline aur metadata `Models` mein save karti hain.

`Code/requirements.txt` mein run ke waqt use hue package versions pinned hain. Notebook ka kernel project root ya `Code/` folder se start karein. Notebook project root khud locate karti hai, `Dataset/hour.csv` read karti hai aur `Outputs/` aur `Models/` project root mein use karti hai.

## Saved model se prediction

Project root mein PowerShell se yeh command chalayein. Yeh example sirf pehli paanch development rows par prediction karta hai.

```powershell
.\.venv\Scripts\python.exe .\Code\predict_rentals.py .\Dataset\hour.csv --rows 5
```

Apni CSV ke liye uska path dein. Script ko `season`, `yr`, `holiday`, `workingday`, `weathersit`, `temp`, `hum`, `windspeed`, `hr`, `mnth` aur `weekday` chahiye. Weather measurements dataset ki normalized units mein dein. Script time features banati hai. Joblib pipeline category encoding aur final regressor apply karti hai. `dteday` ho to output mein date bhi dikhai jati hai.

## Saved results

Tuned Gradient Boosting validation RMSE **93.31** par select hua. Is model mein 200 trees, maximum depth 5 aur learning rate 0.1 hai. Full training partition par refit ke baad 5,214 holdout observations par MAE **52.35**, RMSE **75.29**, R² **0.8833** aur MAPE **52.31%** thi. Raw predictions mein 76 values negative theen. Saved metrics aur CSV mein predictions ka original output hai.

Poora comparison [validation_model_comparison.csv](Outputs/validation_model_comparison.csv) mein aur final predictions [final_test_predictions.csv](Outputs/final_test_predictions.csv) mein hain.

## Evaluation aur viva

- **Chronological split.** Pehli 9,732 observations model training ke liye hain aur agli 2,433 validation ke liye. Final 5,214 observations holdout hain. Is order se model pehle ke data par seekhta hai aur baad ke data par check hota hai.
- **Baseline aur algorithms.** Mean Baseline training average predict karta hai. Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, SVR, aur Gradient Boosting saat ML algorithms hain.
- **Regularization.** Ridge bade coefficients par penalty lagata hai. Lasso kuch coefficients ko exact zero kar sakta hai. SVR mein `C` error ki penalty aur `epsilon` us margin ko control karta hai jahan error par penalty nahi lagti. RBF `gamma` batata hai ke aik training point ka asar kitna local hai.
- **Trees aur ensembles.** Decision Tree data ko rules se split karta hai. Random Forest kai trees ki predictions average karta hai. Gradient Boosting successive trees se pehle model ki errors kam karne ki koshish karta hai.
- **Tuning aur selection.** `TimeSeriesSplit` ke har fold mein training rows validation rows se pehle aati hain. SVR scaler fold ki training rows par fit hota hai. Final selection outer validation RMSE se hoti hai. Winner ko phir poori original training partition par refit karke holdout par evaluate kiya jata hai.
- **Metrics.** MAE average absolute error ko rentals mein dikhata hai. MSE squared errors ka average hai. RMSE uska square root hai aur badi errors ke liye zyada sensitive hai. R² batata hai ke model target ke variation ko kitna explain karta hai. MAPE percentage error hai aur chhoti actual counts usay kaafi barha sakti hain.
- **Generalization.** Kam training error aur zyada validation error overfitting ka ishara ho sakta hai. Dono errors zyada hon to underfitting ka ishara milta hai. Chronological data mein demand ke badalte patterns bhi gap barha sakte hain.
- **Interpretation.** Linear coefficients fitted associations dikhate hain. Tree importance split improvements par based hai. Permutation importance dekhti hai ke validation error aik feature shuffle karne par kitna badhta hai. Correlated features aik doosre ki importance ko affect kar sakte hain.

## Project files

| Location | Contents |
|---|---|
| `Code/` | Executed notebook, dependency versions, raw CSV prediction script |
| `Dataset/` | Original dataset aur dataset documentation |
| `Outputs/` | Validation comparisons, tuning tables, feature analysis, holdout predictions aur diagnostic plots |
| `Models/` | Fitted joblib pipeline aur JSON metadata |
| `Backups/` | Changes se pehle ki notebook snapshots |
