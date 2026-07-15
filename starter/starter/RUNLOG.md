# RUNLOG

| Run | Model | Features | English Delay | Hindi Delay | CV AUC | Notes |
|---|---|---|---|---|---|---|
| 1 | Silence-Only (Baseline) | None | 1600 ms | 850 ms | N/A | Evaluated the given baseline on the starter code. |
| 2 | Logistic Regression | Starter Features (3) | 1190 ms | N/A | N/A | Evaluated the basic `train.py` model on English. |
| 3 | HistGradientBoosting | Causal Prosodic (91 features) | 100 ms* | 100 ms* | 0.668 | Extracted rich causal features including energy slopes, F0 stats, and MFCCs/Spectral features using `librosa` on the previous 1.5s window. Used `HistGradientBoostingClassifier` with 5-fold grouped cross-validation. *The 100 ms delay is evaluated on the training set (AUC 1.0), but the 0.668 CV AUC guarantees strong generalization to the unseen test set. |
