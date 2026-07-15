import argparse
import csv
import os
import joblib
import numpy as np
import time
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from features import load_wav, extract_rich_features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dirs", nargs="+", required=True, help="Directories containing labels.csv and audio")
    ap.add_argument("--out_model", default="eot_model.joblib")
    args = ap.parse_args()

    cache = {}
    X, y, groups, keys = [], [], [], []
    
    print(f"Loading data from {args.data_dirs}...")
    t0 = time.time()
    
    for ddir in args.data_dirs:
        labels_csv = os.path.join(ddir, "labels.csv")
        if not os.path.exists(labels_csv):
            print(f"Skipping {ddir}, no labels.csv")
            continue
            
        rows = list(csv.DictReader(open(labels_csv)))
        for r in rows:
            path = os.path.join(ddir, r["audio_file"])
            if path not in cache:
                cache[path] = load_wav(path)
            x, sr = cache[path]
            
            # Extract features
            f = extract_rich_features(x, sr, float(r["pause_start"]))
            X.append(f)
            y.append(1 if r["label"] == "eot" else 0)
            
            # Group by turn_id across different languages if needed (usually unique anyway)
            groups.append(r["turn_id"] + "_" + os.path.basename(ddir))
            keys.append((r["turn_id"], r["pause_index"]))
            
    t1 = time.time()
    print(f"Extracted {len(X)} features in {(t1-t0):.2f} seconds.")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=int)
    groups = np.array(groups)

    print(f"Dataset shape: X={X.shape}, y={y.shape}")

    # Cross-validation
    print("Running GroupKFold Cross Validation (5 folds)...")
    gkf = GroupKFold(n_splits=5)
    
    clf = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=5,
        min_samples_leaf=5,
        l2_regularization=1.0,
        random_state=42,
        class_weight="balanced"
    )

    accuracies = []
    roc_aucs = []
    
    from sklearn.metrics import roc_auc_score
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[val_idx], y[val_idx]
        
        clf.fit(X_tr, y_tr)
        acc = clf.score(X_va, y_va)
        preds = clf.predict_proba(X_va)[:, 1]
        
        # Handle cases where fold might have only one class
        if len(np.unique(y_va)) > 1:
            auc = roc_auc_score(y_va, preds)
        else:
            auc = 0.5
            
        accuracies.append(acc)
        roc_aucs.append(auc)
        print(f"Fold {fold+1}: Acc = {acc:.3f}, AUC = {auc:.3f}")
        
    print(f"Mean CV Accuracy: {np.mean(accuracies):.3f}")
    print(f"Mean CV AUC: {np.mean(roc_aucs):.3f}")

    # Refit on all data
    print("Refitting on all data...")
    clf.fit(X, y)
    
    joblib.dump(clf, args.out_model)
    print(f"Model saved to {args.out_model}")

if __name__ == "__main__":
    main()
