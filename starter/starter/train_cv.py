import argparse
import csv
import os
import joblib
import numpy as np
import time
from sklearn.ensemble import HistGradientBoostingClassifier
from features import load_wav, extract_rich_features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Directory containing labels.csv and audio")
    ap.add_argument("--out_model", default="eot_model.joblib")
    args = ap.parse_args()

    cache = {}
    X, y = [], []
    
    labels_csv = os.path.join(args.data_dir, "labels.csv")
    rows = list(csv.DictReader(open(labels_csv)))
    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        
        f = extract_rich_features(x, sr, float(r["pause_start"]))
        X.append(f)
        y.append(1 if r["label"] == "eot" else 0)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=int)

    clf = HistGradientBoostingClassifier(
        max_iter=100,
        max_depth=5,
        random_state=42,
    )
    clf.fit(X, y)
    
    joblib.dump(clf, args.out_model)
    print(f"Model saved to {args.out_model}")

if __name__ == "__main__":
    main()
