import argparse
import csv
import os
import joblib
import numpy as np
from features import load_wav, extract_rich_features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Directory containing labels.csv and audio")
    ap.add_argument("--out", default="predictions.csv", help="Output predictions file")
    ap.add_argument("--model", default="eot_model.joblib", help="Path to the saved model")
    args = ap.parse_args()

    clf = joblib.load(args.model)
    labels_csv = os.path.join(args.data_dir, "labels.csv")
    rows = list(csv.DictReader(open(labels_csv)))
    cache = {}
    X = []
    keys = []

    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        X.append(extract_rich_features(x, sr, float(r["pause_start"])))
        keys.append((r["turn_id"], r["pause_index"]))

    X = np.array(X, dtype=np.float32)
    p = clf.predict_proba(X)[:, 1]

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])

if __name__ == "__main__":
    main()
