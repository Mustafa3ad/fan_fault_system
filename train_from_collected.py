import json
import os
import shutil
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COLLECT_CSV_PATH = os.path.join(BASE_DIR, "collected_samples.csv")
MODEL_PATH = os.path.join(BASE_DIR, "fan_fault_model_3classes.pkl")
BACKUP_PATH = os.path.join(BASE_DIR, "fan_fault_model_3classes.bak.pkl")

ALLOWED_LABELS = ("Ideal", "Blade-Imbalance", "Imbalance-Loose-Base")
MAX_PER_CLASS = 50  # أخذ أول 50 نافذة صالحة كحد أقصى لكل فئة

DEFAULT_FEATURE_NAMES = [
    "mean",
    "std",
    "rms",
    "rms_ac",
    "p2p",
    "peak",
    "crest",
    "kurtosis",
    "skew",
    "iqr",
    "dom_freq",
    "dom_power_ratio",
    "spectral_centroid",
    "spectral_entropy",
    "total_power",
]


def load_model_config():
    if os.path.isfile(MODEL_PATH):
        try:
            bundle = joblib.load(MODEL_PATH)
            feature_names = list(bundle.get("feature_names", DEFAULT_FEATURE_NAMES))
            window_size = int(bundle.get("window_size", 200))
            fs = float(bundle.get("fs", 100.0))
            return feature_names, window_size, fs
        except Exception:
            pass
    return list(DEFAULT_FEATURE_NAMES), 200, 100.0


def extract_features_1d(arr, sample_rate, feature_names):
    arr = np.asarray(arr, dtype=float)
    centered = arr - np.mean(arr)
    rms = float(np.sqrt(np.mean(arr ** 2)))
    rms_ac = float(np.sqrt(np.mean(centered ** 2)))
    std = float(np.std(arr))
    p2p = float(np.max(arr) - np.min(arr))
    peak = float(np.max(np.abs(arr)))
    crest = float(peak / (rms + 1e-8))
    kurt = float(kurtosis(arr)) if std > 1e-9 else 0.0
    skw = float(skew(arr)) if std > 1e-9 else 0.0
    q25, q75 = np.percentile(arr, [25, 75])
    iqr = float(q75 - q25)

    fft_vals = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(len(centered), d=1.0 / sample_rate)
    fft_power = fft_vals ** 2
    total_power = float(np.sum(fft_power) + 1e-12)

    dom_idx = int(np.argmax(fft_power))
    dom_freq = float(freqs[dom_idx])
    dom_power_ratio = float(fft_power[dom_idx] / total_power)
    spectral_centroid = float(np.sum(freqs * fft_power) / total_power)

    p_norm = fft_power / total_power
    spectral_entropy = float(-np.sum(p_norm * np.log(p_norm + 1e-12)))

    feats = {
        "mean": float(np.mean(arr)),
        "std": std,
        "rms": rms,
        "rms_ac": rms_ac,
        "p2p": p2p,
        "peak": peak,
        "crest": crest,
        "kurtosis": kurt,
        "skew": skw,
        "iqr": iqr,
        "dom_freq": dom_freq,
        "dom_power_ratio": dom_power_ratio,
        "spectral_centroid": spectral_centroid,
        "spectral_entropy": spectral_entropy,
        "total_power": float(np.log1p(total_power)),
    }
    return [feats[col] for col in feature_names]


def main():
    if not os.path.isfile(COLLECT_CSV_PATH):
        raise FileNotFoundError(f"لم يتم العثور على الملف: {COLLECT_CSV_PATH}")

    feature_names, window_size, fs_default = load_model_config()
    df = pd.read_csv(COLLECT_CSV_PATH)

    if "label" not in df.columns or "samples_json" not in df.columns:
        raise ValueError("ملف collected_samples.csv ينقصه عمود label أو samples_json")

    valid_rows = []
    skipped_labels = set()
    for _, row in df.iterrows():
        label = str(row["label"]).strip()
        if not label or label.lower() == "nan":
            continue
        if label not in ALLOWED_LABELS:
            skipped_labels.add(label)
            continue
        try:
            arr = np.asarray(json.loads(row["samples_json"]), dtype=float)
        except Exception:
            continue
        if len(arr) < window_size or not np.all(np.isfinite(arr)):
            continue
        arr = arr[-window_size:]
        sample_rate = (
            float(row["fs_actual"])
            if "fs_actual" in row and pd.notna(row["fs_actual"]) and float(row["fs_actual"]) > 1
            else fs_default
        )
        valid_rows.append((label, arr, sample_rate))

    if skipped_labels:
        print("تنبيه: تم تجاهل فئات غير مدرجة في ALLOWED_LABELS:", sorted(skipped_labels))

    if not valid_rows:
        raise RuntimeError("لا توجد نوافذ صالحة للفئات المحددة في collected_samples.csv")

    # أخذ أول MAX_PER_CLASS نافذة صالحة فقط لكل فئة حسب ترتيب التسجيل
    selected_rows = []
    class_counts = {}
    for label, arr, sample_rate in valid_rows:
        current_count = class_counts.get(label, 0)
        if current_count < MAX_PER_CLASS:
            selected_rows.append((label, arr, sample_rate))
            class_counts[label] = current_count + 1

    print("عدد النوافذ المختارة (بحد أقصى 50 لكل فئة):", class_counts)

    if len(class_counts) < 2:
        raise RuntimeError("تحتاج على الأقل إلى فئتين مختلفتين لتدريب الموديل.")

    X_list = []
    y_labels = []
    for label, arr, sample_rate in selected_rows:
        X_list.append(extract_features_1d(arr, sample_rate, feature_names))
        y_labels.append(label)

    X = np.asarray(X_list, dtype=float)
    le = LabelEncoder()
    y = le.fit_transform(y_labels)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.06,
        max_depth=5,
        min_samples_leaf=5,
        random_state=42,
    )

    min_class_count = min(np.bincount(y))
    n_splits = min(5, min_class_count)
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring="accuracy")
        print(
            f"Cross-Validation ({n_splits}-fold) Accuracy: "
            f"{cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)"
        )

    if min_class_count >= 5:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.25, stratify=y, random_state=42
        )
        eval_model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.06,
            max_depth=5,
            min_samples_leaf=5,
            random_state=42,
        )
        eval_model.fit(X_train, y_train)
        y_pred = eval_model.predict(X_test)
        print(f"Hold-out Test Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print(
            classification_report(
                y_test, y_pred, target_names=le.classes_, zero_division=0
            )
        )

    # تدريب الموديل النهائي على النوافذ المختارة (بحد أقصى 50 لكل فئة)
    model.fit(X_scaled, y)

    if os.path.isfile(MODEL_PATH):
        shutil.copy2(MODEL_PATH, BACKUP_PATH)
        print(f"تم حفظ نسخة احتياطية من الموديل القديم في: {BACKUP_PATH}")

    bundle = {
        "model": model,
        "scaler": scaler,
        "label_encoder": le,
        "feature_names": feature_names,
        "window_size": window_size,
        "fs": fs_default,
        "model_name": "HistGradientBoosting_LocalCalibrated",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "samples_per_class_used": class_counts,
        "allowed_labels": list(ALLOWED_LABELS),
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"تم حفظ الموديل الجديد بنجاح في: {MODEL_PATH}")
    print("الفئات المحفوظة في LabelEncoder:", list(le.classes_))


if __name__ == "__main__":
    main()