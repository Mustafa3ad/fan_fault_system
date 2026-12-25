import csv
import json
import os
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import requests
from flask import Flask, jsonify, request
from scipy.stats import kurtosis, skew

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "fan_fault_model_3classes.pkl")

# استخدم DATA_DIR=/tmp في Fly.io لو مفيش Volume دائم، أو يظل BASE_DIR محلياً
DATA_DIR = os.environ.get("DATA_DIR", BASE_DIR)
os.makedirs(DATA_DIR, exist_ok=True)

LOG_CSV_PATH = os.path.join(DATA_DIR, "results_log.csv")
COLLECT_CSV_PATH = os.path.join(DATA_DIR, "collected_samples.csv")

# إعدادات ThingSpeak (اترك THINGSPEAK_WRITE_API_KEY فارغاً لتعطيل الرفع مؤقتاً)
THINGSPEAK_WRITE_API_KEY = os.environ.get("THINGSPEAK_WRITE_API_KEY", "").strip()
THINGSPEAK_URL = "https://api.thingspeak.com/update"
THINGSPEAK_MIN_INTERVAL_S = 16.0  # قناة ThingSpeak المجانية تسمح بتحديث كل ~15 ثانية
THINGSPEAK_TIMEOUT_S = float(os.environ.get("THINGSPEAK_TIMEOUT_S", "2.0"))
_last_thingspeak_push = 0.0

# مفتاح اختياري لحماية /reset على الكلاود (لو فارغ، يظل مفتوحاً للتجارب المحلية)
RESET_API_KEY = os.environ.get("RESET_API_KEY", "").strip()

# إعدادات أمان وتأكيد الأعطال قبل تفعيل الريلاي
FAULT_STATES = {"Blade-Imbalance", "Imbalance-Loose-Base"}
CONFIRM_WINDOWS = 2          # تأكيد العطل بعد نافذتين متتاليتين
MIN_CONFIDENCE = 0.80        # الحد الأدنى لنسبة الثقة (0.0 إلى 1.0)
MIN_VIBRATION_STD = 0.005    # حد أدنى للتشتت/الاهتزاز لتجنب السكون التام أو الضوضاء الخافتة
LATCH_FAULT = True           # إبقاء حالة الفصل (Trip) مثبتة بعد التأكيد وعدم إعادة التشغيل تلقائياً

# الفئات المسموحة أثناء جمع البيانات للتدريب
ALLOWED_LABELS = {"Ideal", "Blade-Imbalance", "Imbalance-Loose-Base"}

# حالة تتبع النوافذ المتتالية وحالة القفل لكل جهاز (device_id)
_device_fault_tracker = {}

# تحميل آمن للموديل حتى لا يسقط عامل Gunicorn بصمت ويسبب 502 عند الإقلاع
MODEL_LOAD_ERROR = None
bundle = None
model = None
scaler = None
le = None
feature_names = []
window_size = 200
fs = 100.0

try:
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    scaler = bundle["scaler"]
    le = bundle["label_encoder"]
    feature_names = list(bundle["feature_names"])
    window_size = int(bundle.get("window_size", 200))
    fs = float(bundle.get("fs", 100.0))
except Exception as exc:
    MODEL_LOAD_ERROR = str(exc)
    print(f"[MODEL LOAD ERROR] {MODEL_PATH}: {exc}")

STATE_CODE_MAP = {
    "Ideal": 0,
    "Blade-Imbalance": 1,
    "Imbalance-Loose-Base": 2,
}

app = Flask(__name__)


def _model_ready():
    return MODEL_LOAD_ERROR is None and model is not None and scaler is not None and le is not None


def _is_reset_authorized():
    if not RESET_API_KEY:
        return True
    provided = request.headers.get("X-API-Key", "").strip()
    return provided == RESET_API_KEY


def print_time_response(device_id, fault_label, windows_count, response_time_s):
    """تطبع زمن الاستجابة من بداية سلسلة العطل وحتى تأكيد الفصل."""
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] [TIME RESPONSE] {device_id} | "
        f"Fault: {fault_label} | Windows: {windows_count}/{CONFIRM_WINDOWS} | "
        f"Response Time: {response_time_s:.3f} s"
    )


def extract_features_1d(arr, sample_rate=100.0):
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
    return pd.DataFrame([[feats[col] for col in feature_names]], columns=feature_names)


def evaluate_relay_safety(device_id, pred_label, confidence, std_val, now_s):
    tracker = _device_fault_tracker.setdefault(
        device_id,
        {
            "last_fault": None,
            "count": 0,
            "streak_start_s": None,
            "latched": False,
            "latched_fault": None,
            "latched_response_s": None,
        },
    )

    if LATCH_FAULT and tracker["latched"]:
        fault_name = tracker["latched_fault"] or pred_label
        resp_s = tracker["latched_response_s"]
        return True, CONFIRM_WINDOWS, f"latched_fault({fault_name})", resp_s

    def _reset_streak():
        tracker["last_fault"] = None
        tracker["count"] = 0
        tracker["streak_start_s"] = None

    if pred_label not in FAULT_STATES:
        _reset_streak()
        return False, 0, "non_fault_state", None

    if std_val < MIN_VIBRATION_STD:
        _reset_streak()
        return False, 0, f"low_vibration_std({std_val:.5f}<{MIN_VIBRATION_STD})", None

    if confidence < MIN_CONFIDENCE:
        _reset_streak()
        return False, 0, f"low_confidence({confidence:.2f}<{MIN_CONFIDENCE:.2f})", None

    if tracker["last_fault"] == pred_label:
        tracker["count"] += 1
    else:
        tracker["last_fault"] = pred_label
        tracker["count"] = 1
        tracker["streak_start_s"] = now_s

    if tracker["streak_start_s"] is None:
        tracker["streak_start_s"] = now_s

    confirmed = tracker["count"] >= CONFIRM_WINDOWS
    response_time_s = None
    if confirmed:
        response_time_s = round(max(0.0, now_s - tracker["streak_start_s"]), 3)
        print_time_response(device_id, pred_label, tracker["count"], response_time_s)
        if LATCH_FAULT:
            tracker["latched"] = True
            tracker["latched_fault"] = pred_label
            tracker["latched_response_s"] = response_time_s

    reason = "confirmed_fault" if confirmed else f"pending_window({tracker['count']}/{CONFIRM_WINDOWS})"
    return confirmed, tracker["count"], reason, response_time_s


def append_collected_sample_csv(device_id, label, fs_actual, win_arr):
    file_exists = os.path.isfile(COLLECT_CSV_PATH)
    rms_val = float(np.sqrt(np.mean(win_arr ** 2)))
    std_val = float(np.std(win_arr))
    p2p_val = float(np.max(win_arr) - np.min(win_arr))

    fieldnames = [
        "timestamp",
        "device_id",
        "label",
        "label_code",
        "window_size",
        "fs_actual",
        "rms",
        "std",
        "p2p",
        "samples_json",
    ]
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device_id": device_id,
        "label": label,
        "label_code": STATE_CODE_MAP.get(label, -1),
        "window_size": int(len(win_arr)),
        "fs_actual": round(float(fs_actual), 2),
        "rms": round(rms_val, 5),
        "std": round(std_val, 5),
        "p2p": round(p2p_val, 5),
        "samples_json": json.dumps([round(float(x), 6) for x in win_arr]),
    }

    with open(COLLECT_CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def append_result_csv(row_dict):
    file_exists = os.path.isfile(LOG_CSV_PATH)
    fieldnames = [
        "timestamp",
        "device_id",
        "state",
        "state_code",
        "confidence",
        "rms",
        "std",
        "p2p",
        "dom_freq",
        "consecutive_count",
        "confirmed_fault",
        "response_time_s",
        "guard_reason",
        "thingspeak_status",
    ]
    with open(LOG_CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


def push_to_thingspeak(state_label, confidence, rms_val, dom_freq):
    global _last_thingspeak_push
    if not THINGSPEAK_WRITE_API_KEY:
        return "disabled"

    now = time.time()
    if now - _last_thingspeak_push < THINGSPEAK_MIN_INTERVAL_S:
        return "throttled"

    state_code = STATE_CODE_MAP.get(state_label, -1)
    try:
        resp = requests.post(
            THINGSPEAK_URL,
            data={
                "api_key": THINGSPEAK_WRITE_API_KEY,
                "field1": round(rms_val, 5),
                "field2": state_code,
                "field3": round(confidence * 100.0, 2),
                "field4": round(dom_freq, 2),
            },
            timeout=THINGSPEAK_TIMEOUT_S,
        )
        if resp.status_code == 200 and resp.text.strip().isdigit() and int(resp.text.strip()) > 0:
            _last_thingspeak_push = now
            return f"ok(entry={resp.text.strip()})"
        return f"failed({resp.text.strip()})"
    except Exception as exc:
        return f"error({exc})"


@app.route("/health", methods=["GET"])
def health():
    if not _model_ready():
        return jsonify({
            "status": "error",
            "model_ready": False,
            "model_load_error": MODEL_LOAD_ERROR,
            "data_dir": DATA_DIR,
        }), 503

    return jsonify({
        "status": "ok",
        "model_ready": True,
        "model_name": bundle.get("model_name", "HistGradientBoosting"),
        "classes": list(le.classes_),
        "window_size": window_size,
        "fs": fs,
        "data_dir": DATA_DIR,
        "collect_csv": COLLECT_CSV_PATH,
        "results_csv": LOG_CSV_PATH,
        "allowed_labels": sorted(ALLOWED_LABELS),
        "relay_guards": {
            "confirm_windows": CONFIRM_WINDOWS,
            "min_confidence": MIN_CONFIDENCE,
            "min_vibration_std": MIN_VIBRATION_STD,
            "latch_fault": LATCH_FAULT,
        },
        "latched_devices": {
            dev: st for dev, st in _device_fault_tracker.items() if st.get("latched")
        },
    })


@app.route("/reset", methods=["POST"])
def reset_fault():
    if not _is_reset_authorized():
        return jsonify({"error": "Unauthorized"}), 401

    payload = request.get_json(force=True, silent=True) or {}
    device_id = payload.get("device_id")
    if device_id:
        _device_fault_tracker[str(device_id)] = {
            "last_fault": None,
            "count": 0,
            "streak_start_s": None,
            "latched": False,
            "latched_fault": None,
            "latched_response_s": None,
        }
        return jsonify({"status": "reset", "device_id": str(device_id)})

    _device_fault_tracker.clear()
    return jsonify({"status": "reset_all"})


@app.route("/collect", methods=["POST"])
def collect():
    payload = request.get_json(force=True, silent=True) or {}
    samples = payload.get("samples", [])
    label = str(payload.get("label", "")).strip()
    device_id = str(payload.get("device_id", "pico_w_fan_01"))
    fs_actual = payload.get("fs_actual", fs)

    if label not in ALLOWED_LABELS:
        return jsonify({
            "error": f"Invalid or missing label '{label}'. Allowed labels: {sorted(ALLOWED_LABELS)}"
        }), 400

    if not isinstance(samples, list) or len(samples) < window_size:
        return jsonify({
            "error": f"Expected at least {window_size} samples, got {len(samples) if isinstance(samples, list) else 0}"
        }), 400

    win = np.asarray(samples[-window_size:], dtype=float)
    if not np.all(np.isfinite(win)):
        return jsonify({"error": "Samples contain NaN or Inf values"}), 400

    append_collected_sample_csv(
        device_id=device_id,
        label=label,
        fs_actual=fs_actual,
        win_arr=win,
    )

    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] COLLECTED {device_id} | label={label} "
        f"| n={len(win)} | std={np.std(win):.5f}"
    )

    return jsonify({
        "status": "saved",
        "device_id": device_id,
        "label": label,
        "samples_saved": int(len(win)),
        "file": os.path.basename(COLLECT_CSV_PATH),
    }), 201


@app.route("/predict", methods=["POST"])
def predict():
    if not _model_ready():
        return jsonify({
            "error": "Model not loaded",
            "model_load_error": MODEL_LOAD_ERROR,
        }), 503

    now_s = time.time()
    payload = request.get_json(force=True, silent=True) or {}
    samples = payload.get("samples", [])
    device_id = str(payload.get("device_id", "pico_w_1"))

    if not isinstance(samples, list) or len(samples) < window_size:
        return jsonify({
            "error": f"Expected at least {window_size} samples, got {len(samples) if isinstance(samples, list) else 0}"
        }), 400

    win = np.asarray(samples[-window_size:], dtype=float)
    if not np.all(np.isfinite(win)):
        return jsonify({"error": "Samples contain NaN or Inf values"}), 400

    X_df = extract_features_1d(win, sample_rate=fs)
    X_scaled = scaler.transform(X_df)

    pred_idx = int(model.predict(X_scaled)[0])
    pred_label = str(le.inverse_transform([pred_idx])[0])

    confidence = 1.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_scaled)[0]
        confidence = float(np.max(probs))

    rms_val = float(X_df["rms"].iloc[0])
    std_val = float(X_df["std"].iloc[0])
    p2p_val = float(X_df["p2p"].iloc[0])
    dom_freq_val = float(X_df["dom_freq"].iloc[0])

    confirmed_fault, consecutive_count, guard_reason, response_time_s = evaluate_relay_safety(
        device_id=device_id,
        pred_label=pred_label,
        confidence=confidence,
        std_val=std_val,
        now_s=now_s,
    )

    ts_status = push_to_thingspeak(pred_label, confidence, rms_val, dom_freq_val)

    append_result_csv({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device_id": device_id,
        "state": pred_label,
        "state_code": STATE_CODE_MAP.get(pred_label, -1),
        "confidence": round(confidence, 4),
        "rms": round(rms_val, 5),
        "std": round(std_val, 5),
        "p2p": round(p2p_val, 5),
        "dom_freq": round(dom_freq_val, 2),
        "consecutive_count": consecutive_count,
        "confirmed_fault": int(confirmed_fault),
        "response_time_s": response_time_s if response_time_s is not None else "",
        "guard_reason": guard_reason,
        "thingspeak_status": ts_status,
    })

    resp_str = f", resp={response_time_s:.3f}s" if response_time_s is not None else ""
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] {device_id} -> {pred_label} "
        f"(conf={confidence*100:.1f}%, std={std_val:.5f}, rms={rms_val:.4f}, "
        f"streak={consecutive_count}/{CONFIRM_WINDOWS}, trip={confirmed_fault}{resp_str}, "
        f"reason={guard_reason}, ts={ts_status})"
    )

    return jsonify({
        "state": pred_label,
        "state_code": STATE_CODE_MAP.get(pred_label, -1),
        "confidence": round(confidence, 4),
        "rms": round(rms_val, 5),
        "std": round(std_val, 5),
        "dom_freq": round(dom_freq_val, 2),
        "consecutive_count": consecutive_count,
        "confirmed_fault": confirmed_fault,
        "response_time_s": response_time_s,
        "guard_reason": guard_reason,
        "thingspeak_status": ts_status,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    print(f"Starting Fan Fault Server on port {port} | Model: {MODEL_PATH}")
    print(f"Logging predictions to: {LOG_CSV_PATH}")
    print(f"Collecting labeled windows to: {COLLECT_CSV_PATH}")
    app.run(host="0.0.0.0", port=port, debug=False)
