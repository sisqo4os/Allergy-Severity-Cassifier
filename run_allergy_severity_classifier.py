#!/usr/bin/env python3
# =========================================================
# Model   18: Allergy Severity Classifier
# Domain : Health & Medicine
# File   : allergy_severity_classifier.onnx
# Output : allergy_severity_score
# =========================================================
# Classifies allergic reaction severity from symptom spread and respiratory involvement.
#
# Input features (shape [1, 5]):
#   [0] skin_extent                    — Body surface area affected 0–1
#   [1] breathing_distress             — Respiratory difficulty 0–1
#   [2] bp_drop                        — Systolic BP drop / 50mmHg
#   [3] swelling_face                  — Facial / throat swelling 0 or 1
#   [4] onset_speed                    — Speed of onset — fast=1 slow=0
#
# Score < 0.5 → MILD REACTION ✅
# Score ≥ 0.5 → SEVERE / ANAPHYLAXIS ⚠️
#
# Run : py run_allergy_severity_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "allergy_severity_classifier.onnx")

print(f"\nLoading allergy_severity_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "SEVERE / ANAPHYLAXIS ⚠️" if score >= 0.5 else "MILD REACTION ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Allergy Severity Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Mild skin rash", "values": [0.2, 0.0, 0.0, 0.0, 0.3], "expected": "MILD"},
    {"label": "Anaphylaxis", "values": [0.8, 0.9, 0.8, 1.0, 1.0], "expected": "SEVERE"},
    {"label": "Moderate hives", "values": [0.4, 0.2, 0.0, 0.0, 0.5], "expected": "MILD"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: skin_extent, breathing_distress, bp_drop, swelling_face, onset_speed\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
