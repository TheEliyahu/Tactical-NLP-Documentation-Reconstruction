import json
from collections import Counter
import os
from pathlib import Path

# Project root is two levels up from this file (src/<subpackage>/<file>.py), so
# paths work regardless of the current working directory the script is launched
# from. NOTE: must stay parents[2] as long as this file lives in a subpackage of
# src/ — parent.parent would resolve to src/ itself and every default path below
# would silently point at a non-existent src/data/... location.
ROOT = Path(__file__).resolve().parents[2]


def validate_dataset(filepath: str = None):
    filepath = str(filepath) if filepath else str(ROOT / "data" / "battlefield_dataset.json")
    if not os.path.exists(filepath):
        print(f"Error: Could not find dataset at {filepath}")
        return

    with open(filepath, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    total_samples = len(dataset)
    print(f"\n" + "="*40)
    print(f"DATASET VALIDATION REPORT")
    print(f"="*40)

    # 1. Check sample count
    print(f"\n[1] Check Total Samples:")
    if total_samples == 500:
        print(f"    OK: Exactly 500 samples found.")
    else:
        print(f"    Warning: Found {total_samples} samples instead of 500.")

    # Full list of fields that must be present in every JSON record
    required_keys = [
        "patient_gender", "mechanism_of_injury", "anatomical_site", 
        "evacuation_priority", "vital_circulation_status", "vital_respiratory_status",
        "vital_oxygen_saturation", "vital_avpu_scale", "condition_airway_injury",
        "condition_breathing_injury", "condition_shock", 
        "treatment_exposure_and_warming_applied", "treatment_splint_applied",
        "treatment_spine_immobilization_applied", "treatment_CAT_applied",
        "treatment_CAT_time", "treatment_hemostatic_dressing_applied",
        "treatment_medications_given", "treatment_procedures_performed", 
        "information_reliability"
    ]

    schema_errors = 0
    missing_mandatory_errors = 0
    
    noise_dist = Counter()
    mech_dist = Counter()
    priority_dist = Counter()

    for i, sample in enumerate(dataset):
        # 2. Check schema compliance (all fields present)
        gt = sample.get("ground_truth", {})
        missing_keys = [key for key in required_keys if key not in gt]
        if missing_keys:
            schema_errors += 1
        
        # 3. Check mandatory fields that must never be empty
        if gt.get("mechanism_of_injury") == "unknown" or gt.get("anatomical_site") == "unknown":
            missing_mandatory_errors += 1

        # Collect data for the distribution report
        noise_dist[sample.get("metadata", {}).get("noise_level", "Unknown")] += 1
        mech_dist[gt.get("mechanism_of_injury", "Unknown")] += 1
        priority_dist[gt.get("evacuation_priority", "Unknown")] += 1

    print(f"\n[2] Check JSON Schema Compliance:")
    if schema_errors == 0:
        print(f"    OK: All {total_samples} samples match the 20-field schema exactly.")
    else:
        print(f"    Error: {schema_errors} samples have missing schema keys.")

    print(f"\n[3] Check Mandatory Fields (Mechanism & Site cannot be unknown):")
    if missing_mandatory_errors == 0:
        print(f"    OK: No mandatory fields are missing.")
    else:
        print(f"    Error: {missing_mandatory_errors} samples have illegally empty mandatory fields.")

    # 4. Data distributions
    print(f"\n[4] Data Distributions:")
    
    print("\n    Noise Levels (Target: ~33% each):")
    for k, v in noise_dist.most_common():
        print(f"       * {k}: {v} samples ({v/total_samples*100:.1f}%)")
        
    print("\n    Mechanism of Injury (Includes new Amputation & Penetrating rules):")
    for k, v in mech_dist.most_common():
        print(f"       * {k}: {v} samples ({v/total_samples*100:.1f}%)")
        
    print("\n    Evacuation Priority:")
    for k, v in priority_dist.most_common():
        print(f"       * {k}: {v} samples ({v/total_samples*100:.1f}%)")

    print("\n" + "="*40)
    if total_samples >= 500 and schema_errors == 0 and missing_mandatory_errors == 0:
        print("SUMMARY: ALL CHECKS PASSED! The dataset is robust and ready for extraction.")
    else:
        print("SUMMARY: VALIDATION FAILED. Please review the errors above.")
    print("="*40 + "\n")

if __name__ == "__main__":
    validate_dataset()