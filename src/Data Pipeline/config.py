"""
Configuration file for the Battlefield Medical NLP Robustness Evaluation Project.
This module defines the communication logic, noise simulation parameters, 
dataset schema, data distributions, and rules for the extraction system.
"""

from enum import Enum

# ==========================================
# SYSTEM ENUMERATIONS
# ==========================================

class SpeakerRole(Enum):
    MEDIC = "Medic"
    COMMANDER = "Commander"
    EVAC_TEAM = "Evacuation Team"

class ReportType(Enum):
    PATIENT_STATUS = "Initial Patient Status (Vitals & Injuries)"
    TREATMENT_UPDATE = "Treatment Administered Update"
    EVACUATION_UPDATE = "Evacuation & Logistics Update (ETA, Priority)"
    INFO_REQUEST = "Request for Clarification / Missing Information"
    INFO_CORRECTION = "Correction of Previously Stated Information"

class NoiseLevel(Enum):
    CLEAN = "Clean/Structured Dialogue"
    MEDIUM = "Interrupted speech with minor ASR phonetic errors"
    HIGH = "Extreme chaos, conflicting statements, severe ASR corruption"

# ==========================================
# COMMUNICATION FLOW & LOGIC
# ==========================================

COMMUNICATION_FLOW_RULES = {
    "CONVERSATION_STARTER": {
        "MEDIC_INITIATED_PROBABILITY": 0.70,
        "COMMANDER_INITIATED_PROBABILITY": 0.30
    },
    "ROLE_PRIVILEGES": {
        SpeakerRole.MEDIC.value: ["anatomical_site", "vital_circulation_status", "treatment_medications_given", "treatment_procedures_performed"],
        SpeakerRole.COMMANDER.value: ["evacuation_priority"],
        SpeakerRole.EVAC_TEAM.value: ["evacuation_priority"]
    },
    "DYNAMICS": {
        "ALLOW_GRADUAL_DISCOVERY": True,
        "ALLOW_CORRECTIONS": True,
        "ALLOW_UNRESOLVED_INFO": True
    },
    "CONSTRAINTS": {
        "SINGLE_PATIENT_ONLY": True,
        "MANDATORY_FIELDS": ["mechanism_of_injury", "anatomical_site", "vital_circulation_status"]
    }
}

# ==========================================
# NOISE GENERATION RULES
# ==========================================

NOISE_RULES = {
    "NOISE_CATEGORIES": [
        "ASR_ERRORS",          
        "INTERRUPTED_SPEECH",  
        "CROSS_TALK",          
        "JARGON_ABBREVIATIONS",
        "STRESS_MARKERS"       
    ],
    "ALLOWED_CONTRADICTIONS": [
        "VITALS_SHIFT",        
        "INJURY_CORRECTION",   
        "TREATMENT_CORRECTION" 
    ],
    "PERMITTED_MISSING_INFO": [
        "vital_oxygen_saturation",
        "treatment_CAT_time"
    ],
    "SEVERITY_MAPPING": {
        NoiseLevel.CLEAN.value: {
            "interruptions": 0, "asr_errors": 0, "contradictions": 0, "jargon_level": "none"
        },
        NoiseLevel.MEDIUM.value: {
            "interruptions": 1, "asr_errors": 1, "contradictions": 1, "jargon_level": "moderate"
        },
        NoiseLevel.HIGH.value: {
            "interruptions": 3, "asr_errors": 4, "contradictions": 2, "jargon_level": "heavy"
        }
    }
}

# ==========================================
# DATASET SCHEMA & MAPPING (Aligned with JSON_Flat.json)
# ==========================================

DATASET_ROW_SCHEMA = {
    "metadata": {
        "example_id": "string (UUID)",
        "noise_level": "string (CLEAN / MEDIUM / HIGH)",
        "starter_role": "string (Medic / Commander)"
    },
    "ground_truth": {
        "patient_gender": "string (male / female / unknown)",
        "mechanism_of_injury": "string (gunshot / shrapnel / blast / burn / blunt_trauma / unknown)",
        "anatomical_site": "string (head / neck / chest / abdomen / right_arm / left_arm / right_leg / left_leg / back / pelvis / multiple / unknown)",
        "evacuation_priority": "string (routine / urgent / immediate / unknown)",
        "vital_circulation_status": "string (stable / weak_pulse / absent_pulse / unknown)",
        "vital_respiratory_status": "string (normal / labored / absent / unknown)",
        "vital_oxygen_saturation": "string (integer value as string / unknown)",
        "vital_avpu_scale": "string (A / V / P / U / unknown)",
        "condition_airway_injury": "string (yes / no / unknown)",
        "condition_breathing_injury": "string (yes / no / unknown)",
        "condition_shock": "string (yes / no / unknown)",
        "treatment_exposure_and_warming_applied": "string (yes / no / unknown)",
        "treatment_splint_applied": "string (yes / no / unknown)",
        "treatment_spine_immobilization_applied": "string (yes / no / unknown)",
        "treatment_CAT_applied": "string (yes / no / unknown)",
        "treatment_CAT_time": "string (HH:MM / unknown)",
        "treatment_hemostatic_dressing_applied": "string (yes / no / unknown)",
        "treatment_medications_given": "array of strings (TXA / blood_bag / saline / morphine / hartmann_solution / ketamine / acamol / actiq / Metronidazole / Ceftriaxone / adrenaline / plasma / unknown)",
        "treatment_procedures_performed": "array of strings (airway / intubation / coniotomy / oxygen / needle / chest_tube / unknown)",
        "information_reliability": "string (confirmed / uncertain / conflicting / unknown)"
    },
    "transcript": {
        "type": "string",
        "description": "The textual dialogue containing overlapping speech, ASR errors, and jargon."
    },
    "target_output": {
        "type": "dict",
        "description": "The JSON extracted by the model. Must match the exact flat structure of ground_truth above."
    }
}

DATA_MAPPING_RULES = {
    "COVERAGE_RULES": {
        "MUST_APPEAR_IN_GT_AND_TRANSCRIPT": [
            "mechanism_of_injury", 
            "anatomical_site", 
            "vital_circulation_status"
        ]
    },
    "MISSING_INFO_HANDLING": {
        "DEFAULT_VALUES": {
            "STRING_FIELDS": "unknown",
            "ARRAY_FIELDS": ["unknown"]
        }
    },
    "GROUND_TRUTH_RELATIONSHIP": {
        "REPRESENTS_FINAL_STATE": True,
        "ALLOW_TEMPORAL_CONTRADICTIONS_IN_TEXT": True 
    },
    "TARGET_OUTPUT_RELATIONSHIP": {
        "REQUIRE_FULL_SCHEMA": True, 
        "UNRESOLVED_INFO_STRATEGY": "Populate best guess and set information_reliability to 'uncertain'"
    }
}

# ==========================================
# GENERATION DISTRIBUTIONS & STATS
# ==========================================

DATASET_DISTRIBUTIONS = {
    "NOISE_LEVELS": {"CLEAN": 0.20, "MEDIUM": 0.40, "HIGH": 0.40},
    "INJURY_TYPES": {
        "shrapnel": 0.40, 
        "gunshot": 0.30, 
        "blast": 0.15, 
        "blunt_trauma": 0.10, 
        "burn": 0.05
    },
    "SEVERITY_PRIORITY": {"immediate": 0.50, "urgent": 0.30, "routine": 0.20},
    "SPEAKER_COUNT": {2: 0.60, 3: 0.40},
    "CONTRADICTION_TYPES": {
        "VITALS_SHIFT": 0.40, 
        "INJURY_CORRECTION": 0.30, 
        "TREATMENT_CORRECTION": 0.30
    },
    "MISSING_INFO_PROBABILITIES": {
        "vital_oxygen_saturation": 0.90,
        "treatment_CAT_time": 0.50
    }
}

DATASET_SIZES = {
    "MVP_SIZE": 50,
    "FINAL_SIZE": 600
}

# ==========================================
# QUALITY CONTROL & SYNTHETIC GENERATION
# ==========================================

QUALITY_CONTROL_CRITERIA = {
    "MUST_HAVE_VALID_JSON_STRUCTURE": True,
    "MUST_CONTAIN_MANDATORY_FIELDS": True,
    "MAX_GENERATION_RETRIES_PER_SAMPLE": 3,
    "USE_LLM_CRITIC_FOR_VALIDATION": True, 
    "GENERATION_STRATEGY": "Attribute-based & Role-playing Generation"
}

# ==========================================
# EXTRACTION SYSTEM EVALUATION RULES
# ==========================================

EXTRACTION_SYSTEM_RULES = {
    "INPUT": "Raw, unformatted string (Transcript) containing potential ASR errors and overlapping speech.",
    "OUTPUT": "A strictly valid, flat JSON object matching the complete SCHEMA.",
    "HANDLING_RULES": {
        "CONTRADICTIONS": "Adopt the final, most recently stated clinical state ('Final State' rule).",
        "MISSING_INFO": "Strictly forbid hallucinations. Use 'unknown' or ['unknown'].",
        "UNCERTAINTY": "Extract the suspected value into the relevant field, but strictly flag 'information_reliability' as 'uncertain'.",
        "MULTI_SPEAKER_CONFLICTS": "Resolve using 'Role Authority': Medic dictates clinical state; Commander/Evac Team dictates logistics/ETA."
    },
    "EVALUATION_CONDITIONS": {
        "FAILURE_STATES": [
            "JSON_PARSING_ERROR",
            "SCHEMA_KEY_MISSING",
            "CRITICAL_HALLUCINATION",
            "MANDATORY_FIELD_EXTRACTION_FAILURE"
        ],
        "SUCCESS_STATES": [
            "PERFECT_SCHEMA_MATCH",
            "CLINICAL_CONSISTENCY"
        ]
    }
}

# ==========================================
# EVALUATION METRICS & SCORING DESIGN 
# ==========================================

EVALUATION_DESIGN = {
    "METRICS": [
        "STRICT_EXACT_MATCH",       
        "WEIGHTED_F1_SCORE",        
        "HALLUCINATION_RATE",       
        "ROBUSTNESS_DROP",          
        "SEMANTIC_SIMILARITY_STS",  
        "LLM_AS_A_JUDGE_SCORE"      
    ],
    "FIELD_LEVEL_ACCURACY": {
        "STRINGS": "Semantic embedding similarity (STS) or Exact Match",
        "ARRAYS": "Set intersection (Jaccard similarity)"
    },
    "FIELD_CRITICALITY": {
        "CRITICAL_FIELDS": [
            "mechanism_of_injury",
            "anatomical_site",
            "vital_circulation_status",
            "treatment_CAT_applied",
            "treatment_CAT_time",
            "evacuation_priority"
        ],
        "CRITICAL_WEIGHT": 0.60,
        "STANDARD_WEIGHT": 0.40
    },
    "LLM_JUDGE_RUBRIC": { 
        "CRITERIA": "Does the extracted JSON correctly represent the same clinical reality as the Ground Truth, despite differing terminology?",
        "SCORE_5": "Perfect clinical match.",
        "SCORE_1": "Critical clinical mismatch or dangerous hallucination."
    },
    "ERROR_CATEGORIZATION": {
        "HALLUCINATION": {
            "CONDITION": "GT is 'unknown' or ['unknown'], but Target outputs a specific value.",
            "PENALTY": "Severe point deduction per occurrence."
        },
        "MISSING_INFO_ERROR": {
            "CONDITION": "GT has a specific value, but Target outputs 'unknown'.",
            "PENALTY": "Standard point deduction (Recall drop)."
        },
        "CONTRADICTION_RESOLUTION_ERROR": {
            "CONDITION": "Target outputs the initial stated value rather than the final corrected value present in GT.",
            "PENALTY": "Standard point deduction."
        }
    },
    "SAMPLE_LEVEL_SCORING": {
        "FORMULA": "(Critical_Accuracy * 0.60) + (Standard_Accuracy * 0.40) - (Hallucination_Count * Penalty_Weight)",
        "PASS_THRESHOLD": 0.80 
    }
}

# ==========================================
# EXPERIMENT DESIGN & ANALYSIS FRAMEWORK
# ==========================================

EXPERIMENT_DESIGN = {
    "ROBUSTNESS_EXPERIMENTS": {
        "NOISE_LEVEL_IMPACT": ["CLEAN", "MEDIUM", "HIGH"],
        "NOISE_TYPE_ABLATION": [
            "ASR_ERRORS", 
            "INTERRUPTED_SPEECH", 
            "CROSS_TALK", 
            "JARGON_ABBREVIATIONS", 
            "STRESS_MARKERS"
        ],
        "SPEAKER_COUNT_IMPACT": [2, 3],
        "CONTRADICTION_IMPACT": ["VITALS_SHIFT", "INJURY_CORRECTION", "TREATMENT_CORRECTION"],
        "MISSING_INFO_IMPACT": ["OXYGEN_SATURATION", "CAT_TIME"]
    },
    "MODEL_EVALUATION_SUITE": {
        "PROMPTING_STRATEGIES": [
            "Zero-Shot", 
            "Few-Shot", 
            "Chain-of-Thought (CoT)"
        ],
        "FINE_TUNING_COMPARISON": [
            "Baseline (Zero-Shot GPT/Llama)", 
            "Fine-Tuned Specialized Model (PEFT/LoRA)" 
        ]
    },
    "ERROR_ANALYSIS_FRAMEWORK": {
        "CATEGORIZE_ERRORS_BY": [
            "Error Type (Hallucination vs. Omission vs. Format)",
            "Noise Level Correlation (Does HIGH noise increase hallucination rate?)",
            "Field Criticality (Failure on critical vs. standard field)"
        ],
        "ROOT_CAUSE_ANALYSIS": True  
    },
    "REPORTING_OUTPUTS": {
        "GRAPHS": [
            "Bar Chart: Overall Accuracy grouped by Noise Level",
            "Line Graph: Performance degradation across Prompting Strategies",
            "Heatmap: Error correlation with specific Noise Types",
            "Radar Chart: Fine-Tuned vs Baseline Model across Critical Fields"
        ],
        "TABLES": [
            "Detailed Metric Table (F1, STS, LLM Judge Score, HR) per Experiment",
            "Error Breakdown Table (Absolute counts of Failure States)",
            "Prompting Strategy Cost/Benefit Analysis"
        ]
    }
}