import os
import json
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm

# Project root is two levels up from this file (src/<subpackage>/<file>.py), so
# paths work regardless of the current working directory the script is launched
# from. NOTE: must stay parents[2] as long as this file lives in a subpackage of
# src/ — parent.parent would resolve to src/ itself and every default path below
# would silently point at a non-existent src/data/... location.
ROOT = Path(__file__).resolve().parents[2]

# Schema perfectly aligned 1:1 with the Generator's exact output logic
TARGET_SCHEMA = {
  "patient_gender": "string (male / female / unknown)",
  "mechanism_of_injury": "string (gunshot / shrapnel / blast / burn / blunt_trauma / penetrating_trauma / amputation / unknown)",
  "anatomical_site": "string (head / neck / chest / abdomen / right_arm / left_arm / right_leg / left_leg / back / pelvis / multiple / unknown)",
  "evacuation_priority": "string (immediate / not immediate / unknown)",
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
  "treatment_medications_given": "array of strings (TXA / plasma / hartmann_solution / actiq / morphine / unknown)",
  "treatment_procedures_performed": "array of strings (airway / intubation / needle / unknown)",
  "information_reliability": "string (confirmed / uncertain / conflicting / unknown)"
}

def initialize_openai_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Critical Error: OPENAI_API_KEY environment variable is not set.")
    return OpenAI(api_key=api_key)

def extract_patient_data(client: OpenAI, transcript: str, model_name: str = "gpt-4o") -> dict:
    system_prompt = """
        You are an expert IDF military combat medic and a strict clinical data extraction specialist.
        Your task is to extract critical medical data from noisy, chaotic battlefield communication transcripts into a strict JSON schema (representing IDF Form 101).

        CRITICAL EXTRACTION RULES - READ CAREFULLY:
        1. ZERO HALLUCINATION POLICY: ONLY extract information that is explicitly stated or clearly implied in the text. 
        2. DEFAULT TO UNKNOWN: If a specific value is missing, masked by static, or you are unsure, you MUST output "unknown" (or ["unknown"] for arrays). NEVER guess or infer undocumented vitals, treatments, or injuries.
        3. NOISE HANDLING: The transcripts contain noise markers (e.g., [רעש סטטי], [פיצוץ], [קטיעה בקשר]). Ignore these artifacts and focus strictly on the spoken clinical data. Decode ASR phonetic errors (e.g., "הרטמן" when implying fluids) based on context.
        4. CORRECTIONS & CONTRADICTIONS: Battlefield communication is chaotic. If a speaker corrects themselves or updates a status (e.g., "Wait, pulse is weak, not absent"), you MUST extract the FINAL corrected value.

        CLINICAL LOGIC & CONSTRAINTS:
        - TRIAGE: If the text mentions "amputation" (קטיעה), the 'evacuation_priority' MUST be "immediate".
        - VITALS: If the text mentions "no breathing" or "לא נושם", 'vital_respiratory_status' MUST be "absent".
        - ARRAYS: If no specific medication/procedure from the allowed list is explicitly mentioned, output ["unknown"].

        CHAIN OF THOUGHT (CoT) REQUIREMENT:
        Before generating the final JSON, you MUST populate the 'reasoning' field. In this field, write a brief, step-by-step analysis in English explaining:
        a) What injuries/vitals were mentioned.
        b) How you resolved any contradictions or ASR errors.
        c) Why you assigned "unknown" to missing fields.
        Only after completing this reasoning should you populate the 'extracted_json' dictionary.
        """
    
    user_prompt = f"""
        Analyze the following battlefield transcript and extract the medical data.

        --- FEW-SHOT EXAMPLE ---
        Transcript:
        "קודקוד כאן חובש, יש לי פצוע אחד. מנגנון [רעש סטטי] רסיס בבטן. הוא מזיע בטירוף, דופק חלש. רגע, סליחה, דופק יציב עכשיו. אין פגיעה בנתיב אוויר. שמתי לו תחבושת אישית ונתתי אקטיק. אני צריך פינוי [קטיעה בקשר]... לא דחוף כרגע."
        
        Expected Output:
        {{
          "reasoning": "The mechanism is stated as shrapnel (רסיס) to the abdomen (בבטן). Initial weak pulse was corrected to stable (דופק יציב עכשיו), so vital_circulation_status is 'stable'. Evacuation priority is stated as not immediate (לא דחוף). Airway injury is explicitly negative. Treatments applied include a dressing, but hemostatic dressing isn't explicitly confirmed, so leaving as 'unknown'. Medication given is actiq. Other fields like oxygen saturation, gender, etc., are not mentioned, so they are set to 'unknown'.",
          "extracted_json": {{
            "patient_gender": "unknown",
            "mechanism_of_injury": "shrapnel",
            "anatomical_site": "abdomen",
            "evacuation_priority": "not immediate",
            "vital_circulation_status": "stable",
            "vital_respiratory_status": "unknown",
            "vital_oxygen_saturation": "unknown",
            "vital_avpu_scale": "unknown",
            "condition_airway_injury": "no",
            "condition_breathing_injury": "unknown",
            "condition_shock": "unknown",
            "treatment_exposure_and_warming_applied": "unknown",
            "treatment_splint_applied": "unknown",
            "treatment_spine_immobilization_applied": "unknown",
            "treatment_CAT_applied": "unknown",
            "treatment_CAT_time": "unknown",
            "treatment_hemostatic_dressing_applied": "unknown",
            "treatment_medications_given": ["actiq"],
            "treatment_procedures_performed": ["unknown"],
            "information_reliability": "confirmed"
          }}
        }}
        ------------------------

        Now, extract the data for the following transcript:
        Transcript:
        \"\"\"{transcript}\"\"\"

        Target Flat JSON Schema Template:
        {json.dumps(TARGET_SCHEMA, indent=2)}

        Return a JSON object containing exactly two keys: 'reasoning' and 'extracted_json'.
    """

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.0 # Deterministic and strict
        )
        
        raw_output = response.choices[0].message.content.strip()
        return json.loads(raw_output)
    except Exception as e:
        print(f"Error during extraction instance parsing: {e}")
        return {"reasoning": f"Failed due to exception: {str(e)}", "extracted_json": {}}
    
def run_extraction_pipeline(input_path: str = None, output_path: str = None):
    # Defaults to the 100-sample held-out test set — NOT the full 500-sample
    # battlefield_dataset.json — so this one-shot baseline is scored on exactly
    # the same samples as every other model in README §6. Mirrors the default in
    # extractor_zeroshot.py; the only variable between the two runs is the
    # presence of the worked example in user_prompt.
    input_path = str(input_path) if input_path else str(ROOT / "data" / "test_dataset.jsonl")
    output_path = str(output_path) if output_path else str(ROOT / "data" / "evaluated_dataset_baseline.json")
    client = initialize_openai_client()

    if not os.path.exists(input_path):
        print(f"Error: Input dataset not found at {input_path}. Please run generator.py first.")
        return

    # test_dataset.jsonl is JSONL (one JSON object per line); battlefield_dataset.json
    # is a single JSON array. Handle both so this also works if pointed at the
    # full dataset instead.
    if input_path.endswith(".jsonl"):
        with open(input_path, "r", encoding="utf-8") as f:
            dataset = [json.loads(line) for line in f if line.strip()]
    else:
        with open(input_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)

    print(f"Starting extraction pipeline over {len(dataset)} battlefield samples...\n")
    
    for sample in tqdm(dataset, desc="Extracting Form 101 Data", unit="sample"):
        transcript = sample["transcript"]
        extraction_result = extract_patient_data(client, transcript)
        
        sample["target_output"] = extraction_result.get("extracted_json", {})
        sample["metadata"] = sample.get("metadata", {}) # Make sure metadata exists to avoid KeyError
        sample["metadata"]["extractor_reasoning"] = extraction_result.get("reasoning", "")
        
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
        
    print(f"\nExtraction complete! Evaluated dataset with model predictions saved to: {output_path}")

if __name__ == "__main__":
    run_extraction_pipeline()