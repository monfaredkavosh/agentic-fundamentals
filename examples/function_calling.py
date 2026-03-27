"""
OpenAI Function Calling for Structured Clinical Data Extraction.

Demonstrates how to use OpenAI's function calling API to extract structured
clinical entities (medications, diagnoses, allergies) from free-text clinical
notes. The model returns structured JSON that maps directly to downstream
clinical systems (FHIR, EHR).

This approach eliminates the fragility of regex-based extraction and gives
the model a schema-enforced output format.

Usage:
    python function_calling.py

Requires:
    - openai
    - python-dotenv (for API key management)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# In production, you would call the OpenAI API. Here we simulate the function
# calling interface so the code runs without an API key, while preserving the
# exact request/response structure.
# ---------------------------------------------------------------------------

# -- Function definitions (JSON schemas sent to the API) --------------------

EXTRACT_MEDICATIONS_SCHEMA: dict[str, Any] = {
    "name": "extract_medications",
    "description": (
        "Extract all medications mentioned in a clinical note, including "
        "dosage, frequency, route, and reason for use."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "medications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Generic or brand name of the medication",
                        },
                        "dosage": {
                            "type": "string",
                            "description": "Dosage amount and unit, e.g. '500mg'",
                        },
                        "frequency": {
                            "type": "string",
                            "description": "How often taken, e.g. 'twice daily', 'PRN'",
                        },
                        "route": {
                            "type": "string",
                            "enum": [
                                "oral",
                                "IV",
                                "IM",
                                "topical",
                                "inhaled",
                                "sublingual",
                                "subcutaneous",
                                "rectal",
                                "ophthalmic",
                            ],
                            "description": "Route of administration",
                        },
                        "reason": {
                            "type": "string",
                            "description": "Clinical reason for the medication",
                        },
                        "status": {
                            "type": "string",
                            "enum": ["active", "discontinued", "PRN", "new"],
                            "description": "Current status of the medication",
                        },
                    },
                    "required": ["name"],
                },
                "description": "List of medications extracted from the note",
            }
        },
        "required": ["medications"],
    },
}

EXTRACT_DIAGNOSES_SCHEMA: dict[str, Any] = {
    "name": "extract_diagnoses",
    "description": (
        "Extract all diagnoses and clinical conditions mentioned in a clinical "
        "note, including ICD-10 codes when inferable."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "diagnoses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "condition": {
                            "type": "string",
                            "description": "Name of the diagnosis or condition",
                        },
                        "icd10_code": {
                            "type": "string",
                            "description": "ICD-10-CM code if known",
                        },
                        "status": {
                            "type": "string",
                            "enum": [
                                "active",
                                "resolved",
                                "chronic",
                                "suspected",
                                "ruled_out",
                            ],
                            "description": "Clinical status of the condition",
                        },
                        "onset": {
                            "type": "string",
                            "description": "When the condition started, if mentioned",
                        },
                    },
                    "required": ["condition"],
                },
            }
        },
        "required": ["diagnoses"],
    },
}

EXTRACT_ALLERGIES_SCHEMA: dict[str, Any] = {
    "name": "extract_allergies",
    "description": (
        "Extract all allergies and adverse reactions mentioned in a clinical note."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "allergies": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "allergen": {
                            "type": "string",
                            "description": "The substance the patient is allergic to",
                        },
                        "reaction": {
                            "type": "string",
                            "description": "Description of the allergic reaction",
                        },
                        "severity": {
                            "type": "string",
                            "enum": ["mild", "moderate", "severe", "life-threatening"],
                            "description": "Severity of the reaction",
                        },
                        "category": {
                            "type": "string",
                            "enum": [
                                "medication",
                                "food",
                                "environment",
                                "biologic",
                            ],
                            "description": "Category of the allergen",
                        },
                    },
                    "required": ["allergen"],
                },
            }
        },
        "required": ["allergies"],
    },
}


# -- Synthetic clinical note -----------------------------------------------

SAMPLE_CLINICAL_NOTE = """\
PATIENT: Maria Santos, 67F
DATE: 2024-03-15
PROVIDER: Dr. Helen Park, Internal Medicine

CHIEF COMPLAINT: Follow-up for diabetes management and new onset knee pain.

HISTORY OF PRESENT ILLNESS:
Patient is a 67-year-old female with a 12-year history of type 2 diabetes mellitus,
hypertension, and hyperlipidemia presenting for routine follow-up. She reports her
blood sugars have been running 140-180 fasting over the past month despite compliance
with metformin. She also reports new right knee pain for the past 3 weeks, worse
with weight-bearing, no trauma history. She denies fever, redness, or swelling.

Patient was previously on glipizide which was discontinued 6 months ago due to
recurrent hypoglycemic episodes.

CURRENT MEDICATIONS:
1. Metformin 1000mg PO BID
2. Lisinopril 20mg PO daily
3. Atorvastatin 40mg PO at bedtime
4. Aspirin 81mg PO daily
5. Acetaminophen 500mg PO PRN for knee pain (patient self-medicating)

ALLERGIES:
- Penicillin: rash and hives (moderate severity)
- Sulfa drugs: anaphylaxis (severe -- carries EpiPen)
- Shellfish: mild GI upset

ASSESSMENT:
1. Type 2 diabetes mellitus, suboptimally controlled -- A1C pending
2. Essential hypertension, controlled on current regimen
3. Hyperlipidemia, stable on statin
4. Right knee osteoarthritis, new diagnosis
5. History of hypoglycemia on sulfonylureas

PLAN:
- Continue metformin, consider adding empagliflozin if A1C > 8%
- Continue lisinopril, recheck BMP in 2 weeks
- Continue atorvastatin, recheck lipid panel
- X-ray right knee, refer to orthopedics if needed
- Discussed NSAID avoidance given CKD risk
"""


# -- Simulated OpenAI API response -----------------------------------------

@dataclass
class SimulatedFunctionCall:
    """Simulates the function_call object from OpenAI's API response."""

    name: str
    arguments: str  # JSON string, as the API returns


@dataclass
class SimulatedMessage:
    """Simulates a chat completion message with function calling."""

    role: str = "assistant"
    content: str | None = None
    function_call: SimulatedFunctionCall | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def simulate_openai_function_call(
    clinical_note: str,
    function_schema: dict[str, Any],
) -> SimulatedMessage:
    """
    Simulate what the OpenAI API would return for a function call.

    In production, this would be:
        response = openai.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": clinical_note},
            ],
            functions=[function_schema],
            function_call={"name": function_schema["name"]},
            temperature=0,
        )
    """
    # Pre-computed realistic results for our sample note
    simulated_results: dict[str, Any] = {
        "extract_medications": {
            "medications": [
                {
                    "name": "metformin",
                    "dosage": "1000mg",
                    "frequency": "twice daily",
                    "route": "oral",
                    "reason": "type 2 diabetes mellitus",
                    "status": "active",
                },
                {
                    "name": "lisinopril",
                    "dosage": "20mg",
                    "frequency": "once daily",
                    "route": "oral",
                    "reason": "essential hypertension",
                    "status": "active",
                },
                {
                    "name": "atorvastatin",
                    "dosage": "40mg",
                    "frequency": "once daily at bedtime",
                    "route": "oral",
                    "reason": "hyperlipidemia",
                    "status": "active",
                },
                {
                    "name": "aspirin",
                    "dosage": "81mg",
                    "frequency": "once daily",
                    "route": "oral",
                    "reason": "cardiovascular prophylaxis",
                    "status": "active",
                },
                {
                    "name": "acetaminophen",
                    "dosage": "500mg",
                    "frequency": "as needed",
                    "route": "oral",
                    "reason": "right knee pain",
                    "status": "PRN",
                },
                {
                    "name": "glipizide",
                    "dosage": None,
                    "frequency": None,
                    "route": "oral",
                    "reason": "type 2 diabetes mellitus",
                    "status": "discontinued",
                },
            ]
        },
        "extract_diagnoses": {
            "diagnoses": [
                {
                    "condition": "Type 2 diabetes mellitus",
                    "icd10_code": "E11.65",
                    "status": "active",
                    "onset": "12 years ago",
                },
                {
                    "condition": "Essential hypertension",
                    "icd10_code": "I10",
                    "status": "active",
                    "onset": None,
                },
                {
                    "condition": "Hyperlipidemia",
                    "icd10_code": "E78.5",
                    "status": "active",
                    "onset": None,
                },
                {
                    "condition": "Right knee osteoarthritis",
                    "icd10_code": "M17.11",
                    "status": "active",
                    "onset": "3 weeks ago",
                },
                {
                    "condition": "History of hypoglycemia on sulfonylureas",
                    "icd10_code": "T38.3X5A",
                    "status": "resolved",
                    "onset": "6 months ago",
                },
            ]
        },
        "extract_allergies": {
            "allergies": [
                {
                    "allergen": "Penicillin",
                    "reaction": "rash and hives",
                    "severity": "moderate",
                    "category": "medication",
                },
                {
                    "allergen": "Sulfa drugs",
                    "reaction": "anaphylaxis",
                    "severity": "life-threatening",
                    "category": "medication",
                },
                {
                    "allergen": "Shellfish",
                    "reaction": "gastrointestinal upset",
                    "severity": "mild",
                    "category": "food",
                },
            ]
        },
    }

    func_name = function_schema["name"]
    result = simulated_results.get(func_name, {})

    return SimulatedMessage(
        role="assistant",
        content=None,
        function_call=SimulatedFunctionCall(
            name=func_name,
            arguments=json.dumps(result, indent=2),
        ),
    )


# -- Execution functions (what runs when the API returns a function call) ---

def execute_function_call(function_call: SimulatedFunctionCall) -> dict[str, Any]:
    """
    Execute a function call returned by the model.

    In production, this dispatcher would route to actual implementations
    (database lookups, FHIR API calls, etc.).
    """
    args = json.loads(function_call.arguments)

    dispatch = {
        "extract_medications": handle_medications,
        "extract_diagnoses": handle_diagnoses,
        "extract_allergies": handle_allergies,
    }

    handler = dispatch.get(function_call.name)
    if handler is None:
        return {"error": f"Unknown function: {function_call.name}"}

    return handler(args)


def handle_medications(data: dict[str, Any]) -> dict[str, Any]:
    """Process extracted medications and add validation metadata."""
    medications = data.get("medications", [])
    validated = []

    for med in medications:
        entry = {
            **med,
            "validated": True,
            "fhir_resource_type": "MedicationStatement",
        }
        # Flag discontinued medications
        if med.get("status") == "discontinued":
            entry["note"] = "Historical medication -- not part of active regimen"

        validated.append(entry)

    return {
        "medications": validated,
        "count": len(validated),
        "active_count": sum(
            1 for m in validated if m.get("status") in ("active", "PRN")
        ),
    }


def handle_diagnoses(data: dict[str, Any]) -> dict[str, Any]:
    """Process extracted diagnoses and validate ICD-10 codes."""
    # Synthetic ICD-10 validation database
    valid_icd10: dict[str, str] = {
        "E11.65": "Type 2 diabetes mellitus with hyperglycemia",
        "E11.9": "Type 2 diabetes mellitus without complications",
        "I10": "Essential (primary) hypertension",
        "E78.5": "Hyperlipidemia, unspecified",
        "M17.11": "Primary osteoarthritis, right knee",
        "T38.3X5A": "Adverse effect of insulin and oral hypoglycemic drugs, initial encounter",
    }

    diagnoses = data.get("diagnoses", [])
    validated = []

    for dx in diagnoses:
        code = dx.get("icd10_code")
        entry = {
            **dx,
            "icd10_valid": code in valid_icd10 if code else False,
            "icd10_description": valid_icd10.get(code, "Unknown code") if code else None,
            "fhir_resource_type": "Condition",
        }
        validated.append(entry)

    return {
        "diagnoses": validated,
        "count": len(validated),
        "codes_validated": sum(1 for d in validated if d.get("icd10_valid")),
    }


def handle_allergies(data: dict[str, Any]) -> dict[str, Any]:
    """Process extracted allergies and map to FHIR AllergyIntolerance."""
    allergies = data.get("allergies", [])
    processed = []

    severity_map = {
        "mild": "low",
        "moderate": "low",
        "severe": "high",
        "life-threatening": "high",
    }

    for allergy in allergies:
        entry = {
            **allergy,
            "criticality": severity_map.get(allergy.get("severity", ""), "unable-to-assess"),
            "fhir_resource_type": "AllergyIntolerance",
        }
        processed.append(entry)

    high_risk = [a for a in processed if a.get("criticality") == "high"]

    return {
        "allergies": processed,
        "count": len(processed),
        "high_risk_count": len(high_risk),
        "high_risk_allergens": [a["allergen"] for a in high_risk],
    }


# -- Build the API request (for reference) ---------------------------------

def build_openai_request(clinical_note: str) -> dict[str, Any]:
    """
    Build the complete OpenAI API request payload.

    This shows exactly what you would send to the API in production.
    """
    return {
        "model": "gpt-4",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a clinical data extraction specialist. Given a clinical "
                    "note, extract structured information using the provided functions. "
                    "Be thorough: extract ALL mentioned entities including historical "
                    "and discontinued items. Use the most specific ICD-10 code possible. "
                    "If information is ambiguous, include it with a note."
                ),
            },
            {
                "role": "user",
                "content": f"Extract all clinical entities from this note:\n\n{clinical_note}",
            },
        ],
        "functions": [
            EXTRACT_MEDICATIONS_SCHEMA,
            EXTRACT_DIAGNOSES_SCHEMA,
            EXTRACT_ALLERGIES_SCHEMA,
        ],
        "temperature": 0,
    }


# -- Main demonstration ----------------------------------------------------

def main() -> None:
    """Run the function calling demonstration."""
    print("=" * 70)
    print("OpenAI Function Calling: Clinical Data Extraction")
    print("=" * 70)

    # Show the API request structure
    request = build_openai_request(SAMPLE_CLINICAL_NOTE)
    print("\n--- API Request (model + function schemas) ---")
    print(f"Model: {request['model']}")
    print(f"Functions defined: {[f['name'] for f in request['functions']]}")
    print(f"Temperature: {request['temperature']}")

    # Process each extraction function
    schemas = [
        EXTRACT_MEDICATIONS_SCHEMA,
        EXTRACT_DIAGNOSES_SCHEMA,
        EXTRACT_ALLERGIES_SCHEMA,
    ]

    all_results: dict[str, Any] = {}

    for schema in schemas:
        func_name = schema["name"]
        print(f"\n{'=' * 70}")
        print(f"Function: {func_name}")
        print("=" * 70)

        # Simulate the API call
        response = simulate_openai_function_call(SAMPLE_CLINICAL_NOTE, schema)

        # Show what the API returned
        assert response.function_call is not None
        print(f"\nAPI returned function_call: {response.function_call.name}")
        raw_args = json.loads(response.function_call.arguments)

        # Execute the function call
        result = execute_function_call(response.function_call)
        all_results[func_name] = result

        # Display results
        print(f"\nExtracted {result.get('count', 0)} items:")
        print(json.dumps(result, indent=2, default=str))

    # Summary
    print(f"\n{'=' * 70}")
    print("EXTRACTION SUMMARY")
    print("=" * 70)
    meds = all_results.get("extract_medications", {})
    dx = all_results.get("extract_diagnoses", {})
    allergies = all_results.get("extract_allergies", {})

    print(f"Medications: {meds.get('count', 0)} total, {meds.get('active_count', 0)} active")
    print(f"Diagnoses:   {dx.get('count', 0)} total, {dx.get('codes_validated', 0)} with valid ICD-10")
    print(f"Allergies:   {allergies.get('count', 0)} total, {allergies.get('high_risk_count', 0)} high-risk")

    if allergies.get("high_risk_allergens"):
        print(f"\n** HIGH RISK ALLERGIES: {', '.join(allergies['high_risk_allergens'])} **")

    print(f"\n{'=' * 70}")
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("1. Function calling returns structured JSON -- no regex parsing needed")
    print("2. Each function has a strict schema the model must follow")
    print("3. Discontinued/historical items are captured with status tracking")
    print("4. ICD-10 codes can be validated against an authoritative database")
    print("5. High-risk allergies are flagged for downstream safety checks")


if __name__ == "__main__":
    main()
