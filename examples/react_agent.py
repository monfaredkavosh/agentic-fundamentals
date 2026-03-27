"""
ReAct Agent for Clinical Patient Intake Processing.

Demonstrates a ReAct (Reasoning + Acting) agent that processes a patient
intake form by reasoning about what information to extract, calling
clinical tools (ICD-10 lookup, drug interaction checker, FHIR validator),
and assembling a structured clinical summary.

The agent follows the Thought -> Action -> Observation loop, making
multi-step clinical decisions based on tool results.

Usage:
    python react_agent.py

Requires:
    - custom_tools.py (imported for tool implementations)
"""

from __future__ import annotations

import json
import sys
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

# Import our custom tools from the same directory
sys.path.insert(0, str(Path(__file__).parent))
from custom_tools import (
    icd10_lookup,
    check_drug_interactions,
    validate_fhir_resource,
    ICD10LookupResult,
    DrugInteractionResult,
    FHIRValidationResult,
)


# ===================================================================
# Agent Data Structures
# ===================================================================

class StepType(Enum):
    """Type of step in the ReAct loop."""

    THOUGHT = "thought"
    ACTION = "action"
    OBSERVATION = "observation"
    FINAL_ANSWER = "final_answer"


@dataclass
class AgentStep:
    """A single step in the ReAct agent loop."""

    step_number: int
    step_type: StepType
    content: str
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_result: Any = None


@dataclass
class AgentTrace:
    """Complete trace of an agent execution."""

    steps: list[AgentStep] = field(default_factory=list)
    final_answer: dict[str, Any] | None = None
    total_tool_calls: int = 0
    tools_used: list[str] = field(default_factory=list)


# ===================================================================
# Tool Registry
# ===================================================================

TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "icd10_lookup": {
        "function": icd10_lookup,
        "description": (
            "Look up the ICD-10-CM code for a clinical condition. "
            "Use when you need to find the standard code for a diagnosis."
        ),
        "parameters": {"condition": "string - The clinical condition to look up"},
    },
    "check_drug_interactions": {
        "function": check_drug_interactions,
        "description": (
            "Check for drug-drug interactions among a list of medications. "
            "Use when you have multiple medications to verify safety."
        ),
        "parameters": {
            "medications": "list[string] - List of medication names to check"
        },
    },
    "validate_fhir_resource": {
        "function": validate_fhir_resource,
        "description": (
            "Validate a FHIR R4 resource against structural requirements. "
            "Use when you need to verify a FHIR resource is valid."
        ),
        "parameters": {
            "resource_type": "string - FHIR resource type",
            "resource": "dict - The FHIR resource to validate",
        },
    },
}


# ===================================================================
# Sample Patient Intake Form
# ===================================================================

PATIENT_INTAKE = """\
PATIENT INTAKE FORM
===================
Date: 2024-03-20
Location: City General Hospital, Internal Medicine Clinic

DEMOGRAPHICS:
  Name: Robert Chen
  DOB: 1958-09-12
  Sex: Male
  MRN: MRN-2024-00847

CHIEF COMPLAINT:
  Worsening shortness of breath and bilateral lower extremity edema x 2 weeks.

HISTORY OF PRESENT ILLNESS:
  65-year-old male with known history of congestive heart failure (EF 35%),
  type 2 diabetes, chronic kidney disease stage 3, and atrial fibrillation
  presents with progressive dyspnea on exertion and bilateral ankle swelling
  over the past 2 weeks. He reports sleeping on 3 pillows (up from 1) and
  occasional paroxysmal nocturnal dyspnea. He has been compliant with
  medications but admits to increased dietary sodium intake over the holidays.
  Denies chest pain, syncope, or palpitations.

PAST MEDICAL HISTORY:
  1. Congestive heart failure (HFrEF, EF 35%) -- diagnosed 2020
  2. Type 2 diabetes mellitus -- diagnosed 2010
  3. Chronic kidney disease, stage 3 (GFR 45)
  4. Atrial fibrillation, persistent -- on anticoagulation
  5. Hypertension
  6. Hyperlipidemia

CURRENT MEDICATIONS:
  1. Metformin 500mg PO BID
  2. Lisinopril 10mg PO daily
  3. Carvedilol 12.5mg PO BID
  4. Furosemide 40mg PO daily
  5. Warfarin 5mg PO daily (INR target 2-3)
  6. Atorvastatin 40mg PO at bedtime
  7. Aspirin 81mg PO daily
  8. Potassium chloride 20mEq PO daily

ALLERGIES:
  - Penicillin (rash)
  - ACE inhibitors other than lisinopril (angioedema with enalapril in 2018)

VITAL SIGNS:
  BP: 148/92  HR: 88 irregular  RR: 22  SpO2: 93% on RA  Temp: 98.4F  Wt: 98kg (up 4kg from last visit)

PHYSICAL EXAM:
  General: Alert, mildly dyspneic at rest
  Cardiac: Irregular rhythm, S3 gallop, no murmur
  Lungs: Bibasilar crackles
  Extremities: 2+ pitting edema bilateral ankles
  JVP: Elevated to 12cm

ASSESSMENT:
  Acute on chronic systolic heart failure exacerbation, likely secondary to
  dietary indiscretion. Fluid overloaded with evidence of pulmonary congestion
  and peripheral edema.
"""


# ===================================================================
# Simulated ReAct Agent
# ===================================================================

class ClinicalReActAgent:
    """
    A ReAct agent that processes clinical intake forms.

    This simulates the ReAct loop that would normally be driven by an LLM.
    Each step represents what the model would reason and the tools it would
    call. The logic is hard-coded to demonstrate the pattern; in production,
    the LLM drives the reasoning.
    """

    MAX_ITERATIONS = 10

    def __init__(self) -> None:
        self.trace = AgentTrace()
        self.step_count = 0
        self.extracted_data: dict[str, Any] = {
            "patient": {},
            "conditions": [],
            "medications": [],
            "allergies": [],
            "interactions": [],
            "fhir_resources": [],
            "validation_results": [],
        }

    def _add_step(
        self,
        step_type: StepType,
        content: str,
        tool_name: str | None = None,
        tool_args: dict[str, Any] | None = None,
        tool_result: Any = None,
    ) -> None:
        """Record a step in the agent trace."""
        self.step_count += 1
        step = AgentStep(
            step_number=self.step_count,
            step_type=step_type,
            content=content,
            tool_name=tool_name,
            tool_args=tool_args,
            tool_result=tool_result,
        )
        self.trace.steps.append(step)

        if tool_name:
            self.trace.total_tool_calls += 1
            if tool_name not in self.trace.tools_used:
                self.trace.tools_used.append(tool_name)

    def run(self, intake_form: str) -> dict[str, Any]:
        """
        Process a patient intake form through the ReAct loop.

        Returns the final structured clinical summary.
        """
        print("\n" + "=" * 70)
        print("ReAct Agent: Processing Patient Intake Form")
        print("=" * 70)

        # Step 1: Parse demographics and conditions
        self._step_extract_demographics(intake_form)

        # Step 2: Look up ICD-10 codes for each condition
        self._step_lookup_icd10_codes()

        # Step 3: Check drug interactions
        self._step_check_interactions()

        # Step 4: Build and validate FHIR resources
        self._step_build_fhir_patient()
        self._step_build_fhir_conditions()
        self._step_build_fhir_medications()

        # Step 5: Final answer
        self._step_final_answer()

        return self.trace.final_answer or {}

    def _step_extract_demographics(self, intake_form: str) -> None:
        """Extract patient demographics and conditions from the intake form."""

        # Thought
        self._add_step(
            StepType.THOUGHT,
            "I need to first extract the patient demographics, conditions, "
            "medications, and allergies from this intake form. Let me parse "
            "the structured sections.",
        )

        # Simulated extraction (in production, the LLM does this)
        self.extracted_data["patient"] = {
            "name": {"family": "Chen", "given": ["Robert"]},
            "birthDate": "1958-09-12",
            "gender": "male",
            "mrn": "MRN-2024-00847",
        }

        self.extracted_data["conditions"] = [
            {"name": "Congestive heart failure", "detail": "HFrEF, EF 35%", "onset": "2020"},
            {"name": "Type 2 diabetes mellitus", "onset": "2010"},
            {"name": "Chronic kidney disease", "detail": "stage 3, GFR 45"},
            {"name": "Atrial fibrillation", "detail": "persistent"},
            {"name": "Hypertension"},
            {"name": "Hyperlipidemia"},
        ]

        self.extracted_data["medications"] = [
            {"name": "metformin", "dosage": "500mg", "frequency": "BID", "route": "oral"},
            {"name": "lisinopril", "dosage": "10mg", "frequency": "daily", "route": "oral"},
            {"name": "carvedilol", "dosage": "12.5mg", "frequency": "BID", "route": "oral"},
            {"name": "furosemide", "dosage": "40mg", "frequency": "daily", "route": "oral"},
            {"name": "warfarin", "dosage": "5mg", "frequency": "daily", "route": "oral"},
            {"name": "atorvastatin", "dosage": "40mg", "frequency": "at bedtime", "route": "oral"},
            {"name": "aspirin", "dosage": "81mg", "frequency": "daily", "route": "oral"},
            {"name": "potassium chloride", "dosage": "20mEq", "frequency": "daily", "route": "oral"},
        ]

        self.extracted_data["allergies"] = [
            {"allergen": "Penicillin", "reaction": "rash", "severity": "moderate"},
            {"allergen": "ACE inhibitors (except lisinopril)", "reaction": "angioedema", "severity": "severe"},
        ]

        self._add_step(
            StepType.OBSERVATION,
            f"Extracted {len(self.extracted_data['conditions'])} conditions, "
            f"{len(self.extracted_data['medications'])} medications, "
            f"{len(self.extracted_data['allergies'])} allergies.",
        )

    def _step_lookup_icd10_codes(self) -> None:
        """Look up ICD-10 codes for each extracted condition."""

        self._add_step(
            StepType.THOUGHT,
            "Now I need to look up ICD-10 codes for each of the 6 conditions. "
            "I'll use the icd10_lookup tool for each one.",
        )

        for condition in self.extracted_data["conditions"]:
            result = icd10_lookup(condition["name"])

            self._add_step(
                StepType.ACTION,
                f"Looking up ICD-10 code for: {condition['name']}",
                tool_name="icd10_lookup",
                tool_args={"condition": condition["name"]},
                tool_result=result.model_dump() if hasattr(result, "model_dump") else str(result),
            )

            if result.found:
                condition["icd10_code"] = result.code
                condition["icd10_description"] = result.description
                print(f"  ICD-10: {condition['name']} -> {result.code}: {result.description}")
            else:
                condition["icd10_code"] = None
                condition["icd10_note"] = "Code not found in local database"
                suggestions = result.suggestions if result.suggestions else []
                print(f"  ICD-10: {condition['name']} -> NOT FOUND (suggestions: {suggestions})")

        found_count = sum(1 for c in self.extracted_data["conditions"] if c.get("icd10_code"))
        self._add_step(
            StepType.OBSERVATION,
            f"Found ICD-10 codes for {found_count} of {len(self.extracted_data['conditions'])} conditions.",
        )

    def _step_check_interactions(self) -> None:
        """Check for drug-drug interactions."""

        med_names = [m["name"] for m in self.extracted_data["medications"]]

        self._add_step(
            StepType.THOUGHT,
            f"Patient is on {len(med_names)} medications. I need to check for "
            f"drug-drug interactions. This is especially important because the "
            f"patient is on warfarin (high interaction risk) and has CKD.",
        )

        result = check_drug_interactions(med_names)

        self._add_step(
            StepType.ACTION,
            f"Checking interactions among: {med_names}",
            tool_name="check_drug_interactions",
            tool_args={"medications": med_names},
            tool_result=result.model_dump(),
        )

        self.extracted_data["interactions"] = [
            i.model_dump() for i in result.interactions
        ]

        print(f"\n  Drug Interactions: {result.summary}")
        for interaction in result.interactions:
            print(f"    [{interaction.severity.upper()}] {interaction.drug_a} + {interaction.drug_b}")
            print(f"      -> {interaction.clinical_action}")

        self._add_step(
            StepType.OBSERVATION,
            result.summary,
        )

        # Agent reasons about the interactions
        if result.interactions_found > 0:
            major_interactions = [
                i for i in result.interactions
                if i.severity in ("major", "contraindicated")
            ]
            if major_interactions:
                self._add_step(
                    StepType.THOUGHT,
                    f"ALERT: Found {len(major_interactions)} major interaction(s). "
                    f"The warfarin + aspirin combination and lisinopril + potassium "
                    f"combination both require close monitoring. These should be "
                    f"flagged in the clinical summary.",
                )

    def _step_build_fhir_patient(self) -> None:
        """Build and validate a FHIR Patient resource."""

        self._add_step(
            StepType.THOUGHT,
            "Now I'll build FHIR resources. Starting with the Patient resource.",
        )

        patient_resource: dict[str, Any] = {
            "resourceType": "Patient",
            "id": "patient-chen-001",
            "identifier": [
                {
                    "system": "http://hospital.example.org/mrn",
                    "value": "MRN-2024-00847",
                }
            ],
            "name": [
                {
                    "use": "official",
                    "family": "Chen",
                    "given": ["Robert"],
                }
            ],
            "gender": "male",
            "birthDate": "1958-09-12",
        }

        result = validate_fhir_resource("Patient", patient_resource)

        self._add_step(
            StepType.ACTION,
            "Validating FHIR Patient resource",
            tool_name="validate_fhir_resource",
            tool_args={"resource_type": "Patient", "resource": patient_resource},
            tool_result=result.model_dump(),
        )

        print(f"\n  FHIR Patient: valid={result.valid}")
        self.extracted_data["fhir_resources"].append(patient_resource)
        self.extracted_data["validation_results"].append(
            {"resource": "Patient", "valid": result.valid, "errors": len(result.errors)}
        )

    def _step_build_fhir_conditions(self) -> None:
        """Build and validate FHIR Condition resources."""

        self._add_step(
            StepType.THOUGHT,
            "Building FHIR Condition resources for each diagnosis with ICD-10 codes.",
        )

        for condition in self.extracted_data["conditions"]:
            fhir_condition: dict[str, Any] = {
                "resourceType": "Condition",
                "subject": {"reference": "Patient/patient-chen-001"},
                "code": {
                    "coding": [],
                    "text": condition["name"],
                },
                "clinicalStatus": {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                            "code": "active",
                        }
                    ]
                },
            }

            if condition.get("icd10_code"):
                fhir_condition["code"]["coding"].append(
                    {
                        "system": "http://hl7.org/fhir/sid/icd-10-cm",
                        "code": condition["icd10_code"],
                        "display": condition.get("icd10_description", condition["name"]),
                    }
                )

            if condition.get("onset"):
                fhir_condition["onsetDateTime"] = f"{condition['onset']}-01-01"

            result = validate_fhir_resource("Condition", fhir_condition)

            self._add_step(
                StepType.ACTION,
                f"Validating FHIR Condition: {condition['name']}",
                tool_name="validate_fhir_resource",
                tool_args={"resource_type": "Condition", "resource": fhir_condition},
                tool_result=result.model_dump(),
            )

            self.extracted_data["fhir_resources"].append(fhir_condition)
            self.extracted_data["validation_results"].append(
                {
                    "resource": f"Condition ({condition['name']})",
                    "valid": result.valid,
                    "errors": len(result.errors),
                    "warnings": len(result.warnings),
                }
            )

            status = "VALID" if result.valid else "INVALID"
            print(f"  FHIR Condition ({condition['name']}): {status}")

    def _step_build_fhir_medications(self) -> None:
        """Build FHIR MedicationStatement resources."""

        self._add_step(
            StepType.THOUGHT,
            "Building FHIR MedicationStatement resources for each active medication.",
        )

        for med in self.extracted_data["medications"]:
            fhir_med: dict[str, Any] = {
                "resourceType": "MedicationStatement",
                "status": "active",
                "subject": {"reference": "Patient/patient-chen-001"},
                "medicationCodeableConcept": {
                    "text": med["name"],
                },
                "dosage": [
                    {
                        "text": f"{med['dosage']} {med['route']} {med['frequency']}",
                        "route": {
                            "coding": [
                                {
                                    "system": "http://snomed.info/sct",
                                    "code": "26643006",
                                    "display": "Oral route",
                                }
                            ]
                        },
                    }
                ],
            }

            result = validate_fhir_resource("MedicationStatement", fhir_med)
            self.extracted_data["fhir_resources"].append(fhir_med)
            self.extracted_data["validation_results"].append(
                {
                    "resource": f"MedicationStatement ({med['name']})",
                    "valid": result.valid,
                    "errors": len(result.errors),
                }
            )

        self._add_step(
            StepType.OBSERVATION,
            f"Built and validated {len(self.extracted_data['medications'])} MedicationStatement resources.",
        )

    def _step_final_answer(self) -> None:
        """Assemble the final clinical summary."""

        # Count validation results
        total_resources = len(self.extracted_data["validation_results"])
        valid_resources = sum(
            1 for r in self.extracted_data["validation_results"] if r["valid"]
        )

        # Build final answer
        final_answer: dict[str, Any] = {
            "patient": {
                "name": "Robert Chen",
                "dob": "1958-09-12",
                "gender": "male",
                "mrn": "MRN-2024-00847",
            },
            "conditions": [
                {
                    "name": c["name"],
                    "icd10_code": c.get("icd10_code"),
                    "icd10_description": c.get("icd10_description"),
                }
                for c in self.extracted_data["conditions"]
            ],
            "medications": [
                {
                    "name": m["name"],
                    "dosage": m["dosage"],
                    "frequency": m["frequency"],
                }
                for m in self.extracted_data["medications"]
            ],
            "allergies": self.extracted_data["allergies"],
            "interactions": self.extracted_data["interactions"],
            "fhir_validation": {
                "total_resources": total_resources,
                "valid_resources": valid_resources,
                "all_valid": valid_resources == total_resources,
            },
            "clinical_alerts": [],
        }

        # Add clinical alerts
        for interaction in self.extracted_data["interactions"]:
            if interaction.get("severity") in ("major", "contraindicated"):
                final_answer["clinical_alerts"].append(
                    {
                        "type": "drug_interaction",
                        "severity": interaction["severity"],
                        "message": f"{interaction['drug_a']} + {interaction['drug_b']}: {interaction['clinical_action']}",
                    }
                )

        self.trace.final_answer = final_answer

        self._add_step(
            StepType.FINAL_ANSWER,
            f"Processing complete. {len(final_answer['conditions'])} conditions, "
            f"{len(final_answer['medications'])} medications, "
            f"{len(final_answer['interactions'])} interactions found, "
            f"{len(final_answer['clinical_alerts'])} clinical alerts.",
        )


# ===================================================================
# Main
# ===================================================================

def main() -> None:
    """Run the ReAct agent on a patient intake form."""
    agent = ClinicalReActAgent()
    result = agent.run(PATIENT_INTAKE)

    # Print agent trace
    print("\n" + "=" * 70)
    print("AGENT TRACE")
    print("=" * 70)

    for step in agent.trace.steps:
        prefix = {
            StepType.THOUGHT: "THOUGHT",
            StepType.ACTION: "ACTION ",
            StepType.OBSERVATION: "OBSERVE",
            StepType.FINAL_ANSWER: "FINAL  ",
        }[step.step_type]

        tool_info = f" [{step.tool_name}]" if step.tool_name else ""
        print(f"  [{step.step_number:2d}] {prefix}{tool_info}: {step.content}")

    # Print summary
    print(f"\n{'=' * 70}")
    print("EXECUTION SUMMARY")
    print("=" * 70)
    print(f"  Total steps: {agent.step_count}")
    print(f"  Tool calls:  {agent.trace.total_tool_calls}")
    print(f"  Tools used:  {agent.trace.tools_used}")

    # Print final answer
    print(f"\n{'=' * 70}")
    print("FINAL STRUCTURED OUTPUT")
    print("=" * 70)
    print(json.dumps(result, indent=2))

    # Print clinical alerts
    alerts = result.get("clinical_alerts", [])
    if alerts:
        print(f"\n{'=' * 70}")
        print(f"CLINICAL ALERTS ({len(alerts)})")
        print("=" * 70)
        for alert in alerts:
            print(f"  [{alert['severity'].upper()}] {alert['message']}")


if __name__ == "__main__":
    main()
