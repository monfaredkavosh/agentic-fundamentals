"""
LangChain Custom Tools for Clinical Applications.

Demonstrates how to build production-quality custom tools for healthcare
agentic pipelines: drug interaction checker, ICD-10 lookup, and FHIR
resource validator. Each tool follows LangChain's tool interface and
includes proper error handling, typing, and documentation.

These tools use synthetic data so the code runs without external
dependencies or databases.

Usage:
    python custom_tools.py

Requires:
    - langchain-core (for tool decorator and base classes)
    - pydantic
"""

from __future__ import annotations

import json
from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ===================================================================
# Synthetic Clinical Databases
# ===================================================================

# ICD-10-CM code database (subset for demonstration)
ICD10_DATABASE: dict[str, dict[str, Any]] = {
    "E11.9": {
        "code": "E11.9",
        "description": "Type 2 diabetes mellitus without complications",
        "category": "Endocrine",
        "chapter": "IV",
        "billable": True,
    },
    "E11.65": {
        "code": "E11.65",
        "description": "Type 2 diabetes mellitus with hyperglycemia",
        "category": "Endocrine",
        "chapter": "IV",
        "billable": True,
    },
    "I10": {
        "code": "I10",
        "description": "Essential (primary) hypertension",
        "category": "Circulatory",
        "chapter": "IX",
        "billable": True,
    },
    "I25.10": {
        "code": "I25.10",
        "description": "Atherosclerotic heart disease of native coronary artery without angina pectoris",
        "category": "Circulatory",
        "chapter": "IX",
        "billable": True,
    },
    "J06.9": {
        "code": "J06.9",
        "description": "Acute upper respiratory infection, unspecified",
        "category": "Respiratory",
        "chapter": "X",
        "billable": True,
    },
    "M17.11": {
        "code": "M17.11",
        "description": "Primary osteoarthritis, right knee",
        "category": "Musculoskeletal",
        "chapter": "XIII",
        "billable": True,
    },
    "F32.1": {
        "code": "F32.1",
        "description": "Major depressive disorder, single episode, moderate",
        "category": "Mental",
        "chapter": "V",
        "billable": True,
    },
    "F41.1": {
        "code": "F41.1",
        "description": "Generalized anxiety disorder",
        "category": "Mental",
        "chapter": "V",
        "billable": True,
    },
    "E78.5": {
        "code": "E78.5",
        "description": "Hyperlipidemia, unspecified",
        "category": "Endocrine",
        "chapter": "IV",
        "billable": True,
    },
    "N18.3": {
        "code": "N18.3",
        "description": "Chronic kidney disease, stage 3 (moderate)",
        "category": "Genitourinary",
        "chapter": "XIV",
        "billable": True,
    },
    "R07.9": {
        "code": "R07.9",
        "description": "Chest pain, unspecified",
        "category": "Symptoms",
        "chapter": "XVIII",
        "billable": True,
    },
    "J18.9": {
        "code": "J18.9",
        "description": "Pneumonia, unspecified organism",
        "category": "Respiratory",
        "chapter": "X",
        "billable": True,
    },
}

# Condition-to-ICD10 mapping for natural language lookup
CONDITION_ALIASES: dict[str, str] = {
    "type 2 diabetes": "E11.9",
    "type 2 diabetes mellitus": "E11.9",
    "diabetes type 2": "E11.9",
    "t2dm": "E11.9",
    "diabetes with hyperglycemia": "E11.65",
    "hypertension": "I10",
    "high blood pressure": "I10",
    "essential hypertension": "I10",
    "coronary artery disease": "I25.10",
    "cad": "I25.10",
    "upper respiratory infection": "J06.9",
    "uri": "J06.9",
    "common cold": "J06.9",
    "osteoarthritis right knee": "M17.11",
    "right knee osteoarthritis": "M17.11",
    "knee arthritis": "M17.11",
    "depression": "F32.1",
    "major depressive disorder": "F32.1",
    "mdd": "F32.1",
    "anxiety": "F41.1",
    "generalized anxiety disorder": "F41.1",
    "gad": "F41.1",
    "hyperlipidemia": "E78.5",
    "high cholesterol": "E78.5",
    "chronic kidney disease": "N18.3",
    "ckd": "N18.3",
    "chest pain": "R07.9",
    "pneumonia": "J18.9",
}

# Drug interaction database (synthetic)
DRUG_INTERACTIONS: list[dict[str, Any]] = [
    {
        "drug_a": "metformin",
        "drug_b": "contrast dye",
        "severity": "major",
        "description": "Metformin should be held 48 hours before and after IV contrast administration due to risk of lactic acidosis.",
        "clinical_action": "Hold metformin 48h pre/post contrast",
    },
    {
        "drug_a": "warfarin",
        "drug_b": "aspirin",
        "severity": "major",
        "description": "Concurrent use significantly increases bleeding risk. Requires close INR monitoring.",
        "clinical_action": "Monitor INR closely, assess bleeding risk",
    },
    {
        "drug_a": "lisinopril",
        "drug_b": "potassium supplements",
        "severity": "major",
        "description": "ACE inhibitors increase potassium retention. Combined with potassium supplements, risk of hyperkalemia.",
        "clinical_action": "Monitor serum potassium levels",
    },
    {
        "drug_a": "lisinopril",
        "drug_b": "spironolactone",
        "severity": "major",
        "description": "Both drugs increase potassium levels. Combination significantly increases hyperkalemia risk.",
        "clinical_action": "Monitor potassium, consider alternative",
    },
    {
        "drug_a": "metformin",
        "drug_b": "alcohol",
        "severity": "moderate",
        "description": "Alcohol potentiates the effect of metformin on lactate metabolism, increasing lactic acidosis risk.",
        "clinical_action": "Advise patient to limit alcohol intake",
    },
    {
        "drug_a": "atorvastatin",
        "drug_b": "clarithromycin",
        "severity": "major",
        "description": "Clarithromycin inhibits CYP3A4, increasing statin levels and risk of rhabdomyolysis.",
        "clinical_action": "Use azithromycin instead or hold statin",
    },
    {
        "drug_a": "sertraline",
        "drug_b": "tramadol",
        "severity": "major",
        "description": "Both drugs increase serotonin levels. Risk of serotonin syndrome.",
        "clinical_action": "Avoid combination, use alternative analgesic",
    },
    {
        "drug_a": "aspirin",
        "drug_b": "ibuprofen",
        "severity": "moderate",
        "description": "NSAIDs can reduce the antiplatelet effect of aspirin and increase GI bleeding risk.",
        "clinical_action": "Separate doses by 2+ hours if both required",
    },
    {
        "drug_a": "metoprolol",
        "drug_b": "verapamil",
        "severity": "major",
        "description": "Both drugs slow cardiac conduction. Risk of severe bradycardia and heart block.",
        "clinical_action": "Avoid combination",
    },
    {
        "drug_a": "fluoxetine",
        "drug_b": "MAOIs",
        "severity": "contraindicated",
        "description": "Potentially fatal serotonin syndrome. Requires 5-week washout period after fluoxetine.",
        "clinical_action": "Absolutely contraindicated",
    },
]


# ===================================================================
# Tool Input/Output Models (Pydantic)
# ===================================================================

class ICD10LookupInput(BaseModel):
    """Input schema for ICD-10 lookup tool."""

    condition: str = Field(
        description="The clinical condition to look up, e.g., 'type 2 diabetes' or an ICD-10 code like 'E11.9'"
    )


class ICD10LookupResult(BaseModel):
    """Result of an ICD-10 lookup."""

    found: bool
    code: str | None = None
    description: str | None = None
    category: str | None = None
    billable: bool | None = None
    search_term: str = ""
    suggestions: list[str] = Field(default_factory=list)


class DrugInteractionInput(BaseModel):
    """Input schema for drug interaction checker."""

    medications: list[str] = Field(
        description="List of medication names to check for interactions",
        min_length=2,
    )


class InteractionResult(BaseModel):
    """A single drug interaction found."""

    drug_a: str
    drug_b: str
    severity: str
    description: str
    clinical_action: str


class DrugInteractionResult(BaseModel):
    """Result of a drug interaction check."""

    interactions_found: int
    medications_checked: list[str]
    interactions: list[InteractionResult]
    summary: str


class FHIRValidationInput(BaseModel):
    """Input schema for FHIR resource validator."""

    resource_type: str = Field(
        description="FHIR resource type, e.g., 'Patient', 'Condition', 'MedicationStatement'"
    )
    resource: dict[str, Any] = Field(
        description="The FHIR resource JSON to validate"
    )


class ValidationError(BaseModel):
    """A single validation error."""

    field: str
    message: str
    severity: str  # "error" or "warning"


class FHIRValidationResult(BaseModel):
    """Result of FHIR resource validation."""

    valid: bool
    resource_type: str
    errors: list[ValidationError]
    warnings: list[ValidationError]


# ===================================================================
# Tool Implementations
# ===================================================================

def icd10_lookup(condition: str) -> ICD10LookupResult:
    """
    Look up the ICD-10-CM code for a clinical condition.

    Use this tool when you need to find the standard ICD-10-CM code for a
    diagnosis or clinical condition mentioned in a patient note. Accepts
    either a natural language condition name or an ICD-10 code.

    Args:
        condition: The clinical condition to look up (e.g., 'type 2 diabetes')
                   or an ICD-10 code (e.g., 'E11.9').

    Returns:
        ICD10LookupResult with the code, description, and category, or
        suggestions if no exact match is found.
    """
    search = condition.strip().lower()

    # Direct code lookup
    upper_search = condition.strip().upper()
    if upper_search in ICD10_DATABASE:
        entry = ICD10_DATABASE[upper_search]
        return ICD10LookupResult(
            found=True,
            code=entry["code"],
            description=entry["description"],
            category=entry["category"],
            billable=entry["billable"],
            search_term=condition,
        )

    # Natural language lookup
    if search in CONDITION_ALIASES:
        code = CONDITION_ALIASES[search]
        entry = ICD10_DATABASE[code]
        return ICD10LookupResult(
            found=True,
            code=entry["code"],
            description=entry["description"],
            category=entry["category"],
            billable=entry["billable"],
            search_term=condition,
        )

    # Fuzzy match: check if search term is a substring of any alias
    partial_matches: list[str] = []
    for alias, code in CONDITION_ALIASES.items():
        if search in alias or alias in search:
            entry = ICD10_DATABASE[code]
            partial_matches.append(f"{code}: {entry['description']}")

    if partial_matches:
        return ICD10LookupResult(
            found=False,
            search_term=condition,
            suggestions=partial_matches[:5],
        )

    return ICD10LookupResult(
        found=False,
        search_term=condition,
        suggestions=["No matching codes found. Try a more specific condition name."],
    )


def check_drug_interactions(medications: list[str]) -> DrugInteractionResult:
    """
    Check for known drug-drug interactions among a list of medications.

    Use this tool when you have a list of medications a patient is taking
    and need to verify there are no dangerous interactions. Returns all
    known interactions with severity and recommended clinical actions.

    Args:
        medications: List of medication names (generic names preferred).

    Returns:
        DrugInteractionResult with all found interactions and a summary.
    """
    normalized = [m.strip().lower() for m in medications]
    found_interactions: list[InteractionResult] = []

    for interaction in DRUG_INTERACTIONS:
        drug_a = interaction["drug_a"].lower()
        drug_b = interaction["drug_b"].lower()

        if drug_a in normalized and drug_b in normalized:
            found_interactions.append(
                InteractionResult(
                    drug_a=interaction["drug_a"],
                    drug_b=interaction["drug_b"],
                    severity=interaction["severity"],
                    description=interaction["description"],
                    clinical_action=interaction["clinical_action"],
                )
            )

    # Build summary
    if not found_interactions:
        summary = f"No known interactions found among {len(normalized)} medications."
    else:
        major = sum(1 for i in found_interactions if i.severity in ("major", "contraindicated"))
        moderate = sum(1 for i in found_interactions if i.severity == "moderate")
        parts: list[str] = []
        if major:
            parts.append(f"{major} major")
        if moderate:
            parts.append(f"{moderate} moderate")
        summary = (
            f"Found {len(found_interactions)} interaction(s) "
            f"({', '.join(parts)}) among {len(normalized)} medications."
        )

    return DrugInteractionResult(
        interactions_found=len(found_interactions),
        medications_checked=medications,
        interactions=found_interactions,
        summary=summary,
    )


def validate_fhir_resource(
    resource_type: str, resource: dict[str, Any]
) -> FHIRValidationResult:
    """
    Validate a FHIR R4 resource against structural and content requirements.

    Use this tool when you have a FHIR resource (Patient, Condition,
    MedicationStatement, etc.) and need to verify it is structurally
    valid before writing it to a FHIR server or including it in a Bundle.

    Args:
        resource_type: The FHIR resource type (e.g., 'Patient').
        resource: The FHIR resource as a dictionary.

    Returns:
        FHIRValidationResult indicating whether the resource is valid,
        with detailed errors and warnings.
    """
    errors: list[ValidationError] = []
    warnings: list[ValidationError] = []

    # -- Common validation for all resources --------------------------------
    if "resourceType" not in resource:
        errors.append(
            ValidationError(
                field="resourceType",
                message="Missing required field 'resourceType'",
                severity="error",
            )
        )
    elif resource["resourceType"] != resource_type:
        errors.append(
            ValidationError(
                field="resourceType",
                message=f"Expected '{resource_type}', got '{resource['resourceType']}'",
                severity="error",
            )
        )

    # -- Resource-specific validation ---------------------------------------
    validators: dict[str, Any] = {
        "Patient": _validate_patient,
        "Condition": _validate_condition,
        "MedicationStatement": _validate_medication_statement,
        "AllergyIntolerance": _validate_allergy_intolerance,
        "Bundle": _validate_bundle,
    }

    validator = validators.get(resource_type)
    if validator:
        resource_errors, resource_warnings = validator(resource)
        errors.extend(resource_errors)
        warnings.extend(resource_warnings)
    else:
        warnings.append(
            ValidationError(
                field="resourceType",
                message=f"No specific validator for '{resource_type}'. Only basic checks performed.",
                severity="warning",
            )
        )

    return FHIRValidationResult(
        valid=len(errors) == 0,
        resource_type=resource_type,
        errors=errors,
        warnings=warnings,
    )


# -- Resource-specific validators ------------------------------------------

def _validate_patient(
    resource: dict[str, Any],
) -> tuple[list[ValidationError], list[ValidationError]]:
    """Validate a FHIR Patient resource."""
    errors: list[ValidationError] = []
    warnings: list[ValidationError] = []

    # Check for name
    if "name" not in resource or not resource["name"]:
        errors.append(
            ValidationError(
                field="name",
                message="Patient must have at least one name",
                severity="error",
            )
        )
    else:
        for i, name in enumerate(resource.get("name", [])):
            if "family" not in name and "text" not in name:
                warnings.append(
                    ValidationError(
                        field=f"name[{i}]",
                        message="Name should include 'family' or 'text'",
                        severity="warning",
                    )
                )

    # Check for gender
    valid_genders = {"male", "female", "other", "unknown"}
    gender = resource.get("gender")
    if gender and gender not in valid_genders:
        errors.append(
            ValidationError(
                field="gender",
                message=f"Invalid gender '{gender}'. Must be one of: {valid_genders}",
                severity="error",
            )
        )

    # Check for birthDate format
    birth_date = resource.get("birthDate")
    if birth_date:
        try:
            date.fromisoformat(birth_date)
        except (ValueError, TypeError):
            errors.append(
                ValidationError(
                    field="birthDate",
                    message=f"Invalid date format '{birth_date}'. Expected YYYY-MM-DD.",
                    severity="error",
                )
            )

    return errors, warnings


def _validate_condition(
    resource: dict[str, Any],
) -> tuple[list[ValidationError], list[ValidationError]]:
    """Validate a FHIR Condition resource."""
    errors: list[ValidationError] = []
    warnings: list[ValidationError] = []

    # subject is required
    if "subject" not in resource:
        errors.append(
            ValidationError(
                field="subject",
                message="Condition must have a 'subject' reference",
                severity="error",
            )
        )

    # code is required (what condition)
    code = resource.get("code")
    if not code:
        errors.append(
            ValidationError(
                field="code",
                message="Condition must have a 'code' with at least one coding",
                severity="error",
            )
        )
    else:
        codings = code.get("coding", [])
        if not codings:
            errors.append(
                ValidationError(
                    field="code.coding",
                    message="Condition code must include at least one coding entry",
                    severity="error",
                )
            )
        for i, coding in enumerate(codings):
            if "system" not in coding:
                warnings.append(
                    ValidationError(
                        field=f"code.coding[{i}].system",
                        message="Coding should include a system URI (e.g., 'http://hl7.org/fhir/sid/icd-10-cm')",
                        severity="warning",
                    )
                )

    # clinicalStatus
    valid_statuses = {"active", "recurrence", "relapse", "inactive", "remission", "resolved"}
    clinical_status = resource.get("clinicalStatus", {})
    if clinical_status:
        status_codings = clinical_status.get("coding", [])
        for coding in status_codings:
            if coding.get("code") and coding["code"] not in valid_statuses:
                errors.append(
                    ValidationError(
                        field="clinicalStatus",
                        message=f"Invalid clinical status '{coding['code']}'",
                        severity="error",
                    )
                )

    return errors, warnings


def _validate_medication_statement(
    resource: dict[str, Any],
) -> tuple[list[ValidationError], list[ValidationError]]:
    """Validate a FHIR MedicationStatement resource."""
    errors: list[ValidationError] = []
    warnings: list[ValidationError] = []

    # status is required
    valid_statuses = {
        "active",
        "completed",
        "entered-in-error",
        "intended",
        "stopped",
        "on-hold",
        "unknown",
        "not-taken",
    }
    status = resource.get("status")
    if not status:
        errors.append(
            ValidationError(
                field="status",
                message="MedicationStatement must have a 'status'",
                severity="error",
            )
        )
    elif status not in valid_statuses:
        errors.append(
            ValidationError(
                field="status",
                message=f"Invalid status '{status}'. Must be one of: {valid_statuses}",
                severity="error",
            )
        )

    # subject is required
    if "subject" not in resource:
        errors.append(
            ValidationError(
                field="subject",
                message="MedicationStatement must have a 'subject' reference",
                severity="error",
            )
        )

    # medication is required (either medicationCodeableConcept or medicationReference)
    has_med = (
        "medicationCodeableConcept" in resource or "medicationReference" in resource
    )
    if not has_med:
        errors.append(
            ValidationError(
                field="medication[x]",
                message="Must have either 'medicationCodeableConcept' or 'medicationReference'",
                severity="error",
            )
        )

    # dosage (recommended)
    if "dosage" not in resource:
        warnings.append(
            ValidationError(
                field="dosage",
                message="MedicationStatement should include dosage information",
                severity="warning",
            )
        )

    return errors, warnings


def _validate_allergy_intolerance(
    resource: dict[str, Any],
) -> tuple[list[ValidationError], list[ValidationError]]:
    """Validate a FHIR AllergyIntolerance resource."""
    errors: list[ValidationError] = []
    warnings: list[ValidationError] = []

    # patient is required
    if "patient" not in resource:
        errors.append(
            ValidationError(
                field="patient",
                message="AllergyIntolerance must have a 'patient' reference",
                severity="error",
            )
        )

    # code (what the patient is allergic to)
    if "code" not in resource:
        warnings.append(
            ValidationError(
                field="code",
                message="AllergyIntolerance should have a 'code' identifying the allergen",
                severity="warning",
            )
        )

    # criticality
    valid_criticality = {"low", "high", "unable-to-assess"}
    criticality = resource.get("criticality")
    if criticality and criticality not in valid_criticality:
        errors.append(
            ValidationError(
                field="criticality",
                message=f"Invalid criticality '{criticality}'. Must be one of: {valid_criticality}",
                severity="error",
            )
        )

    return errors, warnings


def _validate_bundle(
    resource: dict[str, Any],
) -> tuple[list[ValidationError], list[ValidationError]]:
    """Validate a FHIR Bundle resource."""
    errors: list[ValidationError] = []
    warnings: list[ValidationError] = []

    # type is required
    valid_types = {
        "document",
        "message",
        "transaction",
        "transaction-response",
        "batch",
        "batch-response",
        "history",
        "searchset",
        "collection",
    }
    bundle_type = resource.get("type")
    if not bundle_type:
        errors.append(
            ValidationError(
                field="type",
                message="Bundle must have a 'type'",
                severity="error",
            )
        )
    elif bundle_type not in valid_types:
        errors.append(
            ValidationError(
                field="type",
                message=f"Invalid bundle type '{bundle_type}'",
                severity="error",
            )
        )

    # entry
    entries = resource.get("entry", [])
    if not entries:
        warnings.append(
            ValidationError(
                field="entry",
                message="Bundle has no entries",
                severity="warning",
            )
        )

    for i, entry in enumerate(entries):
        if "resource" not in entry:
            errors.append(
                ValidationError(
                    field=f"entry[{i}].resource",
                    message=f"Bundle entry {i} is missing 'resource'",
                    severity="error",
                )
            )

    return errors, warnings


# ===================================================================
# Demonstration
# ===================================================================

def main() -> None:
    """Demonstrate all three clinical tools."""

    print("=" * 70)
    print("LangChain Custom Tools: Clinical Healthcare Tools")
    print("=" * 70)

    # --- Tool 1: ICD-10 Lookup -------------------------------------------
    print("\n" + "=" * 70)
    print("TOOL 1: ICD-10 Code Lookup")
    print("=" * 70)

    test_conditions = [
        "type 2 diabetes",
        "hypertension",
        "E11.65",
        "knee arthritis",
        "fibromyalgia",  # Not in our database
        "chest pain",
    ]

    for condition in test_conditions:
        result = icd10_lookup(condition)
        if result.found:
            print(f"  '{condition}' -> {result.code}: {result.description} (billable: {result.billable})")
        else:
            suggestions = ", ".join(result.suggestions) if result.suggestions else "none"
            print(f"  '{condition}' -> NOT FOUND. Suggestions: {suggestions}")

    # --- Tool 2: Drug Interaction Checker ---------------------------------
    print("\n" + "=" * 70)
    print("TOOL 2: Drug Interaction Checker")
    print("=" * 70)

    # Scenario 1: Common polypharmacy patient
    meds_1 = ["metformin", "lisinopril", "atorvastatin", "aspirin"]
    result_1 = check_drug_interactions(meds_1)
    print(f"\n  Medications: {meds_1}")
    print(f"  {result_1.summary}")
    for interaction in result_1.interactions:
        print(f"    [{interaction.severity.upper()}] {interaction.drug_a} + {interaction.drug_b}")
        print(f"      {interaction.description}")
        print(f"      Action: {interaction.clinical_action}")

    # Scenario 2: Dangerous combination
    meds_2 = ["warfarin", "aspirin", "ibuprofen"]
    result_2 = check_drug_interactions(meds_2)
    print(f"\n  Medications: {meds_2}")
    print(f"  {result_2.summary}")
    for interaction in result_2.interactions:
        print(f"    [{interaction.severity.upper()}] {interaction.drug_a} + {interaction.drug_b}")
        print(f"      {interaction.description}")
        print(f"      Action: {interaction.clinical_action}")

    # Scenario 3: Serotonin syndrome risk
    meds_3 = ["sertraline", "tramadol", "acetaminophen"]
    result_3 = check_drug_interactions(meds_3)
    print(f"\n  Medications: {meds_3}")
    print(f"  {result_3.summary}")
    for interaction in result_3.interactions:
        print(f"    [{interaction.severity.upper()}] {interaction.drug_a} + {interaction.drug_b}")
        print(f"      {interaction.description}")

    # --- Tool 3: FHIR Resource Validator ----------------------------------
    print("\n" + "=" * 70)
    print("TOOL 3: FHIR Resource Validator")
    print("=" * 70)

    # Valid Patient resource
    valid_patient: dict[str, Any] = {
        "resourceType": "Patient",
        "id": "example-patient-001",
        "name": [{"family": "Santos", "given": ["Maria"]}],
        "gender": "female",
        "birthDate": "1957-06-15",
    }
    result_p = validate_fhir_resource("Patient", valid_patient)
    print(f"\n  Valid Patient: valid={result_p.valid}, errors={len(result_p.errors)}, warnings={len(result_p.warnings)}")

    # Invalid Patient (missing name, bad gender)
    invalid_patient: dict[str, Any] = {
        "resourceType": "Patient",
        "gender": "F",  # Invalid: should be "female"
        "birthDate": "June 15, 1957",  # Invalid format
    }
    result_ip = validate_fhir_resource("Patient", invalid_patient)
    print(f"\n  Invalid Patient: valid={result_ip.valid}")
    for err in result_ip.errors:
        print(f"    ERROR: {err.field} -- {err.message}")

    # Valid Condition
    valid_condition: dict[str, Any] = {
        "resourceType": "Condition",
        "subject": {"reference": "Patient/example-patient-001"},
        "code": {
            "coding": [
                {
                    "system": "http://hl7.org/fhir/sid/icd-10-cm",
                    "code": "E11.9",
                    "display": "Type 2 diabetes mellitus without complications",
                }
            ]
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
    result_c = validate_fhir_resource("Condition", valid_condition)
    print(f"\n  Valid Condition: valid={result_c.valid}, errors={len(result_c.errors)}, warnings={len(result_c.warnings)}")

    # Invalid MedicationStatement (missing required fields)
    invalid_med: dict[str, Any] = {
        "resourceType": "MedicationStatement",
        "status": "taking",  # Invalid status
    }
    result_m = validate_fhir_resource("MedicationStatement", invalid_med)
    print(f"\n  Invalid MedicationStatement: valid={result_m.valid}")
    for err in result_m.errors:
        print(f"    ERROR: {err.field} -- {err.message}")
    for warn in result_m.warnings:
        print(f"    WARNING: {warn.field} -- {warn.message}")

    # Summary
    print("\n" + "=" * 70)
    print("TOOL DESIGN SUMMARY")
    print("=" * 70)
    print("1. Each tool has a single responsibility")
    print("2. Input/output types are Pydantic models with validation")
    print("3. Tools return structured data, not free text")
    print("4. Error cases return informative messages (NOT exceptions)")
    print("5. All data is synthetic -- production would connect to real databases")


if __name__ == "__main__":
    main()
