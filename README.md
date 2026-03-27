# Agentic Fundamentals: Functions, Tools, and ReAct Agents

Building blocks of agentic AI systems for clinical healthcare -- function calling, custom tool design, and the ReAct (Reasoning + Acting) agent loop. These mechanisms transform a passive LLM into an active system that can query databases, validate data, check drug interactions, and orchestrate multi-step clinical workflows.

## Architecture

### Function Calling Flow

The OpenAI function calling API provides a structured interface between the LLM and external code. Instead of parsing free-text with regex, you define JSON schemas and the model returns structured calls that your code executes deterministically.

![Function Calling Flow](docs/images/function_calling_flow.png)

The model receives the clinical note and available function schemas, selects the appropriate function, generates structured arguments, and your code executes the call. The result feeds back to the model for further reasoning.

### Clinical Tool Ecosystem

Three custom tools built with LangChain's tool interface, each with a single responsibility, typed inputs via Pydantic, and informative error handling.

![Tool Ecosystem](docs/images/tool_ecosystem.png)

| Tool | Input | Output | Use Case |
|------|-------|--------|----------|
| **ICD-10 Lookup** | condition name (str) | code, description, category | Map diagnoses to billing codes |
| **Drug Interaction Checker** | medications (list) | interactions, severity, actions | Safety check for polypharmacy |
| **FHIR Validator** | resource_type, resource | valid (bool), errors, warnings | Validate before writing to EHR |

### ReAct Agent Loop

The ReAct pattern interleaves reasoning and acting. The agent thinks about what to do, calls a tool, observes the result, and repeats until the task is complete.

![ReAct Agent Loop](docs/images/react_loop.png)

For clinical intake processing, this loop extracts entities from the note, looks up ICD-10 codes for each condition, checks drug interactions across all medications, builds FHIR resources, and validates them -- each step informed by the results of the previous step.

### Extraction Results

Entity counts from processing a clinical note through the function calling pipeline. The model extracts medications (active and discontinued), diagnoses (with validated ICD-10 codes), allergies (with risk stratification), and risk factors.

![Extraction Results](docs/images/extraction_results.png)

## Project Structure

```
12-agentic-fundamentals/
├── examples/
│   ├── function_calling.py      # OpenAI function calling for clinical extraction
│   ├── custom_tools.py          # ICD-10 lookup, drug interaction, FHIR validator
│   └── react_agent.py           # ReAct agent processing patient intake
├── inputs/
│   ├── patient_intake.json      # Structured intake form (8 medications, 6 conditions)
│   └── clinical_note.txt        # Free-text clinical note for extraction
├── outputs/
│   ├── extracted_entities.json   # Entities from function calling (6 meds, 5 dx, 3 allergies)
│   ├── tool_results.json         # Results from agent tool calls (17 tool calls)
│   └── agent_trace.json          # Full ReAct reasoning trace (22 steps)
├── scripts/
│   └── generate_figures.py       # Generates all diagrams
├── docs/images/                  # Generated figures
├── notes.md                      # Detailed study notes
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Key Concepts

### 1. Function Calling Eliminates Parsing Fragility

Structured JSON output is deterministic and schema-validated. The model returns `{"name": "metformin", "dosage": "1000mg", "route": "oral"}` instead of free-text you have to parse with regex. Use `strict: true` for guaranteed schema adherence.

### 2. Tool Descriptions Are Prompts

The description you give a tool is what the LLM uses to decide when to call it. Poor descriptions lead to incorrect tool selection. Each tool should have a single responsibility with clear documentation of when to use it.

### 3. Agents Need Guardrails

Maximum iterations (5-10 for clinical tasks), timeout limits, cost caps, and structured error reporting prevent runaway agent loops. Every tool call is logged for HIPAA compliance.

### 4. Observation Quality Determines Agent Quality

If a tool returns unhelpful error messages, the agent cannot recover. Tools should return structured data with informative error messages, not bare exceptions.

## Running the Examples

```bash
pip install -r requirements.txt

# Function calling demonstration
python examples/function_calling.py

# Custom clinical tools
python examples/custom_tools.py

# ReAct agent processing intake form
python examples/react_agent.py

# Regenerate figures
python scripts/generate_figures.py
```

All examples use simulated LLM responses so they run without an API key while preserving the exact request/response structure of the real APIs.

## Healthcare Considerations

- **Determinism:** Temperature 0 for all clinical extraction tasks
- **Audit trail:** Every tool call logged with timestamp, args, result, and latency
- **Validation:** Never trust LLM output for clinical codes -- always validate against authoritative databases
- **Human oversight:** High-risk decisions (medication changes, billing codes) route to human review
- **Graceful degradation:** Partial results with clear flags about what is missing, never silent failure

## License

MIT License -- see [LICENSE](LICENSE).
