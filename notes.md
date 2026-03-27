# 4-1: Functions, Tools, and Agents -- Study Notes

## Function Calling Specification

### How It Works

OpenAI function calling provides a structured interface between the LLM and external code:

1. You define functions as JSON schemas in the API request
2. The model decides whether to call a function (and which one)
3. The model returns a `function_call` object with the function name and arguments as JSON
4. Your code executes the function and passes the result back to the model
5. The model incorporates the result into its response

### JSON Schema Definition

```json
{
  "name": "extract_medication",
  "description": "Extract medication information from clinical text",
  "parameters": {
    "type": "object",
    "properties": {
      "medication_name": {
        "type": "string",
        "description": "Generic or brand name of the medication"
      },
      "dosage": {
        "type": "string",
        "description": "Dosage amount and unit, e.g. '500mg'"
      },
      "frequency": {
        "type": "string",
        "description": "How often the medication is taken, e.g. 'twice daily'"
      },
      "route": {
        "type": "string",
        "enum": ["oral", "IV", "IM", "topical", "inhaled", "sublingual"],
        "description": "Route of administration"
      }
    },
    "required": ["medication_name"]
  }
}
```

### Key Details

- **`function_call: "auto"`** -- model decides whether to call a function
- **`function_call: "none"`** -- model must not call any function
- **`function_call: {"name": "extract_medication"}`** -- force a specific function call
- **`tool_choice`** -- newer API parameter replacing `function_call`, supports "auto", "required", "none"
- **Parallel function calling** -- model can return multiple function calls in a single response

### When Function Calling Fails

- Model generates arguments that don't match the schema (rare but happens with complex schemas)
- Model calls a function when it shouldn't (over-eager tool use)
- Model doesn't call a function when it should (under-utilization)
- Arguments are plausible but semantically wrong (e.g., wrong ICD-10 code)

**Mitigation:** Validate returned arguments against the schema before execution. Provide
clear, specific descriptions. Use `strict: true` parameter for guaranteed schema adherence.

---

## Tool Design Patterns

### LangChain Tool Structure

```python
from langchain.tools import tool

@tool
def lookup_icd10(condition: str) -> str:
    """Look up the ICD-10 code for a clinical condition.

    Use this tool when you need to find the standard ICD-10-CM code
    for a diagnosis or clinical condition mentioned in a patient note.

    Args:
        condition: The clinical condition to look up (e.g., 'type 2 diabetes')

    Returns:
        The ICD-10-CM code and official description, or 'NOT_FOUND' if
        no matching code exists.
    """
    # Implementation
```

### Design Principles

1. **Single responsibility** -- each tool does one thing well
2. **Clear descriptions** -- the description IS the prompt for when to use the tool
3. **Typed inputs** -- use Pydantic models for complex input validation
4. **Informative outputs** -- return enough context for the agent to reason about the result
5. **Graceful errors** -- return structured error messages, not exceptions
6. **Idempotent** -- calling the same tool with the same args should produce the same result

### Tool Categories for Healthcare

| Category | Examples | Notes |
|----------|----------|-------|
| Lookup | ICD-10, CPT, SNOMED, drug database | Read-only, deterministic |
| Validation | FHIR validator, schema checker | Returns pass/fail + details |
| Computation | Drug interaction, dosage calculator | Domain logic, no LLM needed |
| Retrieval | Patient history, lab results | Requires access control |
| Mutation | Write to EHR, create order | Dangerous -- needs confirmation |

### Anti-Patterns

- **God tools** that do too many things (model can't reason about when to use them)
- **Chatty tools** that return huge payloads (wastes context window)
- **Silent failures** that return empty strings on error
- **Untyped inputs** that rely on the model to format correctly

---

## ReAct Loop

### The Pattern

```
Thought: I need to extract medications from this clinical note.
Action: extract_entities(note="Patient takes metformin 500mg BID...")
Observation: {"medications": [{"name": "metformin", "dosage": "500mg", "frequency": "BID"}]}

Thought: Now I need to look up the ICD-10 code for diabetes since metformin is a diabetes medication.
Action: lookup_icd10(condition="type 2 diabetes mellitus")
Observation: {"code": "E11.9", "description": "Type 2 diabetes mellitus without complications"}

Thought: I should check for drug interactions with the other medications.
Action: check_interactions(medications=["metformin", "lisinopril"])
Observation: {"interactions": [], "status": "no_known_interactions"}

Thought: I now have all the information needed to create the clinical summary.
Final Answer: {...structured output...}
```

### Key Implementation Details

- **Max iterations:** Always set a limit (typically 5-10 for clinical tasks)
- **Stop conditions:** Define clear criteria for when the agent should stop
- **Memory:** Agent needs access to previous thoughts/observations to avoid loops
- **Streaming:** Stream intermediate steps for observability

### ReAct vs Other Agent Patterns

| Pattern | Description | Best For |
|---------|-------------|----------|
| ReAct | Interleaved reasoning and acting | General multi-step tasks |
| Plan-and-Execute | Plan all steps first, then execute | Well-defined workflows |
| Reflexion | Self-evaluate and retry | Tasks needing self-correction |
| Tool-Only | No reasoning, just tool calls | Simple lookup tasks |

For clinical intake processing, **ReAct** is the right choice because:
- Clinical notes are unpredictable in structure and content
- The agent needs to reason about what information is missing
- Each extraction step informs what to look up next
- Error recovery requires reasoning about what went wrong

---

## Error Handling in Agents

### Failure Modes

1. **Tool execution error** -- tool raises an exception
   - Mitigation: Wrap all tool calls in try/except, return structured error

2. **Invalid arguments** -- model passes wrong types or missing required fields
   - Mitigation: Pydantic validation on tool inputs, return validation error message

3. **Infinite loop** -- agent keeps calling the same tool with the same arguments
   - Mitigation: Track call history, detect repeats, force stop

4. **Hallucinated tool** -- model tries to call a tool that doesn't exist
   - Mitigation: Validate tool name before dispatch, return list of available tools

5. **Context window overflow** -- too many observations fill the context
   - Mitigation: Summarize long observations, limit tool output size

6. **Cascading errors** -- one tool failure causes subsequent tools to fail
   - Mitigation: Error isolation, partial results, graceful degradation

### Retry Strategy

```python
MAX_RETRIES = 3
RETRY_BACKOFF = [1, 2, 4]  # seconds

for attempt in range(MAX_RETRIES):
    try:
        result = tool.invoke(args)
        break
    except ToolError as e:
        if attempt < MAX_RETRIES - 1:
            time.sleep(RETRY_BACKOFF[attempt])
            # Optionally modify args based on error
        else:
            result = {"error": str(e), "attempts": MAX_RETRIES}
```

### Observability

Every agent step should log:
- Timestamp
- Step number
- Thought (reasoning)
- Action (tool name + args)
- Observation (tool result)
- Latency
- Token usage
- Error (if any)

This trace is essential for debugging clinical AI systems where you need to explain
*why* a particular output was produced.

---

## Healthcare-Specific Considerations

- **Determinism:** Use temperature=0 for all clinical extraction tasks
- **Audit trail:** Every tool call must be logged for compliance (HIPAA, FDA)
- **Validation:** Never trust LLM output for clinical codes -- always validate against
  authoritative databases
- **Human oversight:** High-risk decisions (medication changes, diagnosis codes for billing)
  should route to human review
- **Graceful degradation:** If the agent can't complete a task, it should produce a partial
  result with clear flags about what's missing, not fail silently

---

## Connection to Later Modules

- **4-2 (LangGraph):** Formalizes the ReAct loop into a state graph with explicit nodes and edges
- **4-3 (Clinical Intake Pipeline):** Applies all of these patterns in a production-like system
- **4-4 (Ollama):** Tests whether local models can handle function calling reliably
