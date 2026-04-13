"""
HPC Debugger Agent — AI-Powered Failure Diagnosis for AWS PCS
==============================================================

This agent uses Amazon Bedrock (Claude) and LangGraph to automatically
diagnose HPC workload failures and provide actionable root cause analysis.

Architecture Overview:
  1. ANALYZE   — Feed failure details (run metadata, error logs, telemetry,
                 job script) to an LLM that returns a structured JSON diagnosis.
  2. VALIDATE  — Deterministic post-processing to sanity-check the diagnosis
                 (confidence thresholds, required fields, diagnostic IDs).

The agent also supports a second operation mode:
  - "diagnose_failure"  (default) → failure analysis via the LangGraph workflow
  - "analyze_success"             → optimization recommendations for successful runs

The agent is deployed to Amazon Bedrock AgentCore and invoked by the
orchestration service whenever a workload run completes (success or failure).
"""

import json
import os
import re
import sys
import logging
from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from langchain_aws import ChatBedrock
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from security import (
    sanitize_job_script,
    sanitize_workload_requirements,
    check_rate_limit,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# USER CONFIGURATION — Update these for your environment
# ═══════════════════════════════════════════════════════════════════════
# All user-provided settings are centralized here. Override via
# environment variables or edit the defaults directly.

# AWS region for all API calls (Bedrock)
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# Amazon Bedrock model ID for the LLM
BEDROCK_MODEL_ID = os.getenv(
    "BEDROCK_MODEL_ID", "us.anthropic.claude-3-5-sonnet-20241022-v2:0"
)


# ═══════════════════════════════════════════════════════════════════════
# Section 1: State Definition
# ═══════════════════════════════════════════════════════════════════════
# LangGraph requires a typed state dict that flows through every node.

class AgentState(TypedDict):
    """Shared state passed between every node in the LangGraph workflow."""
    messages: Annotated[Sequence[BaseMessage], "LLM conversation history"]
    run_details: dict                  # Metadata about the failed/successful run
    error_logs: str                    # Raw error log text from the workload
    telemetry: dict                    # Resource utilization metrics (CPU, mem, GPU, etc.)
    historical_failures: list          # Previous failure records for pattern detection
    diagnosis: dict                    # Output: structured failure diagnosis
    optimization_mode: str             # "cost" | "performance" | "balanced"
    optimization_recommendations: dict # Output: optimization suggestions for successful runs
    job_script_content: str            # The Slurm job script that was submitted


# ═══════════════════════════════════════════════════════════════════════
# Section 2: JSON Parsing Utilities
# ═══════════════════════════════════════════════════════════════════════
# LLMs often wrap JSON in markdown fences or embed it in explanatory
# prose.  These helpers extract valid JSON from free-text responses.

def _parse_llm_json(content: str) -> dict | None:
    """
    Extract a JSON object from the LLM's free-text response.

    Tries three progressively more lenient strategies:
      1. Extract from a ```json ... ``` fenced code block
      2. Extract from a generic ``` ... ``` fenced code block
      3. Scan for the largest valid JSON object via brace-depth matching

    Args:
        content: The raw LLM response string.

    Returns:
        A parsed dict if a valid JSON object is found, or None if all
        strategies fail.
    """
    if not content:
        return None

    # Strategy 1: ```json block
    json_block = re.search(r'```json\s*\n?(.*?)\n?\s*```', content, re.DOTALL)
    if json_block:
        try:
            return json.loads(json_block.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Strategy 2: generic ``` block
    generic_block = re.search(r'```\s*\n?(.*?)\n?\s*```', content, re.DOTALL)
    if generic_block:
        try:
            return json.loads(generic_block.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Strategy 3: brace-depth matching (find largest valid JSON object)
    best = None
    for m in re.finditer(r'\{', content):
        depth = 0
        for i in range(m.start(), len(content)):
            if content[i] == '{':
                depth += 1
            elif content[i] == '}':
                depth -= 1
                if depth == 0:
                    candidate = content[m.start():i + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            if best is None or len(candidate) > len(best[1]):
                                best = (parsed, candidate)
                    except json.JSONDecodeError:
                        pass
                    break
    return best[0] if best else None


# ═══════════════════════════════════════════════════════════════════════
# Section 3: Failure Diagnosis (Core Intelligence)
# ═══════════════════════════════════════════════════════════════════════
# This is the primary LangGraph node.  It builds a detailed prompt from
# the failure context and asks the LLM to return a structured diagnosis.
#
# The prompt encodes domain-specific diagnostic rules that guide the LLM
# through a priority-ordered decision tree:
#   Rule 0: If a Slurm job ID exists → Slurm is working, focus on the job
#   Rule 1: If the job ran on a node → infrastructure is fine
#   Rule 2: Check exit codes and state reasons
#   Rule 3: Only check Slurm/AMI issues if the job never started
#   Rule 4: Don't blindly copy historical failure patterns
#
# The auto_correctable flag is critical — it tells the orchestrator
# whether the ops-helper agent can fix the issue on retry.

def analyze_failure(state: AgentState) -> AgentState:
    """
    Analyze a workload failure and generate a structured diagnosis.

    Sends the full failure context (run details, error logs, telemetry,
    job script, historical failures) to the LLM with domain-specific
    diagnostic rules. The LLM returns a JSON diagnosis containing:
      - category: ORCHESTRATION | WORKLOAD | INFRASTRUCTURE | CONFIGURATION
      - type: RESOURCE_EXHAUSTION | TIMEOUT | DEPENDENCY_ERROR | etc.
      - root_cause: human-readable explanation
      - auto_correctable: whether the ops-helper agent can fix this on retry
      - corrective_actions: machine-actionable fix steps
      - confidence_score: 0.0–1.0

    If the LLM response can't be parsed, a safe fallback diagnosis is
    returned with confidence_score 0.0 and auto_correctable False.

    Args:
        state: The shared AgentState with run_details, error_logs, etc.

    Returns:
        Updated state with 'diagnosis' and 'messages' populated.
    """
    llm = ChatBedrock(
        model_id=BEDROCK_MODEL_ID,
        region_name=AWS_REGION,
        model_kwargs={"temperature": 0.1, "max_tokens": 4096},
    )

    # ── Build the diagnostic prompt ──
    # The prompt is intentionally detailed — it encodes the diagnostic
    # decision tree so the LLM follows a consistent reasoning process.
    prompt = f"""You are an expert HPC debugger specializing in AWS PCS and Slurm workloads. \
Analyze this workload failure and provide a detailed diagnosis.

Run Details:
{json.dumps(state['run_details'], indent=2)}

Error Logs:
{state['error_logs'][:5000]}

Telemetry Data:
{json.dumps(state['telemetry'], indent=2)}

Historical Failures (for context only — do NOT assume the current failure has the same root cause):
{json.dumps(state['historical_failures'][:3], indent=2)}

{"Job Script Content (analyze for issues and recommend fixes):" if state.get('job_script_content') else ""}
{state.get('job_script_content', '(No job script provided)')}

DIAGNOSTIC RULES — follow these in strict priority order:

RULE 0 (OVERRIDE): If the run has a non-null slurm_job_id OR job_id:
  - Slurm IS installed and working. Do NOT diagnose Slurm/AMI issues.
  - The failure is in the JOB SCRIPT or APPLICATION, not infrastructure.
  - Set category="WORKLOAD" and type="SCRIPT_ERROR" or "DEPENDENCY_ERROR".

RULE 1: Check if the job actually RAN on a node.
  - If batch_host or job_id is set → the job was dispatched. Slurm works.
  - Do NOT diagnose Slurm/Munge/node-registration issues.

RULE 2: Check the exit code and state_reason.
  - NonZeroExitCode or non-zero return_code → the job SCRIPT failed.
    Focus on: missing software, missing env vars, incorrect paths,
    short runtime with exit code 1 (usually "command not found").
  - NodeFailure or SystemFailure → infrastructure issue.

RULE 3: Only if the job NEVER started (no batch_host, no job_id):
  - THEN check for Slurm/Munge/AMI issues.

RULE 4: Historical failures are CONTEXT ONLY.
  - Each run must be diagnosed independently based on its own data.

AUTO-CORRECTABLE GUIDE:
Set auto_correctable=true when the ops-helper agent can fix on retry:
  - DEPENDENCY_ERROR: missing software can be installed via userdata
  - CONFIGURATION_ERROR: wrong instance type, insufficient resources
  - RESOURCE_EXHAUSTION: OOM, disk full → upsize instances/storage
  - TIMEOUT: under-provisioned → faster instances or more nodes
  - AMI issues: can switch to a PCS-compatible AMI

Set auto_correctable=false for:
  - IAM/permission errors (require manual policy changes)
  - Application bugs in the user's job script logic
  - Invalid input data (corrupt files, wrong format)

Return a JSON object:
{{
  "diagnostic_id": "unique-id",
  "category": "ORCHESTRATION|WORKLOAD|INFRASTRUCTURE|CONFIGURATION|SLURM_COMPATIBILITY",
  "type": "RESOURCE_EXHAUSTION|TIMEOUT|NETWORK_FAILURE|INPUT_ERROR|PERMISSION_ERROR|CONFIGURATION_ERROR|DEPENDENCY_ERROR|SLURM_NOT_INSTALLED|SLURM_MISCONFIGURED",
  "root_cause": "Clear description of what caused the failure",
  "evidence": "Specific evidence from logs/telemetry",
  "auto_correctable": true|false,
  "corrective_actions": ["action1", "action2"],
  "user_actions": ["action1", "action2"],
  "job_script_fixes": ["Specific fix for the job script"],
  "confidence_score": 0.0-1.0
}}

Be precise and actionable. Focus on helping users quickly resolve issues."""

    # ── Invoke the LLM ──
    messages = [HumanMessage(content=prompt)]
    log.info(f"Invoking Bedrock LLM for failure diagnosis ({len(prompt)} chars)...")
    response = llm.invoke(messages)
    log.info(f"LLM diagnosis response: {len(response.content)} chars")

    # ── Parse the JSON diagnosis ──
    diagnosis = _parse_llm_json(response.content)

    if diagnosis is None:
        log.warning("Failed to parse LLM diagnosis response — using fallback")
        diagnosis = {
            "diagnostic_id": f"diag-fallback-{state['run_details'].get('run_id', 'unknown')}",
            "category": "WORKLOAD",
            "type": None,
            "root_cause": "Failed to parse LLM response",
            "evidence": response.content[:500],
            "auto_correctable": False,
            "corrective_actions": [],
            "user_actions": ["Review error logs manually"],
            "confidence_score": 0.0,
        }

    # Ensure all required fields are present
    for field in ("category", "root_cause", "confidence_score"):
        diagnosis.setdefault(field, None)
    diagnosis.setdefault("auto_correctable", False)

    state['diagnosis'] = diagnosis
    state['messages'] = messages + [response]
    return state


# ═══════════════════════════════════════════════════════════════════════
# Section 4: Diagnosis Validation
# ═══════════════════════════════════════════════════════════════════════
# Deterministic post-processing to sanity-check the LLM's diagnosis.
# This is the "guardrails" pattern — the LLM does the creative analysis,
# and we enforce structural correctness afterward.

def validate_diagnosis(state: AgentState) -> AgentState:
    """
    Validate and enrich the LLM-generated diagnosis.

    Performs two checks:
      1. If confidence_score < 0.3, prepends a warning to user_actions
         recommending manual review.
      2. Ensures a unique diagnostic_id is assigned (generates a UUID
         if the LLM didn't provide one).

    Args:
        state: The shared AgentState with a populated 'diagnosis'.

    Returns:
        Updated state with the validated diagnosis.
    """
    diagnosis = state['diagnosis']

    # Flag low-confidence diagnoses for human review
    if diagnosis.get('confidence_score', 0) < 0.3:
        actions = diagnosis.setdefault('user_actions', [])
        actions.insert(0, "Low confidence diagnosis — manual review recommended")

    # Ensure a unique diagnostic ID exists
    if not diagnosis.get('diagnostic_id'):
        import uuid
        diagnosis['diagnostic_id'] = f"diag-{uuid.uuid4()}"

    state['diagnosis'] = diagnosis
    return state


# ═══════════════════════════════════════════════════════════════════════
# Section 5: Success Analysis & Optimization
# ═══════════════════════════════════════════════════════════════════════
# When a workload succeeds, the debugger agent can still add value by
# analyzing resource utilization telemetry and recommending optimizations
# for future runs (right-sizing instances, enabling EFA, etc.).

def analyze_success(state: AgentState) -> AgentState:
    """
    Analyze a successful run and recommend optimizations for future runs.

    Sends actual telemetry data (CPU, memory, GPU utilization, network
    throughput, disk I/O) to the LLM along with the optimization mode.
    The LLM identifies over-provisioned or under-provisioned resources
    and returns structured recommendations.

    Optimization modes:
      - cost:        Find over-provisioned resources to reduce spend.
      - performance: Find bottlenecks to improve runtime.
      - balanced:    Balance cost and performance trade-offs.

    The response includes:
      - optimization_opportunities: specific areas for improvement
      - recommended_changes: concrete instance/storage/networking changes
      - estimated_improvements: projected cost/performance impact

    Args:
        state: The shared AgentState with run_details and telemetry.

    Returns:
        Updated state with 'optimization_recommendations' populated.
    """
    llm = ChatBedrock(
        model_id=BEDROCK_MODEL_ID,
        region_name=AWS_REGION,
        model_kwargs={"temperature": 0.2, "max_tokens": 4096},
    )

    optimization_mode = state.get('optimization_mode', 'balanced')

    prompt = f"""You are an expert HPC performance analyst. Analyze this SUCCESSFUL workload \
run and provide optimization recommendations for future runs.

Run Details:
{json.dumps(state['run_details'], indent=2)}

Telemetry Data (actual resource utilization):
{json.dumps(state['telemetry'], indent=2)}

Optimization Mode: {optimization_mode}
- cost: Minimize cost while maintaining performance
- performance: Maximize performance regardless of cost
- balanced: Balance cost and performance

Analyze the ACTUAL telemetry to identify optimization opportunities:
- CPU utilization: Are cores underutilized or overutilized?
- Memory usage: Is memory over-provisioned or near capacity?
- GPU utilization: Are GPUs being used efficiently?
- Network throughput: Is inter-node communication a bottleneck?
- Disk I/O: Is storage performance adequate?

Return a JSON object:
{{
  "recommendation_id": "unique-id",
  "optimization_opportunities": [
    {{
      "area": "COMPUTE|MEMORY|GPU|NETWORKING|STORAGE|COST",
      "current_state": "Description of current resource usage",
      "opportunity": "Specific optimization opportunity",
      "impact": "Expected impact (e.g., '20% cost reduction')",
      "confidence": 0.0-1.0
    }}
  ],
  "recommended_changes": {{
    "instance_types": ["c5.4xlarge"],
    "node_count": 2,
    "networking.efa_enabled": true,
    "storage.ebs_volume_size_gb": 100
  }},
  "estimated_improvements": {{
    "cost_reduction_percent": 0,
    "performance_improvement_percent": 0,
    "runtime_reduction_minutes": 0
  }},
  "reasoning": "Explanation based on actual telemetry data",
  "priority": "HIGH|MEDIUM|LOW",
  "confidence_score": 0.0-1.0
}}"""

    # ── Invoke the LLM ──
    messages = [HumanMessage(content=prompt)]
    log.info(f"Invoking Bedrock LLM for success analysis ({len(prompt)} chars)...")
    response = llm.invoke(messages)
    log.info(f"LLM optimization response: {len(response.content)} chars")

    # ── Parse the JSON recommendations ──
    recommendations = _parse_llm_json(response.content)

    if recommendations is None or not isinstance(recommendations, dict):
        log.warning("Failed to parse LLM optimization response — using fallback")
        recommendations = {
            "recommendation_id": f"opt-fallback-{state['run_details'].get('run_id', 'unknown')}",
            "optimization_opportunities": [],
            "recommended_changes": {},
            "estimated_improvements": {
                "cost_reduction_percent": 0,
                "performance_improvement_percent": 0,
                "runtime_reduction_minutes": 0,
            },
            "reasoning": "Failed to parse agent response",
            "priority": "LOW",
            "confidence_score": 0.0,
        }
    else:
        # Ensure required fields with sensible defaults
        import uuid
        recommendations.setdefault('recommendation_id', f"opt-{uuid.uuid4()}")
        recommendations.setdefault('confidence_score', 0.5)
        recommendations.setdefault('priority', 'MEDIUM')
        recommendations.setdefault('optimization_opportunities', [])
        recommendations.setdefault('recommended_changes', {})
        recommendations.setdefault('estimated_improvements', {
            "cost_reduction_percent": 0,
            "performance_improvement_percent": 0,
            "runtime_reduction_minutes": 0,
        })
        recommendations.setdefault('reasoning', '')
        log.info(f"Parsed {len(recommendations.get('optimization_opportunities', []))} "
                 f"optimization opportunities")

    state['optimization_recommendations'] = recommendations
    state['messages'] = messages + [response]
    return state


# ═══════════════════════════════════════════════════════════════════════
# Section 6: LangGraph Workflow & Handler
# ═══════════════════════════════════════════════════════════════════════
# The failure diagnosis workflow is a simple 2-node DAG:
#
#   analyze → validate → END
#
# Success analysis is invoked directly (not via the graph) since it's
# a single-step operation with no validation needed.

def create_debugger_agent():
    """
    Build and compile the LangGraph workflow for failure diagnosis.

    Constructs a two-node directed acyclic graph (DAG):

      [analyze_failure] → [validate_diagnosis] → END

    Note: analyze_success is called directly by the handler, not via
    the graph, since it's a standalone single-step operation.

    Returns:
        A compiled LangGraph runnable that accepts an AgentState dict and
        returns the final state with a populated 'diagnosis' field.
    """
    workflow = StateGraph(AgentState)

    # Add nodes (failure diagnosis path only)
    workflow.add_node("analyze", analyze_failure)
    workflow.add_node("validate", validate_diagnosis)

    # Wire the edges
    workflow.set_entry_point("analyze")
    workflow.add_edge("analyze", "validate")
    workflow.add_edge("validate", END)

    return workflow.compile()


def handler(event, context):
    """
    Lambda-style entry point for Amazon Bedrock AgentCore Runtime.

    Two operations:
      1. "diagnose_failure" (default) — run the full diagnosis graph
      2. "analyze_success"            — optimization recommendations

    Expected event format for failure diagnosis:
      {
          "operation": "diagnose_failure",
          "run_details": {...},
          "error_logs": "...",
          "telemetry": {...},
          "historical_failures": [...],
          "job_script_content": "..."
      }

    Expected event format for success analysis:
      {
          "operation": "analyze_success",
          "run_details": {...},
          "telemetry": {...},
          "optimization_mode": "cost|performance|balanced"
      }

    Args:
        event: The invocation payload (dict or JSON string).
        context: Lambda context (unused, present for interface compatibility).

    Returns:
        A dict with statusCode and JSON body containing the diagnosis
        or optimization recommendations.
    """
    log.info(f"Handler invoked: {json.dumps(event)[:500]}")

    try:
        # ── Security: Rate limiting (mitigates cost exhaustion / DoS) ──
        allowed, rate_msg = check_rate_limit()
        if not allowed:
            return {"statusCode": 429, "body": json.dumps({"error": rate_msg})}

        operation = event.get("operation", "diagnose_failure")

        # ── Security: Input sanitization (mitigates prompt injection) ──
        job_script = event.get("job_script_content", "")
        if job_script:
            _, script_warnings = sanitize_job_script(job_script)
            if script_warnings:
                log.warning(f"[security] Job script has {len(script_warnings)} "
                            f"warning(s) — proceeding with caution")

        if operation == "analyze_success":
            # ── Success analysis (single-step, no graph) ──
            initial_state = {
                "messages": [],
                "run_details": event.get("run_details", {}),
                "error_logs": "",
                "telemetry": event.get("telemetry", {}),
                "historical_failures": [],
                "diagnosis": {},
                "optimization_mode": event.get("optimization_mode", "balanced"),
                "optimization_recommendations": {},
                "job_script_content": "",
            }
            result = analyze_success(initial_state)
            return {
                "statusCode": 200,
                "body": json.dumps(result['optimization_recommendations']),
            }

        else:
            # ── Failure diagnosis (full graph) ──
            agent = create_debugger_agent()
            initial_state = {
                "messages": [],
                "run_details": event.get("run_details", {}),
                "error_logs": event.get("error_logs", ""),
                "telemetry": event.get("telemetry", {}),
                "historical_failures": event.get("historical_failures", []),
                "diagnosis": {},
                "optimization_mode": "balanced",
                "optimization_recommendations": {},
                "job_script_content": event.get("job_script_content", ""),
            }
            result = agent.invoke(initial_state)
            return {
                "statusCode": 200,
                "body": json.dumps(result['diagnosis']),
            }

    except Exception as e:
        log.error(f"Agent failed: {e}", exc_info=True)
        operation = event.get("operation", "diagnose_failure")

        if operation == "analyze_success":
            return {
                "statusCode": 500,
                "body": json.dumps({
                    "recommendation_id": "error-fallback",
                    "optimization_opportunities": [],
                    "recommended_changes": {},
                    "estimated_improvements": {
                        "cost_reduction_percent": 0,
                        "performance_improvement_percent": 0,
                        "runtime_reduction_minutes": 0,
                    },
                    "reasoning": f"Agent execution failed: {str(e)}",
                    "priority": "LOW",
                    "confidence_score": 0.0,
                }),
            }
        else:
            return {
                "statusCode": 500,
                "body": json.dumps({
                    "error": str(e),
                    "diagnostic_id": "error-fallback",
                    "category": "WORKLOAD",
                    "root_cause": f"Agent execution failed: {str(e)}",
                    "auto_correctable": False,
                    "confidence_score": 0.0,
                }),
            }


# ── Local testing ──
if __name__ == "__main__":
    test_event = {
        "operation": "diagnose_failure",
        "run_details": {
            "run_id": "run-test-123",
            "workload_id": "wl-test",
            "status": "FAILED",
            "error_message": "Instance type not available",
        },
        "error_logs": "ERROR: The requested instance type c5.24xlarge is not available in us-east-1a",
        "telemetry": {"cpu_usage": 0, "memory_usage": 0},
        "historical_failures": [],
    }
    result = handler(test_event, None)
    print(json.dumps(json.loads(result['body']), indent=2))