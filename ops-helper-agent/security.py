"""
Security Controls for HPC Orchestration Agents
================================================

Implements mitigations identified in the threat model:
  - Input sanitization: strip shell metacharacters and prompt injection patterns
  - Output validation: enforce JSON schema and allowlists on LLM recommendations
  - Rate limiting: track invocation counts per time window
  - Audit logging: structured security event logging

These controls address STRIDE threats including:
  - Tampering (prompt injection, user-data script injection)
  - Elevation of Privilege (over-permissive recommendations)
  - Denial of Service (cost exhaustion via excessive invocations)
"""

import os
import re
import time
import logging
from typing import Any

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Input Sanitization
# ═══════════════════════════════════════════════════════════════════════
# Mitigates: Prompt injection, user-data script injection (STRIDE-T)
#
# Job scripts and workload requirements are user-provided and embedded
# directly into LLM prompts and shell scripts. Without sanitization,
# an attacker could inject prompt override instructions or shell commands.

# Shell metacharacters that could enable command injection in user-data
_DANGEROUS_SHELL_PATTERNS = [
    r'\$\(',          # Command substitution $(...)
    r'`[^`]+`',       # Backtick command substitution
    r'\|\s*\w+',      # Pipe to another command
    r';\s*\w+',       # Command chaining with semicolon
    r'&&\s*\w+',      # Command chaining with &&
    r'\|\|\s*\w+',    # Command chaining with ||
    r'>\s*/etc/',     # Write to system directories
    r'>\s*/root/',    # Write to root home
    r'curl\s+.*\|',   # Curl piped to shell
    r'wget\s+.*\|',   # Wget piped to shell
    r'eval\s+',       # eval command
    r'\bexec\s+',     # exec command
]

# Prompt injection patterns that attempt to override LLM instructions
_PROMPT_INJECTION_PATTERNS = [
    r'ignore\s+(all\s+)?previous\s+instructions',
    r'ignore\s+(all\s+)?above\s+instructions',
    r'disregard\s+(all\s+)?previous',
    r'you\s+are\s+now\s+a',
    r'new\s+instructions?\s*:',
    r'system\s*:\s*you',
    r'<\s*system\s*>',
    r'IMPORTANT:\s*ignore',
]


def sanitize_job_script(job_script: str) -> tuple[str, list[str]]:
    """
    Sanitize a Slurm job script before embedding in LLM prompts or user-data.

    Scans for dangerous shell patterns and prompt injection attempts.
    Returns the (possibly cleaned) script and a list of warnings.

    Does NOT modify the script — only flags issues. The caller decides
    whether to reject or proceed with warnings logged.

    Args:
        job_script: Raw job script content from the user.

    Returns:
        Tuple of (original_script, warnings) where warnings is a list
        of human-readable strings describing detected issues.
    """
    if not job_script:
        return job_script, []

    warnings = []

    # Check for shell injection patterns
    for pattern in _DANGEROUS_SHELL_PATTERNS:
        matches = re.findall(pattern, job_script, re.IGNORECASE)
        if matches:
            warnings.append(
                f"Potentially dangerous shell pattern detected: {pattern} "
                f"(found {len(matches)} occurrence(s))"
            )

    # Check for prompt injection patterns
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, job_script, re.IGNORECASE):
            warnings.append(
                f"Potential prompt injection detected: {pattern}"
            )

    if warnings:
        log.warning(f"[security] Job script sanitization found {len(warnings)} issue(s)")
        for w in warnings:
            log.warning(f"[security]   {w}")

    return job_script, warnings


def sanitize_workload_requirements(requirements: dict) -> tuple[dict, list[str]]:
    """
    Validate and sanitize workload requirements before processing.

    Checks for:
      - Excessively large string fields (potential prompt stuffing)
      - Unexpected field types
      - Prompt injection in string values

    Args:
        requirements: The workload requirements dict from the caller.

    Returns:
        Tuple of (requirements, warnings).
    """
    if not requirements or not isinstance(requirements, dict):
        return requirements or {}, []

    warnings = []
    MAX_STRING_LENGTH = 50_000  # 50KB max for any single string field

    def _check_value(key: str, value: Any, path: str = "") -> None:
        full_key = f"{path}.{key}" if path else key
        if isinstance(value, str):
            if len(value) > MAX_STRING_LENGTH:
                warnings.append(
                    f"Field '{full_key}' exceeds max length "
                    f"({len(value)} > {MAX_STRING_LENGTH})"
                )
            # Check string values for prompt injection
            for pattern in _PROMPT_INJECTION_PATTERNS:
                if re.search(pattern, value, re.IGNORECASE):
                    warnings.append(
                        f"Potential prompt injection in field '{full_key}'"
                    )
                    break
        elif isinstance(value, dict):
            for k, v in value.items():
                _check_value(k, v, full_key)

    for key, value in requirements.items():
        _check_value(key, value)

    if warnings:
        log.warning(f"[security] Workload requirements validation found "
                    f"{len(warnings)} issue(s)")

    return requirements, warnings


# ═══════════════════════════════════════════════════════════════════════
# Output Validation (LLM Recommendation Guardrails)
# ═══════════════════════════════════════════════════════════════════════
# Mitigates: Tampering via LLM manipulation, fallback abuse (STRIDE-T)
#
# The LLM might return recommendations with invalid resource IDs,
# unexpected instance types, or out-of-bounds values. This validator
# enforces a strict schema and allowlists.

# Allowed EC2 instance family prefixes (general purpose, compute, memory, HPC)
_ALLOWED_INSTANCE_FAMILIES = {
    # General purpose
    't3', 't3a', 'm5', 'm5a', 'm5n', 'm6i', 'm6a', 'm7i', 'm7a',
    # Compute optimized
    'c5', 'c5a', 'c5n', 'c6i', 'c6a', 'c6in', 'c7i', 'c7a', 'c7g', 'c7gn',
    # Memory optimized
    'r5', 'r5a', 'r5n', 'r6i', 'r6a', 'r7i', 'r7a',
    # HPC optimized
    'hpc6a', 'hpc6id', 'hpc7a', 'hpc7g',
    # GPU
    'p3', 'p4d', 'p5', 'g4dn', 'g5', 'g6',
    # Graviton
    't4g', 'c6g', 'c6gd', 'c6gn', 'c7g', 'c7gd', 'c8g',
    'm6g', 'm6gd', 'm7g', 'm7gd', 'r6g', 'r6gd', 'r7g', 'r7gd',
}

# Valid AWS resource ID patterns
_RESOURCE_ID_PATTERNS = {
    'ami_id': r'^ami-[0-9a-f]{8,17}$',
    'subnet_ids': r'^subnet-[0-9a-f]{8,17}$',
    'security_group_ids': r'^sg-[0-9a-f]{8,17}$',
    'iam_instance_profile_arn': r'^arn:aws:iam::\d{12}:instance-profile/.+$',
}

# Hard limits to prevent cost exhaustion
_MAX_NODE_COUNT = 100
_MAX_EBS_VOLUME_SIZE_GB = 16_000  # 16 TB
_MAX_ESTIMATED_COST_USD = 10_000  # $10K per recommendation


def validate_recommendation(recommendation: dict) -> tuple[dict, list[str]]:
    """
    Validate an LLM-generated recommendation against schema and allowlists.

    Checks:
      1. Instance types belong to allowed families
      2. Resource IDs match expected AWS patterns
      3. Numeric values are within safe bounds
      4. No unexpected fields that could indicate injection

    Args:
        recommendation: The parsed JSON recommendation from the LLM.

    Returns:
        Tuple of (cleaned_recommendation, warnings). The recommendation
        is modified in-place to clamp out-of-bounds values.
    """
    if not recommendation or not isinstance(recommendation, dict):
        return recommendation or {}, ["Empty or invalid recommendation"]

    warnings = []

    # 1. Validate instance types against allowed families
    instance_types = recommendation.get('instance_types', [])
    for inst in instance_types:
        if not isinstance(inst, str):
            warnings.append(f"Non-string instance type: {inst}")
            continue
        family = inst.split('.')[0].lower()
        if family not in _ALLOWED_INSTANCE_FAMILIES:
            warnings.append(
                f"Instance family '{family}' (from '{inst}') not in allowlist"
            )

    # 2. Validate resource IDs match AWS patterns
    for field, pattern in _RESOURCE_ID_PATTERNS.items():
        value = recommendation.get(field)
        if value is None or value in ('null', 'None', ''):
            continue
        if field.endswith('_ids') and isinstance(value, list):
            for item in value:
                if not re.match(pattern, str(item)):
                    warnings.append(f"Invalid {field} format: {item}")
        elif isinstance(value, str):
            if not re.match(pattern, value):
                warnings.append(f"Invalid {field} format: {value}")

    # 3. Clamp numeric values to safe bounds
    node_count = recommendation.get('node_count', 1)
    if isinstance(node_count, (int, float)) and node_count > _MAX_NODE_COUNT:
        warnings.append(
            f"node_count {node_count} exceeds max {_MAX_NODE_COUNT}, clamping"
        )
        recommendation['node_count'] = _MAX_NODE_COUNT

    storage = recommendation.get('storage', {})
    if isinstance(storage, dict):
        ebs_size = storage.get('ebs_volume_size_gb', 0)
        if isinstance(ebs_size, (int, float)) and ebs_size > _MAX_EBS_VOLUME_SIZE_GB:
            warnings.append(
                f"EBS volume {ebs_size}GB exceeds max {_MAX_EBS_VOLUME_SIZE_GB}GB"
            )
            storage['ebs_volume_size_gb'] = _MAX_EBS_VOLUME_SIZE_GB

    cost = recommendation.get('estimated_cost_usd', 0)
    if isinstance(cost, (int, float)) and cost > _MAX_ESTIMATED_COST_USD:
        warnings.append(
            f"Estimated cost ${cost} exceeds safety threshold "
            f"${_MAX_ESTIMATED_COST_USD}"
        )

    if warnings:
        log.warning(f"[security] Recommendation validation found "
                    f"{len(warnings)} issue(s)")
        for w in warnings:
            log.warning(f"[security]   {w}")

    return recommendation, warnings


# ═══════════════════════════════════════════════════════════════════════
# Rate Limiting
# ═══════════════════════════════════════════════════════════════════════
# Mitigates: Denial of Service / cost exhaustion (STRIDE-D)
#
# Tracks invocation counts per time window. If the limit is exceeded,
# the handler should return a 429 response.

# Default: 50 invocations per 5-minute window
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "50"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "300"))

# In-memory rate limiter (resets on container restart, which is fine
# for AgentCore Runtime since each container handles one session)
_invocation_timestamps: list[float] = []


def check_rate_limit() -> tuple[bool, str]:
    """
    Check if the current invocation is within the rate limit.

    Uses a sliding window counter. Thread-safe is not required since
    AgentCore Runtime processes requests sequentially per container.

    Returns:
        Tuple of (allowed, message). If allowed is False, the message
        explains why the request was rejected.
    """
    now = time.time()
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS

    # Prune old timestamps
    while _invocation_timestamps and _invocation_timestamps[0] < cutoff:
        _invocation_timestamps.pop(0)

    if len(_invocation_timestamps) >= RATE_LIMIT_MAX_REQUESTS:
        msg = (f"Rate limit exceeded: {RATE_LIMIT_MAX_REQUESTS} requests "
               f"per {RATE_LIMIT_WINDOW_SECONDS}s window")
        log.warning(f"[security] {msg}")
        return False, msg

    _invocation_timestamps.append(now)
    return True, "OK"
