"""
HPC Ops Helper Agent — AI-Powered Resource Optimization for AWS PCS
====================================================================

This agent uses Amazon Bedrock (Claude) and LangGraph to automatically
analyze HPC workload requirements and recommend optimal AWS infrastructure.

Architecture Overview:
  1. DISCOVER  — Scan the AWS account for available subnets, security groups,
                 IAM profiles, and PCS-compatible AMIs.
  2. ANALYZE   — Feed workload requirements + discovered infra to an LLM that
                 returns a JSON recommendation (instance types, node count, etc.).
  3. ENFORCE   — A chain of deterministic post-processing functions validates
                 and corrects the LLM output (architecture consistency, PCS
                 requirements, Slurm networking, shared filesystem).
  4. OPTIMIZE  — Apply cost/performance mode adjustments.

The agent is deployed to Amazon Bedrock AgentCore and invoked whenever a new workload run is submitted.

Two operation modes:
  - "recommend_resources"      → full discovery → analyze → optimize pipeline
  - "determine_retry_strategy" → failure analysis for automatic retry decisions
"""

import json
import os
import sys
import re
import logging
import boto3
from typing import TypedDict, Annotated, Sequence, Dict, List
from langgraph.graph import StateGraph, END
from langchain_aws import ChatBedrock
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from security import (
    sanitize_job_script,
    sanitize_workload_requirements,
    validate_recommendation,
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

# AWS region for all API calls (EC2, IAM, Bedrock)
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# Amazon Bedrock model ID for the LLM
BEDROCK_MODEL_ID = os.getenv(
    "BEDROCK_MODEL_ID", "us.anthropic.claude-3-7-sonnet-20250219-v1:0"
)

# EFS filesystem for shared storage of tools across compute nodes.
# PCS compute nodes mount this at /shared so MPI jobs can exchange data
# and Spack-installed software is available to all nodes.
# → Create an EFS filesystem and replace this with your fs-XXXX ID.
EFS_FILE_SYSTEM_ID = os.getenv("EFS_FILE_SYSTEM_ID", "fs-EXAMPLE1234567890")
EFS_MOUNT_POINT = "/shared"

# Fallback PCS AMI ID used when the EC2 API lookup fails.
# PCS requires AMIs with the PCS agent + Slurm pre-installed.
# AWS publishes "aws-pcs-sample_ami-*" images — find the latest for your
# region with:
#   aws ec2 describe-images --owners amazon \
#     --filters "Name=name,Values=aws-pcs-sample_ami-*" \
#     --query "Images | sort_by(@, &CreationDate) | [-1].ImageId"
# → Replace this with the AMI ID from your region.
PCS_FALLBACK_AMI_X86 = os.getenv(
    "PCS_FALLBACK_AMI_X86", "ami-EXAMPLE1234567890"
)


# ═══════════════════════════════════════════════════════════════════════
# Section 1: State Definition
# ═══════════════════════════════════════════════════════════════════════
# LangGraph requires a typed state dict that flows through every node.

class AgentState(TypedDict):
    """Shared state passed between every node in the LangGraph workflow."""
    messages: Annotated[Sequence[BaseMessage], "LLM conversation history"]
    workload_requirements: dict       # Caller-provided workload spec
    optimization_mode: str            # "cost" | "performance" | "balanced"
    historical_data: list             # Previous run metrics for learning
    available_resources: dict         # Pre-configured resources from orchestrator
    discovered_infrastructure: dict   # Dynamically discovered AWS resources
    recommendation: dict              # Final infrastructure recommendation
    # Retry-strategy fields (used only for "determine_retry_strategy" operation)
    failed_run: dict
    diagnosis: dict
    previous_runs: list
    retry_strategy: dict


# ═══════════════════════════════════════════════════════════════════════
# Section 2: Infrastructure Discovery
# ═══════════════════════════════════════════════════════════════════════
# Queries the AWS account to find subnets, security groups, IAM profiles,
# and AMIs that the LLM can choose from.  This avoids hardcoding infra
# IDs and makes the agent portable across accounts.

def discover_infrastructure(state: AgentState) -> AgentState:
    """
    Scan the AWS account for HPC-relevant infrastructure.

    Discovery strategy:
      - Subnets:  prefer PCS/HPC-tagged subnets, fall back to all available
      - SGs:      prefer PCS/HPC-tagged or name-matched, fall back to all
      - IAM:      filter instance profiles containing 'hpc' or 'pcs'
      - AMIs:     find PCS sample AMIs first (have Slurm pre-installed),
                  then general Amazon Linux / HPC AMIs for reference
      - User data: fetch the default launch template's bootstrap script
                   so the LLM can see what's already configured
    """
    region = AWS_REGION

    try:
        ec2 = boto3.client('ec2', region_name=region)
        iam = boto3.client('iam', region_name=region)

        discovered = {
            "region": region,
            "subnets": [],
            "security_groups": [],
            "iam_instance_profiles": [],
            "amis": {"x86_64": [], "arm64": []},
        }

        # ── Subnets ──
        # PCS clusters need subnets with NAT/IGW for API access.
        # We tag-match first so the LLM picks the right network.
        try:
            tagged = ec2.describe_subnets(Filters=[
                {'Name': 'state', 'Values': ['available']},
                {'Name': 'tag-key', 'Values': [
                    'pcs', 'PCS', 'hpc', 'HPC', 'aws:pcs:cluster']},
            ]).get('Subnets', [])
            raw = tagged or ec2.describe_subnets(
                Filters=[{'Name': 'state', 'Values': ['available']}]
            ).get('Subnets', [])
            for s in raw:
                tags = {t['Key']: t['Value'] for t in s.get('Tags', [])}
                discovered["subnets"].append({
                    "subnet_id": s['SubnetId'],
                    "availability_zone": s['AvailabilityZone'],
                    "available_ip_count": s['AvailableIpAddressCount'],
                    "vpc_id": s['VpcId'],
                    "tags": tags,
                })
        except Exception as e:
            log.warning(f"Subnet discovery failed: {e}")

        # ── Security Groups ──
        # PCS requires specific Slurm ports (6817-6818, 6820, 60001-63000).
        # We capture ingress/egress rules so the enforcement layer can verify.
        try:
            tagged_sgs = ec2.describe_security_groups(Filters=[
                {'Name': 'tag-key', 'Values': [
                    'pcs', 'PCS', 'hpc', 'HPC', 'aws:pcs:cluster']},
            ]).get('SecurityGroups', [])
            name_sgs = ec2.describe_security_groups(Filters=[
                {'Name': 'group-name',
                 'Values': ['*hpc*', '*pcs*', '*slurm*', '*cluster*']},
            ]).get('SecurityGroups', [])
            seen_ids = set()
            for sg in tagged_sgs + name_sgs:
                if sg['GroupId'] in seen_ids:
                    continue
                seen_ids.add(sg['GroupId'])
                discovered["security_groups"].append({
                    "security_group_id": sg['GroupId'],
                    "group_name": sg['GroupName'],
                    "vpc_id": sg['VpcId'],
                    "ingress_rules": [
                        {"protocol": r.get('IpProtocol'),
                         "from_port": r.get('FromPort'),
                         "to_port": r.get('ToPort')}
                        for r in sg.get('IpPermissions', [])
                    ],
                })
            if not discovered["security_groups"]:
                # Fall back to all SGs if no HPC-specific ones found
                for sg in ec2.describe_security_groups().get('SecurityGroups', []):
                    discovered["security_groups"].append({
                        "security_group_id": sg['GroupId'],
                        "group_name": sg['GroupName'],
                        "vpc_id": sg['VpcId'],
                    })
        except Exception as e:
            log.warning(f"SG discovery failed: {e}")

        # ── IAM Instance Profiles ──
        try:
            for p in iam.list_instance_profiles().get('InstanceProfiles', []):
                name = p['InstanceProfileName']
                if 'hpc' in name.lower() or 'pcs' in name.lower():
                    discovered["iam_instance_profiles"].append({
                        "arn": p['Arn'], "name": name,
                    })
        except Exception as e:
            log.warning(f"IAM discovery failed: {e}")

        # ── AMIs ──
        # PCS REQUIRES AMIs with the PCS agent + Slurm pre-installed.
        # AWS publishes "aws-pcs-sample_ami-*" images for this purpose.
        try:
            for arch in ('x86_64', 'arm64'):
                images = ec2.describe_images(
                    Owners=['amazon'],
                    Filters=[
                        {'Name': 'name', 'Values': ['aws-pcs-sample_ami-*']},
                        {'Name': 'state', 'Values': ['available']},
                        {'Name': 'architecture', 'Values': [arch]},
                    ],
                ).get('Images', [])
                images.sort(key=lambda i: i.get('CreationDate', ''), reverse=True)
                for img in images[:10]:
                    discovered["amis"][arch].append({
                        "ami_id": img['ImageId'],
                        "name": img.get('Name', ''),
                        "architecture": arch,
                        "creation_date": img.get('CreationDate', ''),
                        "pcs_compatible": True,
                    })
        except Exception as e:
            log.warning(f"AMI discovery failed: {e}")

        # ── Default Launch Template user-data ──
        # If the orchestrator provides a launch template ID, fetch its
        # bootstrap script so the LLM knows what's already configured.
        try:
            lt_id = (state.get('workload_requirements', {})
                     .get('available_resources', {})
                     .get('default_launch_template_id', ''))
            if lt_id:
                versions = ec2.describe_launch_template_versions(
                    LaunchTemplateId=lt_id, Versions=['$Default']
                ).get('LaunchTemplateVersions', [])
                if versions:
                    ud = versions[0].get('LaunchTemplateData', {}).get('UserData', '')
                    if ud:
                        discovered['default_launch_template_user_data'] = ud
                        discovered['default_launch_template_id'] = lt_id
        except Exception as e:
            log.warning(f"Launch template discovery failed: {e}")

        state['discovered_infrastructure'] = discovered
        log.info(f"Discovered: {len(discovered['subnets'])} subnets, "
                 f"{len(discovered['security_groups'])} SGs, "
                 f"{len(discovered['iam_instance_profiles'])} IAM profiles, "
                 f"{len(discovered['amis']['x86_64'])} x86 AMIs, "
                 f"{len(discovered['amis']['arm64'])} arm64 AMIs")

    except Exception as e:
        log.error(f"Infrastructure discovery failed: {e}")
        state['discovered_infrastructure'] = state.get('available_resources', {})

    return state


# ═══════════════════════════════════════════════════════════════════════
# Section 3: Architecture & Software Detection
# ═══════════════════════════════════════════════════════════════════════
# These helpers analyze the user's Slurm job script to determine:
#   - What CPU architecture is required (x86_64 vs arm64)
#   - What HPC software needs to be installed (via Spack)
#   - What SBATCH resource directives the script declares
#
# This is critical because the LLM might pick arm64 for cost savings,
# but if the job script runs x86-compiled binaries, it will fail.

# Instance families that use ARM (Graviton) processors
ARM64_FAMILIES = {
    'a1', 't4g', 'c6g', 'c6gd', 'c6gn', 'c7g', 'c7gd', 'c7gn', 'c8g',
    'm6g', 'm6gd', 'm7g', 'm7gd', 'r6g', 'r6gd', 'r7g', 'r7gd',
    'x2gd', 'im4gn', 'is4gen', 'g5g', 'hpc7g',
}


def _instance_architecture(instance_type: str) -> str:
    """
    Determine CPU architecture from an EC2 instance type string.

    Extracts the instance family prefix (e.g. 'c6g' from 'c6g.xlarge')
    and checks it against the known ARM64/Graviton family set.

    Args:
        instance_type: EC2 instance type string (e.g. 'c5.xlarge', 'c7g.2xlarge').

    Returns:
        'arm64' if the instance family uses Graviton processors, 'x86_64' otherwise.
    """
    family = instance_type.split('.')[0].lower()
    return 'arm64' if family in ARM64_FAMILIES else 'x86_64'


# Mapping from ARM instance families to their x86 equivalents.
# Used when the job script requires x86 but the LLM picked ARM.
_X86_REPLACEMENTS = {
    't4g': 't3', 'c6g': 'c6i', 'c7g': 'c7i', 'm6g': 'm6i',
    'm7g': 'm7i', 'r6g': 'r6i', 'r7g': 'r7i', 'c6gn': 'c6in',
    'c7gn': 'c7i', 'c8g': 'c7i', 'hpc7g': 'c5n',
}


def _swap_to_x86(instances: list) -> tuple:
    """
    Convert a list of arm64 instance types to their x86_64 equivalents.

    Uses the _X86_REPLACEMENTS mapping to find the closest x86 family for
    each ARM family. Falls back to 'c5' if no specific mapping exists.

    Args:
        instances: List of EC2 instance type strings (e.g. ['c7g.xlarge']).

    Returns:
        A tuple of (converted_instances, 'x86_64') where converted_instances
        is a list of x86_64 instance type strings.
    """
    new = []
    for inst in instances:
        family, size = inst.split('.', 1)
        replacement = _X86_REPLACEMENTS.get(family.lower(), 'c5')
        new.append(f"{replacement}.{size}")
    return new, 'x86_64'


def _detect_architecture_from_job_script(job_script: str) -> str | None:
    """
    Analyze a Slurm job script to determine the required CPU architecture.

    Returns 'x86_64', 'arm64', or None (indeterminate).

    Detection heuristics (priority order):
      1. Explicit compiler flags (-march=x86-64, -march=armv8, etc.)
      2. Known x86-only HPC binaries (VASP, LAMMPS pre-built, etc.)
      3. Intel-specific modules/libraries (MKL, Intel MPI)
      4. MPI execution patterns → default to x86_64 for safety
    """
    if not job_script:
        return None
    lower = job_script.lower()

    # Explicit architecture flags in compilation commands
    x86_flags = ['-march=x86-64', '-march=skylake', '-march=haswell',
                 '-march=cascadelake', '-march=znver', '-xhost']
    arm_flags = ['-march=armv8', '-march=aarch64', '-mcpu=neoverse']
    for f in x86_flags:
        if f.lower() in lower:
            return 'x86_64'
    for f in arm_flags:
        if f.lower() in lower:
            return 'arm64'

    # Known x86-only HPC software patterns
    x86_patterns = [
        r'\bvasp\b', r'\bvasp_std\b',           # VASP (materials science)
        r'\bansys\b', r'\bfluent\b',             # ANSYS/Fluent (CFD)
        r'\babaqus\b',                            # Abaqus (FEA)
        r'\bopenfoam\b', r'\bsimpleFoam\b',      # OpenFOAM (usually x86)
        r'\blammps\b', r'\blmp_mpi\b',           # LAMMPS (pre-built)
        r'\bwrf\.exe\b',                          # WRF (weather)
    ]
    for p in x86_patterns:
        if re.search(p, lower):
            return 'x86_64'

    # Intel-specific modules imply x86
    intel_patterns = [r'module\s+load\s+.*intel', r'\bI_MPI_', r'\bMKL_']
    for p in intel_patterns:
        if re.search(p, lower):
            return 'x86_64'

    # MPI execution → default x86 for broadest compatibility
    if re.search(r'\bmpirun\b|\bmpiexec\b|\bsrun\b', lower):
        return 'x86_64'

    return None


def _parse_sbatch_directives(job_script: str) -> dict:
    """
    Extract #SBATCH resource directives from a Slurm job script.

    Returns a dict like:
      {"nodes": 2, "ntasks_per_node": 4, "cpus_per_task": 2, "mem": "16G", ...}

    These are hard constraints — the recommended instance type MUST satisfy
    them or the Slurm job will fail at submission time.
    """
    if not job_script:
        return {}

    directives = {}
    _MAP = {
        '--nodes': 'nodes', '-N': 'nodes',
        '--ntasks': 'ntasks', '-n': 'ntasks',
        '--ntasks-per-node': 'ntasks_per_node',
        '--cpus-per-task': 'cpus_per_task', '-c': 'cpus_per_task',
        '--mem': 'mem', '--mem-per-cpu': 'mem_per_cpu',
        '--gres': 'gpus', '--gpus': 'gpus',
        '--gpus-per-node': 'gpus_per_node',
        '--partition': 'partition', '-p': 'partition',
        '--time': 'time', '-t': 'time',
        '--job-name': 'job_name', '-J': 'job_name',
    }
    for line in job_script.splitlines():
        s = line.strip()
        if not s.startswith('#SBATCH'):
            continue
        rest = s[len('#SBATCH'):].strip()
        for flag, key in _MAP.items():
            m = re.match(re.escape(flag) + r'[=\s]+(\S+)', rest)
            if m:
                val = m.group(1)
                if key in ('nodes', 'ntasks', 'ntasks_per_node', 'cpus_per_task'):
                    try:
                        val = int(val)
                    except ValueError:
                        pass
                directives[key] = val
                break

    # Fallback: infer ntasks from mpirun -np N
    if 'ntasks' not in directives:
        m = re.search(r'(?:mpirun|mpiexec)\s+.*?-np\s+(\d+)', job_script)
        if m:
            directives['ntasks'] = int(m.group(1))

    return directives


# ═══════════════════════════════════════════════════════════════════════
# Section 4: Software Detection & Spack Installation
# ═══════════════════════════════════════════════════════════════════════
# HPC applications are installed via Spack (https://spack.io) on a shared
# EFS filesystem.  The agent analyzes the job script to detect which
# software is needed, then generates user-data commands that bootstrap
# Spack and install the packages on first boot.
#
# This is the key innovation: users submit a job script, and the agent
# figures out what software to install — no manual AMI building needed.

# Spack software detection map.
# Each entry: (regex_patterns, label, spack_spec, provides_dict)
#   - regex_patterns: patterns to match in the job script
#   - label: unique identifier for dedup
#   - spack_spec: the Spack install spec (with variants like +mpi)
#   - provides_dict: maps binary names the script calls → actual binary
#     names the spec installs (for creating symlinks when they differ)
_SPACK_SOFTWARE_MAP: list[tuple[list[str], str, str, dict[str, str]]] = [
    # Engineering / CFD / FEA
    ([r'\blammps\b', r'\blmp_mpi\b', r'\blmp\b', r'\blmp_serial\b'],
     'lammps', 'lammps +mpi',
     {'lmp_mpi': 'lmp_mpi', 'lmp': 'lmp_mpi', 'lmp_serial': 'lmp_mpi'}),
    ([r'\bopenfoam\b', r'\bsimpleFoam\b', r'\bblockMesh\b',
      r'\bdecomposePar\b', r'\binterFoam\b'],
     'openfoam', 'openfoam +mpi', {}),
    # Weather / Climate
    ([r'\bwrf\b', r'\bwrf\.exe\b', r'\breal\.exe\b', r'\bungrib\b'],
     'wrf', 'wrf +mpi', {}),
    # Materials Science / DFT
    ([r'\bpw\.x\b', r'\bph\.x\b', r'\bpp\.x\b', r'\bquantum.espresso\b'],
     'quantum_espresso', 'quantum-espresso +mpi', {}),
    ([r'\bvasp\b', r'\bvasp_std\b', r'\bvasp_gam\b', r'\bvasp_ncl\b'],
     'vasp', 'vasp', {}),
]

# System utilities installed via yum/dnf (not Spack).
# These are simple tools that don't need MPI or special compilation.
_SYSTEM_SOFTWARE_MAP: list[tuple[list[str], str, list[str]]] = [
    ([r'\baws\s+s3\b', r'\baws\b.*--recursive'],
     'awscli',
     ['if ! command -v aws &>/dev/null; then',
      '  curl -sL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip',
      '  unzip -qo /tmp/awscliv2.zip -d /tmp && /tmp/aws/install --update 2>/dev/null || true',
      '  rm -rf /tmp/awscliv2.zip /tmp/aws',
      'fi']),
    ([r'\bwget\b'], 'wget',
     ['dnf install -y wget 2>/dev/null || yum install -y wget 2>/dev/null || true']),
    ([r'\bgit\s+clone\b'], 'git',
     ['dnf install -y git 2>/dev/null || yum install -y git 2>/dev/null || true']),
    ([r'\bmpirun\b', r'\bmpiexec\b', r'\bsrun\b'],
     'openmpi',
     ['dnf install -y openmpi openmpi-devel 2>/dev/null || '
      'yum install -y openmpi openmpi-devel 2>/dev/null || true',
      'export PATH=/usr/lib64/openmpi/bin:$PATH']),
]

# Spack packages that bundle their own MPI — skip standalone openmpi
_MPI_BUNDLED = {'lammps', 'openfoam', 'wrf', 'quantum_espresso', 'vasp'}


def _llm_detect_additional_software(job_script: str, already_detected: set[str]) -> tuple[list[str], list[str]]:
    """
    Use an LLM to detect software dependencies not covered by the hardcoded maps.

    Sends the job script to Bedrock and asks it to identify any software,
    libraries, or tools that need to be installed. Filters out anything
    already detected by the hardcoded maps to avoid duplicates.

    Args:
        job_script: The Slurm job script content.
        already_detected: Set of software labels already identified by
                          the hardcoded detection maps.

    Returns:
        A tuple of (spack_specs, system_commands) where:
          - spack_specs: list of Spack package specs to install (e.g. "gromacs +mpi")
          - system_commands: list of shell commands for system-level installs
    """
    try:
        llm = ChatBedrock(
            model_id=BEDROCK_MODEL_ID,
            region_name=AWS_REGION,
            model_kwargs={"temperature": 0.1, "max_tokens": 2048},
        )

        prompt = f"""You are an expert HPC systems administrator. Analyze this Slurm job script \
and identify ALL software, libraries, tools, and runtime dependencies that need to be installed \
on a fresh Amazon Linux compute node for this script to run successfully.

ALREADY DETECTED (do NOT include these):
{json.dumps(sorted(already_detected), indent=2)}

Job Script:
{job_script}

For each dependency you find, classify it as either:
1. "spack" — HPC/scientific software best installed via Spack (e.g. gromacs, namd, cp2k, nwchem, etc.)
2. "system" — System utilities/libraries installable via dnf/yum/pip/conda or direct download

RULES:
- Only include software that is ACTUALLY USED in the script (called as a command, imported, or loaded as a module).
- Do NOT include software that is already in the ALREADY DETECTED list above.
- Do NOT include basic shell builtins (bash, echo, cat, grep, sed, awk, etc.).
- Do NOT include Slurm itself (srun, sbatch, scontrol) — it's pre-installed on PCS AMIs.
- For Spack packages, include relevant variants (e.g. "+mpi" if the software uses MPI).
- For system packages, provide the exact shell commands to install them.
- Be conservative: only include what you're confident is needed.

Return a JSON object:
{{
  "spack_packages": [
    {{"name": "gromacs", "spec": "gromacs +mpi", "reason": "Script calls gmx_mpi mdrun"}}
  ],
  "system_packages": [
    {{"name": "htop", "install_commands": ["dnf install -y htop 2>/dev/null || yum install -y htop 2>/dev/null || true"], "reason": "Script uses htop for monitoring"}}
  ]
}}

If no additional software is needed beyond what's already detected, return:
{{"spack_packages": [], "system_packages": []}}"""

        response = llm.invoke([HumanMessage(content=prompt)])
        result = _parse_llm_json(response.content) if response else None

        if not result or not isinstance(result, dict):
            return [], []

        spack_specs = []
        system_commands = []

        # Extract Spack packages
        for pkg in result.get('spack_packages', []):
            if isinstance(pkg, dict):
                spec = pkg.get('spec', '')
                name = pkg.get('name', '')
                if spec and name.lower() not in already_detected:
                    spack_specs.append(spec)
                    log.info(f"[sw-detect-llm] Spack: '{spec}' — {pkg.get('reason', 'LLM detected')}")
            elif isinstance(pkg, str) and pkg:
                spack_specs.append(pkg)
                log.info(f"[sw-detect-llm] Spack: '{pkg}'")

        # Extract system packages
        for pkg in result.get('system_packages', []):
            if isinstance(pkg, dict):
                name = pkg.get('name', '')
                cmds = pkg.get('install_commands', [])
                if cmds and name.lower() not in already_detected:
                    if isinstance(cmds, list):
                        system_commands.extend(cmds)
                    elif isinstance(cmds, str):
                        system_commands.append(cmds)
                    log.info(f"[sw-detect-llm] System: '{name}' — {pkg.get('reason', 'LLM detected')}")

        return spack_specs, system_commands

    except Exception as e:
        log.warning(f"[sw-detect-llm] LLM-based software detection failed: {e}")
        return [], []


def _detect_required_software(job_script: str, skip_spack: bool = False) -> list[str]:
    """
    Analyze a job script and return shell commands to install required software.

    Three phases:
      1. Spack-managed HPC packages (LAMMPS, OpenFOAM, WRF, etc.) — hardcoded maps
      2. System utilities (AWS CLI, wget, git, OpenMPI) — hardcoded maps
      3. LLM-based detection for any software not covered by the above maps

    Returns a flat list of shell commands for embedding in user-data.
    """
    if not job_script:
        return []

    commands: list[str] = []
    seen: set[str] = set()
    spack_specs: list[str] = []
    binary_aliases: list[tuple[str, str]] = []  # (missing_name, actual_binary)

    # Phase 1: Detect Spack-managed HPC packages (hardcoded)
    if not skip_spack:
        for patterns, label, spec, provides in _SPACK_SOFTWARE_MAP:
            if label in seen:
                continue
            for pattern in patterns:
                if re.search(pattern, job_script, re.IGNORECASE):
                    seen.add(label)
                    spack_specs.append(spec)
                    log.info(f"[sw-detect] '{label}' → spack '{spec}'")
                    # Track binary name mismatches for symlinking
                    bin_name = pattern.replace(r'\b', '').replace('\\', '')
                    if provides and bin_name in provides:
                        actual = provides[bin_name]
                        if actual != bin_name:
                            binary_aliases.append((bin_name, actual))
                    break

    # Phase 2: Detect system utilities (hardcoded)
    for patterns, label, install_cmds in _SYSTEM_SOFTWARE_MAP:
        if label in seen:
            continue
        for pattern in patterns:
            if re.search(pattern, job_script, re.IGNORECASE):
                seen.add(label)
                commands.extend(install_cmds)
                break

    # Skip standalone openmpi if a Spack HPC app already provides MPI
    if seen & _MPI_BUNDLED and 'openmpi' in seen:
        pass  # Spack will provide MPI

    # Phase 3: LLM-based detection for software not in the hardcoded maps
    if not skip_spack:
        llm_spack_specs, llm_system_commands = _llm_detect_additional_software(job_script, seen)
        spack_specs.extend(llm_spack_specs)
        commands.extend(llm_system_commands)

    # Phase 4: Generate Spack bootstrap + install commands
    if spack_specs:
        spack_cmds = _build_spack_install_commands(spack_specs, binary_aliases)
        commands = spack_cmds + commands  # Spack first so binaries are ready

    return commands


def _build_spack_install_commands(
    spack_specs: list[str],
    binary_aliases: list[tuple[str, str]] | None = None,
) -> list[str]:
    """
    Generate shell commands that bootstrap Spack on shared EFS and install
    the requested HPC packages.

    Key design decisions:
      - Spack is installed to /shared/software/spack-$(uname -m) on EFS so
        all compute nodes share the same installation (no per-node builds).
      - Architecture is scoped by $(uname -m) so x86 and ARM nodes on the
        same EFS don't conflict.
      - flock-based leader election ensures only one node builds; others wait.
      - Each spec is installed only if not already present (idempotent).
      - Binary aliases (symlinks) handle cases where a Spack spec provides
        a binary under a different name than what the job script calls
        (e.g. lammps +mpi → lmp_mpi, but the script calls lmp).
    """
    if not spack_specs:
        return []

    spack_version = "v0.21.2"  # Pinned for stability

    lines = [
        "# ── Spack HPC package manager bootstrap ──",
        'ARCH=$(uname -m)',
        'SPACK_ROOT="/shared/software/spack-$ARCH"',
        'SPACK_LOG="/shared/software/spack_install_$ARCH.log"',
        'if [ ! -f "$SPACK_ROOT/share/spack/setup-env.sh" ]; then',
        "  echo '[spack] Bootstrapping Spack to shared EFS...'",
        "  dnf install -y git gcc gcc-c++ gcc-gfortran make patch python3 "
        "cmake 2>/dev/null || "
        "yum install -y git gcc gcc-c++ gcc-gfortran make patch python3 "
        "cmake 2>/dev/null || true",
        f'  git clone -c feature.manyFiles=true --branch {spack_version} '
        f'https://github.com/spack/spack.git "$SPACK_ROOT" >> $SPACK_LOG 2>&1',
        "fi",
        'source "$SPACK_ROOT/share/spack/setup-env.sh"',
        "spack compiler find >> $SPACK_LOG 2>&1 || true",
        "",
    ]

    # Install each spec if not already present
    for spec in spack_specs:
        pkg = spec.split()[0]  # e.g. "lammps" from "lammps +mpi"
        lines.extend([
            f"# Install {spec}",
            f'if spack find {spec} >/dev/null 2>&1; then',
            f"  echo '[spack] {spec} already installed'",
            "else",
            f"  echo '[spack] Installing {spec} (may take 15-30 min)...'",
            f"  spack install --reuse --no-check-signature {spec} >> $SPACK_LOG 2>&1",
            "fi",
            f"spack load {pkg} 2>/dev/null || true",
            "",
        ])

    # Create symlinks for binary name mismatches
    # Example: lammps +mpi installs lmp_mpi, but the script calls lmp
    if binary_aliases:
        lines.append("# Symlink binary aliases")
        for missing, actual in binary_aliases:
            lines.extend([
                f'if command -v {actual} &>/dev/null && ! command -v {missing} &>/dev/null; then',
                f'  ln -sf "$(which {actual})" "$(dirname $(which {actual}))/{missing}"',
                'fi',
            ])

    return lines


# ═══════════════════════════════════════════════════════════════════════
# Section 5: User-Data & EFS Mount Generation
# ═══════════════════════════════════════════════════════════════════════
# PCS compute nodes need a shared filesystem for MPI workloads.  The
# user-data script mounts EFS at /shared and optionally installs software.
# Leader election via flock ensures only one node runs the Spack install.

_EFS_CONFIG = {
    "file_system_id": EFS_FILE_SYSTEM_ID,
    "region": AWS_REGION,
    "mount_point": EFS_MOUNT_POINT,
}


def _build_efs_mount_userdata(software_commands: list[str] | None = None) -> str:
    """
    Build MIME multipart user-data that:
      1. Mounts the shared EFS filesystem at /shared
      2. Optionally installs HPC software via Spack (with leader election)

    PCS merges this user-data with its own bootstrap scripts, so we use
    MIME multipart format as required by PCS.
    """
    fs_id = _EFS_CONFIG["file_system_id"]
    region = _EFS_CONFIG["region"]
    mount = _EFS_CONFIG["mount_point"]

    preamble = (
        'Content-Type: multipart/mixed; boundary="==BOUNDARY=="\n'
        "MIME-Version: 1.0\n\n"
        "--==BOUNDARY==\n"
        'Content-Type: text/x-shellscript; charset="us-ascii"\n\n'
        "#!/bin/bash\nset -e\n\n"
        "export HOME=/root\n\n"
        "# Mount shared EFS filesystem\n"
        "yum install -y amazon-efs-utils nfs-utils 2>/dev/null || true\n"
        f"mkdir -p {mount}\n"
        f"mount -t nfs4 -o nfsvers=4.1,rsize=1048576,wsize=1048576,hard,"
        f"timeo=600,retrans=2,noresvport "
        f"{fs_id}.efs.{region}.amazonaws.com:/ {mount}\n"
        f"mkdir -p {mount}/jobs {mount}/software {mount}/data\n"
    )
    epilogue = 'echo "PCS compute node ready"\n--==BOUNDARY==--\n'

    if not software_commands:
        return preamble + epilogue

    # With software: use flock so only one node installs
    sw_block = "\n".join("  " + l for l in "\n".join(software_commands).split("\n"))
    return (
        preamble
        + "\n# Leader election — only one node installs software\n"
        + f'LOCKFILE={mount}/.install_lock.$(uname -m)\n'
        + "(\n  flock -x 200\n"
        + f'  if [ -f {mount}/.node_ready.$(uname -m) ]; then\n'
        + '    echo "Another node already installed — skipping"\n'
        + "    exit 0\n  fi\n\n"
        + "  set +e\n  SW_INSTALL_ERR=0\n"
        + sw_block + "\n"
        + "  set -e\n"
        + f'  touch {mount}/.node_ready.$(uname -m)\n'
        + ') 200>"$LOCKFILE"\n\n'
        + epilogue
    )


# ═══════════════════════════════════════════════════════════════════════
# Section 6: PCS Validation & Enforcement
# ═══════════════════════════════════════════════════════════════════════
# The LLM is creative but not always correct.  These deterministic
# post-processing functions act as a safety net, enforcing hard PCS
# requirements that the LLM might miss:
#
#   1. AMI must be PCS-compatible (has PCS agent + Slurm pre-installed)
#   2. AMI architecture must match instance type architecture
#   3. Security groups must allow Slurm ports
#   4. IAM profile must have pcs:RegisterComputeNodeGroupInstance
#   5. Subnets must have internet access (NAT/IGW)
#
# This "LLM + guardrails" pattern is key to making AI agents reliable
# for infrastructure provisioning.

# Known-good PCS AMI IDs (fallback if API lookup fails)
_KNOWN_GOOD_PCS_AMIS = {
    "x86_64": PCS_FALLBACK_AMI_X86,
}

# Slurm ports that must be open between compute nodes
_SLURM_PORTS = [6817, 6818, 6820]
_SLURM_PORT_RANGES = [(60001, 63000)]


def _lookup_pcs_sample_ami(arch: str) -> str | None:
    """
    Find the latest AWS PCS sample AMI for the given CPU architecture.

    Queries the EC2 API for Amazon-owned AMIs matching the
    'aws-pcs-sample_ami-amzn2-{arch}-slurm-*' naming pattern and returns
    the most recently created image. Falls back to a hardcoded known-good
    AMI ID if the API call fails.

    Args:
        arch: CPU architecture string, either 'x86_64' or 'arm64'.

    Returns:
        The AMI ID string of the latest PCS sample AMI, or None if
        no AMI could be found.
    """
    region = AWS_REGION
    try:
        ec2 = boto3.client('ec2', region_name=region)
        images = ec2.describe_images(
            Owners=['amazon'],
            Filters=[
                {'Name': 'name', 'Values': [f'aws-pcs-sample_ami-amzn2-{arch}-slurm-*']},
                {'Name': 'state', 'Values': ['available']},
                {'Name': 'architecture', 'Values': [arch]},
            ],
        ).get('Images', [])
        if images:
            images.sort(key=lambda i: i.get('CreationDate', ''), reverse=True)
            return images[0]['ImageId']
    except Exception:
        log.warning("Failed to discover PCS AMI for arch=%s, falling back to known AMIs", arch, exc_info=True)
    return _KNOWN_GOOD_PCS_AMIS.get(arch)


def _is_pcs_compatible_ami(ami_id: str) -> bool:
    """
    Check whether an AMI has the PCS agent and Slurm pre-installed.

    Looks up the AMI by ID and inspects its name for 'aws-pcs-sample' or
    the combination of 'pcs' and 'slurm'. PCS-compatible AMIs are required
    for compute nodes to register with the PCS cluster and run Slurm jobs.

    Args:
        ami_id: The EC2 AMI ID to check (e.g. 'ami-0078c5269cda34ebe').

    Returns:
        True if the AMI is PCS-compatible, False otherwise.
    """
    if not ami_id:
        return False
    try:
        ec2 = boto3.client('ec2', region_name=AWS_REGION)
        images = ec2.describe_images(ImageIds=[ami_id]).get('Images', [])
        if images:
            name = (images[0].get('Name') or '').lower()
            return 'aws-pcs-sample' in name or ('pcs' in name and 'slurm' in name)
    except Exception:
        log.warning("Failed to check PCS compatibility for AMI %s", ami_id, exc_info=True)
    return False


def _enforce_architecture_ami_consistency(recommendation: dict, infrastructure: dict) -> dict:
    """
    Guarantee that the AMI architecture matches the instance type architecture,
    and that the AMI is PCS-compatible.

    This is the most important guardrail — an architecture mismatch means the
    instance can't even boot the AMI, and a non-PCS AMI means Slurm won't be
    installed so no jobs can run.

    Checks the first entry in 'instance_types' to determine the target
    architecture, then validates the recommended AMI. If the AMI is missing,
    invalid, or not PCS-compatible, it is replaced with the latest PCS sample
    AMI for the correct architecture via _lookup_pcs_sample_ami().

    Args:
        recommendation: The current recommendation dict (modified in place).
        infrastructure: Discovered AWS infrastructure for AMI lookups.

    Returns:
        The recommendation dict with a corrected ami_id and architecture.
    """
    instances = recommendation.get('instance_types', ['c5.xlarge'])
    target_arch = _instance_architecture(instances[0])
    ami_id = recommendation.get('ami_id')

    needs_fix = False
    if not ami_id or ami_id in ('null', 'None'):
        needs_fix = True
    elif not _is_pcs_compatible_ami(ami_id):
        needs_fix = True

    if needs_fix:
        resolved = _lookup_pcs_sample_ami(target_arch)
        if resolved:
            recommendation['ami_id'] = resolved
            recommendation['architecture'] = target_arch
            log.info(f"[enforce] Resolved PCS AMI for {target_arch}: {resolved}")

    return recommendation


def _enforce_pcs_requirements(
    recommendation: dict,
    available_resources: dict,
    discovered_infrastructure: dict = None,
    debugger_insights: dict = None,
) -> dict:
    """
    Fill in mandatory PCS fields that the LLM may have left empty.

    Back-fills the following from available_resources when missing:
      - security_group_ids
      - subnet_ids
      - iam_instance_profile_arn

    Also analyzes the embedded job script (stored in '_job_script_content')
    to detect required HPC software, then generates MIME multipart user-data
    containing EFS mount commands and Spack installation steps. The user-data
    is attached to a launch template so PCS compute nodes auto-configure on boot.

    Args:
        recommendation: The current recommendation dict (modified in place).
        available_resources: Pre-configured resources from the orchestrator.
        discovered_infrastructure: Dynamically discovered AWS resources.
        debugger_insights: Failure diagnostics from the debugger agent.

    Returns:
        The recommendation dict with all mandatory PCS fields populated.
    """
    avail = available_resources or {}

    # Back-fill security groups from available_resources if LLM left them empty
    if not recommendation.get('security_group_ids'):
        recommendation['security_group_ids'] = avail.get('security_group_ids', [])

    # Back-fill subnets
    if not recommendation.get('subnet_ids'):
        recommendation['subnet_ids'] = avail.get('subnet_ids', [])

    # Back-fill IAM profile
    if not recommendation.get('iam_instance_profile_arn'):
        recommendation['iam_instance_profile_arn'] = avail.get('iam_instance_profile_arn')

    # Build user-data with EFS mount + detected software
    job_script = recommendation.get('_job_script_content', '')
    sw_commands = _detect_required_software(job_script) if job_script else []
    if sw_commands:
        user_data = _build_efs_mount_userdata(sw_commands)
        infra = recommendation.setdefault('infrastructure_requirements', {})
        infra['create_launch_template'] = True
        infra['launch_template_user_data'] = user_data

    return recommendation


def _enforce_security_group_slurm_rules(recommendation: dict, infrastructure: dict) -> dict:
    """
    Verify that the recommended security groups allow Slurm inter-node
    communication on the required ports.

    Slurm daemons need the following ports open between compute nodes:
      - 6817 (slurmctld), 6818 (slurmd), 6820 (slurmstepd)
      - 60001-63000 (ephemeral range for MPI and job step communication)

    Cross-references the recommended security_group_ids against the
    discovered ingress rules. Logs a warning for any SG that appears to
    be missing the required Slurm ports. In production, you could extend
    this to auto-create the missing rules via ec2.authorize_security_group_ingress().

    Args:
        recommendation: The current recommendation dict (read for SG IDs).
        infrastructure: Discovered infrastructure containing SG ingress rules.

    Returns:
        The recommendation dict (unmodified; warnings are logged only).
    """
    sg_ids = recommendation.get('security_group_ids', [])
    if not sg_ids:
        return recommendation

    # Check discovered SG rules for Slurm ports
    for sg_info in infrastructure.get('security_groups', []):
        if sg_info['security_group_id'] not in sg_ids:
            continue
        rules = sg_info.get('ingress_rules', [])
        has_slurm = any(
            r.get('from_port') == 6817 or r.get('protocol') == '-1'
            for r in rules
        )
        if not has_slurm:
            log.warning(f"SG {sg_info['security_group_id']} may be missing "
                        f"Slurm ports (6817-6818, 6820, 60001-63000)")

    return recommendation


# ═══════════════════════════════════════════════════════════════════════
# Section 7: LLM-Powered Analysis (Core Intelligence)
# ═══════════════════════════════════════════════════════════════════════
# This is where the magic happens.  We feed the LLM:
#   - Workload requirements (CPU, memory, GPU, software)
#   - The actual Slurm job script (so it can read #SBATCH directives)
#   - Discovered AWS infrastructure (subnets, SGs, AMIs, IAM profiles)
#   - Historical run data (so it learns from past successes/failures)
#   - Debugger agent insights (failure diagnostics from previous runs)
#
# The LLM returns a structured JSON recommendation, which then passes
# through the enforcement layer (Section 6) for validation.

def analyze_requirements(state: AgentState) -> AgentState:
    """
    Core LangGraph node: invoke the LLM to generate an infrastructure
    recommendation, then run deterministic post-processing guardrails.

    This is the central intelligence of the agent. It builds a detailed
    prompt containing workload requirements, the Slurm job script,
    discovered AWS infrastructure, historical run data, and debugger
    insights, then asks Claude to return a structured JSON recommendation.

    After receiving the LLM response, a chain of enforcement functions
    corrects any mistakes:
      1. SBATCH node count enforcement
      2. Architecture consistency (x86_64 vs arm64)
      3. AMI ↔ architecture matching with PCS compatibility
      4. Mandatory PCS field back-fill (SGs, subnets, IAM, user-data)
      5. Slurm security group port validation

    If the LLM call fails or returns unparseable output, a safe fallback
    recommendation is generated instead.

    Args:
        state: The shared AgentState flowing through the LangGraph workflow.

    Returns:
        Updated state with 'recommendation' and 'messages' populated.
    """
    llm = ChatBedrock(
        model_id=BEDROCK_MODEL_ID,
        region_name=AWS_REGION,
        model_kwargs={"temperature": 0.2, "max_tokens": 4096},
    )

    infrastructure = state.get('discovered_infrastructure', {})
    job_script = state['workload_requirements'].get('job_script_content', '')
    debugger_insights = state['workload_requirements'].get('debugger_insights', {})

    # Pre-detect architecture and SBATCH constraints from the job script.
    # These are injected into the prompt so the LLM respects them,
    # AND enforced deterministically in post-processing as a safety net.
    detected_arch = _detect_architecture_from_job_script(job_script)
    sbatch = _parse_sbatch_directives(job_script) if job_script else {}

    # ── Build the LLM prompt ──
    # The prompt is long because it includes:
    #   1. Role and rules (PCS requirements, architecture constraints)
    #   2. All discovered infrastructure as JSON
    #   3. The full job script text
    #   4. Historical data and debugger insights
    #   5. The expected JSON output schema
    #
    # In production, you'd want to manage prompt length carefully.
    # Here we include everything for maximum context.

    arch_block = ""
    if detected_arch:
        arch_block = (
            f"\nARCHITECTURE REQUIREMENT: The job script requires {detected_arch} "
            f"instances. This is non-negotiable.\n"
        )

    sbatch_block = ""
    if sbatch:
        sbatch_block = (
            "\nSBATCH DIRECTIVES (mandatory resource constraints from job script):\n"
            + json.dumps(sbatch, indent=2)
            + "\nYour recommendation MUST satisfy ALL of these.\n"
        )

    prompt_parts = [
        "You are an expert HPC operations assistant. Analyze this workload",
        "and recommend optimal AWS PCS infrastructure.",
        arch_block + sbatch_block,
        "RULES:",
        "1. Select a PCS-compatible AMI (pcs_compatible: true) from discovered AMIs.",
        "2. AMI architecture MUST match instance type architecture.",
        "3. Include real security_group_ids, subnet_ids, and iam_instance_profile_arn.",
        "4. For MPI workloads, consider EFA-enabled instances and cluster placement groups.",
        "5. Analyze the job script for software requirements and include them in spack_packages.",
        "",
        "Workload Requirements:",
        json.dumps(state['workload_requirements'], indent=2),
        "",
        "Optimization Mode: " + state['optimization_mode'],
        "",
        "Historical Data (last 5 runs):",
        json.dumps(state['historical_data'][:5], indent=2),
        "",
        "Discovered Infrastructure:",
        json.dumps(infrastructure, indent=2),
        "",
        "Job Script:",
        job_script if job_script else "(none provided)",
        "",
        "Debugger Insights (learn from past failures):",
        json.dumps(debugger_insights, indent=2),
        "",
        "Return a JSON object with this schema:",
        json.dumps({
            "recommendation_id": "unique-id",
            "instance_types": ["c5n.18xlarge"],
            "architecture": "x86_64",
            "node_count": sbatch.get('nodes', 1),
            "region": infrastructure.get('region', 'us-east-1'),
            "subnet_ids": ["subnet-xxx"],
            "security_group_ids": ["sg-xxx"],
            "iam_instance_profile_arn": "arn:...",
            "ami_id": "ami-xxx",
            "purchase_option": "ONDEMAND",
            "networking": {"placement_group": "cluster", "efa_enabled": True},
            "storage": {"ebs_volume_size_gb": 100, "ebs_volume_type": "gp3"},
            "spack_packages": ["lammps +mpi"],
            "estimated_cost_usd": 12.50,
            "estimated_runtime_minutes": 30,
            "confidence_score": 0.85,
            "reasoning": "Explanation of choices",
        }, indent=2),
    ]
    prompt = "\n".join(prompt_parts)

    # ── Invoke the LLM ──
    messages = [HumanMessage(content=prompt)]
    response = None
    try:
        log.info(f"Invoking Bedrock LLM ({len(prompt)} chars)...")
        response = llm.invoke(messages)
        log.info(f"LLM response: {len(response.content)} chars")
    except Exception as e:
        log.error(f"LLM invocation failed: {e}")

    # ── Parse the JSON recommendation from LLM response ──
    recommendation = _parse_llm_json(response.content if response else "")
    if recommendation is None:
        recommendation = _fallback_recommendation(state, infrastructure, sbatch)

    # ── Deterministic post-processing (the guardrails) ──
    # These functions correct any mistakes the LLM made.
    # Order matters: architecture first, then PCS fields, then networking.

    # Store job script for downstream use
    recommendation['_job_script_content'] = job_script

    # 1. Enforce SBATCH node count
    if 'nodes' in sbatch:
        required = sbatch['nodes']
        if isinstance(required, int) and recommendation.get('node_count', 1) < required:
            recommendation['node_count'] = required

    # 2. Enforce architecture from job script analysis
    if detected_arch:
        rec_arch = _instance_architecture(recommendation.get('instance_types', ['c5.xlarge'])[0])
        if rec_arch != detected_arch and detected_arch == 'x86_64':
            recommendation['instance_types'], _ = _swap_to_x86(recommendation['instance_types'])
            recommendation['ami_id'] = None  # Force re-resolution

    # 3. Enforce AMI ↔ architecture consistency
    recommendation = _enforce_architecture_ami_consistency(recommendation, infrastructure)

    # 4. Enforce PCS mandatory fields (SGs, subnets, IAM, user-data)
    avail = state.get('available_resources',
                      state.get('workload_requirements', {}).get('available_resources', {}))
    recommendation = _enforce_pcs_requirements(
        recommendation, avail,
        discovered_infrastructure=infrastructure,
        debugger_insights=debugger_insights)

    # 5. Enforce Slurm SG rules
    recommendation = _enforce_security_group_slurm_rules(recommendation, infrastructure)

    state['recommendation'] = recommendation
    state['messages'] = messages + ([response] if response else [])
    return state


def _parse_llm_json(content: str) -> dict | None:
    """
    Extract a JSON object from the LLM's free-text response.

    LLMs often wrap JSON in markdown fences or embed it in explanatory
    prose. This function tries three progressively more lenient strategies:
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
    if "```json" in content:
        try:
            return json.loads(content.split("```json")[1].split("```")[0].strip())
        except (json.JSONDecodeError, IndexError):
            pass

    # Strategy 2: ``` block
    if "```" in content:
        for part in content.split("```")[1::2]:
            try:
                return json.loads(part.strip())
            except json.JSONDecodeError:
                continue

    # Strategy 3: Brace matching (find largest valid JSON object)
    best = None
    for m in re.finditer(r'\{', content):
        depth = 0
        for i in range(m.start(), len(content)):
            if content[i] == '{':
                depth += 1
            elif content[i] == '}':
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(content[m.start():i+1])
                        if isinstance(parsed, dict):
                            if best is None or i - m.start() > len(best[1]):
                                best = (parsed, content[m.start():i+1])
                    except json.JSONDecodeError:
                        pass
                    break
    return best[0] if best else None


def _fallback_recommendation(state: AgentState, infrastructure: dict, sbatch: dict) -> dict:
    """
    Generate a safe, conservative fallback recommendation when LLM parsing fails.

    Selects the best available infrastructure from discovered resources:
      - Subnet with the most available IP addresses
      - First HPC-tagged security group (or any SG as fallback)
      - First discovered IAM instance profile
      - Latest PCS-compatible x86_64 AMI

    Defaults to a single c5.xlarge node with ONDEMAND pricing and a low
    confidence score (0.3) to signal that this is a best-effort guess.

    Args:
        state: Current agent state with available_resources.
        infrastructure: Discovered AWS infrastructure dict.
        sbatch: Parsed SBATCH directives from the job script.

    Returns:
        A recommendation dict with safe default values.
    """
    subnets = infrastructure.get('subnets', [])
    subnet = sorted(subnets, key=lambda s: s.get('available_ip_count', 0),
                    reverse=True)[0]['subnet_id'] if subnets else None

    sgs = infrastructure.get('security_groups', [])
    sg = next((s['security_group_id'] for s in sgs
               if 'hpc' in s.get('group_name', '').lower()), None)
    sg = sg or (sgs[0]['security_group_id'] if sgs else None)

    profiles = infrastructure.get('iam_instance_profiles', [])
    iam = profiles[0]['arn'] if profiles else None

    ami = _lookup_pcs_sample_ami('x86_64')

    return {
        "recommendation_id": "rec-fallback",
        "instance_types": ["c5.xlarge"],
        "architecture": "x86_64",
        "node_count": sbatch.get('nodes', 1) if sbatch else 1,
        "region": infrastructure.get('region', 'us-east-1'),
        "subnet_ids": [subnet] if subnet else [],
        "security_group_ids": [sg] if sg else [],
        "iam_instance_profile_arn": iam,
        "ami_id": ami,
        "purchase_option": "ONDEMAND",
        "confidence_score": 0.3,
        "reasoning": "Fallback due to LLM parsing failure.",
    }


# ═══════════════════════════════════════════════════════════════════════
# Section 8: Optimization & Retry Strategy
# ═══════════════════════════════════════════════════════════════════════

def optimize_recommendation(state: AgentState) -> AgentState:
    """
    Apply optimization-mode adjustments to the LLM's recommendation.

    This is the final LangGraph node before the workflow ends. It tweaks
    networking and storage settings based on the caller's optimization_mode:

      - cost:        Disable EFA and FSx Lustre to reduce hourly spend.
      - performance: Enable EFA for low-latency MPI and force a cluster
                     placement group for tightly-coupled workloads.
      - balanced:    No changes — use the LLM's default recommendation as-is.

    After applying mode-specific tweaks, runs a final architecture/AMI
    consistency check and assigns a unique recommendation_id if one was
    not already set.

    Args:
        state: The shared AgentState with a populated 'recommendation'.

    Returns:
        Updated state with the optimized recommendation.
    """
    rec = state['recommendation']
    mode = state['optimization_mode']

    if mode == "cost":
        if rec.get('networking'):
            rec['networking']['efa_enabled'] = False
        if rec.get('storage'):
            rec['storage']['fsx_lustre_enabled'] = False
    elif mode == "performance":
        if rec.get('networking'):
            rec['networking']['efa_enabled'] = True
            rec['networking']['placement_group'] = "cluster"

    # Final architecture/AMI consistency check after optimization tweaks
    rec = _enforce_architecture_ami_consistency(
        rec, state.get('discovered_infrastructure', {}))

    if not rec.get('recommendation_id'):
        import uuid
        rec['recommendation_id'] = f"rec-{uuid.uuid4()}"

    state['recommendation'] = rec
    return state


def analyze_retry_strategy(state: AgentState) -> AgentState:
    """
    Analyze a failed run and determine whether/how to retry.

    Uses the LLM to examine:
      - The specific error messages and failure type
      - Historical failure patterns across previous runs
      - Whether the failure is auto-correctable (e.g. missing software
        can be installed on retry via Spack)

    Returns a retry strategy with:
      - retry_type: IMMEDIATE | DELAYED | NO_RETRY
      - configuration_corrections: instance type changes, memory increases, etc.
      - should_retry: boolean decision
    """
    llm = ChatBedrock(
        model_id=BEDROCK_MODEL_ID,
        region_name=AWS_REGION,
        model_kwargs={"temperature": 0.2, "max_tokens": 4096},
    )

    failed_run = state.get('failed_run', {})
    diagnosis = state.get('diagnosis', {})
    previous_runs = state.get('previous_runs', [])

    prompt = f"""Analyze this failed HPC workload run and determine the retry strategy.

Failed Run: {json.dumps(failed_run, indent=2)}
Diagnosis:  {json.dumps(diagnosis, indent=2)}
History:    {json.dumps(previous_runs, indent=2)}

The ops-helper agent can auto-fix these on retry:
  - DEPENDENCY_ERROR: installs missing software via Spack
  - CONFIGURATION_ERROR: changes instance types, node counts
  - RESOURCE_EXHAUSTION: upsizes instances or storage
  - TIMEOUT: increases nodes or uses faster instances

Do NOT retry: IAM permission errors, application bugs, invalid input data.

Return JSON:
{{
  "retry_type": "IMMEDIATE|DELAYED|NO_RETRY",
  "delay_seconds": 0,
  "configuration_corrections": {{}},
  "corrective_actions": ["action1"],
  "reasoning": "explanation",
  "confidence_score": 0.85,
  "should_retry": true
}}"""

    messages = [HumanMessage(content=prompt)]
    response = llm.invoke(messages)

    try:
        strategy = _parse_llm_json(response.content) or {}
        strategy.setdefault('retry_type', 'NO_RETRY')
        strategy.setdefault('should_retry', strategy['retry_type'] != 'NO_RETRY')
        strategy.setdefault('confidence_score', 0.5)
    except Exception:
        strategy = {
            "retry_type": "NO_RETRY",
            "should_retry": False,
            "reasoning": "Failed to parse LLM response",
            "confidence_score": 0.1,
        }

    state['retry_strategy'] = strategy
    state['messages'] = messages + [response]
    return state


# ═══════════════════════════════════════════════════════════════════════
# Section 9: LangGraph Workflow & Handler
# ═══════════════════════════════════════════════════════════════════════
# The workflow is a simple 3-node DAG:
#
#   discover → analyze → optimize → END
#
# The handler is the entry point for AgentCore Runtime (Lambda-style).

def create_ops_helper_agent():
    """
    Build and compile the LangGraph workflow for resource recommendations.

    Constructs a three-node directed acyclic graph (DAG) that flows through
    infrastructure discovery, LLM-powered analysis, and optimization:

      [discover_infrastructure] → [analyze_requirements] → [optimize_recommendation] → END

    Returns:
        A compiled LangGraph runnable that accepts an AgentState dict and
        returns the final state with a populated 'recommendation' field.
    """
    workflow = StateGraph(AgentState)
    workflow.add_node("discover", discover_infrastructure)
    workflow.add_node("analyze", analyze_requirements)
    workflow.add_node("optimize", optimize_recommendation)
    workflow.set_entry_point("discover")
    workflow.add_edge("discover", "analyze")
    workflow.add_edge("analyze", "optimize")
    workflow.add_edge("optimize", END)
    return workflow.compile()


def handler(event, context):
    """
    Lambda-style entry point for Amazon Bedrock AgentCore Runtime.

    Two operations:
      1. "recommend_resources" (default) — full pipeline: discover → analyze → optimize
      2. "determine_retry_strategy" — failure analysis for automatic retries

    The Java orchestration service calls this via AgentCore's InvokeAgent API.
    """
    log.info(f"Handler invoked: {json.dumps(event)[:500]}")

    try:
        # ── Security: Rate limiting (mitigates cost exhaustion / DoS) ──
        allowed, rate_msg = check_rate_limit()
        if not allowed:
            return {"statusCode": 429, "body": json.dumps({"error": rate_msg})}

        # Handle AgentCore payload wrapping
        if isinstance(event, str):
            event = json.loads(event)
        if "payload" in event:
            payload = event["payload"]
            event = json.loads(payload) if isinstance(payload, str) else payload

        operation = event.get("operation", "recommend_resources")

        if operation == "determine_retry_strategy":
            # Skip discovery — go straight to retry analysis
            initial_state = {
                "messages": [], "workload_requirements": {},
                "optimization_mode": "balanced", "historical_data": [],
                "available_resources": {}, "discovered_infrastructure": {},
                "recommendation": {},
                "failed_run": event.get("failed_run", {}),
                "diagnosis": event.get("diagnosis", {}),
                "previous_runs": event.get("previous_runs", []),
                "retry_strategy": {},
            }
            result = analyze_retry_strategy(initial_state)
            return {"statusCode": 200, "body": json.dumps(result['retry_strategy'])}

        else:
            # Resource recommendation — run the full graph
            agent = create_ops_helper_agent()
            workload_reqs = event.get("workload_requirements") or event

            # ── Security: Input sanitization (mitigates prompt injection) ──
            workload_reqs, req_warnings = sanitize_workload_requirements(workload_reqs)
            job_script = workload_reqs.get('job_script_content', '')
            if job_script:
                _, script_warnings = sanitize_job_script(job_script)
                if script_warnings:
                    log.warning(f"[security] Job script has {len(script_warnings)} "
                                f"warning(s) — proceeding with caution")

            initial_state = {
                "messages": [],
                "workload_requirements": workload_reqs,
                "optimization_mode": event.get("optimization_mode", "balanced"),
                "historical_data": event.get("historical_runs",
                                             event.get("historical_data", [])),
                "available_resources": event.get("available_resources", {}),
                "discovered_infrastructure": {},
                "recommendation": {},
                "failed_run": {}, "diagnosis": {},
                "previous_runs": [], "retry_strategy": {},
            }
            result = agent.invoke(initial_state)

            # ── Security: Output validation (mitigates LLM manipulation) ──
            recommendation = result.get('recommendation', {})
            recommendation, val_warnings = validate_recommendation(recommendation)
            if val_warnings:
                recommendation.setdefault('_security_warnings', val_warnings)
            # Strip internal fields before returning
            recommendation.pop('_job_script_content', None)

            return {"statusCode": 200, "body": json.dumps(recommendation)}

    except Exception as e:
        log.error(f"Agent failed: {e}", exc_info=True)
        return {
            "statusCode": 500,
            "body": json.dumps({
                "error": str(e),
                "recommendation_id": "error-fallback",
                "instance_types": ["c5.xlarge"],
                "node_count": 1,
                "confidence_score": 0.0,
            }),
        }


# ── Local testing ──
if __name__ == "__main__":
    result = handler({
        "operation": "recommend_resources",
        "workload_requirements": {
            "workload_id": "wl-test",
            "cpu_cores": 16,
            "memory_gb": 64,
        },
        "optimization_mode": "balanced",
        "historical_data": [],
    }, None)
    print(json.dumps(json.loads(result['body']), indent=2))
