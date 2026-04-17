# HPC Orchestration AI Agents

> **⚠️ Important Disclaimers — Please read before using this code.**
>
> **Sample code only.** This repository is provided as an educational code sample to accompany a blog post. It is intended for learning and experimentation purposes only and is **not intended for production use**. The code has not been subjected to the rigorous testing, security review, or operational hardening required for production workloads. Use it as a reference to understand the architecture and patterns, then build your own production-grade implementation.
>
> **Generative AI limitations.** These agents use large language models (LLMs) via Amazon Bedrock. LLM outputs can be inaccurate, incomplete, or inconsistent. They may hallucinate resource IDs, recommend unsuitable instance types, or produce incorrect diagnoses. The deterministic guardrails in this code mitigate some of these risks, but they do not eliminate them. Always validate AI-generated recommendations before acting on them, especially for infrastructure provisioning decisions that affect cost or availability.
>
> **AWS Acceptable Use Policy.** Your use of Amazon Bedrock and other AWS services is governed by the [AWS Customer Agreement](https://aws.amazon.com/agreement/) and the [AWS Acceptable Use Policy](https://aws.amazon.com/aup/). You are responsible for ensuring that your use of this code and the underlying AWS services complies with all applicable policies, laws, and regulations.
>
> **No warranty.** This sample code is provided "as is" without warranty of any kind, express or implied. See the [MIT-0 License](LICENSE) for details.
>
> **Cost awareness.** Running these agents invokes Amazon Bedrock (LLM inference), EC2 API calls, and other AWS services that incur costs. Monitor your usage and set up billing alerts to avoid unexpected charges.

This repository contains AI agents built with LangGraph for deployment to AWS Bedrock AgentCore.

## Agents

### 1. Debugger Agent (`debugger-agent/`)
Analyzes HPC workload failures and provides root cause analysis.

**Capabilities**:
- Distinguishes between orchestration vs workload issues
- Identifies specific failure types (resource exhaustion, timeouts, etc.)
- Determines if issues are auto-correctable
- Provides actionable remediation steps
- Assigns confidence scores to diagnoses

**Input**:
```json
{
  "operation": "diagnose_failure",
  "run_details": {...},
  "error_logs": "...",
  "telemetry": {...},
  "historical_failures": [...]
}
```

**Output**:
```json
{
  "diagnostic_id": "diag-xxx",
  "category": "ORCHESTRATION|WORKLOAD|INFRASTRUCTURE|CONFIGURATION",
  "type": "RESOURCE_EXHAUSTION|TIMEOUT|...",
  "root_cause": "Description",
  "evidence": "Supporting evidence",
  "auto_correctable": true|false,
  "corrective_actions": ["action1", "action2"],
  "user_actions": ["action1", "action2"],
  "confidence_score": 0.85
}
```

### 2. Ops Helper Agent (`ops-helper-agent/`)
Provides resource optimization recommendations for HPC workloads.

**Capabilities**:
- Analyzes workload requirements
- Considers optimization goals (cost, performance, balanced)
- Reviews historical performance data
- Recommends optimal instance types and configurations
- Estimates costs and runtime

**Input**:
```json
{
  "operation": "recommend_resources",
  "workload_requirements": {...},
  "optimization_mode": "cost|performance|balanced",
  "historical_data": [...],
  "available_resources": {...}
}
```

**Output**:
```json
{
  "recommendation_id": "rec-xxx",
  "instance_types": ["c5.xlarge"],
  "node_count": 4,
  "networking": {...},
  "storage": {...},
  "estimated_cost_usd": 12.50,
  "estimated_runtime_minutes": 30,
  "confidence_score": 0.90,
  "reasoning": "Explanation"
}
```

## Technology Stack

- **Framework**: LangGraph 0.2.45
- **LLM**: Claude 3.7 Sonnet via Amazon Bedrock
- **Runtime**: Python 3.12
- **Deployment**: Amazon Bedrock AgentCore Runtime

## Local Development

### Setup

```bash
git clone https://github.com/aws-samples/sample-intelligent-hpc-orchestration.git
cd sample-intelligent-hpc-orchestration

# Install dependencies for either agent
cd debugger-agent  # or ops-helper-agent
pip install -r requirements.txt
```

### Testing

```bash
# Run agent locally
python agent.py

# Expected output: JSON response with diagnosis/recommendation
```

### Environment Variables

Both agents read configuration from environment variables. All settings are centralized in a `USER CONFIGURATION` block at the top of each `agent.py`.

| Variable | Default | Used By | Description |
|---|---|---|---|
| `AWS_REGION` | `us-east-1` | Both | AWS region for all API calls (EC2, IAM, Bedrock) |
| `BEDROCK_MODEL_ID` | `us.anthropic.claude-3-7-sonnet-20250219-v1:0` | Both | Amazon Bedrock model ID for the LLM |
| `EFS_FILE_SYSTEM_ID` | `fs-EXAMPLE1234567890` | Ops Helper | EFS filesystem ID for shared storage across compute nodes. PCS compute nodes mount this at `/shared` so MPI jobs can exchange data and Spack-installed software is available cluster-wide. Create an EFS filesystem in your account and set this to your `fs-XXXX` ID. |
| `PCS_FALLBACK_AMI_X86` | `ami-EXAMPLE1234567890` | Ops Helper | Fallback PCS AMI ID (x86_64) used when the EC2 API lookup fails. PCS requires AMIs with the PCS agent and Slurm pre-installed. AWS publishes `aws-pcs-sample_ami-*` images for this. Find the latest for your region with: `aws ec2 describe-images --owners amazon --filters "Name=name,Values=aws-pcs-sample_ami-*" --query "Images \| sort_by(@, &CreationDate) \| [-1].ImageId"` |

You can set these in your Dockerfile, docker-compose, or pass them at runtime:

```bash
docker run \
  -e AWS_REGION=us-west-2 \
  -e EFS_FILE_SYSTEM_ID=fs-0abc123def456789 \
  -e PCS_FALLBACK_AMI_X86=ami-0abc123def456789 \
  ops-helper-agent:latest
```

## Deployment

### Prerequisites

- AWS CLI configured with appropriate permissions
- Docker (with [buildx](https://docs.docker.com/build/buildx/) for ARM64 cross-compilation, or native ARM64 like Apple Silicon)
- An AWS account with access to Amazon Bedrock and AgentCore
- [Amazon Bedrock model access](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html) enabled for Claude (Anthropic) in your region
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/aws-samples/sample-intelligent-hpc-orchestration.git
cd sample-intelligent-hpc-orchestration
```

### Step 2: Create Amazon Elastic Container Repositories

Create a repository for each agent:

```bash
aws ecr create-repository --repository-name hpc-ops-helper-agent --region us-east-1
aws ecr create-repository --repository-name hpc-debugger-agent --region us-east-1
```

Note the repository URIs from the output (format: `<account-id>.dkr.ecr.<region>.amazonaws.com/<repo-name>`).

### Step 3: Build and Push Container Images

Authenticate Docker to ECR:

```bash
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com
```

Build and push both agents. AgentCore requires ARM64 images:

```bash
# Recommendation Agent
docker buildx build --platform linux/arm64 \
  -t <account-id>.dkr.ecr.us-east-1.amazonaws.com/hpc-ops-helper-agent:latest \
  --push ops-helper-agent/

# Diagnosis Agent
docker buildx build --platform linux/arm64 \
  -t <account-id>.dkr.ecr.us-east-1.amazonaws.com/hpc-debugger-agent:latest \
  --push debugger-agent/
```

### Step 4: Create an IAM Execution Role

The agents need an IAM role that AgentCore Runtime assumes on their behalf.

In the AWS Console, go to the IAM section, click on "Roles" in the navigation menu on the left, and click "Create Role".

Select "Custom trust policy" in the "Trusted entity type" section and paste the following:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": {
        "Service": "bedrock-agentcore.amazonaws.com"
      },
      "Action": "sts:AssumeRole"
    }
  ]
}
```

Click "Next" on the "Add Permissions" page and move to the final page. For "Role name", enter `AgentCoreHPCExecutionRole`, and create the role.

### Step 5: Add Required Permissions to the Role

Search for and find the role you just created, and click on it. Click "Add permissions" then "Create inline policy". Click "JSON" to open the JSON editor and paste the following:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "BedrockInvoke",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": [
        "arn:aws:bedrock:*::foundation-model/*",
        "arn:aws:bedrock:*:*:inference-profile/*"
      ]
    },
    {
      "Sid": "EC2ReadOnly",
      "Effect": "Allow",
      "Action": [
        "ec2:DescribeSubnets",
        "ec2:DescribeSecurityGroups",
        "ec2:DescribeImages",
        "ec2:DescribeLaunchTemplateVersions"
      ],
      "Resource": "*"
    },
    {
      "Sid": "IAMReadOnly",
      "Effect": "Allow",
      "Action": "iam:ListInstanceProfiles",
      "Resource": "*"
    },
    {
      "Sid": "ECRPull",
      "Effect": "Allow",
      "Action": [
        "ecr:GetDownloadUrlForLayer",
        "ecr:BatchGetImage",
        "ecr:GetAuthorizationToken"
      ],
      "Resource": "*"
    }
  ]
}
```

Give the policy a name, click "Next" and "Create Policy".

### Step 6: Deploy Agent Runtimes

Go to the "Amazon Bedrock AgentCore" section and click on "Runtime" in the navigation menu on the left, then "Host agent/tool".

Name the agent `ops-helper-test` and choose "ECR Container" as your agent source. Add your container URI (created in Step 2) into the "Image URI" field for the Recommendation Agent.

In "Permissions", click "Use an existing service role" and choose the role you created in Step 4.

Click "Host agent" and wait for the status of the agent runtime to show as "Ready".

### Step 7: Test the Recommendation Agent

Once the agent is ready, scroll down to "Endpoints" and click on "DEFAULT". Click "Test endpoint" and test it with the following prompt:

```json
{
  "operation": "recommend_resources",
  "workload_requirements": {
    "workload_id": "wl-lammps-001",
    "workload_name": "LAMMPS Molecular Dynamics",
    "cpu_cores": 64,
    "memory_gb": 128,
    "gpu_required": false,
    "job_script_content": "#!/bin/bash\n#SBATCH --nodes=4\n#SBATCH --ntasks-per-node=16\n#SBATCH --cpus-per-task=1\n#SBATCH --time=02:00:00\n#SBATCH --job-name=lammps-benchmark\n\nmodule load openmpi\nmpirun -np 64 lmp_mpi -in in.lj -log log.lammps"
  },
  "optimization_mode": "balanced",
  "historical_data": []
}
```

### Step 8: Create and Test the Diagnosis Agent

Repeat Step 6 for the Diagnosis Agent with the debugger container URI from Step 2 and a name of your choice.

Test this agent with the following prompt:

```json
{
  "operation": "diagnose_failure",
  "run_details": {
    "run_id": "run-20260413-001",
    "workload_id": "wl-lammps-001",
    "status": "FAILED",
    "slurm_job_id": "4821",
    "batch_host": "ip-10-0-1-42",
    "start_time": 1744550400,
    "end_time": 1744550412,
    "exit_code": {"return_code": 127},
    "state_reason": "NonZeroExitCode",
    "instance_type": "c5.4xlarge",
    "node_count": 4
  },
  "error_logs": "srun: error: ip-10-0-1-42: task 0: Exited with exit code 127\nbash: lmp_mpi: command not found\nError: LAMMPS binary not available on compute node",
  "telemetry": {
    "cpu_usage": 0.02,
    "memory_usage": 0.05,
    "runtime_seconds": 12
  },
  "historical_failures": [],
  "job_script_content": "#!/bin/bash\n#SBATCH --nodes=4\n#SBATCH --ntasks-per-node=16\n#SBATCH --time=02:00:00\n\nmpirun -np 64 lmp_mpi -in in.lj -log log.lammps"
}
```

### Step 9: Wire the Agents into Your Job Orchestration Logic

For optimal results, invoke the Recommendation Agent before launching each new workload. This agent analyzes your requirements and generates tailored AWS PCS (Parallel Computing Service) recommendations, which you can use to provision a new PCS node group. Your orchestrator should monitor the node group status until it becomes active, then submit the workload jobs to the newly created infrastructure. Once jobs complete, the orchestrator can automatically terminate the node group. For efficiency, consider implementing logic to detect and reuse existing node groups before provisioning new ones.

The Diagnosis Agent should be called after job completion. When jobs fail, the agent provides actionable fix recommendations. For successful jobs, it instead suggests performance optimizations to improve future runs.

For self-healing capabilities, you will need to enable retries of workloads and ensure it considers the results of previous runs in each retry attempt. Once an execution succeeds, the configuration should be considered as the baseline by the routing agent for subsequent runs, and should only be altered for optimizations, or if there are changes in the workload or inputs that would necessitate changing this baseline configuration.

To assist the agents with relevant information for configuring infrastructure and diagnosing issues, consider connecting the agents to tools and resources via [Amazon Bedrock AgentCore Gateway](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway.html). Some relevant tools to connect to include the AWS Docs MCP server, CloudWatch Logs MCP server, AWS Health API, and StackOverflow MCP server.

Instructions on how to invoke these agents from your applications can be found here: [Invoking AgentCore Runtime agents](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-invoke-agent.html).

> **Pro tip:** Review each agent's configuration and customize the prompts, parameters, and logic to align with your industry's specific requirements and compliance standards.

## Architecture

```
┌─────────────────────────────────────────┐
│       Your Orchestration Service        │
│                                         │
│  Invokes agents via AgentCore API       │
│           ↓                             │
└─────────────────────────────────────────┘
                ↓ HTTPS (IAM Auth)
┌─────────────────────────────────────────┐
│      Bedrock AgentCore Gateway          │
│  - API transformation                   │
│  - IAM authentication                   │
└─────────────────────────────────────────┘
                ↓
    ┌───────────┴───────────┐
    ↓                       ↓
┌─────────────┐     ┌─────────────┐
│ Diagnosis   │     │Recommendation│
│   Agent     │     │    Agent     │
│ (Container) │     │ (Container)  │
└─────────────┘     └──────────────┘
```

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This library is licensed under the MIT-0 License. See the [LICENSE](LICENSE) file.
