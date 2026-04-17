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
- **LLM**: Claude 3.5 Sonnet v2 via Bedrock
- **Runtime**: AWS Lambda Python 3.12
- **Deployment**: Bedrock AgentCore

## Local Development

### Setup

```bash
cd agents/debugger-agent  # or ops-helper-agent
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

## Building Docker Images

```bash
# Build for AMD64 (required for Lambda)
docker build --platform linux/amd64 -t debugger-agent:latest .

# Test locally
docker run -e AWS_REGION=us-east-1 debugger-agent:latest
```

## Deployment

See `AGENTCORE_MIGRATION_GUIDE.md` for complete deployment instructions.

Quick summary:
1. Build Docker images
2. Push to ECR
3. Create AgentCore Runtime resources
4. Configure Gateway
5. Update application environment variables

## Architecture

```
┌─────────────────────────────────────────┐
│         Java Application (ECS)          │
│                                         │
│  DebuggerAgentService                   │
│  OpsHelperAgentService                  │
│           ↓                             │
│  AgentCoreClient                        │
└─────────────────────────────────────────┘
                ↓ HTTPS
┌─────────────────────────────────────────┐
│      Bedrock AgentCore Gateway          │
│  - API transformation                   │
│  - IAM authentication                   │
└─────────────────────────────────────────┘
                ↓
    ┌───────────┴───────────┐
    ↓                       ↓
┌─────────────┐     ┌─────────────┐
│  Debugger   │     │ Ops Helper  │
│  Runtime    │     │  Runtime    │
│ (Container) │     │ (Container) │
└─────────────┘     └─────────────┘
```

## Agent Workflow

### Debugger Agent
1. **Analyze**: LLM analyzes failure data
2. **Validate**: Ensures diagnosis quality
3. **Return**: Structured diagnosis JSON

### Ops Helper Agent
1. **Analyze**: LLM evaluates requirements
2. **Optimize**: Applies optimization mode adjustments
3. **Return**: Structured recommendation JSON

## Monitoring

Agents log to CloudWatch:
- `/aws/bedrock/agentcore/runtime/debugger-agent`
- `/aws/bedrock/agentcore/runtime/ops-helper-agent`

Metrics available:
- Invocation count
- Execution duration
- Error rate
- Token usage

## Cost Optimization

- Agents use temperature=0.1-0.2 for deterministic outputs
- Token limits set to 4096 max
- Circuit breakers prevent runaway costs
- Fallback logic handles failures gracefully

## Troubleshooting

### Agent returns error
- Check CloudWatch logs for exceptions
- Verify IAM permissions for Bedrock access
- Ensure correct model ID

### High latency
- Review LangGraph workflow complexity
- Check LLM response times
- Consider caching for repeated queries

### Low confidence scores
- Provide more context in input
- Include historical data
- Improve error log quality

## Future Enhancements

- Add memory for multi-turn conversations
- Implement tool calling for external APIs
- Add human-in-the-loop for low confidence
- Support additional LLM models
- Add A/B testing for prompt variations
