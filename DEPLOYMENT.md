# Deploying Agents to Amazon Bedrock AgentCore

Step-by-step guide to deploy the ops-helper and debugger agents to AgentCore Runtime.

## Prerequisites

- AWS CLI configured with appropriate permissions
- Docker (or Colima on macOS)
- An AWS account with access to Amazon Bedrock and AgentCore
- An IAM role for AgentCore Runtime execution (see Step 3)

## Step 0: Clone the Repository

```bash
git clone https://github.com/aws-samples/sample-intelligent-hpc-orchestration.git
cd sample-intelligent-hpc-orchestration
```

## Step 1: Create ECR Repositories

Create a repository for each agent:

```bash
aws ecr create-repository --repository-name hpc-ops-helper-agent --region us-east-1
aws ecr create-repository --repository-name hpc-debugger-agent --region us-east-1
```

Note the repository URIs from the output (format: `<account-id>.dkr.ecr.<region>.amazonaws.com/<repo-name>`).

## Step 2: Build and Push Container Images

Authenticate Docker to ECR:

```bash
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com
```

Build and push both agents. AgentCore requires ARM64 images:

```bash
# Ops Helper Agent
docker buildx build --platform linux/arm64 \
  -t <account-id>.dkr.ecr.us-east-1.amazonaws.com/hpc-ops-helper-agent:latest \
  --push ops-helper-agent/

# Debugger Agent
docker buildx build --platform linux/arm64 \
  -t <account-id>.dkr.ecr.us-east-1.amazonaws.com/hpc-debugger-agent:latest \
  --push debugger-agent/
```

> **Note:** If you don't have `buildx`, set it up first with `docker buildx create --use`.

## Step 3: Create an IAM Execution Role

The agents need an IAM role that AgentCore Runtime assumes on their behalf. Create a role with:

- **Trust policy** allowing `bedrock-agentcore.amazonaws.com` to assume it
- **Permissions** for the AWS APIs the agents call

```bash
# Create the trust policy
cat > trust-policy.json << 'EOF'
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
EOF

# Create the role
aws iam create-role \
  --role-name AgentCoreHPCExecutionRole \
  --assume-role-policy-document file://trust-policy.json

# Attach permissions (least-privilege for the ops-helper agent)
cat > agent-permissions.json << 'EOF'
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "BedrockInvoke",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": "arn:aws:bedrock:*::foundation-model/*"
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
EOF

aws iam put-role-policy \
  --role-name AgentCoreHPCExecutionRole \
  --policy-name AgentPermissions \
  --policy-document file://agent-permissions.json
```

## Step 4: Deploy Agent Runtimes

Deploy each agent to AgentCore Runtime using the AWS SDK:

```python
# deploy_agents.py
import boto3

client = boto3.client('bedrock-agentcore-control', region_name='us-east-1')

ACCOUNT_ID = '<your-account-id>'
REGION = 'us-east-1'
ROLE_ARN = f'arn:aws:iam::{ACCOUNT_ID}:role/AgentCoreHPCExecutionRole'

# Deploy Ops Helper Agent
ops_response = client.create_agent_runtime(
    agentRuntimeName='hpc_ops_helper_agent',
    agentRuntimeArtifact={
        'containerConfiguration': {
            'containerUri': f'{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com/hpc-ops-helper-agent:latest'
        }
    },
    networkConfiguration={'networkMode': 'PUBLIC'},
    roleArn=ROLE_ARN,
    lifecycleConfiguration={
        'idleRuntimeSessionTimeout': 300,  # 5 minutes
    },
)
print(f"Ops Helper Agent ARN: {ops_response['agentRuntimeArn']}")

# Deploy Debugger Agent
dbg_response = client.create_agent_runtime(
    agentRuntimeName='hpc_debugger_agent',
    agentRuntimeArtifact={
        'containerConfiguration': {
            'containerUri': f'{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com/hpc-debugger-agent:latest'
        }
    },
    networkConfiguration={'networkMode': 'PUBLIC'},
    roleArn=ROLE_ARN,
    lifecycleConfiguration={
        'idleRuntimeSessionTimeout': 300,
    },
)
print(f"Debugger Agent ARN: {dbg_response['agentRuntimeArn']}")
```

Run it:

```bash
python deploy_agents.py
```

Save the Agent Runtime ARNs from the output — you'll need them to invoke the agents.

## Step 5: Verify Deployment

Check that both runtimes are active:

```bash
aws bedrock-agentcore-control list-agent-runtimes --region us-east-1
```

Look for `status: READY` on both agents.

## Step 6: Test the Agents

Invoke the ops-helper agent:

```python
# invoke_test.py
import boto3
import json

client = boto3.client('bedrock-agentcore', region_name='us-east-1')

response = client.invoke_agent(
    agentRuntimeId='hpc_ops_helper_agent',  # or use the ARN
    payload=json.dumps({
        'operation': 'recommend_resources',
        'workload_requirements': {
            'workload_id': 'wl-test',
            'cpu_cores': 16,
            'memory_gb': 64,
        },
        'optimization_mode': 'balanced',
    }),
)

result = json.loads(response['body'].read())
print(json.dumps(result, indent=2))
```

## Step 7: Configure Environment Variables (Optional)

To override default configuration, set environment variables in the container configuration:

```python
agentRuntimeArtifact={
    'containerConfiguration': {
        'containerUri': f'{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com/hpc-ops-helper-agent:latest',
        'containerEnvironment': {
            'AWS_REGION': 'us-west-2',
            'EFS_FILE_SYSTEM_ID': 'fs-0abc123def456789',
            'PCS_FALLBACK_AMI_X86': 'ami-0abc123def456789',
            'RATE_LIMIT_MAX_REQUESTS': '100',
        }
    }
}
```

See the Environment Variables table in the main README for all available settings.

## Cleanup

To avoid ongoing charges, stop the agent runtimes when not in use:

```bash
aws bedrock-agentcore-control delete-agent-runtime \
  --agent-runtime-id hpc_ops_helper_agent --region us-east-1

aws bedrock-agentcore-control delete-agent-runtime \
  --agent-runtime-id hpc_debugger_agent --region us-east-1
```
