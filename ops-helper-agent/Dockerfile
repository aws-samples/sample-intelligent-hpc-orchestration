# Ops Helper Agent — Container image for Amazon Bedrock AgentCore Runtime
# This agent analyzes HPC workloads and recommends optimal AWS PCS infrastructure.

# Use a minimal Python base image — explicitly ARM64 as required by AgentCore
FROM --platform=linux/arm64 public.ecr.aws/docker/library/python:3.12-slim

WORKDIR /app

# Install Python dependencies first (cached layer — only rebuilds when requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the agent logic, security controls, and HTTP server
COPY agent.py .
COPY security.py .
COPY server.py .

# AgentCore Runtime expects the container to listen on port 8080
EXPOSE 8080
ENV SERVER_HOST=0.0.0.0

# Start the HTTP server that exposes /invocations (POST) and /ping (GET)
CMD ["python", "server.py"]
