"""Interview Chatbot — an agentic AI interview-preparation assistant.

Powered by a local Ollama LLM (llama3.2) orchestrated with CrewAI, augmented
with MCP tools, web search, deep research, and user-defined skills.
"""
import os

# Disable CrewAI/OpenTelemetry phone-home before crewai is imported anywhere.
# Avoids ~30s network timeouts when telemetry.crewai.com is unreachable.
os.environ.setdefault("CREWAI_TELEMETRY_OPT_OUT", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

__version__ = "1.0.0"
