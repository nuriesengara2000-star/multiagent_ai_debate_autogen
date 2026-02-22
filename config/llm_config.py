"""
config/llm_config.py
--------------------
Centralized LLM configuration for all agents.
Supports OpenAI (primary) and Ollama (optional local backend).
API keys are loaded from environment variables for security.
"""

import os
from typing import Optional


def get_base_config(
    temperature: float = 0.7,
    model: Optional[str] = None,
    backend: str = "openai",
) -> dict:
    """
    Build and return a pyautogen-compatible LLM config dict.

    Args:
        temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative).
        model: Override the default model name.
        backend: "openai" (default) or "ollama" (local, requires Ollama running).

    Returns:
        dict: LLM config compatible with autogen ConversableAgent.
    """
    if backend == "ollama":
        return _ollama_config(temperature, model or "llama3")
    return _openai_config(temperature, model)


def _openai_config(temperature: float, model: Optional[str]) -> dict:
    """Build OpenAI LLM config."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY environment variable is not set. "
            "Please export OPENAI_API_KEY=<your-key> before running."
        )

    resolved_model = model or os.environ.get("OPENAI_MODEL", "gpt-4o")

    return {
        "config_list": [
            {
                "model": resolved_model,
                "api_key": api_key,
            }
        ],
        "temperature": temperature,
        "timeout": 120,
        
    }


def _ollama_config(temperature: float, model: str) -> dict:
    """
    Build Ollama (local) LLM config.
    Requires Ollama running at http://localhost:11434 with the target model pulled.
    Example: `ollama pull llama3`
    """
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    return {
        "config_list": [
            {
                "model": model,
                "api_key": "ollama",  # Ollama ignores the key but autogen requires it
                "base_url": base_url,
            }
        ],
        "temperature": temperature,
        "timeout": 180,
        
    }


# Agents temperature
# Moderator: low temp = consistent, structured moderation
MODERATOR_TEMP = 0.3

# Techno-Optimist: higher temp = more inventive, enthusiastic
OPTIMIST_TEMP = 0.85

# Skeptic: medium-low = careful, measured risk analysis
SKEPTIC_TEMP = 0.5

# Financial Analyst: low temp = precise, data-driven
ANALYST_TEMP = 0.4

# Evaluator: low temp = objective scoring
EVALUATOR_TEMP = 0.2
