"""
Configuration loader for funasr-enhanced.
Reads agent_config.yaml and merges with environment variable overrides.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger("funasr.config")


def load_config(config_path: str = "config/agent_config.yaml") -> Dict[str, Any]:
    """
    Load YAML config file and apply environment variable overrides.
    Returns merged configuration dict.
    """
    config_file = Path(config_path)

    if not config_file.exists():
        logger.warning(f"Config file not found: {config_path} — using defaults")
        return _default_config()

    try:
        import yaml
        with open(config_file) as f:
            config = yaml.safe_load(f) or {}
        logger.info(f"Config loaded from: {config_path}")
    except ImportError:
        logger.warning("PyYAML not installed; using default config")
        config = _default_config()
    except Exception as e:
        logger.error(f"Failed to load config: {e} — using defaults")
        config = _default_config()

    # Apply environment variable overrides
    config = _apply_env_overrides(config)
    return config


def _apply_env_overrides(config: Dict[str, Any]) -> Dict[str, Any]:
    """Override config values from environment variables."""
    env_map = {
        "ASR_DEVICE": ("asr", "device"),
        "LOG_LEVEL": ("agent", "log_level"),
        "OUTPUT_DIR": ("agent", "session_output_dir"),
        "API_HOST": ("deployment", "api_host"),
        "API_PORT": ("deployment", "api_port"),
    }

    for env_var, (section, key) in env_map.items():
        value = os.environ.get(env_var)
        if value is not None:
            if section not in config:
                config[section] = {}
            # Type coercion
            if key in ("api_port", "workers"):
                try:
                    value = int(value)
                except ValueError:
                    pass
            config[section][key] = value

    return config


def _default_config() -> Dict[str, Any]:
    """Return minimal default configuration."""
    return {
        "agent": {
            "name": "funasr-enhanced",
            "version": "1.0.0",
            "log_level": "INFO",
            "session_output_dir": "./output",
        },
        "asr": {
            "default_model": "paraformer",
            "device": "cpu",
            "batch_size": 1,
        },
        "streaming": {
            "chunk_ms": 640,
            "sample_rate": 16000,
            "look_ahead_chunks": 2,
            "silence_threshold": 0.01,
        },
        "diarization": {
            "enabled": True,
            "min_speakers": 1,
            "max_speakers": 20,
            "device": "cpu",
        },
        "processing": {
            "punctuation_enabled": True,
            "llm_correction_enabled": True,
            "max_token_change_rate": 0.15,
        },
        "memory": {
            "db_path": "./data/funasr_memory.db",
            "embedding_dim": 1024,
        },
        "llm": {
            "provider": "claude",
            "claude_model": "claude-opus-4-8",
            "openai_model": "gpt-4o",
            "ollama_model": "llama3",
            "max_retries": 3,
        },
        "huggingface": {
            "cache_dir": "./models",
            "device": "auto",
        },
        "deployment": {
            "api_host": "0.0.0.0",
            "api_port": 8766,
            "workers": 1,
        },
    }
