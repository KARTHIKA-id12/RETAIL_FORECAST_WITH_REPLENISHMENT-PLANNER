"""Test configuration: disable background 1GB LLM downloads during pytest while keeping test_llm real."""
import os

os.environ.setdefault("LLM_PROVIDER", "none")
os.environ.setdefault("LLM_PRELOAD", "0")
