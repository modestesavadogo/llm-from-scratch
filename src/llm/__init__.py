"""
llm — a from-scratch GPT implementation, built chapter by chapter while
following Sebastian Raschka's *Build a Large Language Model (From Scratch)*
(Manning, 2025).

This package holds the canonical, reusable code. The accompanying
notebooks/ directory holds the narrative — concepts, math, and reasoning —
and imports from here rather than redefining classes inline.
"""

from .config import GPT_CONFIG_124M, MODEL_CONFIGS

__version__ = "0.1.0"
__all__ = ["GPT_CONFIG_124M", "MODEL_CONFIGS"]
