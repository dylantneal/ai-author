"""
AI Author - Autonomous Book Series Writing System

An AI-powered system that autonomously plans, writes, and revises entire book series
with minimal human guidance while maintaining consistency, coherence, and high narrative quality.

Supports human checkpoints at key pipeline stages for quality control.
"""

__version__ = "0.1.0"
__author__ = "AI Author Team"

from ai_author.core.orchestrator import AIAuthor
from ai_author.core.config import Config
from ai_author.core.state import StoryState
from ai_author.core.checkpoints import (
    CheckpointType,
    CheckpointStatus,
    CheckpointMode,
    CheckpointDecision,
)

__all__ = [
    "AIAuthor", 
    "Config", 
    "StoryState",
    "CheckpointType",
    "CheckpointStatus", 
    "CheckpointMode",
    "CheckpointDecision",
]
