"""Agent module - Planner, Writer, Evaluator, Editor, and Story Critic agents."""

from ai_author.agents.base_agent import BaseAgent, AgentResponse
from ai_author.agents.planner import PlannerAgent
from ai_author.agents.writer import WriterAgent
from ai_author.agents.evaluator import EvaluatorAgent, EvaluationResult
from ai_author.agents.editor import EditorAgent
from ai_author.agents.story_critic import (
    StoryCriticAgent, 
    CritiqueResult, 
    PremiseCritique,
    CharacterCritique,
    OutlineCritique,
    QualityGrade,
)

__all__ = [
    "BaseAgent", "AgentResponse",
    "PlannerAgent",
    "WriterAgent",
    "EvaluatorAgent", "EvaluationResult",
    "EditorAgent",
    "StoryCriticAgent", "CritiqueResult", "PremiseCritique", 
    "CharacterCritique", "OutlineCritique", "QualityGrade",
]

