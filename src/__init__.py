"""ReasoningBank Agent - A self-evolving agent system with memory architecture."""

from .models import MemoryItem, Trajectory, TrajectoryStep, TrajectoryEvaluation, StoredMemory
from .reasoning_bank import ReasoningBank
from .agent import ReasoningAgent
from .evaluation_agent import EvaluationAgent
from .matts import ParallelScaling, SequentialScaling

__version__ = "0.1.0"
__all__ = [
    "MemoryItem",
    "Trajectory",
    "TrajectoryStep",
    "TrajectoryEvaluation",
    "StoredMemory",
    "ReasoningBank",
    "ReasoningAgent",
    "EvaluationAgent",
    "ParallelScaling",
    "SequentialScaling",
]
