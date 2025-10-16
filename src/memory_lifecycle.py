"""Memory lifecycle management - evaluation and extraction."""

from typing import List, Optional
from .models import Trajectory, TrajectoryEvaluation, MemoryItem, MemoryExtractionResult
# No longer needed since we're using Pydantic AI's built-in models
from .utils import (
    create_llm_judge_prompt,
    create_success_extraction_prompt,
    create_failure_extraction_prompt
)


async def evaluate_trajectory(
    trajectory: Trajectory
) -> TrajectoryEvaluation:
    """
    Evaluate a trajectory using LLM-as-a-Judge.
    
    Args:
        trajectory: The trajectory to evaluate
        llm_provider: LLM provider for evaluation
        
    Returns:
        TrajectoryEvaluation with success/failure and reasoning
    """
    # This function is now handled by the agent using structured output
    # The actual evaluation logic is in the agent._extract_memories_from_trajectory method
    raise NotImplementedError("Use agent._extract_memories_from_trajectory for evaluation")


async def extract_memory_items(
    trajectory: Trajectory,
    evaluation: TrajectoryEvaluation
) -> List[MemoryItem]:
    """
    Extract memory items from a trajectory based on its evaluation.

    Args:
        trajectory: The trajectory to extract memories from
        evaluation: The evaluation result of the trajectory

    Returns:
        List of extracted MemoryItem objects
    """
    # This function is now handled by the agent using structured output
    # The actual extraction logic is in the agent._extract_memories_from_trajectory method
    raise NotImplementedError("Use agent._extract_memories_from_trajectory for memory extraction")


async def process_trajectory_for_memory(
    trajectory: Trajectory
) -> List[MemoryItem]:
    """
    Complete memory lifecycle: evaluate trajectory and extract memories.

    Args:
        trajectory: The trajectory to process

    Returns:
        List of extracted MemoryItem objects
    """
    # This function is now handled by the agent using structured output
    # The actual logic is in the agent._extract_memories_from_trajectory method
    raise NotImplementedError("Use agent._extract_memories_from_trajectory for trajectory processing")
