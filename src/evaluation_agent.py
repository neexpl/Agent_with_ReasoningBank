"""EvaluationAgent - Specialized agent for LLM-as-a-Judge and memory extraction."""

from typing import List, Optional, Dict, Any
from pydantic_ai import Agent

from .models import Trajectory, TrajectoryEvaluation, MemoryItem, MemoryExtractionResult
from .utils import (
    create_llm_judge_prompt,
    create_success_extraction_prompt,
    create_failure_extraction_prompt
)
from .config import config


class EvaluationAgent:
    """Specialized agent for evaluation and extraction using stronger models."""

    def __init__(
        self,
        llm_model_string: Optional[str] = None,
        system_prompt: Optional[str] = None
    ):
        """
        Initialize EvaluationAgent.

        Args:
            llm_model_string: LLM model for evaluation/extraction (should be stronger model)
            system_prompt: System prompt for the evaluation agent
        """
        # Use stronger model for evaluation if specified, otherwise use evaluation default
        self.llm_model_string = llm_model_string or config.default_evaluation_model

        # Set up system prompt for evaluation tasks
        self.system_prompt = system_prompt or self._get_default_system_prompt()

        # Create Pydantic AI agent for evaluation
        self.agent = Agent(
            model=self.llm_model_string,
            system_prompt=self.system_prompt
        )

    def _get_default_system_prompt(self) -> str:
        """Get default system prompt for evaluation tasks."""
        return """You are an expert evaluation system for analyzing agent trajectories and extracting learning insights.

You will receive agent trajectories and need to:
1. Evaluate whether the agent's task execution was successful or failed
2. Extract useful memory elements based on the evaluation results

Your evaluation should be autonomous and based on the trajectory analysis, without external ground truth data."""

    async def evaluate_trajectory(self, trajectory: Trajectory) -> TrajectoryEvaluation:
        """
        Evaluate a trajectory using LLM-as-a-Judge.
        Implements autonomous evaluation without external ground truth data.

        Args:
            trajectory: The trajectory to evaluate

        Returns:
            TrajectoryEvaluation with success/failure and reasoning
        """
        # Create LLM-as-a-Judge Prompt
        prompt = create_llm_judge_prompt(trajectory)

        try:
            # Run EvaluationAgent with TrajectoryEvaluation
            result = await self.agent.run(prompt, output_type=TrajectoryEvaluation)
            return result.output

        except Exception as e:
            # If evaluation fails, default to failure
            return TrajectoryEvaluation(
                success=False,
                reasoning=f"Evaluation failed: {str(e)}"
            )

    async def extract_memory_items(
        self,
        trajectory: Trajectory,
        evaluation: TrajectoryEvaluation
    ) -> List[MemoryItem]:
        """
        Extract memory items from a trajectory based on its evaluation.
        Implements dual extraction strategies for success vs failure trajectories.

        Args:
            trajectory: The trajectory to extract memories from
            evaluation: The evaluation result of the trajectory

        Returns:
            List of extracted MemoryItem objects (max 3 per trajectory)
        """
        # Choose Extraction Strategy based on Evaluation
        if evaluation.success:
            # Extract Success-based MemoryItems (validated strategies)
            prompt = create_success_extraction_prompt(trajectory, evaluation)
        else:
            # Extract Failure-based MemoryItems (counterfactual signals)
            prompt = create_failure_extraction_prompt(trajectory, evaluation)

        try:
            # Run EvaluationAgent with MemoryExtractionResult
            result = await self.agent.run(prompt, output_type=MemoryExtractionResult)
            return result.output.memory_items

        except Exception as e:
            # If extraction fails, return empty list
            print(f"Memory extraction failed: {e}")
            return []

    async def process_trajectory_for_memory(
        self,
        trajectory: Trajectory
    ) -> List[MemoryItem]:
        """
        Complete memory lifecycle: evaluate trajectory and extract memories.
        Implements LLM-as-a-Judge evaluation and memory extraction steps.

        Args:
            trajectory: The trajectory to process

        Returns:
            List of extracted MemoryItem objects (max 3 per trajectory)
        """
        # Step 1: LLM-as-a-Judge: Evaluate Trajectory Success/Failure
        evaluation = await self.evaluate_trajectory(trajectory)

        # Step 2: Choose Extraction Strategy based on Evaluation
        # Step 3: Extract MemoryItems based on Evaluation (Success/Failure)
        memory_items = await self.extract_memory_items(trajectory, evaluation)

        return memory_items

    def switch_model(self, model_string: str) -> None:
        """Switch to a different LLM model for evaluation."""
        self.llm_model_string = model_string
        self.agent = Agent(
            model=self.llm_model_string,
            system_prompt=self.system_prompt
        )

    def get_model_info(self) -> Dict[str, str]:
        """Get information about the current evaluation model."""
        return {
            "model": self.llm_model_string,
            "system_prompt": self.system_prompt
        }
