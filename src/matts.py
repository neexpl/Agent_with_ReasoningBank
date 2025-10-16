"""Memory-aware Test-Time Scaling (MaTTS) implementations."""

import asyncio
from typing import List, Optional
from .models import Trajectory, MemoryItem, ParallelScalingResult, SequentialScalingResult
from .agent import ReasoningAgent
# No longer needed since we're using Pydantic AI's built-in models
# No longer needed since we're using Pydantic AI's built-in models
from .utils import create_parallel_scaling_prompt, create_sequential_refinement_prompt
from .config import config


class ParallelScaling:
    """Parallel scaling implementation with self-contrast analysis."""
    
    def __init__(
        self,
        agent: ReasoningAgent
    ):
        """
        Initialize parallel scaling.

        Args:
            agent: The reasoning agent to use
        """
        self.agent = agent
    
    async def generate_parallel_trajectories(
        self, 
        query: str, 
        count: Optional[int] = None
    ) -> List[Trajectory]:
        """
        Generate multiple parallel trajectories for the same query.
        
        Args:
            query: The query to generate trajectories for
            count: Number of trajectories to generate. If None, uses config default.
            
        Returns:
            List of generated trajectories
        """
        count = count or config.parallel_scaling_count
        
        # Create multiple agents with slight variations
        agents = []
        for i in range(count):
            # Create a new agent instance for each trajectory
            agent = ReasoningAgent(
                llm_provider_string=self.agent.llm_provider_string,
                embedding_provider_string=self.agent.embedding_provider_string,
                storage_path=None,  # Don't save to disk during parallel generation
                tools=self.agent.tools,
                system_prompt=self.agent.base_system_prompt
            )
            agents.append(agent)
        
        # Generate trajectories in parallel
        tasks = []
        for agent in agents:
            task = self._generate_single_trajectory(agent, query)
            tasks.append(task)
        
        trajectories = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter out exceptions and return valid trajectories
        valid_trajectories = []
        for i, result in enumerate(trajectories):
            if isinstance(result, Exception):
                print(f"Trajectory {i+1} generation failed: {result}")
            else:
                valid_trajectories.append(result)
        
        return valid_trajectories
    
    async def _generate_single_trajectory(self, agent: ReasoningAgent, query: str) -> Trajectory:
        """Generate a single trajectory using the given agent."""
        try:
            # Run the agent and capture the trajectory
            await agent.run_task(query)
            return agent.current_trajectory
        except Exception as e:
            # Create a failure trajectory
            trajectory = Trajectory(query=query)
            trajectory.add_step(
                observation=f"Error: {str(e)}",
                action="Error handling",
                reasoning="Exception during trajectory generation"
            )
            trajectory.final_response = f"Failed to complete task: {str(e)}"
            trajectory.success = False
            return trajectory
    
    async def self_contrast_analysis(
        self, 
        query: str, 
        trajectories: List[Trajectory]
    ) -> List[MemoryItem]:
        """
        Perform self-contrast analysis on multiple trajectories.
        
        Args:
            query: Original query
            trajectories: List of trajectories to analyze
            
        Returns:
            List of consolidated memory items
        """
        if not trajectories:
            return []
        
        # Create prompt for self-contrast analysis
        prompt = create_parallel_scaling_prompt(query, trajectories)
        
        try:
            # Use structured output to get consolidated memories
            from .models import MemoryExtractionResult

            result = await self.agent.agent.run(prompt, output_type=MemoryExtractionResult)

            return result.output.memory_items
            
        except Exception as e:
            print(f"Self-contrast analysis failed: {e}")
            return []
    
    async def run_parallel_scaling(self, query: str) -> ParallelScalingResult:
        """
        Run complete parallel scaling process.
        
        Args:
            query: Query to process
            
        Returns:
            ParallelScalingResult with trajectories and consolidated memories
        """
        # Generate parallel trajectories
        trajectories = await self.generate_parallel_trajectories(query)
        
        # Perform self-contrast analysis
        consolidated_memories = await self.self_contrast_analysis(query, trajectories)
        
        return ParallelScalingResult(
            trajectories=trajectories,
            consolidated_memories=consolidated_memories,
            contrast_reasoning="Self-contrast analysis completed"
        )


class SequentialScaling:
    """Sequential scaling implementation with self-refinement."""
    
    def __init__(
        self,
        agent: ReasoningAgent
    ):
        """
        Initialize sequential scaling.

        Args:
            agent: The reasoning agent to use
        """
        self.agent = agent
    
    async def generate_initial_trajectory(self, query: str) -> Trajectory:
        """Generate initial trajectory."""
        try:
            await self.agent.run_task(query)
            return self.agent.current_trajectory
        except Exception as e:
            # Create a failure trajectory
            trajectory = Trajectory(query=query)
            trajectory.add_step(
                observation=f"Error: {str(e)}",
                action="Error handling",
                reasoning="Exception during initial trajectory generation"
            )
            trajectory.final_response = f"Failed to complete task: {str(e)}"
            trajectory.success = False
            return trajectory
    
    async def refine_trajectory(
        self, 
        trajectory: Trajectory, 
        refinement_step: int
    ) -> Trajectory:
        """
        Refine a trajectory through self-reflection.
        
        Args:
            trajectory: Trajectory to refine
            refinement_step: Current refinement step number
            
        Returns:
            Refined trajectory
        """
        # Create refinement prompt
        prompt = create_sequential_refinement_prompt(trajectory, refinement_step)
        
        try:
            # Get refined response
            refined_response = await self.agent.agent.run(prompt)
            
            # Create refined trajectory
            refined_trajectory = Trajectory(query=trajectory.query)
            
            # Copy original steps
            for step in trajectory.steps:
                refined_trajectory.add_step(
                    observation=step.observation,
                    action=step.action,
                    reasoning=step.reasoning
                )
            
            # Add refinement step
            refined_trajectory.add_step(
                observation=f"Refinement step {refinement_step}",
                action="Self-reflection and improvement",
                reasoning=refined_response
            )
            
            refined_trajectory.final_response = refined_response
            refined_trajectory.success = True  # Assume refinement improves success
            
            return refined_trajectory
            
        except Exception as e:
            print(f"Trajectory refinement failed: {e}")
            return trajectory  # Return original if refinement fails
    
    async def extract_refinement_memories(
        self, 
        initial_trajectory: Trajectory, 
        refined_trajectory: Trajectory
    ) -> List[MemoryItem]:
        """
        Extract memories from the refinement process.
        
        Args:
            initial_trajectory: Original trajectory
            refined_trajectory: Refined trajectory
            
        Returns:
            List of extracted memory items
        """
        # Create prompt for refinement memory extraction
        prompt = f"""You are an expert in analyzing agent self-improvement processes. You will receive an initial trajectory and a refined trajectory showing how the agent improved its approach.

Guidelines: Extract useful insights about the refinement process and self-improvement strategies that can be generalized to future tasks.

Initial Trajectory:
{initial_trajectory.model_dump_json()}

Refined Trajectory:
{refined_trajectory.model_dump_json()}

Please extract 1-3 memory elements about the refinement process in the following JSON format:
{{
    "memory_items": [
        {{
            "title": "Brief title of the refinement insight",
            "description": "One-sentence description of the insight",
            "content": "Detailed explanation of the refinement strategy and when to apply it"
        }}
    ],
    "extraction_reasoning": "Your reasoning for these extractions",
    "trajectory_type": "refinement"
}}
"""
        
        try:
            from .models import MemoryExtractionResult

            result = await self.agent.agent.run(prompt, output_type=MemoryExtractionResult)

            return result.output.memory_items
            
        except Exception as e:
            print(f"Refinement memory extraction failed: {e}")
            return []
    
    async def run_sequential_scaling(self, query: str) -> SequentialScalingResult:
        """
        Run complete sequential scaling process.
        
        Args:
            query: Query to process
            
        Returns:
            SequentialScalingResult with initial, refined trajectory and extracted memories
        """
        # Generate initial trajectory
        initial_trajectory = await self.generate_initial_trajectory(query)
        
        # Perform refinements
        current_trajectory = initial_trajectory
        refinement_steps = []
        
        for step in range(1, config.sequential_refinement_steps + 1):
            refined_trajectory = await self.refine_trajectory(current_trajectory, step)
            refinement_steps.append(f"Refinement step {step}: {refined_trajectory.final_response}")
            current_trajectory = refined_trajectory
        
        # Extract memories from refinement process
        extracted_memories = await self.extract_refinement_memories(
            initial_trajectory, 
            current_trajectory
        )
        
        return SequentialScalingResult(
            initial_trajectory=initial_trajectory,
            refined_trajectory=current_trajectory,
            refinement_steps=refinement_steps,
            extracted_memories=extracted_memories
        )
