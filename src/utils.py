"""Utility functions for ReasoningBank system."""

import numpy as np
from typing import List, Dict, Any
from .models import MemoryItem, Trajectory, TrajectoryEvaluation


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    vec1_np = np.array(vec1)
    vec2_np = np.array(vec2)
    
    # Calculate cosine similarity
    dot_product = np.dot(vec1_np, vec2_np)
    norm1 = np.linalg.norm(vec1_np)
    norm2 = np.linalg.norm(vec2_np)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def format_memories_for_prompt(memories: List[MemoryItem]) -> str:
    """Format memory items for inclusion in agent system prompt."""
    if not memories:
        return ""
    
    formatted_memories = []
    for i, memory in enumerate(memories, 1):
        formatted_memory = f"""
Memory {i}:
Title: {memory.title}
Description: {memory.description}
Content: {memory.content}
"""
        formatted_memories.append(formatted_memory.strip())
    
    return "\n\n".join(formatted_memories)


def format_trajectory_for_evaluation(trajectory: Trajectory) -> str:
    """Format trajectory for LLM-as-a-Judge evaluation."""
    formatted_steps = []
    for step in trajectory.steps:
        step_text = f"Step {step.step_number}:\n"
        step_text += f"Observation: {step.observation}\n"
        step_text += f"Action: {step.action}\n"
        if step.reasoning:
            step_text += f"Reasoning: {step.reasoning}\n"
        formatted_steps.append(step_text.strip())
    
    trajectory_text = f"""
Original Query: {trajectory.query}

Trajectory Steps:
{chr(10).join(formatted_steps)}

Final Response: {trajectory.final_response or "No final response provided"}
"""
    return trajectory_text.strip()


def format_trajectory_for_extraction(trajectory: Trajectory, evaluation: TrajectoryEvaluation) -> str:
    """Format trajectory for memory extraction."""
    trajectory_text = format_trajectory_for_evaluation(trajectory)
    
    extraction_text = f"""
{trajectory_text}

Evaluation Result: {"SUCCESS" if evaluation.success else "FAILURE"}
Evaluation Reasoning: {evaluation.reasoning}
"""
    return extraction_text.strip()


def create_llm_judge_prompt(trajectory: Trajectory) -> str:
    """Create prompt for LLM-as-a-Judge evaluation."""
    trajectory_text = format_trajectory_for_evaluation(trajectory)
    
    prompt = f"""You are an expert in evaluating agent performance for task completion. The agent's goal is to help users complete tasks effectively.

Given the user's intent, the agent's action history, the final state, and the agent's response to the user, your task is to determine whether the agent's task execution was successful or not.

{trajectory_text}

Format your response in two lines as shown below:
Thoughts: <your thoughts and reasoning process>
Status: "success" or "failure"
"""
    return prompt


def create_success_extraction_prompt(trajectory: Trajectory, evaluation: TrajectoryEvaluation) -> str:
    """Create prompt for extracting memories from successful trajectories."""
    trajectory_text = format_trajectory_for_extraction(trajectory, evaluation)
    
    prompt = f"""You are an expert in web navigation. You will receive a user query and the corresponding trajectory showing how the agent successfully completed the task.

Guidelines: You must extract and summarize useful insights in the format of memory elements, based on the successful agent trajectory. The goal of the summarized memory elements is to be helpful and generalizable for future, similar tasks.

Important notes:
- First, you must think about why the trajectory was successful, then summarize the insights.
- You can extract a maximum of 3 memory elements from the trajectory.
- Do not repeat similar or overlapping elements.
- Do not mention specific websites, queries, or text content; focus on generalized insights.

{trajectory_text}

Please extract 1-3 memory elements in the following JSON format:
{{
    "memory_items": [
        {{
            "title": "Brief title of the strategy",
            "description": "One-sentence description of the strategy",
            "content": "Detailed explanation of the strategy and when to use it"
        }}
    ],
    "extraction_reasoning": "Your reasoning for these extractions",
    "trajectory_type": "success"
}}
"""
    return prompt


def create_failure_extraction_prompt(trajectory: Trajectory, evaluation: TrajectoryEvaluation) -> str:
    """Create prompt for extracting memories from failed trajectories."""
    trajectory_text = format_trajectory_for_extraction(trajectory, evaluation)
    
    prompt = f"""You are an expert in web navigation. You will receive a user query and the corresponding trajectory showing how the agent attempted to solve the task but failed.

Guidelines: You must extract and summarize useful insights in the format of memory elements, based on the failed agent trajectory. The goal of the summarized memory elements is to be helpful and generalizable for future, similar tasks.

Important notes:
- First, you must think about and reflect on why the trajectory failed, then summarize what lessons you learned or what strategies can be applied to prevent failure in the future.
- You can extract a maximum of 3 memory elements from the trajectory.
- Do not repeat similar or overlapping elements.
- Do not mention specific websites, queries, or text content; focus on generalized insights.

{trajectory_text}

Please extract 1-3 memory elements in the following JSON format:
{{
    "memory_items": [
        {{
            "title": "Brief title of the lesson/strategy",
            "description": "One-sentence description of the lesson",
            "content": "Detailed explanation of what went wrong and how to avoid it"
        }}
    ],
    "extraction_reasoning": "Your reasoning for these extractions",
    "trajectory_type": "failure"
}}
"""
    return prompt


def create_parallel_scaling_prompt(query: str, trajectories: List[Trajectory]) -> str:
    """Create prompt for parallel scaling self-contrast analysis."""
    trajectory_texts = []
    for i, trajectory in enumerate(trajectories, 1):
        trajectory_text = f"Trajectory {i}:\n{format_trajectory_for_evaluation(trajectory)}"
        trajectory_texts.append(trajectory_text)
    
    prompt = f"""You are an expert in web navigation. You will receive a user query and multiple trajectories showing how the agent attempted to perform the task. Some trajectories may be successful, others may not.

Guidelines: Your goal is to compare and contrast these trajectories to identify the most useful and generalizable strategies as memory elements. Apply "self-contrast" reasoning:

- Identify patterns and strategies that consistently led to success.
- Identify errors or inefficiencies from failed trajectories and formulate preventive strategies.
- Prefer strategies that can be generalized beyond specific sites or exact formulations.

User Query: {query}

{chr(10).join(trajectory_texts)}

Please extract consolidated memory elements in the following JSON format:
{{
    "memory_items": [
        {{
            "title": "Brief title of the strategy",
            "description": "One-sentence description of the strategy",
            "content": "Detailed explanation of the strategy and when to use it"
        }}
    ],
    "contrast_reasoning": "Your reasoning for the self-contrast analysis"
}}
"""
    return prompt


def create_sequential_refinement_prompt(trajectory: Trajectory, step: int) -> str:
    """Create prompt for sequential scaling self-refinement."""
    trajectory_text = format_trajectory_for_evaluation(trajectory)
    
    if step == 1:
        instruction = """Important: Let's carefully analyze the previous trajectory, including your reasoning steps and actions taken. Pay special attention to whether you used the correct elements on the page and whether your response addresses the user's query. If you find inconsistencies, correct them. If everything seems correct, confirm your final answer."""
    else:
        instruction = "Let's check again."
    
    prompt = f"""{instruction}

{trajectory_text}

Please provide your refined analysis and response.
"""
    return prompt
