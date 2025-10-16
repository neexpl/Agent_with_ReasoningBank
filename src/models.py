"""Pydantic data models for ReasoningBank system."""

from typing import List, Optional, Any, Dict
from pydantic import BaseModel, Field
from datetime import datetime


class MemoryItem(BaseModel):
    """Represents a single, structured knowledge element in ReasoningBank."""
    
    title: str = Field(..., description="Concise, unique identifier summarizing the strategy or reasoning pattern")
    description: str = Field(..., description="One-sentence summary that precisely describes the purpose of this memory element")
    content: str = Field(..., description="Detailed description of conclusions, reasoning logic, or specific operational steps the agent should consider in the future")


class TrajectoryStep(BaseModel):
    """Represents a single step in an agent's trajectory."""
    
    step_number: int = Field(..., description="Sequential step number in the trajectory")
    observation: str = Field(..., description="What the agent observed at this step")
    action: str = Field(..., description="What action the agent took at this step")
    reasoning: Optional[str] = Field(None, description="Agent's reasoning for this action")
    timestamp: datetime = Field(default_factory=datetime.now, description="When this step occurred")


class Trajectory(BaseModel):
    """Represents a complete, raw experience of the agent during one task execution."""
    
    query: str = Field(..., description="Original user query that initiated this trajectory")
    steps: List[TrajectoryStep] = Field(default_factory=list, description="Chronological sequence of agent interactions")
    final_response: Optional[str] = Field(None, description="Agent's final response to the user")
    success: Optional[bool] = Field(None, description="Whether the task was completed successfully")
    created_at: datetime = Field(default_factory=datetime.now, description="When this trajectory was created")
    
    def add_step(self, observation: str, action: str, reasoning: Optional[str] = None) -> None:
        """Add a new step to the trajectory."""
        step = TrajectoryStep(
            step_number=len(self.steps) + 1,
            observation=observation,
            action=action,
            reasoning=reasoning
        )
        self.steps.append(step)


class TrajectoryEvaluation(BaseModel):
    """Result from LLM-as-a-Judge evaluation of a trajectory."""
    
    success: bool = Field(..., description="Whether the trajectory was successful")
    reasoning: str = Field(..., description="LLM's reasoning for the evaluation")
    confidence: Optional[float] = Field(None, description="Confidence score (0.0 to 1.0)")
    created_at: datetime = Field(default_factory=datetime.now, description="When this evaluation was created")


class StoredMemory(BaseModel):
    """Internal storage format for memories in ReasoningBank."""
    
    memory_item: MemoryItem = Field(..., description="The structured knowledge element")
    source_query: str = Field(..., description="Original query that led to this memory")
    source_query_embedding: List[float] = Field(..., description="Embedding vector for the source query")
    created_at: datetime = Field(default_factory=datetime.now, description="When this memory was created")
    usage_count: int = Field(default=0, description="How many times this memory has been retrieved")
    last_used: Optional[datetime] = Field(None, description="When this memory was last retrieved")


class MemoryExtractionResult(BaseModel):
    """Result from memory extraction process."""
    
    memory_items: List[MemoryItem] = Field(..., description="Extracted memory items (max 3)")
    extraction_reasoning: str = Field(..., description="Reasoning for the extraction choices")
    trajectory_type: str = Field(..., description="Type of trajectory (success/failure)")


class ParallelScalingResult(BaseModel):
    """Result from parallel scaling (MaTTS) process."""
    
    trajectories: List[Trajectory] = Field(..., description="Multiple trajectories generated in parallel")
    consolidated_memories: List[MemoryItem] = Field(..., description="Consolidated memories from self-contrast analysis")
    contrast_reasoning: str = Field(..., description="Reasoning from the self-contrast process")


class SequentialScalingResult(BaseModel):
    """Result from sequential scaling (MaTTS) process."""
    
    initial_trajectory: Trajectory = Field(..., description="Initial trajectory")
    refined_trajectory: Trajectory = Field(..., description="Final refined trajectory")
    refinement_steps: List[str] = Field(..., description="List of refinement steps taken")
    extracted_memories: List[MemoryItem] = Field(..., description="Memories extracted from refinement process")
