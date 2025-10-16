"""Tests for data models."""

import pytest
from datetime import datetime
from src.models import MemoryItem, Trajectory, TrajectoryStep, TrajectoryEvaluation, StoredMemory


def test_memory_item_creation():
    """Test MemoryItem creation and validation."""
    memory = MemoryItem(
        title="Test Strategy",
        description="A test strategy for demonstration",
        content="This is a detailed explanation of the test strategy."
    )
    
    assert memory.title == "Test Strategy"
    assert memory.description == "A test strategy for demonstration"
    assert memory.content == "This is a detailed explanation of the test strategy."


def test_trajectory_step_creation():
    """Test TrajectoryStep creation."""
    step = TrajectoryStep(
        step_number=1,
        observation="Observed something",
        action="Took an action",
        reasoning="Because of this reasoning"
    )
    
    assert step.step_number == 1
    assert step.observation == "Observed something"
    assert step.action == "Took an action"
    assert step.reasoning == "Because of this reasoning"
    assert isinstance(step.timestamp, datetime)


def test_trajectory_creation():
    """Test Trajectory creation and step addition."""
    trajectory = Trajectory(query="Test query")
    
    assert trajectory.query == "Test query"
    assert len(trajectory.steps) == 0
    assert trajectory.final_response is None
    assert trajectory.success is None
    
    # Add a step
    trajectory.add_step("Observed something", "Took action", "Reasoning")
    
    assert len(trajectory.steps) == 1
    assert trajectory.steps[0].step_number == 1
    assert trajectory.steps[0].observation == "Observed something"
    assert trajectory.steps[0].action == "Took action"
    assert trajectory.steps[0].reasoning == "Reasoning"


def test_trajectory_evaluation_creation():
    """Test TrajectoryEvaluation creation."""
    evaluation = TrajectoryEvaluation(
        success=True,
        reasoning="The trajectory was successful because..."
    )
    
    assert evaluation.success is True
    assert evaluation.reasoning == "The trajectory was successful because..."
    assert evaluation.confidence is None
    assert isinstance(evaluation.created_at, datetime)


def test_stored_memory_creation():
    """Test StoredMemory creation."""
    memory_item = MemoryItem(
        title="Test Memory",
        description="Test description",
        content="Test content"
    )
    
    stored_memory = StoredMemory(
        memory_item=memory_item,
        source_query="Test query",
        source_query_embedding=[0.1, 0.2, 0.3]
    )
    
    assert stored_memory.memory_item == memory_item
    assert stored_memory.source_query == "Test query"
    assert stored_memory.source_query_embedding == [0.1, 0.2, 0.3]
    assert stored_memory.usage_count == 0
    assert stored_memory.last_used is None
    assert isinstance(stored_memory.created_at, datetime)
