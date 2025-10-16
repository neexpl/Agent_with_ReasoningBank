"""Comprehensive example demonstrating ReasoningBank agent capabilities."""

import asyncio
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Load environment variables
load_dotenv()

from src import ReasoningAgent, EvaluationAgent, ParallelScaling, SequentialScaling, Trajectory, TrajectoryStep


async def basic_agent_example():
    """Demonstrate basic agent functionality with memory learning."""
    print("=== Basic Agent Example ===")
    
    # Create agent with OpenAI
    agent = ReasoningAgent(
        llm_model_string="openai:gpt-5-nano",
        evaluation_model_string="openai:gpt-5",  # Stronger model for evaluation
        embedding_provider_string="openai:text-embedding-3-small",
        storage_path="./example_memory_bank.yaml"
    )
    
    # Run some tasks to build memory
    queries = [
        "How do I find the best restaurants in a new city?",
        "What's the most efficient way to organize my daily tasks?",
        "How can I improve my productivity at work?",
        "What are some good strategies for learning a new language?",
        "How do I find the best restaurants in a new city?"  # Repeat to test memory retrieval
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n--- Task {i}: {query} ---")
        try:
            response = await agent.run_task(query)
            print(f"Response: {response}")
            
            # Show memory stats
            stats = agent.get_memory_stats()
            print(f"Memory stats: {stats['total_memories']} memories, {stats['total_usage']} total usage")
            
        except Exception as e:
            print(f"Error: {e}")
    
    print(f"\nFinal memory count: {agent.get_memory_count()}")


async def provider_switching_example():
    """Demonstrate switching between different providers."""
    print("\n=== Provider Switching Example ===")
    
    # Start with OpenAI
    agent = ReasoningAgent(
        llm_model_string="openai:gpt-5-nano",
        evaluation_model_string="openai:gpt-5",
        embedding_provider_string="openai:text-embedding-3-small",
        storage_path="./example_memory_bank.yaml"
    )
    
    query = "What are the key principles of effective communication?"
    
    print("Using OpenAI...")
    try:
        response = await agent.run_task(query)
        print(f"OpenAI Response: {response[:200]}...")
    except Exception as e:
        print(f"OpenAI Error: {e}")
    
    # Switch to Anthropic (if API key is available)
    if os.getenv("ANTHROPIC_API_KEY"):
        print("\nSwitching to Anthropic...")
        agent.switch_llm_model("anthropic:claude-3-5-sonnet")
        
        try:
            response = await agent.run_task(query)
            print(f"Anthropic Response: {response[:200]}...")
        except Exception as e:
            print(f"Anthropic Error: {e}")
    else:
        print("Anthropic API key not available, skipping...")


async def separate_evaluation_example():
    """Demonstrate separate evaluation model for memory lifecycle tasks."""
    print("\n=== Separate Evaluation Model Example ===")

    # Create agent with separate evaluation model (stronger model for evaluation)
    agent = ReasoningAgent(
        llm_model_string="openai:gpt-5-nano",  # Lighter model for main tasks
        evaluation_model_string="openai:gpt-5",  # Stronger model for evaluation
        embedding_provider_string="openai:text-embedding-3-small",
        storage_path="./example_memory_bank.yaml"
    )

    # Configure evaluation agent to use a stronger model
    print("Main agent using: gpt-4o-mini")
    print("Evaluation agent using: gpt-4o (stronger model)")

    # Show current evaluation provider info
    eval_info = agent.get_evaluation_model_info()
    print(f"Evaluation provider: {eval_info['model']}")

    query = "How can I develop better study habits for long-term learning?"

    print(f"\nRunning task: {query}")
    try:
        response = await agent.run_task(query)
        print(f"Response: {response[:200]}...")

        # Show memory stats
        stats = agent.get_memory_stats()
        print(f"Memory stats: {stats['total_memories']} memories, {stats['total_usage']} total usage")

        print("\nDemonstrating evaluation provider switching...")

        # Switch evaluation provider to an even stronger model (if available)
        if os.getenv("ANTHROPIC_API_KEY"):
            agent.switch_evaluation_model("anthropic:claude-3-5-sonnet")
            print("Switched evaluation provider to Claude 3.5 Sonnet")

            # Run another task with the new evaluation model
            query2 = "What are effective strategies for managing stress during exams?"
            print(f"\nRunning task with new evaluation model: {query2}")
            response2 = await agent.run_task(query2)
            print(f"Response: {response2[:200]}...")

            # Show updated memory stats
            stats2 = agent.get_memory_stats()
            print(f"Updated memory stats: {stats2['total_memories']} memories, {stats2['total_usage']} total usage")

            # Switch back to original evaluation provider
            agent.switch_evaluation_model("openai:gpt-4o")
            print("Switched back to GPT-4o for evaluation")

        # Run another task to demonstrate continued functionality
        query3 = "How do I maintain work-life balance while pursuing career advancement?"
        print(f"\nRunning additional task: {query3}")
        response3 = await agent.run_task(query3)
        print(f"Response: {response3[:200]}...")

    except Exception as e:
        print(f"Separate evaluation example error: {e}")


async def parallel_scaling_example():
    """Demonstrate parallel scaling (MaTTS) functionality."""
    print("\n=== Parallel Scaling Example ===")

    # Create agent
    agent = ReasoningAgent(
        llm_model_string="openai:gpt-5-nano",
        evaluation_model_string="openai:gpt-5",
        embedding_provider_string="openai:text-embedding-3-small",
        storage_path="./example_memory_bank.yaml"
    )
    
    # Create parallel scaling instance
    parallel_scaling = ParallelScaling(agent)
    
    query = "How can I improve my time management skills?"
    
    print(f"Running parallel scaling for: {query}")
    
    try:
        result = await parallel_scaling.run_parallel_scaling(query)
        
        print(f"Generated {len(result.trajectories)} parallel trajectories")
        print(f"Extracted {len(result.consolidated_memories)} consolidated memories")
        
        for i, memory in enumerate(result.consolidated_memories, 1):
            print(f"\nMemory {i}:")
            print(f"  Title: {memory.title}")
            print(f"  Description: {memory.description}")
            print(f"  Content: {memory.content[:100]}...")
        
        # Store consolidated memories in the agent's memory bank
        for memory in result.consolidated_memories:
            await agent.reasoning_bank.add_memory(memory, query)
        
        print(f"\nStored {len(result.consolidated_memories)} consolidated memories")
        
    except Exception as e:
        print(f"Parallel scaling error: {e}")


async def sequential_scaling_example():
    """Demonstrate sequential scaling (MaTTS) functionality."""
    print("\n=== Sequential Scaling Example ===")

    # Create agent
    agent = ReasoningAgent(
        llm_model_string="openai:gpt-5-nano",
        evaluation_model_string="openai:gpt-5",
        embedding_provider_string="openai:text-embedding-3-small",
        storage_path="./example_memory_bank.yaml"
    )
    
    # Create sequential scaling instance
    sequential_scaling = SequentialScaling(agent)
    
    query = "What are the best practices for remote work?"
    
    print(f"Running sequential scaling for: {query}")
    
    try:
        result = await sequential_scaling.run_sequential_scaling(query)
        
        print(f"Initial trajectory steps: {len(result.initial_trajectory.steps)}")
        print(f"Refined trajectory steps: {len(result.refined_trajectory.steps)}")
        print(f"Refinement steps: {len(result.refinement_steps)}")
        print(f"Extracted memories: {len(result.extracted_memories)}")
        
        print("\nRefinement steps:")
        for i, step in enumerate(result.refinement_steps, 1):
            print(f"  {i}. {step[:100]}...")
        
        print("\nExtracted memories:")
        for i, memory in enumerate(result.extracted_memories, 1):
            print(f"  {i}. {memory.title}: {memory.description}")
        
        # Store extracted memories
        for memory in result.extracted_memories:
            await agent.reasoning_bank.add_memory(memory, query)
        
        print(f"\nStored {len(result.extracted_memories)} refinement memories")
        
    except Exception as e:
        print(f"Sequential scaling error: {e}")


async def evaluation_agent_example():
    """Demonstrate direct EvaluationAgent usage for trajectory evaluation and memory extraction."""
    print("\n=== EvaluationAgent Direct Usage Example ===")

    # Create a standalone EvaluationAgent with a stronger model
    evaluation_agent = EvaluationAgent(
        llm_model_string="openai:gpt-5",  # Stronger model for evaluation
        system_prompt="You are an expert at evaluating agent performance and extracting valuable insights."
    )

    # Create a sample trajectory to evaluate
    sample_trajectory = Trajectory(
        query="How can I improve my time management skills?",
        final_response="To improve time management, you should: 1) Use the Pomodoro Technique, 2) Prioritize tasks with the Eisenhower Matrix, 3) Set specific goals, 4) Minimize distractions, and 5) Take regular breaks.",
        success=True
    )

    # Add some trajectory steps
    sample_trajectory.add_step(
        observation="User asked about time management improvement",
        action="Analyzed the query and identified key areas for improvement",
        reasoning="Time management is a common productivity challenge that requires systematic approaches"
    )
    
    sample_trajectory.add_step(
        observation="Identified multiple proven techniques",
        action="Researched and compiled evidence-based time management strategies",
        reasoning="Different techniques work for different people, so providing multiple options increases success probability"
    )
    
    sample_trajectory.add_step(
        observation="User needs actionable advice",
        action="Provided specific, implementable steps with clear explanations",
        reasoning="Abstract advice is less helpful than concrete, actionable steps"
    )

    print(f"Created sample trajectory with {len(sample_trajectory.steps)} steps")
    print(f"Query: {sample_trajectory.query}")
    print(f"Final response: {sample_trajectory.final_response[:100]}...")

    try:
        # Step 1: Evaluate the trajectory
        print("\n--- Step 1: Evaluating Trajectory ---")
        evaluation = await evaluation_agent.evaluate_trajectory(sample_trajectory)
        print(f"Evaluation Result:")
        print(f"  Success: {evaluation.success}")
        print(f"  Reasoning: {evaluation.reasoning}")

        # Step 2: Extract memory items based on evaluation
        print("\n--- Step 2: Extracting Memory Items ---")
        memory_items = await evaluation_agent.extract_memory_items(sample_trajectory, evaluation)
        print(f"Extracted {len(memory_items)} memory items:")
        
        for i, memory in enumerate(memory_items, 1):
            print(f"\nMemory {i}:")
            print(f"  Title: {memory.title}")
            print(f"  Description: {memory.description}")
            print(f"  Content: {memory.content[:150]}...")

        # Step 3: Demonstrate complete memory lifecycle
        print("\n--- Step 3: Complete Memory Lifecycle ---")
        all_memories = await evaluation_agent.process_trajectory_for_memory(sample_trajectory)
        print(f"Complete processing extracted {len(all_memories)} total memory items")

        # Step 4: Demonstrate model switching
        print("\n--- Step 4: Model Switching ---")
        print(f"Current model: {evaluation_agent.get_model_info()['model']}")
        
        # Switch to a different model (if available)
        if os.getenv("ANTHROPIC_API_KEY"):
            evaluation_agent.switch_model("anthropic:claude-3-5-sonnet")
            print("Switched to Claude 3.5 Sonnet")
            print(f"New model: {evaluation_agent.get_model_info()['model']}")
            
            # Re-evaluate with the new model
            new_evaluation = await evaluation_agent.evaluate_trajectory(sample_trajectory)
            print(f"New evaluation result: Success={new_evaluation.success}")
        else:
            print("Anthropic API key not available, skipping model switch")

    except Exception as e:
        print(f"EvaluationAgent example error: {e}")
        import traceback
        traceback.print_exc()


async def memory_management_example():
    """Demonstrate memory management capabilities."""
    print("\n=== Memory Management Example ===")

    # Create agent
    agent = ReasoningAgent(
        llm_model_string="openai:gpt-5-nano",
        evaluation_model_string="openai:gpt-5",
        embedding_provider_string="openai:text-embedding-3-small",
        storage_path="./example_memory_bank.yaml"
    )
    
    # Show initial memory stats
    stats = agent.get_memory_stats()
    print(f"Initial memory stats: {stats}")
    
    # Retrieve memories for a query
    query = "productivity tips"
    memories = await agent.reasoning_bank.retrieve(query, top_k=3)
    
    print(f"\nRetrieved {len(memories)} memories for '{query}':")
    for i, memory in enumerate(memories, 1):
        print(f"  {i}. {memory.title}")
        print(f"     {memory.description}")
    
    # Show updated stats
    stats = agent.get_memory_stats()
    print(f"\nUpdated memory stats: {stats}")


async def main():
    """Run all examples."""
    print("ReasoningBank Agent Examples")
    print("=" * 50)
    
    # Check for required API keys
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not found in environment variables")
        print("Please set your OpenAI API key to run the examples")
        return
    
    try:
        # Run examples
        await basic_agent_example()
        #await provider_switching_example()
        #await separate_evaluation_example()
        #await evaluation_agent_example()  # New dedicated EvaluationAgent example
        # INSERT_YOUR_CODE
        input("Press Enter to continue to the next example...")
        await parallel_scaling_example()
        input("Press Enter to continue to the next example...")
        await sequential_scaling_example()
        input("Press Enter to continue to the next example...")
        #await memory_management_example()

        print("\n" + "=" * 50)
        print("All examples completed successfully!")

    except Exception as e:
        print(f"Example execution failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
