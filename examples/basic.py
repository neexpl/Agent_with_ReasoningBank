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
        llm_model_string="openai:gpt-5-mini",
        evaluation_model_string="openai:gpt-5",  # Stronger model for evaluation
        embedding_provider_string="openai:text-embedding-3-small",
        storage_path="./basic_memory_bank.yaml"
    )
    
    # Run some tasks to build memory
    queries = [
        "Ile to jest 2.11 + 3.01 - 2.5 * pi * 7.49 - 2?"  # Repeat to test memory retrieval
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

        print("\n" + "=" * 50)
        print("All examples completed successfully!")

    except Exception as e:
        print(f"Example execution failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())