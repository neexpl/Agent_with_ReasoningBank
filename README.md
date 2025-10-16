# ReasoningBank Agent

A self-evolving agent system with ReasoningBank memory architecture, orchestrated by Pydantic AI. This implementation provides a complete, production-ready system that enables agents to learn from their experiences and improve over time.

## Features

- **Self-Evolving Memory**: Agents automatically extract and store insights from their interactions
- **Multi-Provider Support**: Seamlessly switch between OpenAI, Anthropic, and Google providers
- **Memory-Aware Test-Time Scaling (MaTTS)**: Advanced techniques for generating richer experiences
- **Semantic Memory Retrieval**: Find relevant past experiences using embedding-based similarity
- **LLM-as-a-Judge**: Autonomous evaluation of agent performance without external labels
- **Pydantic AI Integration**: Modern, type-safe agent orchestration

## Architecture

The system is built around the ReasoningBank memory architecture with the following core components:

- **ReasoningBank**: Central memory management system with persistent storage
- **ReasoningAgent**: Main agent class with memory-enhanced prompts
- **EvaluationAgent**: Specialized agent for LLM-as-a-Judge evaluation and memory extraction
- **Provider Abstraction**: Support for multiple LLM and embedding providers
- **Memory Lifecycle**: Automated evaluation and extraction of insights
- **MaTTS**: Parallel and sequential scaling for enhanced learning

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd agent_ReasoningBank
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys
```

### Basic Usage

```python
import asyncio
from src import ReasoningAgent

async def main():
    # Create agent with OpenAI
    agent = ReasoningAgent(
        llm_model_string="openai:gpt-4o",
        evaluation_model_string="openai:gpt-4o",  # Stronger model for evaluation
        embedding_provider_string="openai:text-embedding-3-small",
        storage_path="./memory_bank.yaml"
    )
    
    # Run tasks - the agent learns from each interaction
    response1 = await agent.run_task("How do I improve my productivity?")
    response2 = await agent.run_task("What are good time management strategies?")
    
    # The agent now has memories from previous interactions
    response3 = await agent.run_task("How do I improve my productivity?")
    
    print(f"Memory count: {agent.get_memory_count()}")

asyncio.run(main())
```

## Configuration

### Environment Variables

Create a `.env` file with your API keys:

```env
# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here

# Anthropic Configuration
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# Google Cloud Configuration
GOOGLE_APPLICATION_CREDENTIALS=path/to/your/service-account-key.json
GOOGLE_CLOUD_PROJECT=your_project_id

# ReasoningBank Configuration
REASONING_BANK_STORAGE_PATH=./memory_bank.yaml
DEFAULT_LLM_PROVIDER=openai:gpt-4o
DEFAULT_EMBEDDING_PROVIDER=openai:text-embedding-3-small
```

### Provider Configuration

The system supports multiple providers with easy switching:

```python
# OpenAI
agent = ReasoningAgent(
    llm_provider_string="openai:gpt-4o",
    embedding_provider_string="openai:text-embedding-3-small"
)

# Anthropic
agent = ReasoningAgent(
        llm_model_string="anthropic:claude-3-5-sonnet",
    embedding_provider_string="openai:text-embedding-3-small"  # Can mix providers
)

# Google
agent = ReasoningAgent(
        llm_model_string="google:gemini-pro",
    embedding_provider_string="google:gemini-embedding-001"
)
```

## Advanced Features

### Memory-Aware Test-Time Scaling (MaTTS)

#### Parallel Scaling

Generate multiple trajectories in parallel and use self-contrast analysis:

```python
from src import ParallelScaling

parallel_scaling = ParallelScaling(agent)
result = await parallel_scaling.run_parallel_scaling("Your query here")

print(f"Generated {len(result.trajectories)} trajectories")
print(f"Extracted {len(result.consolidated_memories)} consolidated memories")
```

#### Sequential Scaling

Iteratively refine a single trajectory through self-reflection:

```python
from src import SequentialScaling

sequential_scaling = SequentialScaling(agent)
result = await sequential_scaling.run_sequential_scaling("Your query here")

print(f"Initial steps: {len(result.initial_trajectory.steps)}")
print(f"Refined steps: {len(result.refined_trajectory.steps)}")
print(f"Refinement memories: {len(result.extracted_memories)}")
```

### Memory Management

```python
# Get memory statistics
stats = agent.get_memory_stats()
print(f"Total memories: {stats['total_memories']}")
print(f"Total usage: {stats['total_usage']}")

# Retrieve specific memories
memories = await agent.reasoning_bank.retrieve("productivity tips", top_k=3)

# Delete specific memory
await agent.delete_memory("Memory Title")

# Clear all memories
await agent.clear_memories()
```

### Provider Switching

Switch providers at runtime:

```python
# Switch LLM provider
agent.switch_llm_model("anthropic:claude-3-5-sonnet")

# Switch embedding provider
agent.switch_embedding_provider("google:gemini-embedding-001")
```

## Examples

Run the comprehensive example script:

```bash
python examples/example.py
```

This demonstrates:
- Basic agent functionality with memory learning
- Provider switching between different LLM services
- Parallel scaling with self-contrast analysis
- Sequential scaling with self-refinement
- Memory management and retrieval

## API Reference

### ReasoningAgent

Main agent class with memory integration.

### EvaluationAgent

Specialized agent for evaluation and memory extraction tasks using stronger models.

```python
from src import EvaluationAgent

# Create evaluation agent with stronger model
eval_agent = EvaluationAgent(
    llm_provider_string="openai:gpt-4o",  # Stronger model for evaluation
    temperature=0.3  # Lower temperature for consistency
)

# Evaluate a trajectory
evaluation = await eval_agent.evaluate_trajectory(trajectory)

# Extract memory items
memories = await eval_agent.extract_memory_items(trajectory, evaluation)

# Process complete trajectory for memory
memories = await eval_agent.process_trajectory_for_memory(trajectory)

# Switch evaluation provider
eval_agent.switch_provider("anthropic:claude-3-5-sonnet")

# Adjust evaluation temperature
eval_agent.set_evaluation_temperature(0.1)
```

#### Methods

- `run_task(query: str) -> str`: Execute a task with memory retrieval and learning
- `get_memory_count() -> int`: Get the number of stored memories
- `get_memory_stats() -> Dict[str, Any]`: Get detailed memory statistics
- `switch_llm_model(model_string: str)`: Switch to a different LLM model
- `switch_evaluation_model(model_string: str)`: Switch to a different evaluation model
- `switch_embedding_provider(provider_string: str)`: Switch to a different embedding provider
- `clear_memories()`: Clear all memories from the bank
- `delete_memory(memory_title: str)`: Delete a specific memory by title

### ReasoningBank

Core memory management system.

#### Methods

- `add_memory(item: MemoryItem, source_query: str)`: Add a new memory item
- `retrieve(query: str, top_k: int) -> List[MemoryItem]`: Retrieve similar memories
- `save_to_disk()`: Persist memories to disk
- `load_from_disk()`: Load memories from disk

### Data Models

- `MemoryItem`: Structured knowledge element with title, description, and content
- `Trajectory`: Complete agent experience with steps and final response
- `TrajectoryStep`: Individual step in an agent's trajectory
- `TrajectoryEvaluation`: LLM-as-a-Judge evaluation result

## Memory Lifecycle

The system implements a complete memory lifecycle:

1. **Task Execution**: Agent receives query and retrieves relevant memories
2. **Memory-Enhanced Response**: Agent uses retrieved memories to inform its response
3. **Trajectory Recording**: Agent's actions and observations are recorded
4. **Autonomous Evaluation**: LLM-as-a-Judge evaluates the trajectory's success
5. **Memory Extraction**: Insights are extracted based on evaluation results
6. **Memory Storage**: New memories are stored with semantic embeddings
7. **Persistence**: Memories are saved to disk for future use

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

This implementation is based on the research paper "ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory" and uses Pydantic AI for modern agent orchestration.
