# Trajectory Usage in agent.run_task - Sequence Diagram

This diagram shows how the `Trajectory` model is used throughout the `agent.run_task` method in the ReasoningAgent system.

```mermaid
sequenceDiagram
    participant User
    participant ReasoningAgent
    participant Trajectory
    participant ReasoningBank
    participant EvaluationAgent
    participant PydanticAgent

    User->>ReasoningAgent: run_task(query)
    
    Note over ReasoningAgent: Step 1: Initialize Trajectory
    ReasoningAgent->>Trajectory: new Trajectory(query=query)
    Trajectory-->>ReasoningAgent: current_trajectory
    
    Note over ReasoningAgent: Step 2: Retrieve Relevant Memories
    ReasoningAgent->>ReasoningBank: retrieve(query, top_k)
    ReasoningBank-->>ReasoningAgent: memories: List[MemoryItem]
    
    Note over ReasoningAgent: Step 3: Create Enhanced System Prompt
    ReasoningAgent->>ReasoningAgent: _create_enhanced_system_prompt(memories)
    ReasoningAgent-->>ReasoningAgent: enhanced_system_prompt
    
    Note over ReasoningAgent: Step 4: Update Agent System Prompt
    ReasoningAgent->>PydanticAgent: system_prompt = enhanced_system_prompt
    
    Note over ReasoningAgent: Step 5: Run Pydantic AI Agent
    ReasoningAgent->>PydanticAgent: run(query)
    PydanticAgent-->>ReasoningAgent: result
    
    Note over ReasoningAgent: Step 6: Record Final Response in Trajectory
    ReasoningAgent->>Trajectory: final_response = result.data
    Trajectory-->>ReasoningAgent: updated trajectory
    
    Note over ReasoningAgent: Step 7: Process Trajectory for Learning
    ReasoningAgent->>ReasoningAgent: _process_trajectory_for_learning(query)
    
    Note over ReasoningAgent: Step 7a: LLM-as-a-Judge Evaluation
    ReasoningAgent->>EvaluationAgent: evaluate_trajectory(current_trajectory)
    EvaluationAgent-->>ReasoningAgent: TrajectoryEvaluation
    
    Note over ReasoningAgent: Step 7b: Extract Memory Items
    ReasoningAgent->>EvaluationAgent: extract_memory_items(trajectory, evaluation)
    EvaluationAgent-->>ReasoningAgent: memory_items: List[MemoryItem]
    
    Note over ReasoningAgent: Step 7c: Store New Memories
    loop For each memory_item
        ReasoningAgent->>ReasoningBank: add_memory(memory_item, query)
        ReasoningBank->>ReasoningBank: generate_embedding(query)
        ReasoningBank->>ReasoningBank: create StoredMemory
        ReasoningBank->>ReasoningBank: save_to_disk()
    end
    
    ReasoningAgent-->>User: response

    Note over ReasoningAgent,Trajectory: Error Handling Path
    alt Exception occurs
        ReasoningAgent->>Trajectory: add_step(observation="Error", action="Error handling")
        ReasoningAgent->>Trajectory: final_response = error_message
        ReasoningAgent->>ReasoningAgent: _process_trajectory_for_learning(query)
        ReasoningAgent-->>User: raise Exception
    end
```

## Key Trajectory Usage Points:

1. **Initialization**: A new `Trajectory` object is created at the start of each task with the user's query
2. **Step Tracking**: The trajectory can accumulate steps via `add_step()` method (used in error handling)
3. **Final Response**: The agent's final response is recorded in `trajectory.final_response`
4. **Learning Process**: The complete trajectory is passed to the evaluation agent for:
   - Success/failure evaluation (LLM-as-a-Judge)
   - Memory extraction based on evaluation results
   - Storage of extracted memories back to the ReasoningBank

## Trajectory Lifecycle:

- **Creation**: `Trajectory(query=query)` - initialized with user query
- **Population**: Steps and final response are added during execution
- **Evaluation**: Complete trajectory is evaluated for success/failure
- **Extraction**: Memories are extracted based on evaluation results
- **Storage**: Extracted memories are stored in ReasoningBank for future retrieval

The Trajectory serves as the complete record of an agent's experience during task execution, enabling autonomous learning through LLM-as-a-Judge evaluation and memory extraction.
