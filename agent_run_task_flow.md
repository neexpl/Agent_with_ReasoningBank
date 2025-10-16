# Agent.run_task() Flow Diagram

```mermaid
flowchart TD
    A[agent.run_task] --> B[Initialize Trajectory]
    B --> C[Retrieve Relevant Memories from ReasoningBank]
    C --> D[Generate Query Embedding]
    D --> E[Calculate Cosine Similarities with Stored Memories]
    E --> F[Sort by Similarity & Update Usage Stats]
    F --> G[Format MemoryItems for System Prompt]
    G --> H[Create Enhanced System Prompt with Memories]
    H --> I[Update Agent System Prompt]
    I --> J[Run Pydantic AI Agent with Enhanced Context]
    J --> K[Get Agent Response]
    K --> L[Record Final Response in Trajectory]
    L --> M[Process Trajectory for Learning]
    M --> N[LLM-as-a-Judge: Evaluate Trajectory Success/Failure]
    N --> O[Choose Extraction Strategy based on Evaluation]
    O -->|Success| P[Extract Success-based MemoryItems]
    O -->|Failure| Q[Extract Failure-based MemoryItems]
    P --> R[Store New MemoryItems in ReasoningBank]
    Q --> R
    R --> S[Generate Source Query Embeddings for New Memories]
    S --> T[Save Memory Bank to Disk]
    T --> U[Return Response to User]
    
    %% Error Handling
    J -->|Error| V[Record Error in Trajectory]
    V --> W[Still Process for Learning]
    W --> N
    W -->|Re-raise| X[Raise Exception]
    
    %% Memory Retrieval Details
    C --> C1[Check if Memory Storage Empty]
    C1 -->|Yes| C2[Return Empty List]
    C1 -->|No| D
    C2 --> H
    
    %% Memory Storage Details
    R --> R1[For Each MemoryItem]
    R1 --> R2[Generate Source Query Embedding]
    R2 --> R3[Create StoredMemory Object]
    R3 --> R4[Add to In-Memory Storage]
    R4 --> R5[More Items?]
    R5 -->|Yes| R1
    R5 -->|No| S
    
    %% Evaluation Details
    N --> N1[Create LLM-as-a-Judge Prompt]
    N1 --> N2[Run EvaluationAgent with TrajectoryEvaluation]
    N2 --> N3[Get Success/Failure + Reasoning]
    N3 --> O
    
    %% Memory Extraction Details
    P --> P1[Create Success Extraction Prompt]
    P1 --> P2[Run EvaluationAgent with MemoryExtractionResult]
    P2 --> P3[Extract Max 3 Success MemoryItems]
    P3 --> R
    
    Q --> Q1[Create Failure Extraction Prompt]
    Q1 --> Q2[Run EvaluationAgent with MemoryExtractionResult]
    Q2 --> Q3[Extract Max 3 Failure MemoryItems]
    Q3 --> R
    
```

## Key Components and Flow

### 1. **Initialization Phase**
- Creates a new `Trajectory` object to track the agent's execution
- Sets up the query and timestamp

### 2. **Memory Retrieval Phase** (Step 2 from technical.md)
- Uses `ReasoningBank.retrieve()` to find relevant past experiences
- Generates embedding for the current query using embedding provider
- Calculates cosine similarity with all stored memory embeddings
- Updates usage statistics for retrieved memories
- Formats `MemoryItem` objects for inclusion in the system prompt

### 3. **Context Enhancement Phase** (Step 3 from technical.md)
- Creates enhanced system prompt with retrieved memories
- Updates the Pydantic AI agent's system prompt with relevant memories
- Agent is instructed on how to use the additional knowledge

### 4. **Task Execution Phase** (Step 4 from technical.md)
- Runs the agent with enhanced context
- Captures the agent's response
- Records final response in the trajectory

### 5. **Learning Phase** (Steps 5-6 from technical.md)
- **LLM-as-a-Judge Evaluation**: Uses `EvaluationAgent` to evaluate trajectory (success/failure)
- **Memory Extraction**: Chooses extraction strategy based on evaluation result:
  - **Success trajectories**: Extract validated and generalized effective strategies
  - **Failure trajectories**: Extract counterfactual signals and preventive strategies
- **Memory Consolidation**: Stores new `MemoryItem` objects in `ReasoningBank`
- **Persistence**: Saves memory bank to disk

### 6. **Error Handling**
- If any step fails, the error is recorded in the trajectory
- Learning still occurs even for failed executions (autonomous learning)
- Exception is re-raised after learning is complete

## Key Classes Involved

- **ReasoningAgent**: Main orchestrator
- **ReasoningBank**: Memory storage and retrieval
- **EvaluationAgent**: Trajectory evaluation and memory extraction
- **Trajectory**: Execution tracking
- **MemoryItem**: Structured knowledge elements
- **Pydantic AI Agent**: Core LLM execution

## Memory Lifecycle (Autonomous Learning Loop)

1. **Retrieval**: Past experiences inform current execution (semantic similarity search)
2. **Context Enhancement**: Retrieved memories are injected into system prompt
3. **Execution**: Agent performs task with enhanced memory context
4. **LLM-as-a-Judge Evaluation**: Autonomous evaluation of trajectory success/failure
5. **Strategy-based Extraction**: Different extraction strategies for success vs failure
6. **Memory Consolidation**: New insights are embedded and stored for future use
7. **Persistence**: Memory bank is saved to disk for long-term storage

## Key Technical Details from Specification

- **Autonomous Learning**: Agent self-evaluates without external ground truth data
- **Dual Extraction Strategies**: Success trajectories validate strategies, failure trajectories provide counterfactual signals
- **Maximum 3 MemoryItems**: Prevents redundancy and forces synthesis of key insights
- **Source Query Embeddings**: Embeddings are generated for original queries, not memory content
- **Separate Evaluation Model**: Stronger model recommended for evaluation and extraction tasks
- **Cosine Similarity**: Used for semantic memory retrieval
- **Usage Statistics**: Tracks memory usage for optimization
