# Updated Agent.run_task() Flow Diagram

```mermaid
flowchart TD
    A[agent.run_task] --> B[Initialize Trajectory]
    B --> C[Retrieve Relevant Memories from ReasoningBank]
    C --> D[Create Enhanced System Prompt with Memories]
    D --> E[Update Agent System Prompt]
    E --> F[Run Pydantic AI Agent with Enhanced Context]
    F --> G[Get Agent Response]
    G --> H[Record Final Response in Trajectory]
    H --> I[LLM-as-a-Judge: Evaluate Trajectory Success/Failure]
    I --> J[Choose Extraction Strategy based on Evaluation]
    J -->|Success| K[Extract Success-based MemoryItems]
    J -->|Failure| L[Extract Failure-based MemoryItems]
    K --> M[Store New MemoryItems in ReasoningBank]
    L --> M
    M --> N[Generate Source Query Embeddings for New Memories]
    N --> O[Save Memory Bank to Disk]
    O --> P[Return Response to User]
    
    F -->|Error| Q[Record Error in Trajectory]
    Q --> R[Still Process for Learning]
    R --> I
    R -->|Re-raise| S[Raise Exception]
```
