"""ReasoningAgent - Main agent class using Pydantic AI."""

from typing import List, Optional, Dict, Any, Callable
from pydantic_ai import Agent

from .models import Trajectory, MemoryItem
from .reasoning_bank import ReasoningBank
from .providers.factory import EmbeddingProviderFactory
from .evaluation_agent import EvaluationAgent
from .utils import format_memories_for_prompt
from .config import config


class ReasoningAgent:
    """Main agent class with ReasoningBank memory integration."""
    
    def __init__(
        self,
        llm_model_string: Optional[str] = None,
        embedding_provider_string: Optional[str] = None,
        evaluation_model_string: Optional[str] = None,
        storage_path: Optional[str] = None,
        tools: Optional[List[Callable]] = None,
        system_prompt: Optional[str] = None
    ):
        """
        Initialize ReasoningAgent.

        Args:
            llm_model_string: LLM model in format 'provider:model' (e.g., 'openai:gpt-4o')
            embedding_provider_string: Embedding provider in format 'provider:model'
            evaluation_model_string: Separate model for evaluation/extraction (stronger model recommended)
            storage_path: Path to memory bank storage
            tools: List of tools available to the agent
            system_prompt: Base system prompt for the agent
        """
        # Set up LLM model string (Pydantic AI handles provider selection)
        self.llm_model_string = llm_model_string or config.default_llm_model
        self.embedding_provider_string = embedding_provider_string or config.default_embedding_provider
        self.evaluation_model_string = evaluation_model_string or config.default_evaluation_model  # Use evaluation default if not specified

        # Create embedding provider instance
        self.embedding_provider = EmbeddingProviderFactory.create_embedding_provider_from_string(self.embedding_provider_string)
        
        # Initialize memory bank
        self.reasoning_bank = ReasoningBank(
            storage_path=storage_path,
            embedding_provider=self.embedding_provider
        )
        
        # Set up tools
        self.tools = tools or []
        
        # Set up system prompt
        self.base_system_prompt = system_prompt or self._get_default_system_prompt()
        
        # Create Pydantic AI agent
        self.agent = self._create_pydantic_agent()

        # Create evaluation agent for memory lifecycle tasks (stronger model recommended)
        self.evaluation_agent = EvaluationAgent(llm_model_string=self.evaluation_model_string)

        # Current trajectory for tracking
        self.current_trajectory: Optional[Trajectory] = None
    
    def _get_default_system_prompt(self) -> str:
        """Get default system prompt for the agent."""
        return """You are an intelligent agent capable of learning from your experiences. You have access to a memory bank that contains insights from your previous interactions.

When you receive a query, you will first retrieve relevant memories from your past experiences. Use these memories to inform your approach and improve your responses.

Guidelines:
1. Always consider the retrieved memories when formulating your response
2. Be specific and actionable in your responses
3. Think step by step and explain your reasoning
4. If you make mistakes, learn from them for future interactions

Available memories will be provided in your context. Use them wisely to provide better assistance."""
    
    def _create_pydantic_agent(self) -> Agent:
        """Create the Pydantic AI agent with memory integration."""
        # Create agent directly with model string (Pydantic AI handles model creation internally)
        agent = Agent(
            model=self.llm_model_string,
            tools=self.tools,
            system_prompt=self.base_system_prompt
        )
        
        return agent
    
    def _create_enhanced_system_prompt(self, memories: List[MemoryItem]) -> str:
        """
        Create enhanced system prompt with memories.
        Implements Step 3 of the autonomous learning loop.
        
        Args:
            memories: List of MemoryItem objects retrieved from ReasoningBank
            
        Returns:
            Enhanced system prompt with memories
        """
        if not memories:
            return self.base_system_prompt
        
        # Step 3: Format MemoryItems for System Prompt
        formatted_memories = format_memories_for_prompt(memories)
        
        # Step 3: Create Enhanced System Prompt with Memories
        enhanced_prompt = f"""{self.base_system_prompt}

RELEVANT MEMORIES FROM PAST EXPERIENCES:
{formatted_memories}

Use these memories to inform your approach and provide better assistance. Consider the strategies and lessons learned from previous interactions."""
        
        return enhanced_prompt
    
    async def run_task(self, query: str) -> str:
        """
        Execute a task with memory retrieval and learning.
        Implements the autonomous learning loop as described in the technical specification.
        
        Args:
            query: User query to process
            
        Returns:
            Agent's response to the query
        """
        # Step 1: Initialize Trajectory
        self.current_trajectory = Trajectory(query=query)
        
        try:
            # Step 2: Retrieve Relevant Memories from ReasoningBank
            memories = await self.reasoning_bank.retrieve(query, top_k=config.default_top_k)
            
            # Step 3: Create Enhanced System Prompt with Memories
            enhanced_system_prompt = self._create_enhanced_system_prompt(memories)
            
            # Step 4: Update Agent System Prompt
            self.agent.system_prompt = enhanced_system_prompt
            
            # Step 5: Run Pydantic AI Agent with Enhanced Context
            result = await self.agent.run(query)
            
            # Step 6: Record Final Response in Trajectory
            response = result.output
            self.current_trajectory.final_response = response
            
            # Step 7: Process Trajectory for Learning (LLM-as-a-Judge + Memory Extraction)
            await self._process_trajectory_for_learning(query)
            
            return response
            
        except Exception as e:
            # Error Handling: Record Error in Trajectory
            self.current_trajectory.add_step(
                observation=f"Error occurred: {str(e)}",
                action="Error handling",
                reasoning="Exception during task execution"
            )
            self.current_trajectory.final_response = f"An error occurred: {str(e)}"
            
            # Still Process for Learning (Autonomous Learning)
            await self._process_trajectory_for_learning(query)
            
            # Re-raise Exception
            raise
    
    async def _process_trajectory_for_learning(self, query: str) -> None:
        """
        Process current trajectory for memory extraction and storage.
        Implements the detailed learning flow from the diagram:
        - LLM-as-a-Judge: Evaluate trajectory success/failure
        - Choose Extraction Strategy based on evaluation
        - Extract MemoryItems (Success-based or Failure-based)
        - Store New MemoryItems in ReasoningBank
        - Generate Source Query Embeddings for New Memories
        - Save Memory Bank to Disk
        """
        if not self.current_trajectory:
            return

        try:
            # Step 1: LLM-as-a-Judge: Evaluate Trajectory Success/Failure
            evaluation = await self.evaluation_agent.evaluate_trajectory(self.current_trajectory)
            
            # Step 2: Choose Extraction Strategy based on Evaluation
            # Step 3: Extract MemoryItems based on Evaluation (Success/Failure)
            memory_items = await self.evaluation_agent.extract_memory_items(
                self.current_trajectory, evaluation
            )

            # Step 4: Store New MemoryItems in ReasoningBank
            # Step 5: Generate Source Query Embeddings for New Memories
            # Step 6: Save Memory Bank to Disk
            for memory_item in memory_items:
                await self.reasoning_bank.add_memory(
                    memory_item,
                    query  # Source query for embedding generation
                )

            print(f"Autonomous learning: Extracted and stored {len(memory_items)} memory items using LLM-as-a-Judge evaluation")

        except Exception as e:
            print(f"Failed to process trajectory for autonomous learning: {e}")
    
    def add_trajectory_step(self, observation: str, action: str, reasoning: Optional[str] = None) -> None:
        """Add a step to the current trajectory."""
        if self.current_trajectory:
            self.current_trajectory.add_step(observation, action, reasoning)
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get statistics about the agent's memory bank."""
        return self.reasoning_bank.get_memory_stats()
    
    def get_memory_count(self) -> int:
        """Get the number of stored memories."""
        return self.reasoning_bank.get_memory_count()
    
    async def clear_memories(self) -> None:
        """Clear all memories from the agent's memory bank."""
        self.reasoning_bank.clear_memories()
        await self.reasoning_bank.save_to_disk()
    
    async def delete_memory(self, memory_title: str) -> bool:
        """Delete a specific memory by title."""
        return await self.reasoning_bank.delete_memory(memory_title)
    
    def switch_llm_model(self, model_string: str) -> None:
        """Switch to a different LLM model."""
        self.llm_model_string = model_string
        self.agent = self._create_pydantic_agent()
    
    def switch_embedding_provider(self, provider_string: str) -> None:
        """Switch to a different embedding provider."""
        self.embedding_provider_string = provider_string
        self.embedding_provider = EmbeddingProviderFactory.create_embedding_provider_from_string(provider_string)
        self.reasoning_bank.embedding_provider = self.embedding_provider

    def switch_evaluation_model(self, model_string: str) -> None:
        """Switch to a different LLM model for evaluation and extraction tasks."""
        self.evaluation_model_string = model_string
        self.evaluation_agent.switch_model(model_string)

    def get_evaluation_model_info(self) -> Dict[str, str]:
        """Get information about the current evaluation model."""
        return self.evaluation_agent.get_model_info()
