"""Configuration management using Pydantic Settings."""

import os
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings


class ReasoningBankConfig(BaseSettings):
    """Configuration settings for ReasoningBank system."""
    
    # Storage configuration
    reasoning_bank_storage_path: str = Field(
        default="./memory_bank.yaml",
        description="Path to the memory bank storage file"
    )
    
    # Default models
    default_llm_model: str = Field(
        default="openai:gpt-5-mini",
        description="Default LLM model in format 'provider:model'"
    )
    default_evaluation_model: str = Field(
        default="openai:gpt-5",
        description="Default model for evaluation and memory extraction (stronger model recommended)"
    )
    default_embedding_provider: str = Field(
        default="openai:text-embedding-3-small",
        description="Default embedding provider in format 'provider:model'"
    )
    # Separate evaluation/extraction model (stronger model recommended)
    evaluation_llm_provider: str = Field(
        default="openai:gpt-5",
        description="LLM provider for evaluation and extraction tasks in format 'provider:model'"
    )
    
    # Embedding configuration
    embedding_dimension: int = Field(
        default=1536,
        description="Expected dimension of embedding vectors"
    )
    
    # API Keys (loaded from environment)
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(default=None, env="ANTHROPIC_API_KEY")
    google_application_credentials: Optional[str] = Field(default=None, env="GOOGLE_APPLICATION_CREDENTIALS")
    google_cloud_project: Optional[str] = Field(default=None, env="GOOGLE_CLOUD_PROJECT")
    
    # LLM configuration
    max_tokens: int = Field(default=2000, description="Maximum tokens for LLM responses")
    temperature: float = Field(default=0.7, description="Temperature for LLM generation")
    
    # Memory configuration
    max_memory_items_per_extraction: int = Field(
        default=3,
        description="Maximum number of memory items to extract from a trajectory"
    )
    default_top_k: int = Field(
        default=3,
        description="Default number of similar memories to retrieve"
    )
    
    # MaTTS configuration
    parallel_scaling_count: int = Field(
        default=3,
        description="Number of parallel trajectories for parallel scaling"
    )
    sequential_refinement_steps: int = Field(
        default=2,
        description="Number of refinement steps for sequential scaling"
    )
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global configuration instance
config = ReasoningBankConfig()
