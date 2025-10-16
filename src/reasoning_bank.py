"""ReasoningBank - Core memory management system."""

import yaml
import os
from typing import List, Dict, Any, Optional
from datetime import datetime

from .models import MemoryItem, StoredMemory
from .providers.base import BaseEmbeddingProvider
from .utils import cosine_similarity
from .config import config


class ReasoningBank:
    """Core memory bank for storing and retrieving agent experiences."""
    
    def __init__(
        self, 
        storage_path: Optional[str] = None,
        embedding_provider: Optional[BaseEmbeddingProvider] = None
    ):
        """
        Initialize ReasoningBank.
        
        Args:
            storage_path: Path to YAML storage file. If None, uses config default.
            embedding_provider: Provider for generating embeddings. If None, uses config default.
        """
        self.storage_path = storage_path or config.reasoning_bank_storage_path
        self.embedding_provider = embedding_provider
        self.memory_storage: List[Dict[str, Any]] = []
        
        # Load existing memories from disk
        self.load_from_disk()
    
    async def add_memory(self, item: MemoryItem, source_query: str) -> None:
        """
        Add a new memory item to the bank.
        Implements Memory Consolidation step of the autonomous learning loop.
        
        Args:
            item: The memory item to store (extracted from trajectory)
            source_query: Original query that led to this memory (for embedding generation)
        """
        if not self.embedding_provider:
            raise ValueError("Embedding provider not set")
        
        # Generate Source Query Embedding for New Memory
        # Note: Embeddings are generated for source queries, not memory content
        # This enables semantic similarity search based on original task intent
        source_embedding = await self.embedding_provider.generate_embedding(source_query)
        
        # Create StoredMemory Object
        stored_memory = StoredMemory(
            memory_item=item,
            source_query=source_query,
            source_query_embedding=source_embedding
        )
        
        # Convert to dict for storage
        memory_dict = stored_memory.model_dump()
        
        # Add to In-Memory Storage
        self.memory_storage.append(memory_dict)
        
        # Persist to Disk (Save Memory Bank to Disk)
        await self.save_to_disk()
    
    async def retrieve(self, query: str, top_k: int = None) -> List[MemoryItem]:
        """
        Retrieve the most similar memories for a given query.
        Implements Memory Retrieval step of the autonomous learning loop.
        
        Args:
            query: Query to find similar memories for
            top_k: Number of top memories to return. If None, uses config default.
            
        Returns:
            List of MemoryItem objects, ordered by similarity
        """
        if not self.embedding_provider:
            raise ValueError("Embedding provider not set")
        
        # Check if Memory Storage Empty
        if not self.memory_storage:
            return []
        
        top_k = top_k or config.default_top_k
        
        # Generate Query Embedding
        query_embedding = await self.embedding_provider.generate_embedding(query)
        
        # Calculate Cosine Similarities with Stored Memories
        similarities = []
        for stored_item in self.memory_storage:
            stored_embedding = stored_item["source_query_embedding"]
            similarity = cosine_similarity(query_embedding, stored_embedding)
            
            # Update Usage Statistics
            stored_item["usage_count"] += 1
            stored_item["last_used"] = datetime.now().isoformat()
            
            similarities.append((similarity, stored_item["memory_item"]))
        
        # Sort by Similarity & Update Usage Stats
        similarities.sort(key=lambda x: x[0], reverse=True)
        
        # Return Top-K MemoryItems (convert dicts back to MemoryItem objects)
        memory_items = []
        for _, memory_item_dict in similarities[:top_k]:
            if isinstance(memory_item_dict, dict):
                memory_item = MemoryItem(**memory_item_dict)
            else:
                memory_item = memory_item_dict
            memory_items.append(memory_item)
        
        return memory_items
    
    async def save_to_disk(self) -> None:
        """Save current memory state to disk."""
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
            
            # Save to YAML file
            with open(self.storage_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.memory_storage, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            raise RuntimeError(f"Failed to save memory bank to disk: {e}")
    
    def load_from_disk(self) -> None:
        """Load memory state from disk."""
        if not os.path.exists(self.storage_path):
            # File doesn't exist, start with empty storage
            self.memory_storage = []
            return
        
        try:
            with open(self.storage_path, 'r', encoding='utf-8') as f:
                self.memory_storage = yaml.safe_load(f) or []
        except Exception as e:
            raise RuntimeError(f"Failed to load memory bank from disk: {e}")
    
    def get_memory_count(self) -> int:
        """Get the total number of stored memories."""
        return len(self.memory_storage)
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get statistics about the memory bank."""
        if not self.memory_storage:
            return {
                "total_memories": 0,
                "total_usage": 0,
                "most_used_memory": None,
                "recent_memories": []
            }
        
        # Calculate statistics
        total_usage = sum(item.get("usage_count", 0) for item in self.memory_storage)
        
        # Find most used memory
        most_used = max(self.memory_storage, key=lambda x: x.get("usage_count", 0))
        
        # Get recent memories (last 5)
        recent_memories = sorted(
            self.memory_storage, 
            key=lambda x: x.get("created_at", ""), 
            reverse=True
        )[:5]
        
        return {
            "total_memories": len(self.memory_storage),
            "total_usage": total_usage,
            "most_used_memory": {
                "title": most_used["memory_item"]["title"],
                "usage_count": most_used.get("usage_count", 0)
            },
            "recent_memories": [
                {
                    "title": mem["memory_item"]["title"],
                    "created_at": mem.get("created_at", "")
                }
                for mem in recent_memories
            ]
        }
    
    def clear_memories(self) -> None:
        """Clear all memories from the bank."""
        self.memory_storage = []
    
    async def delete_memory(self, memory_title: str) -> bool:
        """
        Delete a specific memory by title.
        
        Args:
            memory_title: Title of the memory to delete
            
        Returns:
            True if memory was found and deleted, False otherwise
        """
        for i, stored_item in enumerate(self.memory_storage):
            if stored_item["memory_item"]["title"] == memory_title:
                del self.memory_storage[i]
                await self.save_to_disk()
                return True
        return False
