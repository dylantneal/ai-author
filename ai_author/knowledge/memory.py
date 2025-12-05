"""
Unified Story Memory System.

Combines the Knowledge Graph and Embedding Store into a single interface
for managing story memory, context retrieval, and canon enforcement.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Any
from pydantic import BaseModel, Field

from ai_author.knowledge.graph import (
    StoryKnowledgeGraph, 
    KnowledgeNode, 
    KnowledgeEdge,
    NodeType,
    EdgeType,
    FactStatus,
)
from ai_author.knowledge.embeddings import EmbeddingStore, TextChunk
from ai_author.models.character import Character
from ai_author.models.world import Location, Faction


class ContextBundle(BaseModel):
    """Bundle of context retrieved for writing."""
    
    # Relevant text chunks from previous content
    relevant_chunks: list[dict] = Field(default_factory=list)
    
    # Character information
    characters: list[dict] = Field(default_factory=list)
    
    # Location information
    locations: list[dict] = Field(default_factory=list)
    
    # Recent plot events
    recent_events: list[str] = Field(default_factory=list)
    
    # Canon facts to respect
    canon_facts: list[str] = Field(default_factory=list)
    
    # Unresolved threads
    open_threads: list[str] = Field(default_factory=list)
    
    # Foreshadowing to include
    foreshadowing: list[str] = Field(default_factory=list)
    
    def to_prompt_context(self, max_tokens: int = 4000) -> str:
        """Convert to formatted context for LLM prompt."""
        sections = []
        
        # Characters
        if self.characters:
            char_section = ["## Characters in Scene"]
            for char in self.characters[:5]:  # Limit to 5 most relevant
                char_section.append(f"\n### {char.get('name', 'Unknown')}")
                if char.get('description'):
                    char_section.append(char['description'][:200])
                if char.get('current_state'):
                    char_section.append(f"*Current state: {char['current_state']}*")
            sections.append("\n".join(char_section))
        
        # Locations
        if self.locations:
            loc_section = ["## Location"]
            for loc in self.locations[:2]:
                loc_section.append(f"\n### {loc.get('name', 'Unknown')}")
                if loc.get('description'):
                    loc_section.append(loc['description'][:200])
                if loc.get('atmosphere'):
                    loc_section.append(f"*Atmosphere: {loc['atmosphere']}*")
            sections.append("\n".join(loc_section))
        
        # Recent events
        if self.recent_events:
            events_section = ["## Recent Events"]
            for event in self.recent_events[-5:]:
                events_section.append(f"- {event}")
            sections.append("\n".join(events_section))
        
        # Canon facts
        if self.canon_facts:
            canon_section = ["## Important Canon Facts"]
            for fact in self.canon_facts[:10]:
                canon_section.append(f"- {fact}")
            sections.append("\n".join(canon_section))
        
        # Open threads
        if self.open_threads:
            threads_section = ["## Open Plot Threads"]
            for thread in self.open_threads[:5]:
                threads_section.append(f"- {thread}")
            sections.append("\n".join(threads_section))
        
        # Relevant previous text
        if self.relevant_chunks:
            chunks_section = ["## Relevant Previous Content"]
            for chunk in self.relevant_chunks[:3]:
                chunks_section.append(f"\n> {chunk.get('text', '')[:300]}...")
            sections.append("\n".join(chunks_section))
        
        # Combine and truncate if needed
        full_context = "\n\n".join(sections)
        
        # Rough token estimation (4 chars per token)
        estimated_tokens = len(full_context) / 4
        if estimated_tokens > max_tokens:
            # Truncate proportionally
            ratio = max_tokens / estimated_tokens
            full_context = full_context[:int(len(full_context) * ratio)]
        
        return full_context


class StoryMemory:
    """
    Unified memory system for the AI Author.
    
    Combines:
    - Knowledge Graph: Structured facts and relationships
    - Embedding Store: Semantic search over narrative text
    
    Provides a single interface for:
    - Adding new story content (chapters, characters, etc.)
    - Retrieving relevant context for writing
    - Checking consistency against canon
    - Managing provisional vs. finalized facts
    """
    
    def __init__(
        self, 
        story_id: str, 
        data_dir: Optional[Path] = None
    ):
        self.story_id = story_id
        self.data_dir = data_dir or Path("./data")
        
        self.graph = StoryKnowledgeGraph(
            story_id=story_id, 
            data_dir=self.data_dir / "knowledge"
        )
        self.embeddings = EmbeddingStore(
            story_id=story_id, 
            data_dir=self.data_dir / "embeddings"
        )
        
        # Cache for quick lookups
        self._character_cache: dict[str, dict] = {}
        self._location_cache: dict[str, dict] = {}
    
    # ==================== Adding Content ====================
    
    def add_character(
        self, 
        character: Character, 
        status: FactStatus = FactStatus.PROVISIONAL
    ) -> str:
        """Add a character to the knowledge graph."""
        node = KnowledgeNode(
            node_id=character.character_id,
            node_type=NodeType.CHARACTER,
            name=character.name,
            description=character.personality_summary or "",
            properties={
                "full_name": character.full_name,
                "role": character.role.value,
                "status": character.status.value,
                "age": character.age,
                "occupation": character.occupation,
                "personality_traits": character.personality_traits,
                "motivation": character.motivation,
                "backstory_summary": character.backstory[:500] if character.backstory else "",
            },
            status=status,
        )
        self.graph.add_node(node)
        
        # Cache for quick access
        self._character_cache[character.character_id] = character.model_dump()
        
        # Also embed the character description for semantic search
        if character.personality_summary or character.backstory:
            self.embeddings.add_text(
                text=f"{character.name}: {character.personality_summary or ''} {character.backstory[:500] if character.backstory else ''}",
                chunk_type="character_info",
                character_ids=[character.character_id],
            )
        
        return character.character_id
    
    def add_location(
        self, 
        location: Location, 
        status: FactStatus = FactStatus.PROVISIONAL
    ) -> str:
        """Add a location to the knowledge graph."""
        node = KnowledgeNode(
            node_id=location.location_id,
            node_type=NodeType.LOCATION,
            name=location.name,
            description=location.description,
            properties={
                "location_type": location.location_type.value,
                "atmosphere": location.atmosphere,
                "climate": location.climate,
                "notable_features": location.notable_features,
                "sights": location.sights,
                "sounds": location.sounds,
                "smells": location.smells,
            },
            status=status,
        )
        self.graph.add_node(node)
        self._location_cache[location.location_id] = location.model_dump()
        
        # Embed for semantic search
        if location.description:
            self.embeddings.add_text(
                text=f"{location.name}: {location.description}",
                chunk_type="location_info",
                location_ids=[location.location_id],
            )
        
        return location.location_id
    
    def add_relationship(
        self,
        source_id: str,
        target_id: str,
        relationship_type: EdgeType,
        description: str = "",
        properties: Optional[dict] = None,
        status: FactStatus = FactStatus.PROVISIONAL,
    ) -> str:
        """Add a relationship between entities."""
        edge = KnowledgeEdge(
            source_id=source_id,
            target_id=target_id,
            edge_type=relationship_type,
            description=description,
            properties=properties or {},
            status=status,
        )
        return self.graph.add_edge(edge)
    
    def add_event(
        self,
        name: str,
        description: str,
        book_number: int,
        chapter_number: int,
        participant_ids: Optional[list[str]] = None,
        location_id: Optional[str] = None,
        status: FactStatus = FactStatus.PROVISIONAL,
    ) -> str:
        """Add a plot event to the knowledge graph."""
        node = KnowledgeNode(
            node_type=NodeType.EVENT,
            name=name,
            description=description,
            properties={
                "participant_ids": participant_ids or [],
                "location_id": location_id,
            },
            status=status,
            source_book=book_number,
            source_chapter=chapter_number,
        )
        node_id = self.graph.add_node(node)
        
        # Create edges for participants
        for participant_id in (participant_ids or []):
            self.add_relationship(
                source_id=participant_id,
                target_id=node_id,
                relationship_type=EdgeType.PARTICIPATED_IN,
                status=status,
            )
        
        # Create edge for location
        if location_id:
            self.add_relationship(
                source_id=node_id,
                target_id=location_id,
                relationship_type=EdgeType.LOCATED_IN,
                status=status,
            )
        
        return node_id
    
    def add_chapter_content(
        self,
        content: str,
        book_number: int,
        chapter_number: int,
        summary: str = "",
        character_ids: Optional[list[str]] = None,
        location_ids: Optional[list[str]] = None,
        chunk_size: int = 500,
    ):
        """
        Add chapter content to the embedding store.
        
        Splits content into chunks for efficient retrieval.
        """
        words = content.split()
        
        # Split into chunks
        for i in range(0, len(words), chunk_size):
            chunk_words = words[i:i + chunk_size]
            chunk_text = " ".join(chunk_words)
            
            self.embeddings.add_text(
                text=chunk_text,
                book_number=book_number,
                chapter_number=chapter_number,
                chunk_type="narrative",
                character_ids=character_ids or [],
                location_ids=location_ids or [],
            )
        
        # Also add the summary if provided
        if summary:
            self.embeddings.add_text(
                text=summary,
                book_number=book_number,
                chapter_number=chapter_number,
                chunk_type="summary",
                character_ids=character_ids or [],
                location_ids=location_ids or [],
            )
    
    # ==================== Retrieving Context ====================
    
    def get_context_for_chapter(
        self,
        book_number: int,
        chapter_number: int,
        chapter_outline: str,
        character_ids: Optional[list[str]] = None,
        location_ids: Optional[list[str]] = None,
        max_context_tokens: int = 4000,
    ) -> ContextBundle:
        """
        Get all relevant context for writing a chapter.
        
        This is the main entry point for the Writer agent.
        """
        context = ContextBundle()
        
        # Get character information
        for char_id in (character_ids or []):
            char_data = self._character_cache.get(char_id)
            if not char_data:
                char_node = self.graph.get_node(char_id)
                if char_node:
                    char_data = {
                        "name": char_node.name,
                        "description": char_node.description,
                        "current_state": char_node.properties.get("current_state", ""),
                        **char_node.properties,
                    }
            if char_data:
                context.characters.append(char_data)
        
        # Get location information
        for loc_id in (location_ids or []):
            loc_data = self._location_cache.get(loc_id)
            if not loc_data:
                loc_node = self.graph.get_node(loc_id)
                if loc_node:
                    loc_data = {
                        "name": loc_node.name,
                        "description": loc_node.description,
                        "atmosphere": loc_node.properties.get("atmosphere", ""),
                        **loc_node.properties,
                    }
            if loc_data:
                context.locations.append(loc_data)
        
        # Get recent events from knowledge graph
        recent_events = self.graph.query(
            node_type=NodeType.EVENT,
            book=book_number,
        )
        for event in recent_events[-10:]:  # Last 10 events
            context.recent_events.append(f"{event.name}: {event.description[:100]}")
        
        # Get canon facts (finalized facts that must be respected)
        canon_nodes = self.graph.query(status=FactStatus.CANON)
        for node in canon_nodes[:20]:
            if node.node_type in [NodeType.CHARACTER, NodeType.LOCATION]:
                context.canon_facts.append(f"{node.name}: {node.description[:100]}")
        
        # Semantic search for relevant previous content
        if chapter_outline:
            similar_chunks = self.embeddings.search(
                query=chapter_outline,
                top_k=5,
                filters={"book_number": book_number}
            )
            for chunk, score in similar_chunks:
                context.relevant_chunks.append({
                    "text": chunk.text,
                    "chapter": chunk.chapter_number,
                    "score": score,
                })
        
        # Get previous chapter context
        prev_chunks = self.embeddings.get_recent_context(
            book_number=book_number,
            chapter_number=chapter_number,
            num_chunks=3,
        )
        for chunk in prev_chunks:
            if chunk.chunk_type == "summary":
                context.relevant_chunks.insert(0, {
                    "text": chunk.text,
                    "chapter": chunk.chapter_number,
                    "type": "summary",
                })
        
        return context
    
    def search_similar_content(
        self,
        query: str,
        top_k: int = 5,
        book_number: Optional[int] = None,
    ) -> list[dict]:
        """Search for similar content across the story."""
        filters = {}
        if book_number:
            filters["book_number"] = book_number
        
        results = self.embeddings.search(
            query=query,
            top_k=top_k,
            filters=filters if filters else None,
        )
        
        return [
            {
                "text": chunk.text,
                "book": chunk.book_number,
                "chapter": chunk.chapter_number,
                "similarity": score,
            }
            for chunk, score in results
        ]
    
    def get_character_history(self, character_id: str) -> dict:
        """Get complete history of a character."""
        return self.graph.get_character_knowledge(character_id)
    
    # ==================== Consistency Checking ====================
    
    def check_consistency(self, text: str, context: dict) -> list[dict]:
        """
        Check a piece of text for consistency issues.
        
        Returns a list of potential issues found.
        """
        issues = []
        
        # Get graph-level inconsistencies
        graph_issues = self.graph.find_inconsistencies()
        issues.extend(graph_issues)
        
        # Check for character mentions that don't match known characters
        # (This would use NER in a production system)
        
        # Check for location references
        
        # Check for timeline issues
        
        return issues
    
    def verify_fact(self, fact_type: str, fact_query: dict) -> Optional[dict]:
        """
        Verify a fact against the knowledge graph.
        
        Example: verify_fact("character_status", {"name": "John", "status": "alive"})
        Returns the stored fact if found, None otherwise.
        """
        if fact_type == "character_status":
            char = self.graph.get_node_by_name(fact_query.get("name", ""))
            if char:
                return {
                    "exists": True,
                    "stored_status": char.properties.get("status"),
                    "matches": char.properties.get("status") == fact_query.get("status"),
                }
        
        return None
    
    # ==================== Finalization ====================
    
    def finalize_chapter(self, book_number: int, chapter_number: int):
        """
        Mark all provisional facts from a chapter as canon.
        
        Called after a chapter passes evaluation.
        """
        # Update graph nodes
        for node in self.graph.query(
            status=FactStatus.PROVISIONAL,
            book=book_number,
            chapter=chapter_number
        ):
            self.graph.update_node(node.node_id, {"status": FactStatus.CANON})
        
        # Update embeddings
        for chunk_id, chunk in self.embeddings._chunks.items():
            if (chunk.book_number == book_number and 
                chunk.chapter_number == chapter_number and
                chunk.is_provisional):
                chunk.is_provisional = False
    
    def retcon_fact(self, node_id: str, reason: str = ""):
        """Mark a fact as retconned (no longer true)."""
        self.graph.update_node(node_id, {
            "status": FactStatus.RETCONNED,
            "retcon_reason": reason,
            "retconned_at": datetime.now().isoformat(),
        })
    
    # ==================== Persistence ====================
    
    def save(self):
        """Save all memory stores to disk."""
        self.graph.save()
        self.embeddings.save()
        
        # Save caches
        cache_path = self.data_dir / "caches" / f"{self.story_id}_cache.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(cache_path, "w") as f:
            json.dump({
                "characters": self._character_cache,
                "locations": self._location_cache,
            }, f, indent=2, default=str)
    
    def load(self) -> bool:
        """Load all memory stores from disk."""
        graph_loaded = self.graph.load()
        embeddings_loaded = self.embeddings.load()
        
        # Load caches
        cache_path = self.data_dir / "caches" / f"{self.story_id}_cache.json"
        if cache_path.exists():
            with open(cache_path, "r") as f:
                caches = json.load(f)
                self._character_cache = caches.get("characters", {})
                self._location_cache = caches.get("locations", {})
        
        return graph_loaded or embeddings_loaded
    
    def get_statistics(self) -> dict:
        """Get combined statistics from all memory stores."""
        return {
            "knowledge_graph": self.graph.get_statistics(),
            "embeddings": self.embeddings.get_statistics(),
            "cached_characters": len(self._character_cache),
            "cached_locations": len(self._location_cache),
        }
    
    def generate_memory_report(self) -> str:
        """Generate a human-readable report of the memory state."""
        stats = self.get_statistics()
        
        report = [
            "# Story Memory Report",
            f"\n## Knowledge Graph",
            self.graph.generate_summary(),
            f"\n## Embedding Store",
            f"Total chunks: {stats['embeddings']['total_chunks']}",
            f"Total words indexed: {stats['embeddings']['total_words']}",
        ]
        
        return "\n".join(report)

