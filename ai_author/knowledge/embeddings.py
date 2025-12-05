"""
Vector Embedding Store for Semantic Context Retrieval.

Stores embeddings of story content (chapters, scenes, summaries) to enable
semantic search and context retrieval when writing new content.

Uses ChromaDB for the vector store with sentence-transformers for embeddings.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Any
from pydantic import BaseModel, Field
import uuid


class TextChunk(BaseModel):
    """A chunk of text with metadata for embedding."""
    
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    
    # Content
    text: str
    summary: str = ""  # Optional summary of the chunk
    
    # Source information
    story_id: str
    book_number: int = 1
    chapter_number: Optional[int] = None
    scene_number: Optional[int] = None
    
    # Type classification
    chunk_type: str = "narrative"  # "narrative", "dialogue", "description", "summary", "outline"
    
    # Associated entities
    character_ids: list[str] = Field(default_factory=list)
    location_ids: list[str] = Field(default_factory=list)
    
    # Metadata
    word_count: int = 0
    is_provisional: bool = True
    
    # Timestamps
    created_at: datetime = Field(default_factory=datetime.now)
    
    def __init__(self, **data):
        super().__init__(**data)
        if self.word_count == 0:
            self.word_count = len(self.text.split())


class EmbeddingStore:
    """
    Vector store for semantic retrieval of story content.
    
    Uses ChromaDB as the backend, with fallback to a simple in-memory
    store if ChromaDB is not available.
    """
    
    def __init__(
        self, 
        story_id: str, 
        data_dir: Optional[Path] = None,
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        self.story_id = story_id
        self.data_dir = data_dir or Path("./data/embeddings")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model
        
        self._chunks: dict[str, TextChunk] = {}
        self._embeddings: dict[str, list[float]] = {}
        self._chroma_client = None
        self._collection = None
        self._encoder = None
        
        self._initialize()
    
    def _initialize(self):
        """Initialize the embedding store and encoder."""
        # Try to initialize ChromaDB with new API (v1.0+)
        try:
            import chromadb
            
            persist_dir = str(self.data_dir / self.story_id)
            # Use the new PersistentClient API for ChromaDB v1.0+
            self._chroma_client = chromadb.PersistentClient(
                path=persist_dir,
                settings=chromadb.Settings(anonymized_telemetry=False)
            )
            self._collection = self._chroma_client.get_or_create_collection(
                name=f"story_chunks_{self.story_id}",
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            print(f"ChromaDB not available, using in-memory store: {e}")
            self._chroma_client = None
        
        # Try to initialize sentence-transformers
        try:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.embedding_model)
        except Exception as e:
            print(f"Sentence-transformers not available: {e}")
            self._encoder = None
    
    def _get_embedding(self, text: str) -> list[float]:
        """Get embedding for a piece of text."""
        if self._encoder:
            embedding = self._encoder.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        else:
            # Fallback: simple hash-based pseudo-embedding (not for production!)
            import hashlib
            hash_bytes = hashlib.sha256(text.encode()).digest()
            # Convert to 384-dimensional vector (matching MiniLM)
            embedding = []
            for i in range(0, len(hash_bytes), 1):
                embedding.append((hash_bytes[i] - 128) / 128.0)
            # Pad or truncate to 384 dimensions
            while len(embedding) < 384:
                embedding.extend(embedding[:384-len(embedding)])
            return embedding[:384]
    
    def add_chunk(self, chunk: TextChunk) -> str:
        """Add a text chunk to the store."""
        self._chunks[chunk.chunk_id] = chunk
        
        # Generate embedding
        embedding = self._get_embedding(chunk.text)
        self._embeddings[chunk.chunk_id] = embedding
        
        # Add to ChromaDB if available
        if self._collection:
            self._collection.add(
                ids=[chunk.chunk_id],
                embeddings=[embedding],
                documents=[chunk.text],
                metadatas=[{
                    "story_id": chunk.story_id,
                    "book_number": chunk.book_number,
                    "chapter_number": chunk.chapter_number or -1,
                    "scene_number": chunk.scene_number or -1,
                    "chunk_type": chunk.chunk_type,
                    "character_ids": json.dumps(chunk.character_ids),
                    "location_ids": json.dumps(chunk.location_ids),
                }]
            )
        
        return chunk.chunk_id
    
    def add_text(
        self,
        text: str,
        book_number: int = 1,
        chapter_number: Optional[int] = None,
        scene_number: Optional[int] = None,
        chunk_type: str = "narrative",
        character_ids: Optional[list[str]] = None,
        location_ids: Optional[list[str]] = None,
    ) -> str:
        """Add text directly with metadata."""
        chunk = TextChunk(
            text=text,
            story_id=self.story_id,
            book_number=book_number,
            chapter_number=chapter_number,
            scene_number=scene_number,
            chunk_type=chunk_type,
            character_ids=character_ids or [],
            location_ids=location_ids or [],
        )
        return self.add_chunk(chunk)
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[tuple[TextChunk, float]]:
        """
        Search for similar text chunks.
        
        Returns list of (chunk, similarity_score) tuples.
        """
        query_embedding = self._get_embedding(query)
        
        if self._collection:
            # Use ChromaDB search
            where_clause = None
            if filters:
                where_clause = {}
                for key, value in filters.items():
                    if value is not None:
                        where_clause[key] = value
            
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_clause if where_clause else None,
            )
            
            chunks_with_scores = []
            if results["ids"] and results["ids"][0]:
                for i, chunk_id in enumerate(results["ids"][0]):
                    chunk = self._chunks.get(chunk_id)
                    if chunk:
                        # ChromaDB returns distances, convert to similarity
                        distance = results["distances"][0][i] if results["distances"] else 0
                        similarity = 1 - distance
                        chunks_with_scores.append((chunk, similarity))
            
            return chunks_with_scores
        else:
            # Fallback: brute-force cosine similarity
            import math
            
            def cosine_similarity(a: list[float], b: list[float]) -> float:
                dot = sum(x * y for x, y in zip(a, b))
                norm_a = math.sqrt(sum(x * x for x in a))
                norm_b = math.sqrt(sum(x * x for x in b))
                if norm_a == 0 or norm_b == 0:
                    return 0.0
                return dot / (norm_a * norm_b)
            
            scores = []
            for chunk_id, chunk in self._chunks.items():
                embedding = self._embeddings.get(chunk_id)
                if embedding:
                    # Apply filters
                    if filters:
                        skip = False
                        if "book_number" in filters and chunk.book_number != filters["book_number"]:
                            skip = True
                        if "chapter_number" in filters and chunk.chapter_number != filters["chapter_number"]:
                            skip = True
                        if skip:
                            continue
                    
                    sim = cosine_similarity(query_embedding, embedding)
                    scores.append((chunk, sim))
            
            # Sort by similarity and return top_k
            scores.sort(key=lambda x: x[1], reverse=True)
            return scores[:top_k]
    
    def search_by_chapter(
        self,
        query: str,
        book_number: int,
        chapter_number: int,
        top_k: int = 5,
    ) -> list[tuple[TextChunk, float]]:
        """Search within a specific chapter."""
        return self.search(
            query=query,
            top_k=top_k,
            filters={
                "book_number": book_number,
                "chapter_number": chapter_number,
            }
        )
    
    def get_recent_context(
        self,
        book_number: int,
        chapter_number: int,
        num_chunks: int = 3,
    ) -> list[TextChunk]:
        """Get recent chunks from previous chapters for context."""
        relevant_chunks = []
        
        for chunk in self._chunks.values():
            if chunk.book_number == book_number:
                if chunk.chapter_number and chunk.chapter_number < chapter_number:
                    relevant_chunks.append(chunk)
        
        # Sort by chapter (most recent first)
        relevant_chunks.sort(key=lambda c: c.chapter_number or 0, reverse=True)
        
        return relevant_chunks[:num_chunks]
    
    def get_character_context(
        self,
        character_id: str,
        top_k: int = 5,
    ) -> list[TextChunk]:
        """Get chunks related to a specific character."""
        relevant = []
        for chunk in self._chunks.values():
            if character_id in chunk.character_ids:
                relevant.append(chunk)
        
        # Sort by recency (newest first)
        relevant.sort(key=lambda c: c.created_at, reverse=True)
        return relevant[:top_k]
    
    def delete_chunk(self, chunk_id: str) -> bool:
        """Remove a chunk from the store."""
        if chunk_id not in self._chunks:
            return False
        
        del self._chunks[chunk_id]
        self._embeddings.pop(chunk_id, None)
        
        if self._collection:
            self._collection.delete(ids=[chunk_id])
        
        return True
    
    def clear_chapter(self, book_number: int, chapter_number: int):
        """Remove all chunks from a specific chapter."""
        to_delete = [
            chunk_id for chunk_id, chunk in self._chunks.items()
            if chunk.book_number == book_number and chunk.chapter_number == chapter_number
        ]
        
        for chunk_id in to_delete:
            self.delete_chunk(chunk_id)
    
    def save(self, filename: Optional[str] = None):
        """Save chunks to disk (embeddings handled by ChromaDB)."""
        filename = filename or f"{self.story_id}_chunks.json"
        filepath = self.data_dir / filename
        
        data = {
            "story_id": self.story_id,
            "chunks": {
                cid: chunk.model_dump(mode="json") 
                for cid, chunk in self._chunks.items()
            },
            "saved_at": datetime.now().isoformat(),
        }
        
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)
        
        # Note: ChromaDB PersistentClient auto-persists, no explicit call needed
    
    def load(self, filename: Optional[str] = None) -> bool:
        """Load chunks from disk."""
        filename = filename or f"{self.story_id}_chunks.json"
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            return False
        
        with open(filepath, "r") as f:
            data = json.load(f)
        
        self._chunks.clear()
        self._embeddings.clear()
        
        for chunk_id, chunk_data in data.get("chunks", {}).items():
            chunk = TextChunk(**chunk_data)
            self._chunks[chunk_id] = chunk
            # Regenerate embedding
            self._embeddings[chunk_id] = self._get_embedding(chunk.text)
        
        return True
    
    def get_statistics(self) -> dict[str, Any]:
        """Get statistics about the embedding store."""
        total_words = sum(c.word_count for c in self._chunks.values())
        
        type_counts = {}
        for chunk in self._chunks.values():
            type_counts[chunk.chunk_type] = type_counts.get(chunk.chunk_type, 0) + 1
        
        chapter_counts = {}
        for chunk in self._chunks.values():
            key = f"Book {chunk.book_number}, Ch {chunk.chapter_number or 'N/A'}"
            chapter_counts[key] = chapter_counts.get(key, 0) + 1
        
        return {
            "total_chunks": len(self._chunks),
            "total_words": total_words,
            "chunks_by_type": type_counts,
            "chunks_by_chapter": chapter_counts,
            "using_chromadb": self._collection is not None,
            "using_sentence_transformers": self._encoder is not None,
        }

