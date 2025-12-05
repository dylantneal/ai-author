"""
State management and checkpointing for AI Author.

Handles persistence of story state, progress tracking, and recovery
from interruptions.
"""

import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, Any
from pydantic import BaseModel, Field
import asyncio

from ai_author.core.config import get_config


class AgentPhase(str, Enum):
    """Current phase in the writing pipeline."""
    IDLE = "idle"
    PLANNING = "planning"
    WORLD_BUILDING = "world_building"
    CHARACTER_DEVELOPMENT = "character_development"
    OUTLINING = "outlining"
    DRAFTING = "drafting"
    EVALUATING = "evaluating"
    REVISING = "revising"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    PAUSED = "paused"
    ERROR = "error"


class ChapterStatus(str, Enum):
    """Status of a chapter in the pipeline."""
    NOT_STARTED = "not_started"
    OUTLINED = "outlined"
    DRAFTING = "drafting"
    DRAFTED = "drafted"
    EVALUATING = "evaluating"
    REVISION_NEEDED = "revision_needed"
    REVISING = "revising"
    FINALIZED = "finalized"


class BookProgress(BaseModel):
    """Tracks progress for a single book."""
    
    book_number: int
    title: str = ""
    total_chapters: int = 0
    chapters_outlined: int = 0
    chapters_drafted: int = 0
    chapters_finalized: int = 0
    current_chapter: int = 0
    chapter_statuses: dict[int, ChapterStatus] = Field(default_factory=dict)
    word_count: int = 0
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    
    def get_progress_percentage(self) -> float:
        """Calculate overall progress percentage."""
        if self.total_chapters == 0:
            return 0.0
        return (self.chapters_finalized / self.total_chapters) * 100


class StoryState(BaseModel):
    """Complete state of a story in progress."""
    
    story_id: str
    title: str
    genre: str = ""
    initial_prompt: str = ""
    
    current_phase: AgentPhase = AgentPhase.IDLE
    current_book: int = 1
    total_books: int = 1
    books_progress: dict[int, BookProgress] = Field(default_factory=dict)
    
    created_at: datetime = Field(default_factory=datetime.now)
    last_updated: datetime = Field(default_factory=datetime.now)
    total_runtime_seconds: float = 0.0
    
    tone: str = "epic"
    style_notes: str = ""
    pov: str = "third_limited"
    
    interventions: list[dict[str, Any]] = Field(default_factory=list)
    
    last_error: Optional[str] = None
    error_count: int = 0
    
    version: str = "1.0"
    
    def get_current_book_progress(self) -> Optional[BookProgress]:
        return self.books_progress.get(self.current_book)
    
    def get_overall_progress(self) -> float:
        if not self.books_progress:
            return 0.0
        total_progress = sum(bp.get_progress_percentage() for bp in self.books_progress.values())
        return total_progress / self.total_books
    
    def log_intervention(self, intervention_type: str, details: dict):
        self.interventions.append({
            "timestamp": datetime.now().isoformat(),
            "type": intervention_type,
            "details": details,
            "phase": self.current_phase.value,
            "book": self.current_book,
        })
        self.last_updated = datetime.now()
    
    def update_phase(self, new_phase: AgentPhase):
        self.current_phase = new_phase
        self.last_updated = datetime.now()


class StateManager:
    """Manages state persistence and recovery."""
    
    def __init__(self, story_id: str, config=None):
        self.story_id = story_id
        self.config = config or get_config()
        self.checkpoint_dir = self.config.data_dir / "checkpoints" / story_id
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._state: Optional[StoryState] = None
        self._last_checkpoint: Optional[datetime] = None
        self._auto_save_task: Optional[asyncio.Task] = None
    
    @property
    def state(self) -> Optional[StoryState]:
        return self._state
    
    def create_state(self, title: str, genre: str = "", initial_prompt: str = "", 
                     total_books: int = 1, **kwargs) -> StoryState:
        self._state = StoryState(
            story_id=self.story_id, title=title, genre=genre,
            initial_prompt=initial_prompt, total_books=total_books, **kwargs
        )
        self.save_checkpoint()
        return self._state
    
    def load_state(self) -> Optional[StoryState]:
        latest = self._get_latest_checkpoint()
        if latest:
            with open(latest, "r") as f:
                data = json.load(f)
            self._state = StoryState(**data)
            return self._state
        return None
    
    def save_checkpoint(self, suffix: str = ""):
        if self._state is None:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"checkpoint_{timestamp}{suffix}.json"
        filepath = self.checkpoint_dir / filename
        with open(filepath, "w") as f:
            json.dump(self._state.model_dump(mode="json"), f, indent=2, default=str)
        self._last_checkpoint = datetime.now()
        self._cleanup_old_checkpoints()
    
    def _get_latest_checkpoint(self) -> Optional[Path]:
        checkpoints = list(self.checkpoint_dir.glob("checkpoint_*.json"))
        if not checkpoints:
            return None
        return max(checkpoints, key=lambda p: p.stat().st_mtime)
    
    def _cleanup_old_checkpoints(self, keep: int = 10):
        checkpoints = sorted(self.checkpoint_dir.glob("checkpoint_*.json"),
                           key=lambda p: p.stat().st_mtime, reverse=True)
        for old_checkpoint in checkpoints[keep:]:
            old_checkpoint.unlink()
    
    async def start_auto_save(self):
        async def _auto_save_loop():
            interval = self.config.auto_save_interval
            while True:
                await asyncio.sleep(interval)
                if self._state and self._state.current_phase not in [
                    AgentPhase.IDLE, AgentPhase.COMPLETED, AgentPhase.PAUSED
                ]:
                    self.save_checkpoint(suffix="_auto")
        self._auto_save_task = asyncio.create_task(_auto_save_loop())
    
    async def stop_auto_save(self):
        if self._auto_save_task:
            self._auto_save_task.cancel()
            try:
                await self._auto_save_task
            except asyncio.CancelledError:
                pass
            self._auto_save_task = None


class VersionHistory:
    """Tracks version history for chapters and story elements."""
    
    def __init__(self, story_id: str, config=None):
        self.story_id = story_id
        self.config = config or get_config()
        self.history_dir = self.config.data_dir / "stories" / story_id / "history"
        self.history_dir.mkdir(parents=True, exist_ok=True)
    
    def save_version(self, element_type: str, element_id: str, content: Any, 
                     metadata: Optional[dict] = None) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        version_id = f"{element_type}_{element_id}_{timestamp}"
        version_data = {
            "version_id": version_id, "element_type": element_type,
            "element_id": element_id, "timestamp": datetime.now().isoformat(),
            "content": content, "metadata": metadata or {},
        }
        filepath = self.history_dir / f"{version_id}.json"
        with open(filepath, "w") as f:
            json.dump(version_data, f, indent=2, default=str)
        return version_id
