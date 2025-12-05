"""Story, Book, Chapter, and Scene models."""

from datetime import datetime
from enum import Enum
from typing import Optional, Any
from pydantic import BaseModel, Field
import uuid


class NarrativeStatus(str, Enum):
    PROVISIONAL = "provisional"
    REVIEWED = "reviewed"
    CANON = "canon"


class Scene(BaseModel):
    scene_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    scene_number: int = 1
    title: str = ""
    content: str = ""
    summary: str = ""
    location_id: Optional[str] = None
    character_ids: list[str] = Field(default_factory=list)
    pov_character_id: Optional[str] = None
    status: NarrativeStatus = NarrativeStatus.PROVISIONAL
    word_count: int = 0
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class Chapter(BaseModel):
    chapter_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    chapter_number: int = 1
    title: str = ""
    content: str = ""
    scenes: list[Scene] = Field(default_factory=list)
    summary: str = ""
    detailed_summary: str = ""
    key_events: list[str] = Field(default_factory=list)
    location_ids: list[str] = Field(default_factory=list)
    character_ids: list[str] = Field(default_factory=list)
    pov_character_id: Optional[str] = None
    chapter_goal: str = ""
    outline_notes: str = ""
    revision_notes: str = ""
    status: NarrativeStatus = NarrativeStatus.PROVISIONAL
    word_count: int = 0
    target_word_count: int = 3000
    quality_score: Optional[float] = None
    consistency_score: Optional[float] = None
    evaluation_feedback: list[str] = Field(default_factory=list)
    version: int = 1
    revision_count: int = 0
    created_at: datetime = Field(default_factory=datetime.now)
    drafted_at: Optional[datetime] = None
    finalized_at: Optional[datetime] = None
    updated_at: datetime = Field(default_factory=datetime.now)
    
    def get_full_content(self) -> str:
        if self.content:
            return self.content
        return "\n\n".join(scene.content for scene in self.scenes)
    
    def update_word_count(self):
        self.word_count = len(self.get_full_content().split())


class Book(BaseModel):
    book_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    book_number: int = 1
    title: str = ""
    subtitle: str = ""
    chapters: list[Chapter] = Field(default_factory=list)
    synopsis: str = ""
    blurb: str = ""
    themes: list[str] = Field(default_factory=list)
    target_chapters: int = 25
    target_word_count: int = 80000
    book_arc: str = ""
    main_character_ids: list[str] = Field(default_factory=list)
    main_conflict: str = ""
    status: NarrativeStatus = NarrativeStatus.PROVISIONAL
    word_count: int = 0
    chapters_drafted: int = 0
    chapters_finalized: int = 0
    created_at: datetime = Field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    updated_at: datetime = Field(default_factory=datetime.now)
    
    def get_chapter(self, chapter_number: int) -> Optional[Chapter]:
        for chapter in self.chapters:
            if chapter.chapter_number == chapter_number:
                return chapter
        return None
    
    def add_chapter(self, chapter: Chapter):
        # Check if chapter with this number already exists
        existing = self.get_chapter(chapter.chapter_number)
        if existing:
            # Replace existing chapter (for rewrites)
            self.chapters = [ch for ch in self.chapters if ch.chapter_number != chapter.chapter_number]
        
        self.chapters.append(chapter)
        # Sort chapters by number to maintain order
        self.chapters.sort(key=lambda ch: ch.chapter_number)
        self.update_metrics()
    
    def update_metrics(self):
        self.word_count = sum(ch.word_count for ch in self.chapters)
        # Handle status as both string and enum
        def get_status_value(status):
            return status.value if hasattr(status, 'value') else str(status)
        
        self.chapters_drafted = len([ch for ch in self.chapters if get_status_value(ch.status) != "provisional"])
        self.chapters_finalized = len([ch for ch in self.chapters if get_status_value(ch.status) == "canon"])


class Story(BaseModel):
    story_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    title: str
    series_name: str = ""
    books: list[Book] = Field(default_factory=list)
    total_planned_books: int = 1
    genre: str = ""
    subgenres: list[str] = Field(default_factory=list)
    tone: str = "epic"
    style: str = ""
    target_audience: str = "adult"
    series_premise: str = ""
    central_conflict: str = ""
    overarching_themes: list[str] = Field(default_factory=list)
    one_sentence_summary: str = ""
    one_paragraph_summary: str = ""
    page_summary: str = ""
    pov: str = "third_limited"
    tense: str = "past"
    user_notes: str = ""
    style_guide: str = ""
    initial_prompt: str = ""
    total_word_count: int = 0
    is_complete: bool = False
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    
    def get_book(self, book_number: int) -> Optional[Book]:
        for book in self.books:
            if book.book_number == book_number:
                return book
        return None
    
    def add_book(self, book: Book):
        # Check if book with this number already exists
        existing = self.get_book(book.book_number)
        if existing:
            # Replace existing book (for rewrites)
            self.books = [b for b in self.books if b.book_number != book.book_number]
        
        self.books.append(book)
        # Sort books by number to maintain order
        self.books.sort(key=lambda b: b.book_number)
        self.update_metrics()
    
    def update_metrics(self):
        self.total_word_count = sum(book.word_count for book in self.books)
    
    def get_context_summary(self, max_length: int = 2000) -> str:
        parts = [f"# {self.title}"]
        if self.series_name:
            parts.append(f"Series: {self.series_name}")
        parts.append(f"Genre: {self.genre} | Tone: {self.tone}")
        if self.series_premise:
            parts.append(f"\n## Premise\n{self.series_premise}")
        if self.central_conflict:
            parts.append(f"\n## Central Conflict\n{self.central_conflict}")
        summary = "\n".join(parts)
        return summary[:max_length] if len(summary) > max_length else summary
