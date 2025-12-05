"""Outline and plot structure models."""

from datetime import datetime
from enum import Enum
from typing import Optional, Any
from pydantic import BaseModel, Field
import uuid


class PlotPointType(str, Enum):
    INCITING_INCIDENT = "inciting_incident"
    FIRST_PLOT_POINT = "first_plot_point"
    MIDPOINT = "midpoint"
    SECOND_PLOT_POINT = "second_plot_point"
    CLIMAX = "climax"
    RESOLUTION = "resolution"
    HOOK = "hook"
    TURNING_POINT = "turning_point"
    REVELATION = "revelation"
    CONFRONTATION = "confrontation"
    SUBPLOT_BEAT = "subplot_beat"
    CHARACTER_MOMENT = "character_moment"
    WORLDBUILDING = "worldbuilding"
    FORESHADOWING = "foreshadowing"


class SubplotType(str, Enum):
    """Types of subplots."""
    ROMANCE = "romance"
    MYSTERY = "mystery"
    MENTORSHIP = "mentorship"
    RIVALRY = "rivalry"
    REDEMPTION = "redemption"
    FAMILY = "family"
    POLITICAL = "political"
    PERSONAL_GROWTH = "personal_growth"
    PARALLEL = "parallel"
    COMIC_RELIEF = "comic_relief"


class Subplot(BaseModel):
    """A subplot within the story."""
    subplot_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    subplot_type: SubplotType = SubplotType.PARALLEL
    description: str = ""
    main_characters: list[str] = Field(default_factory=list)
    begins_chapter: Optional[int] = None
    ends_chapter: Optional[int] = None
    intersects_main_plot_at: list[int] = Field(default_factory=list)
    theme: str = ""
    arc: str = ""
    resolution: str = ""
    importance: str = "secondary"  # primary, secondary, minor
    notes: str = ""
    is_resolved: bool = False
    created_at: datetime = Field(default_factory=datetime.now)


class SceneType(str, Enum):
    """Types of scenes based on their primary purpose."""
    ACTION = "action"           # Physical conflict, chase, battle
    DIALOGUE = "dialogue"       # Conversation-driven
    REVELATION = "revelation"   # Information/truth revealed
    DECISION = "decision"       # Character makes crucial choice
    REACTION = "reaction"       # Emotional response to events (sequel)
    TRANSITION = "transition"   # Moving between locations/times
    ATMOSPHERE = "atmosphere"   # Setting mood, building tension
    RELATIONSHIP = "relationship"  # Character dynamics
    INTROSPECTION = "introspection"  # Internal character moment


class SceneOutcome(str, Enum):
    """Scene outcomes following scene-sequel structure."""
    YES_BUT = "yes_but"         # Goal achieved but new problem
    NO_AND = "no_and"           # Goal failed and things get worse
    YES_AND = "yes_and"         # Goal achieved and bonus (rare - too easy)
    NO_BUT = "no_but"           # Goal failed but silver lining
    CLIFFHANGER = "cliffhanger" # Outcome uncertain


class SceneOutline(BaseModel):
    """
    Detailed outline for a single scene.
    
    Scenes are the fundamental unit of storytelling.
    Each scene should have:
    - A POV character with a GOAL
    - CONFLICT opposing that goal  
    - An OUTCOME that changes the situation
    - Emotional BEATS the reader should feel
    """
    scene_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    scene_number: int = 1
    title: str = ""
    
    # Scene structure (Goal -> Conflict -> Outcome)
    pov_character: str = ""
    scene_goal: str = ""           # What does POV character want?
    scene_conflict: str = ""       # What opposes them?
    scene_outcome: SceneOutcome = SceneOutcome.YES_BUT
    outcome_description: str = ""  # Specific outcome details
    
    # Scene type and purpose
    scene_type: SceneType = SceneType.ACTION
    purpose_in_chapter: str = ""   # Why this scene exists
    
    # Location and time
    location: str = ""
    location_id: Optional[str] = None
    time_of_day: str = ""
    duration: str = ""  # e.g., "a few minutes", "an hour"
    
    # Characters
    characters_present: list[str] = Field(default_factory=list)
    character_ids: list[str] = Field(default_factory=list)
    
    # Scene beats (the actual content)
    beats: list[str] = Field(default_factory=list)  # Key moments in sequence
    key_dialogue_hints: list[str] = Field(default_factory=list)
    sensory_details: list[str] = Field(default_factory=list)
    
    # Emotional journey
    opening_emotion: str = ""      # Reader's emotional state at start
    target_emotion: str = ""       # What reader should feel at end
    emotional_intensity: float = 0.5  # 0.0 to 1.0
    
    # Pacing
    pacing: str = "medium"  # slow, medium, fast, frenetic
    target_word_count: int = 500
    
    # Story function
    information_revealed: list[str] = Field(default_factory=list)
    foreshadowing: list[str] = Field(default_factory=list)
    character_development: str = ""
    plot_advancement: str = ""
    theme_exploration: str = ""
    
    # Hooks
    opening_hook: str = ""
    closing_hook: str = ""  # How scene ends / leads to next
    
    # Connection to next scene (sequel elements)
    sequel_reaction: str = ""    # How POV character reacts emotionally
    sequel_dilemma: str = ""     # The choice they face
    sequel_decision: str = ""    # What they decide (becomes next scene's goal)
    
    # Writing guidance
    writing_notes: str = ""
    avoid: list[str] = Field(default_factory=list)  # Things to avoid
    must_include: list[str] = Field(default_factory=list)  # Required elements
    
    # Status
    is_written: bool = False
    is_approved: bool = False
    word_count: int = 0
    
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class PlotPoint(BaseModel):
    point_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    point_type: PlotPointType = PlotPointType.TURNING_POINT
    title: str = ""
    description: str = ""
    book_number: int = 1
    chapter_number: Optional[int] = None
    scene_number: Optional[int] = None
    approximate_position: float = 0.0
    character_ids: list[str] = Field(default_factory=list)
    pov_character_id: Optional[str] = None
    location_id: Optional[str] = None
    stakes: str = ""
    conflict: str = ""
    resolution: str = ""
    emotional_impact: str = ""
    causes: list[str] = Field(default_factory=list)
    consequences: list[str] = Field(default_factory=list)
    related_subplot_ids: list[str] = Field(default_factory=list)
    is_written: bool = False
    actual_chapter: Optional[int] = None
    notes: str = ""
    is_provisional: bool = True
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class ChapterOutline(BaseModel):
    """
    Chapter outline containing scene-level breakdowns.
    
    Chapters are containers for scenes. The actual storytelling
    happens at the scene level, with chapters providing structure
    and natural reading breaks.
    """
    outline_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    chapter_number: int = 1
    title: str = ""
    one_sentence_summary: str = ""
    
    # Scene-based structure (NEW)
    scene_outlines: list[SceneOutline] = Field(default_factory=list)
    
    # Legacy scenes field for backward compatibility (will be converted to scene_outlines)
    scenes: list[dict[str, Any]] = Field(default_factory=list)
    
    # Chapter-level goals
    chapter_goal: str = ""
    reader_experience: str = ""  # How reader should feel by chapter end
    
    # Content tracking
    events: list[str] = Field(default_factory=list)
    revelations: list[str] = Field(default_factory=list)
    character_developments: list[str] = Field(default_factory=list)
    
    # POV and characters
    pov_character_id: Optional[str] = None
    pov_character: str = ""  # Name for convenience
    characters_present: list[str] = Field(default_factory=list)
    
    # Location
    primary_location_id: Optional[str] = None
    primary_location: str = ""  # Name for convenience
    location_ids: list[str] = Field(default_factory=list)
    
    # Plot connections
    plot_point_ids: list[str] = Field(default_factory=list)
    
    # Chapter structure
    opening_hook: str = ""
    chapter_conflict: str = ""  # Overall conflict for the chapter
    chapter_climax: str = ""    # The high point
    closing_hook: str = ""      # What pulls reader to next chapter
    
    # Pacing and tone
    pacing: str = "medium"  # slow, medium, fast, variable
    tone: str = ""
    emotional_arc: str = ""  # Description of emotional journey
    
    # Connections
    builds_on: list[int] = Field(default_factory=list)  # Previous chapters
    sets_up: list[int] = Field(default_factory=list)    # Future chapters
    
    # Writing guidance
    writing_notes: str = ""
    research_needed: list[str] = Field(default_factory=list)
    
    # Target metrics
    target_word_count: int = 3000
    target_scene_count: int = 3  # Typical: 3-5 scenes per chapter
    
    # Status
    is_detailed: bool = False   # Has scene-level breakdown
    is_approved: bool = False
    scenes_written: int = 0
    notes: str = ""
    is_provisional: bool = True
    
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    
    def get_scene_outline(self, scene_number: int) -> Optional[SceneOutline]:
        """Get a scene outline by number."""
        for scene in self.scene_outlines:
            if scene.scene_number == scene_number:
                return scene
        return None
    
    def add_scene_outline(self, scene: SceneOutline):
        """Add a scene outline to this chapter."""
        scene.scene_number = len(self.scene_outlines) + 1
        self.scene_outlines.append(scene)
        self.is_detailed = True
        self.updated_at = datetime.now()
    
    def has_scene_outlines(self) -> bool:
        """Check if this chapter has scene-level outlines."""
        return len(self.scene_outlines) > 0
    
    def get_total_target_words(self) -> int:
        """Calculate total target words from scene outlines."""
        if self.scene_outlines:
            return sum(s.target_word_count for s in self.scene_outlines)
        return self.target_word_count
    
    def convert_legacy_scenes(self):
        """Convert legacy scene dicts to SceneOutline objects."""
        if self.scenes and not self.scene_outlines:
            for idx, scene_dict in enumerate(self.scenes):
                scene = SceneOutline(
                    scene_number=idx + 1,
                    title=scene_dict.get("title", f"Scene {idx + 1}"),
                    pov_character=scene_dict.get("pov_character", ""),
                    scene_goal=scene_dict.get("goal", ""),
                    scene_conflict=scene_dict.get("conflict", ""),
                    outcome_description=scene_dict.get("outcome", ""),
                    location=scene_dict.get("location", ""),
                    beats=scene_dict.get("beats", []),
                    sensory_details=scene_dict.get("sensory_details", []),
                    pacing=scene_dict.get("pacing", "medium"),
                    target_word_count=scene_dict.get("target_words", 500),
                )
                self.scene_outlines.append(scene)
            self.is_detailed = True


class BookOutline(BaseModel):
    outline_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    book_number: int = 1
    title: str = ""
    subtitle: str = ""
    one_sentence: str = ""
    one_paragraph: str = ""
    page_summary: str = ""
    chapter_outlines: list[ChapterOutline] = Field(default_factory=list)
    target_chapters: int = 25
    target_word_count: int = 80000
    act_one_summary: str = ""
    act_two_summary: str = ""
    act_three_summary: str = ""
    inciting_incident: str = ""
    first_plot_point: str = ""
    midpoint: str = ""
    second_plot_point: str = ""
    climax: str = ""
    resolution: str = ""
    plot_points: list[PlotPoint] = Field(default_factory=list)
    main_character_ids: list[str] = Field(default_factory=list)
    new_character_ids: list[str] = Field(default_factory=list)
    central_theme: str = ""
    supporting_themes: list[str] = Field(default_factory=list)
    book_arc: str = ""
    where_series_ends_up: str = ""
    opening_hook: str = ""
    closing_hook: str = ""
    is_complete: bool = False
    chapters_outlined: int = 0
    notes: str = ""
    is_provisional: bool = True
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    
    def get_chapter_outline(self, chapter_number: int) -> Optional[ChapterOutline]:
        for outline in self.chapter_outlines:
            if outline.chapter_number == chapter_number:
                return outline
        return None
    
    def add_chapter_outline(self, outline: ChapterOutline):
        outline.chapter_number = len(self.chapter_outlines) + 1
        self.chapter_outlines.append(outline)
        self.chapters_outlined = len(self.chapter_outlines)
        self.updated_at = datetime.now()


class SeriesOutline(BaseModel):
    outline_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    story_id: str = ""
    series_name: str = ""
    one_sentence: str = ""
    one_paragraph: str = ""
    page_summary: str = ""
    book_outlines: list[BookOutline] = Field(default_factory=list)
    total_planned_books: int = 1
    series_arc: str = ""
    central_conflict: str = ""
    ultimate_resolution: str = ""
    main_plot_threads: list[str] = Field(default_factory=list)
    mysteries: list[str] = Field(default_factory=list)
    prophecies: list[str] = Field(default_factory=list)
    protagonist_arc: str = ""
    major_character_arcs: dict[str, str] = Field(default_factory=dict)
    overarching_themes: list[str] = Field(default_factory=list)
    thematic_progression: str = ""
    escalation_plan: str = ""
    book_by_book_progression: list[str] = Field(default_factory=list)
    is_complete: bool = False
    books_outlined: int = 0
    methodology: str = "hybrid"
    notes: str = ""
    is_provisional: bool = True
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    
    def get_book_outline(self, book_number: int) -> Optional[BookOutline]:
        for outline in self.book_outlines:
            if outline.book_number == book_number:
                return outline
        return None
    
    def add_book_outline(self, outline: BookOutline):
        outline.book_number = len(self.book_outlines) + 1
        self.book_outlines.append(outline)
        self.books_outlined = len(self.book_outlines)
        self.updated_at = datetime.now()
