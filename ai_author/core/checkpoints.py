"""
Human Checkpoint System for AI Author.

Provides pause points in the autonomous pipeline where human review
and approval is required before continuing. This ensures quality control
at critical story development stages.

Checkpoint Types:
- PREMISE: After initial story concept expansion
- WORLD: After world-building
- CHARACTERS: After character development  
- OUTLINE: After book outline creation
- CHAPTER: After specific chapters (configurable interval)
- QUALITY_FAIL: When a chapter fails quality checks

The system can operate in different modes:
- STRICT: All checkpoints require approval
- STANDARD: Key checkpoints require approval (premise, outline, every N chapters)
- MINIMAL: Only failure checkpoints require approval
- AUTONOMOUS: No checkpoints (original behavior)
"""

from datetime import datetime
from enum import Enum
from typing import Optional, Any, Callable
from pydantic import BaseModel, Field
import json
from pathlib import Path


class CheckpointType(str, Enum):
    """Types of checkpoints in the pipeline."""
    PREMISE = "premise"
    WORLD = "world"
    CHARACTERS = "characters"
    OUTLINE = "outline"
    CHAPTER = "chapter"
    CHAPTER_BATCH = "chapter_batch"  # Every N chapters
    QUALITY_FAIL = "quality_fail"
    BOOK_COMPLETE = "book_complete"
    CUSTOM = "custom"


class CheckpointStatus(str, Enum):
    """Status of a checkpoint."""
    PENDING = "pending"          # Waiting for review
    APPROVED = "approved"        # Human approved, continue
    REJECTED = "rejected"        # Human rejected, regenerate
    MODIFIED = "modified"        # Human provided modifications
    SKIPPED = "skipped"          # Checkpoint was skipped (autonomous mode)
    TIMEOUT = "timeout"          # Checkpoint timed out (if timeout enabled)


class CheckpointMode(str, Enum):
    """Operating mode for checkpoints."""
    STRICT = "strict"            # All checkpoints active
    STANDARD = "standard"        # Key checkpoints only
    MINIMAL = "minimal"          # Only failure checkpoints
    AUTONOMOUS = "autonomous"    # No checkpoints


class CheckpointDecision(BaseModel):
    """Human's decision at a checkpoint."""
    
    status: CheckpointStatus
    feedback: str = ""
    modifications: Optional[dict] = None
    skip_similar: bool = False  # Skip similar checkpoints this session
    decided_at: datetime = Field(default_factory=datetime.now)
    decided_by: str = "user"


class Checkpoint(BaseModel):
    """A checkpoint instance in the pipeline."""
    
    checkpoint_id: str = Field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S"))
    checkpoint_type: CheckpointType
    status: CheckpointStatus = CheckpointStatus.PENDING
    
    # Context for the checkpoint
    title: str = ""
    description: str = ""
    phase: str = ""
    
    # The content being reviewed
    content_summary: str = ""
    content_data: Optional[dict] = None
    
    # Quality information if applicable
    quality_score: Optional[float] = None
    quality_issues: list[str] = Field(default_factory=list)
    quality_strengths: list[str] = Field(default_factory=list)
    
    # The decision
    decision: Optional[CheckpointDecision] = None
    
    # Metadata
    created_at: datetime = Field(default_factory=datetime.now)
    book_number: Optional[int] = None
    chapter_number: Optional[int] = None


class CheckpointConfig(BaseModel):
    """Configuration for checkpoint behavior."""
    
    mode: CheckpointMode = CheckpointMode.STANDARD
    
    # Which checkpoints are active in each mode
    # (STRICT activates all, AUTONOMOUS activates none)
    standard_checkpoints: list[CheckpointType] = Field(default_factory=lambda: [
        CheckpointType.PREMISE,
        CheckpointType.OUTLINE,
        CheckpointType.CHAPTER_BATCH,
        CheckpointType.QUALITY_FAIL,
        CheckpointType.BOOK_COMPLETE,
    ])
    minimal_checkpoints: list[CheckpointType] = Field(default_factory=lambda: [
        CheckpointType.QUALITY_FAIL,
    ])
    
    # Chapter batch settings
    chapter_batch_size: int = 5  # Pause every N chapters for review
    
    # Quality thresholds that trigger checkpoints
    quality_fail_threshold: float = 0.6  # Chapters below this score trigger checkpoint
    
    # Timeout settings (0 = no timeout, wait indefinitely)
    timeout_seconds: int = 0
    timeout_action: CheckpointStatus = CheckpointStatus.APPROVED  # What to do on timeout
    
    # Persistence
    save_checkpoints: bool = True
    checkpoint_dir: Optional[str] = None


class CheckpointManager:
    """
    Manages human checkpoints throughout the pipeline.
    
    Usage:
        manager = CheckpointManager(config, story_id)
        
        # At a checkpoint location:
        checkpoint = manager.create_checkpoint(
            checkpoint_type=CheckpointType.PREMISE,
            title="Review Story Premise",
            content_summary="One-sentence: ...",
            content_data={...}
        )
        
        if manager.requires_review(checkpoint):
            # Emit event for UI/CLI to handle
            # Wait for decision
            decision = await manager.wait_for_decision(checkpoint)
            
            if decision.status == CheckpointStatus.REJECTED:
                # Regenerate content
            elif decision.status == CheckpointStatus.MODIFIED:
                # Apply modifications
    """
    
    def __init__(
        self, 
        config: CheckpointConfig,
        story_id: str,
        data_dir: Optional[Path] = None
    ):
        self.config = config
        self.story_id = story_id
        self.data_dir = data_dir or Path("./data")
        
        self._checkpoints: list[Checkpoint] = []
        self._pending_checkpoint: Optional[Checkpoint] = None
        self._decision_callback: Optional[Callable] = None
        self._skipped_types: set[CheckpointType] = set()
        
        # Load existing checkpoints if available
        self._load_checkpoints()
    
    def is_checkpoint_active(self, checkpoint_type: CheckpointType) -> bool:
        """Check if a checkpoint type is active in current mode."""
        if self.config.mode == CheckpointMode.AUTONOMOUS:
            return False
        
        if self.config.mode == CheckpointMode.STRICT:
            return True
        
        if self.config.mode == CheckpointMode.STANDARD:
            return checkpoint_type in self.config.standard_checkpoints
        
        if self.config.mode == CheckpointMode.MINIMAL:
            return checkpoint_type in self.config.minimal_checkpoints
        
        return False
    
    def should_checkpoint_chapter(self, chapter_number: int) -> bool:
        """Check if we should checkpoint at this chapter number."""
        if not self.is_checkpoint_active(CheckpointType.CHAPTER_BATCH):
            return False
        
        return chapter_number % self.config.chapter_batch_size == 0
    
    def should_checkpoint_quality_fail(self, quality_score: float) -> bool:
        """Check if quality score triggers a checkpoint."""
        if not self.is_checkpoint_active(CheckpointType.QUALITY_FAIL):
            return False
        
        return quality_score < self.config.quality_fail_threshold
    
    def create_checkpoint(
        self,
        checkpoint_type: CheckpointType,
        title: str,
        description: str = "",
        phase: str = "",
        content_summary: str = "",
        content_data: Optional[dict] = None,
        quality_score: Optional[float] = None,
        quality_issues: Optional[list[str]] = None,
        quality_strengths: Optional[list[str]] = None,
        book_number: Optional[int] = None,
        chapter_number: Optional[int] = None,
    ) -> Checkpoint:
        """Create a new checkpoint."""
        checkpoint = Checkpoint(
            checkpoint_type=checkpoint_type,
            title=title,
            description=description,
            phase=phase,
            content_summary=content_summary,
            content_data=content_data,
            quality_score=quality_score,
            quality_issues=quality_issues or [],
            quality_strengths=quality_strengths or [],
            book_number=book_number,
            chapter_number=chapter_number,
        )
        
        self._checkpoints.append(checkpoint)
        self._pending_checkpoint = checkpoint
        
        if self.config.save_checkpoints:
            self._save_checkpoints()
        
        return checkpoint
    
    def requires_review(self, checkpoint: Checkpoint) -> bool:
        """Check if a checkpoint requires human review."""
        # Check if type was skipped for this session
        if checkpoint.checkpoint_type in self._skipped_types:
            checkpoint.status = CheckpointStatus.SKIPPED
            return False
        
        # Check if checkpoint type is active
        if not self.is_checkpoint_active(checkpoint.checkpoint_type):
            checkpoint.status = CheckpointStatus.SKIPPED
            return False
        
        return True
    
    def submit_decision(
        self,
        checkpoint: Checkpoint,
        status: CheckpointStatus,
        feedback: str = "",
        modifications: Optional[dict] = None,
        skip_similar: bool = False,
    ) -> CheckpointDecision:
        """Submit a human decision for a checkpoint."""
        decision = CheckpointDecision(
            status=status,
            feedback=feedback,
            modifications=modifications,
            skip_similar=skip_similar,
        )
        
        checkpoint.decision = decision
        checkpoint.status = status
        
        if skip_similar:
            self._skipped_types.add(checkpoint.checkpoint_type)
        
        if self.config.save_checkpoints:
            self._save_checkpoints()
        
        self._pending_checkpoint = None
        
        return decision
    
    def approve(self, checkpoint: Checkpoint, feedback: str = "") -> CheckpointDecision:
        """Shorthand to approve a checkpoint."""
        return self.submit_decision(
            checkpoint=checkpoint,
            status=CheckpointStatus.APPROVED,
            feedback=feedback,
        )
    
    def reject(self, checkpoint: Checkpoint, feedback: str) -> CheckpointDecision:
        """Shorthand to reject a checkpoint (will trigger regeneration)."""
        return self.submit_decision(
            checkpoint=checkpoint,
            status=CheckpointStatus.REJECTED,
            feedback=feedback,
        )
    
    def modify(
        self, 
        checkpoint: Checkpoint, 
        modifications: dict,
        feedback: str = ""
    ) -> CheckpointDecision:
        """Shorthand to approve with modifications."""
        return self.submit_decision(
            checkpoint=checkpoint,
            status=CheckpointStatus.MODIFIED,
            feedback=feedback,
            modifications=modifications,
        )
    
    def get_pending_checkpoint(self) -> Optional[Checkpoint]:
        """Get the current pending checkpoint if any."""
        return self._pending_checkpoint
    
    def get_checkpoint_history(self) -> list[Checkpoint]:
        """Get all checkpoints for this story."""
        return self._checkpoints.copy()
    
    def get_checkpoints_by_type(self, checkpoint_type: CheckpointType) -> list[Checkpoint]:
        """Get checkpoints of a specific type."""
        return [c for c in self._checkpoints if c.checkpoint_type == checkpoint_type]
    
    def clear_session_skips(self):
        """Clear the list of skipped checkpoint types for this session."""
        self._skipped_types.clear()
    
    def _get_checkpoint_path(self) -> Path:
        """Get the path to save checkpoints."""
        if self.config.checkpoint_dir:
            path = Path(self.config.checkpoint_dir) / self.story_id
        else:
            path = self.data_dir / "checkpoints" / self.story_id
        path.mkdir(parents=True, exist_ok=True)
        return path / "human_checkpoints.json"
    
    def _save_checkpoints(self):
        """Save checkpoints to disk."""
        path = self._get_checkpoint_path()
        data = [c.model_dump(mode="json") for c in self._checkpoints]
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
    
    def _load_checkpoints(self):
        """Load checkpoints from disk."""
        path = self._get_checkpoint_path()
        if path.exists():
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                self._checkpoints = [Checkpoint(**c) for c in data]
            except Exception:
                self._checkpoints = []


# ==================== Checkpoint Content Formatters ====================

def format_premise_for_review(story_data: dict) -> str:
    """Format premise content for human review."""
    lines = [
        "=" * 60,
        "📖 STORY PREMISE - PLEASE REVIEW",
        "=" * 60,
        "",
        "ONE-SENTENCE SUMMARY:",
        story_data.get("one_sentence_summary", "Not generated"),
        "",
        "ONE-PARAGRAPH SUMMARY:",
        story_data.get("one_paragraph_summary", "Not generated"),
        "",
        "CENTRAL CONFLICT:",
        story_data.get("central_conflict", "Not defined"),
        "",
        "THEMES:",
    ]
    
    for theme in story_data.get("overarching_themes", []):
        lines.append(f"  • {theme}")
    
    lines.extend([
        "",
        "INITIAL CHARACTERS:",
    ])
    
    for char in story_data.get("characters", []):
        if isinstance(char, dict):
            lines.append(f"  • {char.get('name', 'Unknown')} ({char.get('role', 'unknown role')})")
        else:
            lines.append(f"  • {char}")
    
    lines.extend([
        "",
        "=" * 60,
        "OPTIONS:",
        "  [A]pprove - Continue with this premise",
        "  [R]eject  - Regenerate the premise",
        "  [M]odify  - Provide specific changes",
        "  [Q]uit    - Pause the pipeline",
        "=" * 60,
    ])
    
    return "\n".join(lines)


def format_characters_for_review(characters: dict) -> str:
    """Format characters for human review."""
    lines = [
        "=" * 60,
        "👥 CHARACTERS - PLEASE REVIEW",
        "=" * 60,
        "",
    ]
    
    for name, char in characters.items():
        if isinstance(char, dict):
            lines.extend([
                f"### {char.get('full_name', name)} ({char.get('role', 'unknown')})",
                "",
                f"**Motivation:** {char.get('motivation', 'Not defined')}",
                f"**Internal Conflict:** {char.get('internal_conflict', 'Not defined')}",
                f"**Wound:** {char.get('wound', 'Not defined')}",
                "",
                f"**Personality:** {', '.join(char.get('personality_traits', [])[:5])}",
                "",
                f"**Backstory Preview:** {char.get('backstory', 'Not defined')[:200]}...",
                "",
                "-" * 40,
                "",
            ])
    
    lines.extend([
        "",
        "=" * 60,
        "OPTIONS:",
        "  [A]pprove - Continue with these characters",
        "  [R]eject  - Regenerate all characters",
        "  [M]odify  - Provide specific changes",
        "  [S]kip    - Skip character checkpoints for this session",
        "  [Q]uit    - Pause the pipeline",
        "=" * 60,
    ])
    
    return "\n".join(lines)


def format_outline_for_review(outline_data: dict, book_number: int) -> str:
    """Format book outline for human review."""
    lines = [
        "=" * 60,
        f"📝 BOOK {book_number} OUTLINE - PLEASE REVIEW",
        "=" * 60,
        "",
        f"TITLE: {outline_data.get('title', 'Untitled')}",
        "",
        "ONE-SENTENCE:",
        outline_data.get("one_sentence", "Not defined"),
        "",
        "PREMISE:",
        outline_data.get("one_paragraph", "Not defined"),
        "",
        "THREE-ACT STRUCTURE:",
        f"  Act 1: {outline_data.get('act_one', 'Not defined')[:100]}...",
        f"  Act 2: {outline_data.get('act_two', 'Not defined')[:100]}...",
        f"  Act 3: {outline_data.get('act_three', 'Not defined')[:100]}...",
        "",
        "CHAPTERS:",
    ]
    
    chapters = outline_data.get("chapters", [])
    for ch in chapters[:10]:  # Show first 10
        lines.append(f"  {ch.get('number', '?')}. {ch.get('title', 'Untitled')} - {ch.get('summary', '')[:60]}...")
    
    if len(chapters) > 10:
        lines.append(f"  ... and {len(chapters) - 10} more chapters")
    
    lines.extend([
        "",
        "=" * 60,
        "OPTIONS:",
        "  [A]pprove - Continue with this outline",
        "  [R]eject  - Regenerate the outline",
        "  [M]odify  - Provide specific changes",
        "  [Q]uit    - Pause the pipeline",
        "=" * 60,
    ])
    
    return "\n".join(lines)


def format_chapter_batch_for_review(
    chapters: list[dict],
    book_number: int,
    start_chapter: int,
    end_chapter: int
) -> str:
    """Format a batch of chapters for review."""
    lines = [
        "=" * 60,
        f"📚 CHAPTERS {start_chapter}-{end_chapter} (BOOK {book_number}) - PLEASE REVIEW",
        "=" * 60,
        "",
    ]
    
    for ch in chapters:
        ch_num = ch.get("chapter_number", "?")
        lines.extend([
            f"### Chapter {ch_num}: {ch.get('title', 'Untitled')}",
            f"Words: {ch.get('word_count', 0):,} | Quality: {ch.get('quality_score', 0):.2f}",
            "",
            "Summary:",
            ch.get("summary", ch.get("content", "")[:300] + "..."),
            "",
            "-" * 40,
            "",
        ])
    
    # Calculate aggregate stats
    total_words = sum(ch.get("word_count", 0) for ch in chapters)
    avg_quality = sum(ch.get("quality_score", 0) for ch in chapters) / len(chapters) if chapters else 0
    
    lines.extend([
        f"BATCH STATS: {total_words:,} words | Avg Quality: {avg_quality:.2f}",
        "",
        "=" * 60,
        "OPTIONS:",
        "  [A]pprove - Continue writing",
        "  [R]eject  - Rewrite these chapters",
        "  [M]odify  - Provide specific chapter feedback",
        "  [V]iew    - Read full chapter content",
        "  [Q]uit    - Pause the pipeline",
        "=" * 60,
    ])
    
    return "\n".join(lines)


def format_quality_fail_for_review(
    chapter_data: dict,
    evaluation_data: dict,
    book_number: int,
    chapter_number: int
) -> str:
    """Format a quality-failed chapter for review."""
    lines = [
        "=" * 60,
        f"⚠️  QUALITY CHECK FAILED - CHAPTER {chapter_number}",
        "=" * 60,
        "",
        f"Chapter: {chapter_data.get('title', 'Untitled')}",
        f"Words: {chapter_data.get('word_count', 0):,}",
        f"Quality Score: {evaluation_data.get('overall_score', 0):.2f} (threshold: 0.6)",
        "",
        "ISSUES IDENTIFIED:",
    ]
    
    for issue in evaluation_data.get("issues", [])[:5]:
        if isinstance(issue, dict):
            lines.append(f"  • [{issue.get('severity', 'medium')}] {issue.get('description', '')}")
        else:
            lines.append(f"  • {issue}")
    
    lines.extend([
        "",
        "EMOTIONAL/THEMATIC CONCERNS:",
    ])
    
    for concern in evaluation_data.get("emotional_flat_spots", [])[:3]:
        lines.append(f"  • {concern}")
    
    for concern in evaluation_data.get("thematic_misses", [])[:3]:
        lines.append(f"  • {concern}")
    
    lines.extend([
        "",
        "CONTENT PREVIEW:",
        chapter_data.get("content", "")[:500] + "...",
        "",
        "=" * 60,
        "OPTIONS:",
        "  [A]pprove - Accept anyway and continue",
        "  [R]eject  - Rewrite this chapter",
        "  [M]odify  - Provide specific guidance for rewrite",
        "  [V]iew    - Read full chapter content",
        "  [Q]uit    - Pause the pipeline",
        "=" * 60,
    ])
    
    return "\n".join(lines)

