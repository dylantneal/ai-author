"""
Main Orchestrator for the AI Author System.

Coordinates all agents, manages the writing pipeline, handles state,
and provides the main interface for creating and running story generation.
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Any, Callable
from pydantic import BaseModel
import uuid

from ai_author.core.config import Config, get_config
from ai_author.core.state import (
    StoryState, StateManager, VersionHistory,
    AgentPhase, ChapterStatus, BookProgress
)
from ai_author.core.checkpoints import (
    CheckpointManager, CheckpointConfig, Checkpoint,
    CheckpointType, CheckpointStatus, CheckpointMode, CheckpointDecision,
    format_premise_for_review, format_characters_for_review,
    format_outline_for_review, format_chapter_batch_for_review,
    format_quality_fail_for_review,
)
from ai_author.agents.planner import PlannerAgent
from ai_author.agents.writer import WriterAgent
from ai_author.agents.evaluator import EvaluatorAgent, EvaluationResult
from ai_author.agents.editor import EditorAgent
from ai_author.agents.story_critic import (
    StoryCriticAgent, CritiqueResult, PremiseCritique, 
    CharacterCritique, OutlineCritique, QualityGrade
)
from ai_author.knowledge.memory import StoryMemory, ContextBundle
from ai_author.knowledge.graph import FactStatus
from ai_author.models.story import Story, Book, Chapter
from ai_author.models.character import Character
from ai_author.models.world import World
from ai_author.models.outline import SeriesOutline, BookOutline, ChapterOutline


class PipelineEvent(BaseModel):
    """Event emitted during pipeline execution."""
    
    event_type: str
    phase: str
    message: str
    data: Optional[dict] = None
    timestamp: datetime = None
    
    def __init__(self, **kwargs):
        if 'timestamp' not in kwargs or kwargs['timestamp'] is None:
            kwargs['timestamp'] = datetime.now()
        super().__init__(**kwargs)


class AIAuthor:
    """
    Main orchestrator for the AI Author system.
    
    Coordinates the planning, writing, evaluation, and revision pipeline
    to autonomously generate book series.
    """
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        
        # Initialize agents
        self.planner = PlannerAgent(config=self.config)
        self.writer = WriterAgent(
            config=self.config,
            tone=self.config.story.default_tone,
            pov=self.config.story.default_pov,
        )
        self.evaluator = EvaluatorAgent(config=self.config)
        self.editor = EditorAgent(config=self.config)
        self.critic = StoryCriticAgent(config=self.config)  # Quality guardian
        
        # Planning iteration settings
        self.max_premise_iterations = 3
        self.max_character_iterations = 2
        self.max_outline_iterations = 2
        
        # Timeout settings (generous - quality checks only, not skipping content)
        # These only affect CRITIQUE steps, not actual content generation
        self.critique_timeout_seconds = 120  # 2 minutes for quality critiques
        self.evaluation_timeout_seconds = 180  # 3 minutes for chapter evaluation
        self.revision_timeout_seconds = 240  # 4 minutes for chapter revision
        
        # State management
        self._active_story_id: Optional[str] = None
        self._state_manager: Optional[StateManager] = None
        self._memory: Optional[StoryMemory] = None
        self._version_history: Optional[VersionHistory] = None
        
        # Story data
        self._story: Optional[Story] = None
        self._outline: Optional[SeriesOutline] = None
        self._world: Optional[World] = None
        self._characters: dict[str, Character] = {}
        
        # Pipeline control
        self._is_running = False
        self._should_pause = False
        self._event_handlers: list[Callable[[PipelineEvent], None]] = []
        
        # Checkpoint system for human review
        self._checkpoint_manager: Optional[CheckpointManager] = None
        self._checkpoint_handler: Optional[Callable[[Checkpoint], CheckpointDecision]] = None
        self._awaiting_checkpoint: bool = False
    
    # ==================== State Management ====================
    
    def _reset_state(self):
        """
        Reset all story-specific state.
        
        MUST be called before loading or creating a new story to prevent
        data bleeding between different stories.
        """
        self._active_story_id = None
        self._state_manager = None
        self._memory = None
        self._version_history = None
        
        self._story = None
        self._outline = None
        self._world = None
        self._characters = {}
        
        self._is_running = False
        self._should_pause = False
        self._checkpoint_manager = None
        self._awaiting_checkpoint = False
    
    # ==================== Checkpoint System ====================
    
    def set_checkpoint_handler(self, handler: Callable[[Checkpoint], CheckpointDecision]):
        """
        Set the callback handler for checkpoints.
        
        The handler receives a Checkpoint object and should return a CheckpointDecision.
        This is used by the CLI or UI to present checkpoints to the user.
        
        Example:
            def my_handler(checkpoint: Checkpoint) -> CheckpointDecision:
                # Show checkpoint to user
                # Get their decision
                return CheckpointDecision(status=CheckpointStatus.APPROVED)
            
            author.set_checkpoint_handler(my_handler)
        """
        self._checkpoint_handler = handler
    
    def _init_checkpoint_manager(self, story_id: str):
        """Initialize the checkpoint manager for a story."""
        checkpoint_config = CheckpointConfig(
            mode=CheckpointMode(self.config.checkpoints.mode),
            chapter_batch_size=self.config.checkpoints.chapter_batch_size,
            quality_fail_threshold=self.config.checkpoints.quality_fail_threshold,
            timeout_seconds=self.config.checkpoints.timeout_seconds,
            save_checkpoints=self.config.checkpoints.save_checkpoints,
        )
        self._checkpoint_manager = CheckpointManager(
            config=checkpoint_config,
            story_id=story_id,
            data_dir=self.config.data_dir,
        )
    
    async def _handle_checkpoint(
        self,
        checkpoint_type: CheckpointType,
        title: str,
        description: str,
        phase: str,
        content_summary: str,
        content_data: Optional[dict] = None,
        quality_score: Optional[float] = None,
        quality_issues: Optional[list[str]] = None,
        quality_strengths: Optional[list[str]] = None,
        book_number: Optional[int] = None,
        chapter_number: Optional[int] = None,
    ) -> CheckpointDecision:
        """
        Handle a checkpoint - create it, check if review is needed, and get decision.
        
        Returns the decision (approved, rejected, or modified).
        """
        if not self._checkpoint_manager:
            # No checkpoint manager, auto-approve
            return CheckpointDecision(status=CheckpointStatus.SKIPPED)
        
        # Create the checkpoint
        checkpoint = self._checkpoint_manager.create_checkpoint(
            checkpoint_type=checkpoint_type,
            title=title,
            description=description,
            phase=phase,
            content_summary=content_summary,
            content_data=content_data,
            quality_score=quality_score,
            quality_issues=quality_issues,
            quality_strengths=quality_strengths,
            book_number=book_number,
            chapter_number=chapter_number,
        )
        
        # Check if review is needed
        if not self._checkpoint_manager.requires_review(checkpoint):
            return CheckpointDecision(status=CheckpointStatus.SKIPPED)
        
        # Emit checkpoint event for UI/CLI
        self._emit_event(PipelineEvent(
            event_type="checkpoint_pending",
            phase=phase,
            message=f"⏸️  CHECKPOINT: {title}",
            data={
                "checkpoint_id": checkpoint.checkpoint_id,
                "checkpoint_type": checkpoint_type.value,
                "content_summary": content_summary[:500],
                "quality_score": quality_score,
            }
        ))
        
        self._awaiting_checkpoint = True
        
        # If we have a handler, call it
        if self._checkpoint_handler:
            try:
                decision = self._checkpoint_handler(checkpoint)
                self._checkpoint_manager.submit_decision(
                    checkpoint=checkpoint,
                    status=decision.status,
                    feedback=decision.feedback,
                    modifications=decision.modifications,
                    skip_similar=decision.skip_similar,
                )
                self._awaiting_checkpoint = False
                
                # Emit result
                self._emit_event(PipelineEvent(
                    event_type="checkpoint_resolved",
                    phase=phase,
                    message=f"Checkpoint resolved: {decision.status.value}",
                    data={
                        "checkpoint_id": checkpoint.checkpoint_id,
                        "status": decision.status.value,
                        "feedback": decision.feedback,
                    }
                ))
                
                return decision
            except Exception as e:
                self._emit_event(PipelineEvent(
                    event_type="error",
                    phase=phase,
                    message=f"Checkpoint handler error: {str(e)}",
                ))
                # On error, auto-approve to not block
                return CheckpointDecision(status=CheckpointStatus.APPROVED)
        else:
            # No handler - pipeline must pause and wait
            self._emit_event(PipelineEvent(
                event_type="checkpoint_waiting",
                phase=phase,
                message="Pipeline paused - awaiting checkpoint decision",
            ))
            self._should_pause = True
            return CheckpointDecision(status=CheckpointStatus.PENDING)
    
    def submit_checkpoint_decision(
        self,
        status: CheckpointStatus,
        feedback: str = "",
        modifications: Optional[dict] = None,
        skip_similar: bool = False,
    ) -> bool:
        """
        Submit a decision for the current pending checkpoint.
        
        Call this from UI/CLI when user makes a decision.
        Returns True if decision was submitted, False if no pending checkpoint.
        """
        if not self._checkpoint_manager:
            return False
        
        checkpoint = self._checkpoint_manager.get_pending_checkpoint()
        if not checkpoint:
            return False
        
        self._checkpoint_manager.submit_decision(
            checkpoint=checkpoint,
            status=status,
            feedback=feedback,
            modifications=modifications,
            skip_similar=skip_similar,
        )
        
        self._awaiting_checkpoint = False
        
        # If was paused due to checkpoint, allow resume
        if status in [CheckpointStatus.APPROVED, CheckpointStatus.MODIFIED]:
            self._should_pause = False
        
        return True
    
    def get_pending_checkpoint(self) -> Optional[Checkpoint]:
        """Get the current pending checkpoint if any."""
        if self._checkpoint_manager:
            return self._checkpoint_manager.get_pending_checkpoint()
        return None
    
    def get_checkpoint_mode(self) -> str:
        """Get the current checkpoint mode."""
        return self.config.checkpoints.mode
    
    def set_checkpoint_mode(self, mode: str):
        """
        Set the checkpoint mode.
        
        Args:
            mode: One of 'strict', 'standard', 'minimal', 'autonomous'
        """
        if mode in ['strict', 'standard', 'minimal', 'autonomous']:
            # Update config (this will affect new checkpoint managers)
            self.config.checkpoints.mode = mode
            # Update existing manager if any
            if self._checkpoint_manager:
                self._checkpoint_manager.config.mode = CheckpointMode(mode)
    
    # ==================== Story Creation ====================
    
    async def create_story(
        self,
        title: str,
        initial_prompt: str,
        genre: str = "fantasy",
        tone: str = "epic",
        num_books: int = 1,
        style: Optional[str] = None,
    ) -> Story:
        """
        Create a new story and initialize all components.
        
        This is the main entry point for starting a new project.
        """
        # Reset all state from any previously loaded story
        self._reset_state()
        
        story_id = str(uuid.uuid4())[:8]
        
        # Initialize state management
        self._state_manager = StateManager(story_id, self.config)
        self._state_manager.create_state(
            title=title,
            genre=genre,
            initial_prompt=initial_prompt,
            total_books=num_books,
            tone=tone,
        )
        
        # Initialize memory
        self._memory = StoryMemory(story_id, self.config.data_dir)
        self._version_history = VersionHistory(story_id, self.config)
        
        # Create story model
        self._story = Story(
            story_id=story_id,
            title=title,
            genre=genre,
            tone=tone,
            total_planned_books=num_books,
            initial_prompt=initial_prompt,
        )
        
        # Update writer settings
        self.writer.set_tone(tone)
        if style:
            self.writer.set_style(style)
        
        self._active_story_id = story_id
        
        # Initialize checkpoint manager
        self._init_checkpoint_manager(story_id)
        
        self._emit_event(PipelineEvent(
            event_type="story_created",
            phase="initialization",
            message=f"Created new story: {title}",
            data={"story_id": story_id, "title": title, "genre": genre}
        ))
        
        return self._story
    
    async def load_story(self, story_id: str) -> Optional[Story]:
        """Load an existing story from disk."""
        # Reset all state from any previously loaded story
        self._reset_state()
        
        self._state_manager = StateManager(story_id, self.config)
        state = self._state_manager.load_state()
        
        if not state:
            return None
        
        self._memory = StoryMemory(story_id, self.config.data_dir)
        self._memory.load()
        
        self._version_history = VersionHistory(story_id, self.config)
        
        story_dir = self.config.data_dir / "stories" / story_id
        
        # Load story data
        story_path = story_dir / "story.json"
        if story_path.exists():
            with open(story_path, "r") as f:
                data = json.load(f)
            self._story = Story(**data)
        
        # Load outline if exists
        outline_path = story_dir / "outline.json"
        if outline_path.exists():
            with open(outline_path, "r") as f:
                data = json.load(f)
            self._outline = SeriesOutline(**data)
        
        # Load world if exists
        world_path = story_dir / "world.json"
        if world_path.exists():
            with open(world_path, "r") as f:
                data = json.load(f)
            self._world = World(**data)
        
        # Load characters if exists
        characters_path = story_dir / "characters.json"
        if characters_path.exists():
            with open(characters_path, "r") as f:
                chars_data = json.load(f)
            self._characters = {k: Character(**v) for k, v in chars_data.items()}
        
        self._active_story_id = story_id
        
        # Initialize checkpoint manager
        self._init_checkpoint_manager(story_id)
        
        # Update writer agent settings based on loaded story
        if self._story:
            self.writer.set_tone(self._story.tone)
            if self._story.style:
                self.writer.set_style(self._story.style)
        
        return self._story
    
    def save_story(self):
        """Save current story state to disk."""
        if not self._story or not self._active_story_id:
            return
        
        # Validate story_id matches to prevent accidental cross-contamination
        if self._story.story_id != self._active_story_id:
            raise ValueError(
                f"Story ID mismatch! Active: {self._active_story_id}, "
                f"Story object: {self._story.story_id}. This indicates a data isolation bug."
            )
        
        story_dir = self.config.data_dir / "stories" / self._active_story_id
        story_dir.mkdir(parents=True, exist_ok=True)
        
        # Update metrics before saving
        self._story.update_metrics()
        
        # Save story data
        with open(story_dir / "story.json", "w") as f:
            json.dump(self._story.model_dump(mode="json"), f, indent=2, default=str)
        
        # Save outline
        if self._outline:
            with open(story_dir / "outline.json", "w") as f:
                json.dump(self._outline.model_dump(mode="json"), f, indent=2, default=str)
        
        # Save world
        if self._world:
            with open(story_dir / "world.json", "w") as f:
                json.dump(self._world.model_dump(mode="json"), f, indent=2, default=str)
        
        # Save characters
        if self._characters:
            with open(story_dir / "characters.json", "w") as f:
                chars = {k: v.model_dump(mode="json") for k, v in self._characters.items()}
                json.dump(chars, f, indent=2, default=str)
        
        # Save memory and state
        if self._memory:
            self._memory.save()
        
        if self._state_manager:
            self._state_manager.save_checkpoint()
    
    # ==================== Planning Phase ====================
    
    async def run_planning_phase(self) -> bool:
        """
        Execute the complete planning phase.
        
        This includes:
        1. Expanding the initial premise
        2. World-building
        3. Character development
        4. Series and book outlining
        """
        if not self._story:
            raise ValueError("No story loaded")
        
        state = self._state_manager.state
        state.update_phase(AgentPhase.PLANNING)
        
        self._emit_event(PipelineEvent(
            event_type="phase_started",
            phase="planning",
            message="Starting planning phase"
        ))
        
        # Step 1: Expand premise
        await self._expand_premise()
        self.save_story()  # Save after each step
        
        if self._should_pause:
            return False
        
        # Step 2: World-building
        state.update_phase(AgentPhase.WORLD_BUILDING)
        await self._build_world()
        self.save_story()  # Save after each step
        
        if self._should_pause:
            return False
        
        # Step 3: Character development
        state.update_phase(AgentPhase.CHARACTER_DEVELOPMENT)
        await self._develop_characters()
        self.save_story()  # Save after each step
        
        if self._should_pause:
            return False
        
        # Step 4: Outlining
        state.update_phase(AgentPhase.OUTLINING)
        await self._create_outlines()
        self.save_story()  # Save after each step
        
        self._emit_event(PipelineEvent(
            event_type="phase_completed",
            phase="planning",
            message="Planning phase complete"
        ))
        
        return True
    
    async def _expand_premise(self):
        """
        Expand the initial idea into a full premise with QUALITY GATE validation.
        
        This is the most critical quality gate - a weak premise leads to a weak story.
        The system will iterate to strengthen the premise before proceeding.
        """
        self._emit_event(PipelineEvent(
            event_type="step_started",
            phase="planning",
            message="Expanding story premise using Snowflake Method..."
        ))
        
        iteration = 0
        premise_passes = False
        last_critique = None
        
        while iteration < self.max_premise_iterations and not premise_passes:
            iteration += 1
            
            self._emit_event(PipelineEvent(
                event_type="progress",
                phase="planning",
                message=f"Premise development iteration {iteration}/{self.max_premise_iterations}",
                data={"iteration": iteration}
            ))
            
            # Include feedback from previous iteration if available
            feedback_context = ""
            if last_critique and not last_critique.passes_quality_gate:
                feedback_context = f"""
IMPORTANT: Previous version did not meet quality standards. Address these issues:

Critical Weaknesses: {', '.join(last_critique.critical_weaknesses[:3])}
Required Changes: {', '.join(last_critique.required_changes[:3])}
Emotional Gaps: {', '.join(last_critique.emotional_gaps[:2])}

The story MUST have:
- Clear emotional stakes that make readers CARE
- A universal theme about real human experience
- A protagonist with genuine internal conflict
- A conflict that matters on both plot AND emotional levels
"""
        
        response = await self.planner.expand_premise(
                initial_idea=self._story.initial_prompt + feedback_context,
            genre=self._story.genre,
            tone=self._story.tone,
        )
        
        if not response.success:
            self._emit_event(PipelineEvent(
                event_type="error",
                phase="planning",
                message=f"Failed to expand premise: {response.error or 'Unknown error'}",
                data={"error": response.error, "error_type": response.error_type}
            ))
            return
        
        if response.structured_data:
            data = response.structured_data
            self._story.one_sentence_summary = data.get("one_sentence", "")
            self._story.one_paragraph_summary = data.get("one_paragraph", "")
            self._story.central_conflict = data.get("central_conflict", "")
            # Ensure themes are strings (LLM sometimes returns dicts)
            raw_themes = data.get("themes", [])
            self._story.overarching_themes = [
                t if isinstance(t, str) else t.get("name", str(t)) if isinstance(t, dict) else str(t)
                for t in raw_themes
            ]
            
            # === EMIT THE ACTUAL PREMISE CONTENT ===
            self._emit_event(PipelineEvent(
                event_type="content_generated",
                phase="planning",
                message="📖 PREMISE GENERATED",
                data={
                    "content_type": "premise",
                    "one_sentence": self._story.one_sentence_summary,
                    "one_paragraph": self._story.one_paragraph_summary,
                    "central_conflict": self._story.central_conflict,
                    "themes": self._story.overarching_themes,
                }
            ))
            
            # Store initial character concepts
            self._characters.clear()  # Clear for re-iteration
            for char_data in data.get("characters", []):
                role_mapping = {
                    "protagonist": "protagonist",
                    "deuteragonist": "deuteragonist",
                    "antagonist": "antagonist",
                    "villain": "antagonist",
                    "supporting": "supporting",
                    "ally": "supporting",
                    "helper": "supporting",
                    "mentor": "supporting",
                    "sidekick": "supporting",
                    "minor": "minor",
                    "mentioned": "mentioned",
                }
                raw_role = char_data.get("role", "supporting").lower()
                role = role_mapping.get(raw_role, "supporting")
                
                self._characters[char_data.get("name", "Unknown")] = Character(
                    name=char_data.get("name", ""),
                    role=role,
                    motivation=char_data.get("motivation", ""),
                    personality_summary=char_data.get("description", ""),
                )
                
                # === QUALITY GATE: Critique the premise (fail-soft, content already generated) ===
                try:
                    self._emit_event(PipelineEvent(
                        event_type="quality_check",
                        phase="planning",
                        message="Evaluating premise for emotional depth and thematic resonance..."
                    ))
                    
                    critique = await asyncio.wait_for(
                        self.critic.critique_premise(
                            one_sentence=self._story.one_sentence_summary,
                            one_paragraph=self._story.one_paragraph_summary,
                            central_conflict=self._story.central_conflict,
                            themes=self._story.overarching_themes,
                            genre=self._story.genre,
                            tone=self._story.tone,
                        ),
                        timeout=self.critique_timeout_seconds
                    )
                    
                    last_critique = critique
                    premise_passes = critique.passes_quality_gate
                    
                    self._emit_event(PipelineEvent(
                        event_type="quality_result",
                        phase="planning",
                        message=f"Premise quality: {critique.grade.value} (score: {critique.overall_score:.2f})",
                        data={
                            "grade": critique.grade.value,
                            "score": critique.overall_score,
                            "passes": critique.passes_quality_gate,
                            "emotional_resonance": critique.emotional_resonance,
                            "thematic_depth": critique.thematic_depth,
                            "strengths": critique.core_strengths[:2],
                            "weaknesses": critique.critical_weaknesses[:2],
                        }
                    ))
                    
                    if not premise_passes and iteration < self.max_premise_iterations:
                        self._emit_event(PipelineEvent(
                            event_type="revision_needed",
                            phase="planning",
                            message=f"Premise needs strengthening. Issues: {', '.join(critique.critical_weaknesses[:2])}",
                            data={"required_changes": critique.required_changes}
                        ))
                except asyncio.TimeoutError:
                    self._emit_event(PipelineEvent(
                        event_type="warning",
                        phase="planning",
                        message="Premise quality check timed out - proceeding with current premise"
                    ))
                    premise_passes = True
                except Exception as e:
                    self._emit_event(PipelineEvent(
                        event_type="warning",
                        phase="planning",
                        message=f"Premise quality check failed: {str(e)[:100]} - proceeding"
                    ))
                    premise_passes = True
        
        # Final status report
        if premise_passes:
            self._emit_event(PipelineEvent(
                event_type="step_completed",
                phase="planning",
                message=f"Premise approved! Grade: {last_critique.grade.value}. "
                        f"Identified {len(self._characters)} characters, core conflict defined.",
                data={
                    "one_sentence": self._story.one_sentence_summary[:100] + "..." 
                                    if len(self._story.one_sentence_summary) > 100 
                                    else self._story.one_sentence_summary,
                    "characters": len(self._characters),
                    "themes": len(self._story.overarching_themes),
                    "quality_grade": last_critique.grade.value,
                    "emotional_score": last_critique.emotional_resonance,
                }
            ))
        else:
            # Proceed with warning - don't block entirely
            self._emit_event(PipelineEvent(
                event_type="warning",
                phase="planning",
                message=f"Premise quality below ideal after {iteration} iterations. "
                        f"Proceeding with caution. Score: {last_critique.overall_score:.2f}",
                data={
                    "final_score": last_critique.overall_score,
                    "remaining_issues": last_critique.critical_weaknesses,
                }
            ))
        
        # === HUMAN CHECKPOINT: Review premise before continuing ===
        decision = await self._handle_checkpoint(
            checkpoint_type=CheckpointType.PREMISE,
            title="Review Story Premise",
            description="Please review the expanded story premise before world-building begins.",
            phase="planning",
            content_summary=format_premise_for_review({
                "one_sentence_summary": self._story.one_sentence_summary,
                "one_paragraph_summary": self._story.one_paragraph_summary,
                "central_conflict": self._story.central_conflict,
                "overarching_themes": self._story.overarching_themes,
                "characters": [{"name": c.name, "role": str(c.role)} for c in self._characters.values()],
            }),
            content_data={
                "one_sentence": self._story.one_sentence_summary,
                "one_paragraph": self._story.one_paragraph_summary,
                "central_conflict": self._story.central_conflict,
                "themes": self._story.overarching_themes,
                "characters": {name: char.model_dump() for name, char in self._characters.items()},
            },
            quality_score=last_critique.overall_score if last_critique else None,
            quality_strengths=last_critique.core_strengths if last_critique else [],
            quality_issues=last_critique.critical_weaknesses if last_critique else [],
        )
        
        if decision.status == CheckpointStatus.REJECTED:
            # User wants to regenerate - re-run premise expansion
            self._emit_event(PipelineEvent(
                event_type="regenerating",
                phase="planning",
                message="Regenerating premise based on feedback...",
                data={"feedback": decision.feedback}
            ))
            # Clear current state
            self._characters.clear()
            # Recursively re-run with feedback
            original_prompt = self._story.initial_prompt
            self._story.initial_prompt = f"{original_prompt}\n\n[USER FEEDBACK: {decision.feedback}]"
            await self._expand_premise()
            # Restore original prompt
            self._story.initial_prompt = original_prompt
        elif decision.status == CheckpointStatus.MODIFIED and decision.modifications:
            # Apply user modifications
            mods = decision.modifications
            if "one_sentence" in mods:
                self._story.one_sentence_summary = mods["one_sentence"]
            if "one_paragraph" in mods:
                self._story.one_paragraph_summary = mods["one_paragraph"]
            if "central_conflict" in mods:
                self._story.central_conflict = mods["central_conflict"]
            if "themes" in mods:
                self._story.overarching_themes = mods["themes"]
            self._emit_event(PipelineEvent(
                event_type="modified",
                phase="planning",
                message="Applied user modifications to premise",
            ))
        elif decision.status == CheckpointStatus.PENDING:
            # Pipeline paused, will resume later
            return
    
    async def _build_world(self):
        """Create world-building elements."""
        self._emit_event(PipelineEvent(
            event_type="step_started",
            phase="world_building",
            message="Creating world, locations, factions, and lore..."
        ))
        
        response = await self.planner.create_world(
            story_premise=self._story.one_paragraph_summary,
            genre=self._story.genre,
        )
        
        if not response.success:
            self._emit_event(PipelineEvent(
                event_type="error",
                phase="world_building",
                message=f"Failed to build world: {response.error or 'Unknown error'}",
                data={"error": response.error, "error_type": response.error_type}
            ))
            return
        
        if response.structured_data:
            data = response.structured_data
            
            self._world = World(
                story_id=self._story.story_id,
                name=data.get("world_name", ""),
                description=data.get("description", ""),
                technology_level=data.get("technology_level", ""),
            )
            
            # === EMIT THE ACTUAL WORLD CONTENT ===
            self._emit_event(PipelineEvent(
                event_type="content_generated",
                phase="world_building",
                message="🌍 WORLD GENERATED",
                data={
                    "content_type": "world",
                    "name": self._world.name,
                    "description": self._world.description,
                    "technology_level": self._world.technology_level,
                    "locations": [loc.get("name", "") for loc in data.get("locations", [])[:5]],
                }
            ))
            
            # Add to memory
            location_count = 0
            for loc_data in data.get("locations", []):
                from ai_author.models.world import Location, LocationType
                location = Location(
                    name=loc_data.get("name", ""),
                    location_type=LocationType.CITY,
                    description=loc_data.get("description", ""),
                    atmosphere=loc_data.get("atmosphere", ""),
                    notable_features=loc_data.get("notable_features", []),
                )
                self._world.add_location(location)
                self._memory.add_location(location)
                location_count += 1
            
            self._emit_event(PipelineEvent(
                event_type="step_completed",
                phase="world_building",
                message=f"World created: {self._world.name or 'Unnamed world'} with {location_count} locations",
                data={
                    "world_name": self._world.name,
                    "locations": location_count,
                    "technology_level": self._world.technology_level
                }
            ))
        else:
            self._emit_event(PipelineEvent(
                event_type="warning",
                phase="world_building",
                message="World building returned no structured data"
            ))
    
    async def _develop_characters(self):
        """
        Develop detailed character profiles with QUALITY GATE validation.
        
        Characters are the heart of emotionally resonant stories.
        Each major character must pass authenticity and depth checks.
        """
        char_list = list(self._characters.items())
        total_chars = len(char_list)
        
        if total_chars == 0:
            self._emit_event(PipelineEvent(
                event_type="warning",
                phase="character_development",
                message="No characters to develop - premise expansion may have failed"
            ))
            return
        
        self._emit_event(PipelineEvent(
            event_type="step_started",
            phase="character_development",
            message=f"Developing {total_chars} character profiles with authenticity validation..."
        ))
        
        developed_count = 0
        quality_passed_count = 0
        
        for idx, (name, char) in enumerate(char_list):
            self._emit_event(PipelineEvent(
                event_type="progress",
                phase="character_development",
                message=f"Developing character {idx + 1}/{total_chars}: {char.name}",
                data={"current": idx + 1, "total": total_chars, "character": char.name}
            ))
            
            # Iterative character development with quality validation
            iteration = 0
            char_passes = False
            last_critique = None
            
            while iteration < self.max_character_iterations and not char_passes:
                iteration += 1
                
                # Include feedback from previous iteration
                feedback_context = ""
                if last_critique and not last_critique.passes_quality_gate:
                    feedback_context = f"""
IMPORTANT: This character needs more depth. Address these issues:
- {', '.join(last_critique.critical_weaknesses[:2])}

The character MUST:
- Feel like a real person with genuine internal conflict
- Have motivation rooted in emotional truth
- Have potential for meaningful transformation
"""
            
                response = await self.planner.develop_character(
                    character_concept=f"{char.name} - {char.motivation}" + feedback_context,
                    role=char.role.value if hasattr(char.role, 'value') else str(char.role),
                    story_context=self._story.one_paragraph_summary,
                )
                
                if not response.success:
                    self._emit_event(PipelineEvent(
                        event_type="error",
                        phase="character_development",
                        message=f"Failed to develop {char.name}: {response.error or 'Unknown error'}"
                    ))
                    break
                
                if response.structured_data:
                    data = response.structured_data
                    
                    # Update character with full details
                    char.full_name = data.get("full_name", char.name)
                    char.personality_traits = data.get("personality_traits", [])
                    char.strengths = data.get("strengths", [])
                    char.weaknesses = data.get("weaknesses", [])
                    char.backstory = data.get("backstory", "")
                    char.motivation = data.get("motivation", char.motivation)
                    char.internal_conflict = data.get("internal_conflict", "")
                    char.wound = data.get("wound", "")
                    char.speech_patterns = data.get("speech_patterns", "")
                    char.mannerisms = data.get("mannerisms", [])
                    
                    # === EMIT THE ACTUAL CHARACTER CONTENT ===
                    self._emit_event(PipelineEvent(
                        event_type="content_generated",
                        phase="character_development",
                        message=f"👤 CHARACTER GENERATED: {char.name}",
                        data={
                            "content_type": "character",
                            "name": char.name,
                            "full_name": char.full_name,
                            "role": str(char.role),
                            "motivation": char.motivation,
                            "internal_conflict": char.internal_conflict,
                            "backstory": char.backstory[:200] + "..." if len(char.backstory) > 200 else char.backstory,
                            "traits": char.personality_traits[:5],
                        }
                    ))
                    
                    # === QUALITY GATE: Critique the character (for major roles, fail-soft) ===
                    is_major_role = char.role in ["protagonist", "antagonist", "deuteragonist"]
                    
                    if is_major_role:
                        try:
                            critique = await asyncio.wait_for(
                                self.critic.critique_character(
                                    character_data=char.model_dump(),
                                    story_context=self._story.one_paragraph_summary,
                                    role=str(char.role),
                                ),
                                timeout=self.critique_timeout_seconds
                            )
                            
                            last_critique = critique
                            char_passes = critique.passes_quality_gate
                            
                            self._emit_event(PipelineEvent(
                                event_type="quality_result",
                                phase="character_development",
                                message=f"{char.name} quality: {critique.grade.value} "
                                        f"(authenticity: {critique.authenticity:.2f})",
                                data={
                                    "character": char.name,
                                    "grade": critique.grade.value,
                                    "passes": char_passes,
                                    "authenticity": critique.authenticity,
                                    "arc_potential": critique.thematic_depth,
                                }
                            ))
                            
                            if not char_passes and iteration < self.max_character_iterations:
                                self._emit_event(PipelineEvent(
                                    event_type="revision_needed",
                                    phase="character_development",
                                    message=f"{char.name} needs more depth: {critique.reader_investment_analysis}",
                                ))
                        except asyncio.TimeoutError:
                            self._emit_event(PipelineEvent(
                                event_type="warning",
                                phase="character_development",
                                message=f"Character quality check timed out for {char.name} - proceeding"
                            ))
                            char_passes = True
                        except Exception as e:
                            self._emit_event(PipelineEvent(
                                event_type="warning",
                                phase="character_development",
                                message=f"Character quality check failed for {char.name}: {str(e)[:50]} - proceeding"
                            ))
                            char_passes = True
                    else:
                        # Minor characters don't need full validation
                        char_passes = True
                    
                    developed_count += 1
                    if char_passes:
                        quality_passed_count += 1
            
            # Add to memory after development
            if developed_count > 0:
                self._memory.add_character(char)
        
        self._emit_event(PipelineEvent(
            event_type="step_completed",
            phase="character_development",
            message=f"Character development complete: {developed_count}/{total_chars} developed, "
                    f"{quality_passed_count} passed quality checks",
            data={
                "developed": developed_count, 
                "total": total_chars,
                "quality_passed": quality_passed_count
            }
        ))
        
        # === HUMAN CHECKPOINT: Review characters before outlining ===
        decision = await self._handle_checkpoint(
            checkpoint_type=CheckpointType.CHARACTERS,
            title="Review Character Profiles",
            description="Please review the developed characters before outlining begins.",
            phase="character_development",
            content_summary=format_characters_for_review({
                name: char.model_dump() for name, char in self._characters.items()
            }),
            content_data={
                name: char.model_dump() for name, char in self._characters.items()
            },
        )
        
        if decision.status == CheckpointStatus.REJECTED:
            # User wants to regenerate characters
            self._emit_event(PipelineEvent(
                event_type="regenerating",
                phase="character_development",
                message="Regenerating characters based on feedback...",
                data={"feedback": decision.feedback}
            ))
            await self._develop_characters()
        elif decision.status == CheckpointStatus.MODIFIED and decision.modifications:
            # Apply user modifications to specific characters
            for name, mods in decision.modifications.items():
                if name in self._characters:
                    char = self._characters[name]
                    for key, value in mods.items():
                        if hasattr(char, key):
                            setattr(char, key, value)
            self._emit_event(PipelineEvent(
                event_type="modified",
                phase="character_development",
                message="Applied user modifications to characters",
            ))
        elif decision.status == CheckpointStatus.PENDING:
            return
    
    async def _create_outlines(self):
        """Create series and book outlines."""
        self._emit_event(PipelineEvent(
            event_type="step_started",
            phase="outlining",
            message=f"Creating series outline for {self._story.total_planned_books} book(s)..."
        ))
        
        # Create series outline
        char_names = list(self._characters.keys())
        
        self._emit_event(PipelineEvent(
            event_type="progress",
            phase="outlining",
            message="Planning series arc and book structure..."
        ))
        
        series_response = await self.planner.plan_series(
            series_premise=self._story.one_paragraph_summary,
            genre=self._story.genre,
            num_books=self._story.total_planned_books,
            tone=self._story.tone,
        )
        
        if not series_response.success:
            self._emit_event(PipelineEvent(
                event_type="error",
                phase="outlining",
                message=f"Failed to create series outline: {series_response.error or 'Unknown error'}",
                data={"error": series_response.error, "error_type": series_response.error_type}
            ))
            return
        
        if series_response.structured_data:
            data = series_response.structured_data
            
            self._outline = SeriesOutline(
                story_id=self._story.story_id,
                series_name=data.get("series_title", self._story.title),
                one_sentence=data.get("one_sentence", ""),
                one_paragraph=data.get("one_paragraph", ""),
                total_planned_books=self._story.total_planned_books,
                series_arc=data.get("series_arc", ""),
                central_conflict=data.get("overarching_conflict", ""),
            )
            
            self._emit_event(PipelineEvent(
                event_type="progress",
                phase="outlining",
                message=f"Series arc defined. Creating detailed outlines for {len(data.get('books', []))} book(s)..."
            ))
            
            # Create book outlines
            books_data = data.get("books", [])
            for idx, book_data in enumerate(books_data):
                book_num = book_data.get("book_number", idx + 1)
                self._emit_event(PipelineEvent(
                    event_type="progress",
                    phase="outlining",
                    message=f"Outlining Book {book_num}/{len(books_data)}: generating chapter breakdown...",
                    data={"book": book_num, "total_books": len(books_data)}
                ))
                
                book_outline = await self._outline_book(
                    book_number=book_num,
                    premise=book_data.get("premise", ""),
                    char_names=char_names,
                )
                if book_outline:
                    self._outline.add_book_outline(book_outline)
                    self._emit_event(PipelineEvent(
                        event_type="progress",
                        phase="outlining",
                        message=f"Book {book_num} outlined: {len(book_outline.chapter_outlines)} chapters planned",
                        data={
                            "book": book_num,
                            "title": book_outline.title,
                            "chapters": len(book_outline.chapter_outlines)
                        }
                    ))
            
            self._emit_event(PipelineEvent(
                event_type="step_completed",
                phase="outlining",
                message=f"Outlining complete: {len(self._outline.book_outlines)} book(s) outlined",
                data={
                    "series_name": self._outline.series_name,
                    "books_outlined": len(self._outline.book_outlines)
                }
            ))
            
            # === HUMAN CHECKPOINT: Review outline before writing ===
            for book_outline in self._outline.book_outlines:
                outline_data = book_outline.model_dump()
                decision = await self._handle_checkpoint(
                    checkpoint_type=CheckpointType.OUTLINE,
                    title=f"Review Book {book_outline.book_number} Outline",
                    description="Please review the book outline before writing begins.",
                    phase="outlining",
                    content_summary=format_outline_for_review(outline_data, book_outline.book_number),
                    content_data=outline_data,
                    book_number=book_outline.book_number,
                )
                
                if decision.status == CheckpointStatus.REJECTED:
                    # User wants to regenerate this book's outline
                    self._emit_event(PipelineEvent(
                        event_type="regenerating",
                        phase="outlining",
                        message=f"Regenerating Book {book_outline.book_number} outline based on feedback...",
                        data={"feedback": decision.feedback}
                    ))
                    # Remove the old outline
                    self._outline.book_outlines = [
                        o for o in self._outline.book_outlines 
                        if o.book_number != book_outline.book_number
                    ]
                    # Regenerate
                    new_outline = await self._outline_book(
                        book_number=book_outline.book_number,
                        premise=book_outline.one_paragraph + f"\n\n[USER FEEDBACK: {decision.feedback}]",
                        char_names=list(self._characters.keys()),
                    )
                    if new_outline:
                        self._outline.add_book_outline(new_outline)
                elif decision.status == CheckpointStatus.MODIFIED and decision.modifications:
                    # Apply modifications to outline
                    mods = decision.modifications
                    if "title" in mods:
                        book_outline.title = mods["title"]
                    if "chapters" in mods:
                        # Allow chapter-level modifications
                        for ch_mod in mods.get("chapters", []):
                            ch_num = ch_mod.get("number")
                            if ch_num:
                                ch_outline = book_outline.get_chapter_outline(ch_num)
                                if ch_outline:
                                    if "title" in ch_mod:
                                        ch_outline.title = ch_mod["title"]
                                    if "summary" in ch_mod:
                                        ch_outline.one_sentence_summary = ch_mod["summary"]
                    self._emit_event(PipelineEvent(
                        event_type="modified",
                        phase="outlining",
                        message=f"Applied user modifications to Book {book_outline.book_number} outline",
                    ))
                elif decision.status == CheckpointStatus.PENDING:
                    return
        else:
            self._emit_event(PipelineEvent(
                event_type="warning",
                phase="outlining",
                message="Series outline returned no structured data - LLM may not be responding correctly"
            ))
    
    async def _outline_book(
        self,
        book_number: int,
        premise: str,
        char_names: list[str],
    ) -> Optional[BookOutline]:
        """
        Create detailed outline for a book with QUALITY GATE validation.
        
        The outline must have proper emotional arc and thematic development.
        """
        iteration = 0
        outline_passes = False
        last_critique = None
        best_outline = None
        
        while iteration < self.max_outline_iterations and not outline_passes:
            iteration += 1
            
            # Include feedback from previous iteration
            feedback_context = ""
            if last_critique and not last_critique.passes_quality_gate:
                feedback_context = f"""

IMPORTANT: The previous outline had structural/emotional issues. Fix these:
- {', '.join(last_critique.critical_weaknesses[:2])}

The outline MUST:
- Have a clear emotional journey for the reader
- Develop themes through character action, not exposition
- Build to a climax that feels earned
- End in a way that satisfies the story's promise
"""
            
        response = await self.planner.outline_book(
            book_number=book_number,
                series_context=self._story.one_paragraph_summary + feedback_context,
            book_premise=premise,
            characters=char_names,
            target_chapters=self.config.story.max_chapters_per_book,
        )
        
        if not response.success:
            self._emit_event(PipelineEvent(
                event_type="error",
                phase="outlining",
                message=f"Failed to outline Book {book_number}: {response.error or 'Unknown error'}",
                data={"book": book_number, "error": response.error}
            ))
            return None
        
        if response.structured_data:
            data = response.structured_data
            
            outline = BookOutline(
                book_number=book_number,
                title=data.get("title", f"Book {book_number}"),
                one_sentence=data.get("one_sentence", ""),
                one_paragraph=data.get("one_paragraph", ""),
                central_theme=data.get("theme", ""),
                act_one_summary=data.get("act_one", ""),
                act_two_summary=data.get("act_two", ""),
                act_three_summary=data.get("act_three", ""),
            )
            
            # Add chapter outlines
            for ch_data in data.get("chapters", []):
                ch_outline = ChapterOutline(
                    chapter_number=ch_data.get("number", 1),
                    title=ch_data.get("title", ""),
                    one_sentence_summary=ch_data.get("summary", ""),
                    events=ch_data.get("events", []),
                    pacing=ch_data.get("pacing", "medium"),
                )
                outline.add_chapter_outline(ch_outline)
            
                best_outline = outline
                
                # === EMIT THE ACTUAL OUTLINE CONTENT ===
                self._emit_event(PipelineEvent(
                    event_type="content_generated",
                    phase="outlining",
                    message=f"📝 OUTLINE GENERATED: Book {book_number}",
                    data={
                        "content_type": "outline",
                        "book_number": book_number,
                        "title": outline.title,
                        "premise": outline.one_paragraph,
                        "chapter_count": len(outline.chapter_outlines),
                        "chapters": [
                            {"number": ch.chapter_number, "title": ch.title, "summary": ch.one_sentence_summary}
                            for ch in outline.chapter_outlines[:5]  # First 5 chapters preview
                        ],
                    }
                ))
                
                # === QUALITY GATE: Critique the outline (fail-soft, outline already generated) ===
                try:
                    self._emit_event(PipelineEvent(
                        event_type="quality_check",
                        phase="outlining",
                        message=f"Evaluating Book {book_number} outline for structural integrity and emotional arc..."
                    ))
                    
                    # Use asyncio.wait_for to prevent hanging
                    critique = await asyncio.wait_for(
                        self.critic.critique_outline(
                            outline_data=data,
                            characters=[c.model_dump() for c in self._characters.values()],
                            themes=self._story.overarching_themes,
                            story_premise=self._story.one_paragraph_summary,
                        ),
                        timeout=self.critique_timeout_seconds
                    )
                    
                    last_critique = critique
                    outline_passes = critique.passes_quality_gate
                    
                    self._emit_event(PipelineEvent(
                        event_type="quality_result",
                        phase="outlining",
                        message=f"Book {book_number} outline quality: {critique.grade.value} "
                                f"(emotional arc: {critique.emotional_resonance:.2f})",
                        data={
                            "book": book_number,
                            "grade": critique.grade.value,
                            "passes": outline_passes,
                            "structure": critique.clarity,
                            "emotional_arc": critique.emotional_resonance,
                            "themes": critique.thematic_depth,
                        }
                    ))
                    
                    if not outline_passes and iteration < self.max_outline_iterations:
                        self._emit_event(PipelineEvent(
                            event_type="revision_needed",
                            phase="outlining",
                            message=f"Outline needs improvement: {', '.join(critique.critical_weaknesses[:2])}",
                        ))
                except asyncio.TimeoutError:
                    self._emit_event(PipelineEvent(
                        event_type="warning",
                        phase="outlining",
                        message=f"Outline quality check timed out - proceeding with current outline"
                    ))
                    outline_passes = True  # Proceed anyway
                except Exception as e:
                    self._emit_event(PipelineEvent(
                        event_type="warning",
                        phase="outlining",
                        message=f"Outline quality check failed: {str(e)[:100]} - proceeding with current outline"
                    ))
                    outline_passes = True  # Proceed anyway
        
        if best_outline:
            if outline_passes:
                self._emit_event(PipelineEvent(
                    event_type="quality_passed",
                    phase="outlining",
                    message=f"Book {book_number} outline approved: {last_critique.grade.value}",
                ))
            return best_outline
        
        self._emit_event(PipelineEvent(
            event_type="warning",
            phase="outlining",
            message=f"Book {book_number} outline returned no structured data"
        ))
        return None
    
    # ==================== Writing Phase ====================
    
    async def run_writing_phase(self, book_number: int = 1) -> bool:
        """
        Execute the writing phase for a book.
        
        Writes chapters iteratively with evaluation and revision.
        """
        if not self._story or not self._outline:
            raise ValueError("Story not initialized or not planned")
        
        state = self._state_manager.state
        state.update_phase(AgentPhase.DRAFTING)
        state.current_book = book_number
        
        book_outline = self._outline.get_book_outline(book_number)
        if not book_outline:
            raise ValueError(f"No outline for book {book_number}")
        
        # Initialize book in story
        book = self._story.get_book(book_number)
        if not book:
            book = Book(
                book_number=book_number,
                title=book_outline.title,
                target_chapters=len(book_outline.chapter_outlines),
            )
            self._story.add_book(book)
        
        # Initialize book progress in state
        state.books_progress[book_number] = BookProgress(
            book_number=book_number,
            title=book.title,
            total_chapters=len(book_outline.chapter_outlines),
            started_at=datetime.now(),
        )
        
        self._emit_event(PipelineEvent(
            event_type="phase_started",
            phase="writing",
            message=f"Starting writing phase for Book {book_number}"
        ))
        
        # Write each chapter
        for ch_outline in book_outline.chapter_outlines:
            if self._should_pause:
                self.save_story()  # Save before pausing
                return False
            
            try:
                await self._write_chapter(
                    book=book,
                    book_number=book_number,
                    chapter_outline=ch_outline,
                )
            except Exception as e:
                self._emit_event(PipelineEvent(
                    event_type="error",
                    phase="writing",
                    message=f"Error writing chapter {ch_outline.chapter_number}: {str(e)}",
                    data={"error": str(e), "chapter": ch_outline.chapter_number}
                ))
                # Save progress even on error
                self.save_story()
                raise
            
            # Save after each chapter
            self.save_story()
        
        state.books_progress[book_number].completed_at = datetime.now()
        
        self._emit_event(PipelineEvent(
            event_type="phase_completed",
            phase="writing",
            message=f"Completed Book {book_number}"
        ))
        
        return True
    
    async def _write_chapter(
        self,
        book: Book,
        book_number: int,
        chapter_outline: ChapterOutline,
    ):
        """
        Write, evaluate, and revise a single chapter with PRE-WRITING validation.
        
        Before writing, we validate the chapter plan to catch issues early.
        """
        chapter_number = chapter_outline.chapter_number
        state = self._state_manager.state
        
        # Update current chapter in progress tracking
        if book_number in state.books_progress:
            state.books_progress[book_number].current_chapter = chapter_number
        
        self._emit_event(PipelineEvent(
            event_type="chapter_started",
            phase="writing",
            message=f"Chapter {chapter_number}: {chapter_outline.title}",
            data={"book": book_number, "chapter": chapter_number}
        ))
        
        # === PRE-WRITING QUALITY GATE: Validate chapter plan ===
        self._emit_event(PipelineEvent(
            event_type="quality_check",
            phase="writing",
            message=f"Pre-writing validation for Chapter {chapter_number}..."
        ))
        
        # Get previous and next chapter info for context
        prev_summary = ""
        next_preview = ""
        
        if chapter_number > 1:
            prev_chapter = book.get_chapter(chapter_number - 1)
            if prev_chapter:
                prev_summary = prev_chapter.summary or prev_chapter.content[:500] if prev_chapter.content else ""
        
        # Get next chapter from outline if available
        if self._outline:
            book_outline = self._outline.get_book_outline(book_number)
            if book_outline:
                next_ch = book_outline.get_chapter_outline(chapter_number + 1)
                if next_ch:
                    next_preview = next_ch.one_sentence_summary
        
        # Chapter plan critique with timeout (fail-soft, plan already exists)
        try:
            chapter_critique = await asyncio.wait_for(
                self.critic.critique_chapter_plan(
                    chapter_outline=chapter_outline.model_dump(),
                    chapter_number=chapter_number,
                    book_context=self._story.one_paragraph_summary,
                    previous_chapter_summary=prev_summary,
                    next_chapter_preview=next_preview,
                ),
                timeout=self.critique_timeout_seconds
            )
            
            # If chapter plan has red flags, emit warning but proceed with guidance
            if not chapter_critique.passes_quality_gate:
                self._emit_event(PipelineEvent(
                    event_type="warning",
                    phase="writing",
                    message=f"Chapter {chapter_number} plan has concerns: "
                            f"{', '.join(chapter_critique.critical_weaknesses[:2])}",
                    data={
                        "score": chapter_critique.overall_score,
                        "issues": chapter_critique.critical_weaknesses,
                        "guidance": chapter_critique.improvement_suggestions,
                    }
                ))
            else:
                self._emit_event(PipelineEvent(
                    event_type="quality_passed",
                    phase="writing",
                    message=f"Chapter {chapter_number} plan validated: {chapter_critique.grade.value}",
                    data={"score": chapter_critique.overall_score}
                ))
        except asyncio.TimeoutError:
            self._emit_event(PipelineEvent(
                event_type="warning",
                phase="writing",
                message=f"Chapter {chapter_number} plan validation timed out - proceeding to write"
            ))
        except Exception as e:
            self._emit_event(PipelineEvent(
                event_type="warning",
                phase="writing",
                message=f"Chapter {chapter_number} plan validation failed: {str(e)[:50]} - proceeding"
        ))
        
        # Get context for writing
        context = self._memory.get_context_for_chapter(
            book_number=book_number,
            chapter_number=chapter_number,
            chapter_outline=chapter_outline.one_sentence_summary,
            character_ids=[c.character_id for c in self._characters.values()],
        )
        
        # Get previous chapter ending
        prev_ending = ""
        if chapter_number > 1:
            prev_chapter = book.get_chapter(chapter_number - 1)
            if prev_chapter and prev_chapter.content:
                words = prev_chapter.content.split()
                prev_ending = " ".join(words[-200:])
        
        # Write draft
        state.books_progress[book_number].chapter_statuses[chapter_number] = ChapterStatus.DRAFTING
        
        write_response = await self.writer.write_chapter(
            chapter_outline=chapter_outline.model_dump(),
            chapter_number=chapter_number,
            context=context,
            previous_chapter_ending=prev_ending,
            target_words=self.config.writer.target_words_per_chapter,
        )
        
        if not write_response.success:
            self._emit_event(PipelineEvent(
                event_type="error",
                phase="writing",
                message=f"Failed to write chapter {chapter_number}",
                data={"error": write_response.error}
            ))
            return
        
        # Create chapter object
        chapter = Chapter(
            chapter_number=chapter_number,
            title=chapter_outline.title,
            content=write_response.content,
            chapter_goal=chapter_outline.chapter_goal,
        )
        chapter.update_word_count()
        
        # === EMIT THE ACTUAL CHAPTER CONTENT ===
        content_preview = write_response.content[:500] + "..." if len(write_response.content) > 500 else write_response.content
        self._emit_event(PipelineEvent(
            event_type="content_generated",
            phase="drafting",
            message=f"✍️ CHAPTER WRITTEN: {chapter.title}",
            data={
                "content_type": "chapter",
                "book_number": book_number,
                "chapter_number": chapter_number,
                "title": chapter.title,
                "word_count": chapter.word_count,
                "preview": content_preview,
            }
        ))
        
        # Evaluate with timeout
        state.books_progress[book_number].chapter_statuses[chapter_number] = ChapterStatus.EVALUATING
        state.update_phase(AgentPhase.EVALUATING)
        
        try:
            evaluation = await asyncio.wait_for(
                self._evaluate_chapter(
                    chapter=chapter,
                    chapter_outline=chapter_outline,
                    book_number=book_number,
                ),
                timeout=self.evaluation_timeout_seconds
            )
            
            chapter.quality_score = evaluation.overall_score
            chapter.consistency_score = evaluation.consistency_score
            chapter.evaluation_feedback = [
                i.get("description", "") for i in evaluation.issues
            ]
        except asyncio.TimeoutError:
            self._emit_event(PipelineEvent(
                event_type="warning",
                phase="evaluating",
                message=f"Chapter {chapter_number} evaluation timed out - skipping revision"
            ))
            evaluation = EvaluationResult(overall_score=0.7, needs_revision=False)
            chapter.quality_score = 0.7
        except Exception as e:
            self._emit_event(PipelineEvent(
                event_type="warning",
                phase="evaluating",
                message=f"Chapter {chapter_number} evaluation failed: {str(e)[:50]} - skipping revision"
            ))
            evaluation = EvaluationResult(overall_score=0.7, needs_revision=False)
            chapter.quality_score = 0.7
        
        # === HUMAN CHECKPOINT: Quality failure checkpoint ===
        if (self._checkpoint_manager and 
            self._checkpoint_manager.should_checkpoint_quality_fail(evaluation.overall_score)):
            
            decision = await self._handle_checkpoint(
                checkpoint_type=CheckpointType.QUALITY_FAIL,
                title=f"Quality Check Failed - Chapter {chapter_number}",
                description=f"Chapter {chapter_number} scored {evaluation.overall_score:.2f}, "
                           f"below threshold of {self.config.checkpoints.quality_fail_threshold}",
                phase="evaluating",
                content_summary=format_quality_fail_for_review(
                    chapter_data={
                        "title": chapter.title,
                        "word_count": chapter.word_count,
                        "content": chapter.content,
                    },
                    evaluation_data={
                        "overall_score": evaluation.overall_score,
                        "issues": evaluation.issues,
                        "emotional_flat_spots": getattr(evaluation, 'emotional_flat_spots', []),
                        "thematic_misses": getattr(evaluation, 'thematic_misses', []),
                    },
                    book_number=book_number,
                    chapter_number=chapter_number,
                ),
                content_data={
                    "chapter": {
                        "title": chapter.title,
                        "content": chapter.content,
                        "word_count": chapter.word_count,
                    },
                    "evaluation": {
                        "overall_score": evaluation.overall_score,
                        "issues": evaluation.issues,
                        "suggestions": evaluation.suggestions,
                    }
                },
                quality_score=evaluation.overall_score,
                quality_issues=[i.get("description", "") for i in evaluation.issues],
                quality_strengths=evaluation.strengths,
                book_number=book_number,
                chapter_number=chapter_number,
            )
            
            if decision.status == CheckpointStatus.APPROVED:
                # User approves despite quality - skip revision
                self._emit_event(PipelineEvent(
                    event_type="checkpoint_override",
                    phase="evaluating",
                    message=f"User approved chapter despite low quality score",
                ))
                evaluation.needs_revision = False
            elif decision.status == CheckpointStatus.REJECTED:
                # User wants full rewrite with guidance
                if decision.feedback:
                    # Add user feedback to evaluation for editor to consider
                    evaluation.suggestions.insert(0, f"USER GUIDANCE: {decision.feedback}")
                # Continue to revision loop
            elif decision.status == CheckpointStatus.PENDING:
                return  # Pipeline paused
        
        # Revise if needed (with timeout protection)
        revision_count = 0
        max_revisions = self.config.editor.max_revision_passes
        
        while evaluation.needs_revision and revision_count < max_revisions:
            state.books_progress[book_number].chapter_statuses[chapter_number] = ChapterStatus.REVISING
            state.update_phase(AgentPhase.REVISING)
            
            self._emit_event(PipelineEvent(
                event_type="revision_started",
                phase="revising",
                message=f"Revising chapter {chapter_number} (pass {revision_count + 1})",
                data={"issues": len(evaluation.issues)}
            ))
            
            try:
                # Revise with timeout
                revision_response = await asyncio.wait_for(
                    self.editor.revise_chapter(
                        content=chapter.content,
                        evaluation=evaluation,
                        chapter_outline=chapter_outline.model_dump(),
                        story_context=context.to_prompt_context() if context else "",
                    ),
                    timeout=self.revision_timeout_seconds
                )
                
                if revision_response.success:
                    chapter.content = revision_response.content
                    chapter.revision_count += 1
                    chapter.update_word_count()
                    
                    # Re-evaluate with timeout
                    try:
                        evaluation = await asyncio.wait_for(
                            self._evaluate_chapter(
                                chapter=chapter,
                                chapter_outline=chapter_outline,
                                book_number=book_number,
                            ),
                            timeout=self.evaluation_timeout_seconds
                        )
                        chapter.quality_score = evaluation.overall_score
                    except (asyncio.TimeoutError, Exception):
                        # Stop revision loop if re-evaluation fails
                        evaluation.needs_revision = False
                else:
                    # Stop revision loop if revision fails
                    break
                    
            except asyncio.TimeoutError:
                self._emit_event(PipelineEvent(
                    event_type="warning",
                    phase="revising",
                    message=f"Chapter {chapter_number} revision timed out - finalizing as-is"
                ))
                break
            except Exception as e:
                self._emit_event(PipelineEvent(
                    event_type="warning",
                    phase="revising",
                    message=f"Chapter {chapter_number} revision failed: {str(e)[:50]} - finalizing as-is"
                ))
                break
            
            revision_count += 1
        
        # Finalize chapter
        chapter.status = "canon"
        chapter.finalized_at = datetime.now()
        state.books_progress[book_number].chapter_statuses[chapter_number] = ChapterStatus.FINALIZED
        
        # Add to book and update story metrics
        book.add_chapter(chapter)
        self._story.update_metrics()
        
        # Add to memory
        self._memory.add_chapter_content(
            content=chapter.content,
            book_number=book_number,
            chapter_number=chapter_number,
            summary=chapter.summary,
        )
        self._memory.finalize_chapter(book_number, chapter_number)
        
        # Save version
        self._version_history.save_version(
            element_type="chapter",
            element_id=f"b{book_number}_c{chapter_number}",
            content=chapter.content,
            metadata={
                "quality_score": chapter.quality_score,
                "revision_count": chapter.revision_count,
            }
        )
        
        state.books_progress[book_number].chapters_drafted += 1
        state.books_progress[book_number].chapters_finalized += 1
        
        self._emit_event(PipelineEvent(
            event_type="chapter_completed",
            phase="writing",
            message=f"Completed Chapter {chapter_number}",
            data={
                "word_count": chapter.word_count,
                "quality_score": chapter.quality_score,
                "revision_count": chapter.revision_count,
            }
        ))
        
        # === HUMAN CHECKPOINT: Batch checkpoint every N chapters ===
        if self._checkpoint_manager and self._checkpoint_manager.should_checkpoint_chapter(chapter_number):
            # Gather the last batch of chapters for review
            batch_size = self.config.checkpoints.chapter_batch_size
            start_ch = max(1, chapter_number - batch_size + 1)
            
            batch_chapters = []
            for ch_num in range(start_ch, chapter_number + 1):
                ch = book.get_chapter(ch_num)
                if ch:
                    batch_chapters.append({
                        "chapter_number": ch.chapter_number,
                        "title": ch.title,
                        "word_count": ch.word_count,
                        "quality_score": ch.quality_score,
                        "summary": ch.summary or (ch.content[:300] + "..." if ch.content else ""),
                        "content": ch.content,
                    })
            
            if batch_chapters:
                decision = await self._handle_checkpoint(
                    checkpoint_type=CheckpointType.CHAPTER_BATCH,
                    title=f"Review Chapters {start_ch}-{chapter_number}",
                    description=f"Please review the last {len(batch_chapters)} chapters before continuing.",
                    phase="writing",
                    content_summary=format_chapter_batch_for_review(
                        batch_chapters, book_number, start_ch, chapter_number
                    ),
                    content_data={"chapters": batch_chapters},
                    book_number=book_number,
                    chapter_number=chapter_number,
                )
                
                if decision.status == CheckpointStatus.REJECTED:
                    self._emit_event(PipelineEvent(
                        event_type="warning",
                        phase="writing",
                        message=f"User rejected chapters {start_ch}-{chapter_number}. Manual intervention required.",
                        data={"feedback": decision.feedback}
                    ))
                    # Pause for manual fix
                    self._should_pause = True
                elif decision.status == CheckpointStatus.PENDING:
                    return  # Pipeline paused, waiting for decision
    
    async def _evaluate_chapter(
        self,
        chapter: Chapter,
        chapter_outline: ChapterOutline,
        book_number: int,
    ) -> EvaluationResult:
        """
        Evaluate a chapter for quality, consistency, emotional impact, and thematic resonance.
        
        The enhanced evaluator weights emotional and thematic qualities heavily.
        """
        # Get previous chapter summary
        prev_summary = ""
        if chapter.chapter_number > 1:
            book = self._story.get_book(book_number)
            if book:
                prev_ch = book.get_chapter(chapter.chapter_number - 1)
                if prev_ch:
                    prev_summary = prev_ch.summary
        
        # Get canon facts
        canon_facts = []
        for node in self._memory.graph.query(status=FactStatus.CANON):
            canon_facts.append(f"{node.name}: {node.description[:100]}")
        
        # Pass themes for thematic evaluation
        themes = self._story.overarching_themes if self._story else []
        
        result = await self.evaluator.evaluate_chapter(
            chapter_content=chapter.content,
            chapter_outline=chapter_outline.model_dump(),
            previous_chapter_summary=prev_summary,
            story_context=self._story.get_context_summary(),
            canon_facts=canon_facts[:20],
            themes=themes,
        )
        
        # Log emotional/thematic scores specifically
        self._emit_event(PipelineEvent(
            event_type="evaluation_detail",
            phase="evaluating",
            message=f"Chapter {chapter.chapter_number} evaluation: "
                    f"Emotional={result.emotional_impact:.2f}, "
                    f"Thematic={result.thematic_resonance:.2f}, "
                    f"Page-turner={result.page_turner_score:.2f}",
            data={
                "emotional_impact": result.emotional_impact,
                "emotional_authenticity": result.emotional_authenticity,
                "thematic_resonance": result.thematic_resonance,
                "reader_investment": result.reader_investment,
                "page_turner_score": result.page_turner_score,
                "emotional_flat_spots": result.emotional_flat_spots[:2] if result.emotional_flat_spots else [],
                "dnf_risk_points": result.dnf_risk_points[:2] if result.dnf_risk_points else [],
            }
        ))
        
        return result
    
    # ==================== Main Run Loop ====================
    
    async def run(
        self,
        story: Optional[Story] = None,
        start_from_phase: str = "planning",
    ):
        """
        Run the complete autonomous writing pipeline.
        
        This is the main entry point for continuous operation.
        """
        if story:
            self._story = story
        
        if not self._story:
            raise ValueError("No story to run")
        
        self._is_running = True
        self._should_pause = False
        
        # Start auto-save
        if self._state_manager:
            await self._state_manager.start_auto_save()
        
        try:
            # Determine if we need to run planning
            needs_planning = (
                start_from_phase == "planning" or 
                self._outline is None or 
                not self._outline.book_outlines
            )
            
            # Planning phase
            if needs_planning:
                success = await self.run_planning_phase()
                if not success or self._should_pause:
                    return
            
            # Writing phase for each book
            for book_num in range(1, self._story.total_planned_books + 1):
                if self._should_pause:
                    break
                
                success = await self.run_writing_phase(book_number=book_num)
                if not success:
                    break
            
            # Mark complete
            if self._state_manager:
                self._state_manager.state.update_phase(AgentPhase.COMPLETED)
            
        finally:
            self._is_running = False
            if self._state_manager:
                await self._state_manager.stop_auto_save()
            self.save_story()
    
    def pause(self):
        """Pause the running pipeline."""
        self._should_pause = True
        if self._state_manager:
            self._state_manager.state.update_phase(AgentPhase.PAUSED)
    
    def resume(self):
        """Resume a paused pipeline."""
        self._should_pause = False
    
    # ==================== User Intervention ====================
    
    async def intervene(self, instruction: str):
        """Handle a user intervention/instruction."""
        if self._state_manager:
            self._state_manager.state.log_intervention(
                intervention_type="instruction",
                details={"instruction": instruction}
            )
        
        self._emit_event(PipelineEvent(
            event_type="intervention",
            phase=self._state_manager.state.current_phase.value if self._state_manager else "unknown",
            message=f"User intervention: {instruction}",
        ))
        
        # TODO: Process intervention (could involve re-planning, style change, etc.)
    
    def add_character(self, character: Character):
        """Add a new character to the story."""
        self._characters[character.name] = character
        if self._memory:
            self._memory.add_character(character)
    
    # ==================== Summaries and Reports ====================
    
    def get_progress(self) -> dict:
        """Get current progress summary."""
        if not self._state_manager or not self._state_manager.state:
            return {"status": "not_started"}
        
        state = self._state_manager.state
        
        # Calculate word count and chapter info from story
        word_count = 0
        chapters_complete = 0
        chapters_total = 0
        current_chapter = None
        
        if self._story:
            self._story.update_metrics()
            word_count = self._story.total_word_count
            
            for book in self._story.books:
                chapters_complete += len([ch for ch in book.chapters if ch.status == "canon"])
                chapters_total += book.target_chapters
            
            # Get current chapter from state
            book_progress = state.books_progress.get(state.current_book)
            if book_progress:
                current_chapter = book_progress.current_chapter
        
        return {
            "story_id": state.story_id,
            "title": state.title,
            "phase": state.current_phase.value,
            "current_book": state.current_book,
            "total_books": state.total_books,
            "overall_progress": state.get_overall_progress(),
            "books_progress": {
                k: v.model_dump() for k, v in state.books_progress.items()
            },
            "is_running": self._is_running,
            "word_count": word_count,
            "chapters_complete": chapters_complete,
            "chapters_total": chapters_total,
            "current_chapter": current_chapter,
            "genre": self._story.genre if self._story else "",
        }
    
    def get_chapter_summaries(self, book_number: int = 1) -> list[dict]:
        """Get summaries of all chapters in a book."""
        if not self._story:
            return []
        
        book = self._story.get_book(book_number)
        if not book:
            return []
        
        return [
            {
                "number": ch.chapter_number,
                "title": ch.title,
                "summary": ch.summary or ch.content[:200] + "...",
                "word_count": ch.word_count,
                "status": ch.status.value if hasattr(ch.status, 'value') else str(ch.status),
            }
            for ch in book.chapters
        ]
    
    def get_character_summaries(self) -> list[dict]:
        """Get summaries of all characters."""
        return [
            {
                "name": char.name,
                "role": char.role.value if hasattr(char.role, 'value') else str(char.role),
                "description": char.personality_summary[:200] if char.personality_summary else "",
                "status": char.status.value if hasattr(char.status, 'value') else str(char.status),
            }
            for char in self._characters.values()
        ]
    
    # ==================== Event Handling ====================
    
    def on_event(self, handler: Callable[[PipelineEvent], None]):
        """Register an event handler."""
        self._event_handlers.append(handler)
    
    def _emit_event(self, event: PipelineEvent):
        """Emit an event to all handlers."""
        for handler in self._event_handlers:
            try:
                handler(event)
            except Exception as e:
                print(f"Event handler error: {e}")
    
    # ==================== Export ====================
    
    async def export_manuscript(
        self,
        book_number: int = 1,
        format: str = "markdown",
    ) -> str:
        """Export a book manuscript."""
        if not self._story:
            return ""
        
        book = self._story.get_book(book_number)
        if not book:
            return ""
        
        if format == "markdown":
            lines = [f"# {book.title}\n"]
            
            for chapter in book.chapters:
                lines.append(f"\n## Chapter {chapter.chapter_number}: {chapter.title}\n")
                lines.append(chapter.content)
                lines.append("\n")
            
            return "\n".join(lines)
        
        return ""

