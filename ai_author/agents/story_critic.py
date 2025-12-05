"""
Story Critic Agent - Quality Assurance Throughout the Pipeline.

This agent provides deep evaluation of story elements at EVERY stage,
not just after writing. It ensures:
- Emotional resonance and impact
- Thematic depth and universality  
- Character authenticity and arc strength
- Narrative coherence and logic
- Reader engagement potential

The critic catches weak ideas early before they become weak implementations.
"""

import json
from typing import Optional, Any
from pydantic import BaseModel, Field
from enum import Enum

from ai_author.agents.base_agent import BaseAgent, AgentResponse
from ai_author.core.config import Config


class QualityGrade(str, Enum):
    """Quality grades for story elements."""
    EXCEPTIONAL = "exceptional"  # 0.9+
    STRONG = "strong"            # 0.75-0.9
    ADEQUATE = "adequate"        # 0.6-0.75
    WEAK = "weak"                # 0.4-0.6
    FAILING = "failing"          # Below 0.4


class CritiqueResult(BaseModel):
    """Structured critique result for any story element."""
    
    # Overall assessment
    grade: QualityGrade = QualityGrade.ADEQUATE
    overall_score: float = 0.5
    passes_quality_gate: bool = False
    
    # Core dimensions (0.0 to 1.0)
    emotional_resonance: float = 0.5
    thematic_depth: float = 0.5
    authenticity: float = 0.5
    originality: float = 0.5
    clarity: float = 0.5
    engagement_potential: float = 0.5
    
    # Detailed feedback
    core_strengths: list[str] = Field(default_factory=list)
    critical_weaknesses: list[str] = Field(default_factory=list)
    improvement_suggestions: list[str] = Field(default_factory=list)
    
    # Specific concerns
    emotional_gaps: list[str] = Field(default_factory=list)
    thematic_issues: list[str] = Field(default_factory=list)
    logic_problems: list[str] = Field(default_factory=list)
    
    # The "so what" test
    reader_investment_analysis: str = ""
    
    # Actionable next steps
    required_changes: list[str] = Field(default_factory=list)
    optional_enhancements: list[str] = Field(default_factory=list)


class PremiseCritique(CritiqueResult):
    """Specific critique for story premises."""
    
    has_clear_stakes: bool = False
    has_emotional_hook: bool = False
    has_universal_theme: bool = False
    has_fresh_angle: bool = False
    protagonist_is_compelling: bool = False
    conflict_is_meaningful: bool = False


class CharacterCritique(CritiqueResult):
    """Specific critique for character development."""
    
    has_clear_motivation: bool = False
    has_internal_conflict: bool = False
    arc_is_transformative: bool = False
    feels_like_real_person: bool = False
    distinct_voice: bool = False
    relatable_despite_flaws: bool = False


class OutlineCritique(CritiqueResult):
    """Specific critique for story outlines."""
    
    structure_is_sound: bool = False
    pacing_is_effective: bool = False
    emotional_beats_land: bool = False
    themes_are_developed: bool = False
    subplots_enhance_main: bool = False
    ending_is_earned: bool = False


class StoryCriticAgent(BaseAgent):
    """
    The Story Critic - Guardian of Quality Throughout the Pipeline.
    
    Unlike the Evaluator (which checks written prose), the Critic evaluates
    story ELEMENTS at conceptual stages to catch problems early.
    
    Philosophy:
    - A technically perfect execution of a weak premise is still a weak story
    - Great stories come from great foundations
    - Emotional truth matters more than plot complexity
    - Every element should serve the reader's experience
    """
    
    def __init__(self, config: Optional[Config] = None):
        super().__init__(name="StoryCriticAgent", config=config)
        
        # Quality thresholds
        self.minimum_premise_score = 0.7
        self.minimum_character_score = 0.65
        self.minimum_outline_score = 0.7
        self.minimum_chapter_plan_score = 0.65
    
    def get_system_prompt(self) -> str:
        return """You are a master story analyst with deep expertise in narrative craft, 
psychology, and what makes stories resonate with readers across cultures and time.

Your role is to evaluate story elements for QUALITY and POTENTIAL, not just correctness.

**Your Core Principles:**

1. **Emotional Truth Over Plot Mechanics**
   - Does this make the reader FEEL something real?
   - Are the emotions earned, not manipulated?
   - Is there psychological authenticity?

2. **Universal Themes in Specific Stories**
   - Every great story explores something about the human condition
   - Specific, concrete details make universal themes land
   - Theme should emerge from character and conflict, not be imposed

3. **The "So What?" Test**
   - Why should a reader care about this?
   - What's at stake emotionally, not just plot-wise?
   - What will readers carry with them after finishing?

4. **Character as Foundation**
   - Plot is what characters DO, theme is what they LEARN
   - Characters must feel like real people with interior lives
   - Flaws make characters relatable; growth makes them inspiring

5. **Reader Investment**
   - Every element should serve the reader's experience
   - Confusion kills investment; clarity enables immersion
   - Promise something compelling, then deliver

**When Evaluating, Consider:**
- Would YOU want to read this?
- What's the emotional journey for the reader?
- Is this saying something true about life?
- Does this feel fresh or derivative?
- Are the characters people you'd remember?

**Be Honest but Constructive:**
- Identify what's working and why
- Name weaknesses specifically with examples
- Provide actionable paths to improvement
- Don't just say "make it better" - say HOW"""

    # ==================== Premise Evaluation ====================
    
    async def critique_premise(
        self,
        one_sentence: str,
        one_paragraph: str,
        central_conflict: str,
        themes: list[str],
        genre: str,
        tone: str,
    ) -> PremiseCritique:
        """
        Evaluate a story premise before any further development.
        
        This is the FIRST quality gate - catching weak foundations early.
        """
        prompt = f"""Critically evaluate this story premise for quality and potential.

## The Premise

**One-Sentence Summary:** {one_sentence}

**One-Paragraph Expansion:** {one_paragraph}

**Central Conflict:** {central_conflict}

**Intended Themes:** {', '.join(str(t) for t in themes)}

**Genre:** {genre} | **Tone:** {tone}

## Evaluation Criteria

### 1. Emotional Hook (0.0-1.0)
- Does this premise make you FEEL something immediately?
- Is there an emotional question that demands answering?
- Would a reader be emotionally invested from page one?

### 2. Stakes & Conflict (0.0-1.0)
- Are the stakes clear and meaningful?
- Is the conflict substantive (not easily resolved)?
- Do the stakes matter on both external AND internal levels?

### 3. Thematic Depth (0.0-1.0)
- Does this explore something true about life/humanity?
- Are themes universal enough to resonate broadly?
- Is the theme embedded in conflict, not preachy?

### 4. Character Foundation (0.0-1.0)
- Does the protagonist seem compelling from this description?
- Is there potential for meaningful character growth?
- Are character motivations rooted in emotional truth?

### 5. Originality (0.0-1.0)
- Does this feel fresh, or derivative?
- Is there a unique angle even if using familiar elements?
- Would this stand out in its genre?

### 6. Clarity & Focus (0.0-1.0)
- Is the core story clear?
- Is the premise focused enough to sustain a novel?
- Can you summarize what this story is REALLY about?

## Critical Questions

Answer honestly:
1. **The "So What?" Test:** Why should anyone care about this story?
2. **The Reader Investment:** Would YOU want to read this book?
3. **The Lasting Impact:** What would readers carry with them after finishing?
4. **The Weakness Scan:** What could make this story fall flat?

## Required Output

Provide scores, specific strengths, specific weaknesses, and concrete suggestions 
for how to strengthen weak areas. Be rigorous - it's better to catch problems now 
than after 100,000 words are written.

Respond in JSON format."""

        response = await self.generate_structured(
            prompt=prompt,
            schema={
                "scores": {
                    "emotional_hook": "float",
                    "stakes_conflict": "float", 
                    "thematic_depth": "float",
                    "character_foundation": "float",
                    "originality": "float",
                    "clarity_focus": "float",
                },
                "boolean_checks": {
                    "has_clear_stakes": "boolean",
                    "has_emotional_hook": "boolean",
                    "has_universal_theme": "boolean",
                    "has_fresh_angle": "boolean",
                    "protagonist_is_compelling": "boolean",
                    "conflict_is_meaningful": "boolean",
                },
                "so_what_answer": "string",
                "would_you_read_this": "boolean",
                "lasting_impact_potential": "string",
                "core_strengths": ["string"],
                "critical_weaknesses": ["string"],
                "emotional_gaps": ["string"],
                "thematic_issues": ["string"],
                "required_changes": ["string"],
                "optional_enhancements": ["string"],
                "overall_assessment": "string",
            }
        )
        
        if not response.success or not response.structured_data:
            return PremiseCritique(
                grade=QualityGrade.WEAK,
                overall_score=0.4,
                passes_quality_gate=False,
                critical_weaknesses=["Failed to evaluate premise"]
            )
        
        data = response.structured_data
        scores = data.get("scores", {})
        bools = data.get("boolean_checks", {})
        
        # Calculate overall score
        score_values = [
            scores.get("emotional_hook", 0.5),
            scores.get("stakes_conflict", 0.5),
            scores.get("thematic_depth", 0.5),
            scores.get("character_foundation", 0.5),
            scores.get("originality", 0.5),
            scores.get("clarity_focus", 0.5),
        ]
        overall = sum(score_values) / len(score_values)
        
        # Determine grade
        if overall >= 0.9:
            grade = QualityGrade.EXCEPTIONAL
        elif overall >= 0.75:
            grade = QualityGrade.STRONG
        elif overall >= 0.6:
            grade = QualityGrade.ADEQUATE
        elif overall >= 0.4:
            grade = QualityGrade.WEAK
        else:
            grade = QualityGrade.FAILING
        
        return PremiseCritique(
            grade=grade,
            overall_score=overall,
            passes_quality_gate=overall >= self.minimum_premise_score,
            emotional_resonance=scores.get("emotional_hook", 0.5),
            thematic_depth=scores.get("thematic_depth", 0.5),
            authenticity=scores.get("character_foundation", 0.5),
            originality=scores.get("originality", 0.5),
            clarity=scores.get("clarity_focus", 0.5),
            engagement_potential=scores.get("stakes_conflict", 0.5),
            core_strengths=data.get("core_strengths", []),
            critical_weaknesses=data.get("critical_weaknesses", []),
            improvement_suggestions=data.get("required_changes", []) + data.get("optional_enhancements", []),
            emotional_gaps=data.get("emotional_gaps", []),
            thematic_issues=data.get("thematic_issues", []),
            reader_investment_analysis=data.get("so_what_answer", ""),
            required_changes=data.get("required_changes", []),
            optional_enhancements=data.get("optional_enhancements", []),
            has_clear_stakes=bools.get("has_clear_stakes", False),
            has_emotional_hook=bools.get("has_emotional_hook", False),
            has_universal_theme=bools.get("has_universal_theme", False),
            has_fresh_angle=bools.get("has_fresh_angle", False),
            protagonist_is_compelling=bools.get("protagonist_is_compelling", False),
            conflict_is_meaningful=bools.get("conflict_is_meaningful", False),
        )
    
    # ==================== Character Evaluation ====================
    
    async def critique_character(
        self,
        character_data: dict,
        story_context: str,
        role: str,
    ) -> CharacterCritique:
        """
        Evaluate a character for depth, authenticity, and story potential.
        """
        prompt = f"""Critically evaluate this character for depth, authenticity, and story potential.

## Character Profile

**Name:** {character_data.get('name', 'Unknown')}
**Role:** {role}

**Personality:** {character_data.get('personality_summary', '')}
**Traits:** {', '.join(character_data.get('personality_traits', []))}

**Motivation:** {character_data.get('motivation', '')}
**Internal Conflict:** {character_data.get('internal_conflict', '')}
**Wound/Trauma:** {character_data.get('wound', '')}

**Backstory:** {character_data.get('backstory', '')}

**Strengths:** {', '.join(character_data.get('strengths', []))}
**Weaknesses:** {', '.join(character_data.get('weaknesses', []))}

## Story Context
{story_context}

## Evaluation Criteria

### 1. Psychological Authenticity (0.0-1.0)
- Does this feel like a real person with an interior life?
- Are the psychological pieces consistent and believable?
- Would a reader recognize this person's humanity?

### 2. Motivation & Drive (0.0-1.0)
- Is the core motivation clear and compelling?
- Does the motivation feel emotionally true?
- Is there enough drive to sustain a novel's worth of action?

### 3. Internal Conflict (0.0-1.0)
- Is there a meaningful war within this character?
- Does the internal conflict connect to external plot?
- Is there genuine tension in their choices?

### 4. Arc Potential (0.0-1.0)
- Is there room for meaningful transformation?
- Is the starting point distinct from potential ending?
- Will the character's journey feel earned?

### 5. Distinctiveness (0.0-1.0)
- Would you recognize this character's voice in dialogue?
- Are they more than their archetype/trope?
- Do they have memorable qualities?

### 6. Relatability Despite Flaws (0.0-1.0)
- Can readers empathize even when disagreeing?
- Are flaws human rather than alienating?
- Is there something to root for?

## Critical Questions

1. Would you want to spend 300 pages with this person?
2. What makes this character FEEL real (or not)?
3. What's missing that would make them compelling?
4. Is their wound/motivation too cliché?

Respond in JSON format."""

        response = await self.generate_structured(
            prompt=prompt,
            schema={
                "scores": {
                    "psychological_authenticity": "float",
                    "motivation_drive": "float",
                    "internal_conflict": "float",
                    "arc_potential": "float",
                    "distinctiveness": "float",
                    "relatability": "float",
                },
                "boolean_checks": {
                    "has_clear_motivation": "boolean",
                    "has_internal_conflict": "boolean",
                    "arc_is_transformative": "boolean",
                    "feels_like_real_person": "boolean",
                    "distinct_voice": "boolean",
                    "relatable_despite_flaws": "boolean",
                },
                "what_makes_them_real": "string",
                "what_is_missing": "string",
                "core_strengths": ["string"],
                "critical_weaknesses": ["string"],
                "required_changes": ["string"],
                "optional_enhancements": ["string"],
            }
        )
        
        if not response.success or not response.structured_data:
            return CharacterCritique(
                grade=QualityGrade.WEAK,
                overall_score=0.4,
                passes_quality_gate=False,
            )
        
        data = response.structured_data
        scores = data.get("scores", {})
        bools = data.get("boolean_checks", {})
        
        score_values = list(scores.values())
        overall = sum(score_values) / len(score_values) if score_values else 0.5
        
        if overall >= 0.9:
            grade = QualityGrade.EXCEPTIONAL
        elif overall >= 0.75:
            grade = QualityGrade.STRONG
        elif overall >= 0.6:
            grade = QualityGrade.ADEQUATE
        elif overall >= 0.4:
            grade = QualityGrade.WEAK
        else:
            grade = QualityGrade.FAILING
        
        return CharacterCritique(
            grade=grade,
            overall_score=overall,
            passes_quality_gate=overall >= self.minimum_character_score,
            emotional_resonance=scores.get("relatability", 0.5),
            thematic_depth=scores.get("arc_potential", 0.5),
            authenticity=scores.get("psychological_authenticity", 0.5),
            originality=scores.get("distinctiveness", 0.5),
            clarity=scores.get("motivation_drive", 0.5),
            engagement_potential=scores.get("internal_conflict", 0.5),
            core_strengths=data.get("core_strengths", []),
            critical_weaknesses=data.get("critical_weaknesses", []),
            required_changes=data.get("required_changes", []),
            optional_enhancements=data.get("optional_enhancements", []),
            reader_investment_analysis=data.get("what_makes_them_real", ""),
            has_clear_motivation=bools.get("has_clear_motivation", False),
            has_internal_conflict=bools.get("has_internal_conflict", False),
            arc_is_transformative=bools.get("arc_is_transformative", False),
            feels_like_real_person=bools.get("feels_like_real_person", False),
            distinct_voice=bools.get("distinct_voice", False),
            relatable_despite_flaws=bools.get("relatable_despite_flaws", False),
        )
    
    # ==================== Outline Evaluation ====================
    
    async def critique_outline(
        self,
        outline_data: dict,
        characters: list[dict],
        themes: list[str],
        story_premise: str,
    ) -> OutlineCritique:
        """
        Evaluate a book outline for structural soundness and emotional arc.
        """
        prompt = f"""Critically evaluate this story outline for quality and reader impact.

## Story Premise
{story_premise}

## Intended Themes
{', '.join(str(t) for t in themes)}

## Book Outline

**Title:** {outline_data.get('title', 'Untitled')}
**One-Sentence:** {outline_data.get('one_sentence', '')}
**One-Paragraph:** {outline_data.get('one_paragraph', '')}

**Three-Act Structure:**
- Act One: {outline_data.get('act_one', '')}
- Act Two: {outline_data.get('act_two', '')}
- Act Three: {outline_data.get('act_three', '')}

**Major Plot Points:**
- Inciting Incident: {outline_data.get('inciting_incident', '')}
- First Plot Point: {outline_data.get('first_plot_point', '')}
- Midpoint: {outline_data.get('midpoint', '')}
- Second Plot Point: {outline_data.get('second_plot_point', '')}
- Climax: {outline_data.get('climax', '')}
- Resolution: {outline_data.get('resolution', '')}

**Chapters:** {len(outline_data.get('chapters', []))} chapters planned

## Key Characters
{json.dumps([{{'name': c.get('name'), 'role': c.get('role')}} for c in characters[:5]], indent=2)}

## Evaluation Criteria

### 1. Structural Integrity (0.0-1.0)
- Does the three-act structure work?
- Are plot points placed effectively?
- Does the pacing make sense across the arc?

### 2. Emotional Journey (0.0-1.0)
- Is there a clear emotional arc for the reader?
- Do emotional beats land in the right places?
- Is there variety in emotional texture?

### 3. Theme Integration (0.0-1.0)
- Are themes explored through action, not exposition?
- Does the structure serve the thematic argument?
- Is the theme's "answer" earned by the climax?

### 4. Character Arc Alignment (0.0-1.0)
- Do character arcs align with plot structure?
- Is transformation reflected in the external story?
- Are character moments given proper weight?

### 5. Stakes Escalation (0.0-1.0)
- Do stakes genuinely escalate?
- Is there adequate tension throughout?
- Does the climax feel like the culmination?

### 6. Ending Satisfaction (0.0-1.0)
- Is the ending earned by what came before?
- Are thematic and character arcs resolved?
- Will readers feel satisfied?

## Critical Questions

1. Read chapter by chapter - where does interest flag?
2. Where might readers put the book down?
3. What's the emotional high point? Is it positioned correctly?
4. Does the ending deliver on the premise's promise?

Respond in JSON format."""

        response = await self.generate_structured(
            prompt=prompt,
            schema={
                "scores": {
                    "structural_integrity": "float",
                    "emotional_journey": "float",
                    "theme_integration": "float",
                    "character_arc_alignment": "float",
                    "stakes_escalation": "float",
                    "ending_satisfaction": "float",
                },
                "boolean_checks": {
                    "structure_is_sound": "boolean",
                    "pacing_is_effective": "boolean",
                    "emotional_beats_land": "boolean",
                    "themes_are_developed": "boolean",
                    "subplots_enhance_main": "boolean",
                    "ending_is_earned": "boolean",
                },
                "weak_points": ["string"],
                "where_interest_flags": ["string"],
                "emotional_high_point_analysis": "string",
                "core_strengths": ["string"],
                "critical_weaknesses": ["string"],
                "required_changes": ["string"],
                "chapter_specific_concerns": [{"chapter": "integer", "concern": "string"}],
            }
        )
        
        if not response.success or not response.structured_data:
            return OutlineCritique(
                grade=QualityGrade.WEAK,
                overall_score=0.4,
                passes_quality_gate=False,
            )
        
        data = response.structured_data
        scores = data.get("scores", {})
        bools = data.get("boolean_checks", {})
        
        score_values = list(scores.values())
        overall = sum(score_values) / len(score_values) if score_values else 0.5
        
        if overall >= 0.9:
            grade = QualityGrade.EXCEPTIONAL
        elif overall >= 0.75:
            grade = QualityGrade.STRONG
        elif overall >= 0.6:
            grade = QualityGrade.ADEQUATE
        elif overall >= 0.4:
            grade = QualityGrade.WEAK
        else:
            grade = QualityGrade.FAILING
        
        return OutlineCritique(
            grade=grade,
            overall_score=overall,
            passes_quality_gate=overall >= self.minimum_outline_score,
            emotional_resonance=scores.get("emotional_journey", 0.5),
            thematic_depth=scores.get("theme_integration", 0.5),
            authenticity=scores.get("character_arc_alignment", 0.5),
            originality=scores.get("stakes_escalation", 0.5),
            clarity=scores.get("structural_integrity", 0.5),
            engagement_potential=scores.get("ending_satisfaction", 0.5),
            core_strengths=data.get("core_strengths", []),
            critical_weaknesses=data.get("critical_weaknesses", []) + data.get("weak_points", []),
            logic_problems=data.get("where_interest_flags", []),
            required_changes=data.get("required_changes", []),
            reader_investment_analysis=data.get("emotional_high_point_analysis", ""),
            structure_is_sound=bools.get("structure_is_sound", False),
            pacing_is_effective=bools.get("pacing_is_effective", False),
            emotional_beats_land=bools.get("emotional_beats_land", False),
            themes_are_developed=bools.get("themes_are_developed", False),
            subplots_enhance_main=bools.get("subplots_enhance_main", False),
            ending_is_earned=bools.get("ending_is_earned", False),
        )
    
    # ==================== Chapter Plan Evaluation ====================
    
    async def critique_chapter_plan(
        self,
        chapter_outline: dict,
        chapter_number: int,
        book_context: str,
        previous_chapter_summary: str,
        next_chapter_preview: str,
    ) -> CritiqueResult:
        """
        Evaluate a chapter outline BEFORE it's written.
        
        Catches issues at the planning stage, not after 3000 words are written.
        """
        prompt = f"""Evaluate this chapter plan BEFORE it's written.

## Chapter {chapter_number}: {chapter_outline.get('title', 'Untitled')}

**Summary:** {chapter_outline.get('summary', '')}

**Key Events:**
{chr(10).join(f'- {e}' for e in chapter_outline.get('events', []))}

**POV Character:** {chapter_outline.get('pov_character', 'Unknown')}
**Pacing:** {chapter_outline.get('pacing', 'medium')}
**Emotional Arc:** {chapter_outline.get('emotional_arc', '')}

## Context

**Book Context:** {book_context}

**Previous Chapter:** {previous_chapter_summary or 'First chapter'}

**Next Chapter Preview:** {next_chapter_preview or 'To be determined'}

## Pre-Writing Quality Check

### 1. Chapter Purpose (0.0-1.0)
- Is there a clear reason this chapter exists?
- Does it advance plot, character, or theme?
- Could this be cut or combined?

### 2. Emotional Beat (0.0-1.0)
- Is there a clear emotional journey within the chapter?
- Does the emotional beat fit the larger arc?
- Will readers feel something?

### 3. Scene Potential (0.0-1.0)
- Are the planned events inherently dramatic?
- Is there conflict (internal or external)?
- Will scenes be engaging to write and read?

### 4. Character Opportunity (0.0-1.0)
- Does this chapter reveal character?
- Is there meaningful choice or growth potential?
- Will the POV character's interiority be engaging?

### 5. Flow & Connection (0.0-1.0)
- Does this connect smoothly from previous chapter?
- Does it set up the next chapter?
- Is the pacing appropriate for this story moment?

### 6. Thematic Contribution (0.0-1.0)
- Does this chapter touch on the story's themes?
- Is theme shown through action, not told?

## Red Flags to Identify
- Chapter seems like filler or setup only
- No real conflict or tension planned
- Events happen TO characters rather than FROM character choices
- Emotional flatness
- Disconnection from larger story

Respond in JSON format."""

        response = await self.generate_structured(
            prompt=prompt,
            schema={
                "scores": {
                    "chapter_purpose": "float",
                    "emotional_beat": "float",
                    "scene_potential": "float",
                    "character_opportunity": "float",
                    "flow_connection": "float",
                    "thematic_contribution": "float",
                },
                "should_proceed": "boolean",
                "red_flags": ["string"],
                "core_strengths": ["string"],
                "required_changes": ["string"],
                "writing_guidance": ["string"],
                "overall_assessment": "string",
            }
        )
        
        if not response.success or not response.structured_data:
            return CritiqueResult(
                grade=QualityGrade.WEAK,
                overall_score=0.4,
                passes_quality_gate=False,
            )
        
        data = response.structured_data
        scores = data.get("scores", {})
        
        score_values = list(scores.values())
        overall = sum(score_values) / len(score_values) if score_values else 0.5
        
        if overall >= 0.9:
            grade = QualityGrade.EXCEPTIONAL
        elif overall >= 0.75:
            grade = QualityGrade.STRONG
        elif overall >= 0.6:
            grade = QualityGrade.ADEQUATE
        elif overall >= 0.4:
            grade = QualityGrade.WEAK
        else:
            grade = QualityGrade.FAILING
        
        return CritiqueResult(
            grade=grade,
            overall_score=overall,
            passes_quality_gate=data.get("should_proceed", False) and overall >= self.minimum_chapter_plan_score,
            emotional_resonance=scores.get("emotional_beat", 0.5),
            thematic_depth=scores.get("thematic_contribution", 0.5),
            authenticity=scores.get("character_opportunity", 0.5),
            originality=scores.get("scene_potential", 0.5),
            clarity=scores.get("chapter_purpose", 0.5),
            engagement_potential=scores.get("flow_connection", 0.5),
            core_strengths=data.get("core_strengths", []),
            critical_weaknesses=data.get("red_flags", []),
            required_changes=data.get("required_changes", []),
            improvement_suggestions=data.get("writing_guidance", []),
            reader_investment_analysis=data.get("overall_assessment", ""),
        )
    
    # ==================== World Building Evaluation ====================
    
    async def critique_world(
        self,
        world_data: dict,
        story_premise: str,
        themes: list[str],
    ) -> CritiqueResult:
        """
        Evaluate world-building for story service, not just completeness.
        """
        prompt = f"""Evaluate this world-building for how well it serves the story.

World-building should enhance theme, enable conflict, and create atmosphere -
not just exist as lore for lore's sake.

## World Overview

**Name:** {world_data.get('name', 'Unknown')}
**Description:** {world_data.get('description', '')}
**Technology Level:** {world_data.get('technology_level', '')}

**Locations:** {len(world_data.get('locations', []))} defined
**Factions:** {len(world_data.get('factions', []))} defined
**Systems (magic/tech):** {len(world_data.get('systems', []))} defined

## Story Context

**Premise:** {story_premise}
**Themes:** {', '.join(str(t) for t in themes)}

## Evaluation Criteria

### 1. Story Service (0.0-1.0)
- Does the world enable and enhance the central conflict?
- Are locations meaningful to character and plot?
- Does world-building serve theme?

### 2. Atmosphere & Immersion (0.0-1.0)
- Is there a distinct sense of place?
- Can readers visualize and feel this world?
- Is there sensory specificity?

### 3. Internal Consistency (0.0-1.0)
- Do the pieces fit together logically?
- Are there contradictions or gaps?
- Would the world actually work?

### 4. Thematic Resonance (0.0-1.0)
- Does the world reflect or contrast the themes?
- Is the setting saying something about the story's meaning?

### 5. Conflict Potential (0.0-1.0)
- Does the world create natural conflicts?
- Are there tensions built into the setting?
- Does the world make the story harder for characters?

### 6. Originality vs. Accessibility (0.0-1.0)
- Is there enough familiar to ground readers?
- Is there enough unique to intrigue?
- Does it feel fresh while being understandable?

Respond in JSON format."""

        response = await self.generate_structured(
            prompt=prompt,
            schema={
                "scores": {
                    "story_service": "float",
                    "atmosphere_immersion": "float",
                    "internal_consistency": "float",
                    "thematic_resonance": "float",
                    "conflict_potential": "float",
                    "originality_accessibility": "float",
                },
                "what_works": ["string"],
                "what_needs_work": ["string"],
                "gaps_to_fill": ["string"],
                "over_development": ["string"],
                "required_changes": ["string"],
            }
        )
        
        if not response.success or not response.structured_data:
            return CritiqueResult(
                grade=QualityGrade.ADEQUATE,
                overall_score=0.5,
                passes_quality_gate=True,  # World is less critical than other elements
            )
        
        data = response.structured_data
        scores = data.get("scores", {})
        
        score_values = list(scores.values())
        overall = sum(score_values) / len(score_values) if score_values else 0.5
        
        if overall >= 0.9:
            grade = QualityGrade.EXCEPTIONAL
        elif overall >= 0.75:
            grade = QualityGrade.STRONG
        elif overall >= 0.6:
            grade = QualityGrade.ADEQUATE
        elif overall >= 0.4:
            grade = QualityGrade.WEAK
        else:
            grade = QualityGrade.FAILING
        
        return CritiqueResult(
            grade=grade,
            overall_score=overall,
            passes_quality_gate=overall >= 0.5,  # Lower bar for world
            emotional_resonance=scores.get("atmosphere_immersion", 0.5),
            thematic_depth=scores.get("thematic_resonance", 0.5),
            authenticity=scores.get("internal_consistency", 0.5),
            originality=scores.get("originality_accessibility", 0.5),
            clarity=scores.get("story_service", 0.5),
            engagement_potential=scores.get("conflict_potential", 0.5),
            core_strengths=data.get("what_works", []),
            critical_weaknesses=data.get("what_needs_work", []),
            logic_problems=data.get("gaps_to_fill", []),
            required_changes=data.get("required_changes", []),
            optional_enhancements=data.get("over_development", []),  # Areas to simplify
        )
    
    # ==================== Improvement Suggestions ====================
    
    async def suggest_improvements(
        self,
        element_type: str,
        element_data: dict,
        critique: CritiqueResult,
    ) -> AgentResponse:
        """
        Given a critique, suggest specific improvements.
        
        This is the "fix it" agent - turning criticism into action.
        """
        prompt = f"""Based on this critique, provide specific improvement suggestions.

## Element Type: {element_type}

## Current State
{json.dumps(element_data, indent=2, default=str)[:3000]}

## Critique Summary

**Grade:** {critique.grade.value}
**Overall Score:** {critique.overall_score:.2f}
**Passes Quality Gate:** {critique.passes_quality_gate}

**Critical Weaknesses:**
{chr(10).join(f'- {w}' for w in critique.critical_weaknesses)}

**Required Changes:**
{chr(10).join(f'- {c}' for c in critique.required_changes)}

**Emotional Gaps:**
{chr(10).join(f'- {g}' for g in critique.emotional_gaps)}

**Reader Investment Analysis:** {critique.reader_investment_analysis}

## Your Task

Provide SPECIFIC, ACTIONABLE improvements that address the weaknesses.

For each weakness, provide:
1. What specifically to change
2. Why this change addresses the weakness
3. Example of how it might look after the change

Focus especially on:
- Strengthening emotional resonance
- Deepening thematic exploration
- Making characters more authentic
- Increasing reader investment

Don't just say "make it better" - say exactly HOW.

Respond in JSON format."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "improvements": [
                    {
                        "weakness_addressed": "string",
                        "specific_change": "string",
                        "rationale": "string",
                        "example": "string",
                    }
                ],
                "emotional_strengthening": ["string"],
                "thematic_deepening": ["string"],
                "character_authenticity_fixes": ["string"],
                "priority_order": ["string"],
                "estimated_impact": "string",
            }
        )

