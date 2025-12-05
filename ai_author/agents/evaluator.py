"""
Evaluator Agent for quality assurance and consistency checking.

Reviews generated content for:
- Narrative quality (pacing, engagement, prose quality)
- Character consistency
- World/canon consistency
- Plot coherence
- Style adherence
"""

import json
from typing import Optional, Any
from pydantic import BaseModel, Field

from ai_author.agents.base_agent import BaseAgent, AgentResponse
from ai_author.core.config import Config
from ai_author.knowledge.memory import StoryMemory


class EvaluationResult(BaseModel):
    """Structured evaluation result."""
    
    # Overall scores (0.0 to 1.0)
    overall_score: float = 0.0
    quality_score: float = 0.0
    consistency_score: float = 0.0
    
    # Core narrative scores
    plot_coherence: float = 0.0
    character_consistency: float = 0.0
    pacing: float = 0.0
    prose_quality: float = 0.0
    dialogue_quality: float = 0.0
    world_consistency: float = 0.0
    
    # EMOTIONAL & THEMATIC DEPTH (Enhanced)
    emotional_impact: float = 0.0
    emotional_authenticity: float = 0.0  # Do emotions feel real, not manipulated?
    thematic_resonance: float = 0.0      # Does the chapter explore its themes?
    thematic_subtlety: float = 0.0       # Is theme shown, not told?
    reader_investment: float = 0.0        # Will readers care about what happens?
    character_interiority: float = 0.0    # Do we feel the character's inner life?
    universal_truth: float = 0.0          # Does it touch on real human experience?
    
    # Issues found
    issues: list[dict] = Field(default_factory=list)
    
    # Emotional-specific feedback
    emotional_flat_spots: list[str] = Field(default_factory=list)
    thematic_misses: list[str] = Field(default_factory=list)
    authenticity_concerns: list[str] = Field(default_factory=list)
    
    # Strengths identified
    strengths: list[str] = Field(default_factory=list)
    emotional_highlights: list[str] = Field(default_factory=list)
    
    # Specific suggestions
    suggestions: list[str] = Field(default_factory=list)
    emotional_enhancement_suggestions: list[str] = Field(default_factory=list)
    
    # The "would you keep reading?" test
    page_turner_score: float = 0.0
    dnf_risk_points: list[str] = Field(default_factory=list)  # "Did Not Finish" risk
    
    # Whether revision is needed
    needs_revision: bool = False
    revision_priority: str = "low"  # "low", "medium", "high", "critical"
    revision_focus: str = ""  # What to focus on in revision


class EvaluatorAgent(BaseAgent):
    """
    The Evaluator Agent responsible for quality assurance.
    
    Acts as an internal editor/critic, reviewing content for:
    - Narrative quality
    - Consistency with established facts
    - Adherence to outline
    - Style and tone consistency
    """
    
    def __init__(
        self, 
        config: Optional[Config] = None,
        memory: Optional[StoryMemory] = None,
    ):
        super().__init__(name="EvaluatorAgent", config=config)
        self.memory = memory
        
        # Use cheaper model for evaluation if configured
        if config and config.llm.use_cheaper_model_for_evaluation:
            self.model = config.llm.evaluation_model
    
    def get_system_prompt(self) -> str:
        return """You are an expert literary editor and story analyst with decades of experience in publishing. Your role is to critically evaluate narrative content for quality, consistency, and effectiveness.

**Your Evaluation Criteria:**

1. **Plot Coherence**
   - Do events follow logically?
   - Are cause-and-effect relationships clear?
   - Does the chapter advance the story appropriately?

2. **Character Consistency**
   - Do characters act according to their established traits?
   - Is dialogue consistent with character voice?
   - Are character decisions motivated and believable?

3. **Pacing**
   - Is the rhythm appropriate for the scene type?
   - Are there slow spots or rushed sections?
   - Does tension build and release effectively?

4. **Prose Quality**
   - Is the writing clear and engaging?
   - Is there unnecessary repetition?
   - Are descriptions vivid without being purple?

5. **World Consistency**
   - Are facts consistent with established canon?
   - Does the world feel real and internally consistent?
   - Are there anachronisms or contradictions?

6. **Emotional Impact**
   - Does the scene evoke intended emotions?
   - Are character emotions conveyed effectively?
   - Does the reader connect with the story?

**Evaluation Approach:**
- Be constructive but honest
- Provide specific examples from the text
- Offer actionable suggestions for improvement
- Acknowledge strengths as well as weaknesses
- Prioritize issues by severity"""

    async def evaluate_chapter(
        self,
        chapter_content: str,
        chapter_outline: dict,
        previous_chapter_summary: str,
        story_context: str,
        canon_facts: list[str],
        themes: list[str] = None,
    ) -> EvaluationResult:
        """
        Comprehensively evaluate a chapter with deep emotional and thematic analysis.
        
        Returns structured evaluation with scores and feedback.
        """
        themes = themes or []
        
        prompt = f"""Evaluate this chapter with rigorous attention to EMOTIONAL IMPACT and THEMATIC DEPTH.

A technically correct chapter that doesn't make readers FEEL something is still a failed chapter.
Stories that don't explore real human truths are forgettable.

## Chapter Content
{chapter_content[:15000]}

## Chapter Outline (What was planned)
{json.dumps(chapter_outline, indent=2, default=str)}

## Previous Chapter Summary
{previous_chapter_summary or 'First chapter'}

## Story Context & Themes
{story_context}

**Themes this story should explore:** {', '.join(themes) if themes else 'To be determined from context'}

## Canon Facts (Must be respected)
{chr(10).join(f'- {fact}' for fact in canon_facts[:20])}

## COMPREHENSIVE EVALUATION

### Part 1: Technical Quality (0.0-1.0 each)

1. **Plot Coherence** - Events logical? Outline followed?
2. **Character Consistency** - Actions match established personalities?
3. **Pacing** - Rhythm appropriate? No dead spots or rushes?
4. **Prose Quality** - Clear, engaging, well-crafted sentences?
5. **Dialogue Quality** - Natural? Character-appropriate? Has subtext?
6. **World Consistency** - All facts consistent with canon?

### Part 2: EMOTIONAL DEPTH (0.0-1.0 each) - CRITICAL

7. **Emotional Impact** - Does this chapter make readers FEEL something?
8. **Emotional Authenticity** - Are emotions earned, or manipulated/forced?
9. **Character Interiority** - Do we feel the POV character's inner life?
10. **Reader Investment** - Will readers care what happens next?

### Part 3: THEMATIC RESONANCE (0.0-1.0 each) - CRITICAL

11. **Thematic Resonance** - Does the chapter explore its themes?
12. **Thematic Subtlety** - Is theme SHOWN through action, not TOLD?
13. **Universal Truth** - Does it touch on real human experience?

### Part 4: Page-Turner Test

14. **Page Turner Score** (0.0-1.0) - Would you keep reading?

Identify:
- **DNF Risk Points** - Where might readers put the book down?
- **Emotional Flat Spots** - Where does feeling drain away?
- **Thematic Misses** - Where theme is absent or heavy-handed?
- **Authenticity Concerns** - Where does it feel fake or forced?

### Part 5: What's Working

- **Emotional Highlights** - Moments that genuinely land
- **Strengths** - What's working well

### Part 6: Specific Issues

For each issue:
- Category (technical/emotional/thematic/authenticity)
- Severity (low/medium/high/critical)
- Specific location/quote
- Suggested fix

### Part 7: Improvement Guidance

- **Emotional Enhancement Suggestions** - How to deepen feeling
- **General Suggestions** - Other improvements

Respond in JSON format."""

        response = await self.generate_structured(
            prompt=prompt,
            schema={
                "scores": {
                    "plot_coherence": "float",
                    "character_consistency": "float",
                    "pacing": "float",
                    "prose_quality": "float",
                    "dialogue_quality": "float",
                    "world_consistency": "float",
                    "emotional_impact": "float",
                    "emotional_authenticity": "float",
                    "character_interiority": "float",
                    "reader_investment": "float",
                    "thematic_resonance": "float",
                    "thematic_subtlety": "float",
                    "universal_truth": "float",
                    "page_turner": "float",
                },
                "dnf_risk_points": ["string"],
                "emotional_flat_spots": ["string"],
                "thematic_misses": ["string"],
                "authenticity_concerns": ["string"],
                "emotional_highlights": ["string"],
                "strengths": ["string"],
                "issues": [
                    {
                        "category": "string",
                        "severity": "string",
                        "description": "string",
                        "location": "string",
                        "suggestion": "string",
                    }
                ],
                "emotional_enhancement_suggestions": ["string"],
                "suggestions": ["string"],
                "overall_assessment": "string",
                "revision_focus": "string",
            }
        )
        
        if not response.success or not response.structured_data:
            return EvaluationResult(
                overall_score=0.5,
                needs_revision=True,
                issues=[{"category": "evaluation_error", "description": response.error or "Failed to evaluate"}]
            )
        
        data = response.structured_data
        scores = data.get("scores", {})
        
        # Calculate overall scores with HEAVY weight on emotional/thematic
        technical_scores = [
            scores.get("prose_quality", 0.5),
            scores.get("dialogue_quality", 0.5),
            scores.get("pacing", 0.5),
        ]
        consistency_scores = [
            scores.get("plot_coherence", 0.5),
            scores.get("character_consistency", 0.5),
            scores.get("world_consistency", 0.5),
        ]
        emotional_scores = [
            scores.get("emotional_impact", 0.5),
            scores.get("emotional_authenticity", 0.5),
            scores.get("character_interiority", 0.5),
            scores.get("reader_investment", 0.5),
        ]
        thematic_scores = [
            scores.get("thematic_resonance", 0.5),
            scores.get("thematic_subtlety", 0.5),
            scores.get("universal_truth", 0.5),
        ]
        
        technical_avg = sum(technical_scores) / len(technical_scores)
        consistency_avg = sum(consistency_scores) / len(consistency_scores)
        emotional_avg = sum(emotional_scores) / len(emotional_scores)
        thematic_avg = sum(thematic_scores) / len(thematic_scores)
        
        # Weight emotional and thematic MORE heavily (40% emotional, 25% thematic, 20% technical, 15% consistency)
        overall_score = (
            emotional_avg * 0.40 +
            thematic_avg * 0.25 +
            technical_avg * 0.20 +
            consistency_avg * 0.15
        )
        
        quality_score = (technical_avg + emotional_avg) / 2
        consistency_score = consistency_avg
        
        # Determine revision needs - emotional failures are CRITICAL
        issues = data.get("issues", [])
        critical_issues = [i for i in issues if i.get("severity") == "critical"]
        high_issues = [i for i in issues if i.get("severity") == "high"]
        emotional_failures = emotional_avg < 0.5
        thematic_failures = thematic_avg < 0.5
        
        if critical_issues or emotional_failures:
            revision_priority = "critical"
            needs_revision = True
            revision_focus = "emotional depth" if emotional_failures else "critical issues"
        elif high_issues or thematic_failures or overall_score < 0.6:
            revision_priority = "high"
            needs_revision = True
            revision_focus = "thematic resonance" if thematic_failures else "quality issues"
        elif overall_score < 0.7:
            revision_priority = "medium"
            needs_revision = True
            revision_focus = "general polish"
        else:
            revision_priority = "low"
            needs_revision = overall_score < 0.75
            revision_focus = "minor refinements"
        
        return EvaluationResult(
            overall_score=overall_score,
            quality_score=quality_score,
            consistency_score=consistency_score,
            # Technical
            plot_coherence=scores.get("plot_coherence", 0.5),
            character_consistency=scores.get("character_consistency", 0.5),
            pacing=scores.get("pacing", 0.5),
            prose_quality=scores.get("prose_quality", 0.5),
            dialogue_quality=scores.get("dialogue_quality", 0.5),
            world_consistency=scores.get("world_consistency", 0.5),
            # Emotional
            emotional_impact=scores.get("emotional_impact", 0.5),
            emotional_authenticity=scores.get("emotional_authenticity", 0.5),
            character_interiority=scores.get("character_interiority", 0.5),
            reader_investment=scores.get("reader_investment", 0.5),
            # Thematic
            thematic_resonance=scores.get("thematic_resonance", 0.5),
            thematic_subtlety=scores.get("thematic_subtlety", 0.5),
            universal_truth=scores.get("universal_truth", 0.5),
            # Page turner
            page_turner_score=scores.get("page_turner", 0.5),
            dnf_risk_points=data.get("dnf_risk_points", []),
            # Issues
            issues=issues,
            emotional_flat_spots=data.get("emotional_flat_spots", []),
            thematic_misses=data.get("thematic_misses", []),
            authenticity_concerns=data.get("authenticity_concerns", []),
            # Strengths
            strengths=data.get("strengths", []),
            emotional_highlights=data.get("emotional_highlights", []),
            # Suggestions
            suggestions=data.get("suggestions", []),
            emotional_enhancement_suggestions=data.get("emotional_enhancement_suggestions", []),
            # Revision
            needs_revision=needs_revision,
            revision_priority=revision_priority,
            revision_focus=data.get("revision_focus", revision_focus),
        )
    
    async def check_consistency(
        self,
        content: str,
        canon_facts: list[dict],
        character_states: list[dict],
        timeline_events: list[dict],
    ) -> AgentResponse:
        """
        Check content against established story canon.
        
        This is a focused consistency check, separate from quality evaluation.
        """
        prompt = f"""Check this content for consistency with established story facts.

## Content to Check
{content[:10000]}

## Established Canon Facts
{json.dumps(canon_facts[:30], indent=2, default=str)}

## Current Character States
{json.dumps(character_states[:20], indent=2, default=str)}

## Timeline of Events
{json.dumps(timeline_events[:20], indent=2, default=str)}

## Check For:

1. **Factual Contradictions**
   - Character descriptions matching established profiles
   - Location details matching established settings
   - Historical references matching established lore

2. **Timeline Issues**
   - Events occurring in correct order
   - Character knowledge matching what they should know at this point
   - No anachronisms

3. **Character Knowledge**
   - Characters only knowing what they've learned
   - No premature revelations
   - Consistent awareness of events

4. **World Rule Violations**
   - Magic/technology following established rules
   - Social norms matching established culture
   - Geography/distances making sense

List each inconsistency found with:
- The inconsistency
- What the canon says
- Where in the content the issue appears
- Severity (minor/moderate/major)

If no inconsistencies found, confirm the content is consistent.

Respond in JSON format."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "is_consistent": "boolean",
                "inconsistencies": [
                    {
                        "type": "string",
                        "description": "string",
                        "canon_says": "string",
                        "content_says": "string",
                        "location_in_text": "string",
                        "severity": "string",
                    }
                ],
                "warnings": ["string"],
            }
        )
    
    async def evaluate_dialogue(
        self,
        dialogue: str,
        characters: list[dict],
        scene_context: str,
    ) -> AgentResponse:
        """Evaluate dialogue for quality and character consistency."""
        char_info = "\n".join(
            f"**{c.get('name', 'Unknown')}**: {c.get('speech_patterns', 'Standard speech')}, "
            f"Traits: {', '.join(c.get('personality_traits', [])[:3])}"
            for c in characters
        )
        
        prompt = f"""Evaluate this dialogue for quality and character consistency.

## Dialogue
{dialogue}

## Characters Speaking
{char_info}

## Scene Context
{scene_context}

## Evaluate:

1. **Voice Distinction**
   - Can you tell who's speaking without tags?
   - Does each character sound unique?

2. **Character Authenticity**
   - Does dialogue match established speech patterns?
   - Are word choices appropriate for each character?

3. **Subtext and Tension**
   - Is there meaning beneath the surface?
   - Does dialogue create or maintain tension?

4. **Naturalness**
   - Does it sound like real speech?
   - Is exposition handled organically?

5. **Purpose**
   - Does dialogue advance plot or reveal character?
   - Is there unnecessary filler?

Score each aspect 0.0-1.0 and provide specific examples and suggestions.

Respond in JSON format."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "scores": {
                    "voice_distinction": "float",
                    "character_authenticity": "float",
                    "subtext_tension": "float",
                    "naturalness": "float",
                    "purpose": "float",
                },
                "issues": [
                    {
                        "character": "string",
                        "issue": "string",
                        "example": "string",
                        "suggestion": "string",
                    }
                ],
                "overall_score": "float",
                "summary": "string",
            }
        )
    
    async def evaluate_pacing(
        self,
        content: str,
        intended_pacing: str,
        scene_type: str,
    ) -> AgentResponse:
        """Evaluate the pacing of a passage."""
        prompt = f"""Evaluate the pacing of this content.

## Content
{content[:8000]}

## Intended Pacing
{intended_pacing}

## Scene Type
{scene_type}

## Analyze:

1. **Overall Rhythm**
   - How does the pace feel?
   - Does it match the intended pacing?

2. **Tension Curve**
   - How does tension build and release?
   - Are there effective peaks and valleys?

3. **Sentence/Paragraph Variety**
   - Is there good variation in length?
   - Does structure support the pacing?

4. **Problem Areas**
   - Sections that drag
   - Sections that rush
   - Transitions that jar

5. **Recommendations**
   - What to expand
   - What to cut
   - How to smooth rhythm

Respond in JSON format."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "current_pacing": "string",
                "matches_intended": "boolean",
                "tension_curve_summary": "string",
                "slow_spots": ["string"],
                "rushed_spots": ["string"],
                "recommendations": ["string"],
                "overall_pacing_score": "float",
            }
        )
    
    async def compare_to_outline(
        self,
        content: str,
        outline: dict,
    ) -> AgentResponse:
        """Check how well content follows its outline."""
        prompt = f"""Compare this content to its outline.

## Written Content
{content[:10000]}

## Outline
{json.dumps(outline, indent=2, default=str)}

## Check:

1. **Coverage**
   - Which outline points were covered?
   - Which were missed or skipped?
   - What was added that wasn't in outline?

2. **Execution**
   - Were key events handled as planned?
   - Were character moments included?
   - Was the intended emotional arc achieved?

3. **Deviations**
   - Where did the content deviate from outline?
   - Are deviations improvements or problems?

4. **Recommendations**
   - What needs to be added?
   - What should be changed?
   - Is the outline itself flawed?

Respond in JSON format."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "outline_points_covered": ["string"],
                "outline_points_missed": ["string"],
                "additions_not_in_outline": ["string"],
                "significant_deviations": [
                    {
                        "outline_said": "string",
                        "content_did": "string",
                        "is_improvement": "boolean",
                        "recommendation": "string",
                    }
                ],
                "coverage_score": "float",
                "recommendations": ["string"],
            }
        )
    
    async def quick_quality_check(
        self,
        content: str,
    ) -> AgentResponse:
        """Quick quality check for iteration loops."""
        prompt = f"""Quickly assess the quality of this content.

## Content
{content[:5000]}

Provide brief assessment of:
1. Overall quality (0.0-1.0)
2. Most significant issue (if any)
3. Best strength
4. Needs revision? (yes/no)

Be concise - this is for quick iteration decisions.

Respond in JSON format."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "quality_score": "float",
                "significant_issue": "string",
                "main_strength": "string",
                "needs_revision": "boolean",
            }
        )

