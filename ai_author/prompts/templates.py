"""
Prompt templates and library for AI Author.

Provides reusable prompt templates and a library of common prompts
that can be customized for different story types and styles.
"""

from typing import Optional, Any
from pydantic import BaseModel, Field


class PromptTemplate(BaseModel):
    """A reusable prompt template with variable substitution."""
    
    name: str
    description: str = ""
    template: str
    variables: list[str] = Field(default_factory=list)
    
    def render(self, **kwargs) -> str:
        """Render the template with provided variables."""
        result = self.template
        for var in self.variables:
            if var in kwargs:
                result = result.replace(f"{{{var}}}", str(kwargs[var]))
        return result


class PromptLibrary:
    """Library of prompt templates for different purposes."""
    
    def __init__(self):
        self._templates: dict[str, PromptTemplate] = {}
        self._load_default_templates()
    
    def _load_default_templates(self):
        """Load the default prompt templates."""
        
        # Planning templates
        self.add_template(PromptTemplate(
            name="expand_premise",
            description="Expand an initial story idea",
            template="""Using the Snowflake Method, expand this story idea:

**Initial Idea:** {initial_idea}
**Genre:** {genre}
**Tone:** {tone}

Provide expansions following the Snowflake Method:
1. One-sentence summary (25 words max)
2. One-paragraph expansion (100-150 words)
3. Main character summaries (3-5 characters)
4. Central conflict
5. Major themes""",
            variables=["initial_idea", "genre", "tone"]
        ))
        
        self.add_template(PromptTemplate(
            name="world_building",
            description="Create world-building elements",
            template="""Create detailed world-building for this story:

**Premise:** {premise}
**Genre:** {genre}
**World Type:** {world_type}

Develop:
1. World Overview (name, description, technology/magic level)
2. Geography (3-5 key locations)
3. Power Systems (if applicable)
4. Major Factions (2-4)
5. Key Historical Events (3-5)
6. Cultural Elements""",
            variables=["premise", "genre", "world_type"]
        ))
        
        self.add_template(PromptTemplate(
            name="character_profile",
            description="Create a detailed character profile",
            template="""Create a comprehensive character profile:

**Character Concept:** {concept}
**Role:** {role}
**Story Context:** {context}

Include:
1. Identity (name, age, description)
2. Personality (traits, strengths, weaknesses)
3. Psychology (motivation, conflict, wound)
4. Background (history, secrets, skills)
5. Voice (speech patterns, mannerisms)
6. Character Arc (beginning → end)
7. Relationships""",
            variables=["concept", "role", "context"]
        ))
        
        # Writing templates
        self.add_template(PromptTemplate(
            name="chapter_writing",
            description="Write a chapter from outline",
            template="""Write Chapter {chapter_number} of the novel.

## Chapter Outline
**Title:** {title}
**Summary:** {summary}
**Key Events:**
{events}

**POV Character:** {pov_character}
**Pacing:** {pacing}

## Story Context
{context}

## Previous Chapter Ending
{previous_ending}

## Instructions
Write approximately {target_words} words.
Start with a compelling hook.
Follow the outlined events with vivid details.
Include meaningful dialogue.
End with a hook for the next chapter.""",
            variables=["chapter_number", "title", "summary", "events", 
                      "pov_character", "pacing", "context", "previous_ending", "target_words"]
        ))
        
        self.add_template(PromptTemplate(
            name="scene_writing",
            description="Write a single scene",
            template="""Write Scene {scene_number} of the current chapter.

## Scene Details
**Location:** {location}
**POV Character:** {pov_character}
**Goal:** {goal}
**Conflict:** {conflict}
**Outcome:** {outcome}

## Characters Present
{characters}

## Atmosphere
{atmosphere}

## Instructions
Write approximately {target_words} words.
Focus on sensory experience.
Include natural dialogue.
Build to the scene's outcome.""",
            variables=["scene_number", "location", "pov_character", "goal", 
                      "conflict", "outcome", "characters", "atmosphere", "target_words"]
        ))
        
        # Evaluation templates
        self.add_template(PromptTemplate(
            name="chapter_evaluation",
            description="Evaluate a chapter comprehensively",
            template="""Evaluate this chapter comprehensively.

## Chapter Content
{content}

## Chapter Outline (What was planned)
{outline}

## Previous Chapter Summary
{previous_summary}

## Canon Facts (Must be respected)
{canon_facts}

## Evaluation Criteria
Score each (0.0-1.0):
1. Plot Coherence
2. Character Consistency
3. Pacing
4. Prose Quality
5. Dialogue Quality
6. World Consistency
7. Emotional Impact

Identify issues with severity and suggestions.
Note strengths and what's working well.""",
            variables=["content", "outline", "previous_summary", "canon_facts"]
        ))
        
        self.add_template(PromptTemplate(
            name="consistency_check",
            description="Check content against canon",
            template="""Check this content for consistency.

## Content to Check
{content}

## Established Canon Facts
{canon_facts}

## Current Character States
{character_states}

## Timeline of Events
{timeline}

Check for:
1. Factual contradictions
2. Timeline issues
3. Character knowledge violations
4. World rule violations

List each inconsistency with severity.""",
            variables=["content", "canon_facts", "character_states", "timeline"]
        ))
        
        # Editing templates
        self.add_template(PromptTemplate(
            name="targeted_revision",
            description="Make targeted fixes to content",
            template="""Revise this content by addressing specific issues.

## Original Content
{content}

## Issues to Fix
{issues}

## General Suggestions
{suggestions}

## Instructions
1. Fix each listed issue
2. Be surgical - don't rewrite working sections
3. Maintain voice and style
4. Ensure fixes don't create new problems""",
            variables=["content", "issues", "suggestions"]
        ))
        
        self.add_template(PromptTemplate(
            name="full_rewrite",
            description="Completely rewrite a section",
            template="""Rewrite this content from scratch.

## Original Content (reference only)
{original}

## Major Issues
{issues}

## Outline to Follow
{outline}

## Story Context
{context}

## Elements to Preserve
{preserve}

## Instructions
Write a completely new version that:
1. Follows the outline properly
2. Addresses all major issues
3. Preserves identified strengths
4. Maintains story consistency""",
            variables=["original", "issues", "outline", "context", "preserve"]
        ))
        
        self.add_template(PromptTemplate(
            name="polish",
            description="Final polish pass for quality",
            template="""Polish this content to its best version.

## Content
{content}

## Focus Areas
{focus_areas}

## Instructions
Perform a final polish:
1. Tighten prose
2. Strengthen verbs
3. Enhance sensory details
4. Improve rhythm
5. Ensure emotional beats land
6. Check for repetition

This is enhancement, not rewriting.""",
            variables=["content", "focus_areas"]
        ))
    
    def add_template(self, template: PromptTemplate):
        """Add a template to the library."""
        self._templates[template.name] = template
    
    def get_template(self, name: str) -> Optional[PromptTemplate]:
        """Get a template by name."""
        return self._templates.get(name)
    
    def render(self, name: str, **kwargs) -> str:
        """Get and render a template in one call."""
        template = self.get_template(name)
        if not template:
            raise ValueError(f"Template not found: {name}")
        return template.render(**kwargs)
    
    def list_templates(self) -> list[dict]:
        """List all available templates."""
        return [
            {"name": t.name, "description": t.description, "variables": t.variables}
            for t in self._templates.values()
        ]


# Global library instance
_library: Optional[PromptLibrary] = None

def get_prompt_library() -> PromptLibrary:
    """Get or create the global prompt library."""
    global _library
    if _library is None:
        _library = PromptLibrary()
    return _library

