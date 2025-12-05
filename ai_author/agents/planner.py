"""
Story Planning Agent.

Handles all planning aspects of story creation including:
- Series-level planning
- World-building
- Character development
- Book and chapter outlining
- Using methodologies like Snowflake Method
"""

import json
from typing import Optional, Any
from pydantic import BaseModel, Field

from ai_author.agents.base_agent import BaseAgent, AgentResponse
from ai_author.core.config import Config
from ai_author.models.story import Story, Book
from ai_author.models.character import Character, CharacterRole, CharacterArc
from ai_author.models.world import World, Location, Faction, MagicSystem
from ai_author.models.outline import (
    SeriesOutline, BookOutline, ChapterOutline, 
    PlotPoint, PlotPointType, Subplot
)


class PlannerAgent(BaseAgent):
    """
    The Planning Agent responsible for story architecture.
    
    Implements various planning methodologies:
    - Snowflake Method (expand from sentence to full outline)
    - Save the Cat beat sheet
    - Three/Five act structure
    """
    
    def __init__(self, config: Optional[Config] = None):
        super().__init__(name="PlannerAgent", config=config)
    
    def get_system_prompt(self) -> str:
        return """You are an expert story architect and world-builder with decades of experience crafting bestselling novel series. You have mastered multiple storytelling methodologies including:

- The Snowflake Method (expanding from one sentence to full outlines)
- Save the Cat beat sheet structure
- Three and Five act structures
- The Hero's Journey
- Character arc development

Your role is to create comprehensive, detailed plans for novels and series. You excel at:

1. **World-Building**: Creating rich, consistent fictional universes with deep lore, geography, cultures, and systems (magic, technology, etc.)

2. **Character Development**: Crafting complex, multi-dimensional characters with clear motivations, internal conflicts, and meaningful arcs

3. **Plot Architecture**: Designing intricate plots with proper pacing, subplots, foreshadowing, and satisfying resolutions

4. **Series Planning**: Managing overarching narratives across multiple books while ensuring each book works as a satisfying story

When planning, you:
- Consider reader experience and emotional impact
- Plant seeds for future payoffs
- Ensure internal consistency and logic
- Balance action, character development, and world-building
- Create compelling conflicts at multiple levels

Always be specific and detailed in your planning. Avoid vague generalities. Each element you create should be actionable for the writer."""

    async def expand_premise(
        self,
        initial_idea: str,
        genre: str = "fantasy",
        tone: str = "epic",
    ) -> AgentResponse:
        """
        Expand an initial idea using the Snowflake Method.
        
        Step 1: One-sentence summary
        Step 2: One-paragraph expansion
        Step 3: Character summaries
        """
        prompt = f"""Using the Snowflake Method, expand this story idea:

**Initial Idea:** {initial_idea}
**Genre:** {genre}
**Tone:** {tone}

Provide the following expansions:

1. **One-Sentence Summary** (25 words max): Capture the entire story's core in one compelling sentence.

2. **One-Paragraph Expansion** (100-150 words): Expand the sentence into a paragraph covering:
   - Setup and initial situation
   - First major turn/disaster
   - Middle complications
   - Second major turn
   - Climax and resolution

3. **Main Characters** (3-5 characters): For each provide:
   - Name and role (protagonist, antagonist, etc.)
   - One-sentence description
   - Their goal and motivation
   - Their internal conflict
   - Their arc (how they change)

4. **Central Conflict**: What is the core struggle of the story?

5. **Major Themes**: What ideas does this story explore?

Format your response as structured JSON."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "one_sentence": "string",
                "one_paragraph": "string",
                "characters": [
                    {
                        "name": "string",
                        "role": "string",
                        "description": "string",
                        "goal": "string",
                        "motivation": "string",
                        "internal_conflict": "string",
                        "arc": "string",
                    }
                ],
                "central_conflict": "string",
                "themes": ["string"],
            }
        )
    
    async def create_world(
        self,
        story_premise: str,
        genre: str = "fantasy",
        world_type: str = "secondary world",
    ) -> AgentResponse:
        """Create comprehensive world-building for the story."""
        prompt = f"""Create detailed world-building for this story:

**Premise:** {story_premise}
**Genre:** {genre}
**World Type:** {world_type}

Develop the following aspects:

1. **World Overview**
   - Name and nature of the world
   - Technology/magic level
   - Time period equivalent
   - Overall aesthetic and atmosphere

2. **Geography** (3-5 key locations)
   - Name and type (city, region, etc.)
   - Physical description
   - Cultural significance
   - Atmosphere/mood
   - Notable features

3. **Power Systems** (if applicable)
   - Magic/technology system name
   - How it works (rules)
   - Costs and limitations
   - Who can use it
   - Social implications

4. **Major Factions** (2-4 factions)
   - Name and type
   - Goals and methods
   - Power level
   - Key beliefs

5. **History** (3-5 key events)
   - Major historical events that shaped the current world
   - How they're remembered today

6. **Culture**
   - Common beliefs and values
   - Social structures
   - Languages/communication
   - Religion/spirituality

Respond with detailed, specific information in JSON format."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "world_name": "string",
                "description": "string",
                "technology_level": "string",
                "time_period": "string",
                "aesthetic": "string",
                "locations": [
                    {
                        "name": "string",
                        "type": "string",
                        "description": "string",
                        "atmosphere": "string",
                        "notable_features": ["string"],
                    }
                ],
                "magic_systems": [
                    {
                        "name": "string",
                        "description": "string",
                        "rules": ["string"],
                        "costs": ["string"],
                        "limitations": ["string"],
                    }
                ],
                "factions": [
                    {
                        "name": "string",
                        "type": "string",
                        "goals": "string",
                        "beliefs": ["string"],
                    }
                ],
                "historical_events": [
                    {
                        "name": "string",
                        "description": "string",
                        "consequences": ["string"],
                    }
                ],
                "culture": {
                    "values": ["string"],
                    "social_structure": "string",
                    "religions": ["string"],
                }
            }
        )
    
    async def develop_character(
        self,
        character_concept: str,
        role: str,
        story_context: str,
    ) -> AgentResponse:
        """Create a detailed character profile."""
        prompt = f"""Create a comprehensive character profile:

**Character Concept:** {character_concept}
**Role in Story:** {role}
**Story Context:** {story_context}

Develop this character with the following details:

1. **Identity**
   - Full name and any aliases/titles
   - Age and physical description
   - Occupation/position

2. **Personality**
   - Core personality traits (5-7)
   - Strengths and weaknesses
   - Values and beliefs
   - Fears and desires

3. **Psychology**
   - Primary motivation (what drives them?)
   - Internal conflict (the war within)
   - Emotional wound (past trauma)
   - The Lie they believe (false belief)
   - The Truth they need (what they must learn)

4. **Background**
   - Childhood and upbringing
   - Key formative experiences
   - Secrets they keep
   - Skills and abilities

5. **Voice and Mannerisms**
   - How they speak (vocabulary, patterns)
   - Physical mannerisms and habits
   - Signature expressions or catchphrases

6. **Character Arc**
   - Starting state (who they are at the beginning)
   - Transformation catalyst (what forces change)
   - Ending state (who they become)
   - Key moments of change

7. **Relationships**
   - Most important relationships
   - Dynamics and tensions
   - What they offer others vs. what they need

Respond in JSON format with rich, specific details."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "name": "string",
                "full_name": "string",
                "aliases": ["string"],
                "age": "integer",
                "physical_description": "string",
                "occupation": "string",
                "personality_traits": ["string"],
                "strengths": ["string"],
                "weaknesses": ["string"],
                "values": ["string"],
                "fears": ["string"],
                "desires": ["string"],
                "motivation": "string",
                "internal_conflict": "string",
                "wound": "string",
                "lie_believed": "string",
                "truth_needed": "string",
                "backstory": "string",
                "secrets": ["string"],
                "skills": ["string"],
                "speech_patterns": "string",
                "mannerisms": ["string"],
                "arc": {
                    "starting_state": "string",
                    "transformation_catalyst": "string",
                    "ending_state": "string",
                    "key_moments": ["string"],
                }
            }
        )
    
    async def outline_book(
        self,
        book_number: int,
        series_context: str,
        book_premise: str,
        characters: list[str],
        target_chapters: int = 25,
    ) -> AgentResponse:
        """Create a detailed book outline."""
        prompt = f"""Create a detailed outline for Book {book_number}:

**Series Context:** {series_context}
**This Book's Premise:** {book_premise}
**Main Characters:** {', '.join(characters)}
**Target Chapters:** {target_chapters}

Create a comprehensive outline including:

1. **Book Summary**
   - One-sentence summary
   - One-paragraph summary
   - Central theme

2. **Three-Act Structure**
   - Act One (Setup): Key events and goals
   - Act Two (Confrontation): Key events and midpoint
   - Act Three (Resolution): Climax and resolution

3. **Major Plot Points**
   - Inciting Incident
   - First Plot Point
   - Midpoint
   - Second Plot Point
   - Climax
   - Resolution

4. **Subplots** (2-4 subplots)
   - Name and type
   - Characters involved
   - Arc summary

5. **Chapter Outline** ({target_chapters} chapters)
   For each chapter provide:
   - Chapter number and title
   - One-sentence summary
   - Key events (2-3 bullets)
   - POV character
   - Emotional arc (how reader should feel)
   - Pacing (slow/medium/fast)

Respond in JSON format."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "title": "string",
                "one_sentence": "string",
                "one_paragraph": "string",
                "theme": "string",
                "act_one": "string",
                "act_two": "string",
                "act_three": "string",
                "inciting_incident": "string",
                "first_plot_point": "string",
                "midpoint": "string",
                "second_plot_point": "string",
                "climax": "string",
                "resolution": "string",
                "subplots": [
                    {
                        "name": "string",
                        "type": "string",
                        "characters": ["string"],
                        "arc": "string",
                    }
                ],
                "chapters": [
                    {
                        "number": "integer",
                        "title": "string",
                        "summary": "string",
                        "events": ["string"],
                        "pov_character": "string",
                        "emotional_arc": "string",
                        "pacing": "string",
                    }
                ]
            }
        )
    
    async def detail_chapter(
        self,
        chapter_number: int,
        chapter_summary: str,
        previous_chapter_summary: str,
        characters_present: list[str],
        location: str,
        story_context: str,
    ) -> AgentResponse:
        """Create detailed scene-by-scene breakdown for a chapter."""
        prompt = f"""Create a detailed scene-by-scene breakdown for Chapter {chapter_number}:

**Chapter Summary:** {chapter_summary}
**Previous Chapter:** {previous_chapter_summary}
**Characters Present:** {', '.join(characters_present)}
**Primary Location:** {location}
**Story Context:** {story_context}

Break this chapter into 3-5 scenes. For each scene provide:

1. **Scene Overview**
   - Scene number and title
   - Location
   - POV character
   - Time of day/duration

2. **Scene Content**
   - Goal: What does the POV character want?
   - Conflict: What stands in their way?
   - Disaster/Outcome: What happens?

3. **Beat by Beat** (5-10 beats per scene)
   - Key moments in sequence
   - Important dialogue hints
   - Character reactions and thoughts

4. **Atmosphere**
   - Mood/tone
   - Sensory details to include
   - Emotional undercurrent

5. **Story Function**
   - What plot elements this advances
   - Character development shown
   - Information revealed to reader

6. **Hooks**
   - Opening hook (how scene starts)
   - Closing hook (how scene ends)

Respond in JSON format with specific, actionable details."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "chapter_number": "integer",
                "chapter_title": "string",
                "opening_hook": "string",
                "closing_hook": "string",
                "scenes": [
                    {
                        "scene_number": "integer",
                        "title": "string",
                        "location": "string",
                        "pov_character": "string",
                        "time": "string",
                        "goal": "string",
                        "conflict": "string",
                        "outcome": "string",
                        "beats": ["string"],
                        "atmosphere": "string",
                        "sensory_details": ["string"],
                        "plot_advancement": "string",
                        "character_development": "string",
                        "information_revealed": "string",
                    }
                ]
            }
        )
    
    async def plan_series(
        self,
        series_premise: str,
        genre: str,
        num_books: int,
        tone: str,
    ) -> AgentResponse:
        """Create an overarching series plan."""
        prompt = f"""Create a comprehensive series plan:

**Series Premise:** {series_premise}
**Genre:** {genre}
**Number of Books:** {num_books}
**Tone:** {tone}

Develop the following:

1. **Series Overview**
   - Series title and tagline
   - One-sentence premise
   - One-paragraph summary
   - Overarching conflict
   - Ultimate resolution

2. **Series Arc**
   - How the story progresses across books
   - Escalation of stakes
   - Major turning points

3. **Book-by-Book Summary** (for each of {num_books} books)
   - Working title
   - One-paragraph premise
   - Key events
   - What changes by the end
   - How it sets up the next book

4. **Character Arcs Across Series**
   - Protagonist's complete journey
   - Major supporting characters' evolutions

5. **Mysteries and Payoffs**
   - Mysteries/questions introduced
   - When and how they're resolved
   - Foreshadowing opportunities

6. **Thematic Development**
   - How themes deepen across the series
   - Thematic statements for each book

Respond in JSON format."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "series_title": "string",
                "tagline": "string",
                "one_sentence": "string",
                "one_paragraph": "string",
                "overarching_conflict": "string",
                "ultimate_resolution": "string",
                "series_arc": "string",
                "books": [
                    {
                        "book_number": "integer",
                        "title": "string",
                        "premise": "string",
                        "key_events": ["string"],
                        "ending_state": "string",
                        "setup_for_next": "string",
                    }
                ],
                "protagonist_arc": "string",
                "mysteries": [
                    {
                        "mystery": "string",
                        "introduced_in": "integer",
                        "resolved_in": "integer",
                        "foreshadowing": ["string"],
                    }
                ],
                "thematic_development": "string",
            }
        )
    
    async def update_outline(
        self,
        current_outline: dict,
        written_content_summary: str,
        issues_found: list[str],
        user_requests: Optional[list[str]] = None,
    ) -> AgentResponse:
        """
        Update an outline based on what's been written and any issues.
        
        This is the dynamic planning capability - adjusting plans based
        on how the story has actually unfolded.
        """
        prompt = f"""Revise this story outline based on new developments:

**Current Outline:**
{json.dumps(current_outline, indent=2, default=str)}

**Summary of Written Content:**
{written_content_summary}

**Issues to Address:**
{chr(10).join(f'- {issue}' for issue in issues_found)}

**User Requests:**
{chr(10).join(f'- {req}' for req in (user_requests or ['None']))}

Provide an updated outline that:
1. Addresses all issues found
2. Incorporates user requests
3. Maintains story coherence
4. Adjusts future chapters as needed
5. Preserves what's working well

For each change, briefly explain why it was made.

Respond in JSON format with the updated outline and a changes summary."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "updated_outline": {
                    "chapters": [
                        {
                            "number": "integer",
                            "title": "string",
                            "summary": "string",
                            "events": ["string"],
                            "changes_made": "string",
                        }
                    ]
                },
                "changes_summary": ["string"],
                "rationale": "string",
            }
        )
    
    async def suggest_improvements(
        self,
        current_plan: dict,
        evaluation_feedback: list[str],
    ) -> AgentResponse:
        """Suggest improvements to a story plan based on feedback."""
        prompt = f"""Review this story plan and suggest improvements:

**Current Plan:**
{json.dumps(current_plan, indent=2, default=str)}

**Feedback Received:**
{chr(10).join(f'- {fb}' for fb in evaluation_feedback)}

Analyze the plan and suggest improvements for:

1. **Plot Enhancement**
   - Pacing improvements
   - Tension building
   - Subplot integration

2. **Character Development**
   - Arc strengthening
   - Relationship dynamics
   - Motivation clarity

3. **World-Building**
   - Consistency checks
   - Immersion opportunities
   - Setting utilization

4. **Structural Issues**
   - Weak points
   - Missing elements
   - Opportunities for foreshadowing

Provide specific, actionable suggestions."""

        return await self.generate_structured(
            prompt=prompt,
            schema={
                "plot_suggestions": ["string"],
                "character_suggestions": ["string"],
                "world_suggestions": ["string"],
                "structural_suggestions": ["string"],
                "priority_changes": ["string"],
            }
        )

