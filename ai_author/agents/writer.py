"""
Writer Agent for generating narrative content.

Handles the actual prose generation following outlines and maintaining
consistency with the story's voice, style, and established facts.
"""

import json
from typing import Optional, Any
from pydantic import BaseModel

from ai_author.agents.base_agent import BaseAgent, AgentResponse
from ai_author.core.config import Config
from ai_author.knowledge.memory import ContextBundle


class WriterAgent(BaseAgent):
    """
    The Writer Agent responsible for generating prose.
    
    Creates narrative content including:
    - Chapter drafts
    - Scene writing
    - Dialogue
    - Descriptions
    - Transitions
    """
    
    def __init__(
        self, 
        config: Optional[Config] = None,
        style: str = "",
        tone: str = "epic",
        pov: str = "third_limited",
    ):
        super().__init__(name="WriterAgent", config=config)
        self.style = style
        self.tone = tone
        self.pov = pov
    
    def get_system_prompt(self) -> str:
        style_instruction = f"\n\nWrite in this style: {self.style}" if self.style else ""
        
        return f"""You are a master novelist with the ability to craft compelling, vivid prose that captivates readers. Your writing is:

- **Immersive**: Rich sensory details that bring scenes to life
- **Emotionally resonant**: Deep insight into character thoughts and feelings
- **Well-paced**: Knowing when to accelerate action and when to slow for impact
- **Clear and engaging**: Every sentence serves a purpose
- **Consistent**: Maintaining voice, tone, and style throughout

**Narrative Approach:**
- POV: {self.pov.replace('_', ' ').title()}
- Tone: {self.tone.title()}
{style_instruction}

**Writing Principles:**
1. Show, don't tell - reveal character through action and dialogue
2. Use concrete, specific details over vague descriptions
3. Vary sentence structure and length for rhythm
4. Ground each scene in sensory experience
5. Layer subtext beneath dialogue
6. Create tension even in quiet moments
7. End chapters with hooks that compel reading on

**Technical Excellence:**
- Maintain consistent verb tense
- Use active voice predominantly
- Avoid filter words (saw, heard, felt) when possible
- Choose precise verbs and nouns over adverb/adjective-heavy prose
- Paragraph for readability and emphasis

When given context about characters, locations, and plot, incorporate that information naturally without info-dumping. Let world-building emerge through the story."""

    def set_style(self, style: str):
        """Update the writing style."""
        self.style = style
    
    def set_tone(self, tone: str):
        """Update the writing tone."""
        self.tone = tone
    
    async def write_chapter(
        self,
        chapter_outline: dict,
        chapter_number: int,
        context: ContextBundle,
        previous_chapter_ending: str = "",
        target_words: int = 3000,
    ) -> AgentResponse:
        """
        Write a complete chapter following the outline.
        
        Args:
            chapter_outline: Detailed outline for this chapter
            chapter_number: Chapter number for reference
            context: ContextBundle with relevant story information
            previous_chapter_ending: Last few paragraphs of previous chapter
            target_words: Target word count
        
        Returns:
            AgentResponse with the chapter content
        """
        context_text = context.to_prompt_context(max_tokens=3000) if context else "No additional context available."
        
        prompt = f"""Write Chapter {chapter_number} of the novel.

## Chapter Outline
**Title:** {chapter_outline.get('title', f'Chapter {chapter_number}')}
**Summary:** {chapter_outline.get('summary', '')}
**Key Events:**
{chr(10).join(f'- {event}' for event in chapter_outline.get('events', []))}

**POV Character:** {chapter_outline.get('pov_character', 'Main character')}
**Emotional Arc:** {chapter_outline.get('emotional_arc', 'Build tension to climax')}
**Pacing:** {chapter_outline.get('pacing', 'Medium')}

## Previous Chapter Ending
{previous_chapter_ending or '[This is the first chapter]'}

## Story Context
{context_text}

## Writing Instructions
Write approximately {target_words} words for this chapter.

1. Start with a compelling hook that draws the reader in
2. Follow the outlined events while adding vivid details
3. Include meaningful dialogue that reveals character
4. Use sensory descriptions to ground scenes
5. Build toward the chapter's emotional high point
6. End with a hook or revelation that propels the reader forward

Write the complete chapter now. Begin directly with the narrative - no meta-commentary or chapter headings."""

        # Cap at 4000 tokens to stay within model limits
        return await self.generate(
            prompt=prompt,
            max_tokens=min(4000, max(2000, target_words)),
        )
    
    async def write_scene(
        self,
        scene_outline: dict,
        scene_number: int,
        chapter_context: str,
        characters_present: list[dict],
        location: dict,
        target_words: int = 800,
    ) -> AgentResponse:
        """Write a single scene."""
        char_descriptions = "\n".join(
            f"- **{c.get('name', 'Unknown')}**: {c.get('description', '')[:100]}"
            for c in characters_present
        )
        
        prompt = f"""Write Scene {scene_number} of the current chapter.

## Scene Outline
**Goal:** {scene_outline.get('goal', '')}
**Conflict:** {scene_outline.get('conflict', '')}
**Outcome:** {scene_outline.get('outcome', '')}

**Beats to hit:**
{chr(10).join(f'- {beat}' for beat in scene_outline.get('beats', []))}

**Atmosphere:** {scene_outline.get('atmosphere', '')}
**Sensory Details to Include:** {', '.join(scene_outline.get('sensory_details', []))}

## Location
**{location.get('name', 'Unknown Location')}**
{location.get('description', '')}

## Characters Present
{char_descriptions}

## Chapter Context
{chapter_context}

## Writing Instructions
Write approximately {target_words} words for this scene.

Focus on:
1. The POV character's immediate sensory experience
2. Natural, character-revealing dialogue
3. Building toward the scene's outcome
4. Incorporating the specified beats organically
5. Maintaining tension and reader engagement

Write the scene now. No meta-commentary - just the prose."""

        return await self.generate(
            prompt=prompt,
            max_tokens=max(2000, target_words * 2),
        )
    
    async def write_opening(
        self,
        story_context: str,
        chapter_outline: dict,
        hook_type: str = "action",
        target_words: int = 500,
    ) -> AgentResponse:
        """Write a compelling chapter opening."""
        prompt = f"""Write a compelling opening for this chapter.

## Story Context
{story_context}

## Chapter Overview
{json.dumps(chapter_outline, indent=2, default=str)}

## Opening Type
**Hook Style:** {hook_type}
- "action": Start in the middle of action
- "mystery": Start with an intriguing question or situation
- "character": Start with revealing character moment
- "atmosphere": Start with vivid scene-setting
- "dialogue": Start with compelling dialogue

## Instructions
Write approximately {target_words} words.

Create an opening that:
1. Immediately engages the reader
2. Establishes the scene and POV
3. Creates momentum into the chapter
4. Sets up the chapter's central concern

Write the opening now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=target_words * 2,
        )
    
    async def write_dialogue(
        self,
        characters: list[dict],
        situation: str,
        dialogue_purpose: str,
        subtext: str = "",
        target_exchanges: int = 10,
    ) -> AgentResponse:
        """Generate a dialogue sequence between characters."""
        char_info = "\n".join(
            f"""**{c.get('name', 'Unknown')}**
   - Personality: {', '.join(c.get('personality_traits', [])[:3])}
   - Speech pattern: {c.get('speech_patterns', 'Standard')}
   - Current emotional state: {c.get('current_state', 'Neutral')}"""
            for c in characters
        )
        
        prompt = f"""Write a dialogue sequence between these characters.

## Characters
{char_info}

## Situation
{situation}

## Dialogue Purpose
{dialogue_purpose}

## Subtext
{subtext or 'None specified'}

## Instructions
Write approximately {target_exchanges} exchanges.

Create dialogue that:
1. Sounds natural and distinct for each character
2. Advances the plot or reveals character
3. Contains subtext and tension
4. Includes action beats and body language
5. Varies in rhythm and length

Format with proper dialogue tags and action beats. Avoid "said" monotony but don't overuse exotic dialogue tags.

Write the dialogue sequence now."""

        return await self.generate(prompt=prompt)
    
    async def write_description(
        self,
        subject: str,
        context: str,
        mood: str = "neutral",
        pov_character: Optional[dict] = None,
        target_words: int = 200,
    ) -> AgentResponse:
        """Write a descriptive passage."""
        pov_note = ""
        if pov_character:
            pov_note = f"""
## POV Character
Filter description through {pov_character.get('name', 'the character')}'s perspective.
Their current state: {pov_character.get('current_state', 'Neutral')}
What would they notice? What emotional color would they add?"""

        prompt = f"""Write a descriptive passage.

## Subject
{subject}

## Context
{context}

## Mood
{mood}
{pov_note}

## Instructions
Write approximately {target_words} words.

Create description that:
1. Engages multiple senses
2. Uses specific, concrete details
3. Matches the established mood
4. Maintains narrative momentum
5. Avoids purple prose while still being evocative

Write the description now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=target_words * 2,
        )
    
    async def write_transition(
        self,
        from_scene: str,
        to_scene: str,
        time_gap: str = "immediate",
        target_words: int = 100,
    ) -> AgentResponse:
        """Write a transition between scenes or chapters."""
        prompt = f"""Write a transition between two scenes.

## From
{from_scene}

## To
{to_scene}

## Time Gap
{time_gap}

## Instructions
Write approximately {target_words} words.

Create a smooth transition that:
1. Bridges the two scenes naturally
2. Handles any time/location shift
3. Maintains reader orientation
4. Keeps narrative momentum

Write the transition now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=target_words * 2,
        )
    
    async def write_chapter_ending(
        self,
        chapter_content_summary: str,
        next_chapter_preview: str,
        ending_type: str = "cliffhanger",
        target_words: int = 300,
    ) -> AgentResponse:
        """Write a compelling chapter ending."""
        prompt = f"""Write a compelling chapter ending.

## Chapter Summary
{chapter_content_summary}

## What's Coming Next
{next_chapter_preview}

## Ending Type
**{ending_type}**
- "cliffhanger": End on dramatic tension
- "revelation": End with a discovery
- "emotional": End on an emotional beat
- "quiet": End with a reflective moment
- "ominous": End with foreboding

## Instructions
Write approximately {target_words} words.

Create an ending that:
1. Brings this chapter's arc to a satisfying point
2. Creates urgency to continue reading
3. Sets up the next chapter
4. Resonates emotionally

Write the chapter ending now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=target_words * 2,
        )
    
    async def continue_writing(
        self,
        previous_content: str,
        continuation_instructions: str,
        target_words: int = 500,
    ) -> AgentResponse:
        """Continue writing from where previous content left off."""
        # Take last 500 words as context
        words = previous_content.split()
        context_words = words[-500:] if len(words) > 500 else words
        recent_context = " ".join(context_words)
        
        prompt = f"""Continue writing from where this text left off.

## Previous Content (last ~500 words)
{recent_context}

## Instructions
{continuation_instructions}

Write approximately {target_words} more words.

Continue seamlessly from the previous content, maintaining:
1. The same voice and style
2. The current scene's momentum
3. Character consistency
4. Narrative coherence

Write the continuation now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=target_words * 2,
        )
    
    async def expand_passage(
        self,
        original: str,
        expansion_focus: str,
        target_multiplier: float = 2.0,
    ) -> AgentResponse:
        """Expand a passage with more detail."""
        original_words = len(original.split())
        target_words = int(original_words * target_multiplier)
        
        prompt = f"""Expand this passage with more detail.

## Original Passage
{original}

## Expansion Focus
{expansion_focus}

## Instructions
Expand to approximately {target_words} words.

Enrich the passage by:
1. Adding sensory details
2. Deepening character interiority
3. Expanding dialogue with action beats
4. Including atmospheric elements
5. Maintaining the original meaning and flow

Write the expanded version now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=target_words * 2,
        )
    
    async def condense_passage(
        self,
        original: str,
        target_ratio: float = 0.5,
        preserve_elements: Optional[list[str]] = None,
    ) -> AgentResponse:
        """Condense a passage while preserving key elements."""
        original_words = len(original.split())
        target_words = int(original_words * target_ratio)
        
        preserve_note = ""
        if preserve_elements:
            preserve_note = f"\n\n**Must Preserve:**\n" + "\n".join(f"- {e}" for e in preserve_elements)
        
        prompt = f"""Condense this passage while keeping its impact.

## Original Passage
{original}

## Instructions
Reduce to approximately {target_words} words.
{preserve_note}

Condense by:
1. Eliminating redundancy
2. Tightening prose
3. Choosing stronger, more specific words
4. Cutting unnecessary modifiers
5. Maintaining narrative momentum

Write the condensed version now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=target_words * 2,
        )

