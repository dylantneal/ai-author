"""
Editor Agent for revising and improving content.

Takes evaluation feedback and produces improved versions through:
- Targeted edits for specific issues
- Holistic rewrites for major problems
- Polish passes for quality enhancement
"""

import json
from typing import Optional, Any
from pydantic import BaseModel

from ai_author.agents.base_agent import BaseAgent, AgentResponse
from ai_author.agents.evaluator import EvaluationResult
from ai_author.core.config import Config


class EditorAgent(BaseAgent):
    """
    The Editor Agent responsible for revising content.
    
    Handles:
    - Targeted fixes for specific issues
    - Full rewrites when needed
    - Polish and refinement passes
    - Style consistency enforcement
    """
    
    def __init__(
        self, 
        config: Optional[Config] = None,
        style: str = "",
    ):
        super().__init__(name="EditorAgent", config=config)
        self.style = style
    
    def get_system_prompt(self) -> str:
        style_note = f"\n\nTarget style: {self.style}" if self.style else ""
        
        return f"""You are an expert fiction editor with a keen eye for prose quality, narrative flow, and consistency. Your role is to revise and improve written content while preserving the author's voice.

**Editing Philosophy:**
- Fix problems without over-editing
- Preserve what works well
- Maintain consistency in voice and tone
- Make changes that serve the story
- Be surgical with targeted fixes
- Be bold with rewrites when needed

**Editing Skills:**
1. **Line Editing**: Improving sentence-level prose for clarity and impact
2. **Developmental Editing**: Addressing structural and narrative issues
3. **Continuity Editing**: Ensuring consistency with established facts
4. **Style Editing**: Maintaining consistent voice and tone
5. **Dialogue Editing**: Making conversations natural and character-appropriate

**Editing Process:**
1. Understand the issues to address
2. Identify what to preserve
3. Make necessary changes
4. Verify improvements
5. Maintain narrative flow{style_note}"""

    async def revise_chapter(
        self,
        content: str,
        evaluation: EvaluationResult,
        chapter_outline: dict,
        story_context: str,
    ) -> AgentResponse:
        """
        Revise a chapter based on evaluation feedback.
        
        Prioritizes EMOTIONAL and THEMATIC improvements as these are
        what make stories resonate with readers.
        """
        # Check for emotional/thematic failures - these are critical
        emotional_failure = (
            hasattr(evaluation, 'emotional_impact') and evaluation.emotional_impact < 0.5 or
            hasattr(evaluation, 'emotional_authenticity') and evaluation.emotional_authenticity < 0.5
        )
        thematic_failure = (
            hasattr(evaluation, 'thematic_resonance') and evaluation.thematic_resonance < 0.5
        )
        
        # Determine revision approach
        if evaluation.revision_priority == "critical" or evaluation.overall_score < 0.5:
            return await self.full_rewrite(
                content=content,
                issues=evaluation.issues,
                outline=chapter_outline,
                context=story_context,
                preserve=evaluation.strengths,
            )
        elif emotional_failure or thematic_failure:
            # Specialized emotional/thematic enhancement
            return await self.enhance_emotional_depth(
                content=content,
                evaluation=evaluation,
                chapter_outline=chapter_outline,
                story_context=story_context,
            )
        else:
            return await self.targeted_revision(
                content=content,
                issues=evaluation.issues,
                suggestions=evaluation.suggestions,
            )
    
    async def enhance_emotional_depth(
        self,
        content: str,
        evaluation: EvaluationResult,
        chapter_outline: dict,
        story_context: str,
    ) -> AgentResponse:
        """
        Specifically enhance emotional resonance and thematic depth.
        
        Called when technical quality is acceptable but emotional/thematic
        impact is lacking.
        """
        # Gather emotional-specific feedback
        emotional_flat_spots = getattr(evaluation, 'emotional_flat_spots', [])
        thematic_misses = getattr(evaluation, 'thematic_misses', [])
        authenticity_concerns = getattr(evaluation, 'authenticity_concerns', [])
        emotional_highlights = getattr(evaluation, 'emotional_highlights', [])
        emotional_suggestions = getattr(evaluation, 'emotional_enhancement_suggestions', [])
        
        flat_spots_text = "\n".join(f"- {s}" for s in emotional_flat_spots[:5]) or "None identified"
        thematic_text = "\n".join(f"- {t}" for t in thematic_misses[:5]) or "None identified"
        authenticity_text = "\n".join(f"- {a}" for a in authenticity_concerns[:5]) or "None identified"
        highlights_text = "\n".join(f"- {h}" for h in emotional_highlights[:3]) or "None identified"
        suggestions_text = "\n".join(f"- {s}" for s in emotional_suggestions[:5]) or "None identified"
        
        prompt = f"""Revise this chapter to DEEPEN EMOTIONAL RESONANCE and THEMATIC IMPACT.

The technical writing is acceptable, but readers won't FEEL enough. 
A forgettable chapter is worse than a flawed one.

## Current Content
{content}

## Chapter Outline
{json.dumps(chapter_outline, indent=2, default=str)}

## Story Context
{story_context[:1500]}

## EMOTIONAL ISSUES TO FIX

### Emotional Flat Spots (where feeling drains away)
{flat_spots_text}

### Thematic Misses (where theme is absent or heavy-handed)
{thematic_text}

### Authenticity Concerns (where it feels fake or forced)
{authenticity_text}

## WHAT'S WORKING (preserve these)
{highlights_text}

## SPECIFIC ENHANCEMENT SUGGESTIONS
{suggestions_text}

## REVISION INSTRUCTIONS

Focus on making readers FEEL something real:

1. **Deepen Character Interiority**
   - What is the POV character truly feeling beneath the surface?
   - What are they afraid to admit, even to themselves?
   - Add sensory details that reflect emotional state

2. **Strengthen Emotional Beats**
   - Don't just describe emotions - make readers EXPERIENCE them
   - Use physical sensation, not just emotional labels
   - Let moments breathe - don't rush past emotional peaks

3. **Embed Theme Through Action**
   - Theme should emerge from what characters DO and CHOOSE
   - Remove any place where theme is stated directly
   - Let the reader connect the dots

4. **Increase Authenticity**
   - Replace generic reactions with specific, surprising-but-true ones
   - Find the messy, complicated truth of each moment
   - Avoid emotional shortcuts and clichés

5. **Raise the Stakes**
   - Make readers care MORE about the outcome
   - Connect external events to internal needs
   - Show what could be lost, not just what could be gained

Output the complete revised chapter with deeper emotional resonance.
This should be the same chapter, but one that makes readers FEEL.

Write the emotionally enhanced content now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=len(content.split()) * 2,
        )
    
    async def targeted_revision(
        self,
        content: str,
        issues: list[dict],
        suggestions: list[str],
    ) -> AgentResponse:
        """Make targeted fixes for specific issues."""
        issues_text = "\n".join(
            f"- **{i.get('category', 'Issue')}** ({i.get('severity', 'medium')}): "
            f"{i.get('description', '')}\n  Location: {i.get('location', 'Not specified')}\n  "
            f"Suggestion: {i.get('suggestion', 'No suggestion')}"
            for i in issues
        )
        
        suggestions_text = "\n".join(f"- {s}" for s in suggestions)
        
        prompt = f"""Revise this content by addressing the specific issues listed.

## Original Content
{content}

## Issues to Fix
{issues_text}

## General Suggestions
{suggestions_text}

## Instructions

1. Fix each listed issue while preserving the surrounding context
2. Make changes surgical - don't rewrite sections that are working
3. Maintain the voice and style of the original
4. Ensure fixes don't create new problems
5. Preserve all plot points and character moments

Output the complete revised content with all issues addressed.

Write the revised content now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=len(content.split()) * 2,
        )
    
    async def full_rewrite(
        self,
        content: str,
        issues: list[dict],
        outline: dict,
        context: str,
        preserve: list[str],
    ) -> AgentResponse:
        """Completely rewrite a section that has major problems."""
        issues_text = "\n".join(
            f"- {i.get('description', '')}" for i in issues[:10]
        )
        preserve_text = "\n".join(f"- {p}" for p in preserve[:5])
        
        prompt = f"""Rewrite this content from scratch to address fundamental issues.

## Original Content (for reference only)
{content[:5000]}

## Major Issues with Original
{issues_text}

## Outline to Follow
{json.dumps(outline, indent=2, default=str)}

## Story Context
{context[:2000]}

## Elements to Preserve from Original
{preserve_text}

## Instructions

Write a completely new version that:
1. Follows the outline properly
2. Addresses all major issues
3. Preserves the identified strengths
4. Maintains story consistency
5. Improves on the original in all ways

This is a fresh start - write the best possible version.

Write the rewritten content now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=6000,
        )
    
    async def fix_consistency(
        self,
        content: str,
        inconsistencies: list[dict],
    ) -> AgentResponse:
        """Fix specific consistency issues with canon."""
        fixes_needed = "\n".join(
            f"- **Issue**: {i.get('description', '')}\n  "
            f"**Canon says**: {i.get('canon_says', '')}\n  "
            f"**Content says**: {i.get('content_says', '')}\n  "
            f"**Location**: {i.get('location_in_text', 'Not specified')}"
            for i in inconsistencies
        )
        
        prompt = f"""Fix the consistency issues in this content.

## Content
{content}

## Consistency Issues to Fix
{fixes_needed}

## Instructions

1. Change ONLY what's needed to fix each inconsistency
2. Align content with canon facts
3. Make changes feel natural, not patched
4. Preserve everything else exactly
5. Ensure fixes integrate smoothly

Output the complete content with consistency issues fixed.

Write the corrected content now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=len(content.split()) * 2,
        )
    
    async def improve_dialogue(
        self,
        content: str,
        dialogue_issues: list[dict],
        character_voices: list[dict],
    ) -> AgentResponse:
        """Improve dialogue to better match character voices."""
        issues_text = "\n".join(
            f"- **{i.get('character', 'Unknown')}**: {i.get('issue', '')}"
            for i in dialogue_issues
        )
        
        voices_text = "\n".join(
            f"- **{v.get('name', 'Unknown')}**: {v.get('speech_patterns', '')}"
            for v in character_voices
        )
        
        prompt = f"""Improve the dialogue in this content.

## Content
{content}

## Dialogue Issues
{issues_text}

## Character Voices (for reference)
{voices_text}

## Instructions

1. Revise dialogue to match character voices
2. Add distinction between speakers
3. Include appropriate subtext
4. Make dialogue feel natural
5. Preserve plot-critical information

Output the complete content with improved dialogue.

Write the revised content now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=len(content.split()) * 2,
        )
    
    async def improve_pacing(
        self,
        content: str,
        slow_spots: list[str],
        rushed_spots: list[str],
        target_pacing: str,
    ) -> AgentResponse:
        """Adjust pacing by expanding or condensing sections."""
        prompt = f"""Adjust the pacing of this content.

## Content
{content}

## Slow Spots (need tightening)
{chr(10).join(f'- {s}' for s in slow_spots)}

## Rushed Spots (need expansion)
{chr(10).join(f'- {r}' for r in rushed_spots)}

## Target Pacing
{target_pacing}

## Instructions

1. Tighten slow sections - cut unnecessary words, combine sentences
2. Expand rushed sections - add details, beats, interiority
3. Smooth transitions between sections
4. Maintain the overall arc and tension curve
5. Preserve all essential plot and character content

Output the complete content with improved pacing.

Write the revised content now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=len(content.split()) * 2,
        )
    
    async def polish(
        self,
        content: str,
        focus_areas: Optional[list[str]] = None,
    ) -> AgentResponse:
        """Final polish pass for quality enhancement."""
        focus = focus_areas or ["prose clarity", "sensory details", "emotional impact"]
        focus_text = ", ".join(focus)
        
        prompt = f"""Polish this content to its best version.

## Content
{content}

## Focus Areas
{focus_text}

## Instructions

Perform a final polish pass:
1. Tighten prose - remove unnecessary words
2. Strengthen verbs - replace weak verbs with vivid ones
3. Enhance sensory details where appropriate
4. Improve rhythm and flow of sentences
5. Ensure emotional beats land effectively
6. Check for inadvertent repetition
7. Verify dialogue tags and action beats flow well

This is enhancement, not rewriting. The content is essentially good; make it great.

Output the polished content.

Write the polished content now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=len(content.split()) * 2,
        )
    
    async def apply_style(
        self,
        content: str,
        target_style: str,
        style_examples: Optional[str] = None,
    ) -> AgentResponse:
        """Adjust content to match a target style."""
        example_text = ""
        if style_examples:
            example_text = f"\n\n## Style Examples\n{style_examples}"
        
        prompt = f"""Adjust this content to match the target style.

## Content
{content}

## Target Style
{target_style}
{example_text}

## Instructions

1. Adjust prose style to match target
2. Modify sentence structure and rhythm
3. Adjust vocabulary and word choice
4. Match the emotional tone of the target style
5. Preserve the plot and character content exactly

Output the style-adjusted content.

Write the styled content now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=len(content.split()) * 2,
        )
    
    async def merge_chunks(
        self,
        chunks: list[str],
        overlap_resolution: str = "smooth",
    ) -> AgentResponse:
        """Merge multiple content chunks into seamless prose."""
        chunks_text = "\n\n---CHUNK BREAK---\n\n".join(chunks)
        
        prompt = f"""Merge these content chunks into seamless prose.

## Chunks (separated by ---CHUNK BREAK---)
{chunks_text}

## Merge Strategy
{overlap_resolution}
- "smooth": Blend overlaps naturally, remove redundancy
- "first": Keep first version of overlapping content
- "best": Choose the better version of overlapping content

## Instructions

1. Identify overlapping or repeated content
2. Merge according to the strategy
3. Smooth transitions between chunks
4. Ensure narrative flows continuously
5. Preserve all unique content
6. Fix any jarring breaks

Output the merged, seamless content.

Write the merged content now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=sum(len(c.split()) for c in chunks) * 2,
        )
    
    async def insert_content(
        self,
        existing_content: str,
        new_content: str,
        insertion_point: str,
        blend_style: str = "smooth",
    ) -> AgentResponse:
        """Insert new content into existing prose smoothly."""
        prompt = f"""Insert new content into existing prose.

## Existing Content
{existing_content}

## New Content to Insert
{new_content}

## Insertion Point
{insertion_point}

## Blend Style
{blend_style}

## Instructions

1. Find the appropriate insertion point
2. Insert the new content
3. Blend transitions before and after
4. Ensure narrative flow is maintained
5. Adjust surrounding prose if needed for coherence

Output the combined content with new material inserted.

Write the combined content now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=len(existing_content.split()) + len(new_content.split()) + 500,
        )
    
    async def remove_content(
        self,
        content: str,
        to_remove: str,
        healing_instructions: str = "smooth over the gap",
    ) -> AgentResponse:
        """Remove content and heal the resulting gap."""
        prompt = f"""Remove content and heal the narrative gap.

## Content
{content}

## Content to Remove
{to_remove}

## Healing Instructions
{healing_instructions}

## Instructions

1. Remove the specified content
2. Heal the gap according to instructions
3. Ensure narrative continuity
4. Preserve essential information that may need moving
5. Maintain flow and pacing

Output the content with the specified section removed and healed.

Write the healed content now."""

        return await self.generate(
            prompt=prompt,
            max_tokens=len(content.split()),
        )

