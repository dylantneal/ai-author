"""Character models for the AI Author system."""

from datetime import datetime
from enum import Enum
from typing import Optional, Any
from pydantic import BaseModel, Field
import uuid


class CharacterRole(str, Enum):
    PROTAGONIST = "protagonist"
    DEUTERAGONIST = "deuteragonist"
    ANTAGONIST = "antagonist"
    SUPPORTING = "supporting"
    MINOR = "minor"
    MENTIONED = "mentioned"


class RelationshipType(str, Enum):
    FAMILY = "family"
    ROMANTIC = "romantic"
    FRIENDSHIP = "friendship"
    RIVALRY = "rivalry"
    MENTOR_STUDENT = "mentor_student"
    ENEMY = "enemy"
    PROFESSIONAL = "professional"
    COMPLEX = "complex"


class CharacterStatus(str, Enum):
    ALIVE = "alive"
    DECEASED = "deceased"
    UNKNOWN = "unknown"
    TRANSFORMED = "transformed"


class CharacterArc(BaseModel):
    arc_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    character_id: str = ""
    arc_type: str = "growth"
    starting_state: str = ""
    ending_state: str = ""
    transformation_catalyst: str = ""
    key_moments: list[str] = Field(default_factory=list)
    internal_conflict: str = ""
    external_conflict: str = ""
    book_arcs: dict[int, str] = Field(default_factory=dict)
    current_state: str = ""
    arc_progress: float = 0.0
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class Relationship(BaseModel):
    relationship_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    character_a_id: str = ""
    character_b_id: str = ""
    relationship_type: RelationshipType = RelationshipType.COMPLEX
    description: str = ""
    dynamic: str = ""
    power_balance: str = ""
    initial_state: str = ""
    current_state: str = ""
    key_turning_points: list[str] = Field(default_factory=list)
    source_of_tension: str = ""
    trust_level: float = 0.5
    affection_level: float = 0.5
    respect_level: float = 0.5
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class Character(BaseModel):
    character_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    full_name: str = ""
    aliases: list[str] = Field(default_factory=list)
    titles: list[str] = Field(default_factory=list)
    role: CharacterRole = CharacterRole.SUPPORTING
    importance_score: float = 0.5
    introduced_in_book: int = 1
    introduced_in_chapter: int = 1
    age: Optional[int] = None
    age_description: str = ""
    gender: str = ""
    species: str = "human"
    nationality: str = ""
    occupation: str = ""
    physical_description: str = ""
    height: str = ""
    build: str = ""
    hair: str = ""
    eyes: str = ""
    distinguishing_features: list[str] = Field(default_factory=list)
    typical_attire: str = ""
    personality_summary: str = ""
    personality_traits: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    fears: list[str] = Field(default_factory=list)
    desires: list[str] = Field(default_factory=list)
    values: list[str] = Field(default_factory=list)
    motivation: str = ""
    internal_conflict: str = ""
    wound: str = ""
    lie_believed: str = ""
    truth_needed: str = ""
    speech_patterns: str = ""
    vocabulary_level: str = ""
    catchphrases: list[str] = Field(default_factory=list)
    mannerisms: list[str] = Field(default_factory=list)
    habits: list[str] = Field(default_factory=list)
    backstory: str = ""
    childhood: str = ""
    key_past_events: list[str] = Field(default_factory=list)
    secrets: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    powers: list[str] = Field(default_factory=list)
    combat_style: str = ""
    signature_items: list[str] = Field(default_factory=list)
    status: CharacterStatus = CharacterStatus.ALIVE
    current_location_id: Optional[str] = None
    current_state: str = ""
    relationship_ids: list[str] = Field(default_factory=list)
    arc: Optional[CharacterArc] = None
    knowledge: list[str] = Field(default_factory=list)
    secrets_known: list[str] = Field(default_factory=list)
    faction_ids: list[str] = Field(default_factory=list)
    loyalties: list[str] = Field(default_factory=list)
    timeline_events: list[dict[str, Any]] = Field(default_factory=list)
    notes: str = ""
    inspiration: str = ""
    version: int = 1
    is_provisional: bool = True
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    
    def get_brief_description(self) -> str:
        parts = [self.name]
        if self.occupation:
            parts.append(f"({self.occupation})")
        if self.personality_traits:
            parts.append(f"- {', '.join(self.personality_traits[:3])}")
        return " ".join(parts)
