"""World-building models for the AI Author system."""

from datetime import datetime
from enum import Enum
from typing import Optional, Any
from pydantic import BaseModel, Field
import uuid


class LocationType(str, Enum):
    CONTINENT = "continent"
    COUNTRY = "country"
    REGION = "region"
    CITY = "city"
    TOWN = "town"
    VILLAGE = "village"
    BUILDING = "building"
    NATURAL = "natural"
    OTHER = "other"


class Location(BaseModel):
    location_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    aliases: list[str] = Field(default_factory=list)
    location_type: LocationType = LocationType.OTHER
    parent_location_id: Optional[str] = None
    child_location_ids: list[str] = Field(default_factory=list)
    description: str = ""
    detailed_description: str = ""
    atmosphere: str = ""
    climate: str = ""
    terrain: str = ""
    notable_features: list[str] = Field(default_factory=list)
    landmarks: list[str] = Field(default_factory=list)
    population: str = ""
    dominant_species: str = "human"
    languages: list[str] = Field(default_factory=list)
    culture: str = ""
    customs: list[str] = Field(default_factory=list)
    laws: list[str] = Field(default_factory=list)
    economy: str = ""
    government_type: str = ""
    ruler_id: Optional[str] = None
    controlling_faction_id: Optional[str] = None
    founding: str = ""
    historical_significance: str = ""
    key_historical_events: list[str] = Field(default_factory=list)
    significance_to_plot: str = ""
    scenes_set_here: list[str] = Field(default_factory=list)
    resident_character_ids: list[str] = Field(default_factory=list)
    sights: list[str] = Field(default_factory=list)
    sounds: list[str] = Field(default_factory=list)
    smells: list[str] = Field(default_factory=list)
    current_state: str = ""
    inspiration: str = ""
    notes: str = ""
    is_provisional: bool = True
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class Faction(BaseModel):
    faction_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    aliases: list[str] = Field(default_factory=list)
    faction_type: str = ""
    description: str = ""
    motto: str = ""
    symbols: list[str] = Field(default_factory=list)
    colors: list[str] = Field(default_factory=list)
    leadership_structure: str = ""
    leader_ids: list[str] = Field(default_factory=list)
    member_ids: list[str] = Field(default_factory=list)
    headquarters_location_id: Optional[str] = None
    controlled_location_ids: list[str] = Field(default_factory=list)
    primary_goal: str = ""
    secondary_goals: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)
    resources: list[str] = Field(default_factory=list)
    core_beliefs: list[str] = Field(default_factory=list)
    traditions: list[str] = Field(default_factory=list)
    taboos: list[str] = Field(default_factory=list)
    ally_faction_ids: list[str] = Field(default_factory=list)
    enemy_faction_ids: list[str] = Field(default_factory=list)
    founding: str = ""
    key_historical_events: list[str] = Field(default_factory=list)
    current_state: str = ""
    power_level: str = ""
    role_in_story: str = ""
    notes: str = ""
    is_provisional: bool = True
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class MagicSystem(BaseModel):
    system_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    aliases: list[str] = Field(default_factory=list)
    description: str = ""
    origin: str = ""
    hard_rules: list[str] = Field(default_factory=list)
    soft_rules: list[str] = Field(default_factory=list)
    costs: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    common_abilities: list[str] = Field(default_factory=list)
    rare_abilities: list[str] = Field(default_factory=list)
    forbidden_abilities: list[str] = Field(default_factory=list)
    who_can_use: str = ""
    user_character_ids: list[str] = Field(default_factory=list)
    societal_view: str = ""
    institutions: list[str] = Field(default_factory=list)
    visual_manifestation: str = ""
    sensory_effects: list[str] = Field(default_factory=list)
    role_in_story: str = ""
    key_plot_uses: list[str] = Field(default_factory=list)
    notes: str = ""
    is_provisional: bool = True
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class HistoricalEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    description: str = ""
    when: str = ""
    duration: str = ""
    era: str = ""
    location_ids: list[str] = Field(default_factory=list)
    participant_character_ids: list[str] = Field(default_factory=list)
    participant_faction_ids: list[str] = Field(default_factory=list)
    causes: list[str] = Field(default_factory=list)
    key_moments: list[str] = Field(default_factory=list)
    outcomes: list[str] = Field(default_factory=list)
    consequences: list[str] = Field(default_factory=list)
    how_remembered: str = ""
    myths_legends: list[str] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)
    relevance_to_current_story: str = ""
    secrets_related: list[str] = Field(default_factory=list)
    notes: str = ""
    is_provisional: bool = True
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class World(BaseModel):
    world_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    story_id: str = ""
    name: str = ""
    description: str = ""
    world_type: str = ""
    technology_level: str = ""
    time_period_equivalent: str = ""
    locations: dict[str, Location] = Field(default_factory=dict)
    factions: dict[str, Faction] = Field(default_factory=dict)
    magic_systems: dict[str, MagicSystem] = Field(default_factory=dict)
    historical_events: dict[str, HistoricalEvent] = Field(default_factory=dict)
    physical_laws: list[str] = Field(default_factory=list)
    social_norms: list[str] = Field(default_factory=list)
    common_knowledge: list[str] = Field(default_factory=list)
    calendar_system: str = ""
    current_era: str = ""
    current_year: str = ""
    languages: list[str] = Field(default_factory=list)
    common_language: str = ""
    religions: list[str] = Field(default_factory=list)
    creation_myth: str = ""
    afterlife_beliefs: str = ""
    species: list[str] = Field(default_factory=list)
    dominant_species: str = "human"
    notable_creatures: list[str] = Field(default_factory=list)
    notable_plants: list[str] = Field(default_factory=list)
    central_themes: list[str] = Field(default_factory=list)
    aesthetic: str = ""
    inspiration: str = ""
    notes: str = ""
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    
    def add_location(self, location: Location):
        self.locations[location.location_id] = location
        self.updated_at = datetime.now()
    
    def add_faction(self, faction: Faction):
        self.factions[faction.faction_id] = faction
        self.updated_at = datetime.now()
    
    def add_magic_system(self, magic_system: MagicSystem):
        self.magic_systems[magic_system.system_id] = magic_system
        self.updated_at = datetime.now()
