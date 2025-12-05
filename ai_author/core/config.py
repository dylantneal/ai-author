"""
Configuration management for AI Author system.

Handles all settings including LLM providers, agent parameters, 
story settings, and infrastructure configuration.
"""

import os
from pathlib import Path
from typing import Optional, Literal, Union
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env file at module import
from dotenv import load_dotenv
load_dotenv()


class LLMConfig(BaseSettings):
    """LLM provider configuration."""
    
    model_config = SettingsConfigDict(env_prefix="", extra="ignore")
    
    provider: Literal["openai", "anthropic", "local"] = "openai"
    model: str = "gpt-4-turbo-preview"
    api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(default=None, alias="ANTHROPIC_API_KEY")
    
    # Generation parameters
    temperature: float = 0.8
    max_tokens: int = 4096
    top_p: float = 0.95
    
    # Cost optimization
    use_cheaper_model_for_evaluation: bool = True
    evaluation_model: str = "gpt-4o-mini"


class PlannerConfig(BaseSettings):
    """Planner agent configuration."""
    
    model_config = SettingsConfigDict(env_prefix="PLANNER_", extra="ignore")
    
    max_planning_iterations: int = 5
    use_snowflake_method: bool = True
    min_characters_per_book: int = 5
    max_subplots: int = 4
    outline_detail_level: Literal["minimal", "standard", "detailed"] = "detailed"


class WriterConfig(BaseSettings):
    """Writer agent configuration."""
    
    model_config = SettingsConfigDict(env_prefix="WRITER_", extra="ignore")
    
    chunk_size: int = 2000  # Words per generation chunk
    target_words_per_chapter: int = 3000
    overlap_words: int = 200  # Overlap for context continuity
    style_consistency_weight: float = 0.8
    include_previous_chapter_summary: bool = True
    max_context_tokens: int = 8000


class EvaluatorConfig(BaseSettings):
    """Evaluator agent configuration."""
    
    model_config = SettingsConfigDict(env_prefix="EVALUATOR_", extra="ignore")
    
    consistency_threshold: float = 0.9
    check_plot_coherence: bool = True
    check_character_consistency: bool = True
    check_world_rules: bool = True
    check_timeline: bool = True
    check_style: bool = True
    min_quality_score: float = 0.7


class EditorConfig(BaseSettings):
    """Editor agent configuration."""
    
    model_config = SettingsConfigDict(env_prefix="EDITOR_", extra="ignore")
    
    max_revision_passes: int = 3
    prefer_targeted_edits: bool = True
    rewrite_threshold: float = 0.5  # Below this score, full rewrite
    polish_enabled: bool = True


class StoryConfig(BaseSettings):
    """Story generation configuration."""
    
    model_config = SettingsConfigDict(env_prefix="STORY_", extra="ignore")
    
    max_chapters_per_book: int = 30
    min_chapters_per_book: int = 15
    target_books_in_series: int = 1
    auto_continue_to_next_book: bool = True
    
    # Tone and style
    default_tone: str = "epic"
    default_pov: Literal["first", "third_limited", "third_omniscient"] = "third_limited"


class KnowledgeConfig(BaseSettings):
    """Knowledge management configuration."""
    
    model_config = SettingsConfigDict(env_prefix="KNOWLEDGE_", extra="ignore")
    
    # Knowledge Graph
    use_neo4j: bool = False
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    
    # Vector Store
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size_for_embedding: int = 500
    top_k_retrieval: int = 5
    
    # Canon management
    mark_drafts_provisional: bool = True
    track_fact_versions: bool = True


class UIConfig(BaseSettings):
    """User interface configuration."""
    
    model_config = SettingsConfigDict(env_prefix="UI_", extra="ignore")
    
    host: str = "127.0.0.1"
    port: int = 8000
    enable_websocket: bool = True
    auto_refresh_interval: int = 5  # seconds


class CheckpointConfigSettings(BaseSettings):
    """Human checkpoint configuration.
    
    Controls when the pipeline pauses for human review.
    
    Modes:
    - strict: All checkpoints require approval
    - standard: Key checkpoints only (premise, outline, every N chapters)
    - minimal: Only quality failures
    - autonomous: No checkpoints (fully autonomous)
    """
    
    model_config = SettingsConfigDict(env_prefix="CHECKPOINT_", extra="ignore")
    
    # Operating mode
    mode: Literal["strict", "standard", "minimal", "autonomous"] = "standard"
    
    # Chapter batch settings - pause every N chapters for review
    chapter_batch_size: int = 5
    
    # Quality threshold that triggers a checkpoint
    quality_fail_threshold: float = 0.6
    
    # Timeout settings (0 = wait indefinitely)
    timeout_seconds: int = 0
    
    # Whether to save checkpoint history
    save_checkpoints: bool = True


class Config(BaseSettings):
    """Main configuration container for AI Author."""
    
    model_config = SettingsConfigDict(env_prefix="AI_AUTHOR_", extra="ignore")
    
    # Sub-configurations
    llm: LLMConfig = Field(default_factory=LLMConfig)
    planner: PlannerConfig = Field(default_factory=PlannerConfig)
    writer: WriterConfig = Field(default_factory=WriterConfig)
    evaluator: EvaluatorConfig = Field(default_factory=EvaluatorConfig)
    editor: EditorConfig = Field(default_factory=EditorConfig)
    story: StoryConfig = Field(default_factory=StoryConfig)
    knowledge: KnowledgeConfig = Field(default_factory=KnowledgeConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    checkpoints: CheckpointConfigSettings = Field(default_factory=CheckpointConfigSettings)
    
    # Global settings
    data_dir: Path = Field(default_factory=lambda: Path("./data"))
    auto_save_interval: int = 300  # seconds
    log_level: str = "INFO"
    debug_mode: bool = False
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Ensure data directories exist
        self._ensure_directories()
    
    def _ensure_directories(self):
        """Create necessary data directories."""
        directories = [
            self.data_dir,
            self.data_dir / "stories",
            self.data_dir / "exports",
            self.data_dir / "checkpoints",
            self.data_dir / "knowledge",
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        """Load configuration from YAML file."""
        import yaml
        
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)
    
    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        return cls()
    
    def save_yaml(self, path: Union[str, Path]):
        """Save configuration to YAML file."""
        import yaml
        
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False)


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get or create the global configuration instance."""
    global _config
    if _config is None:
        _config = Config()
    return _config


def set_config(config: Config):
    """Set the global configuration instance."""
    global _config
    _config = config
