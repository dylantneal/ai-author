# AI Author - Autonomous Book Series Writing System

An autonomous AI-powered system that plans, writes, and revises entire book series with minimal human guidance while maintaining consistency, coherence, and high narrative quality.

## 🎯 Vision

Create an AI system that acts as a tireless, intelligent author capable of producing multi-novel sagas with human-level coherence, creativity, and consistency.

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           AI AUTHOR SYSTEM                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐               │
│  │   PLANNER    │───▶│   WRITER     │───▶│  EVALUATOR   │               │
│  │    Agent     │    │    Agent     │    │    Agent     │               │
│  └──────────────┘    └──────────────┘    └──────┬───────┘               │
│         │                   │                    │                       │
│         │                   │                    ▼                       │
│         │                   │            ┌──────────────┐               │
│         │                   │            │    EDITOR    │               │
│         │                   │            │    Agent     │               │
│         │                   │            └──────┬───────┘               │
│         │                   │                    │                       │
│         ▼                   ▼                    ▼                       │
│  ┌─────────────────────────────────────────────────────────────┐        │
│  │                    KNOWLEDGE LAYER                           │        │
│  │  ┌─────────────────┐         ┌──────────────────────────┐   │        │
│  │  │ Knowledge Graph │         │  Vector Embedding Store  │   │        │
│  │  │  (Story Canon)  │         │   (Semantic Retrieval)   │   │        │
│  │  └─────────────────┘         └──────────────────────────┘   │        │
│  └─────────────────────────────────────────────────────────────┘        │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────┐        │
│  │                   STORY CRITIC AGENT                         │        │
│  │  • Premise Validation  • Character Depth  • Outline Quality │        │
│  │  • Emotional Impact    • Thematic Depth   • Reader Investment│        │
│  └─────────────────────────────────────────────────────────────┘        │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────┐        │
│  │                    USER INTERFACE                            │        │
│  │  • Progress Dashboard  • Story Bible Viewer  • Export Tools │        │
│  │  • Intervention Panel  • Version History     • Summaries    │        │
│  └─────────────────────────────────────────────────────────────┘        │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
ai_author/
├── core/
│   ├── __init__.py
│   ├── config.py              # Global configuration
│   ├── state.py               # State management & checkpointing
│   └── orchestrator.py        # Main pipeline orchestration
├── agents/
│   ├── __init__.py
│   ├── base_agent.py          # Base agent class
│   ├── planner.py             # Story Planning Agent
│   ├── writer.py              # Drafting/Writing Agent
│   ├── evaluator.py           # Critique & Consistency Agent
│   ├── editor.py              # Revision Agent
│   └── story_critic.py        # Quality Guardian Agent (NEW)
├── knowledge/
│   ├── __init__.py
│   ├── graph.py               # Knowledge Graph (story canon)
│   ├── embeddings.py          # Vector embedding store
│   └── memory.py              # Combined memory interface
├── models/
│   ├── __init__.py
│   ├── story.py               # Story, Book, Chapter models
│   ├── character.py           # Character models
│   ├── world.py               # World-building models
│   └── outline.py             # Outline & Plot models
├── ui/
│   └── app.py                 # Web interface (FastAPI)
├── export/
│   ├── pdf.py                 # PDF generation
│   ├── epub.py                # ePub generation
│   └── markdown.py            # Markdown export
├── prompts/
│   └── templates.py           # Prompt templates
└── cli.py                     # Command-line interface
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/example/ai-author.git
cd ai-author

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Configuration

```bash
# Copy example environment file
cp env.example .env

# Edit .env with your API key
OPENAI_API_KEY=sk-your-api-key-here
```

### Running

#### Command Line

```bash
# Create a new story
ai-author create --title "The Crimson Throne" \
                 --prompt "A world where vampires rule from obsidian towers..." \
                 --genre fantasy \
                 --tone grimdark

# Run the pipeline
ai-author run <story-id>

# Check status
ai-author status <story-id>

# Export to markdown
ai-author export <story-id> --format markdown

# Start web interface
ai-author serve
```

#### Python API

```python
from ai_author import AIAuthor

author = AIAuthor()

# Create a new story
story = await author.create_story(
    title="The Crimson Throne",
    initial_prompt="A world where vampires rule from obsidian towers...",
    genre="dark fantasy",
    tone="grimdark",
    num_books=3
)

# Run the autonomous pipeline
await author.run(story)

# Export the manuscript
content = await author.export_manuscript(book_number=1, format="markdown")
```

#### Web Interface

```bash
ai-author serve --port 8000
```

Then open http://localhost:8000 in your browser.

## 📚 Key Features

### 1. **Extensive Planning & World-Building**
- Snowflake Method story development
- Automated character profile generation
- World lore and magic system creation
- Multi-book arc planning

### 2. **High-Quality Narrative Generation**
- Chapter-by-chapter drafting with context awareness
- Style and tone customization
- Semantic context retrieval for consistency

### 3. **Self-Evaluation & Quality Assurance**
- Plot coherence checking
- Character consistency validation
- Continuity verification against knowledge graph
- Style and pacing analysis

### 4. **Iterative Revision**
- Targeted edits for minor issues
- Holistic rewrites for major problems
- Quality polish passes

### 5. **Knowledge Management**
- Knowledge Graph for canonical story facts
- Vector embeddings for semantic search
- Version tracking with provisional/canon status

### 6. **User Interaction**
- Real-time progress dashboard
- Story intervention and steering
- Summaries and reports
- PDF/ePub/Markdown export

## 🔧 Configuration

See `config.example.yaml` for all configuration options:

```yaml
llm:
  provider: "openai"
  model: "gpt-4-turbo-preview"
  temperature: 0.8

story:
  max_chapters_per_book: 30
  target_words_per_chapter: 3000

agents:
  planner:
    max_planning_iterations: 5
  writer:
    chunk_size: 2000
  evaluator:
    consistency_threshold: 0.9
  editor:
    max_revision_passes: 3
```

## 📖 How It Works

### Phase 1: Planning (with Quality Gates)
1. **Expand Premise** - Use Snowflake Method to expand initial idea
   - ✓ Premise quality validation with emotional/thematic checks
2. **World Building** - Create locations, factions, magic systems
   - ✓ World coherence validation
3. **Character Development** - Generate detailed character profiles
   - ✓ Character authenticity validation for major roles
4. **Outlining** - Create series and book outlines with chapter breakdowns
   - ✓ Outline structure and emotional arc validation

### Phase 2: Writing (with Pre-Writing Validation)
For each chapter:
1. **Chapter Plan Validation** - Critique chapter outline before writing
2. **Context Assembly** - Gather relevant context from memory
3. **Draft Generation** - Write chapter following outline
4. **Evaluation** - Check quality, consistency, emotional impact, thematic resonance
5. **Revision** - Fix issues with special focus on emotional/thematic depth
6. **Finalization** - Mark as canon, update knowledge graph

### Phase 3: Continuous Operation
- Auto-save checkpoints
- Resume from interruptions
- User interventions at any point
- Export at any time

## 🎯 Quality Assurance System

AI Author includes a comprehensive **Quality Assurance System** that ensures emotionally impactful, thematically resonant stories through iterative feedback at every stage.

### Story Critic Agent

The **StoryCriticAgent** evaluates story elements at ALL stages, not just after writing:

- **Premise Evaluation** - Catches weak foundations before development
  - Emotional hook assessment
  - Thematic depth analysis
  - Stakes and conflict evaluation
  - "So What?" test for reader investment

- **Character Validation** - Ensures authentic, compelling characters
  - Psychological authenticity scoring
  - Arc potential assessment
  - Internal conflict depth
  - "Feels like a real person" test

- **Outline Critique** - Validates story structure before writing
  - Emotional journey mapping
  - Theme integration checking
  - Pacing effectiveness analysis
  - "Ending is earned" validation

- **Chapter Plan Validation** - Pre-writing quality gate
  - Purpose and necessity check
  - Emotional beat validation
  - Connection flow assessment

### Enhanced Evaluation

The **EvaluatorAgent** now weights emotional and thematic quality heavily:

| Category | Weight |
|----------|--------|
| Emotional Impact | 40% |
| Thematic Resonance | 25% |
| Technical Quality | 20% |
| Consistency | 15% |

New evaluation dimensions:
- **Emotional Authenticity** - Are emotions earned, not manipulated?
- **Character Interiority** - Do we feel the character's inner life?
- **Reader Investment** - Will readers care what happens?
- **Thematic Subtlety** - Is theme shown through action, not told?
- **Universal Truth** - Does it touch on real human experience?
- **Page-Turner Score** - Would you keep reading?
- **DNF Risk Points** - Where might readers put the book down?

### Iterative Improvement

Quality gates trigger iterative improvement loops:

```
1. Generate element (premise/character/outline)
2. Critique with StoryCritic
3. If below threshold:
   - Provide specific feedback
   - Regenerate with improvements
   - Re-critique
4. Repeat until quality passes or max iterations
5. Proceed with warning if still below threshold
```

### Quality Thresholds

| Element | Minimum Score | Max Iterations |
|---------|--------------|----------------|
| Premise | 0.70 | 3 |
| Major Characters | 0.65 | 2 |
| Book Outline | 0.70 | 2 |
| Chapter Plan | 0.65 | 1 |

## 🛠️ Development

```bash
# Install dev dependencies
pip install -r requirements.txt

# Run tests
pytest

# Format code
black ai_author/
```

## 📜 License

MIT License - see LICENSE file

## 🙏 Acknowledgments

Inspired by:
- [SAGA Project](https://reddit.com/r/LocalLLaMA) - Multi-agent novel writing with knowledge graphs
- Research on KG-assisted storytelling
- The Snowflake Method by Randy Ingermanson
