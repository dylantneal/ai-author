"""
Web Interface for AI Author.

Provides a real-time dashboard for monitoring and controlling
the autonomous writing process.
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from ai_author.core.config import Config, get_config
from ai_author.core.orchestrator import AIAuthor, PipelineEvent


# Global state
_author: Optional[AIAuthor] = None
_websocket_clients: list[WebSocket] = []


class StoryCreateRequest(BaseModel):
    """Request model for creating a new story."""
    title: str
    initial_prompt: str
    genre: str = "fantasy"
    tone: str = "epic"
    num_books: int = 1
    style: Optional[str] = None


class InterventionRequest(BaseModel):
    """Request model for user intervention."""
    instruction: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for the FastAPI app."""
    global _author
    config = get_config()
    _author = AIAuthor(config=config)
    
    # Register event handler for WebSocket broadcasts
    _author.on_event(broadcast_event)
    
    yield
    
    # Cleanup
    if _author and _author._is_running:
        _author.pause()


def create_app() -> FastAPI:
    """Create the FastAPI application."""
    app = FastAPI(
        title="AI Author",
        description="Autonomous AI-Powered Book Series Author",
        version="0.1.0",
        lifespan=lifespan,
    )
    
    # Set up static files and templates
    static_dir = Path(__file__).parent / "static"
    templates_dir = Path(__file__).parent / "templates"
    
    static_dir.mkdir(exist_ok=True)
    templates_dir.mkdir(exist_ok=True)
    
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    
    templates = Jinja2Templates(directory=str(templates_dir))
    
    # ==================== HTML Routes ====================
    
    @app.get("/", response_class=HTMLResponse)
    async def dashboard(request: Request):
        """Main dashboard page."""
        # Return inline HTML for now (templates can be added later)
        return HTMLResponse(content=get_dashboard_html())
    
    # ==================== API Routes ====================
    
    @app.get("/api/status")
    async def get_status():
        """Get current system status."""
        if not _author:
            return {"status": "not_initialized"}
        return _author.get_progress()
    
    @app.post("/api/story/create")
    async def create_story(request: StoryCreateRequest):
        """Create a new story."""
        if not _author:
            raise HTTPException(status_code=500, detail="Author not initialized")
        
        story = await _author.create_story(
            title=request.title,
            initial_prompt=request.initial_prompt,
            genre=request.genre,
            tone=request.tone,
            num_books=request.num_books,
            style=request.style,
        )
        
        return {
            "status": "created",
            "story_id": story.story_id,
            "title": story.title,
        }
    
    @app.post("/api/story/load/{story_id}")
    async def load_story(story_id: str):
        """Load an existing story."""
        if not _author:
            raise HTTPException(status_code=500, detail="Author not initialized")
        
        story = await _author.load_story(story_id)
        if not story:
            raise HTTPException(status_code=404, detail=f"Story '{story_id}' not found")
        
        return {
            "status": "loaded",
            "story_id": story.story_id,
            "title": story.title,
            "phase": _author._state_manager.state.current_phase.value if _author._state_manager else "unknown",
        }
    
    @app.get("/api/stories")
    async def list_stories():
        """List all available stories."""
        if not _author:
            raise HTTPException(status_code=500, detail="Author not initialized")
        
        stories_dir = _author.config.data_dir / "stories"
        stories = []
        
        if stories_dir.exists():
            for story_dir in stories_dir.iterdir():
                if story_dir.is_dir():
                    story_file = story_dir / "story.json"
                    if story_file.exists():
                        import json
                        with open(story_file, "r") as f:
                            data = json.load(f)
                        stories.append({
                            "story_id": story_dir.name,
                            "title": data.get("title", "Untitled"),
                            "genre": data.get("genre", ""),
                            "created_at": data.get("created_at", ""),
                            "is_complete": data.get("is_complete", False),
                            "word_count": data.get("total_word_count", 0),
                        })
        
        return {"stories": sorted(stories, key=lambda x: x.get("created_at", ""), reverse=True)}
    
    @app.post("/api/story/run")
    async def run_story():
        """Start or resume the writing pipeline."""
        if not _author or not _author._story:
            raise HTTPException(status_code=400, detail="No story loaded")
        
        # Run in background task
        asyncio.create_task(_author.run())
        
        return {"status": "started"}
    
    @app.post("/api/story/pause")
    async def pause_story():
        """Pause the running pipeline."""
        if not _author:
            raise HTTPException(status_code=500, detail="Author not initialized")
        
        _author.pause()
        return {"status": "paused"}
    
    @app.post("/api/story/resume")
    async def resume_story():
        """Resume a paused pipeline."""
        if not _author:
            raise HTTPException(status_code=500, detail="Author not initialized")
        
        _author.resume()
        asyncio.create_task(_author.run())
        return {"status": "resumed"}
    
    @app.get("/api/story/{story_id}")
    async def get_story(story_id: str):
        """Get story details."""
        if not _author or not _author._story:
            raise HTTPException(status_code=404, detail="Story not found")
        
        if _author._story.story_id != story_id:
            raise HTTPException(status_code=404, detail="Story not found")
        
        return _author._story.model_dump(mode="json")
    
    @app.get("/api/story/{story_id}/chapters")
    async def get_chapters(story_id: str, book_number: int = 1):
        """Get chapter summaries."""
        if not _author:
            raise HTTPException(status_code=500, detail="Author not initialized")
        
        return _author.get_chapter_summaries(book_number)
    
    @app.get("/api/story/{story_id}/characters")
    async def get_characters(story_id: str):
        """Get character summaries."""
        if not _author:
            raise HTTPException(status_code=500, detail="Author not initialized")
        
        return _author.get_character_summaries()
    
    @app.get("/api/story/{story_id}/outline")
    async def get_outline(story_id: str):
        """Get the story outline."""
        if not _author or not _author._outline:
            raise HTTPException(status_code=404, detail="Outline not found")
        
        return _author._outline.model_dump(mode="json")
    
    @app.get("/api/story/{story_id}/world")
    async def get_world(story_id: str):
        """Get world-building information."""
        if not _author or not _author._world:
            raise HTTPException(status_code=404, detail="World not found")
        
        return _author._world.model_dump(mode="json")
    
    @app.post("/api/story/{story_id}/intervene")
    async def intervene(story_id: str, request: InterventionRequest):
        """Submit a user intervention."""
        if not _author:
            raise HTTPException(status_code=500, detail="Author not initialized")
        
        await _author.intervene(request.instruction)
        return {"status": "intervention_logged"}
    
    @app.get("/api/story/{story_id}/export/{format}")
    async def export_story(story_id: str, format: str, book_number: int = 1):
        """Export the story in the specified format."""
        if not _author:
            raise HTTPException(status_code=500, detail="Author not initialized")
        
        if format == "markdown":
            content = await _author.export_manuscript(book_number, "markdown")
            return {"content": content, "format": "markdown"}
        elif format == "pdf":
            # TODO: Implement PDF export
            raise HTTPException(status_code=501, detail="PDF export not yet implemented")
        else:
            raise HTTPException(status_code=400, detail=f"Unknown format: {format}")
    
    @app.get("/api/memory/stats")
    async def get_memory_stats():
        """Get memory system statistics."""
        if not _author or not _author._memory:
            return {"status": "no_memory"}
        
        return _author._memory.get_statistics()
    
    # ==================== Content Viewing Routes ====================
    
    @app.get("/api/content/overview")
    async def get_content_overview():
        """Get a complete overview of all story content."""
        if not _author or not _author._story:
            return {"status": "no_story", "message": "No story loaded"}
        
        story = _author._story
        result = {
            "story": {
                "title": story.title,
                "series_name": story.series_name,
                "genre": story.genre,
                "tone": story.tone,
                "premise": story.series_premise,
                "central_conflict": story.central_conflict,
                "one_sentence": story.one_sentence_summary,
                "one_paragraph": story.one_paragraph_summary,
                "total_books": story.total_planned_books,
                "books_written": len(story.books),
                "total_words": story.total_word_count,
            },
            "has_world": _author._world is not None,
            "has_outline": _author._outline is not None,
            "has_characters": _author._characters is not None and len(_author._characters) > 0,
        }
        return result
    
    @app.get("/api/content/world")
    async def get_world_content():
        """Get detailed world-building content."""
        if not _author or not _author._world:
            return {"status": "no_world", "locations": [], "factions": [], "magic_systems": []}
        
        world = _author._world
        return {
            "name": world.name,
            "description": world.description,
            "world_type": world.world_type,
            "technology_level": world.technology_level,
            "aesthetic": world.aesthetic,
            "locations": [
                {
                    "id": loc.location_id,
                    "name": loc.name,
                    "type": loc.location_type.value if loc.location_type else "other",
                    "description": loc.description,
                    "atmosphere": loc.atmosphere,
                    "notable_features": loc.notable_features,
                }
                for loc in world.locations.values()
            ],
            "factions": [
                {
                    "id": fac.faction_id,
                    "name": fac.name,
                    "description": fac.description,
                    "motto": fac.motto,
                    "primary_goal": fac.primary_goal,
                }
                for fac in world.factions.values()
            ],
            "magic_systems": [
                {
                    "id": mag.system_id,
                    "name": mag.name,
                    "description": mag.description,
                    "hard_rules": mag.hard_rules,
                    "costs": mag.costs,
                    "limitations": mag.limitations,
                }
                for mag in world.magic_systems.values()
            ],
        }
    
    @app.get("/api/content/characters")
    async def get_characters_content():
        """Get detailed character profiles."""
        if not _author or not _author._characters:
            return {"characters": []}
        
        return {
            "characters": [
                {
                    "id": char.character_id,
                    "name": char.name,
                    "full_name": char.full_name,
                    "role": char.role.value if char.role else "supporting",
                    "age": char.age,
                    "occupation": char.occupation,
                    "personality_summary": char.personality_summary,
                    "personality_traits": char.personality_traits,
                    "motivation": char.motivation,
                    "internal_conflict": char.internal_conflict,
                    "wound": char.wound,
                    "backstory": char.backstory,
                    "physical_description": char.physical_description,
                    "speech_patterns": char.speech_patterns,
                    "status": char.status.value if char.status else "alive",
                    "arc": {
                        "starting_state": char.arc.starting_state if char.arc else "",
                        "ending_state": char.arc.ending_state if char.arc else "",
                        "transformation_catalyst": char.arc.transformation_catalyst if char.arc else "",
                    } if char.arc else None,
                }
                for char in _author._characters.values()
            ]
        }
    
    @app.get("/api/content/outline")
    async def get_outline_content():
        """Get detailed story outline."""
        if not _author or not _author._outline:
            return {"status": "no_outline", "series": None, "books": []}
        
        outline = _author._outline
        return {
            "series": {
                "name": outline.series_name,
                "one_sentence": outline.one_sentence,
                "one_paragraph": outline.one_paragraph,
                "central_conflict": outline.central_conflict,
                "themes": outline.overarching_themes,
                "mysteries": outline.mysteries,
                "total_books": outline.total_planned_books,
            },
            "books": [
                {
                    "book_number": book.book_number,
                    "title": book.title,
                    "premise": book.one_paragraph,
                    "inciting_incident": book.inciting_incident,
                    "midpoint": book.midpoint,
                    "climax": book.climax,
                    "resolution": book.resolution,
                    "chapters": [
                        {
                            "chapter_number": ch.chapter_number,
                            "title": ch.title,
                            "summary": ch.one_sentence_summary,
                            "events": ch.events,
                            "pov_character": ch.pov_character_id,
                            "pacing": ch.pacing,
                            "opening_hook": ch.opening_hook,
                            "closing_hook": ch.closing_hook,
                        }
                        for ch in book.chapter_outlines
                    ],
                }
                for book in outline.book_outlines
            ],
        }
    
    @app.get("/api/content/chapters/{book_number}")
    async def get_chapters_content(book_number: int):
        """Get full chapter content for a book."""
        if not _author or not _author._story:
            return {"chapters": []}
        
        book = _author._story.get_book(book_number)
        if not book:
            return {"chapters": []}
        
        return {
            "book_title": book.title,
            "book_number": book_number,
            "chapters": [
                {
                    "chapter_number": ch.chapter_number,
                    "title": ch.title,
                    "content": ch.content,
                    "summary": ch.summary,
                    "word_count": ch.word_count,
                    "status": ch.status.value if ch.status else "provisional",
                    "quality_score": ch.quality_score,
                    "revision_count": ch.revision_count,
                }
                for ch in book.chapters
            ],
        }
    
    @app.get("/api/content/chapter/{book_number}/{chapter_number}")
    async def get_single_chapter(book_number: int, chapter_number: int):
        """Get a single chapter's full content."""
        if not _author or not _author._story:
            raise HTTPException(status_code=404, detail="No story loaded")
        
        book = _author._story.get_book(book_number)
        if not book:
            raise HTTPException(status_code=404, detail="Book not found")
        
        chapter = book.get_chapter(chapter_number)
        if not chapter:
            raise HTTPException(status_code=404, detail="Chapter not found")
        
        return {
            "book_number": book_number,
            "book_title": book.title,
            "chapter_number": chapter.chapter_number,
            "title": chapter.title,
            "content": chapter.content,
            "summary": chapter.summary,
            "word_count": chapter.word_count,
            "status": chapter.status.value if chapter.status else "provisional",
            "quality_score": chapter.quality_score,
            "revision_count": chapter.revision_count,
            "evaluation_feedback": chapter.evaluation_feedback,
        }
    
    # ==================== WebSocket ====================
    
    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        """WebSocket for real-time updates."""
        await websocket.accept()
        _websocket_clients.append(websocket)
        
        try:
            while True:
                # Keep connection alive and receive messages
                data = await websocket.receive_text()
                
                # Handle incoming messages (e.g., commands)
                try:
                    message = json.loads(data)
                    if message.get("type") == "ping":
                        await websocket.send_json({"type": "pong"})
                except json.JSONDecodeError:
                    pass
                    
        except WebSocketDisconnect:
            _websocket_clients.remove(websocket)
    
    return app


def broadcast_event(event: PipelineEvent):
    """Broadcast an event to all WebSocket clients."""
    event_data = {
        "type": "event",
        "event_type": event.event_type,
        "phase": event.phase,
        "message": event.message,
        "data": event.data,
        "timestamp": event.timestamp.isoformat() if event.timestamp else None,
    }
    
    for client in _websocket_clients:
        try:
            asyncio.create_task(client.send_json(event_data))
        except Exception:
            pass  # Client disconnected


def get_dashboard_html() -> str:
    """Return the dashboard HTML with enhanced pipeline visualization."""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Author - Dashboard</title>
    <style>
        :root {
            --bg-primary: #0a0a0f;
            --bg-secondary: #12121a;
            --bg-tertiary: #1a1a25;
            --text-primary: #e8e6e3;
            --text-secondary: #a0a0a0;
            --accent: #6366f1;
            --accent-glow: rgba(99, 102, 241, 0.3);
            --success: #10b981;
            --warning: #f59e0b;
            --error: #ef4444;
            --border: #2a2a35;
            --planning: #8b5cf6;
            --world: #06b6d4;
            --character: #ec4899;
            --outlining: #f59e0b;
            --drafting: #10b981;
            --evaluating: #3b82f6;
            --revising: #f97316;
            --finalizing: #22c55e;
        }
        
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: 'Crimson Pro', 'Georgia', serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            line-height: 1.6;
        }
        
        .container { max-width: 1600px; margin: 0 auto; padding: 1.5rem; }
        
        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 1.5rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid var(--border);
        }
        
        h1 {
            font-size: 2rem;
            font-weight: 300;
            letter-spacing: 0.05em;
            background: linear-gradient(135deg, var(--accent), #a855f7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        .status-indicator {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.875rem;
        }
        
        .status-dot {
            width: 12px;
            height: 12px;
            border-radius: 50%;
        }
        
        .status-dot.idle { background: var(--text-secondary); }
        .status-dot.running { background: var(--success); animation: pulse 1.5s infinite; }
        .status-dot.paused { background: var(--warning); }
        .status-dot.error { background: var(--error); }
        
        @keyframes pulse {
            0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.4); }
            50% { box-shadow: 0 0 0 10px transparent; }
        }
        
        .actions {
            display: flex;
            gap: 0.75rem;
            margin-bottom: 1.5rem;
            flex-wrap: wrap;
        }
        
        button {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.8rem;
            padding: 0.6rem 1.2rem;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.2s;
        }
        
        .btn-primary { background: var(--accent); color: white; }
        .btn-primary:hover { background: #4f46e5; box-shadow: 0 0 20px var(--accent-glow); }
        .btn-secondary { background: var(--bg-tertiary); color: var(--text-primary); border: 1px solid var(--border); }
        .btn-secondary:hover { background: var(--bg-secondary); }
        .btn-secondary:disabled { opacity: 0.5; cursor: not-allowed; }
        
        /* Pipeline Tracker */
        .pipeline-tracker {
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
        }
        
        .pipeline-tracker h2 {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--text-secondary);
            margin-bottom: 1rem;
        }
        
        .pipeline-stages {
            display: flex;
            justify-content: space-between;
            position: relative;
            padding: 0 1rem;
        }
        
        .pipeline-stages::before {
            content: '';
            position: absolute;
            top: 20px;
            left: 2rem;
            right: 2rem;
            height: 3px;
            background: var(--border);
            z-index: 0;
        }
        
        .pipeline-progress-line {
            position: absolute;
            top: 20px;
            left: 2rem;
            height: 3px;
            background: linear-gradient(90deg, var(--accent), #a855f7);
            z-index: 1;
            transition: width 0.5s ease-out;
        }
        
        .stage {
            display: flex;
            flex-direction: column;
            align-items: center;
            position: relative;
            z-index: 2;
            cursor: pointer;
            transition: transform 0.2s;
        }
        
        .stage:hover { transform: translateY(-2px); }
        
        .stage-icon {
            width: 40px;
            height: 40px;
            border-radius: 50%;
            background: var(--bg-tertiary);
            border: 3px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1rem;
            transition: all 0.3s;
        }
        
        .stage.completed .stage-icon {
            background: var(--success);
            border-color: var(--success);
            color: white;
        }
        
        .stage.active .stage-icon {
            background: var(--accent);
            border-color: var(--accent);
            color: white;
            animation: stagePulse 2s infinite;
        }
        
        @keyframes stagePulse {
            0%, 100% { box-shadow: 0 0 0 0 var(--accent-glow); }
            50% { box-shadow: 0 0 0 12px transparent; }
        }
        
        .stage-label {
            margin-top: 0.5rem;
            font-size: 0.7rem;
            font-family: 'JetBrains Mono', monospace;
            text-transform: uppercase;
            color: var(--text-secondary);
            text-align: center;
            max-width: 70px;
        }
        
        .stage.active .stage-label { color: var(--accent); font-weight: 600; }
        .stage.completed .stage-label { color: var(--success); }
        
        /* Main Layout */
        .main-grid {
            display: grid;
            grid-template-columns: 1fr 400px;
            gap: 1.5rem;
        }
        
        @media (max-width: 1200px) {
            .main-grid { grid-template-columns: 1fr; }
        }
        
        /* Current Activity Panel */
        .activity-panel {
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
        }
        
        .activity-header {
            padding: 1rem 1.5rem;
            background: var(--bg-tertiary);
            border-bottom: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .activity-header h2 {
            font-size: 0.875rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--text-secondary);
        }
        
        .activity-badge {
            padding: 0.25rem 0.75rem;
            border-radius: 20px;
            font-size: 0.7rem;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 600;
            text-transform: uppercase;
        }
        
        .activity-badge.planning { background: rgba(139, 92, 246, 0.2); color: var(--planning); }
        .activity-badge.world_building { background: rgba(6, 182, 212, 0.2); color: var(--world); }
        .activity-badge.character_development { background: rgba(236, 72, 153, 0.2); color: var(--character); }
        .activity-badge.outlining { background: rgba(245, 158, 11, 0.2); color: var(--outlining); }
        .activity-badge.drafting { background: rgba(16, 185, 129, 0.2); color: var(--drafting); }
        .activity-badge.evaluating { background: rgba(59, 130, 246, 0.2); color: var(--evaluating); }
        .activity-badge.revising { background: rgba(249, 115, 22, 0.2); color: var(--revising); }
        .activity-badge.finalizing { background: rgba(34, 197, 94, 0.2); color: var(--finalizing); }
        
        .activity-content {
            padding: 1.5rem;
        }
        
        .current-action {
            font-size: 1.25rem;
            margin-bottom: 1rem;
            min-height: 2rem;
        }
        
        .current-action .typing-indicator {
            display: inline-flex;
            gap: 4px;
        }
        
        .current-action .typing-indicator span {
            width: 6px;
            height: 6px;
            background: var(--accent);
            border-radius: 50%;
            animation: typing 1.4s infinite;
        }
        
        .current-action .typing-indicator span:nth-child(2) { animation-delay: 0.2s; }
        .current-action .typing-indicator span:nth-child(3) { animation-delay: 0.4s; }
        
        @keyframes typing {
            0%, 60%, 100% { transform: translateY(0); opacity: 0.4; }
            30% { transform: translateY(-6px); opacity: 1; }
        }
        
        .stage-details {
            background: var(--bg-tertiary);
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1rem;
        }
        
        .stage-details h3 {
            font-size: 0.75rem;
            text-transform: uppercase;
            color: var(--text-secondary);
            margin-bottom: 0.5rem;
        }
        
        .detail-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 1rem;
        }
        
        .detail-item {
            text-align: center;
        }
        
        .detail-value {
            font-size: 1.5rem;
            font-weight: 600;
            color: var(--accent);
        }
        
        .detail-label {
            font-size: 0.7rem;
            color: var(--text-secondary);
            text-transform: uppercase;
        }
        
        /* Progress Bars */
        .chapter-progress {
            margin-top: 1rem;
        }
        
        .chapter-progress-item {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.5rem;
            font-size: 0.8rem;
        }
        
        .chapter-progress-item .chapter-num {
            width: 60px;
            color: var(--text-secondary);
            font-family: 'JetBrains Mono', monospace;
        }
        
        .chapter-progress-bar {
            flex: 1;
            height: 6px;
            background: var(--bg-primary);
            border-radius: 3px;
            overflow: hidden;
        }
        
        .chapter-progress-fill {
            height: 100%;
            border-radius: 3px;
            transition: width 0.3s;
        }
        
        .chapter-progress-fill.outlined { background: var(--outlining); width: 25%; }
        .chapter-progress-fill.drafting { background: var(--drafting); width: 50%; }
        .chapter-progress-fill.evaluating { background: var(--evaluating); width: 75%; }
        .chapter-progress-fill.finalized { background: var(--success); width: 100%; }
        
        .chapter-status {
            width: 70px;
            font-size: 0.65rem;
            text-transform: uppercase;
            color: var(--text-secondary);
            text-align: right;
        }
        
        /* Event Log */
        .event-log {
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 12px;
            display: flex;
            flex-direction: column;
            max-height: 600px;
        }
        
        .event-log-header {
            padding: 1rem 1.5rem;
            border-bottom: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .event-log-header h2 {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--text-secondary);
        }
        
        .filter-tabs {
            display: flex;
            gap: 0.5rem;
        }
        
        .filter-tab {
            padding: 0.25rem 0.5rem;
            font-size: 0.65rem;
            border-radius: 4px;
            background: transparent;
            color: var(--text-secondary);
            border: 1px solid transparent;
            cursor: pointer;
        }
        
        .filter-tab.active {
            background: var(--bg-tertiary);
            border-color: var(--border);
            color: var(--text-primary);
        }
        
        .event-list {
            flex: 1;
            overflow-y: auto;
            padding: 0.75rem;
        }
        
        .event {
            padding: 0.6rem 0.75rem;
            margin-bottom: 0.4rem;
            border-radius: 6px;
            background: var(--bg-tertiary);
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            border-left: 3px solid var(--border);
            transition: all 0.2s;
        }
        
        .event:hover { background: var(--bg-primary); }
        
        .event.planning { border-left-color: var(--planning); }
        .event.world_building { border-left-color: var(--world); }
        .event.character_development { border-left-color: var(--character); }
        .event.outlining { border-left-color: var(--outlining); }
        .event.drafting { border-left-color: var(--drafting); }
        .event.evaluating { border-left-color: var(--evaluating); }
        .event.revising { border-left-color: var(--revising); }
        .event.finalizing { border-left-color: var(--finalizing); }
        .event.system { border-left-color: var(--accent); }
        
        .event-header {
            display: flex;
            justify-content: space-between;
            margin-bottom: 0.25rem;
        }
        
        .event-phase {
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.65rem;
        }
        
        .event.planning .event-phase { color: var(--planning); }
        .event.world_building .event-phase { color: var(--world); }
        .event.character_development .event-phase { color: var(--character); }
        .event.outlining .event-phase { color: var(--outlining); }
        .event.drafting .event-phase { color: var(--drafting); }
        .event.evaluating .event-phase { color: var(--evaluating); }
        .event.revising .event-phase { color: var(--revising); }
        .event.finalizing .event-phase { color: var(--finalizing); }
        .event.system .event-phase { color: var(--accent); }
        
        .event-time {
            color: var(--text-secondary);
            font-size: 0.65rem;
        }
        
        .event-message {
            color: var(--text-primary);
            line-height: 1.4;
        }
        
        /* Story Info Cards */
        .info-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1rem;
            margin-bottom: 1.5rem;
        }
        
        .info-card {
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 1rem;
        }
        
        .info-card h3 {
            font-size: 0.65rem;
            text-transform: uppercase;
            color: var(--text-secondary);
            margin-bottom: 0.5rem;
        }
        
        .info-card .value {
            font-size: 1.25rem;
            font-weight: 600;
        }
        
        .info-card .sub {
            font-size: 0.75rem;
            color: var(--text-secondary);
        }
        
        /* Modal Styles */
        .modal {
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.85);
            justify-content: center;
            align-items: center;
            z-index: 1000;
        }
        
        .modal.active { display: flex; }
        
        .modal-content {
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 2rem;
            width: 90%;
            max-width: 550px;
            max-height: 90vh;
            overflow-y: auto;
        }
        
        .modal-content h2 { margin-bottom: 1.5rem; }
        
        .form-group { margin-bottom: 1.25rem; }
        
        .form-group label {
            display: block;
            margin-bottom: 0.5rem;
            font-size: 0.8rem;
            color: var(--text-secondary);
        }
        
        .form-group input,
        .form-group textarea,
        .form-group select {
            width: 100%;
            padding: 0.75rem;
            background: var(--bg-tertiary);
            border: 1px solid var(--border);
            border-radius: 6px;
            color: var(--text-primary);
            font-family: inherit;
            font-size: 0.95rem;
        }
        
        .form-group textarea { min-height: 100px; resize: vertical; }
        
        .form-row {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 1rem;
        }
        
        /* Story List Styles */
        .story-list {
            max-height: 400px;
            overflow-y: auto;
        }
        
        .story-list-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 1rem;
            background: var(--bg-tertiary);
            border: 1px solid var(--border);
            border-radius: 8px;
            margin-bottom: 0.75rem;
            cursor: pointer;
            transition: all 0.2s;
        }
        
        .story-list-item:hover {
            background: var(--bg-primary);
            border-color: var(--accent);
            box-shadow: 0 0 12px var(--accent-glow);
        }
        
        .story-list-info h4 {
            margin-bottom: 0.25rem;
            color: var(--text-primary);
        }
        
        .story-list-info .meta {
            font-size: 0.75rem;
            color: var(--text-secondary);
        }
        
        .story-list-status {
            font-size: 0.8rem;
            color: var(--text-secondary);
        }
        
        footer {
            text-align: center;
            padding: 1.5rem;
            color: var(--text-secondary);
            font-size: 0.75rem;
        }
        
        /* Content Tabs */
        .content-tabs {
            display: flex;
            gap: 0.5rem;
            margin-bottom: 1rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid var(--border);
            overflow-x: auto;
        }
        
        .content-tab {
            padding: 0.6rem 1.2rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.8rem;
            background: var(--bg-tertiary);
            color: var(--text-secondary);
            border: 1px solid var(--border);
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.2s;
            white-space: nowrap;
        }
        
        .content-tab:hover {
            background: var(--bg-secondary);
            color: var(--text-primary);
        }
        
        .content-tab.active {
            background: var(--accent);
            color: white;
            border-color: var(--accent);
        }
        
        .content-panel {
            display: block;
        }
        
        .content-panel.hidden {
            display: none;
        }
        
        /* Reader Panel */
        .reader-panel {
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 12px;
            display: flex;
            flex-direction: column;
            height: 100%;
            min-height: 500px;
        }
        
        .reader-header {
            padding: 1rem 1.5rem;
            background: var(--bg-tertiary);
            border-bottom: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-shrink: 0;
        }
        
        .reader-header h2 {
            font-size: 1rem;
            font-weight: 600;
        }
        
        .chapter-nav {
            display: flex;
            gap: 0.5rem;
            align-items: center;
        }
        
        .chapter-nav select {
            padding: 0.4rem 0.75rem;
            background: var(--bg-primary);
            border: 1px solid var(--border);
            border-radius: 4px;
            color: var(--text-primary);
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
        }
        
        .btn-sm {
            padding: 0.4rem 0.75rem !important;
            font-size: 0.7rem !important;
        }
        
        .reader-content {
            flex: 1;
            padding: 1.5rem;
            overflow-y: auto;
            max-height: 600px;
        }
        
        .reader-content.prose {
            font-family: 'Crimson Pro', Georgia, serif;
            font-size: 1.1rem;
            line-height: 1.8;
        }
        
        .reader-content.prose p {
            margin-bottom: 1rem;
            text-indent: 2rem;
        }
        
        .reader-content.prose p:first-of-type {
            text-indent: 0;
        }
        
        .empty-state {
            display: flex;
            align-items: center;
            justify-content: center;
            height: 200px;
            color: var(--text-secondary);
            font-style: italic;
        }
        
        /* Content Cards */
        .content-section {
            margin-bottom: 2rem;
        }
        
        .content-section h3 {
            font-size: 1.1rem;
            color: var(--accent);
            margin-bottom: 1rem;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid var(--border);
        }
        
        .content-card {
            background: var(--bg-tertiary);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1rem;
        }
        
        .content-card h4 {
            font-size: 1rem;
            margin-bottom: 0.5rem;
            color: var(--text-primary);
        }
        
        .content-card .meta {
            font-size: 0.75rem;
            color: var(--text-secondary);
            margin-bottom: 0.75rem;
            font-family: 'JetBrains Mono', monospace;
        }
        
        .content-card p {
            font-size: 0.9rem;
            color: var(--text-secondary);
            line-height: 1.6;
        }
        
        .content-card .traits {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.75rem;
        }
        
        .trait-tag {
            background: var(--bg-primary);
            padding: 0.2rem 0.6rem;
            border-radius: 20px;
            font-size: 0.7rem;
            color: var(--accent);
            font-family: 'JetBrains Mono', monospace;
        }
        
        /* Chapter in reader */
        .chapter-header {
            text-align: center;
            margin-bottom: 2rem;
            padding-bottom: 1.5rem;
            border-bottom: 1px solid var(--border);
        }
        
        .chapter-header h3 {
            font-size: 1.5rem;
            color: var(--text-primary);
            margin-bottom: 0.5rem;
        }
        
        .chapter-header .chapter-meta {
            font-size: 0.8rem;
            color: var(--text-secondary);
            font-family: 'JetBrains Mono', monospace;
        }
        
        .chapter-status-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 20px;
            font-size: 0.65rem;
            font-family: 'JetBrains Mono', monospace;
            text-transform: uppercase;
            margin-left: 0.5rem;
        }
        
        .chapter-status-badge.provisional { background: rgba(245, 158, 11, 0.2); color: var(--warning); }
        .chapter-status-badge.reviewed { background: rgba(59, 130, 246, 0.2); color: var(--evaluating); }
        .chapter-status-badge.canon { background: rgba(16, 185, 129, 0.2); color: var(--success); }
        
        /* Live Content Preview */
        .content-preview {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.1), rgba(139, 92, 246, 0.1));
            border: 1px solid var(--accent);
            border-radius: 12px;
            padding: 1.25rem;
            margin-bottom: 1rem;
            animation: previewGlow 2s ease-in-out infinite alternate;
        }
        
        @keyframes previewGlow {
            from { box-shadow: 0 0 5px var(--accent-glow); }
            to { box-shadow: 0 0 20px var(--accent-glow); }
        }
        
        .content-preview-section h4 {
            font-size: 1.1rem;
            color: var(--accent);
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .preview-item {
            margin-bottom: 1rem;
        }
        
        .preview-item:last-child {
            margin-bottom: 0;
        }
        
        .preview-item label {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            color: var(--text-secondary);
            display: block;
            margin-bottom: 0.35rem;
            letter-spacing: 0.05em;
        }
        
        .preview-item p {
            color: var(--text-primary);
            line-height: 1.6;
            margin: 0;
        }
        
        .preview-item p.highlight {
            font-size: 1.1rem;
            font-weight: 500;
            color: var(--text-primary);
            font-style: italic;
        }
        
        .preview-item .meta {
            font-size: 0.8rem;
            color: var(--text-secondary);
            font-family: 'JetBrains Mono', monospace;
        }
        
        /* Outline tree */
        .outline-book {
            margin-bottom: 1.5rem;
        }
        
        .outline-book h4 {
            font-size: 1rem;
            color: var(--accent);
            margin-bottom: 0.75rem;
        }
        
        .outline-chapter {
            padding: 0.75rem;
            background: var(--bg-tertiary);
            border-left: 3px solid var(--border);
            margin-bottom: 0.5rem;
            border-radius: 0 6px 6px 0;
            cursor: pointer;
            transition: all 0.2s;
        }
        
        .outline-chapter:hover {
            background: var(--bg-primary);
            border-left-color: var(--accent);
        }
        
        .outline-chapter .ch-title {
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        
        .outline-chapter .ch-summary {
            font-size: 0.85rem;
            color: var(--text-secondary);
        }
    </style>
    <link href="https://fonts.googleapis.com/css2?family=Crimson+Pro:wght@300;400;600&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
</head>
<body>
    <div class="container">
        <header>
            <h1>AI Author</h1>
            <div class="status-indicator">
                <span class="status-dot idle" id="statusDot"></span>
                <span id="statusText">Idle</span>
            </div>
        </header>
        
        <div class="actions">
            <button class="btn-primary" id="newStoryBtn">+ New Story</button>
            <button class="btn-secondary" id="loadStoryBtn">📂 Load Story</button>
            <button class="btn-secondary" id="runBtn" disabled>▶ Run Pipeline</button>
            <button class="btn-secondary" id="pauseBtn" disabled>⏸ Pause</button>
            <button class="btn-secondary" id="exportBtn" disabled>↓ Export</button>
        </div>
        
        <!-- Pipeline Stage Tracker -->
        <div class="pipeline-tracker">
            <h2>Pipeline Stages</h2>
            <div class="pipeline-stages">
                <div class="pipeline-progress-line" id="pipelineProgress" style="width: 0%"></div>
                <div class="stage" data-stage="planning" id="stage-planning">
                    <div class="stage-icon">📋</div>
                    <div class="stage-label">Planning</div>
                </div>
                <div class="stage" data-stage="world_building" id="stage-world_building">
                    <div class="stage-icon">🌍</div>
                    <div class="stage-label">World Building</div>
                </div>
                <div class="stage" data-stage="character_development" id="stage-character_development">
                    <div class="stage-icon">👤</div>
                    <div class="stage-label">Characters</div>
                </div>
                <div class="stage" data-stage="outlining" id="stage-outlining">
                    <div class="stage-icon">📝</div>
                    <div class="stage-label">Outlining</div>
                </div>
                <div class="stage" data-stage="drafting" id="stage-drafting">
                    <div class="stage-icon">✍️</div>
                    <div class="stage-label">Drafting</div>
                </div>
                <div class="stage" data-stage="evaluating" id="stage-evaluating">
                    <div class="stage-icon">🔍</div>
                    <div class="stage-label">Evaluating</div>
                </div>
                <div class="stage" data-stage="revising" id="stage-revising">
                    <div class="stage-icon">✏️</div>
                    <div class="stage-label">Revising</div>
                </div>
                <div class="stage" data-stage="finalizing" id="stage-finalizing">
                    <div class="stage-icon">✅</div>
                    <div class="stage-label">Finalizing</div>
                </div>
                </div>
            </div>
            
        <!-- Info Cards -->
        <div class="info-grid">
            <div class="info-card">
                <h3>Current Story</h3>
                <div class="value" id="storyTitle">No story</div>
                <div class="sub" id="storyMeta">Create a new story to begin</div>
                    </div>
            <div class="info-card">
                <h3>Overall Progress</h3>
                <div class="value" id="overallProgress">0%</div>
                <div class="sub" id="progressMeta">—</div>
            </div>
            <div class="info-card">
                <h3>Word Count</h3>
                <div class="value" id="wordCount">0</div>
                <div class="sub" id="wordMeta">words written</div>
                </div>
            </div>
            
        <!-- Content Viewer Tabs -->
        <div class="content-tabs">
            <button class="content-tab active" data-content="activity">📊 Activity</button>
            <button class="content-tab" data-content="world">🌍 World</button>
            <button class="content-tab" data-content="characters">👤 Characters</button>
            <button class="content-tab" data-content="outline">📝 Outline</button>
            <button class="content-tab" data-content="chapters">📖 Chapters</button>
                </div>
        
        <!-- Main Content Grid -->
        <div class="main-grid">
            <!-- Activity Panel (default view) -->
            <div class="content-panel" id="panel-activity">
                <div class="activity-panel">
                    <div class="activity-header">
                        <h2>Current Activity</h2>
                        <span class="activity-badge" id="activityBadge">idle</span>
                    </div>
                    <div class="activity-content">
                        <div class="current-action" id="currentAction">
                            <span style="color: var(--text-secondary)">Waiting to start...</span>
            </div>
            
                        <!-- LIVE CONTENT PREVIEW - Shows what AI is generating -->
                        <div class="content-preview" id="contentPreview" style="display: none;"></div>
                        
                        <div class="stage-details" id="stageDetails">
                            <h3>Stage Progress</h3>
                            <div class="detail-grid">
                                <div class="detail-item">
                                    <div class="detail-value" id="chaptersComplete">0</div>
                                    <div class="detail-label">Chapters Done</div>
                </div>
                                <div class="detail-item">
                                    <div class="detail-value" id="chaptersTotal">0</div>
                                    <div class="detail-label">Total Chapters</div>
                                </div>
                                <div class="detail-item">
                                    <div class="detail-value" id="currentChapter">—</div>
                                    <div class="detail-label">Current</div>
                                </div>
                                <div class="detail-item">
                                    <div class="detail-value" id="revisions">0</div>
                                    <div class="detail-label">Revisions</div>
                                </div>
                            </div>
                        </div>
                    </div>
            </div>
        </div>
        
            <!-- World Panel -->
            <div class="content-panel hidden" id="panel-world">
                <div class="reader-panel">
                    <div class="reader-header">
                        <h2>🌍 World Building</h2>
                        <button class="btn-secondary btn-sm" onclick="loadWorldContent()">↻ Refresh</button>
                    </div>
                    <div class="reader-content" id="worldContent">
                        <div class="empty-state">
                            <p>World building content will appear here as the AI develops your story universe.</p>
                        </div>
                    </div>
                </div>
            </div>
            
            <!-- Characters Panel -->
            <div class="content-panel hidden" id="panel-characters">
                <div class="reader-panel">
                    <div class="reader-header">
                        <h2>👤 Characters</h2>
                        <button class="btn-secondary btn-sm" onclick="loadCharactersContent()">↻ Refresh</button>
                    </div>
                    <div class="reader-content" id="charactersContent">
                        <div class="empty-state">
                            <p>Character profiles will appear here as they are developed.</p>
                        </div>
                    </div>
                </div>
            </div>
            
            <!-- Outline Panel -->
            <div class="content-panel hidden" id="panel-outline">
                <div class="reader-panel">
                    <div class="reader-header">
                        <h2>📝 Story Outline</h2>
                        <button class="btn-secondary btn-sm" onclick="loadOutlineContent()">↻ Refresh</button>
                    </div>
                    <div class="reader-content" id="outlineContent">
                        <div class="empty-state">
                            <p>The story outline will appear here as it is created.</p>
                        </div>
                    </div>
                </div>
            </div>
            
            <!-- Chapters Panel -->
            <div class="content-panel hidden" id="panel-chapters">
                <div class="reader-panel">
                    <div class="reader-header">
                        <h2>📖 Chapters</h2>
                        <div class="chapter-nav">
                            <select id="chapterSelect" onchange="loadChapterContent()">
                                <option value="">Select a chapter...</option>
                            </select>
                            <button class="btn-secondary btn-sm" onclick="loadChaptersContent()">↻ Refresh</button>
                        </div>
                    </div>
                    <div class="reader-content prose" id="chaptersContent">
                        <div class="empty-state">
                            <p>Written chapters will appear here. Select a chapter from the dropdown to read it.</p>
                        </div>
                    </div>
                </div>
            </div>
            
            <!-- Event Log (always visible on right) -->
        <div class="event-log">
                <div class="event-log-header">
                    <h2>Activity Log</h2>
                    <div class="filter-tabs">
                        <button class="filter-tab active" data-filter="all">All</button>
                        <button class="filter-tab" data-filter="planning">Plan</button>
                        <button class="filter-tab" data-filter="drafting">Draft</button>
                        <button class="filter-tab" data-filter="evaluating">Eval</button>
                    </div>
                </div>
                <div class="event-list" id="eventList">
                    <!-- Events will be added here -->
                </div>
            </div>
        </div>
    </div>
    
    <!-- New Story Modal -->
    <div class="modal" id="newStoryModal">
        <div class="modal-content">
            <h2>Create New Story</h2>
            <form id="newStoryForm">
                <div class="form-group">
                    <label for="title">Story Title</label>
                    <input type="text" id="title" name="title" required placeholder="Enter your story title...">
                </div>
                
                <div class="form-group">
                    <label for="initialPrompt">Story Concept</label>
                    <textarea id="initialPrompt" name="initial_prompt" required placeholder="Describe your story idea in detail. What's the world like? Who are the main characters? What's the central conflict?"></textarea>
                </div>
                
                <div class="form-row">
                    <div class="form-group">
                        <label for="genre">Genre</label>
                        <select id="genre" name="genre">
                            <option value="fantasy">Fantasy</option>
                            <option value="sci-fi">Science Fiction</option>
                            <option value="horror">Horror</option>
                            <option value="thriller">Thriller</option>
                            <option value="romance">Romance</option>
                            <option value="mystery">Mystery</option>
                            <option value="literary">Literary Fiction</option>
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="tone">Tone</label>
                        <select id="tone" name="tone">
                            <option value="epic">Epic</option>
                            <option value="dark">Dark</option>
                            <option value="whimsical">Whimsical</option>
                            <option value="gritty">Gritty</option>
                            <option value="hopeful">Hopeful</option>
                            <option value="melancholic">Melancholic</option>
                        </select>
                    </div>
                </div>
                
                <div class="form-group">
                    <label for="numBooks">Number of Books in Series</label>
                    <input type="number" id="numBooks" name="num_books" value="1" min="1" max="10">
                </div>
                
                <div class="actions" style="margin-top: 1.5rem; margin-bottom: 0;">
                    <button type="submit" class="btn-primary">Create Story</button>
                    <button type="button" class="btn-secondary" id="cancelModal">Cancel</button>
                </div>
            </form>
        </div>
    </div>
    
    <!-- Load Story Modal -->
    <div class="modal" id="loadStoryModal">
        <div class="modal-content">
            <h2>📂 Load Existing Story</h2>
            <div id="storyListContainer">
                <p style="color: var(--text-secondary); text-align: center; padding: 2rem;">Loading stories...</p>
            </div>
            <div class="actions" style="margin-top: 1.5rem; margin-bottom: 0;">
                <button type="button" class="btn-secondary" id="cancelLoadModal">Cancel</button>
            </div>
        </div>
    </div>
    
    <footer>
        AI Author v0.1.0 • Autonomous Book Series Writing System
    </footer>
    
    <script>
        // State
        let ws = null;
        let reconnectAttempts = 0;
        let currentPhase = 'idle';
        let stageOrder = ['planning', 'world_building', 'character_development', 'outlining', 'drafting', 'evaluating', 'revising', 'finalizing'];
        let completedStages = new Set();
        let currentFilter = 'all';
        
        // WebSocket
        function connectWebSocket() {
            ws = new WebSocket(`ws://${window.location.host}/ws`);
            
            ws.onopen = () => {
                console.log('WebSocket connected');
                reconnectAttempts = 0;
                addEvent('system', 'Connected to AI Author server', {});
            };
            
            ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                if (data.type === 'event') {
                    handlePipelineEvent(data);
                }
            };
            
            ws.onclose = () => {
                console.log('WebSocket disconnected');
                if (reconnectAttempts < 5) {
                    setTimeout(connectWebSocket, 2000);
                    reconnectAttempts++;
                }
            };
        }
        
        function handlePipelineEvent(data) {
            addEvent(data.phase, data.message, data.data || {});
            updateCurrentAction(data.phase, data.message, data.data || {});
            updatePipelineStage(data.phase);
            updateStatus();
            
            // Handle content_generated events specially - show the actual content!
            if (data.event_type === 'content_generated' && data.data) {
                showGeneratedContent(data.data);
            }
        }
        
        function updateCurrentAction(phase, message, data) {
            const actionEl = document.getElementById('currentAction');
            actionEl.innerHTML = `
                <div class="typing-indicator"><span></span><span></span><span></span></div>
                <span style="margin-left: 0.5rem;">${message}</span>
            `;
            
            // Update badge
            const badge = document.getElementById('activityBadge');
            badge.textContent = phase.replace('_', ' ');
            badge.className = 'activity-badge ' + phase;
        }
        
        function showGeneratedContent(data) {
            const previewEl = document.getElementById('contentPreview');
            if (!previewEl) return;
            
            let html = '';
            
            if (data.content_type === 'premise') {
                html = `
                    <div class="content-preview-section">
                        <h4>📖 Story Premise</h4>
                        <div class="preview-item">
                            <label>One Sentence:</label>
                            <p class="highlight">${data.one_sentence || 'Generating...'}</p>
                        </div>
                        <div class="preview-item">
                            <label>Synopsis:</label>
                            <p>${data.one_paragraph || 'Generating...'}</p>
                        </div>
                        <div class="preview-item">
                            <label>Central Conflict:</label>
                            <p>${data.central_conflict || 'Generating...'}</p>
                        </div>
                        ${data.themes?.length ? `
                            <div class="preview-item">
                                <label>Themes:</label>
                                <div class="traits">${data.themes.map(t => `<span class="trait-tag">${t}</span>`).join('')}</div>
                            </div>
                        ` : ''}
                    </div>
                `;
            } else if (data.content_type === 'world') {
                html = `
                    <div class="content-preview-section">
                        <h4>🌍 World: ${data.name || 'Unknown'}</h4>
                        <p>${data.description || 'Generating...'}</p>
                    </div>
                `;
            } else if (data.content_type === 'character') {
                html = `
                    <div class="content-preview-section">
                        <h4>👤 Character: ${data.name || 'Unknown'}</h4>
                        <div class="preview-item">
                            <label>Role:</label>
                            <span class="trait-tag">${data.role || 'Unknown'}</span>
                        </div>
                        <div class="preview-item">
                            <label>Motivation:</label>
                            <p>${data.motivation || 'Generating...'}</p>
                        </div>
                        ${data.internal_conflict ? `
                            <div class="preview-item">
                                <label>Internal Conflict:</label>
                                <p>${data.internal_conflict}</p>
                            </div>
                        ` : ''}
                    </div>
                `;
            } else if (data.content_type === 'outline') {
                html = `
                    <div class="content-preview-section">
                        <h4>📝 Outline: ${data.title || 'Book'}</h4>
                        <p>${data.premise || 'Generating...'}</p>
                        ${data.chapter_count ? `<div class="meta">${data.chapter_count} chapters planned</div>` : ''}
                    </div>
                `;
            } else if (data.content_type === 'chapter') {
                html = `
                    <div class="content-preview-section">
                        <h4>✍️ Chapter ${data.chapter_number}: ${data.title || 'Untitled'}</h4>
                        <p>${data.preview || 'Writing...'}</p>
                        ${data.word_count ? `<div class="meta">${data.word_count.toLocaleString()} words</div>` : ''}
                    </div>
                `;
            }
            
            if (html) {
                previewEl.innerHTML = html;
                previewEl.style.display = 'block';
            }
        }
        
        function updatePipelineStage(phase) {
            currentPhase = phase;
            
            // Mark stages as completed or active
            let reachedCurrent = false;
            stageOrder.forEach((stage, index) => {
                const stageEl = document.getElementById('stage-' + stage);
                if (!stageEl) return;
                
                stageEl.classList.remove('active', 'completed');
                
                if (stage === phase) {
                    stageEl.classList.add('active');
                    reachedCurrent = true;
                    completedStages.add(stage);
                } else if (!reachedCurrent && completedStages.has(stage)) {
                    stageEl.classList.add('completed');
                }
            });
            
            // Update progress line
            const currentIndex = stageOrder.indexOf(phase);
            const progress = currentIndex >= 0 ? ((currentIndex + 0.5) / stageOrder.length) * 100 : 0;
            document.getElementById('pipelineProgress').style.width = progress + '%';
        }
        
        function addEvent(phase, message, data) {
            const eventList = document.getElementById('eventList');
            const eventEl = document.createElement('div');
            eventEl.className = 'event ' + phase;
            eventEl.dataset.phase = phase;
            
            const time = new Date().toLocaleTimeString();
            eventEl.innerHTML = `
                <div class="event-header">
                    <span class="event-phase">${phase.replace('_', ' ')}</span>
                <span class="event-time">${time}</span>
                </div>
                <div class="event-message">${message}</div>
            `;
            
            eventList.insertBefore(eventEl, eventList.firstChild);
            
            // Apply filter
            applyEventFilter();
            
            // Keep only last 200 events
            while (eventList.children.length > 200) {
                eventList.removeChild(eventList.lastChild);
            }
        }
        
        function applyEventFilter() {
            const events = document.querySelectorAll('.event');
            events.forEach(event => {
                if (currentFilter === 'all' || event.dataset.phase === currentFilter || event.dataset.phase === 'system') {
                    event.style.display = 'block';
                } else {
                    event.style.display = 'none';
                }
            });
        }
        
        async function updateStatus() {
            try {
                const response = await fetch('/api/status');
                const data = await response.json();
                
                // Status indicator
                const statusDot = document.getElementById('statusDot');
                const statusText = document.getElementById('statusText');
                
                if (data.is_running) {
                    statusDot.className = 'status-dot running';
                    statusText.textContent = 'Running';
                } else if (data.phase === 'paused') {
                    statusDot.className = 'status-dot paused';
                    statusText.textContent = 'Paused';
                } else {
                    statusDot.className = 'status-dot idle';
                    statusText.textContent = data.phase ? data.phase.replace('_', ' ') : 'Idle';
                }
                
                // Story info
                if (data.title) {
                    document.getElementById('storyTitle').textContent = data.title;
                    document.getElementById('storyMeta').textContent = `Book ${data.current_book || 1} of ${data.total_books || 1} • ${data.genre || 'Fantasy'}`;
                    document.getElementById('runBtn').disabled = false;
                    document.getElementById('pauseBtn').disabled = false;
                    document.getElementById('exportBtn').disabled = false;
                }
                
                // Progress
                const progress = data.overall_progress || 0;
                document.getElementById('overallProgress').textContent = progress.toFixed(1) + '%';
                document.getElementById('progressMeta').textContent = data.phase ? 'Currently ' + data.phase.replace('_', ' ') : '—';
                
                // Word count
                document.getElementById('wordCount').textContent = (data.word_count || 0).toLocaleString();
                
                // Chapter details
                if (data.chapters_complete !== undefined) {
                    document.getElementById('chaptersComplete').textContent = data.chapters_complete || 0;
                    document.getElementById('chaptersTotal').textContent = data.chapters_total || 0;
                    document.getElementById('currentChapter').textContent = data.current_chapter || '—';
                }
                
                // Update pipeline if phase provided
                if (data.phase) {
                    updatePipelineStage(data.phase);
                }
                
            } catch (error) {
                console.error('Failed to update status:', error);
            }
        }
        
        // Filter tabs
        document.querySelectorAll('.filter-tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.filter-tab').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                currentFilter = tab.dataset.filter;
                applyEventFilter();
            });
        });
        
        // New Story Modal
        const modal = document.getElementById('newStoryModal');
        
        document.getElementById('newStoryBtn').addEventListener('click', () => {
            modal.classList.add('active');
        });
        
        document.getElementById('cancelModal').addEventListener('click', () => {
            modal.classList.remove('active');
        });
        
        // Load Story Modal
        const loadModal = document.getElementById('loadStoryModal');
        
        document.getElementById('loadStoryBtn').addEventListener('click', async () => {
            loadModal.classList.add('active');
            await loadStoryList();
        });
        
        document.getElementById('cancelLoadModal').addEventListener('click', () => {
            loadModal.classList.remove('active');
        });
        
        async function loadStoryList() {
            const container = document.getElementById('storyListContainer');
            try {
                const response = await fetch('/api/stories');
                const data = await response.json();
                
                if (!data.stories || data.stories.length === 0) {
                    container.innerHTML = '<p style="color: var(--text-secondary); text-align: center; padding: 2rem;">No stories found. Create a new story to get started!</p>';
                    return;
                }
                
                let html = '<div class="story-list">';
                data.stories.forEach(story => {
                    const createdDate = story.created_at ? new Date(story.created_at).toLocaleDateString() : 'Unknown';
                    html += `
                        <div class="story-list-item" onclick="loadStory('${story.story_id}')">
                            <div class="story-list-info">
                                <h4>${story.title}</h4>
                                <div class="meta">${story.genre || 'Unknown genre'} • ${createdDate} • ${story.word_count || 0} words</div>
                            </div>
                            <div class="story-list-status">${story.is_complete ? '✅ Complete' : '⏳ In Progress'}</div>
                        </div>
                    `;
                });
                html += '</div>';
                container.innerHTML = html;
            } catch (error) {
                console.error('Failed to load stories:', error);
                container.innerHTML = '<p style="color: var(--error); text-align: center; padding: 2rem;">Failed to load stories. Please try again.</p>';
            }
        }
        
        async function loadStory(storyId) {
            try {
                const response = await fetch('/api/story/load/' + storyId, { method: 'POST' });
                const data = await response.json();
                
                if (response.ok) {
                    loadModal.classList.remove('active');
                    addEvent('system', `Loaded story: "${data.title}"`, {});
                    completedStages.clear();
                    
                    // Update stage based on phase
                    if (data.phase) {
                        updatePipelineStage(data.phase);
                    }
                    
                    updateStatus();
                    
                    // Refresh content panels
                    loadWorldContent();
                    loadCharactersContent();
                    loadOutlineContent();
                    loadChaptersContent();
                } else {
                    addEvent('system', 'Error: ' + (data.detail || 'Failed to load story'), {});
                }
            } catch (error) {
                console.error('Failed to load story:', error);
                addEvent('system', 'Error: Failed to load story', {});
            }
        }
        
        document.getElementById('newStoryForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const formData = new FormData(e.target);
            const data = Object.fromEntries(formData.entries());
            data.num_books = parseInt(data.num_books);
            
            try {
                const response = await fetch('/api/story/create', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data),
                });
                
                if (response.ok) {
                    modal.classList.remove('active');
                    addEvent('system', `Story created: "${data.title}"`, {});
                    completedStages.clear();
                    updateStatus();
                }
            } catch (error) {
                console.error('Failed to create story:', error);
                addEvent('system', 'Error: Failed to create story', {});
            }
        });
        
        // Buttons
        document.getElementById('runBtn').addEventListener('click', async () => {
            await fetch('/api/story/run', { method: 'POST' });
            addEvent('system', 'Pipeline started', {});
            updateStatus();
        });
        
        document.getElementById('pauseBtn').addEventListener('click', async () => {
            await fetch('/api/story/pause', { method: 'POST' });
            addEvent('system', 'Pipeline paused', {});
            updateStatus();
        });
        
        document.getElementById('exportBtn').addEventListener('click', async () => {
            try {
                const response = await fetch('/api/story/current/export/markdown?book_number=1');
                const data = await response.json();
                
                const blob = new Blob([data.content], { type: 'text/markdown' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'manuscript.md';
                a.click();
                URL.revokeObjectURL(url);
                
                addEvent('system', 'Manuscript exported', {});
            } catch (error) {
                console.error('Failed to export:', error);
            }
        });
        
        // Content Tab Switching
        document.querySelectorAll('.content-tab').forEach(tab => {
            tab.addEventListener('click', () => {
                // Update active tab
                document.querySelectorAll('.content-tab').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                
                // Show corresponding panel
                const contentType = tab.dataset.content;
                document.querySelectorAll('.content-panel').forEach(p => p.classList.add('hidden'));
                document.getElementById('panel-' + contentType).classList.remove('hidden');
                
                // Load content if needed
                if (contentType === 'world') loadWorldContent();
                else if (contentType === 'characters') loadCharactersContent();
                else if (contentType === 'outline') loadOutlineContent();
                else if (contentType === 'chapters') loadChaptersContent();
            });
        });
        
        // Content Loading Functions
        async function loadWorldContent() {
            const container = document.getElementById('worldContent');
            try {
                const response = await fetch('/api/content/world');
                const data = await response.json();
                
                if (data.status === 'no_world' || (!data.locations?.length && !data.factions?.length && !data.magic_systems?.length)) {
                    container.innerHTML = '<div class="empty-state"><p>World building content will appear here as the AI develops your story universe.</p></div>';
                    return;
                }
                
                let html = '';
                
                if (data.name) {
                    html += `<div class="content-section">
                        <h3>🌍 ${data.name}</h3>
                        <p style="color: var(--text-secondary);">${data.description || ''}</p>
                        ${data.aesthetic ? `<p><strong>Aesthetic:</strong> ${data.aesthetic}</p>` : ''}
                        ${data.technology_level ? `<p><strong>Technology Level:</strong> ${data.technology_level}</p>` : ''}
                    </div>`;
                }
                
                if (data.locations?.length) {
                    html += '<div class="content-section"><h3>📍 Locations</h3>';
                    data.locations.forEach(loc => {
                        html += `<div class="content-card">
                            <h4>${loc.name}</h4>
                            <div class="meta">${loc.type}</div>
                            <p>${loc.description || 'No description yet.'}</p>
                            ${loc.atmosphere ? `<p><em>Atmosphere: ${loc.atmosphere}</em></p>` : ''}
                            ${loc.notable_features?.length ? `<div class="traits">${loc.notable_features.map(f => `<span class="trait-tag">${f}</span>`).join('')}</div>` : ''}
                        </div>`;
                    });
                    html += '</div>';
                }
                
                if (data.factions?.length) {
                    html += '<div class="content-section"><h3>⚔️ Factions</h3>';
                    data.factions.forEach(fac => {
                        html += `<div class="content-card">
                            <h4>${fac.name}</h4>
                            ${fac.motto ? `<div class="meta">"${fac.motto}"</div>` : ''}
                            <p>${fac.description || 'No description yet.'}</p>
                            ${fac.primary_goal ? `<p><strong>Goal:</strong> ${fac.primary_goal}</p>` : ''}
                        </div>`;
                    });
                    html += '</div>';
                }
                
                if (data.magic_systems?.length) {
                    html += '<div class="content-section"><h3>✨ Magic Systems</h3>';
                    data.magic_systems.forEach(mag => {
                        html += `<div class="content-card">
                            <h4>${mag.name}</h4>
                            <p>${mag.description || 'No description yet.'}</p>
                            ${mag.hard_rules?.length ? `<p><strong>Rules:</strong> ${mag.hard_rules.join(', ')}</p>` : ''}
                            ${mag.costs?.length ? `<p><strong>Costs:</strong> ${mag.costs.join(', ')}</p>` : ''}
                            ${mag.limitations?.length ? `<p><strong>Limitations:</strong> ${mag.limitations.join(', ')}</p>` : ''}
                        </div>`;
                    });
                    html += '</div>';
                }
                
                container.innerHTML = html || '<div class="empty-state"><p>World building in progress...</p></div>';
            } catch (error) {
                console.error('Failed to load world content:', error);
                container.innerHTML = '<div class="empty-state"><p>Failed to load world content.</p></div>';
            }
        }
        
        async function loadCharactersContent() {
            const container = document.getElementById('charactersContent');
            try {
                const response = await fetch('/api/content/characters');
                const data = await response.json();
                
                if (!data.characters?.length) {
                    container.innerHTML = '<div class="empty-state"><p>Character profiles will appear here as they are developed.</p></div>';
                    return;
                }
                
                let html = '<div class="content-section"><h3>📋 Character Profiles</h3>';
                
                data.characters.forEach(char => {
                    html += `<div class="content-card">
                        <h4>${char.name} ${char.full_name && char.full_name !== char.name ? `<span style="color: var(--text-secondary); font-weight: normal;">(${char.full_name})</span>` : ''}</h4>
                        <div class="meta">${char.role.toUpperCase()} ${char.age ? `• Age ${char.age}` : ''} ${char.occupation ? `• ${char.occupation}` : ''} • ${char.status}</div>
                        
                        ${char.personality_summary ? `<p>${char.personality_summary}</p>` : ''}
                        ${char.physical_description ? `<p><strong>Appearance:</strong> ${char.physical_description}</p>` : ''}
                        ${char.motivation ? `<p><strong>Motivation:</strong> ${char.motivation}</p>` : ''}
                        ${char.internal_conflict ? `<p><strong>Internal Conflict:</strong> ${char.internal_conflict}</p>` : ''}
                        ${char.wound ? `<p><strong>Wound:</strong> ${char.wound}</p>` : ''}
                        ${char.backstory ? `<p><strong>Backstory:</strong> ${char.backstory.substring(0, 300)}${char.backstory.length > 300 ? '...' : ''}</p>` : ''}
                        
                        ${char.personality_traits?.length ? `<div class="traits">${char.personality_traits.map(t => `<span class="trait-tag">${t}</span>`).join('')}</div>` : ''}
                        
                        ${char.arc ? `<div style="margin-top: 1rem; padding-top: 0.75rem; border-top: 1px solid var(--border);">
                            <strong style="font-size: 0.8rem;">Character Arc</strong>
                            <p style="font-size: 0.85rem; margin-top: 0.5rem;">
                                <strong>From:</strong> ${char.arc.starting_state || '?'}<br>
                                <strong>To:</strong> ${char.arc.ending_state || '?'}<br>
                                ${char.arc.transformation_catalyst ? `<strong>Catalyst:</strong> ${char.arc.transformation_catalyst}` : ''}
                            </p>
                        </div>` : ''}
                    </div>`;
                });
                
                html += '</div>';
                container.innerHTML = html;
            } catch (error) {
                console.error('Failed to load characters:', error);
                container.innerHTML = '<div class="empty-state"><p>Failed to load character content.</p></div>';
            }
        }
        
        async function loadOutlineContent() {
            const container = document.getElementById('outlineContent');
            try {
                const response = await fetch('/api/content/outline');
                const data = await response.json();
                
                if (data.status === 'no_outline' || !data.series) {
                    container.innerHTML = '<div class="empty-state"><p>The story outline will appear here as it is created.</p></div>';
                    return;
                }
                
                let html = `<div class="content-section">
                    <h3>📚 ${data.series.name || 'Series Outline'}</h3>
                    ${data.series.one_sentence ? `<p><strong>Premise:</strong> ${data.series.one_sentence}</p>` : ''}
                    ${data.series.one_paragraph ? `<p>${data.series.one_paragraph}</p>` : ''}
                    ${data.series.central_conflict ? `<p><strong>Central Conflict:</strong> ${data.series.central_conflict}</p>` : ''}
                    ${data.series.themes?.length ? `<div class="traits">${data.series.themes.map(t => `<span class="trait-tag">${t}</span>`).join('')}</div>` : ''}
                </div>`;
                
                if (data.books?.length) {
                    data.books.forEach(book => {
                        html += `<div class="outline-book">
                            <h4>Book ${book.book_number}: ${book.title || 'Untitled'}</h4>
                            ${book.premise ? `<p style="margin-bottom: 1rem; color: var(--text-secondary);">${book.premise}</p>` : ''}
                            
                            <div style="font-size: 0.85rem; margin-bottom: 1rem;">
                                ${book.inciting_incident ? `<p><strong>Inciting Incident:</strong> ${book.inciting_incident}</p>` : ''}
                                ${book.midpoint ? `<p><strong>Midpoint:</strong> ${book.midpoint}</p>` : ''}
                                ${book.climax ? `<p><strong>Climax:</strong> ${book.climax}</p>` : ''}
                            </div>`;
                        
                        if (book.chapters?.length) {
                            book.chapters.forEach(ch => {
                                html += `<div class="outline-chapter" onclick="selectChapter(${book.book_number}, ${ch.chapter_number})">
                                    <div class="ch-title">Chapter ${ch.chapter_number}: ${ch.title || 'Untitled'}</div>
                                    <div class="ch-summary">${ch.summary || 'No summary yet.'}</div>
                                </div>`;
                            });
                        }
                        
                        html += '</div>';
                    });
                }
                
                container.innerHTML = html;
            } catch (error) {
                console.error('Failed to load outline:', error);
                container.innerHTML = '<div class="empty-state"><p>Failed to load outline content.</p></div>';
            }
        }
        
        async function loadChaptersContent() {
            const container = document.getElementById('chaptersContent');
            const select = document.getElementById('chapterSelect');
            
            try {
                const response = await fetch('/api/content/chapters/1');
                const data = await response.json();
                
                // Populate chapter dropdown
                select.innerHTML = '<option value="">Select a chapter...</option>';
                if (data.chapters?.length) {
                    data.chapters.forEach(ch => {
                        const opt = document.createElement('option');
                        opt.value = `1-${ch.chapter_number}`;
                        opt.textContent = `Chapter ${ch.chapter_number}: ${ch.title || 'Untitled'} (${ch.word_count} words)`;
                        select.appendChild(opt);
                    });
                }
                
                if (!data.chapters?.length) {
                    container.innerHTML = '<div class="empty-state"><p>Written chapters will appear here. Select a chapter from the dropdown to read it.</p></div>';
                    return;
                }
                
                // Show chapter list
                let html = '<div class="content-section"><h3>📚 Written Chapters</h3>';
                data.chapters.forEach(ch => {
                    html += `<div class="content-card" style="cursor: pointer;" onclick="selectChapter(1, ${ch.chapter_number})">
                        <h4>Chapter ${ch.chapter_number}: ${ch.title || 'Untitled'}
                            <span class="chapter-status-badge ${ch.status}">${ch.status}</span>
                        </h4>
                        <div class="meta">${ch.word_count.toLocaleString()} words ${ch.revision_count ? `• ${ch.revision_count} revisions` : ''}</div>
                        <p>${ch.summary || 'No summary available.'}</p>
                    </div>`;
                });
                html += '</div>';
                
                container.innerHTML = html;
            } catch (error) {
                console.error('Failed to load chapters:', error);
                container.innerHTML = '<div class="empty-state"><p>Failed to load chapters.</p></div>';
            }
        }
        
        async function loadChapterContent() {
            const select = document.getElementById('chapterSelect');
            const container = document.getElementById('chaptersContent');
            
            if (!select.value) return;
            
            const [bookNum, chapterNum] = select.value.split('-').map(Number);
            
            try {
                const response = await fetch(`/api/content/chapter/${bookNum}/${chapterNum}`);
                const data = await response.json();
                
                if (!data.content) {
                    container.innerHTML = '<div class="empty-state"><p>This chapter has not been written yet.</p></div>';
                    return;
                }
                
                // Format content with paragraphs
                const paragraphs = data.content.split('\\n\\n').filter(p => p.trim());
                const formattedContent = paragraphs.map(p => `<p>${p.trim()}</p>`).join('');
                
                container.innerHTML = `
                    <div class="chapter-header">
                        <h3>Chapter ${data.chapter_number}: ${data.title || 'Untitled'}</h3>
                        <div class="chapter-meta">
                            ${data.word_count.toLocaleString()} words
                            <span class="chapter-status-badge ${data.status}">${data.status}</span>
                        </div>
                    </div>
                    ${formattedContent}
                `;
            } catch (error) {
                console.error('Failed to load chapter:', error);
                container.innerHTML = '<div class="empty-state"><p>Failed to load chapter content.</p></div>';
            }
        }
        
        function selectChapter(bookNum, chapterNum) {
            // Switch to chapters tab
            document.querySelectorAll('.content-tab').forEach(t => t.classList.remove('active'));
            document.querySelector('.content-tab[data-content="chapters"]').classList.add('active');
            document.querySelectorAll('.content-panel').forEach(p => p.classList.add('hidden'));
            document.getElementById('panel-chapters').classList.remove('hidden');
            
            // Set select and load
            const select = document.getElementById('chapterSelect');
            select.value = `${bookNum}-${chapterNum}`;
            loadChapterContent();
        }
        
        // Initialize
        connectWebSocket();
        updateStatus();
        setInterval(updateStatus, 3000);
    </script>
</body>
</html>
"""


def run_server(host: str = "127.0.0.1", port: int = 8000):
    """Run the web server."""
    import uvicorn
    
    app = create_app()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()

