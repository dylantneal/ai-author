"""
Command-line interface for AI Author.

Provides commands for creating stories, running the pipeline,
and managing the autonomous writing process.

Supports interactive human checkpoints for quality control.
"""

import asyncio
import click
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.live import Live
from rich.prompt import Prompt, Confirm
from rich.markdown import Markdown
from rich.syntax import Syntax

from ai_author.core.config import Config
from ai_author.core.orchestrator import AIAuthor, PipelineEvent
from ai_author.core.checkpoints import (
    Checkpoint, CheckpointDecision, CheckpointStatus, CheckpointType,
)


console = Console()


def create_checkpoint_handler(console: Console):
    """
    Create a checkpoint handler for interactive CLI use.
    
    Returns a function that handles checkpoints by prompting the user.
    """
    def handle_checkpoint(checkpoint: Checkpoint) -> CheckpointDecision:
        """Handle a checkpoint by prompting the user for a decision."""
        
        # Clear some space
        console.print("\n" + "=" * 60)
        console.print(f"[bold yellow]⏸️  CHECKPOINT: {checkpoint.title}[/bold yellow]")
        console.print("=" * 60 + "\n")
        
        # Show description
        if checkpoint.description:
            console.print(f"[dim]{checkpoint.description}[/dim]\n")
        
        # Show quality score if available
        if checkpoint.quality_score is not None:
            score = checkpoint.quality_score
            color = "green" if score >= 0.7 else "yellow" if score >= 0.5 else "red"
            console.print(f"Quality Score: [{color}]{score:.2f}[/{color}]\n")
        
        # Show content summary
        console.print(Panel(
            checkpoint.content_summary,
            title="📄 Content Summary",
            border_style="blue",
        ))
        
        # Show issues if any
        if checkpoint.quality_issues:
            console.print("\n[bold red]Issues Identified:[/bold red]")
            for issue in checkpoint.quality_issues[:5]:
                console.print(f"  • {issue}")
        
        # Show strengths if any
        if checkpoint.quality_strengths:
            console.print("\n[bold green]Strengths:[/bold green]")
            for strength in checkpoint.quality_strengths[:3]:
                console.print(f"  • {strength}")
        
        console.print("\n" + "-" * 60)
        console.print("[bold]Options:[/bold]")
        console.print("  [green]A[/green] - Approve and continue")
        console.print("  [red]R[/red] - Reject and regenerate")
        console.print("  [yellow]M[/yellow] - Modify (provide feedback)")
        console.print("  [cyan]V[/cyan] - View full content")
        console.print("  [magenta]S[/magenta] - Skip similar checkpoints this session")
        console.print("  [dim]Q[/dim] - Quit/pause pipeline")
        console.print("-" * 60 + "\n")
        
        while True:
            choice = Prompt.ask(
                "Your decision",
                choices=["a", "r", "m", "v", "s", "q", "A", "R", "M", "V", "S", "Q"],
                default="a"
            ).lower()
            
            if choice == "a":
                console.print("[green]✓ Approved - continuing...[/green]\n")
                return CheckpointDecision(status=CheckpointStatus.APPROVED)
            
            elif choice == "r":
                feedback = Prompt.ask(
                    "Provide feedback for regeneration (or press Enter for none)"
                )
                console.print("[yellow]↻ Rejected - will regenerate...[/yellow]\n")
                return CheckpointDecision(
                    status=CheckpointStatus.REJECTED,
                    feedback=feedback,
                )
            
            elif choice == "m":
                console.print("\n[bold]Provide your modifications:[/bold]")
                console.print("[dim]Enter feedback that will guide the changes.[/dim]")
                feedback = Prompt.ask("Feedback")
                
                # For now, just use feedback - more complex modification UI could be added
                console.print("[yellow]📝 Modified - applying changes...[/yellow]\n")
                return CheckpointDecision(
                    status=CheckpointStatus.MODIFIED,
                    feedback=feedback,
                    modifications={"user_guidance": feedback}
                )
            
            elif choice == "v":
                # Show full content
                if checkpoint.content_data:
                    console.print("\n[bold]Full Content:[/bold]\n")
                    
                    # Pretty print based on checkpoint type
                    if checkpoint.checkpoint_type == CheckpointType.CHAPTER:
                        content = checkpoint.content_data.get("chapter", {}).get("content", "")
                        console.print(Panel(content[:3000] + "..." if len(content) > 3000 else content))
                    else:
                        import json
                        formatted = json.dumps(checkpoint.content_data, indent=2, default=str)
                        console.print(Syntax(formatted[:5000], "json", theme="monokai"))
                    
                    console.print()
                else:
                    console.print("[dim]No additional content available.[/dim]\n")
                # Continue the loop to get actual decision
                continue
            
            elif choice == "s":
                console.print(f"[magenta]⏭️  Skipping {checkpoint.checkpoint_type.value} checkpoints this session...[/magenta]\n")
                return CheckpointDecision(
                    status=CheckpointStatus.APPROVED,
                    skip_similar=True,
                )
            
            elif choice == "q":
                console.print("[dim]Pipeline paused. Resume later with 'ai-author run <story_id>'[/dim]\n")
                return CheckpointDecision(status=CheckpointStatus.PENDING)
    
    return handle_checkpoint


@click.group()
@click.option('--config', '-c', type=click.Path(exists=True), help='Path to config file')
@click.pass_context
def cli(ctx, config):
    """AI Author - Autonomous Book Series Writing System
    
    An AI-powered system that plans, writes, and revises entire book series
    with human oversight through checkpoints.
    """
    ctx.ensure_object(dict)
    
    if config:
        ctx.obj['config'] = Config.from_yaml(config)
    else:
        ctx.obj['config'] = Config()


@cli.command()
@click.option('--title', '-t', required=True, help='Story title')
@click.option('--prompt', '-p', required=True, help='Initial story concept')
@click.option('--genre', '-g', default='fantasy', help='Story genre')
@click.option('--tone', default='epic', help='Narrative tone')
@click.option('--books', '-b', default=1, type=int, help='Number of books in series')
@click.option('--style', '-s', help='Writing style to emulate')
@click.pass_context
def create(ctx, title, prompt, genre, tone, books, style):
    """Create a new story."""
    config = ctx.obj['config']
    author = AIAuthor(config=config)
    
    async def run_create():
        story = await author.create_story(
            title=title,
            initial_prompt=prompt,
            genre=genre,
            tone=tone,
            num_books=books,
            style=style,
        )
        return story
    
    with console.status("[bold green]Creating story..."):
        story = asyncio.run(run_create())
    
    console.print(Panel(
        f"[bold green]Story Created![/bold green]\n\n"
        f"[bold]Title:[/bold] {story.title}\n"
        f"[bold]ID:[/bold] {story.story_id}\n"
        f"[bold]Genre:[/bold] {genre}\n"
        f"[bold]Tone:[/bold] {tone}\n"
        f"[bold]Books:[/bold] {books}\n"
        f"[bold]Checkpoint Mode:[/bold] {config.checkpoints.mode}",
        title="✨ New Story",
        border_style="green"
    ))
    
    console.print(f"\nRun the pipeline with: [bold]ai-author run {story.story_id}[/bold]")
    console.print(f"Change checkpoint mode with: [bold]ai-author run {story.story_id} --mode autonomous[/bold]")


@cli.command()
@click.argument('story_id')
@click.option('--phase', default='planning', help='Phase to start from')
@click.option('--book', default=1, type=int, help='Book number to write')
@click.option('--mode', '-m', 
              type=click.Choice(['strict', 'standard', 'minimal', 'autonomous']),
              help='Checkpoint mode: strict (all), standard (key points), minimal (failures only), autonomous (none)')
@click.pass_context
def run(ctx, story_id, phase, book, mode):
    """Run the writing pipeline for a story.
    
    The pipeline will pause at checkpoints for human review based on the mode:
    
    \b
    - strict:     Pause at all checkpoints (premise, characters, outline, chapters)
    - standard:   Pause at key points (premise, outline, every 5 chapters)
    - minimal:    Only pause when quality checks fail
    - autonomous: No checkpoints (fully autonomous operation)
    """
    config = ctx.obj['config']
    
    # Override checkpoint mode if specified
    if mode:
        config.checkpoints.mode = mode
    
    author = AIAuthor(config=config)
    
    # Create checkpoint handler for interactive use
    checkpoint_handler = create_checkpoint_handler(console)
    author.set_checkpoint_handler(checkpoint_handler)
    
    # Event handler for live updates
    def on_event(event: PipelineEvent):
        if event.event_type == 'phase_started':
            console.print(f"\n[bold blue]→ {event.message}[/bold blue]")
        elif event.event_type == 'step_started':
            console.print(f"  [cyan]▶[/cyan] {event.message}")
        elif event.event_type == 'step_completed':
            console.print(f"  [green]✓[/green] {event.message}")
        elif event.event_type == 'chapter_started':
            console.print(f"  [cyan]📝[/cyan] {event.message}")
        elif event.event_type == 'chapter_completed':
            data = event.data or {}
            console.print(
                f"  [green]✓[/green] Completed "
                f"({data.get('word_count', 0)} words, "
                f"quality: {data.get('quality_score', 0):.2f})"
            )
        elif event.event_type == 'content_generated':
            data = event.data or {}
            content_type = data.get('content_type', 'content')
            console.print(f"  [magenta]✨[/magenta] Generated: {content_type}")
        elif event.event_type == 'quality_check':
            console.print(f"  [dim]🔍 {event.message}[/dim]")
        elif event.event_type == 'quality_result':
            data = event.data or {}
            score = data.get('score', 0)
            color = "green" if score >= 0.7 else "yellow" if score >= 0.5 else "red"
            console.print(f"  [dim]   Score: [{color}]{score:.2f}[/{color}][/dim]")
        elif event.event_type == 'warning':
            console.print(f"  [yellow]⚠️  {event.message}[/yellow]")
        elif event.event_type == 'error':
            console.print(f"  [red]✗ Error: {event.message}[/red]")
        elif event.event_type == 'checkpoint_pending':
            # Handled by checkpoint_handler
            pass
        elif event.event_type == 'regenerating':
            console.print(f"  [yellow]↻ {event.message}[/yellow]")
        elif event.event_type == 'modified':
            console.print(f"  [cyan]📝 {event.message}[/cyan]")
    
    author.on_event(on_event)
    
    async def run_pipeline():
        # Load story
        story = await author.load_story(story_id)
        if not story:
            console.print(f"[red]Story not found: {story_id}[/red]")
            return
        
        checkpoint_mode = author.get_checkpoint_mode()
        mode_colors = {
            'strict': 'red',
            'standard': 'yellow', 
            'minimal': 'blue',
            'autonomous': 'green'
        }
        mode_color = mode_colors.get(checkpoint_mode, 'white')
        
        console.print(Panel(
            f"[bold]{story.title}[/bold]\n"
            f"Genre: {story.genre} | Tone: {story.tone}\n"
            f"Checkpoint Mode: [{mode_color}]{checkpoint_mode}[/{mode_color}]",
            title="🚀 Running Pipeline",
            border_style="blue"
        ))
        
        if checkpoint_mode != 'autonomous':
            console.print(
                f"[dim]Pipeline will pause at checkpoints for your review. "
                f"Press Ctrl+C to pause at any time.[/dim]\n"
            )
        
        await author.run(start_from_phase=phase)
    
    try:
        asyncio.run(run_pipeline())
        console.print("\n[bold green]✓ Pipeline completed![/bold green]")
    except KeyboardInterrupt:
        console.print("\n[yellow]Pipeline paused by user[/yellow]")
        console.print(f"[dim]Resume with: ai-author run {story_id}[/dim]")


@cli.command()
@click.argument('story_id')
@click.pass_context
def status(ctx, story_id):
    """Show status of a story."""
    config = ctx.obj['config']
    author = AIAuthor(config=config)
    
    async def get_status():
        story = await author.load_story(story_id)
        return story, author.get_progress()
    
    story, progress = asyncio.run(get_status())
    
    if not story:
        console.print(f"[red]Story not found: {story_id}[/red]")
        return
    
    # Status table
    table = Table(title=f"📖 {story.title}")
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    
    table.add_row("Story ID", story.story_id)
    table.add_row("Genre", story.genre)
    table.add_row("Tone", story.tone)
    table.add_row("Total Books", str(story.total_planned_books))
    table.add_row("Current Phase", progress.get('phase', 'Unknown'))
    table.add_row("Progress", f"{progress.get('overall_progress', 0):.1f}%")
    table.add_row("Total Words", f"{story.total_word_count:,}")
    table.add_row("Checkpoint Mode", config.checkpoints.mode)
    
    console.print(table)
    
    # Book progress
    if story.books:
        console.print("\n[bold]Books:[/bold]")
        for book in story.books:
            status_icon = "✓" if book.status == "canon" else "○"
            console.print(
                f"  {status_icon} Book {book.book_number}: {book.title} "
                f"({len(book.chapters)} chapters, {book.word_count:,} words)"
            )
    
    # Check for pending checkpoints
    pending = author.get_pending_checkpoint()
    if pending:
        console.print(f"\n[yellow]⏸️  Pending checkpoint: {pending.title}[/yellow]")
        console.print(f"   Resume with: [bold]ai-author run {story_id}[/bold]")


@cli.command()
@click.argument('story_id')
@click.option('--format', '-f', type=click.Choice(['markdown', 'pdf', 'epub']), default='markdown')
@click.option('--book', '-b', default=1, type=int, help='Book number to export')
@click.option('--output', '-o', type=click.Path(), help='Output file path')
@click.pass_context
def export(ctx, story_id, format, book, output):
    """Export a story manuscript."""
    config = ctx.obj['config']
    author = AIAuthor(config=config)
    
    async def do_export():
        story = await author.load_story(story_id)
        if not story:
            return None
        
        from ai_author.export.markdown import MarkdownExporter
        from ai_author.export.pdf import PDFExporter
        from ai_author.export.epub import EPubExporter
        
        output_dir = Path(output).parent if output else config.data_dir / "exports"
        
        if format == 'markdown':
            exporter = MarkdownExporter(output_dir)
            return exporter.save_book(story, book, Path(output).name if output else None)
        elif format == 'pdf':
            exporter = PDFExporter(output_dir)
            return exporter.export_book(story, book, Path(output).name if output else None)
        elif format == 'epub':
            exporter = EPubExporter(output_dir)
            return exporter.export_book(story, book, Path(output).name if output else None)
    
    with console.status(f"[bold green]Exporting to {format}..."):
        result = asyncio.run(do_export())
    
    if result:
        console.print(f"[green]✓ Exported to:[/green] {result}")
    else:
        console.print("[red]Export failed[/red]")


@cli.command("list")
@click.pass_context
def list_stories(ctx):
    """List all stories."""
    config = ctx.obj['config']
    stories_dir = config.data_dir / "stories"
    
    if not stories_dir.exists():
        console.print("[yellow]No stories found[/yellow]")
        return
    
    table = Table(title="📚 Stories")
    table.add_column("ID", style="cyan")
    table.add_column("Title")
    table.add_column("Genre")
    table.add_column("Books")
    table.add_column("Words")
    table.add_column("Status")
    
    import json
    for story_dir in stories_dir.iterdir():
        if story_dir.is_dir():
            story_file = story_dir / "story.json"
            if story_file.exists():
                with open(story_file) as f:
                    data = json.load(f)
                table.add_row(
                    data.get('story_id', '?'),
                    data.get('title', 'Untitled')[:30],
                    data.get('genre', '?'),
                    str(len(data.get('books', []))),
                    f"{data.get('total_word_count', 0):,}",
                    '✓' if data.get('is_complete') else '○'
                )
    
    console.print(table)


@cli.command()
@click.argument('story_id')
@click.pass_context  
def checkpoints(ctx, story_id):
    """View checkpoint history for a story."""
    config = ctx.obj['config']
    author = AIAuthor(config=config)
    
    async def load():
        await author.load_story(story_id)
        return author
    
    asyncio.run(load())
    
    if not author._checkpoint_manager:
        console.print("[yellow]No checkpoint history found[/yellow]")
        return
    
    history = author._checkpoint_manager.get_checkpoint_history()
    
    if not history:
        console.print("[yellow]No checkpoints recorded yet[/yellow]")
        return
    
    table = Table(title=f"📋 Checkpoint History - {story_id}")
    table.add_column("Time", style="dim")
    table.add_column("Type", style="cyan")
    table.add_column("Title")
    table.add_column("Status")
    table.add_column("Score")
    
    status_colors = {
        'approved': 'green',
        'rejected': 'red',
        'modified': 'yellow',
        'skipped': 'dim',
        'pending': 'yellow',
    }
    
    for cp in history[-20:]:  # Show last 20
        status = cp.status.value if hasattr(cp.status, 'value') else str(cp.status)
        color = status_colors.get(status, 'white')
        score = f"{cp.quality_score:.2f}" if cp.quality_score else "-"
        
        table.add_row(
            cp.created_at.strftime("%H:%M:%S"),
            cp.checkpoint_type.value,
            cp.title[:40],
            f"[{color}]{status}[/{color}]",
            score,
        )
    
    console.print(table)


@cli.command()
@click.option('--host', '-h', default='127.0.0.1', help='Host to bind to')
@click.option('--port', '-p', default=8000, type=int, help='Port to bind to')
@click.pass_context
def serve(ctx, host, port):
    """Start the web interface."""
    console.print(Panel(
        f"Starting AI Author Web Interface\n\n"
        f"[bold]URL:[/bold] http://{host}:{port}",
        title="🌐 Web Server",
        border_style="blue"
    ))
    
    from ai_author.ui.app import run_server
    run_server(host=host, port=port)


@cli.command()
@click.pass_context
def modes(ctx):
    """Show available checkpoint modes and their descriptions."""
    console.print(Panel(
        "[bold]Checkpoint Modes[/bold]\n\n"
        "[red]strict[/red]\n"
        "  Pause at ALL checkpoints: premise, world, characters,\n"
        "  every outline, every chapter. Maximum human control.\n\n"
        "[yellow]standard[/yellow] (default)\n"
        "  Pause at key points: premise, outline, every 5 chapters,\n"
        "  and any quality failures. Balanced approach.\n\n"
        "[blue]minimal[/blue]\n"
        "  Only pause when quality checks fail. Trust the AI for\n"
        "  most decisions, intervene only on problems.\n\n"
        "[green]autonomous[/green]\n"
        "  No checkpoints. Fully autonomous operation.\n"
        "  The AI runs until completion without pausing.\n\n"
        "[dim]Set mode with: ai-author run <story-id> --mode <mode>[/dim]",
        title="🎛️  Checkpoint Modes",
        border_style="cyan"
    ))


def main():
    """Entry point for the CLI."""
    cli(obj={})


if __name__ == '__main__':
    main()
