"""
Markdown export for manuscripts.

Exports the manuscript as a formatted Markdown document.
"""

from pathlib import Path
from typing import Optional
from datetime import datetime

from ai_author.models.story import Story, Book


class MarkdownExporter:
    """Export manuscripts to Markdown format."""
    
    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or Path("./data/exports")
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def export_book(
        self,
        story: Story,
        book_number: int = 1,
        include_metadata: bool = True,
    ) -> str:
        """Export a single book as Markdown."""
        book = story.get_book(book_number)
        if not book:
            return ""
        
        lines = []
        
        # Title page
        lines.append(f"# {book.title}")
        if story.series_name:
            lines.append(f"## {story.series_name} - Book {book_number}")
        lines.append("")
        
        if include_metadata:
            lines.append("---")
            lines.append(f"**Genre:** {story.genre}")
            lines.append(f"**Tone:** {story.tone}")
            lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d')}")
            lines.append("---")
            lines.append("")
        
        # Synopsis
        if book.synopsis:
            lines.append("## Synopsis")
            lines.append("")
            lines.append(book.synopsis)
            lines.append("")
            lines.append("---")
            lines.append("")
        
        # Chapters
        for chapter in book.chapters:
            lines.append(f"## Chapter {chapter.chapter_number}: {chapter.title}")
            lines.append("")
            lines.append(chapter.content)
            lines.append("")
            lines.append("---")
            lines.append("")
        
        return "\n".join(lines)
    
    def export_series(
        self,
        story: Story,
        include_metadata: bool = True,
    ) -> str:
        """Export the entire series as Markdown."""
        lines = []
        
        # Series title
        lines.append(f"# {story.title}")
        if story.series_name:
            lines.append(f"### {story.series_name}")
        lines.append("")
        
        if include_metadata:
            lines.append("---")
            lines.append(f"**Genre:** {story.genre}")
            lines.append(f"**Tone:** {story.tone}")
            lines.append(f"**Books:** {len(story.books)}")
            lines.append(f"**Total Words:** {story.total_word_count:,}")
            lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d')}")
            lines.append("---")
            lines.append("")
        
        # Series premise
        if story.series_premise:
            lines.append("## Series Premise")
            lines.append("")
            lines.append(story.series_premise)
            lines.append("")
            lines.append("---")
            lines.append("")
        
        # Each book
        for book in story.books:
            lines.append(f"# Book {book.book_number}: {book.title}")
            lines.append("")
            
            if book.synopsis:
                lines.append(f"*{book.synopsis}*")
                lines.append("")
            
            for chapter in book.chapters:
                lines.append(f"## Chapter {chapter.chapter_number}: {chapter.title}")
                lines.append("")
                lines.append(chapter.content)
                lines.append("")
            
            lines.append("---")
            lines.append("")
        
        return "\n".join(lines)
    
    def save_book(
        self,
        story: Story,
        book_number: int = 1,
        filename: Optional[str] = None,
    ) -> Path:
        """Save a book to a Markdown file."""
        content = self.export_book(story, book_number)
        
        if not filename:
            safe_title = "".join(c for c in story.title if c.isalnum() or c in " -_")
            filename = f"{safe_title}_book{book_number}.md"
        
        filepath = self.output_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        
        return filepath
    
    def save_series(
        self,
        story: Story,
        filename: Optional[str] = None,
    ) -> Path:
        """Save the entire series to a Markdown file."""
        content = self.export_series(story)
        
        if not filename:
            safe_title = "".join(c for c in story.title if c.isalnum() or c in " -_")
            filename = f"{safe_title}_complete.md"
        
        filepath = self.output_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        
        return filepath

