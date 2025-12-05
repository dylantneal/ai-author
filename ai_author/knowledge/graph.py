"""
Knowledge Graph for Story Canon.

The knowledge graph serves as the single source of truth for all story facts.
It stores characters, locations, events, relationships, and their connections
in a structured, queryable format.

Supports both in-memory NetworkX graphs (for development) and Neo4j (for production).
"""

import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, Any, Iterator
from pydantic import BaseModel, Field
import networkx as nx
import uuid


class NodeType(str, Enum):
    """Types of nodes in the knowledge graph."""
    CHARACTER = "character"
    LOCATION = "location"
    FACTION = "faction"
    EVENT = "event"
    ITEM = "item"
    CONCEPT = "concept"  # Abstract concepts like prophecies, magic rules
    PLOT_POINT = "plot_point"
    CHAPTER = "chapter"
    SCENE = "scene"


class EdgeType(str, Enum):
    """Types of relationships between nodes."""
    # Character relationships
    KNOWS = "knows"
    RELATED_TO = "related_to"
    LOVES = "loves"
    HATES = "hates"
    ALLIES_WITH = "allies_with"
    ENEMIES_WITH = "enemies_with"
    MENTORS = "mentors"
    SERVES = "serves"
    
    # Location relationships
    LOCATED_IN = "located_in"
    TRAVELED_TO = "traveled_to"
    RULES = "rules"
    BORN_IN = "born_in"
    DIED_IN = "died_in"
    
    # Event relationships
    PARTICIPATED_IN = "participated_in"
    CAUSED = "caused"
    WITNESSED = "witnessed"
    RESULTED_IN = "resulted_in"
    
    # Faction relationships
    MEMBER_OF = "member_of"
    LEADS = "leads"
    ALLIED_WITH = "allied_with"
    AT_WAR_WITH = "at_war_with"
    
    # Item relationships
    OWNS = "owns"
    CREATED = "created"
    DESTROYED = "destroyed"
    SEEKS = "seeks"
    
    # Plot relationships
    FORESHADOWS = "foreshadows"
    RESOLVES = "resolves"
    CONFLICTS_WITH = "conflicts_with"
    
    # Temporal
    HAPPENS_BEFORE = "happens_before"
    HAPPENS_AFTER = "happens_after"
    CONCURRENT_WITH = "concurrent_with"
    
    # General
    RELATED = "related"
    MENTIONED_IN = "mentioned_in"


class FactStatus(str, Enum):
    """Status of a fact in the knowledge graph."""
    PROVISIONAL = "provisional"  # From draft, may change
    CANON = "canon"  # Finalized and locked
    RETCONNED = "retconned"  # Was true, now changed
    SPECULATIVE = "speculative"  # Planned but not written


class KnowledgeNode(BaseModel):
    """A node in the knowledge graph."""
    
    node_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    node_type: NodeType
    name: str
    
    # Core data
    properties: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    
    # Provenance
    status: FactStatus = FactStatus.PROVISIONAL
    source_book: Optional[int] = None
    source_chapter: Optional[int] = None
    introduced_at: Optional[str] = None  # Timestamp
    
    # Version tracking
    version: int = 1
    previous_versions: list[dict] = Field(default_factory=list)
    
    # Meta
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class KnowledgeEdge(BaseModel):
    """An edge/relationship in the knowledge graph."""
    
    edge_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    source_id: str
    target_id: str
    edge_type: EdgeType
    
    # Edge properties
    properties: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    strength: float = 1.0  # Relationship strength/importance
    
    # Temporal scope
    valid_from_chapter: Optional[int] = None
    valid_until_chapter: Optional[int] = None  # None means still valid
    
    # Provenance
    status: FactStatus = FactStatus.PROVISIONAL
    source_book: Optional[int] = None
    source_chapter: Optional[int] = None
    
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class StoryKnowledgeGraph:
    """
    Knowledge graph for maintaining story canon and continuity.
    
    Uses NetworkX for the graph structure with support for:
    - Adding/updating/querying nodes and edges
    - Finding inconsistencies
    - Temporal queries (what was true at chapter X?)
    - Saving/loading from disk
    """
    
    def __init__(self, story_id: str, data_dir: Optional[Path] = None):
        self.story_id = story_id
        self.data_dir = data_dir or Path("./data/knowledge")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self._graph = nx.MultiDiGraph()  # Allows multiple edges between nodes
        self._nodes: dict[str, KnowledgeNode] = {}
        self._edges: dict[str, KnowledgeEdge] = {}
        
        # Index for fast lookups
        self._type_index: dict[NodeType, set[str]] = {t: set() for t in NodeType}
        self._name_index: dict[str, str] = {}  # lowercase name -> node_id
    
    # ==================== Node Operations ====================
    
    def add_node(self, node: KnowledgeNode) -> str:
        """Add a node to the graph."""
        self._nodes[node.node_id] = node
        self._graph.add_node(node.node_id, **node.model_dump())
        
        # Update indexes
        self._type_index[node.node_type].add(node.node_id)
        self._name_index[node.name.lower()] = node.node_id
        
        return node.node_id
    
    def get_node(self, node_id: str) -> Optional[KnowledgeNode]:
        """Get a node by ID."""
        return self._nodes.get(node_id)
    
    def get_node_by_name(self, name: str) -> Optional[KnowledgeNode]:
        """Get a node by name (case-insensitive)."""
        node_id = self._name_index.get(name.lower())
        if node_id:
            return self._nodes.get(node_id)
        return None
    
    def update_node(self, node_id: str, updates: dict[str, Any]) -> bool:
        """Update a node's properties."""
        node = self._nodes.get(node_id)
        if not node:
            return False
        
        # Store previous version
        node.previous_versions.append(node.model_dump())
        node.version += 1
        
        # Apply updates
        for key, value in updates.items():
            if hasattr(node, key):
                setattr(node, key, value)
            else:
                node.properties[key] = value
        
        node.updated_at = datetime.now()
        self._graph.nodes[node_id].update(node.model_dump())
        
        return True
    
    def delete_node(self, node_id: str) -> bool:
        """Remove a node from the graph."""
        node = self._nodes.get(node_id)
        if not node:
            return False
        
        # Remove from indexes
        self._type_index[node.node_type].discard(node_id)
        self._name_index.pop(node.name.lower(), None)
        
        # Remove from graph (and all connected edges)
        self._graph.remove_node(node_id)
        del self._nodes[node_id]
        
        # Remove associated edges
        edges_to_remove = [
            eid for eid, edge in self._edges.items()
            if edge.source_id == node_id or edge.target_id == node_id
        ]
        for eid in edges_to_remove:
            del self._edges[eid]
        
        return True
    
    def get_nodes_by_type(self, node_type: NodeType) -> list[KnowledgeNode]:
        """Get all nodes of a specific type."""
        return [self._nodes[nid] for nid in self._type_index[node_type]]
    
    # ==================== Edge Operations ====================
    
    def add_edge(self, edge: KnowledgeEdge) -> str:
        """Add an edge to the graph."""
        if edge.source_id not in self._nodes or edge.target_id not in self._nodes:
            raise ValueError("Source or target node does not exist")
        
        self._edges[edge.edge_id] = edge
        self._graph.add_edge(
            edge.source_id, 
            edge.target_id, 
            key=edge.edge_id,
            **edge.model_dump()
        )
        
        return edge.edge_id
    
    def get_edge(self, edge_id: str) -> Optional[KnowledgeEdge]:
        """Get an edge by ID."""
        return self._edges.get(edge_id)
    
    def get_edges_between(
        self, 
        source_id: str, 
        target_id: str, 
        edge_type: Optional[EdgeType] = None
    ) -> list[KnowledgeEdge]:
        """Get all edges between two nodes."""
        edges = []
        for edge in self._edges.values():
            if edge.source_id == source_id and edge.target_id == target_id:
                if edge_type is None or edge.edge_type == edge_type:
                    edges.append(edge)
        return edges
    
    def get_node_edges(
        self, 
        node_id: str, 
        direction: str = "both",
        edge_type: Optional[EdgeType] = None
    ) -> list[KnowledgeEdge]:
        """Get all edges connected to a node."""
        edges = []
        for edge in self._edges.values():
            matches = False
            if direction in ("out", "both") and edge.source_id == node_id:
                matches = True
            if direction in ("in", "both") and edge.target_id == node_id:
                matches = True
            
            if matches and (edge_type is None or edge.edge_type == edge_type):
                edges.append(edge)
        
        return edges
    
    # ==================== Query Operations ====================
    
    def query(
        self,
        node_type: Optional[NodeType] = None,
        status: Optional[FactStatus] = None,
        book: Optional[int] = None,
        chapter: Optional[int] = None,
        properties: Optional[dict] = None,
    ) -> list[KnowledgeNode]:
        """Query nodes with filters."""
        results = []
        
        candidates = (
            self._type_index[node_type] if node_type 
            else set(self._nodes.keys())
        )
        
        for node_id in candidates:
            node = self._nodes[node_id]
            
            # Apply filters
            if status and node.status != status:
                continue
            if book and node.source_book != book:
                continue
            if chapter and node.source_chapter != chapter:
                continue
            if properties:
                match = all(
                    node.properties.get(k) == v 
                    for k, v in properties.items()
                )
                if not match:
                    continue
            
            results.append(node)
        
        return results
    
    def find_related(
        self, 
        node_id: str, 
        depth: int = 1,
        edge_types: Optional[list[EdgeType]] = None
    ) -> list[tuple[KnowledgeNode, KnowledgeEdge, int]]:
        """Find nodes related to a given node up to a certain depth."""
        visited = set()
        results = []
        queue = [(node_id, 0)]
        
        while queue:
            current_id, current_depth = queue.pop(0)
            if current_id in visited or current_depth > depth:
                continue
            visited.add(current_id)
            
            for edge in self.get_node_edges(current_id):
                target_id = (
                    edge.target_id if edge.source_id == current_id 
                    else edge.source_id
                )
                
                if target_id in visited:
                    continue
                
                if edge_types and edge.edge_type not in edge_types:
                    continue
                
                target_node = self._nodes.get(target_id)
                if target_node:
                    results.append((target_node, edge, current_depth + 1))
                    if current_depth + 1 < depth:
                        queue.append((target_id, current_depth + 1))
        
        return results
    
    def get_character_knowledge(self, character_id: str) -> dict[str, Any]:
        """Get all knowledge associated with a character."""
        character = self.get_node(character_id)
        if not character or character.node_type != NodeType.CHARACTER:
            return {}
        
        result = {
            "character": character.model_dump(),
            "relationships": [],
            "locations_visited": [],
            "events_participated": [],
            "items_owned": [],
            "factions": [],
        }
        
        edges = self.get_node_edges(character_id)
        for edge in edges:
            other_id = (
                edge.target_id if edge.source_id == character_id 
                else edge.source_id
            )
            other_node = self.get_node(other_id)
            if not other_node:
                continue
            
            entry = {
                "node": other_node.model_dump(),
                "relationship": edge.edge_type.value,
                "edge": edge.model_dump(),
            }
            
            if other_node.node_type == NodeType.CHARACTER:
                result["relationships"].append(entry)
            elif other_node.node_type == NodeType.LOCATION:
                result["locations_visited"].append(entry)
            elif other_node.node_type == NodeType.EVENT:
                result["events_participated"].append(entry)
            elif other_node.node_type == NodeType.ITEM:
                result["items_owned"].append(entry)
            elif other_node.node_type == NodeType.FACTION:
                result["factions"].append(entry)
        
        return result
    
    # ==================== Consistency Checking ====================
    
    def find_inconsistencies(self) -> list[dict[str, Any]]:
        """Find potential inconsistencies in the knowledge graph."""
        issues = []
        
        # Check for characters marked as dead but with later events
        deceased_chars = [
            n for n in self.get_nodes_by_type(NodeType.CHARACTER)
            if n.properties.get("status") == "deceased"
        ]
        
        for char in deceased_chars:
            death_chapter = char.properties.get("death_chapter", 0)
            for edge in self.get_node_edges(char.node_id, direction="out"):
                if edge.edge_type == EdgeType.PARTICIPATED_IN:
                    event = self.get_node(edge.target_id)
                    if event and event.source_chapter and event.source_chapter > death_chapter:
                        issues.append({
                            "type": "dead_character_active",
                            "character": char.name,
                            "character_id": char.node_id,
                            "event": event.name if event else "unknown",
                            "death_chapter": death_chapter,
                            "event_chapter": event.source_chapter if event else None,
                            "severity": "high",
                        })
        
        # Check for orphaned nodes (no connections)
        for node_id, node in self._nodes.items():
            if node.node_type not in [NodeType.CONCEPT, NodeType.CHAPTER]:
                edges = self.get_node_edges(node_id)
                if not edges:
                    issues.append({
                        "type": "orphaned_node",
                        "node_type": node.node_type.value,
                        "name": node.name,
                        "node_id": node_id,
                        "severity": "low",
                    })
        
        # Check for duplicate names within same type
        name_by_type: dict[NodeType, dict[str, list[str]]] = {}
        for node in self._nodes.values():
            if node.node_type not in name_by_type:
                name_by_type[node.node_type] = {}
            name_lower = node.name.lower()
            if name_lower not in name_by_type[node.node_type]:
                name_by_type[node.node_type][name_lower] = []
            name_by_type[node.node_type][name_lower].append(node.node_id)
        
        for node_type, names in name_by_type.items():
            for name, ids in names.items():
                if len(ids) > 1:
                    issues.append({
                        "type": "duplicate_name",
                        "node_type": node_type.value,
                        "name": name,
                        "node_ids": ids,
                        "severity": "medium",
                    })
        
        return issues
    
    # ==================== Persistence ====================
    
    def save(self, filename: Optional[str] = None):
        """Save the knowledge graph to disk."""
        filename = filename or f"{self.story_id}_knowledge.json"
        filepath = self.data_dir / filename
        
        data = {
            "story_id": self.story_id,
            "nodes": {nid: n.model_dump(mode="json") for nid, n in self._nodes.items()},
            "edges": {eid: e.model_dump(mode="json") for eid, e in self._edges.items()},
            "saved_at": datetime.now().isoformat(),
        }
        
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)
    
    def load(self, filename: Optional[str] = None) -> bool:
        """Load the knowledge graph from disk."""
        filename = filename or f"{self.story_id}_knowledge.json"
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            return False
        
        with open(filepath, "r") as f:
            data = json.load(f)
        
        # Clear existing data
        self._graph.clear()
        self._nodes.clear()
        self._edges.clear()
        self._type_index = {t: set() for t in NodeType}
        self._name_index.clear()
        
        # Load nodes
        for node_id, node_data in data.get("nodes", {}).items():
            node = KnowledgeNode(**node_data)
            self.add_node(node)
        
        # Load edges
        for edge_id, edge_data in data.get("edges", {}).items():
            edge = KnowledgeEdge(**edge_data)
            try:
                self.add_edge(edge)
            except ValueError:
                # Skip edges with missing nodes
                pass
        
        return True
    
    # ==================== Statistics ====================
    
    def get_statistics(self) -> dict[str, Any]:
        """Get statistics about the knowledge graph."""
        type_counts = {t.value: len(ids) for t, ids in self._type_index.items()}
        
        status_counts = {"provisional": 0, "canon": 0, "retconned": 0, "speculative": 0}
        for node in self._nodes.values():
            status_counts[node.status.value] = status_counts.get(node.status.value, 0) + 1
        
        return {
            "total_nodes": len(self._nodes),
            "total_edges": len(self._edges),
            "nodes_by_type": type_counts,
            "nodes_by_status": status_counts,
            "graph_density": nx.density(self._graph) if self._nodes else 0,
        }
    
    def generate_summary(self) -> str:
        """Generate a human-readable summary of the knowledge graph."""
        stats = self.get_statistics()
        
        lines = [
            f"# Knowledge Graph Summary",
            f"\nTotal Nodes: {stats['total_nodes']}",
            f"Total Edges: {stats['total_edges']}",
            f"\n## Nodes by Type:",
        ]
        
        for node_type, count in stats['nodes_by_type'].items():
            if count > 0:
                lines.append(f"- {node_type.title()}: {count}")
        
        lines.append(f"\n## Nodes by Status:")
        for status, count in stats['nodes_by_status'].items():
            if count > 0:
                lines.append(f"- {status.title()}: {count}")
        
        # List key characters
        characters = self.get_nodes_by_type(NodeType.CHARACTER)
        if characters:
            lines.append(f"\n## Key Characters ({len(characters)}):")
            for char in characters[:10]:  # Top 10
                lines.append(f"- {char.name}")
        
        return "\n".join(lines)

