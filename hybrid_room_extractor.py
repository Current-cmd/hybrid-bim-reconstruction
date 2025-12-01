#!/usr/bin/env python3
"""
HybridBIM Room Boundary Extraction Module
==========================================
Extracts closed room polygons from Manhattan-aligned wall segments.

Based on research paper recommendations:
- 2D projection of walls to floor plane
- Graph-based boundary tracing
- Polygon formation from connected walls
- Room space identification

Author: HybridBIM System
Date: 2025-11-25
"""

import numpy as np
from typing import List, Tuple, Dict, Set, Optional
from shapely.geometry import Polygon, LineString, Point, MultiPolygon
from shapely.ops import unary_union, polygonize
import logging

from hybrid_config import WallSegment

logger = logging.getLogger(__name__)


class RoomBoundary:
    """Represents a detected room with its boundary walls."""
    
    def __init__(self, room_id: int, polygon: Polygon, wall_ids: List[int]):
        self.room_id = room_id
        self.polygon = polygon  # Shapely polygon
        self.wall_ids = wall_ids  # IDs of walls forming this room
        self.area = polygon.area
        self.centroid = polygon.centroid
        self.bounds = polygon.bounds  # (minx, miny, maxx, maxy)
        
    def to_dict(self):
        """Convert to JSON-serializable dict."""
        coords = list(self.polygon.exterior.coords)
        return {
            'room_id': self.room_id,
            'area': float(self.area),
            'centroid': [float(self.centroid.x), float(self.centroid.y)],
            'bounds': [float(b) for b in self.bounds],
            'boundary_polygon': [[float(x), float(y)] for x, y in coords],
            'wall_ids': self.wall_ids,
            'num_walls': len(self.wall_ids)
        }


class HybridRoomExtractor:
    """
    Extracts room boundaries from wall segments.
    
    Algorithm:
    1. Convert walls to 2D line segments (floor plan projection)
    2. Create extended wall lines to find intersections
    3. Use polygon formation to identify closed spaces
    4. Filter valid rooms (minimum area, wall count)
    """
    
    def __init__(self, min_room_area: float = 2.0, min_walls: int = 3):
        """
        Args:
            min_room_area: Minimum room area in m² (default 2m²)
            min_walls: Minimum walls forming a room (default 3)
        """
        self.min_room_area = min_room_area
        self.min_walls = min_walls
        
    def extract_rooms(self, walls: List[WallSegment]) -> List[RoomBoundary]:
        """
        Extract room boundaries from wall segments.
        
        Handles two scenarios:
        1. Closed room layouts (walls form complete polygons)
        2. Corridor layouts (parallel walls with room dividers)
        
        Args:
            walls: List of detected wall segments
            
        Returns:
            List of RoomBoundary objects
        """
        if len(walls) < self.min_walls:
            logger.warning(f"Insufficient walls ({len(walls)}) for room extraction")
            return []
            
        logger.info("=" * 70)
        logger.info("ROOM BOUNDARY EXTRACTION START")
        logger.info("=" * 70)
        logger.info(f"Input: {len(walls)} walls")
        
        # Detect layout type
        layout_type = self._detect_layout_type(walls)
        logger.info(f"Detected layout type: {layout_type}")
        
        if layout_type == "corridor":
            # Corridor-specific extraction
            rooms = self._extract_corridor_rooms(walls)
        else:
            # Standard closed-room extraction
            # Step 1: Convert walls to 2D line segments (with thickness)
            wall_lines = self._create_wall_lines(walls)
            logger.info(f"Created {len(wall_lines)} wall line segments")
            
            # Step 2: Create wall polygons (rectangles with thickness)
            wall_polygons = self._create_wall_polygons(walls)
            logger.info(f"Created {len(wall_polygons)} wall polygons")
            
            # Step 3: Find room spaces using polygon operations
            rooms = self._find_room_spaces(walls, wall_lines, wall_polygons)
            logger.info(f"Detected {len(rooms)} potential room spaces")
        
        # Step 4: Filter valid rooms
        valid_rooms = self._filter_valid_rooms(rooms)
        logger.info(f"Valid rooms after filtering: {len(valid_rooms)}")
        
        logger.info("=" * 70)
        logger.info("ROOM EXTRACTION COMPLETE")
        logger.info(f"Final: {len(valid_rooms)} rooms")
        logger.info("=" * 70)
        
        return valid_rooms
    
    def _detect_layout_type(self, walls: List[WallSegment]) -> str:
        """
        Detect if this is a corridor or closed-room layout.
        
        Corridor indicators:
        - 1+ very long X-aligned wall (>10m - main corridor wall)
        - Multiple Y-aligned walls (room dividers)
        
        Returns:
            "corridor" or "closed_rooms"
        """
        x_aligned = [w for w in walls if w.orientation == "X-aligned"]
        y_aligned = [w for w in walls if w.orientation == "Y-aligned"]
        
        # Check for very long corridor walls
        long_corridor_walls = [w for w in x_aligned if w.length > 10.0]
        
        # If we have at least one very long X-aligned wall, it's likely a corridor
        if len(long_corridor_walls) >= 1 and len(y_aligned) >= 3:
            logger.info(f"Corridor detected: {len(long_corridor_walls)} long walls (>{10.0}m), "
                       f"{len(y_aligned)} potential dividers")
            return "corridor"
        
        return "closed_rooms"
    
    def _extract_corridor_rooms(self, walls: List[WallSegment]) -> List[RoomBoundary]:
        """
        Extract room spaces from corridor layout.
        
        Strategy:
        1. Identify corridor walls (long parallel X-aligned)
        2. Identify room dividers (Y-aligned perpendicular walls)
        3. Create rooms between consecutive dividers
        
        Returns:
            List of RoomBoundary objects
        """
        logger.info("Using corridor-specific room extraction")
        
        # Separate walls by orientation
        x_walls = sorted([w for w in walls if w.orientation == "X-aligned"], 
                        key=lambda w: -w.length)  # Sort by length descending
        y_walls = sorted([w for w in walls if w.orientation == "Y-aligned"],
                        key=lambda w: w.boundary_line_2d[0][0])  # Sort by X position
        
        if len(x_walls) < 1 or len(y_walls) < 2:
            logger.warning("Insufficient walls for corridor room extraction")
            return []
        
        # Find corridor boundaries (top and bottom walls)
        # These are typically the longest X-aligned walls
        corridor_wall_top = max(x_walls, key=lambda w: w.boundary_line_2d[0][1])  # Max Y
        corridor_wall_bottom = min(x_walls, key=lambda w: w.boundary_line_2d[0][1])  # Min Y
        
        corridor_y_min = corridor_wall_bottom.boundary_line_2d[0][1]
        corridor_y_max = corridor_wall_top.boundary_line_2d[0][1]
        
        logger.info(f"Corridor Y-range: {corridor_y_min:.2f}m to {corridor_y_max:.2f}m")
        logger.info(f"Found {len(y_walls)} potential room dividers")
        
        # Group Y-walls by X position (room dividers)
        divider_groups = []
        current_group = []
        last_x = None
        x_tolerance = 1.0  # Group dividers within 1m X-distance
        
        for wall in y_walls:
            wall_x = wall.boundary_line_2d[0][0]
            
            if last_x is None or abs(wall_x - last_x) < x_tolerance:
                current_group.append(wall)
                last_x = wall_x
            else:
                if current_group:
                    divider_groups.append(current_group)
                current_group = [wall]
                last_x = wall_x
        
        if current_group:
            divider_groups.append(current_group)
        
        logger.info(f"Grouped into {len(divider_groups)} divider positions")
        
        # Sort divider groups by X position
        divider_groups.sort(key=lambda g: g[0].boundary_line_2d[0][0])
        
        # Create rooms between consecutive dividers
        rooms = []
        room_id = 0
        
        # Get corridor X-extent from longest wall
        main_corridor_wall = x_walls[0]  # Longest wall
        corridor_x_min = min(main_corridor_wall.boundary_line_2d[0][0],
                            main_corridor_wall.boundary_line_2d[1][0])
        corridor_x_max = max(main_corridor_wall.boundary_line_2d[0][0],
                            main_corridor_wall.boundary_line_2d[1][0])
        
        # Create rooms between dividers
        for i in range(len(divider_groups) - 1):
            divider1 = divider_groups[i]
            divider2 = divider_groups[i + 1]
            
            # Get X positions
            x1 = divider1[0].boundary_line_2d[0][0]
            x2 = divider2[0].boundary_line_2d[0][0]
            
            # Create room rectangle
            room_coords = [
                [x1, corridor_y_min],
                [x2, corridor_y_min],
                [x2, corridor_y_max],
                [x1, corridor_y_max],
                [x1, corridor_y_min]  # Close the loop
            ]
            
            room_poly = Polygon(room_coords)
            
            # Find walls bounding this room
            bounding_walls = []
            # Add dividers
            for wall in divider1 + divider2:
                bounding_walls.append(wall.wall_id)
            # Add corridor walls if they overlap
            for wall in x_walls:
                p1_x = min(wall.boundary_line_2d[0][0], wall.boundary_line_2d[1][0])
                p2_x = max(wall.boundary_line_2d[0][0], wall.boundary_line_2d[1][0])
                if p1_x <= x2 and p2_x >= x1:  # Overlaps with room
                    if wall.wall_id not in bounding_walls:
                        bounding_walls.append(wall.wall_id)
            
            room = RoomBoundary(room_id, room_poly, bounding_walls)
            rooms.append(room)
            logger.info(f"Corridor room {room_id}: X=[{x1:.1f}, {x2:.1f}], area={room.area:.2f}m²")
            room_id += 1
        
        return rooms
        
    def _create_wall_lines(self, walls: List[WallSegment]) -> List[Tuple[LineString, int]]:
        """
        Create 2D line segments from walls (centerlines).
        
        Returns:
            List of (LineString, wall_id) tuples
        """
        wall_lines = []
        
        for wall in walls:
            p1, p2 = wall.boundary_line_2d
            line = LineString([p1, p2])
            wall_lines.append((line, wall.wall_id))
            
        return wall_lines
        
    def _create_wall_polygons(self, walls: List[WallSegment]) -> List[Tuple[Polygon, int]]:
        """
        Create 2D polygons from walls (rectangles with thickness).
        
        Returns:
            List of (Polygon, wall_id) tuples
        """
        wall_polygons = []
        
        for wall in walls:
            # Get wall boundary line and normal
            p1, p2 = wall.boundary_line_2d
            normal = wall.normal_2d
            half_thickness = wall.thickness / 2.0
            
            # Calculate 4 corners of wall rectangle
            offset = normal * half_thickness
            corner1 = p1 + offset
            corner2 = p1 - offset
            corner3 = p2 - offset
            corner4 = p2 + offset
            
            # Create polygon (closed loop)
            coords = [corner1, corner2, corner3, corner4, corner1]
            polygon = Polygon(coords)
            wall_polygons.append((polygon, wall.wall_id))
            
        return wall_polygons
        
    def _find_room_spaces(
        self,
        walls: List[WallSegment],
        wall_lines: List[Tuple[LineString, int]],
        wall_polygons: List[Tuple[Polygon, int]]
    ) -> List[RoomBoundary]:
        """
        Find room spaces by analyzing wall arrangements.
        
        Strategy:
        1. Create extended wall lines to capture intersections
        2. Use polygonize to find enclosed spaces
        3. Map rooms to their bounding walls
        """
        rooms = []
        
        # Extract just the LineStrings for polygonize
        lines = [line for line, _ in wall_lines]
        
        # Create extended lines to ensure proper intersections
        extended_lines = []
        extension_factor = 0.5  # Extend by 50cm at each end
        
        for line, wall_id in wall_lines:
            coords = list(line.coords)
            if len(coords) >= 2:
                p1 = np.array(coords[0])
                p2 = np.array(coords[-1])
                direction = p2 - p1
                length = np.linalg.norm(direction)
                
                if length > 0:
                    direction = direction / length
                    # Extend both ends
                    new_p1 = p1 - direction * extension_factor
                    new_p2 = p2 + direction * extension_factor
                    extended_line = LineString([new_p1, new_p2])
                    extended_lines.append(extended_line)
                else:
                    extended_lines.append(line)
            else:
                extended_lines.append(line)
        
        # Attempt to form polygons from extended lines
        try:
            # Polygonize finds all closed regions formed by intersecting lines
            polygons = list(polygonize(extended_lines))
            logger.info(f"Polygonize found {len(polygons)} potential spaces")
            
            # For each polygon, find which walls bound it
            for idx, poly in enumerate(polygons):
                if not poly.is_valid or poly.is_empty:
                    continue
                    
                # Find walls that are adjacent to this polygon
                bounding_walls = self._find_bounding_walls(poly, walls)
                
                if len(bounding_walls) >= self.min_walls:
                    room = RoomBoundary(idx, poly, bounding_walls)
                    rooms.append(room)
                    
        except Exception as e:
            logger.warning(f"Polygonize failed: {e}")
            # Fallback: try to find rooms using grid-based approach
            rooms = self._find_rooms_grid_based(walls, wall_polygons)
            
        return rooms
        
    def _find_bounding_walls(self, room_poly: Polygon, walls: List[WallSegment]) -> List[int]:
        """
        Find which walls bound a given room polygon.
        
        A wall bounds a room if its centerline is close to the room boundary.
        """
        bounding_wall_ids = []
        boundary = room_poly.boundary
        
        for wall in walls:
            p1, p2 = wall.boundary_line_2d
            wall_line = LineString([p1, p2])
            
            # Check if wall line is close to room boundary
            distance = wall_line.distance(boundary)
            
            # If wall centerline is within thickness + margin of room boundary
            threshold = wall.thickness / 2.0 + 0.15  # 15cm margin
            
            if distance < threshold:
                bounding_wall_ids.append(wall.wall_id)
                
        return bounding_wall_ids
        
    def _find_rooms_grid_based(
        self,
        walls: List[WallSegment],
        wall_polygons: List[Tuple[Polygon, int]]
    ) -> List[RoomBoundary]:
        """
        Fallback: Grid-based room detection.
        
        Creates a grid of test points and identifies connected open spaces.
        """
        logger.info("Using grid-based fallback for room detection")
        
        # Get bounding box of all walls
        all_points = np.vstack([wall.boundary_line_2d for wall in walls])
        min_x, min_y = all_points.min(axis=0)
        max_x, max_y = all_points.max(axis=0)
        
        # Create union of all wall polygons
        wall_geoms = [poly for poly, _ in wall_polygons]
        wall_union = unary_union(wall_geoms)
        
        # Create bounding box polygon
        bbox = Polygon([
            [min_x - 1, min_y - 1],
            [max_x + 1, min_y - 1],
            [max_x + 1, max_y + 1],
            [min_x - 1, max_y + 1]
        ])
        
        # Room space = bounding box - walls
        try:
            room_space = bbox.difference(wall_union)
            
            rooms = []
            # Handle both single polygon and multi-polygon results
            if isinstance(room_space, Polygon):
                polys = [room_space]
            elif isinstance(room_space, MultiPolygon):
                polys = list(room_space.geoms)
            else:
                polys = []
                
            for idx, poly in enumerate(polys):
                if poly.is_valid and not poly.is_empty and poly.area > self.min_room_area:
                    bounding_walls = self._find_bounding_walls(poly, walls)
                    if len(bounding_walls) >= self.min_walls:
                        room = RoomBoundary(idx, poly, bounding_walls)
                        rooms.append(room)
                        
            return rooms
            
        except Exception as e:
            logger.error(f"Grid-based room detection failed: {e}")
            return []
        
    def _filter_valid_rooms(self, rooms: List[RoomBoundary]) -> List[RoomBoundary]:
        """
        Filter rooms based on validity criteria.
        
        Filters:
        - Minimum area
        - Minimum number of walls
        - Valid polygon geometry
        """
        valid_rooms = []
        
        for room in rooms:
            # Check area
            if room.area < self.min_room_area:
                logger.debug(f"Room {room.room_id} rejected: area {room.area:.2f}m² < {self.min_room_area}m²")
                continue
                
            # Check wall count
            if len(room.wall_ids) < self.min_walls:
                logger.debug(f"Room {room.room_id} rejected: {len(room.wall_ids)} walls < {self.min_walls}")
                continue
                
            # Check polygon validity
            if not room.polygon.is_valid or room.polygon.is_empty:
                logger.debug(f"Room {room.room_id} rejected: invalid polygon")
                continue
                
            valid_rooms.append(room)
            logger.info(f"Room {room.room_id}: area={room.area:.2f}m², walls={len(room.wall_ids)}, bounds={room.bounds}")
            
        return valid_rooms
        
    def visualize_rooms_2d(self, rooms: List[RoomBoundary], walls: List[WallSegment]) -> 'matplotlib.figure.Figure':
        """
        Create 2D visualization of detected rooms.
        
        Args:
            rooms: List of room boundaries
            walls: List of wall segments
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MPLPolygon
        from matplotlib.collections import PatchCollection
        
        fig, ax = plt.subplots(figsize=(16, 12))
        
        # Plot walls as gray rectangles
        wall_patches = []
        for wall in walls:
            p1, p2 = wall.boundary_line_2d
            normal = wall.normal_2d
            half_thickness = wall.thickness / 2.0
            offset = normal * half_thickness
            
            corners = np.array([
                p1 + offset,
                p1 - offset,
                p2 - offset,
                p2 + offset
            ])
            
            patch = MPLPolygon(corners, closed=True, facecolor='gray', edgecolor='black', linewidth=0.5, alpha=0.3)
            wall_patches.append(patch)
            
        wall_collection = PatchCollection(wall_patches, match_original=True)
        ax.add_collection(wall_collection)
        
        # Plot rooms with different colors
        colors = plt.cm.tab20(np.linspace(0, 1, max(len(rooms), 1)))
        
        for room, color in zip(rooms, colors):
            coords = list(room.polygon.exterior.coords)
            room_patch = MPLPolygon(coords, closed=True, facecolor=color, edgecolor='red', 
                                   linewidth=2, alpha=0.3, label=f'Room {room.room_id}')
            ax.add_patch(room_patch)
            
            # Add room label at centroid
            cx, cy = room.centroid.x, room.centroid.y
            ax.text(cx, cy, f'R{room.room_id}\n{room.area:.1f}m²', 
                   ha='center', va='center', fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_xlabel('X (m)', fontsize=12)
        ax.set_ylabel('Y (m)', fontsize=12)
        ax.set_title('Room Boundary Extraction - Floor Plan View', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        
        # Legend
        if rooms:
            ax.legend(loc='upper right', fontsize=8)
        
        plt.tight_layout()
        return fig
