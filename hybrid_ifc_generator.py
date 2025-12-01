#!/usr/bin/env python3
"""
HybridBIM IFC Generator Module
================================
Staged IFC generation for walls-only BIM models.

Pipeline:
1. Wall segments → Pickle (intermediate storage)
2. Pickle → IFC4 (IfcWall entities only)

Based on:
- bbox_to_ifc_converter.py (Incremental staged approach)
- IFC4 current guidelines for proper schema compliance

Features:
- Walls-only mode (no floor/ceiling) - as per requirements
- IfcExtrudedAreaSolid geometry representation
- Proper IFC4 project structure
- Staged conversion for flexibility

Author: HybridBIM System
Date: 2025-11-25
"""

import ifcopenshell
import ifcopenshell.guid
import numpy as np
import pickle
import json
import time
from pathlib import Path
from typing import List, Optional, Tuple, Dict
import logging

from hybrid_config import WallSegment, ReconstructionMetadata

try:
    from hybrid_room_extractor import HybridRoomExtractor, RoomBoundary
    ROOM_EXTRACTION_AVAILABLE = True
except ImportError:
    ROOM_EXTRACTION_AVAILABLE = False
    logger.warning("Room extraction not available - shapely not installed")


# ============================================================================
# LOGGING SETUP
# ============================================================================

logger = logging.getLogger(__name__)


# ============================================================================
# HYBRID IFC GENERATOR CLASS
# ============================================================================

class HybridIFCGenerator:
    """
    Staged IFC generation pipeline for walls-only BIM models.
    
    Based on:
    - bbox_to_ifc_converter.py (staged approach)
    - IFC4 current guidelines
    """
    
    def __init__(self, ifc_schema: str = "IFC4"):
        """
        Initialize IFC generator.
        
        Args:
            ifc_schema: IFC schema version (default "IFC4")
        """
        self.ifc_schema = ifc_schema
        logger.info(f"HybridIFCGenerator initialized (schema={ifc_schema})")
    
    # ========================================================================
    # STAGE 1: PICKLE EXPORT
    # ========================================================================
    
    def walls_to_pickle(
        self,
        walls: List[WallSegment],
        output_path: Path,
        metadata: Optional[ReconstructionMetadata] = None
    ) -> None:
        """
        Export wall segments to pickle file.
        
        Based on: Incremental staged approach
        
        Args:
            walls: List of WallSegment objects
            output_path: Output pickle file path
            metadata: Optional reconstruction metadata
        """
        logger.info(f"Exporting {len(walls)} walls to pickle: {output_path}")
        
        export_data = {
            'walls': walls,
            'metadata': metadata,
            'version': '1.0',
            'timestamp': time.time()
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(export_data, f)
        
        logger.info(f"Pickle export complete: {output_path}")
    
    def walls_to_json(
        self,
        walls: List[WallSegment],
        output_path: Path,
        metadata: Optional[ReconstructionMetadata] = None
    ) -> None:
        """
        Export wall segments to human-readable JSON.
        
        Args:
            walls: List of WallSegment objects
            output_path: Output JSON file path
            metadata: Optional reconstruction metadata
        """
        logger.info(f"Exporting {len(walls)} walls to JSON: {output_path}")
        
        json_data = {
            'metadata': metadata.to_dict() if metadata else {},
            'walls': [wall.to_dict() for wall in walls],
            'summary': {
                'total_walls': len(walls),
                'x_aligned': sum(1 for w in walls if w.orientation == "X-aligned"),
                'y_aligned': sum(1 for w in walls if w.orientation == "Y-aligned"),
                'total_points': sum(w.num_points for w in walls),
                'avg_height': np.mean([w.height for w in walls]) if walls else 0,
                'avg_length': np.mean([w.length for w in walls]) if walls else 0,
                'avg_thickness': np.mean([w.thickness for w in walls]) if walls else 0
            }
        }
        
        with open(output_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        logger.info(f"JSON export complete: {output_path}")
    
    # ========================================================================
    # STAGE 2: IFC GENERATION
    # ========================================================================
    
    def generate_ifc(
        self,
        walls: List[WallSegment],
        output_path: Path,
        project_name: str = "HybridBIM Reconstruction",
        extract_rooms: bool = True
    ) -> None:
        """
        Generate IFC4 file from wall segments with room space extraction.
        
        Args:
            walls: List of WallSegment objects
            output_path: Output IFC file path
            project_name: Project name for IFC
            extract_rooms: Whether to extract and add room spaces (default True)
        """
        logger.info("=" * 60)
        logger.info("IFC GENERATION START")
        logger.info("=" * 60)
        logger.info(f"Generating IFC4 file: {output_path}")
        logger.info(f"Walls: {len(walls)}")
        logger.info(f"Room extraction: {extract_rooms and ROOM_EXTRACTION_AVAILABLE}")
        
        start_time = time.time()
        
        # Create IFC project structure
        ifc, storey, body_context, owner_history = self._create_ifc_project(project_name)
        
        # Extract room boundaries if enabled
        rooms = []
        wall_entities = {}  # Map wall_id -> IfcWall entity
        
        if extract_rooms and ROOM_EXTRACTION_AVAILABLE:
            try:
                logger.info("Extracting room boundaries...")
                extractor = HybridRoomExtractor(min_room_area=2.0, min_walls=3)
                rooms = extractor.extract_rooms(walls)
                logger.info(f"Extracted {len(rooms)} rooms")
            except Exception as e:
                logger.warning(f"Room extraction failed: {e}")
                rooms = []
        
        # Add walls
        logger.info("Adding wall entities...")
        walls_added, wall_entities = self._add_walls_to_ifc_with_tracking(
            ifc, storey, body_context, owner_history, walls
        )
        
        # Add room spaces if extracted
        rooms_added = 0
        if rooms:
            logger.info("Adding room space entities...")
            rooms_added = self._add_rooms_to_ifc(
                ifc, storey, body_context, owner_history, rooms, wall_entities
            )
        
        # Write IFC file
        logger.info(f"Writing IFC file: {output_path}")
        ifc.write(str(output_path))
        
        # Get file size
        file_size = output_path.stat().st_size
        generation_time = time.time() - start_time
        
        logger.info("=" * 60)
        logger.info("IFC GENERATION COMPLETE")
        logger.info(f"File: {output_path}")
        logger.info(f"Size: {file_size:,} bytes")
        logger.info(f"Walls added: {walls_added}")
        logger.info(f"Rooms added: {rooms_added}")
        logger.info(f"Processing time: {generation_time:.2f}s")
        logger.info("=" * 60)
    
    def _create_ifc_project(self, project_name: str):
        """
        Create IFC4 project structure with proper schema.
        
        Based on: bbox_to_ifc_converter.py
        Following IFC4 current guidelines.
        
        Returns:
            Tuple of (ifc, storey, body_context, owner_history)
        """
        logger.debug("Creating IFC4 project structure...")
        
        # Create IFC file
        ifc = ifcopenshell.file(schema=self.ifc_schema)
        
        # === Person and Organization ===
        person = ifc.create_entity("IfcPerson")
        org = ifc.create_entity("IfcOrganization", Name="HybridBIM")
        user = ifc.create_entity(
            "IfcPersonAndOrganization",
            ThePerson=person,
            TheOrganization=org
        )
        
        # === Application ===
        app = ifc.create_entity(
            "IfcApplication",
            ApplicationDeveloper=org,
            Version="1.0",
            ApplicationFullName="HybridBIM Wall Reconstructor",
            ApplicationIdentifier="HBIM"
        )
        
        # === Owner History ===
        owner_history = ifc.create_entity(
            "IfcOwnerHistory",
            OwningUser=user,
            OwningApplication=app,
            ChangeAction="ADDED",
            CreationDate=int(time.time())
        )
        
        # === Unit System ===
        length_unit = ifc.create_entity(
            "IfcSIUnit",
            UnitType="LENGTHUNIT",
            Name="METRE"
        )
        area_unit = ifc.create_entity(
            "IfcSIUnit",
            UnitType="AREAUNIT",
            Name="SQUARE_METRE"
        )
        volume_unit = ifc.create_entity(
            "IfcSIUnit",
            UnitType="VOLUMEUNIT",
            Name="CUBIC_METRE"
        )
        angular_unit = ifc.create_entity(
            "IfcSIUnit",
            UnitType="PLANEANGLEUNIT",
            Name="RADIAN"
        )
        
        units = ifc.create_entity(
            "IfcUnitAssignment",
            Units=[length_unit, area_unit, volume_unit, angular_unit]
        )
        
        # === Geometric Coordinate System ===
        origin = ifc.create_entity(
            "IfcCartesianPoint",
            Coordinates=[0.0, 0.0, 0.0]
        )
        x_axis = ifc.create_entity(
            "IfcDirection",
            DirectionRatios=[1.0, 0.0, 0.0]
        )
        z_axis = ifc.create_entity(
            "IfcDirection",
            DirectionRatios=[0.0, 0.0, 1.0]
        )
        
        placement = ifc.create_entity(
            "IfcAxis2Placement3D",
            Location=origin,
            Axis=z_axis,
            RefDirection=x_axis
        )
        
        # === Geometric Representation Context ===
        context = ifc.create_entity(
            "IfcGeometricRepresentationContext",
            ContextIdentifier="Model",
            ContextType="Model",
            CoordinateSpaceDimension=3,
            Precision=1e-5,
            WorldCoordinateSystem=placement
        )
        
        # === Body Subcontext ===
        body_context = ifc.create_entity(
            "IfcGeometricRepresentationSubContext",
            ContextIdentifier="Body",
            ContextType="Model",
            ParentContext=context,
            TargetView="MODEL_VIEW"
        )
        
        # === Project ===
        project = ifc.create_entity(
            "IfcProject",
            GlobalId=ifcopenshell.guid.new(),
            OwnerHistory=owner_history,
            Name=project_name,
            RepresentationContexts=[context],
            UnitsInContext=units
        )
        
        # === Spatial Structure ===
        site = ifc.create_entity(
            "IfcSite",
            GlobalId=ifcopenshell.guid.new(),
            OwnerHistory=owner_history,
            Name="Site"
        )
        
        building = ifc.create_entity(
            "IfcBuilding",
            GlobalId=ifcopenshell.guid.new(),
            OwnerHistory=owner_history,
            Name="Building"
        )
        
        storey = ifc.create_entity(
            "IfcBuildingStorey",
            GlobalId=ifcopenshell.guid.new(),
            OwnerHistory=owner_history,
            Name="Ground Floor",
            Elevation=0.0
        )
        
        # === Hierarchy Relationships ===
        ifc.create_entity(
            "IfcRelAggregates",
            GlobalId=ifcopenshell.guid.new(),
            OwnerHistory=owner_history,
            RelatingObject=project,
            RelatedObjects=[site]
        )
        
        ifc.create_entity(
            "IfcRelAggregates",
            GlobalId=ifcopenshell.guid.new(),
            OwnerHistory=owner_history,
            RelatingObject=site,
            RelatedObjects=[building]
        )
        
        ifc.create_entity(
            "IfcRelAggregates",
            GlobalId=ifcopenshell.guid.new(),
            OwnerHistory=owner_history,
            RelatingObject=building,
            RelatedObjects=[storey]
        )
        
        logger.debug("IFC4 project structure created")
        
        return ifc, storey, body_context, owner_history
    
    def _add_walls_to_ifc_with_tracking(
        self,
        ifc,
        storey,
        body_context,
        owner_history,
        walls: List[WallSegment]
    ) -> Tuple[int, Dict[int, 'IfcWall']]:
        """
        Add wall entities to IFC file and track them for room relationships.
        
        Args:
            ifc: IFC file object
            storey: IfcBuildingStorey entity
            body_context: Body geometric context
            owner_history: IfcOwnerHistory entity
            walls: List of WallSegment objects
            
        Returns:
            Tuple of (walls_added, wall_entity_map)
        """
        walls_added = 0
        wall_entities = {}
        
        for wall in walls:
            try:
                # Calculate wall bounding box corners
                p1, p2 = wall.boundary_line_2d
                offset = wall.normal_2d * (wall.thickness / 2.0)
                
                # 8 corner points
                corners = np.array([
                    [p1[0] + offset[0], p1[1] + offset[1], wall.z_min],
                    [p2[0] + offset[0], p2[1] + offset[1], wall.z_min],
                    [p2[0] - offset[0], p2[1] - offset[1], wall.z_min],
                    [p1[0] - offset[0], p1[1] - offset[1], wall.z_min],
                    [p1[0] + offset[0], p1[1] + offset[1], wall.z_max],
                    [p2[0] + offset[0], p2[1] + offset[1], wall.z_max],
                    [p2[0] - offset[0], p2[1] - offset[1], wall.z_max],
                    [p1[0] - offset[0], p1[1] - offset[1], wall.z_max]
                ])
                
                # Calculate bounding box
                min_bound = corners.min(axis=0)
                max_bound = corners.max(axis=0)
                
                # Create wall geometry
                shape = self._create_box_geometry(ifc, body_context, min_bound, max_bound)
                
                if shape is None:
                    logger.warning(f"Failed to create geometry for wall {wall.wall_id}, skipping")
                    continue
                
                # Create IfcWall entity
                wall_entity = ifc.create_entity(
                    "IfcWall",
                    GlobalId=ifcopenshell.guid.new(),
                    OwnerHistory=owner_history,
                    Name=f"Wall_{wall.wall_id:03d}",
                    Description=f"{wall.orientation}, L={wall.length:.2f}m, H={wall.height:.2f}m, T={wall.thickness:.2f}m",
                    Representation=shape,
                    PredefinedType="SOLIDWALL"
                )
                
                # Attach to storey
                ifc.create_entity(
                    "IfcRelContainedInSpatialStructure",
                    GlobalId=ifcopenshell.guid.new(),
                    OwnerHistory=owner_history,
                    RelatingStructure=storey,
                    RelatedElements=[wall_entity]
                )
                
                # Track the entity
                wall_entities[wall.wall_id] = wall_entity
                walls_added += 1
                logger.debug(f"  Added wall {wall.wall_id}: {wall.orientation}, "
                           f"L={wall.length:.2f}m, H={wall.height:.2f}m")
                
            except Exception as e:
                logger.error(f"Error adding wall {wall.wall_id}: {e}")
                continue
        
        return walls_added, wall_entities
    
    def _add_walls_to_ifc(
        self,
        ifc,
        storey,
        body_context,
        owner_history,
        walls: List[WallSegment]
    ) -> int:
        """
        Add wall entities to IFC file.
        
        Based on: bbox_to_ifc_converter.py add_walls_to_ifc
        
        Args:
            ifc: IFC file object
            storey: IfcBuildingStorey entity
            body_context: Body geometric context
            owner_history: IfcOwnerHistory entity
            walls: List of WallSegment objects
            
        Returns:
            Number of walls added
        """
        walls_added = 0
        
        for wall in walls:
            try:
                # Calculate wall bounding box corners
                p1, p2 = wall.boundary_line_2d
                offset = wall.normal_2d * (wall.thickness / 2.0)
                
                # 8 corner points
                corners = np.array([
                    [p1[0] + offset[0], p1[1] + offset[1], wall.z_min],
                    [p2[0] + offset[0], p2[1] + offset[1], wall.z_min],
                    [p2[0] - offset[0], p2[1] - offset[1], wall.z_min],
                    [p1[0] - offset[0], p1[1] - offset[1], wall.z_min],
                    [p1[0] + offset[0], p1[1] + offset[1], wall.z_max],
                    [p2[0] + offset[0], p2[1] + offset[1], wall.z_max],
                    [p2[0] - offset[0], p2[1] - offset[1], wall.z_max],
                    [p1[0] - offset[0], p1[1] - offset[1], wall.z_max]
                ])
                
                # Calculate bounding box
                min_bound = corners.min(axis=0)
                max_bound = corners.max(axis=0)
                
                # Create wall geometry
                shape = self._create_box_geometry(ifc, body_context, min_bound, max_bound)
                
                if shape is None:
                    logger.warning(f"Failed to create geometry for wall {wall.wall_id}, skipping")
                    continue
                
                # Create IfcWall entity
                wall_entity = ifc.create_entity(
                    "IfcWall",
                    GlobalId=ifcopenshell.guid.new(),
                    OwnerHistory=owner_history,
                    Name=f"Wall_{wall.wall_id:03d}",
                    Description=f"{wall.orientation}, L={wall.length:.2f}m, H={wall.height:.2f}m, T={wall.thickness:.2f}m",
                    Representation=shape,
                    PredefinedType="SOLIDWALL"
                )
                
                # Attach to storey
                ifc.create_entity(
                    "IfcRelContainedInSpatialStructure",
                    GlobalId=ifcopenshell.guid.new(),
                    OwnerHistory=owner_history,
                    RelatingStructure=storey,
                    RelatedElements=[wall_entity]
                )
                
                walls_added += 1
                logger.debug(f"  Added wall {wall.wall_id}: {wall.orientation}, "
                           f"L={wall.length:.2f}m, H={wall.height:.2f}m")
                
            except Exception as e:
                logger.error(f"Error adding wall {wall.wall_id}: {e}")
                continue
        
        return walls_added
    
    def _add_rooms_to_ifc(
        self,
        ifc,
        storey,
        body_context,
        owner_history,
        rooms: List['RoomBoundary'],
        wall_entities: Dict[int, 'IfcWall']
    ) -> int:
        """
        Add room space entities to IFC file with wall relationships.
        
        Args:
            ifc: IFC file object
            storey: IfcBuildingStorey entity
            body_context: Body geometric context
            owner_history: IfcOwnerHistory entity
            rooms: List of RoomBoundary objects
            wall_entities: Map of wall_id -> IfcWall entity
            
        Returns:
            Number of rooms added
        """
        rooms_added = 0
        
        for room in rooms:
            try:
                # Get room polygon coordinates
                coords = list(room.polygon.exterior.coords)
                
                if len(coords) < 4:  # Need at least 3 vertices + closing point
                    logger.warning(f"Room {room.room_id} has too few vertices, skipping")
                    continue
                
                # Create room geometry (extruded polygon from floor to ceiling)
                # Estimate ceiling height from bounding walls
                ceiling_height = 3.0  # Default
                floor_level = 0.0
                
                # Get average height from bounding walls
                if room.wall_ids:
                    wall_heights = []
                    wall_floor_levels = []
                    for wall_id in room.wall_ids:
                        # Find the wall in the original walls list
                        # We need to pass walls to this function or store them
                        # For now, use default values
                        pass
                    # ceiling_height = np.mean(wall_heights) if wall_heights else 3.0
                    # floor_level = np.mean(wall_floor_levels) if wall_floor_levels else 0.0
                
                # Create 2D polyline profile
                poly_coords = [(float(x), float(y)) for x, y in coords[:-1]]  # Remove closing point
                
                # Create IFC polyline
                ifc_points = [ifc.create_entity("IfcCartesianPoint", Coordinates=[x, y]) 
                             for x, y in poly_coords]
                
                polyline = ifc.create_entity("IfcPolyline", Points=ifc_points)
                
                # Create arbitrary closed profile
                profile_origin = ifc.create_entity("IfcCartesianPoint", Coordinates=[0.0, 0.0])
                profile_axis = ifc.create_entity("IfcAxis2Placement2D", Location=profile_origin)
                
                profile = ifc.create_entity(
                    "IfcArbitraryClosedProfileDef",
                    ProfileType="AREA",
                    OuterCurve=polyline
                )
                
                # Create 3D placement
                base_point = ifc.create_entity(
                    "IfcCartesianPoint",
                    Coordinates=[0.0, 0.0, float(floor_level)]
                )
                
                z_dir = ifc.create_entity("IfcDirection", DirectionRatios=[0.0, 0.0, 1.0])
                x_dir = ifc.create_entity("IfcDirection", DirectionRatios=[1.0, 0.0, 0.0])
                
                axis3d = ifc.create_entity(
                    "IfcAxis2Placement3D",
                    Location=base_point,
                    Axis=z_dir,
                    RefDirection=x_dir
                )
                
                # Create extruded area solid
                extrude_dir = ifc.create_entity("IfcDirection", DirectionRatios=[0.0, 0.0, 1.0])
                
                solid = ifc.create_entity(
                    "IfcExtrudedAreaSolid",
                    SweptArea=profile,
                    Position=axis3d,
                    ExtrudedDirection=extrude_dir,
                    Depth=float(ceiling_height)
                )
                
                # Create shape representation
                body_rep = ifc.create_entity(
                    "IfcShapeRepresentation",
                    ContextOfItems=body_context,
                    RepresentationIdentifier="Body",
                    RepresentationType="SweptSolid",
                    Items=[solid]
                )
                
                shape = ifc.create_entity(
                    "IfcProductDefinitionShape",
                    Representations=[body_rep]
                )
                
                # Create IfcSpace entity
                space_entity = ifc.create_entity(
                    "IfcSpace",
                    GlobalId=ifcopenshell.guid.new(),
                    OwnerHistory=owner_history,
                    Name=f"Room_{room.room_id:03d}",
                    Description=f"Area={room.area:.2f}m², Walls={len(room.wall_ids)}",
                    Representation=shape,
                    PredefinedType="SPACE"
                )
                
                # Attach space to storey
                ifc.create_entity(
                    "IfcRelContainedInSpatialStructure",
                    GlobalId=ifcopenshell.guid.new(),
                    OwnerHistory=owner_history,
                    RelatingStructure=storey,
                    RelatedElements=[space_entity]
                )
                
                # Create relationships between space and bounding walls
                bounding_wall_entities = [wall_entities[wid] for wid in room.wall_ids 
                                         if wid in wall_entities]
                
                if bounding_wall_entities:
                    ifc.create_entity(
                        "IfcRelSpaceBoundary",
                        GlobalId=ifcopenshell.guid.new(),
                        OwnerHistory=owner_history,
                        Name=f"Boundary_{room.room_id}",
                        RelatingSpace=space_entity,
                        RelatedBuildingElement=bounding_wall_entities[0],  # IFC requires single element
                        PhysicalOrVirtualBoundary="PHYSICAL",
                        InternalOrExternalBoundary="INTERNAL"
                    )
                
                rooms_added += 1
                logger.info(f"  Added room {room.room_id}: area={room.area:.2f}m², {len(room.wall_ids)} walls")
                
            except Exception as e:
                logger.error(f"Error adding room {room.room_id}: {e}")
                import traceback
                logger.debug(traceback.format_exc())
                continue
        
        return rooms_added
    
    def _create_box_geometry(self, ifc, body_context, min_bound, max_bound):
        """
        Create IfcExtrudedAreaSolid geometry from bounding box.
        
        Based on: bbox_to_ifc_converter.py create_box_geometry
        
        Args:
            ifc: IFC file object
            body_context: Body geometric context
            min_bound: Minimum corner [x, y, z]
            max_bound: Maximum corner [x, y, z]
            
        Returns:
            IfcProductDefinitionShape or None if invalid
        """
        # Calculate dimensions
        dx = abs(max_bound[0] - min_bound[0])
        dy = abs(max_bound[1] - min_bound[1])
        dz = abs(max_bound[2] - min_bound[2])
        
        # Validate dimensions
        if dx < 0.01 or dy < 0.01 or dz < 0.01:
            logger.warning(f"Invalid dimensions: dx={dx:.3f}, dy={dy:.3f}, dz={dz:.3f}")
            return None
        
        # === Create 2D Profile (Rectangle) ===
        # Profile positioned at origin
        profile_origin = ifc.create_entity(
            "IfcCartesianPoint",
            Coordinates=[0.0, 0.0]
        )
        
        profile_axis = ifc.create_entity(
            "IfcAxis2Placement2D",
            Location=profile_origin
        )
        
        profile = ifc.create_entity(
            "IfcRectangleProfileDef",
            ProfileType="AREA",
            Position=profile_axis,
            XDim=float(dx),
            YDim=float(dy)
        )
        
        # === Create 3D Placement ===
        # IfcRectangleProfileDef uses center as origin, so offset by half dimensions
        center_offset_x = dx / 2.0
        center_offset_y = dy / 2.0
        
        base_point = ifc.create_entity(
            "IfcCartesianPoint",
            Coordinates=[
                float(min_bound[0] + center_offset_x),
                float(min_bound[1] + center_offset_y),
                float(min_bound[2])
            ]
        )
        
        z_dir = ifc.create_entity(
            "IfcDirection",
            DirectionRatios=[0.0, 0.0, 1.0]
        )
        
        x_dir = ifc.create_entity(
            "IfcDirection",
            DirectionRatios=[1.0, 0.0, 0.0]
        )
        
        axis3d = ifc.create_entity(
            "IfcAxis2Placement3D",
            Location=base_point,
            Axis=z_dir,
            RefDirection=x_dir
        )
        
        # === Create Extruded Area Solid ===
        extrude_dir = ifc.create_entity(
            "IfcDirection",
            DirectionRatios=[0.0, 0.0, 1.0]
        )
        
        solid = ifc.create_entity(
            "IfcExtrudedAreaSolid",
            SweptArea=profile,
            Position=axis3d,
            ExtrudedDirection=extrude_dir,
            Depth=float(dz)
        )
        
        # === Create Shape Representation ===
        body_rep = ifc.create_entity(
            "IfcShapeRepresentation",
            ContextOfItems=body_context,
            RepresentationIdentifier="Body",
            RepresentationType="SweptSolid",
            Items=[solid]
        )
        
        shape = ifc.create_entity(
            "IfcProductDefinitionShape",
            Representations=[body_rep]
        )
        
        return shape
    
    # ========================================================================
    # CONVENIENCE METHODS
    # ========================================================================
    
    def pickle_to_ifc(
        self,
        pickle_path: Path,
        ifc_path: Path,
        project_name: str = "HybridBIM Reconstruction"
    ) -> None:
        """
        Load walls from pickle and generate IFC.
        
        Args:
            pickle_path: Input pickle file
            ifc_path: Output IFC file
            project_name: Project name
        """
        logger.info(f"Loading walls from pickle: {pickle_path}")
        
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)
        
        if isinstance(data, dict):
            walls = data.get('walls', [])
        else:
            walls = data
        
        logger.info(f"Loaded {len(walls)} walls from pickle")
        
        self.generate_ifc(walls, ifc_path, project_name)


# ============================================================================
# STANDALONE TESTING
# ============================================================================

if __name__ == "__main__":
    import sys
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if len(sys.argv) < 2:
        print("Usage: python hybrid_ifc_generator.py <wall_segments.pkl> [output.ifc]")
        print("   or: python hybrid_ifc_generator.py <wall_segments.pkl> --json [output.json]")
        sys.exit(1)
    
    input_file = Path(sys.argv[1])
    
    # Check if JSON export requested
    if len(sys.argv) > 2 and sys.argv[2] == "--json":
        output_file = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("walls.json")
        export_json = True
    else:
        output_file = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("model.ifc")
        export_json = False
    
    print(f"\n{'='*60}")
    print("HybridBIM IFC Generator - Standalone Test")
    print(f"{'='*60}\n")
    
    # Load walls from pickle
    print(f"Loading: {input_file}")
    with open(input_file, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, dict):
        walls = data.get('walls', [])
        metadata = data.get('metadata')
    else:
        walls = data
        metadata = None
    
    print(f"Loaded: {len(walls)} wall segments\n")
    
    # Create generator
    generator = HybridIFCGenerator()
    
    # Export
    if export_json:
        generator.walls_to_json(walls, output_file, metadata)
    else:
        generator.generate_ifc(walls, output_file)
    
    print("\n" + "="*60)
    print("IFC GENERATION TEST COMPLETE")
    print(f"Output: {output_file}")
    print(f"Size: {output_file.stat().st_size:,} bytes")
    print("="*60 + "\n")

