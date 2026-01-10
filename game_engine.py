import numpy as np
from typing import List, Dict, Any, Optional, Callable, Tuple
from dataclasses import dataclass
from .core import Point4D, Vector4D, Tesseract
from .vr import VRSession, VRDeviceType, VRSystem
from .rendering_2d_3d import Renderer2D, Renderer3D, Renderer4D
from .physics import Physics4DEngine

@dataclass
class GameObject:
    id: str
    position_4d: np.ndarray
    rotation_4d: np.ndarray
    scale: float
    shape_type: str
    visible: bool
    interactable: bool
    physics_enabled: bool

class GameEngine4D:
    def __init__(self, vr_device: Optional[VRDeviceType] = None, use_physics: bool = True):
        self.vr_session = None
        if vr_device:
            from .vr import VRSession
            self.vr_session = VRSession(vr_device)
        
        self.physics_engine = Physics4DEngine() if use_physics else None
        self.game_objects: Dict[str, GameObject] = {}
        self.renderer_2d = Renderer2D(1920, 1080)
        self.renderer_3d = Renderer3D(1920, 1080)
        self.renderer_4d = Renderer4D(1920, 1080)
        self.time = 0.0
        self.delta_time = 0.016
        self.running = False
        self.update_callbacks: List[Callable] = []
        self.render_callbacks: List[Callable] = []
    
    def add_game_object(self, obj_id: str, position_4d: np.ndarray, 
                       shape_type: str = "tesseract", scale: float = 1.0,
                       physics_enabled: bool = False, mass: float = 1.0):
        if obj_id in self.game_objects:
            return False
        
        obj = GameObject(
            id=obj_id,
            position_4d=np.array(position_4d, dtype=np.float64),
            rotation_4d=np.zeros(6, dtype=np.float64),
            scale=float(scale),
            shape_type=shape_type,
            visible=True,
            interactable=True,
            physics_enabled=physics_enabled
        )
        
        self.game_objects[obj_id] = obj
        
        if physics_enabled and self.physics_engine:
            velocity = np.zeros(4, dtype=np.float64)
            self.physics_engine.add_particle(position_4d, velocity, mass)
        
        return True
    
    def remove_game_object(self, obj_id: str):
        if obj_id in self.game_objects:
            del self.game_objects[obj_id]
            return True
        return False
    
    def get_object(self, obj_id: str) -> Optional[GameObject]:
        return self.game_objects.get(obj_id)
    
    def set_object_position(self, obj_id: str, position_4d: np.ndarray):
        if obj_id in self.game_objects:
            self.game_objects[obj_id].position_4d = np.array(position_4d, dtype=np.float64)
    
    def set_object_rotation(self, obj_id: str, rotation_4d: np.ndarray):
        if obj_id in self.game_objects:
            self.game_objects[obj_id].rotation_4d = np.array(rotation_4d, dtype=np.float64)
    
    def translate_object(self, obj_id: str, translation_4d: np.ndarray):
        if obj_id in self.game_objects:
            obj = self.game_objects[obj_id]
            obj.position_4d += np.array(translation_4d, dtype=np.float64)
    
    def rotate_object(self, obj_id: str, rotation_delta: np.ndarray):
        if obj_id in self.game_objects:
            obj = self.game_objects[obj_id]
            obj.rotation_4d += np.array(rotation_delta, dtype=np.float64)
    
    def on_update(self, callback: Callable[[float], None]):
        self.update_callbacks.append(callback)
    
    def on_render(self, callback: Callable[[], None]):
        self.render_callbacks.append(callback)
    
    def update(self, delta_time: Optional[float] = None):
        if delta_time is None:
            delta_time = self.delta_time
        
        self.time += delta_time
        
        if self.physics_engine:
            self.physics_engine.update(delta_time)
            for i, (obj_id, obj) in enumerate(self.game_objects.items()):
                if obj.physics_enabled and i < len(self.physics_engine.particles):
                    particle = self.physics_engine.particles[i]
                    obj.position_4d = particle.position
        
        for callback in self.update_callbacks:
            try:
                callback(delta_time)
            except:
                pass
    
    def render(self, render_mode: str = "4d") -> Optional[np.ndarray]:
        vertices_list = []
        edges_list = []
        
        for obj in self.game_objects.values():
            if not obj.visible:
                continue
            
            if obj.shape_type == "tesseract":
                tesseract = Tesseract(center=Point4D(*obj.position_4d), size=obj.scale)
                tesseract.rotate(obj.rotation_4d)
                vertices = [v.coords for v in tesseract.vertices]
                edges = tesseract.edges
            else:
                vertices = [obj.position_4d]
                edges = []
            
            vertices_list.extend(vertices)
            if edges:
                offset = len(vertices_list) - len(vertices)
                adjusted_edges = [(e[0] + offset, e[1] + offset) for e in edges]
                edges_list.extend(adjusted_edges)
        
        if render_mode == "2d":
            if vertices_list:
                vertices_2d = [v[:2] if len(v) >= 2 else np.array([v[0], 0]) for v in vertices_list]
                return self.renderer_2d.render_lines_2d(vertices_2d, edges_list)
        elif render_mode == "3d":
            if vertices_list:
                vertices_3d = [v[:3] if len(v) >= 3 else np.concatenate([v[:2], [0]]) for v in vertices_list]
                return self.renderer_3d.render_lines_3d(vertices_3d, edges_list)
        elif render_mode == "4d":
            if vertices_list:
                return self.renderer_4d.render_4d(vertices_list, edges_list)
        elif render_mode == "vr" and self.vr_session:
            if vertices_list:
                left_view, right_view = self.vr_session.render_frame(vertices_list, edges_list)
                return (left_view, right_view)
        
        for callback in self.render_callbacks:
            try:
                callback()
            except:
                pass
        
        return None
    
    def start_vr(self) -> bool:
        if self.vr_session:
            return self.vr_session.start()
        return False
    
    def stop_vr(self):
        if self.vr_session:
            self.vr_session.stop()
    
    def run(self, max_frames: Optional[int] = None, target_fps: float = 60.0):
        self.running = True
        self.delta_time = 1.0 / target_fps
        
        if self.vr_session:
            self.start_vr()
        
        frame_count = 0
        
        try:
            while self.running:
                self.update(self.delta_time)
                result = self.render("4d")
                
                if self.vr_session:
                    vr_result = self.render("vr")
                
                frame_count += 1
                
                if max_frames and frame_count >= max_frames:
                    break
        
        finally:
            if self.vr_session:
                self.stop_vr()
            self.running = False
    
    def stop(self):
        self.running = False

class GameLibrary:
    def __init__(self):
        self.games: Dict[str, Callable] = {}
    
    def register_game(self, name: str, game_function: Callable[[GameEngine4D], None]):
        self.games[name] = game_function
    
    def create_game(self, name: str, engine: GameEngine4D):
        if name in self.games:
            self.games[name](engine)
        else:
            raise ValueError(f"Game '{name}' not found in library")
    
    def list_games(self) -> List[str]:
        return list(self.games.keys())

def create_game_engine(vr_device: Optional[VRDeviceType] = None, use_physics: bool = True) -> GameEngine4D:
    return GameEngine4D(vr_device=vr_device, use_physics=use_physics)

def create_game_library() -> GameLibrary:
    return GameLibrary()
