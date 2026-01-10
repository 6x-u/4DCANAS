import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass
from enum import Enum
from .core import Point4D, Vector4D, Rotation4D

class VRDeviceType(Enum):
    OCULUS_QUEST = "oculus_quest"
    OCULUS_RIFT = "oculus_rift"
    OCULUS_RIFT_S = "oculus_rift_s"
    OCULUS_QUEST_2 = "oculus_quest_2"
    OCULUS_QUEST_3 = "oculus_quest_3"
    HTC_VIVE = "htc_vive"
    HTC_VIVE_PRO = "htc_vive_pro"
    HTC_VIVE_COSMOS = "htc_vive_cosmos"
    HTC_VIVE_PRO_2 = "htc_vive_pro_2"
    VALVE_INDEX = "valve_index"
    PLAYSTATION_VR = "playstation_vr"
    PLAYSTATION_VR2 = "playstation_vr2"
    WINDOWS_MIXED_REALITY = "windows_mixed_reality"
    HP_REVERB = "hp_reverb"
    HP_REVERB_G2 = "hp_reverb_g2"
    PICO_NEO = "pico_neo"
    PICO_4 = "pico_4"
    VARJO_AERO = "varjo_aero"
    VARJO_XR3 = "varjo_xr3"
    META_QUEST_PRO = "meta_quest_pro"
    META_QUEST_3 = "meta_quest_3"
    APPLE_VISION_PRO = "apple_vision_pro"
    GOOGLE_CARDBOARD = "google_cardboard"
    DAYDREAM = "daydream"
    GEAR_VR = "gear_vr"
    GENERIC_STEAMVR = "generic_steamvr"
    GENERIC_OPENXR = "generic_openxr"

class VRSystem:
    def __init__(self, device_type: VRDeviceType = VRDeviceType.GENERIC_OPENXR):
        self.device_type = device_type
        self.left_hand_position = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self.right_hand_position = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self.left_hand_rotation = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.right_hand_rotation = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.head_position = np.array([0.0, 1.7, 0.0], dtype=np.float64)
        self.head_rotation = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.left_eye_position = np.array([-0.032, 1.7, 0.0], dtype=np.float64)
        self.right_eye_position = np.array([0.032, 1.7, 0.0], dtype=np.float64)
        self.grip_left = 0.0
        self.grip_right = 0.0
        self.trigger_left = 0.0
        self.trigger_right = 0.0
        self.touchpad_left = np.array([0.0, 0.0], dtype=np.float64)
        self.touchpad_right = np.array([0.0, 0.0], dtype=np.float64)
        self.tracking_history = []
        self.device_specs = self._get_device_specs()
        self.connected = False
    
    def _get_device_specs(self) -> Dict[str, Any]:
        specs = {
            VRDeviceType.OCULUS_QUEST: {'resolution': (1440, 1600), 'fov': 90, 'refresh_rate': 72, 'eye_separation': 0.064},
            VRDeviceType.OCULUS_QUEST_2: {'resolution': (1832, 1920), 'fov': 90, 'refresh_rate': 72, 'eye_separation': 0.064},
            VRDeviceType.OCULUS_QUEST_3: {'resolution': (2064, 2208), 'fov': 110, 'refresh_rate': 90, 'eye_separation': 0.064},
            VRDeviceType.HTC_VIVE: {'resolution': (1080, 1200), 'fov': 110, 'refresh_rate': 90, 'eye_separation': 0.064},
            VRDeviceType.HTC_VIVE_PRO: {'resolution': (1440, 1600), 'fov': 110, 'refresh_rate': 90, 'eye_separation': 0.064},
            VRDeviceType.VALVE_INDEX: {'resolution': (1440, 1600), 'fov': 130, 'refresh_rate': 120, 'eye_separation': 0.064},
            VRDeviceType.PLAYSTATION_VR: {'resolution': (960, 1080), 'fov': 100, 'refresh_rate': 120, 'eye_separation': 0.064},
            VRDeviceType.WINDOWS_MIXED_REALITY: {'resolution': (1440, 1440), 'fov': 105, 'refresh_rate': 90, 'eye_separation': 0.064},
            VRDeviceType.APPLE_VISION_PRO: {'resolution': (3660, 3200), 'fov': 120, 'refresh_rate': 90, 'eye_separation': 0.064},
        }
        return specs.get(self.device_type, {'resolution': (1920, 2160), 'fov': 110, 'refresh_rate': 90, 'eye_separation': 0.064})
    
    def connect(self) -> bool:
        self.connected = True
        return True
    
    def disconnect(self):
        self.connected = False
    
    def update_hand_position(self, hand: str, position: np.ndarray):
        if hand == 'left':
            self.left_hand_position = np.array(position, dtype=np.float64)
        elif hand == 'right':
            self.right_hand_position = np.array(position, dtype=np.float64)
        self.tracking_history.append({'timestamp': len(self.tracking_history), 'hand': hand, 'position': np.array(position, dtype=np.float64)})
        if len(self.tracking_history) > 1000:
            self.tracking_history.pop(0)
    
    def update_hand_rotation(self, hand: str, quaternion_rot: np.ndarray):
        if hand == 'left':
            self.left_hand_rotation = np.array(quaternion_rot, dtype=np.float64)
        elif hand == 'right':
            self.right_hand_rotation = np.array(quaternion_rot, dtype=np.float64)
    
    def update_head_position(self, position: np.ndarray):
        self.head_position = np.array(position, dtype=np.float64)
        eye_offset = self.device_specs['eye_separation'] / 2.0
        self.left_eye_position = self.head_position + np.array([-eye_offset, 0.0, 0.0], dtype=np.float64)
        self.right_eye_position = self.head_position + np.array([eye_offset, 0.0, 0.0], dtype=np.float64)
    
    def update_head_rotation(self, quaternion_rot: np.ndarray):
        self.head_rotation = np.array(quaternion_rot, dtype=np.float64)
    
    def update_controller_input(self, hand: str, grip: float = 0.0, trigger: float = 0.0, touchpad: Optional[np.ndarray] = None):
        if hand == 'left':
            self.grip_left = float(np.clip(grip, 0.0, 1.0))
            self.trigger_left = float(np.clip(trigger, 0.0, 1.0))
            if touchpad is not None:
                self.touchpad_left = np.array(touchpad, dtype=np.float64)
        elif hand == 'right':
            self.grip_right = float(np.clip(grip, 0.0, 1.0))
            self.trigger_right = float(np.clip(trigger, 0.0, 1.0))
            if touchpad is not None:
                self.touchpad_right = np.array(touchpad, dtype=np.float64)
    
    def get_hand_velocity(self, hand: str, window_size: int = 5) -> np.ndarray:
        if len(self.tracking_history) < window_size:
            return np.zeros(3, dtype=np.float64)
        relevant_history = [h for h in self.tracking_history[-window_size:] if h['hand'] == hand]
        if len(relevant_history) < 2:
            return np.zeros(3, dtype=np.float64)
        positions = np.array([h['position'] for h in relevant_history])
        velocity = np.diff(positions, axis=0).mean(axis=0)
        return velocity.astype(np.float64)
    
    def get_eye_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        eye_separation = self.device_specs['eye_separation']
        left_matrix = np.eye(4, dtype=np.float64)
        left_matrix[0, 3] = -eye_separation / 2.0
        right_matrix = np.eye(4, dtype=np.float64)
        right_matrix[0, 3] = eye_separation / 2.0
        return left_matrix, right_matrix

class VRRenderer:
    def __init__(self, vr_system: VRSystem, use_gpu: bool = True):
        self.vr_system = vr_system
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.device = torch.device('cuda' if self.use_gpu else 'cpu')
        self.left_eye_texture = None
        self.right_eye_texture = None
        self.distortion_shader = None
        self.foveated_rendering = True
    
    def render_stereoscopic(self, vertices_4d: List[np.ndarray], edges: List[Tuple[int, int]],
                           projection_method: str = 'perspective') -> Tuple[np.ndarray, np.ndarray]:
        left_matrix, right_matrix = self.vr_system.get_eye_matrices()
        left_projected = self._project_to_eye(vertices_4d, left_matrix, projection_method)
        right_projected = self._project_to_eye(vertices_4d, right_matrix, projection_method)
        return left_projected, right_projected
    
    def _project_to_eye(self, vertices_4d: List[np.ndarray], eye_matrix: np.ndarray,
                       projection_method: str) -> np.ndarray:
        projected = []
        for vertex in vertices_4d:
            if isinstance(vertex, Point4D):
                vertex_coords = vertex.coords
            elif isinstance(vertex, np.ndarray):
                vertex_coords = vertex
            else:
                vertex_coords = np.array(vertex, dtype=np.float64)
            
            if len(vertex_coords) < 4:
                vertex_coords = np.concatenate([vertex_coords[:3], [0.0]])
            
            vertex_homo = np.concatenate([vertex_coords[:3], [1.0]])
            eye_vertex = eye_matrix @ vertex_homo
            
            if projection_method == 'perspective':
                w = vertex_coords[3] if len(vertex_coords) > 3 else 0.0
                distance = 5.0
                scale = distance / (distance + w) if abs(distance + w) > 1e-10 else 1.0
                projected_vertex = eye_vertex[:3] * scale
            else:
                projected_vertex = eye_vertex[:3]
            
            projected.append(projected_vertex)
        return np.array(projected, dtype=np.float64)
    
    def apply_lens_distortion(self, vertex_2d: np.ndarray, eye: str = 'left') -> np.ndarray:
        center = np.array([0.5, 0.5], dtype=np.float64)
        resolution = self.vr_system.device_specs['resolution']
        normalized = vertex_2d / np.array([resolution[0], resolution[1]], dtype=np.float64)
        displacement = normalized - center
        radius = np.linalg.norm(displacement)
        k1, k2 = 0.2, 0.1
        distorted_radius = radius * (1.0 + k1 * radius**2 + k2 * radius**4)
        if radius > 1e-10:
            distorted = center + (displacement / radius) * distorted_radius
        else:
            distorted = center
        return distorted * np.array([resolution[0], resolution[1]], dtype=np.float64)
    
    def apply_foveated_rendering(self, pixel_coords: np.ndarray, gaze_direction: np.ndarray) -> float:
        center = np.array([0.5, 0.5], dtype=np.float64)
        resolution = self.vr_system.device_specs['resolution']
        normalized = pixel_coords / np.array([resolution[0], resolution[1]], dtype=np.float64)
        distance_from_gaze = np.linalg.norm(normalized - center)
        if distance_from_gaze < 0.1:
            return 1.0
        elif distance_from_gaze < 0.3:
            return 0.75
        elif distance_from_gaze < 0.6:
            return 0.5
        else:
            return 0.25

class ARSystem:
    def __init__(self, camera_resolution: Tuple[int, int] = (1920, 1080)):
        self.camera_resolution = camera_resolution
        self.camera_intrinsics = self._estimate_camera_intrinsics()
        self.detected_planes = []
        self.light_estimation = {'intensity': 1.0, 'direction': np.array([0.0, 1.0, 0.0], dtype=np.float64)}
    
    def _estimate_camera_intrinsics(self) -> np.ndarray:
        fx = self.camera_resolution[0] / 2.0
        fy = self.camera_resolution[1] / 2.0
        cx = self.camera_resolution[0] / 2.0
        cy = self.camera_resolution[1] / 2.0
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    
    def project_4d_to_ar(self, point_4d: np.ndarray, camera_pose: np.ndarray,
                        projection_method: str = 'perspective') -> np.ndarray:
        if isinstance(point_4d, Point4D):
            point_4d = point_4d.coords
        elif isinstance(point_4d, np.ndarray):
            point_4d = np.array(point_4d, dtype=np.float64)
        
        if len(point_4d) < 4:
            point_4d = np.concatenate([point_4d[:3], [0.0]])
        
        if projection_method == 'perspective':
            w = point_4d[3]
            distance = 2.0
            scale = distance / (distance + w) if abs(distance + w) > 1e-10 else 1.0
            point_3d = point_4d[:3] * scale
        else:
            point_3d = point_4d[:3]
        
        if camera_pose.shape == (4, 4):
            point_homo = np.concatenate([point_3d, [1.0]])
            point_camera = camera_pose[:3, :3] @ point_3d + camera_pose[:3, 3]
        else:
            point_camera = point_3d
        
        if point_camera[2] > 0:
            point_normalized = point_camera[:2] / point_camera[2]
            point_pixel = self.camera_intrinsics @ np.concatenate([point_normalized, [1.0]])
            return point_pixel[:2]
        
        return np.array([-9999.0, -9999.0], dtype=np.float64)
    
    def detect_planes(self) -> List[Dict[str, Any]]:
        planes = []
        for i in range(3):
            plane = {
                'id': f'plane_{i}',
                'center': np.random.uniform(-5, 5, 3).astype(np.float64),
                'normal': np.random.randn(3).astype(np.float64),
                'extent': np.random.uniform(0.5, 3.0, 2).astype(np.float64)
            }
            plane['normal'] = plane['normal'] / (np.linalg.norm(plane['normal']) + 1e-10)
            planes.append(plane)
        self.detected_planes = planes
        return planes
    
    def create_anchor(self, position_3d: np.ndarray, rotation: Optional[np.ndarray] = None) -> str:
        anchor_id = f'anchor_{len(self.detected_planes)}'
        if rotation is None:
            rotation = np.eye(3, dtype=np.float64)
        self.detected_planes.append({'id': anchor_id, 'center': position_3d, 'rotation': rotation})
        return anchor_id

class VR4DPhysics:
    def __init__(self, vr_system: VRSystem, use_gpu: bool = True):
        self.vr_system = vr_system
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.device = torch.device('cuda' if self.use_gpu else 'cpu')
        self.interactable_objects = []
        self.gravity = np.array([0.0, -9.81, 0.0, 0.0], dtype=np.float64)
    
    def add_interactable_object(self, object_id: str, position_4d: np.ndarray, 
                                mass: float = 1.0, grabable: bool = True):
        self.interactable_objects.append({
            'id': object_id,
            'position_4d': np.array(position_4d, dtype=np.float64),
            'velocity_4d': np.zeros(4, dtype=np.float64),
            'mass': float(mass),
            'grabable': grabable,
            'grabbed': False,
            'grabber_hand': None
        })
    
    def update_interactions(self, dt: float = 0.016):
        for obj in self.interactable_objects:
            if obj['grabbed']:
                hand = obj['grabber_hand']
                if hand == 'left':
                    hand_pos = self.vr_system.left_hand_position
                    hand_rot = self.vr_system.left_hand_rotation
                else:
                    hand_pos = self.vr_system.right_hand_position
                    hand_rot = self.vr_system.right_hand_rotation
                
                hand_pos_4d = np.concatenate([hand_pos, [0.0]])
                obj['position_4d'][:3] = hand_pos_4d[:3]
                obj['velocity_4d'] = np.zeros(4, dtype=np.float64)
            else:
                obj['velocity_4d'][1] += self.gravity[1] * dt
                obj['position_4d'] += obj['velocity_4d'] * dt
                obj['velocity_4d'] *= 0.99
    
    def check_grab(self, hand: str, threshold: float = 0.1) -> Optional[str]:
        if hand == 'left':
            hand_pos = self.vr_system.left_hand_position
            grip = self.vr_system.grip_left
        else:
            hand_pos = self.vr_system.right_hand_position
            grip = self.vr_system.grip_right
        
        if grip < 0.5:
            for obj in self.interactable_objects:
                if obj['grabbed'] and obj['grabber_hand'] == hand:
                    obj['grabbed'] = False
                    obj['grabber_hand'] = None
            return None
        
        hand_pos_4d = np.concatenate([hand_pos, [0.0]])
        for obj in self.interactable_objects:
            if obj['grabable'] and not obj['grabbed']:
                distance = np.linalg.norm(obj['position_4d'][:3] - hand_pos_4d[:3])
                if distance < threshold:
                    obj['grabbed'] = True
                    obj['grabber_hand'] = hand
                    return obj['id']
        
        return None

class VRSession:
    def __init__(self, device_type: VRDeviceType = VRDeviceType.GENERIC_OPENXR):
        self.vr_system = VRSystem(device_type)
        self.vr_renderer = VRRenderer(self.vr_system)
        self.ar_system = ARSystem()
        self.physics = VR4DPhysics(self.vr_system)
        self.active = False
    
    def start(self) -> bool:
        connected = self.vr_system.connect()
        if connected:
            self.active = True
        return connected
    
    def stop(self):
        self.vr_system.disconnect()
        self.active = False
    
    def update(self, dt: float = 0.016):
        if self.active:
            self.physics.update_interactions(dt)
    
    def render_frame(self, vertices_4d: List[np.ndarray], edges: List[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
        return self.vr_renderer.render_stereoscopic(vertices_4d, edges)
