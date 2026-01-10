import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Tuple, Optional, Dict, Any
from .core import Point3D, Point4D

class Renderer2D:
    def __init__(self, width: int = 1920, height: int = 1080):
        self.width = width
        self.height = height
    
    def render_points_2d(self, points: List[np.ndarray], colors: Optional[List] = None) -> np.ndarray:
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        for i, point in enumerate(points):
            x = int((point[0] + 1.0) * self.width / 2.0)
            y = int((1.0 - point[1]) * self.height / 2.0)
            if 0 <= x < self.width and 0 <= y < self.height:
                if colors is not None and i < len(colors):
                    color = colors[i]
                    if isinstance(color, (int, float)):
                        canvas[y, x] = [int(color * 255), int(color * 255), int(color * 255)]
                    elif len(color) >= 3:
                        canvas[y, x] = [int(color[0] * 255), int(color[1] * 255), int(color[2] * 255)]
                    else:
                        canvas[y, x] = [255, 255, 255]
                else:
                    canvas[y, x] = [255, 255, 255]
        return canvas
    
    def render_lines_2d(self, points: List[np.ndarray], edges: List[Tuple[int, int]],
                       line_color: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        for edge in edges:
            p1_idx, p2_idx = edge
            if p1_idx < len(points) and p2_idx < len(points):
                p1, p2 = points[p1_idx], points[p2_idx]
                self._draw_line(canvas, p1, p2, line_color)
        return canvas
    
    def _draw_line(self, canvas: np.ndarray, p1: np.ndarray, p2: np.ndarray, color: Tuple[int, int, int]):
        x1 = int((p1[0] + 1.0) * self.width / 2.0)
        y1 = int((1.0 - p1[1]) * self.height / 2.0)
        x2 = int((p2[0] + 1.0) * self.width / 2.0)
        y2 = int((1.0 - p2[1]) * self.height / 2.0)
        
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy
        
        x, y = x1, y1
        while True:
            if 0 <= x < self.width and 0 <= y < self.height:
                canvas[y, x] = color
            if x == x2 and y == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
    
    def render_circle_2d(self, center: np.ndarray, radius: float, color: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        cx = int((center[0] + 1.0) * self.width / 2.0)
        cy = int((1.0 - center[1]) * self.height / 2.0)
        r_pixels = int(radius * self.width / 2.0)
        
        for y in range(max(0, cy - r_pixels), min(self.height, cy + r_pixels + 1)):
            for x in range(max(0, cx - r_pixels), min(self.width, cx + r_pixels + 1)):
                dx = x - cx
                dy = y - cy
                if dx * dx + dy * dy <= r_pixels * r_pixels:
                    canvas[y, x] = color
        
        return canvas

class Renderer3D:
    def __init__(self, width: int = 1920, height: int = 1080):
        self.width = width
        self.height = height
        self.camera_position = np.array([0.0, 0.0, 5.0], dtype=np.float64)
        self.camera_rotation = np.eye(3, dtype=np.float64)
        self.projection_matrix = self._create_projection_matrix()
    
    def _create_projection_matrix(self, fov: float = 60.0, near: float = 0.1, far: float = 100.0) -> np.ndarray:
        aspect = self.width / self.height
        f = 1.0 / np.tan(np.radians(fov / 2.0))
        return np.array([
            [f / aspect, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
            [0, 0, -1, 0]
        ], dtype=np.float64)
    
    def set_camera(self, position: np.ndarray, target: np.ndarray, up: Optional[np.ndarray] = None):
        self.camera_position = np.array(position, dtype=np.float64)
        if up is None:
            up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        forward = target - position
        forward = forward / (np.linalg.norm(forward) + 1e-10)
        right = np.cross(forward, up)
        right = right / (np.linalg.norm(right) + 1e-10)
        up = np.cross(right, forward)
        self.camera_rotation = np.column_stack([right, up, -forward])
    
    def project_3d_to_2d(self, point_3d: np.ndarray) -> Optional[np.ndarray]:
        if isinstance(point_3d, Point3D):
            point_3d = point_3d.coords
        elif isinstance(point_3d, np.ndarray):
            point_3d = np.array(point_3d, dtype=np.float64)
        
        if len(point_3d) < 3:
            return None
        
        world_pos = point_3d[:3]
        camera_pos = world_pos - self.camera_position
        camera_space = self.camera_rotation @ camera_pos
        
        if camera_space[2] <= 0:
            return None
        
        point_homo = np.concatenate([camera_space, [1.0]])
        projected = self.projection_matrix @ point_homo
        
        if abs(projected[3]) < 1e-10:
            return None
        
        ndc = projected[:3] / projected[3]
        x_screen = int((ndc[0] + 1.0) * self.width / 2.0)
        y_screen = int((1.0 - ndc[1]) * self.height / 2.0)
        
        return np.array([x_screen, y_screen], dtype=np.float64)
    
    def render_points_3d(self, points: List[np.ndarray], colors: Optional[List] = None) -> np.ndarray:
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        depth_buffer = np.full((self.height, self.width), float('inf'), dtype=np.float64)
        
        for i, point in enumerate(points):
            projected = self.project_3d_to_2d(point)
            if projected is not None:
                x, y = int(projected[0]), int(projected[1])
                if 0 <= x < self.width and 0 <= y < self.height:
                    if isinstance(point, Point3D):
                        depth = np.linalg.norm(point.coords - self.camera_position)
                    elif isinstance(point, np.ndarray):
                        depth = np.linalg.norm(point[:3] - self.camera_position)
                    else:
                        depth = 0.0
                    
                    if depth < depth_buffer[y, x]:
                        depth_buffer[y, x] = depth
                        if colors is not None and i < len(colors):
                            color = colors[i]
                            if isinstance(color, (int, float)):
                                canvas[y, x] = [int(color * 255), int(color * 255), int(color * 255)]
                            elif len(color) >= 3:
                                canvas[y, x] = [int(color[0] * 255), int(color[1] * 255), int(color[2] * 255)]
                            else:
                                canvas[y, x] = [255, 255, 255]
                        else:
                            canvas[y, x] = [255, 255, 255]
        
        return canvas
    
    def render_lines_3d(self, points: List[np.ndarray], edges: List[Tuple[int, int]],
                       line_color: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        depth_buffer = np.full((self.height, self.width), float('inf'), dtype=np.float64)
        
        for edge in edges:
            p1_idx, p2_idx = edge
            if p1_idx < len(points) and p2_idx < len(points):
                p1, p2 = points[p1_idx], points[p2_idx]
                proj1 = self.project_3d_to_2d(p1)
                proj2 = self.project_3d_to_2d(p2)
                
                if proj1 is not None and proj2 is not None:
                    if isinstance(p1, Point3D):
                        depth1 = np.linalg.norm(p1.coords - self.camera_position)
                    elif isinstance(p1, np.ndarray):
                        depth1 = np.linalg.norm(p1[:3] - self.camera_position)
                    else:
                        depth1 = 0.0
                    
                    if isinstance(p2, Point3D):
                        depth2 = np.linalg.norm(p2.coords - self.camera_position)
                    elif isinstance(p2, np.ndarray):
                        depth2 = np.linalg.norm(p2[:3] - self.camera_position)
                    else:
                        depth2 = 0.0
                    
                    avg_depth = (depth1 + depth2) / 2.0
                    
                    renderer_2d = Renderer2D(self.width, self.height)
                    canvas_line = renderer_2d._draw_line(canvas, proj1, proj2, line_color)
                    x1, y1 = int(proj1[0]), int(proj1[1])
                    x2, y2 = int(proj2[0]), int(proj2[1])
                    
                    dx = abs(x2 - x1)
                    dy = abs(y2 - y1)
                    sx = 1 if x1 < x2 else -1
                    sy = 1 if y1 < y2 else -1
                    err = dx - dy
                    
                    x, y = x1, y1
                    while True:
                        if 0 <= x < self.width and 0 <= y < self.height:
                            if avg_depth < depth_buffer[y, x]:
                                depth_buffer[y, x] = avg_depth
                                canvas[y, x] = line_color
                        if x == x2 and y == y2:
                            break
                        e2 = 2 * err
                        if e2 > -dy:
                            err -= dy
                            x += sx
                        if e2 < dx:
                            err += dx
                            y += sy
        
        return canvas
    
    def render_wireframe_3d(self, vertices: List[np.ndarray], faces: List[List[int]],
                           line_color: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
        edges = set()
        for face in faces:
            for i in range(len(face)):
                edge = tuple(sorted([face[i], face[(i + 1) % len(face)]]))
                edges.add(edge)
        return self.render_lines_3d(vertices, list(edges), line_color)

class Renderer4D:
    def __init__(self, width: int = 1920, height: int = 1080):
        self.renderer_3d = Renderer3D(width, height)
    
    def project_4d_to_3d(self, point_4d: np.ndarray, method: str = 'perspective') -> np.ndarray:
        if isinstance(point_4d, Point4D):
            point_4d = point_4d.coords
        elif isinstance(point_4d, np.ndarray):
            point_4d = np.array(point_4d, dtype=np.float64)
        
        if len(point_4d) < 4:
            point_4d = np.concatenate([point_4d[:3], [0.0]])
        
        if method == 'perspective':
            w = point_4d[3]
            distance = 5.0
            scale = distance / (distance + w) if abs(distance + w) > 1e-10 else 1.0
            return point_4d[:3] * scale
        elif method == 'orthogonal':
            return point_4d[:3]
        elif method == 'stereographic':
            if abs(point_4d[3] - 1.0) < 1e-10:
                return np.array([1e10, 1e10, 1e10], dtype=np.float64)
            scale = 1.0 / (1.0 - point_4d[3])
            return point_4d[:3] * scale
        return point_4d[:3]
    
    def render_4d(self, vertices_4d: List[np.ndarray], edges: List[Tuple[int, int]],
                  projection_method: str = 'perspective') -> np.ndarray:
        vertices_3d = [self.project_4d_to_3d(v, projection_method) for v in vertices_4d]
        return self.renderer_3d.render_lines_3d(vertices_3d, edges)
