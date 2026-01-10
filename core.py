import numpy as np
from typing import Tuple, List, Union, Optional, Dict
from dataclasses import dataclass
from scipy.spatial.transform import Rotation as ScipyRotation
from scipy.linalg import expm

class Point4D:
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0, w: float = 0.0):
        self.coords = np.array([x, y, z, w], dtype=np.float64)
    
    @property
    def x(self) -> float:
        return float(self.coords[0])
    
    @property
    def y(self) -> float:
        return float(self.coords[1])
    
    @property
    def z(self) -> float:
        return float(self.coords[2])
    
    @property
    def w(self) -> float:
        return float(self.coords[3])
    
    @property
    def magnitude(self) -> float:
        return float(np.linalg.norm(self.coords))
    
    @property
    def normalized(self) -> 'Point4D':
        mag = self.magnitude
        if mag == 0:
            return Point4D(0, 0, 0, 0)
        return Point4D(*(self.coords / mag))
    
    def project_3d(self, method: str = 'perspective', distance: float = 5.0) -> 'Point3D':
        if method == 'orthogonal':
            return Point3D(self.x, self.y, self.z)
        elif method == 'perspective':
            scale = distance / (distance + self.w) if abs(self.w + distance) > 1e-10 else 1.0
            return Point3D(self.x * scale, self.y * scale, self.z * scale)
        elif method == 'stereographic':
            if abs(self.w - 1.0) < 1e-10:
                return Point3D(1e10, 1e10, 1e10)
            scale = 1.0 / (1.0 - self.w)
            return Point3D(self.x * scale, self.y * scale, self.z * scale)
        elif method == 'fisheye':
            r = np.sqrt(self.x**2 + self.y**2 + self.z**2 + self.w**2)
            if r == 0:
                return Point3D(0, 0, 0)
            theta = np.arctan2(r, self.w)
            phi = np.arccos(self.z / r) if r > 0 else 0
            r_2d = np.sin(theta) * distance
            return Point3D(
                r_2d * np.sin(phi) * np.cos(np.arctan2(self.y, self.x)),
                r_2d * np.sin(phi) * np.sin(np.arctan2(self.y, self.x)),
                r_2d * np.cos(phi)
            )
        return Point3D(self.x, self.y, self.z)
    
    def rotate_4d(self, rotation_matrix: np.ndarray) -> 'Point4D':
        rotated = rotation_matrix @ self.coords
        return Point4D(*rotated)
    
    def apply_lorentz(self, velocity: np.ndarray, c: float = 299792458.0) -> 'Point4D':
        v_mag = np.linalg.norm(velocity[:3])
        if v_mag >= c:
            return self
        gamma = 1.0 / np.sqrt(1.0 - (v_mag / c) ** 2)
        beta = velocity[:3] / c
        beta_norm = np.linalg.norm(beta)
        if beta_norm < 1e-10:
            return self
        beta_hat = beta / beta_norm
        x_component = np.dot(self.coords[:3], beta_hat)
        x_parallel = x_component * beta_hat
        x_perp = self.coords[:3] - x_parallel
        new_x = gamma * (x_parallel + beta * self.coords[3]) + x_perp
        new_w = gamma * (self.coords[3] + np.dot(beta, x_parallel))
        return Point4D(new_x[0], new_x[1], new_x[2], new_w)
    
    def distance_to(self, other: 'Point4D') -> float:
        return float(np.linalg.norm(self.coords - other.coords))
    
    def dot(self, other: 'Point4D') -> float:
        return float(np.dot(self.coords, other.coords))
    
    def cross_4d(self, other: 'Point4D') -> 'Vector4D':
        result = np.zeros(6)
        result[0] = self.coords[0] * other.coords[1] - self.coords[1] * other.coords[0]
        result[1] = self.coords[0] * other.coords[2] - self.coords[2] * other.coords[0]
        result[2] = self.coords[0] * other.coords[3] - self.coords[3] * other.coords[0]
        result[3] = self.coords[1] * other.coords[2] - self.coords[2] * other.coords[1]
        result[4] = self.coords[1] * other.coords[3] - self.coords[3] * other.coords[1]
        result[5] = self.coords[2] * other.coords[3] - self.coords[3] * other.coords[2]
        return Vector4D(result[0], result[1], result[2], result[3])
    
    def __add__(self, other: Union['Point4D', 'Vector4D']) -> 'Point4D':
        if isinstance(other, Vector4D):
            return Point4D(*(self.coords + other.components))
        return Point4D(*(self.coords + other.coords))
    
    def __sub__(self, other: 'Point4D') -> 'Vector4D':
        return Vector4D(*(self.coords - other.coords))
    
    def __mul__(self, scalar: float) -> 'Point4D':
        return Point4D(*(self.coords * scalar))
    
    def __rmul__(self, scalar: float) -> 'Point4D':
        return self.__mul__(scalar)
    
    def __truediv__(self, scalar: float) -> 'Point4D':
        return Point4D(*(self.coords / scalar))
    
    def __repr__(self) -> str:
        return f"Point4D({self.x:.6f}, {self.y:.6f}, {self.z:.6f}, {self.w:.6f})"


class Point3D:
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.coords = np.array([x, y, z], dtype=np.float64)
    
    @property
    def x(self) -> float:
        return float(self.coords[0])
    
    @property
    def y(self) -> float:
        return float(self.coords[1])
    
    @property
    def z(self) -> float:
        return float(self.coords[2])
    
    @property
    def magnitude(self) -> float:
        return float(np.linalg.norm(self.coords))
    
    def distance_to(self, other: 'Point3D') -> float:
        return float(np.linalg.norm(self.coords - other.coords))
    
    def __add__(self, other: 'Point3D') -> 'Point3D':
        return Point3D(*(self.coords + other.coords))
    
    def __sub__(self, other: 'Point3D') -> 'Point3D':
        return Point3D(*(self.coords - other.coords))
    
    def __mul__(self, scalar: float) -> 'Point3D':
        return Point3D(*(self.coords * scalar))
    
    def __repr__(self) -> str:
        return f"Point3D({self.x:.6f}, {self.y:.6f}, {self.z:.6f})"


class Vector4D:
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0, w: float = 0.0):
        self.components = np.array([x, y, z, w], dtype=np.float64)
    
    @property
    def x(self) -> float:
        return float(self.components[0])
    
    @property
    def y(self) -> float:
        return float(self.components[1])
    
    @property
    def z(self) -> float:
        return float(self.components[2])
    
    @property
    def w(self) -> float:
        return float(self.components[3])
    
    def magnitude(self) -> float:
        return float(np.linalg.norm(self.components))
    
    def normalize(self) -> 'Vector4D':
        mag = self.magnitude()
        if mag == 0:
            return Vector4D(0, 0, 0, 0)
        return Vector4D(*(self.components / mag))
    
    def dot(self, other: 'Vector4D') -> float:
        return float(np.dot(self.components, other.components))
    
    def cross(self, other: 'Vector4D') -> np.ndarray:
        result = np.zeros(6)
        result[0] = self.components[0] * other.components[1] - self.components[1] * other.components[0]
        result[1] = self.components[0] * other.components[2] - self.components[2] * other.components[0]
        result[2] = self.components[0] * other.components[3] - self.components[3] * other.components[0]
        result[3] = self.components[1] * other.components[2] - self.components[2] * other.components[1]
        result[4] = self.components[1] * other.components[3] - self.components[3] * other.components[1]
        result[5] = self.components[2] * other.components[3] - self.components[3] * other.components[2]
        return result
    
    def wedge(self, other: 'Vector4D') -> np.ndarray:
        return self.cross(other)
    
    def angle_to(self, other: 'Vector4D') -> float:
        dot_product = self.dot(other)
        mag_product = self.magnitude() * other.magnitude()
        if mag_product == 0:
            return 0.0
        cos_angle = np.clip(dot_product / mag_product, -1.0, 1.0)
        return float(np.arccos(cos_angle))
    
    def project_onto(self, other: 'Vector4D') -> 'Vector4D':
        other_norm = other.normalize()
        scalar = self.dot(other_norm)
        return other_norm * scalar
    
    def reflect_about(self, normal: 'Vector4D') -> 'Vector4D':
        normal_norm = normal.normalize()
        return self - normal_norm * (2 * self.dot(normal_norm))
    
    def __add__(self, other: 'Vector4D') -> 'Vector4D':
        return Vector4D(*(self.components + other.components))
    
    def __sub__(self, other: 'Vector4D') -> 'Vector4D':
        return Vector4D(*(self.components - other.components))
    
    def __mul__(self, scalar: float) -> 'Vector4D':
        return Vector4D(*(self.components * scalar))
    
    def __rmul__(self, scalar: float) -> 'Vector4D':
        return self.__mul__(scalar)
    
    def __truediv__(self, scalar: float) -> 'Vector4D':
        return Vector4D(*(self.components / scalar))
    
    def __neg__(self) -> 'Vector4D':
        return Vector4D(*(-self.components))
    
    def __repr__(self) -> str:
        return f"Vector4D({self.x:.6f}, {self.y:.6f}, {self.z:.6f}, {self.w:.6f})"


class Rotation4D:
    def __init__(self, angles: Union[Tuple[float, ...], np.ndarray, List[float]]):
        if isinstance(angles, (list, tuple)):
            angles = np.array(angles, dtype=np.float64)
        self.angles = angles
        self.matrix = self._compute_rotation_matrix()
    
    def _compute_rotation_matrix(self) -> np.ndarray:
        matrix = np.eye(4, dtype=np.float64)
        
        if len(self.angles) >= 1:
            c, s = np.cos(self.angles[0]), np.sin(self.angles[0])
            rx = np.array([
                [1, 0, 0, 0],
                [0, c, -s, 0],
                [0, s, c, 0],
                [0, 0, 0, 1]
            ], dtype=np.float64)
            matrix = matrix @ rx
        
        if len(self.angles) >= 2:
            c, s = np.cos(self.angles[1]), np.sin(self.angles[1])
            ry = np.array([
                [c, 0, s, 0],
                [0, 1, 0, 0],
                [-s, 0, c, 0],
                [0, 0, 0, 1]
            ], dtype=np.float64)
            matrix = matrix @ ry
        
        if len(self.angles) >= 3:
            c, s = np.cos(self.angles[2]), np.sin(self.angles[2])
            rz = np.array([
                [c, -s, 0, 0],
                [s, c, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ], dtype=np.float64)
            matrix = matrix @ rz
        
        if len(self.angles) >= 4:
            c, s = np.cos(self.angles[3]), np.sin(self.angles[3])
            rw = np.array([
                [c, 0, 0, s],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [-s, 0, 0, c]
            ], dtype=np.float64)
            matrix = matrix @ rw
        
        if len(self.angles) >= 5:
            c, s = np.cos(self.angles[4]), np.sin(self.angles[4])
            rxy = np.array([
                [c, -s, 0, 0],
                [s, c, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ], dtype=np.float64)
            matrix = matrix @ rxy
        
        if len(self.angles) >= 6:
            c, s = np.cos(self.angles[5]), np.sin(self.angles[5])
            rxz = np.array([
                [c, 0, -s, 0],
                [0, 1, 0, 0],
                [s, 0, c, 0],
                [0, 0, 0, 1]
            ], dtype=np.float64)
            matrix = matrix @ rxz
        
        return matrix
    
    def from_matrix(self, matrix: np.ndarray):
        self.matrix = matrix.astype(np.float64)
        return self
    
    def from_axis_angle(self, axis: np.ndarray, angle: float):
        axis = axis / np.linalg.norm(axis)
        K = np.array([
            [0, -axis[2], axis[1], axis[3]],
            [axis[2], 0, -axis[0], -axis[3]],
            [-axis[1], axis[0], 0, axis[2]],
            [-axis[3], axis[3], -axis[2], 0]
        ])
        self.matrix = expm(angle * K)
        return self
    
    def apply(self, point: Point4D) -> Point4D:
        return point.rotate_4d(self.matrix)
    
    def compose(self, other: 'Rotation4D') -> 'Rotation4D':
        result = Rotation4D([0, 0, 0, 0])
        result.matrix = self.matrix @ other.matrix
        return result
    
    def inverse(self) -> 'Rotation4D':
        result = Rotation4D([0, 0, 0, 0])
        result.matrix = self.matrix.T
        return result
    
    def __matmul__(self, other: 'Rotation4D') -> 'Rotation4D':
        return self.compose(other)
    
    def __repr__(self) -> str:
        return f"Rotation4D({len(self.angles)} angles)"


class Matrix4D:
    def __init__(self, matrix: Optional[np.ndarray] = None):
        if matrix is None:
            self.matrix = np.eye(4, dtype=np.float64)
        else:
            self.matrix = np.array(matrix, dtype=np.float64)
            if self.matrix.shape != (4, 4):
                raise ValueError("Matrix must be 4x4")
    
    def determinant(self) -> float:
        return float(np.linalg.det(self.matrix))
    
    def inverse(self) -> 'Matrix4D':
        return Matrix4D(np.linalg.inv(self.matrix))
    
    def transpose(self) -> 'Matrix4D':
        return Matrix4D(self.matrix.T)
    
    def eigenvalues(self) -> np.ndarray:
        return np.linalg.eigvals(self.matrix)
    
    def eigenvectors(self) -> Tuple[np.ndarray, np.ndarray]:
        eigenvals, eigenvecs = np.linalg.eig(self.matrix)
        return eigenvals, eigenvecs
    
    def trace(self) -> float:
        return float(np.trace(self.matrix))
    
    def __matmul__(self, other: Union['Matrix4D', Point4D]) -> Union['Matrix4D', Point4D]:
        if isinstance(other, Matrix4D):
            return Matrix4D(self.matrix @ other.matrix)
        elif isinstance(other, Point4D):
            return Point4D(*(self.matrix @ other.coords))
        return self.matrix @ other
    
    def __mul__(self, scalar: float) -> 'Matrix4D':
        return Matrix4D(self.matrix * scalar)
    
    def __repr__(self) -> str:
        return f"Matrix4D(\n{self.matrix}\n)"


class Quaternion4D:
    def __init__(self, w: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.w = float(w)
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
    
    @property
    def magnitude(self) -> float:
        return float(np.sqrt(self.w**2 + self.x**2 + self.y**2 + self.z**2))
    
    def normalize(self) -> 'Quaternion4D':
        mag = self.magnitude
        if mag == 0:
            return Quaternion4D(1, 0, 0, 0)
        return Quaternion4D(self.w / mag, self.x / mag, self.y / mag, self.z / mag)
    
    def conjugate(self) -> 'Quaternion4D':
        return Quaternion4D(self.w, -self.x, -self.y, -self.z)
    
    def inverse(self) -> 'Quaternion4D':
        mag_sq = self.magnitude ** 2
        if mag_sq == 0:
            return Quaternion4D(1, 0, 0, 0)
        conj = self.conjugate()
        return Quaternion4D(conj.w / mag_sq, conj.x / mag_sq, conj.y / mag_sq, conj.z / mag_sq)
    
    def to_rotation_matrix(self) -> np.ndarray:
        w, x, y, z = self.w, self.x, self.y, self.z
        return np.array([
            [1-2*(y**2+z**2), 2*(x*y-w*z), 2*(x*z+w*y), 0],
            [2*(x*y+w*z), 1-2*(x**2+z**2), 2*(y*z-w*x), 0],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x**2+y**2), 0],
            [0, 0, 0, 1]
        ], dtype=np.float64)
    
    def __mul__(self, other: 'Quaternion4D') -> 'Quaternion4D':
        return Quaternion4D(
            self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
            self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
            self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
            self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w
        )
    
    def __repr__(self) -> str:
        return f"Quaternion4D(w={self.w:.6f}, x={self.x:.6f}, y={self.y:.6f}, z={self.z:.6f})"


class Hyperplane4D:
    def __init__(self, normal: Vector4D, point: Point4D):
        self.normal = normal.normalize()
        self.point = point
    
    def distance_to_point(self, point: Point4D) -> float:
        vec_to_point = point - self.point
        return abs(self.normal.dot(vec_to_point))
    
    def project_point(self, point: Point4D) -> Point4D:
        vec_to_point = point - self.point
        distance = self.normal.dot(vec_to_point)
        projection_vector = self.normal * distance
        return point - projection_vector
    
    def __repr__(self) -> str:
        return f"Hyperplane4D(normal={self.normal}, point={self.point})"


class Tesseract:
    def __init__(self, center: Optional[Point4D] = None, size: float = 1.0):
        self.center = center or Point4D(0, 0, 0, 0)
        self.size = float(size)
        self.vertices = self._generate_vertices()
        self.edges = self._generate_edges()
        self.faces = self._generate_faces()
        self.cells = self._generate_cells()
        self.rotation_state = np.zeros(6, dtype=np.float64)
    
    def _generate_vertices(self) -> List[Point4D]:
        vertices = []
        for x in [-1, 1]:
            for y in [-1, 1]:
                for z in [-1, 1]:
                    for w in [-1, 1]:
                        point = Point4D(x, y, z, w) * (self.size / 2.0)
                        vertices.append(point + self.center)
        return vertices
    
    def _generate_edges(self) -> List[Tuple[int, int]]:
        edges = []
        for i in range(len(self.vertices)):
            for j in range(i + 1, len(self.vertices)):
                diff = self.vertices[i] - self.vertices[j]
                distance = diff.magnitude
                if abs(distance - self.size) < 1e-6:
                    edges.append((i, j))
        return edges
    
    def _generate_faces(self) -> List[List[int]]:
        faces = []
        for edge1 in self.edges:
            for edge2 in self.edges:
                if edge1[0] == edge2[0] and edge1[1] != edge2[1]:
                    v1 = edge1[1]
                    v2 = edge2[1]
                    if (v1, v2) in self.edges or (v2, v1) in self.edges:
                        face = sorted([edge1[0], edge1[1], edge2[1]])
                        if face not in faces:
                            faces.append(face)
        return faces
    
    def _generate_cells(self) -> List[List[int]]:
        cells = []
        vertex_indices = list(range(len(self.vertices)))
        for i in range(0, len(vertex_indices), 8):
            if i + 8 <= len(vertex_indices):
                cells.append(vertex_indices[i:i+8])
        return cells
    
    def rotate(self, angles: Union[Tuple[float, ...], np.ndarray, List[float]]):
        if isinstance(angles, (list, tuple)):
            angles = np.array(angles, dtype=np.float64)
        rotation = Rotation4D(angles)
        self.vertices = [rotation.apply(v) for v in self.vertices]
        self.rotation_state = angles if len(angles) <= 6 else angles[:6]
    
    def translate(self, offset: Vector4D):
        self.center = self.center + offset
        self.vertices = [v + offset for v in self.vertices]
    
    def scale(self, factor: float):
        self.size *= factor
        for i, vertex in enumerate(self.vertices):
            relative = vertex - self.center
            self.vertices[i] = self.center + Point4D(*(relative.coords * factor))
    
    def get_3d_projection(self, method: str = 'perspective', distance: float = 5.0) -> Tuple[List[Point3D], List[Tuple[int, int]]]:
        projected = [v.project_3d(method, distance) for v in self.vertices]
        return projected, self.edges
    
    def to_3d_projections(self) -> Dict[str, Tuple[List[Point3D], List[Tuple[int, int]]]]:
        projections = {
            'orthogonal': self.get_3d_projection('orthogonal'),
            'perspective': self.get_3d_projection('perspective'),
            'stereographic': self.get_3d_projection('stereographic'),
            'fisheye': self.get_3d_projection('fisheye')
        }
        return projections
    
    def dynamic_rotation(self, angular_velocities: np.ndarray, dt: float):
        new_angles = self.rotation_state + angular_velocities * dt
        self.rotate(new_angles)
    
    def __repr__(self) -> str:
        return f"Tesseract(center={self.center}, size={self.size}, vertices={len(self.vertices)})"
