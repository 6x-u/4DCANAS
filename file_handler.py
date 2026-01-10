import numpy as np
import json
from typing import List, Dict, Any, Optional, Tuple
import os

from .core import Point4D, Tesseract
from .export import AdvancedExportTools

class FileHandler4D:
    def __init__(self):
        pass
    
    def load_obj(self, filename: str) -> Dict[str, Any]:
        vertices = []
        edges = []
        faces = []
        
        with open(filename, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('v '):
                    parts = line.split()
                    if len(parts) >= 4:
                        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                        vertices.append(np.array([x, y, z, 0.0], dtype=np.float64))
                elif line.startswith('f '):
                    parts = line.split()[1:]
                    face_verts = []
                    for part in parts:
                        v_idx = int(part.split('/')[0]) - 1
                        if v_idx >= 0:
                            face_verts.append(v_idx)
                    if len(face_verts) >= 2:
                        for i in range(len(face_verts)):
                            edges.append((face_verts[i], face_verts[(i+1) % len(face_verts)]))
                        faces.append(face_verts)
                elif line.startswith('l '):
                    parts = line.split()[1:]
                    if len(parts) >= 2:
                        v1, v2 = int(parts[0]) - 1, int(parts[1]) - 1
                        edges.append((v1, v2))
        
        return {
            'vertices': vertices,
            'edges': edges,
            'faces': faces,
            'type': 'loaded_from_obj'
        }
    
    def load_json(self, filename: str) -> Dict[str, Any]:
        with open(filename, 'r') as f:
            data = json.load(f)
        
        if 'vertices' in data:
            vertices = [np.array(v, dtype=np.float64) if isinstance(v, list) else v for v in data['vertices']]
        else:
            vertices = []
        
        return {
            'vertices': vertices,
            'edges': data.get('edges', []),
            'faces': data.get('faces', []),
            'type': data.get('type', 'loaded_from_json'),
            'metadata': data.get('metadata', {})
        }
    
    def load_ply(self, filename: str) -> Dict[str, Any]:
        vertices = []
        edges = []
        faces = []
        in_header = True
        num_vertices = 0
        num_faces = 0
        vertex_props = []
        
        with open(filename, 'r') as f:
            for line in f:
                line = line.strip()
                
                if in_header:
                    if line.startswith('element vertex'):
                        num_vertices = int(line.split()[-1])
                    elif line.startswith('element face'):
                        num_faces = int(line.split()[-1])
                    elif line.startswith('property'):
                        vertex_props.append(line.split()[2])
                    elif line == 'end_header':
                        in_header = False
                        continue
                
                if not in_header:
                    if len(vertices) < num_vertices:
                        parts = line.split()
                        if len(parts) >= 3:
                            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                            w = float(parts[3]) if len(parts) > 3 else 0.0
                            vertices.append(np.array([x, y, z, w], dtype=np.float64))
                    elif len(faces) < num_faces:
                        parts = line.split()
                        if len(parts) > 0:
                            count = int(parts[0])
                            face_verts = [int(parts[i+1]) for i in range(count)]
                            if len(face_verts) >= 2:
                                for i in range(len(face_verts)):
                                    edges.append((face_verts[i], face_verts[(i+1) % len(face_verts)]))
                                faces.append(face_verts)
        
        return {
            'vertices': vertices,
            'edges': edges,
            'faces': faces,
            'type': 'loaded_from_ply'
        }
    
    def load_gltf(self, filename: str) -> Dict[str, Any]:
        with open(filename, 'r') as f:
            data = json.load(f)
        
        vertices = []
        edges = []
        
        if 'meshes' in data and len(data['meshes']) > 0:
            mesh = data['meshes'][0]
            if 'primitives' in mesh and len(mesh['primitives']) > 0:
                primitive = mesh['primitives'][0]
                
                if 'attributes' in primitive and 'POSITION' in primitive['attributes']:
                    accessor_idx = primitive['attributes']['POSITION']
                    if 'accessors' in data and accessor_idx < len(data['accessors']):
                        accessor = data['accessors'][accessor_idx]
                        
                        if 'bufferViews' in data and accessor['bufferView'] < len(data['bufferViews']):
                            buffer_view = data['bufferViews'][accessor['bufferView']]
                            
                            if 'buffers' in data and buffer_view['buffer'] < len(data['buffers']):
                                buffer_data = data['buffers'][buffer_view['buffer']]
                                
                                if 'uri' in buffer_data:
                                    buffer_path = os.path.join(os.path.dirname(filename), buffer_data['uri'])
                                    if os.path.exists(buffer_path):
                                        with open(buffer_path, 'rb') as bf:
                                            buffer_bytes = bf.read()
                                            num_vertices = accessor['count']
                                            stride = buffer_view.get('byteStride', 12)
                                            
                                            for i in range(num_vertices):
                                                offset = buffer_view['byteOffset'] + i * stride
                                                if offset + 12 <= len(buffer_bytes):
                                                    x = np.frombuffer(buffer_bytes[offset:offset+4], dtype=np.float32, count=1)[0]
                                                    y = np.frombuffer(buffer_bytes[offset+4:offset+8], dtype=np.float32, count=1)[0]
                                                    z = np.frombuffer(buffer_bytes[offset+8:offset+12], dtype=np.float32, count=1)[0]
                                                    vertices.append(np.array([x, y, z, 0.0], dtype=np.float64))
                
                if 'indices' in primitive:
                    indices_idx = primitive['indices']
                    if 'accessors' in data and indices_idx < len(data['accessors']):
                        accessor = data['accessors'][indices_idx]
                        
                        if 'bufferViews' in data and accessor['bufferView'] < len(data['bufferViews']):
                            buffer_view = data['bufferViews'][accessor['bufferView']]
                            
                            if 'buffers' in data and buffer_view['buffer'] < len(data['buffers']):
                                buffer_data = data['buffers'][buffer_view['buffer']]
                                
                                if 'uri' in buffer_data:
                                    buffer_path = os.path.join(os.path.dirname(filename), buffer_data['uri'])
                                    if os.path.exists(buffer_path):
                                        with open(buffer_path, 'rb') as bf:
                                            buffer_bytes = bf.read()
                                            num_indices = accessor['count']
                                            offset = buffer_view['byteOffset']
                                            
                                            for i in range(0, num_indices, 2):
                                                if offset + i*2 + 4 <= len(buffer_bytes):
                                                    idx1 = np.frombuffer(buffer_bytes[offset+i*2:offset+i*2+2], dtype=np.uint16, count=1)[0]
                                                    idx2 = np.frombuffer(buffer_bytes[offset+i*2+2:offset+i*2+4], dtype=np.uint16, count=1)[0]
                                                    edges.append((int(idx1), int(idx2)))
        
        return {
            'vertices': vertices,
            'edges': edges,
            'type': 'loaded_from_gltf'
        }
    
    def load_file(self, filename: str) -> Dict[str, Any]:
        ext = os.path.splitext(filename)[1].lower()
        
        if ext == '.obj':
            return self.load_obj(filename)
        elif ext == '.json':
            return self.load_json(filename)
        elif ext == '.ply':
            return self.load_ply(filename)
        elif ext in ['.gltf', '.glb']:
            return self.load_gltf(filename)
        else:
            raise ValueError(f"Unsupported file format: {ext}")
    
    def save_file(self, shape: Dict[str, Any], filename: str, format: Optional[str] = None):
        if format is None:
            format = os.path.splitext(filename)[1][1:].lower()
        
        if format == 'obj':
            AdvancedExportTools.export_obj_fast(
                np.array([v if isinstance(v, np.ndarray) else np.array(v) for v in shape['vertices']]),
                shape.get('edges', []),
                filename
            )
        elif format == 'json':
            AdvancedExportTools.export_json_fast(shape, filename)
        elif format == 'gltf':
            AdvancedExportTools.export_gltf_fast(
                np.array([v if isinstance(v, np.ndarray) else np.array(v) for v in shape['vertices']]),
                shape.get('edges', []),
                filename
            )
        elif format == 'ply':
            AdvancedExportTools.export_ply_fast(
                np.array([v if isinstance(v, np.ndarray) else np.array(v) for v in shape['vertices']]),
                shape.get('edges', []),
                filename
            )
        else:
            raise ValueError(f"Unsupported export format: {format}")
    
    def convert_to_tesseract(self, shape: Dict[str, Any], target_size: float = 1.0) -> Tesseract:
        vertices = shape['vertices']
        
        if len(vertices) == 16:
            center = Point4D(0, 0, 0, 0)
            tesseract = Tesseract(center=center, size=target_size)
            
            for i, vertex in enumerate(vertices):
                if i < len(tesseract.vertices):
                    if isinstance(vertex, np.ndarray):
                        tesseract.vertices[i] = Point4D(*vertex)
                    else:
                        tesseract.vertices[i] = Point4D(*vertex)
            
            return tesseract
        else:
            center = np.mean([v if isinstance(v, np.ndarray) else np.array(v) for v in vertices], axis=0)
            if len(center) < 4:
                center = np.concatenate([center[:3], [0.0]])
            center_point = Point4D(*center)
            tesseract = Tesseract(center=center_point, size=target_size)
            return tesseract

def create_file_handler() -> FileHandler4D:
    return FileHandler4D()
