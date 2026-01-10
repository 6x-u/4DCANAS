import numpy as np
import json
from typing import List, Tuple, Dict, Any, Optional
import os

class ExportManager:
    def __init__(self):
        pass
    
    def export_obj(self, vertices: np.ndarray, edges: List[Tuple[int, int]], filename: str):
        with open(filename, 'w') as f:
            f.write(f'# 4DCANAS Export\n')
            for v in vertices:
                if len(v) >= 3:
                    f.write(f'v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n')
            f.write('\n')
            for edge in edges:
                f.write(f'l {edge[0]+1} {edge[1]+1}\n')
    
    def export_json(self, shape: Dict[str, Any], filename: str):
        serializable = {
            'type': shape.get('type', 'unknown'),
            'vertices': [v.tolist() if isinstance(v, np.ndarray) else v for v in shape['vertices']],
            'edges': shape.get('edges', []),
            'metadata': shape.get('metadata', {})
        }
        with open(filename, 'w') as f:
            json.dump(serializable, f, indent=2)

class AdvancedExportTools:
    @staticmethod
    def quick_export(shape: Dict[str, Any], format: str = 'obj', filename: Optional[str] = None) -> str:
        if filename is None:
            filename = f"4d_shape.{format}"
        vertices = np.array(shape['vertices'])
        edges = shape.get('edges', [])
        if format == 'obj':
            AdvancedExportTools.export_obj_fast(vertices, edges, filename)
        elif format == 'json':
            AdvancedExportTools.export_json_fast(shape, filename)
        elif format == 'gltf':
            AdvancedExportTools.export_gltf_fast(vertices, edges, filename)
        elif format == 'ply':
            AdvancedExportTools.export_ply_fast(vertices, edges, filename)
        return filename
    
    @staticmethod
    def export_obj_fast(vertices: np.ndarray, edges: List[Tuple[int, int]], filename: str):
        with open(filename, 'w') as f:
            for v in vertices:
                if len(v) >= 3:
                    f.write(f'v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n')
            for edge in edges:
                f.write(f'l {edge[0]+1} {edge[1]+1}\n')
    
    @staticmethod
    def export_json_fast(shape: Dict[str, Any], filename: str):
        serializable = {
            'type': shape.get('type', 'unknown'),
            'vertices': [v.tolist() if isinstance(v, np.ndarray) else v for v in shape['vertices']],
            'edges': shape.get('edges', [])
        }
        with open(filename, 'w') as f:
            json.dump(serializable, f, indent=2)
    
    @staticmethod
    def export_gltf_fast(vertices: np.ndarray, edges: List[Tuple[int, int]], filename: str):
        gltf = {
            'asset': {'version': '2.0'},
            'scenes': [{'nodes': [0]}],
            'nodes': [{'mesh': 0}],
            'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1, 'mode': 1}]}],
            'accessors': [
                {'bufferView': 0, 'componentType': 5126, 'count': len(vertices), 'type': 'VEC3'},
                {'bufferView': 1, 'componentType': 5125, 'count': len(edges) * 2, 'type': 'SCALAR'}
            ],
            'bufferViews': [
                {'buffer': 0, 'byteOffset': 0, 'byteStride': 12},
                {'buffer': 0, 'byteOffset': len(vertices) * 12}
            ],
            'buffers': [{'byteLength': len(vertices) * 12 + len(edges) * 8}]
        }
        with open(filename, 'w') as f:
            json.dump(gltf, f, indent=2)
    
    @staticmethod
    def export_ply_fast(vertices: np.ndarray, edges: List[Tuple[int, int]], filename: str):
        with open(filename, 'w') as f:
            f.write('ply\n')
            f.write('format ascii 1.0\n')
            f.write(f'element vertex {len(vertices)}\n')
            f.write('property float x\n')
            f.write('property float y\n')
            f.write('property float z\n')
            f.write(f'element edge {len(edges)}\n')
            f.write('property int vertex1\n')
            f.write('property int vertex2\n')
            f.write('end_header\n')
            for v in vertices:
                if len(v) >= 3:
                    f.write(f'{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n')
            for edge in edges:
                f.write(f'{edge[0]} {edge[1]}\n')
