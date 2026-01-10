import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vr import VRSystem, VRRenderer, ARSystem, VRSession, VRDeviceType

def test_vr_system():
    vr_system = VRSystem(VRDeviceType.OCULUS_QUEST_2)
    assert vr_system.connect() == True
    vr_system.update_head_position(np.array([0.0, 1.7, 0.0]))
    vr_system.update_hand_position('left', np.array([-0.3, 1.0, 0.5]))
    vr_system.update_hand_position('right', np.array([0.3, 1.0, 0.5]))
    velocity = vr_system.get_hand_velocity('left')
    assert len(velocity) == 3
    left_matrix, right_matrix = vr_system.get_eye_matrices()
    assert left_matrix.shape == (4, 4)
    assert right_matrix.shape == (4, 4)
    vr_system.disconnect()
    print("✓ VRSystem test passed")

def test_vr_renderer():
    vr_system = VRSystem(VRDeviceType.HTC_VIVE)
    vr_system.connect()
    renderer = VRRenderer(vr_system)
    vertices_4d = [
        np.array([-1.0, -1.0, -1.0, -1.0]),
        np.array([1.0, -1.0, -1.0, -1.0]),
        np.array([-1.0, 1.0, -1.0, -1.0]),
        np.array([1.0, 1.0, -1.0, -1.0])
    ]
    edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
    left_view, right_view = renderer.render_stereoscopic(vertices_4d, edges)
    assert left_view.shape[0] == len(vertices_4d)
    assert right_view.shape[0] == len(vertices_4d)
    distorted = renderer.apply_lens_distortion(np.array([960.0, 540.0]))
    assert len(distorted) == 2
    print("✓ VRRenderer test passed")

def test_ar_system():
    ar_system = ARSystem((1920, 1080))
    point_4d = np.array([1.0, 1.0, 1.0, 1.0])
    camera_pose = np.eye(4)
    projected = ar_system.project_4d_to_ar(point_4d, camera_pose)
    assert len(projected) == 2
    planes = ar_system.detect_planes()
    assert len(planes) > 0
    anchor_id = ar_system.create_anchor(np.array([0.0, 0.0, 0.0]))
    assert anchor_id.startswith('anchor_')
    print("✓ ARSystem test passed")

def test_vr_session():
    session = VRSession(VRDeviceType.VALVE_INDEX)
    assert session.start() == True
    vertices_4d = [
        np.array([-1.0, -1.0, -1.0, -1.0]),
        np.array([1.0, -1.0, -1.0, -1.0])
    ]
    edges = [(0, 1)]
    left_view, right_view = session.render_frame(vertices_4d, edges)
    assert left_view.shape[0] == 2
    assert right_view.shape[0] == 2
    session.update(0.016)
    session.stop()
    print("✓ VRSession test passed")

def test_all_vr_devices():
    devices = [
        VRDeviceType.OCULUS_QUEST,
        VRDeviceType.OCULUS_QUEST_2,
        VRDeviceType.OCULUS_QUEST_3,
        VRDeviceType.HTC_VIVE,
        VRDeviceType.HTC_VIVE_PRO,
        VRDeviceType.VALVE_INDEX,
        VRDeviceType.PLAYSTATION_VR,
        VRDeviceType.WINDOWS_MIXED_REALITY,
        VRDeviceType.APPLE_VISION_PRO,
        VRDeviceType.META_QUEST_PRO
    ]
    for device_type in devices:
        vr_system = VRSystem(device_type)
        specs = vr_system.device_specs
        assert 'resolution' in specs
        assert 'fov' in specs
        assert 'refresh_rate' in specs
    print("✓ All VR devices test passed")

def run_all_tests():
    print("Running VR tests...")
    test_vr_system()
    test_vr_renderer()
    test_ar_system()
    test_vr_session()
    test_all_vr_devices()
    print("All VR tests passed!")

if __name__ == "__main__":
    run_all_tests()
