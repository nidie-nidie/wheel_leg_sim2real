import argparse
import hashlib
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import zlib

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
GEOMETRY = ROOT / 'policy_switching/artifacts/switch_common_nonwheel60_mujoco_all8_20261123_a/models/environment_00/model.xml'
REFERENCE = ROOT / 'university_reproduction/common/reference_geometry.json'
BODY_NAMES = ('base_link', 'jIO', 'jOP', 'jwheel_left', 'jAG', 'jGH', 'jwheel_right')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numbers(node, field, count, default):
    value = np.fromstring(node.get(field, default), sep=' ')
    if value.shape != (count,) or not np.isfinite(value).all():
        raise ValueError(f'几何属性无效：{node.tag}/{field}')
    return value


def quaternion(node):
    value = numbers(node, 'quat', 4, '1 0 0 0')
    if abs(np.linalg.norm(value) - 1) > 2e-6:
        raise ValueError('几何四元数无效')
    return Rotation.from_quat(value[[1, 2, 3, 0]]).as_matrix()


def prepare(output):
    if digest(GEOMETRY) != '107b1f7123973dd6d7a9abd3e08d1a842908f15a7ccf5e6b7c38c1d569d8e2c0':
        raise ValueError('冻结传动几何摘要改变')
    if digest(REFERENCE) != '51130f03107ea303bf7e5b940c2caae2e8e8a7f88adfac462f8ebf0a3392cd1b':
        raise ValueError('冻结标称COM来源摘要改变')
    root = ET.parse(GEOMETRY).getroot()
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    com = reference['source_body_mass_properties']['/wheel_leg_urdf4/base_link']['center_of_mass_m']
    bodies = [root.find(f".//body[@name='{name}']") for name in BODY_NAMES]
    chains = []
    payload = bytearray(struct.pack('<3f', *com))
    for body in bodies[1:]:
        joint = body.find('joint')
        if not np.array_equal(numbers(joint, 'pos', 3, '0 0 0'), np.zeros(3)):
            raise ValueError('当前资产要求关节原点在刚体原点')
        entry = dict(name=body.get('name'), position=numbers(body, 'pos', 3, '0 0 0').tolist(),
                     rotation=quaternion(body).tolist(), axis=numbers(joint, 'axis', 3, '').tolist())
        chains.append(entry)
        payload.extend(struct.pack('<15f', *entry['position'], *np.ravel(entry['rotation']), *entry['axis']))
    colliders = []
    for index, body in enumerate(bodies):
        matches = [g for g in body.findall('geom') if g.get('group') == '3']
        if len(matches) != 1:
            raise ValueError(f'{BODY_NAMES[index]}碰撞集合无效')
        geom = matches[0]
        mesh = root.find(f"asset/mesh[@name='{geom.get('mesh')}']")
        vertices = np.fromstring(mesh.get('vertex'), sep=' ').reshape(-1, 3)
        vertices = vertices @ quaternion(geom).T + numbers(geom, 'pos', 3, '0 0 0')
        colliders.append(vertices)
    envelopes = []
    for side, wheel in enumerate((3, 6)):
        axis = np.asarray(chains[side * 3 + 2]['axis'])
        vertices = colliders[wheel]
        axial = vertices @ axis
        radial = np.linalg.norm(vertices - axial[:, None] * axis, axis=1)
        envelope = np.unique(np.c_[axial, radial], axis=0)
        envelopes.append(envelope.tolist())
        payload.extend(struct.pack('<I', len(envelope)))
        payload.extend(envelope.astype('<f4').tobytes())
    known = []
    for body in (0, 1, 2, 4, 5):
        vertices = colliders[body]
        payload.extend(struct.pack('<II', body, len(vertices)))
        payload.extend(vertices.astype('<f4').tobytes())
        known.append(dict(body=body, vertices=vertices.tolist()))
    blob = b'H723SG01' + struct.pack('<II', len(payload)+16, zlib.crc32(payload)) + payload
    output.mkdir(parents=True, exist_ok=True)
    (output / 'sensor_geometry.bin').write_bytes(blob)
    report = dict(schema='H723SensorGeometryV1', geometry_path=str(GEOMETRY), geometry_sha256=digest(GEOMETRY),
                  task_com_source=str(REFERENCE), task_com_source_sha256=digest(REFERENCE),
                  nominal_com=com, joints=chains, envelopes=envelopes, known_colliders=known,
                  support_assumption='flat_ground_both_wheels_no_slip', mechanical_calibration_verified=False,
                  bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    (output / 'sensor_geometry.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('schema', 'bytes', 'sha256', 'mechanical_calibration_verified')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'sim2real_h723/assets')
    prepare(parser.parse_args().output)
