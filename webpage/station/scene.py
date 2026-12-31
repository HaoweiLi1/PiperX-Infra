"""Export the station's MuJoCo rest pose and joint axes for the browser's WebGL view."""

import gzip
import json
import sys

import numpy as np

from src.robot.model import StationModel, arm_xml, load_calibration
from src.utils.config import load


def box(center, half):
    """Six faces with separate normals at each edge, in the robot base frame."""
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    vertices, faces = [], []
    for axis in range(3):
        for side in (-1, 1):
            normal = np.eye(3)[axis] * side
            points = np.tile(normal, (4, 1))
            points[:, (axis + 1) % 3] = corners[:, 0] * side
            points[:, (axis + 2) % 3] = corners[:, 1]
            faces.extend(np.array([[0, 1, 2], [2, 3, 0]]) + len(vertices))
            vertices.extend(np.column_stack((center + points * half, np.tile(normal, (4, 1)))))
    return np.array(vertices), np.array(faces)


def scene_bytes():
    """Compile once on first use. Positions, pivots and axes share the same zero-angle base frame."""
    station = StationModel(xml=arm_xml(table=True, calibrated=False))
    model, data = station.model, station.data
    station.place(np.zeros(6), 0)
    vertices, faces, parts = [], [], []
    vertex_count = index_count = 0

    def add(body, material, points, triangles):
        nonlocal vertex_count, index_count
        parts.append(dict(body=body, material=material, first=index_count, count=triangles.size))
        vertices.append(points)
        faces.append(triangles + vertex_count)
        vertex_count += len(points)
        index_count += triangles.size

    for geom, mesh in enumerate(model.geom_dataid):
        if mesh < 0:
            continue
        start = model.mesh_vertadr[mesh]
        span = slice(start, start + model.mesh_vertnum[mesh])
        rotation = data.geom_xmat[geom].reshape(3, 3).T
        position = model.mesh_vert[span] @ rotation + data.geom_xpos[geom]
        normal = model.mesh_normal[span] @ rotation
        start = model.mesh_faceadr[mesh]
        material = "light" if model.geom(geom).name in ("link2", "link3", "link5") else "dark"
        add(int(model.geom_bodyid[geom]), material, np.column_stack((position, normal)),
            model.mesh_face[start:start + model.mesh_facenum[mesh]])

    table = model.geom("table")
    add(0, "table", *box(table.pos, table.size))
    floor = table.pos[2] + table.size[2] - load("tabletop")["height_m"]
    add(0, "floor", *box([0, 0, floor - 0.01], [20, 20, 0.01]))
    tool = int(model.site("tcp").bodyid[0])
    tool_frame = np.column_stack((data.xmat[tool].reshape(3, 3), data.xpos[tool]))
    scene = dict(parts=parts, vertices=vertex_count, parents=model.body_parentid.tolist(),
                 joints=model.body_jntadr.tolist(), axes=data.xaxis.tolist(), anchors=data.xanchor.tolist(),
                 tcp=data.site("tcp").xpos.tolist(), tool=tool, tool_frame=tool_frame.tolist(),
                 offsets=load_calibration()["applied_offsets_rad"])
    # A JSON line padded to a 4-byte boundary, then interleaved XYZ / normals and triangle indices.
    header = json.dumps(scene).encode()
    return gzip.compress(b"".join((header, b" " * ((3 - len(header)) % 4), b"\n",
                                   np.concatenate(vertices, dtype="<f4").tobytes(),
                                   np.concatenate(faces).astype("<u4").tobytes())), compresslevel=1)


if __name__ == "__main__":
    sys.stdout.buffer.write(scene_bytes())
