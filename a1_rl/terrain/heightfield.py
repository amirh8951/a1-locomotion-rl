from __future__ import annotations
import numpy as np
import pybullet as p


class HeightFieldGenerator:
    """
    Matches your C++:
    - samples x samples grid
    - map_dim x map_dim meters
    - heights uniform in [0.001, max_height]
    - 2x2 blocks share same height
    """

    def __init__(self, samples: int, map_dim: float, max_height: float, seed: int = 0):
        self.samples = int(samples)
        self.map_dim = float(map_dim)
        self.max_height = float(max_height)
        self.rng = np.random.default_rng(seed)

    def make_height_data(self) -> np.ndarray:
        s = self.samples
        h = np.zeros((s, s), dtype=np.float32)
        # fill 2x2 blocks
        for j in range(0, s, 2):
            for i in range(0, s, 2):
                height = self.rng.uniform(0.001, self.max_height)
                h[j:j+2, i:i+2] = height
        return h

    def create_bullet_heightfield(self) -> int:
        h = self.make_height_data()
        # Bullet expects a flat list
        height_data = h.reshape(-1).tolist()

        # cell size
        mesh_scale = [self.map_dim / self.samples, self.map_dim / self.samples, 1.0]
        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_HEIGHTFIELD,
            meshScale=mesh_scale,
            heightfieldTextureScaling=1,
            heightfieldData=height_data,
            numHeightfieldRows=self.samples,
            numHeightfieldColumns=self.samples,
        )
        body_id = p.createMultiBody(0, shape_id)
        p.resetBasePositionAndOrientation(body_id, [0, 0, 0], [0, 0, 0, 1])
        return body_id
