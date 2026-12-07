"""A fake carla.Map: three lanes on road 1 (section 0), a junction connector (road 2) and an exit road 3."""

from types import SimpleNamespace as NS

# key -> (x0, x1, y, lane_change, is_junction, successor key); lane ids as OpenDRIVE (negative = driving direction)
SECTIONS = {
    (1, 0, -1): (0.0, 20.0, 0.0, "Right", False, (2, 0, -1)),
    (1, 0, -2): (0.0, 20.0, 3.5, "Left", False, None),
    (1, 0, -3): (0.0, 20.0, 7.0, "None", False, None),  # solid line to lane -2
    (2, 0, -1): (20.0, 30.0, 0.0, "None", True, (3, 0, -1)),
    (3, 0, -1): (30.0, 50.0, 0.0, "None", False, None),
}


class FakeWp:
    def __init__(self, key, x):
        self.key, self.x = key, x
        self.road_id, self.section_id, self.lane_id = key
        _, _, self.y, lc, self.is_junction, _ = SECTIONS[key]
        self.lane_change, self.lane_width, self.lane_type = lc, 3.5, "Driving"
        self.transform = NS(location=NS(x=x, y=self.y, z=0.0), rotation=NS(yaw=0.0))

    def next(self, d):
        x1, succ = SECTIONS[self.key][1], SECTIONS[self.key][5]
        if self.x + d <= x1 + 1e-9:
            return [FakeWp(self.key, self.x + d)]
        return [FakeWp(succ, SECTIONS[succ][0])] if succ else []

    def _neighbour(self, dl):
        key = (self.road_id, self.section_id, self.lane_id + dl)
        return FakeWp(key, self.x) if key in SECTIONS else None

    def get_left_lane(self):  # lane -2 lies left of lane -1 (smaller |lane id| is nearer the centre line)
        return self._neighbour(+1)

    def get_right_lane(self):
        return self._neighbour(-1)


class FakeMap:
    def get_topology(self):
        return [(FakeWp(k, v[0]), FakeWp(k, v[1])) for k, v in SECTIONS.items()]
