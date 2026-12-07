from types import SimpleNamespace

import numpy as np

from hybrid_av.sim.carla_backend.client import destroy_actors
from hybrid_av.sim.carla_backend.traffic import Collector


def _rig(fake_carla, monkeypatch, n=4):
    """A collector with `n` far walkers (100 m); `events` logs ticks, controller spawns/starts and go_to_location."""
    world = fake_carla.last_world
    events = []
    monkeypatch.setattr(type(world), "tick", _logged(type(world).tick, events, "tick"))
    ctrl_cls = fake_carla.WalkerAIController
    monkeypatch.setattr(ctrl_cls, "start", _logged(ctrl_cls.start, events, "start"))
    monkeypatch.setattr(ctrl_cls, "go_to_location", _logged(ctrl_cls.go_to_location, events, "go"))
    bp = fake_carla.ActorBlueprint
    ego = world.spawn_actor(bp("vehicle.tesla.model3"), fake_carla.Transform())
    session = SimpleNamespace(world=world, actors=[ego])
    pairs = []
    for i in range(n):
        w = world.spawn_actor(
            bp("walker.pedestrian.0001"), fake_carla.Transform(fake_carla.Location(100.0 + i, 0, 0))
        )
        c = world.spawn_actor(bp("controller.ai.walker"), fake_carla.Transform(), attach_to=w)
        c.running = True
        session.actors += [w, c]
        pairs.append((w, c))
    monkeypatch.setattr(
        world, "get_random_location_from_navigation", lambda: fake_carla.Location(20.0, 0.0, 0.0)
    )
    return Collector(session, ego, None, [], pairs), world, events


def _logged(fn, events, name):
    def wrapper(self, *a, **kw):
        events.append((name, getattr(self, "id", None)))
        return fn(self, *a, **kw)

    return wrapper


def _flaky_spawn(monkeypatch, world):
    orig, n = type(world).try_spawn_actor, [0]

    def flaky(self, bp, t, attach_to=None):
        n[0] += 1
        return None if n[0] % 2 else orig(self, bp, t, attach_to)

    monkeypatch.setattr(type(world), "try_spawn_actor", flaky)


def test_refresh_keeps_old_walker_when_spawn_fails(fake_carla, monkeypatch):
    col, world, _events = _rig(fake_carla, monkeypatch)
    old = list(col.walker_pairs)
    _flaky_spawn(monkeypatch, world)
    short = col.refresh_walkers(np.random.default_rng(0), (8, 45), 60.0, 50)
    assert len(col.walker_pairs) == 4 and short == 2  # count held
    kept = [p for p in col.walker_pairs if p in old]
    assert len(kept) == 2 and all(not a.destroyed for p in kept for a in p)
    assert all(p[0].is_alive and p[1].is_alive for p in col.walker_pairs)
    assert all(alive for _, alive in world.destroy_calls)  # never destroy a dead actor
    assert {a.id for a in col.session.actors if a.destroyed} == set()


def test_refresh_ticks_between_controller_spawn_and_start(fake_carla, monkeypatch):
    col, world, events = _rig(fake_carla, monkeypatch)
    spawned = []
    orig = type(world).spawn_actor

    def spy(self, bp, t, attach_to=None):
        a = orig(self, bp, t, attach_to)
        if bp.id.startswith("controller"):
            spawned.append(a.id)
            events.append(("spawn", a.id))
        return a

    monkeypatch.setattr(type(world), "spawn_actor", spy)
    _flaky_spawn(monkeypatch, world)
    col.refresh_walkers(np.random.default_rng(0), (8, 45), 60.0, 50)
    assert len(spawned) == 2
    for kind in ("start", "go"):
        for cid in spawned:
            i = events.index(("spawn", cid))
            j = next(k for k, e in enumerate(events) if e == (kind, cid))
            assert ("tick", None) in [(e[0], None) for e in events[i:j]]


def test_destroy_actors_skips_dead_controllers(fake_carla):
    world = fake_carla.last_world
    c = world.spawn_actor(fake_carla.ActorBlueprint("controller.ai.walker"), fake_carla.Transform())
    c.running = True
    c.destroyed = True  # CARLA already destroyed it
    live = world.spawn_actor(fake_carla.ActorBlueprint("controller.ai.walker"), fake_carla.Transform())
    live.running = True
    destroy_actors(fake_carla.Client(), [c, live])
    assert c.running and not live.running  # no stop() on the dead one


def _wall(monkeypatch, world, fake_carla, x):
    """A wall at world x: any ray ending beyond it is blocked."""
    monkeypatch.setattr(type(world), "cast_ray", lambda self, a, b: [object()] if max(a.x, b.x) > x else [])


def test_refresh_respawns_occluded_walker_onto_visible_point(fake_carla, monkeypatch):
    col, world, _ = _rig(fake_carla, monkeypatch, n=2)  # two far walkers; candidates are all at x=20
    bp = fake_carla.ActorBlueprint
    hidden = world.spawn_actor(
        bp("walker.pedestrian.0001"), fake_carla.Transform(fake_carla.Location(30.0, 0, 0))
    )
    seen = world.spawn_actor(
        bp("walker.pedestrian.0001"), fake_carla.Transform(fake_carla.Location(10.0, 0, 0))
    )
    for w in (hidden, seen):
        c = world.spawn_actor(bp("controller.ai.walker"), fake_carla.Transform(), attach_to=w)
        c.running = True
        col.session.actors += [w, c]
        col.walker_pairs.append((w, c))
    _wall(monkeypatch, world, fake_carla, 25.0)  # x=30 is behind the wall, x=20 and x=10 are in front
    col.refresh_walkers(np.random.default_rng(0), (8, 45), 60.0, 50)
    ws = [w for w, _ in col.walker_pairs]
    assert hidden.destroyed and seen in ws and not seen.destroyed  # hidden one replaced, visible one kept
    assert all(w.transform.location.x < 25 for w in ws if w is not seen)  # new ones land in front of the wall


def test_refresh_never_places_walker_without_line_of_sight(fake_carla, monkeypatch):
    col, world, _ = _rig(fake_carla, monkeypatch)
    old = list(col.walker_pairs)
    _wall(monkeypatch, world, fake_carla, 5.0)  # every ring candidate (x=20) is hidden
    short = col.refresh_walkers(np.random.default_rng(0), (8, 45), 60.0, 50)
    assert short == 4 and col.walker_pairs == old
