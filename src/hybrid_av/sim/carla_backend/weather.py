"""Stratified per-episode weather for dataset regeneration (X5 A10). Pure: returns `carla.WeatherParameters` field dicts."""

import random


def weather_schedule(n_episodes: int, seed: int, cfg: dict) -> list[dict]:
    """Night every `night_every`-th episode, rain every `rain_every`-th from `rain_offset`, fog every `fog_every`-th
    from `fog_offset` (the strata may overlap); the values inside each stratum are drawn from `seed`."""
    rng = random.Random(seed)
    out = []
    for i in range(n_episodes):
        night = i % cfg["night_every"] == 0
        rain = i % cfg["rain_every"] == cfg["rain_offset"]
        fog = i % cfg["fog_every"] == cfg["fog_offset"]
        precip = rng.uniform(*cfg["rain_precipitation"]) if rain else 0.0
        out.append({
            "sun_altitude_angle": rng.uniform(*cfg["night_sun" if night else "day_sun"]),
            "precipitation": precip,
            "precipitation_deposits": precip,
            "cloudiness": 80.0 if rain else 20.0,
            "fog_density": rng.uniform(*cfg["fog_density"]) if fog else 0.0,
            "fog_distance": cfg["fog_distance"],
        })  # fmt: skip
    return out
