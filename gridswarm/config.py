"""Configuration for the grid swarm."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CameraConfig:
    """Depth camera model. Ranges in metres, angles in degrees."""

    fov_deg: float = 100.0          # >90 so four headings cover a full circle
    max_range_m: float = 2.5
    n_rays: int = 31                 # depth "columns" used for free-space mapping
    range_sigma_m: float = 0.01      # constant part of range noise
    range_sigma_quad: float = 0.004  # stereo-like error growth: sigma += k * r^2
    bearing_sigma_deg: float = 1.0
    miss_prob: float = 0.0           # chance a visible object is not detected


@dataclass
class CommsConfig:
    latency_ticks: int = 1
    drop_prob: float = 0.0


@dataclass
class BotConfig:
    agree_tolerance_cells: int = 1   # two reports within this many cells agree
    offer_window_ticks: int = 2      # how long to collect verification offers
    verify_timeout_ticks: int = 15   # give up on an assigned verifier after this
    wait_patience_ticks: int = 4     # wait for a blocking bot before replanning
    pose_stale_ticks: int = 3        # ignore other bots' poses older than this
    initial_scan: bool = True        # rotate a full turn when goal is unknown
    explore_when_idle: bool = False  # bots without a goal explore instead of waiting


@dataclass
class SimConfig:
    cell_size_m: float = 0.1
    camera: CameraConfig = field(default_factory=CameraConfig)
    comms: CommsConfig = field(default_factory=CommsConfig)
    bot: BotConfig = field(default_factory=BotConfig)
    seed: int = 0
