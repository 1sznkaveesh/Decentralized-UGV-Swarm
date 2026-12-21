"""Configuration for the grid swarm."""

from __future__ import annotations

from dataclasses import dataclass, field

from .energy import EnergyModel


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
class DeliveryConfig:
    settle_ticks: int = 3            # claims must be stable this long (and a full round of turns) to start
    claim_heartbeat_ticks: int = 5   # re-broadcast claims at least this often (repairs lost messages)
    wait_patience_ticks: int = 4     # wait for a blocking bot before routing around it
    max_bidding_ticks: int = 40      # stop trading after this even if claims are still changing
    missing_after_frames: int = 3    # frames in a row without seeing the box in front before it is "missing"
    wait_timeout_ticks: int = 80     # safety net: after waiting this long, do any job I can start
    pose_stale_ticks: int = 3        # ignore other bots' poses older than this
    min_trade_gain: float = 0.5      # a take-over must lower the team's energy by more than this


@dataclass
class SimConfig:
    cell_size_m: float = 0.1
    camera: CameraConfig = field(default_factory=CameraConfig)
    comms: CommsConfig = field(default_factory=CommsConfig)
    bot: BotConfig = field(default_factory=BotConfig)
    delivery: DeliveryConfig = field(default_factory=DeliveryConfig)
    energy: EnergyModel = field(default_factory=EnergyModel)
    seed: int = 0
