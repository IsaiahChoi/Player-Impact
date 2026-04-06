"""Data ingestion subpackage: NFL play-by-play, rosters, and market lines."""

from .nfl_pbp import load_pbp
from .nfl_roster import load_rosters, load_participation
from .market_data import MarketDataLoader

__all__ = ["load_pbp", "load_rosters", "load_participation", "MarketDataLoader"]
