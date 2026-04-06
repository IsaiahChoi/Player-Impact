"""Feature engineering subpackage: player aggregates, lineup construction, fatigue proxies."""

from .player_features import build_player_game_features
from .lineup_features import build_lineup_features
from .fatigue_proxy import build_fatigue_features

__all__ = [
    "build_player_game_features",
    "build_lineup_features",
    "build_fatigue_features",
]
