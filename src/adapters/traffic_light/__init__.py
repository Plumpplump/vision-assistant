# Author: David Li, SISHK

"""Traffic-light adapters."""

from .autoware import (
    PedestrianTrafficLight,
    UnavailableTrafficLight,
    create_traffic_light_classifier,
)

__all__ = [
    "PedestrianTrafficLight",
    "UnavailableTrafficLight",
    "create_traffic_light_classifier",
]
