# Author: David Li, SISHK

"""Depth adapters."""

from .depth_anything import DepthAnything, UnavailableDepth, create_depth_estimator

__all__ = ["DepthAnything", "UnavailableDepth", "create_depth_estimator"]
