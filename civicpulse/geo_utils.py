"""Geographic coordinate validation and honest spatial summary helpers.

Never fabricates coordinates for text-only location strings.
"""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd


def validate_coordinates(
    latitude: Optional[float], longitude: Optional[float]
) -> Tuple[bool, str]:
    """Validate optional GPS coordinates when supplied by a user."""
    if latitude is None and longitude is None:
        return True, ""
    if latitude is None or longitude is None:
        return False, "Please provide both latitude and longitude, or leave both empty."
    if not (-90.0 <= float(latitude) <= 90.0):
        return False, "Latitude must be between -90 and 90."
    if not (-180.0 <= float(longitude) <= 180.0):
        return False, "Longitude must be between -180 and 180."
    # Reject default (0.0, 0.0) sentinel if clearly unintended
    if float(latitude) == 0.0 and float(longitude) == 0.0:
        return False, "Coordinates (0, 0) appear to be unset; leave blank if unknown."
    return True, ""


def split_geo_availability(reports_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Separate reports with valid coordinates from text-only location records."""
    if reports_df is None or reports_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = reports_df.copy()
    lat = pd.to_numeric(df.get("latitude"), errors="coerce")
    lon = pd.to_numeric(df.get("longitude"), errors="coerce")
    valid_mask = (
        lat.notna()
        & lon.notna()
        & lat.between(-90.0, 90.0)
        & lon.between(-180.0, 180.0)
        & ~((lat == 0.0) & (lon == 0.0))
    )
    geo_df = df[valid_mask].copy()
    geo_df["latitude"] = lat[valid_mask]
    geo_df["longitude"] = lon[valid_mask]
    text_only_df = df[~valid_mask].copy()
    return geo_df, text_only_df
