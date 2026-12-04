"""Canonical civic problem taxonomy, risk weights, and human-readable explanations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


FALLBACK_CATEGORY = "Other / Unclassified"


@dataclass(frozen=True)
class CategoryMetadata:
    name: str
    short_label: str
    base_risk: int
    safety_critical: bool
    department: str
    summary: str
    color: str


TAXONOMY: Dict[str, CategoryMetadata] = {
    "Road / Pothole": CategoryMetadata(
        name="Road / Pothole",
        short_label="Roads & Potholes",
        base_risk=34,
        safety_critical=False,
        department="Roads & Highways",
        summary="Road surface craters, damaged asphalt, or sunken pavement affecting vehicles and riders.",
        color="#2563EB",
    ),
    "Streetlight": CategoryMetadata(
        name="Streetlight",
        short_label="Streetlights",
        base_risk=30,
        safety_critical=False,
        department="Public Lighting",
        summary="Broken, flickering, or non-functional street lamps reducing nighttime visibility.",
        color="#D97706",
    ),
    "Garbage / Waste": CategoryMetadata(
        name="Garbage / Waste",
        short_label="Garbage & Waste",
        base_risk=28,
        safety_critical=False,
        department="Solid Waste Management",
        summary="Overflowing municipal bins, missed waste collection, or household trash buildup.",
        color="#65A30D",
    ),
    "Waterlogging / Drainage": CategoryMetadata(
        name="Waterlogging / Drainage",
        short_label="Waterlogging & Drains",
        base_risk=38,
        safety_critical=True,
        department="Stormwater & Drainage",
        summary="Standing rainwater, choked storm drains, or flooded street stretches.",
        color="#0284C7",
    ),
    "Water Supply": CategoryMetadata(
        name="Water Supply",
        short_label="Water Supply",
        base_risk=35,
        safety_critical=False,
        department="Water Works",
        summary="Water shortages, low tap pressure, irregular supply, or contaminated drinking water.",
        color="#0891B2",
    ),
    "Traffic": CategoryMetadata(
        name="Traffic",
        short_label="Traffic & Signals",
        base_risk=32,
        safety_critical=False,
        department="Traffic Management",
        summary="Severe congestion, faulty traffic signals, or lane blockages slowing movement.",
        color="#EA580C",
    ),
    "Public Safety": CategoryMetadata(
        name="Public Safety",
        short_label="Public Safety",
        base_risk=44,
        safety_critical=True,
        department="Safety & Enforcement",
        summary="Security hazards, suspicious activity, harassment, or unsafe public environments.",
        color="#DC2626",
    ),
    "Air Pollution": CategoryMetadata(
        name="Air Pollution",
        short_label="Air Pollution",
        base_risk=36,
        safety_critical=True,
        department="Environment Control",
        summary="Open waste burning, toxic fumes, industrial smoke, or hazardous dust clouds.",
        color="#64748B",
    ),
    "Noise Pollution": CategoryMetadata(
        name="Noise Pollution",
        short_label="Noise Pollution",
        base_risk=26,
        safety_critical=False,
        department="Environment Control",
        summary="Excessive loudspeakers, late-night construction noise, or deafening machinery/honking.",
        color="#7C3AED",
    ),
    "Sewage Problems": CategoryMetadata(
        name="Sewage Problems",
        short_label="Sewage & Manholes",
        base_risk=40,
        safety_critical=True,
        department="Sewerage & Sanitation",
        summary="Overflowing sewer manholes, burst sewer lines, or raw wastewater leakage.",
        color="#92400E",
    ),
    "Electricity Problems": CategoryMetadata(
        name="Electricity Problems",
        short_label="Electricity & Power",
        base_risk=42,
        safety_critical=True,
        department="Power Distribution",
        summary="Power outages, voltage surges, sparking transformers, or snapped/sagging electric wires.",
        color="#EAB308",
    ),
    "Public Infrastructure Damage": CategoryMetadata(
        name="Public Infrastructure Damage",
        short_label="Public Infrastructure",
        base_risk=36,
        safety_critical=False,
        department="Civic Engineering",
        summary="Damaged bus shelters, broken bridge guardrails, cracked walls, or unsafe civic structures.",
        color="#475569",
    ),
    "Public Transport": CategoryMetadata(
        name="Public Transport",
        short_label="Public Transport",
        base_risk=24,
        safety_critical=False,
        department="Transit Operations",
        summary="Cancelled buses, long wait times, overcrowding, or malfunctioning transit facilities.",
        color="#0D9488",
    ),
    "Stray Animals": CategoryMetadata(
        name="Stray Animals",
        short_label="Stray Animals",
        base_risk=33,
        safety_critical=False,
        department="Animal Control",
        summary="Aggressive stray dogs, cattle obstructing roads, or injured/wandering animals.",
        color="#B45309",
    ),
    "Public Sanitation": CategoryMetadata(
        name="Public Sanitation",
        short_label="Public Sanitation",
        base_risk=31,
        safety_critical=False,
        department="Civic Hygiene",
        summary="Dirty public toilets, unkept sweeping routes, or unsanitary civic spaces.",
        color="#059669",
    ),
    "Illegal Dumping": CategoryMetadata(
        name="Illegal Dumping",
        short_label="Illegal Dumping",
        base_risk=34,
        safety_critical=False,
        department="Waste Enforcement",
        summary="Unauthorized dumping of demolition rubble, industrial waste, or e-waste on open land.",
        color="#4F46E5",
    ),
    "Park and Green Space Maintenance": CategoryMetadata(
        name="Park and Green Space Maintenance",
        short_label="Parks & Green Spaces",
        base_risk=22,
        safety_critical=False,
        department="Horticulture & Parks",
        summary="Overgrown parks, fallen trees, broken playground gear, or dried public greenery.",
        color="#16A34A",
    ),
    "Footpath / Pedestrian Issues": CategoryMetadata(
        name="Footpath / Pedestrian Issues",
        short_label="Footpaths & Walkways",
        base_risk=32,
        safety_critical=False,
        department="Pedestrian Mobility",
        summary="Broken sidewalks, encroached walkways, or missing crosswalks and pedestrian ramps.",
        color="#0369A1",
    ),
    "Construction Hazards": CategoryMetadata(
        name="Construction Hazards",
        short_label="Construction Hazards",
        base_risk=43,
        safety_critical=True,
        department="Building & Safety",
        summary="Unbarricaded excavation pits, falling debris, or dangerous construction encroachments.",
        color="#B91C1C",
    ),
    FALLBACK_CATEGORY: CategoryMetadata(
        name=FALLBACK_CATEGORY,
        short_label="Other / Unclassified",
        base_risk=25,
        safety_critical=False,
        department="Manual Triage",
        summary="Unfamiliar, multi-domain, or non-standard description flagged for human review.",
        color="#6B7280",
    ),
}

TRAINED_CATEGORIES: List[str] = [k for k in TAXONOMY if k != FALLBACK_CATEGORY]
ALL_CATEGORIES: List[str] = list(TAXONOMY.keys())


def get_category_metadata(category: str) -> CategoryMetadata:
    return TAXONOMY.get(category, TAXONOMY[FALLBACK_CATEGORY])
