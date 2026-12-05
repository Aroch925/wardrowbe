import asyncio
import hashlib
import json
import logging
import re
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from itertools import product
from math import prod
from statistics import median
from typing import NamedTuple
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.item import ClothingItem, ItemStatus
from app.models.learning import ItemPairScore, UserLearningProfile
from app.models.outfit import (
    FamilyOutfitRating,
    Outfit,
    OutfitItem,
    OutfitSource,
    OutfitStatus,
    TimeOfDay,
    UserFeedback,
)
from app.models.preference import UserPreference
from app.models.user import User
from app.services.ai_service import (
    AIEndpointConfig,
    AIResponseTruncatedError,
    AIService,
    require_internal_ai,
)
from app.services.item_scorer import (
    SENSITIVITY_SHIFT,
    _fit_factors,
    _preference_score,
    _recency_score,
    _resolve_temp_thresholds,
    _season_score,
    _usage_score,
    _weather_score,
    get_season,
    rain_likely,
    rank_by_fit,
    score_items,
    scoring_temp_range,
    stays_above_hot_threshold,
    temperature_band,
)
from app.services.suggestion_cache import pop_suggestion, push_suggestions
from app.services.weather_service import (
    GeocodingServiceError,
    WeatherData,
    WeatherService,
    WeatherServiceError,
)
from app.utils.clothing import (
    can_complete_outfit,
    canonical_item_order,
    covered_regions,
    deduplicate_by_body_slot,
    fill_missing_regions,
    has_wearable_piece,
    missing_regions,
    remove_legwear,
)
from app.utils.errors import Coded, CodedValueError
from app.utils.garment_vocabulary import FITS, ITEM_ROLE, WORN_ALONE_TYPES, render_outfit_prompt
from app.utils.preference_defaults import (
    DEFAULT_LAYERING_PREFERENCE,
    DEFAULT_PREFER_UNDERUSED_ITEMS,
    DEFAULT_TEMPERATURE_SENSITIVITY,
)
from app.utils.prompts import PAIRS_WELL_WITH, load_prompt, picked_item_ids
from app.utils.scales import DEFAULT_AVOID_REPEAT_DAYS, DEFAULT_COLD_THRESHOLD
from app.utils.timezone import get_user_now, get_user_today

logger = logging.getLogger(__name__)

# How far the temperature may drift before a cached option, picked by the AI for the old
# reading, is regenerated rather than served.
CACHED_SUGGESTION_TEMP_TOLERANCE = 3.0
INCOMPLETE_OUTFIT_ERROR = "AI suggested an outfit that cannot be completed from your wardrobe"

SINGLE_OUTFIT_FORMAT = (
    "Respond with valid JSON:\n"
    '{{"items": [item numbers], "headline": "Short catchy outfit title (max 5 words)", '
    '"highlights": ["One short sentence each — vary your reasoning across color, texture, '
    'proportion, occasion, weather, or time of day"], '
    '"styling_tip": "One specific, actionable styling detail — do not suggest rolling up '
    'sleeves every time, vary your advice"}}'
)


def get_time_of_day(user: User) -> TimeOfDay:
    hour = get_user_now(user).hour
    if 6 <= hour < 12:
        return TimeOfDay.morning
    elif 12 <= hour < 17:
        return TimeOfDay.afternoon
    elif 17 <= hour < 21:
        return TimeOfDay.evening
    else:
        return TimeOfDay.night


def format_temp_range_text(weather: WeatherData) -> str:
    temp_range = scoring_temp_range(weather)
    if temp_range is None:
        return ""
    low, high = temp_range
    return (
        f"- Temperature ahead ranges from {low:.1f}°C to {high:.1f}°C, a large swing, "
        "favour adaptable layers that work at both ends."
    )


def suggestion_context(
    weather: WeatherData,
    time_of_day: TimeOfDay,
    preferences: UserPreference | None,
    body_measurements: dict | None,
) -> dict:
    return {
        "temps": [weather.temperature, weather.feels_like, *(scoring_temp_range(weather) or ())],
        "condition": weather.condition,
        "rain_likely": rain_likely(weather),
        "time_of_day": str(time_of_day),
        "preferences": str(preferences.updated_at) if preferences else None,
        # A digest, so that personal measurements are not copied into Redis.
        "body_measurements": hashlib.sha256(
            json.dumps(body_measurements, sort_keys=True).encode()
        ).hexdigest(),
    }


def cached_suggestion_fits(
    cached: dict | None, current: dict, preferences: UserPreference | None
) -> bool:
    if not cached:
        return False
    if any(
        key not in cached or cached[key] != value
        for key, value in current.items()
        if key != "temps"
    ):
        return False
    then, now = cached.get("temps") or [], current["temps"]
    return len(then) == len(now) and all(
        abs(a - b) <= CACHED_SUGGESTION_TEMP_TOLERANCE
        and temperature_band(a, preferences) == temperature_band(b, preferences)
        for a, b in zip(then, now, strict=True)
    )


def resolve_outfit_items(
    outfit_data: dict,
    number_map: dict[int, UUID],
    item_type_map: dict[UUID, str],
    mandatory_item_ids: set[UUID] | None,
    drop_legwear: bool,
) -> list[UUID]:
    valid_ids = picked_item_ids(outfit_data.get("items"), number_map)

    numbered = set(number_map.values())
    for mid in mandatory_item_ids or ():
        if mid in numbered and mid not in valid_ids:
            logger.info(f"Adding missing mandatory item {mid} to outfit")
            valid_ids.insert(0, mid)

    valid_ids = deduplicate_by_body_slot(
        valid_ids, item_type_map, mandatory_item_ids=mandatory_item_ids
    )
    # Prompt wording alone does not keep small models from adding tights on a hot
    # day; tights the user asked for stay.
    if drop_legwear:
        valid_ids = remove_legwear(valid_ids, item_type_map, mandatory_item_ids or set())
    return valid_ids


def fill_best_partial(
    partials: list[tuple[dict, list[UUID]]],
    ranked_ids: list[UUID],
    item_type_map: dict[UUID, str],
) -> tuple[dict, list[UUID]] | None:
    filled = [
        (outfit_data, item_ids, fill_missing_regions(item_ids, ranked_ids, item_type_map))
        for outfit_data, item_ids in partials
    ]
    completed = [f for f in filled if not missing_regions(f[2], item_type_map)]
    if not completed:
        return None
    # Prefer the option the fill changes least, because the AI's own picks are better
    # matched than anything added here.
    outfit_data, picked, item_ids = min(completed, key=lambda f: len(f[2]) - len(f[1]))
    # The headline and styling tip were written for the AI's picks alone, so the saved
    # response says which pieces it never chose.
    outfit_data["_filled_item_ids"] = [str(iid) for iid in item_ids if iid not in picked]
    return outfit_data, item_ids


@dataclass
class RecommendationContext:
    user: User
    preferences: UserPreference | None
    weather: WeatherData
    occasion: str
    exclude_items: list[UUID]
    include_items: list[UUID]


RECOMMENDATION_PROMPT = render_outfit_prompt(load_prompt("recommendation"))


class RecommendationService:
    def __init__(self, db: AsyncSession):
        self.db = db
        self.weather_service = WeatherService()

    async def get_candidate_items(
        self,
        user: User,
        weather: WeatherData,
        occasion: str,
        preferences: UserPreference | None,
        exclude_items: list[UUID],
        *,
        exclusions: "CandidateExclusions | None" = None,
    ) -> list[ClothingItem]:
        query = select(ClothingItem).where(
            and_(
                ClothingItem.user_id == user.id,
                ClothingItem.status == ItemStatus.ready,
                ClothingItem.is_archived.is_(False),
            )
        ).execution_options(populate_existing=True)

        result = await self.db.execute(query)
        items = list(result.scalars().all())

        if exclusions is not None:
            unavailable = await self.db.execute(
                select(ClothingItem.type, func.count())
                .where(
                    ClothingItem.user_id == user.id,
                    or_(
                        ClothingItem.status.is_distinct_from(ItemStatus.ready),
                        ClothingItem.is_archived.is_not(False),
                    ),
                )
                .group_by(ClothingItem.type)
            )
            for item_type, count in unavailable:
                exclusions.add("unavailable", item_type, count)
            requested_exclusions = set(exclude_items)
            preference_exclusions = set(preferences.excluded_item_ids or []) if preferences else set()
            for item in items:
                if item.needs_wash:
                    exclusions.add("needs_wash", item.type)
                elif not item.type or item.type == "unknown":
                    exclusions.add("classification", item.type)
                elif item.id in requested_exclusions:
                    exclusions.add("request_or_rejection", item.type)
                elif item.id in preference_exclusions:
                    exclusions.add("preference_exclusion", item.type)

        if not items:
            return []

        items = [i for i in items if not i.needs_wash]
        items = [i for i in items if i.type and i.type != "unknown"]

        if exclude_items:
            exclude_set = set(exclude_items)
            items = [i for i in items if i.id not in exclude_set]

        if preferences and preferences.excluded_item_ids:
            excluded = set(preferences.excluded_item_ids)
            items = [i for i in items if i.id not in excluded]

        return items

    async def _get_recently_worn_dates(self, user: User) -> dict[UUID, date]:
        result = await self.db.execute(
            select(ClothingItem.id, ClothingItem.last_worn_at).where(
                and_(
                    ClothingItem.user_id == user.id,
                    ClothingItem.last_worn_at.is_not(None),
                )
            )
        )
        return {row[0]: row[1] for row in result.all()}

    async def _get_today_rejected_item_ids(self, user: User, occasion: str) -> set[UUID]:
        user_today = get_user_today(user)
        result = await self.db.execute(
            select(OutfitItem.item_id)
            .join(Outfit, OutfitItem.outfit_id == Outfit.id)
            .where(
                and_(
                    Outfit.user_id == user.id,
                    Outfit.status == OutfitStatus.rejected,
                    Outfit.scheduled_for == user_today,
                    Outfit.occasion == occasion,
                )
            )
            .distinct()
        )
        return set(result.scalars().all())

    async def _get_recently_worn_outfit_combinations(
        self, user: User, days: int = 7
    ) -> set[frozenset[UUID]]:
        if days <= 0:
            return set()

        user_today = get_user_today(user)
        cutoff_date = user_today - timedelta(days=days)

        query = (
            select(Outfit)
            .join(UserFeedback, Outfit.id == UserFeedback.outfit_id)
            .where(
                and_(
                    Outfit.user_id == user.id,
                    UserFeedback.worn_at >= cutoff_date,
                )
            )
            .options(selectinload(Outfit.items))
        )

        result = await self.db.execute(query)
        worn_outfits = list(result.scalars().all())

        combinations = set()
        for outfit in worn_outfits:
            item_ids = frozenset(outfit_item.item_id for outfit_item in outfit.items)
            if len(item_ids) >= 2:
                combinations.add(item_ids)

        logger.info(f"Found {len(combinations)} worn outfit combinations in last {days} days")
        return combinations

    async def _get_recently_suggested_outfit_combinations(
        self, user: User, hours: int = 12
    ) -> set[frozenset[UUID]]:
        if hours <= 0:
            return set()

        cutoff_time = datetime.now(UTC) - timedelta(hours=hours)

        query = (
            select(Outfit)
            .where(
                and_(
                    Outfit.user_id == user.id,
                    Outfit.created_at >= cutoff_time,
                )
            )
            .order_by(Outfit.created_at.desc())
            .limit(10)
            .options(selectinload(Outfit.items))
        )

        result = await self.db.execute(query)
        recent_outfits = list(result.scalars().all())

        combinations = set()
        for outfit in recent_outfits:
            item_ids = frozenset(outfit_item.item_id for outfit_item in outfit.items)
            if len(item_ids) >= 2:
                combinations.add(item_ids)

        return combinations

    async def _get_structured_history(self, user: User, profile: "OccasionProfile") -> "RotationHistory":
        # Limit suggestion records before joining garments. A generated, viewed or
        # rejected record is exposure history regardless of whether it was worn.
        occasions = _related_structured_occasions(profile.name)
        recent = (
            select(Outfit.id, Outfit.created_at)
            .where(
                Outfit.user_id == user.id,
                Outfit.occasion.in_(occasions),
                Outfit.source.in_((OutfitSource.on_demand, OutfitSource.scheduled, OutfitSource.external)),
                Outfit.created_at >= datetime.now(UTC) - timedelta(hours=_ROTATION_HISTORY_HOURS),
            )
            .order_by(Outfit.created_at.desc(), Outfit.id.desc())
            .limit(_ROTATION_HISTORY_LIMIT)
            .subquery()
        )
        rows = (await self.db.execute(
            select(
                recent.c.id, OutfitItem.item_id, ClothingItem.type, OutfitItem.layer_type,
                ClothingItem.subtype, ClothingItem.material, ClothingItem.ai_description,
            )
            .join(OutfitItem, OutfitItem.outfit_id == recent.c.id)
            .join(ClothingItem, ClothingItem.id == OutfitItem.item_id)
            .order_by(recent.c.created_at.desc(), recent.c.id.desc())
        )).all()
        if not rows:
            return RotationHistory(Counter(), set(), b"")

        indoor: dict[UUID, set[UUID]] = {}
        cores: dict[UUID, set[UUID]] = {}
        base_tops: dict[UUID, set[UUID]] = {}
        covered_tops: dict[UUID, UUID] = {}
        for outfit_id, item_id, item_type, assigned_layer, subtype, material, caption in rows:
            role = _history_indoor_role(item_type, assigned_layer)
            if role:
                indoor.setdefault(outfit_id, set()).add(item_id)
                if role != "midlayer":
                    cores.setdefault(outfit_id, set()).add(item_id)
                if role == "top":
                    base_tops.setdefault(outfit_id, set()).add(item_id)
                elif (role == "bottom" and item_type == "suit") or (
                    role == "midlayer" and (
                        item_type == "blazer"
                        or _midlayer_style(item_type, subtype, material, caption) in _CLOSED_LAYER_KINDS
                    )
                ):
                    covered_tops[outfit_id] = item_id
        for outfit_id, layer_id in covered_tops.items():
            core = cores.setdefault(outfit_id, set())
            core.difference_update(base_tops.get(outfit_id, ()))
            core.add(layer_id)
        return RotationHistory(
            Counter(row.item_id for row in rows),
            {frozenset(ids) for ids in indoor.values() if len(ids) >= 2},
            rows[0][0].bytes,
            {frozenset(ids) for ids in cores.values() if len(ids) >= 2},
        )

    def _format_items_for_prompt(
        self,
        scored_items: list,
        good_pairs: dict[UUID, list[UUID]],
        user_today: date,
    ) -> tuple[str, dict[int, UUID]]:
        lines = []
        number_map: dict[int, UUID] = {}

        items_with_numbers: list[tuple[int, ClothingItem]] = []
        for i, si in enumerate(scored_items, 1):
            item = si.item if hasattr(si, "item") else si
            number_map[i] = item.id
            items_with_numbers.append((i, item))

        id_to_number = {item.id: num for num, item in items_with_numbers}

        for num, item in items_with_numbers:
            parts = []

            item_type = item.type or "item"
            if item.subtype:
                parts.append(f"{item.subtype} ({item_type})")
            else:
                parts.append(item_type)

            if item.colors and len(item.colors) > 1:
                parts.append(f"colors: {', '.join(item.colors)}")
            elif item.primary_color:
                parts.append(item.primary_color)

            if item.pattern and item.pattern != "solid":
                parts.append(item.pattern)

            item_size = getattr(item, "size", None)
            if item_size:
                parts.append(f"size {item_size}")

            if item.material:
                parts.append(item.material)

            if item.formality:
                parts.append(item.formality)

            if item.style:
                parts.append(f"style: {', '.join(item.style)}")

            if item.season:
                parts.append(f"season: {', '.join(item.season)}")

            fit = item.tags.get("fit") if item.tags else None
            if fit:
                parts.append(f"{fit} fit")

            if item.name:
                parts.insert(0, f'"{item.name}"')

            # Recency annotation
            if item.last_worn_at:
                days_ago = (user_today - item.last_worn_at).days
                if 0 <= days_ago <= 14:
                    parts.append(f"worn {days_ago} days ago")
            else:
                parts.append("never worn")

            # Pair annotation
            partners = good_pairs.get(item.id, [])
            if partners:
                pair_nums = sorted([id_to_number[p] for p in partners if p in id_to_number])[:3]
                if pair_nums:
                    refs = ", ".join(f"[{n}]" for n in pair_nums)
                    parts.append(f"{PAIRS_WELL_WITH} {refs}")

            line = f"[{num}] {' | '.join(parts)}"
            lines.append(line)

        return "\n".join(lines), number_map

    def _format_mandatory_items_section(
        self,
        mandatory_item_ids: list[UUID] | None,
        id_to_number: dict[int, UUID],
    ) -> str:
        if not mandatory_item_ids:
            return ""

        uuid_to_number = {v: k for k, v in id_to_number.items()}
        mandatory_numbers = []
        for item_id in mandatory_item_ids:
            if item_id in uuid_to_number:
                mandatory_numbers.append(uuid_to_number[item_id])

        if not mandatory_numbers:
            return ""

        mandatory_numbers_sorted = sorted(mandatory_numbers)
        mandatory_refs = ", ".join(f"[{n}]" for n in mandatory_numbers_sorted)
        return (
            f"MANDATORY ITEMS (MUST include in every outfit):\n"
            f"The following items are already selected and MUST appear in all outfit suggestions: {mandatory_refs}\n\n"
            f"Complete each outfit with complementary pieces from the available items above. "
            f"Every generated outfit option MUST include all mandatory items listed above ({mandatory_refs})."
        )

    def _format_preferences_for_prompt(
        self,
        preferences: UserPreference | None,
        learned_prefs: dict | None = None,
        worn_combinations: set[frozenset[UUID]] | None = None,
        number_map: dict[int, UUID] | None = None,
        occasion: str | None = None,
        body_measurements: dict | None = None,
    ) -> str:
        lines = []

        if body_measurements:
            m = body_measurements
            body_parts = []
            if m.get("height"):
                body_parts.append(f"height {m['height']}cm")
            if m.get("weight"):
                body_parts.append(f"weight {m['weight']}kg")
            if m.get("chest"):
                body_parts.append(f"chest {m['chest']}cm")
            if m.get("waist"):
                body_parts.append(f"waist {m['waist']}cm")
            if m.get("hips"):
                body_parts.append(f"hips {m['hips']}cm")
            if m.get("inseam"):
                body_parts.append(f"inseam {m['inseam']}cm")
            if m.get("shirt_size"):
                body_parts.append(f"shirt size {m['shirt_size']}")
            if m.get("pants_size"):
                body_parts.append(f"pants size {m['pants_size']}")
            if m.get("dress_size"):
                body_parts.append(f"dress size {m['dress_size']}")
            if m.get("shoe_size"):
                body_parts.append(f"shoe size {m['shoe_size']}")
            if body_parts:
                lines.append(f"- Body: {', '.join(body_parts)}")

        if preferences:
            if preferences.color_favorites:
                lines.append(f"- Favorite colors: {', '.join(preferences.color_favorites)}")
            if preferences.color_avoid:
                lines.append(f"- Colors to avoid: {', '.join(preferences.color_avoid)}")
            if preferences.style_profile:
                profile = preferences.style_profile
                strong = sorted(
                    [(k, v) for k, v in profile.items() if isinstance(v, (int, float)) and v > 60],
                    key=lambda x: x[1],
                    reverse=True,
                )
                weak = [k for k, v in profile.items() if isinstance(v, (int, float)) and v < 30]
                if strong:
                    desc = ", ".join(f"{k} ({v}%)" for k, v in strong)
                    lines.append(f"- Preferred styles: {desc}")
                if weak:
                    lines.append(f"- Less preferred styles: {', '.join(weak)}")
            if preferences.variety_level:
                lines.append(f"- Variety preference: {preferences.variety_level}")
            if (
                preferences.layering_preference
                and preferences.layering_preference != DEFAULT_LAYERING_PREFERENCE
            ):
                lines.append(f"- Layering preference: {preferences.layering_preference}")
            if (
                preferences.temperature_sensitivity
                and preferences.temperature_sensitivity != DEFAULT_TEMPERATURE_SENSITIVITY
            ):
                lines.append(
                    f"- Temperature sensitivity: {preferences.temperature_sensitivity} "
                    f"(user {'feels cold/hot easily' if preferences.temperature_sensitivity == 'high' else 'tolerates temperature extremes well'})"
                )

        if learned_prefs:
            if learned_prefs.get("learned_favorite_colors"):
                colors = learned_prefs["learned_favorite_colors"]
                lines.append(f"- Learned favorite colors (from feedback): {', '.join(colors)}")
            if learned_prefs.get("learned_avoid_colors"):
                colors = learned_prefs["learned_avoid_colors"]
                lines.append(f"- Learned colors to avoid (from feedback): {', '.join(colors)}")
            if learned_prefs.get("learned_preferred_styles"):
                styles = learned_prefs["learned_preferred_styles"]
                lines.append(f"- Learned preferred styles: {', '.join(styles)}")

            if occasion and learned_prefs.get("occasion_insights"):
                occ_data = learned_prefs["occasion_insights"].get(occasion)
                if occ_data:
                    pref_colors = occ_data.get("preferred_colors", [])
                    if pref_colors:
                        lines.append(f"- For {occasion}, user prefers: {', '.join(pref_colors)}")
                    success_rate = occ_data.get("success_rate")
                    if success_rate is not None and success_rate < 0.5:
                        lines.append(
                            f"- Low success rate for {occasion} outfits — try different approaches"
                        )

        if worn_combinations and number_map:
            uuid_to_number = {uuid: num for num, uuid in number_map.items()}
            worn_sets = []
            for combo in worn_combinations:
                numbers = sorted([uuid_to_number[uuid] for uuid in combo if uuid in uuid_to_number])
                if numbers:
                    worn_sets.append("[" + ", ".join(map(str, numbers)) + "]")
            if worn_sets:
                lines.append(
                    f"- Recently worn or suggested outfits (prefer variety, do not repeat identical combinations): {', '.join(worn_sets)}"
                )

        if lines:
            return "\nUSER PREFERENCES:\n" + "\n".join(lines)
        return ""

    async def _get_learned_preferences(self, user_id: UUID, occasion: str | None = None) -> dict:
        result = await self.db.execute(
            select(UserLearningProfile).where(UserLearningProfile.user_id == user_id)
        )
        profile = result.scalar_one_or_none()

        if not profile or not profile.last_computed_at:
            return {}

        preferences = {}

        if profile.color_scores:
            liked_colors = sorted(
                [(c, s) for c, s in profile.color_scores.items() if s > 0.2],
                key=lambda x: x[1],
                reverse=True,
            )[:5]
            disliked_colors = sorted(
                [(c, s) for c, s in profile.color_scores.items() if s < -0.2],
                key=lambda x: x[1],
            )[:3]

            if liked_colors:
                preferences["learned_favorite_colors"] = [c for c, _ in liked_colors]
            if disliked_colors:
                preferences["learned_avoid_colors"] = [c for c, _ in disliked_colors]

        if profile.style_scores:
            liked_styles = sorted(
                [(s, score) for s, score in profile.style_scores.items() if score > 0.2],
                key=lambda x: x[1],
                reverse=True,
            )[:3]
            if liked_styles:
                preferences["learned_preferred_styles"] = [s for s, _ in liked_styles]

        if occasion:
            occ_data = profile.occasion_patterns.get(occasion)
            if occ_data:
                preferences["occasion_insights"] = {occasion: occ_data}

        return preferences

    async def _get_good_item_pairs(self, user_id: UUID) -> dict[UUID, list[UUID]]:
        result = await self.db.execute(
            select(ItemPairScore)
            .where(
                and_(
                    ItemPairScore.user_id == user_id,
                    ItemPairScore.compatibility_score > 0.3,
                    ItemPairScore.times_paired >= 2,
                )
            )
            .order_by(ItemPairScore.compatibility_score.desc())
            .limit(50)
        )
        pairs = list(result.scalars().all())

        good_pairs: dict[UUID, list[UUID]] = {}
        for pair in pairs:
            if pair.item1_id not in good_pairs:
                good_pairs[pair.item1_id] = []
            good_pairs[pair.item1_id].append(pair.item2_id)

            if pair.item2_id not in good_pairs:
                good_pairs[pair.item2_id] = []
            good_pairs[pair.item2_id].append(pair.item1_id)

        return good_pairs

    def _parse_ai_response(self, content: str) -> dict:
        def strip_comments(json_str: str) -> str:
            json_str = re.sub(r"//[^\n]*", "", json_str)
            json_str = re.sub(r"/\*[\s\S]*?\*/", "", json_str)
            return json_str

        try:
            return json.loads(content.strip())
        except json.JSONDecodeError:
            pass

        try:
            return json.loads(strip_comments(content.strip()))
        except json.JSONDecodeError:
            pass

        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", content)
        if json_match:
            extracted = json_match.group(1)
            try:
                return json.loads(extracted)
            except json.JSONDecodeError:
                pass
            try:
                return json.loads(strip_comments(extracted))
            except json.JSONDecodeError:
                pass

        start_idx = content.find("{")
        if start_idx != -1:
            brace_count = 0
            for i, char in enumerate(content[start_idx:], start_idx):
                if char == "{":
                    brace_count += 1
                elif char == "}":
                    brace_count -= 1
                    if brace_count == 0:
                        json_str = content[start_idx : i + 1]
                        try:
                            return json.loads(json_str)
                        except json.JSONDecodeError:
                            pass
                        try:
                            return json.loads(strip_comments(json_str))
                        except json.JSONDecodeError:
                            break

        start_idx = content.find("[")
        if start_idx != -1:
            bracket_count = 0
            for i, char in enumerate(content[start_idx:], start_idx):
                if char == "[":
                    bracket_count += 1
                elif char == "]":
                    bracket_count -= 1
                    if bracket_count == 0:
                        json_str = content[start_idx : i + 1]
                        try:
                            result = json.loads(json_str)
                            if isinstance(result, list) and len(result) > 0:
                                if isinstance(result[0], dict):
                                    return result[0]
                                return {"items": result}
                            return result
                        except json.JSONDecodeError:
                            break

        raise ValueError(f"Could not parse AI response as JSON: {content[:200]}")

    def _parse_multi_outfit_response(self, content: str) -> list[dict]:
        parsed = self._parse_ai_response(content)

        if isinstance(parsed, dict) and "outfits" in parsed:
            outfits = parsed["outfits"]
            if isinstance(outfits, list) and outfits:
                return outfits

        if isinstance(parsed, list) and parsed:
            return parsed

        if isinstance(parsed, dict) and "items" in parsed:
            return [parsed]

        return [parsed]

    async def _save_outfit(
        self,
        outfit_data: dict,
        item_ids: list[UUID],
        item_type_map: dict[UUID, str],
        user: User,
        weather: WeatherData,
        occasion: str,
        source: OutfitSource,
        scheduled_date: date | None = None,
    ) -> Outfit:
        valid_ids = canonical_item_order(item_ids, item_type_map)
        reasoning = outfit_data.get("headline") or outfit_data.get("reasoning")
        style_notes = outfit_data.get("styling_tip") or outfit_data.get("style_notes")

        outfit = Outfit(
            user_id=user.id,
            occasion=occasion,
            weather_data=weather.to_dict(),
            scheduled_for=scheduled_date or get_user_today(user),
            reasoning=reasoning,
            style_notes=style_notes,
            ai_raw_response=outfit_data,
            source=source,
            status=OutfitStatus.pending,
        )

        self.db.add(outfit)
        await self.db.flush()

        layers = outfit_data.get("layers", {})
        for position, item_id in enumerate(valid_ids):
            layer_type = None
            for layer_name, layer_id in layers.items():
                if layer_id == str(item_id):
                    layer_type = layer_name
                    break

            outfit_item = OutfitItem(
                outfit_id=outfit.id,
                item_id=item_id,
                position=position,
                layer_type=layer_type,
            )
            self.db.add(outfit_item)

        await self.db.commit()
        await self.db.refresh(outfit)

        result = await self.db.execute(
            select(Outfit)
            .where(Outfit.id == outfit.id)
            .options(
                selectinload(Outfit.items).selectinload(OutfitItem.item),
                selectinload(Outfit.feedback),
                selectinload(Outfit.family_ratings).selectinload(FamilyOutfitRating.user),
            )
        )
        outfit = result.scalar_one()

        logger.info(f"Created outfit {outfit.id} with {len(valid_ids)} items")
        return outfit

    async def generate_recommendations(
        self,
        user: User,
        occasion: str,
        weather_override: WeatherData | None = None,
        exclude_items: list[UUID] | None = None,
        include_items: list[UUID] | None = None,
        source: OutfitSource = OutfitSource.on_demand,
        time_of_day: TimeOfDay | None = None,
        count: int = 1,
        single_outfit: bool = False,
        scheduled_date: date | None = None,
    ) -> list[Outfit]:
        # Guard first so deferral is unconditional, before any location/weather work.
        require_internal_ai("text")

        exclude_items = exclude_items or []
        include_items = include_items or []

        if not time_of_day:
            time_of_day = get_time_of_day(user)

        # Determine cache eligibility before auto-merge
        use_cache = not exclude_items and not single_outfit

        # Auto-exclude today's rejected items for this occasion
        rejected_ids = await self._get_today_rejected_item_ids(user, occasion)
        if rejected_ids:
            exclude_items = list(set(exclude_items) | rejected_ids)
            logger.info(f"Auto-excluding {len(rejected_ids)} rejected items for user {user.id}")

        if weather_override:
            weather = weather_override
        else:
            lat = float(user.location_lat) if user.location_lat is not None else None
            lon = float(user.location_lon) if user.location_lon is not None else None

            if (lat is None and lon is None) and user.location_name:
                try:
                    geocoded = await self.weather_service.geocode_location_name(user.location_name)
                except GeocodingServiceError as e:
                    logger.error(f"Geocoding failed for outfit generation: {e}")
                    raise CodedValueError(
                        "Could not resolve location. Please update your location in settings.",
                        code="LOCATION_UNRESOLVED",
                    ) from e
                if geocoded:
                    lat, lon, _ = geocoded

            if lat is None or lon is None:
                raise CodedValueError(
                    "User location not set. Please set location in settings.",
                    code="LOCATION_NOT_SET",
                )
            try:
                weather = await self.weather_service.get_current_weather(lat, lon)
            except WeatherServiceError as e:
                logger.error(f"Weather service failed: {e}")
                raise CodedValueError(
                    "Could not fetch weather data. Please try again or provide weather manually.",
                    code="WEATHER_UNAVAILABLE",
                ) from e

        preferences = user.preferences
        shorts_band = _shorts_weather_band(weather, preferences)
        drop_legwear = stays_above_hot_threshold(weather, preferences)
        context = suggestion_context(
            weather, time_of_day, preferences, getattr(user, "body_measurements", None)
        )

        ai_endpoints = None
        if preferences and preferences.ai_endpoints:
            ai_endpoints = preferences.ai_endpoints
        ai_service = AIService(endpoints=ai_endpoints)
        profile = _structured_profile(occasion)
        endpoint = _local_structured_endpoint(ai_service) if profile and not include_items and not single_outfit else None
        exclusions = CandidateExclusions() if endpoint and logger.isEnabledFor(logging.INFO) else None

        # Get candidate items (hard exclusions only)
        candidates = await self.get_candidate_items(
            user=user,
            weather=weather,
            occasion=occasion,
            preferences=preferences,
            exclude_items=exclude_items,
            exclusions=exclusions,
        )

        # Force-include specific items
        if include_items:
            include_set = set(include_items)
            existing_ids = {item.id for item in candidates}
            missing_ids = include_set - existing_ids

            if missing_ids:
                result = await self.db.execute(
                    select(ClothingItem).where(
                        and_(
                            ClothingItem.id.in_(missing_ids),
                            ClothingItem.user_id == user.id,
                            ClothingItem.status == ItemStatus.ready,
                            ClothingItem.is_archived.is_(False),
                        )
                    )
                )
                forced_items = list(result.scalars().all())
                candidates.extend(forced_items)
                logger.info(f"Force-included {len(forced_items)} items in recommendation")

            unresolved = include_set - {item.id for item in candidates}
            if unresolved:
                raise CodedValueError(
                    "One or more selected items could not be found or are not ready.",
                    code="ITEMS_NOT_FOUND",
                )

        eligible = []
        for item in candidates:
            reason = _recommendation_item_exclusion(item, occasion, shorts_band)
            if reason is None:
                eligible.append(item)
            elif exclusions is not None:
                exclusions.add(reason, item.type)
        if len(eligible) != len(candidates):
            eligible_types = {item.id: (item.type or "").lower() for item in eligible}
            if include_items and not set(include_items) <= eligible_types.keys():
                raise CodedValueError(
                    "A selected item is unsuitable for this occasion or weather.",
                    code="SELECTED_ITEMS_INCOMPLETE",
                )
            original_types = {item.id: (item.type or "").lower() for item in candidates}
            # The legacy completeness check normally allows regions the wardrobe cannot fill.
            # Keep the weather filter from turning an otherwise complete outfit into a partial one.
            if not (endpoint and profile.name == "formal") and missing_regions(list(eligible_types), original_types):
                raise InsufficientWardrobeError(
                    "The wardrobe has no eligible garments to complete an outfit for this "
                    "occasion and weather."
                )
            candidates = eligible

        if len(candidates) < 2 and not (endpoint and profile.name == "formal"):
            raise InsufficientWardrobeError(
                "Not enough items in wardrobe for recommendation. "
                "Please add more items or adjust filters."
            )

        mandatory_ids = set(include_items) if include_items else None
        item_type_map = {item.id: (item.type or "").lower() for item in candidates}
        if include_items:
            requested = deduplicate_by_body_slot(
                list(include_items), item_type_map, mandatory_item_ids=mandatory_ids
            )
            if not can_complete_outfit(requested, item_type_map):
                raise CodedValueError(
                    "The selected items cannot make a complete outfit with the rest of your "
                    "wardrobe.",
                    code="SELECTED_ITEMS_INCOMPLETE",
                )

        if profile and endpoint:
            # The structured path reads recent persisted suggestions and generates a new batch.
            return await self._generate_structured(
                ai_service, endpoint, profile, candidates, user, weather, occasion, exclude_items,
                source, scheduled_date, count, item_type_map, shorts_band, exclusions,
            )

        # Check cache for pre-generated suggestions (used when count is 1)
        if use_cache and count == 1:
            while True:
                cached = await pop_suggestion(user.id, occasion, include_items=include_items)
                if not cached:
                    break
                if not cached_suggestion_fits(cached.pop("_context", None), context, preferences):
                    logger.info(
                        "Cached suggestion was made for other weather or settings, skipping"
                    )
                    continue
                cached_number_map = cached.pop("_number_map", {})
                number_map = {int(k): UUID(v) for k, v in cached_number_map.items()}

                # Rejected items are covered too, because they were merged into exclude_items.
                if (
                    not set(picked_item_ids(cached.get("items"), number_map))
                    <= item_type_map.keys()
                ):
                    logger.info("Cached suggestion uses items no longer available, skipping")
                    continue

                item_ids = resolve_outfit_items(
                    cached, number_map, item_type_map, mandatory_ids, drop_legwear
                )
                if not has_wearable_piece(item_ids, item_type_map) or missing_regions(
                    item_ids, item_type_map
                ):
                    logger.info("Cached suggestion is empty or incomplete now, skipping")
                    continue
                logger.info(f"Using cached suggestion for user {user.id}, occasion: {occasion}")
                outfit = await self._save_outfit(
                    cached, item_ids, item_type_map, user, weather, occasion, source, scheduled_date
                )
                return [outfit]

        # Fetch scoring context
        recently_worn_dates = await self._get_recently_worn_dates(user)
        good_pairs = await self._get_good_item_pairs(user.id)
        learned_prefs = await self._get_learned_preferences(user.id, occasion=occasion)
        if learned_prefs:
            logger.info(
                f"Using learned preferences for user {user.id}: {list(learned_prefs.keys())}"
            )

        # Score items (replaces old filter approach)
        user_today = get_user_today(user)
        lat = float(user.location_lat) if user.location_lat is not None else None
        current_season = get_season(user_today.month, lat)
        scored = score_items(
            items=candidates,
            weather=weather,
            occasion=occasion,
            preferences=preferences,
            user_today=user_today,
            current_season=current_season,
            learned_prefs=learned_prefs,
            good_pairs=good_pairs,
            recently_worn_dates=recently_worn_dates,
            mandatory_item_ids=set(include_items) if include_items else None,
        )

        # Format enriched prompt
        items_text, number_map = self._format_items_for_prompt(scored, good_pairs, user_today)
        mandatory_items_section = self._format_mandatory_items_section(include_items, number_map)

        worn_combinations = await self._get_recently_worn_outfit_combinations(user, days=7)
        suggested_combinations = await self._get_recently_suggested_outfit_combinations(
            user, hours=12
        )
        avoid_combinations = worn_combinations | suggested_combinations

        preferences_text = self._format_preferences_for_prompt(
            preferences,
            learned_prefs,
            avoid_combinations,
            number_map,
            occasion=occasion,
            body_measurements=getattr(user, "body_measurements", None),
        )

        prompt = RECOMMENDATION_PROMPT.format(
            occasion=occasion,
            time_of_day=time_of_day,
            temperature=weather.temperature,
            feels_like=weather.feels_like,
            condition=weather.condition,
            precipitation_chance=weather.precipitation_chance,
            temp_range_text=format_temp_range_text(weather),
            preferences_text=preferences_text,
            items_text=items_text,
            mandatory_items_section=mandatory_items_section,
        )

        # For single_outfit mode (notifications), replace multi-outfit format
        if single_outfit:
            prompt = re.sub(
                r"Respond with valid JSON containing exactly 3.*$",
                SINGLE_OUTFIT_FORMAT,
                prompt,
                flags=re.DOTALL,
            )
        if shorts_band == "hot" and _shorts_fit_occasion(occasion) and any(
            _regular_shorts(entry.item) for entry in scored
        ):
            prompt += "\nFor this warm weather, prefer regular shorts when they suit the occasion."

        logger.info(
            f"Generating recommendation for user {user.id}, "
            f"occasion: {occasion}, items: {len(scored)}"
        )

        try:
            result = await ai_service.generate_text(prompt, return_metadata=True)
            logger.info(
                f"AI recommendation generated (model: {result.model}, endpoint: {result.endpoint})"
            )
            logger.debug(f"AI raw response: {result.content[:500]}")

            if single_outfit:
                outfit_data = self._parse_ai_response(result.content)
                if isinstance(outfit_data, list) and len(outfit_data) > 0:
                    outfit_data = outfit_data[0]
                if not isinstance(outfit_data, dict):
                    raise ValueError(f"Expected dict, got {type(outfit_data)}")
                outfit_data["_ai_model"] = result.model
                outfit_data["_ai_endpoint"] = result.endpoint
                item_ids = resolve_outfit_items(
                    outfit_data, number_map, item_type_map, mandatory_ids, drop_legwear
                )
                # An answer with nothing usable fails rather than being built from scratch
                # under a headline the AI wrote for other pieces.
                if not has_wearable_piece(item_ids, item_type_map):
                    raise AIRecommendationError(
                        "AI did not select any valid items", code="RECOMMENDATION_EMPTY"
                    )
                if missing_regions(item_ids, item_type_map):
                    ranking = rank_by_fit(
                        candidates, weather, occasion, current_season, preferences, learned_prefs
                    )
                    completed = fill_best_partial([(outfit_data, item_ids)], ranking, item_type_map)
                    if completed is None:
                        raise AIRecommendationError(
                            INCOMPLETE_OUTFIT_ERROR, code="OUTFIT_INCOMPLETE"
                        )
                    outfit_data, item_ids = completed
                outfit = await self._save_outfit(
                    outfit_data,
                    item_ids,
                    item_type_map,
                    user,
                    weather,
                    occasion,
                    source,
                    scheduled_date,
                )
                return [outfit]

            # Multi-outfit parse
            outfit_list = self._parse_multi_outfit_response(result.content)

            complete = []
            partials = []
            for od in outfit_list:
                od["_ai_model"] = result.model
                od["_ai_endpoint"] = result.endpoint
                item_ids = resolve_outfit_items(
                    od, number_map, item_type_map, mandatory_ids, drop_legwear
                )
                missing = missing_regions(item_ids, item_type_map)
                if not has_wearable_piece(item_ids, item_type_map):
                    logger.warning("AI outfit option has nothing left to wear, skipping")
                elif missing:
                    logger.warning(f"AI outfit option has no {', '.join(missing)} piece")
                    partials.append((od, item_ids))
                else:
                    complete.append((od, item_ids))

            chosen = complete[:count]
            # Filling in a piece the AI did not choose is a last resort, because the AI's
            # own complete options are better matched than anything added here.
            if not chosen and partials:
                ranking = rank_by_fit(
                    candidates, weather, occasion, current_season, preferences, learned_prefs
                )
                completed = fill_best_partial(partials, ranking, item_type_map)
                if completed is None:
                    raise AIRecommendationError(INCOMPLETE_OUTFIT_ERROR, code="OUTFIT_INCOMPLETE")
                chosen = [completed]
            if not chosen:
                raise AIRecommendationError(
                    "AI did not select any valid items", code="RECOMMENDATION_EMPTY"
                )

            outfits = [
                await self._save_outfit(
                    od, item_ids, item_type_map, user, weather, occasion, source, scheduled_date
                )
                for od, item_ids in chosen
            ]

            # Cache remaining complete outfits for "Try Another"
            leftovers = [od for od, _ in complete[count:]]
            if use_cache and leftovers:
                serializable_map = {str(k): str(v) for k, v in number_map.items()}
                to_cache = []
                for od in leftovers:
                    od["_number_map"] = serializable_map
                    od["_context"] = context
                    to_cache.append(od)
                await push_suggestions(user.id, occasion, to_cache, include_items=include_items)
                logger.info(f"Cached {len(to_cache)} additional suggestions for user {user.id}")

            return outfits

        except AIRecommendationError:
            raise
        except AIResponseTruncatedError as e:
            # Preserve the specific, actionable cause instead of the generic message
            # below — the AI endpoint responded successfully, it just didn't produce
            # any output content (see AIResponseTruncatedError for why).
            logger.error(f"AI recommendation failed: {e}")
            raise AIRecommendationError(
                str(e), code="AI_RESPONSE_EMPTY", max_tokens=e.max_tokens
            ) from e
        except Exception as e:
            logger.error(f"AI recommendation failed: {e}")
            raise AIRecommendationError(
                "AI service is not available. Please check your AI endpoint configuration in Settings."
            ) from e

    async def _generate_structured(
        self,
        ai_service: AIService,
        endpoint: AIEndpointConfig,
        profile: "OccasionProfile",
        candidates: list[ClothingItem],
        user: User,
        weather: WeatherData,
        occasion: str,
        exclude_items: list[UUID],
        source: OutfitSource,
        scheduled_date: date | None,
        count: int,
        item_type_map: dict[UUID, str],
        shorts_band: str,
        exclusions: "CandidateExclusions | None",
    ) -> list[Outfit]:
        started = time.monotonic()
        latitude = float(user.location_lat) if user.location_lat is not None else None
        user_today = get_user_today(user)
        season = get_season(user_today.month, latitude)
        history = await self._get_structured_history(user, profile)
        comfort = _layer_comfort(weather, user.preferences)
        slots, commute_note = _structured_slots(
            profile, candidates, weather, user.preferences, season,
            history=history, user_today=user_today, exclusions=exclusions, comfort=comfort,
        )

        preferences_text = self._format_preferences_for_prompt(user.preferences)
        outfits, number_map = await _structured_generate(
            ai_service, endpoint, profile, slots, weather, preferences_text, commute_note, count,
            prefer_shorts=shorts_band == "hot" and _shorts_fit_occasion(occasion),
            history=history, comfort=comfort,
        )

        # A garment can be archived, deleted or sent to the wash during inference.
        available = await self.get_candidate_items(
            user, weather, occasion, user.preferences, exclude_items
        )
        available_by_id = {
            item.id: item for item in available
            if _recommendation_item_eligible(item, occasion, shorts_band)
        }
        if profile.commute:
            jackets, jacket_required, _ = _commute_jackets([
                _commute_outerwear(item) for item in available_by_id.values() if item.type in _OUTERWEAR_TYPES
            ], weather, user.preferences)
            commute_ids = {entry.item.id for entry in jackets}
        else:
            jacket_required, commute_ids = False, set()
        wet = profile.commute and _commute_conditions(weather, user.preferences)[2]
        required_regions = {"upper", "lower"}
        if not profile.optional_footwear:
            required_regions.add("feet")
        validated = []
        for outfit_data in outfits:
            picked_ids = [number_map[number] for number in outfit_data["items"]]
            if not set(picked_ids) <= available_by_id.keys() or len(set(picked_ids)) != len(picked_ids):
                raise AIRecommendationError(
                    f"A {profile.name} outfit could not be completed with the available garments.",
                    code="OUTFIT_INCOMPLETE",
                )
            layers = {role: UUID(item_id) for role, item_id in outfit_data["layers"].items()}
            base = available_by_id[layers["base"]]
            midlayer = available_by_id[layers["midlayer"]] if "midlayer" in layers else None
            lower_and_shoes = {
                _structured_indoor_slot(profile, available_by_id[item_id]): available_by_id[item_id]
                for item_id in picked_ids if item_id not in layers.values()
            }
            bottom = lower_and_shoes.get("bottom")
            shoe = lower_and_shoes.get("footwear")
            jacket = layers.get("outerwear")
            kind = _midlayer_kind(profile, midlayer) if midlayer else None
            # Give the standard slot validator and ordering the roles the garments
            # play in this outfit. The wardrobe's types and API item metadata stay intact.
            outfit_types = {
                **item_type_map,
                **{item_id: _STRUCTURED_LAYER_TYPES[role] for role, item_id in layers.items()},
            }
            item_ids = resolve_outfit_items(outfit_data, number_map, outfit_types, None, False)
            if (
                set(item_ids) != set(picked_ids)
                or not required_regions <= covered_regions(item_ids, outfit_types)
                or _structured_indoor_slot(profile, base) != "top"
                or (midlayer and not (kind and _compatible_midlayer(profile, base, midlayer, comfort, kind=kind)))
                or (not shoe and not profile.optional_footwear)
                or (jacket not in commute_ids if jacket is not None else jacket_required)
                or not bottom
                or not _compatible_silhouette(
                    _silhouette_for(bottom, kind), profile, base, bottom, shoe, kind, comfort, wet,
                )
            ):
                raise AIRecommendationError(
                    f"A {profile.name} outfit could not be completed with the available garments.",
                    code="OUTFIT_INCOMPLETE",
                )
            validated.append((outfit_data, item_ids, outfit_types))

        saved = [
            await self._save_outfit(
                data, item_ids, outfit_types, user, weather, occasion, source, scheduled_date
            )
            for data, item_ids, outfit_types in validated
        ]
        _log_structured_repeats(
            user.id, profile.name, slots, [(data, item_ids) for data, item_ids, _ in validated],
        )
        logger.info("Structured %s batch saved in %.1fs", profile.name, time.monotonic() - started)
        return saved

    async def generate_recommendation(
        self,
        user: User,
        occasion: str,
        weather_override: WeatherData | None = None,
        exclude_items: list[UUID] | None = None,
        include_items: list[UUID] | None = None,
        source: OutfitSource = OutfitSource.on_demand,
        time_of_day: TimeOfDay | None = None,
        single_outfit: bool = False,
        scheduled_date: date | None = None,
    ) -> Outfit:
        outfits = await self.generate_recommendations(
            user=user,
            occasion=occasion,
            weather_override=weather_override,
            exclude_items=exclude_items,
            include_items=include_items,
            source=source,
            time_of_day=time_of_day,
            count=1,
            single_outfit=single_outfit,
            scheduled_date=scheduled_date,
        )
        return outfits[0]


class InsufficientWardrobeError(Coded, Exception):
    code = "INSUFFICIENT_WARDROBE"


class AIRecommendationError(Coded, Exception):
    code = "AI_SERVICE_UNAVAILABLE"


# Structured profiles share a single slot, inference, validation, and save path.
_CASUAL_TOPS = frozenset({"shirt", "t-shirt", "top", "sweater", "polo", "blouse"})
_OUTERWEAR_TYPES = {"jacket", "coat", "poncho"}
_LOUNGE_BOTTOM = re.compile(r"\b(sweat\s*pants|sweat\s*shorts|joggers?|track pants|tracksuit)\b")
_CASUAL_SHOE = re.compile(r"\b(sneakers?|trainers?|boots?)\b")
_DRESS_SHOE = re.compile(r"\b(dress (?:shoes?|boots?)|oxfords?|derb(?:ies|y)|brogues?|loafers?|monk straps?)\b")
_INDOOR_SHOE = re.compile(r"\b(slippers?|house shoes?|indoor (?:shoes?|slides?)|slides?)\b")
_ATHLETIC_SUBTYPE = re.compile(r"\b(athletic|running|training|gym|compression|performance)\b")
_RUNNING_SHOE_DESCRIPTION = re.compile(
    r"\b(?:running (?:shoes?|sneakers?|trainers?|footwear)|"
    r"(?:designed|made|built) for (?:road |trail )?running)\b",
    re.IGNORECASE,
)
_GRAPHIC_TOP = re.compile(r"\b(graphics?|logo print|screen print)\b")
_DISTRESSED_DENIM = re.compile(r"\b(distressed|ripped|destroyed|torn|frayed)\b")
_SMART_SHOE_BOTTOM = re.compile(r"\b(chinos?|trousers?|tailored pants|dress pants|slacks)\b")
_SWIMWEAR_SUBTYPE = re.compile(
    r"\b(?:swim(?:ming)?\s*(?:trunks?|shorts?|suits?|wear)|board\s*shorts?|bathing\s*suits?)\b"
)
_SWIMWEAR_OCCASIONS = {"beach", "swimming"}
_HOT_SHORTS_OCCASIONS = {
    "beach", "swimming", "lounge", "travel", "outdoor", "sporty", "sport",
    "gym", "running", "hiking",
}
_SHORTS_MIN_C = 18.3
_SHORTS_PREFERRED_C = 23.9

_RAIN_SHELL = re.compile(r"\b(waterproof|rain ?(?:shell|coat|jacket)|poncho|gore tex)\b")
_WIND_SHELL = re.compile(r"\b(windproof|wind ?(?:breaker|shell|jacket)|3 in 1 winter jacket)\b")
_HEAVY_WINTER = re.compile(r"\b(3 in 1 winter jacket|heavy winter|heavy insulated|expedition)\b")
_INSULATED = re.compile(r"\b(down|puffer|insulated|insulation|quilted)\b")
_LINED = re.compile(r"\b(sherpa|shearling|fleece lined)\b")
_LIGHT_JACKET = re.compile(r"\b(harrington|coach jacket|overshirt|lightweight|windbreaker)\b")
_LAYER_SHIRT = re.compile(r"\b(flannel|over ?shirt|shirt jacket|shacket|open front)\b")
_OPEN_KNIT = re.compile(r"\b(cardigan|button (?:up|front)|open front|buttoned front)\b")
_ZIP_FRONT = re.compile(r"\b(zip up|full (?:length )?zip(?:per)?|zip(?:per)? front|zip hoodie)\b")
_PULLOVER_KNIT = re.compile(r"\b(crew ?neck|v neck|pullover)\b")
_MID_ONLY_VEST = re.compile(r"\b(sweater vest|knitted vest|knit vest)\b")
_STRUCTURED_OUTER_ONLY = re.compile(r"\b(shell|liner|3 in 1|parka|ski jacket|anorak|winter coat)\b")
_THICK_LAYER = re.compile(r"\b(heavy ?weight|chunky|thick knit|heavy knit|fleece lined|sherpa)\b")
_LIGHT_LAYER = re.compile(r"\b(light ?weight|fine knit|thin knit|linen)\b")
_CLOSED_SHIRT = re.compile(r"\b(popover|pull ?over|closed front)\b")
_STANDALONE_COLLAR = re.compile(r"\b(henley|collarless|crew ?neck|t shirt)\b")
_OPEN_LAYER_KINDS = {"open shirt", "cardigan", "zip hoodie", "zip sweatshirt"}
_CLOSED_LAYER_KINDS = {"pullover", "sweater vest", "sweatshirt", "pullover hoodie"}
_DEPENDENT_TOP_TYPES = {"sweatshirt", "hoodie", "cardigan", "vest"}
_DEPENDENT_TOP_SUBTYPE = re.compile(
    r"\b(sweat ?shirts?|hoodies?|cardigans?|over ?shirts?|shirt jackets?|shackets?|"
    r"(?:sweater|knit(?:ted)?) vests?)\b"
)
_STANDALONE_KNIT = re.compile(r"\b(turtle ?neck|mock (?:neck|turtle ?neck))\b")
_HOODIE_SUBTYPE = re.compile(r"\bhoodies?\b")
_SWEATSHIRT_SUBTYPE = re.compile(r"\bsweat ?shirts?\b")
_DRESS_SHIRT = re.compile(r"\b(dress shirt|button (?:up|down)|oxford|poplin|broadcloth)\b")
_DRESS_TROUSERS = re.compile(r"\b(dress pants|dress trousers|tailored (?:pants|trousers)|slacks)\b")
_SPECIAL_DRESS_CODE = re.compile(r"\b(tuxedo|dinner jacket|black tie|white tie|tailcoat)\b")
_CASUAL_TAILORING = re.compile(r"\b(denim|cargo|corduroy|chinos?|sweatpants|joggers?|track pants)\b")
_OPEN_FOOTWEAR = re.compile(r"\b(open toe|slingback|sandal|mules?)\b")
_STRUCTURED_SLOT_LIMITS = {"top": 12, "bottom": 8, "footwear": 6, "outerwear": 6, "midlayer": 6}
_STRUCTURED_LAYER_TYPES = {"base": "t-shirt", "midlayer": "cardigan", "outerwear": "jacket"}
_STRUCTURED_INFERENCE_TIMEOUT = 35
_ROTATION_HISTORY_HOURS = 48
_ROTATION_HISTORY_LIMIT = 24
_ROTATION_MIN_RELATIVE_FIT = 0.70
_COMMUTE_WIND_KMH = 30
_COMMUTE_DEEP_COLD = (20 - 32) * 5 / 9
_COMMUTE_WARM_JACKET = (45 - 32) * 5 / 9
_COMMUTE_OPTIONAL_JACKET = (55 - 32) * 5 / 9
_COMMUTE_NO_JACKET = (65 - 32) * 5 / 9


@dataclass(frozen=True)
class Silhouette:
    # All structures use a base, one lower-body choice, and the profile's
    # footwear and commute rules. The lower body and indoor layer identify
    # which structure applies, including whether an indoor layer is required.
    name: str
    lower_body: str
    indoor_layer: str
    batch_limit_with_separates: int | None = None


_SEPARATES = Silhouette("separates", "separates", "optional")
_OVERALLS = Silhouette("overalls", "overalls", "optional", 1)
_TAILORED = Silhouette("tailored separates", "separates", "blazer")
_SUIT = Silhouette("suit", "suit", "none", 1)
_SILHOUETTES = {shape.name: shape for shape in (_SEPARATES, _OVERALLS, _TAILORED, _SUIT)}
_ALTERNATIVE_POOL_LIMIT = 3
_DRESSY = {"business-casual", "formal", "very-formal"}
_FORMAL = {"formal", "very-formal"}


@dataclass(frozen=True)
class OccasionProfile:
    name: str
    ranking_occasion: str
    guidance: str
    tops: frozenset[str]
    bottoms: frozenset[str]
    footwear: frozenset[str]
    silhouettes: tuple[Silhouette, ...] = (_SEPARATES,)
    refined: bool = False
    exclude_graphics: bool = False
    allow_athletic_clothing: bool = True
    commute: bool = True
    optional_footwear: bool = False


@dataclass(frozen=True)
class RotationHistory:
    appearances: Counter[UUID]
    indoor_outfits: set[frozenset[UUID]]
    seed: bytes
    core_outfits: set[frozenset[UUID]] = field(default_factory=set)


_EMPTY_ROTATION_HISTORY = RotationHistory(Counter(), set(), b"")


@dataclass
class CandidateExclusions:
    counts: dict[str, Counter[str]] = field(default_factory=dict)

    def add(self, reason: str, item_type: str | None, count: int = 1) -> None:
        if count:
            self.counts.setdefault(_candidate_slot(item_type), Counter())[reason] += count

    def log(self, profile: str) -> None:
        logger.info(
            "Structured %s exclusions by slot: %s",
            profile, {slot: dict(reasons) for slot, reasons in self.counts.items()},
        )


_OCCASION_PROFILE_NAMES = {
    "office": "office",
    "work": "office",
    "casual": "social",
    "weekend": "social",
    "party": "social",
    "date": "elevated social",
    "dinner": "elevated social",
    "brunch": "elevated social",
    "smart-casual": "elevated social",
    "lounge": "lounge",
    "business-casual": "professional",
    "interview": "professional",
    "formal": "formal",
    "wedding": "formal",
    "travel": "travel",
}

_OCCASION_PROFILES = {
    "office": OccasionProfile(
        name="office",
        ranking_occasion="casual",
        guidance="Dress for a casual workplace with understated, put-together choices.",
        tops=_CASUAL_TOPS,
        bottoms=frozenset({"jeans", "trousers"}),
        footwear=frozenset({"casual"}),
        silhouettes=(_SEPARATES, _TAILORED),
        exclude_graphics=True,
    ),
    "social": OccasionProfile(
        name="social",
        ranking_occasion="casual",
        guidance="Keep it relaxed and intentional. Graphics or expressive patterns can be the detail.",
        tops=_CASUAL_TOPS,
        bottoms=frozenset({"jeans", "trousers", "shorts"}),
        footwear=frozenset({"casual"}),
        silhouettes=(_SEPARATES, _OVERALLS, _TAILORED),
        allow_athletic_clothing=False,
    ),
    "elevated social": OccasionProfile(
        name="elevated social",
        ranking_occasion="smart-casual",
        guidance=(
            "Prefer knitwear, polos, henleys, refined shirts, chinos or clean dark jeans. "
            "Keep plain tees polished. Pair dress shoes only with chinos or tailored trousers "
            "and a refined top. Keep the look relaxed."
        ),
        tops=_CASUAL_TOPS,
        bottoms=frozenset({"jeans", "trousers"}),
        footwear=frozenset({"casual", "dress"}),
        silhouettes=(_SEPARATES, _TAILORED, _SUIT),
        refined=True,
        exclude_graphics=True,
        allow_athletic_clothing=False,
    ),
    "lounge": OccasionProfile(
        name="lounge",
        ranking_occasion="lounge",
        guidance="Dress for relaxing indoors. Favor soft tees, sweatshirts, hoodies and knitwear.",
        tops=frozenset({"t-shirt", "top", "tank-top", "sweater"}),
        bottoms=frozenset({"lounge"}),
        footwear=frozenset({"indoor"}),
        commute=False,
        optional_footwear=True,
    ),
    "formal": OccasionProfile(
        name="formal",
        ranking_occasion="formal",
        guidance=(
            "Choose general formal or wedding-guest attire. Prefer complete suits and dress shirts. "
            "Tailored separates need dress trousers. Use dress shoes. No tie is required."
        ),
        tops=frozenset({"shirt", "blouse"}),
        bottoms=frozenset({"dress trousers"}),
        footwear=frozenset({"dress"}),
        silhouettes=(_SUIT, _TAILORED),
        refined=True,
        exclude_graphics=True,
        allow_athletic_clothing=False,
    ),
}


def _local_structured_endpoint(ai_service: AIService) -> AIEndpointConfig | None:
    endpoint = next((item for item in ai_service._endpoints if item.enabled), None)
    if (
        endpoint
        and endpoint.text_model == "gemma4:e2b"
        and urlsplit(endpoint.url).hostname in {"ollama", "wardrowbe-ollama"}
    ):
        return endpoint
    return None


def _structured_profile(occasion: str) -> OccasionProfile | None:
    profile_name = _OCCASION_PROFILE_NAMES.get(str(occasion).lower(), "")
    return _OCCASION_PROFILES.get(profile_name)


def _related_structured_occasions(profile: str) -> tuple[str, ...]:
    if profile == "lounge":
        related = {"lounge"}
    elif profile == "formal":
        related = {"formal", "elevated social"}
    else:
        related = {"office", "social", "elevated social"}
        if profile == "elevated social":
            related.add("formal")
    return tuple(occasion for occasion, name in _OCCASION_PROFILE_NAMES.items() if name in related)


def _candidate_slot(item_type: str | None) -> str:
    kind = (item_type or "").lower()
    if kind in WORN_ALONE_TYPES:
        return "top"
    return {
        "base_top": "top",
        "bottom": "bottom",
        "suit": "bottom",
        "footwear": "footwear",
        "outer_layer": "outerwear",
    }.get(ITEM_ROLE.get(kind), "other")


def _history_indoor_role(item_type: str, assigned_layer: str | None) -> str | None:
    layer = _garment_terms(assigned_layer)
    if layer in {"outer", "outerwear", "outer layer"}:
        return None
    if layer in {"mid", "midlayer", "mid layer"}:
        return "midlayer"
    if layer in {"base", "base top", "base layer"}:
        return "top"
    if item_type.lower() == "blazer":
        return "midlayer"
    slot = _candidate_slot(item_type)
    if slot in {"top", "bottom", "footwear"}:
        return slot
    # Earlier results did not record assignments. Canonical cardigans and vests
    # can still contribute to indoor identity, while jackets default to commuting.
    if ITEM_ROLE.get(item_type.lower()) == "mid_layer":
        return "midlayer"
    return None


def _garment_terms(*values: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", " ".join(value for value in values if value).lower()).strip()


def _cold_comfort_shift(cold_threshold: float) -> float:
    return max(-SENSITIVITY_SHIFT, min(SENSITIVITY_SHIFT, cold_threshold - DEFAULT_COLD_THRESHOLD))


def _shorts_weather_band(weather: WeatherData, preferences: UserPreference | None) -> str:
    cold_threshold, _ = _resolve_temp_thresholds(preferences)
    coolest = weather.feels_like if weather.feels_like is not None else weather.temperature
    if weather.window_min is not None:
        coolest = min(coolest, weather.window_min)
    adjusted = coolest - _cold_comfort_shift(cold_threshold)
    if adjusted < _SHORTS_MIN_C:
        return "cold"
    if adjusted > _SHORTS_PREFERRED_C:
        return "hot"
    return "warm"


def _recommendation_item_eligible(item: ClothingItem, occasion: str, shorts_band: str) -> bool:
    return _recommendation_item_exclusion(item, occasion, shorts_band) is None


def _recommendation_item_exclusion(item: ClothingItem, occasion: str, shorts_band: str) -> str | None:
    occasion_key = occasion.lower()
    profile = _OCCASION_PROFILE_NAMES.get(occasion_key)
    if _SWIMWEAR_SUBTYPE.search(_garment_terms(item.subtype)):
        return None if occasion_key in _SWIMWEAR_OCCASIONS else "swimwear"
    if (
        profile == "office"
        and ITEM_ROLE.get((item.type or "").lower()) in {"base_top", "mid_layer"}
        and _is_graphic(item)
    ):
        return "occasion"
    if (item.type or "").lower() == "shorts":
        if profile in {"office", "elevated social"}:
            return "occasion"
        if shorts_band == "cold":
            return "weather"
    return None


def _shorts_fit_occasion(occasion: str) -> bool:
    key = occasion.lower()
    return _OCCASION_PROFILE_NAMES.get(key) == "social" or key in _HOT_SHORTS_OCCASIONS


def _regular_shorts(item: ClothingItem) -> bool:
    return (item.type or "").lower() == "shorts" and not _SWIMWEAR_SUBTYPE.search(
        _garment_terms(item.subtype)
    )


def _footwear_category(item: ClothingItem) -> str:
    item_type = (item.type or "").lower()
    subtype = _garment_terms(item.subtype)
    if (
        _ATHLETIC_SUBTYPE.search(subtype)
        or "athletic" in (item.style or [])
        or _RUNNING_SHOE_DESCRIPTION.search(item.ai_description or "")
    ):
        return "athletic"
    if _INDOOR_SHOE.search(subtype):
        return "indoor"
    if _DRESS_SHOE.search(subtype) or (item.formality or "").lower() in {"formal", "very-formal"}:
        return "dress"
    if item_type in {"sneakers", "boots"} or (item_type == "shoes" and _CASUAL_SHOE.search(subtype)):
        return "casual"
    return ""


def _is_graphic(item: ClothingItem) -> bool:
    return _garment_terms(item.pattern) == "graphic" or bool(
        _GRAPHIC_TOP.search(_garment_terms(item.subtype))
    )


def _requires_base_top(item: ClothingItem) -> bool:
    return (item.type or "").lower() in _DEPENDENT_TOP_TYPES or bool(
        _DEPENDENT_TOP_SUBTYPE.search(_garment_terms(item.subtype))
    )


def _is_dress_shirt(item: ClothingItem) -> bool:
    subtype = _garment_terms(item.subtype)
    return (
        item.type in {"shirt", "blouse"}
        and not _is_graphic(item)
        and not _LAYER_SHIRT.search(subtype)
        and not re.search(r"\b(henley|hawaiian|camp collar|rugby|polo)\b", subtype)
        and (item.formality in _DRESSY or bool(_DRESS_SHIRT.search(subtype)))
    )


def _is_dress_trousers(item: ClothingItem) -> bool:
    terms = _garment_terms(item.subtype, item.material)
    return (
        item.type == "pants"
        and not _CASUAL_TAILORING.search(terms)
        and not _ATHLETIC_SUBTYPE.search(terms)
        and (item.formality in _FORMAL or bool(_DRESS_TROUSERS.search(terms)))
    )


def _is_athletic(item: ClothingItem) -> bool:
    return "athletic" in (item.style or []) or bool(_ATHLETIC_SUBTYPE.search(_garment_terms(item.subtype)))


def _tailoring_only_slot(profile: OccasionProfile, item: ClothingItem) -> str | None:
    # Elevated Social keeps the standard separates pool while admitting a few
    # dressier pieces specifically for blazers and suits.
    if profile.name != "elevated social" or item.formality not in _FORMAL or _is_athletic(item):
        return None
    if _is_dress_shirt(item) and not _requires_base_top(item):
        return "top"
    if _is_dress_trousers(item):
        return "bottom"
    return None


def _structured_lower_body(profile: OccasionProfile, item: ClothingItem) -> str:
    kind = (item.type or "").lower()
    if kind not in {"overalls", "suit"}:
        return "separates"
    if not any(shape.lower_body == kind for shape in profile.silhouettes) or _is_athletic(item):
        return ""
    if kind == "suit" and (
        item.formality in {"very-casual", "casual"}
        or _SPECIAL_DRESS_CODE.search(_garment_terms(item.subtype))
    ):
        return ""
    return kind


def _structured_indoor_slot(profile: OccasionProfile, item: ClothingItem) -> str | None:
    item_type = (item.type or "").lower()
    subtype = _garment_terms(item.subtype)
    formality = (item.formality or "").lower()
    if ITEM_ROLE.get(item_type) == "footwear":
        if profile.name == "formal" and item_type in {"sneakers", "sandals"}:
            return None
        return "footwear" if _footwear_category(item) in profile.footwear else None
    if item_type in {"overalls", "suit"}:
        return "bottom" if _structured_lower_body(profile, item) else None
    if profile.name == "formal":
        if _is_athletic(item) or _requires_base_top(item):
            return None
        if _is_dress_shirt(item):
            return "top"
        return "bottom" if _is_dress_trousers(item) else None
    tailoring_slot = _tailoring_only_slot(profile, item)
    if tailoring_slot:
        return tailoring_slot
    if formality in {"formal", "very-formal"} or (not profile.commute and formality == "business-casual"):
        return None

    athletic = _is_athletic(item)
    if athletic and not profile.allow_athletic_clothing:
        return None
    if item_type in profile.tops:
        oversized_tee = item_type == "t-shirt" and (item.tags or {}).get("fit") == "oversized"
        if (
            _requires_base_top(item)
            or (profile.exclude_graphics and _is_graphic(item))
            or (profile.refined and oversized_tee)
        ):
            return None
        return "top"

    if item_type == "jeans":
        if "jeans" in profile.bottoms and not (profile.refined and _DISTRESSED_DENIM.search(subtype)):
            return "bottom"
        return None
    if item_type in {"pants", "shorts"} and _LOUNGE_BOTTOM.search(subtype):
        return "bottom" if "lounge" in profile.bottoms else None
    if item_type == "leggings" and not athletic:
        return "bottom" if "lounge" in profile.bottoms else None
    if item_type == "pants" and "trousers" in profile.bottoms:
        return "bottom"
    if item_type == "shorts" and "shorts" in profile.bottoms and not athletic:
        return "bottom"
    return None


@dataclass(frozen=True)
class LayerComfort:
    coolest: float
    warmest: float

    def suggested_layers(self, count: int) -> int:
        if self.coolest < 4.4:
            return min(2, count)
        return min(1, count) if self.coolest < 12.8 else 0


def _layer_comfort(weather: WeatherData, preferences: UserPreference | None) -> LayerComfort:
    cold_threshold, _ = _resolve_temp_thresholds(preferences)
    shift = _cold_comfort_shift(cold_threshold)
    apparent = weather.feels_like if weather.feels_like is not None else weather.temperature
    low = min(apparent, weather.window_min) if weather.window_min is not None else apparent
    high = max(apparent, weather.window_max) if weather.window_max is not None else apparent
    return LayerComfort(low - shift, high - shift)


def _midlayer_style(
    item_type: str | None, item_subtype: str | None, material: str | None, caption: str | None,
) -> str | None:
    kind = (item_type or "").lower()
    subtype = _garment_terms(item_subtype)
    attributes = _garment_terms(subtype, material)
    metadata = _garment_terms(attributes, caption)
    outer_signals = metadata if kind == "jacket" else attributes
    if any(pattern.search(outer_signals) for pattern in (
        _STRUCTURED_OUTER_ONLY, _INSULATED, _RAIN_SHELL, _WIND_SHELL, _HEAVY_WINTER,
    )):
        return None
    if kind == "jacket" and _LINED.search(metadata):
        return None
    if kind == "hoodie" or (kind in _CASUAL_TOPS and _HOODIE_SUBTYPE.search(subtype)):
        return "zip hoodie" if _ZIP_FRONT.search(metadata) else "pullover hoodie"
    if kind == "sweatshirt" or (kind in _CASUAL_TOPS and _SWEATSHIRT_SUBTYPE.search(subtype)):
        return "zip sweatshirt" if _ZIP_FRONT.search(metadata) else "sweatshirt"
    if kind == "cardigan" or (
        kind in _CASUAL_TOPS and ("cardigan" in subtype or kind == "sweater" and _OPEN_KNIT.search(metadata))
    ):
        return "cardigan"
    if kind == "sweater" and not _STANDALONE_KNIT.search(subtype) and _PULLOVER_KNIT.search(metadata):
        return "pullover"
    if kind in {"vest", "sweater", "top"} and (
        _MID_ONLY_VEST.search(metadata) or kind == "vest" and material in {"knit", "wool"}
    ):
        return "sweater vest"
    if kind in {"shirt", "top", "jacket"}:
        if _LAYER_SHIRT.search(metadata) and not _CLOSED_SHIRT.search(subtype):
            return "open shirt"
    return None


def _midlayer_kind(profile: OccasionProfile, item: ClothingItem) -> str | None:
    formality = (item.formality or "").lower()
    if (item.type or "").lower() == "blazer":
        if _TAILORED not in profile.silhouettes or _is_athletic(item) or _is_graphic(item):
            return None
        metadata = _garment_terms(item.subtype, item.material)
        if _SPECIAL_DRESS_CODE.search(metadata) or _INSULATED.search(metadata) or _RAIN_SHELL.search(metadata):
            return None
        if profile.name == "formal" and (
            _CASUAL_TAILORING.search(metadata) or formality not in _DRESSY
        ):
            return None
        if profile.name in {"office", "social"} and formality in {"very-casual", "formal", "very-formal"}:
            return None
        return "blazer"
    if profile.name == "formal":
        return None
    if formality in {"formal", "very-formal"} or (not profile.commute and formality == "business-casual"):
        return None
    if profile.exclude_graphics and _is_graphic(item):
        return None
    if not profile.allow_athletic_clothing and _is_athletic(item):
        return None
    kind = _midlayer_style(item.type, item.subtype, item.material, item.ai_description)
    if profile.refined and kind in {"zip hoodie", "pullover hoodie", "sweatshirt", "zip sweatshirt"}:
        return None
    if not profile.commute and kind in {"open shirt", "sweater vest"}:
        return None
    return kind


def _indoor_warmth(item: ClothingItem) -> int:
    metadata = _garment_terms(item.subtype, item.material, item.ai_description)
    if _THICK_LAYER.search(metadata):
        return 3
    if _LIGHT_LAYER.search(metadata):
        return 1
    subtype = _garment_terms(item.subtype)
    if (
        item.type in {"hoodie", "sweatshirt"} or item.material in {"fleece", "shearling"}
        or _HOODIE_SUBTYPE.search(subtype) or _SWEATSHIRT_SUBTYPE.search(subtype)
    ):
        return 3
    if item.type in {"sweater", "cardigan", "vest"} or item.material in {"wool", "knit", "denim"}:
        return 2
    return 1


def _tailoring_weather_ok(item: ClothingItem, comfort: LayerComfort) -> bool:
    # These are coarse exclusions for explicit fabric/weight extremes. Regular
    # fabric and season suitability is still ranked by Wardrowbe's item scorer.
    warmth = _indoor_warmth(item)
    if warmth >= 3 and comfort.warmest > _SHORTS_PREFERRED_C:
        return False
    if warmth >= 2 and comfort.warmest >= 30:
        return False
    if item.type in {"suit", "overalls"} and comfort.coolest < 0:
        terms = _garment_terms(item.subtype, item.material)
        if "linen" in terms or set(item.season or ()) == {"summer"}:
            return False
    return True


def _polished_top(item: ClothingItem) -> bool:
    return (
        item.type in {"shirt", "blouse", "polo", "sweater", "t-shirt"}
        and not _is_graphic(item)
        and not _is_athletic(item)
        and (item.tags or {}).get("fit") != "oversized"
        and item.formality != "very-casual"
        and not re.search(r"\b(hawaiian|rugby)\b", _garment_terms(item.subtype))
    )


def _compatible_midlayer(
    profile: OccasionProfile, base: ClothingItem, layer: ClothingItem, comfort: LayerComfort,
    *, kind: str | None = None,
) -> bool:
    kind = kind or _midlayer_kind(profile, layer)
    if (
        not kind or base.id == layer.id or (kind != "blazer" and comfort.coolest > 23.9)
        or _structured_indoor_slot(profile, base) != "top"
    ):
        return False
    base_heat, layer_heat = _indoor_warmth(base), _indoor_warmth(layer)
    if kind == "blazer":
        if not _polished_top(base) or not _tailoring_weather_ok(layer, comfort):
            return False
        if not _tailoring_weather_ok(base, comfort):
            return False
    elif comfort.warmest >= 18.3 and (layer_heat > 1 or base_heat > 1):
        return False
    combined_limit = 4 if comfort.warmest < 12.8 else 3
    # A thin required undershirt is part of wearing the outer garment normally.
    # Count additional warmth from a heavier base and from optional styling layers.
    underlayer_allowance = int(_requires_base_top(layer) and base_heat == 1)
    if base_heat + layer_heat - underlayer_allowance > combined_limit:
        return False
    base_fit = (base.tags or {}).get("fit")
    layer_fit = (layer.tags or {}).get("fit")
    if base_fit in {"relaxed", "oversized"} and layer_fit in {"slim", "tailored"}:
        return False
    if kind == "open shirt" and base.type in {"polo", "blouse", "shirt"}:
        if not _STANDALONE_COLLAR.search(_garment_terms(base.subtype)):
            return False
    if kind in _CLOSED_LAYER_KINDS and base.type == "sweater":
        return False
    return True


@dataclass(frozen=True)
class CommuteOuterwear:
    item: ClothingItem
    warmth: int
    rain_shell: bool
    wind_shell: bool


def _commute_outerwear(item: ClothingItem) -> CommuteOuterwear:
    kind = _garment_terms(item.type, item.subtype, item.material)
    subtype = _garment_terms(item.subtype)
    winter = "winter" in (item.season or []) and "all-season" not in (item.season or [])
    rain_shell = bool(_RAIN_SHELL.search(kind))
    wind_shell = rain_shell or bool(_WIND_SHELL.search(kind))

    # Sherpa lining can be recorded in the caption with the shell fabric as the
    # primary material. Names and brands are never used to classify a garment.
    lining = _garment_terms(item.ai_description)
    if _HEAVY_WINTER.search(kind) or (subtype == "parka" and winter):
        warmth = 4
    elif _INSULATED.search(kind) or (item.type == "coat" and winter and "wool" in kind):
        warmth = 3
    elif _LINED.search(kind) or _LINED.search(lining) or (
        _garment_terms(item.material) in {"wool", "fleece"}
    ):
        warmth = 2
    elif rain_shell or wind_shell or _LIGHT_JACKET.search(kind):
        warmth = 0
    else:
        warmth = 1
    return CommuteOuterwear(item, warmth, rain_shell, wind_shell)


def _commute_conditions(
    weather: WeatherData, preferences: UserPreference | None
) -> tuple[float, float, bool, bool]:
    cold_threshold, hot_threshold = _resolve_temp_thresholds(preferences)
    shift = _cold_comfort_shift(cold_threshold)
    apparent = weather.feels_like if weather.feels_like is not None else weather.temperature
    forecast = scoring_temp_range(weather)
    if forecast:
        apparent = min(apparent, forecast[0])
    wet = rain_likely(weather) or weather.precipitation_mm > 0 or bool(
        re.search(r"rain|drizzle|thunderstorm|sleet", weather.condition or "", re.IGNORECASE)
    )
    windy = weather.wind_speed >= _COMMUTE_WIND_KMH
    return apparent - shift, min(_COMMUTE_NO_JACKET, hot_threshold - shift), wet, windy


def _commute_jackets(
    jackets: list[CommuteOuterwear], weather: WeatherData, preferences: UserPreference | None
) -> tuple[list[CommuteOuterwear], bool, str]:
    temperature, warm_limit, wet, windy = _commute_conditions(weather, preferences)
    if temperature < _COMMUTE_DEEP_COLD:
        minimum, maximum = 4, 4
    elif temperature < 0:
        minimum, maximum = 3, 4
    elif temperature < _COMMUTE_WARM_JACKET:
        minimum, maximum = 2, 4
    elif temperature < _COMMUTE_OPTIONAL_JACKET:
        minimum, maximum = 0, 2
    else:
        minimum, maximum = 0, 1

    needs_layer = temperature < _COMMUTE_OPTIONAL_JACKET
    if temperature > warm_limit and not (wet or windy or needs_layer):
        return [], False, ""

    suitable = [jacket for jacket in jackets if minimum <= jacket.warmth <= maximum]
    if wet or windy:
        protected = [jacket for jacket in suitable if (jacket.rain_shell if wet else jacket.wind_shell)]
        if protected:
            return protected, True, ""
        protection = "rain" if wet else "wind"
        if not suitable:
            need = f"both warmth and {protection} protection" if minimum else f"{protection} protection"
            return [], False, f"No available jacket provides suitable {need} for the commute."
        return (
            suitable if needs_layer else [],
            needs_layer,
            f"No available jacket in this warmth range has confirmed {protection} protection.",
        )

    if needs_layer and not suitable:
        return [], False, "No available jacket meets the warmth needs of the commute."
    return suitable, needs_layer, ""


def _wear_factors(
    items: list[ClothingItem], preferences: UserPreference | None, today: date,
) -> dict[UUID, float]:
    avoid_days = DEFAULT_AVOID_REPEAT_DAYS
    if preferences and preferences.avoid_repeat_days is not None:
        avoid_days = preferences.avoid_repeat_days
    if avoid_days and preferences:
        if preferences.variety_level == "high":
            avoid_days = int(avoid_days * 1.5)
        elif preferences.variety_level == "low":
            avoid_days = max(1, int(avoid_days * 0.5))
    underuse = preferences.prefer_underused_items if preferences else DEFAULT_PREFER_UNDERUSED_ITEMS
    typical_wear = median(item.wear_count or 0 for item in items) if items and underuse else 0
    worn_dates = {item.id: item.last_worn_at for item in items if item.last_worn_at is not None}
    return {
        item.id: (
            (_recency_score(item, today, avoid_days, worn_dates) if avoid_days else 1.0)
            # Missing history is neutral. Exposure and exploration rotate new items
            # without granting them a permanent zero-wear advantage.
            * (_usage_score(item, typical_wear) if underuse and item.wear_count else 1.0)
        )
        for item in items
    }


def _rotating_shortlist(
    ranked: list[ClothingItem],
    fit: dict[UUID, float],
    wear: dict[UUID, float],
    limit: int,
    history: RotationHistory,
) -> list[ClothingItem]:
    if len(ranked) <= limit:
        return ranked

    floor = max(fit.values()) * _ROTATION_MIN_RELATIVE_FIT
    suitable = [item for item in ranked if fit[item.id] >= floor]
    anchors = (limit + 1) // 2
    rotation_size = limit // 3
    selected = suitable[:anchors]
    remaining = suitable[anchors:]
    rotation = sorted(
        remaining,
        key=lambda item: (history.appearances[item.id], -wear[item.id], -fit[item.id]),
    )[:rotation_size]
    selected.extend(rotation)
    rotation_ids = {item.id for item in rotation}
    selected.extend(sorted(
        (item for item in remaining if item.id not in rotation_ids),
        key=lambda item: (
            history.appearances[item.id],
            hashlib.blake2b(history.seed + item.id.bytes, digest_size=8).digest(),
        ),
    )[:limit - len(selected)])
    selected_ids = {item.id for item in selected}
    return [item for item in ranked if item.id in selected_ids]


def _structured_slots(
    profile: OccasionProfile,
    candidates: list[ClothingItem],
    weather: WeatherData,
    preferences: UserPreference | None,
    season: str,
    *,
    history: RotationHistory = _EMPTY_ROTATION_HISTORY,
    user_today: date | None = None,
    exclusions: CandidateExclusions | None = None,
    comfort: LayerComfort | None = None,
) -> tuple[dict[str, list[ClothingItem | None]], str]:
    slots: dict[str, list[ClothingItem | None]] = {slot: [] for slot in _STRUCTURED_SLOT_LIMITS}
    eligible_counts = dict.fromkeys(slots, 0)
    indoor: dict[str, list[ClothingItem]] = {"top": [], "bottom": [], "footwear": []}
    alternative_bottoms: dict[str, list[ClothingItem]] = {"overalls": [], "suit": []}
    dressier: dict[str, list[ClothingItem]] = {"top": [], "bottom": []}
    jacket_options = []
    layer_options = []
    comfort = comfort or _layer_comfort(weather, preferences)
    conditions = _commute_conditions(weather, preferences) if profile.commute else None
    wet = bool(conditions and conditions[2])
    for item in candidates:
        slot = _structured_indoor_slot(profile, item)
        layer_kind = _midlayer_kind(profile, item)
        if layer_kind:
            layer_options.append((item, layer_kind))
        if slot:
            kind = (item.type or "").lower()
            if kind in alternative_bottoms:
                if not _tailoring_weather_ok(item, comfort):
                    if exclusions is not None:
                        exclusions.add("weather", item.type)
                    continue
                alternative_bottoms[kind].append(item)
            elif _tailoring_only_slot(profile, item):
                dressier[slot].append(item)
            else:
                if slot == "footwear" and profile.name == "formal" and not _tailored_shoe_weather(
                    item, comfort, wet,
                ):
                    if exclusions is not None:
                        exclusions.add("weather", item.type)
                    continue
                indoor[slot].append(item)
            eligible_counts[slot] += 1
        elif (item.type or "").lower() in _OUTERWEAR_TYPES and profile.commute:
            jacket_options.append(_commute_outerwear(item))
        elif exclusions is not None and not layer_kind:
            category = _candidate_slot(item.type)
            unknown_footwear = category == "footwear" and not _footwear_category(item)
            reason = "classification" if category == "other" or unknown_footwear else "occasion"
            exclusions.add(reason, item.type)

    today = user_today or weather.timestamp.date()

    def shortlist(garments: list[ClothingItem], limit: int) -> list[ClothingItem]:
        fit = {
            item.id: prod(_fit_factors(item, weather, profile.ranking_occasion, season, preferences, None))
            for item in garments
        }
        wear = _wear_factors(garments, preferences, today)
        ranked = sorted(garments, key=lambda item: (-fit[item.id], -wear[item.id]))
        return _rotating_shortlist(ranked, fit, wear, limit, history)

    for slot, garments in indoor.items():
        slots[slot] = shortlist(garments, _STRUCTURED_SLOT_LIMITS[slot])
    for garments in alternative_bottoms.values():
        slots["bottom"].extend(shortlist(garments, _ALTERNATIVE_POOL_LIMIT))
    for slot, garments in dressier.items():
        slots[slot].extend(shortlist(garments, _ALTERNATIVE_POOL_LIMIT))

    layers = []
    blazers = []
    for layer, kind in layer_options:
        if any(
            _compatible_midlayer(profile, top, layer, comfort, kind=kind)
            for top in slots["top"]
        ):
            (blazers if kind == "blazer" else layers).append(layer)
    eligible_counts["midlayer"] = len(layers) + len(blazers)
    slots["midlayer"] = [
        None, *shortlist(layers, _STRUCTURED_SLOT_LIMITS["midlayer"]),
        *shortlist(blazers, _ALTERNATIVE_POOL_LIMIT),
    ]
    if profile.name == "elevated social" and (alternative_bottoms["suit"] or blazers):
        dress_shoes = [
            shoe for shoe in indoor["footwear"]
            if _footwear_category(shoe) == "dress" and _tailored_shoe_weather(shoe, comfort, wet)
        ]
        # The casual footwear shortlist can rank every dress shoe below its
        # suitability floor. Keep a small, rotated pool for the tailored looks.
        retained = {shoe.id for shoe in slots["footwear"]}
        slots["footwear"].extend(
            shoe for shoe in shortlist(dress_shoes, 2) if shoe.id not in retained
        )
    logger.info(
        "Structured %s indoor layers rejected before shortlist=%d",
        profile.name, len(layer_options) - eligible_counts["midlayer"],
    )

    if profile.optional_footwear:
        slots["footwear"].insert(0, None)
    if not profile.commute:
        slots["outerwear"] = [None]
        _log_structured_pool_counts(profile.name, eligible_counts, slots)
        if exclusions is not None:
            exclusions.log(profile.name)
        return slots, ""

    eligible, required, note = _commute_jackets(jacket_options, weather, preferences)

    jackets = [option.item for option in eligible]
    fit = {
        item.id: (
            _weather_score(item, weather, preferences)
            * _season_score(item, season, weather, preferences)
            * _preference_score(item, preferences, None)
        )
        for item in jackets
    }
    ranked_jackets = sorted(jackets, key=lambda item: (-fit[item.id], item.last_worn_at or date.min))
    eligible_counts["outerwear"] = len(jackets)
    slots["outerwear"] = _rotating_shortlist(
        ranked_jackets, fit, _wear_factors(jackets, preferences, today),
        _STRUCTURED_SLOT_LIMITS["outerwear"], history,
    )
    if not required:
        slots["outerwear"].append(None)
    _log_structured_pool_counts(profile.name, eligible_counts, slots)
    if exclusions is not None:
        jacket_ids = {item.id for item in jackets}
        for option in jacket_options:
            if option.item.id not in jacket_ids:
                exclusions.add("weather", option.item.type)
        exclusions.log(profile.name)
        apparent, _, wet, windy = conditions
        logger.info(
            "Structured %s commute adjusted_apparent_c=%.1f wet=%s windy=%s "
            "required=%s protection_gap=%s",
            profile.name, apparent, wet, windy, required, bool(note),
        )
    return slots, note


def _log_structured_pool_counts(
    profile: str, eligible: dict[str, int], slots: dict[str, list[ClothingItem | None]]
) -> None:
    retained = {slot: sum(item is not None for item in items) for slot, items in slots.items()}
    logger.info("Structured %s candidate pools eligible=%s retained=%s", profile, eligible, retained)


@dataclass(frozen=True)
class StructuredBatch:
    pools: dict[str, tuple[bytes | None, ...]]
    outfits: set[bytes]
    garments: set[bytes]


# Bounded, process-local telemetry. Rotation itself uses persisted suggestion records.
_STRUCTURED_RECENT: OrderedDict[tuple[UUID, str], StructuredBatch] = OrderedDict()
_STRUCTURED_RECENT_LIMIT = 128


def _log_structured_repeats(
    user_id: UUID,
    profile: str,
    slots: dict[str, list[ClothingItem | None]],
    outfits: list[tuple[dict, list[UUID]]],
) -> None:
    def fingerprint(item_id: UUID) -> bytes:
        return hashlib.blake2b(item_id.bytes, digest_size=12).digest()

    pools = {
        slot: tuple(fingerprint(item.id) if item is not None else None for item in items)
        for slot, items in slots.items()
    }
    combinations = [
        (hashlib.sha256(b"".join(sorted(item_id.bytes for item_id in ids))).digest(),
         bool(data["_ai_model"]))
        for data, ids in outfits
    ]
    key = (user_id, profile)
    previous = _STRUCTURED_RECENT.get(key)
    garments = {fingerprint(item_id) for _, ids in outfits for item_id in ids}
    if previous:
        model_repeats = sum(digest in previous.outfits and model for digest, model in combinations)
        fallback_repeats = sum(digest in previous.outfits and not model for digest, model in combinations)
        overlaps = {}
        introduced = {}
        for slot, items in pools.items():
            current = set(items) - {None}
            prior = set(previous.pools[slot]) - {None}
            overlaps[slot] = len(current & prior)
            introduced[slot] = len(current - prior)
        logger.info(
            "Structured %s previous request same_ordered_pool=%s model_repeats=%d fallback_repeats=%d "
            "pool_overlap=%s new_candidates=%s unique_garments_across_batches=%d",
            profile, pools == previous.pools, model_repeats, fallback_repeats,
            overlaps, introduced, len(garments | previous.garments),
        )
    _STRUCTURED_RECENT[key] = StructuredBatch(pools, {digest for digest, _ in combinations}, garments)
    _STRUCTURED_RECENT.move_to_end(key)
    if len(_STRUCTURED_RECENT) > _STRUCTURED_RECENT_LIMIT:
        _STRUCTURED_RECENT.popitem(last=False)


def _structured_label(item: ClothingItem) -> str:
    fit = (item.tags or {}).get("fit")
    terms = [
        item.subtype or item.type,
        ", ".join(item.colors or []) or item.primary_color,
        item.material,
        item.pattern if item.pattern != "solid" else None,
        f"{fit} fit" if fit in FITS else None,
    ]
    return ", ".join(term for term in terms if term)


class StructuredLook(NamedTuple):
    top: str
    bottom: str
    footwear: str
    outerwear: str
    midlayer: str

    @property
    def indoor(self) -> tuple[str, str, str, str]:
        return self.top, self.bottom, self.footwear, self.midlayer


def _structured_selection(
    raw: object, slots: tuple[str, ...], valid: dict[tuple, tuple[str, ...]], count: int
) -> tuple[list[StructuredLook], int]:
    if not isinstance(raw, dict) or not isinstance(raw.get("outfits"), list):
        return [], 0
    selected = []
    rejected = 0
    for outfit in raw["outfits"][:count]:
        if (
            not isinstance(outfit, dict)
            or outfit.keys() != set(slots)
            or not all(isinstance(value, str) for value in outfit.values())
        ):
            rejected += 1
            continue
        look = StructuredLook(**outfit)
        if look.outerwear in valid.get(look.indoor, ()) and look not in selected:
            selected.append(look)
        else:
            rejected += 1
    return selected, rejected


def _silhouette_for(bottom: ClothingItem, layer_kind: str | None) -> Silhouette:
    if bottom.type == "suit":
        return _SUIT
    if bottom.type == "overalls":
        return _OVERALLS
    return _TAILORED if layer_kind == "blazer" else _SEPARATES


def _tailored_shoe_weather(shoe: ClothingItem, comfort: LayerComfort, wet: bool) -> bool:
    terms = _garment_terms(shoe.subtype, shoe.material)
    if (wet or comfort.coolest < 4.4) and _OPEN_FOOTWEAR.search(terms):
        return False
    return not (wet and shoe.material in {"suede", "canvas"} and not _RAIN_SHELL.search(terms))


def _compatible_silhouette(
    shape: Silhouette,
    profile: OccasionProfile,
    top: ClothingItem,
    bottom: ClothingItem,
    shoe: ClothingItem | None,
    layer_kind: str | None,
    comfort: LayerComfort,
    wet: bool,
) -> bool:
    if shape not in profile.silhouettes:
        return False
    if shape.indoor_layer == "none" and layer_kind is not None:
        return False
    if shape.indoor_layer == "optional" and layer_kind == "blazer":
        return False
    if shape in {_SEPARATES, _OVERALLS} and (
        _tailoring_only_slot(profile, top) or _tailoring_only_slot(profile, bottom)
    ):
        return False
    if shape == _SEPARATES:
        # Keep the existing dress-shoe pairing rule for Elevated Social separates.
        return shoe is None or _footwear_category(shoe) != "dress" or (
            top.type in {"shirt", "polo", "blouse", "sweater"}
            and bottom.type == "pants"
            and (_SMART_SHOE_BOTTOM.search(_garment_terms(bottom.subtype)) or bottom.formality == "business-casual")
        )
    if not shoe or not _tailored_shoe_weather(shoe, comfort, wet):
        return False
    if shape == _OVERALLS:
        return (
            _tailoring_weather_ok(bottom, comfort)
            and _footwear_category(shoe) == "casual"
            and top.type in {"t-shirt", "top", "shirt", "polo", "blouse", "sweater"}
            and _indoor_warmth(top) < 3
            and (top.tags or {}).get("fit") != "oversized"
            and (not layer_kind or layer_kind in {"open shirt", "cardigan", "zip hoodie", "zip sweatshirt"})
        )
    if shape == _SUIT:
        return (
            _tailoring_weather_ok(bottom, comfort)
            and _tailoring_weather_ok(top, comfort)
            and _footwear_category(shoe) == "dress"
            and (
                _is_dress_shirt(top)
                or (profile.name != "formal" and _polished_top(top) and top.type in {"polo", "sweater"})
            )
        )
    if profile.name == "formal":
        return _is_dress_trousers(bottom) and _is_dress_shirt(top) and _footwear_category(shoe) == "dress"
    if bottom.type == "jeans":
        return not _DISTRESSED_DENIM.search(_garment_terms(bottom.subtype)) and _footwear_category(shoe) == "casual"
    if bottom.type != "pants":
        return False
    return _footwear_category(shoe) != "dress" or _is_dress_trousers(bottom) or bool(
        _SMART_SHOE_BOTTOM.search(_garment_terms(bottom.subtype))
    )


def _structured_combinations(
    options: dict[str, dict[str, ClothingItem | None]],
    profile: OccasionProfile,
    comfort: LayerComfort,
    *, wet: bool = False,
) -> tuple[dict[tuple, tuple[str, ...]], int]:
    bottoms = {
        key: item for key, item in options["bottom"].items()
        if item is not None and _structured_indoor_slot(profile, item) == "bottom"
    }
    shoes = {
        key: item for key, item in options["footwear"].items()
        if (item is None and profile.optional_footwear)
        or (item is not None and _structured_indoor_slot(profile, item) == "footwear")
    }
    pairings: dict[str, dict[str, tuple[str, ...]]] = {}
    rejected_layers = 0
    layer_kinds = {
        key: _midlayer_kind(profile, item) for key, item in options["midlayer"].items()
        if item is not None
    }
    for top_key, top in options["top"].items():
        pairs = {}
        if _structured_indoor_slot(profile, top) != "top":
            pairings[top_key] = pairs
            continue
        for layer_key, layer in options["midlayer"].items():
            if layer is not None and (
                not layer_kinds[layer_key]
                or not _compatible_midlayer(profile, top, layer, comfort, kind=layer_kinds[layer_key])
            ):
                rejected_layers += 1
                continue
            jackets = tuple(
                key for key in options["outerwear"]
                if key == "none" or key not in (top_key, layer_key)
            )
            if jackets:
                pairs[layer_key] = jackets
            elif layer is not None:
                rejected_layers += 1
        pairings[top_key] = pairs

    result = {}
    for top, bottom, footwear in product(options["top"], bottoms, shoes):
        for layer, jackets in pairings[top].items():
            kind = layer_kinds.get(layer)
            shape = _silhouette_for(bottoms[bottom], kind)
            if _compatible_silhouette(
                shape, profile, options["top"][top], bottoms[bottom], shoes[footwear], kind, comfort, wet,
            ):
                result[top, bottom, footwear, layer] = jackets
    return result, rejected_layers


def _choose_structured_batch(
    combinations: list[StructuredLook],
    proposed: list[StructuredLook],
    number_map: dict[int, UUID],
    history: RotationHistory,
    count: int,
    preferred_bottoms: set[str],
    profile: str,
    layer_target: int = 0,
    *,
    covering_layers: frozenset[str] = frozenset(),
    knits_to_layer: frozenset[str] = frozenset(),
    lower_body_shapes: dict[str, Silhouette] | None = None,
    blazer_layers: frozenset[str] = frozenset(),
) -> list[StructuredLook]:
    lower_body_shapes = lower_body_shapes or {}
    shapes = {
        look: lower_body_shapes.get(look.bottom, _TAILORED if look.midlayer in blazer_layers else _SEPARATES)
        for look in combinations
    }
    has_separates = _SEPARATES in shapes.values()
    model_order = {look: index for index, look in enumerate(proposed)}
    indoor = {
        look: frozenset(number_map[int(key)] for key in look.indoor if key != "none")
        for look in combinations
    }
    visible_tops = {
        look: (
            look.bottom if shapes[look] in {_SUIT, _OVERALLS}
            else look.midlayer if look.midlayer in covering_layers or look.midlayer in blazer_layers
            else look.top
        )
        for look in combinations
    }
    cores = {
        look: frozenset(
            number_map[int(key)]
            for key in (look.top if shapes[look] == _OVERALLS else visible_tops[look], look.bottom, look.footwear)
            if key != "none"
        )
        for look in combinations
    }
    selected: list[StructuredLook] = []
    used_indoor: set[frozenset[UUID]] = set()
    used_cores: set[frozenset[UUID]] = set()
    used_tops: Counter[str] = Counter()
    used_shapes: Counter[Silhouette] = Counter()
    recent_repeats = 0
    max_shared = 0
    layered = 0

    def rank(look: StructuredLook) -> tuple:
        pieces, core = indoor[look], cores[look]
        shared = [len(core & cores[prior]) for prior in selected]
        return (
            pieces in used_indoor,
            pieces in history.indoor_outfits,
            core in used_cores,
            used_tops[visible_tops[look]],
            profile == "formal" and core in history.core_outfits,
            profile == "formal" and shapes[look] != _SUIT,
            max(shared, default=0),
            sum(shared),
            core in history.core_outfits,
            look not in model_order,
            history.appearances[number_map[int(visible_tops[look])]],
            bool(preferred_bottoms) and look.bottom not in preferred_bottoms,
            look.midlayer == "none" and look.top in knits_to_layer,
            (look.midlayer != "none") != (layered < layer_target),
            model_order.get(look, len(proposed)),
        )

    while len(selected) < count:
        choice = min((
            look for look in combinations
            if look not in selected and (
                not has_separates or shapes[look].batch_limit_with_separates is None
                or used_shapes[shapes[look]] < shapes[look].batch_limit_with_separates
            )
        ), key=rank, default=None)
        if choice is None:
            break
        pieces, core = indoor[choice], cores[choice]
        max_shared = max([max_shared, *(len(core & cores[prior]) for prior in selected)])
        recent_repeats += pieces in history.indoor_outfits
        layered += choice.midlayer != "none"
        used_indoor.add(pieces)
        used_cores.add(core)
        used_tops[visible_tops[choice]] += 1
        used_shapes[shapes[choice]] += 1
        selected.append(choice)

    indoor_repeats = len(selected) - len(used_indoor)
    top_reuses = len(selected) - len(used_tops)
    model_replaced = sum(look not in selected for look in proposed)
    logger.info(
        "Structured %s diversity unique_tops=%d unique_bases=%d unique_indoor=%d unique_core=%d max_shared_indoor=%d "
        "recent_indoor_repeats=%d within_batch_indoor_repeats=%d top_reuses=%d "
        "valid_model=%d model_replaced=%d layered=%d unlayered=%d diversity_relaxed=%s",
        profile, len(used_tops), len({look.top for look in selected}), len(used_indoor),
        len(used_cores), max_shared, recent_repeats,
        indoor_repeats, top_reuses, len(proposed), model_replaced, layered, len(selected) - layered,
        bool(recent_repeats or indoor_repeats or top_reuses),
    )
    logger.info(
        "Structured %s silhouettes=%s capped_batch=%s",
        profile, {shape.name: size for shape, size in used_shapes.items()}, len(selected) < count,
    )
    return selected


async def _structured_generate(
    ai_service: AIService,
    endpoint: AIEndpointConfig,
    profile: OccasionProfile,
    slots: dict[str, list[ClothingItem | None]],
    weather: WeatherData,
    preferences_text: str,
    commute_note: str,
    count: int,
    *,
    prefer_shorts: bool = False,
    history: RotationHistory = _EMPTY_ROTATION_HISTORY,
    comfort: LayerComfort | None = None,
) -> tuple[list[dict], dict[int, UUID]]:
    start = time.monotonic()
    for slot, items in slots.items():
        if not items:
            missing = slot
            if profile.name == "formal":
                missing = {
                    "top": "dress shirt",
                    "bottom": "complete suit or dress trousers",
                    "footwear": "dress footwear suitable for the weather",
                }.get(slot, slot)
            raise AIRecommendationError(
                f"No available {profile.name} {missing} to complete this outfit.",
                code="OUTFIT_INCOMPLETE",
            )

    number_map = {}
    item_numbers = {}
    options = {}
    for slot in _STRUCTURED_SLOT_LIMITS:
        items = slots[slot]
        choices = {}
        for item in items:
            if item is None:
                choices["none"] = None
            else:
                number = item_numbers.setdefault(item.id, len(item_numbers) + 1)
                number_map[number] = item.id
                choices[str(number)] = item
        options[slot] = choices

    comfort = comfort or _layer_comfort(weather, None)
    wet = profile.commute and _commute_conditions(weather, None)[2]
    planning_started = time.monotonic()
    allowed, rejected_layers = _structured_combinations(options, profile, comfort, wet=wet)
    if not allowed:
        raise AIRecommendationError(
            "No complete formal outfit is available. A dress shirt and dress footwear need "
            "a weather-suitable complete suit or a dress blazer with dress trousers."
            if profile.name == "formal" else
            f"No available {profile.name} footwear pairs with the eligible tops and bottoms.",
            code="OUTFIT_INCOMPLETE",
        )

    lower_body_shapes = {
        key: _SILHOUETTES[item.type] for key, item in options["bottom"].items()
        if item.type in {"overalls", "suit"}
    }
    blazer_layers = frozenset(
        key for key, item in options["midlayer"].items() if item is not None and item.type == "blazer"
    )
    shape_counts = Counter(
        lower_body_shapes.get(bottom, _TAILORED if layer in blazer_layers else _SEPARATES)
        for _, bottom, _, layer in allowed
    )
    if shape_counts[_SEPARATES] and any(shape.batch_limit_with_separates for shape in shape_counts):
        count = min(count, sum(
            min(size, shape.batch_limit_with_separates or size) for shape, size in shape_counts.items()
        ))
    # Score one representative jacket per indoor choice. Model-picked jackets stay
    # eligible, and alternate jackets need enumeration only in a very small wardrobe.
    combinations = [
        StructuredLook(top, bottom, shoe, jackets[0], layer)
        for (top, bottom, shoe, layer), jackets in allowed.items()
    ]
    count = min(count, 3, sum(map(len, allowed.values())))
    if len(combinations) < count:
        combinations.extend(
            StructuredLook(top, bottom, shoe, jacket, layer)
            for (top, bottom, shoe, layer), jackets in allowed.items()
            for jacket in jackets[1:]
        )

    indoors = ("top", "bottom", "footwear", "midlayer")
    for slot, used_ids in zip(indoors, zip(*allowed, strict=True), strict=True):
        used = set(used_ids)
        options[slot] = {key: item for key, item in options[slot].items() if key in used}
    used_jackets = {key for jackets in allowed.values() for key in jackets}
    options["outerwear"] = {
        key: item for key, item in options["outerwear"].items() if key in used_jackets
    }
    logger.info(
        "Structured %s combinations planned indoor=%d candidates=%d layer_pair_rejections=%d in %.3fs",
        profile.name, len(allowed), len(combinations), rejected_layers, time.monotonic() - planning_started,
    )

    # Assign IDs and build fallback combinations in suitability order. Only the
    # presented catalog changes order, so an ID always resolves to the same garment.
    for slot in indoors:
        choices = options[slot]
        actual = iter(sorted(
            (key for key in choices if key != "none"),
            key=lambda key: history.appearances[number_map[int(key)]],
        ))
        options[slot] = {
            key: choices[key]
            for key in ("none" if key == "none" else next(actual) for key in choices)
        }

    properties = {slot: {"type": "string", "enum": list(choices)} for slot, choices in options.items()}
    schema = {
        "type": "object",
        "properties": {
            "outfits": {
                "type": "array", "minItems": count, "maxItems": count,
                "items": {
                    "type": "object", "properties": properties,
                    "required": list(properties), "additionalProperties": False,
                },
            }
        },
        "required": ["outfits"],
        "additionalProperties": False,
    }
    empty_labels = {"footwear": "no shoes indoors", "outerwear": "no jacket", "midlayer": "no indoor layer"}
    catalog = {
        slot: {key: _structured_label(item) if item is not None else empty_labels[slot]
               for key, item in choices.items()}
        for slot, choices in options.items()
    }
    for key, shape in lower_body_shapes.items():
        if key in catalog["bottom"]:
            label = "complete matching suit" if shape == _SUIT else "overalls"
            catalog["bottom"][key] = f"{label}, {catalog['bottom'][key]}"
    layer_kinds = {}
    for key, item in options["midlayer"].items():
        if item is not None:
            kind = _midlayer_kind(profile, item)
            layer_kinds[key] = kind
            catalog["midlayer"][key] = f"{kind}, {catalog['midlayer'][key]}"
    covering_layers = frozenset(key for key, kind in layer_kinds.items() if kind in _CLOSED_LAYER_KINDS)
    knits_to_layer = frozenset(
        key for key, kind in layer_kinds.items() if kind == "pullover" and key in options["top"]
    )

    layer_target = comfort.suggested_layers(count)
    if not profile.commute:
        layer_target = min(layer_target, 1)
    layer_guidance = ""
    if len(options["midlayer"]) > 1:
        layer_guidance = (
            " The base top is required, including under a sweatshirt or hoodie. "
            "The midlayer may be none. Never reuse an ID."
        )
        if knits_to_layer:
            layer_guidance += " Prefer crewneck or V-neck knits over a shirt when practical."
        if layer_target:
            layer_guidance += " For cool conditions, include some layered looks and simple alternatives."
    jacket_guidance = " Vary jackets only when equally practical for the commute." if profile.commute else ""
    preferred_bottoms = set()
    for key, item in options["bottom"].items():
        if item is not None and _regular_shorts(item):
            if item.subtype:
                catalog["bottom"][key] = f"shorts, {catalog['bottom'][key]}"
            if prefer_shorts:
                preferred_bottoms.add(key)
    shorts_guidance = (
        " Prefer regular shorts for the heat where they suit the outfit."
        if preferred_bottoms else ""
    )
    silhouette_guidance = ""
    if shape_counts[_SUIT]:
        silhouette_guidance += " A complete suit goes in bottom with a dressy top, dress shoes and no midlayer."
    if shape_counts[_TAILORED]:
        silhouette_guidance += " A blazer goes in midlayer with a polished top and trousers or suitable jeans."
        if profile.name == "formal":
            silhouette_guidance += " For Formal, use dress trousers with the blazer."
    if shape_counts[_OVERALLS]:
        silhouette_guidance += " Overalls take the bottom slot. Use a slim or regular top and an open layer or none."
    if shape_counts[_SEPARATES] and (shape_counts[_OVERALLS] or shape_counts[_SUIT]):
        silhouette_guidance += " Use at most one overalls or suit outfit when ordinary separates are available."
    prompt = (
        f"Choose {count} distinct {profile.name} outfits by ID. {profile.guidance} "
        "Use one choice per slot. Favor understated color coordination with one intentional detail. "
        "Use texture, pattern and proportion. Respect explicit preferences. "
        "Use different tops and vary bottoms and footwear when practical."
        f"{jacket_guidance}{shorts_guidance}{layer_guidance}{silhouette_guidance} Return only the JSON selections.\n"
        f"Feels like {weather.feels_like} C, {weather.condition}.\n"
        f"{preferences_text}\n{json.dumps(catalog, ensure_ascii=False, separators=(',', ':'))}"
    )
    body = {
        "model": endpoint.text_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": 0.4,
        "reasoning_effort": "none",
        "max_tokens": 320,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "occasion_outfits", "strict": True, "schema": schema},
        },
    }

    logger.info(
        "Structured %s catalog: %s",
        profile.name,
        {slot: sum(item is not None for item in choices.values()) for slot, choices in options.items()},
    )
    proposed = []
    model_rejected = 0
    try:
        async with asyncio.timeout(_STRUCTURED_INFERENCE_TIMEOUT):
            async with httpx.AsyncClient(timeout=_STRUCTURED_INFERENCE_TIMEOUT) as client:
                response = await client.post(
                    endpoint.url.rstrip("/") + "/chat/completions",
                    json=body,
                    headers=ai_service._get_headers(),
                )
                response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        proposed, model_rejected = _structured_selection(
            json.loads(content), tuple(options), allowed, count,
        )
    except (httpx.HTTPError, TimeoutError, ValueError, TypeError, KeyError, IndexError) as exc:
        logger.warning("Structured %s inference failed (%s)", profile.name, type(exc).__name__)

    selection_started = time.monotonic()
    selected = _choose_structured_batch(
        list(dict.fromkeys([*combinations, *proposed])),
        proposed, number_map, history, count, preferred_bottoms, profile.name, layer_target,
        covering_layers=covering_layers, knits_to_layer=knits_to_layer,
        lower_body_shapes=lower_body_shapes, blazer_layers=blazer_layers,
    )
    logger.info(
        "Structured %s combinations ranked model_rejected=%d in %.3fs",
        profile.name, model_rejected, time.monotonic() - selection_started,
    )
    model_count = sum(selection in proposed for selection in selected)

    outfits = []
    for selection in selected:
        garments = [options[slot][key] for slot, key in zip(options, selection, strict=True)]
        top, bottom, footwear, outerwear, midlayer = [
            item.name or _structured_label(item) if item is not None else None for item in garments
        ]
        shape = lower_body_shapes.get(
            selection.bottom, _TAILORED if selection.midlayer in blazer_layers else _SEPARATES,
        )
        visible_top = midlayer if selection.midlayer in covering_layers or shape == _TAILORED else top
        highlights = [f"{visible_top} paired with {bottom}."]
        style_note = f"Pair {top} with {bottom}."
        if outerwear:
            highlights.append(f"{footwear} with {outerwear} for the commute.")
            style_note = f"Wear {outerwear} for the commute and remove it indoors."
        elif footwear:
            highlights.append(f"Finish with {footwear}.")
        if midlayer:
            highlights.append(f"{midlayer} over {top}.")
            layer_kind = layer_kinds[selection.midlayer]
            if layer_kind in _OPEN_LAYER_KINDS:
                style_note = f"Wear {midlayer} open over {top}."
            else:
                style_note = f"Layer {midlayer} over {top}."
            if outerwear:
                style_note += f" Remove {outerwear} indoors."
        if shape == _OVERALLS:
            style_note = f"Wear {top} under {bottom}."
            if midlayer:
                style_note += f" Wear {midlayer} open over the overalls."
        if shape == _SUIT:
            style_note = f"Wear {top} with {bottom} and {footwear}."
        if shape in {_SUIT, _OVERALLS} and outerwear:
            style_note += f" Wear {outerwear} for the commute and remove it indoors."
        if commute_note:
            style_note = f"{style_note} {commute_note}"
        layers = {
            role: str(number_map[int(key)])
            for role, key in (
                ("base", selection.top), ("midlayer", selection.midlayer), ("outerwear", selection.outerwear),
            )
            if key != "none"
        }
        outfits.append({
            "items": [int(key) for key in selection if key != "none"],
            "layers": layers,
            "headline": f"{bottom} with {top}" if shape in {_SUIT, _OVERALLS} else f"{visible_top} & {bottom}",
            "highlights": highlights,
            "styling_tip": style_note,
            "_ai_model": endpoint.text_model if selection in proposed else None,
            "_ai_endpoint": endpoint.name if selection in proposed else None,
            "_silhouette": shape.name,
        })

    logger.info(
        "Structured %s generation completed: %s outfits (%s model, %s deterministic) in %.1fs",
        profile.name, len(outfits), model_count, len(outfits) - model_count, time.monotonic() - start,
    )
    return outfits, number_map
