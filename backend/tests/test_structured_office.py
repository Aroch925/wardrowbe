import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.models.item import ClothingItem, ItemStatus
from app.models.outfit import Outfit, TimeOfDay
from app.models.preference import UserPreference
from app.models.user import User
from app.services import recommendation_service as recommendations
from app.services.ai_service import AIEndpointConfig
from app.services.weather_service import WeatherData


OFFICE = recommendations._structured_profile("office")


def garment(item_type, subtype=None, **kwargs):
    return ClothingItem(
        id=uuid4(),
        type=item_type,
        subtype=subtype,
        image_path="test.jpg",
        status=ItemStatus.ready,
        **kwargs,
    )


def weather(feels_like, *, rain=0, wind=0, condition="cloudy", **kwargs):
    return WeatherData(
        temperature=feels_like,
        feels_like=feels_like,
        humidity=50,
        precipitation_chance=rain,
        precipitation_mm=0,
        wind_speed=wind,
        condition=condition,
        condition_code=0,
        is_day=True,
        uv_index=0,
        timestamp=datetime.now(UTC),
        **kwargs,
    )


@pytest.fixture
def jackets():
    return {
        "heavy": garment("jacket", "3-in-1 Winter Jacket", season=["winter"], style=["sporty"]),
        "down": garment("jacket", "puffer", material="polyester", season=["winter"]),
        "wool": garment("jacket", "bomber", material="wool"),
        "sherpa": garment("jacket", "Trucker", material="cotton", ai_description="Sherpa-lined."),
        "light": garment("jacket", "Harrington", material="cotton"),
        "shell": garment("jacket", "waterproof", material="polyester"),
    }


@pytest.mark.parametrize(
    "temperature,rain,wind,expected,optional",
    [
        (-12, 0, 0, {"heavy"}, False),
        (-4, 0, 0, {"heavy", "down"}, False),
        (4, 0, 0, {"heavy", "down", "wool", "sherpa"}, False),
        (10, 0, 0, {"wool", "sherpa", "light", "shell"}, False),
        (15, 0, 0, {"light", "shell"}, True),
        (22, 0, 0, set(), True),
        (22, 75, 0, {"shell"}, False),
        (22, 0, 40, {"shell"}, False),
    ],
)
def test_outerwear_across_weather(jackets, temperature, rain, wind, expected, optional):
    slots, note = recommendations._structured_slots(
        OFFICE,
        list(jackets.values()), weather(temperature, rain=rain, wind=wind), None, "winter"
    )
    assert set(slots["outerwear"]) - {None} == {jackets[key] for key in expected}
    assert (None in slots["outerwear"]) is optional
    assert note == ""


def test_rain_without_warm_waterproof_jacket_reports_the_gap(jackets):
    slots, note = recommendations._structured_slots(
        OFFICE,
        list(jackets.values()), weather(4, condition="rainy"), None, "winter"
    )
    assert set(slots["outerwear"]) == {jackets[key] for key in ("heavy", "down", "wool", "sherpa")}
    assert "rain protection" in note


def test_no_outerwear_available_reports_why(jackets):
    slots, note = recommendations._structured_slots(
        OFFICE,
        [jackets["light"]], weather(-13), None, "winter"
    )
    assert slots["outerwear"] == [None]
    assert "warmth" in note
    slots, note = recommendations._structured_slots(
        OFFICE,
        [jackets["light"]], weather(22, rain=90), None, "spring"
    )
    assert slots["outerwear"] == [None]
    assert "rain protection" in note


def test_outerwear_uses_explicit_temperature_preference_and_cool_commute(jackets):
    items = list(jackets.values())
    cold_sensitive = UserPreference(cold_threshold=10, temperature_sensitivity="high")
    slots, _ = recommendations._structured_slots(OFFICE, items, weather(15), cold_sensitive, "winter")
    assert None not in slots["outerwear"]
    slots, _ = recommendations._structured_slots(
        OFFICE,
        items, weather(20, window_min=4, window_max=23), None, "winter"
    )
    assert jackets["wool"] in slots["outerwear"]
    assert jackets["light"] not in slots["outerwear"]


def test_metadata_controls_office_eligibility_even_after_renames():
    sweater = garment("sweater", name="Test A")
    polo = garment("polo", name="Test B")
    jeans = garment("jeans")
    chinos = garment("pants", "Chinos")
    sweatpants = garment("pants", "Sweat Pants")
    sneaker = garment("shoes", "sneakers")
    boot = garment("boots", "ankle")
    dress_shoes = garment("shoes", "dress shoes")
    running = garment("sneakers", ai_description="Mesh running shoes.")
    sporty_sneaker = garment(
        "sneakers", style=["sporty"], ai_description="A slip-on for running errands."
    )
    suit = garment("suit")
    winter = garment("jacket", "puffer", name="Ordinary synthetic label")
    items = [
        sweater, polo, jeans, chinos, sweatpants, sneaker, boot, dress_shoes,
        running, sporty_sneaker, suit, winter,
    ]
    slots, _ = recommendations._structured_slots(OFFICE, items, weather(-2), None, "winter")
    assert set(slots["top"]) == {sweater, polo}
    assert set(slots["bottom"]) == {jeans, chinos}
    assert set(slots["footwear"]) == {sneaker, boot, sporty_sneaker}
    assert slots["outerwear"] == [winter]
    winter.name = "Something entirely different"
    renamed, _ = recommendations._structured_slots(OFFICE, items, weather(-2), None, "winter")
    assert renamed == slots


@pytest.fixture
def endpoint():
    return AIEndpointConfig("http://ollama:11434/v1", text_model="gemma4:e2b")


def install_ollama_response(monkeypatch, build_response):
    response = MagicMock()

    async def post(url, *, json: dict, headers):
        response.json.return_value = build_response(json)
        return response

    client = AsyncMock()
    client.__aenter__.return_value = client
    client.post.side_effect = post
    monkeypatch.setattr(recommendations.httpx, "AsyncClient", lambda **kwargs: client)
    return client


@pytest.mark.asyncio
async def test_schema_and_descriptions_follow_validated_selection(monkeypatch, endpoint, jackets):
    first, second = garment("shirt", name="First top"), garment("polo", name="Second top")
    jeans, shoes = garment("jeans", name="Test jeans"), garment("sneakers", name="Test shoes")
    slots = {
        "top": [first, second],
        "bottom": [jeans],
        "footwear": [shoes],
        "outerwear": [jackets["wool"], jackets["sherpa"], None],
        "midlayer": [None],
    }
    jackets["sherpa"].name = "Test lined jacket"

    def response(body):
        array = body["response_format"]["json_schema"]["schema"]["properties"]["outfits"]
        assert array["minItems"] == array["maxItems"] == 3
        assert set(array["items"]["properties"]["outerwear"]["enum"]) == {"5", "6", "none"}
        assert array["items"]["additionalProperties"] is False
        outfits = [
            {"top": "2", "bottom": "3", "footwear": "4", "outerwear": "6", "midlayer": "none"},
            {"top": "2", "bottom": "3", "footwear": "4", "outerwear": "6", "midlayer": "none"},
            {"top": "1", "bottom": "3", "footwear": "999", "outerwear": "none", "midlayer": "none"},
        ]
        return {"choices": [{"message": {"content": json.dumps({"outfits": outfits})}}]}

    install_ollama_response(monkeypatch, response)
    outfits, number_map = await recommendations._structured_generate(
        SimpleNamespace(_get_headers=dict), endpoint, OFFICE, slots, weather(15), "", "", 3
    )
    assert outfits[0]["items"] == [2, 3, 4, 6]
    assert number_map[6] == jackets["sherpa"].id
    assert outfits[0]["headline"] == "Second top & Test jeans"
    assert "Test lined jacket" in outfits[0]["styling_tip"]
    assert len({tuple(outfit["items"]) for outfit in outfits}) == 3
    assert all(len(outfit["items"]) in {3, 4} for outfit in outfits)
    assert [outfit["_ai_model"] for outfit in outfits] == ["gemma4:e2b", None, None]


@pytest.mark.asyncio
async def test_wardrobe_with_one_combination_gets_one_complete_outfit(monkeypatch, endpoint):
    def response(body):
        array = body["response_format"]["json_schema"]["schema"]["properties"]["outfits"]
        assert array["minItems"] == array["maxItems"] == 1
        return {"choices": [{"message": {"content": "invalid JSON"}}]}

    install_ollama_response(monkeypatch, response)
    outfits, _ = await recommendations._structured_generate(
        SimpleNamespace(_get_headers=dict),
        endpoint,
        OFFICE,
        {
            "top": [garment("polo")], "bottom": [garment("jeans")],
            "footwear": [garment("boots")], "outerwear": [None], "midlayer": [None],
        },
        weather(2),
        "",
        "No available jacket meets the warmth needs of the commute.",
        3,
    )
    assert len(outfits) == 1
    assert len(outfits[0]["items"]) == 3
    assert "warmth needs" in outfits[0]["styling_tip"]


@pytest.mark.asyncio
async def test_full_inventory_filters_and_persists_structured_choices(
    db_session, test_user, monkeypatch, endpoint, jackets
):
    user_id = test_user.id
    preference = UserPreference(user_id=user_id)
    db_session.add(preference)
    top = garment("polo")
    top_inventory = [top] + [garment("shirt") for _ in range(75)]
    top.last_worn_at = datetime.now(UTC).date() - timedelta(days=365)
    new_jacket = jackets["wool"]
    new_jacket.name = "Synthetic new item"
    expired = garment("jacket", "puffer", is_archived=True)
    deleted = garment("jacket", "puffer")
    dirty = garment("jacket", "puffer", needs_wash=True)
    processing = garment("jacket", "puffer")
    processing.status = ItemStatus.processing
    opted_out = garment("jacket", "puffer")
    preference.excluded_item_ids = [opted_out.id]
    excluded = garment("jacket", "puffer")
    other_user = User(
        id=uuid4(), email=f"other-{uuid4()}@example.test", display_name="Other test user"
    )
    foreign = garment("jacket", "puffer", user_id=other_user.id)
    db_session.add_all([other_user, foreign])
    for item in top_inventory + [
        new_jacket, expired, deleted, dirty, processing, opted_out, excluded,
        garment("jeans"), garment("boots"),
    ]:
        item.user_id = user_id
        db_session.add(item)
    await db_session.commit()
    await db_session.delete(deleted)
    await db_session.commit()
    user = (await db_session.scalars(
        select(User).options(selectinload(User.preferences)).where(User.id == user_id)
    )).one()

    def response(body):
        properties = body["response_format"]["json_schema"]["schema"]["properties"]
        choices = properties["outfits"]["items"]["properties"]
        assert len(choices["outerwear"]["enum"]) == 1
        return {"choices": [{"message": {"content": json.dumps({
            "outfits": [{key: values["enum"][0] for key, values in choices.items()}]
        })}}]}

    install_ollama_response(monkeypatch, response)
    ai = SimpleNamespace(_endpoints=[endpoint], _get_headers=dict, generate_text=AsyncMock())
    monkeypatch.setattr(recommendations, "AIService", lambda **kwargs: ai)
    service = recommendations.RecommendationService(db_session)
    candidates = await service.get_candidate_items(user, weather(4), "office", preference, [excluded.id])
    assert len(candidates) > 70
    assert not {expired.id, deleted.id, dirty.id, processing.id, opted_out.id, excluded.id, foreign.id} & {
        item.id for item in candidates
    }
    outfits = await service.generate_recommendations(
        user, "office", weather(4), exclude_items=[excluded.id], count=1
    )
    assert len(outfits) == 1
    assert len(outfits[0].items) == 4
    assert new_jacket.id in {item.item_id for item in outfits[0].items}
    assert new_jacket.name in outfits[0].style_notes
    ai.generate_text.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["mandatory", "single", "remote", "different_model", "mandatory-formal", "single-wedding",
     "business-casual", "interview", "travel", "gym", "beach", "running"],
)
async def test_unsupported_requests_keep_legacy_ai_path(monkeypatch, endpoint, case):
    candidates = [garment("shirt"), garment("jeans"), garment("boots")]
    user = User(id=uuid4(), timezone="UTC")
    service = recommendations.RecommendationService(MagicMock())
    service.get_candidate_items = AsyncMock(return_value=candidates)
    for method_name in (
        "_get_today_rejected_item_ids", "_get_recently_worn_outfit_combinations",
        "_get_recently_suggested_outfit_combinations",
    ):
        monkeypatch.setattr(service, method_name, AsyncMock(return_value=set()))
    for method_name in (
        "_get_recently_worn_dates", "_get_good_item_pairs", "_get_learned_preferences",
    ):
        monkeypatch.setattr(service, method_name, AsyncMock(return_value={}))
    monkeypatch.setattr(recommendations, "pop_suggestion", AsyncMock(return_value=None))
    if case == "remote":
        endpoint.url = "https://example.test/v1"
    elif case == "different_model":
        endpoint.text_model = "another-model"
    legacy = recommendations.AIRecommendationError("legacy path", code="TEST_LEGACY")
    ai = SimpleNamespace(_endpoints=[endpoint], generate_text=AsyncMock(side_effect=legacy))
    monkeypatch.setattr(recommendations, "AIService", lambda **kwargs: ai)
    occasion = {
        "mandatory": "office", "single": "office", "remote": "office", "different_model": "office",
        "mandatory-formal": "formal", "single-wedding": "wedding",
    }.get(case, case)
    with pytest.raises(recommendations.AIRecommendationError, match="legacy path"):
        await service.generate_recommendations(
            user,
            occasion,
            weather(4),
            include_items=[candidates[0].id] if case.startswith("mandatory") else None,
            single_outfit=case.startswith("single"),
            time_of_day=TimeOfDay.morning,
        )
    ai.generate_text.assert_awaited_once()


STRUCTURED_OCCASIONS = [
    ("office", "office"),
    ("work", "office"),
    ("casual", "social"),
    ("weekend", "social"),
    ("party", "social"),
    ("date", "elevated social"),
    ("dinner", "elevated social"),
    ("brunch", "elevated social"),
    ("smart-casual", "elevated social"),
    ("lounge", "lounge"),
]


def test_profile_restrictions_use_category_metadata():
    graphics = garment("t-shirt", pattern="graphic")
    graphic_subtype = garment("t-shirt", "graphic tee")
    plain = garment("t-shirt", pattern="solid")
    oversized = garment("t-shirt", pattern="solid", tags={"fit": "oversized"})
    hoodie = garment("hoodie")
    athletic = garment("shirt", "training", style=["athletic"])
    jeans = garment("jeans", primary_color="navy")
    distressed = garment("jeans", "ripped")
    chinos = garment("pants", "chinos")
    sweats = garment("pants", "sweatpants")
    sneakers = garment("sneakers")
    runners = garment("sneakers", "road running")
    oxfords = garment("shoes", "oxfords", formality="formal")
    slippers = garment("shoes", "slippers")
    suit = garment("suit")
    items = [
        graphics, graphic_subtype, plain, oversized, hoodie, athletic, jeans, distressed, chinos,
        sweats, sneakers, runners, oxfords, slippers, suit,
    ]

    def profile_slots(occasion):
        profile = recommendations._structured_profile(occasion)
        slots, _ = recommendations._structured_slots(profile, items, weather(24), None, "summer")
        return slots

    social = profile_slots("party")
    assert {graphics, graphic_subtype, plain} <= set(social["top"])
    assert hoodie not in social["top"]
    assert athletic not in social["top"]
    assert set(social["bottom"]) == {jeans, distressed, chinos}
    assert social["footwear"] == [sneakers]
    office = profile_slots("office")
    assert plain in office["top"]
    assert not {graphics, graphic_subtype, hoodie} & set(office["top"])
    assert sweats not in office["bottom"]
    assert office["footwear"] == [sneakers]
    elevated = profile_slots("date")
    assert elevated["top"] == [plain]
    assert set(elevated["bottom"]) == {chinos, jeans, suit}
    assert set(elevated["footwear"]) == {sneakers, oxfords}
    lounge = profile_slots("lounge")
    assert {graphics, graphic_subtype, plain} <= set(lounge["top"])
    assert hoodie not in lounge["top"]
    assert lounge["bottom"] == [sweats]
    assert lounge["footwear"] == [None, slippers]

    graphics.name = "A different item name"
    assert graphics not in profile_slots("date")["top"]
    graphics.pattern = "solid"
    assert graphics in profile_slots("date")["top"]


@pytest.mark.parametrize(
    "occasion,temperature,rain,expected",
    [
        ("office", -12, 0, "heavy"),
        ("casual", -12, 0, "heavy"),
        ("date", -12, 0, "heavy"),
        ("office", 22, 85, "shell"),
        ("casual", 22, 85, "shell"),
        ("date", 22, 85, "shell"),
        ("lounge", -12, 85, None),
    ],
)
def test_profiles_share_commute_weather_except_lounge(jackets, occasion, temperature, rain, expected):
    profile = recommendations._structured_profile(occasion)
    slots, note = recommendations._structured_slots(
        profile, list(jackets.values()), weather(temperature, rain=rain), None, "winter"
    )
    assert slots["outerwear"] == [jackets[expected] if expected else None]
    assert note == ""


@pytest.mark.asyncio
async def test_elevated_dress_shoes_require_a_compatible_complete_outfit(monkeypatch, endpoint):
    profile = recommendations._structured_profile("date")
    tee = garment("t-shirt", name="Plain tee")
    polo = garment("polo", name="Cotton polo")
    jeans = garment("jeans")
    chinos = garment("pants", "chinos")
    dress = garment("shoes", "oxfords", name="Lace-up oxfords")
    casual = garment("sneakers")
    slots = {
        "top": [tee, polo],
        "bottom": [jeans, chinos],
        "footwear": [dress, casual],
        "outerwear": [None],
        "midlayer": [None],
    }

    def response(body):
        outfits = [
            {"top": "1", "bottom": "3", "footwear": "5", "outerwear": "none", "midlayer": "none"},
            {"top": "2", "bottom": "4", "footwear": "5", "outerwear": "none", "midlayer": "none"},
        ]
        return {"choices": [{"message": {"content": json.dumps({"outfits": outfits})}}]}

    install_ollama_response(monkeypatch, response)
    outfits, _ = await recommendations._structured_generate(
        SimpleNamespace(_get_headers=dict), endpoint, profile, slots, weather(25), "", "", 3
    )
    assert outfits[0]["items"] == [2, 4, 5]
    assert "Lace-up oxfords" in outfits[0]["highlights"][1]
    assert [outfit["_ai_model"] for outfit in outfits] == ["gemma4:e2b", None, None]
    assert len({tuple(outfit["items"]) for outfit in outfits}) == 3
    assert all(5 not in outfit["items"] or outfit["items"] == [2, 4, 5] for outfit in outfits)


@pytest.mark.asyncio
async def test_insufficient_eligible_inventory_skips_inference(monkeypatch, endpoint):
    profile = recommendations._structured_profile("date")
    slots, note = recommendations._structured_slots(
        profile, [garment("t-shirt"), garment("jeans"), garment("shoes", "oxfords")],
        weather(25), None, "summer",
    )
    client = install_ollama_response(monkeypatch, lambda body: {})
    with pytest.raises(recommendations.AIRecommendationError, match="footwear pairs") as error:
        await recommendations._structured_generate(
            SimpleNamespace(_get_headers=dict), endpoint, profile, slots, weather(25), "", note, 3
        )
    assert error.value.code == "OUTFIT_INCOMPLETE"
    client.post.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("occasion,profile_name", STRUCTURED_OCCASIONS)
async def test_profile_and_alias_through_suggestion_api(
    client, auth_headers, db_session, test_user, monkeypatch, endpoint, occasion, profile_name
):
    pieces = [
        garment("hoodie", name="Fleece hoodie"),
        garment("polo", name="Cotton polo"),
        garment("sweater", name="Regular sweater"),
        garment("t-shirt", name="Print tee", pattern="graphic"),
        garment("t-shirt", name="Plain tee"),
        garment("pants", "chinos"),
        garment("pants", "sweatpants"),
        garment("pants", "joggers"),
        garment("jeans"),
        garment("sneakers"),
        garment("boots"),
        garment("jacket", "3-in-1 winter jacket", name="Test winter coat"),
    ]
    for item in pieces:
        item.user_id = test_user.id
        db_session.add(item)
    await db_session.commit()
    ai = SimpleNamespace(_endpoints=[endpoint], _get_headers=dict, generate_text=AsyncMock())
    monkeypatch.setattr(recommendations, "AIService", lambda **kwargs: ai)

    def response(body):
        prompt = body["messages"][0]["content"]
        assert f"Choose 3 distinct {profile_name} outfits" in prompt
        return {"choices": [{"message": {"content": "invalid JSON"}}]}

    ollama = install_ollama_response(monkeypatch, response)
    response = await client.post(
        "/api/v1/outfits/suggest-options",
        headers=auth_headers,
        json={
            "occasion": occasion,
            "weather_override": {"temperature": -11, "condition": "clear"},
        },
    )
    assert response.status_code == 200, response.text
    outfits = response.json()
    assert len(outfits) == 3
    assert len({frozenset(item["id"] for item in outfit["items"]) for outfit in outfits}) == 3
    assert all(outfit["occasion"] == occasion for outfit in outfits)
    for outfit in outfits:
        assert all(item["layer_type"] == "midlayer" for item in outfit["items"] if item["type"] == "hoodie")
        if profile_name in {"office", "elevated social"}:
            assert all(item["name"] != "Print tee" for item in outfit["items"])
    if profile_name == "lounge":
        assert all(len(outfit["items"]) in {2, 3} for outfit in outfits)
        assert all("commute" not in outfit["style_notes"] for outfit in outfits)
        assert all(
            {item["type"] for item in outfit["items"]} & {"pants"}
            and {item["subtype"] for item in outfit["items"]} & {"sweatpants", "joggers"}
            for outfit in outfits
        )
    else:
        assert all(len(outfit["items"]) in {4, 5} for outfit in outfits)
        assert all("Test winter coat" in outfit["style_notes"] for outfit in outfits)
    persisted = (await db_session.scalars(
        select(Outfit).where(Outfit.user_id == test_user.id)
    )).all()
    assert {str(outfit.id) for outfit in persisted} == {outfit["id"] for outfit in outfits}
    ollama.post.assert_awaited_once()
    ai.generate_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_deadline_falls_back_without_retrying_ollama(monkeypatch, endpoint):
    profile = recommendations._structured_profile("lounge")
    slots, _ = recommendations._structured_slots(
        profile,
        [
            garment("hoodie"), garment("sweater"), garment("t-shirt"),
            garment("pants", "sweatpants"),
        ],
        weather(-10), None, "winter",
    )
    client = install_ollama_response(monkeypatch, lambda body: {})

    async def stalled(*args, **kwargs):
        await asyncio.sleep(3600)

    client.post.side_effect = stalled
    monkeypatch.setattr(recommendations, "_STRUCTURED_INFERENCE_TIMEOUT", 0.01)
    outfits, _ = await recommendations._structured_generate(
        SimpleNamespace(_get_headers=dict), endpoint, profile, slots, weather(-10), "", "", 3
    )
    assert len(outfits) == 3
    assert all(len(outfit["items"]) in {2, 3} and not outfit["_ai_model"] for outfit in outfits)
    assert all("base" in outfit["layers"] and "outerwear" not in outfit["layers"] for outfit in outfits)
    client.post.assert_awaited_once()


@pytest.mark.asyncio
async def test_existing_item_api_edits_update_profile_eligibility(
    client, auth_headers, db_session, test_user, monkeypatch, endpoint
):
    top = garment("t-shirt", name="Original tee", pattern="graphic")
    pieces = [top, garment("pants", "chinos"), garment("sneakers")]
    for item in pieces:
        item.user_id = test_user.id
    db_session.add_all(pieces)
    await db_session.commit()

    ai = SimpleNamespace(_endpoints=[endpoint], _get_headers=dict, generate_text=AsyncMock())
    monkeypatch.setattr(recommendations, "AIService", lambda **kwargs: ai)
    ollama = install_ollama_response(monkeypatch, lambda body: {})
    suggest = "/api/v1/outfits/suggest"
    item_path = f"/api/v1/items/{top.id}"
    request = {"occasion": "dinner", "weather_override": {"temperature": 22}}

    response = await client.post(suggest, headers=auth_headers, json=request)
    assert response.status_code == 503
    assert response.json()["error_code"] == "OUTFIT_INCOMPLETE"
    response = await client.patch(
        item_path, headers=auth_headers, json={"name": "New tee name"}
    )
    assert response.status_code == 200
    response = await client.post(suggest, headers=auth_headers, json=request)
    assert response.status_code == 503
    ollama.post.assert_not_called()

    response = await client.patch(
        item_path, headers=auth_headers, json={"tags": {"pattern": "solid"}}
    )
    assert response.status_code == 200
    response = await client.post(suggest, headers=auth_headers, json=request)
    assert response.status_code == 200
    assert "New tee name" in response.json()["reasoning"]
    ollama.post.assert_awaited_once()
