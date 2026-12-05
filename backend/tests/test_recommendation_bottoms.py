import json
import logging
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from app.models.preference import UserPreference
from app.services import recommendation_service as recommendations
from app.services.ai_service import AIEndpointConfig
from tests.test_structured_office import garment, install_ollama_response, weather


@pytest.mark.parametrize(
    "subtype",
    [
        "Swim trunks",
        "SWIM   SHORTS",
        " Board shorts ",
        "Boardshorts",
        "Bathing-suit",
        "SWIM.WEAR",
        "water sports / Swim-trunks",
    ],
)
def test_normalized_swim_subtypes_need_an_explicit_swimming_context(subtype):
    item = garment("shorts", subtype)
    for occasion in ("casual", "office", "smart-casual", "sporty", "outdoor", "travel", "lounge"):
        assert not recommendations._recommendation_item_eligible(item, occasion, "hot")
    assert recommendations._recommendation_item_eligible(item, "beach", "warm")
    assert recommendations._recommendation_item_eligible(item, "swimming", "warm")
    assert recommendations._recommendation_item_eligible(item, "beach", "cold")


@pytest.mark.parametrize(
    "apparent,window_min,sensitivity,cold_threshold,expected",
    [
        (18.2, None, "normal", None, "cold"),
        (18.3, None, "normal", None, "warm"),
        (23.9, None, "normal", None, "warm"),
        (24.0, None, "normal", None, "hot"),
        (22, 17, "normal", None, "cold"),
        (26, 22, "normal", None, "warm"),
        (22, None, "high", None, "cold"),
        (24, None, "high", None, "warm"),
        (19, None, "low", None, "hot"),
        (22, None, "high", 8, "warm"),
    ],
)
def test_shorts_band_uses_apparent_temperature_forecast_and_one_preference_adjustment(
    apparent, window_min, sensitivity, cold_threshold, expected
):
    conditions = weather(apparent, window_min=window_min, window_max=apparent if window_min else None)
    conditions.temperature = 31
    preferences = UserPreference(temperature_sensitivity=sensitivity, cold_threshold=cold_threshold)
    assert recommendations._shorts_weather_band(conditions, preferences) == expected


@pytest_asyncio.fixture
async def wardrobe(db_session, test_user):
    pieces = {
        "tee": garment("t-shirt", name="Fixture private tee"),
        "polo": garment("polo", name="Fixture polo"),
        "shoes": garment("sneakers", name="Fixture shoes"),
        "trousers": garment("pants", "chinos", name="Fixture trousers"),
        "shorts": garment("shorts", "linen", name="Fixture regular shorts"),
        "swim": garment("shorts", "Board-Shorts", name="Fixture swim piece"),
    }
    for item in pieces.values():
        item.user_id = test_user.id
    db_session.add_all(pieces.values())
    await db_session.commit()
    await db_session.refresh(test_user, ["preferences"])
    return pieces


def configure_ai(monkeypatch, *, structured=True, legacy=None):
    endpoint = AIEndpointConfig("http://ollama:11434/v1", text_model="gemma4:e2b")
    ai = SimpleNamespace(
        _endpoints=[endpoint] if structured else [],
        _get_headers=dict,
        generate_text=AsyncMock(side_effect=legacy),
    )
    monkeypatch.setattr(recommendations, "AIService", lambda **kwargs: ai)
    return ai


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "occasion,temp,shorts_allowed",
    [
        ("casual", 12, False),
        ("casual", 21, True),
        ("weekend", 30, True),
        ("office", 30, False),
        ("work", 30, False),
        ("date", 30, False),
        ("smart-casual", 30, False),
    ],
)
async def test_structured_catalog_and_fallback_respect_eligibility(
    client, auth_headers, monkeypatch, wardrobe, occasion, temp, shorts_allowed,
):
    ai = configure_ai(monkeypatch)

    def response(body):
        prompt = body["messages"][0]["content"]
        catalog = json.loads(prompt.splitlines()[-1])
        assert ("shorts, linen" in catalog["bottom"].values()) is shorts_allowed
        assert "Board-Shorts" not in prompt and "Fixture swim piece" not in prompt
        assert ("Prefer regular shorts for the heat" in prompt) is (shorts_allowed and temp > 23.9)
        return {"choices": [{"message": {"content": "invalid JSON"}}]}

    ollama = install_ollama_response(monkeypatch, response)
    result = await client.post(
        "/api/v1/outfits/suggest-options", headers=auth_headers,
        json={"occasion": occasion, "weather_override": {"temperature": temp}},
    )
    assert result.status_code == 200, result.text
    outfits = result.json()
    bottoms = [{item["id"] for item in look["items"] if item["type"] in {"pants", "shorts"}}
               for look in outfits]
    assert len(outfits) == (3 if shorts_allowed else 2)
    assert all(len(choices) == 1 for choices in bottoms)
    assert {str(wardrobe["trousers"].id)} in bottoms
    assert ({str(wardrobe["shorts"].id)} in bottoms) is shorts_allowed
    if shorts_allowed and temp > 23.9:
        assert bottoms[0] == {str(wardrobe["shorts"].id)}
    ai.generate_text.assert_not_awaited()
    ollama.post.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "occasion,temp,single_outfit,expected_legacy_candidates",
    [
        ("casual", 12, True, {"trousers"}),
        ("casual", 32, False, {"trousers", "shorts"}),
        ("office", 32, True, {"trousers"}),
        ("date", 32, False, {"trousers"}),
        ("beach", 32, False, {"trousers", "shorts", "swim"}),
    ],
)
async def test_legacy_catalog_and_incomplete_response_use_the_same_eligible_items(
    db_session, test_user, monkeypatch, wardrobe, occasion, temp, single_outfit,
    expected_legacy_candidates,
):
    async def legacy(prompt, *, return_metadata):
        numbers = {
            name: int(number)
            for number, name in re.findall(r'^\[(\d+)\] "([^"]+)"', prompt, flags=re.MULTILINE)
        }
        assert {
            category for category in ("trousers", "shorts", "swim")
            if wardrobe[category].name in numbers
        } == expected_legacy_candidates
        assert ("prefer regular shorts" in prompt) is ("shorts" in expected_legacy_candidates)
        selection = [numbers[wardrobe[key].name] for key in ("polo", "shoes")]
        # Beach may select swimwear. Other options exercise the legacy partial fill.
        if occasion == "beach":
            selection.append(numbers[wardrobe["swim"].name])
        outfit = {"items": selection, "headline": "Fixture look"}
        return SimpleNamespace(
            content=json.dumps(outfit if single_outfit else {"outfits": [outfit]}),
            model="fixture", endpoint="fixture",
        )

    ai = configure_ai(monkeypatch, structured=single_outfit, legacy=legacy)
    outfits = await recommendations.RecommendationService(db_session).generate_recommendations(
        test_user, occasion, weather(temp), single_outfit=single_outfit, count=3,
    )
    picks = {item.item_id for item in outfits[0].items}
    assert len(picks) == 3
    if occasion == "beach":
        assert wardrobe["swim"].id in picks
    else:
        assert wardrobe["swim"].id not in picks
        if "shorts" not in expected_legacy_candidates:
            assert wardrobe["trousers"].id in picks
    ai.generate_text.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", ["shorts", "swim"])
async def test_legacy_cache_drops_now_ineligible_items(
    db_session, test_user, monkeypatch, wardrobe, blocked,
):
    conditions = weather(12 if blocked == "shorts" else 29)
    time_of_day = recommendations.TimeOfDay.afternoon
    cached = {
        "_context": recommendations.suggestion_context(conditions, time_of_day, None, None),
        "_number_map": {"1": str(wardrobe["polo"].id), "2": str(wardrobe[blocked].id)},
        "items": [1, 2],
    }
    pop = AsyncMock(side_effect=[cached, None])
    monkeypatch.setattr(recommendations, "pop_suggestion", pop)

    async def fresh(prompt, *, return_metadata):
        raise recommendations.AIRecommendationError("Fresh generation reached")

    ai = configure_ai(monkeypatch, structured=False, legacy=fresh)
    with pytest.raises(recommendations.AIRecommendationError, match="Fresh generation reached"):
        await recommendations.RecommendationService(db_session).generate_recommendations(
            test_user, "casual", conditions, time_of_day=time_of_day,
        )
    assert pop.await_count == 2
    ai.generate_text.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,temp", [("swim", 30), ("shorts", 12)])
async def test_force_include_cannot_bypass_eligibility(
    db_session, test_user, monkeypatch, wardrobe, kind, temp,
):
    item = wardrobe[kind]
    item.needs_wash = True
    await db_session.commit()
    ai = configure_ai(monkeypatch, structured=False)
    with pytest.raises(ValueError, match="selected item is unsuitable"):
        await recommendations.RecommendationService(db_session).generate_recommendations(
            test_user, "casual", weather(temp), include_items=[item.id],
        )
    ai.generate_text.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [True, False])
async def test_insufficient_cold_inventory_stops_before_inference(
    db_session, test_user, monkeypatch, wardrobe, structured,
):
    await db_session.delete(wardrobe["trousers"])
    await db_session.commit()
    ai = configure_ai(monkeypatch, structured=structured)
    ollama = install_ollama_response(monkeypatch, lambda body: {})
    with pytest.raises(recommendations.InsufficientWardrobeError, match="no eligible garments"):
        await recommendations.RecommendationService(db_session).generate_recommendations(
            test_user, "casual", weather(12),
        )
    ollama.post.assert_not_called()
    ai.generate_text.assert_not_called()


@pytest.mark.asyncio
async def test_wardrobe_subtype_edit_updates_suggestions_without_renaming(
    client, auth_headers, monkeypatch, wardrobe,
):
    configure_ai(monkeypatch)
    install_ollama_response(monkeypatch, lambda body: {})
    short_id = str(wardrobe["shorts"].id)

    async def warm_choices():
        result = await client.post(
            "/api/v1/outfits/suggest-options", headers=auth_headers,
            json={"occasion": "casual", "weather_override": {"temperature": 29}},
        )
        assert result.status_code == 200, result.text
        return {item["id"] for outfit in result.json() for item in outfit["items"]}

    assert short_id in await warm_choices()
    response = await client.patch(
        f"/api/v1/items/{short_id}", headers=auth_headers, json={"subtype": "  SWIM - TRUNKS  "},
    )
    assert response.status_code == 200, response.text
    assert response.json()["name"] == "Fixture regular shorts"
    assert short_id not in await warm_choices()


@pytest.mark.asyncio
async def test_repeat_diagnostics_compare_pools_and_saved_outfit_sources(
    client, auth_headers, db_session, test_user, monkeypatch, wardrobe, caplog,
):
    def first_option(body):
        options = body["response_format"]["json_schema"]["schema"]["properties"]["outfits"]["items"]
        first = {slot: spec["enum"][0] for slot, spec in options["properties"].items()}
        return {"choices": [{"message": {"content": json.dumps({"outfits": [first]})}}]}

    db_session.add_all(garment("t-shirt", user_id=test_user.id) for _ in range(11))
    await db_session.commit()
    configure_ai(monkeypatch)
    install_ollama_response(monkeypatch, first_option)
    with caplog.at_level(logging.INFO, logger=recommendations.__name__):
        for _ in range(2):
            result = await client.post(
                "/api/v1/outfits/suggest-options", headers=auth_headers,
                json={"occasion": "casual", "weather_override": {"temperature": 12}},
            )
            assert result.status_code == 200, result.text
    diagnostics = [record.message for record in caplog.records if record.message.startswith("Structured ")]
    assert any("candidate pools eligible={'top': 13" in message and "retained={'top': 12" in message
               for message in diagnostics)
    assert any("model_repeats=0 fallback_repeats=0" in message and "new_candidates=" in message
               for message in diagnostics)
    assert all(str(test_user.id) not in message and "Fixture private tee" not in message
               for message in diagnostics)
