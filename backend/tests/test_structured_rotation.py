import json
import logging
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import select

from app.models.item import ClothingItem
from app.models.outfit import Outfit, OutfitItem, OutfitSource, OutfitStatus
from app.models.preference import UserPreference
from app.services import recommendation_service as recommendations
from app.services.ai_service import AIEndpointConfig
from tests.test_recommendation_bottoms import configure_ai
from tests.test_structured_office import garment, install_ollama_response, weather


def test_rotation_introduces_qualified_garments_outside_original_shortlist():
    tops = [garment("shirt") for _ in range(30)]
    for index, item in enumerate(tops, 1):
        item.id = UUID(int=index)
    fit = {item.id: 1.0 for item in tops[:25]} | {item.id: 0.3 for item in tops[25:]}
    wear = dict.fromkeys(fit, 1.0)
    before = recommendations._rotating_shortlist(
        tops, fit, wear, 12, recommendations.RotationHistory(Counter(), set(), b"first"),
    )
    history = recommendations.RotationHistory(Counter(item.id for item in before), set(), b"second")
    after = recommendations._rotating_shortlist(tops, fit, wear, 12, history)
    assert len(before) == len(after) == 12
    assert before[:6] == after[:6] == tops[:6]
    assert set(after) - set(before)
    assert set(after) - set(tops[:12])
    assert not set(tops[25:]) & (set(before) | set(after))


def test_wear_preferences_and_missing_history_are_independent_of_suggestions():
    today = date(2026, 12, 5)
    recent = garment("polo", last_worn_at=today, wear_count=4)
    rested = garment("polo", last_worn_at=today - timedelta(days=30), wear_count=4)
    fresh = garment("polo", wear_count=0)
    least_worn = garment("polo", last_worn_at=today - timedelta(days=45), wear_count=1)
    items = [recent, rested, fresh, least_worn, garment("polo", wear_count=4)]

    preferences = UserPreference(avoid_repeat_days=7, prefer_underused_items=True)
    weights = recommendations._wear_factors(items, preferences, today)
    assert weights[recent.id] < weights[rested.id] == weights[fresh.id] == 1
    assert weights[least_worn.id] > weights[rested.id]

    preferences.avoid_repeat_days = 0
    preferences.prefer_underused_items = False
    assert set(recommendations._wear_factors(items, preferences, today).values()) == {1.0}


def test_exact_indoor_repeats_lose_even_when_model_changes_the_jacket(caplog):
    model = [("1", "4", "7", "10"), ("1", "4", "7", "11"), ("2", "4", "7", "10")]
    varied = [("2", "5", "8", "10"), ("3", "6", "9", "10"), ("1", "6", "8", "10")]
    model = [recommendations.StructuredLook(*choice, "none") for choice in model]
    varied = [recommendations.StructuredLook(*choice, "none") for choice in varied]
    ids = {number: UUID(int=number) for number in range(1, 12)}
    history = recommendations.RotationHistory(
        Counter({ids[1]: 6}), {frozenset(ids[index] for index in (1, 4, 7))}, b"batch",
    )
    with caplog.at_level(logging.INFO, logger=recommendations.__name__):
        selected = recommendations._choose_structured_batch(
            model + varied, model, ids, history, 3, set(), "social",
        )
    assert not set(model[:2]) & set(selected)
    assert set(varied[1:]) <= set(selected)
    assert len({combo[0] for combo in selected}) == 3
    assert "recent_indoor_repeats=0" in caplog.text
    assert "model_replaced=2" in caplog.text
    assert "diversity_relaxed=False" in caplog.text


def test_rotation_relaxes_when_only_one_indoor_combination_exists(caplog):
    choices = [("1", "2", "none", "3"), ("1", "2", "none", "4")]
    choices = [recommendations.StructuredLook(*choice, "none") for choice in choices]
    ids = {number: UUID(int=number) for number in range(1, 5)}
    history = recommendations.RotationHistory(Counter(), {frozenset([ids[1], ids[2]])}, b"")
    with caplog.at_level(logging.INFO, logger=recommendations.__name__):
        selected = recommendations._choose_structured_batch(
            choices, [], ids, history, 2, set(), "social",
        )
    assert selected == choices
    assert "unique_indoor=1" in caplog.text
    assert "diversity_relaxed=True" in caplog.text


@pytest.mark.asyncio
async def test_catalog_order_can_change_without_renumbering_garments(monkeypatch):
    exposed = garment("shirt", "Most recently suggested")
    alternative = garment("sweater", "Less recently suggested")
    slots = {
        "top": [exposed, alternative],
        "bottom": [garment("pants", "chinos")],
        "footwear": [garment("sneakers")],
        "outerwear": [None],
        "midlayer": [None],
    }
    history = recommendations.RotationHistory(Counter({exposed.id: 2}), set(), b"history")

    def first_presented(body):
        catalog = json.loads(body["messages"][0]["content"].splitlines()[-1])
        assert list(catalog["top"]) == ["2", "1"]
        selected = {slot: next(iter(choices)) for slot, choices in catalog.items()}
        return {"choices": [{"message": {"content": json.dumps({"outfits": [selected]})}}]}

    install_ollama_response(monkeypatch, first_presented)
    outfits, numbers = await recommendations._structured_generate(
        SimpleNamespace(_get_headers=dict),
        AIEndpointConfig("http://ollama:11434/v1", text_model="gemma4:e2b"),
        recommendations._structured_profile("casual"), slots, weather(20), "", "", 1,
        history=history,
    )
    assert numbers[1] == exposed.id
    assert numbers[outfits[0]["items"][0]] == alternative.id


@pytest.mark.asyncio
async def test_three_requests_rotate_the_catalog_and_share_history_across_occasions(
    client, auth_headers, db_session, test_user, monkeypatch, caplog,
):
    tops = [garment("shirt", f"Synthetic top {index}", user_id=test_user.id) for index in range(68)]
    bottoms = [garment("pants", f"chinos {index}", user_id=test_user.id) for index in range(4)]
    footwear = [garment("boots", f"ankle {index}", user_id=test_user.id) for index in range(4)]
    blocked = [
        garment("shorts", "board shorts", user_id=test_user.id),
        garment("shorts", "linen", user_id=test_user.id),
        garment("pants", "sweatpants", user_id=test_user.id),
        garment("sneakers", "running", user_id=test_user.id),
        garment("sneakers", "casual", user_id=test_user.id, needs_wash=True),
        garment("sneakers", "casual", user_id=test_user.id, is_archived=True),
        garment("jacket", "puffer", user_id=test_user.id),
    ]
    db_session.add_all(tops + bottoms + footwear + blocked)
    await db_session.commit()
    configure_ai(monkeypatch)
    catalogs = []

    def model_response(body):
        catalog = json.loads(body["messages"][0]["content"].splitlines()[-1])
        catalogs.append(catalog)
        # Simulate a model returning the same first-ranked indoor items each time
        # even when the visible order changes. The service must supply the diversity.
        choices = {slot: sorted(items, key=lambda key: 0 if key == "none" else int(key))
                   for slot, items in catalog.items()}
        selection = [
            dict(zip(catalog, (choices["top"][0], bottom, choices["footwear"][0], "none", "none")))
            for bottom in choices["bottom"][:3]
        ]
        return {"choices": [{"message": {"content": json.dumps({"outfits": selection})}}]}

    ollama = install_ollama_response(monkeypatch, model_response)
    combinations = set()
    used_tops = set()
    with caplog.at_level(logging.INFO, logger=recommendations.__name__):
        for occasion in ("casual", "office", "casual"):
            result = await client.post(
                "/api/v1/outfits/suggest-options", headers=auth_headers,
                json={"occasion": occasion, "weather_override": {"temperature": 15}},
            )
            assert result.status_code == 200, result.text
            outfits = result.json()
            assert len(outfits) == 3
            batch_tops = set()
            for outfit in outfits:
                assert outfit["occasion"] == occasion
                ids = frozenset(UUID(item["id"]) for item in outfit["items"])
                assert ids not in combinations
                combinations.add(ids)
                batch_tops.update(ids & {item.id for item in tops})
                assert not ids & {item.id for item in blocked}
            assert len(batch_tops) == 3
            used_tops.update(batch_tops)
    assert len(combinations) == 9
    assert len(used_tops) > 3
    assert ollama.post.await_count == 3
    distinct_pools = {frozenset(catalog["top"].values()) for catalog in catalogs}
    assert len(distinct_pools) == 3
    assert set().union(*distinct_pools) - {item.subtype for item in tops[:12]}
    assert "'swimwear': 1" in caplog.text
    assert "'needs_wash': 1" in caplog.text
    assert "'unavailable': 1" in caplog.text
    assert "recent_indoor_repeats=0" in caplog.text

    actual_wear = (await db_session.execute(select(
        ClothingItem.wear_count, ClothingItem.last_worn_at,
    ).where(ClothingItem.user_id == test_user.id))).all()
    assert all(count == 0 and worn is None for count, worn in actual_wear)


@pytest.mark.asyncio
async def test_history_uses_bounded_similar_occasion_suggestions_not_manual_outfits(
    db_session, test_user,
):
    top = garment("polo", user_id=test_user.id)
    bottom = garment("jeans", user_id=test_user.id)
    jacket = garment("jacket", user_id=test_user.id)
    recently_viewed = datetime.now(UTC)
    db_session.add_all([top, bottom, jacket])
    outfits = [
        Outfit(user_id=test_user.id, occasion=occasion, source=source, status=status, created_at=when)
        for occasion, source, status, when in (
            ("work", OutfitSource.on_demand, OutfitStatus.viewed, recently_viewed),
            ("date", OutfitSource.scheduled, OutfitStatus.rejected, recently_viewed),
            ("casual", OutfitSource.manual, OutfitStatus.accepted, recently_viewed),
            ("casual", OutfitSource.on_demand, OutfitStatus.pending, recently_viewed - timedelta(days=3)),
            ("lounge", OutfitSource.on_demand, OutfitStatus.pending, recently_viewed),
        )
    ]
    db_session.add_all(outfits)
    await db_session.flush()
    for outfit in outfits:
        db_session.add_all(OutfitItem(outfit_id=outfit.id, item_id=item.id, position=position)
                           for position, item in enumerate((top, bottom, jacket)))
    await db_session.commit()
    service = recommendations.RecommendationService(db_session)
    history = await service._get_structured_history(test_user, recommendations._structured_profile("party"))
    assert history.appearances == Counter({top.id: 2, bottom.id: 2, jacket.id: 2})
    assert history.indoor_outfits == {frozenset({top.id, bottom.id})}
    assert all(item.wear_count == 0 and item.last_worn_at is None for item in (top, bottom, jacket))
