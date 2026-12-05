import json
import logging
from collections import Counter
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import select

from app.models.item import ItemHistory
from app.models.outfit import Outfit
from app.services import recommendation_service as rec
from app.services.ai_service import AIEndpointConfig
from tests.test_recommendation_bottoms import configure_ai
from tests.test_structured_layers import _selection_for
from tests.test_structured_office import garment, install_ollama_response, weather


def dress_shirt(**kwargs):
    return garment("shirt", "dress shirt", formality="formal", **kwargs)


def dress_shoes(**kwargs):
    return garment("shoes", "oxfords", formality="formal", **kwargs)


def dress_trousers(**kwargs):
    return garment("pants", "dress trousers", formality="formal", **kwargs)


async def seed(db, user, items):
    for item in items:
        item.user_id = user.id
    db.add_all(items)
    await db.commit()


@pytest.mark.parametrize("occasion,allows_overalls", [
    ("casual", True), ("weekend", True), ("party", True), ("office", False), ("work", False),
    ("date", False), ("smart-casual", False), ("lounge", False), ("formal", False), ("wedding", False),
])
def test_overalls_only_enter_social_bottom_slot(occasion, allows_overalls):
    profile = rec._structured_profile(occasion)
    assert (rec._structured_indoor_slot(profile, garment("overalls", material="denim")) == "bottom") is allows_overalls


@pytest.mark.asyncio
async def test_graphic_tee_overalls_and_open_flannel_save_and_record_wear(
    client, auth_headers, db_session, test_user, monkeypatch,
):
    tee = garment("t-shirt", "graphic tee", name="Test Graphic Tee")
    flannel = garment("shirt", "flannel", name="Test Flannel")
    overalls = garment("overalls", "straight-leg", name="Test Overalls", material="denim")
    sneakers = garment("sneakers", "low-top", name="Test Sneakers")
    jeans = garment("jeans", "straight-leg")
    await seed(db_session, test_user, [tee, flannel, overalls, sneakers, jeans])
    configure_ai(monkeypatch)
    inference = install_ollama_response(
        monkeypatch, lambda body: _selection_for(body, top="graphic tee", bottom="overalls", midlayer="open shirt"),
    )
    response = await client.post("/api/v1/outfits/suggest", headers=auth_headers, json={
        "occasion": "weekend", "weather_override": {"temperature": 18},
    })
    assert response.status_code == 200, response.text
    outfit = response.json()
    assert [item["id"] for item in outfit["items"]] == [
        str(tee.id), str(flannel.id), str(overalls.id), str(sneakers.id),
    ]
    assert [item["layer_type"] for item in outfit["items"]] == ["base", "midlayer", None, None]
    assert outfit["style_notes"] == "Wear Test Graphic Tee under Test Overalls. Wear Test Flannel open over the overalls."
    feedback = await client.post(
        f"/api/v1/outfits/{outfit['id']}/feedback", headers=auth_headers, json={"worn": True},
    )
    assert feedback.status_code == 200, feedback.text
    worn = await db_session.scalars(
        select(ItemHistory.item_id).where(ItemHistory.outfit_id == UUID(outfit["id"]))
    )
    assert set(worn) == {
        tee.id, flannel.id, overalls.id, sneakers.id,
    }
    inference.post.assert_awaited_once()


@pytest.mark.parametrize("occasion", ["office", "casual", "date", "formal"])
def test_blazer_and_commuting_weather_have_separate_slots(occasion):
    profile = rec._structured_profile(occasion)
    formal = occasion == "formal"
    blazer = garment("blazer", "tailored", formality="business-casual", material="wool")
    shirt = dress_shirt() if formal else garment("shirt", "henley")
    bottom = dress_trousers() if formal else garment("jeans")
    shoes = dress_shoes(material="leather") if formal else garment("boots", "chelsea")
    shell = garment("coat", "insulated waterproof", material="nylon")
    conditions = weather(-2, rain=90)
    slots, note = rec._structured_slots(
        profile, [shirt, bottom, shoes, blazer, shell], conditions, None, "winter",
    )
    assert not note
    assert slots["outerwear"] == [shell]
    assert blazer in slots["midlayer"]
    _, note = rec._structured_slots(
        profile, [shirt, bottom, shoes, blazer], conditions, None, "winter",
    )
    assert "protection" in note


@pytest.mark.asyncio
@pytest.mark.parametrize("occasion,use_suit", [("formal", True), ("wedding", True), ("formal", False)])
async def test_formal_suits_and_tailored_separates_persist(
    client, auth_headers, db_session, test_user, monkeypatch, occasion, use_suit,
):
    shirt = dress_shirt(name="Test Poplin Shirt")
    shoe = dress_shoes(material="leather")
    coat = garment("coat", "insulated waterproof", name="Test Winter Coat")
    blazer = garment("blazer", "tailored", material="wool", formality="formal", name="Test Blazer")
    proper_bottom = dress_trousers(name="Test Dress Trousers")
    suit = garment("suit", "single-breasted", material="wool", name="Test Two-Piece Suit")
    extras = [
        garment("jeans"), garment("pants", "chinos", formality="formal"),
        garment("sneakers", "running", formality="formal"), garment("t-shirt", "graphic tee"),
        garment("hoodie"), garment("shorts"), garment("pants", "sweatpants"),
        garment("suit", "tuxedo", formality="very-formal"), garment("tie"),
    ]
    items = [shirt, shoe, coat, blazer, proper_bottom, *extras]
    if use_suit:
        items.append(suit)
    await seed(db_session, test_user, items)
    configure_ai(monkeypatch)

    def model(body):
        catalog = json.loads(body["messages"][0]["content"].splitlines()[-1])
        assert len(catalog["top"]) == len(catalog["footwear"]) == 1
        assert len(catalog["bottom"]) == (2 if use_suit else 1)
        if use_suit:
            # Both IDs are individually valid. The suit conflicts with the blazer.
            return _selection_for(body, bottom="complete matching suit", midlayer="blazer")
        return _selection_for(body, midlayer="blazer")

    inference = install_ollama_response(monkeypatch, model)
    response = await client.post("/api/v1/outfits/suggest", headers=auth_headers, json={
        "occasion": occasion, "weather_override": {"temperature": -2, "precipitation_chance": 90},
    })
    assert response.status_code == 200, response.text
    outfit = response.json()
    assert outfit["occasion"] == occasion
    assert [item["id"] for item in outfit["items"]] == [
        str(item.id) for item in (
            [shirt, suit, coat, shoe] if use_suit else [shirt, blazer, coat, proper_bottom, shoe]
        )
    ]
    assert [item["layer_type"] for item in outfit["items"]] == (
        ["base", None, "outerwear", None] if use_suit else ["base", "midlayer", "outerwear", None, None]
    )
    assert "Test Winter Coat" in outfit["style_notes"]
    assert "black tie" not in outfit["style_notes"].lower()
    saved = (await db_session.scalars(select(Outfit).where(Outfit.user_id == test_user.id))).one()
    assert saved.ai_raw_response["_silhouette"] == ("suit" if use_suit else "tailored separates")
    assert bool(saved.ai_raw_response["_ai_model"]) is not use_suit
    history = await rec.RecommendationService(db_session)._get_structured_history(
        test_user, rec._structured_profile("wedding"),
    )
    assert history.core_outfits == {
        frozenset({suit.id, shoe.id} if use_suit else {blazer.id, proper_bottom.id, shoe.id})
    }
    assert history.appearances[shirt.id] == 1
    assert set(await db_session.scalars(
        select(ItemHistory.item_id).where(ItemHistory.outfit_id == saved.id)
    )) == set()
    inference.post.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("lacks", ["shirt", "shoes", "blazer", "dress trousers"])
async def test_formal_insufficient_inventory_is_explained_before_inference(
    client, auth_headers, db_session, test_user, monkeypatch, lacks,
):
    items = {
        "shirt": dress_shirt(), "shoes": dress_shoes(), "dress trousers": dress_trousers(),
        "blazer": garment("blazer", "tailored", formality="formal"),
    }
    items.pop(lacks)
    await seed(db_session, test_user, [
        *items.values(), garment("sneakers"), garment("jeans"), garment("t-shirt"),
        garment("pants", "chinos"), garment("dress"),
    ])
    ai = configure_ai(monkeypatch)
    inference = install_ollama_response(monkeypatch, lambda body: {})
    response = await client.post("/api/v1/outfits/suggest-options", headers=auth_headers, json={
        "occasion": "formal", "weather_override": {"temperature": 18},
    })
    assert response.status_code == 503, response.text
    assert response.json()["error_code"] == "OUTFIT_INCOMPLETE"
    error = response.json().get("detail", "")
    assert {"shirt": "dress shirt", "shoes": "dress footwear", "blazer": "blazer",
            "dress trousers": "dress trousers"}[lacks] in error.lower()
    inference.post.assert_not_awaited()
    ai.generate_text.assert_not_awaited()


def test_hard_weather_filters_apply_to_alternatives_and_use_wearing_window():
    profile = rec._structured_profile("wedding")
    linen = garment("suit", material="linen", season=["summer"])
    heavy = garment("suit", "heavyweight wool", material="wool")
    dress = dress_shirt()
    shoes = dress_shoes(material="leather")
    suede = dress_shoes(material="suede")
    hot_slots, _ = rec._structured_slots(
        profile, [dress, shoes, linen, heavy], weather(23, window_max=32), None, "summer",
    )
    assert linen in hot_slots["bottom"] and heavy not in hot_slots["bottom"]
    cold_slots, _ = rec._structured_slots(
        profile, [dress, shoes, suede, linen, heavy], weather(4, rain=90, window_min=-3), None, "winter",
    )
    assert heavy in cold_slots["bottom"] and linen not in cold_slots["bottom"]
    assert shoes in cold_slots["footwear"] and suede not in cold_slots["footwear"]


@pytest.mark.asyncio
async def test_overalls_batch_cap_exposure_and_fallback(monkeypatch, caplog):
    profile = rec._structured_profile("party")
    endpoint = AIEndpointConfig("http://ollama:11434/v1", text_model="gemma4:e2b")
    types = [
        garment("t-shirt", "graphic tee", name="Test Graphic Tee"),
        garment("shirt", "henley", name="Test Henley"),
        garment("t-shirt", "plain tee", name="Test Plain Tee"),
        garment("overalls", "indigo", material="denim"),
        garment("overalls", "cream", material="cotton"),
        garment("overalls", "olive", material="cotton"),
        garment("jeans"), garment("pants", "chinos"), garment("sneakers"), garment("boots"),
    ]
    conditions = weather(19)
    slots, note = rec._structured_slots(profile, types, conditions, None, "spring")

    def propose_three_overalls(body):
        catalog = json.loads(body["messages"][0]["content"].splitlines()[-1])
        picks = {slot: next(iter(choices)) for slot, choices in catalog.items()}
        overalls = [key for key, label in catalog["bottom"].items() if label.startswith("overalls,")]
        outfits = [dict(picks, bottom=key) for key in overalls]
        return {"choices": [{"message": {"content": json.dumps({"outfits": outfits})}}]}

    caplog.set_level(logging.INFO)
    call = install_ollama_response(monkeypatch, propose_three_overalls)
    outfits, numbers = await rec._structured_generate(
        SimpleNamespace(_get_headers=dict), endpoint, profile, slots, conditions, "", note, 3,
    )
    assert Counter(outfit["_silhouette"] for outfit in outfits) == {"overalls": 1, "separates": 2}
    assert sum(outfit["_ai_model"] is None for outfit in outfits) >= 2
    used = {numbers[n] for outfit in outfits for n in outfit["items"]}
    first = next(item for item in types if item.type == "overalls" and item.id in used)

    def off_catalog(body):
        return {"choices": [{"message": {"content": "invalid JSON"}}]}

    second_call = install_ollama_response(monkeypatch, off_catalog)
    exposure = rec.RotationHistory(Counter({first.id: 3}), set(), b"second")
    next_slots, note = rec._structured_slots(
        profile, [item for item in types if item.type != "jeans" and item.type != "pants"],
        conditions, None, "spring", history=exposure,
    )
    second, second_numbers = await rec._structured_generate(
        SimpleNamespace(_get_headers=dict), endpoint, profile, next_slots, conditions, "", note, 3,
        history=exposure,
    )
    assert len(second) == 3 and all(outfit["_silhouette"] == "overalls" for outfit in second)
    assert first.id not in {second_numbers[number] for number in second[0]["items"]}
    assert "silhouettes={'overalls': 3}" in caplog.text
    call.post.assert_awaited_once()
    second_call.post.assert_awaited_once()


def test_suits_and_blazers_use_visible_anchor_for_diversity():
    suit = rec.StructuredLook("1", "5", "9", "none", "none")
    same_suit = suit._replace(top="2")
    blazer = rec.StructuredLook("2", "6", "9", "none", "7")
    other_blazer = blazer._replace(top="3", midlayer="8")
    numbers = {n: garment("t-shirt").id for n in range(1, 10)}
    selected = rec._choose_structured_batch(
        [suit, same_suit, blazer, other_blazer], [suit, same_suit, blazer], numbers,
        rec.RotationHistory(Counter(), set(), b""), 3, set(), "formal",
        lower_body_shapes={"5": rec._SUIT}, blazer_layers=frozenset({"7", "8"}),
    )
    assert selected == [suit, blazer, other_blazer]
    repeated_suit_core = frozenset({numbers[5], numbers[9]})
    fresh = rec._choose_structured_batch(
        [same_suit, blazer], [same_suit], numbers,
        rec.RotationHistory(Counter(), set(), b"", {repeated_suit_core}), 1, set(), "formal",
        lower_body_shapes={"5": rec._SUIT}, blazer_layers=frozenset({"7", "8"}),
    )
    assert fresh == [blazer]


def test_elevated_dress_shirt_and_trousers_are_reserved_for_tailoring():
    profile = rec._structured_profile("date")
    shirt, trousers, shoes = dress_shirt(), dress_trousers(), dress_shoes()
    suit = garment("suit", material="wool")
    blazer = garment("blazer", formality="formal")
    options = {
        "top": {"1": shirt}, "bottom": {"2": trousers, "3": suit},
        "footwear": {"4": shoes}, "outerwear": {"none": None},
        "midlayer": {"none": None, "5": blazer},
    }
    planned, _ = rec._structured_combinations(options, profile, rec.LayerComfort(16, 16))
    assert planned == {("1", "2", "4", "5"): ("none",), ("1", "3", "4", "none"): ("none",)}


def test_elevated_suit_keeps_dress_shoes_when_casual_footwear_fills_shortlist():
    profile = rec._structured_profile("date")
    shirt = dress_shirt()
    suit = garment("suit", material="wool")
    oxfords = dress_shoes(material="leather")
    casual_shoes = [garment("sneakers", formality="smart-casual") for _ in range(8)]
    slots, _ = rec._structured_slots(
        profile, [shirt, suit, oxfords, *casual_shoes], weather(15), None, "fall",
    )
    assert shirt in slots["top"] and suit in slots["bottom"] and oxfords in slots["footwear"]
