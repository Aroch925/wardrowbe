import json
from collections import Counter
from types import SimpleNamespace

import pytest

from app.models.outfit import Outfit, OutfitItem, OutfitSource
from app.services import recommendation_service as rec
from app.services.ai_service import AIEndpointConfig
from tests.test_recommendation_bottoms import configure_ai
from tests.test_structured_layers import _selection_for
from tests.test_structured_office import garment, install_ollama_response, weather


@pytest.mark.parametrize("item_type,subtype", [
    ("t-shirt", None), ("shirt", "henley"), ("polo", None), ("shirt", "button-up"),
    ("shirt", "flannel"), ("sweater", "turtleneck"), ("sweater", "crewneck"),
])
def test_plain_standalone_and_dual_role_tops_are_still_eligible(item_type, subtype):
    top = garment(item_type, subtype)
    profile = rec._structured_profile("office")
    assert rec._structured_indoor_slot(profile, top) == "top"
    if subtype == "turtleneck":
        assert rec._midlayer_kind(profile, top) is None
    elif subtype == "crewneck":
        assert rec._midlayer_kind(profile, top) == "pullover"


@pytest.mark.parametrize("item_type,subtype,expected", [
    ("sweatshirt", None, "sweatshirt"),
    ("hoodie", "pullover", "pullover hoodie"),
    ("hoodie", "zip-up", "zip hoodie"),
    ("shirt", "overshirt", "open shirt"),
    ("cardigan", None, "cardigan"),
    ("vest", "sweater vest", "sweater vest"),
    ("top", "crewneck sweatshirt", "sweatshirt"),
])
def test_dependent_garments_are_never_standalone(item_type, subtype, expected):
    garment_needing_shirt = garment(item_type, subtype)
    profile = rec._structured_profile("office")
    assert rec._structured_indoor_slot(profile, garment_needing_shirt) is None
    assert rec._midlayer_kind(profile, garment_needing_shirt) == expected

    top = garment("t-shirt", material="cotton")
    assert rec._compatible_midlayer(profile, top, garment_needing_shirt, rec.LayerComfort(15, 15))
    options = {
        "top": {"1": garment_needing_shirt},
        "bottom": {"2": garment("jeans")},
        "footwear": {"3": garment("boots")},
        "outerwear": {"none": None},
        "midlayer": {"none": None},
    }
    combinations, _ = rec._structured_combinations(options, profile, rec.LayerComfort(15, 15))
    assert not combinations


@pytest.mark.parametrize("occasion", ["office", "work", "casual", "lounge", "date"])
def test_graphic_rule_tracks_occasion_without_applying_office_refinement(occasion):
    profile = rec._structured_profile(occasion)
    print_by_pattern = garment("t-shirt", pattern="graphic")
    print_by_subtype = garment("t-shirt", "Logo print")
    graphic_layer = garment("cardigan", pattern="graphic")
    oversized_plain = garment("t-shirt", tags={"fit": "oversized"})
    sweatshirt = garment("sweatshirt")

    accepts_graphic = occasion in {"casual", "lounge"}
    for tee in (print_by_pattern, print_by_subtype):
        assert (rec._structured_indoor_slot(profile, tee) == "top") is accepts_graphic
        if occasion in {"office", "work"}:
            assert not rec._recommendation_item_eligible(tee, occasion, "warm")
    assert (rec._midlayer_kind(profile, graphic_layer) == "cardigan") is accepts_graphic
    assert (rec._structured_indoor_slot(profile, oversized_plain) == "top") is (occasion != "date")
    assert (rec._midlayer_kind(profile, sweatshirt) == "sweatshirt") is (occasion != "date")


@pytest.mark.parametrize("layer_type,subtype,kind", [
    ("sweatshirt", None, "sweatshirt"),
    ("hoodie", "pullover", "pullover hoodie"),
    ("hoodie", "zip-up", "zip hoodie"),
])
@pytest.mark.asyncio
async def test_api_persists_underlying_tee_and_dependent_layer(
    client, auth_headers, db_session, test_user, monkeypatch, layer_type, subtype, kind,
):
    base = garment("t-shirt", name="Test Base Tee")
    layer = garment(layer_type, subtype, name="Test Layer")
    graphic = garment("t-shirt", "graphic tee", name="Test Office Exclusion")
    bottom = garment("jeans", name="Test Jeans")
    shoes = garment("sneakers", name="Test Sneakers")
    for item in (base, layer, graphic, bottom, shoes):
        item.user_id = test_user.id
        db_session.add(item)
    await db_session.commit()
    configure_ai(monkeypatch)

    def model(body):
        catalog = json.loads(body["messages"][0]["content"].splitlines()[-1])
        assert "graphic tee" not in " ".join(catalog["top"].values())
        assert len(catalog["top"]) == 1
        return _selection_for(body, midlayer=kind)

    inference = install_ollama_response(monkeypatch, model)
    response = await client.post(
        "/api/v1/outfits/suggest", headers=auth_headers,
        json={"occasion": "work", "weather_override": {"temperature": 15}},
    )
    assert response.status_code == 200, response.text
    outfit = response.json()
    assert [item["id"] for item in outfit["items"]] == [
        str(base.id), str(layer.id), str(bottom.id), str(shoes.id),
    ]
    assert [item["layer_type"] for item in outfit["items"]] == ["base", "midlayer", None, None]
    if kind == "zip hoodie":
        assert "Wear Test Layer open over Test Base Tee." in outfit["style_notes"]
    else:
        assert outfit["reasoning"] == "Test Layer & Test Jeans"
        assert "Layer Test Layer over Test Base Tee." in outfit["style_notes"]
    inference.post.assert_awaited_once()


@pytest.mark.asyncio
async def test_no_compatible_base_layer_means_no_outfit(
    client, auth_headers, db_session, test_user, monkeypatch,
):
    wardrobe = [garment("hoodie"), garment("sweatshirt"), garment("jeans"), garment("sneakers")]
    for item in wardrobe:
        item.user_id = test_user.id
    db_session.add_all(wardrobe)
    await db_session.commit()
    configure_ai(monkeypatch)
    model = install_ollama_response(monkeypatch, lambda body: {})
    response = await client.post(
        "/api/v1/outfits/suggest", headers=auth_headers,
        json={"occasion": "casual", "weather_override": {"temperature": 10}},
    )
    assert response.status_code == 503
    assert response.json()["error_code"] == "OUTFIT_INCOMPLETE"
    model.post.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("temperature", [15, 22])
async def test_fallback_rejects_a_standalone_sweatshirt_even_when_warm(temperature, monkeypatch):
    profile = rec._structured_profile("casual")
    tee = garment("t-shirt")
    sweatshirt = garment("sweatshirt", material="fleece")
    pants, shoes = garment("jeans"), garment("sneakers")
    slots, note = rec._structured_slots(
        profile, [tee, sweatshirt, pants, shoes], weather(temperature), None, "winter",
    )

    def invalid_model(body):
        catalog = json.loads(body["messages"][0]["content"].splitlines()[-1])
        pick = {slot: next(iter(choices)) for slot, choices in catalog.items()}
        pick["top"] = "99"
        return {"choices": [{"message": {"content": json.dumps({"outfits": [pick]})}}]}

    inference = install_ollama_response(monkeypatch, invalid_model)
    outfits, numbers = await rec._structured_generate(
        SimpleNamespace(_get_headers=dict),
        AIEndpointConfig("http://ollama:11434/v1", text_model="gemma4:e2b"),
        profile, slots, weather(temperature), "", note, 3,
    )
    assert len(outfits) == (2 if temperature == 15 else 1)
    assert all(outfit["layers"]["base"] == str(tee.id) and not outfit["_ai_model"] for outfit in outfits)
    assert any(sweatshirt.id in {numbers[key] for key in outfit["items"]} for outfit in outfits) == (
        temperature == 15
    )
    inference.post.assert_awaited_once()


def test_hidden_tee_changes_keep_item_identity_but_do_not_win_diversity():
    first = rec.StructuredLook("1", "3", "5", "none", "7")
    same_sweatshirt = first._replace(top="2")
    distinct = first._replace(midlayer="8", bottom="4", footwear="6")
    numbers = {number: garment("t-shirt").id for number in range(1, 9)}
    selected = rec._choose_structured_batch(
        [first, same_sweatshirt, distinct], [first, same_sweatshirt], numbers,
        rec.RotationHistory(Counter(), set(), b""), 2, set(), "office",
        covering_layers=frozenset({"7", "8"}),
    )
    assert selected == [first, distinct]
    assert first.indoor != same_sweatshirt.indoor


@pytest.mark.asyncio
async def test_saved_closed_layers_supply_visible_history_and_keep_the_hidden_base(db_session, test_user):
    base, layer, bottom, shoes = [
        garment(kind, user_id=test_user.id) for kind in ("t-shirt", "sweatshirt", "jeans", "sneakers")
    ]
    db_session.add_all([base, layer, bottom, shoes])
    outfit = Outfit(user_id=test_user.id, source=OutfitSource.on_demand, occasion="office")
    db_session.add(outfit)
    await db_session.flush()
    for position, (item, role) in enumerate(
        [(base, "base"), (layer, "midlayer"), (bottom, None), (shoes, None)]
    ):
        db_session.add(OutfitItem(outfit_id=outfit.id, item_id=item.id, position=position, layer_type=role))
    await db_session.commit()
    history = await rec.RecommendationService(db_session)._get_structured_history(
        test_user, rec._structured_profile("work"),
    )
    assert history.indoor_outfits == {frozenset({base.id, layer.id, bottom.id, shoes.id})}
    assert history.core_outfits == {frozenset({layer.id, bottom.id, shoes.id})}
    assert history.appearances[base.id] == 1
