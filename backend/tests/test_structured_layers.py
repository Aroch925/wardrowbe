import json
import logging
from collections import Counter
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.models.item import ItemHistory
from app.models.outfit import Outfit, OutfitItem, OutfitSource
from app.models.preference import UserPreference
from app.services import recommendation_service as rec
from app.services.ai_service import AIEndpointConfig
from tests.test_recommendation_bottoms import configure_ai
from tests.test_structured_office import garment, install_ollama_response, weather


@pytest.mark.parametrize(
    "base_type,base_subtype,layer_type,layer_subtype,expected",
    [
        ("t-shirt", None, "shirt", "Flannel", "open shirt"),
        ("shirt", "henley", "jacket", "Overshirt", "open shirt"),
        ("t-shirt", None, "cardigan", None, "cardigan"),
        ("shirt", "Oxford", "sweater", "Crewneck", "pullover"),
        ("shirt", "Oxford", "sweater", "V-neck", "pullover"),
        ("t-shirt", None, "hoodie", "Full-zip hoodie", "zip hoodie"),
        ("shirt", "Henley", "sweater", "Button-front knit", "cardigan"),
        ("shirt", "Oxford", "vest", "Sweater vest", "sweater vest"),
    ],
)
def test_metadata_driven_compatible_indoor_layers(
    base_type, base_subtype, layer_type, layer_subtype, expected,
):
    profile = rec._structured_profile("casual")
    base = garment(base_type, base_subtype)
    layer = garment(layer_type, layer_subtype)
    assert rec._midlayer_kind(profile, layer) == expected
    assert rec._compatible_midlayer(profile, base, layer, rec.LayerComfort(3, 8))


def test_dual_roles_respect_occasion_rules_and_exclude_winter_shells():
    office, social, elevated, lounge = (
        rec._structured_profile(occasion) for occasion in ("office", "casual", "date", "lounge")
    )
    flannel = garment("shirt", "flannel", pattern="plaid")
    zip_hoodie = garment("hoodie", ai_description="Cotton hoodie with a full-length zipper.")
    graphic = garment("shirt", "overshirt", pattern="graphic")
    sweater = garment("sweater", "crewneck")
    cardigan = garment("cardigan")
    heavy = [
        garment("jacket", "insulated overshirt", material="down"),
        garment("jacket", "3-in-1 winter jacket"),
        garment("jacket", "rain shell overshirt"),
        garment("jacket", "overshirt", ai_description="Sherpa lined."),
    ]
    assert rec._structured_indoor_slot(office, flannel) == "top"
    assert rec._midlayer_kind(office, flannel) == "open shirt"
    assert rec._structured_indoor_slot(office, sweater) == "top"
    assert rec._midlayer_kind(office, sweater) == "pullover"
    assert rec._structured_indoor_slot(social, zip_hoodie) is None
    assert rec._midlayer_kind(social, zip_hoodie) == "zip hoodie"
    assert rec._midlayer_kind(lounge, cardigan) == "cardigan"
    assert rec._midlayer_kind(lounge, flannel) is None
    assert rec._midlayer_kind(elevated, cardigan) == "cardigan"
    assert rec._midlayer_kind(elevated, graphic) is None
    assert rec._midlayer_kind(elevated, zip_hoodie) is None
    assert all(rec._midlayer_kind(office, item) is None for item in heavy)


def test_compatibility_considers_collars_bulk_fit_and_wearing_window():
    profile = rec._structured_profile("office")
    shirt = garment("shirt", "oxford")
    flannel = garment("shirt", "flannel")
    tee = garment("t-shirt")
    wool = garment("sweater", "crewneck", material="wool")
    chunky = garment("sweater", "chunky crewneck", material="wool")
    hoodie = garment("hoodie", "zip-up")
    oversized = garment("t-shirt", tags={"fit": "oversized"})
    fitted = garment("cardigan", tags={"fit": "slim"})
    cold = rec.LayerComfort(2, 9)
    assert not rec._compatible_midlayer(profile, flannel, flannel, cold)
    assert not rec._compatible_midlayer(profile, shirt, flannel, cold)
    assert not rec._compatible_midlayer(profile, chunky, wool, cold)
    assert not rec._compatible_midlayer(profile, hoodie, garment("hoodie", "zip-up"), cold)
    assert not rec._compatible_midlayer(profile, oversized, fitted, cold)
    assert rec._compatible_midlayer(profile, shirt, wool, cold)
    assert rec._compatible_midlayer(profile, tee, flannel, rec.LayerComfort(20, 22))
    assert not rec._compatible_midlayer(profile, tee, wool, rec.LayerComfort(20, 22))
    assert not rec._compatible_midlayer(profile, tee, flannel, rec.LayerComfort(25, 25))
    adjusted = rec._layer_comfort(
        weather(16, window_min=10, window_max=24),
        UserPreference(cold_threshold=10, temperature_sensitivity="high"),
    )
    assert adjusted == rec.LayerComfort(5, 19)
    assert adjusted.suggested_layers(3) == 1
    assert rec._compatible_midlayer(profile, tee, flannel, adjusted)
    assert not rec._compatible_midlayer(profile, tee, wool, adjusted)


def test_no_compatible_layers_leave_standalone_tops_available():
    profile = rec._structured_profile("casual")
    only_top = garment("shirt", "Flannel")
    slots, _ = rec._structured_slots(profile, [only_top], weather(3), None, "winter")
    assert slots["top"] == [only_top]
    assert slots["midlayer"] == [None]


def _selection_for(body, **choices):
    catalog = json.loads(body["messages"][0]["content"].splitlines()[-1])
    picks = {slot: next(iter(opts)) for slot, opts in catalog.items()}
    for slot, label in choices.items():
        picks[slot] = next(key for key, value in catalog[slot].items() if label in value)
    return {"choices": [{"message": {"content": json.dumps({"outfits": [picks]})}}]}


@pytest.mark.asyncio
async def test_compatible_layers_save_in_role_order_and_record_wear(
    client, auth_headers, db_session, test_user, monkeypatch,
):
    base = garment("shirt", "henley", name="Test Henley")
    flannel = garment("shirt", "flannel", name="Test Flannel")
    jacket = garment("jacket", "puffer", material="down", name="Test Winter Jacket")
    bottom = garment("jeans", name="Test Jeans")
    shoes = garment("boots", "chelsea", name="Test Boots")
    pieces = [base, flannel, jacket, bottom, shoes]
    for item in pieces:
        item.user_id = test_user.id
    db_session.add_all(pieces)
    await db_session.commit()
    configure_ai(monkeypatch)
    inference = install_ollama_response(
        monkeypatch, lambda body: _selection_for(body, top="henley", midlayer="flannel"),
    )
    result = await client.post(
        "/api/v1/outfits/suggest", headers=auth_headers,
        json={"occasion": "office", "weather_override": {"temperature": -2}},
    )
    assert result.status_code == 200, result.text
    outfit = result.json()
    assert [item["id"] for item in outfit["items"]] == [str(item.id) for item in pieces]
    assert [item["layer_type"] for item in outfit["items"]] == [
        "base", "midlayer", "outerwear", None, None,
    ]
    assert [item["type"] for item in outfit["items"][:3]] == ["shirt", "shirt", "jacket"]
    assert "Wear Test Flannel open over Test Henley." in outfit["style_notes"]
    assert "Remove Test Winter Jacket indoors." in outfit["style_notes"]
    inference.post.assert_awaited_once()
    response = await client.post(
        f"/api/v1/outfits/{outfit['id']}/feedback", headers=auth_headers, json={"worn": True},
    )
    assert response.status_code == 200, response.text
    worn = (await db_session.scalars(select(ItemHistory.item_id))).all()
    assert {item.id for item in pieces} <= set(worn)


@pytest.mark.asyncio
@pytest.mark.parametrize("duplicate_role", ["top", "outerwear"])
async def test_model_cannot_reuse_a_layer_id_and_fallback_stays_compatible(
    monkeypatch, caplog, duplicate_role,
):
    profile = rec._structured_profile("office")
    tee = garment("t-shirt")
    dual = garment("shirt", "flannel") if duplicate_role == "top" else garment("jacket", "overshirt")
    slot_options = {
        "top": [tee, dual] if duplicate_role == "top" else [tee],
        "bottom": [garment("jeans")],
        "footwear": [garment("boots")],
        "outerwear": [None] if duplicate_role == "top" else [dual],
        "midlayer": [None, dual],
    }

    def invalid(body):
        catalog = json.loads(body["messages"][0]["content"].splitlines()[-1])
        picks = {slot: next(iter(opts)) for slot, opts in catalog.items()}
        existing = next(key for key, label in catalog[duplicate_role].items() if dual.subtype in label)
        picks[duplicate_role] = existing
        picks["midlayer"] = existing
        return {"choices": [{"message": {"content": json.dumps({"outfits": [picks]})}}]}

    inference = install_ollama_response(monkeypatch, invalid)
    with caplog.at_level(logging.INFO, logger=rec.__name__):
        outfits, mapping = await rec._structured_generate(
            SimpleNamespace(_get_headers=dict),
            AIEndpointConfig("http://ollama:11434/v1", text_model="gemma4:e2b"),
            profile, slot_options, weather(8), "", "", 1,
        )
    [outfit] = outfits
    assert outfit["_ai_model"] is None
    assert len(outfit["items"]) == len(set(outfit["items"]))
    assert list(mapping.values()).count(dual.id) == 1
    assert "model_rejected=1" in caplog.text
    if duplicate_role == "outerwear":
        assert outfit["layers"]["outerwear"] == str(dual.id)
        assert "midlayer" not in outfit["layers"]
    else:
        assert outfit["layers"]["base"] == str(tee.id)
        assert outfit["layers"]["midlayer"] == str(dual.id)
    inference.post.assert_awaited_once()


@pytest.mark.asyncio
async def test_history_distinguishes_an_overshirt_midlayers_from_commuting_jackets_and_old_rows(
    db_session, test_user,
):
    top, layer, bottom, jacket = [
        garment(kind, user_id=test_user.id)
        for kind in ("shirt", "jacket", "jeans", "jacket")
    ]
    db_session.add_all([top, layer, bottom, jacket])
    layered = Outfit(user_id=test_user.id, source=OutfitSource.on_demand, occasion="casual")
    historical = Outfit(user_id=test_user.id, source=OutfitSource.on_demand, occasion="office")
    db_session.add_all([layered, historical])
    await db_session.flush()
    for outfit, pieces in (
        (layered, [(top, "base"), (layer, "midlayer"), (bottom, None), (jacket, "outerwear")]),
        (historical, [(top, None), (bottom, None), (jacket, None)]),
    ):
        for position, (item, assignment) in enumerate(pieces):
            db_session.add(OutfitItem(
                outfit_id=outfit.id, item_id=item.id, position=position, layer_type=assignment,
            ))
    await db_session.commit()
    history = await rec.RecommendationService(db_session)._get_structured_history(
        test_user, rec._structured_profile("office"),
    )
    assert history.indoor_outfits == {
        frozenset({top.id, bottom.id, layer.id}), frozenset({top.id, bottom.id}),
    }
    assert history.core_outfits == {frozenset({top.id, bottom.id})}
    assert history.appearances == Counter({top.id: 2, bottom.id: 2, jacket.id: 2, layer.id: 1})


def test_batch_keeps_distinct_cores_while_rejecting_exact_layered_repeats():
    first = rec.StructuredLook("1", "3", "5", "8", "7")
    same_layer_new_jacket = first._replace(outerwear="9")
    first_simple = first._replace(midlayer="none")
    distinct_core = rec.StructuredLook("2", "4", "6", "8", "none")
    ids = {key: garment("shirt").id for key in range(1, 10)}
    previous = rec.RotationHistory(
        Counter(), {frozenset(ids[int(key)] for key in first.indoor)}, b"",
    )
    selected = rec._choose_structured_batch(
        [first, same_layer_new_jacket, first_simple, distinct_core],
        [first, same_layer_new_jacket], ids, previous, 2, set(), "office",
    )
    assert selected == [first_simple, distinct_core]
