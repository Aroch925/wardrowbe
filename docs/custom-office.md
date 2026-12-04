# Structured occasion recommendations

Phase 3 builds from the deployed Wardrowbe 1.14.0 Phase 2 baseline, `c70fd37a50c231cc27cab03cd67a43b4987c298c`. The existing occasion values select a profile. Wardrowbe saves the original requested occasion.

| Profile | Wardrowbe occasion values | Behavior |
| --- | --- | --- |
| Office | `office`, `work` | Casual workplace separates, sneakers or boots, and commuting outerwear when appropriate. |
| Social | `casual`, `weekend`, `party` | Casual separates with room for graphics or expressive patterns, non-athletic shoes, and commuting outerwear. |
| Elevated Social | `date`, `dinner`, `brunch`, `smart-casual` | Refined casual separates, clean jeans or trousers, and weather-driven commuting outerwear. Dress shoes require a refined top and chinos or tailored trousers. |
| Lounge | `lounge` | Comfortable tops and bottoms such as sweatpants. Slippers or other indoor footwear are optional. The profile skips commuting outerwear. |
| Professional | `business-casual`, `interview` | Existing Wardrowbe generation. |
| Formal | `formal`, `wedding` | Existing Wardrowbe generation. |
| Travel | `travel` | Existing Wardrowbe generation. |

Other occasions, single-outfit mode, mandatory pieces, and requests without the preferred local Ollama Gemma 4 E2B endpoint use existing Wardrowbe generation. Requests for a specific garment, including suits or other silhouettes, still use the mandatory-item path. Structured requests require eligible separates and return an incomplete-outfit error when the wardrobe cannot supply them. A small wardrobe may produce fewer than three unique options.

## Eligibility and generation

The profiles reuse Wardrowbe's availability query and garment metadata before the general 70-item shortlist. Explicit preferences inform the shortlist and prompt. Wardrobe edits apply on subsequent requests, and names and brands are independent of eligibility. The commuting profiles share the Phase 2 weather rules, including perceived temperature, temperature sensitivity, rain, and wind. Outfit notes report missing commute protection.

The model makes one call with slot-specific JSON enums and a 35-second inference deadline. Invalid, duplicate, and incompatible selections are replaced with distinct combinations from the same eligible slots. Captions use the garments in the final selection. Office, Social, and Elevated Social require footwear. The structured Lounge path alone permits a complete two-piece outfit without shoes. Wardrowbe's suggestion and history views already render the returned item list.

## Verify and deploy

Run these checks from `backend` with an isolated PostgreSQL database and Redis instance. With the stock image prompt, run the suite without the final `-k` line. The existing custom prompt differs from upstream in the two wording checks named below.

```sh
python -m py_compile app/services/recommendation_service.py tests/test_structured_office.py
python -m pytest -q tests/test_structured_office.py tests/test_recommendation_service.py \
  tests/test_item_scorer.py tests/test_weather_service.py tests/test_weather_override.py \
  tests/test_weather_api.py tests/test_ai_service.py \
  -k 'not test_prompt_contains_fashion_principles and not test_pre_ranking_hint_present'
```

1. Check the running Wardrowbe image version and back up the active service, prompt, and Compose override. The Phase 2 service SHA-256 is `420f93037a73689e720778d1437f381da0b5e8103c94403b0dd081bf219ed9dc`.
2. Stage `backend/app/services/recommendation_service.py` from the reviewed commit and check its syntax using the deployment image. The profile definitions and helpers are in this file, which is already mounted read-only at `/app/app/services/recommendation_service.py` in the backend. Keep the current custom prompt and Compose configuration.
3. After approval, replace the custom host file and run `docker compose up -d --no-deps --pull never --force-recreate backend`. Recreating the backend picks up the new inode after an atomic file replacement.
4. Check container readiness and the SHA-256 of the mounted file. Use the same image and mounted revision with isolated test services and a synthetic wardrobe to exercise `/api/v1/outfits/suggest-options`. Check for a `Structured … generation completed` log entry, saved outfits, and cold and warm timings.

To roll back, restore the backed-up Phase 2 service to the custom bind-mount path, recreate the backend with the same command, then verify readiness and the mounted SHA-256. After an upstream update, review the recommendation service, scorer helpers, garment taxonomy, and persistence before reapplying the patch.
