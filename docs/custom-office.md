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

## Phase 3.1 bottom eligibility

Swimwear is identified by normalized subtype, including swim trunks, swim shorts, board shorts, bathing suits, and swimwear. The recommendation service offers swimwear only in explicit beach or swimming contexts. In Wardrowbe 1.14.0, `beach` is the applicable existing public occasion.

Regular shorts require a comfort-adjusted apparent temperature of at least 18.3°C (65°F). The service uses the colder of the current apparent temperature and the wearing-window low when available. It applies the same bounded cold sensitivity adjustment used by the commute rules once. Over 23.9°C (75°F), the prompt favors shorts where the occasion permits them. The structured fallback favors shorts among equally diverse combinations in that range. Trousers remain eligible and Office and Elevated Social continue to exclude shorts.

The same rules apply before structured slot creation and before the legacy shortlist or partial outfit fill. Cached outfits containing ineligible garments are skipped. A mandatory selection that conflicts with the rules is rejected. If filtering leaves no suitable piece for a previously covered region, the request reports insufficient eligible inventory.

## Candidate pool diagnostics

- `candidate pools eligible=… retained=…` reports eligible garment counts before the existing caps and retained counts after the caps. The `catalog` line reports the actual candidates after cross-slot compatibility checks. These counts exclude empty choices such as no jacket.
- The previous-request line reports whether the ordered pools match the last successful request for the same user and profile in that backend process. It counts repeated saved garment combinations separately for model selections and deterministic fallback. The comparison state is bounded and in memory. Logs contain no garment names, IDs, pool fingerprints, or prompts.
- Structured candidate ranking uses weather, season, formality for the indoor pieces, and explicit preferences. Last-worn date breaks equal fit scores. If those inputs and the database's order of exact ties stay stable, the pools usually stay identical. Earlier suggestions do not affect structured ranking or avoid repeats across requests. Explicit exclusions and same-day rejections can change the pool. Legacy generation still receives its existing wear and suggestion history.

## Verify and deploy

Run these checks from `backend` with an isolated PostgreSQL database and Redis instance. With the stock image prompt, run the suite without the final `-k` line. The existing custom prompt differs from upstream in the two wording checks named below.

```sh
python -m py_compile app/services/recommendation_service.py tests/test_recommendation_bottoms.py
python -m pytest -q tests/test_recommendation_bottoms.py tests/test_structured_office.py \
  tests/test_recommendation_service.py tests/test_notification_workers.py \
  tests/test_item_scorer.py tests/test_weather_service.py tests/test_weather_override.py \
  tests/test_weather_api.py tests/test_ai_service.py \
  -k 'not test_prompt_contains_fashion_principles and not test_pre_ranking_hint_present'
```

1. Check the running Wardrowbe image version and back up the active service, prompt, and Compose override. The Phase 2 service SHA-256 is `420f93037a73689e720778d1437f381da0b5e8103c94403b0dd081bf219ed9dc`.
2. Stage `backend/app/services/recommendation_service.py` from the reviewed commit and check its syntax using the deployment image. The profile definitions and helpers are in this file, which is already mounted read-only at `/app/app/services/recommendation_service.py` in the backend. Keep the current custom prompt and Compose configuration.
3. After approval, replace the custom host file and run `docker compose up -d --no-deps --pull never --force-recreate backend`. Recreating the backend picks up the new inode after an atomic file replacement.
4. Check container readiness and the SHA-256 of the mounted file. Use the same image and mounted revision with isolated test services and a synthetic wardrobe to exercise `/api/v1/outfits/suggest-options`. Check for a `Structured … generation completed` log entry, saved outfits, and cold and warm timings.

To roll back, restore the backed-up Phase 2 service to the custom bind-mount path, recreate the backend with the same command, then verify readiness and the mounted SHA-256. After an upstream update, review the recommendation service, scorer helpers, garment taxonomy, and persistence before reapplying the patch.

### Phase 3.1 rollout and rollback

The on-demand backend and the scheduled notification worker both import the recommendation service. In the Phase 3 installation, only the backend mounts the customized Python file. For Phase 3.1, keep the existing backend bind mount and add the same read-only service mount to `worker.volumes` in the automatically loaded `docker-compose.override.yml`.

```yaml
services:
  worker:
    volumes:
      - /mnt/user/appdata/wardrowbe/custom-backend/recommendation_service.py:/app/app/services/recommendation_service.py:ro
```

Merge that volume into the existing worker service config. Keep its existing settings and stock prompt. Back up the Phase 3 service file and Compose override, stage and syntax-check the new service file, and validate the effective config with `docker compose config --quiet`. After approval, replace the custom file and recreate only `backend` and `worker` with `docker compose up -d --no-deps --pull never --force-recreate backend worker`. Verify backend readiness, worker startup, and the mounted file hash in both containers.

For a Phase 3.1 rollback, restore the Phase 3 service file and the previous worker mount configuration from the backup, then recreate those same two services. Expect the Phase 3 file on the backend and the stock service on the worker. The Phase 3 service SHA-256 is `9c353c807dc204f49d0a299b5b8dca7b728cce7400184bfda2fc9b958a71df24`.
