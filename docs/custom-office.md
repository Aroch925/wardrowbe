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
- In Phase 3.1, stable eligibility and fit often yielded identical pools. Phase 3.2 logs overlap and new candidates per slot and unique garments across consecutive batches. It also logs within-batch similarity, repeated indoor outfits, model selections replaced, and any diversity preferences it had to relax.

## Phase 3.2 rotation

The shortlist still caps tops at 12, bottoms at 8, footwear at 6, and outerwear at 6. When a slot exceeds its cap, the top slot reserves six places for high-suitability garments, four for pieces that have appeared less often or score well on the user's wear preferences, and two for exploration. Other slots scale those shares. Rotation and exploration use garments scoring at least 70% of the best candidate's fit. The model sees less recently suggested indoor pieces earlier in the catalog. Its numeric IDs still resolve in the suitability-ordered catalog used for deterministic selection.

The structured path reads up to 24 saved suggestions from the last 48 hours. Office, Social, and Elevated Social share this comparison history because they have overlapping indoor wardrobes. Lounge has its own history. On-demand, scheduled, and externally authored suggestions count as exposures. Manual and pairing outfits stay outside this history. Actual wear is scored independently from Wardrowbe's wear fields and preferences. Saving a suggestion does not write wear history.

The service prefers distinct indoor combinations across requests and different tops within a batch. It checks the model's selections against the valid candidate combinations and replaces repeats when suitable alternatives exist. A jacket change does not make a new indoor outfit. With a small wardrobe, the service allows repeats after exhausting the available diversity. It keeps weather, availability, and occasion eligibility in force.

Exclusion counts cover unavailable items, laundry, classifications, occasion and weather rules, swimwear, explicit preferences, and request or rejection exclusions. The commute line shows the adjusted apparent temperature and protection decision. The history snapshot is read at the start of a request, so requests issued concurrently can share the same snapshot.

### Phase 3.2 verification

A read-only production audit found two eligible jeans, two other eligible pants, and four eligible footwear items for the sampled Casual conditions. Seven regular shorts were excluded by the cooler forecast window, three swim pieces were reserved for swimming contexts, and four lounge bottoms and one other bottom failed the existing occasion or classification rules. One athletic shoe and one dress shoe fell outside the profile. The sampled warm requests felt like 19.0–19.6°C with low rain chance and light wind, leaving zero eligible commuting jackets under the existing rules. A colder sampled Office request offered four jackets.

The NAS benchmark ran three consecutive Casual requests per revision through Wardrowbe's isolated HTTP API. The synthetic fixture had 68 eligible tops, four bottoms, four footwear items, and zero eligible jackets at 19.6°C. Both revisions used Gemma 4 E2B in one isolated Ollama instance with the production resource limits. The model was unloaded before each revision's first request.

| Measurement | Phase 3.1 | Phase 3.2 |
| --- | ---: | ---: |
| Unique tops used across nine outfits | 4 | 6 |
| Distinct indoor outfits | 5 | 9 |
| Exact indoor repeats across batches | 4 | 0 |
| Distinct tops shortlisted | 12 | 16 |
| New shortlist tops in batches two and three | 0, 0 | 2, 2 |
| Cold request | 17.7 s | 19.4 s |
| Warm requests | 8.8 s, 8.8 s | 10.1 s, 9.8 s |

Gemma supplied all nine saved outfits in each run. The Phase 3.2 catalog order changed after the first request. This comparison measured the combined effect of rotation, presentation order, and validation.

## Phase 4 indoor layering

The structured path offers a separate midlayer slot with up to six candidates and a `none` choice. It uses the existing rotation for the midlayer shortlist. Shirts and knitwear can keep their standalone eligibility while also entering the midlayer pool. The service uses type, subtype, fabric, fit, formality, pattern, and relevant caption details to recognize open shirts, overshirts, cardigans, zip-up hoodies, crewneck and V-neck sweaters, and sweater vests. The same garment gets one request ID even when it can appear in multiple slots.

Layer pairings are checked for structure, fit, and combined warmth before inference. The same allowed combinations govern model selections and fallback. The service excludes insulated jackets, shells, and recognizable 3-in-1 configurations from the indoor pool. The wardrobe schema has no link between physical jacket configurations, so this relies on the garments' existing type and subtype metadata. Color, texture, and pattern coordination remain with the model.

The layer decision uses the user's cold sensitivity and the available wearing-window forecast. Below 55°F the prompt and deterministic fallback favor some layered looks. Layers remain optional from 55–65°F. At the warmer end of a forecast, only light combinations pass, and when the entire window is above 75°F the indoor layer slot stays empty. Combined warmth and restrictive fit can rule out layering even in colder weather. The commuting jacket uses the same Phase 2 rules as before.

Layered outfits are saved through the existing item and outfit tables. The service writes `base`, `midlayer`, and `outerwear` assignments. Existing validation and ordering use the assigned garment roles for that outfit. Wardrowbe's wardrobe types remain intact. The suggestion screen already displays the layer labels and the API returns garments in saved order. History and wear logging continue to use the actual item IDs.

Recent suggestions use those assignments when available, with canonical garment roles as the fallback for older records. The diversity check compares both full indoor outfits and their core base top, bottom, and footwear. A commuting jacket does not change either identity. Planning validates base and layer pairs once and groups all compatible jackets behind each indoor combination. Ranking uses one representative jacket per indoor outfit plus model-selected alternatives, with additional jacket variants available for very small wardrobes.

### Phase 4 benchmark

The NAS benchmark ran three consecutive Casual batches per revision at 10°C using the same synthetic wardrobe, isolated test data, and Gemma 4 E2B. Each revision started with the model unloaded. The shortlist retained 12 base tops, four bottoms, four footwear choices, and two commuting jackets. Phase 4 also retained six of nine eligible midlayers plus the empty option.

| Measurement | Phase 3.2 | Phase 4 |
| --- | ---: | ---: |
| Cold request | 17.3 s | 19.8 s |
| Warm requests | 10.5 s, 10.4 s | 12.9 s, 12.7 s |
| Unique base tops | 7 | 7 |
| Unique midlayers | 0 | 4 |
| Layered / simple outfits | 0 / 9 | 4 / 5 |
| Distinct indoor outfits and distinct cores | 9 / 9 | 9 / 9 |
| Exact indoor repeats | 0 | 0 |
| Model selections / deterministic fallback | 9 / 0 | 8 / 1 |

Phase 4 filtered 33–36 incompatible base-and-layer pairs per request, planned 768–816 indoor combinations in about 1 ms, and ranked the results in 4–5 ms. One model proposal failed validation and was replaced by a valid deterministic combination.

## Phase 4.1 required underlayers and Office graphics

The structured base slot accepts ordinary tees, henleys, polos, button-up shirts, and suitable knitwear. Flannels and eligible crewneck or V-neck sweaters can also enter the midlayer slot. The model is encouraged to put those sweaters over a shirt when practical. Turtlenecks can stand alone.

Sweatshirts, pullover and zip-up hoodies, cardigans, overshirts, and sweater vests require a compatible base top. The model and deterministic fallback use the same eligibility checks. A required thin undershirt contributes to the garment's ordinary warmth allowance. An incompatible or overly warm combination is excluded as a whole. The commuting outerwear slot follows its existing rules.

Office and Work apply a dedicated graphic rule to indoor upper garments using pattern and subtype metadata. Their otherwise eligible casual pieces remain available. Casual and Lounge allow graphic tees, and Elevated Social keeps its existing restrictions. The Office graphic exclusion also applies before the legacy shortlist and cache lookup. Required underlayers are validated in the structured path. Scheduled and other legacy modes retain their existing layering behavior.

Closed indoor layers such as sweatshirts and pullover hoodies supply the visually dominant top for variety checks. An underlying tee still contributes to the full indoor outfit identity, saved items, suggestion history, and wear records. Older records use their existing layer assignments and garment metadata.

The isolated regression suite passed 607 tests with the stock prompt, including the scheduled worker tests. A second run with the production prompt passed 282 tests, with the two stock-prompt wording checks below deselected.

### Phase 4.1 benchmark

Each revision handled three consecutive Work requests at 15°C through the isolated NAS API with Gemma 4 E2B and the same synthetic wardrobe. Each run started with the model unloaded. The shortlist retained 12 base tops, four bottoms, four footwear choices, two commuting jackets, and six midlayers plus the empty choice.

| Measurement | Phase 4 | Phase 4.1 |
| --- | ---: | ---: |
| Cold request | 19.7 s | 18.9 s |
| Warm requests | 12.4 s, 12.6 s | 12.5 s, 13.3 s |
| Model selections / deterministic fallback | 8 / 1 | 9 / 0 |
| Distinct indoor outfits / exact repeats | 9 / 0 | 9 / 0 |
| Layered / simple outfits | 2 / 7 | 8 / 1 |
| Sweatshirts or hoodies saved over a base | 0 | 8 |

Phase 4.1 produced nine distinct combinations of visible top, bottom, and footwear across the three batches. Every selected sweatshirt or hoodie had a base top, and no outfit included a graphic tee. Candidate combination planning and ranking took 10–12 ms combined per request in this sample.

## Phase 5 outfit silhouettes

Standard separates and their layering rules remain available for Office, Social, Elevated Social, and Lounge. Alternatives share the existing five-slot catalog, single Gemma 4 E2B call, 35-second inference deadline, and deterministic validation and fallback.

| Silhouette | Occasions | Required garments |
| --- | --- | --- |
| Standard or layered separates | Office, Social, Elevated Social, Lounge | Base top, ordinary bottom, and footwear where required by the existing profile |
| Overalls | Casual, Weekend, Party | Base top, overalls, and casual footwear |
| Tailored separates | Office, Social, Elevated Social, Formal, Wedding | Compatible base top, blazer, separate bottom, and appropriate footwear |
| Complete suit | Elevated Social, Formal, Wedding | Suitable base top, a complete `suit` entry, and dress footwear |

Overalls fill the single lower-body slot. They can take an open indoor layer if it is compatible. The batch offers at most one overalls outfit when ordinary separates are available. The same limit applies to complete suits in Elevated Social when ordinary separates are available. Office keeps its graphic and footwear rules. Blazers occupy the one indoor styling-layer slot and leave the commuting jacket slot available. Formal tailoring requires dress trousers and dress footwear. A complete suit occupies the lower-body slot and includes its own jacket.

Formal and Wedding use general formal-guest rules, prefer complete suits, and also allow sufficiently dressy tailored separates. If the eligible inventory cannot make a formal outfit, the API returns `OUTFIT_INCOMPLETE` with the missing requirements. The suggestion request has no dress-code field. Tuxedos and other explicit ceremonial pieces are outside this profile, and it adds no necktie requirement. Wardrowbe has no component linkage for separately stored suit jackets and trousers. Those pieces can be considered as tailored separates when suitably classified. Dresses and jumpsuits retain their existing legacy handling.

The ordinary shortlist limits remain in use, with up to three entries added per relevant alternative category. Elevated Social also retains up to two dress-shoe candidates when tailored options are available. The same fit, wear, and exposure rotation applies to each pool. Explicitly heavy tailoring is excluded in hot conditions, and lightweight summer suits or overalls are excluded when the forecast includes freezing conditions. Open or rain-sensitive shoes are screened for the relevant conditions. Commuting protection and missing-protection notices still use the existing weather rules.

Exact indoor outfit identity keeps every actual garment. The visible comparison uses the suit or blazer as the dominant tailored garment and gives overalls additional weight in batch variety. Changing the commuting coat leaves both indoor comparisons intact. Persisted outfit records keep their Wardrowbe item types, UUIDs, canonical order, and layer assignments. Scheduled single-outfit, mandatory-item, unsupported occasion, and non-Gemma generation still use the legacy path.

The isolated backend regression suite passed 634 tests with the stock prompt. The recommendation and worker suite passed 362 tests with the production prompt and the two stock-prompt wording checks deselected.

### Phase 5 benchmark

Each scenario generated three consecutive batches of three outfits through an isolated NAS API with Gemma 4 E2B and a synthetic wardrobe. The model was unloaded before each cold request. Each scenario used a fresh suggestion history.

| Occasion | Conditions | Cold | Warm | Saved silhouettes | Model / deterministic | Model proposals rejected |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Casual | 17°C, dry | 20.0 s | 13.3 s, 14.1 s | 7 separates, 2 overalls | 6 / 3 | 3 |
| Office | 4°C, dry | 20.6 s | 12.6 s, 13.5 s | 9 separates | 6 / 3 | 3 |
| Elevated Social | 15°C, dry | 20.1 s | 14.5 s, 14.6 s | 5 separates, 3 tailored, 1 suit | 7 / 2 | 2 |
| Formal | 4°C, rain | 19.1 s | 12.0 s, 12.2 s | 6 suits, 3 tailored | 2 / 7 | 1 |

Across the 36 outfits, each occasion had zero exact indoor or visible outfit repeats. The rainy Formal run saved a suitable commuting coat in all nine outfits. It used six distinct suit-and-shoe combinations, then selected fresh tailored outfits. The largest catalog produced 3,006 planned indoor combinations, and planning plus ranking took at most 108 ms per request.

With a wardrobe containing only ordinary separates, a warm Casual batch returned three valid outfits in 13.1 seconds. The same wardrobe returned an incomplete-inventory response for Formal before sending an inference request.

## Verify and deploy

Run these checks from `backend` with an isolated PostgreSQL database and Redis instance. With the stock image prompt, run the suite without the final `-k` line. The existing custom prompt differs from upstream in the two wording checks named below.

```sh
python -m py_compile app/services/recommendation_service.py tests/test_structured_silhouettes.py
python -m pytest -q tests/test_structured_silhouettes.py tests/test_layering_semantics.py tests/test_structured_layers.py \
  tests/test_structured_rotation.py \
  tests/test_recommendation_bottoms.py \
  tests/test_structured_office.py \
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

### Phase 3.2 rollout and rollback

Phase 3.2 uses the existing backend and worker service mounts. Back up the deployed Phase 3.1 source and Compose override. After approval, replace the service bind-mount source with the reviewed Phase 3.2 file and recreate only the backend and worker using the Phase 3.1 command above. Verify readiness and the mounted hashes on both containers.

To roll back, restore the Phase 3.1 service file and recreate the same two containers. Its SHA-256 is `744526ebcad1d127c32aafb61bdf9bfb62ba341eb2b2d4a6eed61a3162dc31bf`. Rotation uses existing saved outfits, so rollback requires no data changes.

### Phase 4 rollout and rollback

Phase 4 stays in the existing read-only recommendation service bind mount for both the backend and worker. Keep the Compose configuration and the existing prompt. Take a copy of the working Phase 3.2 service, then use the same approved two-container recreation command documented above. Verify both mounted hashes, backend health, and worker startup. The isolated layering tests verify that the standard suggestion and feedback APIs can save, display, and record wear for both upper garments.

To roll back, restore the Phase 3.2 service file and recreate the backend and worker. The Phase 3.2 file SHA-256 is `98ee6ad8f5b9e1c1a421cc60ccfd65556015b1c37a33d267a61416fdc7f5105d`. Phase 4 outfits and their layer assignments remain in the existing tables.

### Phase 4.1 rollout and rollback

Phase 4.1 uses the same service file in the existing read-only backend and worker mounts. Back up the deployed Phase 4 file before applying the tested revision. After approval, recreate both services with the same Compose command, then verify each file hash, backend readiness, and worker startup.

To roll back, restore the Phase 4 service file and recreate the backend and worker. The Phase 4 file SHA-256 is `f2f2da4c9ffc3c94c98042fb379a2332ec26ccf9ca434cdbd417e4b35c9b317f`. Saved outfits retain their existing layer assignments.

### Phase 5 rollout and rollback

The Phase 5 runtime change is confined to the recommendation service. The backend and worker already mount this file read-only. Verify and back up the active Phase 4.1 service, prompt, and Compose override. Stage the service from the reviewed Phase 5 commit and syntax-check it in the deployed image. Validate the Compose config and, after approval, replace the host service file atomically. Run `docker compose up -d --no-deps --pull never --force-recreate --wait backend worker`. Verify the mounted file SHA-256 in both containers, backend readiness, and worker startup.

To roll back, restore the Phase 4.1 service from the backup and recreate both services with the same command. Its service SHA-256 is `8b766c7d41550e58e05092a2dc558471eb3fa526e13bf470dca374ef550d19cf`. Phase 5 saved outfits use existing Wardrowbe records and remain readable after rollback.
