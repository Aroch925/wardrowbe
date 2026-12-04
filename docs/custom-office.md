# Structured office recommendations

This customization is based on Wardrowbe 1.14.0. It handles regular office recommendations when the preferred enabled text endpoint is local Ollama with Gemma 4 E2B. Requests for other occasions, mandatory pieces, or single-outfit mode use Wardrowbe's usual generation path.

The office generator builds separate pools for tops, bottoms, footwear, and commuting outerwear from the available wardrobe before the general prompt's 70-item cutoff. Weather and garment metadata determine jacket eligibility. If the available jackets do not provide suitable commute protection, the outfit notes identify the gap. The model receives a constrained catalog and the service validates its picks before saving through Wardrowbe's existing persistence path.

Run the tests from `backend` against dedicated test PostgreSQL and Redis instances. The stock recommendation suite tests the original prompt wording. When testing with the custom prompt, omit the two stock wording checks.

```sh
python -m py_compile app/services/recommendation_service.py tests/test_structured_office.py
python -m pytest -q tests/test_structured_office.py tests/test_recommendation_service.py \
  tests/test_item_scorer.py tests/test_weather_service.py tests/test_weather_override.py \
  tests/test_weather_api.py tests/test_ai_service.py \
  -k 'not test_prompt_contains_fashion_principles and not test_pre_ranking_hint_present'
```

For a deployment using stock images, the service file and optional custom prompt can be mounted read-only at their original application paths. Keep a copy of the deployed files before replacing them. Recreate the backend after replacing a bind-mounted file and verify a normal office request and the backend health check. Check logs for `Structured office generation completed` and measure cold and warm requests separately. Restore the last working service file and recreate the backend to roll back.

When updating Wardrowbe, review the two customization commits against the incoming recommendation service, garment model, and scorer. Verify endpoint selection, slot validation, and persistence in an isolated test stack before updating a live backend.
