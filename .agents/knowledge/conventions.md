# Conventions

## When
Read before adding APIs, artifacts, transforms, metrics, tests, or documentation.

## Rules
- Keep top-level calibration outputs and diagnostic surfaces stable.
- Separate outputs into three layers: user deliverables + hard-linked PNG-only `review_figures/` (HTML leads with verdict, 4 precision KPIs, visual gallery, and git/config provenance), on-demand `pointclouds/`, and quarantined engineering debug metrics indexed by `debug/debug_index.yaml` (collapsed under `<details>` in user HTML).
- Rig/vehicle-frame figures (`lidar2imu/evaluation/rig_review.py` -> `imu2base_review.png`) use a 2x3 board when clouds exist (4-corner BEV, side Y-Z, rear X-Z, wall ROI zoom, ground Z distribution, checks/summary) plus same-scale `imu2base_before_after_cdf.png`.
- Use the shared extrinsic I/O helpers and canonical frame/child/transform schema.
- Match existing names, typing, formatting, and error-reporting patterns.
- Update the matching overview, quick start, and design document when behavior changes.
- Use the smallest CLI validation that directly exercises the changed behavior.
- For regression/CI or external agent validation, use `tools/lidar2imu/compare_regression.py` via `scripts/ci/run_calibration_regression.sh`; run unit tests with `python3 -m pytest -q --ignore=tests/test_calibration_summaries.py tests/` (include `test_calibration_summaries.py` when `cv2` is installed).

## Do NOTs
- Do not silently return success-shaped fallback results.
- Do not duplicate transform parsing or serialization.
- Do not replace explicit skip reasons with fitness-only decisions.
- Do not copy implementation details into agent guidance; link the source of truth.

## Sources
- Extrinsic schema and helpers: `lidar2lidar/extrinsic_io.py`
- Output review contract: `docs/calibration_review_guide.md`
- Documentation responsibilities: `docs/documentation_organization.md`
- Lint versions and CI entrypoint: `.github/workflows/lint-format.yml`
- User-facing command inventory: `docs/quickstart_index.md`
