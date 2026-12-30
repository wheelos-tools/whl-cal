---
audience: developer
stability: proposal
---

# Multi-session calibration research roadmap

This roadmap is a proposal, not a claim that a GV-MultiCalib implementation or
release is complete. Keep work inside the current extraction, algorithm, and
evaluation boundaries until evidence justifies a new subsystem.

## Work stages

| Stage | Goal | Exit evidence |
| --- | --- | --- |
| P0: baseline and input | Freeze one valid canonical input, executable, and configuration. | Input contract passes; source identity and skip reasons are recorded; baseline behavior is repeatable. |
| P1: model | Verify frame, timing, residual, and Jacobian conventions. | Synthetic known-truth and degenerate cases pass, including finite-difference Jacobian checks. |
| P2: single session | Evaluate a continuous-time candidate against the frozen baseline. | Same-input comparison, parameter states, repeatability, and holdout behavior are reviewable. |
| P3: multiple sessions | Share only the justified extrinsic parameters across sessions. | Complementary sessions add information without mixing gauges, biases, or clock origins. |
| P4: observability | Report weak directions and prior sensitivity. | Data-only information and marginalized parameter evidence are separated from priors. |
| P5: independent validation | Test generalization outside the solve data. | Independent capture, physical measurement, or an appropriate physical holdout supports the claimed parameters. |
| P6: tooling | Stabilize configuration, caching, diagnostics, and provenance. | Repeated runs preserve input and artifact identities without changing algorithm semantics. |
| P7: integration | Prepare deployment interfaces. | Frame direction, timing, downstream behavior, dependencies, and licenses are reviewed. |

Do not advance to real-data accuracy comparisons when the input adapter,
clock provenance, sensor profile, or baseline repeatability is unresolved.
Mark unavailable external references as blocked rather than as algorithm
failures.

## Design decisions to preserve

- Retain 3D SE(3) trajectories; do not impose a hard world-frame
  `v_z = 0` constraint.
- Keep each session's trajectory, bias, and effective clock state separate
  unless shared hardware evidence supports coupling them.
- Treat ground tangential motion and ground height as different constraints.
- Do not infer vertical lever-arm accuracy from planar motion without an
  independent reference.
- Compare data-only observability separately from prior-supported certainty.
- Keep post-run quality gates outside the solver so acceptance rules do not
  rewrite algorithm behavior.

## Research dependencies

Freeze the input, configuration, executable, and evaluation protocol before
changing one algorithm hypothesis at a time. Preserve failed samples and
baseline artifacts. A candidate may replace the baseline only after it shows
repeatable improvement on independent evidence, not merely lower training
cost.

See [scope and model](01_scope_and_model.md),
[reference-project decisions](06_reference_projects.md), and the
[GRIL baseline](07_gril_baseline.md).
