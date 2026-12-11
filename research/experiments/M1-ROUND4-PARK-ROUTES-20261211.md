# Round 4 park route calibration (2026-12-11)

- **Question:** Can XR2 select the five additional parks with the existing coordinate-only navigation?
- **Result:** All ten menu transitions (two per new park) loaded the requested scene on visual review.
- **Decision:** retain the original homing sequence and add the five calibrated routes for round 4.
- **Next:** qualify the expanded selector and each new park's scene/timing admission before collection.
- **Link:** known gesture → labelled recording, expanding park coverage for IDM training.

## Fixed-coordinate routes

Use XR2's 414 × 896 logical coordinates, the existing Skateparks / All opening sequence, and ten downward homing drags from (205,220) to (205,760) over 0.35 s. After homing, the first upward move is (205,715) to (205,420) over 0.9 s. Every subsequent upward move is (205,750) to (205,210) over 0.45 s. Wait 0.55 s after taps and drags; settle for six seconds after PLAY.

| Park | Upward swipes after home | PLAY (x,y) | Visual loads |
|---|---:|---|---:|
| SLS 2025 Paris | 0 | (357,463) | 2/2 |
| The Berrics | 2 | (355,299) | 2/2 |
| SLS 2015: LosAngeles | 4 | (357,625) | 2/2 |
| Skatepark: Double Infinity | 6 | (355,734) | 2/2 |
| SLS 2015: New Jersey | 4 | (357,280) | 2/2 |

The NJ card title is visible after swipe 3; its PLAY button is above the other cards after swipe 4. The adjacent card art confirms this. The first pass began in SLS 2016 Newark and selected Paris → Double Infinity → Berrics → LosAngeles → New Jersey. The repeat started in New Jersey and selected Berrics → Paris → New Jersey → Double Infinity → LosAngeles. Each transition saved the screen before and six seconds after pressing PLAY. The agent inspected every pair. Pico disarmed checks passed around each run.

The expanded profile is in `config/xr2_fixed_selector_round4.json`; it has the original five routes and six board routes unchanged. The existing production park catalogue and complete qualification gate remain in place pending the round-4 qualification. This study establishes menu route discovery and repeatability; it did not record training footage or establish timing admission.

Evidence: rig folder `M1-ROUND4-PARK-ROUTES-20261211/`, `scan-01/`, `verify-01/`, `verify-02/`, `routes.json` and `INDEX.md`.
