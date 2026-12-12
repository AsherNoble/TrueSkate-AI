# Round 4 park route calibration (2026-12-11)

- **Question:** Can XR2 select the five additional parks with the existing coordinate-only navigation?
- **Result:** All ten menu transitions (two per new park) loaded the requested scene on visual review.
- **Decision:** retain the original homing sequence and add the five calibrated routes for round 4.
- **Next:** qualify the expanded selector and each new park's scene/timing admission before collection.
- **Link:** known gesture → labelled recording, expanding park coverage for IDM training.

## December 12 layout change

The old Double Infinity tap left the menu open in the first ten-park qualification.
The progress strip placed Restore Purchases next to the old tap. The Glass House
and The Workshop appeared between GB and 2016 Super Crown, moving the next eight
target parks down two rows. The exact event that changed the list is unknown.
Two scans confirmed the new order. Switching tabs preserved each scroll position.

Use `config/xr2_fixed_selector_round4.json` for the revised calibration. All and
Real use three downward drags, SLS uses four, then up to three upward drags.
True Skate uses four upward drags followed by a single 430-point downward drag
so changes near the top no longer affect the last two target parks. The lowest
PLAY tap is y=636. The revised Double Infinity tap at (355,367) loaded the
correct park with the progress strip present. When the strip disappeared,
the last two buttons moved down 33 points. The measured common interiors
are y=379–388 for Double Infinity and y=552–561 for Inbound. The final y=383 tap loaded
Double Infinity with the strip hidden and y=556 loaded Inbound with it visible.
No training capture ran during discovery. Keep the earlier screenshots,
failures and interrupted reports separate from the new matrix.
Rig evidence is under `M1-ROUND4-TEN-PARK-QUAL-20261212/menu-recovery-02/`.

## December 11 fixed-coordinate routes, superseded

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
