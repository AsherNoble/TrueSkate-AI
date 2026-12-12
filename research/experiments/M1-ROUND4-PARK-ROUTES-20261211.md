# Round 4 park route calibration (2026-12-11)

- **Question:** Can XR2 select the five additional parks with the existing coordinate-only navigation?
- **Result** All 204 fixed switches passed review and each new park passed an independent timing recording.
- **Decision** Use the qualified category routes and the existing grey checker-plate board for New Jersey.
- **Next** Check stock recordings in New Jersey with one take per tunnel.
- **Link:** known gesture → labelled recording, expanding park coverage for IDM training.

## December 13 stock recordings in Paris

V4e admitted both V3-derived recordings on board 0, with 73 clips each.
The live collector used BT.709 for this park under the existing 5 ms limit.
The first opposite-anchor error was 1.12 ms. The training and validation
recordings kept their assigned splits.

A later board 1 take timed out after disarm. The exact saved recording
exported successfully but ran 196.597 seconds for 11,055 frames. It failed
the original duration and frame-count check. The collector verified an
empty recorder, restored the same scene and permanently excluded that take.
The V4e evidence is under `captures/` for 200547, 200126 and 100550, with
the fresh scene in `heals/stopped-100550-e03/`.

## December 13 stop at Double Infinity

The deck in the rejected dispatch image matched the reference after a
180-degree turn. A manual deck-only check allowed recovery. The failed
recording stayed excluded. A later attempt stopped on the Reset menu
before recording. Its menu text failed verification. The paused collector
preserved the full directory under `batch-06/never-dispatched/` in the
V4d rig folder. The plan remains reserved.

Offline settlement left no pending exports. Six recordings from The Berrics
and Los Angeles yielded 438 clips with intact timing and admission proofs.
Storage restored a sample and reproduced its admission digest.

## December 12 recovery at The Berrics

The first paired recording there finished. The second lost a foreground
check and its cleanup held the attachment lock. Both movies were saved.
After the original firmware was verified and disarmed, the first attachment
was reconciled by its exact recording ID. That take later failed timing.
The interrupted take remains withheld with a separate recovery receipt.

Bright concrete looked like a selected menu tab to the old brightness
check. Closing the ME panel hid the tabs, so the next route stayed in
gameplay. The scenery check refused it. Starting directly from the visible
Skateparks button worked. Both the Newark detour and The Berrics matched
their references, then board 0 passed the independent recovery check.
Keep the fixed routes and use one recording per tunnel.

The rig evidence is in `M1-RECURSIVE-ROUND4D-20261212/heals/` under
`rejected-200093-02`, `reviewed-200093-03` and `tabs-200093-04`. The private
plan pool preserves the recovery scripts in `menu-client/d-04-checked-tabs/`.

## December 12 timing checks

The original 5 ms limit, two independent timing anchors and both screenshot
checks apply to every new diagnostic. The five accepted recordings had distinct
recorder IDs, verified native exports, empty attachment lists and disarm checks.

| Park | Anchors | Matched frames |
|---|---:|---:|
| SLS 2025 Paris | 3 | 880 |
| The Berrics | 5 | 890 |
| SLS 2015 Los Angeles | 2 | 881 |
| Double Infinity | 4 | 877 |
| SLS 2015 New Jersey | 2 | 880 |

Both earlier Paris attempts found one candidate timing offset but failed the
brightness check. The full-range BT.709 video and sRGB screenshots had been
converted to grey differently. Using the native luma plane and the same BT.709
coefficients for tagged screenshots reduced the four closest differences
from 4.16–4.64 to 0.76–0.99. Swapped screenshots scored 13.86–31.24.
The limit stayed at 4. Only the fresh Paris diagnostic used this new profile.
The two failures remain withheld. Stock training footage retains its own checks.

The New Jersey floor stripe triggered the popup guard before recording.
White pixels occupied 20.9% of the checked area with slot 0, above the 15%
limit. The reference with slot 2 measured 11.9%. One fixed change to slot 2
returned to verified gameplay and the fresh diagnostic passed. V4c uses slot 2
for the adjacent Double Infinity and New Jersey cells. All 30 gesture files
and all park quotas stayed unchanged.

Rig evidence is in `M1-ROUND4-TEN-PARK-QUAL-20261212-R3/cadence*` and
`luma-read-01/`. The laptop plan pool has `round4-luma-read-01.json`,
`round4-verified-display-receipts.json` and `round4c-board-pair.json`.

## December 12 ten-park qualification

The revised fixed selector passed 154 park switches across all 100 ordered
park pairs and 50 board switches across all 36 ordered board pairs. The
review also covered 18 setup moves and four combined cases in both orders.
Inspection of 672 screenshots confirmed the requested menu choices, the
gameplay scene and the retained board. These screenshots document the
checks. Only the fixed route table drives selection.

A Wi-Fi interruption stopped Los Angeles to The Berrics after 93 switches.
The original failed attempt remains in the interruption report. The Mac
reconnected and the first 93 completed rows matched the saved receipts.
The interrupted route passed on a fresh attempt after a disarmed check and
independent checks of the starting park and board.

The rig evidence is in `M1-ROUND4-TEN-PARK-QUAL-20261212-R3` under
`qualification/` and `menu-recovery-wifi01/`. The laptop decisions are in
`M1-RECURSIVE-ROUND4-PLAN-POOLS-20261212/menu-client/retest-03-after-outage/`.
Display timing still needs a separate qualifying recording for each new park.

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
