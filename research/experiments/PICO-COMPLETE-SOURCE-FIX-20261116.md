# Pico complete-source fix — 2026-11-16

Question: can complete executed gestures survive target construction and decoding while unstable recordings are refused?
Result: source endpoints recovered; all 11 reviewed TRAIN gestures pass the 2% geometry check. Nine of ten review clips now rejected by timing gates.
Decision: training remains blocked; no corpus rebuild until human review.
Next: inspect the same ten, then decide whether remaining admitted data warrants a rebuild.
Link: Model 1 labels → expert gesture labels → Model 2's Workshop kickflip.

## Implementation

Bundle v3 stores executed knots, actual contacts, frame states, timing uncertainty and
explicit target/decoder versions. All normal bundle, loader and review paths use them.
The new Pico endpoint head predicts four coordinates per frame, supervised at the
first/last contact frame. Source events retain sub-frame timing. Historical TrickModel
and WDA's 40 ms constraint remain intact; checkpoint target version selects the model.
The Pico decoder uses contact-transition intervals for event timing and retains enough
points to simplify within 1%. It does not imply those paths can run through WDA.
Clip admission compares perfect-target decoding with the full source path and rejects
loss above 2% or event recovery error above 1 ms (an engineering round-trip condition).

The single-offset fitter now vetoes coherent within-track changes above 10 ms when
both halves have less internal spread than the change. Retained gesture offset range
above 10 ms also refuses the recording. These conservative admission thresholds are
not proof of a physical clock fault. Maximum retained observation residual supplies
the timing uncertainty; multiplied by maximum source speed it must fit within 2%.
This is an empirical evidence bound, not a guarantee for unobserved timing changes.

## Checks and limitations

91 focused tests passed, including native-time event recovery across frame phases,
short bends/holds, hidden contacts, old decoder behavior, bundle identity, CPU loading,
and synthetic checkpoint training/resume. No recorded-corpus training or test scoring.
The same native review clip bytes are reused; review rings read frame states directly,
while the path overlay shows the complete executed gesture. Source-based scoring no
longer silently uses shortened frame paths as truth.

Cached observations were re-admitted without changing the spatial fitter or manually
retiming gestures. Codes 01,02,03,05,06,09,10 fail the recording offset-range gate;
04 and 08 fail speed-scaled uncertainty; 07 remains a candidate. Rejected recordings
retain old timing solely for diagnosis in the reviewer, visibly marked REJECTED.
TRAIN-only oracle checks on 02,03,09,10 recover endpoints to float precision and
onsets within 0.000002 ms. All 11 complete paths meet 2%; no model accuracy claim.
The known native-pixel timing fault in 01 is excluded, not repaired with a time warp.

Browser automation was unavailable, so rendered UI appearance is not independently
verified in this turn. The temporary reviewer was opened in Chrome for human review.
Original corpus, labels, bundle and checkpoints are unchanged. Readiness remains false.

## Evidence and recommendation

Evidence: `/Users/ashernoble/TrueSkate-evidence/PICO-COMPLETE-SOURCE-FIX-20261116/`.
`INDEX.md` maps the scratch run; `review-run/diagnostics.json` retains all ten decisions
and TRAIN oracle results. The original random selection and clip identities are retained.
The temporary server stops on Export and saves the checked report in that run folder.

Recommend reviewing these exact clips before rebuilding. Most are now explicitly
excluded; do not interpret the single candidate or passing tests as corpus approval.
