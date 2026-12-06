"""Source-bound viewing intervals for visible trail movements in finger review."""

# These seven gestures were checked against the native PTS and the original
# per-frame images. Indices in the table are zero based for both gestures and
# frames. The frame intervals are inclusive. This movie has origin 0 and
# 60 fps. The intervals identify the visible action for the operator.
RECORDING = (
    'workshop-clip-0042',
    '448141908293bd1c55c145b21ff28e3a072050bfc1570a4964183f3955c8c751',
    '42967b094e3102e18704b9196b1db0bb329a4684cf6aebf8729585cb96f627b0',
)
VISIBLE = {
    9: (337, 392, 'Hold near the middle of the deck, then slide right and hold beside the board.'),
    10: (400, 406, 'Sweep down and right from the left side of the deck, past the tail.'),
    11: (412, 418, 'Flick left across the deck as the board starts to rotate.'),
    12: (452, 477, 'Hold nearly still on the deck as the board comes level.'),
    13: (490, 497, 'Swipe down the deck, curving right past the tail.'),
    14: (505, 511, 'Flick to the right from the deck as the board starts to turn onto its side.'),
    15: (539, 562, 'Hold nearly still over the centre of the deck after it comes level.'),
}


def display_gestures(source):
    gestures = source['gestures']
    identity = (source['id'], source['video_sha256'], source['gesture_sha256'])
    if identity != RECORDING:
        return gestures
    display = list(gestures)
    for index, (first, last, description) in VISIBLE.items():
        display[index] = dict(gestures[index], review_visible={
            'basis': 'Approximate visible action checked against the original video frames.',
            'first_frame': first, 'last_frame': last,
            'onset_s': round(first / 60, 6), 'release_s': round(last / 60, 6),
            'description': description,
        })
    return display
