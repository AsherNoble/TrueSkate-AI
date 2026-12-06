"""Deterministic XR RESET menu title and marker-state verification."""

# Fixed monochrome glyph silhouettes from the manually identified XR2 Reset
# menu (logical 414x896), independent of the park behind its translucent UI.
# Hex encodes one bit per downsampled white-text pixel, not a learned detector.
RESET_GLYPHS=(
    ((16,92,90,119),(37,14),
     '0000000000000000000f9f9c7df866c1b303033608901819b06080c0cd81840607cf063c3036601901819300480c0c9822406066c1b3030337e71f180000000000'),
    ((29,153,241,181),(106,14),
     '000000000000000000000000000000000000000000000000000001c0000e00000c0000c400180000c80206c000000000330006000033008110000000000ec00180000c0e7040f1c733cf83f1c56473c186c80826db6d9320f4c99a36c031920199a0c366c835024788b0067c8037e618d9b20c4791e3ec00df2045f0c3b66c8313246cfb03364811609a6d9b20c4891920c079f307cf36fb3cc8313e464fb00c3840e1c71c062208479001c40000000000000000000000000000'),
)
RESET_ENABLED_GLYPH=((29,237,266,264),(119,14),
    '000000000000000000000000000000000000000000000000000000000000f80000003e00001800018c00100001980000206c00001000033800200003310208608841040000077108404206679e79e103cfbe4f3e0fe79e91e70cd926d90384db6c92641fd931664c1f3341320399b0c1268c3583628c90367ee3e401bf71c24d18633ec71f2064f86788017c30e49a30c6fd8f3e40cd80681022c030c934618d9b1260819b26db306c9b6d9248c31b7626d903338f1c6071e38e27910633ec4ce200000000000000000000000000000000')


def verify_reset_menu(path, *, header_only=False, already_set=False):
    """Require the red Reset header; before Set also require first action text.

    After acknowledged Set the option changes state; only the fixed header is
    meaningful for a guarded close. Header-only proof never authorizes Set.
    """
    import cv2
    import numpy as np
    original=cv2.imread(str(path))
    if original is None or original.shape[:2] not in ((896,414),(1792,828)):
        raise ValueError('reset menu requires the verified XR portrait viewport')
    a=cv2.resize(original,(414,896))
    b,g,r=np.moveaxis(a[81:130,5:275].astype(int),-1,0)
    if ((r>120)&(r-g>50)&(r-b>50)).mean()<.55:
        raise ValueError('reset menu red header not verified')
    scores=[]
    glyphs=RESET_GLYPHS[:1] if header_only else RESET_GLYPHS
    if already_set:
        if header_only:
            raise ValueError('marker-state verification requires all menu glyphs')
        glyphs=(*glyphs,RESET_ENABLED_GLYPH)
    for index,((x0,y0,x1,y1),(w,h),hexmask) in enumerate(glyphs):
        patch=a[y0:y1,x0:x1].astype(int)
        neutral=(patch.max(-1)-patch.min(-1))<30
        white=(patch.min(-1)>210)&neutral
        if already_set and index==1:
            # At the current marker Set is disabled grey, while Reset Session
            # Marker is enabled white. Both exact text shapes must agree.
            white=(patch.min(-1)>110)&(patch.max(-1)<205)&neutral
        live=cv2.resize(white.astype(np.uint8)*255,(w,h),interpolation=cv2.INTER_AREA)>80
        ref=np.unpackbits(np.frombuffer(bytes.fromhex(hexmask),dtype=np.uint8))[:w*h].reshape(h,w).astype(bool)
        intersection=(live&ref).sum()
        recall=float(intersection/ref.sum());precision=float(intersection/max(1,live.sum()))
        if recall<.86 or precision<(.80 if index!=1 or already_set else .65):
            raise ValueError('reset menu text not verified')
        scores.append([recall,precision])
    return scores

def is_reset_menu(path):
    """Recognize the exact red RESET header regardless of marker state."""
    try:
        verify_reset_menu(path,header_only=True)
    except ValueError:
        return False
    return True
