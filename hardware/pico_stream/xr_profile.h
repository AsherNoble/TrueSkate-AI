#pragma once
#include "executor.h"

namespace pico_stream {
inline bool usable_point(const pico_stream::Contact& c) {
  return !c.down || ((c.x>=1200 && c.y>=1200 && c.y<=9000) ||
                     (c.x<=1200 && c.y>=4650 && c.y<=9000));
}
inline bool xr_profile(const pico_stream::State& previous,const pico_stream::Action& action,void*) {
  // Mirrors data/usable_region.py RECTANGLE+LEFT_EDGE on XR414x896, including
  // exact missing-corner segment rejection. One control is reachable: a
  // stationary first-finger tap on the reset icon's centre (207/414, 62/896),
  // with nothing else down, so the host can reset between attempts.
  const auto& tap=action.contacts[0];
  if (action.timed && previous[0].down && previous[0].x==5000 && previous[0].y==692 &&
      tap.down && (tap.x!=5000 || tap.y!=692)) return false;
  if(tap.down && tap.x==5000 && tap.y==692)
    return !action.contacts[1].down && !action.contacts[2].down && !previous[1].down &&
           !previous[2].down && (!previous[0].down || (previous[0].x==5000 && previous[0].y==692));
  for(std::size_t i=0;i<2;++i) {
    const auto& a=previous[i];const auto& b=action.contacts[i];
    if(!usable_point(b)) return false;
    if(a.down && b.down && (a.x<1200)!=(b.x<1200)) {
      const auto& left=a.x<1200?a:b;const auto& right=a.x<1200?b:a;
      const std::int64_t width=std::int64_t(right.x)-left.x;
      const auto crossing_y=std::int64_t(left.y)*width+
          (std::int64_t(right.y)-left.y)*(1200-left.x);
      if(crossing_y<4650*width) return false;
    }
  }
  // The spin contact is a stationary press anywhere inside the measured spin
  // hitbox inset by 16 logical points (control_hitboxes.SPIN_TAP_REGION_HID,
  // xr-414x896-20260914-v1). It never moves while held.
  const auto& spin=action.contacts[2];
  if(!spin.down) return true;
  if(spin.x<387 || spin.x>1445 || spin.y<3764 || spin.y>4471) return false;
  return !previous[2].down || (previous[2].x==spin.x && previous[2].y==spin.y);
}
} // namespace pico_stream
