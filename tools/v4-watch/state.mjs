// A single unresolved incident spans stale heartbeats, restarts and failed recovery.
export const reasons = {
  missed: "No heartbeat for five minutes. Check the rig and its network.",
  stalled: "The current phase stopped making progress. Check the rig status and its last receipt.",
  held: "An operator hold or another booking prevents the next step.",
  disk: "There is too little space above the protected disk reserve.",
  input: "A required release, plan or qualification check failed.",
  wda: "XR2 WebDriverAgent could not launch. Check app signing and the phone connection.",
  scene: "The phone did not pass the scene or menu checks.",
  stop: "The capture fault cap or a safety check stopped the run.",
  restore: "The rig could not confirm original firmware and disarmed status. Keep the rig reserved.",
  capture: "The collector stopped without a verified closure. Check the saved batch.",
  drive: "Storage could not confirm the upload and restoration.",
  cleanup: "Storage could not confirm safe reclamation and handback.",
  interrupted: "The runner stopped with a phase still in progress. Reconcile its receipts.",
  monitor: "The rig cannot reliably reach its independent monitor.",
  limit: "The campaign reached its time or attempt limit before finishing.",
}
const phases = ["prepare", "capture", "settle", "pack", "copy", "verify", "reclaim", "recover", "done"]
const verbs = ["start", "beat", "blocked", "resume", "finish"]
export const silent = 300_000

export function valid(e, now) {
  return e && typeof e === "object" && !Array.isArray(e) &&
    Object.keys(e).filter(key => key !== "standby").sort().join() === "code,cycle,event,phase,run,sent,seq" &&
    typeof e.run === "string" && /^[0-9a-f]{32}$/.test(e.run) &&
    (!Object.hasOwn(e, "standby") || (typeof e.standby === "string" &&
      /^v4-[a-f0-9]{16}-[1-9][0-9]{0,8}$/.test(e.standby) &&
      e.standby.startsWith("v4-" + e.run.slice(0, 16) + "-"))) &&
    typeof e.cycle === "string" && /^round4[a-z]{1,2}$/.test(e.cycle) &&
    Number.isSafeInteger(e.seq) && e.seq > 0 && e.seq < 1e9 &&
    Number.isSafeInteger(e.sent) && Math.abs(e.sent - now) <= 90_000 &&
    phases.includes(e.phase) && verbs.includes(e.event) &&
    (e.event === "blocked" ? typeof e.code === "string" && Object.hasOwn(reasons, e.code) && e.code !== "missed"
      : e.code === "") && (e.event === "finish") === (e.phase === "done")
}

function open(s, reason, now) {
  if (s.incident) return s
  const id = s.last.standby ?? ("v4-" + s.run.slice(0, 16) + "-" + s.seq)
  return { ...s, incident: { id, reason, opened: now, attempts: 0, due: now, sent: false } }
}

export function receive(s, e, now, probe = false) {
  if (!valid(e, now)) throw Error("invalid")
  if (s?.run === e.run && e.seq === s.seq) {
    if (Object.keys(s.last).length === Object.keys(e).length && Object.keys(e).every(k => s.last[k] === e[k])) return s
    throw Error("conflicting replay")
  }
  if (e.event === "start") {
    if (s && (!s.closed || e.sent <= s.last.sent || s.run === e.run)) throw Error("busy or stale")
    s = { run: e.run, closed: false, probe, delivered: 0, incident: null }
  } else if (!s || s.run !== e.run || s.closed || e.seq <= s.seq || e.sent < s.last.sent) {
    throw Error("stale")
  }
  if (probe && e.standby) throw Error("silent probes cannot arm a phone")
  if (!["resume", "start"].includes(e.event) && s.last?.standby !== e.standby) throw Error("changed delivery owner")
  const wasBlocked = s.last?.event === "blocked"
  if (wasBlocked && e.event === "beat") throw Error("explicit resolution required")
  const next = { ...s, last: e, seq: e.seq, seen: now, closed: e.event === "finish",
    expires: now + (probe ? 9000 : silent) }
  if (e.event === "blocked") return open(next, e.code, now)
  return { ...next, incident: null }
}

export function tick(s, now) {
  if (!s || s.closed || s.incident || s.expires > now) return s
  return open(s, "missed", now)
}

export function due(s) {
  if (!s || s.closed) return null
  if (!s.incident) return s.expires
  return s.incident.sent ? null : s.incident.due
}

// Commit a delivery attempt and a fallback alarm before any external I/O.
export function claim(s, now) {
  if (!s?.incident || s.incident.sent || s.incident.due === null || s.incident.due > now) return null
  const attempts = s.incident.attempts + 1
  if (attempts > 6) return null
  return { ...s, incident: { ...s.incident, attempts, due: now + 15_000 * 2 ** (attempts - 1) } }
}

export function delivered(s, id) {
  if (s?.incident?.id !== id || s.incident.sent) return s
  return { ...s, delivered: s.delivered + 1, incident: { ...s.incident, sent: true, due: null } }
}

export function summary(s) {
  return s ? { run: s.run, seq: s.seq, closed: s.closed, phase: s.last.phase, cycle: s.last.cycle,
    lastSeen: s.seen, next: due(s), incident: s.incident, delivered: s.delivered } : { closed: true }
}
