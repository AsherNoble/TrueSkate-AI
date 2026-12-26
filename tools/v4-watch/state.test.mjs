import { strict as assert } from "node:assert"
import test from "node:test"
import { claim, delivered, due, receive, summary, tick } from "./state.mjs"
import { publish } from "./notify.mjs"

const now = 1_800_000_000_000
const start = { run: "a".repeat(32), cycle: "round4i", seq: 1, event: "start", phase: "prepare", code: "", sent: now }
const started = receive(null, start, now)
const blocked = { ...start, event: "blocked", phase: "capture", code: "stop", seq: 2 }
const reset = s => JSON.parse(JSON.stringify(s))

test("a delayed duplicate cannot extend a deadline, reopen a closed run or displace it", () => {
  assert.equal(due(receive(reset(started), start, now + 30_000)), now + 300_000)
  assert.throws(() => receive(started, { ...start, run: "b".repeat(32) }, now))
  assert.throws(() => receive(started, { ...start, seq: 3, event: "beat", detail: "anything" }, now))
  assert.throws(() => receive(started, { ...blocked, code: "arbitrary" }, now))
  assert.throws(() => receive(started, blocked, now + 100_000))
  const end = receive(started, { ...start, seq: 4, event: "finish", phase: "done" }, now)
  assert.equal(due(end), null)
  assert.throws(() => receive(end, start, now))
  assert.throws(() => receive(end, blocked, now))
  assert.equal(tick(reset(end), now + 1e9).incident, null)
})

test("restarted missed alarm joins the same open incident until recovery", () => {
  const t = now + 300_000
  assert.equal(claim(tick(started, t - 1), t - 1), null)
  const alert = claim(tick(reset(started), t), t)
  assert.equal(alert.incident.reason, "missed")
  assert.equal(claim(tick(reset(alert), t), t), null)
  const second = receive(alert, { ...blocked, sent: t }, t)
  const sent = delivered(second, alert.incident.id)
  const again = receive(reset(sent), { ...blocked, sent: t + 10, seq: 3 }, t + 10)
  assert.equal(due(again), null)
  assert.equal(summary(again).delivered, 1)
  assert.throws(() => receive(again, { ...start, event: "beat", sent: t, seq: 4 }, t))
  const fixed = receive(again, { ...start, seq: 5, sent: t + 20, event: "resume" }, t + 20)
  assert.equal(fixed.incident, null)
  assert.equal(due(fixed), t + 300_020)
  assert.equal(delivered(fixed, alert.incident.id).delivered, 1)
  assert.notEqual(tick(fixed, due(fixed)).incident.id, sent.incident.id)
})

test("a lost response is checked in the cached feed before sending again", async () => {
  let posts = 0, stored
  const server = async (_, options) => {
    assert.equal(options.redirect, "manual")
    if (!options.method) return new Response(JSON.stringify(stored))
    posts++
    stored = { sequence_id: options.headers["X-Sequence-ID"], message: options.body }
    throw Error("lost response")
  }
  const s = claim(receive(started, blocked, now), now)
  await assert.rejects(publish("test-only", s, server))
  const again = claim(reset(s), due(s))
  assert.equal(await publish("test-only", again, server), true)
  assert.equal(posts, 1)
  assert.equal(due(delivered(again, s.incident.id)), null)
})

test("delivery attempts are bounded and a recovery during external I/O wins", () => {
  let s = receive(started, blocked, now)
  for (let n = 1; n <= 6; n++) {
    s = claim(reset(s), due(s))
    assert.equal(s.incident.attempts, n)
  }
  assert.equal(claim(s, due(s)), null)
  const fixed = receive(s, { ...start, seq: 3, sent: due(s), event: "resume" }, due(s))
  assert.equal(delivered(fixed, s.incident.id).incident, null)
})

test("the probe is isolated, short and silent", () => {
  const probe = receive(null, start, now, true)
  assert.equal(due(probe), now + 9000)
  assert.equal(claim(tick(probe, now + 9000), now + 9000).probe, true)
  assert.equal(started.probe, false)
})

test("prearmed ntfy and the Worker share one alert ID through an outage", async () => {
  const standby = "v4-" + start.run.slice(0, 16) + "-1"
  const s = receive(null, { ...start, standby }, now)
  assert.throws(() => receive(null, { ...start, standby }, now, true))
  assert.throws(() => receive(s, { ...start, event: "beat", seq: 2 }, now))
  assert.throws(() => receive(s, start, now))
  assert.throws(() => receive(null, { ...start, standby: "other" }, now))
  const stopped = claim(tick(s, due(s)), due(s))
  assert.equal(stopped.incident.id, standby)
  let rows = []
  const read = async (url, opts) => {
    assert.equal(opts.method, undefined)
    assert.equal(opts.redirect, "manual")
    assert.ok(!url.includes("scheduled="))
    return new Response(rows.map(r => JSON.stringify(r)).join("\n"))
  }
  assert.equal(await publish("test-only", stopped, read), false)
  rows.push({ event: "message_delete", sequence_id: standby })
  assert.equal(await publish("test-only", stopped, read), false)
  rows.push({ event: "message", sequence_id: standby })
  assert.equal(await publish("test-only", stopped, read), true)
  const b = receive(stopped, { ...blocked, standby, sent: due(s) }, due(s))
  assert.equal(b.incident.id, standby)
  const sent = delivered(b, standby)
  assert.equal(due(sent), null)
})

test("quota failures expose only the operation and status", async () => {
  const notes = []
  const s = claim(receive(started, blocked, now), now)
  const ok = await publish("test-only", s, async (url, opts) => {
    assert.equal(opts.redirect, "manual")
    return new Response(JSON.stringify({ code: 42908, topic: "private" }), { status: 429 })
  }, (...fields) => notes.push(fields))
  assert.equal(ok, false)
  assert.deepEqual(notes.at(-1), ["publish", 429, 42908])
})
