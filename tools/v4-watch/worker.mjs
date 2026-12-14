import { DurableObject } from "cloudflare:workers"
import { claim, delivered, due, receive, summary, tick } from "./state.mjs"
import { category, outbound, publish } from "./notify.mjs"

export class RigWatch extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env)
    this.sql = ctx.storage.sql
    this.sql.exec("CREATE TABLE IF NOT EXISTS heartbeat (id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
  }

  current() {
    const row = this.sql.exec("SELECT body FROM heartbeat WHERE id = 1").toArray()[0]
    return row ? JSON.parse(row.body) : null
  }

  async persist(state) {
    this.sql.exec("INSERT OR REPLACE INTO heartbeat (id, body) VALUES (1, ?)", JSON.stringify(state))
    const time = due(state)
    if (time === null) await this.ctx.storage.deleteAlarm()
    else await this.ctx.storage.setAlarm(Math.max(Date.now(), time))
    return summary(state)
  }

  status() { return summary(this.current()) }

  async update(e, probe) {
    let next
    try { next = receive(this.current(), e, Date.now(), probe) }
    catch { return null }
    return this.persist(next)
  }

  async transport() {
    // Exercise the real reconciliation URL from the same Durable Object runtime.
    // With attempts > 1 the first request is always a GET. Forbid every write.
    const state = { incident: { attempts: 2, opened: Date.now(), id: "probe" } }
    let result = { step: "request", status: 0 }
    try {
      await publish(this.env.NTFY_TOPIC, state, async (url, options) => {
        if (options.method || options.body) throw Error("read-only probe")
        const response = await outbound(url, options)
        result = { status: response.status, step: "reconcile" }
        if (response.ok) await response.text()
        return { ok: false, status: response.status }
      })
    } catch (err) { result.failed = category(err) }
    return result
  }

  async alarm() {
    const now = Date.now()
    const s = tick(this.current(), now)
    if (!s || s.closed) return
    const next = claim(s, now)
    if (!next) {
      // Reconcile once after the last attempt. A successful POST can lose
      // its response, or the rig can have delivered on the same sequence.
      if (s.incident?.attempts >= 6 && !s.incident.sent && !s.probe) {
        const id = s.incident.id
        let found = false
        try {
          found = await publish(this.env.NTFY_TOPIC, { ...s, last: { ...s.last, standby: id } }, outbound)
        } catch {}
        const current = this.current()
        if (current?.incident?.id !== id || current.incident.sent) return
        current.incident.due = null
        await this.persist(found ? delivered(current, id) : current)
        return
      }
      if (s.incident?.attempts >= 6 && !s.incident.sent) s.incident.due = null
      await this.persist(s)
      return
    }
    await this.persist(next)
    const id = next.incident.id
    if (this.current()?.incident?.id !== id) return
    if (!next.probe) {
      // Keep only bounded transport diagnostics. Never store the topic or response body.
      let result = { step: "request", status: 0 }
      const note = (step, status, code) => { result = { step, status, code } }
      let sent = false
      try { sent = await publish(this.env.NTFY_TOPIC, next, outbound, note) }
      catch (error) { result.failed = category(error) }
      if (!sent) {
        const updated = this.current()
        if (updated?.incident?.id === id && !updated.incident.sent &&
            updated.incident.attempts === next.incident.attempts) {
          updated.incident.lastFailure = result
          await this.persist(updated)
        }
        return
      }
    }
    const current = this.current()
    if (current?.incident?.id === id) await this.persist(delivered(current, id))
  }
}

function authorized(request, key) {
  if (!/^[0-9a-f]{64}$/.test(key ?? "")) return false
  const encoder = new TextEncoder()
  const a = encoder.encode(request.headers.get("authorization") ?? "")
  const b = encoder.encode("Bearer " + key)
  return a.length === b.length && crypto.subtle.timingSafeEqual(a, b)
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url)
    if (!authorized(request, env.WATCH_KEY) ||
        !["/rig", "/probe", "/transport"].includes(url.pathname) || url.search ||
        !["GET", "POST"].includes(request.method)) return new Response(null, { status: 404 })
    if (!/^[a-zA-Z0-9_-]{1,64}$/.test(env.NTFY_TOPIC ?? "")) return new Response(null, { status: 503 })
    if (url.pathname === "/transport") {
      if (request.method !== "GET") return new Response(null, { status: 405 })
      return Response.json(await env.WATCH.getByName("v4-probe").transport(), { headers: { "Cache-Control": "no-store" } })
    }
    const probe = url.pathname === "/probe"
    const stub = env.WATCH.getByName(probe ? "v4-probe" : "v4-rig")
    let result
    if (request.method === "GET") result = await stub.status()
    else {
      if (!(Number(request.headers.get("content-length")) > 0 &&
          Number(request.headers.get("content-length")) <= 768)) return new Response(null, { status: 413 })
      let body
      try { body = await request.json() } catch { return new Response(null, { status: 400 }) }
      result = await stub.update(body, probe)
    }
    if (!result) return new Response(null, { status: 409 })
    return Response.json(result, { headers: { "Cache-Control": "no-store" } })
  },
}
