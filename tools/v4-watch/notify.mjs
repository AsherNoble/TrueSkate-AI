import { reasons } from "./state.mjs"

// Keep the Worker global fetch receiver. Do not log request URLs or bodies.
export const outbound = (url, init) => fetch(url, init)
export function category(error) {
  const text = String(error?.message || "")
  if (error?.name === "TimeoutError" || error?.name === "AbortError") return "timeout"
  if (/invocation|this\b/i.test(text)) return "binding"
  if (/redirect/i.test(text)) return "redirect"
  if (/signal|not a function/i.test(text)) return "runtime"
  if (/ssl|tls|certifi/i.test(text)) return "tls"
  if (/dns|resolve/i.test(text)) return "dns"
  if (/network|connect/i.test(text)) return "network"
  if (/header/i.test(text)) return "header"
  return error?.name === "TypeError" ? "type" : "transport"
}

// No request ever supplies a delivery URL, topic or arbitrary notification text.
export async function publish(topic, state, request, note = () => {}) {
  const { id, attempts, opened, reason } = state.incident
  const endpoint = "https://ntfy.sh/" + topic
  const agent = { "User-Agent": "TrueSkate-V4-Watch/1" }
  const init = () => ({ redirect: "manual", headers: agent, signal: AbortSignal.timeout(8000) })
  const prearmed = Boolean(state.last?.standby)
  if (prearmed || attempts > 1) {
    const since = Math.floor(opened / 1000) - 900
    const previous = await request(endpoint + "/json?poll=1&since=" + since, init())
    note("reconcile", previous.status)
    if (!previous.ok) return false
    for (const line of (await previous.text()).split("\n")) {
      if (!line) continue
      const saved = JSON.parse(line)
      if (saved.event && saved.event !== "message") continue
      if (saved.sequence_id === id || saved.message?.endsWith("[" + id + "]")) return true
    }
  }
  // An independently scheduled notification already owns delivery. Even if
  // offline, the runner cannot create a second alert through this path.
  if (prearmed) return false
  const title = "V4 " + state.last.cycle.slice(5).toUpperCase() + " stopped during " + state.last.phase
  const response = await request(endpoint, {
    ...init(), method: "POST",
    headers: { ...agent, "Title": title, "Priority": "high", "Tags": "warning", "X-Sequence-ID": id },
    body: reasons[reason] + " [" + id + "]",
  })
  note("publish", response.status)
  if (!response.ok) {
    try {
      const { code } = await response.json()
      if (Number.isSafeInteger(code)) note("publish", response.status, code)
    } catch {}
    return false
  }
  return Boolean((await response.json()).id)
}
