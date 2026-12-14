import { reasons } from "./state.mjs"

// No request ever supplies a delivery URL, topic or arbitrary notification text.
export async function publish(topic, state, request, note = () => {}) {
  const { id, attempts, opened, reason } = state.incident
  const endpoint = "https://ntfy.sh/" + topic
  const agent = { "User-Agent": "TrueSkate-V4-Watch/1" }
  const init = () => ({ redirect: "error", headers: agent, signal: AbortSignal.timeout(8000) })
  if (attempts > 1) {
    const since = Math.floor(opened / 1000) - 60
    const previous = await request(endpoint + "/json?poll=1&since=" + since, init())
    note("reconcile", previous.status)
    if (!previous.ok) return false
    for (const line of (await previous.text()).split("\n")) {
      if (!line) continue
      const saved = JSON.parse(line)
      if (saved.sequence_id === id || saved.message?.endsWith("[" + id + "]")) return true
    }
  }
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
