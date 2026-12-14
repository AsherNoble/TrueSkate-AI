import { reasons } from "./state.mjs"

// No request ever supplies a delivery URL, topic or arbitrary notification text.
export async function publish(topic, state, request) {
  const { id, attempts, opened, reason } = state.incident
  const endpoint = "https://ntfy.sh/" + topic
  const init = () => ({ redirect: "error", signal: AbortSignal.timeout(5500) })
  if (attempts > 1) {
    const since = Math.floor(opened / 1000) - 60
    const previous = await request(endpoint + "/json?poll=1&since=" + since, init())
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
    headers: { "Title": title, "Priority": "high", "Tags": "warning", "X-Sequence-ID": id },
    body: reasons[reason] + " [" + id + "]",
  })
  return response.ok && Boolean((await response.json()).id)
}
