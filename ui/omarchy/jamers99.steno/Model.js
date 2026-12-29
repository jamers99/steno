.pragma library

// Pure helpers for the Steno Live widget (kept free of QML so they're testable).

function parse(raw) {
  try {
    var v = JSON.parse(String(raw || ""))
    return (v && typeof v === "object") ? v : null
  } catch (e) {
    return null
  }
}

// The CLI's --json envelope: { ok, text, data }.
function parseReply(raw) {
  var v = parse(raw)
  if (!v || v.ok !== true || typeof v.data !== "object" || v.data === null) return null
  return v.data
}

function elapsed(startedAt, nowMs) {
  if (!startedAt) return ""
  var start = Date.parse(startedAt)
  if (isNaN(start)) return ""
  var s = Math.max(0, Math.floor((nowMs - start) / 1000))
  var h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60
  var mm = (h > 0 && m < 10 ? "0" : "") + m
  return (h > 0 ? h + ":" : "") + mm + ":" + (sec < 10 ? "0" : "") + sec
}

// "recording" | "muted" | "idle"; anything else reads as idle.
function phase(state) {
  if (!state) return "off"
  var s = String(state.status || "idle")
  return (s === "recording" || s === "muted") ? s : "idle"
}

// Cleaning up a transcript: { meeting, status, percent, error } from the state's `cleanup`.
// `status`: "available" | "busy" | "done" | "failed", or "" when there's nothing to clean up.
function cleanup(state) {
  var c = (state && state.cleanup) || {}
  var known = { available: "available", queued: "busy", running: "busy", done: "done", failed: "failed" }
  return {
    meeting: String(c.meeting || ""),
    status: known[c.status] || "",
    percent: Math.round((Number(c.progress) || 0) * 100),
    error: clip(c.error, 200)
  }
}

function clip(text, max) {
  var t = String(text === undefined || text === null ? "" : text)
  return t.length > max ? t.slice(0, max - 1) + "…" : t
}

// Lines from `steno lines --json`, bounded and reduced to what the list shows.
function lines(data, max) {
  var src = (data && Array.isArray(data.lines)) ? data.lines : []
  var out = []
  for (var i = Math.max(0, src.length - max); i < src.length; i++) {
    var l = src[i] || {}
    out.push({
      clock: clip(l.clock, 12),
      who: clip(l.who, 40),
      speaker: clip(l.speaker || l.src, 40),
      text: clip(l.text, 2000),
      mark: l.mark === true
    })
  }
  return out
}

function speakers(data, max) {
  var src = (data && Array.isArray(data.speakers)) ? data.speakers : []
  var out = []
  for (var i = 0; i < src.length && out.length < max; i++) {
    var s = src[i] || {}
    var key = String(s.speaker || "")
    // Speaker keys are short labels like S2 or "Remote S1"; anything else is skipped.
    if (!/^[A-Za-z0-9 ?]{1,20}$/.test(key)) continue
    out.push({ key: key, name: clip(s.name || "", 40), sample: clip(s.sample, 90) })
  }
  return out
}

// A stable hue per speaker label, so S2 keeps its colour all meeting.
// Labels differing by one character (S1, S2) land far apart on the colour wheel.
function hue(label) {
  var s = String(label || "")
  var h = 0
  for (var i = 0; i < s.length && i < 40; i++) h = (h * 31 + s.charCodeAt(i)) % 1000003
  var x = h * 0.6180339887
  return x - Math.floor(x)
}

// A speaker name is passed to the CLI as one argument (never through a shell); keep it tidy.
function cleanName(name, max) {
  return String(name || "").replace(/[\u0000-\u001f]/g, "").trim().slice(0, max || 40)
}
