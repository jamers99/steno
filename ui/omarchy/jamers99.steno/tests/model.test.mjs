// node tests/model.test.mjs — checks the pure helpers in Model.js.
import { readFileSync } from "node:fs"
import assert from "node:assert/strict"

const src = readFileSync(new URL("../Model.js", import.meta.url), "utf8").replace(".pragma library", "")
const M = new Function(src + "; return { parse, parseReply, elapsed, phase, cleanup, clip, lines, speakers, hue, cleanName }")()

assert.equal(M.parseReply('{"ok":true,"data":{"x":1}}').x, 1)
assert.equal(M.parseReply('{"ok":false,"data":{}}'), null)
assert.equal(M.parseReply("not json"), null)
assert.equal(M.phase(null), "off")
assert.equal(M.phase({ status: "recording" }), "recording")
assert.equal(M.phase({ status: "weird" }), "idle")
assert.equal(M.cleanup(null).status, "")
assert.equal(M.cleanup({ cleanup: null }).status, "")
assert.equal(M.cleanup({ cleanup: { meeting: "m", status: "available" } }).status, "available")
assert.deepEqual(M.cleanup({ cleanup: { meeting: "m", status: "running", progress: 0.426 } }),
                 { meeting: "m", status: "busy", percent: 43, error: "" })
const t0 = Date.parse("2026-12-19T10:00:00-05:00")
assert.equal(M.elapsed("2026-12-19T10:00:00-05:00", t0 + 65000), "1:05")
assert.equal(M.elapsed("2026-12-19T10:00:00-05:00", t0 + 3725000), "1:02:05")
assert.equal(M.elapsed(null, t0), "")
// Markup-shaped text passes through as text (the QML shows it with Text.PlainText) and is bounded.
const ls = M.lines({ lines: [{ clock: "10:00", who: "<b>S1</b>", text: "<img src=x>".repeat(500) }] }, 10)
assert.equal(ls[0].who, "<b>S1</b>")
assert.ok(ls[0].text.length <= 2000)
assert.equal(M.lines({ lines: new Array(500).fill({}) }, 200).length, 200)
assert.deepEqual(M.speakers({ speakers: [{ speaker: "S2", lines: 3 }, { speaker: "<script>" }] }, 10).map(s => s.key), ["S2"])
assert.equal(M.hue("S2"), M.hue("S2"))
assert.equal(M.cleanName("  Beth\n "), "Beth")
console.log("ok")
