const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;

const $ = (id) => document.getElementById(id);
const MERGE_GAP = 1.5;
const SPEAKERS = { me: "Me", remote: "Remote", room: "Room" };

let state = null;
let meetingId = null;
let last = null; // last rendered line, for joining short pauses

function describe(s) {
  if (s.status === "idle") return ["Not recording", "Nothing is being captured."];
  const by = s.started_by === "you" ? "" : ` · started by ${s.started_by}`;
  if (s.status === "muted") return ["Muted", `Microphone released; nothing is being captured${by}`];
  let what = "Room (mic only)";
  if (s.mode === "call") what = "Call";
  else if (s.mode === "auto") what = s.in_call ? `On a call (${s.call_app})` : "Room — no call detected";
  const mic = s.mic ? ` · ${s.mic}` : "";
  return ["Recording", `${what}${mic}${by}`];
}

function clock(secs) {
  const h = Math.floor(secs / 3600), m = Math.floor(secs / 60) % 60, s = secs % 60;
  const mm = String(m).padStart(2, "0"), ss = String(s).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${m}:${ss}`;
}

function render(s) {
  state = s;
  const [title, sub] = describe(s);
  $("banner").className = s.status;
  $("status-text").textContent = title;
  $("status-sub").textContent = sub;
  $("idle-controls").hidden = s.status !== "idle";
  $("active-controls").hidden = s.status === "idle";
  $("mute").textContent = s.status === "muted" ? "Resume" : "Mute";
  $("elapsed").textContent = s.status === "idle" ? "" : clock(s.elapsed_secs);

  const model = $("model");
  const progress = $("model-progress");
  model.classList.toggle("error", s.model_status === "failed");
  progress.hidden = s.model_status !== "downloading" || s.model_progress == null;
  if (s.model_status === "downloading") {
    model.hidden = false;
    $("model-text").textContent = "Downloading speech model (first run only)…";
    progress.value = s.model_progress ?? 0;
  } else if (s.model_status === "loading" || (s.model_status === "waiting" && s.status !== "idle")) {
    model.hidden = false;
    $("model-text").textContent = "Loading speech model… audio is buffered meanwhile.";
  } else if (s.model_status === "failed") {
    model.hidden = false;
    $("model-text").textContent = s.model_error;
  } else if (s.error) {
    model.hidden = false;
    model.classList.add("error");
    $("model-text").textContent = s.error;
  } else {
    model.hidden = true;
  }

  const stats = s.status === "idle" ? "" : ` · ${s.stats.transcribed} transcribed${s.stats.failed ? `, ${s.stats.failed} failed` : ""}${s.pending ? `, ${s.pending} pending` : ""}`;
  $("footer-text").textContent = s.model ? `${s.model} on ${s.device}${stats}` : `Model ${s.model_status}${stats}`;

  if (s.meeting_id && s.meeting_id !== meetingId) {
    meetingId = s.meeting_id;
    clearTranscript();
  }
}

function clearTranscript() {
  $("transcript").querySelectorAll(".line").forEach((n) => n.remove());
  $("empty").hidden = false;
  last = null;
}

function addLine(l) {
  const box = $("transcript");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  if (last && last.src === l.src && last.end != null && l.offset - last.end <= MERGE_GAP) {
    last.text.textContent += " " + l.text.trim();
    last.end = l.end ?? l.offset;
  } else {
    const p = document.createElement("p");
    p.className = "line";
    const meta = document.createElement("div");
    meta.className = "meta";
    const who = document.createElement("span");
    who.className = `who ${l.src}`;
    who.textContent = SPEAKERS[l.src] ?? l.src;
    meta.append(who, l.clock);
    const text = document.createElement("div");
    text.textContent = l.text.trim();
    p.append(meta, text);
    box.append(p);
    last = { src: l.src, end: l.end ?? l.offset, text };
  }
  $("empty").hidden = true;
  if (atBottom) box.scrollTop = box.scrollHeight;
}

$("start").addEventListener("click", async () => {
  try {
    await invoke("start", { mode: $("mode").value, title: "" });
  } catch (e) {
    alert(e);
  }
});
$("stop").addEventListener("click", () => {
  $("stop").disabled = true;
  invoke("stop").finally(() => ($("stop").disabled = false));
});
$("mute").addEventListener("click", () => invoke("set_muted", { muted: state?.status !== "muted" }));

// Keep the elapsed timer ticking between state events.
setInterval(() => {
  if (state && state.status !== "idle") {
    state.elapsed_secs += 1;
    $("elapsed").textContent = clock(state.elapsed_secs);
  }
}, 1000);

(async () => {
  $("mcp").textContent = await invoke("mcp_url");
  await listen("steno-state", (e) => render(e.payload));
  await listen("steno-line", (e) => addLine(e.payload));
  render(await invoke("get_state"));
  for (const l of await invoke("get_lines")) addLine(l);
})();
