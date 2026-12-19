"""Caramel-2's local web page."""

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import soundfile as sf

from caramel_torch import OUT_DIR, VOICES, CaramelEngine, GenerationCancelled

MAX_REQUEST_BYTES = 1_000_000

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>Caramel-2</title>
<style>
  :root {
    --serif: "Linux Libertine", Georgia, Times, "Source Serif Pro", serif;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    --mono: Menlo, Consolas, "Liberation Mono", monospace;
    --bg: #ffffff;
    --fg: #202122;
    --muted: #54595d;
    --rule: #a2a9b1;
    --border: #c8ccd1;
    --surface: #f8f9fa;
    --surface-2: #eaecf0;
    --link: #0645ad;
    --link-visited: #0b0080;
    --err: #ba0000;
  }
  [data-theme="dark"] {
    --bg: #101418;
    --fg: #eaecf0;
    --muted: #a2a9b1;
    --rule: #54595d;
    --border: #404244;
    --surface: #202122;
    --surface-2: #27292d;
    --link: #88a3e8;
    --link-visited: #a799cd;
    --err: #fd7865;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--fg);
    font-family: var(--sans);
    font-size: 15px;
    line-height: 1.6;
  }
  main {
    max-width: 740px;
    margin: 0 auto;
    padding: 36px 24px 72px;
  }
  .top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    border-bottom: 1px solid var(--rule);
    padding-bottom: 0.15em;
    margin-bottom: 0.35em;
  }
  h1, h2 {
    font-family: var(--serif);
    font-weight: 400;
    color: var(--fg);
    line-height: 1.3;
    margin: 0;
  }
  h1 { font-size: 1.85em; }
  h2 {
    font-size: 1.4em;
    margin-top: 1.6em;
    margin-bottom: 0.5em;
    padding-bottom: 0.12em;
    border-bottom: 1px solid var(--rule);
  }
  .subtitle {
    color: var(--muted);
    font-size: 13px;
    margin: 0 0 1.4em;
  }
  a, .link-btn {
    color: var(--link);
    text-decoration: underline;
    text-underline-offset: 2px;
    background: none;
    border: 0;
    padding: 0;
    font: inherit;
    cursor: pointer;
  }
  a:visited { color: var(--link-visited); }
  .theme-toggle { font-size: 13px; color: var(--muted); text-decoration: underline; }
  .row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 16px;
    margin: 0.75em 0;
    font-size: 14px;
  }
  .row label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }
  input[type="radio"] { accent-color: var(--fg); margin: 0; }
  textarea {
    width: 100%;
    min-height: 120px;
    padding: 10px 12px;
    border: 1px solid var(--border);
    border-radius: 0;
    background: var(--bg);
    color: var(--fg);
    font-family: var(--sans);
    font-size: 15px;
    line-height: 1.55;
    resize: vertical;
  }
  textarea:focus, input[type="number"]:focus {
    outline: 1px solid var(--fg);
    border-color: var(--fg);
  }
  input[type="number"], select {
    padding: 3px 6px;
    border: 1px solid var(--border);
    border-radius: 0;
    background: var(--bg);
    color: var(--fg);
    font-family: var(--sans);
    font-size: 13px;
  }
  input[type="number"] { width: 82px; font-family: var(--mono); }
  .tools {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin: 0.5em 0 1em;
    font-size: 13px;
    color: var(--muted);
  }
  .tools-line {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .sep { color: var(--border); }
  details { margin: 0.4em 0 0.8em; font-size: 13px; color: var(--muted); }
  summary { cursor: pointer; user-select: none; color: var(--link); text-decoration: underline; text-underline-offset: 2px; display: inline; }
  .adv { display: flex; flex-wrap: wrap; align-items: center; gap: 14px; margin-top: 0.6em; color: var(--fg); }
  code {
    font-family: var(--mono);
    font-size: 0.88em;
    background: var(--surface);
    border: 1px solid var(--surface-2);
    padding: 1px 4px;
  }
  button.primary {
    background: var(--surface);
    color: var(--fg);
    border: 1px solid var(--rule);
    border-radius: 0;
    padding: 6px 16px;
    font-family: var(--sans);
    font-size: 14px;
    cursor: pointer;
  }
  button.primary:hover:not(:disabled) { background: var(--surface-2); }
  button.primary:disabled { opacity: 0.55; cursor: wait; }
  #status {
    margin: 0.7em 0;
    font-size: 13px;
    color: var(--muted);
    min-height: 1.4em;
  }
  #status.error { color: var(--err); }
  table.wikitable {
    width: 100%;
    border-collapse: collapse;
    border: 1px solid var(--rule);
    background: var(--surface);
    font-size: 14px;
    margin-top: 0.75em;
  }
  table.wikitable th, table.wikitable td {
    border: 1px solid var(--rule);
    padding: 6px 8px;
    vertical-align: middle;
  }
  table.wikitable th {
    background: var(--surface-2);
    font-weight: 400;
    text-align: left;
  }
  .mono { font-family: var(--mono); font-size: 12.5px; }
  audio { height: 32px; width: 230px; display: block; }
  .empty { color: var(--muted); font-size: 14px; margin: 0.5em 0; }
  progress { width: 150px; height: 10px; vertical-align: middle; }
  .count { font-size: 12px; color: var(--muted); display: block; margin-top: 3px; }
  .warn {
    display: none;
    margin-top: 6px;
    padding: 6px 10px;
    border-left: 3px solid #b26b00;
    background: var(--surface);
    font-size: 13px;
    line-height: 1.5;
  }
</style>
</head>
<body>
<main>
  <div class="top">
    <h1>Caramel-2</h1>
    <button type="button" class="link-btn theme-toggle" id="themeBtn">dark</button>
  </div>
  <p class="subtitle">Local speech synthesis. Outputs are saved to <code>generations/</code>.</p>

  <form id="form">
    <div class="row">
      <span>Voice:</span>
      <label><input type="radio" name="voice" value="caramel-2-female" checked> caramel-2-female</label>
      <label><input type="radio" name="voice" value="caramel-2-male"> caramel-2-male</label>
      <span class="sep">|</span>
      <label>Tone
        <select id="style" name="style">
          <option value="normal" selected>Normal</option>
          <option value="thinking">Thinking</option>
          <option value="happy">Happy</option>
          <option value="excited">Excited</option>
          <option value="serious">Serious</option>
          <option value="shout">Shout</option>
        </select>
      </label>
      <label>Seed <input type="number" id="seed" name="seed" value="697" min="0" max="4294967295"></label>
    </div>

    <textarea id="text" name="text" required placeholder="Type text to speak...">Hey, have you got a minute? I was, um, just calling to check in.</textarea>
    <span class="count" id="count"></span>
    <div class="warn" id="warn">
      <strong>Long line:</strong> Caramel-2 works best on 1–3 sentence lines. Long passages take longer to generate
      and are more likely to mispronounce words. You can still generate it as-is, or split it into separate lines for better quality.
    </div>

    <div class="tools">
      <div class="tools-line">
        <span>Pauses:</span>
        <button type="button" class="link-btn" data-insert="<p:200>">200 ms</button>
        <button type="button" class="link-btn" data-insert="<p:500>">500 ms</button>
        <button type="button" class="link-btn" data-insert="<p:900>">900 ms</button>
        <span class="sep">|</span>
        <span>Hesitations:</span>
        <button type="button" class="link-btn" data-insert="um,">um,</button>
        <button type="button" class="link-btn" data-insert="uh,">uh,</button>
        <button type="button" class="link-btn" data-insert="...">...</button>
        <button type="button" class="link-btn" data-insert="I... I">I... I</button>
        <button type="button" class="link-btn" data-insert="a... a">a... a</button>
        <button type="button" class="link-btn" data-insert="wait...">wait...</button>
      </div>
      <div class="tools-line">
        <span>Examples:</span>
        <button type="button" class="link-btn" data-sample="checkin">Check-in</button>
        <button type="button" class="link-btn" data-sample="goodnews">Good news</button>
        <button type="button" class="link-btn" data-sample="honest">Honest</button>
        <button type="button" class="link-btn" data-sample="thinking">Thinking</button>
        <button type="button" class="link-btn" data-sample="serious">Serious</button>
        <button type="button" class="link-btn" data-sample="shout">Shout</button>
      </div>
      <div class="tools-line">
        <span>Expressive:</span>
        <button type="button" class="link-btn" data-sample="pause">Long pause</button>
        <button type="button" class="link-btn" data-sample="stutter">Stutter</button>
        <button type="button" class="link-btn" data-sample="momcall">Mom call</button>
        <button type="button" class="link-btn" data-sample="remembered">Remembered</button>
      </div>
    </div>

    <details>
      <summary>Sampling options</summary>
      <div class="adv">
        <label>Guidance
          <select id="schedule" name="schedule">
            <option value="cosine125_180" selected>Cosine 1.25 → 1.80 (default)</option>
            <option value="cosine130_185">Cosine 1.30 → 1.85 (crisp)</option>
            <option value="linear120_185">Linear 1.20 → 1.85</option>
            <option value="flat125">Flat 1.25 (relaxed)</option>
          </select>
        </label>
        <label>Steps
          <select id="steps" name="steps">
            <option value="16" selected>16 (best quality)</option>
            <option value="10">10 (faster)</option>
          </select>
        </label>
        <label>Best of
          <select id="best_of" name="best_of">
            <option value="4" selected>4 (auto-select cleanest)</option>
            <option value="2">2 (balanced)</option>
            <option value="1">1 (single seed)</option>
            <option value="8">8 (slowest, best odds)</option>
          </select>
        </label>
        <label><input type="checkbox" id="all_takes" name="all_takes"> Also save every take so I can pick by ear</label>
      </div>
    </details>

    <details>
      <summary>How to write expressive lines</summary>
      <div style="line-height:1.7">
        <p style="margin:0.3em 0"><strong>Keep it short.</strong> One to three sentences per generation. Long replies cause most of the model's mistakes. Generate each line of a dialogue separately.</p>
        <p style="margin:0.3em 0"><strong>Write speech, not prose.</strong> Hesitations and stutters need no markup: write <code>um,</code>, <code>uh...</code>, <code>I... I think so</code>, <code>Wait, wait.</code> as people actually say them. Leave them out and the voice reads cleanly. Laughs and breaths come from the model when the line calls for them.</p>
        <p style="margin:0.3em 0"><strong>Shape the pauses.</strong> Put <code>&lt;p:200&gt;</code>, <code>&lt;p:500&gt;</code> or <code>&lt;p:900&gt;</code> inside the text where a person would stop to think or breathe. They are hints, not timers, so the exact length varies by take.</p>
        <p style="margin:0.3em 0"><strong>Pick a tone.</strong> Normal, thinking, happy, excited, serious or shout. Punctuation matters too: question marks, exclamation marks, commas and ellipses all change the delivery.</p>
        <p style="margin:0.3em 0"><strong>Spell out numbers and letters.</strong> Write "forty-two Maple Street" or "B, as in Bravo", not digits or codes.</p>
        <p style="margin:0.3em 0"><strong>Audition takes.</strong> The model's best lines are chosen by ear. Tick "save every take" and listen to all of them, or change the seed and try again. For a final line, try Best of 8.</p>
        <p style="margin:0.3em 0"><strong>Two voices.</strong> Generate each speaker's lines with the female or male voice separately, then join the WAVs. To make one speaker interrupt, start their line about a third of a second before the previous one ends.</p>
        <p style="margin:0.3em 0"><strong>Avoid pasted chat markup.</strong> Raw tokens such as <code>&lt;|tool_call|&gt;</code>, <code>&lt;|im_start|&gt;</code> or <code>&lt;s&gt;</code> are read as special tokens (some turn into pauses). Only use the pause tags above.</p>
      </div>
    </details>

    <div class="row">
      <button type="submit" class="primary" id="submitBtn">Generate</button>
      <button type="button" class="primary" id="cancelBtn" style="display:none">Cancel generation</button>
      <progress id="prog" max="100" value="0" style="display:none"></progress>
      <span id="status" role="status" aria-live="polite"></span>
    </div>
  </form>

  <h2>Generations</h2>
  <div id="list"></div>
</main>
<script>
const form = document.getElementById('form');
const textEl = document.getElementById('text');
const statusEl = document.getElementById('status');
const submitBtn = document.getElementById('submitBtn');
const listEl = document.getElementById('list');
const themeBtn = document.getElementById('themeBtn');
const progEl = document.getElementById('prog');
const countEl = document.getElementById('count');
const warnEl = document.getElementById('warn');
const cancelBtn = document.getElementById('cancelBtn');
const SOFT_WARN_CHARS = 600;
const STAGES = {preparing: 'Warming up', sampling: 'Generating speech', vocoder: 'Rendering audio', mastering: 'Mastering', saving: 'Saving', done: 'Done'};

function fmtSeconds(s) {
  return s >= 60 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}s` : `${Math.max(1, Math.round(s))}s`;
}

function updateCount() {
  const raw = textEl.value;
  const text = raw.trim();
  const chars = raw.length;
  const words = text ? text.replace(/<p:\d+>/g, ' ').trim().split(/\s+/).filter(Boolean).length : 0;
  const steps = Number(document.getElementById('steps').value) || 16;
  const bestOf = Number(document.getElementById('best_of').value) || 4;
  const candFactor = bestOf >= 8 ? 1.9 : bestOf >= 4 ? 1.0 : bestOf === 3 ? 0.88 : bestOf === 2 ? 0.75 : 0.6;
  const stepFactor = steps <= 10 ? 0.82 : steps >= 24 ? 1.4 : 1.0;
  const audioSec = chars / 14;  // rough speaking rate incl. short pauses
  const genSec = chars * 0.22 * candFactor * stepFactor;  // rough wall time on this GPU
  if (!text) {
    countEl.textContent = '0 characters';
  } else {
    countEl.textContent = `${words} word${words === 1 ? '' : 's'} · ${chars} characters · ≈${fmtSeconds(audioSec)} audio · ≈${fmtSeconds(genSec)} to generate (${bestOf} take${bestOf === 1 ? '' : 's'})`;
  }
  const long = chars > SOFT_WARN_CHARS;
  countEl.style.color = long ? '#b26b00' : '';
  warnEl.style.display = long ? 'block' : 'none';
}
textEl.addEventListener('input', updateCount);
document.getElementById('steps').addEventListener('change', updateCount);
document.getElementById('best_of').addEventListener('change', updateCount);
updateCount();

function setTheme(t) {
  document.documentElement.dataset.theme = t;
  themeBtn.textContent = t === 'dark' ? 'light' : 'dark';
  localStorage.setItem('caramel-theme', t);
}
setTheme(localStorage.getItem('caramel-theme') || 'light');
themeBtn.onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');

const SAMPLES = {
  checkin: { style: 'normal', text: "Hey, have you got a minute? I was, um, just about to put the kettle on, and I missed hearing your voice." },
  goodnews: { style: 'excited', text: "Wait, hold on... you got the apartment? The one with the little balcony? Oh, I'm so happy for you!" },
  honest: { style: 'normal', text: "Do I miss you? <p:500> Yeah... I... I do. Especially on Sundays. Do you ever reach for your phone without thinking?" },
  thinking: { style: 'thinking', text: "Okay, look, um... <p:500> let me think about that for a second. I... I think you should take the offer, honestly." },
  serious: { style: 'serious', text: "Listen to me. <p:500> Don't rush this decision. Take tonight to sleep on it, and call me in the morning." },
  shout: { style: 'shout', text: "Hey! Over here! <p:200> Stay right there, I'm crossing the street!" },
  pause: { style: 'normal', text: "I have to tell you something. <p:900> I'm moving to Paris." },
  stutter: { style: 'normal', text: "Um, I have to tell my mom something. Can I... can I practice on you?" },
  momcall: { style: 'normal', text: "Hey, Mom. Um... do you still have my old crib?" },
  remembered: { style: 'happy', text: "I can't believe you remembered." },
};

for (const btn of document.querySelectorAll('[data-insert]')) {
  btn.onclick = () => {
    const pos = textEl.selectionEnd;
    const token = btn.dataset.insert;
    const before = textEl.value.slice(0, pos);
    const after = textEl.value.slice(pos);
    const glue = token === '...';
    const l = !glue && before && !/\s$/.test(before) ? ' ' : '';
    const r = after && !/^\s/.test(after) ? ' ' : '';
    textEl.setRangeText(l + token + r, pos, pos, 'end');
    updateCount();
    textEl.focus();
  };
}

for (const btn of document.querySelectorAll('[data-sample]')) {
  btn.onclick = () => {
    const s = SAMPLES[btn.dataset.sample];
    textEl.value = s.text;
    document.getElementById('style').value = s.style;
    updateCount();
    textEl.focus();
  };
}

function renderList(items, autoplayName = null) {
  if (!items.length) {
    listEl.innerHTML = '<p class="empty">No generations yet.</p>';
    return;
  }
  const rows = items.map(it => `
    <tr>
      <td class="mono">${it.name}</td>
      <td>${it.duration.toFixed(2)} s</td>
      <td><audio controls preload="${it.name === autoplayName ? 'auto' : 'none'}" src="/generations/${encodeURIComponent(it.name)}" ${it.name === autoplayName ? 'autoplay' : ''}></audio></td>
      <td><a href="/generations/${encodeURIComponent(it.name)}" download="${it.name}">Download</a></td>
    </tr>`).join('');
  listEl.innerHTML = `<table class="wikitable"><thead><tr><th>File</th><th>Length</th><th>Audio</th><th>Save</th></tr></thead><tbody>${rows}</tbody></table>`;
}

async function loadList(autoplayName = null) {
  const res = await fetch('/api/list');
  const data = await res.json();
  renderList(data.items || [], autoplayName);
}

function setBusy(busy) {
  submitBtn.disabled = busy;
  cancelBtn.style.display = busy ? 'inline-block' : 'none';
  cancelBtn.disabled = false;
}

function showProgress(job) {
  const pct = Math.max(0, Math.min(100, Math.round((job.progress || 0) * 100)));
  progEl.style.display = 'inline-block';
  progEl.value = pct;
  const label = STAGES[job.stage] || job.stage || 'Generating';
  statusEl.className = '';
  statusEl.textContent = `${label}... ${pct}% (${Number(job.elapsed || 0).toFixed(0)} s)`;
}

async function pollJob(id) {
  let failures = 0;
  while (true) {
    let job = null;
    try {
      const res = await fetch('/api/job?id=' + encodeURIComponent(id), {cache: 'no-store'});
      if (!res.ok) throw new Error('Job status request failed.');
      job = (await res.json()).job;
    } catch (err) {
      if (++failures > 8) {
        progEl.style.display = 'none';
        statusEl.className = 'error';
        statusEl.textContent = 'Lost connection to the local server. Check the terminal window.';
        setBusy(false);
        return;
      }
      await new Promise(r => setTimeout(r, 900));
      continue;
    }
    failures = 0;
    if (!job || job.id !== id) {
      progEl.style.display = 'none';
      statusEl.className = 'error';
      statusEl.textContent = 'Generation job was lost.';
      setBusy(false);
      return;
    }
    if (job.state === 'running') {
      showProgress(job);
      await new Promise(r => setTimeout(r, 600));
      continue;
    }
    progEl.style.display = 'none';
    if (job.state === 'done') {
      statusEl.className = '';
      statusEl.textContent = `Saved ${job.name} (${Number(job.duration).toFixed(2)} s in ${Number(job.elapsed).toFixed(2)} s).`;
      setBusy(false);
      await loadList(job.name);
    } else if (job.state === 'cancelled') {
      statusEl.className = '';
      statusEl.textContent = 'Generation cancelled.';
      setBusy(false);
    } else {
      statusEl.className = 'error';
      statusEl.textContent = job.error || 'Generation failed.';
      setBusy(false);
    }
    return;
  }
}

form.onsubmit = async (e) => {
  e.preventDefault();
  const voice = form.elements.voice.value;
  const style = document.getElementById('style').value;
  const schedule = document.getElementById('schedule').value;
  const steps = Number(document.getElementById('steps').value) || 16;
  const best_of = Number(document.getElementById('best_of').value) || 4;
  const text = textEl.value.trim();
  const seed = Number(document.getElementById('seed').value) || 697;
  const all_takes = document.getElementById('all_takes').checked;
  if (!text) return;
  setBusy(true);
  progEl.style.display = 'none';
  progEl.value = 0;
  statusEl.className = '';
  statusEl.textContent = 'Starting...';
  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, voice, style, schedule, steps, seed, best_of, all_takes, async: true}),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Generation failed.');
    await pollJob(data.job);
  } catch (err) {
    progEl.style.display = 'none';
    statusEl.className = 'error';
    statusEl.textContent = err.message;
    setBusy(false);
  }
};

cancelBtn.onclick = async () => {
  cancelBtn.disabled = true;
  statusEl.textContent = 'Cancelling after the current step...';
  try {
    await fetch('/api/cancel', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'});
  } catch (err) {
    // the poller will report if the server is unreachable
  }
};

async function resumeRunningJob() {
  try {
    const res = await fetch('/api/job', {cache: 'no-store'});
    if (!res.ok) return;
    const {job} = await res.json();
    if (job && job.state === 'running') {
      setBusy(true);
      showProgress(job);
      await pollJob(job.id);
    }
  } catch (err) {
    // ignore on initial load
  }
}

loadList();
resumeRunningJob();
</script>
</body>
</html>
"""


def _list_generations():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for p in sorted(OUT_DIR.glob("*.wav"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            info = sf.info(str(p))
            items.append({"name": p.name, "duration": info.duration})
        except Exception:
            continue
    return items


def _job_view(job: dict) -> dict:
    now = time.time()
    finished = job.get("finished")
    view = {
        "id": job["id"],
        "state": job["state"],
        "stage": job.get("stage", "preparing"),
        "progress": round(float(job.get("progress", 0.0)), 4),
        "elapsed": round((finished if finished else now) - job["started"], 2),
    }
    if job["state"] == "done":
        view["name"] = job["name"]
        view["duration"] = job["duration"]
    elif job["state"] == "error":
        view["error"] = job.get("error", "Generation failed.")
    return view


class LocalHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, BrokenPipeError, OSError)):
            return
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code: int, mime: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionError, BrokenPipeError, OSError):
            pass

    def _serve_wav(self, f: Path):
        size = f.stat().st_size
        start, end = 0, size - 1
        status = 200
        rng = self.headers.get("Range")
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
            if m:
                a, b = m.group(1), m.group(2)
                if a == "" and b != "":
                    start = max(0, size - int(b))
                elif a != "":
                    start = int(a)
                    end = int(b) if b != "" else size - 1
                if start >= size or end < start:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, size - 1)
                status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        try:
            with open(f, "rb") as fp:
                fp.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fp.read(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (ConnectionError, BrokenPipeError, OSError):
            pass

    def _start_job(self, kwargs: dict):
        server = self.server
        with server.job_lock:
            if server.job is not None and server.job.get("state") == "running":
                return None
            server.job_counter += 1
            job = {
                "id": server.job_counter,
                "state": "running",
                "stage": "preparing",
                "progress": 0.0,
                "started": time.time(),
                "finished": None,
                "event": threading.Event(),
                "cancel": threading.Event(),
            }
            server.job = job

        def progress(stage: str, frac: float):
            with server.job_lock:
                if server.job is job and not job["cancel"].is_set():
                    job["stage"] = stage
                    if frac >= job["progress"]:
                        job["progress"] = frac

        def work():
            try:
                path, duration, elapsed = server.engine.generate(
                    **kwargs, progress=progress, cancel=lambda: job["cancel"].is_set())
                with server.job_lock:
                    job.update(state="done", stage="done", progress=1.0, name=path.name,
                               duration=duration, elapsed_gen=elapsed, finished=time.time())
            except GenerationCancelled:
                with server.job_lock:
                    job.update(state="cancelled", stage="cancelled", finished=time.time())
            except Exception as exc:
                print(f"Error: {exc}", file=sys.stderr, flush=True)
                with server.job_lock:
                    job.update(state="error", error=str(exc) or exc.__class__.__name__, finished=time.time())
            finally:
                job["event"].set()

        server.model.submit(work)
        return job

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            self._send(200, "text/html; charset=utf-8", HTML.encode("utf-8"))
        elif path == "/favicon.ico":
            self._send(204, "image/x-icon", b"")
        elif path == "/api/list":
            self._send(200, "application/json", json.dumps({"items": _list_generations()}).encode("utf-8"))
        elif path == "/api/job":
            qs = parse_qs(parsed.query)
            want = qs.get("id", [None])[0]
            server = self.server
            with server.job_lock:
                job = server.job
                if job is None or (want is not None and str(want) != str(job["id"])):
                    view = None
                else:
                    view = _job_view(job)
            self._send(200, "application/json", json.dumps({"job": view}).encode("utf-8"))
        elif path.startswith("/generations/"):
            name = Path(unquote(path[len("/generations/"):])).name
            f = OUT_DIR / name
            if f.is_file() and f.suffix == ".wav":
                self._serve_wav(f)
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        if not self._from_local_page():
            self._send(403, "application/json", b'{"error":"Use the local page."}')
            return
        if self.path == "/api/cancel":
            server = self.server
            with server.job_lock:
                job = server.job
                ok = job is not None and job.get("state") == "running"
                if ok:
                    job["cancel"].set()
            self._send(200, "application/json", json.dumps({"ok": ok}).encode("utf-8"))
            return
        if self.path != "/api/generate":
            self._send(404, "application/json", b'{"error":"Not found"}')
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= MAX_REQUEST_BYTES:
                raise ValueError("The text is empty or too long.")
            req = json.loads(self.rfile.read(n))
            text = str(req.get("text", "")).strip()
            if not text:
                raise ValueError("Type some text to speak.")
            voice = req.get("voice", VOICES[0])
            style = req.get("style", "normal")
            schedule = req.get("schedule", "cosine125_180")
            steps = max(2, min(64, int(req.get("steps", 16))))
            seed = int(req.get("seed", 697))
            best_of = max(1, min(8, int(req.get("best_of", 4))))
            keep_all = bool(req.get("all_takes", False))
            async_mode = bool(req.get("async", False))
            kwargs = dict(text=text, voice=voice, seed=seed, steps=steps, style=style,
                          schedule=schedule, best_of=best_of, keep_all=keep_all)
            job = self._start_job(kwargs)
            if job is None:
                self._send(409, "application/json",
                           json.dumps({"error": "Still generating the previous line. Wait for it to finish."}).encode("utf-8"))
                return
            if async_mode:
                self._send(202, "application/json",
                           json.dumps({"job": job["id"], "state": "running"}).encode("utf-8"))
                return
            job["event"].wait()
            with self.server.job_lock:
                view = _job_view(job)
            if view["state"] == "done":
                body = json.dumps({"name": view["name"], "duration": view["duration"],
                                   "elapsed": view["elapsed"]}).encode("utf-8")
                self._send(200, "application/json", body)
            else:
                self._send(400, "application/json",
                           json.dumps({"error": view.get("error", "Generation failed.")}).encode("utf-8"))
        except Exception as exc:
            if not isinstance(exc, ValueError):
                print(f"Error: {exc}", file=sys.stderr, flush=True)
            self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))

    def _from_local_page(self):
        # Other websites must not be able to use the model.
        host = self.headers.get("Host")
        port = self.server.server_port
        return (host in (f"127.0.0.1:{port}", f"localhost:{port}")
                and self.headers.get("Origin") in (None, f"http://{host}")
                and self.headers.get_content_type() == "application/json")


def main():
    parser = argparse.ArgumentParser(description="Caramel-2 local web interface.")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    try:
        server = LocalHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        parser.error(f"can't use port {args.port} ({exc.strerror}). Try another one with --port.")

    print("Loading Caramel-2...", flush=True)
    t0 = time.perf_counter()
    # One worker thread owns the model so GPU work and caches stay on the thread that made them.
    model = ThreadPoolExecutor(max_workers=1)
    engine = model.submit(CaramelEngine).result()
    print(f"Ready in {time.perf_counter() - t0:.2f}s. Open http://127.0.0.1:{args.port}", flush=True)

    server.engine = engine
    server.model = model
    server.job_lock = threading.Lock()
    server.job = None
    server.job_counter = 0
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
