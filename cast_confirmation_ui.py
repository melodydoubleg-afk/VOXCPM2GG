"""
Cast Confirmation UI — Flask browser app
=========================================
Serves a card-based interface at http://localhost:5050
where you can:
  • View each character's face crop, acoustic profile, and assigned Khmer voice
  • Name the character (e.g. "Hero", "Widow", "Elder")
  • Reassign to a different voice (dropdown)
  • Mark as confirmed
  • Save to character_registry.json

After confirming all characters, click "Export Final Mapping" to write
the confirmed cast back to movie_10_actor_mapped_cues.json.
"""

import os, json, base64, time
from pathlib import Path
from flask import Flask, render_template_string, request, jsonify, send_file

ROOT_DIR      = os.path.dirname(os.path.abspath(__file__))
WORK_DIR      = os.path.join(ROOT_DIR, "work_movie_10")
UI_DATA_PATH  = os.path.join(WORK_DIR, "cast_ui_data.json")
REGISTRY_PATH = os.path.join(ROOT_DIR, "character_registry.json")
MAPPED_PATH   = os.path.join(WORK_DIR, "movie_10_actor_mapped_cues.json")
VOICE_DIR     = os.path.join(ROOT_DIR, "references", "new_5_voices")

app = Flask(__name__)

def img_b64(path):
    """Return a base64 data-URI for an image file, or empty string."""
    if path and os.path.exists(path):
        ext = Path(path).suffix.lstrip(".") or "jpeg"
        with open(path, "rb") as f:
            return f"data:image/{ext};base64,{base64.b64encode(f.read()).decode()}"
    return ""

# ── Load UI data ──────────────────────────────────────────────────────────────
with open(UI_DATA_PATH, encoding="utf-8") as f:
    ui_data = json.load(f)

characters = ui_data["characters"]
all_cues   = ui_data["cues"]
voice_refs = ui_data["voice_refs"]

# Pre-build voice options list
VOICE_OPTIONS = [(str(vid), v["label"]) for vid, v in sorted(voice_refs.items(),
                                                               key=lambda x: int(x[0]))]

# ─────────────────────────────────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cast Confirmation – Movie 10</title>
<style>
  :root {
    --bg:#0f1117; --card:#1a1d27; --accent:#6c8ef5; --ok:#3ecf8e;
    --warn:#f5a623; --danger:#e55353; --text:#e2e8f0; --muted:#6b7280;
  }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); font-family:'Segoe UI',sans-serif;
         padding:24px; }
  h1 { font-size:1.5rem; color:var(--accent); margin-bottom:4px; }
  .subtitle { color:var(--muted); font-size:.85rem; margin-bottom:24px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(360px,1fr));
          gap:20px; }
  .card { background:var(--card); border-radius:12px; padding:20px;
          border:2px solid transparent; transition:border .2s; }
  .card.confirmed { border-color:var(--ok); }
  .card.flagged   { border-color:var(--warn); }
  .card-header { display:flex; gap:16px; align-items:flex-start; margin-bottom:16px; }
  .face-img { width:80px; height:80px; object-fit:cover; border-radius:8px;
              background:#2a2d3a; flex-shrink:0; }
  .face-placeholder { width:80px; height:80px; background:#2a2d3a; border-radius:8px;
                      display:flex; align-items:center; justify-content:center;
                      color:var(--muted); font-size:2rem; flex-shrink:0; }
  .char-info { flex:1; }
  .char-id { font-size:.7rem; color:var(--muted); margin-bottom:4px; }
  .char-role { font-size:.95rem; font-weight:600; margin-bottom:6px; }
  .badge { display:inline-block; padding:2px 8px; border-radius:20px;
           font-size:.7rem; font-weight:600; margin-right:4px; }
  .badge-cues { background:#2a3a5a; color:var(--accent); }
  .badge-f0   { background:#2a3a2a; color:var(--ok); }
  .badge-face { background:#3a2a2a; color:var(--warn); }
  label { display:block; font-size:.75rem; color:var(--muted); margin-bottom:4px; margin-top:12px; }
  input[type=text], select {
    width:100%; padding:8px 10px; background:#232635; border:1px solid #374151;
    border-radius:6px; color:var(--text); font-size:.85rem; }
  input[type=text]:focus, select:focus { outline:1px solid var(--accent); }
  .cue-preview { margin-top:14px; }
  .cue-scroll { max-height:120px; overflow-y:auto; padding:8px; background:#13161f;
                border-radius:6px; }
  .cue-line { display:flex; gap:8px; font-size:.75rem; padding:3px 0;
              border-bottom:1px solid #1f2232; }
  .cue-line:last-child { border-bottom:none; }
  .cue-time { color:var(--muted); flex-shrink:0; width:60px; }
  .cue-zh   { color:var(--warn); flex:1; }
  .cue-km   { color:var(--ok);   flex:1; }
  .btn { padding:9px 18px; border:none; border-radius:6px; cursor:pointer;
         font-size:.85rem; font-weight:600; transition:opacity .2s; }
  .btn:hover { opacity:.85; }
  .btn-confirm { background:var(--ok);    color:#000; }
  .btn-flag    { background:var(--warn);  color:#000; }
  .btn-save    { background:var(--accent); color:#000; }
  .btn-export  { background:#8b5cf6; color:#fff; font-size:1rem; padding:12px 32px; }
  .actions { display:flex; gap:8px; margin-top:14px; flex-wrap:wrap; }
  .status-bar { position:fixed; bottom:0; left:0; right:0; background:#111827;
                border-top:1px solid #374151; padding:12px 24px;
                display:flex; align-items:center; justify-content:space-between; }
  .progress { font-size:.85rem; }
  .progress span { color:var(--ok); font-weight:700; }
  #toast { position:fixed; top:24px; right:24px; background:var(--ok); color:#000;
           padding:10px 20px; border-radius:8px; font-weight:600; opacity:0;
           transition:opacity .4s; z-index:999; }
  #toast.show { opacity:1; }
  .conf-check { display:inline-block; width:14px; height:14px; border-radius:3px;
                background:var(--ok); margin-right:6px; vertical-align:middle; }
</style>
</head>
<body>
<h1>🎬 Cast Confirmation – Movie 10</h1>
<p class="subtitle">
  Review each character's voice assignment. Name them, adjust if needed, and confirm.
  When all characters are confirmed, click Export Final Mapping.
</p>

<div class="grid" id="charGrid">
{% for char_id, ch in characters.items() %}
<div class="card {% if ch.confirmed %}confirmed{% endif %}" id="card-{{ char_id }}"
     data-char="{{ char_id }}">
  <div class="card-header">
    {% if ch.best_crop_b64 %}
    <img class="face-img" src="{{ ch.best_crop_b64 }}" alt="face">
    {% else %}
    <div class="face-placeholder">👤</div>
    {% endif %}
    <div class="char-info">
      <div class="char-id">{{ char_id }} · Acoustic Cluster {{ ch.acoustic_cluster }}</div>
      <div class="char-role">{{ ch.actor_role }}</div>
      <span class="badge badge-cues">{{ ch.cue_count }} cues</span>
      <span class="badge badge-f0">F₀ {{ ch.mean_f0 }} Hz</span>
      <span class="badge badge-face">face {{ (ch.face_detection_rate * 100)|int }}%</span>
    </div>
  </div>

  <label>Character Name</label>
  <input type="text" id="name-{{ char_id }}"
         value="{{ ch.character_name }}"
         placeholder="e.g. Hero, Widow, Elder...">

  <label>Khmer Voice Assignment</label>
  <select id="voice-{{ char_id }}">
    {% for vid, vlabel in voice_options %}
    <option value="{{ vid }}" {% if vid == ch.voice_id|string %}selected{% endif %}>
      {{ vlabel }}
    </option>
    {% endfor %}
    <option value="unassigned"
      {% if ch.voice_id == 0 %}selected{% endif %}>⚠ Unassigned</option>
  </select>

  <div class="cue-preview">
    <label>Sample Lines ({{ ch.cue_count }} total)</label>
    <div class="cue-scroll">
      {% for cue in ch.sample_cues %}
      <div class="cue-line">
        <span class="cue-time">{{ "%.1f"|format(cue.start) }}s</span>
        <span class="cue-zh">{{ cue.chinese }}</span>
        <span class="cue-km">{{ cue.khmer }}</span>
      </div>
      {% endfor %}
    </div>
  </div>

  <div class="actions">
    <button class="btn btn-confirm" onclick="confirmChar('{{ char_id }}')">
      ✓ Confirm Cast
    </button>
    <button class="btn btn-flag" onclick="flagChar('{{ char_id }}')">
      ⚑ Flag for Review
    </button>
    <button class="btn btn-save" onclick="saveChar('{{ char_id }}')">
      💾 Save Changes
    </button>
  </div>
</div>
{% endfor %}
</div>

<div style="height:80px"></div>

<div class="status-bar">
  <div class="progress">
    Confirmed: <span id="conf-count">{{ confirmed_count }}</span> /
    {{ characters|length }} characters
  </div>
  <button class="btn btn-export" onclick="exportMapping()">
    🚀 Export Final Mapping
  </button>
</div>

<div id="toast">Saved!</div>

<script>
function showToast(msg, color='#3ecf8e') {
  const t = document.getElementById('toast');
  t.textContent = msg; t.style.background = color;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2200);
}

function getCharData(charId) {
  return {
    char_id: charId,
    character_name: document.getElementById('name-'+charId).value.trim(),
    voice_id: document.getElementById('voice-'+charId).value,
  };
}

function saveChar(charId) {
  fetch('/save_char', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify(getCharData(charId))
  }).then(r => r.json()).then(d => {
    if (d.ok) showToast('Saved ' + charId);
  });
}

function confirmChar(charId) {
  const data = getCharData(charId);
  data.confirmed = true;
  fetch('/save_char', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify(data)
  }).then(r => r.json()).then(d => {
    if (d.ok) {
      document.getElementById('card-'+charId).className = 'card confirmed';
      document.getElementById('conf-count').textContent = d.confirmed_count;
      showToast('✓ ' + charId + ' confirmed!');
    }
  });
}

function flagChar(charId) {
  fetch('/save_char', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({...getCharData(charId), flagged:true})
  }).then(r => r.json()).then(d => {
    document.getElementById('card-'+charId).className = 'card flagged';
    showToast('Flagged for review', '#f5a623');
  });
}

function exportMapping() {
  fetch('/export_mapping', {method:'POST'})
    .then(r => r.json()).then(d => {
      if (d.ok) {
        showToast('✅ Final mapping exported! ' + d.path, '#6c8ef5');
      } else {
        showToast('⚠ ' + d.error, '#e55353');
      }
    });
}
</script>
</body>
</html>
"""

# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    # Enrich characters with base64 face crops + sample cues
    char_data = {}
    for char_id, ch in characters.items():
        entry = dict(ch)
        entry["best_crop_b64"] = img_b64(ch.get("best_crop"))
        # Sample up to 6 cues for this character
        char_cues = [c for c in all_cues if c.get("char_id") == char_id][:6]
        entry["sample_cues"] = char_cues
        char_data[char_id] = entry

    confirmed_count = sum(1 for ch in characters.values() if ch.get("confirmed"))
    return render_template_string(HTML,
        characters=char_data,
        voice_options=VOICE_OPTIONS,
        confirmed_count=confirmed_count)


@app.route("/save_char", methods=["POST"])
def save_char():
    data    = request.json
    char_id = data.get("char_id")
    if char_id not in characters:
        return jsonify(ok=False, error="Unknown char_id")

    characters[char_id]["character_name"] = data.get("character_name", "")
    voice_id = data.get("voice_id", "0")
    try:
        characters[char_id]["voice_id"] = int(voice_id)
    except ValueError:
        characters[char_id]["voice_id"] = 0
    if data.get("confirmed"):
        characters[char_id]["confirmed"] = True
        characters[char_id]["flagged"]   = False
    if data.get("flagged"):
        characters[char_id]["flagged"] = True

    # Update voice_file / voice_label
    vid = characters[char_id].get("voice_id", 0)
    if vid and vid in voice_refs:
        characters[char_id]["voice_file"]  = voice_refs[vid]["file"]
        characters[char_id]["voice_label"] = voice_refs[vid]["label"]

    # Persist to registry
    _save_registry()
    confirmed_count = sum(1 for ch in characters.values() if ch.get("confirmed"))
    return jsonify(ok=True, confirmed_count=confirmed_count)


@app.route("/export_mapping", methods=["POST"])
def export_mapping():
    """Re-write actor_mapped_cues.json with confirmed voice assignments."""
    # Rebuild cluster→voice map from confirmed characters
    cluster_voice = {}
    for ch in characters.values():
        vid = ch.get("voice_id", 0)
        if vid and str(vid) in {str(k) for k in voice_refs}:
            cluster_voice[ch["acoustic_cluster"]] = {
                "voice_id":    vid,
                "voice_file":  ch.get("voice_file", ""),
                "voice_label": ch.get("voice_label", ""),
                "character_name": ch.get("character_name", ""),
            }

    # Update all cues
    for cue in all_cues:
        cluster = cue.get("cluster_id", -1)
        if cluster in cluster_voice:
            vinfo = cluster_voice[cluster]
            cue["actor_role"] = (vinfo["character_name"] or vinfo["voice_label"])
            cue["ref_voice"]  = str(Path(VOICE_DIR) / vinfo["voice_file"])
            cue["confirmed"]  = True

    # Save updated cues (strip face/embedding fields before saving)
    export_cues = []
    for c in all_cues:
        ec = {k:v for k,v in c.items()
              if k not in ("face_crop","face_found","face_box","face_cluster",
                           "char_id","embedding")}
        export_cues.append(ec)

    out_path = MAPPED_PATH.replace(".json", "_confirmed.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(export_cues, f, ensure_ascii=False, indent=2)

    _save_registry()
    return jsonify(ok=True, path=out_path)


def _save_registry():
    registry = {}
    if os.path.exists(REGISTRY_PATH):
        with open(REGISTRY_PATH, encoding="utf-8") as f:
            registry = json.load(f)
    if "movie_10" not in registry:
        registry["movie_10"] = {}
    registry["movie_10"]["characters"] = {
        cid: {k:v for k,v in ch.items() if k != "best_crop"}
        for cid, ch in characters.items()
    }
    registry["movie_10"]["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    print("=" * 60)
    print("  Cast Confirmation UI")
    print("  Open in browser: http://localhost:5050")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5050, debug=False)
