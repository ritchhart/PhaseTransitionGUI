#!/usr/bin/env bash
set -euo pipefail
mode="${1:-gui}"; shift || true

# Warn loudly if a host folder wasn't mounted: anything saved there (results,
# caches) would vanish with the container.
unmounted=""
for d in /data /patterns /workspace; do
  grep -q " $d " /proc/mounts || unmounted="$unmounted $d"
done
if [ -n "$unmounted" ]; then
  echo "WARNING: not mounted from the host:$unmounted -- files saved there are LOST when the container is removed."
  export PTG_UNMOUNTED="$unmounted"
fi

case "$mode" in
  gui)
    # Virtual screen -> VNC -> websocket -> noVNC page in the host browser.
    # Size is generous because the GUI requests a 2000x1500 window.
    Xvfb :99 -screen 0 "${SCREEN_GEOMETRY:-2048x1536x24}" -nolisten tcp &
    sleep 1
    fluxbox >/dev/null 2>&1 &
    x11vnc -display :99 -forever -shared -nopw -quiet -localhost &
    websockify --web=/usr/share/novnc 6080 localhost:5900 >/dev/null 2>&1 &
    echo "GUI ready: open http://localhost:6080/vnc.html?autoconnect=1&resize=scale"
    python -m phase_analysis "$@"
    ;;
  monitor)
    cfg="${1:?usage: monitor <config.json>}"
    # Rewrite host paths (HOST_DATA_DIR etc., set by compose) to the container
    # mount points, so the same config.json works on the host and in Docker.
    # Paths already under /data, /patterns, /workspace pass through unchanged.
    translated=/tmp/monitor_config.json
    python - "$cfg" "$translated" <<'PY'
import json, os, sys
cfg = json.load(open(sys.argv[1]))
maps = [(os.environ.get("HOST_DATA_DIR"), "/data"),
        (os.environ.get("HOST_PATTERNS_DIR"), "/patterns"),
        (os.environ.get("HOST_WORK_DIR"), "/workspace")]
def slashes(p):  # Windows-friendly: C:\\Users\\x -> C:/Users/x
    return p.replace("\\", "/").rstrip("/")
def key(p):      # drive-letter paths compare case-insensitively
    return p.lower() if len(p) > 1 and p[1] == ":" else p
maps = [(slashes(h), c) for h, c in maps if h]
def tr(v):
    if isinstance(v, str):
        n = slashes(v)
        for h, c in maps:
            if key(n) == key(h) or key(n).startswith(key(h) + "/"):
                return c + n[len(h):]
    return v
for k in ("data_folder", "output_html", "pattern_folder", "powder_folder", "peak_folder"):
    if k in cfg:
        old = cfg[k]; cfg[k] = tr(old)
        if old != cfg[k]: print(f"[docker] {k}: {old} -> {cfg[k]}")
json.dump(cfg, open(sys.argv[2], "w"))
PY
    cfg="$translated"
    out_dir="$(python -c "import json,os,sys;print(os.path.dirname(os.path.abspath(json.load(open(sys.argv[1]))['output_html'])))" "$cfg")"
    mkdir -p "$out_dir"
    # Serve the report dir so the host browser can open it (and auto-refresh).
    python -m http.server 8080 --bind 0.0.0.0 --directory "$out_dir" >/dev/null 2>&1 &
    echo "Report: http://localhost:8080/$(basename "$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['output_html'])" "$cfg")")"
    exec python -m phase_analysis.monitor "$cfg"
    ;;
  shell) exec bash ;;
  *) exec "$mode" "$@" ;;
esac
