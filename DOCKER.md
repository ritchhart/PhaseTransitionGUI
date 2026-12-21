# Running PhaseTransitionGUI with Docker (Windows / Mac / Linux)

Everything (Python, GSAS-II, the Fortran compiler) lives inside the Docker
image. You only need Docker Desktop and a web browser. Nothing else to install.

## One-time setup

1. **Install Docker Desktop** from docker.com. On Windows, keep the default
   "Use WSL 2" option. Restart if asked, then start Docker Desktop and wait
   until it says *Engine running*.
2. **Get the project folder.** Either `git clone` it or download the ZIP from
   GitHub and unzip it. Open a terminal **in that folder** (the one that
   contains `docker-compose.yml`): in File Explorer, click the address bar,
   type `powershell`, press Enter.
3. **Create your settings file.** Copy `.env.example` to `.env`:
   ```
   copy .env.example .env
   ```
   Open `.env` in Notepad and set the three folders. On Windows use forward
   slashes:
   ```
   DATA_DIR=C:/Users/yourname/Documents/MyRun/xye
   PATTERNS_DIR=C:/Users/yourname/Documents/KnownPatterns
   WORK_DIR=C:/Users/yourname/Documents/PhaseResults
   ```
   | Setting | What goes there |
   |---|---|
   | `DATA_DIR` | your raw `.xy` / `.xye` files (read-only) |
   | `PATTERNS_DIR` | the folder holding `powder_cache` and `peak_cache` |
   | `WORK_DIR` | any folder you like; results, the instrument file and monitor reports are saved here |
   These folders must already exist. If Docker complains a path is "not
   shared", add it under Docker Desktop → Settings → Resources → File sharing.
4. **Download the image** (a few hundred MB, one time):
   ```
   docker compose pull
   ```
   No source build or compiler needed; the image is prebuilt for Intel/AMD
   and ARM machines. (To build it yourself instead: `docker compose build`.)

## Using the GUI

```
docker compose up gui
```

Open **http://localhost:6080/vnc.html?autoconnect=1&resize=scale** in your
browser. The app window appears inside the tab. Stop with Ctrl+C in the
terminal.

Inside the app, folder pickers show the *container's* folders, not your PC's:
choose **/data** for data, **/patterns** for patterns, **/workspace** for
anything you want saved (results are written to `WORK_DIR` automatically).

## Using the live monitor

1. Copy `monitor_config.example.json` to `monitor_config.json` **inside your
   `WORK_DIR` folder**.
2. Edit it with normal Windows paths. Use forward slashes (or `\\` doubled) and
   keep the paths inside the three folders from `.env`:
   ```json
   {
     "data_folder": "C:/Users/yourname/Documents/MyRun/xye",
     "pattern_folder": "C:/Users/yourname/Documents/KnownPatterns",
     "output_html": "C:/Users/yourname/Documents/PhaseResults/monitor_output/live_report.html"
   }
   ```
   The container translates these to its internal paths automatically.
3. Start it:
   ```
   docker compose up monitor
   ```
4. Open **http://localhost:8080/live_report.html**. It refreshes itself.

## Docker Desktop tips

- Use `docker compose up -d gui` (the `-d` runs it in the background). The
  project then appears under **Containers** in Docker Desktop, where you can
  start/stop it with a button and click the port link (6080 / 8080) to open
  the browser. Docker Desktop's own "Run" button on the bare image does
  **not** publish ports, so use compose.
- Edited `.env`? Run `docker compose up` again; no rebuild needed. New version
  published? Run `docker compose pull`. Changed the code locally? Run
  `docker compose build`.
- Both GUI and monitor use different ports, so they can run together.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "localhost refused to connect" | Container not running, or started without compose (no published ports) |
| "mounts denied / path not shared" | Folder doesn't exist or isn't in Docker's File sharing list |
| `data_folder does not exist` | Config path isn't inside `DATA_DIR`, so it isn't mounted |
| Monitor says "no matching files yet" | Folder holds no `.xy` / `.xye`, or the files fail to load; check the log |

## Maintainers: publishing a new image

`.github/workflows/docker-publish.yml` builds amd64 + arm64 natively and
pushes `ghcr.io/ritchhart/phasetransitiongui` on every push to `main` (tagged
`latest` and the commit SHA) and on `v*` tags. Run it manually from the
repo's *Actions* tab → *Publish Docker image* → *Run workflow*.

One-time: after the first run, open the package on GitHub (profile →
Packages → phasetransitiongui → Package settings) and set visibility to
**Public**, otherwise users must `docker login ghcr.io` to pull. GSAS-II is
pinned in `requirements-gsas.txt`; bump it deliberately.
