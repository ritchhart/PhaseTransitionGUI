# PhaseTransitionGUI — quick start (Windows / Mac / Linux)

You need: **Docker Desktop** (docker.com; on Windows keep "Use WSL 2") and a
web browser. Start Docker Desktop and wait for *Engine running*.

## 1. Put your files in place
This folder already contains three folders. Drop your files in:

| Folder | Put here |
|---|---|
| `data` | your `.xy` / `.xye` data files (or a subfolder of them) |
| `patterns` | your `powder_cache` and `peak_cache` folders |
| `workspace` | nothing — results and monitor reports appear here |

To use folders elsewhere on your PC, **edit the file `.env`** in this folder
(instructions are inside it). If `.env` is hidden in File Explorer, turn on
View → Show → Hidden items, or open it from PowerShell with `notepad .env`.

## 2. Open a terminal in this folder
In File Explorer, click the address bar, type `powershell`, press Enter.

## 3. First time only: download the program
```
docker compose pull
```

## 4a. The GUI
```
docker compose up gui
```
Open **http://localhost:6080/vnc.html?autoconnect=1&resize=scale** in your
browser. In the app's folder pickers choose **/data**, **/patterns** or
**/workspace** (these are this folder's three folders, as the program sees
them). Stop with Ctrl+C.

## 4b. The live monitor
**Edit the file `workspace/monitor_config.json`.** If your data is in a
subfolder of `data`, change `"data_folder"` to e.g. `"/data/run1/xye"`.
Then:
```
docker compose up monitor
```
Open **http://localhost:8080/live_report.html** — it refreshes by itself.

## Tips
- Run in the background with `docker compose up -d gui`; the project then
  shows in Docker Desktop → Containers with start/stop buttons and clickable
  port links. (Don't use Docker Desktop's Run button on the bare image — it
  doesn't open the ports.)
- New version released? Run `docker compose pull` again.
- Changed `.env`? Just run `docker compose up` again.

## Troubleshooting
| Symptom | Fix |
|---|---|
| "localhost refused to connect" | Container isn't running, or wasn't started with `docker compose up` |
| "mounts denied / not shared" | A folder in `.env` doesn't exist or isn't allowed: Docker Desktop → Settings → Resources → File sharing |
| `data_folder does not exist` | Path in `monitor_config.json` isn't under `/data` (or your `DATA_DIR`) |
| Monitor: "no matching files yet" | No `.xy`/`.xye` files found, or they fail to load — check the log |
