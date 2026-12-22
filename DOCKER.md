# Docker notes

**End users:** use the `run/` folder; see `run/README.md`. It holds a
ready-to-edit `.env`, `docker-compose.yml` (pulls the prebuilt image) and
`workspace/monitor_config.json`. Each tagged release attaches it as
`PhaseTransitionGUI-run.zip`.

## Building from source (developers)
From the repo root (uses the root `docker-compose.yml`, which has `build: .`):
```
docker compose build
DATA_DIR=... PATTERNS_DIR=... WORK_DIR=... docker compose up gui
```
Host paths in a monitor config are translated to the container mounts
(`/data`, `/patterns`, `/workspace`) by `docker/entrypoint.sh`, including
Windows-style paths.

## Publishing a new image
`.github/workflows/docker-publish.yml` builds amd64 + arm64 natively and
pushes `ghcr.io/ritchhart/phasetransitiongui` on every push to `main` (tags
`latest` and the commit SHA) and on `v*` tags; it can also be run manually
from the Actions tab. After the first run, set the package to **Public**
(profile -> Packages -> phasetransitiongui -> Package settings), otherwise
users need `docker login ghcr.io`. GSAS-II is pinned in
`requirements-gsas.txt`; bump it deliberately.

`.github/workflows/release-bundle.yml` zips `run/` and attaches it to a
GitHub Release when you push a `v*` tag.
