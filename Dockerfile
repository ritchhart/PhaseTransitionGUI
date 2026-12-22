# syntax=docker/dockerfile:1
# Portable PhaseTransitionGUI: tkinter GUI served to a browser (noVNC),
# live monitor served over HTTP, GSAS-II compiled from source on Linux.
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1

# Build toolchain (gfortran for GSAS-II f2py modules) + display stack
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gfortran git pkg-config ninja-build \
        python3-tk tk \
        xvfb x11vnc novnc websockify fluxbox xterm fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# GSAS-II first (slowest layer, changes rarely). numpy<2 matches the
# combination known to work in the Mac venv (numpy 1.26.4).
COPY requirements.txt requirements-gsas.txt ./
RUN pip install "numpy==1.26.4" "scipy" "matplotlib" "mip==1.17.6" "six" \
 && pip install -r requirements-gsas.txt

# GSAS-II runtime deps its pip metadata doesn't pull in (pybaselines is
# required by autoBkgCalc; without it every file silently fails preprocessing)
RUN pip install pybaselines h5py hdf5plugin imageio pandas pyyaml requests

# Fail the build (not the user's first run) if the compiled modules are broken
RUN python -c "from GSASII import GSASIIscriptable, GSASIIpwd; \
import GSASII.pypowder, GSASII.pyspg, pybaselines.whittaker; print('GSAS-II OK')"

COPY phase_analysis ./phase_analysis
COPY step_detect.py ./
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

# PTG_PATTERN_DIR: where the GUI looks for / writes powder_cache + peak_cache
ENV PYTHONPATH=/app MPLBACKEND=TkAgg DISPLAY=:99 PTG_PATTERN_DIR=/patterns
# Host folders get mounted here (see docker-compose.yml)
RUN mkdir -p /data /patterns /workspace
WORKDIR /workspace
EXPOSE 6080 8080
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["gui"]
