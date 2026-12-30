#!/bin/sh
# Start a GUI of fluctana : run_gui.sh <file in guis/> [arguments], used by the commands of this folder
#   FLUCTANA_PYTHON : another python (default : the system python 3.8 of nKSTAR, else python3)
#   FLUCTANA_DATA   : another data folder (see datapath.py)

root=$(dirname "$(dirname "$(readlink -f "$0")")")
gui=$1
shift

if [ -z "$DISPLAY" ] && [ "$(uname)" = Linux ]; then
    echo "No display : connect with X11 forwarding (ssh -X or ssh -Y) or use a remote desktop (VNC)" >&2
    exit 1
fi

if [ -z "$FLUCTANA_PYTHON" ]; then
    if [ -x /usr/bin/python38 ]; then
        # only the packages of the system, not those of the user
        FLUCTANA_PYTHON=/usr/bin/python38
        unset PYTHONPATH PYTHONHOME
        export PYTHONNOUSERSITE=1
    else
        FLUCTANA_PYTHON=python3
    fi
fi

exec "$FLUCTANA_PYTHON" "$root/guis/$gui" "$@"
