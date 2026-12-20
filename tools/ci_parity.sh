#!/usr/bin/env bash
# One command for a CI-equivalent local run. Run it before every tag:
#
#     bash tools/ci_parity.sh v0.8     # tag check, then the quick suite
#     bash tools/ci_parity.sh          # the quick suite only
#     bash tools/ci_parity.sh --fresh-venv v0.8   # the same on what CI would install today
#
# By default it runs on .venv, after checking .venv against every `==` pin in the
# requirement files (tools/check_venv_pins.py). --fresh-venv runs on a throwaway
# venv built from requirements*.txt instead (tools/ci_fresh_venv.py, cached per
# requirements hash and day, needs network) and reports where it differs from .venv.
#
# Hides what CI's runner does not have: the Workshop corpus (under $HOME), the
# AoE2:DE install (AOE2DE_INSTALL_PATH, or config.yaml under XDG_CONFIG_HOME)
# and examples/ (an empty --scenario-dir). QT_QPA_PLATFORM is cleared so the
# test bootstrap picks offscreen, as it does on CI. QT_FONT_DPI needs nothing
# here: testkit/qt_window.ensure_qapp() hard-sets it.
#
# This mirrors the Linux leg only (the macOS and Windows legs have no local
# equivalent), and matches .github/actions/quick-suite only until that action
# changes, so it does not replace a real CI run on a release branch before tagging.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [ ! -x ".venv/bin/python3" ]; then
    echo "No .venv/bin/python3 found -- see LAUNCH_DEscape_LinuxMac.sh or README.md to set one up." >&2
    exit 1
fi
usage() {
    echo "usage: tools/ci_parity.sh [--fresh-venv] [tag]" >&2
    exit 1
}
fresh=0
tag=""
for arg in "$@"; do
    case "$arg" in
        --fresh-venv) fresh=1 ;;
        -*) usage ;;
        "") usage ;;
        *) [ -z "$tag" ] || usage; tag="$arg" ;;
    esac
done

# Same order as build-leg.yml: the cheap tag check fails fast, before the suite.
if [ -n "$tag" ]; then
    .venv/bin/python3 tools/check_release_tag.py "$tag" || exit 1
else
    echo "ci_parity: no tag given, skipping check_release_tag.py"
fi

fix="cd \"$PWD\" && .venv/bin/python3 -m pip install -r requirements.txt -r requirements-dev.txt"
.venv/bin/python3 tools/check_venv_pins.py
pins=$?
if [ "$pins" -eq 2 ]; then
    echo "ci_parity: tools/check_venv_pins.py failed (above)" >&2
    exit 1
fi
if [ "$fresh" -eq 0 ]; then
    py=.venv/bin/python3
    if [ "$pins" -ne 0 ]; then
        echo "ci_parity: .venv does not match the pins; run:" >&2
        echo "    $fix" >&2
        exit 1
    fi
else
    # A warning only: the lint test still runs .venv's ruff in this mode.
    [ "$pins" -eq 0 ] || echo "ci_parity: warning: .venv does not match the pins ($fix)" >&2
    py="$(.venv/bin/python3 tools/ci_fresh_venv.py)" || exit 1
fi

# Same as build-leg.yml: the kernel is built first and the suite requires it. A fresh
# venv shares .venv's .so and ruff (same Python), so only its Python packages vary.
"$py" tools/build_native.py || exit 1

sandbox="$(mktemp -d "${TMPDIR:-/tmp}/descape-ci-parity.XXXXXX")"
trap 'rm -rf "$sandbox"' EXIT
mkdir -p "$sandbox/home" "$sandbox/config" "$sandbox/scenarios"

HOME="$sandbox/home" XDG_CONFIG_HOME="$sandbox/config" DESCAPE_REQUIRE_NATIVE=1 \
    env -u AOE2DE_INSTALL_PATH -u DESCAPE_COMPOSITE -u QT_QPA_PLATFORM \
    "$py" -m pytest -n auto --maxprocesses 16 --dist loadgroup "--scenario-dir=$sandbox/scenarios"
status=$?
if [ "$status" -eq 0 ]; then
    echo "ci_parity: clean"
else
    echo "ci_parity: quick suite failed (exit $status)" >&2
fi
exit "$status"
