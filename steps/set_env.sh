#!/usr/bin/env bash

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "Source this script instead: source ./set_env.sh" >&2
    exit 1
fi

_env_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$_env_dir/.venv/Scripts/activate" ]]; then
    source "$_env_dir/.venv/Scripts/activate"
elif [[ -f "$_env_dir/.venv/bin/activate" ]]; then
    source "$_env_dir/.venv/bin/activate"
else
    echo "Virtual environment not found in $_env_dir/.venv. Run make setup first." >&2
    unset _env_dir
    return 1
fi
unset _env_dir
