#!/bin/sh
# Run by Ultimate from each new worktree, including the lander's checkout.
set -eu
: "${ULTIMATE_SOURCE:?Ultimate must supply the source checkout}"

# Cargo's registry/cache is already per-user. Keep target/ private to each tree.
# Cargo.lock is currently ignored; preserve the source checkout's resolution.
if [ ! -e Cargo.lock ] && [ -f "$ULTIMATE_SOURCE/Cargo.lock" ]; then
    cp "$ULTIMATE_SOURCE/Cargo.lock" Cargo.lock
fi
if [ -f Cargo.lock ]; then
    cargo fetch --locked
else
    cargo fetch
fi

# Resolve the source's model link, never scan caches or copy checkpoint data.
model=models/deepseek-4.1-flash-1017
if [ -L "$model" ] && [ -d "$model" ]; then
    : # Preserve an existing, valid worktree-local checkpoint link.
elif [ -e "$model" ] || [ -L "$model" ]; then
    echo "Worktree model entry is invalid; refusing to overwrite $model" >&2
    exit 1
else
    if [ ! -L "$ULTIMATE_SOURCE/$model" ] || [ ! -d "$ULTIMATE_SOURCE/$model" ]; then
        echo "Source checkout needs a valid checkpoint symlink at $model" >&2
        exit 1
    fi
    target=$(realpath -e "$ULTIMATE_SOURCE/$model")
    mkdir -p models
    ln -s "$target" "$model"
fi

echo 'Worktree ready: Cargo dependencies fetched; checkpoint linked (not loaded).'
