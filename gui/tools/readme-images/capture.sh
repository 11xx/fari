# capture.sh: runs inside the nested Hyprland, in the work directory run.sh prepared.
set -u
export FARI_DAEMON_ENABLED=0 FARI_BIN="$HOME/fari" FARI_FONTS_DIR="$PWD/fonts"
cat >"$FARI_BIN" <<'STUB'
#!/bin/sh
[ "$1" = readings ] && echo '{"schema":"fari.result/1","ok":true,"result":[]}'
exit 0
STUB
chmod +x "$FARI_BIN"

hyprctl output create headless SHOT
hyprctl plugin load "$PWD/glass.so"
sleep .5
# Loading a plugin reloads the configuration, so the output takes its mode afterwards.
for _ in 1 2 3 4 5; do
    hyprctl eval 'hl.monitor({ output = "SHOT", mode = "2560x1440@60", position = "1280x0", scale = "2" })'
    sleep .5
    hyprctl monitors | grep -q "scale: 2" && break
done
hyprctl dispatch 'hl.dsp.cursor.move({ x = 100, y = 100 })'

send() {
    python3 -I -c 'import socket, sys
s = socket.socket(socket.AF_UNIX); s.connect(sys.argv[1]); s.sendall(sys.argv[2].encode() + b"\n"); s.recv(4096)' "$1" "$2"
}
for theme in dark light; do
    look=(--overlay --output SHOT --skin liquid --theme "$theme" --audio-device null)
    swaybg -o SHOT -i "$PWD/wall-$theme.png" -m fill 2>/dev/null &
    sleep .5
    sock="$XDG_RUNTIME_DIR/shot-$theme.sock"
    ./fari-ui --mode open --no-resident --catalog-json catalog.json "${look[@]}" --control-socket "$sock" &
    sleep 1
    send "$sock" '{"verb":"set_text","text":"The harbour was still as the morning ferry cleared the breakwater."}'
    sleep .8
    grim -o SHOT "compose-$theme.png"
    pkill fari-ui
    sleep .4
    ./fari-ui --mode playback "${look[@]}" --control-socket "$sock.pill" <fixture.faripcm &
    sleep 2.4
    grim -o SHOT "pill-$theme.png"
    pkill fari-ui
    pkill swaybg
    sleep .4
done
