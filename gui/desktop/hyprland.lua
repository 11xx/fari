-- The panel casts a soft shadow below the blur threshold.
hl.layer_rule({
    match = { namespace = "fari-ui" },
    blur = true,
    ignore_alpha = 0.3,
})

hl.on("hyprland.start", function()
    hl.exec_cmd("systemctl --user import-environment WAYLAND_DISPLAY HYPRLAND_INSTANCE_SIGNATURE && systemctl --user start fari-ui.service")
    hl.exec_cmd("fari start --synth-only")
end)
