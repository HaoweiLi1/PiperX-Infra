/* Play original RGB ranges. Look up telemetry, depth and MuJoCo poses only for the inspected frame. */
(() => {
    const video = $("clip"), slider = $("seek"), dataset = $("dataset"), episode = $("episode"), view = $("view");
    const still = $("depth-still"), depth = $("show-depth"), arm = $("show-arm");
    const modes = [[$("show-rgb"), "rgb"], [depth, "depth"], [arm, "arm"]];
    let clip, start, path, mode, counts;
    const empty = message => {
        $("empty").textContent = message;
        $("empty").hidden = !message;
    };
    const episodeURL = () => "/episodes/" + encodeURIComponent(dataset.value) + "/" + episode.valueAsNumber;

    const panel = $("timeline"), tick = $("tick"), axis = $("axis"), signal = $("signal"), canvas = $("trace");
    let windowKey, ticks = [], anchors = [], selected, cached, depthKey, inspecting;

    function draw() {
        if (!panel.open || !ticks.length || !canvas.clientWidth) return;
        const joint = Number(axis.value), jaw = joint === 6, channel = signal.selectedIndex;
        const series = [];
        if (!channel) {
            const key = jaw ? "gripper_opening_m" : "joint_positions_rad";
            series.push(["Measured", "#2056cb", r => r[key]], ["Sent", "#414b59", r => r.command[key]],
                ["Target", "#a25e08", r => r.command["target_" + key]]);
        } else {
            const key = jaw ? "gripper_force_n" : channel === 1 ? "joint_velocities_rad_s" : "joint_efforts_nm";
            series.push(["Measured", "#2056cb", r => r[key]]);
        }
        const unit = jaw ? ["mm", "", "N"][channel] : ["°", "°/s", "N·m"][channel];
        const scale = jaw ? (channel ? 1 : 1000) : channel === 2 ? 1 : deg;
        const width = canvas.clientWidth, height = canvas.clientHeight;
        canvas.width = width * devicePixelRatio;
        canvas.height = height * devicePixelRatio;
        const ctx = canvas.getContext("2d");
        ctx.scale(devicePixelRatio, devicePixelRatio);
        const elapsed = t => t.command.monotonic_s - clip.origin_s;
        const first = elapsed(ticks[0]), last = elapsed(ticks.at(-1));
        const x = t => 1 + (width - 2) * (elapsed(t) - first) / (last - first || 1);
        const lines = series.map(([name, color, read]) => [name, color, ticks.map(t => {
            const v = read(t), value = jaw ? v : v?.[joint];
            return value == null ? null : value * scale;
        })]);
        const values = lines.flatMap(line => line[2]).filter(Number.isFinite);
        const lo = Math.min(...values), hi = Math.max(...values);
        const y = v => hi === lo ? height / 2 : 22 + (height - 58) * (hi - v) / (hi - lo);
        const index = Number(tick.value), current = ticks[index];
        $("tick-time").textContent = elapsed(current).toFixed(4) + " s · Tick " + current.sequence;
        ctx.fillStyle = "#edf0f4";
        for (const i of anchors) ctx.fillRect(x(ticks[i]), 0, 1, height - 16);
        ctx.fillStyle = "#778195";
        ctx.fillRect(x(current), 0, 1, height - 16);
        $("legend").replaceChildren();
        if (!values.length) $("legend").textContent = "No " + signal.selectedOptions[0].text.toLowerCase()
            + " readings in this interval";
        for (const [name, color, line] of lines) {
            if (!line.some(Number.isFinite)) continue;
            const label = document.createElement("span");
            label.className = name.toLowerCase();
            label.style.color = ctx.strokeStyle = color;
            label.textContent = name + " " + (line[index]?.toFixed(2) ?? "—") + " " + unit;
            $("legend").prepend(label);
            ctx.setLineDash(name === "Target" ? [5, 4] : []);
            ctx.lineWidth = name === "Measured" ? 2.3 : 1.5;
            ctx.beginPath();
            let connected = false;
            line.forEach((v, i) => {
                if (v != null) ctx[connected ? "lineTo" : "moveTo"](x(ticks[i]), y(v));
                connected = v != null;
            });
            ctx.stroke();
            if (line[index] != null) {
                ctx.fillStyle = color;
                ctx.beginPath();
                ctx.arc(x(current), y(line[index]), 3.5, 0, 2 * Math.PI);
                ctx.fill();
            }
        }
        ctx.fillStyle = "#4d5b70";
        ctx.font = "12px monospace";
        ctx.fillText(first.toFixed(3) + " s", 0, height - 2);
        ctx.textAlign = "right";
        ctx.fillText(last.toFixed(3) + " s", width, height - 2);
        if (values.length) {
            ctx.fillText(hi.toFixed(2), width, 11);
            if (lo !== hi) ctx.fillText(lo.toFixed(2), width, height - 16);
        }
    }

    async function align() {
        if (panel.hidden || !panel.open || tab() !== "replay") return;
        const start = Math.floor(Number(slider.value) / clip.fps) * clip.fps;
        const key = path + "/timeline/" + start + "/" + Math.min(clip.frames, start + clip.fps);
        if (windowKey !== key) {
            windowKey = key;
            ticks = [];
            tick.disabled = true;
            try {
                const {groups} = await stationRequest(key);
                if (key !== windowKey) return;
                anchors = groups.map((group, i) => {
                    if (ticks.at(-1)?.sequence === group[0].sequence) ticks.pop();
                    const anchor = ticks.length;
                    for (const row of group) ticks.push({...row, frame: start + i});
                    return anchor;
                });
                tick.max = ticks.length - 1;
                tick.disabled = false;
            } catch (error) {
                if (windowKey === key) {
                    windowKey = null;
                    empty(error.message);
                }
                return;
            }
        }
        if (!ticks.length) return;
        tick.value = selected ? ticks.indexOf(selected) : anchors[Number(slider.value) - start];
        draw();
    }

    panel.ontoggle = align;
    axis.onchange = () => {
        const jaw = axis.value === "6";
        signal.options[1].disabled = jaw;
        if (jaw && signal.selectedIndex === 1) signal.selectedIndex = 0;
        signal.options[2].textContent = jaw ? "Force" : "Torque";
        draw();
    };
    signal.onchange = draw;
    window.addEventListener("resize", draw);
    tick.oninput = () => {
        const row = ticks[Number(tick.value)];
        seek(row.frame, row);
    };
    canvas.onclick = e => {
        if (!ticks.length) return;
        const time = t => t.command.monotonic_s;
        const t = time(ticks[0]) + e.offsetX / canvas.clientWidth * (time(ticks.at(-1)) - time(ticks[0]));
        tick.value = ticks.reduce((a, b, i) => Math.abs(time(b) - t) < Math.abs(time(ticks[a]) - t) ? i : a, 0);
        tick.oninput();
    };

    function showSensors(sample, camera) {
        const r = selected ?? sample.arm, lens = camera.recorded_intrinsics;
        renderReadings($("saved-joints"), r);
        $("saved-jaw").textContent = "Jaw " + number(r.gripper_opening_m, 1000, " mm")
            + " · " + number(r.gripper_force_n, 1, " N");
        $("camera-id").textContent = camera.camera_id || camera.configured_camera_id;
        $("camera-serial").textContent = camera.device_info?.serial_number || camera.configured_serial || "—";
        $("frame-seq").textContent = camera.sequence ?? "—";
        $("sdk-indices").textContent = [camera.color_frame_index, camera.depth_frame_index]
            .map(x => x ?? "—").join(" / ");
        $("frame-skew").textContent = number(camera.depth_stamp_us - camera.color_stamp_us, 0.001, " ms");
        $("extrinsic-frame").textContent = camera.calibration?.extrinsics.parent_frame || "Not calibrated";
        const lines = [];
        if (lens) lines.push("RGB intrinsics · px", "fx, fy   " + [lens.fx, lens.fy].map(x => x.toFixed(2)).join("  "),
            "cx, cy   " + [lens.cx, lens.cy].map(x => x.toFixed(2)).join("  "));
        if (camera.distortion) lines.push("Distortion", camera.distortion.map(x => x.toPrecision(5)).join("  "));
        if (camera.registered_depth) {
            const d = camera.registered_depth.intrinsics;
            lines.push("Aligned depth · px", "fx, fy   " + [d.fx, d.fy].map(x => x.toFixed(2)).join("  "),
                "cx, cy   " + [d.cx, d.cy].map(x => x.toFixed(2)).join("  "));
        }
        if (camera.T_reference_upright) lines.push("Camera to " + camera.calibration.extrinsics.parent_frame + " · m",
            ...camera.T_reference_upright.map(row => row.map(x => x.toFixed(4).padStart(7)).join(" ")));
        $("recorded-optics").textContent = lines.join("\n");
        $("recorded-camera").hidden = $("recorded-arm").hidden = false;
    }

    function position(i, row) {
        selected = row;
        slider.value = i;
        align();
        $("time").textContent = (Number(slider.value) + 1) + " / " + clip.frames;
        $("previous").disabled = slider.value === "0";
        $("next").disabled = slider.value === slider.max;
    }
    function follow() {
        if (video.paused) return;
        const index = Math.floor((video.currentTime - start) * clip.fps);
        if (index >= clip.frames) return video.pause();
        if (index !== Number(slider.value) || selected) position(index);
        requestAnimationFrame(follow);
    }
    video.onplay = () => {
        $("play").textContent = "Pause";
        $("recorded-arm").hidden = $("recorded-camera").hidden = true;
        follow();
    };
    video.onpause = () => {
        $("play").textContent = "Play";
        if (tab() === "replay" && video.readyState) seek(slider.value, selected);
    };
    video.onerror = () => empty("Cannot play this video. Check browser AV1 support.");

    async function inspect() {
        // While the reader is busy, keep only the newest seek.
        if (inspecting) return;
        inspecting = true;
        const url = path, index = slider.value, camera = view.value, kind = mode;
        const current = () => path === url && slider.value === index && camera === view.value && kind === mode
            && video.paused && tab() === "replay";
        try {
            if (clip.sensors) {
                const key = url + "/sensors/" + index;
                if (cached?.key !== key) cached = {key, sample: (await stationRequest(key)).sample};
                const {sample} = cached;
                if (!current()) return;
                showSensors(sample, sample.cameras[camera]);
                if (kind === "arm") {
                    showPose(selected ?? sample.arm, sample.pose_calibration.applied_offsets_rad, sample.tcp_offset);
                    $("replay-status").textContent = "Drag to orbit, scroll to zoom or double-click to reset.";
                }
            }
            if (kind !== "depth") return;
            const key = url + "/depth/" + camera + "/" + index;
            if (depthKey === key && !still.hidden) return;
            const image = await frame(key);
            if (!current()) return;
            depthKey = key;
            display(still, image.blob);
            $("replay-status").textContent = "Depth · 0 – " + Math.round(image.meta.far_mm)
                + " mm · black is invalid";
        } catch (error) {
            if (current()) empty(error.message);
        } finally {
            inspecting = false;
            if (!current() && video.paused && tab() === "replay" && video.readyState) inspect();
        }
    }
    function seek(index, row) {
        empty("");
        const playing = !video.paused;
        video.pause();
        position(index, row);
        video.currentTime = start + (Number(slider.value) + 0.5) / clip.fps;
        if (!playing) inspect();
    }
    slider.oninput = () => seek(slider.value);
    $("previous").onclick = () => seek(Number(slider.value) - 1);
    $("next").onclick = () => seek(Number(slider.value) + 1);
    $("play").onclick = () => {
        if (!video.paused) return video.pause();
        if (slider.value === slider.max) seek(0);
        video.play().catch(error => empty(error.message));
    };
    function displayMode(next) {
        if (mode === "arm") showPose(null);
        mode = next;
        video.hidden = mode !== "rgb";
        still.hidden = true;
        $("play").disabled = video.hidden;
        for (const [button, kind] of modes) {
            button.disabled = kind === mode;
            button.setAttribute("aria-pressed", kind === mode);
        }
        $("replay-status").textContent = "";
        empty("");
    }
    for (const [button, kind] of modes) {
        button.onclick = () => {
            displayMode(kind);
            seek(slider.value, selected);
        };
    }
    view.onchange = () => {
        const source = clip.videos[view.value];
        start = source.start_s;
        displayMode("rgb");
        depth.hidden = !clip.depth_views.includes(view.value);
        arm.hidden = !clip.sensors;
        $("recorded-arm").hidden = $("recorded-camera").hidden = true;
        slider.disabled = false;
        $("play").textContent = "Play";
        video.onloadedmetadata = () => seek(slider.value, selected);
        video.src = source.url + "#t=" + start + "," + (start + clip.frames / clip.fps);
    };
    episode.onchange = async () => {
        video.pause();
        if (!episode.checkValidity() || !episode.value) return;
        const url = episodeURL();
        try {
            const result = await stationRequest(url);
            if (url !== episodeURL()) return;
            selected = cached = windowKey = null;
            ticks = [];
            panel.hidden = result.origin_s == null;
            clip = result;
            path = url;
            $("replay-title").textContent = clip.task;
            const robot = {piper_x_simulated: "Simulation", piper_x: "PiPER-X"}[clip.robot_type] ?? clip.robot_type;
            $("clip-info").textContent = [robot, clip.fps + " fps", (clip.frames / clip.fps).toFixed(2) + " s"]
                .filter(Boolean).join(" · ");
            slider.max = clip.frames - 1;
            slider.value = 0;
            const previous = view.value;
            view.replaceChildren(...Object.keys(clip.videos).map(name => new Option(name, name)));
            if (clip.videos[previous]) view.value = previous;
            view.onchange();
        } catch (error) {
            empty(error.message);
        }
    };
    dataset.onchange = () => {
        episode.value = episode.max = counts[dataset.value] - 1;
        return episode.onchange();
    };
    async function refresh() {
        try {
            counts = (await stationRequest("/episodes")).datasets;
            const names = Object.keys(counts).filter(name => counts[name]);
            const wanted = $("recording-dataset").value.trim() || dataset.value;
            dataset.replaceChildren(...names.map(name => new Option(name + " · " + counts[name], name)));
            if (names.includes(wanted)) dataset.value = wanted;
            if (names.length) await dataset.onchange();
            else empty("No saved episodes");
        } catch (error) {
            empty(error.message);
        }
    }
    $("refresh").onclick = refresh;
    document.addEventListener("viewchange", () => tab() === "replay" ? refresh() : video.pause());
    document.addEventListener("visibilitychange", () => { if (document.hidden) video.pause(); });
})();
