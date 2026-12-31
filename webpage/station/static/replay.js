/* Play original RGB ranges. Look up telemetry, depth and MuJoCo poses only for the inspected frame. */
(() => {
    const video = $("clip"), slider = $("seek"), dataset = $("dataset"), episode = $("episode"), view = $("view");
    const still = $("depth-still"), depth = $("show-depth"), arm = $("show-arm");
    let clip, start, path, mode, counts;
    const empty = message => {
        $("empty").textContent = message;
        $("empty").hidden = !message;
    };
    const episodeURL = () => "/episodes/" + encodeURIComponent(dataset.value) + "/" + episode.valueAsNumber;

    function showSensors(sample, camera) {
        const r = sample.arm, lens = camera.recorded_intrinsics;
        renderReadings($("saved-joints"), r);
        $("saved-jaw").textContent = "Jaw " + number(r.gripper_opening_m, 1000, " mm")
            + " · " + number(r.gripper_force_n, 1, " N");
        $("camera-id").textContent = camera.camera_id || camera.configured_camera_id;
        $("camera-serial").textContent = camera.device_info?.serial_number || camera.configured_serial || "—";
        $("frame-seq").textContent = camera.sequence ?? "—";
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

    function position(i) {
        slider.value = i;
        $("time").textContent = (Number(slider.value) + 1) + " / " + clip.frames;
        $("previous").disabled = slider.value === "0";
        $("next").disabled = slider.value === slider.max;
    }
    function follow() {
        if (video.paused) return;
        const index = Math.floor((video.currentTime - start) * clip.fps);
        if (index >= clip.frames) return video.pause();
        position(index);
        requestAnimationFrame(follow);
    }
    video.onplay = () => {
        $("play").textContent = "Pause";
        $("recorded-arm").hidden = $("recorded-camera").hidden = true;
        follow();
    };
    video.onpause = () => {
        $("play").textContent = "Play";
        if (video.currentTime >= start + clip.frames / clip.fps) seek(clip.frames - 1);
        else inspect();
    };
    video.onerror = () => empty("Cannot play this video. Check browser AV1 support.");

    async function inspect() {
        const url = path, index = slider.value, camera = view.value, kind = mode;
        const current = () => path === url && slider.value === index && camera === view.value && kind === mode
            && video.paused && tab() === "replay";
        try {
            if (clip.sensors) {
                const {sample} = await stationRequest(url + "/sensors/" + index);
                if (!current()) return;
                showSensors(sample, sample.cameras[camera]);
                if (kind === "arm") {
                    showPose(sample.arm, sample.pose_calibration.applied_offsets_rad, sample.tcp_offset);
                    $("replay-status").textContent = "MuJoCo · recorded joint angles · Double-click to reset";
                }
            }
            if (kind !== "depth") return;
            const image = await frame(url + "/depth/" + camera + "/" + index);
            if (!current()) return;
            display(still, image.blob);
            $("replay-status").textContent = "Depth · 0 – " + Math.round(image.meta.far_mm)
                + " mm · black is invalid";
        } catch (error) {
            if (current()) empty(error.message);
        }
    }
    function seek(index) {
        const playing = !video.paused;
        video.pause();
        position(index);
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
        depth.textContent = mode === "depth" ? "Return to RGB" : "Inspect depth";
        arm.textContent = mode === "arm" ? "Return to RGB" : "Inspect in MuJoCo";
        $("replay-status").textContent = "";
        empty("");
    }
    for (const [button, kind] of [[depth, "depth"], [arm, "arm"]]) {
        button.onclick = () => {
            displayMode(mode === kind ? "rgb" : kind);
            seek(slider.value);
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
        const index = Number(slider.value);
        video.onloadedmetadata = () => seek(index);
        video.src = source.url + "#t=" + start + "," + (start + clip.frames / clip.fps);
    };
    episode.onchange = async () => {
        video.pause();
        if (!episode.checkValidity() || !episode.value) return;
        const url = episodeURL();
        try {
            const result = await stationRequest(url);
            if (url !== episodeURL()) return;
            clip = result;
            path = url;
            $("replay-title").textContent = clip.task;
            $("clip-info").textContent = [clip.robot_type, clip.fps + " Hz", (clip.frames / clip.fps).toFixed(2) + " s"]
                .filter(Boolean).join(" · ");
            slider.max = clip.frames - 1;
            slider.value = 0;
            view.replaceChildren(...Object.keys(clip.videos).map(name => new Option(name, name)));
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
