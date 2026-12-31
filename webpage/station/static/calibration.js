/* Manual hand–eye poses or a stationary touch board. Verification reads a new sample without refitting. */
(() => {
    const camera = $("calibration-camera"), method = $("method");
    const canvas = $("calibration-canvas"), ctx = canvas.getContext("2d");
    let session, busy = false, anchor;
    function paint({image, meta}) {
        canvas.width = image.width;
        canvas.height = image.height;
        let scale = 1, left = 0, top = 0;
        if (anchor) {
            // The printed board occupies only a small part of a fixed view. Keep all six marks in the crop.
            const xs = meta.corners.map(p => p[0]), ys = meta.corners.map(p => p[1]);
            const width = Math.max(...xs) - Math.min(...xs), height = Math.max(...ys) - Math.min(...ys);
            scale = Math.min(canvas.width / (3 * width), canvas.height / (3 * height));
            left = canvas.width / 2 - (Math.min(...xs) + width / 2) * scale;
            top = canvas.height / 2 - (Math.min(...ys) + height / 2) * scale;
        }
        ctx.drawImage(image, left, top, image.width * scale, image.height * scale);
        if (anchor) anchor.corner = session.next_corner_id;
        const unit = canvas.width / (anchor ? 640 : 1024);
        ctx.font = `600 ${18 * unit}px system-ui`;
        ctx.lineJoin = "round";
        meta.ids?.forEach((id, i) => {
            const x = left + meta.corners[i][0] * scale, y = top + meta.corners[i][1] * scale;
            const current = id === session.next_corner_id;
            const color = current ? "#d54b00" : "#2056cb";
            const offset = (current ? 13 : 7) * unit;
            // Keep the actual intersection visible under the probe.
            ctx.beginPath();
            ctx.arc(x, y, (current ? 10 : 4) * unit, 0, 2 * Math.PI);
            ctx.lineWidth = 5 * unit;
            ctx.strokeStyle = "white";
            ctx.stroke();
            ctx.strokeText(id, x + offset, y - offset);
            ctx.lineWidth = 3 * unit;
            ctx.strokeStyle = ctx.fillStyle = color;
            ctx.stroke();
            ctx.fillText(id, x + offset, y - offset);
        });
        $("calibration-frame-status").textContent = anchor ? "Reference image · keep the board fixed"
            : meta.reason || (meta.ids ? meta.ids.length + " corners detected" : "Live preview");
    }

    const score = (result, error) => (result.validation_passed ? "Within" : "Outside") + " reference · "
        + (error * 1000).toFixed(2) + " mm / " + (result.reference_point_error_m * 1000).toFixed(1) + " mm";

    function show(state) {
        session = state;
        const active = state.active;
        if (!camera.options.length) for (const id of state.cameras) camera.add(new Option(id, id));
        if (active) {
            camera.value = state.camera_id;
            method.value = state.method;
            if (state.tip_offset_mm != null) $("offset").value = state.tip_offset_mm;
        }
        const fixed = state.fixed_cameras.includes(camera.value);
        method.options[1].disabled = !fixed;
        if (!fixed) method.value = "hand-eye";
        const touch = method.value === "touch-board";
        $("tip").hidden = !touch;
        camera.disabled = method.disabled = $("offset").disabled = active || busy;
        $("calibration-title").textContent = camera.value;
        $("calibration-start").hidden = active;
        $("calibration-controls").hidden = !active;
        $("calibration-guide").textContent = touch
            ? "Lay the board flat. Measure the probe extension along tool Z. Leave every corner visible at start."
            : fixed ? "Attach the A4 ChArUco board to the gripper." : "Keep the A4 ChArUco board still on the table.";
        const applied = state.calibration_methods[camera.value];
        $("verify").hidden = active || !applied;
        const check = state.verification;
        const boardOnly = applied === "touch-board";
        $("calibration-verify").textContent = boardOnly ? "Check board position" : "Verify applied calibration";
        $("check").textContent = check?.camera_id === camera.value
            ? (boardOnly ? "Board repeatability · " : "") + score(check, check.point_max_m)
            : boardOnly ? "Clear the original board without moving it."
            : "Choose a fresh pose with the original board attachment.";
        const count = state.samples?.length || 0;
        const total = active ? state.required.training + state.required.holdout : 0;
        $("calibration-status").textContent = active ? count + " / " + total : applied ? "Applied" : "Ready";
        const working = busy || state.busy;
        $("calibration-start").disabled = $("calibration-end").disabled = $("calibration-verify").disabled = working;
        if (!active) {
            anchor?.image.close();
            anchor = null;
            return;
        }
        $("poses").max = total;
        $("poses").value = count;
        $("calibration-capture").textContent = touch ? "Record point" : "Record pose";
        $("calibration-capture").disabled = working || count === total;
        $("calibration-undo").disabled = working || !count;
        $("calibration-solve").disabled = working || count < total;
        $("calibration-apply").disabled = working || !state.result;
        const stage = count < state.required.training ? "Fit" : "Check";
        const result = state.result;
        $("calibration-next").textContent = working ? "Working…"
            : result ? score(result, result.heldout_max_error_m) + (touch
                ? " · Board repeat " + (result.repeat_error_m * 1000).toFixed(2) + " mm"
                    + " · Pose error gap " + result.pose_margin_px.toFixed(2) + " px (near zero is ambiguous)"
                : "")
            : count === total ? (touch ? "Clear the board and solve." : "All poses recorded. Solve to check the fit.")
            : stage + (touch ? (stage === "Check" ? " · Change wrist angle" : "") + " · Touch corner " + state.next_corner_id + " and settle."
                : " · Turn the gripper, keep the board visible and settle.");
        $("calibration-next").className = result ? (result.validation_passed ? "calibration-passed" : "calibration-failed") : "";
        if (anchor && anchor.corner !== state.next_corner_id) paint(anchor);
    }
    method.onchange = camera.onchange = () => show(session);

    async function update(action) {
        const data = action ? {action, camera: camera.value} : null;
        if (action === "start") {
            data.method = method.value;
            if (method.value === "touch-board") data.tip_offset_mm = $("offset").valueAsNumber;
        }
        if (action) {
            busy = true;
            show(session);
        }
        try {
            const reply = await stationRequest("/calibration", data);
            if (!busy || action) session = reply.calibration;
            if (action) $("calibration-error").textContent = "";
        } catch (error) {
            $("calibration-error").textContent = error.message;
        } finally {
            if (action) busy = false;
            if (session) show(session);
        }
    }
    for (const action of ["start", "capture", "undo", "solve", "apply", "end", "verify"])
        $("calibration-" + action).onclick = () => update(action);
    watch(() => update(), 1000, () => tab() === "calibration" && !busy);
    watch(async () => {
        const active = session.active, id = camera.value;
        try {
            const {blob, meta} = await frame(active ? "/calibration/frame" : "/camera/" + id + "/frame?full");
            const image = await createImageBitmap(blob);
            if (active === session.active && id === camera.value) {
                if (active && session.method === "touch-board") anchor = {image, meta};
                paint({image, meta});
            }
            if (!anchor) image.close();
        } catch (error) {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            $("calibration-frame-status").textContent = error.message;
        }
    }, 250, () => tab() === "calibration" && session && !anchor);
})();
