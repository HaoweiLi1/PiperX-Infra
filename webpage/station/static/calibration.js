/* Hand-eye calibration of one camera: the session controls and the live picture with the detected board corners. The
   operator moves the arm by hand; the page sends no robot command. */
(() => {
    "use strict";
    const canvas = $("calibration-canvas"),
        context = canvas.getContext("2d");
    const FRAME_INTERVAL_MS = 250,
        STATUS_INTERVAL_MS = 500;
    let calibration = { active: false },
        commandBusy = false,
        stateBusy = false;
    function render(packet, image) {
        canvas.width = packet.width;
        canvas.height = packet.height;
        context.drawImage(image, 0, 0);
        packet.corners.forEach(([x, y], i) => {
            context.fillStyle = "#40ff80";
            context.beginPath();
            context.arc(x, y, 4, 0, Math.PI * 2);
            context.fill();
            context.fillStyle = "#ffdf43";
            context.font = "16px sans-serif";
            context.fillText(String(packet.ids[i]), x + 5, Math.max(16, y - 5));
        });
        $("calibration-frame-status").textContent = packet.reason
            ? `Not usable · ${packet.reason}`
            : `Board found · ${packet.ids.length} corners`;
    }
    async function frames() {
        try {
            if (!calibration.active) return;
            const packet = await stationRequest("/calibration/frame");
            const image = new Image();
            image.src = packet.image;
            await image.decode();
            render(packet, image);
        } catch (error) {
            $("calibration-frame-status").textContent = "Image unavailable · " + error.message;
        } finally {
            setTimeout(frames, FRAME_INTERVAL_MS);
        }
    }
    const mm = (value) => (value * 1000).toFixed(1);
    function resultSummary(result) {
        const error = mm(result.heldout_max_error_m);
        return `Check error ${error} mm · reference ${mm(result.reference_point_error_m)} mm`;
    }
    // The single next physical step, from the recorded poses and their required counts.
    function nextStep(state, count, total) {
        const result = state.result;
        if (result)
            return result.validation_passed
                ? [`Within the reference · ${resultSummary(result)} · Apply to use it`, "calibration-passed"]
                : [`Outside the reference · ${resultSummary(result)}`, "calibration-failed"];
        if (count >= total) return [`All ${total} poses recorded · Solve`, ""];
        const stage = count < state.required.training ? "fit" : "check";
        const pose = `Pose ${count + 1} of ${total} (${stage})`;
        return [pose + " · Turn the gripper, keep the board in view, release and record.", ""];
    }
    function show(state) {
        calibration = state;
        const select = $("calibration-camera");
        if (!select.options.length) for (const camera of state.cameras || []) select.add(new Option(camera, camera));
        if (state.active) select.value = state.camera_id;
        select.disabled = state.active;
        $("calibration-start").hidden = state.active;
        $("calibration-view").hidden = !state.active;
        $("calibration-title").textContent = "Calibration" + (state.active ? ` · ${state.camera_id}` : "");
        $("calibration-guide").textContent = state.active
            ? state.fixed
                ? "The board is fastened to the gripper."
                : "The board lies on the table and stays there."
            : "Print config/calibration/charuco_board_A4.pdf. For a fixed camera, attach the board to the gripper. " +
              "For the wrist camera, lay it on the table.";
        $("calibration-controls").hidden = !state.active;
        const count = (state.samples || []).length,
            total = state.active ? state.required.training + state.required.holdout : 0;
        $("poses").max = total || 1;
        $("poses").value = count;
        const busy = commandBusy || state.busy,
            complete = count >= total;
        $("calibration-start").disabled = busy;
        $("calibration-end").disabled = busy;
        $("calibration-capture").disabled = busy || complete;
        $("calibration-undo").disabled = busy || !count;
        $("calibration-solve").disabled = busy || !complete;
        $("calibration-apply").disabled = !state.result || busy;
        const [text, kind] = state.active ? nextStep(state, count, total) : ["", ""];
        $("calibration-next").textContent = text + (busy ? " · working…" : "");
        $("calibration-next").className = "calibration-next" + (kind ? " " + kind : "");
        $("calibration-status").textContent = state.active
            ? count + " / " + total
            : state.applied
              ? "Applied"
              : "Ready";
        if (state.applied) $("calibration-guide").textContent = state.camera_id + " · " + resultSummary(state.result);
    }
    async function command(action) {
        if (commandBusy) return;
        const data = { action };
        if (action === "start") data.camera = $("calibration-camera").value;
        commandBusy = true;
        show(calibration);
        try {
            const reply = await stationRequest("/calibration", data);
            calibration = reply.calibration;
            $("calibration-error").textContent = "";
        } catch (error) {
            $("calibration-error").textContent = error.message;
        } finally {
            commandBusy = false;
            show(calibration);
        }
    }
    for (const action of ["start", "capture", "undo", "solve", "apply", "end"])
        $("calibration-" + action).onclick = () => command(action);
    async function status() {
        if (stateBusy) return;
        stateBusy = true;
        try {
            const session = await stationRequest("/calibration");
            if (!commandBusy) show(session.calibration);
        } catch (error) {
            $("calibration-error").textContent = error.message;
        } finally {
            stateBusy = false;
        }
    }
    show(calibration);
    frames();
    status();
    setInterval(status, STATUS_INTERVAL_MS);
})();
