/* Show the recorder's actual frame count and task. POST starts or saves one episode. */
(() => {
    const button = $("recording-toggle");
    const label = $("recording-label");
    const dataset = $("recording-dataset");
    dataset.onfocus = async () => {
        const {datasets} = await stationRequest("/episodes");
        $("recordings").replaceChildren(...Object.keys(datasets).map(name => new Option(name, name)));
    };
    let recording = false;
    let changing = false;

    function show(state) {
        recording = state.state === "recording";
        const saving = state.state === "finalizing";
        $("recording-panel").dataset.state = state.state;
        $("recording-state").textContent = saving ? "Saving" : recording ? "Recording" : "Idle";
        $("frames").textContent = state.frames.toLocaleString("en-US");
        $("recording-config").textContent = state.fps + " Hz · " + Object.keys(state.views).length + " views";
        const q = state.quality;
        $("quality").hidden = !q;
        if (q) {
            $("capture-rate").textContent = number(q.fps, 1, " Hz");
            $("rgb-spread").textContent = number(q.peak_spread_ms, 1, " ms");
            $("depth-offset").textContent = Object.entries(q.peak_depth_ms)
                .map(([view, ms]) => view + " " + ms.toFixed(2) + " ms").join("\n") || "—";
            $("backlog").textContent = q.pending + " frames";
            $("write-rate").textContent = number(q.write_mb_s, 1, " MB/s");
            const table = $("stream-counts");
            table.replaceChildren();
            for (const [stream, counts] of Object.entries(q.streams)) {
                const row = table.insertRow();
                for (const value of [stream, counts.skipped, counts.repeated, counts.resets, counts.missing]) {
                    row.insertCell().textContent = value;
                }
            }
        }
        dataset.disabled = label.disabled = saving || recording;
        if (state.depth_views) $("channels").textContent = state.depth_views.length
            ? "RGB + depth · " + state.depth_views.join(", ") : "RGB";
        button.disabled = saving;
        button.textContent = saving ? "Saving…" : recording ? "Save episode" : "Record episode";
        const episodes = state.episodes === null ? "" : state.episodes + " episodes";
        $("recording-status").textContent = [state.error, recording ? state.task : state.path, episodes]
            .filter(Boolean).join(" · ");
    }

    document.addEventListener("keydown", event => {
        if (event.altKey && event.code === "KeyR" && !event.repeat && button.offsetWidth) {
            event.preventDefault();
            button.click();
        }
    });

    button.onclick = async () => {
        changing = true;
        button.disabled = true;
        try {
            const data = recording ? {action: "stop"}
                : {action: "start", label: label.value, dataset: dataset.value.trim() || null};
            show((await stationRequest("/recording", data)).recording);
        } catch (error) {
            $("recording-status").textContent = error.message;
            button.disabled = false;
        } finally {
            changing = false;
        }
    };

    async function poll() {
        try {
            const reply = await stationRequest("/recording");
            if (!changing) show(reply.recording);
        } catch (error) {
            $("recording-panel").dataset.state = "offline";
            button.disabled = true;
            $("recording-state").textContent = "Offline";
            $("recording-status").textContent = error.message;
        }
    }
    watch(poll, 1000, () => tab() !== "replay" && !changing);
})();
