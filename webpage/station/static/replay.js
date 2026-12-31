/* Native video playback uses LeRobot's per-view offset. Step frames on the original episode clock. */
(() => {
    const video = $("clip"), slider = $("seek"), dataset = $("dataset"), episode = $("episode"), view = $("view");
    const still = $("depth-still"), depth = $("show-depth");
    let clip, start, path;
    const empty = message => {
        $("empty").textContent = message;
        $("empty").hidden = !message;
    };
    const pause = () => video.pause();
    function position(i) {
        slider.value = i;
        $("time").textContent = (Number(slider.value) + 1) + " / " + clip.frames;
        $("previous").disabled = slider.value === "0";
        $("next").disabled = slider.value === slider.max;
    }
    function follow() {
        if (video.paused) return;
        const index = Math.floor((video.currentTime - start) * clip.fps);
        if (index >= clip.frames) return seek(clip.frames - 1);
        position(index);
        requestAnimationFrame(follow);
    }
    video.onplay = () => {
        $("play").textContent = "Pause";
        follow();
    };
    video.onpause = () => {
        $("play").textContent = "Play";
        if (video.currentTime >= start + clip.frames / clip.fps) seek(clip.frames - 1);
    };
    video.onerror = () => empty("Cannot play this video. Check browser AV1 support.");
    async function seek(index) {
        pause();
        position(index);
        video.currentTime = start + (Number(slider.value) + 0.5) / clip.fps;
        if (video.hidden) {
            const url = path + "/depth/" + view.value + "/" + slider.value;
            const {blob, meta} = await frame(url);
            if (url !== path + "/depth/" + view.value + "/" + slider.value || !video.hidden) return;
            display(still, blob);
            $("replay-status").textContent = "Depth · 0 – " + Math.round(meta.far_mm) + " mm · black is invalid";
        }
    }
    slider.oninput = () => seek(slider.value);
    $("previous").onclick = () => seek(Number(slider.value) - 1);
    $("next").onclick = () => seek(Number(slider.value) + 1);
    $("play").onclick = () => {
        if (!video.paused) return pause();
        if (slider.value === slider.max) seek(0);
        video.play().catch(error => empty(error.message));
    };
    depth.onclick = () => {
        video.hidden = !video.hidden;
        still.hidden = !video.hidden;
        $("play").disabled = video.hidden;
        depth.textContent = video.hidden ? "Return to RGB" : "Inspect depth";
        $("replay-status").textContent = "";
        seek(slider.value);
    };
    view.onchange = () => {
        const source = clip.videos[view.value];
        start = source.start_s;
        video.hidden = false;
        still.hidden = true;
        depth.hidden = !clip.depth_views.includes(view.value);
        depth.textContent = "Inspect depth";
        $("replay-status").textContent = "";
        $("play").disabled = slider.disabled = false;
        const index = Number(slider.value);
        video.onloadedmetadata = () => seek(index);
        video.src = source.url + "#t=" + start + "," + (start + clip.frames / clip.fps);
        empty("");
    };
    episode.onchange = async () => {
        pause();
        if (!episode.checkValidity() || !episode.value) return;
        const url = "/episodes/" + dataset.value + "/" + episode.valueAsNumber;
        let result;
        try {
            result = await stationRequest(url);
        } catch (error) {
            return empty(error.message);
        }
        if (url !== "/episodes/" + dataset.value + "/" + episode.valueAsNumber) return;
        clip = result;
        path = url;
        $("replay-title").textContent = clip.task;
        $("clip-info").textContent = clip.fps + " Hz · " + (clip.frames / clip.fps).toFixed(2) + " s";
        slider.max = clip.frames - 1;
        slider.value = 0;
        view.replaceChildren(...Object.keys(clip.videos).map(name => new Option(name, name)));
        view.onchange();
    };
    let counts;
    dataset.onchange = () => {
        episode.value = episode.max = counts[dataset.value] - 1;
        return episode.onchange();
    };
    async function refresh() {
        try {
            counts = (await stationRequest("/episodes")).datasets;
            const names = Object.keys(counts).filter(name => counts[name]);
            dataset.replaceChildren(...names.map(name => new Option(name + " · " + counts[name], name)));
            if (names.length) await dataset.onchange();
            else empty("No saved episodes");
        } catch (error) {
            empty(error.message);
        }
    }
    $("refresh").onclick = refresh;
    document.addEventListener("viewchange", () => tab() === "replay" ? refresh() : pause());
    document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
})();
