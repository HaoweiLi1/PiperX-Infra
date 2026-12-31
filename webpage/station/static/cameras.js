/* Overview previews at recording width. Focus requests only the selected camera at native resolution. */
for (const figure of document.querySelectorAll("#live-cameras figure")) {
    const img = figure.querySelector("img");
    const status = figure.querySelector(".badge");
    const resolution = figure.querySelector(".resolution");
    const expand = figure.querySelector(".expand");
    const depth = figure.querySelector(".depth");
    const title = expand.getAttribute("aria-label");
    expand.onclick = () => {
        const focus = figure.classList.toggle("focused");
        expand.setAttribute("aria-pressed", focus);
        expand.setAttribute("aria-label", focus ? "Show all cameras" : title);
        document.dispatchEvent(new Event("viewchange"));
    };
    if (depth) depth.onclick = () => depth.setAttribute("aria-pressed", depth.getAttribute("aria-pressed") !== "true");
    watch(async () => {
        const mode = depth?.getAttribute("aria-pressed") === "true" ? "?depth" : figure.matches(".focused") ? "?full" : "";
        try {
            const {blob, meta} = await frame("/camera/" + figure.dataset.camera + "/frame" + mode);
            display(img, blob);
            status.textContent = "Live";
            status.dataset.level = "ok";
            status.title = "";
            resolution.textContent = mode === "?depth" ? "0 – " + Math.round(meta.far_mm) + " mm"
                : meta.width + " × " + meta.height + " · " + Math.round(meta.age_s * 1000) + " ms";
        } catch (error) {
            status.title = error.message;
            status.textContent = "Unavailable";
            status.dataset.level = "";
            img.hidden = true;
            resolution.textContent = "—";
            figure.querySelector(".waiting span").textContent = "No signal";
        }
        const visible = [...document.querySelectorAll("#live-cameras figure")].filter(f => f.offsetWidth);
        const live = visible.filter(f => f.querySelector("[data-level=ok]")).length;
        $("feed-count").textContent = live + " / " + visible.length + " live";
    }, 250, () => figure.offsetWidth > 0);
}
