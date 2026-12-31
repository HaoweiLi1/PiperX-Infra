/* Each camera polls independently. Focus changes only the layout, never the captured stream. */
(() => {
    const figures = [...document.querySelectorAll("#live-cameras figure")];
    const updateCount = () => {
        const live = figures.filter(figure => figure.querySelector(".badge").dataset.level === "ok").length;
        $("feed-count").textContent = live + " / " + figures.length + " live";
    };

    for (const figure of figures) {
        const camera = figure.dataset.camera;
        const picture = figure.querySelector("img");
        const status = figure.querySelector("[role=status]");
        const resolution = figure.querySelector(".resolution");
        const expand = figure.querySelector(".expand");
        expand.onclick = () => {
            const focus = !figure.classList.contains("focused");
            for (const item of figures) {
                const selected = focus && item === figure;
                item.classList.toggle("focused", selected);
                item.querySelector("button").setAttribute("aria-pressed", selected);
            }
        };

        let shownAt = null;
        async function poll() {
            try {
                const packet = await stationRequest("/camera/" + camera + "/frame");
                const image = new Image();
                image.src = packet.image;
                await image.decode();
                picture.src = image.src;
                picture.hidden = false;
                status.textContent = "Live";
                status.dataset.level = "ok";
                status.title = "";
                resolution.textContent = packet.width + " × " + packet.height;
                shownAt = performance.now();
            } catch (error) {
                status.title = error.message;
                status.textContent = "Unavailable";
                status.dataset.level = "";
                // Keep the last picture briefly across slow replies, without labelling it live.
                if (shownAt === null || performance.now() - shownAt >= 3000) {
                    picture.removeAttribute("src");
                    picture.hidden = true;
                    resolution.textContent = "—";
                    figure.querySelector(".waiting span").textContent = "No signal";
                }
            }
            updateCount();
            setTimeout(poll, 250);
        }
        poll();
    }
})();
