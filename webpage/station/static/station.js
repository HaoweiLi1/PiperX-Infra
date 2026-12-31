/* Read-only station views. Each poll waits for its own previous request and runs only while visible. */
const $ = id => document.getElementById(id);
const tab = () => document.body.dataset.view;
const links = {
    connected: "Arm connected", no_feedback: "No fresh feedback", arm_silent: "Arm silent on CAN",
    can_down: "CAN interface down", no_adapter: "No CAN adapter", checking: "Checking arm", on_bus: "CAN active"
};

function watch(update, interval, visible) {
    let busy = false;
    async function tick() {
        if (document.hidden || busy || !visible()) return;
        busy = true;
        try {
            await update();
        } finally {
            busy = false;
        }
    }
    document.addEventListener("visibilitychange", tick);
    document.addEventListener("viewchange", tick);
    setInterval(tick, interval);
    tick();
}

for (const item of document.querySelectorAll("nav button")) {
    item.onclick = () => {
        document.body.dataset.view = item.dataset.tab;
        for (const pane of document.querySelectorAll("[data-pane]"))
            pane.hidden = !pane.dataset.pane.split(" ").includes(tab());
        for (const button of document.querySelectorAll("nav button"))
            button.setAttribute("aria-pressed", button === item);
        document.dispatchEvent(new Event("viewchange"));
    };
}

async function stationRequest(url, data) {
    const response = await fetch(url, data ? {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
    } : {cache: "no-store"});
    const value = await response.json();
    if (!value.ok) throw Error(value.error);
    return value;
}

async function frame(url) {
    const reply = await fetch(url, {cache: "no-store"});
    if (!reply.ok) throw Error((await reply.json()).error);
    return {meta: JSON.parse(reply.headers.get("X-Frame")), blob: await reply.blob()};
}

function display(img, blob) {
    URL.revokeObjectURL(img.src);
    img.src = URL.createObjectURL(blob);
    img.hidden = false;
}

const number = (x, scale = 1, unit = "") => Number.isFinite(x) ? (x * scale).toFixed(1) + unit : "—";
const deg = 180 / Math.PI;
let last;

function renderReadings(tbody, r) {
    const cmd = r?.command;
    tbody.replaceChildren();
    for (let i = 0; i < 6; i++) {
        const row = tbody.insertRow();
        row.insertCell().textContent = "J" + (i + 1);
        for (const values of [cmd?.target_joint_positions_rad, cmd?.joint_positions_rad, r?.joint_positions_rad,
            r?.joint_velocities_rad_s]) row.insertCell().textContent = number(values?.[i], deg);
        row.insertCell().textContent = number(r?.joint_efforts_nm?.[i]);
    }
}

function renderArm(link, robot) {
    const arm = $("arm-link");
    arm.textContent = link ? links[link.status] : "Station disconnected";
    arm.dataset.level = link?.status === "connected" ? "ok" : link?.status === "on_bus" ? "sim" : "bad";
    arm.title = link?.message || "";
    const r = robot?.fresh ? robot : null;
    const cmd = r?.command;
    $("feedback").textContent = r ? (r.simulation ? "Simulated" : "Real") : "No feedback";
    $("feedback").dataset.level = r ? (r.simulation ? "sim" : "ok") : "";
    $("gripper-opening").textContent = "Gripper " + number(r?.gripper_opening_m, 1000, " mm");
    $("arm-status").textContent = r ? cmd.hold || "Tracking" : "Waiting for fresh measurements";
    $("reason").textContent = r?.fault || cmd?.hold || robot?.error || link?.message || "";
    $("stream").textContent = cmd?.source || "";
    $("age").textContent = number(r?.age_s, 1000, " ms");
    $("tracking").textContent = number(r?.tracking_error_rad, deg, "°");
    $("force").textContent = number(r?.gripper_force_n, 1, " N");
    $("enabled").textContent = r?.gripper_enabled == null ? "—" : r.gripper_enabled ? "Enabled" : "Disabled";
    $("bus").textContent = number(link?.rx_fps, 1, " fps");
    const rate = last && cmd && last.stream_id === cmd.stream_id
        ? (cmd.sequence - last.sequence) / (cmd.monotonic_s - last.monotonic_s) : null;
    $("rate").textContent = number(rate, 1, " Hz");
    last = cmd;
    document.querySelectorAll(".joint").forEach((row, index) => {
        const value = r?.joint_positions_rad[index];
        row.querySelector("output").textContent = number(value, deg, "°");
        const dot = row.querySelector("i");
        const {low, high} = row.dataset;
        if (r) dot.style.left = 100 * (value - low) / (high - low) + "%";
        else dot.removeAttribute("style");
    });
    if (tab() !== "diagnostics") return;
    renderReadings($("readings"), r);
    $("source").textContent = r ? "Jaw · Target / sent / measured   " +
        [cmd.target_gripper_opening_m, cmd.gripper_opening_m, r.gripper_opening_m]
            .map(value => number(value, 1000)).join(" / ") + " mm" : "";
    showPose(r);
}

const scene = $("arm-map"), overlay = $("overlay");
const defaults = {azimuth: 103, elevation: -19, distance: 1.18};
let camera = {...defaults}, measured, offsets, tcpOffset, renderer, pending, displayed;

function showPose(sample, calibration, tool) {
    measured = sample;
    offsets = calibration;
    tcpOffset = tool;
    const parent = tab() === "replay" ? $("clip").parentNode : $("viewport");
    if (scene.parentNode !== parent) {
        parent.append(scene);
        camera = {...defaults};
    }
    if (!sample) {
        scene.hidden = true;
        $("map-origin").textContent = "Waiting for feedback";
        $("tcp").textContent = "";
        displayed = null;
        return;
    }
    updateScene();
}

// Share one GPU context across tabs. Redraw on changed poses or camera input only.
function updateScene() {
    if (!measured || pending) return;
    pending = requestAnimationFrame(async () => {
        try {
            if (scene.hidden) $("map-origin").textContent = "Loading station…";
            renderer ??= import("./scene.js").then(module => module.renderer(scene));
            const draw = await renderer;
            if (!measured || !scene.parentNode.offsetWidth) return;
            const live = tab() === "diagnostics";
            const sent = live && overlay.getAttribute("aria-pressed") === "true" ? measured.command : null;
            const angles = r => r && [r.joint_positions_rad, r.gripper_opening_m];
            const key = JSON.stringify([angles(measured), angles(sent), offsets, tcpOffset, camera]);
            if (displayed === key) return;
            const mm = draw(measured, sent, offsets, tcpOffset, camera).map(x => number(x, 1000));
            scene.hidden = false;
            $("map-origin").textContent = "";
            if (live) $("tcp").textContent = "TCP · X " + mm[0] + "   Y " + mm[1] + "   Z " + mm[2] + " mm";
            displayed = key;
        } catch (error) {
            scene.hidden = true;
            $(tab() === "replay" ? "replay-status" : "map-origin").textContent = error.message;
        } finally {
            pending = null;
        }
    });
}

function orbit(dx, dy) {
    camera.azimuth -= 180 * dx / scene.clientWidth;
    camera.elevation -= 180 * dy / scene.clientWidth;
    updateScene();
}

function zoom(direction) {
    camera.distance *= Math.exp(direction * 0.1);
    updateScene();
}

scene.onpointerdown = event => scene.setPointerCapture(event.pointerId);
scene.onpointermove = event => {
    if (scene.hasPointerCapture(event.pointerId)) orbit(event.movementX, event.movementY);
};
scene.onwheel = event => {
    event.preventDefault();
    zoom(Math.sign(event.deltaY));
};
scene.onkeydown = event => {
    const delta = {ArrowLeft: [-20, 0], ArrowRight: [20, 0], ArrowUp: [0, -20], ArrowDown: [0, 20]};
    if (delta[event.key]) {
        event.preventDefault();
        orbit(...delta[event.key]);
    }
};
$("zoom-in").onclick = () => zoom(-1);
$("zoom-out").onclick = () => zoom(1);
$("reset-view").onclick = scene.ondblclick = () => {
    camera = {...defaults};
    updateScene();
};
overlay.onclick = () => {
    overlay.setAttribute("aria-pressed", overlay.getAttribute("aria-pressed") === "false");
    updateScene();
};

document.addEventListener("viewchange", () => showPose(null));

watch(async () => {
    try {
        const state = await stationRequest("/state");
        renderArm(state.robot_link, state.robot);
    } catch {
        renderArm(null, null);
    }
}, 500, () => tab() !== "replay");
