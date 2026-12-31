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
    $("reason").textContent = cmd?.hold || robot?.error || link?.message || "";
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
    $("readings").replaceChildren();
    for (let i = 0; i < 6; i++) {
        const row = $("readings").insertRow();
        row.insertCell().textContent = "J" + (i + 1);
        for (const values of [cmd?.target_joint_positions_rad, cmd?.joint_positions_rad, r?.joint_positions_rad,
            r?.joint_velocities_rad_s]) row.insertCell().textContent = number(values?.[i], deg);
        row.insertCell().textContent = number(r?.joint_efforts_nm?.[i]);
    }
    $("source").textContent = cmd ? "Jaw " + number(r.gripper_opening_m, 1000, " mm") : "";
    drawMap(r?.mapping);
}

function drawMap(mapping) {
    const ctx = $("arm-map").getContext("2d");
    ctx.clearRect(0, 0, 1000, 340);
    $("map-origin").textContent = mapping ? "MuJoCo · base frame" : "Waiting for feedback";
    $("tcp").textContent = mapping ? "TCP   " + mapping.measured.tcp.map(x => number(x, 1000)).join("  /  ") + " mm" : "";
    if (!mapping) return;
    for (const [title, x, y, axis] of [["X / Z", 250, 266, 2], ["X / Y", 750, 170, 1]]) {
        ctx.fillStyle = "#abb5b9";
        ctx.font = "16px monospace";
        ctx.fillText(title, x - 225, 32);
        ctx.strokeStyle = "#343c40";
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let i = -7; i <= 7; i++) {
            ctx.moveTo(x + i * 32, 46); ctx.lineTo(x + i * 32, 316);
            if (y + i * 32 >= 46 && y + i * 32 <= 316) {
                ctx.moveTo(x - 224, y + i * 32); ctx.lineTo(x + 224, y + i * 32);
            }
        }
        ctx.stroke();
        const project = point => [x + point[0] * 320, y - point[axis] * 320];
        for (const [pose, sent] of [[mapping.measured, false], [mapping.commanded, true]]) {
            ctx.strokeStyle = sent ? "#f6bc67" : "#63d5b2";
            ctx.setLineDash(sent ? [6, 6] : []);
            ctx.lineWidth = sent ? 2 : 7;
            ctx.lineJoin = "round";
            ctx.beginPath();
            for (const point of [...pose.links, pose.tcp]) ctx.lineTo(...project(point));
            for (const finger of pose.jaws) {
                ctx.moveTo(...project(pose.tcp));
                ctx.lineTo(...project(finger));
            }
            ctx.stroke();
        }
        ctx.setLineDash([]);
        for (const p of [...mapping.measured.links, mapping.measured.tcp]) {
            ctx.beginPath(); ctx.arc(...project(p), 5, 0, 2 * Math.PI);
            ctx.fillStyle = "#fff"; ctx.fill();
        }
    }
}

watch(async () => {
    try {
        const state = await stationRequest(tab() === "diagnostics" ? "/state?map" : "/state");
        renderArm(state.robot_link, state.robot);
    } catch {
        renderArm(null, null);
    }
}, 500, () => tab() !== "replay");
