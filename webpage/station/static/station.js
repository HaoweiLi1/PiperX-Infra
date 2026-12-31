/* Present measured joint angles and jaw opening from /state. The tracks use the URDF ranges. */
const $ = id => document.getElementById(id);
const links = {
    connected: "Arm connected",
    no_feedback: "No fresh feedback",
    arm_silent: "Arm silent on CAN",
    can_down: "CAN interface down",
    no_adapter: "No CAN adapter",
    checking: "Checking arm",
    on_bus: "CAN active"
};

async function stationRequest(url, data) {
    const response = await fetch(url, data ? {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
    } : {cache: "no-store"});
    const value = await response.json();
    if (!value.ok) throw Error(value.error);
    return value;
}

function renderArm(link, robot) {
    const fresh = robot?.fresh;
    const arm = $("arm-link");
    arm.textContent = link ? links[link.status] : "Station disconnected";
    arm.dataset.level = link?.status === "connected" ? "ok" : link?.status === "on_bus" ? "sim" : "bad";
    arm.title = link ? link.message + (link.rx_fps ? " · " + Math.round(link.rx_fps) + " frames/s" : "") : "";
    $("feedback").textContent = fresh ? (robot.simulation ? "Simulated" : "Real") : "No feedback";
    $("feedback").dataset.level = fresh ? (robot.simulation ? "sim" : "ok") : "";
    const jaw = fresh ? robot.gripper_opening_m : null;
    $("gripper-opening").textContent = "Gripper " + (Number.isFinite(jaw) ? (jaw * 1000).toFixed(1) + " mm" : "—");
    $("arm-status").textContent = fresh ? robot.command?.hold || "Tracking" : "Waiting for fresh measurements";
    document.querySelectorAll(".joint").forEach((row, index) => {
        const value = fresh ? robot.joint_positions_rad[index] : null;
        row.querySelector("output").textContent = fresh ? (value * 180 / Math.PI).toFixed(1) + "°" : "—";
        const dot = row.querySelector("i");
        const {low, high} = row.dataset;
        if (fresh) dot.style.left = 100 * (value - low) / (high - low) + "%";
        else dot.removeAttribute("style");
    });
}

async function pollArm() {
    try {
        const state = await stationRequest("/state");
        renderArm(state.robot_link, state.robot);
    } catch {
        renderArm(null, null);
    }
    setTimeout(pollArm, 500);
}
pollArm();
