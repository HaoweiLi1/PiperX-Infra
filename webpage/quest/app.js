// PiPER-X Quest teleoperation client.
// Streams both Touch controllers to the robot PC over wss:// (same host/port as this page)
// and shows the status sent back by the collection program (scripts.data_collection.collect).
// The in-headset view follows XLeVR / telegrip (MIT, Copyright (c) 2025 Emil Rofors):
// controller models, RGB axes and a Pos/Rot readout on each controller, headset readout on top.

const $ = (id) => document.getElementById(id);
let ws = null;
let reconnectDelay = 500;
let status = {};
let aidsVisible = false; // optional gripper orientation (right stick click)
let lastRightStick = false;

// ----------------------------------------------------------------------------- websocket
function connect() {
  ws = new WebSocket(`wss://${location.host}`);
  ws.onopen = () => {
    reconnectDelay = 500;
    setConnection(true);
  };
  ws.onclose = () => {
    ws = null;
    setConnection(false);
    setTimeout(connect, reconnectDelay);
    reconnectDelay = Math.min(reconnectDelay * 1.5, 4000);
  };
  ws.onerror = () => {};
  ws.onmessage = (event) => {
    let msg;
    try { msg = JSON.parse(event.data); } catch (e) { return; }
    if (msg.type === 'status') { status = msg; renderStatus(); }
    if (msg.type === 'haptic') pulse(msg.hand, msg.intensity, msg.duration_ms);
  };
}

function send(message) {
  // Drop frames instead of queueing them if the network stalls: stale poses are useless.
  if (ws && ws.readyState === WebSocket.OPEN && ws.bufferedAmount < 16384) ws.send(JSON.stringify(message));
}

function setConnection(on) {
  const pill = $('connection');
  pill.textContent = on ? 'Connected' : 'Disconnected';
  pill.className = `pill ${on ? 'pill-on' : 'pill-off'}`;
  if (!on) setStatusText('Robot PC disconnected - reconnecting...', '#ff6060');
}

// ----------------------------------------------------------------------------- status
function formatTime(seconds) {
  if (seconds === undefined || seconds === null) return '';
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

function warnings() {
  const out = [];
  if (status.hold) out.push(`ARM HOLDS: ${status.hold}`);
  if (status.tracking === false) out.push('right controller not tracked');
  if (status.frame_calibrated === false) out.push('look forward from behind base; release grip + left X');
  if (status.ik_ok === false) out.push(status.ik_message || 'target out of reach');
  if (status.input_message) out.push(status.input_message);
  if (status.deadman && status.recording !== 'recording') out.push('NOT RECORDING');
  return out;
}

function setFlag(id, on, bad = false) {
  $(id).className = `flag${on ? ' on' : ''}${bad ? ' bad' : ''}`;
}

// Short hint on the right controller: step + next button (+ warning). Hidden while gripping unless the arm holds.
const NEXT = { homing: 'moving home...   B: cancel', teleop: 'grip: move   left grip: task start / end' };

function setStatusText(text, color) {
  const el = $('rightHandHint');
  if (!el) return;
  el.setAttribute('value', text);
  el.setAttribute('color', color);
}

function renderStatus() {
  $('robotMode').textContent = status.simulation ? 'SIMULATION: no real arm is controlled' : 'REAL ROBOT';
  $('gripperOpening').textContent = `Gripper: ${Number(status.gripper_mm||0).toFixed(1)} mm / Target: ${Number(status.gripper_command_mm||0).toFixed(1)} mm`;
  $('gripperHold').textContent = status.gripper_hold
    ? 'MAX GRIP HOLD: left stick click releases'
    : 'Left stick click: close and hold at the hold force; click again for trigger control';
  $('graspStatus').textContent = `${status.grasp_message || ''}${status.advancing ? ' · advancing along the gripper' : ''}`;
  const phase = status.phase || 'teleop';
  const title = (status.title || phase).toUpperCase();
  const recording = status.recording === 'recording';

  // 2D page (browser / monitor)
  $('phase').textContent = title;
  $('phase').className = `phase phase-${recording ? 'recording' : phase}`;
  $('timer').textContent = recording ? 'REC' : '';
  $('hint').textContent = status.hint || '';
  $('episode').textContent = status.recording || 'recorder not reachable';
  $('saved').textContent = status.task_open ? 'open' : 'closed';
  $('task').textContent = status.task || '-';
  $('message').textContent = [status.hold && `ARM HOLDS: ${status.hold}.`, status.message].filter(Boolean).join(' ');
  if (status.calibration_message) $('message').textContent += ` ${status.calibration_message}`;
  setFlag('flagTracking', !!status.tracking, status.tracking === false);
  setFlag('flagDeadman', !!status.deadman);
  setFlag('flagGripper', !!status.gripper_closed);
  setFlag('flagIk', status.ik_ok !== false, status.ik_ok === false);
  $('flagGripper').textContent = status.gripper_hold ? 'MAX GRIP HOLD' : status.gripper_closed ? 'Gripper closed' : 'Gripper open';

  // Headset: a short hint lying on the right controller (no text in front of the eyes).
  const head = [title, recording ? 'REC' : '', status.task_open ? 'TASK OPEN' : ''].filter(Boolean).join('   ');
  const warn = warnings().join(' | ');
  const lines = [head, NEXT[phase] || ''];
  lines.push('A: pitch down, no extra roll / B: horizontal, side jaws | Hold grip: continuous follow');
  if (status.gripper_hold) lines.push('MAX GRIP HOLD / left stick: release');
  if (warn) lines.push(warn);
  setStatusText(lines.join('\n'), recording ? '#ff5050' : warn ? '#ffb020' : '#ffffff');
}

// ----------------------------------------------------------------------------- controllers
function gamepadOf(handEl) {
  const tracked = handEl && handEl.components && handEl.components['tracked-controls'];
  return tracked && tracked.controller ? tracked.controller.gamepad : null;
}

function pulse(hand, intensity = 0.5, durationMs = 60) {
  const gamepad = gamepadOf($(hand === 'left' ? 'leftHand' : 'rightHand'));
  const actuator = gamepad && gamepad.hapticActuators && gamepad.hapticActuators[0];
  if (actuator && actuator.pulse) actuator.pulse(intensity, durationMs).catch(() => {});
}

function readController(hand, session, frame, referenceSpace) {
  if (!session || session.visibilityState !== 'visible' || !frame || !referenceSpace) return null;
  const source = Array.from(session.inputSources).find(s => s.handedness === hand);
  if (!source?.gamepad || !source.gripSpace) return null;
  const pose = frame.getPose(source.gripSpace, referenceSpace);
  if (!pose || pose.emulatedPosition) return null;
  const gamepad = source.gamepad;
  const p = pose.transform.position;
  const q = pose.transform.orientation;
  const pressed = (i) => !!(gamepad.buttons[i] && gamepad.buttons[i].pressed);
  const value = (i) => (gamepad.buttons[i] ? gamepad.buttons[i].value : 0);
  // WebXR "xr-standard" mapping on Touch controllers: 0 trigger, 1 squeeze, 3 stick press, 4 A/X, 5 B/Y.
  const face1 = pressed(4);
  const face2 = pressed(5);
  const buttons = { squeeze: pressed(1), thumbstick: pressed(3) };
  if (hand === 'left') Object.assign(buttons, { x: face1, y: face2 });
  else Object.assign(buttons, { a: face1, b: face2 });
  return {
    tracked: true,
    position: { x: p.x, y: p.y, z: p.z },
    quaternion: { x: q.x, y: q.y, z: q.z, w: q.w },
    trigger: value(0),
    gripActive: buttons.squeeze,
    buttons,
  };
}

function poseText(object3D) {
  const p = object3D.position;
  const r = object3D.rotation;
  const deg = (v) => (v * 180 / Math.PI).toFixed(0);
  return `Pos: ${p.x.toFixed(2)} ${p.y.toFixed(2)} ${p.z.toFixed(2)}\nRot: ${deg(r.x)} ${deg(r.y)} ${deg(r.z)}`;
}

// ----------------------------------------------------------------------------- axes
// Red = X, green = Y, blue = Z (same colours and sizes as the original XLeVR indicators).
const AXES = [
  { color: '#ff0000', rotation: '0 0 -90', dir: [1, 0, 0] },
  { color: '#00ff00', rotation: '0 0 0', dir: [0, 1, 0] },
  { color: '#0000ff', rotation: '90 0 0', dir: [0, 0, 1] },
];

function addAxes(parent, { length = 0.08, radius = 0.003, tip = 0.015, opacity = 1 } = {}) {
  const material = opacity < 1 ? `material="transparent: true; opacity: ${opacity}"` : '';
  for (const { color, rotation, dir } of AXES) {
    const at = (d) => dir.map((v) => v * d).join(' ');
    parent.insertAdjacentHTML('beforeend', `
      <a-cylinder position="${at(length / 2)}" rotation="${rotation}" height="${length}" radius="${radius}" color="${color}" ${material}></a-cylinder>
      <a-cone position="${at(length + tip / 2)}" rotation="${rotation}" height="${tip}" radius-bottom="${radius * 2.7}" radius-top="0" color="${color}" ${material}></a-cone>`);
  }
}

function setQuaternion(el, q) {
  if (q && q.length === 4) el.object3D.quaternion.set(q[0], q[1], q[2], q[3]);
}

AFRAME.registerComponent('teleop-stream', {
  init() {
    this.left = $('leftHand');
    this.right = $('rightHand');
    this.head = $('head');
    this.ghost = $('gripperGhost');
    this.robotFrame = $('robotFrame');
    this.rightFrame = $('rightControlFrame');
    this.lastTextUpdate = -Infinity;
    this.wasPresenting = false;
    addAxes(this.ghost, { length: 0.12, radius: 0.005, tip: 0.02, opacity: 0.45 });
    addAxes(this.robotFrame, { length: 0.1, radius: 0.004, tip: 0.018 });
    addAxes(this.rightFrame, { length: 0.1, radius: 0.004, tip: 0.018 });
  },
  tick(time) {
    // The XR camera's world orientation shares the local-floor frame with the hands.
    // A-Frame's head entity need not contain the current WebXR viewer rotation.
    const scene = this.el;
    const session = scene.renderer.xr.getSession();
    const frame = scene.frame;
    const referenceSpace = scene.renderer.xr.getReferenceSpace();
    const viewer = session?.visibilityState === 'visible' && frame && referenceSpace ? frame.getViewerPose(referenceSpace) : null;
    const hq = viewer ? viewer.transform.orientation : null;
    const left = viewer ? readController('left', session, frame, referenceSpace) : null;
    const right = viewer ? readController('right', session, frame, referenceSpace) : null;
    if (right) {
      if (right.buttons.thumbstick && !lastRightStick) aidsVisible = !aidsVisible;
      lastRightStick = right.buttons.thumbstick;
    }
    // Send explicit loss immediately; desktop monitor pages must not claim input ownership.
    if (session || this.wasPresenting) send({ type: 'controllers', t: Date.now(), left, right,
      head_quaternion: hq ? { x: hq.x, y: hq.y, z: hq.z, w: hq.w } : null });
    this.wasPresenting = !!session;
    this.updateAids(left, right);
    if (time - this.lastTextUpdate < 100) return;
    this.lastTextUpdate = time;

    const legend = status.frame_calibrated ? 'ROBOT: X forward / Y left / Z up' : 'Face robot forward, then left X';
    $('leftHandInfo').setAttribute('value', legend + (status.gripper_hold ? '\nMAX GRIP HOLD' : ''));
    $('leftHandHint').setAttribute('value', 'Y: home   X: align\nTrigger: advance along gripper\nLeft stick: max grip hold / release');
    $('rightHandInfo').setAttribute('value', legend);
    $('headsetInfo').setAttribute('value', poseText(this.head.object3D));
    // Hide the hints while the right grip is held, i.e. while actually teleoperating, unless the arm refuses to move.
    const gripping = !!(right && right.buttons.squeeze);
    $('leftHandHint').object3D.visible = !gripping;
    $('rightHandHint').object3D.visible = !gripping || !!status.hold;
  },
  updateAids(left, right) {
    // Robot base axes share the exact motion-mapping orientation. Their origins follow
    // the hands, but their orientation stays fixed when the operator turns a wrist.
    const calibrated = status.frame_calibrated === true;
    const showGhost = calibrated && aidsVisible && !!right && !!status.gripper_frame_q;
    const showRobot = calibrated && !!left && !!status.robot_frame_q;
    const showRight = calibrated && !!right && !!status.robot_frame_q;
    this.ghost.object3D.visible = showGhost;
    this.robotFrame.object3D.visible = showRobot;
    this.rightFrame.object3D.visible = showRight;
    if (showRight) {
      this.rightFrame.object3D.position.copy(this.right.object3D.position);
      setQuaternion(this.rightFrame, status.robot_frame_q);
    }
    if (showGhost) {
      this.ghost.object3D.position.copy(this.right.object3D.position);
      setQuaternion(this.ghost, status.gripper_frame_q);
    }
    if (showRobot) {
      this.robotFrame.object3D.position.copy(this.left.object3D.position);
      setQuaternion(this.robotFrame, status.robot_frame_q);
    }
  },
});

// ----------------------------------------------------------------------------- XR session
async function setupEnterButton() {
  const button = $('enterXr');
  const note = $('xrNote');
  const scene = $('scene');
  if (!navigator.xr) {
    note.textContent = 'WebXR is not available in this browser. Open this page in the Meta Quest browser.';
    return;
  }
  const ar = await navigator.xr.isSessionSupported('immersive-ar').catch(() => false);
  const vr = ar ? false : await navigator.xr.isSessionSupported('immersive-vr').catch(() => false);
  if (!ar && !vr) {
    note.textContent = 'No immersive WebXR session available here. This page is still useful as a status monitor.';
    return;
  }
  button.disabled = false;
  button.textContent = ar ? 'Start Controller Tracking' : 'Enter VR';
  note.textContent = 'Passthrough keeps the real robot visible.';
  button.onclick = () => {
    const start = ar && scene.enterAR ? scene.enterAR() : scene.enterVR();
    Promise.resolve(start).catch((err) => { note.textContent = `Could not start the XR session: ${err.message}`; });
  };
}

document.addEventListener('DOMContentLoaded', () => {
  const scene = $('scene');
  const attach = () => scene.setAttribute('teleop-stream', '');
  if (scene.hasLoaded) attach(); else scene.addEventListener('loaded', attach);
  setupEnterButton();
  connect();
});
