/* WebGL2 view of MuJoCo's rest meshes. Encoder angles in radians, gripper opening and TCP in metres. */
const vertex = `#version 300 es
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
uniform mat4 body, view;
uniform vec3 tcp;
uniform int material;
out vec3 p, n;
void main() {
    vec4 world = body * vec4(material == 5 ? tcp : position, 1.);
    p = world.xyz;
    n = mat3(body) * normal;
    gl_Position = view * world;
    gl_PointSize = 10. / gl_Position.w;
}`;

const fragment = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DShadow;
in vec3 p, n;
out vec4 pixel;
uniform sampler2DShadow shadow;
uniform mat4 light;
uniform vec3 eye;
uniform int material;

float visibility() {
    vec3 uv = (light * vec4(p, 1.)).xyz * .5 + .5;
    if (any(greaterThan(abs(uv - .5), vec3(.5)))) return 1.;
    float sum = 0.;
    for (int x = -1; x <= 1; x++)
        for (int y = -1; y <= 1; y++)
            sum += texture(shadow, uv + vec3(vec2(x, y) / vec2(textureSize(shadow, 0)), -.0004));
    return sum / 9.;
}

void main() {
    if (material < 0) return;
    if (material == 5) {
        vec2 r = 2. * gl_PointCoord - 1.;
        if (dot(r,r) > 1.) discard;
        pixel = vec4(.09, .33, .93, 1.);
        return;
    }
    if (material == 4) {
        pixel = vec4(1., .56, .17, .32);
        return;
    }
    vec3 N = normalize(n), V = normalize(eye - p);
    vec3 key = normalize(-vec3(light[0].z, light[1].z, light[2].z));
    vec3 fill = normalize(vec3(-.45, .45, 1.));
    vec3 color = material == 0 ? vec3(.135, .15, .18) : vec3(.345, .376, .42);
    if (material == 2) {
        vec2 uv = p.xy * 5.;
        vec2 grid = abs(fract(uv + .5) - .5) / fwidth(uv);
        color = vec3(.721, .733, .753) * mix(.955, 1., smoothstep(0., 1., min(grid.x, grid.y)));
    }
    if (material == 3) {
        pixel = vec4(mix(vec3(.87, .884, .90), vec3(.957, .961, .97), smoothstep(1., 5., distance(p, eye))), 1.);
        return;
    }
    float lit = visibility();
    vec3 diffuse = vec3(.34, .35, .36) + .26 * max(dot(N,V), 0.)
        + vec3(.58, .56, .53) * lit * max(dot(N,key), 0.)
        + vec3(.26, .30, .33) * max(dot(N,fill), 0.);
    float gloss = .35 * lit * pow(max(dot(N,normalize(key + V)), 0.), 40.)
        + .20 * pow(max(dot(N,normalize(fill + V)), 0.), 40.);
    if (material < 2) {
        float rim = pow(1. - max(dot(N, V), 0.), 3.);
        color = color * diffuse + gloss + .14 * rim;
    } else {
        color *= .85 + .21 * max(dot(N, key), 0.) + .16 * lit;
    }
    pixel = vec4(mix(color, vec3(.957, .961, .97), smoothstep(3., 13., distance(eye, p))), 1.);
}`;

function program(gl) {
    const shader = gl.createProgram();
    for (const [kind, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
        const stage = gl.createShader(kind);
        gl.shaderSource(stage, source);
        gl.compileShader(stage);
        if (!gl.getShaderParameter(stage, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(stage));
        gl.attachShader(shader, stage);
    }
    gl.linkProgram(shader);
    if (!gl.getProgramParameter(shader, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(shader));
    gl.useProgram(shader);
    return name => gl.getUniformLocation(shader, name);
}

function geometry(gl, bytes) {
    const start = bytes.indexOf(10) + 1;
    const model = JSON.parse(new TextDecoder().decode(bytes.subarray(0, start)));
    const size = model.vertices * 24;
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, bytes.subarray(start, start + size), gl.STATIC_DRAW);
    for (const index of [0, 1]) {
        gl.enableVertexAttribArray(index);
        gl.vertexAttribPointer(index, 3, gl.FLOAT, false, 24, 12 * index);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, bytes.subarray(start + size), gl.STATIC_DRAW);
    return model;
}

// Compose rotations about the zero-pose axes. The two slide joints share the total jaw opening.
export function place(model, sample, offsets = model.offsets) {
    const frames = [new DOMMatrix()];
    for (let body = 1; body < model.parents.length; body++) {
        const parent = frames[model.parents[body]], joint = model.joints[body];
        const axis = model.axes[joint], pivot = model.anchors[joint];
        if (joint < 0) frames.push(parent);
        else if (joint < 6) {
            const degrees = (sample.joint_positions_rad[joint] + offsets[joint]) * 180 / Math.PI;
            frames.push(parent.translate(...pivot).rotateAxisAngleSelf(...axis, degrees)
                .translateSelf(...pivot.map(x => -x)));
        } else {
            const slide = sample.gripper_opening_m * (joint === 6 ? .5 : -.5);
            frames.push(parent.translate(...axis.map(x => x * slide)));
        }
    }
    return frames;
}

const center = new DOMMatrix().translate(.175, -.02, .255);
const light = new DOMMatrix().scale(1, 1, -.5).multiply(center.rotate(0, 0, -14).rotate(22, 0, 0).inverse());

// Recorded offsets are in link6. The renderer rotates points expressed in the base at rest.
export function toolPoint(model, offset) {
    if (!offset) return model.tcp;
    const [x, y, z] = offset;
    return model.tool_frame.map(([a, b, c, t]) => a * x + b * y + c * z + t);
}

export async function renderer(canvas) {
    const gl = canvas.getContext("webgl2", {alpha: false});
    if (!gl) throw Error("WebGL 2 is required for the station view.");
    const uniform = program(gl);
    const reply = await fetch("/scene");
    if (!reply.ok) throw Error(reply.statusText);
    const model = geometry(gl, new Uint8Array(await reply.arrayBuffer()));
    const body = uniform("body"), material = uniform("material"), view = uniform("view"), eye = uniform("eye");
    const tcpPosition = uniform("tcp");
    gl.uniformMatrix4fv(uniform("light"), false, light.toFloat32Array());
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.clearColor(.957, .961, .97, 1);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    const size = 1024, buffer = gl.createFramebuffer(), depth = gl.createTexture();
    gl.bindFramebuffer(gl.FRAMEBUFFER, buffer);
    gl.bindTexture(gl.TEXTURE_2D, depth);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, size, size);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depth, 0);
    gl.drawBuffers([gl.NONE]);

    const colors = {dark: 0, light: 1, table: 2, floor: 3};
    function draw(frames, override) {
        for (const part of model.parts) {
            if (override === 4 && frames[part.body] === frames[0]) continue;
            if (override === -1 && part.material === "floor") continue;
            gl.uniformMatrix4fv(body, false, frames[part.body].toFloat32Array());
            gl.uniform1i(material, override ?? colors[part.material]);
            gl.drawElements(gl.TRIANGLES, part.count, gl.UNSIGNED_INT, 4 * part.first);
        }
    }

    function shadowMap(frames) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, buffer);
        gl.bindTexture(gl.TEXTURE_2D, null);
        gl.viewport(0, 0, size, size);
        gl.clear(gl.DEPTH_BUFFER_BIT);
        gl.uniformMatrix4fv(view, false, light.toFloat32Array());
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(2, 2);
        draw(frames, -1);
        gl.disable(gl.POLYGON_OFFSET_FILL);
    }

    // A change of viewpoint leaves both the arm and its shadow in place.
    const f = 1 / Math.tan(37 * Math.PI / 360);
    const projection = new DOMMatrix([f / 2, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001, -1, 0, 0, -.02, 0]);
    let previous, frames, tcp;
    return (sample, sent, offsets, tcpOffset, camera) => {
        if (sample !== previous) {
            frames = place(model, sample, offsets);
            tcp = toolPoint(model, tcpOffset);
            gl.uniform3fv(tcpPosition, tcp);
            shadowMap(frames);
            previous = sample;
        }
        const lens = center.rotate(0, 0, camera.azimuth - 90).rotate(90 + camera.elevation, 0, 0)
            .translate(0, 0, camera.distance);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.bindTexture(gl.TEXTURE_2D, depth);
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.uniformMatrix4fv(view, false, projection.multiply(lens.inverse()).toFloat32Array());
        gl.uniform3f(eye, lens.m41, lens.m42, lens.m43);
        draw(frames);
        const tool = frames[model.tool];
        gl.uniformMatrix4fv(body, false, tool.toFloat32Array());
        gl.uniform1i(material, 5);
        gl.drawArrays(gl.POINTS, 0, 1);
        if (sent) {
            gl.enable(gl.BLEND);
            draw(place(model, sent), 4);
            gl.disable(gl.BLEND);
        }
        const {x, y, z} = tool.transformPoint(new DOMPoint(...tcp));
        return [x, y, z];
    };
}
