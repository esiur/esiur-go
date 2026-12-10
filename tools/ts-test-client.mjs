// Runs a real esiur-ts client against a server (the interop tests start a Go Server and run
// this against it). The esiur-ts SOURCE is bundled with esbuild, as in ts-test-server.mjs.
//
// It prints one JSON object per line: {"phase":"attached", ...} once it has attached, subscribed and
// exercised the server, then waits for a line on stdin and prints {"phase":"final", ...} after the
// server has changed things on its own.
// Usage: node tools/ts-test-client.mjs <port> [path-to-esiur-ts] [options-json]
// options: {authenticationMode, encryptionMode, identity, password, serverPassword} (numbers are the
// AuthenticationMode / EncryptionMode values); without them the connection is anonymous. With
// {model: true} it also uses the tensor property of sys/model and reports it under "model". With
// {leases: true} it only calls the functions of sys/lab with tensors above the limits, prints
// {"phase":"leases", ...}, and ends after a line on stdin (or its end), still connected until then
// so the server's lease tables can be checked. With {quantized: true} it only uses the
// QuantizedTensor members of sys/quantizer: it prints {"phase":"connected"} once it has the
// resource and goes on after a line on stdin, so the node can watch the leases of the calls; then
// it prints {"phase":"quantized", ...} and ends after a line on stdin. With {ragged: true} it only
// uses the ragged tensors of sys/corpus and sys/large-corpus (docs/tensor-ragged.md), prints
// {"phase":"ragged", ...} and ends after a line on stdin. With {deadlines: true} it only calls the
// functions of sys/timed with deadlines (docs/call-deadline.md), prints {"phase":"deadlines", ...}
// and ends after a line on stdin. With {cancels: true} it only cancels calls of sys/timed
// (docs/call-deadline.md, "Cancel"), its own and with TerminateExecution, prints
// {"phase":"cancels", ...} and ends after a line on stdin.
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const port = Number(process.argv[2]);
const root = resolve(process.argv[3] ?? "../esiur-ts").replaceAll("\\", "/");
const options = JSON.parse(process.argv[4] ?? "{}");
const { build } = await import(pathToFileURL(resolve(root, "node_modules/esbuild/lib/main.js")).href);

const entry = /* ts */ `
import { EpConnection } from "${root}/src/protocol/EpConnection.ts";
import { Warehouse } from "${root}/src/resource/Warehouse.ts";
import { PasswordAuthenticationProvider, IdentityPassword, PasswordHash } from "${root}/src/security/providers/index.ts";
import { AesEncryptionProvider } from "${root}/src/security/cryptography/AesEncryptionProvider.ts";
import { stringToBytes } from "${root}/src/data/DC.ts";
import { t } from "${root}/src/data/descriptors.ts";
import { Tensor } from "${root}/src/data/Tensor.ts";
import { QuantizedTensor } from "${root}/src/resource/QuantizedTensor.ts";
import { TensorLease } from "${root}/src/protocol/EpConnectionLeases.ts";
import { RaggedTensor } from "${root}/src/data/RaggedTensor.ts";
import { u16, u32 } from "${root}/src/data/widths.ts";
import { composeCallRequest } from "${root}/src/data/Leases.ts";

const options = ${JSON.stringify(options)};
// This client hosts the server account (so it can check the server) and proves its own identity.
class Accounts extends PasswordAuthenticationProvider {
  hosted = new Map([["server", PasswordAuthenticationProvider.createCredential(stringToBytes(options.serverPassword ?? "srv-secret"))]]);
  secrets = new Map([[options.identity ?? "alice", stringToBytes(options.password ?? "wonderland")]]);
  getHostedAccountCredential(identity) { return this.hosted.get(identity) ?? new PasswordHash(); }
  getSelfIdentityAndCredential() { const id = options.identity ?? "alice"; return new IdentityPassword(id, this.secrets.get(id)); }
  getSelfCredential(identity) { return this.secrets.get(identity) ?? null; }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const message = (e) => String((e && e.message) ?? e);
const print = (value) => console.log(JSON.stringify(value));

const warehouse = new Warehouse();
warehouse.registerEncryptionProvider(new AesEncryptionProvider());
const connectOptions = options.authenticationMode ? {
  authenticationMode: options.authenticationMode,
  encryptionMode: options.encryptionMode ?? 0,
  identity: options.authenticationMode === 2 ? undefined : (options.identity ?? "alice"),
  authenticationProvider: new Accounts(),
} : undefined;
let connection;
try {
  connection = await EpConnection.connect("ws://127.0.0.1:${port}", warehouse, connectOptions);
} catch (e) {
  print({ phase: "error", message: message(e) });
  process.exit(0);
}
if (options.leases) {
  // Tensors above the limits as arguments and results with a node hosting a Lab
  // (docs/tensor-arguments.md): one report, {"phase":"leases", ...}, then the client waits for a
  // line on stdin, connected, and ends.
  const report = { phase: "leases" };
  try {
    const lab = await connection.get("sys/lab");
    const index = (name) => lab.template.functions.find((f) => f.name === name).index;
    const counting = (rows, columns) => new Tensor(t.f32, [rows, columns], Float32Array.from({ length: rows * columns }, (_, i) => i));
    const same = (a, b) => a instanceof Tensor && b instanceof Tensor && a.data.length === b.data.length && a.data.every((v, i) => v === b.data[i]);
    // An 8 MiB argument, in the list form and in the map form.
    const x = counting(2048, 1024);
    report.sum = await lab.sum(x);
    report.sumIndexed = await connection.invokeWith(lab.ResourceInstanceId, index("sum"), new Map([[0, x]]), {});
    // A 16 MiB result.
    const made = await lab.make(4096, 1024);
    report.make = { shape: [...made.shape], counting: made.data.every((v, i) => v === i) };
    // An 8 MiB argument that comes back as an 8 MiB result, read back.
    const echoed = await lab.echo(x);
    report.echo = echoed !== x && same(echoed, x);
    // Two heads with an inline tensor between them.
    connection.inlineTensorLimit = 100;
    report.three = await lab.three(counting(8, 8), counting(2, 2), counting(10, 10));
    connection.inlineTensorLimit = 0;
    // A lease parameter of the node reads one region; the handle it returns is this tensor.
    report.corner = await lab.corner(x);
    report.keep = (await lab.keep(x)) === x;
    // The handle API: a 16 MiB result read in part, returned to its owner, then released.
    const handle = await connection.invokeLeased(lab.ResourceInstanceId, index("make"), 4096, 1024);
    report.handle = handle.head.toString();
    report.handleOdd = (handle.leaseId & 1) === 1;
    report.region = Array.from((await handle.getRegion([1, 0], [1, 4])).data, Number);
    report.returned = await lab.sum(handle);
    handle.release();
    report.released = handle.isReleased;
  } catch (e) {
    report.error = message(e);
  }
  print(report);
  await new Promise((resolve) => {
    process.stdin.once("data", resolve);
    process.stdin.once("end", resolve);
    process.stdin.resume();
  });
  connection.close();
  process.exit(0);
}
if (options.quantized) {
  // The well-known record Esiur.QuantizedTensor with a node hosting a Quantizer
  // (docs/tensor-quantized.md, "Live exchange"): {"phase":"connected"} once the resource is
  // attached, then, after a line on stdin, one report, {"phase":"quantized", ...}; then the
  // client waits for a line on stdin, connected, and ends. A tensor is reported as its descriptor
  // and the hexadecimal of its little-endian elements.
  const report = { phase: "quantized" };
  const tensorReport = (v) => v instanceof Tensor
    ? { type: v.toString(), hex: Buffer.from(v.data.buffer, v.data.byteOffset, v.data.byteLength).toString("hex") } : null;
  const recordReport = (q) => q instanceof QuantizedTensor ? {
    Blocks: q.Blocks, Packing: q.Packing, Scale: tensorReport(q.Scale), Values: tensorReport(q.Values),
    Width: q.Width, ZeroPoint: tensorReport(q.ZeroPoint),
  } : String(q);
  const scale = () => new Tensor(t.f32, [], new Float32Array([0.5]));
  const line = () => new Promise((resolve) => {
    process.stdin.once("data", resolve);
    process.stdin.once("end", resolve);
    process.stdin.resume();
  });
  try {
    const quantizer = await connection.get("sys/quantizer");
    print({ phase: "connected" });
    await line();
    const requantize = quantizer.template.functions.find((f) => f.name === "requantize");
    report.declared = requantize.returnType.toString();
    report.weights = tensorReport(quantizer.weights);
    report.record = recordReport(quantizer.record);
    // 1, NaN, -0, the largest finite value and the smallest subnormal, there and back.
    report.e4m3 = recordReport(await quantizer.requantize(new QuantizedTensor({
      Scale: scale(), Values: new Tensor(t.f8e4m3, [5], new Uint8Array([0x38, 0x7f, 0x80, 0x7e, 0x01])) })));
    report.e5m2 = recordReport(await quantizer.requantize(new QuantizedTensor({
      Scale: scale(), Values: new Tensor(t.f8e5m2, [5], new Uint8Array([0x3c, 0x7e, 0x80, 0x7b, 0x01])) })));
    // Per-channel Int8 values of 64 x 64 above the inline limit of both sides.
    const large = new QuantizedTensor({
      Blocks: QuantizedTensor.perAxis(2, 0),
      Scale: new Tensor(t.f32, [64], Float32Array.from({ length: 64 }, (_, i) => 1 / (i + 1))),
      Values: new Tensor(t.i8, [64, 64], Int8Array.from({ length: 64 * 64 }, (_, i) => (i * 7 + 3) << 24 >> 24)),
    });
    connection.inlineTensorLimit = 1024;
    report.int8 = recordReport(await quantizer.requantize(large));
    // The handle API: the result's Values is a lease handle, and fromLeased loads it.
    const leased = await connection.invokeLeased(quantizer.ResourceInstanceId, requantize.index, large);
    const handle = leased.Values;
    const fromLeased = await QuantizedTensor.fromLeased(leased);
    report.int8Leased = handle instanceof TensorLease && handle.head.toString() === "Tensor<Int8>[64,64]" &&
      JSON.stringify(recordReport(fromLeased)) === JSON.stringify(report.int8);
    handle.release();
    connection.inlineTensorLimit = 0;
    // A record that breaks a rule is refused before it is sent; a property written by this client.
    try {
      await quantizer.requantize(new QuantizedTensor({ Scale: scale(), Values: new Tensor(t.f32, [1], new Float32Array([1])) }));
      report.refused = "no error";
    } catch (e) { report.refused = message(e); }
    quantizer.record = new QuantizedTensor({
      Scale: scale(), Values: new Tensor(t.f8e4m3, [5], new Uint8Array([0x38, 0x7f, 0x80, 0x7e, 0x01])) });
    await sleep(200);
  } catch (e) {
    report.error = message(e);
  }
  print(report);
  await new Promise((resolve) => {
    process.stdin.once("data", resolve);
    process.stdin.once("end", resolve);
    process.stdin.resume();
  });
  connection.close();
  process.exit(0);
}
if (options.ragged) {
  // Ragged tensors with a node hosting a Corpus (docs/tensor-ragged.md): one report,
  // {"phase":"ragged", ...}, then the client waits for a line on stdin, connected, and ends. A
  // ragged value of [*,~] is reported as its rows.
  const report = { phase: "ragged" };
  const rowsOf = (v) => v instanceof RaggedTensor
    ? Array.from({ length: v.rowCount }, (_, i) => Array.from(v.values.data.slice(v.offsets[0][i], v.offsets[0][i + 1]), Number))
    : String(v);
  const int32Rows = (start, lengths) => {
    const offsets = [0];
    for (const length of lengths) offsets.push(offsets[offsets.length - 1] + length);
    const last = offsets[offsets.length - 1];
    return new RaggedTensor(t.i32, [lengths.length, "~"], [Uint32Array.from(offsets)],
      new Tensor(t.i32, [last], Int32Array.from({ length: last }, (_, i) => start + i)));
  };
  try {
    const corpus = await connection.get("sys/corpus");
    report.declared = corpus.template.properties.find((p) => p.name === "tokens").valueType.toString();
    report.tokens = rowsOf(corpus.tokens);
    // A region of the values tensor.
    await corpus.fillTokens(1, 2, 10);
    await sleep(200);
    report.afterRegion = rowsOf(corpus.tokens);
    // Ragged arguments and results, inline and leased, and a handle returned to its owner.
    const x = int32Rows(5, [2, 0, 3]);
    report.echo = rowsOf(await corpus.echo(x));
    connection.inlineTensorLimit = 1;
    report.count = await corpus.count(x);
    report.keep = (await corpus.keep(x)) === x;
    connection.inlineTensorLimit = 0;
    // Rows, written with the lengths kept and refused with others.
    await corpus.setRows("tokens", 1, [[-1]]);
    report.setRows = String(true);
    try {
      await corpus.setRows("tokens", 0, [[1, 2]]);
      report.badRows = "no error";
    } catch (e) { report.badRows = message(e); }
    // A ragged property as a head: its rows read by GetRows, then loaded.
    const large = await connection.get("sys/large-corpus");
    report.head = large.getTensorHead ? String(large.getTensorHead("tokens")) : "no getTensorHead";
    report.rows = rowsOf(await large.getRows("tokens", 2, 2));
    const loaded = await large.loadTensor("tokens");
    report.loadedRows = loaded instanceof RaggedTensor ? loaded.rowCount : String(loaded);
  } catch (e) {
    report.error = message(e);
  }
  print(report);
  await new Promise((resolve) => {
    process.stdin.once("data", resolve);
    process.stdin.once("end", resolve);
    process.stdin.resume();
  });
  connection.close();
  process.exit(0);
}
if (options.deadlines) {
  // Calls with deadlines of a node hosting a Timed (docs/call-deadline.md): one report,
  // {"phase":"deadlines", ...}, then the client waits for a line on stdin, connected, and ends.
  const report = { phase: "deadlines" };
  const failure = async (reply) => {
    try { await reply; return "no error"; } catch (e) { return [e.type, e.code, message(e)]; }
  };
  try {
    const timed = await connection.get("sys/timed");
    const id = timed.ResourceInstanceId;
    const index = (name) => timed.template.functions.find((f) => f.name === name).index;
    const call = (name, args, deadline) => connection.invokeWith(id, index(name), args, { deadline });
    // A request with a deadline this client keeps no clock for: the node's own answer.
    const raw = (name, args, deadline) => connection.sendRequest(0, u32(id), u16(index(name)), args, null, deadline);
    report.inTime = await call("wait", [1], 5000);
    report.passed = await failure(call("wait", [10000], 300));
    report.none = await failure(call("wait", [1], 0));
    report.atTheNode = await failure(raw("wait", [10000], u32(150)));
    report.onArrival = await failure(raw("wait", [1], u32(0)));
    report.refused = await failure(raw("wait", [1], "250"));
    // The deadline after the leases of the arguments.
    connection.inlineTensorLimit = 1;
    report.leased = await call("sum", [new Tensor(t.f32, [2, 3], new Float32Array([0, 1, 2, 3, 4, 5]))], 5000);
    connection.inlineTensorLimit = 0;
    report.after = await call("quick", []);
  } catch (e) {
    report.error = message(e);
  }
  print(report);
  await new Promise((resolve) => {
    process.stdin.once("data", resolve);
    process.stdin.once("end", resolve);
    process.stdin.resume();
  });
  connection.close();
  process.exit(0);
}
if (options.cancels) {
  // Calls of a node hosting a Timed that are cancelled (docs/call-deadline.md, "Cancel"): one
  // report, {"phase":"cancels", ...}, then the client waits for a line on stdin, connected, and
  // ends.
  const report = { phase: "cancels" };
  const failure = async (reply) => {
    try { await reply; return "no error"; } catch (e) { return [e.type, e.code, message(e)]; }
  };
  const answer = (reply) => reply.then(() => "completed", (e) => [e.type, e.code, message(e)]);
  try {
    const timed = await connection.get("sys/timed");
    const id = timed.ResourceInstanceId;
    const index = (name) => timed.template.functions.find((f) => f.name === name).index;
    // This client cancels: the call fails at once, and the node is sent TerminateExecution.
    const controller = new AbortController();
    const reply = connection.invokeWith(id, index("wait"), [10000], { signal: controller.signal });
    await sleep(200);
    const since = performance.now();
    controller.abort();
    report.cancelled = await failure(reply);
    report.atOnce = performance.now() - since < 100;
    // A call this client does not cancel itself: the node's own answers to TerminateExecution.
    const raw = connection.sendComposedRequest(0, composeCallRequest([u32(id), u16(index("wait"))], [10000], { senderParity: 0 }).value);
    await sleep(200);
    report.terminated = await answer(connection.sendRequest(0x1d, raw.callbackId));
    report.raw = await failure(raw.reply);
    report.again = await answer(connection.sendRequest(0x1d, raw.callbackId));
    report.after = await connection.invokeWith(id, index("quick"), [], {});
  } catch (e) {
    report.error = message(e);
  }
  print(report);
  await new Promise((resolve) => {
    process.stdin.once("data", resolve);
    process.stdin.once("end", resolve);
    process.stdin.resume();
  });
  connection.close();
  process.exit(0);
}
const greeter = await connection.get("sys/greeter");
const other = await connection.get("sys/other");
const names = (members) => members.map((m) => m.name).sort();

const out = { phase: "attached" };
out.encrypted = connection.session.encryptionActive;
out.keyLength = connection.authenticationSessionKey?.length ?? 0;
out.localIdentity = connection.localAuthenticationIdentity;
out.remoteIdentity = connection.remoteAuthenticationIdentity;
out.typeName = greeter.template.className;
out.properties = names(greeter.template.properties);
out.functions = names(greeter.template.functions);
out.events = names(greeter.template.events);
out.visits0 = greeter.visits;
out.label0 = greeter.label;
out.serial0 = greeter.serial;
out.partnerId = greeter.partner?.ResourceInstanceId;
out.otherId = other.ResourceInstanceId;
out.greeterId = greeter.ResourceInstanceId;
out.cycle = other.partner?.ResourceInstanceId === greeter.ResourceInstanceId;

out.greet = await greeter.greet("TS");
out.add = await greeter.add(2, 40);
// The indexed form of the arguments, a TypedMap<UInt8, Dynamic> (docs/tensor-arguments.md).
const addIndex = greeter.template.functions.find((f) => f.name === "add").index;
out.addIndexed = await connection.invokeWith(greeter.ResourceInstanceId, addIndex, new Map([[1, 40], [0, 2]]), {});
out.range = Array.from(await greeter.range(4));
out.slow = await greeter.slow("quiet");
try { await greeter.fail(); out.fail = "no error"; } catch (e) { out.fail = message(e); }
try { await greeter.add(1); out.badCall = "no error"; } catch (e) { out.badCall = message(e); }
out.echoId = (await greeter.echo(other)).ResourceInstanceId;

greeter.label = "written by ts";
await sleep(200);
out.serialWrite = "pending";

const pings = [];
const ticks = [];
await greeter.onAsync("ping", (v) => pings.push(v));
greeter.on("tick", (v) => ticks.push(v));
await sleep(100);
await greeter.fire_ping("from ts");
await greeter.fire_tick("tick from ts");
await sleep(200);
out.visitsAfterGreets = greeter.visits;
out.pings = [...pings];
out.ticks = [...ticks];

// Tensors: a whole value, a region the server publishes, and tensors as argument and result.
const tensorOf = (v) => v instanceof Tensor ? { shape: [...v.shape], values: Array.from(v.data, Number), type: v.toString() } : null;
let model = null;
if (options.model) {
  model = await connection.get("sys/model");
  const declared = model.template.properties.find((p) => p.name === "weights");
  const before = model.weights;
  out.model = { declared: declared.valueType.toString(), weights0: tensorOf(before) };
  await model.fill_row(1, 7.5);
  await sleep(200);
  out.model.afterRegion = tensorOf(model.weights);
  out.model.replaced = model.weights !== before;
  out.model.scaled = tensorOf(await model.scale(new Tensor(t.f32, [1, 4], new Float32Array([1, 2, 3, 4]))));
  try {
    await model.scale(new Tensor(t.f32, [2, 3], new Float32Array(6)));
    out.model.badShape = "no error";
  } catch (e) { out.model.badShape = message(e); }
  // BFloat16 bit patterns, a NaN with a payload among them, there and back.
  out.model.negated = tensorOf(await model.negate(new Tensor(t.bf16, [5], new Uint16Array([0x3f80, 0x7fc5, 0x7f80, 0x8000, 0x0001]))));
  out.model.levels = Array.from(model.levels);
}
print(out);

await new Promise((resolve) => {
  process.stdin.once("data", resolve);
  process.stdin.resume();
});
await sleep(300);
print({
  phase: "final",
  visits: greeter.visits,
  label: greeter.label,
  partnerId: greeter.partner?.ResourceInstanceId ?? null,
  pings: [...pings],
  ticks: [...ticks],
  model: model ? tensorOf(model.weights) : null,
});
connection.close();
process.exit(0);
`;

const dir = mkdtempSync(join(tmpdir(), "esiur-client-"));
const file = join(dir, "client.mjs");
try {
  const result = await build({
    stdin: { contents: entry, resolveDir: root, loader: "ts", sourcefile: "client.ts" },
    bundle: true, write: false, platform: "node", format: "esm", target: "es2022",
    external: ["bufferutil", "utf-8-validate"],
    banner: { js: "import { createRequire as __cr } from 'node:module'; const require = __cr(import.meta.url);" },
    tsconfigRaw: { compilerOptions: { target: "ES2022", useDefineForClassFields: true } },
    logLevel: "error",
  });
  writeFileSync(file, result.outputFiles[0].text);
  process.on("exit", () => rmSync(dir, { recursive: true, force: true }));
  await import(pathToFileURL(file).href);
} catch (error) {
  rmSync(dir, { recursive: true, force: true });
  console.error(error);
  process.exit(1);
}
