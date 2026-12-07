// Runs a real esiur-ts client against the large tensor of a server (the interop tests start a Go
// Server with sys/large and run this against it). The esiur-ts SOURCE is bundled with esbuild, as
// in ts-test-client.mjs.
//
// It prints one JSON object per line: {"phase":"attached", ...} once it has read, loaded and
// written the tensor, then waits for a line on stdin and prints {"phase":"final", ...} after the
// server has changed the tensor on its own. Elements are reported as the hexadecimal of their
// little-endian bytes.
// Usage: node tools/ts-tensor-client.mjs <port> [path-to-esiur-ts] [options-json]
// options: {maximumAllocationSize} (the parser limit this client advertises), {tensorChunkSize,
// maximumTensorSize} (the connection options of those names).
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
import { t } from "${root}/src/data/descriptors.ts";
import { Tensor } from "${root}/src/data/Tensor.ts";

const options = ${JSON.stringify(options)};
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const print = (value) => console.log(JSON.stringify(value));
const failure = (e) => ({ type: e?.type ?? null, code: e?.code ?? null, message: String((e && e.message) ?? e) });
const hex = (tensor) => tensor instanceof Tensor
  ? Buffer.from(tensor.data.buffer, tensor.data.byteOffset, tensor.data.byteLength).toString("hex") : null;
const describe = (tensor) => tensor instanceof Tensor ? tensor.toString() : null;
const refused = async (action) => {
  try { await action(); return { message: "no error" }; } catch (e) { return failure(e); }
};
const until = async (condition) => {
  for (let i = 0; i < 500 && !condition(); i++) await sleep(10);
  return condition();
};

const warehouse = new Warehouse();
if (options.maximumAllocationSize != null)
  warehouse.configuration.parser.maximumAllocationSize = options.maximumAllocationSize;
let connection;
try {
  connection = await EpConnection.connect("ws://127.0.0.1:${port}", warehouse, {
    tensorChunkSize: options.tensorChunkSize,
    maximumTensorSize: options.maximumTensorSize,
  });
} catch (e) {
  print({ phase: "error", message: failure(e).message });
  process.exit(0);
}
const large = await connection.get("sys/large");
const weights = large.typeDef.getPropertyByName("weights").index;
const changes = [];
large.propertyModified.add((change) => {
  if (change.index !== weights) return;
  changes.push({
    age: Number(change.age),
    offset: change.regionOffset ? [...change.regionOffset] : null,
    region: change.region ? describe(change.region.value) : null,
    head: change.head ? change.head.toString() : null,
  });
});

const out = { phase: "attached" };
// The attach: a head and no elements.
const head = large.getTensorHead("weights");
out.head = head ? { type: head.toString(), shape: [...head.shape], bytes: head.byteLength } : null;
out.unloaded = large.weights === null;
out.plain = describe(large.plain);
out.plainHead = large.getTensorHead("plain") === null;

// A region of the unloaded tensor.
const row = await large.getRegion("weights", [3, 0], [1, 256]);
out.region = { type: describe(row), elements: hex(row) };
out.stillUnloaded = large.weights === null && large.getTensorHead("weights") !== null;
out.outside = await refused(() => large.getRegion("weights", [63, 0], [2, 256]));

// The whole tensor, in chunks.
const progress = [];
const loaded = await large.loadTensor("weights", { onProgress: (done, total) => progress.push([done, total]) });
out.loaded = { type: describe(loaded), elements: hex(loaded), same: large.weights === loaded };
out.progress = progress;
out.headAfterLoad = large.getTensorHead("weights") === null;

// A region write: the reply is its revision, and it comes back as a region update.
const ageBefore = large.getResourcePropertyAge(weights);
const written = new Tensor(t.f32, [1, 256], Float32Array.from({ length: 256 }, (_, i) => 1000 + i));
changes.length = 0;
const revision = Number(await large.setRegion("weights", [5, 0], written));
out.write = { ageBefore, revision, arrived: await until(() => large.getResourcePropertyAge(weights) === revision) };
out.write.changes = [...changes];
out.write.row = hex(large.weights.copyRegion([5, 0], [1, 256]));

// A conditional write: with the age of the copy it is taken, with an older one it is refused.
const second = new Tensor(t.f32, [1, 256], new Float32Array(256).fill(3));
const conditional = Number(await large.setRegion("weights", [6, 0], second, { baseAge: revision }));
await until(() => large.getResourcePropertyAge(weights) === conditional);
out.conditional = { revision: conditional, age: large.getResourcePropertyAge(weights) };
out.conflict = await refused(() => large.setRegion("weights", [7, 0], second, { baseAge: revision }));

// Refusals: a property that is not region writable, and the resource's own say.
out.notWritable = await refused(() =>
  large.setRegion("plain", [0, 0], new Tensor(t.f32, [1, 3], new Float32Array([1, 2, 3]))));
const refusedRow = new Tensor(t.f32, [1, 256], new Float32Array(256).fill(-1));
out.resourceRefuses = await refused(() => large.setRegion("weights", [8, 0], refusedRow));
out.ageAfterRefusals = large.getResourcePropertyAge(weights);
print(out);

await new Promise((resolve) => {
  process.stdin.once("data", resolve);
  process.stdin.resume();
});
await sleep(300);
print({
  phase: "final",
  age: large.getResourcePropertyAge(weights),
  elements: hex(large.weights),
});
connection.close();
process.exit(0);
`;

const dir = mkdtempSync(join(tmpdir(), "esiur-tensor-client-"));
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
