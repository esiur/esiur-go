// Starts a real esiur-ts EpServer (WebSocket) for the interop tests: it bundles the esiur-ts SOURCE
// with esbuild, serves two resources (sys/greeter, sys/other) that refer to each other and one with a
// tensor property (sys/model), prints {"port": ..., "greeterId": ..., "otherId": ...} on one
// line, and runs until stdin closes. sys/large has a tensor that is larger than the limits the
// interop tests give a client, and takes region writes. sys/model also has functions that take
// and return tensors above the limits, which are leased. sys/quant has FP8 and QuantizedTensor
// members.
// Usage: node tools/ts-test-server.mjs [path-to-esiur-ts] [options-json]
// options: {inlineTensorLimit} (the EpServer option of that name).
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const root = resolve(process.argv[2] ?? "../esiur-ts").replaceAll("\\", "/");
const options = JSON.parse(process.argv[3] ?? "{}");
const { build } = await import(pathToFileURL(resolve(root, "node_modules/esbuild/lib/main.js")).href);

const entry = /* ts */ `
import { EpServer } from "${root}/src/protocol/EpServer.ts";
import { Warehouse } from "${root}/src/resource/Warehouse.ts";
import { MemoryStore } from "${root}/src/stores/MemoryStore.ts";
import { Resource } from "${root}/src/resource/Resource.ts";
import { Export, AutoDelivered, RegionWritable, event, type EventSource } from "${root}/src/resource/decorators.ts";
import { t } from "${root}/src/data/descriptors.ts";
import { Tensor } from "${root}/src/data/Tensor.ts";
import { Ruling } from "${root}/src/security/permissions/Ruling.ts";
import { PasswordAuthenticationProvider, IdentityPassword, PasswordHash } from "${root}/src/security/providers/index.ts";
import { AesEncryptionProvider } from "${root}/src/security/cryptography/AesEncryptionProvider.ts";
import { stringToBytes } from "${root}/src/data/DC.ts";
import { TruIdentifier } from "${root}/src/data/TruIdentifier.ts";
import { QuantizedTensor } from "${root}/src/resource/QuantizedTensor.ts";

// Writing a property is denied unless a permissions manager allows it; this one allows everything.
class AllowAll {
  managerCategory = "permissions" as const;
  settings = undefined;
  applicable() { return Ruling.Allowed; }
  initialize() { return true; }
}

// Password accounts: clients log in as alice/wonderland; this node proves itself as server/srv-secret.
class Accounts extends PasswordAuthenticationProvider {
  hosted = new Map([["alice", PasswordAuthenticationProvider.createCredential(stringToBytes("wonderland"))]]);
  secrets = new Map([["server", stringToBytes("srv-secret")]]);
  getHostedAccountCredential(identity) { return this.hosted.get(identity) ?? new PasswordHash(); }
  getSelfIdentityAndCredential() { return new IdentityPassword("server", this.secrets.get("server")); }
  getSelfCredential(identity) { return this.secrets.get(identity) ?? null; }
}

class Greeter extends Resource {
  @Export(t.i32) accessor visits = 0;
  @Export(t.string) accessor label = "hello";
  @Export(t.resource) accessor partner: Resource | null = null;
  @Export(t.string) ping: EventSource<string> = event<string>();
  @Export(t.string) @AutoDelivered() tick: EventSource<string> = event<string>();

  @Export(t.string, [t.string]) greet(name: string): string {
    this.visits++;
    return "Hi " + name;
  }
  @Export(t.void, [t.string]) firePing(message: string): void {
    this.ping.emit(message);
  }
  @Export(t.void, [t.string]) fireTick(message: string): void {
    this.tick.emit(message);
  }
  @Export(t.list(t.i32), [t.i32]) range(count: number): number[] {
    return Array.from({ length: count }, (_, i) => i);
  }
  @Export(t.resource, [t.resource]) echo(resource: Resource): Resource {
    return resource;
  }
  @Export(t.i32, [t.i32, t.i32]) add(a: number, b: number): number {
    return a + b;
  }
  @Export(t.void) fail(): void {
    throw new Error("boom");
  }
}

// A tensor property that is replaced whole (reset) and changed in part (fillRow).
class Model extends Resource {
  @Export(t.tensor(t.f32, [2, 3])) accessor weights = Model.initial();
  @Export(t.list(t.f32)) accessor levels = [1.5, 2.5];

  static initial(): Tensor {
    return new Tensor(t.f32, [2, 3], new Float32Array([0.5, 0.25, 1, 2, 3, 4]));
  }
  @Export(t.void) reset(): void {
    this.weights = Model.initial();
  }
  @Export(t.void, [t.i32, t.f32]) fillRow(row: number, value: number): void {
    (this.weights.data as Float32Array).fill(value, row * 3, row * 3 + 3);
    this.instance!.modifiedRegion("weights", [row, 0], [1, 3]);
  }
  @Export(t.tensor(t.f32), [t.tensor(t.f32)]) double(input: Tensor): Tensor {
    return new Tensor(t.f32, input.shape, Float32Array.from(input.data as Float32Array, (v) => v * 2));
  }
  @Export(t.tensor(t.i16, [null]), [t.i32]) count(length: number): Tensor {
    return new Tensor(t.i16, [length], Int16Array.from({ length }, (_, i) => i));
  }
  // Tensors above the limits as arguments and results (docs/tensor-arguments.md): a sum, a
  // tensor whose element i is i, a weighted sum of three, one region read through a handle, and
  // a handle returned to its owner.
  @Export(t.f64, [t.tensor(t.f32)]) sum(input: Tensor): number {
    let total = 0;
    for (const v of input.data as Float32Array) total += v;
    return total;
  }
  @Export(t.tensor(t.f32), [t.i32, t.i32]) make(rows: number, columns: number): Tensor {
    return new Tensor(t.f32, [rows, columns], Float32Array.from({ length: rows * columns }, (_, i) => i));
  }
  @Export(t.f64, [t.tensor(t.f32), t.tensor(t.f32), t.tensor(t.f32)]) three(a: Tensor, b: Tensor, c: Tensor): number {
    return this.sum(a) + 1000 * this.sum(b) + 1000000 * this.sum(c);
  }
  @Export(t.f64, [t.tensor(t.f32)], { arguments: [{ lease: true }] }) async corner(input: { getRegion(o: number[], s: number[]): PromiseLike<Tensor> }): Promise<number> {
    const region = await input.getRegion([1, 1], [1, 2]);
    const data = region.data as Float32Array;
    return data[0] + data[1];
  }
  @Export(t.tensor(t.f32), [t.tensor(t.f32)], { arguments: [{ lease: true }] }) keep(input: unknown): unknown {
    return input;
  }
  // Flips the sign bit of each BFloat16 element and leaves the other bits as they came.
  @Export(t.tensor(t.bf16), [t.tensor(t.bf16)]) negate(input: Tensor): Tensor {
    return new Tensor(t.bf16, input.shape, Uint16Array.from(input.data as Uint16Array, (v) => v ^ 0x8000));
  }
}

// A tensor above the limits of a small client (64 x 256 Float32, 65536 bytes) that takes region
// writes, and one that does not. Element i of weights starts as i / 4.
class Large extends Resource {
  @Export(t.tensor(t.f32, [64, 256])) @RegionWritable() accessor weights = Large.initial();
  @Export(t.tensor(t.f32, [2, 3])) accessor plain = new Tensor(t.f32, [2, 3], new Float32Array(6));

  static initial(): Tensor {
    return new Tensor(t.f32, [64, 256], Float32Array.from({ length: 64 * 256 }, (_, i) => i / 4));
  }
  @Export(t.void) reset(): void {
    this.weights = Large.initial();
  }
  // The node's own elements of one row, and the revision of the property.
  @Export(t.tensor(t.f32, [256]), [t.i32]) row(row: number): Tensor {
    return new Tensor(t.f32, [256], (this.weights.data as Float32Array).slice(row * 256, row * 256 + 256));
  }
  @Export(t.i32) age(): number {
    return Number(this.instance!.getAge(0));
  }
  @Export(t.void, [t.i32, t.f32]) fillRow(row: number, value: number): void {
    (this.weights.data as Float32Array).fill(value, row * 256, row * 256 + 256);
    this.instance!.modifiedRegion("weights", [row, 0], [1, 256]);
  }
  // The resource's say in a region write: a region that starts with -1 is refused.
  onRegionWriting(_name: string, region: { value: Tensor }): void {
    if ((region.value.data as Float32Array)[0] === -1) throw new Error("Not today.");
  }
}

// The well-known record Esiur.QuantizedTensor (docs/tensor-quantized.md, "Live exchange"): an FP8
// tensor property, a QuantizedTensor property, and a function that returns its record with
// every FP8 element of the values negated (only the sign bit changes) and the scale doubled.
class Quant extends Resource {
  @Export(t.tensor(t.f8e4m3, [2, 2])) accessor weights = new Tensor(t.f8e4m3, [2, 2], new Uint8Array([0x38, 0xc0, 0x30, 0x7e]));
  @Export(t.nullable(t.quantizedTensor)) accessor record: QuantizedTensor | null = new QuantizedTensor({
    Scale: new Tensor(t.f32, [], new Float32Array([0.5])),
    Values: new Tensor(t.f8e5m2, [5], new Uint8Array([0x3c, 0x7e, 0x80, 0x7b, 0x01])),
  });

  @Export(t.quantizedTensor, [t.quantizedTensor]) requantize(q: QuantizedTensor): QuantizedTensor {
    const values = q.Values as Tensor;
    const scale = q.Scale as Tensor;
    const fp8 = values.element === TruIdentifier.Float8E4M3 || values.element === TruIdentifier.Float8E5M2;
    return new QuantizedTensor({
      Axis: q.Axis, BlockSize: q.BlockSize, Packing: q.Packing, Width: q.Width, ZeroPoint: q.ZeroPoint,
      Values: fp8 ? new Tensor(values.element, values.shape, Uint8Array.from(values.data as Uint8Array, (v) => v ^ 0x80)) : values,
      Scale: new Tensor(t.f32, scale.shape, Float32Array.from(scale.data as Float32Array, (v) => v * 2)),
    });
  }
}

const warehouse = new Warehouse();
warehouse.registerManager(new AllowAll() as never, true);
warehouse.registerAuthenticationProvider(new Accounts());
warehouse.registerEncryptionProvider(new AesEncryptionProvider());
await warehouse.put("sys", new MemoryStore());
const greeter = await warehouse.put("sys/greeter", new Greeter());
const other = await warehouse.put("sys/other", new Greeter());
await warehouse.put("sys/model", new Model());
await warehouse.put("sys/large", new Large());
await warehouse.put("sys/quant", new Quant());
await warehouse.open();
// Two resources that refer to each other.
greeter.partner = other;
other.partner = greeter;
const server = await EpServer.listen({ port: 0, host: "127.0.0.1", warehouse, inlineTensorLimit: ${Number(options.inlineTensorLimit ?? 0)} });
console.log(JSON.stringify({ port: server.port, greeterId: greeter.instance!.id, otherId: other.instance!.id }));

process.stdin.resume();
process.stdin.on("end", async () => {
  await server.close();
  process.exit(0);
});
`;

const dir = mkdtempSync(join(tmpdir(), "esiur-server-"));
const file = join(dir, "server.mjs");
try {
  const result = await build({
    stdin: { contents: entry, resolveDir: root, loader: "ts", sourcefile: "server.ts" },
    bundle: true, write: false, platform: "node", format: "esm", target: "es2022",
    // ws is CommonJS and optionally requires native add-ons; the bundle needs a `require`.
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
  throw error;
}
