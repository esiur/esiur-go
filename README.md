# Esiur for Go

[![CI](https://github.com/esiur/esiur-go/actions/workflows/ci.yml/badge.svg)](https://github.com/esiur/esiur-go/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/esiur/esiur-go.svg)](https://pkg.go.dev/github.com/esiur/esiur-go)

Go implementation of Esiur v3, a distributed resource framework for real-time properties,
asynchronous function invocation and events over the Esiur EP protocol. It is a port of
[esiur-ts](https://github.com/esiur/esiur-ts) (following the layering of
[esiur-python](https://github.com/esiur/esiur-python)) and must stay wire-compatible with
[esiur-dotnet](https://github.com/esiur/esiur-dotnet).

```
go get github.com/esiur/esiur-go
```

> **Status: alpha.** The wire data layer, packets, connections over WebSocket and TCP, **remote
> resources** (attach, read properties, call functions, write properties, events), **hosting**
> (`resource.Warehouse`, `ep.Server`) and **authentication and encryption** (password login,
> AES-GCM records) exist and interoperate with esiur-ts in both directions.
>
> **Compatibility:** interoperability is tested against a real esiur-ts client and server
> (`ep/interop_test.go`, run when Node and an esiur-ts checkout are available). It has **not** yet
> been verified against esiur-dotnet.

## Port status

| Layer | Status |
| --- | --- |
| TDU framing, parser limits (`data`) | Done |
| Dynamic values, typed lists/maps/tuples, group-varint integer arrays, Tru | Done, byte-identical to esiur-ts on its 58 value vectors |
| TypeDefs: indexed structures, `TypeDefInfo` and member infos, signatures, records, enums, `TypeRegistry` | Done, byte-identical to esiur-ts on its TypeDef, signature and name64 vectors |
| EP packets (`packet`) | Done; compose and parse match esiur-ts on every header byte, every truncation and the edge cases |
| `ep.Connection`: anonymous handshake (both roles), request/reply correlation, progress/warning/chunk replies, notifications, limits exchange, the `Features` header (`RemoteFeatures`, `Supports`), answering `KeepAlive` | Done. Not yet: reconnect, sending keep-alives |
| Remote resources (`ep.RemoteResource`): attach/get, TypeDef fetching, property snapshots and notifications, calls, writes, ref-counted event subscriptions, resource references (including cycles) | Done. Not yet: streaming functions, historical replay, reattach, TypeDef sync, records/enums from a peer's TypeDefs |
| Hosting (`resource`): `Base`, `Property[T]`, `Event[T]`, exported methods, `Instance`, `Warehouse`, `MemoryStore`, permissions managers | Done. Not yet: static functions, historical members, persistent stores |
| Server-side handlers: attach, detach, link lookup, TypeDef by id / by resource, invoke, set property, subscribe, unsubscribe, TerminateExecution (cancels any call in progress) | Done. Answered `NotImplemented`: reattach, TypeDef sync, query, create/delete/move, streams, journal |
| Tensors: `data.Tensor[E]`, `data.TensorType`, `data.T.Tensor`, Float16, BFloat16, Float8E4M3 and Float8E5M2 elements, the well-known `data.QuantizedTensor` record, packed lists of `float32`/`float64`, declared shapes checked on properties, arguments, events and return values, arguments and return values above the limits leased (`ep.TensorLease`) | Done, checked against the shared `tensor-v1.json` vectors and a live esiur-ts peer. Not yet: casting a slice to a declared tensor, the JSON form |
| Region updates: `Instance.ModifiedRegion`, `resource.RegionStore`, `PropertyRegionModified` on both sides | Done, both directions against esiur-ts. A proxy that misses an update detaches and attaches again (no reattach yet). No journal, so regions are not recorded |
| Protocol version 2 and 16-bit member indexes | Done. A peer that states another version, or none, is refused in the handshake |
| Transports: WebSocket (subprotocol `EP`, via `github.com/coder/websocket`) and TCP, client and server | Done. HTTP long-poll not started |
| Authentication: `password-sha3-v1` in all three modes | Done, both directions against esiur-ts |
| Encryption: `aes-gcm` (AES-256-GCM records, HKDF-SHA256 keys) | Done, both directions against esiur-ts. Not yet: address-bound mode |

## Go mapping

The Go type of a value picks its wire type, the way esiur-dotnet does:

| Go | Wire |
| --- | --- |
| `nil`, `bool` | Null, True/False |
| `int`, `int64`; `int8/16/32` | narrowest signed width up to the type's own |
| `uint`, `uint8/16/32/64` | narrowest unsigned width up to the type's own |
| `float64`, `float32` | Int8/16/32 when whole, else Float32 when exact, else Float64; NaN/Inf is one token |
| `string`, `[]byte` | String (UTF-8), RawData |
| `time.Time` | DateTime (100 ns ticks, UTC) |
| `data.UUID`, `data.Decimal`, `data.Int128`, `data.UInt128`, `data.Char16` | UUID, Decimal128, Int128, UInt128, Char16 |
| `[]any`, `data.Map` | List, Map (self-describing; `Map` keeps order) |
| `[]T`, `map[K]V` | TypedList\<T\>, TypedMap\<K,V\> (keys sorted); `[]float32` and `[]float64` are one packed block of little-endian elements |
| `*data.Tensor[E]` (`Shape []int`, `Data []E`) | Tensor: a descriptor, then the raw little-endian elements. Decodes to the `*data.Tensor[E]` of its element type, `E` being `bool`, an integer of 8 to 64 bits, `float32`, `float64`, `data.Float16`, `data.BFloat16`, `data.Float8E4M3` or `data.Float8E5M2` |
| `data.QuantizedTensor`, `*data.QuantizedTensor` | The well-known record `Esiur.QuantizedTensor` (TypeDef `0xFFFFFFFFFFFFFF01`, `data.T.QuantizedTensor`; the pointer is its nullable form). Built in, so it needs no registry and decodes from any peer |
| `data.TypedList`, `data.TypedMap`, `data.TypedTuple` | typed values with explicit Trus (`data.T.I32`, `data.T.List(...)`) |
| `data.Tru`, `*data.TypeDefInfo` | TRU, TypeDef |
| registered struct / named integer | record / enum (`TypeRegistry.RegisterRecord`, `RegisterEnum`) |
| hosted resource, `*ep.RemoteResource` | resource reference |

Decoding gives each fixed-width number the Go type of its wire width (`int8`, `uint32`, …),
lists `[]any`, maps `data.Map`, typed lists a slice of the element type (`[]int32`,
`[]string`, …) and typed maps a Go map. `data.As[T](v)` and `data.Convert` turn a decoded value
into the Go type you want.

## Hosting resources

```go
type Greeter struct {
	resource.Base
	Visits resource.Property[int32]
	Label  resource.Property[string] `esiur:"label,readonly"`
	Ping   resource.Event[string]
	Tick   resource.Event[string]    `esiur:",auto"` // pushed to every attached peer
}

func (g *Greeter) Greet(name string) string { // exported as "greet"
	g.Visits.Set(g.Visits.Get() + 1)
	g.Ping.Emit("greeted " + name)
	return "Hi " + name
}

w := resource.NewWarehouse(nil)
w.RegisterPermissions(security.AllowAll{}) // without a manager, peers cannot write
w.Put(ctx, "sys", resource.NewMemoryStore())
w.Put(ctx, "sys/greeter", &Greeter{})
w.Open(ctx)
server := ep.NewServer(w, ep.ServerConfig{})
server.ListenWebSocket("127.0.0.1:51018") // or ListenTCP; Server is also an http.Handler
```

Exported `Property` and `Event` fields are the properties and events, indexed in declaration
order (embedded structs first). Exported methods are the functions, indexed in name order. A
method may take a `context.Context` first (`ep.ConnectionFrom(ctx)` is the caller) and return a
value, an error, or both. Peers address members by index, so add or remove them only together
with their clients. Names are lower camel case by default; an `esiur:"name"` tag renames a field,
and `FunctionNames() map[string]string` renames methods. By default a peer may attach, read and
call but not write; register a `security.PermissionsManager` to decide otherwise.

### Tensors and region updates

```go
type Model struct {
	resource.Base
	Weights resource.Property[*data.Tensor[float32]] `tensor:"[2,3]"`
	Batch   resource.Property[*data.Tensor[float32]] `tensor:"[*,4]"` // * is a free dimension
}

m.Weights.Set(&data.Tensor[float32]{Shape: []int{2, 3}, Data: []float32{0.5, 0.25, 1, 2, 3, 4}})

// Change one row in place, then send only that row.
weights := m.Weights.Get()
copy(weights.Data[3:6], []float32{7, 7, 7})
m.Instance().ModifiedRegion("weights", []int{1, 0}, []int{1, 3})
```

A tensor travels as its raw little-endian elements after a small header. The Go type gives the
element type and the `tensor` tag the shape; without the tag a member takes any rank. A member
of the interface type `data.AnyTensor` holds a tensor of any element type (its tag is then the
whole type, `tensor:"Float32[2,3]"`), and `data.TensorData[float32](value)` reads a tensor that
arrived as a dynamic value, as from a proxy. A method declares the shapes of its arguments and
results with `FunctionTypes() map[string]resource.Signature`. A tensor that does not fit its declaration is
refused where it is assigned, passed or returned (``Property `weights` is declared
Tensor<Float32>[2,3] and cannot hold Tensor<Float32>[2,4].``): `Property.Set` and `Event.Emit`
panic with a `*data.TensorDeclarationError`, and `Property.TrySet` returns it.

On a proxy, a region update is written into the tensor the proxy holds, so the elements of a
tensor read from `RemoteResource.Get` can change while you look at them: read them inside
`RemoteResource.View`, or `Copy` the tensor. A proxy that missed an update notices on the next
region update, detaches and attaches again, and then holds the current tensor.

### Leased arguments and results

A tensor argument or return value above the peer's limits (4 MiB by default) travels as a head and
is read by the receiver in chunks (`docs/tensor-arguments.md` of esiur-dotnet). By default nothing
changes in your code: a method receives its arguments loaded, and a caller receives the result
loaded. To read only part of a large tensor, take the handle:

```go
// FirstRow takes the handle instead of the loaded tensor and reads one row from the caller.
func (e *Encoder) FirstRow(ctx context.Context, batch *ep.TensorLease[float32]) (*data.Tensor[float32], error) {
	return batch.Region(ctx, []int{0, 0}, []int{1, 768})
}

result, err := model.InvokeLeased(ctx, "encode", images) // a handle where the result was leased
if handle, ok := result.(*ep.TensorLease[float32]); ok {
	defer handle.Release() // ends the lease on the node
	top, err := handle.Region(ctx, []int{0, 0}, []int{16, 768})
}
```

`Load(ctx, progress)` reads a whole handle. A node loads at most `MaximumArgumentLoad` (256 MiB)
of leased arguments per connection and a caller `MaximumResultLoad` (256 MiB) per result
(`ep.LeaseConfig` in `ep.Config`); `Signature.MaximumBytes` bounds one argument, refused before any
read. Across all connections of a process the warehouse bounds the leased arguments of the calls
in progress (`Warehouse.SetMaximumArgumentLoad`) and the result leases
(`Warehouse.SetMaximumLeasedBytes`), 1 GiB each by default; 0 is no bound. A handle belongs to the session it came from, and a result handle that is never released
ends after `LeaseIdleTimeout` (60 s) on the node. A lease is a snapshot: every read of it gives
the bytes the tensor had when it was leased. `LeaseConfig.LeaseCopies` says how the owner keeps
that: `ep.LeaseCopiesResults` (the zero value) copies a result when it is leased and serves an
argument by reference, `ep.LeaseCopiesAll` copies arguments too, and `ep.LeaseCopiesNone` copies
nothing, for a node whose functions return tensors nothing else can change. Events are not leased: an event whose argument a
subscriber's limits refuse is skipped for that subscriber (`Connection.OnEventRefused`).

### FP8 and quantized tensors

`data.Float8E4M3` (OCP E4M3, largest finite 448, no infinities) and `data.Float8E5M2` (OCP E5M2)
are tensor elements of one byte, carried as their bits (`docs/tensor-quantized.md` of
esiur-dotnet). `data.Float8E4M3FromFloat64(f, saturate)` narrows a number, rounding to nearest even
once; without `saturate` an overflow becomes NaN in E4M3 and an infinity in E5M2, and with it the
largest finite value. `Float8E4M3From(float32)` uses the default rule and `.Float32()` widens
exactly; the E5M2 functions are named alike.

`data.QuantizedTensor` holds quantized values (`int8`, `uint8`, `int16`, `uint16`, `int32` or FP8,
or 4-bit values packed two to a byte) with their scale (a tensor of `Float16`, `BFloat16`,
`float32` or `float64`), zero point and `Blocks`, one block size per dimension: `nil` per tensor,
`data.QuantizedPerAxis(rank, axis)` per axis, `data.QuantizedBlocked(rank, axis, blockSize)`
blocked along one axis, or any list such as `[]uint32{128, 128}` for blocks in several
dimensions. These are the forms of ONNX `QuantizeLinear` and PyTorch, and block-wise FP8 weights.
Every Esiur library has it built in. It is checked where it meets a member (`Validate`): a sender
checks a record that is the value itself, and a receiver every record in the value, inside lists,
maps, tuples and other records too. `Dequantize`
gives a `*data.Tensor[float32]`. A record received under the handle API, a `*data.LeasedRecord`,
is made whole with `data.QuantizedTensorFromLeased(ctx, record)`.

## Using remote resources

```go
conn, err := ep.Connect(ctx, "ws://127.0.0.1:51018", ep.Config{}) // also tcp://, ep://, eps://
greeter, err := conn.Get(ctx, "sys/greeter")
greeter.Value("visits")                            // cached, kept up to date by the peer
reply, err := greeter.Invoke(ctx, "greet", "Ahmed") // a remote call
err = greeter.Set(ctx, "label", "hi")               // a remote write
greeter.OnProperty("visits", func(v any) { ... })
stop, err := greeter.OnEvent(ctx, "ping", func(v any) { ... }) // subscribes on first listener
```

Listeners run one at a time, in order, on a goroutine of the connection; they may call back
into the connection.

## Authentication and encryption

```go
// A server hosting the account alice and proving its own identity as "server".
auth, _ := security.NewStaticPasswordProvider(
	map[string]string{"alice": "wonderland"}, map[string]string{"server": "srv-secret"}, "server")
server := ep.NewServer(w, ep.ServerConfig{DenyAnonymous: true, AuthenticationProvider: auth,
	EncryptionProviders: []security.EncryptionProvider{security.AesGcm{}}})

// A client logging in as alice, with AES-256-GCM records after the handshake.
clientAuth, _ := security.NewStaticPasswordProvider(nil, map[string]string{"alice": "wonderland"}, "alice")
conn, err := ep.Connect(ctx, url, ep.Config{
	AuthenticationMode: packet.AuthInitializerIdentity, // or AuthResponderIdentity, AuthDualIdentity
	EncryptionMode:     packet.EncryptWithSessionKey,
	AuthenticationProvider: clientAuth, Identity: "alice",
})
```

Implement `security.PasswordStore` to back accounts with your own storage, or
`security.AuthProvider` for another protocol.

## Packages

| Package | Contents |
| --- | --- |
| `data` | TDUs, Trus, composer and parser, typed collections, indexed structures, TypeDefs, registry |
| `packet` | EP and authentication packets and their enums |
| `core` | wire errors (`core.Error`, error types and exception codes) |
| `security` | authentication sessions and providers, `password-sha3-v1`, AES-GCM, permissions |
| `resource` | hosted resources, `Property`/`Event`, `Instance`, `Warehouse`, stores, `TypeDef` |
| `ep` | `Connection`, `RemoteResource`, `Server`, sockets |

`examples/server` and `examples/client` are a runnable pair, and so are the two in `examples/infer`,
a function that takes several tensors.

## Tests

```
go test ./...
```

The vector tests compare against fixtures generated from esiur-ts (shared with esiur-python and
regenerated by its `tools/gen-*.mjs`). `data/testdata/tensor-v1.json` is a copy of
`test/conformance/fixtures/tensor-v1.json` in esiur-ts, the vector set every Esiur library reads. The interop tests in `ep` start a real esiur-ts server and
client from `tools/ts-test-*.mjs`; set `ESIUR_TS_PATH` if esiur-ts is not checked out next to this
repository (it needs `npm install` there).

## License

MIT
