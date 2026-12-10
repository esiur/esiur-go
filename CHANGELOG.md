# Release notes

## Unreleased

- **`BFloat16` tensor elements** (`docs/tensor-bfloat16.md` of esiur-dotnet). A new element type,
  TRU `0x19` (`data.TruBFloat16`), two bytes: the upper half of a `float32` bit pattern.
  `data.BFloat16` is the element (a `uint16` of bits, beside `data.Float16`) and `data.T.BF16` the
  descriptor; `BFloat16From` and `BFloat16FromFloat64` round to nearest even, once, and
  `.Float32()` widens exactly. The bits travel unchanged and are never converted to another
  element type. Like `Float16` it is valid only as a tensor element. Part of the protocol version
  2 baseline: a peer from an earlier preview rejects it.
- **Tensors above the limits as arguments and return values** (`docs/tensor-arguments.md` of
  esiur-dotnet). A tensor argument or return value that the peer's limits refuse, or that passes
  `Config.InlineTensorLimit`, travels as a head and is served by a *lease*: the receiver reads it
  in chunks with the new request `GetLeaseRegion` (0x7), and either side ends it with the new
  notification `LeaseEnded` (0xC). A result that holds a head is answered with the new ending
  reply `Leased` (0x3). New exception codes `core.LeaseNotFound` (48) and `core.TransferFailed`
  (49). A head may be an argument, the result, or a field or element of a record or tuple that is
  one; anywhere else it is answered `ParseError` and never closes the connection.
- **Call requests.** `InvokeFunction`, `StaticCall` and `ProcedureCall` end in a new item,
  `Leases`: the lease ids of the heads in the arguments, or `Null`. The arguments are a positional
  list or a `TypedMap<UInt8, Dynamic>` by argument index, which a node now reads too
  (`Connection.InvokeWith` sends it from a `map[uint8]any`); a bare value or a dynamic `Map` is
  answered `ParseError`. A caller checks the peer's allocation limit as well as its packet limit,
  and an inline argument above the allocation limit is answered `ParserLimitExceeded` instead of
  `ParseError`.
- **Loading and handles.** A node loads leased arguments before the method runs, and a caller
  loads a leased result, both in chunks within `LeaseReadWindow`. The handle API takes the lease
  instead: a method parameter of type `*ep.TensorLease[E]`, `Connection.InvokeLeased`,
  `StaticCallLeased`, `RemoteResource.InvokeLeased`, or `CallOptions{Leased: true}`.
  `*ep.TensorLease[E]` has `LeaseID`, `Head`, `Region(ctx, offset, size)`, `Load(ctx, progress)`
  and `Release`; `ep.AnyTensorLease` and `ep.TensorLeaseOf[E]` hold and type one, and a record
  whose Go type cannot hold a handle comes back as a `*data.LeasedRecord`. A handle sent back to
  its owner moves no elements. `resource.Signature.MaximumBytes` refuses a larger leased argument
  before any read. A pure client with no warehouse serves the leases of its arguments.
- **Settings**, in `ep.LeaseConfig`, embedded in `ep.Config`: `MaximumArgumentLoad`,
  `MaximumResultLoad` and `MaximumLeasedBytes` (256 MiB each), `MaximumLeases` (1024),
  `LeaseIdleTimeout` (60 s), `MaximumPendingLeaseReads` (64), `LeaseCopies` (`LeaseCopiesResults`),
  `LeaseReadWindow` (4) and `LeaseStallTimeout` (30 s). In a `Config` 0 is the default and a
  negative value no bound (or never); `Connection.LeaseSettings` and `SetLeaseSettings` read and
  change what a connection applies, where 0 is no bound. `Warehouse.SetMaximumLeasedBytes` bounds
  the process (1 GiB by default; 0 is no bound). `Config.InlineTensorLimit` now applies to
  arguments and results, on clients as on nodes.
- **A process bound on argument loads** (`docs/review-follow-ups.md` of esiur-ts, item 3).
  `Warehouse.MaximumArgumentLoad`, set with `SetMaximumArgumentLoad` (1 GiB by default,
  `resource.DefaultProcessMaximumArgumentLoad`; 0 or a negative value is no bound), bounds the
  leased arguments being loaded or held by the calls in progress on every connection of the
  warehouse, beside each connection's `MaximumArgumentLoad`; `Warehouse.ArgumentLoad` reads the
  count. A call alone above it is answered Management `ParserLimitExceeded` before any read (``The
  leased arguments of the call are N bytes, above maximumArgumentLoad of this process (M).``; a
  call above both bounds gets the connection's message). A call that fits alone but not beside
  the others waits, after its connection admitted it and still counted by it, in one queue for
  all the connections, first come first served, and is answered Management `Timeout` after its
  connection's `LeaseStallTimeout`, counted once over both waits. A closing connection's calls
  leave both counts. **Changed default:** the process bound on result leases,
  `Warehouse.MaximumLeasedBytes`, is 1 GiB by default (`resource.DefaultProcessMaximumLeasedBytes`);
  it was unset. Call `SetMaximumLeasedBytes(0)` and `SetMaximumArgumentLoad(0)` for no process
  bound.
- **A lease is a snapshot** (`docs/pre-freeze-changes.md` of esiur-ts). Every read of a lease
  gives the bytes the tensor had when it was leased. `LeaseConfig.LeaseCopies` and
  `LeaseSettings.LeaseCopies` are an `ep.LeaseCopies`, no longer a `bool`: `LeaseCopiesResults`
  (the zero value and the default) copies a result lease when it is registered and serves an
  argument lease by reference, `LeaseCopiesAll` copies both, and `LeaseCopiesNone` copies neither.
  **Breaking:** `LeaseCopies: true` becomes `LeaseCopies: ep.LeaseCopiesAll`. A configuration
  that left the field out served every lease by reference and now copies result leases; set
  `ep.LeaseCopiesNone` to keep the old behaviour, on a node whose functions return tensors that
  nothing else can change. A node that gets its own result lease back gets the leased copy.
- **Events above the limits are refused on the sender.** An event argument the peer's limits
  refuse skips that connection, is reported to `Connection.OnEventRefused` and counted in
  `Metrics().RefusedEvents`; the other subscribers receive it and the receiver no longer closes the
  connection.
- **Breaking for previews.** Calls do not cross between this release and an earlier preview such
  as v0.2.0-rc.1: a node of this release answers a call request without `Leases` with
  `ParseError`, and an earlier preview answers a leased argument with `ParseError`, fails a
  `Leased` reply and answers `GetLeaseRegion` with `NotSupported`.
- **`Float8E4M3` and `Float8E5M2` tensor elements** (`docs/tensor-quantized.md` of esiur-dotnet).
  Two new element types, one byte each: TRU `0x1A` (`data.TruFloat8E4M3`) is OCP E4M3 (bias 7, no
  infinities, largest finite 448) and `0x1B` (`data.TruFloat8E5M2`) is OCP E5M2.
  `data.Float8E4M3` and `data.Float8E5M2` are the elements (named `uint8` types of bits) and
  `data.T.F8E4M3` and `data.T.F8E5M2` the descriptors. `Float8E4M3FromFloat64(f, saturate)` and
  `Float8E5M2FromFloat64` round to nearest even, once, from the `float64` itself; by default an
  overflow or an infinity becomes NaN in E4M3 and an infinity in E5M2, and `saturate` clamps to the
  largest finite value. `Float8E4M3From(float32)` uses the default rule, and `.Float32()` widens
  exactly. The bits travel unchanged and are never converted to another element type. Like
  `Float16` and `BFloat16` they are valid only as tensor elements (`TruIdentifier.IsTensorOnly`).
  An element type the tensor code does not list is now reported instead of being taken as
  `Float16`.
- **The well-known record `Esiur.QuantizedTensor`.** TypeDef ids `0xFFFFFFFFFFFFFF00` to
  `0xFFFFFFFFFFFFFFFF` are reserved for definitions built into every library
  (`data.IsWellKnownTypeDefID`, `data.WellKnownByID`); `data.QuantizedTensor` is
  `0xFFFFFFFFFFFFFF01`, a record of the quantized values and their parameters with the fields
  `Blocks []uint32`, `Packing uint8` (`QuantizedPackingInt4`, `UInt4`, `Float4E2M1`), `Scale
  AnyTensor`, `Values AnyTensor`, `Width uint32` and `ZeroPoint AnyTensor`. `Blocks` holds one
  block size per dimension (0 where one scale covers the dimension) and is `nil` per tensor;
  `data.QuantizedPerAxis(rank, axis)` and `data.QuantizedBlocked(rank, axis, blockSize)` give the
  per-axis and blocked forms, and a list such as `[]uint32{128, 128}` blocks in several
  dimensions. `Scale` is a tensor of `Float16`, `BFloat16`, `Float32` or `Float64`. It also covers
  4-bit values packed two to a byte. **Breaking for previews** (`docs/pre-freeze-changes.md` of
  esiur-ts): `Blocks` replaces `Axis *uint8` and `BlockSize uint32`, `Scale` was a
  `*Tensor[float32]`, and the definition has six fields and a new signature, so a peer with the
  seven-field record cannot exchange it. `Axis: &a` becomes `Blocks: data.QuantizedPerAxis(rank,
  a)`, and `Axis: &a, BlockSize: b` becomes `Blocks: data.QuantizedBlocked(rank, a, b)`.
  `data.T.QuantizedTensor` declares a member of it, and `TruOf` maps `QuantizedTensor`
  and `*QuantizedTensor` (nullable) to it. It is the first record this library decodes from a .NET
  or esiur-ts peer: the definition is built in, so a connection with no registry composes, decodes
  and leases it. It is written as `LocalType64`, is never fetched, and `TypeDefById` answers it
  with a fixed `TypeDefInfo`; the node now reads the id of that request as a `uint64`. A
  definition a peer sends for an id in the range is refused, and so are `RemoteType64` with such
  an id and an id with no built-in definition. `Add` and `RegisterRecord` refuse an id in the
  range and the name `Esiur.QuantizedTensor`.
- **Rule 0 of `QuantizedTensor` validation.** `Packing`, `Width` and `Blocks` are judged before
  the other rules, by the type they were sent as and then by value: an integer type of any width
  in range passes (for `Blocks`, `Null` or a typed list of one), an integer out of range is
  refused with ``QuantizedTensor `Packing` must be an integer from 0 to 255, not 300.``, and
  anything else (a float, whatever its value, a decimal, a `Bool`, a string, `Null`, a plain
  list) with the message with no tail, ``QuantizedTensor `Packing` must be an integer from 0 to
  255.`` or ``QuantizedTensor `Blocks` must be null or a list of integers from 0 to
  4294967295.``, the same in every library. A `Values` or `Scale` that is no tensor gets the
  message with no tail too. Such a record decodes, keeps its fields as decoded, is composed back
  with the bytes the refused field arrived in, and is refused with the rule's message. The
  fixture's `quantizedFields` has 29 entries (1197 in all).
- **Validation at the member boundary.** `(*QuantizedTensor).Validate` checks the shapes and
  element types of the fields, never the elements, and returns a `*data.QuantizedTensorError`
  (which unwraps to a `TensorDeclarationError`) with the rule's message; `data.ValidateQuantized`
  checks any value. It runs on a top-level record when a property is set, an event is emitted or a
  call is made, before anything is sent; a return value that fails is answered Execution
  `RuntimeException`. On receipt an argument or a written property is answered the same, a reply
  fails locally and releases its leases, an attach fails, and a `PropertyModified` or an event is
  dropped. Leased fields are checked from their heads before any load. `Dequantize` gives the
  `*Tensor[float32]` in one evaluation order (binary64, rounded once), and
  `data.QuantizedTensorFromLeased(ctx, record)` makes a `*data.LeasedRecord` taken under the
  handle API whole.
- **A nested `QuantizedTensor` is checked on receipt** (`docs/review-follow-ups.md` of esiur-ts,
  item 5; `docs/tensor-quantized.md`, "A record inside another value"). Every record in a received
  argument, written property, reply, attach reply, `PropertyModified` or event, inside a list, a
  map value, a tuple or a field of another record at any depth, is validated in the order of the
  bytes, with the same messages and outcomes as a top-level one; map keys are not walked, and a
  `QuantizedTensor` is validated, not walked. The parser counts the well-known records it decodes
  (`data.WellKnownRecordsDecoded`, `CallRequestRead.WellKnown`, `LeasedReplyRead.WellKnown`), and a
  value is walked only when the count changed while its message was decoded.
  `data.ValidateQuantizedNested` walks a value and `data.ValidateQuantizedReceived(value, nested)`
  is the check on receipt; `ValidateQuantized` stays the top-level check on send, so a function
  that returns a nested record that breaks a rule is not refused by its node, and the caller fails
  the reply. A node no longer passes such a record in an argument to its function. The fixture's
  `quantizedRejects` has 32 entries: `nested-in-list`, `nested-in-map`, `nested-in-tuple` and
  `nested-in-record` (1200 in all).
- **Breaking for previews.** An earlier preview such as v0.2.0-rc.1 rejects a tensor of `0x1A` or
  `0x1B` and cannot decode TypeDef `0xFFFFFFFFFFFFFF01`.
- **Received tensors decode in one copy** (workstream D of `docs/ml-roadmap.md` of esiur-dotnet;
  no wire change). The elements were converted one by one on every host. On a little-endian host,
  and for one-byte elements on every host, they are now copied as bytes into the new slice
  (`unsafe.Slice`); a big-endian host still converts each element, and `Bool` is still read one
  by one, since a Go `bool` must be 0 or 1. The tensor keeps its own elements, as before.
  `BenchmarkDecodeTensor` against `BenchmarkCopyTensorBytes`, the floor of allocating and copying
  the bytes (`go test ./data -run '^$' -bench Tensor`, i7-14700K, Windows 11, Go 1.27.3):

  | Tensor | Before | After | Allocate and copy |
  |---|---|---|---|
  | `Float32[1M]` (4 MiB) | 786 µs | 316 µs | 240 µs |
  | `Int8[8M]` (8 MiB) | 1 874 µs | 820 µs | 486 µs |
  | `Float64[1M]` (8 MiB) | 1 163 µs | 845 µs | 477 µs |
  | `Int16[4M]` (8 MiB) | 2 495 µs | 873 µs | 484 µs |

  The rest of "After" is the zeroing that `make` does before the copy.
- **Ragged tensors** (workstream C of `docs/ml-roadmap.md` and `docs/tensor-ragged.md` of
  esiur-dotnet). A batch whose rows have different lengths: a new TRU `0x4A`
  (`data.RaggedType`, `Ragged<Int32>[*,~,768]`, `data.T.Ragged` and `data.T.AnyRagged`), with a
  size per uniform dimension and `data.RaggedDim` (`~`) per ragged one, never dimension 0. The
  value is `*data.RaggedTensor[E]` (`Shape`, one offset list per ragged dimension, and a values
  tensor; `data.AnyRaggedTensor` erased), built with `NewRaggedTensor` or `RaggedFromRows` and
  checked on receipt and before it is sent. A ragged property is declared with the tag
  `tensor:"[*,~]"`; it travels inline or as a head that carries its offsets, a region of it is a
  region of its values tensor, and `RemoteResource.GetRows` and `SetRows` read and write rows by
  the offsets the proxy holds (`SetRows` keeps the row lengths and writes with the age held as
  `Base`; `GetRows` reads again, at most `ep.RowsRetries` times, when the offsets change under
  it). Ragged arguments and results are leased like tensors, the offsets inline with the head,
  and taken as `*ep.RaggedLease[E]` by the handle API. A ragged value is refused as the `Value` of
  a region with `ParseError`. Part of the protocol version 2 baseline: a peer from an earlier
  preview rejects it.
- **Call deadlines** (`docs/call-deadline.md` of esiur-dotnet). `InvokeFunction`, `StaticCall` and
  `ProcedureCall` may end in a new item, `Deadline`: the milliseconds left when the request was
  composed. **Behaviour change: the deadline of a call's `ctx` is now sent**, with no further
  option, so a node no longer runs a call whose caller has stopped waiting; a `ctx` that has ended
  sends nothing. The caller sees `ctx.Err()` as before; if the node's answer comes just before the
  `ctx` ends, the error is a `*core.Error` of the new code `core.DeadlineExceeded` (50) for which
  `errors.Is(err, context.DeadlineExceeded)` holds. A deadline of more than 2147483647 ms is not
  sent, and no other request sends one. A node counts the time from the arrival of the request and
  answers `DeadlineExceeded` once it has passed: a call that waits or loads its arguments past it
  is not run, the `ctx` of a running function ends with `context.DeadlineExceeded` and the reads of
  its leased arguments fail, and its late result is dropped. The `ctx` of a call with a deadline is
  also cancelled once its function has returned, so work a function leaves behind must not depend
  on it. A `Deadline` that is no integer from 0 to 2147483647 is answered `ParseError`.
- **Cancel any call** (`docs/call-deadline.md` of esiur-ts, "Cancel"). **Behaviour change: a
  call whose `ctx` is cancelled** (`context.Canceled`, not its deadline) while it is pending is
  now also ended at the node: after its argument leases end with `LeaseEnded`, as before, the
  caller sends `TerminateExecution` for it and waits for neither answer; `NotAllowed` from a node
  that cancels only streams, and the late reply, are ignored. The caller still sees `ctx.Err()`,
  at once. Nothing is sent for a `ctx` cancelled before the request is sent, nor once the call's
  ending reply has arrived. A node now accepts `TerminateExecution` (`0x1D`) for any call in
  progress on the connection, which it used to answer `NotImplemented`: its managers are asked
  for `security.ActionTerminateExecution` (a refusal is `NotAllowed` and the call goes on), then
  the call ends as at its deadline, answered once with the new code `core.Cancelled` (51,
  Management, "The call was cancelled."), the reads of its leased arguments stopped, a call still
  waiting for admission taken out of its queue, and its function's `ctx` cancelled with
  `context.Canceled` (`context.Cause` is the `Cancelled` error); a later result is dropped. Then
  the request is answered `Completed`. An unknown or already answered callback id, or a call
  whose deadline is due, is answered `NotAllowed`. A `Cancelled` answer from a node is a
  `*core.Error` for which `errors.Is(err, context.Canceled)` holds.
- **`core.Busy` (52)** (`docs/serving.md` of esiur-dotnet): a node too busy to take a call, a
  full queue of a served model or one that is stopping, answers an Execution error with this
  code. Go nodes do not serve models; a Go client tells `Busy` from the model's own failures by
  `errors.As` to `*core.Error`. Tested against an esiur-dotnet node (`ESIUR_DOTNET_INTEROP`) and
  an esiur-python node (`ESIUR_PYTHON_SERVING`, the interpreter and `tools/serving_node.py`):
  batches, `Busy`, priorities (esiur-dotnet), the `ServingStatus` resource, and calls that end while they wait.

## v0.2.0-rc.1

Tensor values and region updates, as designed in `docs/tensor-type.md` of esiur-dotnet. This
release speaks protocol version 2, the version of esiur-dotnet and esiur-ts 4.0.

- **Breaking protocol change: protocol version 2.** A peer states its protocol version in the
  session header `VERSION` (key 0) and refuses a handshake whose version differs from its own; an
  absent header means version 1. The refusal names both versions (`Protocol version mismatch: this
  peer speaks version 2 and the remote peer speaks version 1.`). `ep.ProtocolVersion` is the
  constant.
- **Tensors.** `data.Tensor[E]` (`Shape []int`, `Data []E`) is a block of numbers with a shape,
  sent as one descriptor and the raw little-endian elements; `data.AnyTensor` is a tensor of any
  element type, and `data.Float16` is the new element type. A Go type carries the element type and
  no shape, so a field declares its shape in a struct tag, `tensor:"[*,768]"`, and a method in
  `FunctionTypes`; a descriptor is written `data.T.Tensor(data.T.F32, data.Free, 768)`. The shape is
  checked where a value enters or leaves a member, and a mismatch names the member: ``Property `X`
  is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].``
- **Packed float lists.** `[]float32` and `[]float64` carry their elements raw instead of one TDU
  per element, so NaN and the infinities survive in a list.
- **Region updates.** `Instance.ModifiedRegion(name, offset, size)` publishes a part of a tensor
  property that was changed in place, as the new notification `PropertyRegionModified` (0x2). A
  store can implement `resource.RegionStore`. A proxy applies a region only to a copy at the
  revision the region builds on; otherwise it detaches, attaches again and merges the snapshot into
  the same proxy.
- **Member indexes** are sent in the fewest bytes, `UInt8` up to 255 and `UInt16` above. A type
  can have 65,536 properties, functions and events each and at most 256 constants.

- **Tensors beyond one packet.** A node sends a tensor too large for the peer as a *head*: the
  descriptor and no elements (`docs/tensor-large.md` of esiur-dotnet). A proxy property is then
  unloaded; `RemoteResource.TensorHead` gives the shape and `TensorState` the state,
  `LoadTensor(ctx, name, progress)` fetches it in chunks with the new request `GetPropertyRegion`
  (0x6), `GetRegion(ctx, name, offset, size)` fetches one box and `UnloadTensor` gives the memory
  back. `Config.MaximumTensorSize` loads tensors up to that size without being asked;
  `TensorChunkSize` and `TensorFetchWindow` tune the load. A node forces heads with
  `Config.InlineTensorLimit`.
- **Region writes from a client.** The struct tag option `regionwritable` lets a peer change a box
  of a tensor property with the new request `SetPropertyRegion` (0x5): `RemoteResource.SetRegion`
  returns the new revision, and `SetRegionAt` is refused with `core.RevisionConflict` unless the
  node is still at the given revision. A resource refuses a write by implementing
  `resource.RegionWriteHandler`. The proxy does not change its own copy; the change comes back as
  a region update. `Instance.UpdateRegion(name, offset, size, change)` changes a region and
  publishes it in one step, in order with the writes of peers.
- A request whose code this library does not know is answered with the error `NotSupported`
  instead of silence.

- **Compatibility contract** (`docs/protocol-compatibility.md` of esiur-dotnet). A peer lists what
  it answers in the new session header `Features` (23): `ep.Feature`, `Connection.RemoteFeatures`
  and `Connection.Supports`. This library lists `KeepAlive`, which it now answers. An unknown
  reply code ends its request instead of leaving it pending; a notification whose value cannot be
  decoded is dropped and the property resynchronized, and the connection stays open.
- Permission denials now use the codes of esiur-dotnet: a denied `SetProperty` is
  `Exception`/`SetPropertyDenied` and a denied call `Management`/`InvokeDenied` (both were
  `AccessDenied`).

### Not in this release

- The casting rules: a declared tensor takes a tensor of its element type and nothing else, not a
  list of numbers. There is no JSON form.
- The journal, the slow-subscriber rule and the shared packet. `ReattachResource` is answered
  with `NotImplemented`, so a .NET or TypeScript proxy that has to resynchronize against a Go node
  gets that error. The region deltas of a reattach (`docs/tensor-reattach.md`) are therefore not
  here either: a proxy resynchronizes by detaching and attaching again.
- The tests run against esiur-ts in both directions and against the shared wire vectors. Against
  esiur-dotnet only the large tensors and the region writes are run, in both directions, by
  `ep/dotnet_interop_test.go` when `ESIUR_DOTNET_INTEROP` names a built interop node. This release
  has not been run under the race detector.

### Migration notes

- Upgrade a node and its clients together: a version 2 peer and an older peer refuse each other
  at connection time.
- The content of a `Float32` or `Float64` list has changed on the wire. Anything that keeps
  composed values outside a connection has to be read with the library that wrote it and written
  again.
- `Property.Set` and `Event.Emit` panic on a tensor their declaration does not accept;
  `Property.TrySet` returns the error.
- A proxy writes a region into the tensor it holds. Read a tensor of a remote resource inside
  `RemoteResource.View`, or copy it there, so that no update is applied while it is read.
- A store that keeps a reference to a value it is given has to copy a tensor: the application
  changes it in place afterwards.
