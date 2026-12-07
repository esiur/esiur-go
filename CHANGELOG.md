# Release notes

## Unreleased

Tensor values and region updates, as designed in `docs/tensor-type.md` of esiur-dotnet. This
release speaks protocol version 2, the version of the esiur-dotnet and esiur-ts releases after 3.2.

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
