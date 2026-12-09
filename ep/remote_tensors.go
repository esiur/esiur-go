package ep

import (
	"context"
	"errors"
	"fmt"
	"log"
	"math"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
)

// The tensor state of a proxy: properties the node sent without their elements, loading them in
// chunks, and reading and writing regions.
//
// A load does the simplest thing possible: it writes whatever arrives, in the order it arrives.
// The answer to a region read and the notifications of the property are applied by the one
// goroutine that reads the connection, in the order they arrived (Connection.inOrder), and the
// node queues them in the order of their revisions. So a chunk holds every modification up to
// its age, and every later one arrives after it and is written over it.

// TensorState is the state of a tensor property on a proxy.
type TensorState uint8

const (
	// TensorLoaded: the proxy holds the tensor, or the property holds no tensor at all.
	TensorLoaded TensorState = iota
	// TensorLoading: a buffer of the full shape is being filled, or a part of the tensor held
	// is being fetched again.
	TensorLoading
	// TensorUnloaded: the proxy holds the head and the age, and no elements.
	TensorUnloaded
)

func (s TensorState) String() string {
	switch s {
	case TensorLoading:
		return "Loading"
	case TensorUnloaded:
		return "Unloaded"
	}
	return "Loaded"
}

// tensorLoad is a tensor that is being filled, or a box of a loaded tensor that is being fetched
// again. A load that was ended is told apart by identity: it is no longer the one in
// RemoteResource.loads.
type tensorLoad struct {
	index  int
	buffer data.AnyTensor
	// whole is false when the buffer is the tensor the property already holds and only boxes of
	// it are fetched, after a region that was too large to send.
	whole       bool
	pending     []data.TensorBox
	outstanding int
	totalBytes  int64
	doneBytes   int64
	// wrap makes the value of the property from the buffer when the load completes: the ragged
	// value over it for a ragged property, whose buffer is its values tensor
	// (docs/tensor-ragged.md, "Properties, heads and loading"); nil for a tensor.
	wrap func(values data.AnyTensor) (any, error)
	// description names what the load fills in region messages; the buffer's when empty.
	description string
}

func (l *tensorLoad) describe() string {
	if l.description != "" {
		return l.description
	}
	return l.buffer.String()
}

// rewrapRagged is the wrap of a load into the values tensor of held: nil for no ragged value.
func rewrapRagged(held data.AnyRaggedTensor) func(data.AnyTensor) (any, error) {
	if held == nil {
		return nil
	}
	return func(values data.AnyTensor) (any, error) { return held.WithValues(values) }
}

// loadResult is what a load gives its waiters: the tensor, or the ragged value, the property
// holds once it is loaded.
type loadResult struct {
	value any
	err   error
}

type loadWaiter struct {
	done     chan loadResult // buffered: it takes its one result without a receiver
	progress func(done, total int64)
}

// ---- settings ---------------------------------------------------------------------------------

// MaximumTensorSize is the size in bytes up to which a tensor the peer sent without its elements
// is loaded without being asked for (see Config.MaximumTensorSize).
func (c *Connection) MaximumTensorSize() int64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.maximumTensorSize
}

// SetMaximumTensorSize changes MaximumTensorSize for the heads that arrive from here on.
func (c *Connection) SetMaximumTensorSize(bytes int64) {
	c.mu.Lock()
	c.maximumTensorSize = bytes
	c.mu.Unlock()
}

// TensorChunkSize is the target size in bytes of a chunk asked for while a tensor loads.
func (c *Connection) TensorChunkSize() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tensorChunkSize <= 0 {
		return DefaultTensorChunkSize
	}
	return c.tensorChunkSize
}

// SetTensorChunkSize changes TensorChunkSize for the loads that start from here on; 0 is the
// default.
func (c *Connection) SetTensorChunkSize(bytes int) {
	c.mu.Lock()
	c.tensorChunkSize = bytes
	c.mu.Unlock()
}

// TensorFetchWindow is the number of chunk requests a loading tensor keeps outstanding.
func (c *Connection) TensorFetchWindow() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tensorFetchWindow <= 0 {
		return DefaultTensorFetchWindow
	}
	return c.tensorFetchWindow
}

// SetTensorFetchWindow changes TensorFetchWindow; 0 is the default.
func (c *Connection) SetTensorFetchWindow(requests int) {
	c.mu.Lock()
	c.tensorFetchWindow = requests
	c.mu.Unlock()
}

// chunkBytes is the size of a chunk on this connection: the configured target, and never more
// than what either side accepts in one value, in half a packet or, encrypted, in half a record.
func (c *Connection) chunkBytes() int64 {
	return data.ChunkBytes(c.chunkLimits())
}

// chunkLimits are what bounds a chunk on this connection: the chunk size, both sides' limits
// and, on an encrypted session, both sides' record limits (docs/tensor-arguments.md, "Holder:
// loading a lease").
func (c *Connection) chunkLimits() data.ChunkLimits {
	return data.ChunkLimits{
		ChunkSize:             int64(c.TensorChunkSize()),
		LocalAllocation:       c.parser.MaximumAllocationSize,
		RemoteAllocation:      c.RemoteLimit(packet.HeaderMaximumAllocationSize),
		LocalPacket:           c.parser.MaximumPacketSize,
		RemotePacket:          c.RemoteLimit(packet.HeaderMaximumPacketSize),
		Encrypted:             c.IsEncrypted(),
		LocalEncryptedRecord:  c.parser.MaximumEncryptedRecordSize,
		RemoteEncryptedRecord: c.RemoteLimit(packet.HeaderMaximumEncryptedRecordSize),
	}
}

// ---- requests ---------------------------------------------------------------------------------

// wireOffset is an offset or a size as it is sent: a list of UInt32, one entry per dimension.
func wireOffset(values []int) []uint32 {
	out := make([]uint32, len(values))
	for i, v := range values {
		out[i] = uint32(v)
	}
	return out
}

// regionReadArguments are the arguments of GetPropertyRegion, and regionWriteArguments those of
// SetPropertyRegion, in the types every library composes them with.
func regionReadArguments(instanceID uint32, index int, offset, size []int) []any {
	return []any{instanceID, uint16(index), wireOffset(offset), wireOffset(size)}
}

func regionWriteArguments(instanceID uint32, index int, baseAge *uint64, offset []int, value data.AnyTensor) []any {
	var base any
	if baseAge != nil {
		base = *baseAge
	}
	return []any{instanceID, uint16(index), base, wireOffset(offset), value}
}

// getPropertyRegion reads a region of a tensor property of an attached resource. The answer is
// handed to completed in order with the notifications of this connection, so it is seen after
// every modification that precedes it on the wire and before every later one. An error means
// nothing was sent and completed will not be called.
func (c *Connection) getPropertyRegion(instanceID uint32, index int, offset, size []int, completed func(age uint64, region data.AnyTensor, err error)) error {
	return c.requestOrdered(packet.GetPropertyRegion, func(value any, err error) {
		if err != nil {
			completed(0, nil, err)
			return
		}
		// [age, region]
		reply := asList(value)
		var region data.AnyTensor
		var age int64
		if len(reply) >= 2 {
			// A ragged value decodes, and is refused before the region is looked at
			// (docs/tensor-ragged.md, "Heads").
			if ragged := data.AsRagged(reply[1]); ragged != nil {
				completed(0, nil, core.ManagementError(core.ParseError, "%s", data.RaggedRegionValueError(ragged).Error()))
				return
			}
			age, err = asInt(reply[0])
			region = data.AsTensor(reply[1])
		}
		if err != nil || region == nil {
			completed(0, nil, core.ManagementError(core.ParseError, "The reply to a region read carried no tensor."))
			return
		}
		completed(uint64(age), region, nil)
	}, regionReadArguments(instanceID, index, offset, size)...)
}

// SetPropertyRegion writes a region of tensor property index of the peer's resource instanceID
// and returns the revision the write was given. With baseAge the peer applies the write only
// when the property is still at that revision.
func (c *Connection) SetPropertyRegion(ctx context.Context, instanceID uint32, index int, baseAge *uint64, offset []int, value data.AnyTensor) (uint64, error) {
	// The node's allocation limit bounds the tensor, as its packet limit bounds the request.
	if limit := c.RemoteLimit(packet.HeaderMaximumAllocationSize); limit > 0 && data.TensorByteLength(value) > int64(limit) {
		return 0, core.ManagementError(core.ParserLimitExceeded,
			"Composed tensor would allocate %d bytes at the peer, exceeding its advertised %d-byte limit.", data.TensorByteLength(value), limit)
	}
	result, err := c.Request(ctx, packet.SetPropertyRegion, regionWriteArguments(instanceID, index, baseAge, offset, value)...)
	if err != nil {
		return 0, err
	}
	revision, err := asInt(result)
	if err != nil {
		return 0, err
	}
	return uint64(revision), nil
}

// ---- the state --------------------------------------------------------------------------------

// TensorHead is the element type and shape of a tensor property whose elements this proxy does
// not hold; nil when the property is loaded or holds no tensor.
func (r *RemoteResource) TensorHead(name string) *data.TensorHead {
	p, err := r.property(name)
	if err != nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.heads[p.Index]
}

// TensorState is the state of a tensor property: TensorUnloaded when only its head is held,
// TensorLoading while its elements are being fetched, and TensorLoaded otherwise.
func (r *RemoteResource) TensorState(name string) TensorState {
	p, err := r.property(name)
	if err != nil {
		return TensorLoaded
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	switch {
	case r.loads[p.Index] != nil:
		return TensorLoading
	case r.heads[p.Index] != nil:
		return TensorUnloaded
	}
	return TensorLoaded
}

// wantedLocked reports whether the tensor of a head is loaded without being asked for again.
func (r *RemoteResource) wantedLocked(index int, head *data.TensorHead) bool {
	if head.ByteLength() > math.MaxInt {
		return false
	}
	if r.keepLoaded[index] || len(r.loadWaiters[index]) > 0 {
		return true
	}
	bound := r.conn.MaximumTensorSize()
	return bound > 0 && head.ByteLength() <= bound
}

// beginLoadLocked starts a load of the whole tensor of head, replacing whatever load the
// property had. The caller pumps it once r.mu is released.
func (r *RemoteResource) beginLoadLocked(index int, head *data.TensorHead) (*tensorLoad, error) {
	if head.ByteLength() > math.MaxInt {
		return nil, fmt.Errorf("%s has more elements than a tensor can hold here; read it with GetRegion.", head)
	}
	buffer, err := data.NewZeroTensor(head.Element, head.Shape)
	if err != nil {
		return nil, err
	}
	load := &tensorLoad{index: index, buffer: buffer, whole: true, totalBytes: head.ByteLength()}
	if ragged := head.Ragged; ragged != nil {
		// The buffer is the values tensor; the offsets came with the head.
		load.description = head.DescribeWithValues()
		load.wrap = func(values data.AnyTensor) (any, error) {
			return data.RaggedOf(ragged.Descriptor, ragged.Offsets, values)
		}
	}
	load.pending = data.PlanTensorChunks(head.Shape, data.TensorElementSize(head.Element), r.conn.chunkBytes())
	r.loads[index] = load
	return load, nil
}

// pump sends the chunk requests of a load, up to the fetch window. It is called without r.mu.
func (r *RemoteResource) pump(load *tensorLoad) {
	for {
		window := r.conn.TensorFetchWindow()
		r.mu.Lock()
		if r.loads[load.index] != load || len(load.pending) == 0 || load.outstanding >= window {
			r.mu.Unlock()
			return
		}
		chunk := load.pending[0]
		load.pending = load.pending[1:]
		load.outstanding++
		r.mu.Unlock()
		err := r.conn.getPropertyRegion(r.instanceID, load.index, chunk.Offset, chunk.Size,
			func(age uint64, region data.AnyTensor, err error) {
				if err != nil {
					r.chunkFailed(load, err)
				} else {
					r.chunkArrived(load, chunk.Offset, age, region)
				}
			})
		if err != nil {
			r.chunkFailed(load, err)
			return
		}
	}
}

// chunkArrived runs in the order of the notifications of the connection. By that order the
// chunk holds every modification up to its age, and every later one arrives after it and is
// written over it, so the proxy only has to write what arrives.
func (r *RemoteResource) chunkArrived(load *tensorLoad, offset []int, age uint64, region data.AnyTensor) {
	r.mu.Lock()
	index := load.index
	if r.loads[index] != load {
		r.mu.Unlock()
		return // a reply of a load that was ended
	}
	held := r.ages[index]
	part := data.TensorRegion{Offset: offset, Value: region}
	reason := ""
	switch {
	case age != held:
		reason = fmt.Sprintf("is at revision %d and a chunk of it was read at revision %d", held, age)
	case region.Type().Element != load.buffer.Type().Element:
		reason = fmt.Sprintf("is %s and cannot take a chunk of %s", load.describe(), region.Type().Element)
	case !part.FitsInto(load.buffer):
		reason = fmt.Sprintf("is %s and %s", load.describe(), data.DescribeMissingRegion(offset, region.Type().Sizes))
	}
	if reason == "" {
		if err := load.buffer.AssignRegion(part); err != nil {
			reason = "could not take a chunk: " + err.Error()
		}
	}
	if reason != "" {
		// A notification was lost, or the node answered something else. The load is abandoned;
		// the whole state brings a head, which starts it again if it is wanted.
		delete(r.loads, index)
		name := ""
		if p := r.typeDef.PropertyAt(index); p != nil {
			name = p.Name
		}
		log.Printf("esiur: abandoned a load of %s: property `%s` %s.", r.typeDef.Name(), name, reason)
		newest := held
		if age > newest {
			newest = age
		}
		r.requestResynchronizationLocked(index, newest)
		r.mu.Unlock()
		return
	}
	load.outstanding--
	load.doneBytes += data.TensorByteLength(region)
	done, total := load.doneBytes, load.totalBytes
	for _, waiter := range r.loadWaiters[index] {
		if progress := waiter.progress; progress != nil {
			r.conn.callbacks.post(func() { progress(done, total) })
		}
	}
	if len(load.pending) == 0 && load.outstanding == 0 {
		r.completeLoadLocked(load)
		return
	}
	r.mu.Unlock()
	r.pump(load)
}

func (r *RemoteResource) chunkFailed(load *tensorLoad, err error) {
	r.mu.Lock()
	index := load.index
	if r.loads[index] != load {
		r.mu.Unlock()
		return
	}
	delete(r.loads, index)
	// This library takes the whole state by detaching and attaching again, and a region read
	// that reaches the node in between is refused. The state that is on its way brings a head,
	// which starts the load again for whoever waits for it.
	var refused *core.Error
	if r.resynchronizing && errors.As(err, &refused) && refused.Code == core.NotAttached {
		r.requestResynchronizationLocked(index, r.ages[index])
		r.mu.Unlock()
		return
	}
	waiters := r.loadWaiters[index]
	delete(r.loadWaiters, index)
	// The tensor of an earlier revision must not read as the current one.
	if load.whole && r.heads[index] != nil {
		r.values[index] = nil
	}
	// A box that could not be fetched leaves the copy behind in that box.
	if !load.whole && !r.conn.isDone() {
		r.requestResynchronizationLocked(index, r.ages[index])
	}
	r.mu.Unlock()
	for _, waiter := range waiters {
		waiter.done <- loadResult{err: err}
	}
}

func (c *Connection) isDone() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.isClosed
}

// completeLoadLocked makes the property loaded and tells the listeners and whoever waits for
// the tensor. It is called with r.mu held and releases it.
func (r *RemoteResource) completeLoadLocked(load *tensorLoad) {
	index := load.index
	delete(r.loads, index)
	values := load.buffer
	if load.whole {
		delete(r.heads, index)
	} else {
		// A new object over the same elements, so that code comparing references sees a change.
		values = load.buffer.SameBuffer()
	}
	var value any = values
	if load.wrap != nil {
		wrapped, err := load.wrap(values)
		if err != nil {
			// Never the case for offsets that were checked when the head arrived.
			r.requestResynchronizationLocked(index, r.ages[index])
			waiters := r.loadWaiters[index]
			delete(r.loadWaiters, index)
			r.mu.Unlock()
			for _, waiter := range waiters {
				waiter.done <- loadResult{err: err}
			}
			return
		}
		value = wrapped
	}
	waiters := r.loadWaiters[index]
	delete(r.loadWaiters, index)
	for _, waiter := range waiters {
		waiter.done <- loadResult{value: value}
	}
	cursor := resource.Cursor{Generation: r.cursor.Generation, Revision: r.ages[index]}
	r.applyPropertyLocked(index, PropertyChange{Value: value}, cursor, r.dates[index])
}

// takeStateLocked takes a whole value, or a head, as the state of a property. It ends a load
// that is in flight: an inline value makes the property loaded, a head makes it unloaded and
// starts a new load when the tensor is wanted. It returns what the property reads as and the
// head, if the state is one; a load that was started has to be pumped by the caller once r.mu
// is released.
func (r *RemoteResource) takeStateLocked(index int, value any) (visible any, head *data.TensorHead, started *tensorLoad) {
	head, _ = value.(*data.TensorHead)
	delete(r.loads, index)
	// A whole value or a head is the only way the offsets of a ragged property change.
	r.offsetsCounters[index]++
	if head == nil {
		delete(r.heads, index)
		r.values[index] = value
		waiters := r.loadWaiters[index]
		delete(r.loadWaiters, index)
		for _, waiter := range waiters {
			if tensor, _ := data.ValuesOf(value); tensor != nil {
				waiter.done <- loadResult{value: value}
			} else {
				waiter.done <- loadResult{err: errors.New("The property no longer holds a tensor.")}
			}
		}
		return value, nil, nil
	}
	r.heads[index] = head
	if r.wantedLocked(index, head) {
		// The previous tensor stays readable until the new one is complete.
		load, err := r.beginLoadLocked(index, head)
		if err != nil {
			r.values[index] = nil
			waiters := r.loadWaiters[index]
			delete(r.loadWaiters, index)
			for _, waiter := range waiters {
				waiter.done <- loadResult{err: err}
			}
		}
		started = load
	} else {
		r.values[index] = nil
	}
	return r.values[index], head, started
}

// loadWanted loads the tensors the connection's MaximumTensorSize covers. An attach completes
// when they are loaded, so code that reads the property finds the tensor; a load that fails
// fails the attach.
func (r *RemoteResource) loadWanted(ctx context.Context) error {
	var started []*tensorLoad
	var waiting []*loadWaiter
	var failed error
	r.mu.Lock()
	for index, head := range r.heads {
		if r.loads[index] != nil || !r.wantedLocked(index, head) {
			continue
		}
		load, err := r.beginLoadLocked(index, head)
		if err != nil {
			failed = err
			continue
		}
		waiter := &loadWaiter{done: make(chan loadResult, 1)}
		r.loadWaiters[index] = append(r.loadWaiters[index], waiter)
		waiting = append(waiting, waiter)
		started = append(started, load)
	}
	r.mu.Unlock()
	for _, load := range started {
		r.pump(load)
	}
	for _, waiter := range waiting {
		select {
		case result := <-waiter.done:
			if result.err != nil && failed == nil {
				failed = result.err
			}
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return failed
}

// LoadTensor loads a tensor property the node sent without its elements, in chunks, and keeps
// it loaded: a later head for it loads too. The copy equals the node's tensor at the revision
// the proxy holds, also while the node keeps changing it. progress, when not nil, is called
// with the bytes received and the bytes in total.
//
// The tensor returned is the one the property holds from then on: the peer's later changes are
// written into it (see Get and View). For a ragged property it is the values tensor; LoadValue
// returns the ragged value.
func (r *RemoteResource) LoadTensor(ctx context.Context, name string, progress func(done, total int64)) (data.AnyTensor, error) {
	value, err := r.LoadValue(ctx, name, progress)
	if err != nil {
		return nil, err
	}
	tensor, _ := data.ValuesOf(value)
	return tensor, nil
}

// LoadValue is LoadTensor that returns what the property holds once it is loaded: the tensor,
// or the ragged value (a *data.RaggedTensor[E]) of a ragged property.
func (r *RemoteResource) LoadValue(ctx context.Context, name string, progress func(done, total int64)) (any, error) {
	p, err := r.property(name)
	if err != nil {
		return nil, err
	}
	index := p.Index
	r.mu.Lock()
	r.keepLoaded[index] = true
	head := r.heads[index]
	if head == nil {
		value := r.values[index]
		r.mu.Unlock()
		if tensor, _ := data.ValuesOf(value); tensor == nil {
			return nil, fmt.Errorf("Property `%s` holds no tensor to load.", p.Name)
		}
		return value, nil
	}
	if head.ByteLength() > math.MaxInt {
		delete(r.keepLoaded, index)
		r.mu.Unlock()
		return nil, fmt.Errorf("Property `%s` is %s, which has more elements than a tensor can hold here; read it with GetRegion.", p.Name, head)
	}
	var started *tensorLoad
	if load := r.loads[index]; load == nil || !load.whole {
		if started, err = r.beginLoadLocked(index, head); err != nil {
			r.mu.Unlock()
			return nil, err
		}
	}
	waiter := &loadWaiter{done: make(chan loadResult, 1), progress: progress}
	r.loadWaiters[index] = append(r.loadWaiters[index], waiter)
	r.mu.Unlock()
	if started != nil {
		r.pump(started)
	}
	select {
	case result := <-waiter.done:
		return result.value, result.err
	case <-ctx.Done():
		r.mu.Lock()
		waiters := r.loadWaiters[index]
		for k, w := range waiters {
			if w == waiter {
				r.loadWaiters[index] = append(waiters[:k:k], waiters[k+1:]...)
				break
			}
		}
		if len(r.loadWaiters[index]) == 0 {
			delete(r.loadWaiters, index)
		}
		r.mu.Unlock()
		return nil, ctx.Err()
	}
}

// UnloadTensor drops the elements of a tensor property and stops keeping it loaded. The
// property reads as nil and TensorHead gives its shape. It ends a load in flight, whose callers
// get an error.
func (r *RemoteResource) UnloadTensor(name string) error {
	p, err := r.property(name)
	if err != nil {
		return err
	}
	index := p.Index
	r.mu.Lock()
	delete(r.keepLoaded, index)
	delete(r.loads, index)
	if r.heads[index] == nil {
		if head := data.HeadOfValue(r.values[index]); head != nil {
			r.heads[index] = head
		}
	}
	changed := r.heads[index] != nil && r.values[index] != nil
	if changed {
		r.values[index] = nil
	}
	waiters := r.loadWaiters[index]
	delete(r.loadWaiters, index)
	for _, waiter := range waiters {
		waiter.done <- loadResult{err: fmt.Errorf("Property `%s` was unloaded.", p.Name)}
	}
	var listeners []*func(PropertyChange)
	change := PropertyChange{Head: r.heads[index], Age: r.ages[index]}
	if changed {
		listeners = append(listeners, r.propertyListeners[index]...)
	}
	r.mu.Unlock()
	for _, l := range listeners {
		f := *l
		r.conn.callbacks.post(func() { f(change) })
	}
	return nil
}

// GetRegion reads a part of a tensor property without holding the rest: the region of size at
// offset, one entry per dimension. A loaded property is answered from the copy, with no
// request; otherwise the node is asked. The result is the caller's own tensor.
func (r *RemoteResource) GetRegion(ctx context.Context, name string, offset, size []int) (data.AnyTensor, error) {
	p, err := r.property(name)
	if err != nil {
		return nil, err
	}
	index := p.Index
	r.mu.Lock()
	// A region of a ragged property is a region of its values tensor.
	head, load := r.heads[index], r.loads[index]
	var held data.AnyTensor
	heldDescription := ""
	if head == nil && load == nil {
		held, heldDescription = data.ValuesOf(r.values[index])
	}
	var shape []int
	description, found := "", true
	switch {
	case held != nil:
		shape, description = held.Type().Sizes, heldDescription
	case head != nil:
		shape, description = head.Shape, head.DescribeWithValues()
	case load != nil:
		// A part of the tensor held is being fetched again: the node has the elements.
		shape, description = load.buffer.Type().Sizes, load.describe()
	default:
		found = false
	}
	if !found {
		r.mu.Unlock()
		return nil, fmt.Errorf("Property `%s` holds no tensor to take a region of.", p.Name)
	}
	if !data.RegionFits(shape, offset, size) {
		r.mu.Unlock()
		return nil, fmt.Errorf("Property `%s` is %s and %s.", p.Name, description, data.DescribeMissingRegion(offset, size))
	}
	if held != nil {
		// Copied while no update is applied to the tensor.
		region, err := held.CopyRegion(offset, size)
		r.mu.Unlock()
		return region, err
	}
	r.mu.Unlock()
	done := make(chan loadResult, 1)
	err = r.conn.getPropertyRegion(r.instanceID, index, offset, size, func(_ uint64, region data.AnyTensor, err error) {
		done <- loadResult{region, err}
	})
	if err != nil {
		return nil, err
	}
	select {
	case result := <-done:
		if result.err != nil {
			return nil, result.err
		}
		return result.value.(data.AnyTensor), nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// SetRegion changes a part of a tensor property by sending that part: the elements of value are
// written at offset. It returns the revision the write was given. The node refuses the write
// unless the property accepts region writes.
//
// This proxy's copy is not written here: it changes when the notification of the write arrives,
// as it does for every other subscriber, and holds the write once Age has reached the revision
// returned. Nothing is converted: value is a tensor of the property's element type.
func (r *RemoteResource) SetRegion(ctx context.Context, name string, offset []int, value data.AnyTensor) (uint64, error) {
	return r.setRegion(ctx, name, offset, value, nil)
}

// SetRegionAt is SetRegion made conditional on the revision the write was computed from: it is
// applied only when the property is still at baseAge (see Age), and refused with
// core.RevisionConflict otherwise.
func (r *RemoteResource) SetRegionAt(ctx context.Context, name string, offset []int, value data.AnyTensor, baseAge uint64) (uint64, error) {
	return r.setRegion(ctx, name, offset, value, &baseAge)
}

func (r *RemoteResource) setRegion(ctx context.Context, name string, offset []int, value data.AnyTensor, baseAge *uint64) (uint64, error) {
	p, err := r.property(name)
	if err != nil {
		return 0, err
	}
	if data.AsTensor(value) == nil {
		return 0, fmt.Errorf("Property `%s` cannot take a region that is no tensor.", p.Name)
	}
	index := p.Index
	r.mu.Lock()
	head := r.heads[index]
	var held data.AnyTensor
	heldDescription := ""
	if head == nil {
		held, heldDescription = data.ValuesOf(r.values[index])
	}
	r.mu.Unlock()

	// What can be checked here is checked before anything is sent, with the node's messages. A
	// region of a ragged property is a region of its values tensor.
	var element data.TruIdentifier
	var shape []int
	description, known, hasShape := "", false, false
	declaredRagged, isRagged := p.ValueType.(data.RaggedType)
	switch declared, isTensor := p.ValueType.(data.TensorType); {
	case held != nil:
		element, shape, description, known, hasShape = held.Type().Element, held.Type().Sizes, heldDescription, true, true
	case head != nil:
		element, shape, description, known, hasShape = head.Element, head.Shape, head.DescribeWithValues(), true, true
	case isTensor:
		declared.IsNullable = false
		element, description, known = declared.Element, declared.String(), true
	case isRagged:
		declaredRagged.IsNullable = false
		element, description, known = declaredRagged.Element, declaredRagged.String(), true
	}
	sent := value.Type()
	if known && element != sent.Element {
		return 0, fmt.Errorf("Property `%s` is %s and cannot take a region of Tensor<%s>.", p.Name, description, sent.Element)
	}
	if hasShape && !data.RegionFits(shape, offset, sent.Sizes) {
		return 0, fmt.Errorf("Property `%s` is %s and %s.", p.Name, description, data.DescribeMissingRegion(offset, sent.Sizes))
	}
	return r.conn.SetPropertyRegion(ctx, r.instanceID, index, baseAge, offset, value)
}
