package ep

import (
	"context"
	"errors"
	"fmt"
	"log"
	"reflect"
	"sync"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
)

func init() {
	data.RegisterResourceInterface(reflect.TypeOf(&RemoteResource{}))
}

// RemoteResource is the local stand-in for a resource hosted by a peer. It keeps the last value
// of every property (refreshed by the peer's notifications), turns calls into requests, and
// delivers the peer's events to listeners. Members are found by name, ignoring case and
// underscores.
type RemoteResource struct {
	conn       *Connection
	instanceID uint32
	typeDef    *resource.TypeDef
	// typeID is the id the peer reported for the resource's type (0 when it relays it).
	typeID uint64
	link   string
	hops   int

	mu                sync.Mutex
	cursor            resource.Cursor
	values            map[int]any
	ages              map[int]uint64
	dates             map[int]time.Time
	propertyCursors   map[int]resource.Cursor
	eventCursors      map[int]resource.Cursor
	propertyListeners map[int][]*func(PropertyChange)
	eventListeners    map[int][]*func(any)
	subscribed        map[int]bool
	subscriptionLocks map[int]*sync.Mutex
	// unsynchronized holds the properties whose copy cannot be trusted until the whole state
	// arrives, each with the newest revision that was discarded for it.
	unsynchronized  map[int]uint64
	resynchronizing bool

	// The tensor state of the proxy (see remote_tensors.go). heads holds the properties whose
	// tensor the node holds and this proxy does not, or not yet; loads the tensors that are
	// being filled; keepLoaded the properties LoadTensor was called for.
	heads       map[int]*data.TensorHead
	loads       map[int]*tensorLoad
	loadWaiters map[int][]*loadWaiter
	keepLoaded  map[int]bool
	// offsetsCounters counts, for each property, the whole values and heads it received: the
	// offsets of a ragged property change only with one of them (docs/tensor-ragged.md, "The
	// offsets counter"). GetRows keys on it.
	offsetsCounters map[int]uint64
	// resynchronized are told when a request for the whole state ends: true when it was merged.
	resynchronized []chan bool

	// Test seams, nil outside tests and read under mu: beforeRowsRead runs before GetRows sends
	// each region read; dropUpdate drops a whole value of a property as if it never arrived when
	// it returns true.
	beforeRowsRead func()
	dropUpdate     func(index int) bool
}

func newRemoteResource(c *Connection, id uint32, td *resource.TypeDef, typeID uint64, cursor resource.Cursor, link string, hops int) *RemoteResource {
	return &RemoteResource{
		conn: c, instanceID: id, typeDef: td, typeID: typeID, cursor: cursor, link: link, hops: hops,
		values: map[int]any{}, ages: map[int]uint64{}, dates: map[int]time.Time{},
		propertyCursors: map[int]resource.Cursor{}, eventCursors: map[int]resource.Cursor{},
		propertyListeners: map[int][]*func(PropertyChange){}, eventListeners: map[int][]*func(any){},
		subscribed: map[int]bool{}, subscriptionLocks: map[int]*sync.Mutex{}, unsynchronized: map[int]uint64{},
		heads: map[int]*data.TensorHead{}, loads: map[int]*tensorLoad{},
		loadWaiters: map[int][]*loadWaiter{}, keepLoaded: map[int]bool{},
		offsetsCounters: map[int]uint64{},
	}
}

func (r *RemoteResource) String() string {
	return fmt.Sprintf("<RemoteResource %s #%d %q>", r.typeDef.Name(), r.instanceID, r.link)
}

func (r *RemoteResource) Connection() *Connection    { return r.conn }
func (r *RemoteResource) InstanceID() uint32         { return r.instanceID }
func (r *RemoteResource) TypeDef() *resource.TypeDef { return r.typeDef }
func (r *RemoteResource) TypeID() uint64             { return r.typeID }
func (r *RemoteResource) Link() string               { return r.link }
func (r *RemoteResource) Hops() int                  { return r.hops }
func (r *RemoteResource) Cursor() resource.Cursor    { r.mu.Lock(); defer r.mu.Unlock(); return r.cursor }

func (r *RemoteResource) property(name string) (*data.PropertyDefInfo, error) {
	p, err := r.typeDef.FindProperty(name)
	if err != nil {
		return nil, err
	}
	if p == nil {
		return nil, fmt.Errorf("esiur: %s has no property %q", r.typeDef.Name(), name)
	}
	return p, nil
}

// Get is the last known value of a property.
//
// A tensor is the *data.Tensor[E] of its element type (see data.TensorData). When the peer
// changes part of it, the elements are written into the tensor this proxy holds and the
// property takes a new tensor object over the same elements,
// so the elements of a tensor read here can change while they are looked at. Read them inside
// View, or Copy the tensor, where that matters.
//
// A tensor the node sent without its elements, because it does not fit the limits of this
// connection, reads as nil: TensorHead gives its element type and shape, GetRegion reads a part
// of it and LoadTensor fetches the whole.
func (r *RemoteResource) Get(name string) (any, error) {
	p, err := r.property(name)
	if err != nil {
		return nil, err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.values[p.Index], nil
}

// View calls read with the last known value of a property while no update is applied to it, so
// the elements of a tensor are stable for as long as read runs. read must not call back into
// this resource.
func (r *RemoteResource) View(name string, read func(value any)) error {
	p, err := r.property(name)
	if err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	read(r.values[p.Index])
	return nil
}

// Value is Get that returns nil for an unknown property.
func (r *RemoteResource) Value(name string) any {
	v, _ := r.Get(name)
	return v
}

// Age is the revision at which a property last changed.
func (r *RemoteResource) Age(name string) uint64 {
	p, err := r.property(name)
	if err != nil {
		return 0
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.ages[p.Index]
}

// ModifiedAt is when a property last changed, as the peer reported it.
func (r *RemoteResource) ModifiedAt(name string) time.Time {
	p, err := r.property(name)
	if err != nil {
		return time.Time{}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.dates[p.Index]
}

// Invoke calls an exported function of the resource. A tensor argument the peer's limits refuse
// is leased, and a leased result is checked against the declared return type and loaded
// (docs/tensor-arguments.md).
func (r *RemoteResource) Invoke(ctx context.Context, name string, args ...any) (any, error) {
	return r.invoke(ctx, name, false, args)
}

// InvokeLeased is Invoke with the handle API (CallOptions.Leased): a leased result resolves at once
// with handles in place of the leased tensors, and nothing is read. The caller releases them.
func (r *RemoteResource) InvokeLeased(ctx context.Context, name string, args ...any) (any, error) {
	return r.invoke(ctx, name, true, args)
}

func (r *RemoteResource) invoke(ctx context.Context, name string, leased bool, args []any) (any, error) {
	f, err := r.typeDef.FindFunction(name)
	if err != nil {
		return nil, err
	}
	if f == nil {
		return nil, fmt.Errorf("esiur: %s has no function %q", r.typeDef.Name(), name)
	}
	if f.StreamMode != data.StreamNone {
		return nil, core.ManagementError(core.NotImplemented, "Streaming functions are not supported yet.")
	}
	for i, arg := range args {
		if i >= len(f.Arguments) {
			break
		}
		member := fmt.Sprintf("Argument `%s` of `%s`", f.Arguments[i].Name, f.Name)
		if err := data.CheckTensor(member, f.Arguments[i].ValueType, arg); err != nil {
			return nil, err
		}
	}
	// A QuantizedTensor argument that breaks the rules of its own is refused before anything is
	// sent (docs/tensor-quantized.md, "Validation").
	for _, arg := range args {
		if err := data.ValidateQuantized(arg); err != nil {
			return nil, err
		}
	}
	options := CallOptions{Leased: leased, ReturnType: f.ReturnType, FunctionName: f.Name}
	if resource.IsStatic(f) {
		typeID := r.typeID
		if typeID == 0 {
			typeID = r.typeDef.ID()
		}
		return r.conn.call(ctx, packet.StaticCall, []any{typeID, uint16(f.Index)}, argsList(args), options)
	}
	return r.conn.call(ctx, packet.InvokeFunction, []any{r.instanceID, uint16(f.Index)}, argsList(args), options)
}

// Set writes a property on the peer; the cached value follows once it accepts.
func (r *RemoteResource) Set(ctx context.Context, name string, value any) error {
	p, err := r.property(name)
	if err != nil {
		return err
	}
	if resource.IsReadOnly(p) {
		return core.ManagementError(core.ReadOnlyProperty, "'%s' is read-only.", p.Name)
	}
	if err := data.CheckTensor("Property `"+p.Name+"`", p.ValueType, value); err != nil {
		return err
	}
	if err := data.ValidateQuantized(value); err != nil {
		return err
	}
	if err := r.conn.SetProperty(ctx, r.instanceID, p.Index, value); err != nil {
		return err
	}
	r.mu.Lock()
	// A tensor this proxy holds only the head of stays one: its state comes with the
	// notification of the change.
	if _, unloaded := r.heads[p.Index]; !unloaded {
		r.values[p.Index] = value
	}
	r.mu.Unlock()
	return nil
}

// Detach stops receiving this resource's notifications.
func (r *RemoteResource) Detach(ctx context.Context) error {
	return r.conn.Detach(ctx, r.instanceID)
}

func removeListener[T any](list *[]*func(T), p *func(T)) {
	for i, l := range *list {
		if l == p {
			*list = append((*list)[:i], (*list)[i+1:]...)
			return
		}
	}
}

// OnProperty calls listener(value) whenever the peer changes a property; the returned function
// removes it. The value of a tensor this proxy does not hold the elements of is nil;
// OnPropertyChange says what changed.
func (r *RemoteResource) OnProperty(name string, listener func(any)) (func(), error) {
	return r.OnPropertyChange(name, func(change PropertyChange) { listener(change.Value) })
}

// PropertyChange is one change of a property of a remote resource, as its listeners are told.
type PropertyChange struct {
	// Value is what the property reads as after the change: nil for a tensor this proxy holds
	// only the head of.
	Value any
	// Age is the revision of the change.
	Age uint64
	// Region is the part that changed, when the peer changed a part of a tensor and sent its
	// elements.
	Region *data.TensorRegion
	// RegionOffset is where the part that changed starts, for every region update: one that
	// came with its elements (Region) and one that came without them (Head).
	RegionOffset []int
	// Head is set when the peer sent no elements. With RegionOffset it is the size of the region
	// that changed; without, it is the head of the property's new tensor.
	Head *data.TensorHead
}

// OnPropertyChange calls listener whenever the peer changes a property, with what changed; the
// returned function removes it. It is how a consumer follows a tensor it does not load: it reads
// the regions it shows with GetRegion.
func (r *RemoteResource) OnPropertyChange(name string, listener func(PropertyChange)) (func(), error) {
	p, err := r.property(name)
	if err != nil {
		return nil, err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	ptr := &listener
	r.propertyListeners[p.Index] = append(r.propertyListeners[p.Index], ptr)
	return func() {
		r.mu.Lock()
		defer r.mu.Unlock()
		list := r.propertyListeners[p.Index]
		removeListener(&list, ptr)
		r.propertyListeners[p.Index] = list
	}, nil
}

// OnEvent calls listener(value) whenever the peer raises an event. The first listener of an
// event that needs it subscribes on the peer; this returns once that has happened. The returned
// function removes the listener, unsubscribing after the last one.
func (r *RemoteResource) OnEvent(ctx context.Context, name string, listener func(any)) (func(context.Context) error, error) {
	e, err := r.typeDef.FindEvent(name)
	if err != nil {
		return nil, err
	}
	if e == nil {
		return nil, fmt.Errorf("esiur: %s has no event %q", r.typeDef.Name(), name)
	}
	ptr := &listener
	r.mu.Lock()
	r.eventListeners[e.Index] = append(r.eventListeners[e.Index], ptr)
	r.mu.Unlock()
	remove := func() {
		r.mu.Lock()
		list := r.eventListeners[e.Index]
		removeListener(&list, ptr)
		r.eventListeners[e.Index] = list
		r.mu.Unlock()
	}
	if err := r.reconcile(ctx, e.Index); err != nil {
		remove()
		if ctx.Err() != nil {
			// The subscription may still be made: it is undone once it is, unless it is wanted
			// again by then.
			go func() { _ = r.reconcile(context.Background(), e.Index) }()
		}
		return nil, err
	}
	return func(ctx context.Context) error {
		remove()
		return r.reconcile(ctx, e.Index)
	}, nil
}

// reconcile brings the peer's subscription for event index in line with the listeners. The
// peer rejects a redundant subscribe or unsubscribe, so the state is tracked here, and kept true
// when ctx ends while a request is in flight: ctx bounds only the wait.
func (r *RemoteResource) reconcile(ctx context.Context, index int) error {
	e := r.typeDef.EventAt(index)
	if e == nil || !(resource.IsSubscribable(e) || resource.IsHistorical(e)) {
		return nil
	}
	return seeThrough(ctx, func(ctx context.Context) error { return r.reconcileNow(ctx, index) })
}

func (r *RemoteResource) reconcileNow(ctx context.Context, index int) error {
	r.mu.Lock()
	lock := r.subscriptionLocks[index]
	if lock == nil {
		lock = &sync.Mutex{}
		r.subscriptionLocks[index] = lock
	}
	r.mu.Unlock()
	lock.Lock()
	defer lock.Unlock()
	r.mu.Lock()
	wanted := len(r.eventListeners[index]) > 0
	subscribed := r.subscribed[index]
	after, ok := r.eventCursors[index]
	if !ok {
		after = r.cursor
	}
	r.mu.Unlock()
	switch {
	case wanted && !subscribed:
		if _, err := r.conn.Subscribe(ctx, r.instanceID, index, after); err != nil {
			return err
		}
		r.mu.Lock()
		r.subscribed[index] = true
		r.mu.Unlock()
	case !wanted && subscribed:
		if err := r.conn.Unsubscribe(ctx, r.instanceID, index); err != nil {
			return err
		}
		r.mu.Lock()
		delete(r.subscribed, index)
		r.mu.Unlock()
	}
	return nil
}

// ---- fed by the connection ----------------------------------------------------------------

// setSnapshot seeds a value from an attach reply: it is state, not a change. A tensor the node
// sent without its elements reads as nil until it is loaded.
func (r *RemoteResource) setSnapshot(index int, age uint64, date time.Time, value any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if head, isHead := value.(*data.TensorHead); isHead {
		r.heads[index] = head
		value = nil
	}
	r.offsetsCounters[index]++
	r.values[index] = value
	r.ages[index] = age
	r.dates[index] = date
	if !r.cursor.IsEmpty() {
		r.propertyCursors[index] = resource.Cursor{Generation: r.cursor.Generation, Revision: age}
	}
	if age > r.cursor.Revision {
		r.cursor.Revision = age
	}
}

func isStale(previous resource.Cursor, had bool, cursor resource.Cursor) bool {
	return had && previous.Generation == cursor.Generation && previous.Revision >= cursor.Revision
}

func (r *RemoteResource) observeLocked(cursor resource.Cursor) {
	if r.cursor.IsEmpty() || r.cursor.Generation != cursor.Generation || cursor.Revision > r.cursor.Revision {
		r.cursor = cursor
	}
}

func (r *RemoteResource) updateProperty(index int, value any, cursor resource.Cursor, date time.Time) {
	declared := r.typeDef.PropertyAt(index)
	r.mu.Lock()
	previous, had := r.propertyCursors[index]
	if declared == nil || isStale(previous, had, cursor) || (r.dropUpdate != nil && r.dropUpdate(index)) {
		r.mu.Unlock()
		return
	}
	// The node validates before it sends, so this is a peer that broke its own declaration.
	// The update is dropped, the copy keeps its last valid value and age, and the node is
	// asked for the whole state.
	if describeStateMismatch(declared.ValueType, value) != "" {
		r.requestResynchronizationLocked(index, cursor.Revision)
		r.mu.Unlock()
		return
	}
	// A whole value is something later regions can build on again.
	delete(r.unsynchronized, index)
	// A head ends a load in flight and starts a new one when the tensor is wanted.
	visible, head, started := r.takeStateLocked(index, value)
	r.applyPropertyLocked(index, PropertyChange{Value: visible, Head: head}, cursor, date)
	if started != nil {
		r.pump(started)
	}
}

// describeStateMismatch says why a declared type does not accept the state of a property: a
// value, or the head of a tensor.
func describeStateMismatch(declared data.Tru, value any) string {
	if head, isHead := value.(*data.TensorHead); isHead {
		return data.DescribeHeadMismatch(declared, head)
	}
	return data.DescribeTensorMismatch(declared, value)
}

// regionOffset reads the offset of a region update: a list of non-negative integers.
func regionOffset(value any) ([]int, bool) {
	if value == nil {
		return nil, false
	}
	if _, isBytes := value.([]byte); isBytes {
		return nil, false
	}
	rv := reflect.ValueOf(value)
	if rv.Kind() != reflect.Slice {
		return nil, false
	}
	out := make([]int, rv.Len())
	for i := range out {
		n, err := asInt(rv.Index(i).Interface())
		if err != nil || n < 0 || n > 0xFFFF_FFFF {
			return nil, false
		}
		out[i] = int(n)
	}
	return out, true
}

// updatePropertyRegion applies a region update from the peer: the elements are copied into the
// tensor this proxy holds, which is then replaced by a new object over the same elements. An
// update that does not fit the copy is never guessed at: it is discarded and the whole state
// fetched.
//
// The property is in one of three states: loaded, where the tensor is the property's value;
// loading, where a buffer is being filled; and unloaded, where only the head is held. The check
// of the age the update builds on compares ages and not elements, so it is the same in all
// three. The value is the elements of the region, or a head when the region was too large to
// send: its shape, and no elements.
func (r *RemoteResource) updatePropertyRegion(index int, baseAge, offset, value any, cursor resource.Cursor, date time.Time) {
	r.mu.Lock()
	previous, had := r.propertyCursors[index]
	if r.typeDef.PropertyAt(index) == nil || isStale(previous, had, cursor) {
		r.mu.Unlock()
		return
	}
	// The whole value is on its way; this region may or may not be in it.
	if _, waiting := r.unsynchronized[index]; waiting {
		r.requestResynchronizationLocked(index, cursor.Revision)
		r.mu.Unlock()
		return
	}
	// A region of a ragged property is a region of its values tensor (docs/tensor-ragged.md,
	// "Region updates and region writes").
	head, load := r.heads[index], r.loads[index]
	var current data.AnyTensor
	heldRagged := data.AsRagged(r.values[index])
	if load != nil {
		current = load.buffer
	} else if head == nil {
		current, _ = data.ValuesOf(r.values[index])
	}
	elements := data.AsTensor(value)
	regionHead, _ := value.(*data.TensorHead)
	start, hasStart := regionOffset(offset)
	base, baseErr := asInt(baseAge)

	// What the region is a part of, and what it is.
	var whole, part data.TensorType
	known := true
	switch {
	case current != nil:
		whole = current.Type()
	case head != nil:
		whole = head.Type()
	default:
		known = false
	}
	switch {
	case elements != nil:
		part = elements.Type()
	case regionHead != nil:
		part = regionHead.Type()
	default:
		known = false
	}
	if r.cursor.Generation != cursor.Generation || // the update belongs to another generation
		baseErr != nil || r.ages[index] != uint64(base) || // this copy is at another age than the update builds on
		!known || !hasStart || part.Element != whole.Element || !data.RegionFits(whole.Sizes, start, part.Sizes) {
		r.requestResynchronizationLocked(index, cursor.Revision)
		r.mu.Unlock()
		return
	}
	change := PropertyChange{RegionOffset: start, Head: regionHead}
	var fetch *tensorLoad
	switch {
	case current != nil && elements != nil:
		region := data.TensorRegion{Offset: start, Value: elements}
		if err := current.AssignRegion(region); err != nil {
			r.requestResynchronizationLocked(index, cursor.Revision)
			r.mu.Unlock()
			return
		}
		change.Region = &region
	case current != nil:
		// The elements are fetched in chunks into the tensor held. Until they arrive the copy is
		// behind in that box.
		if load == nil {
			load = &tensorLoad{index: index, buffer: current, wrap: rewrapRagged(heldRagged)}
			r.loads[index] = load
		}
		load.pending = append(load.pending, data.PlanBoxChunks(start, regionHead.Shape, whole.ElementSize(), r.conn.chunkBytes())...)
		load.totalBytes += regionHead.ByteLength()
		fetch = load
	case elements != nil:
		// Unloaded: the age advances and the elements are dropped. A consumer is given them.
		change.Region = &data.TensorRegion{Offset: start, Value: elements}
	}
	change.Value = r.values[index]
	if current != nil && load == nil {
		// A new object over the same elements, so that code comparing references sees a change.
		if heldRagged != nil {
			if wrapped, err := heldRagged.WithValues(current.SameBuffer()); err == nil {
				change.Value = wrapped
			}
		} else {
			change.Value = current.SameBuffer()
		}
	}
	r.applyPropertyLocked(index, change, cursor, date)
	if fetch != nil {
		r.pump(fetch)
	}
}

// applyPropertyLocked records a property's new value and tells the listeners. It is called with
// r.mu held and releases it.
func (r *RemoteResource) applyPropertyLocked(index int, change PropertyChange, cursor resource.Cursor, date time.Time) {
	r.propertyCursors[index] = cursor
	r.observeLocked(cursor)
	r.values[index] = change.Value
	r.ages[index] = cursor.Revision
	change.Age = cursor.Revision
	if date.IsZero() {
		date = time.Now().UTC()
	}
	r.dates[index] = date
	listeners := append([]*func(PropertyChange){}, r.propertyListeners[index]...)
	r.mu.Unlock()
	for _, l := range listeners {
		f := *l
		r.conn.callbacks.post(func() { f(change) })
	}
}

// requestResynchronizationLocked marks a property as not trustworthy and asks the node for the
// whole state, once for any number of properties that fail while the request is in flight.
func (r *RemoteResource) requestResynchronizationLocked(index int, discarded uint64) {
	if newest, marked := r.unsynchronized[index]; !marked || discarded > newest {
		r.unsynchronized[index] = discarded
	}
	if r.resynchronizing {
		return
	}
	r.resynchronizing = true
	go r.conn.resynchronize(r)
}

// mergeResynchronization merges the whole state the node sent in answer to a
// resynchronization. A property this proxy already holds at a newer revision is kept, and so is
// the last valid value of a property whose new value breaks its declaration.
func (r *RemoteResource) mergeResynchronization(state []snapshotEntry, cursor resource.Cursor) {
	r.mu.Lock()
	sameGeneration := !r.cursor.IsEmpty() && r.cursor.Generation == cursor.Generation
	if sameGeneration {
		r.observeLocked(cursor)
	} else {
		// A new generation discards the cursors of the old one, so every property is taken.
		r.cursor = cursor
		r.propertyCursors = map[int]resource.Cursor{}
		r.eventCursors = map[int]resource.Cursor{}
	}
	again := false
	var started []*tensorLoad
	for _, entry := range state {
		declared := r.typeDef.PropertyAt(entry.index)
		if declared == nil {
			continue
		}
		discarded, marked := r.unsynchronized[entry.index]
		// An update newer than this snapshot was discarded while it was on its way.
		if marked && sameGeneration && discarded > entry.age {
			again = true
			continue
		}
		delete(r.unsynchronized, entry.index)
		// Not applied, and not asked for again: the node would send the same value.
		if describeStateMismatch(declared.ValueType, entry.value) != "" {
			continue
		}
		// A marked property takes the snapshot even at the revision already recorded: the
		// revision is right and the content is what could not be trusted.
		propertyCursor := resource.Cursor{Generation: cursor.Generation, Revision: entry.age}
		previous, had := r.propertyCursors[entry.index]
		if !marked && sameGeneration && isStale(previous, had, propertyCursor) {
			continue
		}
		// A head ends a load in flight and starts a new one when the tensor is wanted.
		visible, head, load := r.takeStateLocked(entry.index, entry.value)
		if load != nil {
			started = append(started, load)
		}
		r.applyPropertyLocked(entry.index, PropertyChange{Value: visible, Head: head}, propertyCursor, entry.date)
		r.mu.Lock()
	}
	r.resynchronizing = false
	r.tellResynchronizedLocked(true)
	// The node dropped the event subscriptions with the old attachment.
	subscribed := r.subscribed
	r.subscribed = map[int]bool{}
	if again {
		for index, revision := range r.unsynchronized {
			r.requestResynchronizationLocked(index, revision)
			break
		}
	}
	r.mu.Unlock()
	for _, load := range started {
		r.pump(load)
	}
	for index := range subscribed {
		go func(index int) {
			if err := r.reconcile(context.Background(), index); err != nil {
				log.Printf("esiur: could not subscribe again to event %d of resource %d: %v", index, r.instanceID, err)
			}
		}(index)
	}
}

func (r *RemoteResource) applyEvent(index int, value any, cursor resource.Cursor) {
	r.mu.Lock()
	previous, had := r.eventCursors[index]
	if r.typeDef.EventAt(index) == nil || isStale(previous, had, cursor) {
		r.mu.Unlock()
		return
	}
	r.eventCursors[index] = cursor
	r.observeLocked(cursor)
	listeners := append([]*func(any){}, r.eventListeners[index]...)
	r.mu.Unlock()
	for _, l := range listeners {
		f := *l
		r.conn.callbacks.post(func() { f(value) })
	}
}

// ---- remote resources on the connection ---------------------------------------------------

// composeResource is how a resource object is written to this peer. A proxy this connection
// attached is the peer's own resource (a local reference from the receiver's view); a resource
// of this node's warehouse is one the peer attaches to (a remote reference).
func (c *Connection) composeResource(value any) (data.ResourceID, bool) {
	switch v := value.(type) {
	case *RemoteResource:
		if v != nil && v.conn == c {
			return data.ResourceID{Local: true, ID: v.instanceID}, true
		}
		return data.ResourceID{}, false
	case resource.Resource:
		i := resource.InstanceOf(v)
		if c.warehouse == nil || i == nil || i.Warehouse != c.warehouse {
			return data.ResourceID{}, false
		}
		return data.ResourceID{Local: false, ID: i.ID}, true
	}
	return data.ResourceID{}, false
}

// Get resolves a resource link on the peer ("sys/greeter") and attaches to it.
func (c *Connection) Get(ctx context.Context, link string) (*RemoteResource, error) {
	id, err := c.ResourceID(ctx, link)
	if err != nil {
		return nil, err
	}
	return c.Attach(ctx, id)
}

// ResourceID is the instance id of the resource at link.
func (c *Connection) ResourceID(ctx context.Context, link string) (uint32, error) {
	found, err := c.RequestWith(ctx, packet.GetResourceIDByLink, RequestOptions{KeepReferences: true}, link)
	if err != nil {
		return 0, err
	}
	if r, ok := found.(data.ResourceID); ok {
		return r.ID, nil
	}
	if _, isBool := found.(bool); !isBool {
		if i, ok := data.ToInt64(found); ok {
			return uint32(i), nil
		}
	}
	return 0, malformed("GetResourceIdByLink did not return a resource id.")
}

// Attach attaches to the peer's resource id: fetch its type and current property values, and
// start receiving its notifications. Attaching again returns the same proxy. Callers that attach
// to it at the same time share one attach, so it is not bound to the ctx of any of them: ctx
// bounds only the wait, and what it gave up on is attached all the same.
func (c *Connection) Attach(ctx context.Context, id uint32) (*RemoteResource, error) {
	c.mu.Lock()
	existing, detaching := c.attached[id], c.detaching[id]
	if existing != nil && detaching == nil {
		c.mu.Unlock()
		return existing, nil
	}
	call := c.attaching[id]
	if call == nil {
		call = &attachCall{done: make(chan struct{})}
		c.attaching[id] = call
		go c.attachShared(context.WithoutCancel(ctx), id, call, detaching)
	}
	c.mu.Unlock()
	select {
	case <-call.done:
		return call.resource, call.err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// attachShared attaches to resource id for all who wait for call, once a detach from it that is
// in flight has ended.
func (c *Connection) attachShared(ctx context.Context, id uint32, call *attachCall, detaching *detachCall) {
	defer func() {
		if r := recover(); r != nil {
			log.Printf("esiur: the attach of resource %d panicked: %v", id, r)
			call.resource, call.err = nil, core.NewError(core.Exception, core.RuntimeException, fmt.Sprint(r))
		}
		c.mu.Lock()
		delete(c.attaching, id)
		delete(c.needed, id)
		c.mu.Unlock()
		close(call.done)
	}()
	if detaching != nil {
		<-detaching.done
		c.mu.Lock()
		existing := c.attached[id]
		c.mu.Unlock()
		if existing != nil { // the peer refused to detach it
			call.resource = existing
			return
		}
	}
	call.resource, call.err = c.attach(ctx, id)
}

func (c *Connection) attach(ctx context.Context, id uint32) (*RemoteResource, error) {
	result, err := c.RequestWith(ctx, packet.AttachResource, RequestOptions{KeepReferences: true}, int64(id))
	if err != nil {
		return nil, err
	}
	// [type id, generation, revision, link, hops, property values]
	reply := asList(result)
	if len(reply) < 5 {
		return nil, malformed("AttachResource did not return the resource's description.")
	}
	typeID, err := asInt(reply[0])
	if err != nil {
		return nil, err
	}
	cursor, err := resource.CursorFromWire(reply[1], reply[2])
	if err != nil {
		return nil, malformed("%v", err)
	}
	td, err := c.typeDefOf(ctx, id, uint64(typeID))
	if err != nil {
		return nil, err
	}
	link, _ := reply[3].(string)
	hops, _ := data.ToInt64(reply[4])
	reportedType := td.ID()
	if reportedType == 0 {
		reportedType = uint64(typeID)
	}
	r := newRemoteResource(c, id, td, reportedType, cursor, link, int(hops))
	// Published before its values are decoded, so a value that refers back to this resource
	// resolves to it instead of waiting for an attach that is waiting on it.
	c.mu.Lock()
	c.needed[id] = r
	c.mu.Unlock()
	if len(reply) > 5 {
		if raw, ok := reply[5].([]byte); ok {
			state, err := c.readSnapshot(ctx, r, raw)
			if err != nil {
				return nil, err
			}
			for _, entry := range state {
				r.setSnapshot(entry.index, entry.age, entry.date, entry.value)
			}
		}
	}
	c.mu.Lock()
	c.attached[id] = r
	c.mu.Unlock()
	// Tensors within the connection's bound are loaded before the attach completes, so code
	// that reads the property finds the tensor.
	if err := r.loadWanted(ctx); err != nil {
		c.mu.Lock()
		delete(c.attached, id)
		delete(c.needed, id)
		c.mu.Unlock()
		// The next attach waits for this one, so it cannot overtake the detach.
		_, _ = c.Request(ctx, packet.DetachResource, int64(id))
		return nil, err
	}
	return r, nil
}

// snapshotEntry is the state of one property in an attach reply.
type snapshotEntry struct {
	index int
	age   uint64
	date  time.Time
	value any
}

// readSnapshot reads the (age, date, value) triples, one per property in definition order.
func (c *Connection) readSnapshot(ctx context.Context, r *RemoteResource, raw []byte) ([]snapshotEntry, error) {
	parser := c.Parser()
	offset := 0
	state := make([]snapshotEntry, 0, len(r.typeDef.Properties))
	for _, p := range r.typeDef.Properties {
		var parts [3]any
		decodedBefore := data.WellKnownRecordsDecoded()
		for k := range parts {
			// The value of a property is one of the positions where a tensor may arrive
			// without its elements.
			parse := parser.ParseAt
			if k == 2 {
				parse = parser.ParseStateAt
			}
			v, used, err := parse(raw, offset)
			if err != nil {
				return nil, decodeFailure(err)
			}
			parts[k] = v
			offset += used
		}
		age, _ := asInt(parts[0])
		date, _ := parts[1].(time.Time)
		// A QuantizedTensor in the value that breaks the rules of its own fails the attach of the
		// resource (docs/tensor-quantized.md, "Validation").
		if err := data.ValidateQuantizedReceived(parts[2], data.WellKnownRecordsDecoded() != decodedBefore); err != nil {
			return nil, quantizedRefusal(err)
		}
		value, err := c.resolveValue(ctx, parts[2])
		if err != nil {
			return nil, err
		}
		state = append(state, snapshotEntry{p.Index, uint64(age), date, value})
	}
	return state, nil
}

// resynchronize fetches the whole state of a resource whose copy can no longer be trusted (a
// region update that does not fit it). This library has no reattach yet, so the state comes
// from a detach and a new attach; the proxy stays the attached one meanwhile.
func (c *Connection) resynchronize(r *RemoteResource) {
	ctx := context.Background()
	err := func() error {
		if _, err := c.Request(ctx, packet.DetachResource, int64(r.instanceID)); err != nil {
			return err
		}
		result, err := c.RequestWith(ctx, packet.AttachResource, RequestOptions{KeepReferences: true}, int64(r.instanceID))
		if err != nil {
			return err
		}
		reply := asList(result)
		if len(reply) < 5 {
			return malformed("AttachResource did not return the resource's description.")
		}
		cursor, err := resource.CursorFromWire(reply[1], reply[2])
		if err != nil {
			return malformed("%v", err)
		}
		var state []snapshotEntry
		if len(reply) > 5 {
			if raw, ok := reply[5].([]byte); ok {
				if state, err = c.readSnapshot(ctx, r, raw); err != nil {
					return err
				}
			}
		}
		r.mergeResynchronization(state, cursor)
		return nil
	}()
	if err != nil {
		// The properties stay marked, so the next update that cannot be applied asks again.
		r.mu.Lock()
		r.resynchronizing = false
		r.tellResynchronizedLocked(false)
		r.mu.Unlock()
		log.Printf("esiur: could not resynchronize resource %d: %v", r.instanceID, err)
	}
}

// typeDefOf is the definition of an attached resource's type: by the id the peer reported, and
// through the resource itself when the peer does not serve the type by id.
func (c *Connection) typeDefOf(ctx context.Context, instanceID uint32, typeID uint64) (*resource.TypeDef, error) {
	if typeID != 0 {
		if td, err := c.FetchTypeDef(ctx, typeID); err == nil {
			return td, nil
		}
	}
	return c.FetchTypeDefByResourceID(ctx, instanceID)
}

// FetchTypeDef is a type's definition by the id the peer knows it by.
// A well-known definition (docs/tensor-quantized.md) is never asked of a peer: an id in the
// reserved range fails at once and nothing is sent.
func (c *Connection) FetchTypeDef(ctx context.Context, typeID uint64) (*resource.TypeDef, error) {
	if data.IsWellKnownTypeDefID(typeID) {
		return nil, malformed("%s", data.WellKnownNotFetchedError(typeID))
	}
	c.mu.Lock()
	known := c.typedefs[typeID]
	c.mu.Unlock()
	if known != nil {
		return known, nil
	}
	info, err := c.Request(ctx, packet.TypeDefByID, typeID)
	if err != nil {
		return nil, err
	}
	return c.rememberTypeDef(info, typeID)
}

// FetchTypeDefByResourceID is the definition of the type of the peer's resource instanceID.
func (c *Connection) FetchTypeDefByResourceID(ctx context.Context, instanceID uint32) (*resource.TypeDef, error) {
	info, err := c.Request(ctx, packet.TypeDefByResourceID, int64(instanceID))
	if err != nil {
		return nil, err
	}
	return c.rememberTypeDef(info, 0)
}

func (c *Connection) rememberTypeDef(info any, requested uint64) (*resource.TypeDef, error) {
	if raw, ok := info.([]byte); ok {
		// esiur-ts sends the definition as raw data holding a complete TypeDef TDU.
		v, err := c.Parser().Parse(raw)
		if err != nil {
			return nil, decodeFailure(err)
		}
		info = v
	}
	ti, ok := info.(*data.TypeDefInfo)
	if !ok {
		return nil, malformed("The peer did not return a TypeDef.")
	}
	// A definition for an id in the reserved range is never taken from a peer, nor cached.
	if data.IsWellKnownTypeDefID(ti.ID) {
		return nil, malformed("%s", data.WellKnownNotFetchedError(ti.ID))
	}
	td := resource.NewTypeDef(ti)
	c.mu.Lock()
	if ti.ID != 0 {
		c.typedefs[ti.ID] = td
	} else if requested != 0 {
		c.typedefs[requested] = td
	}
	c.mu.Unlock()
	return td, nil
}

// Invoke calls function index of the peer's resource instanceID, its arguments by position.
func (c *Connection) Invoke(ctx context.Context, instanceID uint32, index int, args ...any) (any, error) {
	return c.call(ctx, packet.InvokeFunction, []any{instanceID, uint16(index)}, argsList(args), CallOptions{})
}

// InvokeIndexed calls function index of the peer's resource instanceID with the arguments keyed
// by their index, the ones left out taking their defaults (the indexed form of
// docs/tensor-arguments.md, "Call requests").
func (c *Connection) InvokeIndexed(ctx context.Context, instanceID uint32, index int, args map[uint8]any) (any, error) {
	if args == nil {
		args = map[uint8]any{}
	}
	return c.call(ctx, packet.InvokeFunction, []any{instanceID, uint16(index)}, args, CallOptions{})
}

// StaticCall calls static function index of the peer's type typeID.
func (c *Connection) StaticCall(ctx context.Context, typeID uint64, index int, args ...any) (any, error) {
	return c.call(ctx, packet.StaticCall, []any{typeID, uint16(index)}, argsList(args), CallOptions{})
}

// ProcedureCall calls the peer's procedure name.
func (c *Connection) ProcedureCall(ctx context.Context, name string, args ...any) (any, error) {
	return c.call(ctx, packet.ProcedureCall, []any{name}, argsList(args), CallOptions{})
}

func argsList(args []any) []any {
	if args == nil {
		return []any{}
	}
	return args
}

// SetProperty writes property index of the peer's resource instanceID.
func (c *Connection) SetProperty(ctx context.Context, instanceID uint32, index int, value any) error {
	_, err := c.Request(ctx, packet.SetProperty, int64(instanceID), uint16(index), value)
	return err
}

// Subscribe asks the peer to push event index of resource instanceID. Occurrences it replays
// arrive before this returns.
func (c *Connection) Subscribe(ctx context.Context, instanceID uint32, index int, after resource.Cursor) (resource.Cursor, error) {
	result, err := c.Request(ctx, packet.Subscribe, int64(instanceID), uint16(index), after.Generation[:], after.Revision)
	if err != nil {
		return resource.Cursor{}, err
	}
	c.mu.Lock()
	tail := c.notifyTail
	c.mu.Unlock()
	if tail != nil {
		select {
		case <-tail:
		case <-ctx.Done():
			return resource.Cursor{}, ctx.Err()
		}
	}
	values := asList(result)
	if len(values) < 2 {
		return resource.Cursor{}, malformed("Subscribe did not return a cursor.")
	}
	cursor, err := resource.CursorFromWire(values[0], values[1])
	if err != nil {
		return resource.Cursor{}, malformed("%v", err)
	}
	return cursor, nil
}

// Unsubscribe stops the peer pushing event index of resource instanceID.
func (c *Connection) Unsubscribe(ctx context.Context, instanceID uint32, index int) error {
	_, err := c.Request(ctx, packet.Unsubscribe, int64(instanceID), uint16(index))
	return err
}

// Detach stops receiving a resource's notifications; it keeps living for other peers. ctx bounds
// only the wait: a detach that was sent is seen through, and attaching again waits for it.
func (c *Connection) Detach(ctx context.Context, instanceID uint32) error {
	c.mu.Lock()
	call := c.detaching[instanceID]
	if call == nil {
		call = &detachCall{done: make(chan struct{})}
		c.detaching[instanceID] = call
		go func() {
			_, err := c.Request(context.WithoutCancel(ctx), packet.DetachResource, int64(instanceID))
			c.mu.Lock()
			call.err = err
			if err == nil {
				delete(c.attached, instanceID)
			}
			delete(c.detaching, instanceID)
			c.mu.Unlock()
			close(call.done)
		}()
	}
	c.mu.Unlock()
	select {
	case <-call.done:
		return call.err
	case <-ctx.Done():
		return ctx.Err()
	}
}

// resolveValue replaces the peer's resource references in a decoded value with attached
// proxies.
func (c *Connection) resolveValue(ctx context.Context, value any) (any, error) {
	if !hasRemoteReference(value) {
		return value, nil
	}
	switch v := value.(type) {
	case data.ResourceID:
		if v.Local {
			return v, nil
		}
		return c.resolveResource(ctx, v.ID)
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			r, err := c.resolveValue(ctx, item)
			if err != nil {
				return nil, err
			}
			out[i] = r
		}
		return out, nil
	case data.Map:
		out := make(data.Map, len(v))
		for i, e := range v {
			k, err := c.resolveValue(ctx, e.Key)
			if err != nil {
				return nil, err
			}
			val, err := c.resolveValue(ctx, e.Value)
			if err != nil {
				return nil, err
			}
			out[i] = data.MapEntry{Key: k, Value: val}
		}
		return out, nil
	case data.TypedTuple:
		values, err := c.resolveValue(ctx, v.Values)
		if err != nil {
			return nil, err
		}
		return data.TypedTuple{Types: v.Types, Values: values.([]any)}, nil
	}
	rv := reflect.ValueOf(value)
	if rv.Kind() == reflect.Map {
		out := reflect.MakeMapWithSize(rv.Type(), rv.Len())
		for _, k := range rv.MapKeys() {
			r, err := c.resolveValue(ctx, rv.MapIndex(k).Interface())
			if err != nil {
				return nil, err
			}
			if r == nil {
				out.SetMapIndex(k, reflect.Zero(rv.Type().Elem()))
			} else {
				out.SetMapIndex(k, reflect.ValueOf(r))
			}
		}
		return out.Interface(), nil
	}
	return value, nil
}

func (c *Connection) resolveResource(ctx context.Context, id uint32) (*RemoteResource, error) {
	c.mu.Lock()
	r := c.attached[id]
	if r == nil || c.detaching[id] != nil {
		r = c.needed[id]
	}
	c.mu.Unlock()
	if r != nil {
		return r, nil
	}
	return c.Attach(ctx, id)
}

// resourceNotification handles PropertyModified, PropertyRegionModified and EventOccurred. Values that refer to
// resources are attached first, and nothing overtakes a notification still waiting for that,
// so listeners see changes in the order the peer made them.
func (c *Connection) resourceNotification(action uint8, tdu *data.ParsedTdu) error {
	decodedBefore := data.WellKnownRecordsDecoded()
	values, valueErr, err := c.decodeNotification(action, tdu)
	if err != nil {
		return err
	}
	if valueErr != nil {
		// A value past a parser limit is refused like any other packet past one.
		if errors.Is(valueErr, data.ErrLimit) {
			return valueErr
		}
		// A value this version cannot decode, such as a type of a later one: the notification
		// is dropped and the connection kept. It takes its place in the order of arrival, so
		// the copy is marked after the changes before it were applied.
		c.inOrder(false, func() { c.dropNotification(action, values, valueErr) })
		return nil
	}
	// A QuantizedTensor in the value that breaks the rules of its own, at any depth, is checked
	// here, before references are resolved; the notification is dropped in its turn
	// (docs/tensor-quantized.md, "Validation"). A region is a tensor and is not checked.
	var refused error
	if action != packet.PropertyRegionModified && len(values) > 5 {
		refused = data.ValidateQuantizedReceived(values[5], data.WellKnownRecordsDecoded() != decodedBefore)
	}
	if refused != nil || !hasRemoteReference(values) {
		c.inOrder(false, func() { c.applyNotification(action, values, refused) })
		return nil
	}
	c.inOrder(true, func() {
		resolved, err := c.resolveValue(context.Background(), values)
		if err != nil {
			log.Printf("esiur: closing a connection after a failed notification: %v", err)
			c.Close()
			return
		}
		c.applyNotification(action, resolved, nil)
	})
	return nil
}

// decodeNotification decodes the values of a resource notification, up to its value: the items
// a later version appends after it are not read. The value of a PropertyModified and of a
// PropertyRegionModified is the state of a property, where a tensor may arrive without its
// elements; a head anywhere else stays a parse error. A value that cannot be decoded is
// reported as valueErr, with the items before it; anything else that cannot be decoded is err.
func (c *Connection) decodeNotification(action uint8, tdu *data.ParsedTdu) (values []any, valueErr, err error) {
	if tdu == nil {
		return nil, nil, nil
	}
	switch action {
	case packet.PropertyModified:
		return c.Parser().DecodeNotificationList(tdu, 5, true)
	case packet.PropertyRegionModified:
		// The Value of a region is a tensor, or a tensor head; never a ragged head.
		return c.Parser().DecodeRegionNotificationList(tdu, 7)
	}
	return c.Parser().DecodeNotificationList(tdu, 5, false)
}

// notificationTarget reads the items every resource notification starts with: the resource,
// the cursor of the change and the member's index. ok is false when there is nothing to do:
// the resource is not attached, or the items are malformed and the connection was closed.
func (c *Connection) notificationTarget(values []any) (r *RemoteResource, cursor resource.Cursor, index int, ok bool) {
	fail := func(err error) {
		log.Printf("esiur: closing a connection after a malformed notification: %v", err)
		c.Close()
	}
	if len(values) < 5 {
		fail(fmt.Errorf("a notification carries six values, and eight for a region"))
		return nil, cursor, 0, false
	}
	id, err := asInt(values[0])
	if err != nil {
		fail(err)
		return nil, cursor, 0, false
	}
	c.mu.Lock()
	r = c.attached[uint32(id)]
	c.mu.Unlock()
	if r == nil {
		return nil, cursor, 0, false // detached, or still being attached
	}
	if cursor, err = resource.CursorFromWire(values[1], values[2]); err != nil {
		fail(err)
		return nil, cursor, 0, false
	}
	position, err := asInt(values[4])
	if err != nil {
		fail(err)
		return nil, cursor, 0, false
	}
	return r, cursor, int(position), true
}

// dropNotification is the end of a notification whose value could not be decoded. An event is
// lost. A property is no longer what the node holds, so its copy is marked and the whole state
// asked for.
func (c *Connection) dropNotification(action uint8, values []any, reason error) {
	if len(values) < 5 {
		// A head where the target is (docs/tensor-arguments.md, "Where a head is valid"): the
		// notification names nothing this side can mark, and it is dropped all the same.
		log.Printf("esiur: dropping notification 0x%02X: %v", action, reason)
		return
	}
	r, cursor, index, ok := c.notificationTarget(values)
	if !ok {
		return
	}
	log.Printf("esiur: dropping notification 0x%02X of resource %d, member %d: %v", action, r.instanceID, index, reason)
	if action == packet.EventOccurred {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	previous, had := r.propertyCursors[index]
	if r.typeDef.PropertyAt(index) == nil || isStale(previous, had, cursor) {
		return
	}
	r.requestResynchronizationLocked(index, cursor.Revision)
}

// applyNotification applies a decoded notification; refused is why its QuantizedTensor is
// refused, and the notification dropped, nil when it is not.
func (c *Connection) applyNotification(action uint8, value any, refused error) {
	// [instance id, generation, revision, date, member index, value], and for a region
	// [instance id, generation, revision, date, member index, base age, offset, elements]
	values := asList(value)
	if len(values) < 6 || (action == packet.PropertyRegionModified && len(values) < 8) {
		log.Printf("esiur: closing a connection after a malformed notification: a notification carries six values, and eight for a region")
		c.Close()
		return
	}
	r, cursor, index, ok := c.notificationTarget(values)
	if !ok {
		return
	}
	date, _ := values[3].(time.Time)
	// A QuantizedTensor that breaks the rules of its own is dropped: the property keeps its value,
	// an event is lost, and nothing is asked again, since the node would send the same record
	// (docs/tensor-quantized.md, "Validation").
	if refused != nil {
		log.Printf("esiur: dropping notification 0x%02X of resource %d, member %d: %v", action, r.instanceID, index, refused)
		return
	}
	if action == packet.PropertyModified {
		r.updateProperty(int(index), values[5], cursor, date)
	} else if action == packet.PropertyRegionModified {
		r.updatePropertyRegion(int(index), values[5], values[6], values[7], cursor, date)
	} else {
		r.applyEvent(int(index), values[5], cursor)
	}
}
