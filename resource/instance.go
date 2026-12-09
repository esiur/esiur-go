package resource

import (
	"context"
	"crypto/rand"
	"fmt"
	"log"
	"reflect"
	"sync"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
)

// PropertyModified describes one property change.
type PropertyModified struct {
	Resource   Resource
	Index      int
	Value      any
	Age        uint64
	Cursor     Cursor
	RecordedAt time.Time
	// Region is the part that changed, for a region update; nil for a whole-value modification.
	// Value is the whole value either way.
	Region *data.TensorRegion
	// BaseAge is the age the property had just before a region update; 0 for a whole value.
	BaseAge uint64
}

// EventOccurred describes one raised event.
type EventOccurred struct {
	Resource   Resource
	Index      int
	Value      any
	Cursor     Cursor
	RecordedAt time.Time
}

// Instance is what a warehouse knows about one resource: its id, name and store, its type, and
// the ordered stream of changes it has made. Every property change and every raised event takes
// the next revision of the stream; a peer compares revisions to drop what it has seen.
type Instance struct {
	Warehouse *Warehouse
	ID        uint32
	Name      string
	Resource  Resource
	Store     Store
	Type      *HostedType

	// journal orders the changes of the resource. A revision is taken, the store written and
	// the listeners told while it is held, so every listener sees the changes in the order of
	// their revisions; a region is read and its reader called under it too (ReadRegion), and so
	// is what Synchronize runs. It is not reentrant: a listener, a RegionWriteHandler or a
	// function given to Synchronize, UpdateRegion or ReadRegion must not modify this resource.
	journal sync.Mutex

	mu                sync.Mutex
	variables         map[string]any
	destroyed         bool
	cursor            Cursor
	ages              []uint64
	dates             []time.Time
	propertyListeners []*func(PropertyModified)
	eventListeners    []*func(EventOccurred)
	destroyListeners  []*func(Resource)
}

func newInstance(w *Warehouse, id uint32, name string, r Resource, store Store, hosted *HostedType) *Instance {
	i := &Instance{
		Warehouse: w, ID: id, Name: name, Resource: r, Store: store, Type: hosted,
		variables: map[string]any{},
		ages:      make([]uint64, len(hosted.Properties)),
		dates:     make([]time.Time, len(hosted.Properties)),
	}
	if _, err := rand.Read(i.cursor.Generation[:]); err != nil {
		panic(err)
	}
	return i
}

func (i *Instance) String() string {
	return fmt.Sprintf("<Instance #%d %q %s>", i.ID, i.Link(), i.Type.Name())
}

// Variable reads free-form per-resource state kept by stores and managers.
func (i *Instance) Variable(name string) (any, bool) {
	i.mu.Lock()
	defer i.mu.Unlock()
	v, ok := i.variables[name]
	return v, ok
}

// SetVariable writes free-form per-resource state.
func (i *Instance) SetVariable(name string, value any) {
	i.mu.Lock()
	defer i.mu.Unlock()
	i.variables[name] = value
}

// IsDestroyed reports whether the resource was destroyed.
func (i *Instance) IsDestroyed() bool {
	i.mu.Lock()
	defer i.mu.Unlock()
	return i.destroyed
}

// Link is the path a peer resolves to reach this resource, such as "sys/greeter".
func (i *Instance) Link() string {
	if any(i.Resource) == any(i.Store) {
		return i.Name // a store's link is its own name
	}
	storeName := ""
	if si := InstanceOf(i.Store); si != nil {
		storeName = si.Name
	}
	return storeName + "/" + i.Store.Link(i.Resource)
}

// Cursor is the position of the latest change.
func (i *Instance) Cursor() Cursor {
	i.mu.Lock()
	defer i.mu.Unlock()
	return i.cursor
}

// AgeOf is the revision at which property index last changed (0 if it never has).
func (i *Instance) AgeOf(index int) uint64 {
	i.mu.Lock()
	defer i.mu.Unlock()
	if index < 0 || index >= len(i.ages) {
		return 0
	}
	return i.ages[index]
}

var epoch = time.Unix(0, 0).UTC()

// ModifiedAt is when property index last changed; the Unix epoch if it never has.
func (i *Instance) ModifiedAt(index int) time.Time {
	i.mu.Lock()
	defer i.mu.Unlock()
	if index < 0 || index >= len(i.dates) || i.dates[index].IsZero() {
		return epoch
	}
	return i.dates[index]
}

func (i *Instance) field(f []int) reflect.Value {
	return reflect.ValueOf(i.Resource).Elem().FieldByIndex(f)
}

// ValueOf is the current value of property index.
func (i *Instance) ValueOf(index int) any {
	return i.field(i.Type.Properties[index].field).Addr().Interface().(propertyField).getAny()
}

// SetValue converts value to the property's Go type and sets it (notifying peers).
func (i *Instance) SetValue(index int, value any) error {
	p := i.Type.Properties[index]
	v, err := data.Convert(value, p.Type)
	if err != nil {
		return err
	}
	return i.field(p.field).Addr().Interface().(propertyField).setAny(v)
}

// ModifiedRegion says that part of a tensor property was changed in place, and publishes only
// that part. Change the elements first, then name the region:
//
//	weights := m.Weights.Get()
//	copy(weights.Data[row*columns:], newRow)
//	err := m.Instance().ModifiedRegion("weights", []int{row, 0}, []int{1, columns})
//
// name is the property's exported name or the name of its Go field. The region is copied out of
// the tensor here, takes the next revision like any modification, and reaches attached peers
// as a PropertyRegionModified. A region never changes the shape; Set the property to replace
// the tensor.
//
// Elements that are changed while a peer reads a region of the tensor, or writes one, are
// changed without the lock those run under. UpdateRegion changes them under it.
func (i *Instance) ModifiedRegion(name string, offset, size []int) error {
	return i.UpdateRegion(name, offset, size, nil)
}

// UpdateRegion is ModifiedRegion for a change that is made here: change is called to write the
// elements of the region into the tensor, and the region is then published, as one unit with
// respect to the region reads and region writes of peers and to every other modification of
// the resource. change must not modify the resource in any other way.
//
//	err := m.Instance().UpdateRegion("weights", []int{row, 0}, []int{1, columns}, func() {
//		copy(m.Weights.Get().Data[row*columns:], newRow)
//	})
func (i *Instance) UpdateRegion(name string, offset, size []int, change func()) error {
	index := i.propertyIndex(name)
	if index < 0 {
		return fmt.Errorf("%s has no property %q.", i.Type.Name(), name)
	}
	property := i.Type.Properties[index]
	i.journal.Lock()
	defer i.journal.Unlock()
	whole := i.ValueOf(index)
	tensor, described := data.ValuesOf(whole)
	if tensor == nil {
		return fmt.Errorf("Property `%s` holds no tensor to take a region of.", property.Name)
	}
	if !data.RegionFits(tensor.Type().Sizes, offset, size) {
		return fmt.Errorf("Property `%s` is %s and %s.", property.Name, described, data.DescribeMissingRegion(offset, size))
	}
	if change != nil {
		change()
	}
	// Copied once, inside the lock, so nothing downstream keeps a reference into the live
	// tensor and two updates of the same elements are applied by a receiver in the order
	// their contents were read.
	part, err := tensor.CopyRegion(offset, size)
	if err != nil {
		return err
	}
	i.commitRegion(index, whole, &data.TensorRegion{Offset: append([]int{}, offset...), Value: part})
	return nil
}

func (i *Instance) propertyIndex(name string) int {
	for k, p := range i.Type.Properties {
		if p.Name == name || p.GoName == name {
			return k
		}
	}
	return -1
}

// commitRegion is the tail of a region modification, inside the journal lock: the next
// revision, the store and the listeners. The region is already separate from the tensor.
func (i *Instance) commitRegion(index int, whole any, region *data.TensorRegion) uint64 {
	i.mu.Lock()
	// The revision this region builds on. A receiver whose copy is at another revision has
	// missed something and asks for the whole value.
	base := i.ages[index]
	cursor := i.nextCursorLocked()
	now := time.Now().UTC()
	i.ages[index] = cursor.Revision
	i.dates[index] = now
	listeners := append([]*func(PropertyModified){}, i.propertyListeners...)
	i.mu.Unlock()
	if store, ok := i.Store.(RegionStore); ok {
		store.ModifyRegion(i.Resource, index, *region, whole, cursor.Revision, now)
	} else {
		i.Store.Modify(i.Resource, index, whole, cursor.Revision, now)
	}
	change := PropertyModified{i.Resource, index, whole, cursor.Revision, cursor, now, region, base}
	for _, l := range listeners {
		safely(func() { (*l)(change) })
	}
	return cursor.Revision
}

// RegionWriteHandler is implemented by a resource that wants to see a region write of a peer
// before it is applied. RegionWriting runs inside the lock that orders the changes of the
// resource, with the tensor as it is before the write. An error refuses the write, and its
// message is what the peer receives. The region must not be kept, and the method must not
// modify the resource. The connection the write came through is in ctx (ep.ConnectionFrom).
type RegionWriteHandler interface {
	RegionWriting(ctx context.Context, property *HostedProperty, region data.TensorRegion) error
}

// WriteRegion applies a region write of a peer to property index: the checks, the resource's
// own say (RegionWriteHandler), the elements and the modification are one unit. With baseAge
// the write is applied only when the property is still at that revision, and refused with
// core.RevisionConflict otherwise. It returns the revision the write was given. elements is
// kept as the region the modification carries.
func (i *Instance) WriteRegion(ctx context.Context, index int, offset []int, elements data.AnyTensor, baseAge *uint64) (uint64, error) {
	if index < 0 || index >= len(i.Type.Properties) {
		return 0, fmt.Errorf("%s has no property %d.", i.Type.Name(), index)
	}
	property := &i.Type.Properties[index]
	i.journal.Lock()
	defer i.journal.Unlock()
	if !property.RegionWritable {
		return 0, fmt.Errorf("Property `%s` does not accept region writes.", property.Name)
	}
	whole := i.ValueOf(index)
	tensor, described := data.ValuesOf(whole)
	if tensor == nil {
		return 0, fmt.Errorf("Property `%s` holds no tensor to take a region of.", property.Name)
	}
	if data.AsTensor(elements) == nil {
		return 0, fmt.Errorf("Property `%s` cannot take a region that is no tensor.", property.Name)
	}
	if element := elements.Type().Element; element != tensor.Type().Element {
		return 0, fmt.Errorf("Property `%s` is %s and cannot take a region of Tensor<%s>.", property.Name, described, element)
	}
	size := elements.Type().Sizes
	if !data.RegionFits(tensor.Type().Sizes, offset, size) {
		return 0, fmt.Errorf("Property `%s` is %s and %s.", property.Name, described, data.DescribeMissingRegion(offset, size))
	}
	i.mu.Lock()
	current := i.ages[index]
	i.mu.Unlock()
	if baseAge != nil && *baseAge != current {
		return 0, &core.Error{Type: core.Exception, Code: core.RevisionConflict,
			Message: fmt.Sprintf("Property `%s` is at revision %d and the write builds on revision %d.", property.Name, current, *baseAge)}
	}
	region := &data.TensorRegion{Offset: append([]int{}, offset...), Value: elements}
	// The resource sees the write before anything has changed.
	if handler, ok := i.Resource.(RegionWriteHandler); ok {
		if err := handler.RegionWriting(ctx, property, *region); err != nil {
			return 0, err
		}
	}
	if err := tensor.AssignRegion(*region); err != nil {
		return 0, err
	}
	return i.commitRegion(index, whole, region), nil
}

// ReadRegion copies a region out of tensor property index together with the age the property
// has, and hands both to reader before the lock that orders the changes of the resource is
// released. What reader queues is therefore in order with the notifications of the property:
// every modification up to that age has reached the listeners before it, and every later one
// reaches them after it.
func (i *Instance) ReadRegion(index int, offset, size []int, reader func(age uint64, region data.AnyTensor)) error {
	if index < 0 || index >= len(i.Type.Properties) {
		return fmt.Errorf("%s has no property %d.", i.Type.Name(), index)
	}
	property := i.Type.Properties[index]
	i.journal.Lock()
	defer i.journal.Unlock()
	tensor, described := data.ValuesOf(i.ValueOf(index))
	if tensor == nil {
		return fmt.Errorf("Property `%s` holds no tensor to take a region of.", property.Name)
	}
	if !data.RegionFits(tensor.Type().Sizes, offset, size) {
		return fmt.Errorf("Property `%s` is %s and %s.", property.Name, described, data.DescribeMissingRegion(offset, size))
	}
	part, err := tensor.CopyRegion(offset, size)
	if err != nil {
		return err
	}
	i.mu.Lock()
	age := i.ages[index]
	i.mu.Unlock()
	reader(age, part)
	return nil
}

// Synchronize calls f with the position of the latest change while no change is made to the
// resource and none is told to its listeners. A listener that f registers is told every change
// after that position and none before it, and what f reads of the resource is its state at that
// position. f must not modify the resource.
func (i *Instance) Synchronize(f func(cursor Cursor)) {
	i.journal.Lock()
	defer i.journal.Unlock()
	f(i.Cursor())
}

func (i *Instance) bind() {
	for index, p := range i.Type.Properties {
		i.field(p.field).Addr().Interface().(propertyField).bind(i, index)
	}
	for index, e := range i.Type.Events {
		i.field(e.field).Addr().Interface().(eventField).bind(i, index)
	}
}

func (i *Instance) unbind() {
	for _, p := range i.Type.Properties {
		i.field(p.field).Addr().Interface().(propertyField).bind(nil, 0)
	}
	for _, e := range i.Type.Events {
		i.field(e.field).Addr().Interface().(eventField).bind(nil, 0)
	}
}

func (i *Instance) nextCursorLocked() Cursor {
	i.cursor.Revision++
	return i.cursor
}

func (i *Instance) modified(index int, value any) {
	i.journal.Lock()
	defer i.journal.Unlock()
	i.mu.Lock()
	cursor := i.nextCursorLocked()
	now := time.Now().UTC()
	if index < len(i.ages) {
		i.ages[index] = cursor.Revision
		i.dates[index] = now
	}
	listeners := append([]*func(PropertyModified){}, i.propertyListeners...)
	i.mu.Unlock()
	i.Store.Modify(i.Resource, index, value, cursor.Revision, now)
	change := PropertyModified{i.Resource, index, value, cursor.Revision, cursor, now, nil, 0}
	for _, l := range listeners {
		safely(func() { (*l)(change) })
	}
}

func (i *Instance) eventOccurred(index int, value any) {
	i.journal.Lock()
	defer i.journal.Unlock()
	i.mu.Lock()
	cursor := i.nextCursorLocked()
	listeners := append([]*func(EventOccurred){}, i.eventListeners...)
	i.mu.Unlock()
	occurrence := EventOccurred{i.Resource, index, value, cursor, time.Now().UTC()}
	for _, l := range listeners {
		safely(func() { (*l)(occurrence) })
	}
}

func safely(f func()) {
	defer func() {
		if r := recover(); r != nil {
			log.Printf("esiur: a resource change listener failed: %v", r)
		}
	}()
	f()
}

func addListener[T any](mu *sync.Mutex, list *[]*func(T), f func(T)) func() {
	mu.Lock()
	defer mu.Unlock()
	p := &f
	*list = append(*list, p)
	return func() {
		mu.Lock()
		defer mu.Unlock()
		for k, l := range *list {
			if l == p {
				*list = append((*list)[:k], (*list)[k+1:]...)
				return
			}
		}
	}
}

// OnPropertyModified registers a listener of property changes; the returned function removes it.
func (i *Instance) OnPropertyModified(f func(PropertyModified)) func() {
	return addListener(&i.mu, &i.propertyListeners, f)
}

// OnEventOccurred registers a listener of raised events; the returned function removes it.
func (i *Instance) OnEventOccurred(f func(EventOccurred)) func() {
	return addListener(&i.mu, &i.eventListeners, f)
}

// OnDestroyed registers a listener of the resource's destruction.
func (i *Instance) OnDestroyed(f func(Resource)) func() {
	return addListener(&i.mu, &i.destroyListeners, f)
}

func (i *Instance) onDestroy(r Resource) {
	i.mu.Lock()
	i.destroyed = true
	listeners := append([]*func(Resource){}, i.destroyListeners...)
	i.mu.Unlock()
	for _, l := range listeners {
		safely(func() { (*l)(r) })
	}
}
