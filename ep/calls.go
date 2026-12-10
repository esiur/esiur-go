package ep

import (
	"context"
	"errors"
	"fmt"
	"log"
	"reflect"
	"sort"
	"sync"
	"sync/atomic"
	"unicode"
	"unicode/utf8"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
)

// Tensors above the limits as arguments and return values (docs/tensor-arguments.md): the call
// flow. A caller leases the tensors of its arguments that the peer's limits refuse, serves their
// reads until the call ends and loads a leased result; a node loads leased arguments before it
// runs the function and leases the tensors of its result that do not fit.

// CallOptions tune one call.
type CallOptions struct {
	// Leased is the handle API (docs/tensor-arguments.md, "Caller", step 5): a leased result
	// resolves at once with a handle (an AnyTensorLease, a *TensorLease[E]) in place of each leased
	// tensor, and nothing is read. The caller releases the handles; the node's idle timeout ends
	// the ones it forgets. A record whose Go type cannot hold a handle where a tensor was comes
	// back as a *data.LeasedRecord holding it.
	Leased bool
	// ReturnType is the declared type of the result. A leased tensor it does not accept fails the
	// call before any of it is read. Nil checks nothing.
	ReturnType data.Tru
	// FunctionName names the function in the errors of that check.
	FunctionName string
	// KeepReferences leaves the peer's resource references in the result as data.ResourceID
	// instead of attaching them.
	KeepReferences bool
}

// callState is a call this side made, from its sending to its end: what its argument leases
// belong to (compared by pointer) and the handles it keeps pinned.
type callState struct {
	options CallOptions
	// ctx is the caller's: a leased result is loaded under it.
	ctx context.Context
	// deadline is true when the request carried what was left of ctx's (docs/call-deadline.md).
	deadline bool
	once     sync.Once
	mu       sync.Mutex
	pinned   []AnyTensorLease
	// outcome is what came first once the reply is taken: the caller giving up (callAbandoned) or
	// the result being handed over (callDelivered). A Leased reply parsed as the caller gives up
	// is released, never handed to nobody ("Caller", step 3).
	outcome atomic.Int32
	// delivered is the handles of a result handed over, released if the caller gave up anyway.
	delivered []AnyTensorLease
}

const (
	callAbandoned = 1
	callDelivered = 2
)

// abandon records that the caller gave up, and reports false when the result was handed over
// first.
func (s *callState) abandon() bool {
	return s.outcome.CompareAndSwap(0, callAbandoned) || s.outcome.Load() == callAbandoned
}

// abandoned reports whether the caller gave up.
func (s *callState) abandoned() bool { return s.outcome.Load() == callAbandoned }

// deliver records that the result, holding handles, is handed over, and reports false when the
// caller gave up first.
func (s *callState) deliver(handles []AnyTensorLease) bool {
	s.delivered = handles
	return s.outcome.CompareAndSwap(0, callDelivered)
}

func (s *callState) pin(handles []AnyTensorLease) {
	s.mu.Lock()
	s.pinned = handles
	s.mu.Unlock()
}

// endCall ends a call once: its argument leases end, with LeaseEnded when the caller gives up and
// with no packet otherwise, and its pins are let go.
func (c *Connection) endCall(state *callState, giveUp bool) {
	if state == nil {
		return
	}
	state.once.Do(func() {
		c.leases.endCallLeases(state, giveUp)
		state.mu.Lock()
		pinned := state.pinned
		state.pinned = nil
		state.mu.Unlock()
		c.leases.unpinHandles(pinned)
	})
}

// InvokeLeased is Invoke with the handle API (CallOptions.Leased): a leased result resolves at
// once with handles in place of the leased tensors, and nothing is read.
func (c *Connection) InvokeLeased(ctx context.Context, instanceID uint32, index int, args ...any) (any, error) {
	return c.InvokeWith(ctx, instanceID, index, argsList(args), CallOptions{Leased: true})
}

// InvokeWith calls function index of the peer's resource instanceID with the arguments in either
// form (a []any by position, or a map[uint8]any by argument index) and the options of the call.
func (c *Connection) InvokeWith(ctx context.Context, instanceID uint32, index int, args any, options CallOptions) (any, error) {
	return c.call(ctx, packet.InvokeFunction, []any{instanceID, uint16(index)}, args, options)
}

// StaticCallLeased is StaticCall with the handle API (CallOptions.Leased).
func (c *Connection) StaticCallLeased(ctx context.Context, typeID uint64, index int, args ...any) (any, error) {
	return c.call(ctx, packet.StaticCall, []any{typeID, uint16(index)}, argsList(args), CallOptions{Leased: true})
}

// call sends a call request, [target..., Arguments, Leases] (docs/tensor-arguments.md, "Call
// requests"), and waits for its answer. args is a []any or a map[uint8]any. Its tensors where a
// head may be are leased by the sender's rule; a handle of another connection is loaded first and
// a handle of this session is returned to its owner ("Sender: head or inline"). The leases are
// registered before the request is sent and end with the call, after the returns to owner of its
// ending reply are resolved. A ctx that ends while the call is pending gives it up; one that has
// ended sends nothing. The time left of a ctx with a deadline is sent as the last item, Deadline
// (docs/call-deadline.md), so the node does not run a call nobody waits for.
func (c *Connection) call(ctx context.Context, action uint8, target []any, args any, options CallOptions) (any, error) {
	return c.sendCall(ctx, action, target, args, options, true)
}

// sendCall is call; with check false, a QuantizedTensor argument is sent unchecked, as a peer
// that does not check it would send it.
func (c *Connection) sendCall(ctx context.Context, action uint8, target []any, args any, options CallOptions, check bool) (any, error) {
	if err := contextEnded(ctx); err != nil {
		return nil, err
	}
	if !c.IsConnected() {
		return nil, core.ManagementError(core.HostNotReachable, "Connection is not available.")
	}
	var values []any
	var keys []uint8
	switch v := args.(type) {
	case nil:
		values = []any{}
	case []any:
		values = v
	case map[uint8]any:
		for key := range v {
			keys = append(keys, key)
		}
		sort.Slice(keys, func(a, b int) bool { return keys[a] < keys[b] })
		values = make([]any, len(keys))
		for i, key := range keys {
			values[i] = v[key]
		}
	default:
		return nil, core.ManagementError(core.ParseError,
			"The arguments of a call are a []any, or a map[uint8]any of argument index to value; got %T.", args)
	}

	// A QuantizedTensor argument that breaks the rules of its own fails the call here, before
	// anything is leased or sent (docs/tensor-quantized.md, "Validation").
	if check {
		if err := validateQuantizedValues(values); err != nil {
			return nil, err
		}
	}

	state := &callState{options: options, ctx: ctx}
	// The handles of this session among the arguments are pinned now, not when the call is
	// composed: a release while other handles load waits for the call's end ("Caller", step 5).
	early := c.sessionHandles(values)
	c.leases.pinHandles(early)
	state.pin(early)
	fail := func(err error) (any, error) {
		c.endCall(state, false)
		return nil, err
	}

	loaded, err := c.loadForeignHandles(ctx, values)
	if err != nil {
		return fail(err)
	}
	prepared, _, returned, err := c.prepareLeases(loaded, state)
	if err != nil {
		return fail(composeFailure(err))
	}
	// What is returned to its owner stays pinned until the call ends; the rest was pinned only
	// while the call waited for its loads.
	c.leases.pinHandles(returned)
	state.pin(returned)
	c.leases.unpinHandles(early)

	var arguments any = prepared
	if keys != nil {
		indexed := make(map[uint8]any, len(keys))
		for i, key := range keys {
			indexed[key] = prepared[i]
		}
		arguments = indexed
	}
	deadline, err := deadlineOf(ctx)
	if err != nil {
		return fail(err)
	}
	state.deadline = deadline != nil
	value, _, err := c.Composer().ComposeCallRequestWithin(target, arguments, c.ownLeaseParity(), deadline)
	if err != nil {
		return fail(composeFailure(err))
	}
	if err := c.ensurePeerPacket(value); err != nil {
		return fail(err)
	}
	p := &pending{done: make(chan reply, 1), resolve: !options.KeepReferences, call: state}
	id, err := c.startComposed(action, p, value)
	if err != nil {
		return fail(err)
	}
	return c.await(ctx, id, p)
}

// ---- where a head may be ----------------------------------------------------------------------

// leaseSlot is a tensor or a handle where a head may be, and what is composed in its place.
type leaseSlot struct {
	// value is what the code gave: a data.AnyTensor or an AnyTensorLease.
	value any
	// replacement stands there when the value is rebuilt: the value itself until it is decided.
	replacement any
}

// leasePositions are the slots of one value, and how to rebuild it with their replacements.
type leasePositions struct {
	slots   []*leaseSlot
	rebuild func() any
}

func isLeasable(value any) bool {
	if handle, ok := value.(AnyTensorLease); ok {
		rv := reflect.ValueOf(handle)
		return rv.Kind() != reflect.Pointer || !rv.IsNil()
	}
	return data.AsTensor(value) != nil || data.AsRagged(value) != nil
}

func samePositions(value any) leasePositions {
	return leasePositions{rebuild: func() any { return value }}
}

// leasePositions are the slots of a value in position 5 or 7 (docs/tensor-arguments.md, "Where a
// head is valid"): the value when it is a tensor or a handle, the elements of a TypedTuple and the
// fields of a record that are. Nothing deeper.
func (c *Connection) leasePositions(value any) leasePositions {
	if isLeasable(value) {
		slot := &leaseSlot{value: value, replacement: value}
		return leasePositions{slots: []*leaseSlot{slot}, rebuild: func() any { return slot.replacement }}
	}
	switch v := value.(type) {
	case data.TypedTuple:
		return tupleSlots(v)
	case *data.TypedTuple:
		if v != nil {
			return tupleSlots(*v)
		}
	case *data.LeasedRecord:
		if v != nil {
			return recordSlots(value, v.Definition, v.Values)
		}
	}
	if def, values, ok := c.registry.RecordValues(value); ok {
		return recordSlots(value, def, values)
	}
	return samePositions(value)
}

func tupleSlots(tuple data.TypedTuple) leasePositions {
	slots := make([]*leaseSlot, len(tuple.Values))
	var present []*leaseSlot
	for i, element := range tuple.Values {
		if isLeasable(element) {
			slots[i] = &leaseSlot{value: element, replacement: element}
			present = append(present, slots[i])
		}
	}
	if len(present) == 0 {
		return samePositions(tuple)
	}
	return leasePositions{slots: present, rebuild: func() any {
		values := make([]any, len(tuple.Values))
		for i, element := range tuple.Values {
			values[i] = element
			if slots[i] != nil {
				values[i] = slots[i].replacement
			}
		}
		return data.TypedTuple{Types: tuple.Types, Values: values}
	}}
}

// recordSlots are the fields of a record that are tensors or handles. The record is rebuilt as a
// *data.LeasedRecord once one of them is replaced; it is never changed.
func recordSlots(record any, def *data.TypeDefinition, values []any) leasePositions {
	slots := make([]*leaseSlot, len(values))
	var present []*leaseSlot
	for i, field := range values {
		if isLeasable(field) {
			slots[i] = &leaseSlot{value: field, replacement: field}
			present = append(present, slots[i])
		}
	}
	if len(present) == 0 {
		return samePositions(record)
	}
	return leasePositions{slots: present, rebuild: func() any {
		changed := false
		out := make([]any, len(values))
		for i, field := range values {
			out[i] = field
			if slots[i] != nil {
				out[i] = slots[i].replacement
				changed = changed || slots[i].replacement != slots[i].value
			}
		}
		if !changed {
			return record
		}
		return &data.LeasedRecord{Definition: def, Values: out}
	}}
}

// sessionHandles are the handles of this session among values, where a head may be.
func (c *Connection) sessionHandles(values []any) []AnyTensorLease {
	var handles []AnyTensorLease
	for _, value := range values {
		for _, slot := range c.leasePositions(value).slots {
			if handle, ok := slot.value.(AnyTensorLease); ok && c.leases.isSessionHandle(handle) {
				handles = append(handles, handle)
			}
		}
	}
	return handles
}

// loadForeignHandles loads the handles of other connections where a head may be, before a
// message is composed (docs/tensor-arguments.md, "Sender: head or inline", rule 4): each is then a
// tensor like any other. A load that fails fails the message with TransferFailed, and nothing is
// sent.
func (c *Connection) loadForeignHandles(ctx context.Context, values []any) ([]any, error) {
	positions := make([]leasePositions, len(values))
	var loads []*leaseSlot
	for i, value := range values {
		positions[i] = c.leasePositions(value)
		for _, slot := range positions[i].slots {
			handle, ok := slot.value.(AnyTensorLease)
			if !ok || handle.held().local || handle.held().owner == c.leases {
				continue
			}
			if handle.IsDead() {
				return nil, transferFailed("Lease %d belongs to a session that has closed.", handle.LeaseID())
			}
			loads = append(loads, slot)
		}
	}
	if len(loads) == 0 {
		return values, nil
	}
	type outcome struct {
		slot   *leaseSlot
		tensor any
		err    error
	}
	results := make(chan outcome, len(loads))
	for _, slot := range loads {
		go func(slot *leaseSlot) {
			handle := slot.value.(AnyTensorLease)
			tensor, err := handle.LoadTensor(ctx, nil)
			var value any
			if err == nil {
				// A ragged handle is sent as the ragged value it stands for.
				value, err = wholeOf(handle.held(), tensor)
			}
			results <- outcome{slot, value, err}
		}(slot)
	}
	var failure error
	for range loads {
		result := <-results
		if result.err != nil {
			if failure == nil {
				failure = transferFailed("Lease %d could not be loaded: %s",
					result.slot.value.(AnyTensorLease).LeaseID(), errorText(result.err))
			}
			continue
		}
		result.slot.replacement = result.tensor
	}
	if failure != nil {
		// A caller that gave up meanwhile fails with its own error, not as a failed load.
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		return nil, failure
	}
	out := make([]any, len(values))
	for i := range positions {
		out[i] = positions[i].rebuild()
	}
	return out, nil
}

// prepareLeases decides, for the values of a message where a head may be, which tensors are
// leased (docs/tensor-arguments.md, "Sender: head or inline"): a handle of this session is
// returned to its owner; a tensor is leased by the rule of data.ChooseLeases. The leases are
// registered here, before the message is sent: argument leases of call, or result leases when
// call is nil. It returns the values with a *data.LeaseRef in place of every leased value, the
// ids registered and the handles returned to their owner.
func (c *Connection) prepareLeases(values []any, call any) ([]any, []uint32, []AnyTensorLease, error) {
	positions := make([]leasePositions, len(values))
	// A candidate is a tensor or a ragged value (docs/tensor-ragged.md, "Leases").
	type candidate struct {
		slot   *leaseSlot
		tensor any
	}
	var tensors []candidate
	var returned []AnyTensorLease
	for i, value := range values {
		positions[i] = c.leasePositions(value)
		for _, slot := range positions[i].slots {
			handle, isHandle := slot.value.(AnyTensorLease)
			if !isHandle {
				tensors = append(tensors, candidate{slot, slot.value})
				continue
			}
			record := handle.held()
			if record.local {
				tensors = append(tensors, candidate{slot, record.owner.loadedValue(record)})
				continue
			}
			if handle.IsDead() {
				return nil, nil, nil, transferFailed("Lease %d belongs to a session that has closed.", handle.LeaseID())
			}
			if c.leases.isSessionHandle(handle) && !handle.IsReleased() && !handle.IsEnded() {
				// A return to owner: the owner's own id, and no element moves.
				ref, err := data.NewLeaseRef(handle.LeaseID(), handle.Head())
				if err != nil {
					return nil, nil, nil, err
				}
				slot.replacement = ref
				returned = append(returned, handle)
				continue
			}
			// A handle released or ended here, or one of another connection: its loaded copy.
			copy := record.owner.loadedValue(record)
			if copy == nil {
				state := "ended"
				if handle.IsReleased() {
					state = "released"
				}
				return nil, nil, nil, transferFailed("Lease %d is %s and was not loaded; it cannot be sent.", handle.LeaseID(), state)
			}
			tensors = append(tensors, candidate{slot, copy})
		}
	}

	// A ragged value is sized by its content length; its offsets stay inline when it is leased,
	// and so do those of a handle returned to its owner (sender rules 1 to 6).
	lengths := make([]int64, len(tensors))
	offsets := make([]int64, len(tensors), len(tensors)+len(returned))
	for i, t := range tensors {
		lengths[i], offsets[i] = data.ValueSizes(t.tensor)
	}
	for _, handle := range returned {
		lengths = append(lengths, 0)
		_, returnedOffsets := data.ValueSizes(handle.Head())
		offsets = append(offsets, returnedOffsets)
	}
	plan := data.PlanLeases(lengths, offsets, data.LeaseChoiceLimits{
		MaximumAllocationSize: int64(c.RemoteLimit(packet.HeaderMaximumAllocationSize)),
		MaximumPacketSize:     int64(c.RemoteLimit(packet.HeaderMaximumPacketSize)),
		InlineTensorLimit:     c.InlineTensorLimit(),
	})
	if plan.Refused {
		return nil, nil, nil, leaseLimitError("The offsets of the ragged values of the message pass the peer's limits, whatever is leased.")
	}
	leased := plan.Leased
	var sources []any
	var targets []*leaseSlot
	for i, t := range tensors {
		if leased[i] {
			sources = append(sources, t.tensor)
			targets = append(targets, t.slot)
		} else {
			t.slot.replacement = t.tensor
		}
	}
	var ids []uint32
	if len(sources) > 0 {
		var err error
		if ids, err = c.leases.registerOwnedLeases(sources, call); err != nil {
			return nil, nil, nil, err
		}
	}
	for i, slot := range targets {
		ref, err := data.NewLeaseRef(ids[i], data.HeadOfValue(sources[i]))
		if err != nil {
			c.leases.endOwnedLeases(ids, false, nil)
			return nil, nil, nil, err
		}
		slot.replacement = ref
	}
	out := make([]any, len(values))
	for i := range positions {
		out[i] = positions[i].rebuild()
	}
	return out, ids, returned, nil
}

// replaceLeaseRefs puts what values holds in place of each *data.LeaseRef a reader left in a value
// of position 5 or 7: the value itself, an element of a tuple or a field of a record. A record is
// built once its fields are replaced; with keep, one whose Go type cannot hold what replaced them
// is returned as the *data.LeasedRecord.
func (c *Connection) replaceLeaseRefs(value any, values map[*data.LeaseRef]any, keep bool) (any, error) {
	switch v := value.(type) {
	case *data.LeaseRef:
		return values[v], nil
	case data.TypedTuple:
		out := data.TypedTuple{Types: v.Types, Values: append([]any{}, v.Values...)}
		for i, element := range out.Values {
			if ref, ok := element.(*data.LeaseRef); ok {
				out.Values[i] = values[ref]
			}
		}
		return out, nil
	case *data.LeasedRecord:
		fields := append([]any{}, v.Values...)
		for i, field := range fields {
			if ref, ok := field.(*data.LeaseRef); ok {
				fields[i] = values[ref]
			}
		}
		record, err := c.Parser().BuildRecord(v.Definition, fields)
		if err != nil {
			if keep {
				return &data.LeasedRecord{Definition: v.Definition, Values: fields}, nil
			}
			return nil, err
		}
		return record, nil
	}
	return value, nil
}

// ---- declarations ---------------------------------------------------------------------------

// declaredAt is the type declared at the position of a head: the declaration itself, or the field
// of the record or the element of the tuple it declares.
func (c *Connection) declaredAt(declared data.Tru, member int) data.Tru {
	if member == data.NoPosition || declared == nil {
		return declared
	}
	switch d := declared.(type) {
	case data.TruTypeDef:
		if def, ok := c.registry.ByID(d.TypeID); ok && def.Kind == data.KindRecord && member < len(def.Properties) {
			return def.Properties[member].ValueType
		}
	case data.TruComposite:
		if d.Kind.IsTuple() && member < len(d.SubTypes) {
			return d.SubTypes[member]
		}
	}
	return nil
}

// placeOfHead is how an error names the place of a head: the member, or a field or element of it.
func (c *Connection) placeOfHead(start string, declared data.Tru, member int) string {
	if member == data.NoPosition {
		return start
	}
	first, size := utf8.DecodeRuneInString(start)
	lowered := string(unicode.ToLower(first)) + start[size:]
	if d, ok := declared.(data.TruTypeDef); ok {
		if def, found := c.registry.ByID(d.TypeID); found && member < len(def.Properties) {
			return fmt.Sprintf("Field `%s` of %s", def.Properties[member].Name, lowered)
		}
	}
	return fmt.Sprintf("Element %d of %s", member, lowered)
}

// refuseHead is why a head cannot be taken at a place (docs/tensor-arguments.md, "Caller", step 4,
// and "Node", step 3): the declared type refuses it (Execution RuntimeException), it is above the
// declared maximum, or it has more elements than a tensor holds here (Management
// ParserLimitExceeded). nil when it can.
func (c *Connection) refuseHead(place string, declared data.Tru, head *data.TensorHead, maximum int64, loaded bool) *core.Error {
	if mismatch := data.DescribeHeadMismatch(declared, head); mismatch != "" {
		return core.NewError(core.Exception, core.RuntimeException, place+" "+mismatch)
	}
	if maximum > 0 && head.ByteLength() > maximum {
		return core.ManagementError(core.ParserLimitExceeded, "%s is declared at most %d bytes and cannot hold %s (%d bytes).",
			place, maximum, head, head.ByteLength())
	}
	if loaded && head.Len() > maximumLoadedElements {
		return core.ManagementError(core.ParserLimitExceeded, "%s: %s has more elements than a tensor holds here.", place, head)
	}
	return nil
}

// ---- QuantizedTensor ------------------------------------------------------------------------

// quantizedRefusal is the error of a QuantizedTensor that breaks the rules of its own where it
// meets a member (docs/tensor-quantized.md, "Validation"): Execution RuntimeException with the
// rule's message, the *data.QuantizedTensorError as its cause.
func quantizedRefusal(err error) *core.Error {
	var e *core.Error
	if errors.As(err, &e) {
		return e
	}
	return &core.Error{Type: core.Exception, Code: core.RuntimeException, Message: err.Error(), Cause: err}
}

// validateQuantizedValues checks each value that is a QuantizedTensor at the top level, as a
// sender does: an argument, never a record nested inside one. The first that fails is the error,
// as quantizedRefusal makes it.
func validateQuantizedValues(values []any) *core.Error {
	return validateQuantizedReceived(values, false)
}

// validateQuantizedReceived checks received values as data.ValidateQuantizedReceived does, in
// order: with nested, every QuantizedTensor in them at any depth. The first that fails is the
// error, as quantizedRefusal makes it.
func validateQuantizedReceived(values []any, nested bool) *core.Error {
	for _, value := range values {
		if err := data.ValidateQuantizedReceived(value, nested); err != nil {
			return quantizedRefusal(err)
		}
	}
	return nil
}

// ---- the caller's reply -------------------------------------------------------------------

// receiveLeased takes a Leased reply (docs/tensor-arguments.md, "Reply: Leased", "Caller", steps
// 3 to 5), which ends a call of a function that does not stream. Its returns to owner are resolved
// before the call's argument leases end; its other ids become handles. By default every head is
// checked and loaded, on a goroutine of its own, and each lease is released as its load completes;
// with the handle API the call resolves with the handles at once.
func (c *Connection) receiveLeased(p *pending, tdu *data.ParsedTdu, streamed bool) {
	var hook func()
	c.leases.locked(func() { hook = c.leases.leasedReply })
	if hook != nil {
		hook()
	}
	state := p.call
	if state == nil && p.ordered == nil && p.callback == nil && packet.IsLeasedAnswerable(p.action) {
		state = &callState{ctx: context.Background()} // a call sent as a plain request
	}
	fail := func(err error) {
		c.endCall(state, false)
		c.settle(p, nil, err)
	}
	if state == nil || streamed {
		fail(core.ManagementError(core.ParseError, "A Leased reply answers a call of a function that does not stream."))
		c.releaseLeasedReply(tdu)
		return
	}
	session := c.leases.sessionToken()
	if tdu == nil {
		fail(core.ManagementError(core.ParseError, "%s", data.LeaseErrors.CallItems(0, 2)))
		return
	}
	read, err := c.Parser().ParseLeasedReply(tdu.Data, tdu.TduOffset, c.peerLeaseParity())
	if err != nil {
		fail(decodeFailure(err))
		return
	}
	// The connection closed while the reply was read: its ids name nothing of this session.
	if !c.leases.isSession(session) {
		fail(core.ManagementError(core.HostNotReachable, "Connection closed."))
		return
	}

	// Returns to owner first, while the call's argument leases are live: a reply may return an
	// argument lease of the call it answers ("Lease ids").
	values := map[*data.LeaseRef]any{}
	type heldRef struct {
		ref    *data.LeaseRef
		handle AnyTensorLease
	}
	var held []heldRef
	var failure error
	for _, ref := range read.Leases {
		if ref.Returned {
			source := c.leases.resolveReturned(ref.LeaseID)
			if source == nil {
				failure = transferFailed("%s", data.LeaseErrors.LeaseNotFound(ref.LeaseID))
				break
			}
			values[ref] = source
			continue
		}
		handle, err := c.leases.createHandle(ref, heldResult)
		if err != nil {
			failure = err
			break
		}
		held = append(held, heldRef{ref, handle})
		values[ref] = handle
	}
	c.endCall(state, false)

	handles := make([]AnyTensorLease, len(held))
	for i, h := range held {
		handles[i] = h.handle
	}
	// A caller that gave up as the reply was read takes nothing: its leases are released
	// ("Caller", step 3).
	if failure == nil && state.abandoned() {
		failure = context.Canceled
		if err := state.ctx.Err(); err != nil {
			failure = err
		}
	}
	if failure != nil {
		// The ids of the peer no handle was made for are released with the handles.
		named := map[uint32]bool{}
		for _, handle := range handles {
			named[handle.LeaseID()] = true
		}
		c.leases.releaseHandles(handles)
		var rest []uint32
		for _, ref := range read.Leases {
			if !ref.Returned && !named[ref.LeaseID] {
				rest = append(rest, ref.LeaseID)
			}
		}
		c.leases.releaseIDs(rest)
		c.settle(p, nil, failure)
		return
	}

	// A QuantizedTensor result is checked by the rules of its own from its heads' descriptors,
	// before anything is read; one that fails releases the result's leases
	// (docs/tensor-quantized.md, "Heads and leases").
	checkRecord := func() bool {
		if err := data.ValidateQuantizedReceived(read.Value, read.WellKnown); err != nil {
			c.leases.releaseHandles(handles)
			c.settle(p, nil, quantizedRefusal(err))
			return false
		}
		return true
	}

	if state.options.Leased {
		if !checkRecord() {
			return
		}
		value, err := c.replaceLeaseRefs(read.Value, values, true)
		if err != nil {
			c.leases.releaseHandles(handles)
			c.settle(p, nil, decodeFailure(err))
			return
		}
		if !state.deliver(handles) {
			// The caller gave up meanwhile.
			c.leases.releaseHandles(handles)
			return
		}
		c.finishResult(p, value)
		return
	}

	// Before any read: the declared return type, and what a tensor here holds.
	name := state.options.FunctionName
	if name == "" {
		name = "the function"
	}
	start := fmt.Sprintf("Return value of `%s`", name)
	for _, h := range held {
		place := c.placeOfHead(start, state.options.ReturnType, h.ref.Member)
		if refused := c.refuseHead(place, c.declaredAt(state.options.ReturnType, h.ref.Member), h.ref.Head, 0, true); refused != nil {
			c.leases.releaseHandles(handles)
			c.settle(p, nil, refused)
			return
		}
	}
	// Then the record's own rules, as the node runs its step 3 before its step 4; then
	// MaximumResultLoad, in the load below.
	if !checkRecord() {
		return
	}

	if state.abandoned() {
		c.leases.releaseHandles(handles)
		return
	}
	go func() {
		// A caller that gives up while the result loads releases what is left of it.
		tensors, err := c.leases.loadResult(state.ctx, handles, 0)
		if err != nil {
			c.settle(p, nil, err)
			return
		}
		for i, h := range held {
			values[h.ref] = tensors[i]
		}
		value, err := c.replaceLeaseRefs(read.Value, values, false)
		if err != nil {
			c.settle(p, nil, decodeFailure(err))
			return
		}
		c.finishResult(p, value)
	}()
}

// finishResult resolves a call with its result, attaching the peer's resources it refers to.
func (c *Connection) finishResult(p *pending, value any) {
	if p.ordered == nil && p.callback == nil && p.resolve && hasRemoteReference(value) {
		go func() {
			resolved, err := c.resolveValue(context.Background(), value)
			p.done <- reply{resolved, err}
		}()
		return
	}
	c.settle(p, value, nil)
}

// releaseLeasedReply releases the leases a Leased reply names when nothing waits for its value: a
// call the caller gave up, or a reply that answers no call.
func (c *Connection) releaseLeasedReply(tdu *data.ParsedTdu) {
	if tdu == nil {
		return
	}
	session := c.leases.sessionToken()
	read, err := c.Parser().ParseLeasedReply(tdu.Data, tdu.TduOffset, c.peerLeaseParity())
	if err != nil {
		return // nothing this side can name; the node's idle timeout ends them
	}
	if !c.leases.isSession(session) {
		return
	}
	var ids []uint32
	for _, ref := range read.Leases {
		if !ref.Returned {
			ids = append(ids, ref.LeaseID)
		}
	}
	c.leases.releaseIDs(ids)
}

// ---- the node -----------------------------------------------------------------------------

// servedCall is a call this node runs, from the binding of its arguments to its reply.
type servedCall struct {
	// session is the one the call arrived on: nothing is answered or leased once it has ended.
	session *leaseSession
	// deadline answers the call when it passes, or when the call is cancelled; nothing else does
	// then.
	deadline *servedDeadline
	args     []any
	end      func()
}

// bindCall binds the arguments of a call this node serves, once its managers passed
// (docs/tensor-arguments.md, "Node", steps 2 to 6): returns to owner are resolved; every head is
// checked against its declaration, the parameter's declared maximum and what a tensor here holds,
// before any read; the heads to load are admitted against MaximumArgumentLoad and loaded. A
// *TensorLease[E] parameter gets the handle, every other one the loaded tensor. A failure is
// answered here and nil returned, and so is a call whose session ended, which is not answered, and
// one whose deadline passed or that was cancelled, which is answered by that and whose loads stop;
// one that waits for admission leaves its queue.
func (h *hostedSession) bindCall(ctx context.Context, callbackID uint32, function *resource.HostedFunction, read *data.CallRequestRead, session *leaseSession, deadline *servedDeadline) *servedCall {
	c := h.conn
	t := c.leases
	answer := func(err error) *servedCall {
		// A call whose connection closed while it loaded is not answered, nor is one again whose
		// deadline passed.
		if t.isSession(session) && deadline.settle() {
			h.answerError(callbackID, err)
		}
		return nil
	}
	// A call whose session ended while its managers ran is dropped, unanswered, and one whose
	// deadline passed, or that was cancelled, meanwhile is answered by that.
	if !t.isSession(session) || deadline.pass() {
		return nil
	}

	// Returns to owner: this side's own leases, used as they are; they are not idle while the call
	// runs.
	bound := map[*data.LeaseRef]any{}
	var returned []uint32
	for _, ref := range read.Leases {
		if !ref.Returned {
			continue
		}
		source := t.resolveReturned(ref.LeaseID)
		if source == nil {
			return answer(transferFailed("%s", data.LeaseErrors.LeaseNotFound(ref.LeaseID)))
		}
		bound[ref] = source
		returned = append(returned, ref.LeaseID)
	}
	releaseNamed := t.nameInCall(returned)

	// Every head, before any read.
	asHandle := func(ref *data.LeaseRef) bool {
		return ref.Member == data.NoPosition && function.LeaseParameter(ref.Argument)
	}
	for _, ref := range read.Leases {
		if ref.Returned {
			continue
		}
		if refused := h.checkArgumentHead(function, ref, asHandle(ref)); refused != nil {
			releaseNamed()
			return answer(refused)
		}
	}
	// A QuantizedTensor argument is checked by the rules of its own, a field that is a head by its
	// descriptor, so a record that fails loads nothing (docs/tensor-quantized.md, "Heads and
	// leases"), and so is one anywhere inside an argument when the parser decoded one ("A record
	// inside another value").
	if err := validateQuantizedReceived(read.Arguments, read.WellKnown); err != nil {
		releaseNamed()
		return answer(err)
	}

	type argumentHandle struct {
		ref    *data.LeaseRef
		handle AnyTensorLease
	}
	var held []argumentHandle
	var admission *leaseAdmission
	var once sync.Once
	stopReads := func() bool { return true }
	call := &servedCall{session: session, deadline: deadline}
	call.end = func() {
		once.Do(func() {
			stopReads()
			handles := make([]AnyTensorLease, len(held))
			for i, a := range held {
				handles[i] = a.handle
			}
			t.endHandles(handles)
			admission.release()
			releaseNamed()
		})
	}

	for _, ref := range read.Leases {
		if ref.Returned {
			continue
		}
		handle, err := t.createHandle(ref, heldArgument)
		if err != nil {
			call.end()
			return answer(transferFailed("%s", errorText(err)))
		}
		held = append(held, argumentHandle{ref, handle})
		bound[ref] = handle
	}

	// At the deadline or a cancel the loads fail, and what a running function reads from its
	// handles. The handles and the admission are the function's until it returns.
	if len(held) > 0 {
		handles := make([]AnyTensorLease, len(held))
		for i, a := range held {
			handles[i] = a.handle
		}
		stopReads = deadline.whenEnded(func() { t.stopReads(handles) })
	}

	// Admission and loads; a handle parameter allocates only what it reads.
	var loads []argumentHandle
	for _, a := range held {
		if !asHandle(a.ref) {
			loads = append(loads, a)
		}
	}
	if len(loads) > 0 {
		handles := make([]AnyTensorLease, len(loads))
		for i, a := range loads {
			handles[i] = a.handle
		}
		tensors, granted, err := t.loadArguments(ctx, handles, 0)
		if err != nil {
			call.end()
			return answer(err)
		}
		admission = granted
		for i, a := range loads {
			bound[a.ref] = tensors[i]
		}
	}
	if !t.isSession(session) || deadline.pass() {
		call.end()
		return nil
	}

	leasedArguments := map[int]bool{}
	for _, ref := range read.Leases {
		leasedArguments[ref.Argument] = true
	}
	for i, value := range read.Arguments {
		argument := i
		if read.Form == data.CallIndexed {
			argument = read.Indexes[i]
		}
		if !leasedArguments[argument] {
			continue
		}
		replaced, err := c.replaceLeaseRefs(value, bound, false)
		if err != nil {
			call.end()
			return answer(err)
		}
		read.Arguments[i] = replaced
	}
	call.args = read.Positional()

	// A parameter that declares a handle and was given a tensor (an inline argument, or its own
	// lease returned to it) gets a handle over that tensor, which reads nothing.
	for i, arg := range call.args {
		if !function.LeaseParameter(i) {
			continue
		}
		// A tensor, or a ragged value for a *RaggedLease[E] parameter.
		var tensor any
		if ragged := data.AsRagged(arg); ragged != nil {
			tensor = ragged
		} else if dense := data.AsTensor(arg); dense != nil {
			tensor = dense
		} else {
			continue
		}
		if i < len(function.Arguments) {
			if err := data.CheckTensor(fmt.Sprintf("Argument `arg%d` of `%s`", i, function.Name), function.Arguments[i], tensor); err != nil {
				call.end()
				return answer(core.NewError(core.Exception, core.RuntimeException, err.Error()))
			}
		}
		id := uint32(0)
		for _, ref := range read.Leases {
			if ref.Returned && ref.Argument == i && ref.Member == data.NoPosition {
				id = ref.LeaseID
			}
		}
		call.args[i] = t.localHandle(id, tensor)
	}
	return call
}

// checkArgumentHead is why a leased argument cannot be taken (docs/tensor-arguments.md, "Node",
// step 3); nil when it can.
func (h *hostedSession) checkArgumentHead(function *resource.HostedFunction, ref *data.LeaseRef, asHandle bool) *core.Error {
	var declared data.Tru
	start := fmt.Sprintf("Argument %d of `%s`", ref.Argument, function.Name)
	if ref.Argument >= 0 && ref.Argument < len(function.Arguments) {
		declared = function.Arguments[ref.Argument]
		start = fmt.Sprintf("Argument `arg%d` of `%s`", ref.Argument, function.Name)
	}
	maximum := int64(0)
	if ref.Member == data.NoPosition {
		maximum = function.MaximumBytesOf(ref.Argument)
	}
	place := h.conn.placeOfHead(start, declared, ref.Member)
	return h.conn.refuseHead(place, h.conn.declaredAt(declared, ref.Member), ref.Head, maximum, !asHandle)
}

// sendCallResult answers a call with its result (docs/tensor-arguments.md, "Node", step 7): the
// head rule decides which tensors where a head may be are leased; with a lease the reply is
// Leased, the leases registered before it is sent, and Completed otherwise. A result lease past
// this side's bounds is not created and the answer is Execution ParserLimitExceeded, as for a
// result too large to send. The call ends after the reply. A call whose session ended is not
// answered, and nothing of its result is leased; nor is one whose deadline passed or that was
// cancelled, which has been.
func (h *hostedSession) sendCallResult(ctx context.Context, callbackID uint32, result any, call *servedCall) {
	c := h.conn
	defer call.end()
	if !c.leases.isSession(call.session) || call.deadline.pass() {
		return
	}
	loaded, err := c.loadForeignHandles(ctx, []any{result})
	// What follows answers the call: its deadline does not any more.
	if !call.deadline.settle() {
		return
	}
	if err != nil {
		h.refuseResult(callbackID, err)
		return
	}
	prepared, registered, returned, err := c.prepareLeases(loaded, nil)
	if err != nil {
		h.refuseResult(callbackID, err)
		return
	}
	if len(registered) == 0 && len(returned) == 0 {
		if err := c.SendReply(packet.ReplyCompleted, callbackID, prepared[0]); err != nil {
			h.refuseResult(callbackID, err)
		}
		return
	}
	value, _, err := c.Composer().ComposeLeasedReply(prepared[0], c.ownLeaseParity())
	if err == nil {
		err = c.ensurePeerPacket(value)
	}
	var message []byte
	if err == nil {
		message, err = packet.ComposeReply(packet.ReplyLeased, callbackID, value)
	}
	if err != nil {
		c.leases.endOwnedLeases(registered, false, nil)
		h.refuseResult(callbackID, err)
		return
	}
	if err := c.Send(message); err != nil {
		c.leases.endOwnedLeases(registered, false, nil)
		return
	}
	// A reply the closing connection dropped leaves nobody to release its leases.
	if !c.leases.isSession(call.session) {
		c.leases.endOwnedLeases(registered, false, nil)
	}
}

// refuseResult answers a call whose result cannot be sent: one the peer's limits refuse, or whose
// leases would pass this side's bounds, with Execution ParserLimitExceeded.
func (h *hostedSession) refuseResult(callbackID uint32, err error) {
	var e *core.Error
	isError := errors.As(err, &e)
	switch {
	case errors.Is(err, data.ErrLimit) || (isError && e.Code == core.ParserLimitExceeded):
		_ = h.conn.SendError(core.Exception, callbackID, core.ParserLimitExceeded, errorText(err))
	case isError:
		_ = h.conn.SendError(e.Type, callbackID, e.Code, e.Message)
	default:
		_ = h.conn.SendError(core.Exception, callbackID, core.RuntimeException, err.Error())
	}
}

// ---- events -------------------------------------------------------------------------------

// EventRefusal is an event a connection was not sent (Connection.OnEventRefused).
type EventRefusal struct {
	ResourceID uint32
	EventIndex int
	Reason     string
}

// ConnectionMetrics count what a connection sent of the events of the resources its peer
// attached.
type ConnectionMetrics struct {
	// SentEvents are the events sent to the peer.
	SentEvents uint64
	// RefusedEvents are the events this connection skipped because they could not be composed or
	// sent for this peer (docs/tensor-arguments.md, "Events and stream items").
	RefusedEvents uint64
}

// Metrics are the counts of this connection.
func (c *Connection) Metrics() ConnectionMetrics {
	return ConnectionMetrics{SentEvents: c.sentEvents.Load(), RefusedEvents: c.refusedEvents.Load()}
}

// refuseEvent skips an event for this connection, logs it and counts it: the other subscribers
// still receive it, and nothing reaches the code that raised it.
func (c *Connection) refuseEvent(id uint32, index int, err error) {
	c.refusedEvents.Add(1)
	reason := errorText(err)
	log.Printf("esiur: event %d of resource %d was not sent to %s: %s", index, id, c.peerName(), reason)
	if f := c.OnEventRefused; f != nil {
		func() {
			defer recoverLog("event refusal handler")
			f(EventRefusal{ResourceID: id, EventIndex: index, Reason: reason})
		}()
	}
}

func (c *Connection) peerName() string {
	if s := c.sock(); s != nil {
		return s.RemoteAddr()
	}
	return "a closed connection"
}
