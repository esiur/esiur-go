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
	"github.com/esiur/esiur-go/security"
)

// hostedSession is the server half of one connection: it answers the peer's requests (attach,
// invoke, set, subscribe, TypeDefs ...) and keeps the peer informed of the changes of every
// resource it attached to.
//
// Not ported yet, and answered NotImplemented: reattach, TypeDef synchronization, queries,
// creating, deleting and moving resources, streaming calls and journal queries. KeepAlive is
// answered by the connection itself. TerminateExecution cancels a call in progress
// (docs/call-deadline.md, "Cancel").
type hostedSession struct {
	conn      *Connection
	warehouse *resource.Warehouse

	mu        sync.Mutex
	attached  map[uint32]func()
	events    map[uint32]map[int]bool
	attaching map[uint32]bool
	// served are the calls in progress, by callback id: from when the request is read until it is
	// answered or ended. What a TerminateExecution cancels (docs/call-deadline.md, "Cancel").
	served map[uint32]*servedDeadline
}

func newHostedSession(c *Connection, w *resource.Warehouse) *hostedSession {
	return &hostedSession{conn: c, warehouse: w, attached: map[uint32]func(){}, events: map[uint32]map[int]bool{},
		attaching: map[uint32]bool{}, served: map[uint32]*servedDeadline{}}
}

type refusal struct {
	kind    core.ErrorType
	code    core.ExceptionCode
	message string
}

func (r *refusal) Error() string { return r.message }

func refuse(code core.ExceptionCode, format string, args ...any) *refusal {
	return &refusal{core.Management, code, fmt.Sprintf(format, args...)}
}

type handlerFunc func(h *hostedSession, callbackID uint32, tdu *data.ParsedTdu) error

// The handlers run in order on the reader, as esiur-ts runs them, but for the calls, which may run
// user code or wait on the peer and run on their own goroutine (serveCall).
var hostedHandlers = map[uint8]handlerFunc{
	packet.AttachResource:      (*hostedSession).attach,
	packet.DetachResource:      (*hostedSession).detach,
	packet.GetResourceIDByLink: (*hostedSession).resourceIDByLink,
	packet.TypeDefByID:         (*hostedSession).typeDefByID,
	packet.TypeDefByResourceID: (*hostedSession).typeDefByResourceID,
	packet.InvokeFunction:      nil,
	packet.StaticCall:          nil,
	packet.SetProperty:         (*hostedSession).setProperty,
	packet.SetPropertyRegion:   (*hostedSession).setPropertyRegion,
	packet.GetPropertyRegion:   (*hostedSession).getPropertyRegion,
	packet.Subscribe:           (*hostedSession).subscribe,
	packet.Unsubscribe:         (*hostedSession).unsubscribe,
	packet.TerminateExecution:  (*hostedSession).terminateExecution,
}

func (h *hostedSession) handles(action uint8) bool {
	_, ok := hostedHandlers[action]
	return ok
}

func (h *hostedSession) run(action uint8, callbackID uint32, tdu *data.ParsedTdu) {
	if action == packet.InvokeFunction || action == packet.StaticCall {
		h.serveCall(action, callbackID, tdu)
		return
	}
	defer func() {
		if r := recover(); r != nil {
			log.Printf("esiur: request %d panicked: %v", action, r)
			_ = h.conn.SendError(core.Exception, callbackID, core.RuntimeException, fmt.Sprint(r))
		}
	}()
	if err := hostedHandlers[action](h, callbackID, tdu); err != nil {
		h.answerError(callbackID, err)
	}
}

// serveCall serves a call on a goroutine of its own, under its deadline (docs/call-deadline.md,
// "Node"), whose clock starts here, as the request is read off the connection. The call is
// answered once, by its deadline, a cancel or this goroutine. It is in progress, and can be
// cancelled, from here until it is answered or ended.
func (h *hostedSession) serveCall(action uint8, callbackID uint32, tdu *data.ParsedTdu) {
	// A call captures the lease session it arrived on, here on the goroutine that reads: its ids
	// mean nothing in another (docs/tensor-arguments.md, "Failure, timeout and connection loss").
	session := h.conn.leases.sessionToken()
	deadline := newServedDeadline(func(ending *core.Error) {
		if h.conn.leases.isSession(session) {
			_ = h.conn.SendError(ending.Type, callbackID, ending.Code, ending.Message)
		}
	})
	deadline.done = func() {
		h.mu.Lock()
		if h.served[callbackID] == deadline {
			delete(h.served, callbackID)
		}
		h.mu.Unlock()
	}
	h.mu.Lock()
	h.served[callbackID] = deadline
	h.mu.Unlock()
	go func() {
		defer deadline.end()
		defer func() {
			if r := recover(); r != nil {
				log.Printf("esiur: request %d panicked: %v", action, r)
				if deadline.settle() {
					_ = h.conn.SendError(core.Exception, callbackID, core.RuntimeException, fmt.Sprint(r))
				}
			}
		}()
		var err error
		if action == packet.StaticCall {
			err = h.staticCall(tdu, deadline)
		} else {
			err = h.invoke(callbackID, tdu, session, deadline)
		}
		if err != nil && deadline.settle() {
			h.answerError(callbackID, err)
		}
	}()
}

// answerError turns whatever went wrong into the error reply it deserves.
func (h *hostedSession) answerError(callbackID uint32, err error) {
	var r *refusal
	var e *core.Error
	switch {
	case errors.As(err, &r):
		_ = h.conn.SendError(r.kind, callbackID, r.code, r.message)
	case errors.As(err, &e):
		_ = h.conn.SendError(e.Type, callbackID, e.Code, e.Message)
	case errors.Is(err, data.ErrLimit):
		// An inline value above this side's limits (docs/tensor-arguments.md, "Exception codes").
		_ = h.conn.SendError(core.Management, callbackID, core.ParserLimitExceeded, err.Error())
	case errors.Is(err, data.ErrParse):
		_ = h.conn.SendError(core.Management, callbackID, core.ParseError, err.Error())
	default:
		_ = h.conn.SendError(core.Exception, callbackID, core.RuntimeException, err.Error())
	}
}

func (h *hostedSession) close() {
	h.mu.Lock()
	stops := h.attached
	h.attached = map[uint32]func(){}
	h.events = map[uint32]map[int]bool{}
	// The calls of the closed session go on as they did (docs/call-deadline.md, "A closed
	// connection"); nothing cancels them any more.
	h.served = map[uint32]*servedDeadline{}
	h.mu.Unlock()
	for _, stop := range stops {
		stop()
	}
}

// ---- helpers ------------------------------------------------------------------------------

func (h *hostedSession) values(tdu *data.ParsedTdu, minimum int) ([]any, error) {
	if tdu == nil {
		return nil, refuse(core.ParseError, "The request carries no value.")
	}
	value, err := h.conn.Decode(tdu)
	if err != nil {
		return nil, err
	}
	list, isList := value.([]any)
	if minimum == 1 && !isList {
		return []any{value}, nil
	}
	if !isList || len(list) < minimum {
		return nil, refuse(core.ParseError, "The request needs %d values.", minimum)
	}
	return list, nil
}

func integer(value any, what string) (int64, error) {
	if _, isBool := value.(bool); !isBool {
		if v, ok := data.ToInt64(value); ok {
			return v, nil
		}
	}
	return 0, refuse(core.ParseError, "The %s must be an integer.", what)
}

func (h *hostedSession) resource(id any) (resource.Resource, *resource.Instance, error) {
	n, err := integer(id, "resource id")
	if err != nil {
		return nil, nil, err
	}
	r := h.warehouse.GetByID(uint32(n))
	if r == nil || resource.InstanceOf(r) == nil {
		return nil, nil, refuse(core.ResourceNotFound, "")
	}
	return r, resource.InstanceOf(r), nil
}

func (h *hostedSession) permit(r resource.Resource, action security.ActionType, member any, code core.ExceptionCode) error {
	v := h.warehouse.Evaluate(r, h.conn.Session(), action, member, h.conn)
	if !v.Allowed {
		return refuse(code, "%s", v.Reason)
	}
	return nil
}

func hasReference(value any) bool {
	found := false
	walkReferences(value, func(data.ResourceID) { found = true })
	return found
}

// materialize replaces the resource references of a decoded argument with the resources: the
// ones this node hosts, and proxies for the ones the peer hosts.
func (h *hostedSession) materialize(ctx context.Context, value any) (any, error) {
	if !hasReference(value) {
		return value, nil
	}
	switch v := value.(type) {
	case data.ResourceID:
		if v.Local {
			r := h.warehouse.GetByID(v.ID)
			if r == nil {
				return nil, refuse(core.ResourceNotFound, "")
			}
			return r, nil
		}
		return h.conn.resolveResource(ctx, v.ID)
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			m, err := h.materialize(ctx, item)
			if err != nil {
				return nil, err
			}
			out[i] = m
		}
		return out, nil
	case data.Map:
		out := make(data.Map, len(v))
		for i, e := range v {
			k, err := h.materialize(ctx, e.Key)
			if err != nil {
				return nil, err
			}
			val, err := h.materialize(ctx, e.Value)
			if err != nil {
				return nil, err
			}
			out[i] = data.MapEntry{Key: k, Value: val}
		}
		return out, nil
	}
	return value, nil
}

// ---- attach and detach --------------------------------------------------------------------

func (h *hostedSession) attach(callbackID uint32, tdu *data.ParsedTdu) error {
	values, err := h.values(tdu, 1)
	if err != nil {
		return err
	}
	n, err := integer(values[0], "resource id")
	if err != nil {
		return err
	}
	id := uint32(n)
	h.mu.Lock()
	_, attached := h.attached[id]
	if attached || h.attaching[id] {
		h.mu.Unlock()
		return refuse(core.AlreadyAttached, "Resource %d is already attached or being attached by this connection.", id)
	}
	h.attaching[id] = true
	h.mu.Unlock()
	defer func() {
		h.mu.Lock()
		delete(h.attaching, id)
		h.mu.Unlock()
	}()
	r, instance, err := h.resource(int64(id))
	if err != nil {
		return err
	}
	if err := h.permit(r, security.ActionAttach, nil, core.AttachDenied); err != nil {
		return err
	}
	// The listeners are registered and the state is read and queued as one step with respect
	// to the changes of the resource, so no revision falls between the snapshot and the
	// notifications that follow it.
	instance.Synchronize(func(cursor resource.Cursor) {
		h.watch(id, instance)
		// A tensor the peer's limits refuse travels as a head, so that the resource attaches
		// whatever it holds.
		values := make([]any, len(instance.Type.Properties))
		for index := range values {
			values[index] = instance.ValueOf(index)
		}
		var snapshot []byte
		if err = h.applyHeads(values); err == nil {
			snapshot, err = h.composeSnapshot(instance, values)
		}
		if err == nil {
			err = h.conn.SendReply(packet.ReplyCompleted, callbackID,
				instance.Type.ID, cursor.Generation[:], cursor.Revision, instance.Link(), uint8(0), snapshot)
		}
		if err != nil {
			h.unwatch(id)
		}
	})
	return err
}

// composeSnapshot is the state of every property as an attach reply carries it: its age, the
// time of its last change and its value, one after the other.
func (h *hostedSession) composeSnapshot(instance *resource.Instance, values []any) ([]byte, error) {
	composer := h.conn.Composer()
	snapshot := []byte{}
	for index, value := range values {
		for _, part := range []any{int64(instance.AgeOf(index)), instance.ModifiedAt(index), value} {
			b, err := composer.Compose(part)
			if err != nil {
				return nil, err
			}
			snapshot = append(snapshot, b...)
		}
	}
	return snapshot, nil
}

func (h *hostedSession) unwatch(id uint32) {
	h.mu.Lock()
	stop := h.attached[id]
	delete(h.attached, id)
	delete(h.events, id)
	h.mu.Unlock()
	if stop != nil {
		stop()
	}
}

// watch tells the peer the changes of a resource it attached to. The listeners run inside the
// lock that orders the changes of the resource, so the notifications are queued on the
// connection in the order of their revisions.
func (h *hostedSession) watch(id uint32, instance *resource.Instance) {
	stopProperty := instance.OnPropertyModified(func(change resource.PropertyModified) {
		if change.Region != nil {
			// Only the part that changed, and the age it builds on.
			h.notifyProperty(packet.PropertyRegionModified, id, change, change.Region.Value,
				regionValues(change.BaseAge, *change.Region)...)
			return
		}
		h.notifyProperty(packet.PropertyModified, id, change, change.Value, change.Value)
	})
	stopEvent := instance.OnEventOccurred(func(o resource.EventOccurred) {
		event := instance.Type.Events[o.Index]
		if !event.AutoDelivered {
			h.mu.Lock()
			wanted := h.events[id][o.Index]
			h.mu.Unlock()
			if !wanted {
				return
			}
		}
		h.notifyEvent(id, o.Cursor, o.RecordedAt, o.Index, o.Value)
	})
	h.mu.Lock()
	h.attached[id] = func() { stopProperty(); stopEvent() }
	h.mu.Unlock()
}

// notificationValues is the values of a PropertyModified, PropertyRegionModified or
// EventOccurred notification: the resource, the cursor and time of the change, the member's
// index (16 bits wide, in the fewest bytes), then what the notification carries.
func notificationValues(id uint32, cursor resource.Cursor, at time.Time, index int, values ...any) []any {
	return append([]any{id, cursor.Generation[:], cursor.Revision, at, uint16(index)}, values...)
}

// regionValues is what a PropertyRegionModified carries after the member's index: the age the
// region builds on, where it starts, and its elements.
func regionValues(baseAge uint64, region data.TensorRegion) []any {
	offset := make([]uint32, len(region.Offset))
	for i, start := range region.Offset {
		offset[i] = uint32(start)
	}
	return []any{baseAge, offset, region.Value}
}

// notifyEvent sends an EventOccurred. An event that cannot be composed or sent for this peer, such
// as one whose argument the peer's limits refuse, is skipped for this connection, logged and
// counted (docs/tensor-arguments.md, "Events and stream items"); the other subscribers still
// receive it, and nothing reaches the code that raised it.
func (h *hostedSession) notifyEvent(id uint32, cursor resource.Cursor, at time.Time, index int, value any) {
	if err := h.conn.SendNotification(packet.EventOccurred, notificationValues(id, cursor, at, index, value)...); err != nil {
		h.conn.refuseEvent(id, index, err)
		return
	}
	h.conn.sentEvents.Add(1)
}

func (h *hostedSession) detach(callbackID uint32, tdu *data.ParsedTdu) error {
	values, err := h.values(tdu, 1)
	if err != nil {
		return err
	}
	r, instance, err := h.resource(values[0])
	if err != nil {
		return err
	}
	if err := h.permit(r, security.ActionDetach, nil, core.NotAllowed); err != nil {
		return err
	}
	h.mu.Lock()
	stop := h.attached[instance.ID]
	delete(h.attached, instance.ID)
	delete(h.events, instance.ID)
	h.mu.Unlock()
	if stop != nil {
		stop()
	}
	return h.conn.SendReply(packet.ReplyCompleted, callbackID)
}

// ---- links and types ----------------------------------------------------------------------

func (h *hostedSession) resourceIDByLink(callbackID uint32, tdu *data.ParsedTdu) error {
	values, err := h.values(tdu, 1)
	if err != nil {
		return err
	}
	link, _ := values[0].(string)
	r, err := h.warehouse.Query(context.Background(), link)
	if err != nil {
		return err
	}
	if r == nil || resource.InstanceOf(r) == nil {
		return refuse(core.ResourceNotFound, "")
	}
	return h.conn.SendReply(packet.ReplyCompleted, callbackID, int64(resource.InstanceOf(r).ID))
}

func (h *hostedSession) typeDefReply(callbackID uint32, info *data.TypeDefInfo) error {
	// Like esiur-ts, the definition travels as raw data holding a complete TypeDef TDU.
	raw, err := (&data.Composer{Types: h.warehouse.Registry}).Compose(info)
	if err != nil {
		return err
	}
	return h.conn.SendReply(packet.ReplyCompleted, callbackID, raw)
}

func (h *hostedSession) typeDefByID(callbackID uint32, tdu *data.ParsedTdu) error {
	values, err := h.values(tdu, 1)
	if err != nil {
		return err
	}
	// A TypeDef id is 64 bits wide: the well-known range (docs/tensor-quantized.md) is above
	// 2^63, which a signed read would refuse.
	id, err := unsignedID(values[0], "type id")
	if err != nil {
		return err
	}
	if data.IsWellKnownTypeDefID(id) {
		// A well-known definition is answered from its fixed TypeDefInfo, never composed.
		builtIn, ok := data.WellKnownByID(id)
		if !ok {
			return refuse(core.TypeDefNotFound, "")
		}
		if err := h.permit(nil, security.ActionViewTypeDef, nil, core.NotAllowed); err != nil {
			return err
		}
		return h.conn.SendReply(packet.ReplyCompleted, callbackID, builtIn.Answer)
	}
	hosted, ok := h.warehouse.TypeByID(id)
	if !ok {
		return refuse(core.TypeDefNotFound, "")
	}
	if err := h.permit(nil, security.ActionViewTypeDef, nil, core.NotAllowed); err != nil {
		return err
	}
	return h.typeDefReply(callbackID, hosted.Info)
}

// unsignedID reads a non-negative integer of up to 64 bits.
func unsignedID(value any, what string) (uint64, error) {
	if _, isBool := value.(bool); !isBool {
		rv := reflect.ValueOf(value)
		switch rv.Kind() {
		case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
			return rv.Uint(), nil
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
			if rv.Int() >= 0 {
				return uint64(rv.Int()), nil
			}
		}
	}
	return 0, refuse(core.ParseError, "The %s must be an integer.", what)
}

func (h *hostedSession) typeDefByResourceID(callbackID uint32, tdu *data.ParsedTdu) error {
	values, err := h.values(tdu, 1)
	if err != nil {
		return err
	}
	r, instance, err := h.resource(values[0])
	if err != nil {
		return err
	}
	if err := h.permit(r, security.ActionViewTypeDef, nil, core.NotAllowed); err != nil {
		return err
	}
	return h.typeDefReply(callbackID, instance.Type.Info)
}

// ---- calls and writes ---------------------------------------------------------------------

// callValue reads the value of a call request (docs/tensor-arguments.md, "Call requests"): its
// target, its arguments in either form, with a *data.LeaseRef where a head is, its Leases, and its
// Deadline, which starts here.
func (h *hostedSession) callValue(action uint8, tdu *data.ParsedTdu, deadline *servedDeadline) (*data.CallRequestRead, error) {
	targets, _ := packet.CallTargetCount(action)
	if tdu == nil {
		return nil, refuse(core.ParseError, "%s", data.LeaseErrors.CallItems(0, targets+2))
	}
	return h.conn.Parser().ParseCallRequest(tdu.Data, tdu.TduOffset, targets, h.conn.peerLeaseParity(), deadline.start)
}

func (h *hostedSession) arguments(ctx context.Context, list []any) ([]any, error) {
	out := make([]any, len(list))
	for i, item := range list {
		m, err := h.materialize(ctx, item)
		if err != nil {
			return nil, err
		}
		out[i] = m
	}
	return out, nil
}

// invoke runs a function of a resource for the peer (docs/tensor-arguments.md, "Node"): the target
// and the managers first, then the arguments are bound (leased ones checked, admitted and loaded),
// the function runs and its result is answered under the head rule. A call whose deadline passes, or
// that is cancelled, is answered by that, at each step before the function runs and once it
// returns. The ctx of a call with a deadline ends at it, with context.DeadlineExceeded, or when the
// function has returned; that of any call ends at a cancel, with context.Canceled and the
// Cancelled error as its cause (context.Cause); that of a call without a deadline ends no other
// way.
func (h *hostedSession) invoke(callbackID uint32, tdu *data.ParsedTdu, session *leaseSession, deadline *servedDeadline) error {
	read, err := h.callValue(packet.InvokeFunction, tdu, deadline)
	if err != nil {
		return err
	}
	if deadline.pass() {
		return nil
	}
	r, instance, err := h.resource(read.Target[0])
	if err != nil {
		return err
	}
	position, err := integer(read.Target[1], "function index")
	if err != nil {
		return err
	}
	if position < 0 || int(position) >= len(instance.Type.Functions) {
		return refuse(core.MethodNotFound, "")
	}
	function := &instance.Type.Functions[position]
	member := instance.Type.TypeDef.FunctionAt(int(position))
	if err := h.permit(r, security.ActionExecute, member, core.InvokeDenied); err != nil {
		return err
	}
	ctx := withConnection(deadline.ctx, h.conn)
	call := h.bindCall(ctx, callbackID, function, read, session, deadline)
	if call == nil {
		return nil // answered, or dropped with its session
	}
	// The call ends with its reply, however the function returns: a panic in it, answered by
	// run, still gives back the admission, the argument handles and the returns to owner it named.
	// call.end runs once; the paths below may end it earlier.
	defer call.end()
	args, err := h.arguments(ctx, call.args)
	if err != nil {
		call.end()
		return err
	}
	// Immediately before the function runs.
	if deadline.pass() {
		return nil
	}
	result, err := function.Call(ctx, r, args)
	if err != nil {
		if !h.conn.leases.isSession(session) || !deadline.settle() {
			return nil
		}
		var e *core.Error
		if errors.As(err, &e) {
			return h.conn.SendError(e.Type, callbackID, e.Code, e.Message)
		}
		return h.conn.SendError(core.Exception, callbackID, core.RuntimeException, err.Error())
	}
	if !function.HasResult {
		result = nil
	}
	h.sendCallResult(ctx, callbackID, result, call)
	return nil
}

func (h *hostedSession) staticCall(tdu *data.ParsedTdu, deadline *servedDeadline) error {
	read, err := h.callValue(packet.StaticCall, tdu, deadline)
	if err != nil {
		return err
	}
	if _, err := integer(read.Target[0], "type id"); err != nil {
		return err
	}
	// Go resources export no static functions yet.
	return refuse(core.MethodNotFound, "")
}

func (h *hostedSession) setProperty(callbackID uint32, tdu *data.ParsedTdu) error {
	decodedBefore := data.WellKnownRecordsDecoded()
	values, err := h.values(tdu, 3)
	if err != nil {
		return err
	}
	nested := data.WellKnownRecordsDecoded() != decodedBefore
	r, instance, err := h.resource(values[0])
	if err != nil {
		return err
	}
	position, err := integer(values[1], "property index")
	if err != nil {
		return err
	}
	if position < 0 || int(position) >= len(instance.Type.Properties) {
		return refuse(core.PropertyNotFound, "")
	}
	property := instance.Type.Properties[position]
	member := instance.Type.TypeDef.PropertyAt(int(position))
	// Refused as a region write is: an Exception, SetPropertyDenied.
	if v := h.warehouse.Evaluate(r, h.conn.Session(), security.ActionSetProperty, member, h.conn); !v.Allowed {
		return &refusal{core.Exception, core.SetPropertyDenied, v.Reason}
	}
	if property.ReadOnly {
		return refuse(core.ReadOnlyProperty, "'%s' is read-only.", property.Name)
	}
	// A QuantizedTensor anywhere inside the written value is checked by the rules of its own
	// (docs/tensor-quantized.md, "Validation"); the property's setter checks one that is the value.
	if nested {
		if err := data.ValidateQuantizedNested(values[2]); err != nil {
			return h.conn.SendError(core.Exception, callbackID, core.RuntimeException, err.Error())
		}
	}
	apply := func(value any) error {
		if err := instance.SetValue(int(position), value); err != nil {
			// A tensor the property's declaration does not accept: the message names the member.
			var declaration *data.TensorDeclarationError
			if errors.As(err, &declaration) {
				return h.conn.SendError(core.Exception, callbackID, core.RuntimeException, declaration.Message)
			}
			return refuse(core.ParseError, "%v", err)
		}
		return h.conn.SendReply(packet.ReplyCompleted, callbackID)
	}
	if !hasReference(values[2]) {
		return apply(values[2])
	}
	// Resolving the peer's references may wait on the peer: do it off the reader.
	go func() {
		value, err := h.materialize(withConnection(context.Background(), h.conn), values[2])
		if err == nil {
			err = apply(value)
		}
		if err != nil {
			h.answerError(callbackID, err)
		}
	}()
	return nil
}

// terminateExecution answers TerminateExecution, which names a call by its callback id
// (docs/call-deadline.md, "Cancel"). A call in progress is ended as at its deadline: it is answered
// Cancelled, its argument reads stop and the ctx of its function ends, a call still waiting for
// admission leaves its queue, and what its function returns later is dropped; then the request is
// answered Completed. A callback id with no call in progress, or a call answered or ended while the
// managers judged the request, a deadline due by the clock included, is answered NotAllowed, and
// so is a request the managers refuse, which leaves the call to go on.
func (h *hostedSession) terminateExecution(callbackID uint32, tdu *data.ParsedTdu) error {
	values, err := h.values(tdu, 1)
	if err != nil {
		return err
	}
	id, err := integer(values[0], "callback id")
	if err != nil {
		return err
	}
	var served *servedDeadline
	if id >= 0 && id <= int64(^uint32(0)) {
		h.mu.Lock()
		served = h.served[uint32(id)]
		h.mu.Unlock()
	}
	if served == nil {
		return refuse(core.NotAllowed, "")
	}
	if err := h.permit(nil, security.ActionTerminateExecution, nil, core.NotAllowed); err != nil {
		return err
	}
	if !served.cancel() {
		return refuse(core.NotAllowed, "")
	}
	return h.conn.SendReply(packet.ReplyCompleted, callbackID)
}

// ---- events -------------------------------------------------------------------------------

func (h *hostedSession) eventTarget(values []any) (resource.Resource, *resource.Instance, int, error) {
	r, instance, err := h.resource(values[0])
	if err != nil {
		return nil, nil, 0, err
	}
	h.mu.Lock()
	_, attached := h.attached[instance.ID]
	h.mu.Unlock()
	if !attached {
		return nil, nil, 0, refuse(core.NotAttached, "")
	}
	index, err := integer(values[1], "event index")
	if err != nil {
		return nil, nil, 0, err
	}
	if index < 0 || int(index) >= len(instance.Type.Events) {
		return nil, nil, 0, refuse(core.GeneralFailure, "")
	}
	return r, instance, int(index), nil
}

func (h *hostedSession) subscribe(callbackID uint32, tdu *data.ParsedTdu) error {
	values, err := h.values(tdu, 2)
	if err != nil {
		return err
	}
	r, instance, index, err := h.eventTarget(values)
	if err != nil {
		return err
	}
	if instance.Type.Events[index].AutoDelivered {
		return refuse(core.NotSubscribable, "")
	}
	member := instance.Type.TypeDef.EventAt(index)
	if err := h.permit(r, security.ActionSubscribe, member, core.AccessDenied); err != nil {
		return err
	}
	if err := h.permit(r, security.ActionReceiveEvent, member, core.NotAllowed); err != nil {
		return err
	}
	h.mu.Lock()
	subscribed := h.events[instance.ID]
	if subscribed == nil {
		subscribed = map[int]bool{}
		h.events[instance.ID] = subscribed
	}
	if subscribed[index] {
		h.mu.Unlock()
		return refuse(core.AlreadyListened, "")
	}
	subscribed[index] = true
	h.mu.Unlock()
	head := instance.Cursor()
	return h.conn.SendReply(packet.ReplyCompleted, callbackID, head.Generation[:], head.Revision)
}

func (h *hostedSession) unsubscribe(callbackID uint32, tdu *data.ParsedTdu) error {
	values, err := h.values(tdu, 2)
	if err != nil {
		return err
	}
	r, instance, index, err := h.eventTarget(values)
	if err != nil {
		return err
	}
	h.mu.Lock()
	subscribed := h.events[instance.ID][index]
	h.mu.Unlock()
	if !subscribed {
		return refuse(core.AlreadyUnsubscribed, "")
	}
	if err := h.permit(r, security.ActionUnsubscribe, instance.Type.TypeDef.EventAt(index), core.AccessDenied); err != nil {
		return err
	}
	h.mu.Lock()
	delete(h.events[instance.ID], index)
	h.mu.Unlock()
	return h.conn.SendReply(packet.ReplyCompleted, callbackID)
}

type connectionKey struct{}

func withConnection(ctx context.Context, c *Connection) context.Context {
	return context.WithValue(ctx, connectionKey{}, c)
}

// ConnectionFrom returns the connection a hosted function was called through (for functions
// that take a context.Context first).
func ConnectionFrom(ctx context.Context) *Connection {
	c, _ := ctx.Value(connectionKey{}).(*Connection)
	return c
}
