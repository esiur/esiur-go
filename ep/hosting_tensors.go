package ep

import (
	"context"
	"errors"
	"fmt"
	"log"
	"reflect"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
	"github.com/esiur/esiur-go/security"
)

// The node side of tensors beyond one packet and of region writes: which tensors travel as a
// head, and the requests GetPropertyRegion and SetPropertyRegion.

// ---- head or inline ---------------------------------------------------------------------------

// applyHeads decides, for the property values of an attach reply, which tensors travel as
// heads: one that passes the peer's allocation limit or this node's inline limit, and then the
// largest ones until the tensors left inline are together at most half of the peer's packet
// limit.
//
// A ragged value is sized by its content length and keeps its offsets inline as a head; a reply
// whose offsets do not fit, whatever is a head, fails to compose with ParserLimitExceeded
// (docs/tensor-ragged.md, "Properties, heads and loading").
func (h *hostedSession) applyHeads(values []any) error {
	elements := make([]int64, len(values))
	offsets := make([]int64, len(values))
	for i, value := range values {
		elements[i], offsets[i] = data.ValueSizes(value)
		if _, isHead := value.(*data.TensorHead); isHead {
			// A head already has no elements here, and its offsets travel with it.
			elements[i] = 0
		}
	}
	plan := data.PlanLeases(elements, offsets, data.LeaseChoiceLimits{
		MaximumAllocationSize: int64(h.conn.RemoteLimit(packet.HeaderMaximumAllocationSize)),
		MaximumPacketSize:     int64(h.conn.RemoteLimit(packet.HeaderMaximumPacketSize)),
		InlineTensorLimit:     h.conn.InlineTensorLimit(),
	})
	if plan.Refused {
		return core.ManagementError(core.ParserLimitExceeded,
			"The offsets of the ragged property values pass the peer's limits, whatever travels as a head.")
	}
	for i, head := range plan.Leased {
		if head {
			values[i] = data.HeadOfValue(values[i])
		}
	}
	return nil
}

// offsetsFit reports whether the offsets of a ragged value or head, which travel inline as a
// head too, fit the peer: at most the smaller of its allocation limit and half its packet limit.
func (h *hostedSession) offsetsFit(value any) bool {
	_, offsets := data.ValueSizes(value)
	if allocation := int64(h.conn.RemoteLimit(packet.HeaderMaximumAllocationSize)); allocation > 0 && offsets > allocation {
		return false
	}
	packetLimit := int64(h.conn.RemoteLimit(packet.HeaderMaximumPacketSize))
	return !(packetLimit > 0 && offsets > packetLimit/2)
}

// notifyProperty sends a PropertyModified or a PropertyRegionModified whose last value is
// elements: a tensor, a region of one or a ragged value. A peer whose limits the elements pass
// receives the head in their place, so it learns the revision and reads the elements it wants. A
// tensor head always fits, so with heads a property is never left out for a peer; a ragged value
// whose offsets do not fit the peer is not sent (docs/tensor-ragged.md, "Limits").
func (h *hostedSession) notifyProperty(action uint8, id uint32, change resource.PropertyModified, elements any, values ...any) {
	all := notificationValues(id, change.Cursor, change.RecordedAt, change.Index, values...)
	if !h.offsetsFit(elements) {
		log.Printf("esiur: did not send a notification of resource %d: the offsets of property %d pass the peer's limits.", id, change.Index)
		return
	}
	// A ragged value is sized by its content length, offsets and elements; one without elements
	// has no head and travels as it is.
	elementBytes, offsetBytes := data.ValueSizes(elements)
	if _, isHead := elements.(*data.TensorHead); isHead {
		elementBytes = 0
	}
	bytes := int64(0)
	if elementBytes > 0 {
		bytes = elementBytes + offsetBytes
	}
	head := false
	if bytes > 0 {
		inlineLimit := h.conn.InlineTensorLimit()
		allocation := int64(h.conn.RemoteLimit(packet.HeaderMaximumAllocationSize))
		head = (inlineLimit > 0 && bytes > inlineLimit) || (allocation > 0 && bytes > allocation)
	}
	var tdu []byte
	var err error
	if !head {
		if tdu, err = h.conn.ComposeValue(all); err == nil && bytes > 0 {
			// The elements fit the peer; the packet around them has to fit too.
			if limit := h.conn.RemoteLimit(packet.HeaderMaximumPacketSize); limit > 0 && len(tdu) > limit {
				head = true
			}
		}
	}
	if head {
		all[len(all)-1] = data.HeadOfValue(elements)
		tdu, err = h.conn.ComposeValue(all)
	}
	var message []byte
	if err == nil {
		if message, err = packet.ComposeNotification(action, tdu); err == nil {
			err = h.conn.Send(message)
		}
	}
	if err != nil {
		// A value this peer cannot be sent must not stop the others from being told.
		log.Printf("esiur: could not send a notification of resource %d: %v", id, err)
	}
}

// ---- region reads and writes ------------------------------------------------------------------

// readRegionBase reads the age a region write depends on. A base that is not a number matches no
// age, so the write is refused like one that builds on another revision.
func readRegionBase(value any) uint64 {
	if _, isBool := value.(bool); !isBool {
		if u, ok := value.(uint64); ok {
			return u
		}
		if v, ok := data.ToInt64(value); ok && v >= 0 {
			return uint64(v)
		}
	}
	return ^uint64(0)
}

// readRegionExtents reads an offset or a size as the receiver uses it. A value that is not a
// list of numbers an index can hold becomes one no tensor has a region at, so the request is
// refused like any other region that does not fit.
func readRegionExtents(value any) []int {
	none := []int{-1}
	if value == nil {
		return none
	}
	if _, isBytes := value.([]byte); isBytes {
		return none
	}
	rv := reflect.ValueOf(value)
	if rv.Kind() != reflect.Slice {
		return none
	}
	out := make([]int, rv.Len())
	for i := range out {
		out[i] = -1
		item := rv.Index(i).Interface()
		if _, isBool := item.(bool); isBool {
			continue
		}
		if n, ok := data.ToInt64(item); ok && n >= 0 && n <= 0x7FFF_FFFF {
			out[i] = int(n)
		}
	}
	return out
}

// regionTarget resolves the resource and the property of a region request.
func (h *hostedSession) regionTarget(values []any) (resource.Resource, *resource.Instance, int, error) {
	r, instance, err := h.resource(values[0])
	if err != nil {
		return nil, nil, 0, err
	}
	position, err := integer(values[1], "property index")
	if err != nil {
		return nil, nil, 0, err
	}
	if position < 0 || int(position) >= len(instance.Type.Properties) {
		return nil, nil, 0, refuse(core.PropertyNotFound, "")
	}
	return r, instance, int(position), nil
}

// executionError answers with what a resource or an instance said about a request: its own
// error when it names a code, and RuntimeException with the message otherwise.
func (h *hostedSession) executionError(callbackID uint32, err error) error {
	var e *core.Error
	if errors.As(err, &e) {
		return h.conn.SendError(e.Type, callbackID, e.Code, e.Message)
	}
	return h.conn.SendError(core.Exception, callbackID, core.RuntimeException, err.Error())
}

// setPropertyRegion answers SetPropertyRegion: [resource id, property index, base age or null,
// offset, elements]. The reply is the revision the write was given. The notification of the
// write is queued inside WriteRegion, before the reply.
func (h *hostedSession) setPropertyRegion(callbackID uint32, tdu *data.ParsedTdu) error {
	values, err := h.values(tdu, 5)
	if err != nil {
		return err
	}
	// A ragged value decodes, and is refused before the region is looked at; nothing changes
	// (docs/tensor-ragged.md, "Heads").
	if ragged := data.AsRagged(values[4]); ragged != nil {
		return h.conn.SendError(core.Management, callbackID, core.ParseError, data.RaggedRegionValueError(ragged).Error())
	}
	r, instance, index, err := h.regionTarget(values)
	if err != nil {
		return err
	}
	property := instance.Type.Properties[index]
	// A manager that lets a peer set a property lets it set a part of it.
	if v := h.warehouse.Evaluate(r, h.conn.Session(), security.ActionSetProperty, instance.Type.TypeDef.PropertyAt(index), h.conn); !v.Allowed {
		return h.conn.SendError(core.Exception, callbackID, core.SetPropertyDenied, v.Reason)
	}
	elements := data.AsTensor(values[4])
	if elements == nil {
		return h.conn.SendError(core.Exception, callbackID, core.RuntimeException,
			fmt.Sprintf("Property `%s` cannot take a region that is no tensor.", property.Name))
	}
	var baseAge *uint64
	if values[2] != nil {
		base := readRegionBase(values[2])
		baseAge = &base
	}
	ctx := withConnection(context.Background(), h.conn)
	revision, err := instance.WriteRegion(ctx, index, readRegionExtents(values[3]), elements, baseAge)
	if err != nil {
		return h.executionError(callbackID, err)
	}
	return h.conn.SendReply(packet.ReplyCompleted, callbackID, revision)
}

// getPropertyRegion answers GetPropertyRegion: [resource id, property index, offset, size]. The
// reply is [age, region]: the age of the property when the elements were read, and the region.
// It is queued inside ReadRegion, under the lock that orders the changes of the resource: the
// same lock under which the age and the elements are read and under which the notifications of
// the resource are queued on this connection. So when a reply with age A arrives, every
// notification of the property up to A has arrived before it and every later one arrives after.
func (h *hostedSession) getPropertyRegion(callbackID uint32, tdu *data.ParsedTdu) error {
	values, err := h.values(tdu, 4)
	if err != nil {
		return err
	}
	r, instance, index, err := h.regionTarget(values)
	if err != nil {
		return err
	}
	// The ordering a load relies on exists only between a reply and the notifications of the
	// same connection.
	h.mu.Lock()
	_, attached := h.attached[instance.ID]
	h.mu.Unlock()
	if !attached {
		return refuse(core.NotAttached, "")
	}
	if err := h.permit(r, security.ActionGetProperty, instance.Type.TypeDef.PropertyAt(index), core.NotAllowed); err != nil {
		return err
	}
	offset, size := readRegionExtents(values[2]), readRegionExtents(values[3])
	allocation := int64(h.conn.RemoteLimit(packet.HeaderMaximumAllocationSize))
	// The value is never a head: a region that does not fit the peer is an error, and the peer
	// asks for less. Refused before anything is copied where the tensor says enough.
	tooLarge := func(bytes int64) error {
		return &core.Error{Type: core.Exception, Code: core.ParserLimitExceeded, Message: fmt.Sprintf(
			"Composed tensor would allocate %d bytes at the peer, exceeding its advertised %d-byte limit.", bytes, allocation)}
	}
	if tensor, _ := data.ValuesOf(instance.ValueOf(index)); tensor != nil && allocation > 0 && data.RegionFits(tensor.Type().Sizes, offset, size) {
		bytes := int64(tensor.Type().ElementSize())
		for _, extent := range size {
			bytes *= int64(extent)
		}
		if bytes > allocation {
			return h.executionError(callbackID, tooLarge(bytes))
		}
	}
	var sendErr error
	err = instance.ReadRegion(index, offset, size, func(age uint64, region data.AnyTensor) {
		if bytes := data.TensorByteLength(region); allocation > 0 && bytes > allocation {
			sendErr = tooLarge(bytes)
			return
		}
		sendErr = h.conn.SendReply(packet.ReplyCompleted, callbackID, age, region)
	})
	if err == nil {
		err = sendErr
	}
	if err != nil {
		// A region the peer's packet limit refuses is the same refusal as one its allocation
		// limit refuses.
		var limit *core.Error
		if errors.As(err, &limit) && limit.Code == core.ParserLimitExceeded {
			err = &core.Error{Type: core.Exception, Code: limit.Code, Message: limit.Message}
		}
		return h.executionError(callbackID, err)
	}
	return nil
}
