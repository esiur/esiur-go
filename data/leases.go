package data

import (
	"errors"
	"fmt"
	"math/big"
	"reflect"
	"sort"
)

// Tensors above the limits as arguments and return values (docs/tensor-arguments.md): the values
// of call requests and of Leased replies with their Leases, the bodies of GetLeaseRegion and
// LeaseEnded, and the rule that decides which tensors are leased. This file reads and writes;
// the lease tables, serving and loading are the connection's.

// NoPosition is the Argument or Member of a LeaseRef that is not inside an argument, or not
// inside a record or tuple.
const NoPosition = -1

// LeaseRef is a tensor that travels as a head and is served by a lease: the lease id its owner
// allocated and the head (element type and shape).
//
// A composer is given one in place of a tensor it is to lease (ComposeCallRequest,
// ComposeLeasedReply) and writes its head, collecting the ids in byte order. A reader puts one
// where it found a head, with its position and whether the id is a return to owner (an id of
// the receiver's own parity). Nothing else composes or reads one: anywhere else a head is a
// value that cannot be decoded.
type LeaseRef struct {
	// LeaseID is a non-zero UInt32 whose low bit names the side that allocated it.
	LeaseID uint32
	// Head is the element type and the shape of the leased tensor.
	Head *TensorHead
	// Argument is the index of the argument that holds the head (its place in the list, or its
	// key in the indexed map), NoPosition for the value of a Leased reply.
	Argument int
	// Member is the field of the record or the element of the tuple that holds the head,
	// NoPosition when the head is the argument or the value itself.
	Member int
	// Returned is true when the id is of the receiver's parity: the receiver's own lease, sent
	// back (a return to owner). Always false for a value being composed.
	Returned bool
}

// NewLeaseRef is the value a composer writes as the head of a lease.
func NewLeaseRef(leaseID uint32, head *TensorHead) (*LeaseRef, error) {
	if leaseID == 0 {
		return nil, errors.New("A lease id is a non-zero UInt32; 0 is not one.")
	}
	if head == nil {
		return nil, errors.New("A lease stands for a tensor head.")
	}
	return &LeaseRef{LeaseID: leaseID, Head: head, Argument: NoPosition, Member: NoPosition}, nil
}

// String is "Lease 2: Tensor<Float32>[2048,1024]".
func (l *LeaseRef) String() string { return fmt.Sprintf("Lease %d: %s", l.LeaseID, l.Head) }

// LeasedRecord is a record that holds a leased tensor in one of its properties: its definition
// and its values in definition order, a *LeaseRef where a head is. A reader returns one for a
// record in a lease position that holds a head, since a Go type cannot hold the lease in a
// tensor field; BuildRecord makes the record once the leases are loaded. A composer writes one
// as the record of Definition.
type LeasedRecord struct {
	Definition *TypeDefinition
	Values     []any
}

// LeaseParity is the low bit of the lease ids a side allocates: 0 for the side that opened the
// connection, 1 for the side that accepted it (docs/tensor-arguments.md, "Lease ids").
func LeaseParity(openedConnection bool) uint32 {
	if openedConnection {
		return 0
	}
	return 1
}

// ParityOf is the parity of an id: that of the side that allocated it.
func ParityOf(leaseID uint32) uint32 { return leaseID & 1 }

// CallValueError reports a value of a call request or of a Leased reply that breaks a rule of
// docs/tensor-arguments.md ("Call requests", "Where a head is valid"). It is a parse error
// (errors.Is(err, ErrParse)): the message is answered with the Management error ParseError, or
// its request fails with it.
type CallValueError struct{ Message string }

func (e *CallValueError) Error() string { return e.Message }

// Is lets errors.Is match ErrParse.
func (e *CallValueError) Is(target error) bool { return target == ErrParse }

func callValueErr(format string, args ...any) error {
	return &CallValueError{Message: fmt.Sprintf(format, args...)}
}

// LeaseErrors are the texts of the errors of the lease codecs, the same in every library.
var LeaseErrors = struct {
	// Arguments: the Arguments of a call are neither a List nor a TypedMap<UInt8, Dynamic>.
	Arguments string
	// LeasesType: the Leases item is neither Null nor a TypedList<UInt32>.
	LeasesType string
	// LeasesEmpty: the Leases item is a list without ids.
	LeasesEmpty string
	// LeaseZero: an id of 0.
	LeaseZero string
	// LeaseRepeated: an id of the sender's parity named twice.
	LeaseRepeated func(leaseID uint32) string
	// LeasesNull: heads, and Leases is Null.
	LeasesNull func(heads int) string
	// LeasesCount: not as many ids as heads.
	LeasesCount func(ids, heads int) string
	// NoHead: a Leased reply whose value has no head.
	NoHead string
	// Deadline: the Deadline of a call request is no integer in its range.
	Deadline string
	// DeadlineExceeded: a call whose deadline passed, by the Deadline its request carried.
	DeadlineExceeded func(milliseconds uint32) string
	// Cancelled: a call its caller cancelled (docs/call-deadline.md, "Cancel").
	Cancelled string
	// CallItems: a request with fewer items than a call has.
	CallItems func(items, needed int) string
	// NotAList: the value of a call request or a Leased reply that is not a list.
	NotAList string
	// MapCounts: an indexed map whose keys and values differ in number.
	MapCounts func(keys, values int) string
	// ArgumentRepeated: an indexed map that names an argument twice.
	ArgumentRepeated func(index int) string
	// LeaseNotFound: GetLeaseRegion with an id that is no live lease of the receiver.
	LeaseNotFound func(leaseID uint32) string
	// LeaseRegion: GetLeaseRegion with a region the leased tensor does not have.
	LeaseRegion func(leaseID uint32, head *TensorHead, offset, size []int) string
}{
	Arguments:     "The arguments must be a list or an indexed map.",
	LeasesType:    "Leases must be a TypedList<UInt32> or null.",
	LeasesEmpty:   "Leases is an empty list; it is null when there is no head.",
	LeaseZero:     "0 is not a lease id.",
	LeaseRepeated: func(id uint32) string { return fmt.Sprintf("Lease %d is named twice.", id) },
	LeasesNull: func(heads int) string {
		return fmt.Sprintf("Leases is null beside %d %s.", heads, plural(heads, "head", "heads"))
	},
	LeasesCount: func(ids, heads int) string {
		return fmt.Sprintf("Leases names %d %s for %d %s.", ids, plural(ids, "id", "ids"), heads, plural(heads, "head", "heads"))
	},
	NoHead:   "A Leased reply holds no head; a result without one is Completed.",
	Deadline: "The deadline must be an integer from 0 to 2147483647.",
	DeadlineExceeded: func(milliseconds uint32) string {
		return fmt.Sprintf("The deadline of %d ms passed.", milliseconds)
	},
	Cancelled: "The call was cancelled.",
	CallItems: func(items, needed int) string {
		return fmt.Sprintf("A call request has %d items; this one has %d.", needed, items)
	},
	NotAList: "The value of a call request or of a Leased reply is a list.",
	MapCounts: func(keys, values int) string {
		return fmt.Sprintf("The arguments map has %d %s and %d %s.", keys, plural(keys, "key", "keys"), values, plural(values, "value", "values"))
	},
	ArgumentRepeated: func(index int) string { return fmt.Sprintf("Argument %d is given twice.", index) },
	LeaseNotFound:    func(id uint32) string { return fmt.Sprintf("Lease %d is not held on this connection.", id) },
	LeaseRegion: func(id uint32, head *TensorHead, offset, size []int) string {
		return fmt.Sprintf("Lease %d is %s and %s.", id, head.DescribeWithValues(), DescribeMissingRegion(offset, size))
	},
}

func plural(n int, one, many string) string {
	if n == 1 {
		return one
	}
	return many
}

// contentLengthText is the byte length of the elements of a fixed descriptor, exact even where
// it does not fit an int.
func contentLengthText(t TensorType) string {
	total := big.NewInt(int64(t.ElementSize()))
	for _, size := range t.Sizes {
		total.Mul(total, big.NewInt(int64(size)))
	}
	return total.String()
}

// ---- reading -------------------------------------------------------------------------------

// CallForm is the form of the Arguments of a call request.
type CallForm uint8

const (
	// CallList is the positional List: item i is argument i.
	CallList CallForm = iota
	// CallIndexed is the TypedMap<UInt8, Dynamic> keyed by argument index.
	CallIndexed
)

// CallRequestRead is a call request as ParseCallValue reads it.
type CallRequestRead struct {
	// Target is the items before Arguments: ResourceId and Index, TypeId and Index, or Name.
	Target []any
	// Form is the form of Arguments.
	Form CallForm
	// Arguments are the arguments in the order of the bytes: a *LeaseRef where a head was, a
	// *LeasedRecord for a record argument that holds one, a TypedTuple with a *LeaseRef element
	// for a tuple that holds one.
	Arguments []any
	// Indexes is the argument index of each of Arguments in the indexed form; nil in the list
	// form, where it is the position.
	Indexes []int
	// Leases are the leased values in the order of their heads in the bytes; Leases[i].LeaseID
	// is the i-th id of the Leases item.
	Leases []*LeaseRef
	// Deadline is the milliseconds from the arrival of the request; nil for none
	// (docs/call-deadline.md).
	Deadline *uint32
	// WellKnown is the parser's note that it decoded a well-known record while it read the
	// request, so that an argument may hold a QuantizedTensor at any depth
	// (docs/tensor-quantized.md, "A record inside another value"; ValidateQuantizedReceived).
	WellKnown bool
}

// Positional is the arguments by position: Arguments in the list form, and in the indexed form
// a slice as long as the largest index plus one, nil where an argument is left out.
func (r *CallRequestRead) Positional() []any {
	if r.Form == CallList {
		return r.Arguments
	}
	length := 0
	for _, index := range r.Indexes {
		if index+1 > length {
			length = index + 1
		}
	}
	out := make([]any, length)
	for i, index := range r.Indexes {
		out[index] = r.Arguments[i]
	}
	return out
}

// LeasedReplyRead is a Leased reply as ParseLeasedReply reads it.
type LeasedReplyRead struct {
	// Value is the result: a *LeaseRef where a head was, a *LeasedRecord or a TypedTuple that
	// holds one.
	Value any
	// Leases are the leased values in the order of their heads in the bytes; at least one.
	Leases []*LeaseRef
	// WellKnown is the parser's note that it decoded a well-known record while it read the reply.
	WellKnown bool
}

// headReader is what a reader does with a head it finds where a head may be: member is the
// field of the record or the element of the tuple that holds it, NoPosition when the head is
// the item itself. What it returns stands in the decoded value where the head was.
type headReader func(head *TensorHead, member int) any

// headCounter pairs the heads of one message with its ids, in byte order.
type headCounter struct {
	ids          []uint32 // nil for Null
	senderParity uint32
	leases       []*LeaseRef
	count        int
}

func (h *headCounter) take(head *TensorHead, argument, member int) any {
	at := h.count
	h.count++
	if at >= len(h.ids) {
		return nil // the ids ran out: an error once every head is counted
	}
	id := h.ids[at]
	lease := &LeaseRef{LeaseID: id, Head: head, Argument: argument, Member: member, Returned: ParityOf(id) != h.senderParity}
	h.leases = append(h.leases, lease)
	return lease
}

// check applies the rules between the heads and the ids (docs/tensor-arguments.md, "Rules for
// positions 5-8").
func (h *headCounter) check() error {
	if h.ids == nil {
		if h.count > 0 {
			return &CallValueError{LeaseErrors.LeasesNull(h.count)}
		}
	} else if len(h.ids) != h.count {
		return &CallValueError{LeaseErrors.LeasesCount(len(h.ids), h.count)}
	}
	return nil
}

// listItems is the item TDUs of the list at offset, their values not read.
func (p *Parser) listItems(data []byte, offset int) ([]*ParsedTdu, error) {
	tdu, err := ParseTdu(data, offset, len(data), p.Limits)
	if err != nil {
		return nil, err
	}
	if !tdu.Valid() {
		return nil, parseErr("Incomplete value.")
	}
	if tdu.Class != TduDynamic || tdu.Identifier != IDList {
		return nil, &CallValueError{LeaseErrors.NotAList}
	}
	var items []*ParsedTdu
	for at, ends := tdu.PayloadOffset, tdu.PayloadOffset+tdu.PayloadLength; at < ends; {
		current, err := p.child(tdu.Data, at, ends)
		if err != nil {
			return nil, err
		}
		items = append(items, current)
		if err := ensureCollectionCount(len(items), p.Limits.MaximumCollectionItems); err != nil {
			return nil, err
		}
		at += current.TotalLength
	}
	return items, nil
}

func isUInt32List(tdu *ParsedTdu) bool {
	if tdu.Class != TduTyped || tdu.Identifier != IDTyped {
		return false
	}
	tru, ok := tdu.Metadata.(TruComposite)
	return ok && tru.Kind == TruTypedList && len(tru.SubTypes) == 1 &&
		tru.SubTypes[0].Identifier() == TruUInt32 && !tru.SubTypes[0].Nullable()
}

func isIndexedMap(tdu *ParsedTdu) bool {
	if tdu.Class != TduTyped || tdu.Identifier != IDTyped {
		return false
	}
	tru, ok := tdu.Metadata.(TruComposite)
	return ok && tru.Kind == TruTypedMap && len(tru.SubTypes) == 2 &&
		tru.SubTypes[0].Identifier() == TruUInt8 && tru.SubTypes[1].Identifier() == TruDynamic
}

// readLeasesItem is the ids of a Leases item, nil for Null, checked against every rule that
// needs no heads: its type, an empty list, the id 0, and an id of the sender's parity named
// twice.
func (p *Parser) readLeasesItem(item, previous *ParsedTdu, senderParity uint32) ([]uint32, error) {
	if item.Identifier == IDTypeContinuation && previous != nil {
		inherit(item, previous)
	}
	if item.Class == TduFixed && item.Identifier == IDNull {
		return nil, nil
	}
	if !isUInt32List(item) {
		return nil, &CallValueError{LeaseErrors.LeasesType}
	}
	value, err := p.decode(item, 1)
	if err != nil {
		return nil, err
	}
	ids, _ := value.([]uint32)
	if len(ids) == 0 {
		return nil, &CallValueError{LeaseErrors.LeasesEmpty}
	}
	own := map[uint32]bool{}
	for _, id := range ids {
		if id == 0 {
			return nil, &CallValueError{LeaseErrors.LeaseZero}
		}
		if ParityOf(id) != senderParity {
			continue // a return to owner may repeat
		}
		if own[id] {
			return nil, &CallValueError{LeaseErrors.LeaseRepeated(id)}
		}
		own[id] = true
	}
	return ids, nil
}

// leasedItem decodes one item where a leased value may be: an argument of a call, or the value
// of a Leased reply. The item may be a head; a Record or a Tuple may hold heads as fields or
// elements, one level down and no deeper. Anything else, and everything inside, is decoded as
// Decode decodes it, which never reads a head. A head is recognized only in its complete typed
// form, so current is looked at before a TypeContinuation takes the type of previous.
func (p *Parser) leasedItem(current, previous *ParsedTdu, depth int, onHead headReader) (any, error) {
	head, isHead, err := p.readHead(current, true)
	if err != nil {
		return nil, err
	}
	if isHead {
		return onHead(head, NoPosition), nil
	}
	if current.Identifier == IDTypeContinuation && previous != nil {
		inherit(current, previous)
	}
	if current.Class == TduTyped && current.Identifier == IDTyped {
		switch tru := current.Metadata.(type) {
		case TruTypeDef:
			// A well-known record is found without a registry (ByID answers it on a nil one), so
			// its fields are lease positions on every connection.
			if !tru.Remote {
				if def, ok := p.Types.ByID(tru.TypeID); ok && def.Kind == KindRecord {
					values, heads, err := p.recordValues(current, def, depth, onHead)
					if err != nil {
						return nil, err
					}
					if heads {
						return &LeasedRecord{Definition: def, Values: values}, nil
					}
					return p.BuildRecord(def, values)
				}
			}
		case TruComposite:
			if tru.Kind.IsTuple() {
				return p.typedTupleWith(current, tru.SubTypes, depth, onHead)
			}
		}
	}
	return p.decode(current, depth)
}

// leasedItems reads the items of a list, or of a typed array's block, each where a leased value
// may be; read is given each item's position.
func (p *Parser) leasedItems(data []byte, start, ends int, read func(current, previous *ParsedTdu, at int) (any, error)) ([]any, error) {
	values := []any{}
	var previous *ParsedTdu
	for at := start; at < ends; {
		current, err := p.child(data, at, ends)
		if err != nil {
			return nil, err
		}
		value, err := read(current, previous, len(values))
		if err != nil {
			return nil, err
		}
		values = append(values, value)
		if err := ensureCollectionCount(len(values), p.Limits.MaximumCollectionItems); err != nil {
			return nil, err
		}
		at += current.TotalLength
		previous = current
	}
	return values, nil
}

// MaximumCallDeadline is the largest Deadline of a call request, in milliseconds
// (docs/call-deadline.md, "Wire").
const MaximumCallDeadline = 1<<31 - 1

// readDeadline is the value of a Deadline item: nil for Null, and an integer of any width in
// range, never a float of its value.
func (p *Parser) readDeadline(item *ParsedTdu) (*uint32, error) {
	refused := &CallValueError{LeaseErrors.Deadline}
	switch item.Identifier {
	case IDNull:
		return nil, nil
	case IDUInt8, IDInt8, IDUInt16, IDInt16, IDUInt32, IDInt32, IDUInt64, IDInt64, IDUInt128, IDInt128:
	default:
		return nil, refused
	}
	value, err := p.decode(item, 1)
	if err != nil {
		return nil, err
	}
	// A negative Int128 has its sign in Hi.
	switch wide := value.(type) {
	case UInt128:
		if wide.Hi != 0 {
			return nil, refused
		}
		value = wide.Lo
	case Int128:
		if wide.Hi != 0 {
			return nil, refused
		}
		value = wide.Lo
	}
	milliseconds, ok := asUint(value)
	if !ok || milliseconds > MaximumCallDeadline {
		return nil, refused
	}
	deadline := uint32(milliseconds)
	return &deadline, nil
}

// readArguments reads Arguments: a positional List or a TypedMap<UInt8, Dynamic>, heads in
// positions 5 and 6.
func (p *Parser) readArguments(item *ParsedTdu, counter *headCounter, read *CallRequestRead) error {
	readItem := func(argument int) func(current, previous *ParsedTdu) (any, error) {
		return func(current, previous *ParsedTdu) (any, error) {
			return p.leasedItem(current, previous, 2, func(head *TensorHead, member int) any {
				return counter.take(head, argument, member)
			})
		}
	}

	if item.Class == TduDynamic && item.Identifier == IDList {
		values, err := p.leasedItems(item.Data, item.PayloadOffset, item.PayloadOffset+item.PayloadLength,
			func(current, previous *ParsedTdu, at int) (any, error) { return readItem(at)(current, previous) })
		if err != nil {
			return err
		}
		read.Form, read.Arguments = CallList, values
		return nil
	}

	if !isIndexedMap(item) {
		return &CallValueError{LeaseErrors.Arguments}
	}
	tru := item.Metadata.(TruComposite)
	ends := item.PayloadOffset + item.PayloadLength
	keysTdu, err := p.child(item.Data, item.PayloadOffset, ends)
	if err != nil {
		return err
	}
	valuesTdu, err := p.child(item.Data, keysTdu.PayloadOffset+keysTdu.PayloadLength, ends)
	if err != nil {
		return err
	}
	keyValues, err := p.typedArray(keysTdu, tru.SubTypes[0], 2)
	if err != nil {
		return err
	}
	keys := make([]int, keyValues.Len())
	seen := map[int]bool{}
	for i := range keys {
		key, ok := asUint(keyValues.Index(i).Interface())
		if !ok || key > 0xFF {
			return parseErr("An argument index is a UInt8.")
		}
		keys[i] = int(key)
		if seen[keys[i]] {
			return &CallValueError{LeaseErrors.ArgumentRepeated(keys[i])}
		}
		seen[keys[i]] = true
	}
	values, err := p.leasedItems(valuesTdu.Data, valuesTdu.PayloadOffset, valuesTdu.PayloadOffset+valuesTdu.PayloadLength,
		func(current, previous *ParsedTdu, at int) (any, error) {
			// A value without its key: the counts disagree.
			if at >= len(keys) {
				return nil, &CallValueError{LeaseErrors.MapCounts(len(keys), at+1)}
			}
			return readItem(keys[at])(current, previous)
		})
	if err != nil {
		return err
	}
	if len(values) != len(keys) {
		return &CallValueError{LeaseErrors.MapCounts(len(keys), len(values))}
	}
	if err := ensureCollectionCount(len(keys), p.Limits.MaximumCollectionItems); err != nil {
		return err
	}
	read.Form, read.Arguments, read.Indexes = CallIndexed, values, keys
	return nil
}

// ParseCallValue reads the value of a call request (docs/tensor-arguments.md, "Call requests"):
// the list [target..., Arguments, Leases] at offset, then optionally Deadline
// (docs/call-deadline.md, "Wire"), items after it ignored. Arguments is the
// positional List or the TypedMap<UInt8, Dynamic>; each argument may be a head, and so may each
// field of a Record or element of a Tuple that is an argument, nothing deeper. Every head
// becomes a *LeaseRef with the id Leases names for it in byte order.
//
// targetCount is the number of items before Arguments (packet.CallTargetCount); senderParity
// the parity of the ids the sender of the request allocates (LeaseParity). A rule of the value
// or of Leases that is broken is a *CallValueError; an item that cannot be decoded (a head where
// none may be among them) is the parser's error. Both are parse errors (ErrParse); an inline
// value above this side's limits is a limit error (ErrLimit).
func (p *Parser) ParseCallValue(data []byte, offset, targetCount int, senderParity uint32) (*CallRequestRead, error) {
	return p.ParseCallRequest(data, offset, targetCount, senderParity, nil)
}

// ParseCallRequest is ParseCallValue that calls onDeadline, unless it is nil, with the Deadline of
// a request that has one, before the arguments are read: reading them may take long, and that time
// counts (docs/call-deadline.md, "Node").
func (p *Parser) ParseCallRequest(data []byte, offset, targetCount int, senderParity uint32, onDeadline func(milliseconds uint32)) (*CallRequestRead, error) {
	decodedBefore := WellKnownRecordsDecoded()
	items, err := p.listItems(data, offset)
	if err != nil {
		return nil, err
	}
	if len(items) < targetCount+2 {
		return nil, &CallValueError{LeaseErrors.CallItems(len(items), targetCount+2)}
	}

	// The ids first: they are paired with the heads as the heads are read.
	ids, err := p.readLeasesItem(items[targetCount+1], items[targetCount], senderParity)
	if err != nil {
		return nil, err
	}
	counter := &headCounter{ids: ids, senderParity: senderParity}

	read := &CallRequestRead{Target: make([]any, 0, targetCount)}
	if len(items) > targetCount+2 {
		if read.Deadline, err = p.readDeadline(items[targetCount+2]); err != nil {
			return nil, err
		}
		if read.Deadline != nil && onDeadline != nil {
			onDeadline(*read.Deadline)
		}
	}
	for i := 0; i < targetCount; i++ {
		current := items[i]
		if current.Identifier == IDTypeContinuation && i > 0 {
			inherit(current, items[i-1])
		}
		value, err := p.decode(current, 1)
		if err != nil {
			return nil, err
		}
		read.Target = append(read.Target, value)
	}

	if err := p.readArguments(items[targetCount], counter, read); err != nil {
		return nil, err
	}
	if err := counter.check(); err != nil {
		return nil, err
	}
	read.Leases = counter.leases
	read.WellKnown = WellKnownRecordsDecoded() != decodedBefore
	return read, nil
}

// ParseLeasedReply reads the value of a Leased reply (docs/tensor-arguments.md, "Reply: Leased"):
// the list [Value, Leases] at offset, items after Leases ignored. The value may be a head, or a
// Record or Tuple with heads as fields or elements; it has at least one. senderParity is the
// parity of the ids the node that replied allocates. Errors are as for ParseCallValue.
func (p *Parser) ParseLeasedReply(data []byte, offset int, senderParity uint32) (*LeasedReplyRead, error) {
	decodedBefore := WellKnownRecordsDecoded()
	items, err := p.listItems(data, offset)
	if err != nil {
		return nil, err
	}
	if len(items) < 2 {
		return nil, &CallValueError{LeaseErrors.CallItems(len(items), 2)}
	}
	ids, err := p.readLeasesItem(items[1], items[0], senderParity)
	if err != nil {
		return nil, err
	}
	counter := &headCounter{ids: ids, senderParity: senderParity}
	value, err := p.leasedItem(items[0], nil, 1, func(head *TensorHead, member int) any {
		return counter.take(head, NoPosition, member)
	})
	if err != nil {
		return nil, err
	}
	if counter.count == 0 {
		return nil, &CallValueError{LeaseErrors.NoHead}
	}
	if err := counter.check(); err != nil {
		return nil, err
	}
	return &LeasedReplyRead{Value: value, Leases: counter.leases, WellKnown: WellKnownRecordsDecoded() != decodedBefore}, nil
}

// ---- composing ----------------------------------------------------------------------------

const misplacedLease = "A leased tensor is an argument, the value of a Leased reply, or a field or element of a record or tuple that is one; it cannot be inside anything else."

// leaseScope is the state of a composer while it writes the values where a leased value may
// be: base is their depth, ids the lease ids of the heads written so far in byte order, and
// inner the heads written one level down in the value at base being composed.
type leaseScope struct {
	base  int
	ids   []uint32
	inner int
}

func composeHead(c *Composer, head *TensorHead) *ctdu {
	// A ragged head: its ragged descriptor and its offsets (docs/tensor-ragged.md, "Heads").
	if head.Ragged != nil {
		t := c.make(IDTyped, offsetBytesOf(head.Ragged.Offsets), head.Ragged.Descriptor)
		t.head = true
		return t
	}
	// The descriptor of the tensor and no elements.
	t := c.make(IDTyped, nil, head.Type())
	t.head = true
	return t
}

// leased composes a value inside a lease scope: a *LeaseRef at the scope's depth, or one level
// down in a record or tuple, is written as its head; anywhere else it is refused, and so is a
// *TensorHead that no lease serves.
func (c *Composer) leased(value any, depth int) *ctdu {
	s := c.leases
	if ref, ok := value.(*LeaseRef); ok && ref != nil {
		switch depth - s.base {
		case 0:
		case 1:
			// One level down: the value around it has to be a record or a tuple, checked when
			// it ends.
			s.inner++
		default:
			panic(composeError{errors.New(misplacedLease)})
		}
		if ref.LeaseID == 0 || ref.Head == nil {
			fail("a leased tensor needs a non-zero lease id and a head")
		}
		s.ids = append(s.ids, ref.LeaseID)
		return composeHead(c, ref.Head)
	}
	if head, ok := value.(*TensorHead); ok && head != nil {
		panic(composeError{errors.New("A tensor head that no lease serves is neither an argument nor a returned value.")})
	}
	if depth != s.base {
		return c.value(value, depth)
	}
	outer := s.inner
	s.inner = 0
	t := c.value(value, depth)
	heads := s.inner
	s.inner = outer
	if heads > 0 && !holdsMembers(t) {
		panic(composeError{errors.New(misplacedLease)})
	}
	return t
}

// holdsMembers is true for a record or a tuple: what may hold a head one level down.
func holdsMembers(t *ctdu) bool {
	if t.identifier != IDTyped {
		return false
	}
	switch tru := t.metadata.(type) {
	case TruTypeDef:
		return true
	case TruComposite:
		return tru.Kind.IsTuple()
	}
	return false
}

func checkComposedIDs(leases []uint32, senderParity uint32) {
	own := map[uint32]bool{}
	for _, id := range leases {
		if ParityOf(id) != senderParity {
			continue
		}
		if own[id] {
			panic(composeError{fmt.Errorf("%s", LeaseErrors.LeaseRepeated(id))})
		}
		own[id] = true
	}
}

// leasesItem is Leases: Null without heads, never an empty list.
func (c *Composer) leasesItem(leases []uint32) *ctdu {
	if len(leases) == 0 {
		return fixed(IDNull, nil)
	}
	return c.tdu(append([]uint32{}, leases...), 1)
}

// arguments is the Arguments of a call, composed in the lease scope.
func (c *Composer) arguments(args any) *ctdu {
	base := c.leases.base
	switch v := args.(type) {
	case nil:
		return c.make(IDList, nil, nil)
	case []any:
		items := make([]*ctdu, len(v))
		for i, arg := range v {
			items[i] = c.tdu(arg, base)
		}
		return c.make(IDList, joinItems(items, nil), nil)
	case map[uint8]any:
		// TypedMap<UInt8, Dynamic>, the arguments in the order of their indexes, the values
		// being where a head may be.
		indexes := make([]int, 0, len(v))
		for index := range v {
			indexes = append(indexes, int(index))
		}
		sort.Ints(indexes)
		keys := make([]*ctdu, len(indexes))
		values := make([]*ctdu, len(indexes))
		for i, index := range indexes {
			keys[i] = fixed(IDUInt8, []byte{byte(index)})
			values[i] = c.tdu(v[uint8(index)], base)
		}
		payload := ComposeTdu(IDTypeOfTarget, joinItems(keys, T.U8))
		payload = append(payload, ComposeTdu(IDTypeOfTarget, joinItems(values, T.Dynamic))...)
		return c.make(IDTyped, payload, T.Map(T.U8, T.Dynamic))
	}
	fail("the arguments of a call are a []any, or a map[uint8]any of argument index to value; got %s", reflect.TypeOf(args))
	return nil
}

// ComposeCallRequest composes the value of a call request (docs/tensor-arguments.md, "Call
// requests"): [target..., Arguments, Leases]. args is a []any (the positional List) or a
// map[uint8]any of argument index to value (the indexed TypedMap<UInt8, Dynamic>, its entries in
// the order of their indexes). An argument may be a *LeaseRef, and so may a field of a record
// (a *LeasedRecord, or a registered record whose field holds one) or an element of a TypedTuple
// that is an argument; it is written as its head, in the complete typed form, and its id goes
// into Leases in byte order. Leases is Null when there is no head. senderParity is the parity
// of the composing side: an id of it named twice is refused.
//
// It returns the value and the lease ids of its heads in byte order (none without heads).
func (c *Composer) ComposeCallRequest(target []any, args any, senderParity uint32) (value []byte, leases []uint32, err error) {
	return c.ComposeCallRequestWithin(target, args, senderParity, nil)
}

// ComposeCallRequestWithin is ComposeCallRequest of a call with a deadline, the milliseconds left,
// as the last item (docs/call-deadline.md, "Wire"); nil leaves it out.
func (c *Composer) ComposeCallRequestWithin(target []any, args any, senderParity uint32, deadline *uint32) (value []byte, leases []uint32, err error) {
	if deadline != nil && *deadline > MaximumCallDeadline {
		return nil, nil, &CallValueError{LeaseErrors.Deadline}
	}
	defer recoverCompose(&err)
	items := make([]*ctdu, 0, len(target)+3)
	for _, item := range target {
		items = append(items, c.tdu(item, 1))
	}
	scoped := *c
	scoped.leases = &leaseScope{base: 2}
	items = append(items, scoped.arguments(args))
	leases = scoped.leases.ids
	checkComposedIDs(leases, senderParity)
	items = append(items, c.leasesItem(leases))
	if deadline != nil {
		items = append(items, c.tdu(*deadline, 1))
	}
	return c.make(IDList, joinItems(items, nil), nil).composed, leases, nil
}

// ComposeLeasedReply composes the value of a Leased reply (docs/tensor-arguments.md, "Reply:
// Leased"): [Value, Leases]. The result may be a *LeaseRef, or a record or TypedTuple with
// *LeaseRef fields or elements, and holds at least one; a result without one is sent as
// Completed.
func (c *Composer) ComposeLeasedReply(result any, senderParity uint32) (value []byte, leases []uint32, err error) {
	defer recoverCompose(&err)
	scoped := *c
	scoped.leases = &leaseScope{base: 1}
	t := scoped.tdu(result, 1)
	leases = scoped.leases.ids
	if len(leases) == 0 {
		return nil, nil, fmt.Errorf("%s", LeaseErrors.NoHead)
	}
	checkComposedIDs(leases, senderParity)
	return c.make(IDList, joinItems([]*ctdu{t, c.leasesItem(leases)}, nil), nil).composed, leases, nil
}

func recoverCompose(err *error) {
	if r := recover(); r != nil {
		if e, ok := r.(composeError); ok {
			*err = e.error
			return
		}
		panic(r)
	}
}

// ---- which tensors are leased --------------------------------------------------------------

// LeaseChoiceLimits are what a sender decides with (docs/tensor-arguments.md, "Sender: head or
// inline"). A limit of 0 is no limit.
type LeaseChoiceLimits struct {
	// MaximumAllocationSize is the peer's.
	MaximumAllocationSize int64
	// MaximumPacketSize is the peer's.
	MaximumPacketSize int64
	// InlineTensorLimit is the sender's; 0 is unset.
	InlineTensorLimit int64
	// AlreadyInline is the bytes of tensor elements the message holds inline besides these.
	AlreadyInline int64
}

// ChooseLeases says which of a message's tensors are leased (docs/tensor-arguments.md, "Sender:
// head or inline", rules 1 to 3): one above the peer's allocation limit or above the inline
// limit; then, while the tensors left inline pass half of the peer's packet limit, the largest,
// the earlier first among equals. A tensor without elements (0 bytes) is never leased.
// byteLengths are the bytes of the elements of each tensor, in byte order.
func ChooseLeases(byteLengths []int64, limits LeaseChoiceLimits) []bool {
	return PlanLeases(byteLengths, nil, limits).Leased
}

// LeasePlan is what PlanLeases decides: which items are leased, and whether sender rule 6
// refuses the message.
type LeasePlan struct {
	Leased  []bool
	Refused bool
}

// PlanLeases is ChooseLeases with ragged values (docs/tensor-ragged.md, "Leases"). An item is a
// tensor (offsetBytes 0) or a ragged value: byteLengths its element bytes, what a lease moves,
// and offsetBytes the bytes of its offsets, which stay inline when it is leased. Rules 1 to 3,
// and the largest-first order of rule 2, use the content length, the sum of the two; an item
// without elements is passed over by them and its offsets count as inline.
//
// Rule 6 refuses the message when one item's offsets are above the smaller of the peer's
// MaximumAllocationSize and half its MaximumPacketSize, or when rule 2 has leased every item with
// elements and the offsets left inline still pass half the packet limit. AlreadyInline takes
// part in rule 2 and not in rule 6, which counts the offsets alone. offsetBytes is nil when every
// item is a tensor.
func PlanLeases(byteLengths, offsetBytes []int64, limits LeaseChoiceLimits) LeasePlan {
	allocation, packet, inlineLimit := limits.MaximumAllocationSize, limits.MaximumPacketSize, limits.InlineTensorLimit
	half := packet / 2
	leased := make([]bool, len(byteLengths))
	offsetsOf := func(index int) int64 {
		if index < len(offsetBytes) {
			return offsetBytes[index]
		}
		return 0
	}

	// Rule 6, its first half: offsets that no packet carries.
	offsetsTotal := int64(0)
	for index := range byteLengths {
		offsets := offsetsOf(index)
		offsetsTotal += offsets
		if (allocation > 0 && offsets > allocation) || (packet > 0 && offsets > half) {
			return LeasePlan{Leased: leased, Refused: true}
		}
	}

	type inlineItem struct {
		index int
		bytes int64
	}
	var inline []inlineItem
	total := limits.AlreadyInline
	for index, elements := range byteLengths {
		offsets := offsetsOf(index)
		if elements <= 0 {
			total += offsets
			continue
		}
		bytes := elements + offsets
		if (allocation > 0 && bytes > allocation) || (inlineLimit > 0 && bytes > inlineLimit) {
			leased[index] = true
			total += offsets
			continue
		}
		inline = append(inline, inlineItem{index, bytes})
		total += bytes
	}
	if packet <= 0 || total <= half {
		return LeasePlan{Leased: leased}
	}
	// Largest first; among equals the earlier, as a stable sort leaves them.
	sort.SliceStable(inline, func(a, b int) bool { return inline[a].bytes > inline[b].bytes })
	for _, item := range inline {
		leased[item.index] = true
		total -= item.bytes - offsetsOf(item.index)
		if total <= half {
			return LeasePlan{Leased: leased}
		}
	}
	// Rule 6, its second half: everything with elements is leased and the offsets still pass half.
	return LeasePlan{Leased: leased, Refused: offsetsTotal > half}
}

// ---- chunks -------------------------------------------------------------------------------

// ChunkLimits are what bounds the size of a chunk on a connection (docs/tensor-large.md,
// "Chunks"; docs/tensor-arguments.md, "Holder: loading a lease"). A limit of 0 is no limit.
type ChunkLimits struct {
	// ChunkSize is the target size of a chunk, the connection's TensorChunkSize.
	ChunkSize int64
	// The MaximumAllocationSize of this side and of the peer.
	LocalAllocation, RemoteAllocation int
	// The MaximumPacketSize of this side and of the peer.
	LocalPacket, RemotePacket int
	// Encrypted is whether the session is encrypted: only then do the record limits bound a
	// chunk.
	Encrypted bool
	// The MaximumEncryptedRecordSize of this side and of the peer.
	LocalEncryptedRecord, RemoteEncryptedRecord int
}

// ChunkBytes is the size of a chunk on a connection with these limits: the target size, and
// never more than either side's allocation limit, half of either side's packet limit or, on an
// encrypted session, half of either side's encrypted record limit, since a packet above the
// record limit fails after it is composed. At least one byte. The same bound serves property
// loads and lease loads.
func ChunkBytes(l ChunkLimits) int64 {
	bytes := l.ChunkSize
	if bytes < 1 {
		bytes = 1
	}
	bound := func(limit, divisor int) {
		if limit > 0 && int64(limit/divisor) < bytes {
			bytes = int64(limit / divisor)
		}
	}
	bound(l.LocalAllocation, 1)
	bound(l.LocalPacket, 2)
	bound(l.RemoteAllocation, 1)
	bound(l.RemotePacket, 2)
	if l.Encrypted {
		bound(l.LocalEncryptedRecord, 2)
		bound(l.RemoteEncryptedRecord, 2)
	}
	if bytes < 1 {
		bytes = 1
	}
	return bytes
}

// ---- region reads: GetPropertyRegion and GetLeaseRegion -------------------------------------

// RegionIndexes is an offset or a size as it is sent: a TypedList<UInt32>, one entry per
// dimension. GetPropertyRegion and GetLeaseRegion end in the same two (docs/tensor-arguments.md,
// "Room for F, Q2 and I"); written as neighbours, the second is a continuation of the first.
func RegionIndexes(values []int) []uint32 {
	out := make([]uint32, len(values))
	for i, v := range values {
		out[i] = uint32(v)
	}
	return out
}

// ReadRegionIndexes reads an offset or a size: a list of integers 0 to 2^31-1. It is false for
// anything else.
func ReadRegionIndexes(value any) ([]int, bool) {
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
		item := rv.Index(i).Interface()
		if _, isBool := item.(bool); isBool {
			return nil, false
		}
		n, ok := ToInt64(item)
		if !ok || n < 0 || n > 0x7FFFFFFF {
			return nil, false
		}
		out[i] = int(n)
	}
	return out, true
}

// LeaseRegionRequest is the value of GetLeaseRegion (docs/tensor-arguments.md, "Request:
// GetLeaseRegion").
type LeaseRegionRequest struct {
	LeaseID uint32
	Offset  []int
	Size    []int
}

// ComposeLeaseRegionRequest composes the value of GetLeaseRegion: [LeaseId, Offset, Size],
// LeaseId unsigned in the fewest bytes.
func ComposeLeaseRegionRequest(leaseID uint32, offset, size []int) ([]byte, error) {
	return Compose([]any{leaseID, RegionIndexes(offset), RegionIndexes(size)})
}

// ParseLeaseRegionRequest reads the value of GetLeaseRegion at offset. The id is not checked
// against anything here: an id the receiver holds no lease under, 0 included, is answered
// LeaseNotFound by the connection. An item that is missing or not of its type is a
// *CallValueError (a ParseError).
func (p *Parser) ParseLeaseRegionRequest(data []byte, offset int) (LeaseRegionRequest, error) {
	value, _, err := p.ParseAt(data, offset)
	if err != nil {
		return LeaseRegionRequest{}, err
	}
	items, ok := value.([]any)
	if !ok || len(items) < 3 {
		return LeaseRegionRequest{}, callValueErr("GetLeaseRegion has three items: LeaseId, Offset and Size.")
	}
	id, ok := ToInt64(items[0])
	if _, isBool := items[0].(bool); isBool || !ok || id < 0 || id > 0xFFFFFFFF {
		return LeaseRegionRequest{}, callValueErr("The LeaseId of GetLeaseRegion is an unsigned integer.")
	}
	at, okOffset := ReadRegionIndexes(items[1])
	size, okSize := ReadRegionIndexes(items[2])
	if !okOffset || !okSize {
		return LeaseRegionRequest{}, callValueErr("The Offset and Size of GetLeaseRegion are lists of indexes.")
	}
	return LeaseRegionRequest{LeaseID: uint32(id), Offset: at, Size: size}, nil
}

// ComposeRegionReply composes the reply of a region read, GetPropertyRegion or GetLeaseRegion:
// [Age, Value], Age 0 for a lease, which has one revision.
func ComposeRegionReply(age uint64, region AnyTensor) ([]byte, error) {
	return Compose([]any{age, region})
}

// ReadRegionReply reads the decoded reply of a region read. A head as the Value never gets
// here: the general parser refuses it (docs/tensor-arguments.md, "Room for F, Q2 and I").
func ReadRegionReply(value any) (uint64, AnyTensor, error) {
	items, ok := value.([]any)
	if !ok || len(items) < 2 {
		return 0, nil, callValueErr("The reply to a region read carried no tensor.")
	}
	// A ragged value decodes and is refused before the region is looked at
	// (docs/tensor-ragged.md, "Heads").
	if ragged := AsRagged(items[1]); ragged != nil {
		return 0, nil, RaggedRegionValueError(ragged)
	}
	region, ok := items[1].(AnyTensor)
	if !ok || region == nil || region.isNil() {
		return 0, nil, callValueErr("The reply to a region read carried no tensor.")
	}
	age, ok := asUint(items[0])
	if !ok {
		if signed, isInt := asInt(items[0]); isInt && signed >= 0 {
			age, ok = uint64(signed), true
		}
	}
	if !ok {
		return 0, nil, callValueErr("The age of a region read is an unsigned integer.")
	}
	return age, region, nil
}

// ---- LeaseEnded -----------------------------------------------------------------------------

// LeaseEndedValue is the value of LeaseEnded (docs/tensor-arguments.md, "Notification:
// LeaseEnded").
type LeaseEndedValue struct {
	// Leases are the ids that end.
	Leases []uint32
	// Code is the exception code, kept as its number when this library does not know it; nil
	// for a release or a give-up.
	Code *uint16
}

// ComposeLeaseEnded composes the value of LeaseEnded: [Leases, Code], Code unsigned in the
// fewest bytes or Null.
func ComposeLeaseEnded(leases []uint32, code *uint16) ([]byte, error) {
	var c any
	if code != nil {
		c = *code
	}
	return Compose([]any{append([]uint32{}, leases...), c})
}

// ParseLeaseEnded reads the value of LeaseEnded at offset. An id the receiver does not know is
// the connection's to ignore; a code it does not know is kept as its number. An item that is
// missing or not of its type is a *CallValueError (the notification is dropped).
func (p *Parser) ParseLeaseEnded(data []byte, offset int) (LeaseEndedValue, error) {
	tdu, err := ParseTdu(data, offset, len(data), p.Limits)
	if err != nil {
		return LeaseEndedValue{}, err
	}
	if !tdu.Valid() {
		return LeaseEndedValue{}, parseErr("Incomplete value.")
	}
	if tdu.Class != TduDynamic || tdu.Identifier != IDList {
		return LeaseEndedValue{}, callValueErr("LeaseEnded is a list: Leases and Code.")
	}
	ends := tdu.PayloadOffset + tdu.PayloadLength
	first, err := p.child(tdu.Data, tdu.PayloadOffset, ends)
	if err != nil {
		return LeaseEndedValue{}, err
	}
	if !isUInt32List(first) {
		return LeaseEndedValue{}, callValueErr("The Leases of LeaseEnded is a TypedList<UInt32>.")
	}
	ids, err := p.decode(first, 1)
	if err != nil {
		return LeaseEndedValue{}, err
	}
	out := LeaseEndedValue{Leases: ids.([]uint32)}
	at := tdu.PayloadOffset + first.TotalLength
	if at >= ends {
		return LeaseEndedValue{}, callValueErr("LeaseEnded has two items: Leases and Code.")
	}
	second, err := p.child(tdu.Data, at, ends)
	if err != nil {
		return LeaseEndedValue{}, err
	}
	value, err := p.decode(second, 1)
	if err != nil {
		return LeaseEndedValue{}, err
	}
	if value == nil {
		return out, nil
	}
	code, ok := ToInt64(value)
	if _, isBool := value.(bool); isBool || !ok || code < 0 || code > 0xFFFF {
		return LeaseEndedValue{}, callValueErr("The Code of LeaseEnded is a UInt16 or null.")
	}
	c := uint16(code)
	out.Code = &c
	return out, nil
}
