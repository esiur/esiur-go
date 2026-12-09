package data

import (
	"errors"
	"fmt"
	"math"
)

// TensorHead is a tensor without its elements: the element type and the shape. A node sends it
// in place of a tensor that does not fit the limits of its peer, and the peer reads the elements
// it wants with GetPropertyRegion. On the wire it is a tensor whose content is empty although
// its shape is not, and it is valid only as the state of a property: a property value of an
// attach reply and the value of a PropertyModified or a PropertyRegionModified. Anywhere else
// the same bytes are the parse error of a tensor whose content disagrees with its shape.
type TensorHead struct {
	// Element is the element type of the tensor.
	Element TruIdentifier
	// Shape is the size of each dimension.
	Shape []int
	// Ragged, for the head of a ragged value, is its descriptor and its offsets; Element and
	// Shape are then those of its values tensor, which a load reads (docs/tensor-ragged.md,
	// "Heads"). nil for the head of a tensor.
	Ragged *RaggedHead
}

// NewTensorHead builds the head of a tensor of element with the given shape. A tensor without
// elements has no head.
func NewTensorHead(element TruIdentifier, shape ...int) (*TensorHead, error) {
	if TensorElementSize(element) == 0 {
		return nil, fmt.Errorf("%s is not a tensor element type.", element)
	}
	if len(shape) > MaximumTensorRank {
		return nil, fmt.Errorf("A tensor has at most %d dimensions.", MaximumTensorRank)
	}
	length := int64(1)
	for _, size := range shape {
		if size < 0 {
			return nil, errors.New("A size cannot be negative.")
		}
		if size != 0 && length > math.MaxInt64/int64(size) {
			return nil, errTensorHeadTooLarge
		}
		length *= int64(size)
	}
	// The byte length has to be a number too.
	if length > math.MaxInt64/int64(TensorElementSize(element)) {
		return nil, errTensorHeadTooLarge
	}
	if length == 0 {
		return nil, errors.New("A tensor without elements has no head.")
	}
	return &TensorHead{Element: element, Shape: append([]int{}, shape...)}, nil
}

var errTensorHeadTooLarge = errors.New("The tensor is larger than this library can address.")

// HeadOf is the head of a tensor; nil for no tensor and for a tensor without elements, which
// has no head.
func HeadOf(t AnyTensor) *TensorHead {
	if t == nil || t.isNil() {
		return nil
	}
	descriptor := t.Type()
	head, err := NewTensorHead(descriptor.Element, descriptor.Sizes...)
	if err != nil {
		return nil
	}
	return head
}

// Rank is the number of dimensions.
func (h *TensorHead) Rank() int { return len(h.Shape) }

// Len is the number of elements.
func (h *TensorHead) Len() int64 {
	length := int64(1)
	for _, size := range h.Shape {
		length *= int64(size)
	}
	return length
}

// ByteLength is the number of bytes of the elements.
func (h *TensorHead) ByteLength() int64 { return h.Len() * int64(TensorElementSize(h.Element)) }

// Type is the descriptor of the tensor: its element type and its shape, every size fixed.
func (h *TensorHead) Type() TensorType { return TensorType{Element: h.Element, Sizes: h.Shape} }

// String is the descriptor as every Esiur library writes it: Tensor<Float32>[2,3], or for the
// head of a ragged value its ragged descriptor, Ragged<Float32>[2,~,1024].
func (h *TensorHead) String() string {
	if h.Ragged != nil {
		return h.Ragged.Descriptor.String()
	}
	return h.Type().String()
}

// DescribeWithValues names the head as a region message does: the descriptor of a tensor, and
// for a ragged value "Ragged<Float32>[2,~,1024] with values Tensor<Float32>[4000,1024]".
func (h *TensorHead) DescribeWithValues() string {
	if h.Ragged != nil {
		return h.Ragged.Descriptor.String() + " with values " + h.Type().String()
	}
	return h.Type().String()
}

// ContentLength is the content length of the head's TDU: 0 for a tensor head, the bytes of the
// offsets for a ragged one.
func (h *TensorHead) ContentLength() int {
	if h.Ragged != nil {
		return h.Ragged.ContentLength()
	}
	return 0
}

// ReadTensorHead reads a head from a parsed TDU: a tensor with every size fixed and at least one
// element, and no content; and, where allowRagged, a ragged value whose content is its offsets
// alone, with at least one element. It reports false for every other TDU. The caller decides
// whether the position allows a head; allowRagged is false for the Value of a region
// notification and the reply to a region read (docs/tensor-ragged.md, "Implementation notes").
func ReadTensorHead(tdu *ParsedTdu, allowRagged bool) (*TensorHead, bool, error) {
	if tdu == nil || tdu.Identifier != IDTyped {
		return nil, false, nil
	}
	if ragged, ok := tdu.Metadata.(RaggedType); ok {
		if !allowRagged {
			return nil, false, nil
		}
		return readRaggedHead(tdu, ragged)
	}
	if tdu.PayloadLength != 0 {
		return nil, false, nil
	}
	descriptor, ok := tdu.Metadata.(TensorType)
	if !ok || !descriptor.IsFixed() {
		return nil, false, nil
	}
	for _, size := range descriptor.Sizes {
		if size == 0 {
			return nil, false, nil // a tensor without elements, which is its own value
		}
	}
	head, err := NewTensorHead(descriptor.Element, descriptor.Sizes...)
	if err != nil {
		return nil, false, limitErr("%s is larger than this library can address.", descriptor)
	}
	return head, true, nil
}

// DescribeHeadMismatch says why a declared type does not accept the tensor a head stands for, as
// DescribeTensorMismatch does for a tensor. It is empty when the head is accepted and when the
// declaration is not a tensor.
func DescribeHeadMismatch(declared Tru, head *TensorHead) string {
	if head == nil {
		return ""
	}
	var name string
	switch d := declared.(type) {
	case TensorType:
		if head.Ragged == nil && d.Accepts(head.Type()) {
			return ""
		}
		d.IsNullable = false
		name = d.String()
	case RaggedType:
		if head.Ragged != nil && d.Accepts(head.Ragged.Descriptor) {
			return ""
		}
		d.IsNullable = false
		name = d.String()
	default:
		return ""
	}
	return "is declared " + name + " and cannot hold " + head.String() + "."
}

// TensorByteLength is the number of bytes of the elements of a tensor; 0 for no tensor.
func TensorByteLength(t AnyTensor) int64 {
	if t == nil || t.isNil() {
		return 0
	}
	return int64(t.Len()) * int64(TensorElementSize(t.Type().Element))
}

// NewZeroTensor is a tensor of element and shape whose elements are all zero: the *Tensor[E] of
// the element type.
func NewZeroTensor(element TruIdentifier, shape []int) (AnyTensor, error) {
	descriptor, err := NewTensorType(TruPrimitive{Kind: element}, shape...)
	if err != nil {
		return nil, err
	}
	bytes, ok := descriptor.ContentLength()
	if !ok {
		return nil, fmt.Errorf("A tensor of shape %s is too large.", extents(shape))
	}
	count := bytes / descriptor.ElementSize()
	sizes := append([]int{}, shape...)
	switch element {
	case TruBool:
		return &Tensor[bool]{sizes, make([]bool, count)}, nil
	case TruUInt8:
		return &Tensor[uint8]{sizes, make([]uint8, count)}, nil
	case TruInt8:
		return &Tensor[int8]{sizes, make([]int8, count)}, nil
	case TruUInt16:
		return &Tensor[uint16]{sizes, make([]uint16, count)}, nil
	case TruInt16:
		return &Tensor[int16]{sizes, make([]int16, count)}, nil
	case TruFloat16:
		return &Tensor[Float16]{sizes, make([]Float16, count)}, nil
	case TruBFloat16:
		return &Tensor[BFloat16]{sizes, make([]BFloat16, count)}, nil
	case TruFloat8E4M3:
		return &Tensor[Float8E4M3]{sizes, make([]Float8E4M3, count)}, nil
	case TruFloat8E5M2:
		return &Tensor[Float8E5M2]{sizes, make([]Float8E5M2, count)}, nil
	case TruUInt32:
		return &Tensor[uint32]{sizes, make([]uint32, count)}, nil
	case TruInt32:
		return &Tensor[int32]{sizes, make([]int32, count)}, nil
	case TruUInt64:
		return &Tensor[uint64]{sizes, make([]uint64, count)}, nil
	case TruInt64:
		return &Tensor[int64]{sizes, make([]int64, count)}, nil
	case TruFloat32:
		return &Tensor[float32]{sizes, make([]float32, count)}, nil
	}
	return &Tensor[float64]{sizes, make([]float64, count)}, nil
}

// ---- reading a head where one is valid --------------------------------------------------------

// ParseStateAt decodes the value at offset in a position where a tensor head is valid, the state
// of a property: a head is returned as a *TensorHead and everything else as ParseAt returns it.
func (p *Parser) ParseStateAt(data []byte, offset int) (any, int, error) {
	tdu, err := ParseTdu(data, offset, len(data), p.Limits)
	if err != nil {
		return nil, 0, err
	}
	if !tdu.Valid() {
		return nil, 0, parseErr("Incomplete value.")
	}
	v, err := p.decodeState(&tdu, 0)
	if err != nil {
		return nil, 0, err
	}
	return v, tdu.TotalLength, nil
}

func (p *Parser) decodeState(tdu *ParsedTdu, depth int) (any, error) {
	return p.decodeHeadOr(tdu, depth, true)
}

// readHead is ReadTensorHead with this parser's allocation limit on the offsets a ragged head
// carries: the content length is checked before an offset is read or copied
// (docs/tensor-ragged.md, "Heads"), head or not.
func (p *Parser) readHead(tdu *ParsedTdu, allowRagged bool) (*TensorHead, bool, error) {
	if tdu != nil && allowRagged && tdu.Identifier == IDTyped && tdu.PayloadLength != 0 {
		if ragged, isRagged := tdu.Metadata.(RaggedType); isRagged && ragged.IsFixed() {
			if err := ensureAllocation(tdu.PayloadLength, p.Limits.MaximumAllocationSize, "ragged tensor head"); err != nil {
				return nil, false, err
			}
		}
	}
	return ReadTensorHead(tdu, allowRagged)
}

// decodeHeadOr decodes a value where a head may be: a head as a *TensorHead (a ragged one only
// where allowRagged), anything else as decode does.
func (p *Parser) decodeHeadOr(tdu *ParsedTdu, depth int, allowRagged bool) (any, error) {
	head, isHead, err := p.readHead(tdu, allowRagged)
	if err != nil {
		return nil, err
	}
	if isHead {
		return head, nil
	}
	return p.decode(tdu, depth)
}

// DecodeListWithState decodes the values of a notification: a list whose item stateAt is the
// state of a property, the one position in it where a tensor head is valid. A TDU that is not
// a list is decoded as Decode does, and so is every other item.
func (p *Parser) DecodeListWithState(tdu *ParsedTdu, stateAt int) (any, error) {
	if tdu.Class != TduDynamic || tdu.Identifier != IDList {
		return p.Decode(tdu)
	}
	items := []any{}
	offset, ends := tdu.PayloadOffset, tdu.PayloadOffset+tdu.PayloadLength
	var previous *ParsedTdu
	for offset < ends {
		current, err := p.child(tdu.Data, offset, ends)
		if err != nil {
			return nil, err
		}
		if current.Identifier == IDTypeContinuation && previous != nil {
			inherit(current, previous)
		}
		var v any
		if len(items) == stateAt {
			v, err = p.decodeState(current, 1)
		} else {
			v, err = p.decode(current, 1)
		}
		if err != nil {
			return nil, err
		}
		items = append(items, v)
		if err := ensureCollectionCount(len(items), p.Limits.MaximumCollectionItems); err != nil {
			return nil, err
		}
		offset += current.TotalLength
		previous = current
	}
	return items, nil
}

// DecodeNotificationList decodes the items of a notification up to its value, item valueAt. The
// items before the value are the ones every version reads the same way, so one that cannot be
// decoded is an error. The value is whatever the sender's version can send: when it cannot be
// decoded the items before it are returned with valueErr saying why, for the receiver to drop
// the notification and keep the connection; so is a head before the value, which is never
// valid there. Items after the value belong to a later version;
// they are not decoded. withState reads the value as the state of a property, where a tensor
// head is valid; DecodeRegionNotificationList reads it as the Value of a region, where a ragged
// head is not.
func (p *Parser) DecodeNotificationList(tdu *ParsedTdu, valueAt int, withState bool) (items []any, valueErr, err error) {
	return p.decodeNotificationList(tdu, valueAt, withState, true)
}

// DecodeRegionNotificationList is DecodeNotificationList for a PropertyRegionModified: its
// value, item valueAt, may be a tensor head, never a ragged one (docs/tensor-ragged.md,
// "Heads").
func (p *Parser) DecodeRegionNotificationList(tdu *ParsedTdu, valueAt int) (items []any, valueErr, err error) {
	return p.decodeNotificationList(tdu, valueAt, true, false)
}

func (p *Parser) decodeNotificationList(tdu *ParsedTdu, valueAt int, withState, allowRagged bool) (items []any, valueErr, err error) {
	if tdu.Class != TduDynamic || tdu.Identifier != IDList {
		return nil, nil, parseErr("A notification carries a list.")
	}
	items = []any{}
	offset, ends := tdu.PayloadOffset, tdu.PayloadOffset+tdu.PayloadLength
	var previous *ParsedTdu
	for offset < ends && len(items) <= valueAt {
		isValue := len(items) == valueAt
		// A value of a type this version does not know fails here, where its metadata is read.
		current, err := p.child(tdu.Data, offset, ends)
		if err != nil {
			if isValue {
				return items, err, nil
			}
			return nil, nil, err
		}
		if current.Identifier == IDTypeContinuation && previous != nil {
			inherit(current, previous)
		}
		var v any
		if isValue && withState {
			v, err = p.decodeHeadOr(current, 1, allowRagged)
		} else {
			v, err = p.decode(current, 1)
		}
		if err != nil {
			// A head before the value is a value that cannot be decoded too: the notification is
			// dropped, never a reason to close (docs/tensor-arguments.md, "Where a head is valid").
			// The head is read under the allocation limit, its offsets never copied above it; a
			// ragged content above the limit may be a head and is dropped as one.
			if _, isHead, headErr := p.readHead(current, true); isValue || isHead || headErr != nil {
				return items, err, nil
			}
			return nil, nil, err
		}
		items = append(items, v)
		if err := ensureCollectionCount(len(items), p.Limits.MaximumCollectionItems); err != nil {
			return nil, nil, err
		}
		offset += current.TotalLength
		previous = current
	}
	return items, nil, nil
}

// ---- chunks -----------------------------------------------------------------------------------

// TensorBox is a rectangular part of a tensor without its elements: where it starts and its
// extent, one entry per dimension.
type TensorBox struct {
	Offset []int
	Size   []int
}

// PlanTensorChunks cuts a whole tensor of shape into the chunks a proxy asks for while it loads
// the tensor, in row-major order, each of at most maximumBytes (and of one element when an
// element is larger). Every Esiur library produces the same chunks for the same shape.
func PlanTensorChunks(shape []int, elementSize int, maximumBytes int64) []TensorBox {
	return PlanBoxChunks(make([]int, len(shape)), shape, elementSize, maximumBytes)
}

// PlanBoxChunks cuts the box of size at offset into chunks, as PlanTensorChunks does for a whole
// tensor. The box is cut along its first dimension into slabs of whole rows; a single row that
// is still too large is cut along the next dimension, and so on. It is the chunks of
// NewBoxChunks, collected.
func PlanBoxChunks(offset, size []int, elementSize int, maximumBytes int64) []TensorBox {
	chunks := []TensorBox{}
	for it := NewBoxChunks(offset, size, elementSize, maximumBytes); ; {
		chunk, ok := it.Next()
		if !ok {
			return chunks
		}
		chunks = append(chunks, chunk)
	}
}

// BoxChunks gives the chunks of PlanBoxChunks one at a time, in the same order, cutting each only
// when it is asked for: a reader that sends chunks as its window frees holds none of the chunks
// it has not reached, however many there are. Its state is one index per dimension.
type BoxChunks struct {
	offset, size []int
	// dimension is the dimension cut into slabs of rows: the dimensions before it are walked one
	// index at a time and those after it are whole. It is the rank when the box is one chunk.
	dimension int
	rows      int
	// at is where the next chunk is, relative to offset: an index in each dimension before
	// dimension, and the start of the next slab in dimension.
	at    []int
	ended bool
}

// NewBoxChunks starts the chunks of the box of size at offset, as PlanBoxChunks cuts it. A box
// of a negative or zero extent, or a mismatched rank or element size, has no chunks.
func NewBoxChunks(offset, size []int, elementSize int, maximumBytes int64) *BoxChunks {
	chunks := &BoxChunks{ended: true}
	if len(offset) != len(size) || elementSize <= 0 {
		return chunks
	}
	for _, extent := range size {
		if extent <= 0 {
			return chunks
		}
	}
	maximumElements := maximumBytes / int64(elementSize)
	if maximumElements < 1 {
		maximumElements = 1
	}
	chunks.offset = append([]int{}, offset...)
	chunks.size = append([]int{}, size...)
	chunks.ended = false
	chunks.dimension = len(size)
	elements := int64(1)
	for _, extent := range size {
		elements *= int64(extent)
	}
	if elements > maximumElements {
		// The first dimension whose rows fit is cut into slabs; every dimension before it is
		// walked one row at a time. The last dimension's rows are single elements, which fit.
		for dimension := range size {
			row := int64(1)
			for _, extent := range size[dimension+1:] {
				row *= int64(extent)
			}
			if row <= maximumElements {
				chunks.dimension = dimension
				chunks.rows = size[dimension]
				if maximumElements/row < int64(size[dimension]) {
					chunks.rows = int(maximumElements / row)
				}
				chunks.at = make([]int, dimension+1)
				break
			}
		}
	}
	return chunks
}

// Next cuts the next chunk; false once every chunk has been given.
func (b *BoxChunks) Next() (TensorBox, bool) {
	if b == nil || b.ended {
		return TensorBox{}, false
	}
	offset := append([]int{}, b.offset...)
	size := append([]int{}, b.size...)
	d := b.dimension
	if d == len(b.size) {
		b.ended = true
		return TensorBox{Offset: offset, Size: size}, true
	}
	for k := 0; k < d; k++ {
		offset[k] += b.at[k]
		size[k] = 1
	}
	start := b.at[d]
	offset[d] += start
	size[d] = b.rows
	if b.size[d]-start < b.rows {
		size[d] = b.size[d] - start
	}
	b.at[d] += b.rows
	if b.at[d] >= b.size[d] {
		b.at[d] = 0
		k := d - 1
		for ; k >= 0; k-- {
			if b.at[k]++; b.at[k] < b.size[k] {
				break
			}
			b.at[k] = 0
		}
		b.ended = k < 0
	}
	return TensorBox{Offset: offset, Size: size}, true
}

// Done is true when Next has no chunk left to give.
func (b *BoxChunks) Done() bool { return b == nil || b.ended }
