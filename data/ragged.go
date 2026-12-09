package data

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"reflect"
	"strconv"
	"strings"
)

// Ragged tensors (docs/tensor-ragged.md): a batch whose rows have different lengths. A ragged
// value is a shape in which some dimensions are ragged, one list of offsets per ragged
// dimension, and a dense values tensor that holds the elements of every row, end to end.
//
//	tokens := data.RaggedFromRows([]int32{101, 7592, 102}, []int32{101, 102})
//	// Ragged<Int32>[2,~], offsets 0 3 5, values Tensor<Int32>[5]
//
// On the wire it is one Typed TDU whose metadata is a RaggedType (0x4A) and whose content is
// the offsets, outermost first, then the elements. In Go it is a *RaggedTensor[E]; a value of
// an element type not known in advance is an AnyRaggedTensor. A ragged value is not an
// AnyTensor: a region of it is a region of its values tensor.

const (
	// RaggedDim is the size of a ragged dimension, in a declaration and in a value:
	// T.Ragged(T.I32, Free, RaggedDim, 768) is Ragged<Int32>[*,~,768].
	RaggedDim = math.MinInt32

	// LargestRaggedOffset is the largest offset a ragged value may have: the last offset of the
	// last ragged dimension is the first size of the values tensor, and 0xFFFFFFFF there would be
	// the free size.
	LargestRaggedOffset = 0xFFFF_FFFE

	raggedSize = 0xFFFF_FFFE
	// minimumRaggedRank is the lowest rank of a ragged tensor: dimension 0 is never ragged.
	minimumRaggedRank = 2
	// saturated is what every count of a ragged value saturates at.
	saturated = math.MaxUint64
)

// saturatingAdd and saturatingMul compute the counts of a ragged value in unsigned 64 bits,
// stopping at 2^64 - 1 instead of wrapping, so a hostile shape cannot overflow them and a
// message prints the saturated value.
func saturatingAdd(a, b uint64) uint64 {
	if a > saturated-b {
		return saturated
	}
	return a + b
}

func saturatingMul(a, b uint64) uint64 {
	if a != 0 && b > saturated/a {
		return saturated
	}
	return a * b
}

// ---- the descriptor ---------------------------------------------------------------------------

// RaggedType is the Tru of a ragged tensor: an element type and a shape with at least one
// ragged dimension. Sizes has one entry per dimension: a size, RaggedDim for a ragged one, or
// Free for a size a declaration leaves open; AnyRank is a declaration that accepts every rank.
// The descriptor of a value has every size fixed or ragged.
type RaggedType struct {
	Element    TruIdentifier
	Sizes      []int
	AnyRank    bool
	IsNullable bool
}

// NewRaggedType builds the descriptor of a ragged tensor of element with the given sizes
// (RaggedDim for a ragged dimension, Free for an open one): 2 to 8 of them, dimension 0 not
// ragged and at least one ragged.
func NewRaggedType(element Tru, sizes ...int) (RaggedType, error) {
	id, err := tensorElementOf(element)
	if err != nil {
		return RaggedType{}, err
	}
	if err := checkRaggedSizes(sizes); err != nil {
		return RaggedType{}, err
	}
	return RaggedType{Element: id, Sizes: append([]int{}, sizes...)}, nil
}

func checkRaggedSizes(sizes []int) error {
	if len(sizes) < minimumRaggedRank || len(sizes) > MaximumTensorRank {
		return fmt.Errorf("Ragged tensor rank %d is outside 2 to 8.", len(sizes))
	}
	ragged := false
	for i, size := range sizes {
		switch {
		case size == RaggedDim:
			if i == 0 {
				return errors.New("Dimension 0 of a ragged tensor cannot be ragged.")
			}
			ragged = true
		case size == Free:
		case size < 0 || uint64(size) >= raggedSize:
			return fmt.Errorf("Invalid tensor size %d.", size)
		}
	}
	if !ragged {
		return errors.New("A ragged tensor has at least one ragged dimension.")
	}
	return nil
}

func (t RaggedType) Identifier() TruIdentifier { return TruRagged }
func (t RaggedType) Nullable() bool            { return t.IsNullable }
func (t RaggedType) WithNullable(n bool) Tru   { t.IsNullable = n; return t }
func (t RaggedType) Compose() []byte           { b, _ := t.appendTo(nil, nil); return b }

// Rank is the number of dimensions, or -1 when the declaration accepts any rank.
func (t RaggedType) Rank() int {
	if t.AnyRank {
		return -1
	}
	return len(t.Sizes)
}

// ElementSize is the number of bytes of one element.
func (t RaggedType) ElementSize() int { return TensorElementSize(t.Element) }

// IsFixed reports a known rank with every size fixed or ragged, as in the descriptor of a value.
func (t RaggedType) IsFixed() bool {
	if t.AnyRank {
		return false
	}
	for _, size := range t.Sizes {
		if size == Free {
			return false
		}
	}
	return true
}

// RaggedDimensions is the index of each ragged dimension, outermost first.
func (t RaggedType) RaggedDimensions() []int {
	var out []int
	for i, size := range t.Sizes {
		if size == RaggedDim {
			out = append(out, i)
		}
	}
	return out
}

// Match is an exact structural comparison, ignoring nullability.
func (t RaggedType) Match(o Tru) bool {
	other, ok := o.(RaggedType)
	if !ok || other.Element != t.Element || other.AnyRank != t.AnyRank || len(other.Sizes) != len(t.Sizes) {
		return false
	}
	for i, size := range t.Sizes {
		if other.Sizes[i] != size {
			return false
		}
	}
	return true
}

// Accepts reports whether this declaration accepts a ragged value with the descriptor value:
// equal element types, an equal rank or a free one, every dimension ragged in both or in
// neither, and every declared size free or equal.
func (t RaggedType) Accepts(value RaggedType) bool {
	if value.Element != t.Element {
		return false
	}
	if t.AnyRank {
		return true
	}
	if value.AnyRank || len(value.Sizes) != len(t.Sizes) {
		return false
	}
	for i, size := range t.Sizes {
		if (size == RaggedDim) != (value.Sizes[i] == RaggedDim) {
			return false
		}
		if size != Free && size != RaggedDim && size != value.Sizes[i] {
			return false
		}
	}
	return true
}

// raggedExtents writes a shape with "*" for a free size and "~" for a ragged one.
func raggedExtents(sizes []int) string {
	parts := make([]string, len(sizes))
	for i, size := range sizes {
		switch size {
		case Free:
			parts[i] = "*"
		case RaggedDim:
			parts[i] = "~"
		default:
			parts[i] = strconv.Itoa(size)
		}
	}
	return "[" + strings.Join(parts, ",") + "]"
}

// String is the descriptor as every Esiur library writes it: Ragged<Int32>[*,~,768].
func (t RaggedType) String() string {
	shape := ""
	if !t.AnyRank {
		shape = raggedExtents(t.Sizes)
	}
	return "Ragged<" + t.Element.String() + ">" + shape + nullSuffix(t.IsNullable)
}

func (t RaggedType) appendTo(b []byte, _ NameOf) ([]byte, error) {
	b = append(b, truHeader(TruRagged, t.IsNullable), byte(t.Element))
	if t.AnyRank {
		return append(b, anyRank), nil
	}
	b = append(b, byte(len(t.Sizes)))
	for _, size := range t.Sizes {
		switch size {
		case Free:
			b = binary.LittleEndian.AppendUint32(b, freeSize)
		case RaggedDim:
			b = binary.LittleEndian.AppendUint32(b, raggedSize)
		default:
			b = binary.LittleEndian.AppendUint32(b, uint32(size))
		}
	}
	return b, nil
}

// parseRaggedType reads the element, the rank and the sizes that follow a ragged tensor's
// header byte at start, with the checks of docs/tensor-ragged.md ("Type descriptor") in their
// order.
func parseRaggedType(data []byte, start, ends int, nullable bool, depth, maxDepth int) (Tru, int, error) {
	// The element is a sub-type, one level below the ragged tensor.
	if err := ensureTypeMetadataDepth(depth+1, maxDepth); err != nil {
		return nil, 0, err
	}
	if ends-start < 3 {
		return nil, 0, parseErr("Truncated ragged tensor type descriptor.")
	}
	element := data[start+1]
	if element&0x80 != 0 {
		return nil, 0, parseErr("A tensor element type cannot be nullable.")
	}
	if TensorElementSize(TruIdentifier(element)) == 0 {
		return nil, 0, parseErr("TRU 0x%x is not a tensor element type.", element)
	}
	rank := int(data[start+2])
	if rank == anyRank {
		return RaggedType{Element: TruIdentifier(element), AnyRank: true, IsNullable: nullable}, 3, nil
	}
	if rank < minimumRaggedRank || rank > MaximumTensorRank {
		return nil, 0, parseErr("Ragged tensor rank %d is outside 2 to 8.", rank)
	}
	if ends-(start+3) < rank*4 {
		return nil, 0, parseErr("Truncated ragged tensor type descriptor.")
	}
	sizes := make([]int, rank)
	ragged := false
	for i := range sizes {
		switch size := le32(data[start+3+i*4:]); size {
		case freeSize:
			sizes[i] = Free
		case raggedSize:
			sizes[i] = RaggedDim
			ragged = true
		default:
			sizes[i] = int(size)
		}
	}
	if sizes[0] == RaggedDim {
		return nil, 0, parseErr("Dimension 0 of a ragged tensor cannot be ragged.")
	}
	if !ragged {
		return nil, 0, parseErr("A ragged tensor has at least one ragged dimension.")
	}
	return RaggedType{Element: TruIdentifier(element), Sizes: sizes, IsNullable: nullable}, 3 + rank*4, nil
}

// Ragged declares a ragged tensor of element with the given sizes (RaggedDim for a ragged
// dimension, Free for an open one); it panics on an element type or a shape a ragged tensor
// cannot have.
func (TruTypes) Ragged(element Tru, sizes ...int) RaggedType {
	t, err := NewRaggedType(element, sizes...)
	if err != nil {
		panic(err)
	}
	return t
}

// AnyRagged declares a ragged tensor of element of any rank and shape.
func (TruTypes) AnyRagged(element Tru) RaggedType {
	id, err := tensorElementOf(element)
	if err != nil {
		panic(err)
	}
	return RaggedType{Element: id, AnyRank: true}
}

// ParseRaggedType reads a ragged descriptor as it is written: "Ragged<Int32>[*,~,768]", or
// without the wrapper, "Int32[*,~,768]". No brackets at all accepts any rank; a trailing "?" is
// nullable.
func ParseRaggedType(text string) (RaggedType, error) {
	bad := func() (RaggedType, error) {
		return RaggedType{}, fmt.Errorf("%q is not a ragged tensor type such as Ragged<Int32>[*,~,768].", text)
	}
	s := strings.TrimSpace(text)
	nullable := strings.HasSuffix(s, "?")
	s = strings.TrimSuffix(s, "?")
	shape, hasShape := "", false
	if i := strings.IndexByte(s, '['); i >= 0 {
		if !strings.HasSuffix(s, "]") {
			return bad()
		}
		shape, hasShape, s = s[i+1:len(s)-1], true, s[:i]
	}
	if strings.HasPrefix(s, "Ragged<") && strings.HasSuffix(s, ">") {
		s = s[len("Ragged<") : len(s)-1]
	}
	var element TruIdentifier
	found := false
	for id := range tensorElementSizes {
		if strings.EqualFold(id.String(), strings.TrimSpace(s)) {
			element, found = id, true
		}
	}
	if !found {
		return bad()
	}
	if !hasShape {
		return RaggedType{Element: element, AnyRank: true, IsNullable: nullable}, nil
	}
	var sizes []int
	for _, part := range strings.Split(shape, ",") {
		part = strings.TrimSpace(part)
		switch part {
		case "*":
			sizes = append(sizes, Free)
			continue
		case "~":
			sizes = append(sizes, RaggedDim)
			continue
		}
		n, err := strconv.Atoi(part)
		if err != nil || n < 0 {
			return bad()
		}
		sizes = append(sizes, n)
	}
	t, err := NewRaggedType(TruPrimitive{Kind: element}, sizes...)
	if err != nil {
		return RaggedType{}, err
	}
	t.IsNullable = nullable
	return t, nil
}

// ParseTensorDeclaration reads a tensor or a ragged tensor declaration as it is written: a
// RaggedType when the text names Ragged or has a ragged dimension ("~"), a TensorType
// otherwise.
func ParseTensorDeclaration(text string) (Tru, error) {
	s := strings.TrimSpace(text)
	if strings.HasPrefix(s, "Ragged<") || strings.Contains(s, "~") {
		return ParseRaggedType(s)
	}
	return ParseTensorType(s)
}

// ---- reading the content ----------------------------------------------------------------------

// raggedLayout is where the offset lists and the elements lie in the content of a ragged value.
type raggedLayout struct {
	// lists is the byte position of each offset list in the content and its number of entries.
	lists []raggedList
	// position is the bytes of the offsets, every list together.
	position int
	// elements is the number of elements, saturated.
	elements uint64
	// valuesShape is the shape of the values tensor.
	valuesShape []int
}

type raggedList struct{ at, entries int }

// checkOffsetList checks one offset list by rule 3 of docs/tensor-ragged.md ("Validation of a
// value"), after its count: it starts at 0, never decreases and stays at or below
// LargestRaggedOffset, entry by entry. It returns the last offset.
func checkOffsetList(dimension int, read func(entry int) uint64, entries int) (uint64, error) {
	if first := read(0); first != 0 {
		return 0, fmt.Errorf("Offsets of dimension %d start at %d, not 0.", dimension, first)
	}
	previous := uint64(0)
	for entry := 1; entry < entries; entry++ {
		offset := read(entry)
		if offset < previous {
			return 0, fmt.Errorf("Offsets of dimension %d decrease at entry %d: %d after %d.", dimension, entry, offset, previous)
		}
		if offset > LargestRaggedOffset {
			return 0, fmt.Errorf("Offsets of dimension %d reach %d at entry %d; an offset is at most %d.",
				dimension, offset, entry, uint64(LargestRaggedOffset))
		}
		previous = offset
	}
	return previous, nil
}

// readOffsetLists reads the offsets of the content of a ragged value with a fixed descriptor by
// rule 3 of "Validation of a value": their count, then entry by entry.
func readOffsetLists(descriptor RaggedType, content []byte) (raggedLayout, error) {
	var layout raggedLayout
	count := uint64(1)
	lastRagged := -1
	valuesFirst := 0
	for dimension, size := range descriptor.Sizes {
		if size != RaggedDim {
			count = saturatingMul(count, uint64(size))
			continue
		}
		needed := saturatingAdd(count, 1)
		fit := uint64((len(content) - layout.position) / 4)
		if needed > fit {
			return raggedLayout{}, parseErr("%s needs %d offsets for dimension %d; %d fit in the rest of the content.",
				descriptor, needed, dimension, fit)
		}
		at, entries := layout.position, int(needed)
		last, err := checkOffsetList(dimension, func(entry int) uint64 {
			return uint64(le32(content[at+entry*4:]))
		}, entries)
		if err != nil {
			return raggedLayout{}, parseErr("%s", err.Error())
		}
		layout.lists = append(layout.lists, raggedList{at, entries})
		layout.position += entries * 4
		count = last
		valuesFirst = int(last)
		lastRagged = dimension
	}
	layout.elements = count
	layout.valuesShape = append([]int{valuesFirst}, descriptor.Sizes[lastRagged+1:]...)
	return layout, nil
}

// offsetsOf copies the offset lists of a layout out of the content.
func (l raggedLayout) offsetsOf(content []byte) [][]uint32 {
	out := make([][]uint32, len(l.lists))
	for i, list := range l.lists {
		entries := make([]uint32, list.entries)
		for k := range entries {
			entries[k] = le32(content[list.at+k*4:])
		}
		out[i] = entries
	}
	return out
}

// readRaggedContent reads and checks the content of a ragged value by rules 1 and 3 to 5 of
// "Validation of a value"; rule 2, the allocation check, is the caller's, before this.
func readRaggedContent(descriptor RaggedType, content []byte) (AnyRaggedTensor, error) {
	if !descriptor.IsFixed() {
		return nil, parseErr("A ragged tensor value needs a descriptor with a fixed rank and fixed sizes; received %s.", descriptor)
	}
	layout, err := readOffsetLists(descriptor, content)
	if err != nil {
		return nil, err
	}
	length := len(content)
	if layout.position == length && layout.elements > 0 {
		return nil, parseErr("%s has %d elements; only its offsets follow the descriptor.", descriptor, layout.elements)
	}
	required := saturatingAdd(uint64(layout.position), saturatingMul(layout.elements, uint64(descriptor.ElementSize())))
	if uint64(length) != required {
		return nil, parseErr("%s with these offsets requires %d content bytes; %d follow the descriptor.", descriptor, required, length)
	}
	values := decodeTensor(descriptor.Element, layout.valuesShape, content[layout.position:])
	return wrapRagged(append([]int{}, descriptor.Sizes...), layout.offsetsOf(content), values), nil
}

// ragged decodes a Typed TDU whose metadata is a RaggedType.
func (p *Parser) ragged(t *ParsedTdu, tru RaggedType) (any, error) {
	if !tru.IsFixed() {
		return nil, parseErr("A ragged tensor value needs a descriptor with a fixed rank and fixed sizes; received %s.", tru)
	}
	// Rule 2: the content length, before anything is read or allocated.
	if err := ensureAllocation(t.PayloadLength, p.Limits.MaximumAllocationSize, "ragged tensor"); err != nil {
		return nil, err
	}
	return readRaggedContent(tru, t.Payload())
}

// ---- the value --------------------------------------------------------------------------------

// RaggedTensor is a ragged tensor of elements of type E: Shape has a size per uniform dimension
// and RaggedDim per ragged one, never at dimension 0; Offsets has one list per ragged dimension,
// outermost first, each starting at 0 and never decreasing; Values holds the elements, its first
// size the last offset of the last ragged dimension and its other sizes those after that
// dimension.
//
// RaggedTensor is not an AnyTensor; its erased form is AnyRaggedTensor.
type RaggedTensor[E TensorElement] struct {
	Shape   []int
	Offsets [][]uint32
	Values  *Tensor[E]
}

// AnyRaggedTensor is a ragged tensor of any element type: every *RaggedTensor[E].
type AnyRaggedTensor interface {
	// Type is the descriptor of this value: its element type and its shape, every size fixed or
	// ragged.
	Type() RaggedType
	// OffsetLists is the offsets, one list per ragged dimension, outermost first.
	OffsetLists() [][]uint32
	// ValuesTensor is the elements as a tensor.
	ValuesTensor() AnyTensor
	String() string
	// DescribeWithValues names the value as a region message does:
	// "Ragged<Int32>[2,~] with values Tensor<Int32>[4]".
	DescribeWithValues() string
	// Validate reports parts that do not make a ragged tensor.
	Validate() error
	// RowCount is the size of dimension 0.
	RowCount() int
	// OffsetBytes is the bytes of the offsets as they travel.
	OffsetBytes() int
	// ContentLength is the content length as the value travels: its offsets and its elements.
	ContentLength() int64
	// ContentBytes is the content as it travels: every offset list, then the elements.
	ContentBytes() []byte
	// Clone is a copy of the whole value, offsets and elements, that shares nothing with it.
	Clone() AnyRaggedTensor
	// WithValues is the same rows over other elements, which have the values tensor's element
	// type and shape. Nothing is copied.
	WithValues(values AnyTensor) (AnyRaggedTensor, error)
	// CopyRegion copies a region of the values tensor.
	CopyRegion(offset, size []int) (AnyTensor, error)
	// AssignRegion assigns a region of the values tensor in place; the offsets never change.
	AssignRegion(region TensorRegion) error
	// Rows is the rows first to first+count as a ragged value of their own, the offsets rebased
	// to 0 and the elements copied.
	Rows(first, count int) (AnyRaggedTensor, error)
	isNil() bool
}

// NewRaggedTensor builds a ragged tensor from its parts, which are not copied; it fails when
// they do not make one.
func NewRaggedTensor[E TensorElement](shape []int, offsets [][]uint32, values *Tensor[E]) (*RaggedTensor[E], error) {
	r := &RaggedTensor[E]{Shape: shape, Offsets: offsets, Values: values}
	if err := r.Validate(); err != nil {
		return nil, err
	}
	return r, nil
}

// MustRaggedTensor is NewRaggedTensor that panics on parts that do not make a ragged tensor.
func MustRaggedTensor[E TensorElement](shape []int, offsets [][]uint32, values *Tensor[E]) *RaggedTensor[E] {
	r, err := NewRaggedTensor(shape, offsets, values)
	if err != nil {
		panic(err)
	}
	return r
}

// RaggedFromRows is the Ragged[len(rows),~] value of rows: RaggedFromRows([]int32{1, 2, 3},
// []int32{4}) has the offsets 0 3 4 and the values [1, 2, 3, 4].
func RaggedFromRows[E TensorElement](rows ...[]E) *RaggedTensor[E] {
	offsets := make([]uint32, len(rows)+1)
	values := []E{}
	for i, row := range rows {
		values = append(values, row...)
		offsets[i+1] = uint32(len(values))
	}
	return &RaggedTensor[E]{
		Shape: []int{len(rows), RaggedDim}, Offsets: [][]uint32{offsets},
		Values: &Tensor[E]{Shape: []int{len(values)}, Data: values},
	}
}

func (r *RaggedTensor[E]) isNil() bool { return r == nil }

func (r *RaggedTensor[E]) Type() RaggedType {
	return RaggedType{Element: elementOf[E](), Sizes: r.Shape}
}

func (r *RaggedTensor[E]) OffsetLists() [][]uint32 { return r.Offsets }

func (r *RaggedTensor[E]) ValuesTensor() AnyTensor {
	if r.Values == nil {
		return nil
	}
	return r.Values
}

func (r *RaggedTensor[E]) String() string { return r.Type().String() }

func (r *RaggedTensor[E]) DescribeWithValues() string {
	return r.String() + " with values " + r.Values.String()
}

// Rank is the number of dimensions.
func (r *RaggedTensor[E]) Rank() int { return len(r.Shape) }

func (r *RaggedTensor[E]) RowCount() int {
	if len(r.Shape) == 0 {
		return 0
	}
	return r.Shape[0]
}

func (r *RaggedTensor[E]) OffsetBytes() int {
	entries := 0
	for _, list := range r.Offsets {
		entries += len(list)
	}
	return entries * 4
}

func (r *RaggedTensor[E]) ContentLength() int64 {
	return int64(r.OffsetBytes()) + TensorByteLength(r.Values)
}

func (r *RaggedTensor[E]) ContentBytes() []byte {
	return append(offsetBytesOf(r.Offsets), r.Values.Bytes()...)
}

// offsetBytesOf is the offset lists as they travel: little-endian, outermost first.
func offsetBytesOf(lists [][]uint32) []byte {
	entries := 0
	for _, list := range lists {
		entries += len(list)
	}
	out := make([]byte, 0, entries*4)
	for _, list := range lists {
		for _, offset := range list {
			out = binary.LittleEndian.AppendUint32(out, offset)
		}
	}
	return out
}

// checkRaggedParts checks offset lists against a fixed descriptor by the counting rule of
// "Value" and rule 3 of "Validation of a value". It returns the shape of the values tensor.
func checkRaggedParts(descriptor RaggedType, offsets [][]uint32) ([]int, error) {
	dimensions := descriptor.RaggedDimensions()
	if len(offsets) != len(dimensions) {
		return nil, fmt.Errorf("%s has %d ragged dimensions; %d offset lists are given.", descriptor, len(dimensions), len(offsets))
	}
	count := uint64(1)
	next, lastRagged := 0, 0
	for dimension, size := range descriptor.Sizes {
		if size != RaggedDim {
			count = saturatingMul(count, uint64(size))
			continue
		}
		list := offsets[next]
		next++
		if uint64(len(list)) != saturatingAdd(count, 1) {
			return nil, fmt.Errorf("%s needs %d offsets for dimension %d; %d are given.", descriptor, saturatingAdd(count, 1), dimension, len(list))
		}
		last, err := checkOffsetList(dimension, func(entry int) uint64 { return uint64(list[entry]) }, len(list))
		if err != nil {
			return nil, err
		}
		count = last
		lastRagged = dimension
	}
	last := offsets[len(offsets)-1]
	return append([]int{int(last[len(last)-1])}, descriptor.Sizes[lastRagged+1:]...), nil
}

func (r *RaggedTensor[E]) Validate() error {
	descriptor := r.Type()
	if err := checkRaggedSizes(r.Shape); err != nil {
		return err
	}
	if !descriptor.IsFixed() {
		return errors.New("The shape of a ragged tensor value cannot have a free size.")
	}
	valuesShape, err := checkRaggedParts(descriptor, r.Offsets)
	if err != nil {
		return err
	}
	if r.Values == nil {
		return errors.New("The values of a ragged tensor are a tensor.")
	}
	if err := r.Values.Validate(); err != nil {
		return err
	}
	expected := TensorType{Element: descriptor.Element, Sizes: valuesShape}
	if !expected.Match(r.Values.Type()) {
		return fmt.Errorf("%s with these offsets has the values %s; received %s.", descriptor, expected, r.Values)
	}
	return nil
}

// Copy is a copy of the whole value, offsets and elements, that shares nothing with it.
func (r *RaggedTensor[E]) Copy() *RaggedTensor[E] {
	offsets := make([][]uint32, len(r.Offsets))
	for i, list := range r.Offsets {
		offsets[i] = append([]uint32{}, list...)
	}
	return &RaggedTensor[E]{Shape: append([]int{}, r.Shape...), Offsets: offsets, Values: r.Values.Copy()}
}

func (r *RaggedTensor[E]) Clone() AnyRaggedTensor { return r.Copy() }

func (r *RaggedTensor[E]) WithValues(values AnyTensor) (AnyRaggedTensor, error) {
	typed, ok := values.(*Tensor[E])
	if !ok || typed == nil || !typed.Type().Match(r.Values.Type()) {
		return nil, fmt.Errorf("%s cannot take the values %v.", r.DescribeWithValues(), values)
	}
	return &RaggedTensor[E]{Shape: r.Shape, Offsets: r.Offsets, Values: typed}, nil
}

func (r *RaggedTensor[E]) CopyRegion(offset, size []int) (AnyTensor, error) {
	if !RegionFits(r.Values.Shape, offset, size) {
		return nil, fmt.Errorf("%s %s.", r.DescribeWithValues(), DescribeMissingRegion(offset, size))
	}
	return r.Values.CopyRegion(offset, size)
}

func (r *RaggedTensor[E]) AssignRegion(region TensorRegion) error {
	if region.Value == nil || region.Value.isNil() {
		return errors.New("A region needs the tensor of its elements.")
	}
	elements, ok := region.Value.(*Tensor[E])
	if !ok {
		return fmt.Errorf("%s cannot take a region of %s: the element type of a tensor is never converted.",
			r.DescribeWithValues(), region.Value.Type().Element)
	}
	if !RegionFits(r.Values.Shape, region.Offset, elements.Shape) {
		return fmt.Errorf("%s %s.", r.DescribeWithValues(), DescribeMissingRegion(region.Offset, elements.Shape))
	}
	return r.Values.AssignRegion(region)
}

func (r *RaggedTensor[E]) Rows(first, count int) (AnyRaggedTensor, error) {
	rows := r.RowCount()
	if first < 0 || count < 0 || first > rows-count {
		return nil, fmt.Errorf("%s has %d rows; there are no %d rows from row %d.", r, rows, count, first)
	}
	offset, size, rebased := RaggedRowsRegion(r.Shape, r.Offsets, first, count)
	values, err := r.Values.CopyRegion(offset, size)
	if err != nil {
		return nil, err
	}
	return &RaggedTensor[E]{
		Shape: append([]int{count}, r.Shape[1:]...), Offsets: rebased, Values: values.(*Tensor[E]),
	}, nil
}

// RaggedRowsRegion is the region of the values tensor that rows first to first+count of
// dimension 0 take (docs/tensor-ragged.md, "Region updates and region writes"), whatever the
// nesting: offset and size have the rank of the values tensor. rebased is the offsets of those
// rows, rebased to 0. The rows must exist.
func RaggedRowsRegion(shape []int, offsets [][]uint32, first, count int) (offset, size []int, rebased [][]uint32) {
	start, end := uint64(first), uint64(first+count)
	next := 0
	lastRagged := 0
	for dimension := 1; dimension < len(shape) && next < len(offsets); dimension++ {
		if shape[dimension] != RaggedDim {
			start *= uint64(shape[dimension])
			end *= uint64(shape[dimension])
			continue
		}
		list := offsets[next]
		next++
		base := list[start]
		part := make([]uint32, end-start+1)
		for i := range part {
			part[i] = list[start+uint64(i)] - base
		}
		rebased = append(rebased, part)
		start, end = uint64(list[start]), uint64(list[end])
		lastRagged = dimension
	}
	tail := shape[lastRagged+1:]
	offset = append([]int{int(start)}, make([]int, len(tail))...)
	size = append([]int{int(end - start)}, tail...)
	return offset, size, rebased
}

// RaggedLengthMismatch finds the first list of given whose length differs from held,
// outermost ragged dimension first and in row-major order: the position of the item, index 0
// being the first row, and the two lengths. ok is false when every length is the same. Both have
// the shape shape and offsets rebased to 0; a length that missing or short offsets do not give
// is -1, and differs from every length they give.
func RaggedLengthMismatch(shape []int, held, given [][]uint32) (path []int, givenLength, heldLength int, ok bool) {
	if len(shape) == 0 || shape[0] <= 0 {
		return nil, 0, 0, false
	}
	paths := make([][]int, shape[0])
	for row := range paths {
		paths[row] = []int{row}
	}
	raggedCount := 0
	for _, size := range shape {
		if size == RaggedDim {
			raggedCount++
		}
	}
	next := 0
	for dimension := 1; dimension < len(shape) && next < raggedCount; dimension++ {
		size := shape[dimension]
		if size != RaggedDim {
			inner := make([][]int, 0, len(paths)*size)
			for _, p := range paths {
				for i := 0; i < size; i++ {
					inner = append(inner, append(append([]int{}, p...), i))
				}
			}
			paths = inner
			continue
		}
		mine, theirs := listAt(held, next), listAt(given, next)
		next++
		var inner [][]int
		for item := range paths {
			want := entriesOf(mine, item)
			have := entriesOf(theirs, item)
			if want != have {
				return paths[item], have, want, true
			}
			for i := 0; i < want; i++ {
				inner = append(inner, append(append([]int{}, paths[item]...), i))
			}
		}
		paths = inner
	}
	return nil, 0, 0, false
}

// listAt is offset list i of lists, nil when there is none.
func listAt(lists [][]uint32, i int) []uint32 {
	if i < len(lists) {
		return lists[i]
	}
	return nil
}

// entriesOf is the length of item of an offset list, -1 when the list does not give it.
func entriesOf(list []uint32, item int) int {
	if item+1 >= len(list) || list[item+1] < list[item] {
		return -1
	}
	return int(list[item+1] - list[item])
}

// wrapRagged is the *RaggedTensor[E] of the element type of values, over the parts given.
func wrapRagged(shape []int, offsets [][]uint32, values AnyTensor) AnyRaggedTensor {
	switch v := values.(type) {
	case *Tensor[bool]:
		return &RaggedTensor[bool]{shape, offsets, v}
	case *Tensor[uint8]:
		return &RaggedTensor[uint8]{shape, offsets, v}
	case *Tensor[int8]:
		return &RaggedTensor[int8]{shape, offsets, v}
	case *Tensor[uint16]:
		return &RaggedTensor[uint16]{shape, offsets, v}
	case *Tensor[int16]:
		return &RaggedTensor[int16]{shape, offsets, v}
	case *Tensor[Float16]:
		return &RaggedTensor[Float16]{shape, offsets, v}
	case *Tensor[BFloat16]:
		return &RaggedTensor[BFloat16]{shape, offsets, v}
	case *Tensor[Float8E4M3]:
		return &RaggedTensor[Float8E4M3]{shape, offsets, v}
	case *Tensor[Float8E5M2]:
		return &RaggedTensor[Float8E5M2]{shape, offsets, v}
	case *Tensor[uint32]:
		return &RaggedTensor[uint32]{shape, offsets, v}
	case *Tensor[int32]:
		return &RaggedTensor[int32]{shape, offsets, v}
	case *Tensor[uint64]:
		return &RaggedTensor[uint64]{shape, offsets, v}
	case *Tensor[int64]:
		return &RaggedTensor[int64]{shape, offsets, v}
	case *Tensor[float32]:
		return &RaggedTensor[float32]{shape, offsets, v}
	}
	return &RaggedTensor[float64]{shape, offsets, values.(*Tensor[float64])}
}

// RaggedOf builds the ragged value of a descriptor and its offsets over a values tensor, such as
// one a load of a ragged head filled. It fails when the parts do not make a ragged tensor.
func RaggedOf(descriptor RaggedType, offsets [][]uint32, values AnyTensor) (AnyRaggedTensor, error) {
	if values == nil || values.isNil() || values.Type().Element != descriptor.Element {
		return nil, fmt.Errorf("%s with these offsets has no values %v.", descriptor, values)
	}
	r := wrapRagged(append([]int{}, descriptor.Sizes...), offsets, values)
	if err := r.Validate(); err != nil {
		return nil, err
	}
	return r, nil
}

// RaggedFromBytes builds a ragged tensor of element and shape from its offsets and its elements
// as they travel: little-endian, row-major. The elements are copied; the offsets are not.
func RaggedFromBytes(element Tru, shape []int, offsets [][]uint32, elements []byte) (AnyRaggedTensor, error) {
	descriptor, err := NewRaggedType(element, shape...)
	if err != nil {
		return nil, err
	}
	if !descriptor.IsFixed() {
		return nil, errors.New("The shape of a ragged tensor value cannot have a free size.")
	}
	valuesShape, err := checkRaggedParts(descriptor, offsets)
	if err != nil {
		return nil, err
	}
	values, err := TensorFromBytes(TruPrimitive{Kind: descriptor.Element}, valuesShape, elements)
	if err != nil {
		return nil, err
	}
	return wrapRagged(descriptor.Sizes, offsets, values), nil
}

// AsRagged is value as a ragged tensor when it is one (a *RaggedTensor[E] that is not nil), and
// nil for anything else.
func AsRagged(value any) AnyRaggedTensor {
	r, ok := value.(AnyRaggedTensor)
	if !ok || r.isNil() {
		return nil
	}
	return r
}

// RaggedRegionValueError is the refusal of a ragged value as the Value of a region
// (PropertyRegionModified, SetPropertyRegion, the reply to GetPropertyRegion or GetLeaseRegion):
// "The value of a region is a tensor, not Ragged<Int32>[2,~]."
func RaggedRegionValueError(value AnyRaggedTensor) error {
	return parseErr("The value of a region is a tensor, not %s.", value)
}

// ValuesOf is the tensor a region of value addresses: the value itself when it is a tensor, its
// values tensor when it is a ragged value, nil otherwise; and how a region message names it,
// "Tensor<Int32>[4]" or "Ragged<Int32>[2,~] with values Tensor<Int32>[4]".
func ValuesOf(value any) (AnyTensor, string) {
	if t := AsTensor(value); t != nil {
		return t, t.String()
	}
	if r := AsRagged(value); r != nil {
		return r.ValuesTensor(), r.DescribeWithValues()
	}
	return nil, ""
}

// ---- the stored form --------------------------------------------------------------------------

// ComposeRagged is the ragged value as one binary value: its descriptor, its offsets and its
// elements, the bytes a connection sends for it.
func ComposeRagged(r AnyRaggedTensor) ([]byte, error) {
	if r == nil || r.isNil() {
		return nil, errors.New("There is no ragged tensor to compose.")
	}
	if err := r.Validate(); err != nil {
		return nil, err
	}
	meta := r.Type().Compose()
	content := r.ContentBytes()
	out := appendFramedHeader(make([]byte, 0, len(meta)+len(content)+9), IDTyped, len(meta)+len(content))
	return append(append(out, meta...), content...), nil
}

// ErrNotStoredRagged is what ParseStoredRagged answers for anything that is not one ragged
// tensor.
var ErrNotStoredRagged = errors.New("The bytes are not a stored ragged tensor.")

// ParseStoredRagged reads a ragged tensor from the bytes ComposeRagged gives: exactly one ragged
// value with a fixed descriptor that fills the array.
func ParseStoredRagged(data []byte) (AnyRaggedTensor, error) {
	if len(data) == 0 {
		return nil, ErrNotStoredRagged
	}
	tdu, err := ParseTdu(data, 0, len(data), Limits{})
	if err != nil || !tdu.Valid() || tdu.Identifier != IDTyped || tdu.TotalLength != len(data) {
		return nil, ErrNotStoredRagged
	}
	descriptor, ok := tdu.Metadata.(RaggedType)
	if !ok || !descriptor.IsFixed() {
		return nil, ErrNotStoredRagged
	}
	r, err := readRaggedContent(descriptor, tdu.Payload())
	if err != nil {
		return nil, ErrNotStoredRagged
	}
	return r, nil
}

// ---- heads ------------------------------------------------------------------------------------

// RaggedHead is what a TensorHead of a ragged value holds besides its values tensor: the ragged
// descriptor and the offsets (docs/tensor-ragged.md, "Heads").
type RaggedHead struct {
	// Descriptor is the ragged value's descriptor, every size fixed or ragged.
	Descriptor RaggedType
	// Offsets is the offsets, one list per ragged dimension, outermost first.
	Offsets [][]uint32
}

// ContentLength is the content length of the head's TDU: the bytes of the offsets.
func (h *RaggedHead) ContentLength() int {
	entries := 0
	for _, list := range h.Offsets {
		entries += len(list)
	}
	return entries * 4
}

// RaggedHeadOf is the head of a ragged value: a TensorHead of its values tensor whose Ragged
// holds the descriptor and the offsets. nil for no value and for a value with no elements, which
// has no head.
func RaggedHeadOf(r AnyRaggedTensor) *TensorHead {
	if r == nil || r.isNil() {
		return nil
	}
	head := HeadOf(r.ValuesTensor())
	if head == nil {
		return nil
	}
	descriptor := r.Type()
	head.Ragged = &RaggedHead{
		Descriptor: RaggedType{Element: descriptor.Element, Sizes: append([]int{}, descriptor.Sizes...)},
		Offsets:    r.OffsetLists(),
	}
	return head
}

// HeadOfValue is the head of a tensor or of a ragged value; nil for anything else and for a value
// with no elements.
func HeadOfValue(value any) *TensorHead {
	if r := AsRagged(value); r != nil {
		return RaggedHeadOf(r)
	}
	return HeadOf(AsTensor(value))
}

// ValueSizes are the bytes a tensor, a ragged value or a head of either is sized by: the bytes of
// its elements, and the bytes of its offsets, which a ragged value keeps inline as a head
// (docs/tensor-ragged.md, "Properties, heads and loading"). Both are 0 for anything else.
func ValueSizes(value any) (elements, offsets int64) {
	switch v := value.(type) {
	case *TensorHead:
		if v == nil {
			return 0, 0
		}
		if v.Ragged != nil {
			offsets = int64(v.Ragged.ContentLength())
		}
		return v.ByteLength(), offsets
	case AnyRaggedTensor:
		if v.isNil() {
			return 0, 0
		}
		return TensorByteLength(v.ValuesTensor()), int64(v.OffsetBytes())
	}
	return TensorByteLength(AsTensor(value)), 0
}

// NewRaggedHead builds the head of a ragged value from its descriptor and its offsets; it fails
// when they do not make a ragged value, or one with elements.
func NewRaggedHead(descriptor RaggedType, offsets [][]uint32) (*TensorHead, error) {
	if !descriptor.IsFixed() {
		return nil, errors.New("The shape of a ragged tensor value cannot have a free size.")
	}
	if err := checkRaggedSizes(descriptor.Sizes); err != nil {
		return nil, err
	}
	valuesShape, err := checkRaggedParts(descriptor, offsets)
	if err != nil {
		return nil, err
	}
	head, err := NewTensorHead(descriptor.Element, valuesShape...)
	if err != nil {
		return nil, err
	}
	descriptor.IsNullable = false
	head.Ragged = &RaggedHead{Descriptor: descriptor, Offsets: offsets}
	return head, nil
}

// readRaggedHead reads a TDU as a ragged head: a fixed ragged descriptor whose content is its
// offsets and nothing else, valid by rules 1 to 3, with at least one element. false for every
// other TDU, which the value parser then reads or refuses.
func readRaggedHead(tdu *ParsedTdu, descriptor RaggedType) (*TensorHead, bool, error) {
	if !descriptor.IsFixed() || tdu.PayloadLength == 0 {
		return nil, false, nil
	}
	content := tdu.Payload()
	layout, err := readOffsetLists(descriptor, content)
	if err != nil || layout.position != len(content) || layout.elements == 0 {
		return nil, false, nil
	}
	head, err := NewTensorHead(descriptor.Element, layout.valuesShape...)
	if err != nil {
		return nil, false, limitErr("%s is larger than this library can address.", descriptor)
	}
	descriptor.IsNullable = false
	head.Ragged = &RaggedHead{Descriptor: descriptor, Offsets: layout.offsetsOf(content)}
	return head, true, nil
}

// ---- declarations -----------------------------------------------------------------------------

// describeValueShape is how a shape-check message names a tensor or a ragged value, and its
// descriptor; ok is false for any other value.
func describeTensorValue(value any) (tensor *TensorType, ragged *RaggedType, ok bool) {
	if t := AsTensor(value); t != nil {
		d := t.Type()
		return &d, nil, true
	}
	if r := AsRagged(value); r != nil {
		d := r.Type()
		return nil, &d, true
	}
	return nil, nil, false
}

var raggedGoTypes = map[TruIdentifier]reflect.Type{
	TruBool: reflect.TypeOf((*RaggedTensor[bool])(nil)), TruUInt8: reflect.TypeOf((*RaggedTensor[uint8])(nil)),
	TruInt8: reflect.TypeOf((*RaggedTensor[int8])(nil)), TruUInt16: reflect.TypeOf((*RaggedTensor[uint16])(nil)),
	TruInt16: reflect.TypeOf((*RaggedTensor[int16])(nil)), TruUInt32: reflect.TypeOf((*RaggedTensor[uint32])(nil)),
	TruInt32: reflect.TypeOf((*RaggedTensor[int32])(nil)), TruFloat32: reflect.TypeOf((*RaggedTensor[float32])(nil)),
	TruUInt64: reflect.TypeOf((*RaggedTensor[uint64])(nil)), TruInt64: reflect.TypeOf((*RaggedTensor[int64])(nil)),
	TruFloat64: reflect.TypeOf((*RaggedTensor[float64])(nil)), TruFloat16: reflect.TypeOf((*RaggedTensor[Float16])(nil)),
	TruBFloat16:   reflect.TypeOf((*RaggedTensor[BFloat16])(nil)),
	TruFloat8E4M3: reflect.TypeOf((*RaggedTensor[Float8E4M3])(nil)),
	TruFloat8E5M2: reflect.TypeOf((*RaggedTensor[Float8E5M2])(nil)),
}

// RaggedElementOf is the element type of a Go ragged tensor type (*RaggedTensor[int32] is
// Int32); false for every other type.
func RaggedElementOf(t reflect.Type) (TruIdentifier, bool) {
	for id, goType := range raggedGoTypes {
		if goType == t {
			return id, true
		}
	}
	return 0, false
}
