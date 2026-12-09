package data

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"reflect"
	"strconv"
	"strings"
	"unsafe"
)

// Tensors: an element type, a shape and the elements in row-major (C) order.
//
// On the wire a tensor is one descriptor (TensorType) and one contiguous block of little-endian
// elements. In Go it is a *Tensor[E], whose elements are a slice of the element's Go type:
//
//	weights := &data.Tensor[float32]{Shape: []int{2, 3}, Data: []float32{0.5, 0.25, 1, 2, 3, 4}}
//
// A received tensor decodes to the *Tensor[E] of its element type, with its own elements.

const (
	// Free is the size of a dimension a declaration leaves open: T.Tensor(T.F32, Free, 768).
	Free = -1
	// MaximumTensorRank is the highest rank a tensor can have.
	MaximumTensorRank = 8

	anyRank  = 0xFF
	freeSize = 0xFFFF_FFFF
)

var tensorElementSizes = map[TruIdentifier]int{
	TruBool: 1, TruUInt8: 1, TruInt8: 1, TruUInt16: 2, TruInt16: 2, TruUInt32: 4, TruInt32: 4,
	TruFloat32: 4, TruUInt64: 8, TruInt64: 8, TruFloat64: 8, TruFloat16: 2, TruBFloat16: 2,
	TruFloat8E4M3: 1, TruFloat8E5M2: 1,
}

// TensorElementSize is the number of bytes of one element of a tensor element type, or 0 when
// id is not one.
func TensorElementSize(id TruIdentifier) int { return tensorElementSizes[id] }

// TensorType is the Tru of a tensor: an element type and a shape. Sizes has one entry per
// dimension, Free for a size the declaration leaves open; AnyRank is a declaration that accepts
// every rank. The descriptor of a value has every size fixed.
type TensorType struct {
	Element    TruIdentifier
	Sizes      []int
	AnyRank    bool
	IsNullable bool
}

// NewTensorType builds the descriptor of a tensor of element with the given sizes (Free for an
// open one). No sizes at all is rank 0, a single element.
func NewTensorType(element Tru, sizes ...int) (TensorType, error) {
	id, err := tensorElementOf(element)
	if err != nil {
		return TensorType{}, err
	}
	if len(sizes) > MaximumTensorRank {
		return TensorType{}, fmt.Errorf("A tensor has at most %d dimensions; received %d.", MaximumTensorRank, len(sizes))
	}
	for _, size := range sizes {
		if size != Free && (size < 0 || uint64(size) >= freeSize) {
			return TensorType{}, fmt.Errorf("Invalid tensor size %d.", size)
		}
	}
	return TensorType{Element: id, Sizes: append([]int{}, sizes...)}, nil
}

func tensorElementOf(element Tru) (TruIdentifier, error) {
	p, ok := element.(TruPrimitive)
	if !ok {
		return 0, fmt.Errorf("%v is not a tensor element type.", element)
	}
	if p.IsNullable {
		return 0, errors.New("A tensor element type cannot be nullable.")
	}
	if TensorElementSize(p.Kind) == 0 {
		return 0, fmt.Errorf("%s is not a tensor element type.", p.Kind)
	}
	return p.Kind, nil
}

func (t TensorType) Identifier() TruIdentifier { return TruTensor }
func (t TensorType) Nullable() bool            { return t.IsNullable }
func (t TensorType) WithNullable(n bool) Tru   { t.IsNullable = n; return t }
func (t TensorType) Compose() []byte           { b, _ := t.appendTo(nil, nil); return b }

// Rank is the number of dimensions, or -1 when the declaration accepts any rank.
func (t TensorType) Rank() int {
	if t.AnyRank {
		return -1
	}
	return len(t.Sizes)
}

// ElementSize is the number of bytes of one element.
func (t TensorType) ElementSize() int { return TensorElementSize(t.Element) }

// IsFixed reports a known rank with no free size, as in the descriptor of a value.
func (t TensorType) IsFixed() bool {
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

// ContentLength is the byte length of the elements of a value with this descriptor; false when
// the descriptor is not fixed or the length does not fit an int.
func (t TensorType) ContentLength() (int, bool) {
	if !t.IsFixed() {
		return 0, false
	}
	total := uint64(t.ElementSize())
	for _, size := range t.Sizes {
		if size != 0 && total > math.MaxInt64/uint64(size) {
			return 0, false
		}
		total *= uint64(size)
	}
	if total > math.MaxInt {
		return 0, false
	}
	return int(total), true
}

// Match is an exact structural comparison, ignoring nullability: a free size equals only a
// free size. Whether a declaration admits a value is Accepts.
func (t TensorType) Match(o Tru) bool {
	other, ok := o.(TensorType)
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

// Accepts reports whether this declaration accepts a value with the descriptor value: equal
// element types, an equal rank or a free one, and every size equal or free.
func (t TensorType) Accepts(value TensorType) bool {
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
		if size != Free && size != value.Sizes[i] {
			return false
		}
	}
	return true
}

// extents is how an offset or a size reads in a message: as it was given.
func extents(values []int) string {
	parts := make([]string, len(values))
	for i, v := range values {
		parts[i] = strconv.Itoa(v)
	}
	return "[" + strings.Join(parts, ",") + "]"
}

// String is the descriptor as every Esiur library writes it: Tensor<Float32>[*,768].
func (t TensorType) String() string {
	shape := ""
	if !t.AnyRank {
		shape = strings.ReplaceAll(extents(t.Sizes), strconv.Itoa(Free), "*")
	}
	return "Tensor<" + t.Element.String() + ">" + shape + nullSuffix(t.IsNullable)
}

func (t TensorType) appendTo(b []byte, _ NameOf) ([]byte, error) {
	b = append(b, truHeader(TruTensor, t.IsNullable), byte(t.Element))
	if t.AnyRank {
		return append(b, anyRank), nil
	}
	b = append(b, byte(len(t.Sizes)))
	for _, size := range t.Sizes {
		if size == Free {
			b = binary.LittleEndian.AppendUint32(b, freeSize)
		} else {
			b = binary.LittleEndian.AppendUint32(b, uint32(size))
		}
	}
	return b, nil
}

// parseTensorType reads the element, the rank and the sizes that follow a tensor's header byte
// at start.
func parseTensorType(data []byte, start, ends int, nullable bool, depth, maxDepth int) (Tru, int, error) {
	// The element is a sub-type, one level below the tensor.
	if err := ensureTypeMetadataDepth(depth+1, maxDepth); err != nil {
		return nil, 0, err
	}
	if ends-start < 3 {
		return nil, 0, parseErr("Truncated tensor type descriptor.")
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
		return TensorType{Element: TruIdentifier(element), AnyRank: true, IsNullable: nullable}, 3, nil
	}
	if rank > MaximumTensorRank {
		return nil, 0, parseErr("Tensor rank %d exceeds the maximum of %d.", rank, MaximumTensorRank)
	}
	if ends-(start+3) < rank*4 {
		return nil, 0, parseErr("Truncated tensor type descriptor.")
	}
	sizes := make([]int, rank)
	for i := range sizes {
		size := le32(data[start+3+i*4:])
		if size == freeSize {
			sizes[i] = Free
		} else {
			sizes[i] = int(size)
		}
	}
	return TensorType{Element: TruIdentifier(element), Sizes: sizes, IsNullable: nullable}, 3 + rank*4, nil
}

// Tensor declares a tensor of element with the given sizes (Free for an open one); it panics on
// an element type or a shape a tensor cannot have.
func (TruTypes) Tensor(element Tru, sizes ...int) TensorType {
	t, err := NewTensorType(element, sizes...)
	if err != nil {
		panic(err)
	}
	return t
}

// AnyTensor declares a tensor of element of any rank and shape.
func (TruTypes) AnyTensor(element Tru) TensorType {
	id, err := tensorElementOf(element)
	if err != nil {
		panic(err)
	}
	return TensorType{Element: id, AnyRank: true}
}

// ParseTensorType reads a descriptor as it is written: "Tensor<Float32>[*,768]", or without the
// wrapper, "Float32[2,3]". No brackets at all accepts any rank; a trailing "?" is nullable.
func ParseTensorType(text string) (TensorType, error) {
	bad := func() (TensorType, error) {
		return TensorType{}, fmt.Errorf("%q is not a tensor type such as Tensor<Float32>[*,768].", text)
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
	if strings.HasPrefix(s, "Tensor<") && strings.HasSuffix(s, ">") {
		s = s[len("Tensor<") : len(s)-1]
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
		return TensorType{Element: element, AnyRank: true, IsNullable: nullable}, nil
	}
	var sizes []int
	if strings.TrimSpace(shape) != "" {
		for _, part := range strings.Split(shape, ",") {
			part = strings.TrimSpace(part)
			if part == "*" {
				sizes = append(sizes, Free)
				continue
			}
			n, err := strconv.Atoi(part)
			if err != nil || n < 0 {
				return bad()
			}
			sizes = append(sizes, n)
		}
	}
	t, err := NewTensorType(TruPrimitive{Kind: element}, sizes...)
	if err != nil {
		return TensorType{}, err
	}
	t.IsNullable = nullable
	return t, nil
}

// Float16 is an IEEE 754 half-precision number, kept as its 16 bits. It exists only as a tensor
// element type.
type Float16 uint16

// Float32 is the exact value of h.
func (h Float16) Float32() float32 {
	sign := uint32(h>>15) << 31
	exponent := uint32(h>>10) & 0x1F
	fraction := uint32(h) & 0x3FF
	switch exponent {
	case 0:
		f := float32(fraction) / (1 << 24) // zero or subnormal
		if sign != 0 {
			return -f
		}
		return f
	case 0x1F:
		return math.Float32frombits(sign | 0x7F800000 | fraction<<13)
	}
	return math.Float32frombits(sign | (exponent+112)<<23 | fraction<<13)
}

// Float16From rounds f to the nearest half-precision number, ties to even.
func Float16From(f float32) Float16 {
	bits := math.Float32bits(f)
	sign := uint16(bits>>16) & 0x8000
	exponent := int(bits>>23) & 0xFF
	fraction := bits & 0x7FFFFF
	if exponent == 0xFF {
		if fraction == 0 {
			return Float16(sign | 0x7C00)
		}
		payload := uint16(fraction >> 13)
		if payload == 0 {
			payload = 0x200
		}
		return Float16(sign | 0x7C00 | payload)
	}
	e := exponent - 127 + 15
	if e >= 0x1F {
		return Float16(sign | 0x7C00)
	}
	if e <= 0 {
		if e < -10 || exponent == 0 {
			return Float16(sign)
		}
		fraction |= 0x800000
		shift := uint(14 - e)
		half := fraction >> shift
		rest := fraction & (1<<shift - 1)
		middle := uint32(1) << (shift - 1)
		if rest > middle || (rest == middle && half&1 == 1) {
			half++
		}
		return Float16(sign | uint16(half))
	}
	half := uint32(e)<<10 | fraction>>13
	rest := fraction & 0x1FFF
	if rest > 0x1000 || (rest == 0x1000 && half&1 == 1) {
		half++ // may carry into the exponent, up to infinity
	}
	return Float16(sign | uint16(half))
}

// BFloat16 is the bfloat16 number of machine learning, kept as its 16 bits: the upper half of
// the bits of a float32, so it has the range of a float32 and 8 bits of precision. It exists only
// as a tensor element type; arithmetic is done on its Float32 value.
type BFloat16 uint16

// Float32 is the exact value of b.
func (b BFloat16) Float32() float32 { return math.Float32frombits(uint32(b) << 16) }

// BFloat16From rounds f to the nearest bfloat16, ties to even; a value too large becomes an
// infinity of its sign. A NaN stays a NaN of its sign and keeps the top 7 bits of its payload
// (the lowest is set when those are all zero).
func BFloat16From(f float32) BFloat16 {
	bits := math.Float32bits(f)
	if bits&0x7F800000 == 0x7F800000 && bits&0x7FFFFF != 0 {
		nan := uint16(bits >> 16)
		if nan&0x7F == 0 {
			nan |= 1
		}
		return BFloat16(nan)
	}
	// A carry out of the fraction increments the exponent, which is the right result, up to
	// infinity; subnormals round the same way.
	rest := bits & 0xFFFF
	result := bits >> 16
	if rest > 0x8000 || (rest == 0x8000 && result&1 == 1) {
		result++
	}
	return BFloat16(result)
}

// BFloat16FromFloat64 rounds f to the nearest bfloat16, ties to even, once: not through a
// float32, which would round twice. A NaN keeps its sign and the top 7 bits of its fraction, the
// lowest set when those are all zero.
func BFloat16FromFloat64(f float64) BFloat16 {
	if math.IsNaN(f) {
		// The sign and the top 7 bits of the fraction; the lowest is set when those are zero.
		bits := math.Float64bits(f)
		payload := uint16(bits>>45) & 0x7F
		if payload == 0 {
			payload = 1
		}
		return BFloat16(uint16(bits>>48)&0x8000 | 0x7F80 | payload)
	}
	single := float32(f)
	// Where the float32 is inexact, it is replaced by the value truncated toward zero with its
	// last bit set (round to odd), which leaves the rounding to bfloat16 correct.
	if float64(single) != f {
		bits := math.Float32bits(single)
		if math.Abs(float64(single)) > math.Abs(f) {
			bits--
		}
		single = math.Float32frombits(bits | 1)
	}
	return BFloat16From(single)
}

// Float8E4M3 is the E4M3 number of the OCP 8-bit floating point specification (PyTorch and
// ml_dtypes float8_e4m3fn), kept as its 8 bits: 1 sign bit, 4 exponent bits with bias 7 and 3
// fraction bits. It has no infinities; S.1111.111 is its only NaN, and its largest finite value
// is 448. It exists only as a tensor element type; arithmetic is done on its Float32 value.
type Float8E4M3 uint8

// Float32 is the exact value of f: exponent 0 is the subnormal m × 2^-9, exponents 1 to 15 are
// (1 + m/8) × 2^(e-7), and S.1111.111 is the quiet NaN of float32 with the sign S.
func (f Float8E4M3) Float32() float32 {
	sign := uint32(f&0x80) << 24
	exponent := int(f>>3) & 0xF
	fraction := float64(f & 0x7)
	if exponent == 0xF && f&0x7 == 0x7 {
		return math.Float32frombits(sign | 0x7FC00000)
	}
	var magnitude float64
	if exponent == 0 {
		magnitude = math.Ldexp(fraction, -9)
	} else {
		magnitude = math.Ldexp(8+fraction, exponent-10)
	}
	return math.Float32frombits(sign | math.Float32bits(float32(magnitude)))
}

// Float8E4M3From narrows f to the nearest E4M3 number by the default rule of
// Float8E4M3FromFloat64: an overflow is NaN. A float32 widens to a float64 exactly, so it rounds
// once; for saturation, call Float8E4M3FromFloat64(float64(f), true).
func Float8E4M3From(f float32) Float8E4M3 { return Float8E4M3FromFloat64(float64(f), false) }

// Float8E4M3FromFloat64 narrows f to the nearest E4M3 number, ties to even, once: from the
// float64 directly, never through a float32 or a float16, which would round twice
// (docs/tensor-quantized.md, "Narrowing").
//
// A magnitude above 464, and an infinity, overflows: to the NaN of its sign (0x7F, 0xFF) by
// default, the OCP non-saturating mode; to ±448 (0x7E, 0xFE) with saturate. 464 itself rounds to
// 448. A magnitude of 2^-10 or below is a zero of its sign. A NaN is the NaN of its sign, whatever
// its payload and with or without saturate.
func Float8E4M3FromFloat64(f float64, saturate bool) Float8E4M3 {
	sign := Float8E4M3(math.Float64bits(f)>>56) & 0x80
	if math.IsNaN(f) {
		return sign | 0x7F
	}
	magnitude := math.Abs(f)
	switch {
	case magnitude == 0:
		return sign
	case magnitude > 464:
		if saturate {
			return sign | 0x7E
		}
		return sign | 0x7F
	case magnitude < 0x1p-6:
		// A count of 2^-9 units; one that rounds up to 8 is the smallest normal number, which is
		// the same bits.
		return sign | Float8E4M3(math.RoundToEven(magnitude*512))
	}
	// A normal number: scaling by a power of two is exact, and the significand lands in [8, 16].
	_, exponent := math.Frexp(magnitude)
	exponent--
	significand := int(math.RoundToEven(math.Ldexp(magnitude, 3-exponent)))
	if significand == 16 {
		significand = 8
		exponent++
	}
	return sign | Float8E4M3((exponent+7)<<3) | Float8E4M3(significand-8)
}

// Float8E5M2 is the E5M2 number of the OCP 8-bit floating point specification (PyTorch and
// ml_dtypes float8_e5m2), kept as its 8 bits: the upper byte of an IEEE 754 binary16, with 1 sign
// bit, 5 exponent bits with bias 15 and 2 fraction bits. Its largest finite value is 57344. It
// exists only as a tensor element type; arithmetic is done on its Float32 value.
type Float8E5M2 uint8

// Float32 is the exact value of f: the value of the binary16 whose upper byte it is. A NaN keeps
// its sign and payload, as Float16.Float32 keeps them.
func (f Float8E5M2) Float32() float32 { return Float16(uint16(f) << 8).Float32() }

// Float8E5M2From narrows f to the nearest E5M2 number by the default rule of
// Float8E5M2FromFloat64: an overflow is an infinity. A float32 widens to a float64 exactly, so it
// rounds once; for saturation, call Float8E5M2FromFloat64(float64(f), true).
func Float8E5M2From(f float32) Float8E5M2 { return Float8E5M2FromFloat64(float64(f), false) }

// Float8E5M2FromFloat64 narrows f to the nearest E5M2 number, ties to even, once: from the
// float64 directly, never through a float32 or a float16, which would round twice
// (docs/tensor-quantized.md, "Narrowing").
//
// A magnitude of 61440 or more (halfway between 57344 and 2^16) overflows: to the infinity of its
// sign (0x7C, 0xFC) by default; to ±57344 (0x7B, 0xFB) with saturate, which also clamps an
// infinity. A magnitude of 2^-17 or below is a zero of its sign. A NaN is the quiet NaN of its
// sign (0x7E, 0xFE), whatever its payload and with or without saturate.
func Float8E5M2FromFloat64(f float64, saturate bool) Float8E5M2 {
	sign := Float8E5M2(math.Float64bits(f)>>56) & 0x80
	if math.IsNaN(f) {
		return sign | 0x7E
	}
	magnitude := math.Abs(f)
	switch {
	case magnitude == 0:
		return sign
	case magnitude >= 61440:
		if saturate {
			return sign | 0x7B
		}
		return sign | 0x7C
	case magnitude < 0x1p-14:
		// A count of 2^-16 units; one that rounds up to 4 is the smallest normal number, which is
		// the same bits.
		return sign | Float8E5M2(math.RoundToEven(magnitude*65536))
	}
	// A normal number: scaling by a power of two is exact, and the significand lands in [4, 8].
	_, exponent := math.Frexp(magnitude)
	exponent--
	significand := int(math.RoundToEven(math.Ldexp(magnitude, 2-exponent)))
	if significand == 8 {
		significand = 4
		exponent++
	}
	return sign | Float8E5M2((exponent+15)<<2) | Float8E5M2(significand-4)
}

// TensorElement is the Go types of a tensor's elements, one for each element type.
type TensorElement interface {
	bool | uint8 | int8 | uint16 | int16 | uint32 | int32 | float32 | uint64 | int64 | float64 | Float16 | BFloat16 |
		Float8E4M3 | Float8E5M2
}

func elementOf[E TensorElement]() TruIdentifier {
	var zero E
	switch any(zero).(type) {
	case bool:
		return TruBool
	case uint8:
		return TruUInt8
	case int8:
		return TruInt8
	case uint16:
		return TruUInt16
	case int16:
		return TruInt16
	case uint32:
		return TruUInt32
	case int32:
		return TruInt32
	case float32:
		return TruFloat32
	case uint64:
		return TruUInt64
	case int64:
		return TruInt64
	case float64:
		return TruFloat64
	case Float16:
		return TruFloat16
	case BFloat16:
		return TruBFloat16
	case Float8E4M3:
		return TruFloat8E4M3
	case Float8E5M2:
		return TruFloat8E5M2
	}
	// The union makes this unreachable; a type added to it without a case is reported here,
	// never taken for another element type.
	panic(fmt.Sprintf("esiur: %T has no tensor element type", zero))
}

// Tensor is a block of numbers: a shape, and the elements in row-major order. Shape has the
// size of each dimension and is empty for a rank-0 tensor, which has one element; Data has
// product(Shape) elements. The element type on the wire is the one of E.
//
// Tensors are used through pointers: a *Tensor[float32] is what composes as a tensor, and what a
// received Tensor<Float32> decodes to.
type Tensor[E TensorElement] struct {
	Shape []int
	Data  []E
}

// AnyTensor is a tensor of any element type: every *Tensor[E]. It is what a tensor is where its
// element type is not known in advance, as in a dynamic value or a proxy's property.
type AnyTensor interface {
	// Type is the descriptor of this value: its element type and its shape, every size fixed.
	Type() TensorType
	// Rank is the number of dimensions.
	Rank() int
	// Len is the number of elements.
	Len() int
	String() string
	// Validate reports a shape a tensor cannot have, or one the elements do not fill.
	Validate() error
	// Bytes is a copy of the elements as they travel: little-endian, row-major, no padding.
	Bytes() []byte
	// Clone is a tensor with its own copy of the elements.
	Clone() AnyTensor
	// SameBuffer is a new tensor object over the same elements.
	SameBuffer() AnyTensor
	// CopyRegion copies a rectangular part into a new tensor of shape size. offset and size
	// have one entry per dimension; a size of 0 is a region without elements.
	CopyRegion(offset, size []int) (AnyTensor, error)
	// AssignRegion assigns the elements of a region into this tensor at the region's offset.
	// Nothing outside the region changes, and the shape never does.
	AssignRegion(region TensorRegion) error
	isNil() bool
}

// NewTensor builds a tensor of shape over data, which is not copied; it fails when the elements
// do not fill the shape.
func NewTensor[E TensorElement](shape []int, data []E) (*Tensor[E], error) {
	if shape == nil {
		shape = []int{}
	}
	if data == nil {
		data = []E{}
	}
	t := &Tensor[E]{Shape: shape, Data: data}
	if err := t.Validate(); err != nil {
		return nil, err
	}
	return t, nil
}

// MustTensor is NewTensor that panics on a shape the elements do not fill.
func MustTensor[E TensorElement](shape []int, data []E) *Tensor[E] {
	t, err := NewTensor(shape, data)
	if err != nil {
		panic(err)
	}
	return t
}

// TensorData is the elements of value when it is a *Tensor[E]: the way to read a tensor that
// arrived as a dynamic value, such as a proxy's property.
//
//	weights, ok := data.TensorData[float32](model.Value("weights"))
func TensorData[E TensorElement](value any) ([]E, bool) {
	t, ok := value.(*Tensor[E])
	if !ok || t == nil {
		return nil, false
	}
	return t.Data, true
}

func (t *Tensor[E]) isNil() bool { return t == nil }

func (t *Tensor[E]) Type() TensorType {
	return TensorType{Element: elementOf[E](), Sizes: t.Shape}
}

func (t *Tensor[E]) Rank() int      { return len(t.Shape) }
func (t *Tensor[E]) Len() int       { return len(t.Data) }
func (t *Tensor[E]) String() string { return t.Type().String() }

func (t *Tensor[E]) Validate() error {
	if len(t.Shape) > MaximumTensorRank {
		return fmt.Errorf("A tensor has at most %d dimensions; received %d.", MaximumTensorRank, len(t.Shape))
	}
	count := uint64(1)
	for _, size := range t.Shape {
		if size < 0 || uint64(size) >= freeSize {
			return fmt.Errorf("Invalid tensor size %d.", size)
		}
		if size != 0 && count > math.MaxInt64/uint64(size) {
			return fmt.Errorf("A tensor of shape %s is too large.", extents(t.Shape))
		}
		count *= uint64(size)
	}
	if count != uint64(len(t.Data)) {
		return fmt.Errorf("A tensor of shape %s has %d elements; the data has %d.", extents(t.Shape), count, len(t.Data))
	}
	return nil
}

func put16[E ~uint16 | ~int16](values []E) []byte {
	out := make([]byte, 2*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint16(out[2*i:], uint16(v))
	}
	return out
}

func put32[E ~uint32 | ~int32](values []E) []byte {
	out := make([]byte, 4*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint32(out[4*i:], uint32(v))
	}
	return out
}

func put64[E ~uint64 | ~int64](values []E) []byte {
	out := make([]byte, 8*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint64(out[8*i:], uint64(v))
	}
	return out
}

// littleEndianHost reports a host whose integers and floats are stored little-endian, as the
// elements of a tensor travel.
var littleEndianHost = func() bool {
	probe := uint16(1)
	return *(*byte)(unsafe.Pointer(&probe)) == 1
}()

// copyElements is a new slice of the n elements whose bytes are b, in one copy of the bytes:
// valid for one-byte elements on every host, and for wider ones where the host is
// little-endian. Decoding element by element is about three times slower for a tensor of a few
// MiB (BenchmarkDecodeTensor).
func copyElements[E any](b []byte, n int) []E {
	out := make([]E, n)
	if n > 0 {
		copy(unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(out))), len(b)), b)
	}
	return out
}

func get16[E ~uint16 | ~int16](b []byte) []E {
	if littleEndianHost {
		return copyElements[E](b, len(b)/2)
	}
	out := make([]E, len(b)/2)
	for i := range out {
		out[i] = E(le16(b[2*i:]))
	}
	return out
}

func get32[E ~uint32 | ~int32](b []byte) []E {
	if littleEndianHost {
		return copyElements[E](b, len(b)/4)
	}
	out := make([]E, len(b)/4)
	for i := range out {
		out[i] = E(le32(b[4*i:]))
	}
	return out
}

func get64[E ~uint64 | ~int64](b []byte) []E {
	if littleEndianHost {
		return copyElements[E](b, len(b)/8)
	}
	out := make([]E, len(b)/8)
	for i := range out {
		out[i] = E(le64(b[8*i:]))
	}
	return out
}

func (t *Tensor[E]) Bytes() []byte {
	switch d := any(t.Data).(type) {
	case []bool:
		out := make([]byte, len(d))
		for i, v := range d {
			if v {
				out[i] = 1
			}
		}
		return out
	case []uint8:
		return append([]byte{}, d...)
	case []Float8E4M3:
		out := make([]byte, len(d))
		for i, v := range d {
			out[i] = byte(v)
		}
		return out
	case []Float8E5M2:
		out := make([]byte, len(d))
		for i, v := range d {
			out[i] = byte(v)
		}
		return out
	case []int8:
		out := make([]byte, len(d))
		for i, v := range d {
			out[i] = byte(v)
		}
		return out
	case []uint16:
		return put16(d)
	case []int16:
		return put16(d)
	case []Float16:
		return put16(d)
	case []BFloat16:
		return put16(d)
	case []uint32:
		return put32(d)
	case []int32:
		return put32(d)
	case []uint64:
		return put64(d)
	case []int64:
		return put64(d)
	case []float32:
		out := make([]byte, 4*len(d))
		for i, v := range d {
			binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(v))
		}
		return out
	case []float64:
		out := make([]byte, 8*len(d))
		for i, v := range d {
			binary.LittleEndian.PutUint64(out[8*i:], math.Float64bits(v))
		}
		return out
	}
	return nil
}

// TensorFromBytes builds a tensor of element and shape from its elements as they travel:
// little-endian, row-major. The result is the *Tensor[E] of the element type, with its own copy
// of the elements; a Bool element is true for every byte that is not 0.
func TensorFromBytes(element Tru, shape []int, b []byte) (AnyTensor, error) {
	descriptor, err := NewTensorType(element, shape...)
	if err != nil {
		return nil, err
	}
	if !descriptor.IsFixed() {
		return nil, errors.New("The shape of a tensor value cannot have a free size.")
	}
	width := descriptor.ElementSize()
	if len(b)%width != 0 {
		return nil, fmt.Errorf("%d bytes is not a whole number of %s elements.", len(b), descriptor.Element)
	}
	if length, ok := descriptor.ContentLength(); !ok || length != len(b) {
		return nil, fmt.Errorf("A tensor of shape %s does not have %d elements.", extents(descriptor.Sizes), len(b)/width)
	}
	return decodeTensor(descriptor.Element, descriptor.Sizes, b), nil
}

// decodeTensor reads elements that are known to fill shape.
func decodeTensor(element TruIdentifier, shape []int, b []byte) AnyTensor {
	switch element {
	case TruBool:
		d := make([]bool, len(b))
		for i, v := range b {
			d[i] = v != 0
		}
		return &Tensor[bool]{shape, d}
	case TruUInt8:
		return &Tensor[uint8]{shape, append([]byte{}, b...)}
	case TruFloat8E4M3:
		return &Tensor[Float8E4M3]{shape, copyElements[Float8E4M3](b, len(b))}
	case TruFloat8E5M2:
		return &Tensor[Float8E5M2]{shape, copyElements[Float8E5M2](b, len(b))}
	case TruInt8:
		return &Tensor[int8]{shape, copyElements[int8](b, len(b))}
	case TruUInt16:
		return &Tensor[uint16]{shape, get16[uint16](b)}
	case TruInt16:
		return &Tensor[int16]{shape, get16[int16](b)}
	case TruFloat16:
		return &Tensor[Float16]{shape, get16[Float16](b)}
	case TruBFloat16:
		return &Tensor[BFloat16]{shape, get16[BFloat16](b)}
	case TruUInt32:
		return &Tensor[uint32]{shape, get32[uint32](b)}
	case TruInt32:
		return &Tensor[int32]{shape, get32[int32](b)}
	case TruUInt64:
		return &Tensor[uint64]{shape, get64[uint64](b)}
	case TruInt64:
		return &Tensor[int64]{shape, get64[int64](b)}
	case TruFloat32:
		if littleEndianHost {
			return &Tensor[float32]{shape, copyElements[float32](b, len(b)/4)}
		}
		d := make([]float32, len(b)/4)
		for i := range d {
			d[i] = math.Float32frombits(le32(b[4*i:]))
		}
		return &Tensor[float32]{shape, d}
	}
	if littleEndianHost {
		return &Tensor[float64]{shape, copyElements[float64](b, len(b)/8)}
	}
	d := make([]float64, len(b)/8)
	for i := range d {
		d[i] = math.Float64frombits(le64(b[8*i:]))
	}
	return &Tensor[float64]{shape, d}
}

// Copy is a tensor with its own copy of the elements.
func (t *Tensor[E]) Copy() *Tensor[E] {
	return &Tensor[E]{Shape: append([]int{}, t.Shape...), Data: append([]E{}, t.Data...)}
}

func (t *Tensor[E]) Clone() AnyTensor      { return t.Copy() }
func (t *Tensor[E]) SameBuffer() AnyTensor { return &Tensor[E]{Shape: t.Shape, Data: t.Data} }

// TensorsEqual reports the same element type, shape and elements (compared as bits, so a NaN
// equals itself).
func TensorsEqual(a, b AnyTensor) bool {
	if a == nil || b == nil || a.isNil() || b.isNil() {
		return (a == nil || a.isNil()) && (b == nil || b.isNil())
	}
	return a.Type().Match(b.Type()) && string(a.Bytes()) == string(b.Bytes())
}

// RegionFits reports whether a region of size at offset lies inside shape in every dimension.
func RegionFits(shape, offset, size []int) bool {
	if len(offset) != len(shape) || len(size) != len(shape) {
		return false
	}
	for i, whole := range shape {
		start, extent := offset[i], size[i]
		if start < 0 || extent < 0 || extent > whole || start > whole-extent {
			return false
		}
	}
	return true
}

// DescribeMissingRegion is the end of the sentence every library says for a region a tensor
// does not have: "has no region of size [1,4] at offset [1,0]".
func DescribeMissingRegion(offset, size []int) string {
	return "has no region of size " + extents(size) + " at offset " + extents(offset)
}

// regionRuns calls visit for each contiguous run of a region in row-major order: where the run
// starts in the whole tensor, where it starts in the region, and its number of elements.
// Dimensions the region covers whole are merged into the run. The region must fit the shape.
func regionRuns(shape, offset, size []int, visit func(wholeStart, regionStart, count int)) {
	rank := len(shape)
	for _, extent := range size {
		if extent == 0 {
			return
		}
	}
	if rank == 0 {
		visit(0, 0, 1)
		return
	}
	// The run starts at the last dimension the region does not cover whole.
	run := rank - 1
	for run > 0 && offset[run] == 0 && size[run] == shape[run] {
		run--
	}
	inner := 1
	for _, extent := range shape[run+1:] {
		inner *= extent
	}
	count := size[run] * inner
	index := make([]int, run)
	regionStart := 0
	for {
		start := 0
		for i := 0; i < run; i++ {
			start = start*shape[i] + offset[i] + index[i]
		}
		start = (start*shape[run] + offset[run]) * inner
		visit(start, regionStart, count)
		regionStart += count
		dimension := run - 1
		for dimension >= 0 {
			index[dimension]++
			if index[dimension] < size[dimension] {
				break
			}
			index[dimension] = 0
			dimension--
		}
		if dimension < 0 {
			return
		}
	}
}

func (t *Tensor[E]) CopyRegion(offset, size []int) (AnyTensor, error) {
	if err := t.Validate(); err != nil {
		return nil, err
	}
	if !RegionFits(t.Shape, offset, size) {
		return nil, fmt.Errorf("%s %s.", t, DescribeMissingRegion(offset, size))
	}
	count := 1
	for _, extent := range size {
		count *= extent
	}
	out := make([]E, count)
	regionRuns(t.Shape, offset, size, func(whole, region, length int) {
		copy(out[region:region+length], t.Data[whole:])
	})
	return &Tensor[E]{Shape: append([]int{}, size...), Data: out}, nil
}

// TensorRegion is a rectangular part of a tensor: where it starts, one entry per dimension, and
// its elements, whose shape is the size of the region. It is what a PropertyRegionModified
// notification carries.
type TensorRegion struct {
	Offset []int
	Value  AnyTensor
}

// NewTensorRegion checks that offset places value: one non-negative entry per dimension.
func NewTensorRegion(offset []int, value AnyTensor) (TensorRegion, error) {
	if value == nil || value.isNil() {
		return TensorRegion{}, errors.New("A region needs the tensor of its elements.")
	}
	if len(offset) != value.Rank() {
		return TensorRegion{}, fmt.Errorf("An offset of %d dimensions does not place %s.", len(offset), value)
	}
	for _, start := range offset {
		if start < 0 {
			return TensorRegion{}, errors.New("An offset cannot be negative.")
		}
	}
	return TensorRegion{Offset: append([]int{}, offset...), Value: value}, nil
}

// Size is the extent of the region in each dimension: the shape of its elements.
func (r TensorRegion) Size() []int { return r.Value.Type().Sizes }

// FitsInto reports whether the region lies inside whole and has its element type.
func (r TensorRegion) FitsInto(whole AnyTensor) bool {
	if whole == nil || whole.isNil() || r.Value == nil || r.Value.isNil() {
		return false
	}
	mine, theirs := r.Value.Type(), whole.Type()
	return mine.Element == theirs.Element && RegionFits(theirs.Sizes, r.Offset, mine.Sizes)
}

func (r TensorRegion) String() string { return r.Value.String() + " at " + extents(r.Offset) }

func (t *Tensor[E]) AssignRegion(region TensorRegion) error {
	if region.Value == nil || region.Value.isNil() {
		return errors.New("A region needs the tensor of its elements.")
	}
	elements, ok := region.Value.(*Tensor[E])
	if !ok {
		return fmt.Errorf("%s cannot take a region of %s: the element type of a tensor is never converted.", t, region.Value.Type().Element)
	}
	if err := t.Validate(); err != nil {
		return err
	}
	if err := elements.Validate(); err != nil {
		return err
	}
	if !RegionFits(t.Shape, region.Offset, elements.Shape) {
		return fmt.Errorf("%s %s.", t, DescribeMissingRegion(region.Offset, elements.Shape))
	}
	regionRuns(t.Shape, region.Offset, elements.Shape, func(whole, part, length int) {
		copy(t.Data[whole:whole+length], elements.Data[part:])
	})
	return nil
}

// ComposeTensor is the tensor as one binary value: its descriptor followed by its elements, the
// same bytes a connection sends for it. This is the form a store keeps a tensor in.
func ComposeTensor(t AnyTensor) ([]byte, error) {
	if t == nil || t.isNil() {
		return nil, errors.New("There is no tensor to compose.")
	}
	if err := t.Validate(); err != nil {
		return nil, err
	}
	meta := t.Type().Compose()
	elements := t.Bytes()
	out := appendFramedHeader(make([]byte, 0, len(meta)+len(elements)+9), IDTyped, len(meta)+len(elements))
	return append(append(out, meta...), elements...), nil
}

// ErrNotStoredTensor is what ParseStoredTensor answers for anything that is not one tensor.
var ErrNotStoredTensor = errors.New("The bytes are not a stored tensor.")

// ParseStoredTensor reads a tensor from the bytes ComposeTensor gives. Anything that is not
// exactly one tensor is refused.
func ParseStoredTensor(data []byte) (AnyTensor, error) {
	if len(data) == 0 {
		return nil, ErrNotStoredTensor
	}
	tdu, err := ParseTdu(data, 0, len(data), Limits{})
	if err != nil || !tdu.Valid() || tdu.Identifier != IDTyped || tdu.TotalLength != len(data) {
		return nil, ErrNotStoredTensor
	}
	descriptor, ok := tdu.Metadata.(TensorType)
	if !ok {
		return nil, ErrNotStoredTensor
	}
	length, ok := descriptor.ContentLength()
	if !ok || length != tdu.PayloadLength {
		return nil, ErrNotStoredTensor
	}
	return decodeTensor(descriptor.Element, descriptor.Sizes, tdu.Payload()), nil
}

// AsTensor is value as a tensor when it is one (a *Tensor[E] that is not nil), and nil for
// anything else.
func AsTensor(value any) AnyTensor {
	t, ok := value.(AnyTensor)
	if !ok || t.isNil() {
		return nil
	}
	return t
}

// DescribeTensorMismatch says why a declared type does not accept a tensor, as the end of a
// sentence that starts with the member: "is declared Tensor<Float32>[*,4] and cannot hold
// Tensor<Float32>[2,3]." It is empty when the tensor is accepted, and when the declaration or
// the value is not a tensor.
//
// A ragged declaration accepts no tensor and a tensor declaration no ragged value
// (docs/tensor-ragged.md, "Type descriptor"); between ragged ones the message is the same.
func DescribeTensorMismatch(declared Tru, value any) string {
	tensor, ragged, ok := describeTensorValue(value)
	if !ok {
		return ""
	}
	var name string
	switch d := declared.(type) {
	case TensorType:
		if tensor != nil && d.Accepts(*tensor) {
			return ""
		}
		d.IsNullable = false
		name = d.String()
	case RaggedType:
		if ragged != nil && d.Accepts(*ragged) {
			return ""
		}
		d.IsNullable = false
		name = d.String()
	default:
		return ""
	}
	held := ""
	if tensor != nil {
		held = tensor.String()
	} else {
		held = ragged.String()
	}
	return "is declared " + name + " and cannot hold " + held + "."
}

// TensorDeclarationError reports a tensor that met a declared type that does not accept it:
// another element type, or a shape the declaration does not admit. The message names the
// member, the declaration and the value.
type TensorDeclarationError struct{ Message string }

func (e *TensorDeclarationError) Error() string { return e.Message }

// CheckTensor returns a TensorDeclarationError when declared does not accept value; member is
// how the message names what was declared, such as "Property `weights`".
func CheckTensor(member string, declared Tru, value any) error {
	if reason := DescribeTensorMismatch(declared, value); reason != "" {
		return &TensorDeclarationError{Message: member + " " + reason}
	}
	return nil
}

var tensorGoTypes = map[TruIdentifier]reflect.Type{
	TruBool: reflect.TypeOf((*Tensor[bool])(nil)), TruUInt8: reflect.TypeOf((*Tensor[uint8])(nil)),
	TruInt8: reflect.TypeOf((*Tensor[int8])(nil)), TruUInt16: reflect.TypeOf((*Tensor[uint16])(nil)),
	TruInt16: reflect.TypeOf((*Tensor[int16])(nil)), TruUInt32: reflect.TypeOf((*Tensor[uint32])(nil)),
	TruInt32: reflect.TypeOf((*Tensor[int32])(nil)), TruFloat32: reflect.TypeOf((*Tensor[float32])(nil)),
	TruUInt64: reflect.TypeOf((*Tensor[uint64])(nil)), TruInt64: reflect.TypeOf((*Tensor[int64])(nil)),
	TruFloat64: reflect.TypeOf((*Tensor[float64])(nil)), TruFloat16: reflect.TypeOf((*Tensor[Float16])(nil)),
	TruBFloat16:   reflect.TypeOf((*Tensor[BFloat16])(nil)),
	TruFloat8E4M3: reflect.TypeOf((*Tensor[Float8E4M3])(nil)),
	TruFloat8E5M2: reflect.TypeOf((*Tensor[Float8E5M2])(nil)),
}

// TensorElementOf is the element type of a Go tensor type (*Tensor[float32] is Float32); false
// for every other type.
func TensorElementOf(t reflect.Type) (TruIdentifier, bool) {
	for id, goType := range tensorGoTypes {
		if goType == t {
			return id, true
		}
	}
	return 0, false
}
