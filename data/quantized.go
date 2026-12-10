package data

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/big"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// The codes of QuantizedTensor.Packing (docs/tensor-quantized.md, "Packing"). Codes 4 to 255 are
// reserved; a record with one still decodes and validates by the reduced rules, and only
// Dequantize refuses it. Packing is a uint8, not an enum, so a code this library does not know
// travels as it is.
const (
	// QuantizedPackingNone is Values holding one element per element.
	QuantizedPackingNone uint8 = 0
	// QuantizedPackingInt4 is 4 bits, two's complement, -8 to 7; the first element in the low
	// nibble.
	QuantizedPackingInt4 uint8 = 1
	// QuantizedPackingUInt4 is 4 bits, 0 to 15; the first element in the low nibble.
	QuantizedPackingUInt4 uint8 = 2
	// QuantizedPackingFloat4E2M1 is OCP MX FP4: 1 sign bit, 2 exponent bits with bias 1 and 1
	// fraction bit, ±0.5 to ±6, no NaN or infinity; the first element in the low nibble.
	QuantizedPackingFloat4E2M1 uint8 = 3
)

var packingNames = []string{"none", "Int4", "UInt4", "Float4E2M1"}

// quantizedElements is the element types Values may have (rule 1 of "Validation").
var quantizedElements = map[TruIdentifier]bool{
	TruInt8: true, TruUInt8: true, TruInt16: true, TruUInt16: true, TruInt32: true,
	TruFloat8E4M3: true, TruFloat8E5M2: true,
}

// QuantizedTensor is the well-known record Esiur.QuantizedTensor (docs/tensor-quantized.md):
// quantized values and the parameters that give them meaning,
//
//	real[i] = (Values[i] - ZeroPoint[j]) × Scale[j]
//
// Every library has its definition built in (TypeDef 0xFFFFFFFFFFFFFF01, declared T.QuantizedTensor),
// so it travels without a definition fetch, and a connection without a TypeRegistry composes and
// decodes it. The fields are named as on the wire and declared in the order of the definition,
// which is frozen at 4.0: a later form is a new definition with a new id, never a change to this
// one.
//
// A record is checked by Validate where a value meets a member, never by the parser, and it is
// not copied when it is set: it must not be changed in place afterwards.
//
// The parser decodes whatever a field holds. When a field of a decoded record does not fit its Go
// field (Packing sent as UInt16 300 or as Float32 1, Width as Int8 -1 or Null, Blocks as a plain
// list, Values as a string, ...), that Go field keeps its zero value and the record keeps the six
// fields as they were decoded: the rules (rule 0 first, which goes by the type a field was sent
// as), the composer and Dequantize read those, so the record is judged by what was sent, refused
// with the rule's message, and composed back as it was received. They are dropped once any
// exported field is changed in code to another value, and the record is then its fields. A record
// built in code holds none, and its integer fields always pass rule 0.
type QuantizedTensor struct {
	// Blocks has one item per dimension of the logical shape: the elements one scale covers
	// along that dimension, or 0 when one scale covers all of it. It is nil (Null on the wire)
	// when the scale is per tensor. QuantizedPerAxis and QuantizedBlocked give the two common
	// forms. An empty list that is not nil is sent as an empty list, which is valid only for
	// values of rank 0, and a list of zeros is sent as it is: neither is turned into nil.
	Blocks []uint32
	// Packing is how Values is packed (QuantizedPackingInt4, ...); 0 when it is not.
	Packing uint8
	// Scale is the scale: a tensor of Float16, BFloat16, Float32 or Float64 with one element
	// per block, whose shape is the logical shape without the dimensions whose block is 0 and
	// with ceil(D[d] / Blocks[d]) in each of the others; rank 0 when Blocks is nil.
	Scale AnyTensor
	// Values is the quantized values: a tensor of Int8, UInt8, Int16, UInt16, Int32,
	// Float8E4M3 or Float8E5M2, or of UInt8 bytes with a packing.
	Values AnyTensor
	// Width is the logical size of the last dimension when Packing is not 0; 0 otherwise.
	Width uint32
	// ZeroPoint is a tensor of the shape of Scale, or nil for zero.
	ZeroPoint AnyTensor

	// wire is the fields as they were decoded, when one of them does not fit its Go field.
	wire *quantizedWire
}

// QuantizedPerAxis is the Blocks of a per-axis record: one scale per element along axis of a
// logical shape of rank dimensions, 1 at axis and 0 elsewhere. Scale then has rank 1 and the
// size of that dimension. A per-tensor record has nil Blocks.
//
// It panics with "Axis 3 is outside rank 2." when axis is not a dimension of the shape.
func QuantizedPerAxis(rank, axis int) []uint32 {
	blocks := make([]uint32, len(QuantizedBlocked(rank, axis, 1)))
	blocks[axis] = 1
	return blocks
}

// QuantizedBlocked is the Blocks of a record blocked along one axis: one scale per blockSize
// elements along axis and per element along every other dimension, blockSize at axis and 1
// elsewhere. Scale then has the logical shape except at axis, where it is ceil(D / blockSize).
//
// It panics with "Axis 3 is outside rank 2." when axis is not a dimension of the shape, and
// with "Block size 0 is not from 1 to 4294967295." when blockSize is 0.
func QuantizedBlocked(rank, axis int, blockSize uint32) []uint32 {
	if axis < 0 || axis >= rank {
		panic(fmt.Sprintf("Axis %d is outside rank %d.", axis, rank))
	}
	if blockSize == 0 {
		panic(fmt.Sprintf("Block size 0 is not from 1 to %d.", uint32(math.MaxUint32)))
	}
	blocks := make([]uint32, rank)
	for d := range blocks {
		blocks[d] = 1
	}
	blocks[axis] = blockSize
	return blocks
}

// quantizedWire is the six fields of a decoded record as the parser left them, in the order of
// the definition, and the exported fields as the parser set them: the record stands for the
// decoded fields while its exported fields are still those.
type quantizedWire struct {
	fields []any
	set    QuantizedTensor
}

// sameBlocks reports two Blocks that are the same on the wire: both nil, or the same items.
func sameBlocks(a, b []uint32) bool {
	return (a == nil) == (b == nil) && slices.Equal(a, b)
}

// wireFields is the fields as they were decoded, while the exported fields are unchanged; nil
// when the record is its exported fields.
func (q *QuantizedTensor) wireFields() []any {
	w := q.wire
	if w == nil {
		return nil
	}
	s := &w.set
	if !sameBlocks(q.Blocks, s.Blocks) || q.Packing != s.Packing || q.Width != s.Width || q.Scale != s.Scale ||
		q.Values != s.Values || q.ZeroPoint != s.ZeroPoint {
		return nil
	}
	return w.fields
}

// quantizedWireValues is the property values a record of Esiur.QuantizedTensor composes as when
// it keeps its fields as they were decoded; nil when it is its exported fields.
func quantizedWireValues(value any) []any {
	switch v := value.(type) {
	case QuantizedTensor:
		return v.wireFields()
	case *QuantizedTensor:
		if v != nil {
			return v.wireFields()
		}
	}
	return nil
}

// quantizedFromFields is the record of the six decoded field values of Esiur.QuantizedTensor, in
// the order of the definition. A value that fits its Go field is set there: an integer of any
// width in range, a typed list of integers in range, a tensor. When one does not, the record
// keeps all six as they came (see QuantizedTensor).
func quantizedFromFields(values []any) QuantizedTensor {
	var q QuantizedTensor
	fits := true
	integer := func(value any, maximum uint64) uint64 {
		n, ok := integerOf(value)
		if !ok || n.Sign() < 0 || !n.IsUint64() || n.Uint64() > maximum {
			fits = false
			return 0
		}
		return n.Uint64()
	}
	if blocks, ok := integerListOf(values[0]); ok {
		q.Blocks = blocks
	} else {
		fits = false
	}
	q.Packing = uint8(integer(values[1], math.MaxUint8))
	q.Width = uint32(integer(values[4], math.MaxUint32))
	for i, field := range []*AnyTensor{2: &q.Scale, 3: &q.Values, 5: &q.ZeroPoint} {
		if field == nil {
			continue
		}
		switch t := values[i].(type) {
		case nil:
		case AnyTensor:
			*field = t
		default:
			fits = false
		}
	}
	if !fits {
		set := q
		set.Blocks = slices.Clone(q.Blocks)
		q.wire = &quantizedWire{fields: append([]any{}, values...), set: set}
	}
	return q
}

// integerOf is the value of a field that holds an integer type of any width; false for anything
// else, a float whose value is an integer included (rule 0 of "Validation" goes by the type a
// field was sent as, then by value).
func integerOf(value any) (*big.Int, bool) {
	switch v := value.(type) {
	case int:
		return big.NewInt(int64(v)), true
	case int8:
		return big.NewInt(int64(v)), true
	case int16:
		return big.NewInt(int64(v)), true
	case int32:
		return big.NewInt(int64(v)), true
	case int64:
		return big.NewInt(v), true
	case uint:
		return new(big.Int).SetUint64(uint64(v)), true
	case uint8:
		return new(big.Int).SetUint64(uint64(v)), true
	case uint16:
		return new(big.Int).SetUint64(uint64(v)), true
	case uint32:
		return new(big.Int).SetUint64(uint64(v)), true
	case uint64:
		return new(big.Int).SetUint64(v), true
	case Int128:
		return v.Big(), true
	case UInt128:
		return v.Big(), true
	}
	return nil, false
}

// integerListOf is the Blocks a field holds: nil for Null (and for a nil list of integers, which
// is what a record built in code holds), or the items of a typed list of an integer type, each
// from 0 to 4294967295. It is false for anything else: a list of another type, a plain list
// whatever its items, raw bytes (a []uint8, which is RawData here and never a typed list: the
// record parser widens a TypedList<UInt8> it reads in Blocks), a single integer, a string, a
// list with an item out of range, and a sentField.
func integerListOf(value any) ([]uint32, bool) {
	switch v := value.(type) {
	case nil:
		return nil, true
	case []uint32:
		if v == nil {
			return nil, true
		}
		return append(make([]uint32, 0, len(v)), v...), true
	case []uint8:
		return nil, false
	}
	rv := reflect.ValueOf(value)
	if rv.Kind() != reflect.Slice {
		return nil, false
	}
	switch rv.Type().Elem().Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint16, reflect.Uint32, reflect.Uint64:
	default:
		if e := rv.Type().Elem(); e != reflect.TypeOf(Int128{}) && e != reflect.TypeOf(UInt128{}) {
			return nil, false
		}
	}
	if rv.IsNil() {
		return nil, true
	}
	blocks := make([]uint32, rv.Len())
	for i := range blocks {
		var item any
		switch e := rv.Index(i); {
		case e.CanInt():
			item = e.Int()
		case e.CanUint():
			item = e.Uint()
		default:
			item = e.Interface()
		}
		n, ok := integerOf(item)
		if !ok || n.Sign() < 0 || !n.IsUint64() || n.Uint64() > math.MaxUint32 {
			return nil, false
		}
		blocks[i] = uint32(n.Uint64())
	}
	return blocks, true
}

// sentField is a field of a decoded Esiur.QuantizedTensor that is declared an integer, or a list
// of integers, and did not arrive as one in range (Packing as a Float32, Width as Null, Blocks as
// a plain list): the value it decoded to, and the bytes of its TDU. Rule 0 refuses it whatever
// the value, and the composer writes the bytes again, so a relay passes the field on as it
// arrived and the node that binds the record refuses it with the same message. The composer
// alone would write another form of some values: a Float32 1 as the Int8 1, which rule 0 takes.
// It is found only among the fields a decoded record keeps (LeasedRecord.Values, under the
// handle API).
type sentField struct {
	value any
	raw   []byte
}

// String is the value the field decoded to.
func (s sentField) String() string { return fmt.Sprint(s.value) }

// quantizedDecodedField is field index of Esiur.QuantizedTensor as the record parser hands it
// on. typed says the field arrived as a Typed TDU, and sent is the bytes of its TDU, or nil when
// the TDU took its type from the declaration.
//
// Blocks sent as a TypedList<UInt8> decodes to the []uint8 that RawData also decodes to; it
// becomes the []uint32 of the declared type here, where the two can still be told apart. Every
// item of it is in range, so it is the list the record would hold anyway. Then an integer field
// that did not arrive as an integer, or Blocks that is neither Null nor a list of integers in
// range, is a sentField.
func quantizedDecodedField(index int, value any, typed bool, sent []byte) any {
	fits := true
	switch index {
	case 0:
		if items, ok := value.([]uint8); ok && typed {
			blocks := make([]uint32, len(items))
			for i, item := range items {
				blocks[i] = uint32(item)
			}
			return blocks
		}
		_, fits = integerListOf(value)
	case 1, 4:
		_, fits = integerOf(value)
	}
	if fits || sent == nil {
		return value
	}
	return sentField{value: value, raw: append([]byte{}, sent...)}
}

// ruleZeroField is rule 0 of "Validation" for Packing or Width: the field holds an integer type
// and its value is from 0 to maximum. An integer out of range is named in decimal; anything else
// (a float, a decimal, a Bool, a string, Null) gets the message with no tail, the same in every
// library. The type is judged first, so a float is never named, whatever its value.
func ruleZeroField(name string, value any, maximum uint64) (uint64, error) {
	n, ok := integerOf(value)
	if !ok {
		return 0, quantizedFail("`%s` must be an integer from 0 to %d.", name, maximum)
	}
	if n.Sign() < 0 || !n.IsUint64() || n.Uint64() > maximum {
		return 0, quantizedFail("`%s` must be an integer from 0 to %d, not %s.", name, maximum, n)
	}
	return n.Uint64(), nil
}

// quantizedFieldsOf reads the six field values of a record, in the order of the definition, as
// they are held: the integer fields by rule 0, in the order Packing, Width, Blocks.
func quantizedFieldsOf(values []any) (quantizedFields, error) {
	var f quantizedFields
	packing, err := ruleZeroField("Packing", values[1], math.MaxUint8)
	if err != nil {
		return f, err
	}
	width, err := ruleZeroField("Width", values[4], math.MaxUint32)
	if err != nil {
		return f, err
	}
	blocks, ok := integerListOf(values[0])
	if !ok {
		return f, quantizedFail("`Blocks` must be null or a list of integers from 0 to %d.", uint32(math.MaxUint32))
	}
	f.blocks, f.packing, f.width = blocks, uint8(packing), uint32(width)
	f.scale, f.values, f.zeroPoint = values[2], values[3], values[5]
	return f, nil
}

// QuantizedTensorError is a QuantizedTensor that breaks a rule of "Validation"
// (docs/tensor-quantized.md). Its message is the rule's, the same in every library, so it is sent
// as it is. It unwraps to a *TensorDeclarationError, as the other refusals of a value by the
// member it meets are.
type QuantizedTensorError struct {
	TensorDeclarationError
}

func (e *QuantizedTensorError) Error() string { return e.Message }

// Unwrap is the TensorDeclarationError the refusal also is.
func (e *QuantizedTensorError) Unwrap() error { return &e.TensorDeclarationError }

func quantizedFail(format string, args ...any) error {
	return &QuantizedTensorError{TensorDeclarationError{Message: "QuantizedTensor " + fmt.Sprintf(format, args...)}}
}

// TensorLoader is a field of a LeasedRecord that stands for a tensor whose elements are not
// here yet: the head of the tensor, and a way to load it. Every ep.TensorLease handle is one.
type TensorLoader interface {
	Head() *TensorHead
	LoadTensor(ctx context.Context, progress func(done, total int64)) (AnyTensor, error)
}

// quantizedFields is a record in the form the rules read: the integer fields after rule 0 (blocks
// nil for Null), and the tensor fields as they are held (a tensor, a *LeaseRef, a handle, or
// anything else).
type quantizedFields struct {
	blocks                   []uint32
	width                    uint32
	packing                  uint8
	scale, values, zeroPoint any
}

// fields is the record in the form the rules read: the fields as they were decoded while it keeps
// them, checked by rule 0, or else its exported fields, which always pass rule 0.
func (q *QuantizedTensor) fields() (quantizedFields, error) {
	if wire := q.wireFields(); wire != nil {
		return quantizedFieldsOf(wire)
	}
	f := quantizedFields{blocks: q.Blocks, width: q.Width, packing: q.Packing}
	// A nil field is Null, not a nil interface inside an any.
	if q.Scale != nil {
		f.scale = q.Scale
	}
	if q.Values != nil {
		f.values = q.Values
	}
	if q.ZeroPoint != nil {
		f.zeroPoint = q.ZeroPoint
	}
	return f, nil
}

// fieldsOfLeased reads the fields of a LeasedRecord of Esiur.QuantizedTensor, where a tensor
// field may be a *LeaseRef or a handle, as they were decoded: the integer fields by rule 0.
func fieldsOfLeased(record *LeasedRecord) (quantizedFields, error) {
	var f quantizedFields
	if record == nil || record.Definition == nil || record.Definition.ID != QuantizedTensorTypeDefID {
		return f, errors.New("The record is not " + QuantizedTensorName + ".")
	}
	if len(record.Values) != len(record.Definition.Properties) {
		return f, parseErr("Record '%s' has %d properties; %d values were given.", QuantizedTensorName,
			len(record.Definition.Properties), len(record.Values))
	}
	return quantizedFieldsOf(record.Values)
}

// fieldShape is the element type and the shape of a tensor field.
type fieldShape struct {
	element TruIdentifier
	shape   []int
}

// text is the tensor named by its descriptor: Tensor<Int8>[3].
func (s fieldShape) text() string { return TensorType{Element: s.element, Sizes: s.shape}.String() }

// shapeOf is the element and shape of a field, from the tensor or from its head: nil for a Null
// field, the descriptor of a ragged value as its name, and other for anything else that is not a
// tensor, which has no name that is the same in every library.
func shapeOf(field any) (shape *fieldShape, named string, other bool) {
	switch v := field.(type) {
	case nil:
		return nil, "", false
	case AnyTensor:
		if v.isNil() {
			return nil, "", false
		}
		d := v.Type()
		return &fieldShape{d.Element, d.Sizes}, "", false
	case AnyRaggedTensor:
		// A ragged value is named by its descriptor, never taken for its values tensor
		// (docs/tensor-ragged.md, "Inside other values").
		if v.isNil() {
			return nil, "", false
		}
		return nil, v.Type().String(), false
	case *LeaseRef:
		if v == nil || v.Head == nil {
			return nil, "", false
		}
		return headShape(v.Head)
	case *TensorHead:
		if v == nil {
			return nil, "", false
		}
		return headShape(v)
	case TensorLoader:
		if rv := reflect.ValueOf(v); rv.Kind() == reflect.Pointer && rv.IsNil() {
			return nil, "", false
		}
		if head := v.Head(); head != nil {
			return headShape(head)
		}
	}
	return nil, "", true
}

// headShape is the shape of a field that is a head: its tensor's, or for the head of a ragged
// value its ragged descriptor as the name of something that is not a tensor.
func headShape(head *TensorHead) (*fieldShape, string, bool) {
	if head.Ragged != nil {
		return nil, head.Ragged.Descriptor.String(), false
	}
	return &fieldShape{head.Element, head.Shape}, "", false
}

func sameShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func shapeText(shape []int) string {
	parts := make([]string, len(shape))
	for i, size := range shape {
		parts[i] = strconv.Itoa(size)
	}
	return "[" + strings.Join(parts, ",") + "]"
}

// scaleElements is the element types Scale may have (rule 3 of "Validation").
var scaleElements = map[TruIdentifier]bool{TruFloat16: true, TruBFloat16: true, TruFloat32: true, TruFloat64: true}

// scaleShapeOf is the shape Scale has for these blocks of the logical shape: every dimension
// whose block is 0 dropped, and ceil(D[d] / Blocks[d]) in each that is left. Nil blocks give
// rank 0. blocks has one item per dimension of logical.
func scaleShapeOf(logical []int, blocks []uint32) []int {
	shape := []int{}
	for d, block := range blocks {
		if block != 0 {
			shape = append(shape, int((uint64(logical[d])+uint64(block)-1)/uint64(block)))
		}
	}
	return shape
}

// blocksText is Blocks as the messages write it: null, or a list with no spaces.
func blocksText(blocks []uint32) string {
	if blocks == nil {
		return "null"
	}
	parts := make([]string, len(blocks))
	for i, block := range blocks {
		parts[i] = strconv.FormatUint(uint64(block), 10)
	}
	return "[" + strings.Join(parts, ",") + "]"
}

// validate checks the fields by rules 1 to 5 of "Validation", in their order, from the element
// types and shapes alone; rule 0 was checked when the fields were read.
func (f quantizedFields) validate() error {
	// Rule 1: the element of Values.
	values, named, other := shapeOf(f.values)
	switch {
	case other:
		return quantizedFail("`Values` must be a tensor of a quantized element type.")
	case named != "":
		return quantizedFail("`Values` must be a tensor of a quantized element type, not %s.", named)
	case values == nil:
		return quantizedFail("`Values` must be a tensor of a quantized element type, not Null.")
	case !quantizedElements[values.element]:
		return quantizedFail("`Values` must be a tensor of a quantized element type, not %s.", values.element)
	}

	// Rule 2: the packing and the width.
	known := int(f.packing) < len(packingNames)
	packing := fmt.Sprintf("packing %d", f.packing)
	if known {
		packing = "packing " + packingNames[f.packing]
	}
	logical := values.shape
	if f.packing != 0 {
		if values.element != TruUInt8 || len(values.shape) == 0 {
			return quantizedFail("`Values` with %s must be a tensor of UInt8 of rank 1 or more, not %s.", packing, values.text())
		}
		last := values.shape[len(values.shape)-1]
		if known {
			bytes := (uint64(f.width) + 1) / 2
			if uint64(last) != bytes {
				return quantizedFail("`Values` with %s and width %d must have %d in its last dimension, not %d.", packing, f.width, bytes, last)
			}
		} else if f.width == 0 && last != 0 {
			return quantizedFail("`Width` 0 with %s needs 0 in the last dimension of `Values`, not %d.", packing, last)
		}
		logical = append(append([]int{}, values.shape[:len(values.shape)-1]...), int(f.width))
	} else if f.width != 0 {
		return quantizedFail("`Width` must be 0 without a packing, not %d.", f.width)
	}

	// Rule 3: a scale of a floating element, and a block for each dimension.
	const elements = "Float16, BFloat16, Float32 or Float64"
	scale, named, other := shapeOf(f.scale)
	switch {
	case other:
		return quantizedFail("`Scale` must be a tensor of %s.", elements)
	case named != "":
		return quantizedFail("`Scale` must be a tensor of %s, not %s.", elements, named)
	case scale == nil:
		return quantizedFail("`Scale` must not be null.")
	case !scaleElements[scale.element]:
		return quantizedFail("`Scale` must be a tensor of %s, not %s.", elements, scale.text())
	}
	if f.blocks != nil && len(f.blocks) != len(logical) {
		return quantizedFail("`Blocks` has %d items and the values have rank %d.", len(f.blocks), len(logical))
	}

	if !known {
		return nil
	}

	// Rule 4: one scale per block.
	if needed := scaleShapeOf(logical, f.blocks); !sameShape(scale.shape, needed) {
		return quantizedFail("`Scale` is %s; blocks %s of %s need %s.", scale.text(), blocksText(f.blocks),
			shapeText(logical), shapeText(needed))
	}

	// Rule 5: the zero point.
	zeroPoint, named, other := shapeOf(f.zeroPoint)
	if f.packing == QuantizedPackingFloat4E2M1 {
		if zeroPoint != nil || named != "" || other {
			return quantizedFail("`ZeroPoint` must be null with packing Float4E2M1.")
		}
		return nil
	}
	element := values.element
	switch f.packing {
	case QuantizedPackingInt4:
		element = TruInt8
	case QuantizedPackingUInt4:
		element = TruUInt8
	}
	if other || named != "" || (zeroPoint != nil && (zeroPoint.element != element || !sameShape(zeroPoint.shape, scale.shape))) {
		return quantizedFail("`ZeroPoint` must be null or a tensor of %s with shape %s.", element, shapeText(scale.shape))
	}
	return nil
}

// Validate checks the record by the rules of "Validation" (docs/tensor-quantized.md), in their
// order, from the element types and shapes alone: no element is read. Rule 0 reads the integer
// fields of a decoded record as they were sent, and goes by the type they were sent as before
// their value (see QuantizedTensor). For a packing code this
// library does not know, the check is reduced to rule 1, Values of UInt8 with rank 1 or more,
// Width 0 only for an empty last dimension, and rule 3. It returns a *QuantizedTensorError with
// the message of the first rule that fails.
func (q *QuantizedTensor) Validate() error {
	if q == nil {
		return quantizedFail("`Values` must be a tensor of a quantized element type, not Null.")
	}
	f, err := q.fields()
	if err != nil {
		return err
	}
	return f.validate()
}

// ValidateQuantized is the check of "Validation" at the member boundary, for a value that meets
// a member at the top level: a property value, an argument, a return value, a value written to a
// property or an event argument. A QuantizedTensor is validated, whatever the member declares,
// and so is a LeasedRecord of Esiur.QuantizedTensor, from the descriptors of its heads, before any
// lease is loaded. Any other value, a nil *QuantizedTensor (Null) and a record nested inside
// another value are not checked here: this is the check on send, and ValidateQuantizedReceived
// the check on receipt.
func ValidateQuantized(value any) error {
	switch v := value.(type) {
	case QuantizedTensor:
		return v.Validate()
	case *QuantizedTensor:
		if v == nil {
			return nil
		}
		return v.Validate()
	case *LeasedRecord:
		if v == nil || v.Definition == nil || v.Definition.ID != QuantizedTensorTypeDefID {
			return nil
		}
		f, err := fieldsOfLeased(v)
		if err != nil {
			return err
		}
		return f.validate()
	}
	return nil
}

// ValidateQuantizedReceived is the check of "Validation" for a value this side received: with
// nested, which says that the parser decoded a well-known record while it decoded the message
// (WellKnownRecordsDecoded changed), ValidateQuantizedNested; without, ValidateQuantized, since
// the value then holds no record at any depth (docs/tensor-quantized.md, "A record inside another
// value").
func ValidateQuantizedReceived(value any, nested bool) error {
	if nested {
		return ValidateQuantizedNested(value)
	}
	return ValidateQuantized(value)
}

// ValidateQuantizedNested validates every QuantizedTensor in a received value, at any depth: the
// value itself, and a record in the items of a list, the values of a map, the elements of a tuple
// and the fields of a record, in the order of the bytes, the first that breaks a rule giving the
// error. The keys of a map are not walked, nor is anything else: a tensor, a ragged tensor, a
// lease, a typed list of numbers. A QuantizedTensor, or a LeasedRecord of one, is validated and
// not walked. The values of a Go map, and the fields of a record decoded to a map[string]any, have
// no order of the bytes left: they are walked in the order of their keys as text.
func ValidateQuantizedNested(value any) error {
	switch v := value.(type) {
	case nil, string, []byte, bool, AnyTensor, AnyRaggedTensor, *LeaseRef, *TensorHead, TensorLoader, Tru, *TypeDefInfo:
		return nil
	case QuantizedTensor, *QuantizedTensor:
		return ValidateQuantized(v)
	case *LeasedRecord:
		if v == nil {
			return nil
		}
		if v.Definition != nil && v.Definition.ID == QuantizedTensorTypeDefID {
			return ValidateQuantized(v)
		}
		return validateQuantizedItems(v.Values)
	case []any:
		return validateQuantizedItems(v)
	case Map:
		for _, entry := range v {
			if err := ValidateQuantizedNested(entry.Value); err != nil {
				return err
			}
		}
		return nil
	case TypedTuple:
		return validateQuantizedItems(v.Values)
	case *TypedTuple:
		if v == nil {
			return nil
		}
		return validateQuantizedItems(v.Values)
	}
	rv := reflect.ValueOf(value)
	switch rv.Kind() {
	case reflect.Slice, reflect.Array:
		if !mayHoldRecord(rv.Type().Elem()) {
			return nil
		}
		for i := 0; i < rv.Len(); i++ {
			if err := ValidateQuantizedNested(rv.Index(i).Interface()); err != nil {
				return err
			}
		}
	case reflect.Map:
		if !mayHoldRecord(rv.Type().Elem()) {
			return nil
		}
		keys := rv.MapKeys()
		texts := make([]string, len(keys))
		order := make([]int, len(keys))
		for i, key := range keys {
			texts[i], order[i] = fmt.Sprint(key.Interface()), i
		}
		slices.SortStableFunc(order, func(a, b int) int { return strings.Compare(texts[a], texts[b]) })
		for _, i := range order {
			if err := ValidateQuantizedNested(rv.MapIndex(keys[i]).Interface()); err != nil {
				return err
			}
		}
	case reflect.Struct:
		// A record of a Go type: its exported fields, in the order of the struct.
		for i := 0; i < rv.NumField(); i++ {
			if field := rv.Field(i); field.CanInterface() && mayHoldRecord(field.Type()) {
				if err := ValidateQuantizedNested(field.Interface()); err != nil {
					return err
				}
			}
		}
	case reflect.Pointer:
		// A record held by a field of a pointer type.
		if !rv.IsNil() && rv.Elem().Kind() == reflect.Struct {
			return ValidateQuantizedNested(rv.Elem().Interface())
		}
	}
	return nil
}

func validateQuantizedItems(items []any) error {
	for _, item := range items {
		if err := ValidateQuantizedNested(item); err != nil {
			return err
		}
	}
	return nil
}

// mayHoldRecord is whether a value of t can hold a record: never a number, a string or a list of
// them.
func mayHoldRecord(t reflect.Type) bool {
	switch t.Kind() {
	case reflect.Interface, reflect.Struct:
		return true
	case reflect.Slice, reflect.Array, reflect.Map:
		return mayHoldRecord(t.Elem())
	case reflect.Pointer:
		return t.Elem().Kind() == reflect.Struct
	}
	return false
}

// QuantizedTensorFromLeased makes whole a record received under the handle API (InvokeLeased:
// caller step 5 of docs/tensor-arguments.md), whose fields that were heads hold lease handles
// (TensorLoader). It validates the record against the heads' descriptors first, so a record that
// fails loads nothing, then loads every leased field, in parallel. The result has no handle left
// in it; the handles stay the caller's to release. A field that is a *LeaseRef, which has no
// handle, is refused.
func QuantizedTensorFromLeased(ctx context.Context, record *LeasedRecord) (*QuantizedTensor, error) {
	f, err := fieldsOfLeased(record)
	if err != nil {
		return nil, err
	}
	if err := f.validate(); err != nil {
		return nil, err
	}
	names := []string{"Scale", "Values", "ZeroPoint"}
	fields := []any{f.scale, f.values, f.zeroPoint}
	loaded := make([]AnyTensor, len(fields))
	for i, field := range fields {
		if _, ok := field.(*LeaseRef); ok {
			return nil, fmt.Errorf("QuantizedTensor `%s` is a lease reference with no handle to load it from.", names[i])
		}
	}
	errs := make([]error, len(fields))
	var wait sync.WaitGroup
	for i, field := range fields {
		switch v := field.(type) {
		case nil:
		case AnyTensor:
			if !v.isNil() {
				loaded[i] = v
			}
		case TensorLoader:
			wait.Add(1)
			go func(i int, loader TensorLoader) {
				defer wait.Done()
				loaded[i], errs[i] = loader.LoadTensor(ctx, nil)
			}(i, v)
		}
	}
	wait.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return &QuantizedTensor{Blocks: f.blocks, Packing: f.packing, Width: f.width,
		Scale: loaded[0], Values: loaded[1], ZeroPoint: loaded[2]}, nil
}

// resolved is a record that keeps its fields as they were decoded, and passed the rules, as a
// record of its own fields.
func (q *QuantizedTensor) resolved() (*QuantizedTensor, error) {
	f, err := q.fields()
	if err != nil {
		return nil, err
	}
	out := &QuantizedTensor{Blocks: f.blocks, Packing: f.packing, Width: f.width}
	names := []string{"Scale", "Values", "ZeroPoint"}
	for i, field := range []any{f.scale, f.values, f.zeroPoint} {
		if field == nil {
			continue
		}
		t, ok := field.(AnyTensor)
		if !ok {
			return nil, fmt.Errorf("QuantizedTensor `%s` is %T, not a tensor.", names[i], field)
		}
		switch i {
		case 0:
			out.Scale = t
		case 1:
			out.Values = t
		case 2:
			out.ZeroPoint = t
		}
	}
	return out, nil
}

// quantizedNumbers reads the elements of a tensor as float64, each widened exactly.
func quantizedNumbers(t AnyTensor) func(int) float64 {
	switch v := t.(type) {
	case *Tensor[int8]:
		return func(i int) float64 { return float64(v.Data[i]) }
	case *Tensor[uint8]:
		return func(i int) float64 { return float64(v.Data[i]) }
	case *Tensor[int16]:
		return func(i int) float64 { return float64(v.Data[i]) }
	case *Tensor[uint16]:
		return func(i int) float64 { return float64(v.Data[i]) }
	case *Tensor[int32]:
		return func(i int) float64 { return float64(v.Data[i]) }
	case *Tensor[Float8E4M3]:
		return func(i int) float64 { return float64(v.Data[i].Float32()) }
	case *Tensor[Float8E5M2]:
		return func(i int) float64 { return float64(v.Data[i].Float32()) }
	case *Tensor[Float16]:
		return func(i int) float64 { return float64(v.Data[i].Float32()) }
	case *Tensor[BFloat16]:
		return func(i int) float64 { return float64(v.Data[i].Float32()) }
	case *Tensor[float32]:
		return func(i int) float64 { return float64(v.Data[i]) }
	case *Tensor[float64]:
		return func(i int) float64 { return v.Data[i] }
	}
	return nil
}

// float4E2M1 is the value of an OCP MX FP4 (E2M1) code: 1 sign bit, 2 exponent bits with bias 1,
// 1 fraction bit.
func float4E2M1(code byte) float64 {
	exponent, fraction := int(code>>1)&0x3, float64(code&0x1)
	magnitude := fraction * 0.5
	if exponent != 0 {
		magnitude = math.Ldexp(1+fraction/2, exponent-1)
	}
	if code&0x8 != 0 {
		return -magnitude
	}
	return magnitude
}

// Dequantize is the real values, (Values[i] - ZeroPoint[j]) × Scale[j], as a Float32 tensor of
// the logical shape (docs/tensor-quantized.md, "Dequantization"), whatever the element of Scale.
// j is i without the dimensions whose block is 0, and with floor(i[d] / Blocks[d]) in each of the
// others. It is evaluated in one order, so the bits are those of every library: value and zero
// point widened to float64 and subtracted (exact), multiplied by the scale widened to float64
// (exact for all four scale elements; one rounding), and the product rounded once to float32,
// nearest even. Packed 4-bit values are unpacked first. It validates the record first, and
// refuses a packing code this library does not know with "Packing 9 is not known here."
func (q *QuantizedTensor) Dequantize() (*Tensor[float32], error) {
	if err := q.Validate(); err != nil {
		return nil, err
	}
	if q.wireFields() != nil {
		// The fields as they were decoded passed the rules: they are the record.
		resolved, err := q.resolved()
		if err != nil {
			return nil, err
		}
		q = resolved
	}
	if int(q.Packing) >= len(packingNames) {
		return nil, fmt.Errorf("Packing %d is not known here.", q.Packing)
	}
	for _, t := range []AnyTensor{q.Scale, q.Values, q.ZeroPoint} {
		if t != nil && !t.isNil() {
			if err := t.Validate(); err != nil {
				return nil, err
			}
		}
	}
	valuesShape := q.Values.Type().Sizes
	logical := append([]int{}, valuesShape...)
	width := int(q.Width)
	if q.Packing != 0 {
		logical[len(logical)-1] = width
	}
	count := 1
	for _, size := range logical {
		count *= size
	}

	// The value at a flat index of the logical shape.
	var valueAt func(int) float64
	if q.Packing == 0 {
		valueAt = quantizedNumbers(q.Values)
	} else {
		packed, ok := q.Values.(*Tensor[uint8])
		if !ok {
			return nil, fmt.Errorf("QuantizedTensor `Values` is %T, not a *Tensor[uint8].", q.Values)
		}
		rowBytes := (width + 1) / 2
		var decode func(byte) float64
		switch q.Packing {
		case QuantizedPackingInt4:
			decode = func(code byte) float64 { return float64(int8(code<<4) >> 4) }
		case QuantizedPackingUInt4:
			decode = func(code byte) float64 { return float64(code) }
		default:
			decode = float4E2M1
		}
		valueAt = func(index int) float64 {
			row, column := index/width, index%width
			b := packed.Data[row*rowBytes+column/2]
			if column&1 == 1 {
				return decode(b >> 4)
			}
			return decode(b & 0x0F)
		}
	}
	scaleAt := quantizedNumbers(q.Scale)
	zeroAt := func(int) float64 { return 0 }
	if q.ZeroPoint != nil && !q.ZeroPoint.isNil() {
		zeroAt = quantizedNumbers(q.ZeroPoint)
	}
	// Validate admits no other element type; a tensor type of the caller's own that is not a
	// *Tensor of one is refused here.
	for name, reader := range map[string]func(int) float64{"Values": valueAt, "Scale": scaleAt, "ZeroPoint": zeroAt} {
		if reader == nil {
			return nil, fmt.Errorf("QuantizedTensor `%s` has no elements this library reads.", name)
		}
	}

	// j from i: the dimensions whose block is 0 dropped, floor(i[d] / Blocks[d]) in the others.
	type keptDimension struct{ stride, size, block, scaleStride int }
	var kept []keptDimension
	if q.Blocks != nil {
		rank := len(logical)
		strides := make([]int, rank)
		for d, stride := rank-1, 1; d >= 0; d-- {
			strides[d] = stride
			stride *= logical[d]
		}
		for d, stride := rank-1, 1; d >= 0; d-- {
			block := int(q.Blocks[d])
			if block == 0 {
				continue
			}
			kept = append(kept, keptDimension{strides[d], logical[d], block, stride})
			stride *= int((uint64(logical[d]) + uint64(block) - 1) / uint64(block))
		}
	}
	scaleIndex := func(index int) int {
		j := 0
		for _, k := range kept {
			j += index / k.stride % k.size / k.block * k.scaleStride
		}
		return j
	}

	out := make([]float32, count)
	for i := range out {
		j := scaleIndex(i)
		// The explicit conversions round each step where it is written: the difference is exact,
		// the product is rounded once to float64 and then once to float32.
		difference := float64(valueAt(i) - zeroAt(j))
		out[i] = float32(float64(difference * scaleAt(j)))
	}
	return &Tensor[float32]{Shape: logical, Data: out}, nil
}
