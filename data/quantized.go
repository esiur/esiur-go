package data

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/big"
	"reflect"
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
// field (Packing sent as UInt16 300, BlockSize as Int8 -1 or Null, Values as a string, ...), that
// Go field keeps its zero value and the record keeps the seven fields as they were decoded: the
// rules (rule 0 first), the composer and Dequantize read those, so the record is judged by what
// was sent, refused with the rule's message, and composed back as it was received. They are
// dropped once any exported field is changed in code to another value, and the record is then
// its fields. A record built in code holds none, and its integer fields always pass rule 0.
type QuantizedTensor struct {
	// Axis is the dimension of the logical shape the scale runs along; nil when the scale is
	// per tensor.
	Axis *uint8
	// BlockSize is the elements per block along Axis for blocked quantization; 0 when not
	// blocked.
	BlockSize uint32
	// Packing is how Values is packed (QuantizedPackingInt4, ...); 0 when it is not.
	Packing uint8
	// Scale is the scale: rank 0 (per tensor), 1 (per axis) or the logical rank (blocked).
	Scale *Tensor[float32]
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

// quantizedWire is the seven fields of a decoded record as the parser left them, in the order of
// the definition, and the exported fields as the parser set them: the record stands for the
// decoded fields while its exported fields are still those.
type quantizedWire struct {
	fields []any
	set    QuantizedTensor
	axis   uint8
}

// wireFields is the fields as they were decoded, while the exported fields are unchanged; nil
// when the record is its exported fields.
func (q *QuantizedTensor) wireFields() []any {
	w := q.wire
	if w == nil {
		return nil
	}
	s := &w.set
	if q.Axis != s.Axis || (q.Axis != nil && *q.Axis != w.axis) || q.BlockSize != s.BlockSize ||
		q.Packing != s.Packing || q.Width != s.Width || q.Scale != s.Scale || q.Values != s.Values ||
		q.ZeroPoint != s.ZeroPoint {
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

// quantizedFromFields is the record of the seven decoded field values of Esiur.QuantizedTensor,
// in the order of the definition. A value that fits its Go field is set there; when one does
// not, the record keeps all seven as they came (see QuantizedTensor).
func quantizedFromFields(values []any) QuantizedTensor {
	var q QuantizedTensor
	fits := true
	integer := func(value any, maximum uint64, nullable bool) (uint64, bool) {
		if value == nil {
			if !nullable {
				fits = false
			}
			return 0, false
		}
		n, ok := wholeNumber(value)
		if !ok || n.Sign() < 0 || !n.IsUint64() || n.Uint64() > maximum {
			fits = false
			return 0, false
		}
		return n.Uint64(), true
	}
	if a, ok := integer(values[0], math.MaxUint8, true); ok {
		axis := uint8(a)
		q.Axis = &axis
	}
	if b, ok := integer(values[1], math.MaxUint32, false); ok {
		q.BlockSize = uint32(b)
	}
	if p, ok := integer(values[2], math.MaxUint8, false); ok {
		q.Packing = uint8(p)
	}
	if w, ok := integer(values[5], math.MaxUint32, false); ok {
		q.Width = uint32(w)
	}
	switch s := values[3].(type) {
	case nil:
	case *Tensor[float32]:
		q.Scale = s
	default:
		fits = false
	}
	for i, field := range []*AnyTensor{4: &q.Values, 6: &q.ZeroPoint} {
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
		w := &quantizedWire{fields: append([]any{}, values...), set: q}
		if q.Axis != nil {
			w.axis = *q.Axis
		}
		q.wire = w
	}
	return q
}

// wholeNumber is the value of an integer of any width, or of a float whose value is an integer;
// false for anything else (rule 0 of "Validation" goes by value, not by type).
func wholeNumber(value any) (*big.Int, bool) {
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
	case float32:
		return wholeFloat(float64(v))
	case float64:
		return wholeFloat(v)
	case Float16:
		return wholeFloat(float64(v.Float32()))
	case BFloat16:
		return wholeFloat(float64(v.Float32()))
	}
	return nil, false
}

func wholeFloat(f float64) (*big.Int, bool) {
	if math.IsInf(f, 0) || math.IsNaN(f) || f != math.Trunc(f) {
		return nil, false
	}
	n, _ := big.NewFloat(f).Int(nil)
	return n, true
}

// ruleZeroField is rule 0 of "Validation" for one integer field: its value, whatever type it was
// decoded as, is an integer from 0 to maximum, or Null where nullable.
func ruleZeroField(name string, value any, maximum uint64, nullable bool) (uint64, bool, error) {
	allowed := fmt.Sprintf("an integer from 0 to %d", maximum)
	if nullable {
		allowed = "null or " + allowed
	}
	if value == nil {
		if nullable {
			return 0, false, nil
		}
		return 0, false, quantizedFail("`%s` must be %s, not Null.", name, allowed)
	}
	n, ok := wholeNumber(value)
	if !ok {
		return 0, false, quantizedFail("`%s` must be %s, not %v.", name, allowed, value)
	}
	if n.Sign() < 0 || !n.IsUint64() || n.Uint64() > maximum {
		return 0, false, quantizedFail("`%s` must be %s, not %s.", name, allowed, n)
	}
	return n.Uint64(), true, nil
}

// quantizedFieldsOf reads the seven field values of a record, in the order of the definition, as
// they are held: the integer fields by rule 0, in the order Axis, BlockSize, Packing, Width.
func quantizedFieldsOf(values []any) (quantizedFields, error) {
	var f quantizedFields
	axis, present, err := ruleZeroField("Axis", values[0], math.MaxUint8, true)
	if err != nil {
		return f, err
	}
	if present {
		a := uint8(axis)
		f.axis = &a
	}
	blockSize, _, err := ruleZeroField("BlockSize", values[1], math.MaxUint32, false)
	if err != nil {
		return f, err
	}
	packing, _, err := ruleZeroField("Packing", values[2], math.MaxUint8, false)
	if err != nil {
		return f, err
	}
	width, _, err := ruleZeroField("Width", values[5], math.MaxUint32, false)
	if err != nil {
		return f, err
	}
	f.blockSize, f.packing, f.width = uint32(blockSize), uint8(packing), uint32(width)
	f.scale, f.values, f.zeroPoint = values[3], values[4], values[6]
	if s, ok := f.scale.(*Tensor[float32]); ok && s == nil {
		f.scale = nil
	}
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

// quantizedFields is a record in the form the rules read: the integer fields, and the tensor
// fields as they are held (a tensor, a *LeaseRef, a handle, or anything else).
type quantizedFields struct {
	axis                     *uint8
	blockSize, width         uint32
	packing                  uint8
	scale, values, zeroPoint any
}

// fields is the record in the form the rules read: the fields as they were decoded while it keeps
// them, checked by rule 0, or else its exported fields, which always pass rule 0.
func (q *QuantizedTensor) fields() (quantizedFields, error) {
	if wire := q.wireFields(); wire != nil {
		return quantizedFieldsOf(wire)
	}
	f := quantizedFields{axis: q.Axis, blockSize: q.BlockSize, width: q.Width, packing: q.Packing,
		values: q.Values, zeroPoint: q.ZeroPoint}
	if q.Scale != nil {
		f.scale = q.Scale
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
// field, and the name of anything else that is not a tensor.
func shapeOf(field any) (*fieldShape, string) {
	switch v := field.(type) {
	case nil:
		return nil, ""
	case AnyTensor:
		if v.isNil() {
			return nil, ""
		}
		d := v.Type()
		return &fieldShape{d.Element, d.Sizes}, ""
	case AnyRaggedTensor:
		// A ragged value is named by its descriptor, never taken for its values tensor
		// (docs/tensor-ragged.md, "Inside other values").
		if v.isNil() {
			return nil, ""
		}
		return nil, v.Type().String()
	case *LeaseRef:
		if v == nil || v.Head == nil {
			return nil, ""
		}
		return headShape(v.Head)
	case *TensorHead:
		if v == nil {
			return nil, ""
		}
		return headShape(v)
	case TensorLoader:
		if rv := reflect.ValueOf(v); rv.Kind() == reflect.Pointer && rv.IsNil() {
			return nil, ""
		}
		if head := v.Head(); head != nil {
			return headShape(head)
		}
	}
	return nil, fmt.Sprintf("%T", field)
}

// headShape is the shape of a field that is a head: its tensor's, or for the head of a ragged
// value its ragged descriptor as the name of something that is not a tensor.
func headShape(head *TensorHead) (*fieldShape, string) {
	if head.Ragged != nil {
		return nil, head.Ragged.Descriptor.String()
	}
	return &fieldShape{head.Element, head.Shape}, ""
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

// validate checks the fields by rules 1 to 5 of "Validation", in their order, from the element
// types and shapes alone; rule 0 was checked when the fields were read.
func (f quantizedFields) validate() error {
	// Rule 1: the element of Values.
	values, other := shapeOf(f.values)
	if other != "" {
		return quantizedFail("`Values` must be a tensor of a quantized element type, not %s.", other)
	}
	if values == nil {
		return quantizedFail("`Values` must be a tensor of a quantized element type, not Null.")
	}
	if !quantizedElements[values.element] {
		return quantizedFail("`Values` must be a tensor of a quantized element type, not %s.", values.element)
	}

	// Rule 2: the packing and the width.
	known := int(f.packing) < len(packingNames)
	named := fmt.Sprintf("packing %d", f.packing)
	if known {
		named = "packing " + packingNames[f.packing]
	}
	logical := values.shape
	if f.packing != 0 {
		if values.element != TruUInt8 || len(values.shape) == 0 {
			return quantizedFail("`Values` with %s must be a tensor of UInt8 of rank 1 or more, not %s.", named, values.text())
		}
		last := values.shape[len(values.shape)-1]
		if known {
			bytes := (uint64(f.width) + 1) / 2
			if uint64(last) != bytes {
				return quantizedFail("`Values` with %s and width %d must have %d in its last dimension, not %d.", named, f.width, bytes, last)
			}
		} else if f.width == 0 && last != 0 {
			return quantizedFail("`Width` 0 with %s needs 0 in the last dimension of `Values`, not %d.", named, last)
		}
		logical = append(append([]int{}, values.shape[:len(values.shape)-1]...), int(f.width))
	} else if f.width != 0 {
		return quantizedFail("`Width` must be 0 without a packing, not %d.", f.width)
	}

	// Rule 3: a scale, and an axis inside the values.
	scale, other := shapeOf(f.scale)
	if other != "" {
		return quantizedFail("`Scale` must be a tensor of Float32, not %s.", other)
	}
	if scale == nil {
		return quantizedFail("`Scale` must not be null.")
	}
	// The field is declared Tensor<Float32>; only a head can say otherwise here.
	if scale.element != TruFloat32 {
		return quantizedFail("`Scale` must be a tensor of Float32, not %s.", scale.text())
	}
	if f.axis != nil && int(*f.axis) >= len(logical) {
		return quantizedFail("`Axis` %d is outside values of rank %d.", *f.axis, len(logical))
	}

	if !known {
		return nil
	}

	// Rule 4: the scale has one of the three forms, chosen by its rank and the block size.
	switch {
	case len(scale.shape) == 0:
		if f.axis != nil || f.blockSize != 0 {
			return quantizedFail("`Scale` of rank 0 must have a null `Axis` and block size 0.")
		}
	case f.axis == nil:
		return quantizedFail("`Scale` of rank %d needs an `Axis`.", len(scale.shape))
	case f.blockSize == 0:
		axis := int(*f.axis)
		if len(scale.shape) != 1 || scale.shape[0] != logical[axis] {
			return quantizedFail("`Scale` is %s and the values have %d along axis %d.", scale.text(), logical[axis], axis)
		}
	default:
		axis := int(*f.axis)
		needed := append([]int{}, logical...)
		needed[axis] = int((uint64(logical[axis]) + uint64(f.blockSize) - 1) / uint64(f.blockSize))
		if !sameShape(scale.shape, needed) {
			return quantizedFail("`Scale` is %s; block size %d on axis %d of %s needs %s.", scale.text(), f.blockSize,
				axis, shapeText(logical), shapeText(needed))
		}
	}

	// Rule 5: the zero point.
	zeroPoint, other := shapeOf(f.zeroPoint)
	if f.packing == QuantizedPackingFloat4E2M1 {
		if zeroPoint != nil || other != "" {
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
	if other != "" || (zeroPoint != nil && (zeroPoint.element != element || !sameShape(zeroPoint.shape, scale.shape))) {
		return quantizedFail("`ZeroPoint` must be null or a tensor of %s with shape %s.", element, shapeText(scale.shape))
	}
	return nil
}

// Validate checks the record by the rules of "Validation" (docs/tensor-quantized.md), in their
// order, from the element types and shapes alone: no element is read. Rule 0 reads the integer
// fields of a decoded record as they were sent (see QuantizedTensor). For a packing code this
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
// another value are not checked here.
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
	out := &QuantizedTensor{Axis: f.axis, BlockSize: f.blockSize, Packing: f.packing, Width: f.width,
		Values: loaded[1], ZeroPoint: loaded[2]}
	if loaded[0] != nil {
		scale, ok := loaded[0].(*Tensor[float32])
		if !ok {
			return nil, quantizedFail("`Scale` must be a tensor of Float32, not %s.", loaded[0])
		}
		out.Scale = scale
	}
	return out, nil
}

// resolved is a record that keeps its fields as they were decoded, and passed the rules, as a
// record of its own fields.
func (q *QuantizedTensor) resolved() (*QuantizedTensor, error) {
	f, err := q.fields()
	if err != nil {
		return nil, err
	}
	out := &QuantizedTensor{Axis: f.axis, BlockSize: f.blockSize, Packing: f.packing, Width: f.width}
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
			scale, ok := t.(*Tensor[float32])
			if !ok {
				return nil, quantizedFail("`Scale` must be a tensor of Float32, not %s.", t)
			}
			out.Scale = scale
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
	case *Tensor[float32]:
		return func(i int) float64 { return float64(v.Data[i]) }
	}
	// Validate admits no other element type for Values, ZeroPoint or Scale.
	panic(fmt.Sprintf("esiur: %s has no quantized elements", t))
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
// the logical shape (docs/tensor-quantized.md, "Dequantization"). It is evaluated in one order, so
// the bits are those of every library: value and zero point widened to float64 and subtracted
// (exact), multiplied by the scale widened to float64 (one rounding), and the product rounded once
// to float32, nearest even. Packed 4-bit values are unpacked first. It validates the record
// first, and refuses a packing code this library does not know with "Packing 9 is not known
// here."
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
		packed := q.Values.(*Tensor[uint8]).Data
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
			b := packed[row*rowBytes+column/2]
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

	// Strides of the logical shape and of the scale, for j from i.
	rank := len(logical)
	strides := make([]int, rank)
	for d, stride := rank-1, 1; d >= 0; d-- {
		strides[d] = stride
		stride *= logical[d]
	}
	scaleShape := q.Scale.Shape
	scaleStrides := make([]int, len(scaleShape))
	for d, stride := len(scaleShape)-1, 1; d >= 0; d-- {
		scaleStrides[d] = stride
		stride *= scaleShape[d]
	}
	blockSize := int(q.BlockSize)
	scaleIndex := func(index int) int {
		if len(scaleShape) == 0 {
			return 0 // per tensor
		}
		axis := int(*q.Axis)
		along := index / strides[axis] % logical[axis]
		if blockSize == 0 {
			return along // per axis
		}
		j := 0 // blocked: i with i[Axis] replaced by floor(i[Axis] / BlockSize)
		for d := 0; d < rank; d++ {
			at := index / strides[d] % logical[d]
			if d == axis {
				at /= blockSize
			}
			j += at * scaleStrides[d]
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
