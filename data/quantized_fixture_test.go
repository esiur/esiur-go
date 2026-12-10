package data

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
	"os"
	"reflect"
	"slices"
	"strconv"
	"testing"
)

// The quantized sections of the shared tensor vectors (testdata/tensor-v1.json,
// docs/tensor-quantized.md, "Conformance"): the FP8 narrowing table, the well-known definition
// of Esiur.QuantizedTensor with its fixed TypeDefInfo and references, records that compose to
// their bytes, read back and dequantize, and records the rules of "Validation" refuse.

type quantizedTensorJSON struct {
	Dtype   string       `json:"dtype"`
	Shape   FixtureShape `json:"shape"`
	Offsets [][]uint32   `json:"offsets,omitempty"`
	Data    string       `json:"data"`
}

type quantizedFieldsJSON struct {
	// Blocks is nil for null and an empty list for [].
	Blocks    []uint32             `json:"Blocks"`
	Packing   uint8                `json:"Packing"`
	Scale     *quantizedTensorJSON `json:"Scale"`
	Values    *quantizedTensorJSON `json:"Values"`
	Width     uint32               `json:"Width"`
	ZeroPoint *quantizedTensorJSON `json:"ZeroPoint"`
}

// quantizedOutcome is the outcome of a record at one place: an error, or a word for what happens
// instead ("notChecked" for a nested record on send).
type quantizedOutcome struct {
	ErrorType string `json:"errorType"`
	Code      int    `json:"code"`
	Local     bool   `json:"local"`
	Word      string `json:"-"`
}

func (o *quantizedOutcome) UnmarshalJSON(b []byte) error {
	if len(b) > 0 && b[0] == '"' {
		return json.Unmarshal(b, &o.Word)
	}
	type plain quantizedOutcome
	return json.Unmarshal(b, (*plain)(o))
}

// isRuntimeException is whether the outcome is Execution RuntimeException (code 0).
func (o quantizedOutcome) isRuntimeException() bool {
	return o.Word == "" && o.ErrorType == "Exception" && o.Code == 0
}

type quantizedFixture struct {
	JSONNested []struct {
		Name    string       `json:"name"`
		Element string       `json:"element"`
		JSON    string       `json:"json"`
		Shape   FixtureShape `json:"shape"`
		DataHex string       `json:"dataHex"`
	} `json:"jsonNested"`
	Float8Narrowing []struct {
		Name         string    `json:"name"`
		Kind         string    `json:"kind"`
		Element      string    `json:"element"`
		Input        string    `json:"input"`
		Bits         string    `json:"bits"`
		SaturateBits string    `json:"saturateBits"`
		SignVisible  bool      `json:"signVisible"`
		Declared     string    `json:"declared"`
		List         []float64 `json:"list"`
		DataHex      string    `json:"dataHex"`
	} `json:"float8Narrowing"`
	WellKnown []struct {
		Name      string `json:"name"`
		Kind      string `json:"kind"`
		TypeDefID string `json:"typeDefId"`
		TypeName  string `json:"typeName"`
		Fields    []struct {
			Name string `json:"name"`
			Type string `json:"type"`
		} `json:"fields"`
		Canonical string `json:"canonical"`
		Answer    string `json:"answer"`
		Signature string `json:"signature"`
		Hex       string `json:"hex"`
		Nullable  bool   `json:"nullable"`
		Message   string `json:"message"`
	} `json:"wellKnown"`
	Quantized []struct {
		Name        string              `json:"name"`
		Hex         string              `json:"hex"`
		Fields      quantizedFieldsJSON `json:"fields"`
		Dequantized *struct {
			Shape FixtureShape `json:"shape"`
			Data  string       `json:"data"`
		} `json:"dequantized"`
		Refusal *string `json:"refusal"`
	} `json:"quantized"`
	QuantizedAccepts []struct {
		Name     string `json:"name"`
		Declared string `json:"declared"`
		Value    string `json:"value"`
	} `json:"quantizedAccepts"`
	QuantizedRejects []struct {
		Name    string              `json:"name"`
		Kind    string              `json:"kind"`
		Hex     string              `json:"hex"`
		Fields  quantizedFieldsJSON `json:"fields"`
		Message *string             `json:"message"`
		// Container and Records are those of a nested entry: what holds the record, and the
		// record types the value needs besides the built-in one.
		Container string                `json:"container"`
		Records   []quantizedRecordJSON `json:"records"`
		Outcomes  *struct {
			Send            string           `json:"send"`
			Argument        quantizedOutcome `json:"argument"`
			WrittenProperty quantizedOutcome `json:"writtenProperty"`
			ReturnValue     quantizedOutcome `json:"returnValue"`
			Reply           quantizedOutcome `json:"reply"`
			AttachReply     string           `json:"attachReply"`
			Notification    string           `json:"notification"`
			// StreamItem is the outcome of a stream item: Go has no streams to check.
			StreamItem *quantizedOutcome `json:"streamItem"`
		} `json:"outcomes"`
	} `json:"quantizedRejects"`
	QuantizedFields []struct {
		Name        string  `json:"name"`
		Hex         string  `json:"hex"`
		Message     *string `json:"message"`
		Dequantized *struct {
			Shape FixtureShape `json:"shape"`
			Data  string       `json:"data"`
		} `json:"dequantized"`
	} `json:"quantizedFields"`
}

func loadQuantizedFixture(t *testing.T) *quantizedFixture {
	t.Helper()
	raw, err := os.ReadFile("testdata/tensor-v1.json")
	if err != nil {
		t.Fatal(err)
	}
	var f quantizedFixture
	if err := json.Unmarshal(raw, &f); err != nil {
		t.Fatal(err)
	}
	return &f
}

// float64OfHex is the binary64 whose bits are 16 hex digits, big-endian: never a platform NaN.
func float64OfHex(t *testing.T, s string) float64 {
	t.Helper()
	return math.Float64frombits(binary.BigEndian.Uint64(unhex(t, s)))
}

func narrowTo(element string, f float64, saturate bool) (byte, func(byte) float32) {
	if element == "Float8E4M3" {
		return byte(Float8E4M3FromFloat64(f, saturate)), func(b byte) float32 { return Float8E4M3(b).Float32() }
	}
	return byte(Float8E5M2FromFloat64(f, saturate)), func(b byte) float32 { return Float8E5M2(b).Float32() }
}

// Go sees the sign of a NaN, so it checks the entries marked signVisible too. Casting rule 2 (a
// list of numbers for a declared FP8 tensor) is .NET's and TypeScript's alone: Go refuses a list
// for a declared tensor (docs/tensor-quantized.md, "Narrowing").
func TestFloat8NarrowingOfTheFixture(t *testing.T) {
	f := loadQuantizedFixture(t)
	signVisible, casts := 0, 0
	for _, e := range f.Float8Narrowing {
		if e.Kind == "cast" {
			casts++
			continue
		}
		if e.Kind != "narrow" {
			t.Fatalf("%s is of kind %q", e.Name, e.Kind)
		}
		if e.SignVisible {
			signVisible++
		}
		t.Run(e.Name, func(t *testing.T) {
			input := float64OfHex(t, e.Input)
			want := map[bool]byte{false: unhex(t, e.Bits)[0], true: unhex(t, e.SaturateBits)[0]}
			for _, saturate := range []bool{false, true} {
				got, widen := narrowTo(e.Element, input, saturate)
				if got != want[saturate] {
					t.Fatalf("%s narrows to %02x with saturate %v, want %02x", e.Input, got, saturate, want[saturate])
				}
				// The result widens to a value that narrows to itself.
				if back := widen(got); !math.IsNaN(float64(back)) {
					if again, _ := narrowTo(e.Element, float64(back), false); again != got {
						t.Fatalf("%02x widens to %v, which narrows to %02x", got, back, again)
					}
				}
			}
			// The float32 shorthands narrow by the default rule.
			if single := float32(input); float64(single) == input || math.IsNaN(input) {
				var got byte
				if e.Element == "Float8E4M3" {
					got = byte(Float8E4M3From(single))
				} else {
					got = byte(Float8E5M2From(single))
				}
				if got != want[false] {
					t.Fatalf("the float32 %v narrows to %02x, want %02x", single, got, want[false])
				}
			}
		})
	}
	if signVisible == 0 || casts != 1 {
		t.Fatalf("%d entries with a visible NaN sign, %d casts", signVisible, casts)
	}
}

// Go has no JSON form of a tensor, but a nested array of numbers is what the FP8 helpers narrow:
// each number is read as a float64 and narrowed once, by the default rule.
func TestFloat8NarrowsTheNumbersOfTheFixture(t *testing.T) {
	seen := map[string]int{}
	for _, e := range loadQuantizedFixture(t).JSONNested {
		if e.Element != "Float8E4M3" && e.Element != "Float8E5M2" {
			continue
		}
		seen[e.Element]++
		t.Run(e.Name, func(t *testing.T) {
			var nested any
			if err := json.Unmarshal([]byte(e.JSON), &nested); err != nil {
				t.Fatal(err)
			}
			numbers := numbersOf(nested)
			var tensor AnyTensor
			var err error
			if e.Element == "Float8E4M3" {
				elements := make([]Float8E4M3, len(numbers))
				for i, n := range numbers {
					elements[i] = Float8E4M3FromFloat64(n, false)
				}
				tensor, err = NewTensor(e.Shape, elements)
			} else {
				elements := make([]Float8E5M2, len(numbers))
				for i, n := range numbers {
					elements[i] = Float8E5M2FromFloat64(n, false)
				}
				tensor, err = NewTensor(e.Shape, elements)
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := tensor.Bytes(); !bytes.Equal(got, unhex(t, e.DataHex)) {
				t.Fatalf("%s narrows to %x, want %s", e.JSON, got, e.DataHex)
			}
		})
	}
	if seen["Float8E4M3"] == 0 || seen["Float8E5M2"] == 0 {
		t.Fatal("the fixture has no FP8 numbers")
	}
}

func TestFloat8WidensEveryPatternExactly(t *testing.T) {
	for bits := 0; bits < 256; bits++ {
		e4m3, e5m2 := Float8E4M3(bits), Float8E5M2(bits)
		// E5M2 is the upper byte of a binary16.
		if got, want := math.Float32bits(e5m2.Float32()), math.Float32bits(Float16(bits<<8).Float32()); got != want {
			t.Fatalf("E5M2 %02x widens to %08x, want %08x", bits, got, want)
		}
		value := e4m3.Float32()
		if bits&0x7F == 0x7F {
			if !math.IsNaN(float64(value)) || math.Float32bits(value)>>31 != uint32(bits>>7) {
				t.Fatalf("E4M3 %02x widens to %v", bits, value)
			}
			continue
		}
		if back := Float8E4M3From(value); back != e4m3 {
			t.Fatalf("E4M3 %02x widens to %v, which narrows to %02x", bits, value, byte(back))
		}
		if v := float64(e5m2.Float32()); !math.IsNaN(v) && Float8E5M2FromFloat64(v, false) != e5m2 {
			t.Fatalf("E5M2 %02x does not narrow back", bits)
		}
	}
	// The table of docs/tensor-quantized.md, "Element types".
	for value, want := range map[float32][2]byte{1: {0x38, 0x3C}, 0.5: {0x30, 0x38}, -2: {0xC0, 0xC0},
		448: {0x7E, 0x5F}, 57344: {0x7F, 0x7B}, 0x1p-6: {0x08, 0x24}, 0x1p-14: {0x00, 0x04}, 0x1p-9: {0x01, 0x18}, 0x1p-16: {0x00, 0x01}} {

		if got := [2]byte{byte(Float8E4M3From(value)), byte(Float8E5M2From(value))}; got != want {
			t.Errorf("%v narrows to %x, want %x", value, got, want)
		}
	}
	negativeZero := float32(math.Copysign(0, -1))
	if Float8E4M3From(negativeZero) != 0x80 || Float8E5M2From(negativeZero) != 0x80 {
		t.Fatal("-0 keeps its sign")
	}
}

func TestFloat8TensorsTravelAsTheirBits(t *testing.T) {
	// Tensor<Float8E4M3>[4] holding 1, -2, 448 and NaN, and Tensor<Float8E5M2>[5] holding 1, -2,
	// 57344, +Infinity and NaN (docs/tensor-quantized.md, "Element types").
	e4m3 := MustTensor([]int{4}, []Float8E4M3{0x38, 0xC0, 0x7E, 0x7F})
	e5m2 := MustTensor([]int{5}, []Float8E5M2{0x3C, 0xC0, 0x7B, 0x7C, 0x7E})
	for tensor, want := range map[AnyTensor]string{
		e4m3: "880b491a01040000003" + "8c07e7f",
		e5m2: "880c491b01050000003cc07b7c7e",
	} {
		wire := MustCompose(tensor)
		if hex.EncodeToString(wire) != want {
			t.Fatalf("%s composes to %x, want %s", tensor, wire, want)
		}
		back, err := Parse(wire)
		if err != nil || reflect.TypeOf(back) != reflect.TypeOf(tensor) || !TensorsEqual(back.(AnyTensor), tensor) {
			t.Fatalf("%s reads back as %#v (%v)", tensor, back, err)
		}
	}
	// Never UInt8, never the other FP8 type.
	if _, ok := TensorData[uint8](mustParse(t, MustCompose(e4m3))); ok {
		t.Fatal("Float8E4M3 elements were read as uint8")
	}
	region := MustTensor([]int{1}, []uint8{0x38})
	if err := e4m3.AssignRegion(TensorRegion{Offset: []int{0}, Value: region}); err == nil {
		t.Fatal("a region of UInt8 was assigned into Float8E4M3 elements")
	}
	if T.Tensor(T.F8E4M3, Free).Accepts(T.Tensor(T.F8E5M2, 2)) || T.Tensor(T.F8E4M3, Free).Accepts(T.Tensor(T.U8, 2)) {
		t.Fatal("a declaration of Float8E4M3 accepts Float8E4M3 elements alone")
	}
	if got := hex.EncodeToString(T.Tensor(T.F8E4M3, Free, 4096).Compose()); got != "491a02ffffffff00100000" {
		t.Fatalf("Tensor<Float8E4M3>[*, 4096] is %s", got)
	}
	if got := TruOf(reflect.TypeOf(e5m2), nil).String(); got != "Tensor<Float8E5M2>" {
		t.Fatalf("a *Tensor[Float8E5M2] is declared %s", got)
	}
	if element, ok := TensorElementOf(reflect.TypeOf(e4m3)); !ok || element != TruFloat8E4M3 {
		t.Fatalf("the element of a *Tensor[Float8E4M3] is %v", element)
	}
	if d, err := ParseTensorType("Float8E4M3[*,768]"); err != nil || d.String() != "Tensor<Float8E4M3>[*,768]" {
		t.Fatalf("Float8E4M3[*,768] reads as %v (%v)", d, err)
	}
	if zero, err := NewZeroTensor(TruFloat8E5M2, []int{2}); err != nil || reflect.TypeOf(zero) != reflect.TypeOf(e5m2) {
		t.Fatalf("a zero Float8E5M2 tensor is %T (%v)", zero, err)
	}
}

func mustParse(t *testing.T, wire []byte) any {
	t.Helper()
	v, err := Parse(wire)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestTensorOnlyElementTypes(t *testing.T) {
	for _, id := range []TruIdentifier{TruFloat16, TruBFloat16, TruFloat8E4M3, TruFloat8E5M2} {
		if !id.IsTensorOnly() || TensorElementSize(id) == 0 {
			t.Fatalf("%s is a tensor-only element type", id)
		}
		element := TruPrimitive{Kind: id}
		descriptors := map[string][]byte{
			"alone":         {byte(id)},
			"nullable":      T.Nullable(element).Compose(),
			"a list":        T.List(element).Compose(),
			"a map's value": T.Map(T.I32, element).Compose(),
			"a tuple":       T.Tuple(T.I32, element).Compose(),
		}
		for name, raw := range descriptors {
			_, _, err := ParseTru(raw, 0, len(raw), DefaultMaximumTypeMetadataDepth)
			if !errors.Is(err, ErrParse) || err.Error() != id.String()+" is valid only as the element type of a tensor." {
				t.Errorf("%s in %s: %v", id, name, err)
			}
		}
	}
	for _, id := range []TruIdentifier{TruUInt8, TruFloat32, TruTensor} {
		if id.IsTensorOnly() {
			t.Fatalf("%s is not tensor-only", id)
		}
	}
	if TensorElementSize(TruFloat8E4M3) != 1 || TruFloat8E4M3.String() != "Float8E4M3" || TruFloat8E5M2.String() != "Float8E5M2" {
		t.Fatal("an FP8 element is one byte")
	}
}

// ---- the well-known definition -------------------------------------------------------------

func TestWellKnownDefinitionsOfTheFixture(t *testing.T) {
	builtIn, ok := WellKnownByID(QuantizedTensorTypeDefID)
	if !ok {
		t.Fatal("Esiur.QuantizedTensor is not built in")
	}
	for _, e := range loadQuantizedFixture(t).WellKnown {
		t.Run(e.Name, func(t *testing.T) {
			switch e.Kind {
			case "definition":
				id, err := strconv.ParseUint(e.TypeDefID, 10, 64)
				if err != nil || id != QuantizedTensorTypeDefID {
					t.Fatalf("id %s", e.TypeDefID)
				}
				def := builtIn.Definition
				if def.ID != id || def.Name != e.TypeName || def.Kind != KindRecord || len(def.Properties) != len(e.Fields) {
					t.Fatalf("the definition is %#v", def)
				}
				for i, field := range e.Fields {
					if def.Properties[i].Name != field.Name || hex.EncodeToString(def.Properties[i].ValueType.Compose()) != field.Type {
						t.Fatalf("field %d is %s %s, want %s %s", i, def.Properties[i].Name, def.Properties[i].ValueType, field.Name, field.Type)
					}
				}
				if hex.EncodeToString(builtIn.Canonical) != e.Canonical || hex.EncodeToString(builtIn.Answer) != e.Answer {
					t.Fatal("the fixed TypeDefInfo is not the fixture's")
				}
				if strconv.FormatUint(builtIn.Signature, 10) != e.Signature || strconv.FormatUint(SignatureOf(builtIn.Canonical), 10) != e.Signature {
					t.Fatalf("signature %d, of the canonical form %d, want %s", builtIn.Signature, SignatureOf(builtIn.Canonical), e.Signature)
				}
				// The answer decodes to the definition, under its id and with its signature; the
				// canonical form has neither.
				answer, ok := mustParse(t, builtIn.Answer).(*TypeDefInfo)
				if !ok || answer.ID != id || answer.Name != e.TypeName || answer.Kind != KindRecord ||
					answer.Signature == nil || strconv.FormatUint(*answer.Signature, 10) != e.Signature || len(answer.Properties) != len(e.Fields) || len(e.Fields) != 6 {
					t.Fatalf("the answer reads as %#v", answer)
				}
				for i, property := range answer.Properties {
					if property.Name != e.Fields[i].Name || hex.EncodeToString(property.ValueType.Compose()) != e.Fields[i].Type {
						t.Fatalf("the answer's property %d is %s %v", i, property.Name, property.ValueType)
					}
				}
				canonical, ok := mustParse(t, builtIn.Canonical).(*TypeDefInfo)
				if !ok || canonical.ID != 0 || canonical.Signature != nil || canonical.Name != e.TypeName {
					t.Fatalf("the canonical form reads as %#v", canonical)
				}
			case "reference":
				declared := T.QuantizedTensor.WithNullable(e.Nullable)
				if got := hex.EncodeToString(declared.Compose()); got != e.Hex {
					t.Fatalf("composes to %s, want %s", got, e.Hex)
				}
				raw := unhex(t, e.Hex)
				read, used, err := ParseTru(raw, 0, len(raw), DefaultMaximumTypeMetadataDepth)
				reference, ok := read.(TruTypeDef)
				if err != nil || used != 9 || !ok || reference.Remote || strconv.FormatUint(reference.TypeID, 10) != e.TypeDefID ||
					reference.Nullable() != e.Nullable || !reference.Match(T.QuantizedTensor) {
					t.Fatalf("reads as %v (%d bytes, %v)", read, used, err)
				}
			case "signatureReference":
				// Without a registry: the name comes from the built-in table.
				var registry *TypeRegistry
				got, err := T.QuantizedTensor.appendTo(nil, registry.NameOf)
				if err != nil || hex.EncodeToString(got) != e.Hex {
					t.Fatalf("hashes to %x, want %s (%v)", got, e.Hex, err)
				}
				name64 := binary.LittleEndian.AppendUint64([]byte{0x46}, Name64(QuantizedTensorName))
				if hex.EncodeToString(name64) != e.Hex {
					t.Fatal("the reference is not 46 and name64(Esiur.QuantizedTensor)")
				}
			case "reject":
				raw := unhex(t, e.Hex)
				if _, _, err := ParseTru(raw, 0, len(raw), DefaultMaximumTypeMetadataDepth); !errors.Is(err, ErrParse) || err.Error() != e.Message {
					t.Fatalf("parsed with %v, want %q", err, e.Message)
				}
			default:
				t.Fatalf("an entry of kind %q", e.Kind)
			}
		})
	}
}

func TestTheWellKnownRangeIsReserved(t *testing.T) {
	type mine struct{ A int32 }
	registry := NewTypeRegistry()
	for _, id := range []uint64{WellKnownTypeDefFirst, QuantizedTensorTypeDefID, WellKnownTypeDefLast} {
		want := "TypeDef id " + strconv.FormatUint(id, 10) + " is reserved for well-known definitions."
		if _, err := registry.RegisterRecord(mine{}, "Mine", id); err == nil || err.Error() != want {
			t.Fatalf("RegisterRecord with id %d: %v", id, err)
		}
		if _, err := registry.Add(&TypeDefinition{ID: id, Kind: KindRecord, Name: "Mine"}); err == nil || err.Error() != want {
			t.Fatalf("Add with id %d: %v", id, err)
		}
		if _, err := registry.RegisterEnum(int32(0), "Level", id); err == nil || err.Error() != want {
			t.Fatalf("RegisterEnum with id %d: %v", id, err)
		}
	}
	const named = "TypeDef name Esiur.QuantizedTensor is reserved for a well-known definition."
	if _, err := registry.RegisterRecord(mine{}, QuantizedTensorName, 0); err == nil || err.Error() != named {
		t.Fatalf("RegisterRecord by name: %v", err)
	}
	if _, err := registry.RegisterEnum(int32(0), QuantizedTensorName, 0); err == nil || err.Error() != named {
		t.Fatalf("RegisterEnum by name: %v", err)
	}
	if _, err := registry.RegisterRecord(QuantizedTensor{}, "", 0); err == nil || err.Error() != named {
		t.Fatalf("RegisterRecord of the Go type: %v", err)
	}
	if registry.Len() != 0 {
		t.Fatal("a refused registration took an id")
	}
	// The counter never reaches the range, and an id below it is still the caller's to take.
	if def, err := registry.RegisterRecord(mine{}, "", WellKnownTypeDefFirst-1); err != nil || def.ID != WellKnownTypeDefFirst-1 {
		t.Fatalf("an id below the range: %v", err)
	}
	// Every registry, a nil one too, has the built-in.
	var none *TypeRegistry
	for _, r := range []*TypeRegistry{none, registry} {
		if def, ok := r.ByID(QuantizedTensorTypeDefID); !ok || def.Name != QuantizedTensorName {
			t.Fatal("the built-in is not found by id")
		}
		if def, ok := r.DefinitionOf(&QuantizedTensor{}); !ok || def.ID != QuantizedTensorTypeDefID {
			t.Fatal("the built-in is not found by Go type")
		}
		if name, err := r.NameOf(QuantizedTensorTypeDefID); err != nil || name != QuantizedTensorName {
			t.Fatalf("the built-in is named %q (%v)", name, err)
		}
	}
	if _, ok := none.ByID(QuantizedTensorTypeDefID + 1); ok {
		t.Fatal("a reserved id with no built-in was found")
	}
	if got := TruOf(reflect.TypeOf(QuantizedTensor{}), nil); !got.Match(T.QuantizedTensor) || got.Nullable() {
		t.Fatalf("QuantizedTensor is declared %v", got)
	}
	if got := TruOf(reflect.TypeOf(&QuantizedTensor{}), nil); !got.Match(T.QuantizedTensor) || !got.Nullable() {
		t.Fatalf("*QuantizedTensor is declared %v", got)
	}
	if got := GoTypeOf(T.QuantizedTensor, nil); got != reflect.TypeOf(QuantizedTensor{}) {
		t.Fatalf("T.QuantizedTensor decodes to %v", got)
	}
	if got := hex.EncodeToString(T.Nullable(T.QuantizedTensor).Compose()); got != "c601ffffffffffffff" {
		t.Fatalf("the nullable reference is %s", got)
	}
}

// ---- records -------------------------------------------------------------------------------

func (e *quantizedTensorJSON) tensor(t *testing.T) AnyTensor {
	t.Helper()
	if e == nil {
		return nil
	}
	tensor, err := TensorFromBytes(elementNamed(t, e.Dtype), e.Shape, unhex(t, e.Data))
	if err != nil {
		t.Fatal(err)
	}
	return tensor
}

// value is what a tensor field of an entry holds: nil, a tensor, or a ragged value.
func (e *quantizedTensorJSON) value(t *testing.T) any {
	t.Helper()
	if e == nil {
		return nil
	}
	if e.Offsets == nil {
		return e.tensor(t)
	}
	ragged, err := RaggedFromBytes(elementNamed(t, e.Dtype), e.Shape, e.Offsets, unhex(t, e.Data))
	if err != nil {
		t.Fatal(err)
	}
	return ragged
}

// composable is what composes to the record of an entry: the QuantizedTensor its fields hold,
// or, when a field is a ragged value, which no Go field holds, the record of the well-known
// definition with its fields as they travel.
func (f quantizedFieldsJSON) composable(t *testing.T) any {
	t.Helper()
	ragged := false
	for _, field := range []*quantizedTensorJSON{f.Scale, f.Values, f.ZeroPoint} {
		ragged = ragged || (field != nil && field.Offsets != nil)
	}
	if !ragged {
		return f.record(t)
	}
	var blocks any
	if f.Blocks != nil {
		blocks = f.Blocks
	}
	def, _ := WellKnownByID(QuantizedTensorTypeDefID)
	return &LeasedRecord{Definition: def.Definition,
		Values: []any{blocks, f.Packing, f.Scale.value(t), f.Values.value(t), f.Width, f.ZeroPoint.value(t)}}
}

// record is the QuantizedTensor the fields of an entry hold.
func (f quantizedFieldsJSON) record(t *testing.T) *QuantizedTensor {
	t.Helper()
	return &QuantizedTensor{Blocks: f.Blocks, Packing: f.Packing, Width: f.Width,
		Scale: f.Scale.tensor(t), Values: f.Values.tensor(t), ZeroPoint: f.ZeroPoint.tensor(t)}
}

func describeQuantizedTensor(t AnyTensor) any {
	if t == nil || t.isNil() {
		return nil
	}
	d := t.Type()
	return map[string]any{"dtype": fixtureDtypeName(d.Element), "shape": append([]int{}, d.Sizes...), "data": hex.EncodeToString(t.Bytes())}
}

// describeQuantizedField is a tensor field of a record read back: its tensor, or the ragged
// value the record keeps in the form it was decoded in (index is the field's in the definition).
func describeQuantizedField(q QuantizedTensor, index int, held AnyTensor) any {
	if wire := q.wireFields(); wire != nil {
		if r := AsRagged(wire[index]); r != nil {
			d := r.Type()
			return map[string]any{"dtype": fixtureDtypeName(d.Element), "shape": FixtureShapeJSON(d.Sizes),
				"offsets": r.OffsetLists(), "data": hex.EncodeToString(r.ValuesTensor().Bytes())}
		}
	}
	return describeQuantizedTensor(held)
}

// describeQuantized is a record read back, in the form of the quantized sections: Blocks is null
// for a nil list and [] for an empty one.
func describeQuantized(t *testing.T, value any) any {
	t.Helper()
	q, ok := value.(QuantizedTensor)
	if !ok {
		t.Fatalf("read as %T, not a QuantizedTensor", value)
	}
	return map[string]any{"Blocks": q.Blocks, "Packing": q.Packing, "Scale": describeQuantizedField(q, 2, q.Scale),
		"Values": describeQuantizedField(q, 3, q.Values), "Width": q.Width, "ZeroPoint": describeQuantizedField(q, 5, q.ZeroPoint)}
}

func sameAsJSON(t *testing.T, got, want any) bool {
	t.Helper()
	normal := func(v any) any {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		var out any
		_ = json.Unmarshal(b, &out)
		return out
	}
	return reflect.DeepEqual(normal(got), normal(want))
}

func TestQuantizedRecordsOfTheFixture(t *testing.T) {
	entries := loadQuantizedFixture(t).Quantized
	if len(entries) < 15 {
		t.Fatal("the quantized section lost its entries")
	}
	for _, e := range entries {
		t.Run(e.Name, func(t *testing.T) {
			record := e.Fields.record(t)
			// Without a registry: the definition is built in.
			if got := hex.EncodeToString(MustCompose(record)); got != e.Hex {
				t.Fatalf("composes to\n%s, want\n%s", got, e.Hex)
			}
			if got := hex.EncodeToString(MustCompose(*record)); got != e.Hex {
				t.Fatalf("by value, composes to %s", got)
			}
			read := mustParse(t, unhex(t, e.Hex))
			if !sameAsJSON(t, describeQuantized(t, read), e.Fields) {
				t.Fatalf("reads back as %v, want %+v", describeQuantized(t, read), e.Fields)
			}
			back := read.(QuantizedTensor)
			if err := back.Validate(); err != nil {
				t.Fatal(err)
			}
			if err := ValidateQuantized(read); err != nil {
				t.Fatal(err)
			}
			real, err := back.Dequantize()
			if e.Dequantized == nil {
				if err == nil || e.Refusal == nil || err.Error() != *e.Refusal {
					t.Fatalf("dequantized with %v, want %v", err, e.Refusal)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(real.Shape, append([]int{}, e.Dequantized.Shape...)) || hex.EncodeToString(real.Bytes()) != e.Dequantized.Data {
				t.Fatalf("dequantizes to %v %x, want %v %s", real.Shape, real.Bytes(), e.Dequantized.Shape, e.Dequantized.Data)
			}
		})
	}
}

func TestQuantizedAcceptsOfTheFixture(t *testing.T) {
	for _, e := range loadQuantizedFixture(t).QuantizedAccepts {
		t.Run(e.Name, func(t *testing.T) {
			raw := unhex(t, e.Declared)
			declared, _, err := ParseTru(raw, 0, len(raw), DefaultMaximumTypeMetadataDepth)
			if err != nil || !declared.Match(T.QuantizedTensor) {
				t.Fatalf("declared %v (%v)", declared, err)
			}
			value := mustParse(t, unhex(t, e.Value))
			target := reflect.TypeOf(QuantizedTensor{})
			if declared.Nullable() {
				target = reflect.PointerTo(target)
			}
			if value == nil {
				if !declared.Nullable() {
					t.Fatal("Null for a member that is not nullable")
				}
			} else if _, ok := value.(QuantizedTensor); !ok {
				t.Fatalf("read as %T", value)
			}
			// A member of the declared Go type takes the value, as argument binding does.
			converted, err := Convert(value, target)
			if err != nil {
				t.Fatal(err)
			}
			if !TruOf(target, nil).Match(declared) || TruOf(target, nil).Nullable() != declared.Nullable() {
				t.Fatalf("%v is not declared %v", target, declared)
			}
			if err := ValidateQuantized(converted.Interface()); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestQuantizedRejectsOfTheFixture(t *testing.T) {
	entries := loadQuantizedFixture(t).QuantizedRejects
	kinds := map[string]int{}
	for _, e := range entries {
		kinds[e.Kind]++
		t.Run(e.Name, func(t *testing.T) {
			switch e.Kind {
			case "record":
				// The composer and the parser never validate: the record travels and decodes.
				record := e.Fields.composable(t)
				if got := hex.EncodeToString(MustCompose(record)); got != e.Hex {
					t.Fatalf("composes to\n%s, want\n%s", got, e.Hex)
				}
				read := mustParse(t, unhex(t, e.Hex))
				if !sameAsJSON(t, describeQuantized(t, read), e.Fields) {
					t.Fatalf("reads back as %v", describeQuantized(t, read))
				}
				back := read.(QuantizedTensor)
				err := back.Validate()
				var refusal *QuantizedTensorError
				var declaration *TensorDeclarationError
				if err == nil || err.Error() != *e.Message || !errors.As(err, &refusal) || !errors.As(err, &declaration) {
					t.Fatalf("validates with %v, want %q", err, *e.Message)
				}
				if declaration.Message != *e.Message {
					t.Fatalf("the declaration error says %q", declaration.Message)
				}
				for _, value := range []any{back, &back, record} {
					if err := ValidateQuantized(value); err == nil || err.Error() != *e.Message {
						t.Fatalf("ValidateQuantized(%T) is %v", value, err)
					}
				}
				// So does every helper, which validates first.
				if _, err := back.Dequantize(); err == nil || err.Error() != *e.Message {
					t.Fatalf("dequantizes with %v", err)
				}
				// Execution RuntimeException (code 0) wherever the record meets a member.
				o := e.Outcomes
				if o == nil || o.Send != "refused" || o.Argument.Code != 0 || o.Argument.ErrorType != "Exception" ||
					o.WrittenProperty.Code != 0 || o.ReturnValue.Code != 0 || o.Reply.Code != 0 || !o.Reply.Local ||
					o.AttachReply != "attachFails" || o.Notification != "dropped" {
					t.Fatalf("outcomes %+v", o)
				}
			case "nested":
				nestedRejectOfTheFixture(t, e.Container, e.Records, e.Hex, e.Fields, *e.Message)
				o := e.Outcomes
				if o == nil || o.Send != "notChecked" || o.ReturnValue.Word != "notChecked" ||
					!o.Argument.isRuntimeException() || !o.WrittenProperty.isRuntimeException() ||
					!o.Reply.isRuntimeException() || !o.Reply.Local || o.AttachReply != "attachFails" ||
					o.Notification != "dropped" || o.StreamItem == nil || !o.StreamItem.isRuntimeException() {
					t.Fatalf("outcomes %+v", o)
				}
			case "reference":
				raw := unhex(t, e.Hex)
				if _, _, err := ParseTru(raw, 0, len(raw), DefaultMaximumTypeMetadataDepth); !errors.Is(err, ErrParse) || err.Error() != *e.Message {
					t.Fatalf("parsed with %v, want %q", err, *e.Message)
				}
				// So does a value that carries it.
				value := append([]byte{0x88, byte(len(raw))}, raw...)
				if _, err := Parse(value); !errors.Is(err, ErrParse) || err.Error() != *e.Message {
					t.Fatalf("a value parsed with %v", err)
				}
			default:
				t.Fatalf("an entry of kind %q", e.Kind)
			}
		})
	}
	if kinds["record"] < 15 || kinds["nested"] != 4 || kinds["reference"] < 2 {
		t.Fatalf("the rejects are %v", kinds)
	}
	var containers []string
	for _, e := range entries {
		if e.Kind == "nested" {
			containers = append(containers, e.Container)
		}
	}
	if !slices.Equal(containers, []string{"list", "map", "tuple", "record"}) {
		t.Fatalf("the nested entries are in %v", containers)
	}
}

// Rule 0: the integer fields sent as other types. The parser decodes the record whatever its
// fields hold; the rule judges the fields by the type they were sent as and then by value, and a
// refused record composes back as it was received.
func TestQuantizedFieldsOfTheFixture(t *testing.T) {
	f := loadQuantizedFixture(t)
	entries := f.QuantizedFields
	refused, accepted := 0, 0
	for _, e := range entries {
		t.Run(e.Name, func(t *testing.T) {
			read := mustParse(t, unhex(t, e.Hex))
			back, ok := read.(QuantizedTensor)
			if !ok {
				t.Fatalf("read as %T", read)
			}
			err := back.Validate()
			if e.Message == nil {
				accepted++
				if err != nil {
					t.Fatal(err)
				}
				if err := ValidateQuantized(read); err != nil {
					t.Fatal(err)
				}
				real, err := back.Dequantize()
				if err != nil {
					t.Fatal(err)
				}
				if e.Dequantized == nil || !reflect.DeepEqual(real.Shape, append([]int{}, e.Dequantized.Shape...)) ||
					hex.EncodeToString(real.Bytes()) != e.Dequantized.Data {
					t.Fatalf("dequantizes to %v %x", real.Shape, real.Bytes())
				}
				// Every field passed, so each is held in its Go field and written again in its
				// declared type: the record of the quantized section with the same fields.
				if back.wireFields() != nil {
					t.Fatal("a record whose fields fit keeps them as they were decoded")
				}
				again := hex.EncodeToString(MustCompose(back))
				declared := false
				for _, q := range f.Quantized {
					declared = declared || q.Hex == again
				}
				if !declared {
					t.Fatalf("composes again to %s, which is no record of the quantized section", again)
				}
				return
			}
			refused++
			message := *e.Message
			var refusal *QuantizedTensorError
			var declaration *TensorDeclarationError
			if err == nil || err.Error() != message || !errors.As(err, &refusal) || !errors.As(err, &declaration) {
				t.Fatalf("validates with %v, want %q", err, message)
			}
			for _, value := range []any{back, &back} {
				if err := ValidateQuantized(value); err == nil || err.Error() != message {
					t.Fatalf("ValidateQuantized(%T) is %v", value, err)
				}
			}
			if _, err := back.Dequantize(); err == nil || err.Error() != message {
				t.Fatalf("dequantizes with %v", err)
			}
			// Composed back as it was received, by value and by reference.
			for _, value := range []any{back, &back} {
				if got := hex.EncodeToString(MustCompose(value)); got != e.Hex {
					t.Fatalf("composes to\n%s, want\n%s", got, e.Hex)
				}
			}
			// As a leased record, the same fields give the same refusal, before anything loads.
			wire := back.wireFields()
			if wire == nil {
				t.Fatal("the decoded fields were not kept")
			}
			def, _ := WellKnownByID(QuantizedTensorTypeDefID)
			leased := &LeasedRecord{Definition: def.Definition, Values: append([]any{}, wire...)}
			if err := ValidateQuantized(leased); err == nil || err.Error() != message {
				t.Fatalf("the leased record validates with %v", err)
			}
			if _, err := QuantizedTensorFromLeased(context.Background(), leased); err == nil || err.Error() != message {
				t.Fatalf("FromLeased with %v", err)
			}
			// A field changed in code makes the record its own fields again.
			changed := back
			changed.Width++
			if changed.wireFields() != nil || back.wireFields() == nil {
				t.Fatal("a changed record still holds the decoded fields")
			}
			if err := changed.Validate(); err != nil && err.Error() == message {
				t.Fatalf("the changed record is refused by the decoded fields: %v", err)
			}
			blocks := back
			blocks.Blocks = append([]uint32{7}, back.Blocks...)
			if blocks.wireFields() != nil {
				t.Fatal("a record with other Blocks still holds the decoded fields")
			}
		})
	}
	if refused != 23 || accepted != 6 {
		t.Fatalf("%d refused and %d accepted entries in quantizedFields", refused, accepted)
	}
}

// A record built in code with typed fields always passes rule 0, and rule 0 goes by the type a
// field holds before its value.
func TestQuantizedTypedFieldsPassRuleZero(t *testing.T) {
	q := &QuantizedTensor{Blocks: []uint32{math.MaxUint32, 0}, Packing: 255, Width: math.MaxUint32}
	if f, err := q.fields(); err != nil || !reflect.DeepEqual(f.blocks, q.Blocks) || f.width != math.MaxUint32 || f.packing != 255 {
		t.Fatalf("%+v %v", f, err)
	}
	const width = "QuantizedTensor `Width` must be an integer from 0 to 4294967295"
	// Not an integer type: the message with no tail, whatever the value.
	for _, value := range []any{nil, true, 1.5, float32(4), float64(4), "4", math.Inf(1), float32(-2), 1e20,
		Decimal{Lo: 4}, Float16(0x4400), []uint32{4}} {
		if _, err := ruleZeroField("Width", value, math.MaxUint32); err == nil || err.Error() != width+"." {
			t.Fatalf("%T %v: %v", value, value, err)
		}
	}
	// An integer type out of range: named in decimal.
	for _, c := range []struct {
		value any
		text  string
	}{{Int128{Hi: 1}, "18446744073709551616"}, {int8(-2), "-2"}, {uint64(1) << 32, "4294967296"}, {int64(-1), "-1"}} {
		if _, err := ruleZeroField("Width", c.value, math.MaxUint32); err == nil || err.Error() != width+", not "+c.text+"." {
			t.Fatalf("%T %v: %v", c.value, c.value, err)
		}
	}
	for _, value := range []any{UInt128{Lo: 4}, Int128{Lo: 4}, int8(4), uint8(4), uint16(4), uint64(4), int(4)} {
		if n, err := ruleZeroField("Width", value, math.MaxUint32); err != nil || n != 4 {
			t.Fatalf("%T: %d %v", value, n, err)
		}
	}

	// Blocks: Null, or a typed list of an integer type with every item in range.
	for _, c := range []struct {
		value any
		want  []uint32
	}{{nil, nil}, {[]uint32(nil), nil}, {[]int64(nil), nil}, {[]uint32{}, []uint32{}}, {[]uint32{1, 0}, []uint32{1, 0}},
		{[]int8{1, 4}, []uint32{1, 4}}, {[]uint16{1, 4}, []uint32{1, 4}}, {[]int32{1, 4}, []uint32{1, 4}},
		{[]uint64{1, math.MaxUint32}, []uint32{1, math.MaxUint32}}, {[]Int128{{Lo: 3}}, []uint32{3}},
		{[]UInt128{{Lo: 3}}, []uint32{3}}, {[]int{2, 3}, []uint32{2, 3}}} {
		got, ok := integerListOf(c.value)
		if !ok || (got == nil) != (c.want == nil) || !reflect.DeepEqual(append([]uint32{}, got...), append([]uint32{}, c.want...)) {
			t.Fatalf("%T %v is read as %v (%v)", c.value, c.value, got, ok)
		}
	}
	for _, value := range []any{[]any{uint8(1), uint8(4)}, []float32{1, 4}, []float64{1}, []uint8{1, 4}, uint8(4), "1,4", true,
		[]int32{-1, 1}, []uint64{1, 1 << 32}, []Int128{{Hi: 1}}, []bool{true}, []string{"1"}, map[string]any{}} {
		if got, ok := integerListOf(value); ok {
			t.Fatalf("%T %v is read as the blocks %v", value, value, got)
		}
	}
	// The list a record is given is not the list the rules keep.
	given := []uint32{1, 4}
	read, _ := integerListOf(given)
	given[0] = 9
	if read[0] != 1 {
		t.Fatal("the blocks read share the list they were read from")
	}
}

// Blocks sent as a TypedList<UInt8> is a list of integers; RawData, which decodes to the same
// []uint8, is not, and is written again as it arrived.
func TestQuantizedBlocksTellATypedListOfUInt8FromRawData(t *testing.T) {
	tail := "0800" + "8807490a000000003e" + "880f4904020200000002000000" + "01020304" + "0800" + "00"
	record := func(blocks string) []byte {
		body := "4601ffffffffffffff" + blocks + tail
		return unhex(t, "88"+hex.EncodeToString([]byte{byte(len(body) / 2)})+body)
	}
	typed := mustParse(t, record("88064803"+"08000800")).(QuantizedTensor)
	if typed.wireFields() != nil || !reflect.DeepEqual(typed.Blocks, []uint32{0, 0}) {
		t.Fatalf("a TypedList<UInt8> is read as %v", typed.Blocks)
	}
	if err := typed.Validate(); err != nil {
		t.Fatal(err)
	}
	raw := record("48020000")
	bytesOnly := mustParse(t, raw).(QuantizedTensor)
	err := bytesOnly.Validate()
	if err == nil || err.Error() != "QuantizedTensor `Blocks` must be null or a list of integers from 0 to 4294967295." {
		t.Fatalf("RawData in Blocks validates with %v", err)
	}
	if got := MustCompose(bytesOnly); !bytes.Equal(got, raw) {
		t.Fatalf("composes again to %x, want %x", got, raw)
	}
}

func TestQuantizedBlocksHelpers(t *testing.T) {
	if got := QuantizedPerAxis(3, 1); !reflect.DeepEqual(got, []uint32{0, 1, 0}) {
		t.Fatalf("per axis 1 of rank 3 is %v", got)
	}
	if got := QuantizedBlocked(3, 2, 32); !reflect.DeepEqual(got, []uint32{1, 1, 32}) {
		t.Fatalf("blocked by 32 along axis 2 of rank 3 is %v", got)
	}
	if got := QuantizedBlocked(1, 0, math.MaxUint32); !reflect.DeepEqual(got, []uint32{math.MaxUint32}) {
		t.Fatalf("the largest block is %v", got)
	}
	panics := func(want string, f func()) {
		t.Helper()
		defer func() {
			if got := recover(); got != want {
				t.Fatalf("panicked with %v, want %q", got, want)
			}
		}()
		f()
	}
	panics("Axis 3 is outside rank 2.", func() { QuantizedPerAxis(2, 3) })
	panics("Axis -1 is outside rank 2.", func() { QuantizedBlocked(2, -1, 4) })
	panics("Axis 0 is outside rank 0.", func() { QuantizedPerAxis(0, 0) })
	panics("Block size 0 is not from 1 to 4294967295.", func() { QuantizedBlocked(2, 1, 0) })

	// The scale shapes of the table of "The shape of Scale", and the forms beside it.
	for _, c := range []struct {
		logical []int
		blocks  []uint32
		want    []int
	}{{[]int{4, 6}, nil, []int{}}, {[]int{4, 6}, QuantizedPerAxis(2, 0), []int{4}}, {[]int{4, 6}, QuantizedBlocked(2, 1, 4), []int{4, 2}},
		{[]int{4, 6}, []uint32{2, 3}, []int{2, 2}}, {[]int{5, 7}, []uint32{2, 3}, []int{3, 3}}, {[]int{4, 6}, []uint32{0, 0}, []int{}},
		{[]int{4, 6}, []uint32{1, 8}, []int{4, 1}}, {[]int{2, 0}, []uint32{0, 4}, []int{0}}, {[]int{}, []uint32{}, []int{}},
		{[]int{3, 5}, []uint32{0, math.MaxUint32}, []int{1}}} {
		if got := scaleShapeOf(c.logical, c.blocks); !reflect.DeepEqual(got, c.want) {
			t.Fatalf("blocks %v of %v need %v, want %v", c.blocks, c.logical, got, c.want)
		}
	}
}

// An empty Blocks that is not nil is a list with no item, sent as one: valid only for values of
// rank 0, where it means what nil means. A list of zeros is sent as it is.
func TestQuantizedBlocksKeepNilEmptyAndZerosApart(t *testing.T) {
	scalar := func(blocks []uint32) *QuantizedTensor {
		return &QuantizedTensor{Blocks: blocks, Scale: MustTensor([]int{}, []float32{0.5}), Values: MustTensor([]int{}, []int8{3})}
	}
	null, empty := MustCompose(scalar(nil)), MustCompose(scalar([]uint32{}))
	if bytes.Equal(null, empty) || null[11] != 0x00 || empty[11] != 0xC1 {
		t.Fatalf("nil composes to %x and an empty list to %x", null, empty)
	}
	for _, wire := range [][]byte{null, empty} {
		back := mustParse(t, wire).(QuantizedTensor)
		if (back.Blocks == nil) != bytes.Equal(wire, null) || len(back.Blocks) != 0 {
			t.Fatalf("%x reads back with Blocks %#v", wire, back.Blocks)
		}
		if got := MustCompose(back); !bytes.Equal(got, wire) {
			t.Fatalf("%x composes again to %x", wire, got)
		}
		real, err := back.Dequantize()
		if err != nil || len(real.Shape) != 0 || real.Data[0] != 1.5 {
			t.Fatalf("dequantizes to %v (%v)", real, err)
		}
	}
	matrix := &QuantizedTensor{Blocks: []uint32{}, Scale: MustTensor([]int{}, []float32{0.5}), Values: MustTensor([]int{2, 3}, make([]int8, 6))}
	if err := matrix.Validate(); err == nil || err.Error() != "QuantizedTensor `Blocks` has 0 items and the values have rank 2." {
		t.Fatalf("an empty list for values of rank 2 validates with %v", err)
	}
	matrix.Blocks = []uint32{0, 0}
	if err := matrix.Validate(); err != nil {
		t.Fatal(err)
	}
	back := mustParse(t, MustCompose(matrix)).(QuantizedTensor)
	if !reflect.DeepEqual(back.Blocks, []uint32{0, 0}) {
		t.Fatalf("a list of zeros reads back as %#v", back.Blocks)
	}
}

// quantizedRecordJSON is a record type a nested entry needs, in the form of the lease sections.
type quantizedRecordJSON struct {
	TypeDefID string `json:"typeDefId"`
	Name      string `json:"name"`
	Fields    []struct {
		Name string `json:"name"`
		Type string `json:"type"`
	} `json:"fields"`
}

// nestedOuter is the Go type of the record LeasedOuter of the lease sections.
type nestedOuter struct {
	Inner any `esiur:"inner"`
	Step  any `esiur:"step"`
}

// nestedRejectOfTheFixture checks a nested entry of quantizedRejects (docs/tensor-quantized.md, "A
// record inside another value"): the value composes to hex, the parser notes the record it
// decodes, the check on send passes the value and the check on receipt refuses it with message.
func nestedRejectOfTheFixture(t *testing.T, container string, records []quantizedRecordJSON, wire string, fields quantizedFieldsJSON, message string) {
	t.Helper()
	registry := NewTypeRegistry()
	for _, r := range records {
		id, err := strconv.ParseUint(r.TypeDefID, 10, 64)
		if err != nil || r.Name != "LeasedOuter" {
			t.Fatalf("a record %s %s", r.TypeDefID, r.Name)
		}
		def := &TypeDefinition{ID: id, Kind: KindRecord, Name: r.Name, GoType: reflect.TypeOf(nestedOuter{})}
		for _, f := range r.Fields {
			raw := unhex(t, f.Type)
			tru, used, err := ParseTru(raw, 0, len(raw), DefaultMaximumTypeMetadataDepth)
			if err != nil || used != len(raw) {
				t.Fatalf("the type of %s: %v", f.Name, err)
			}
			def.Properties = append(def.Properties, TypeDefProperty{Name: f.Name, ValueType: tru})
		}
		if _, err := registry.Add(def); err != nil {
			t.Fatal(err)
		}
	}
	if want := map[bool]int{true: 1, false: 0}[container == "record"]; len(records) != want {
		t.Fatalf("%d records for a %s", len(records), container)
	}

	record := fields.record(t)
	var value any
	var innerOf func(read any) any
	switch container {
	case "list":
		value = []any{record}
		innerOf = func(read any) any { return read.([]any)[0] }
	case "map":
		value = Map{{Key: "k", Value: record}}
		innerOf = func(read any) any { v, _ := read.(Map).Get("k"); return v }
	case "tuple":
		value = TypedTuple{Types: []Tru{T.String, T.QuantizedTensor}, Values: []any{"a", *record}}
		innerOf = func(read any) any { return read.(TypedTuple).Values[1] }
	case "record":
		value = nestedOuter{Inner: record, Step: "x"}
		innerOf = func(read any) any { return read.(nestedOuter).Inner }
	default:
		t.Fatalf("a record in a %s", container)
	}
	composed, err := (&Composer{Types: registry}).Compose(value)
	if err != nil {
		t.Fatal(err)
	}
	if got := hex.EncodeToString(composed); got != wire {
		t.Fatalf("composes to\n%s, want\n%s", got, wire)
	}

	before := WellKnownRecordsDecoded()
	read, err := NewParser(registry).Parse(unhex(t, wire))
	if err != nil {
		t.Fatal(err)
	}
	// The parser's note, which is what makes a receiver walk the value.
	if WellKnownRecordsDecoded() != before+1 {
		t.Fatalf("the parser noted %d records", WellKnownRecordsDecoded()-before)
	}
	if inner := innerOf(read); !sameAsJSON(t, describeQuantized(t, inner), fields) {
		t.Fatalf("reads back as %v", describeQuantized(t, inner))
	}
	// The value composes again to its bytes.
	again, err := (&Composer{Types: registry}).Compose(read)
	if err != nil || hex.EncodeToString(again) != wire {
		t.Fatalf("composes again to %x (%v)", again, err)
	}

	// A sender checks the top level only; a receiver every record in the value.
	if err := ValidateQuantized(value); err != nil {
		t.Fatalf("a sender checks it: %v", err)
	}
	if err := ValidateQuantizedReceived(read, false); err != nil {
		t.Fatalf("checked without the note: %v", err)
	}
	var refusal *QuantizedTensorError
	for _, err := range []error{ValidateQuantizedNested(read), ValidateQuantizedReceived(read, true), ValidateQuantizedNested(value)} {
		if err == nil || err.Error() != message || !errors.As(err, &refusal) {
			t.Fatalf("refused with %v, want %q", err, message)
		}
	}
}

// The check on receipt walks lists, map values, tuples and records at any depth, in order, and
// nothing else: not the keys of a map.
func TestANestedQuantizedTensorIsFoundAtAnyDepth(t *testing.T) {
	scale := MustTensor([]int{}, []float32{1})
	good := QuantizedTensor{Scale: scale, Values: MustTensor([]int{2}, []int8{1, 2})}
	float := QuantizedTensor{Scale: scale, Values: MustTensor([]int{2}, []float32{1, 2})}
	noScale := QuantizedTensor{Values: MustTensor([]int{2}, []int8{1, 2})}
	const floatMessage = "QuantizedTensor `Values` must be a tensor of a quantized element type, not Float32."
	const scaleMessage = "QuantizedTensor `Scale` must not be null."
	deep := any(&float)
	for range 50 {
		deep = []any{deep}
	}
	outer := &TypeDefinition{ID: 2, Kind: KindRecord, Name: "LeasedOuter"}
	for _, c := range []struct {
		name    string
		value   any
		message string
	}{
		{"valid records", []any{good, &good, Map{{Key: 1, Value: good}}}, ""},
		{"a key is not walked", Map{{Key: noScale, Value: "x"}}, ""},
		{"in byte order", []any{Map{{Key: noScale, Value: "x"}}, TypedTuple{Values: []any{[]QuantizedTensor{good}, nestedOuter{Inner: []any{float}}}}, noScale}, floatMessage},
		{"at any depth", deep, floatMessage},
		{"a typed list", []QuantizedTensor{good, noScale}, scaleMessage},
		{"a Go map in the order of its keys", map[string]QuantizedTensor{"b": noScale, "a": float}, floatMessage},
		{"a record by pointer", &nestedOuter{Inner: &noScale}, scaleMessage},
		{"a record with leases", &LeasedRecord{Definition: outer, Values: []any{[]any{float}, "x"}}, floatMessage},
		{"tensors and numbers hold none", []any{scale, []int32{1}, "x", nil}, ""},
	} {
		err := ValidateQuantizedNested(c.value)
		if (c.message == "" && err != nil) || (c.message != "" && (err == nil || err.Error() != c.message)) {
			t.Fatalf("%s: %v, want %q", c.name, err, c.message)
		}
		// Without the parser's note only the top level is checked.
		if err := ValidateQuantizedReceived(c.value, false); err != nil {
			t.Fatalf("%s: checked without the note: %v", c.name, err)
		}
	}
}
