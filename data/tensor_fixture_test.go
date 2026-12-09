package data

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
	"os"
	"reflect"
	"strings"
	"testing"
)

// The shared tensor vectors (testdata/tensor-v1.json), produced by esiur-ts with
// tools/gen-tensor-fixture.mjs and checked by esiur-dotnet and esiur-python as well: every
// library composes the same bytes and reads them back.

type tensorFixture struct {
	FixtureVersion  int `json:"fixtureVersion"`
	ProtocolVersion int `json:"protocolVersion"`
	Descriptors     []struct {
		Name     string `json:"name"`
		Element  string `json:"element"`
		Nullable bool   `json:"nullable"`
		Rank     *int   `json:"rank"`
		Sizes    []*int `json:"sizes"`
		Hex      string `json:"hex"`
	} `json:"descriptors"`
	Tensors    []fixtureTensor `json:"tensors"`
	FloatLists []struct {
		Name    string `json:"name"`
		Element string `json:"element"`
		DataHex string `json:"dataHex"`
		Hex     string `json:"hex"`
	} `json:"floatLists"`
	FloatMaps []struct {
		Name         string  `json:"name"`
		Keys         []int32 `json:"keys"`
		ValueElement string  `json:"valueElement"`
		ValuesHex    string  `json:"valuesHex"`
		Hex          string  `json:"hex"`
	} `json:"floatMaps"`
	TensorLists []struct {
		Name    string          `json:"name"`
		Element string          `json:"element"`
		Items   []fixtureTensor `json:"items"`
		Hex     string          `json:"hex"`
	} `json:"tensorLists"`
	Rejects []struct {
		Name string `json:"name"`
		Hex  string `json:"hex"`
	} `json:"rejects"`
	Regions []struct {
		Name    string       `json:"name"`
		Dtype   string       `json:"dtype"`
		Shape   FixtureShape `json:"shape"`
		Offsets [][]uint32   `json:"offsets"`
		Offset  []int        `json:"offset"`
		Size    []int        `json:"size"`
		Whole   string       `json:"whole"`
		Region  string       `json:"region"`
		Patch   string       `json:"patch"`
		After   string       `json:"after"`
	} `json:"regions"`
	RegionRejects []struct {
		Name    string       `json:"name"`
		Dtype   string       `json:"dtype"`
		Shape   FixtureShape `json:"shape"`
		Offsets [][]uint32   `json:"offsets"`
		Offset  []int        `json:"offset"`
		Size    []int        `json:"size"`
		Message string       `json:"message"`
	} `json:"regionRejects"`
	JSONNested []struct {
		Name    string       `json:"name"`
		Element string       `json:"element"`
		JSON    string       `json:"json"`
		Shape   FixtureShape `json:"shape"`
		DataHex string       `json:"dataHex"`
	} `json:"jsonNested"`
	Heads []struct {
		Name       string       `json:"name"`
		Position   string       `json:"position"`
		Dtype      string       `json:"dtype"`
		Shape      FixtureShape `json:"shape"`
		Offsets    [][]uint32   `json:"offsets"`
		ByteLength int64        `json:"byteLength"`
		Hex        string       `json:"hex"`
	} `json:"heads"`
}

type fixtureTensor struct {
	Name    string       `json:"name"`
	Element string       `json:"element"`
	Shape   FixtureShape `json:"shape"`
	Offsets [][]uint32   `json:"offsets"`
	DataHex string       `json:"dataHex"`
	Hex     string       `json:"hex"`
}

func loadTensorFixture(t *testing.T) *tensorFixture {
	t.Helper()
	raw, err := os.ReadFile("testdata/tensor-v1.json")
	if err != nil {
		t.Fatal(err)
	}
	var f tensorFixture
	if err := json.Unmarshal(raw, &f); err != nil {
		t.Fatal(err)
	}
	return &f
}

func unhex(t *testing.T, s string) []byte {
	t.Helper()
	b, err := hex.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// fixtureDtypes is the dtype of each element type, as the fixture's JSON and lease sections
// write it: the lowercased element name, except for the two FP8 types, whose dtype names the
// variant (docs/tensor-quantized.md, "JSON"). Go has no JSON form, so the table is the tests'.
var fixtureDtypes = func() map[TruIdentifier]string {
	names := map[TruIdentifier]string{}
	for id := range tensorElementSizes {
		names[id] = strings.ToLower(id.String())
	}
	names[TruFloat8E4M3] = "float8_e4m3fn"
	names[TruFloat8E5M2] = "float8_e5m2"
	return names
}()

// fixtureDtypeName is the dtype of an element type.
func fixtureDtypeName(element TruIdentifier) string { return fixtureDtypes[element] }

// fixtureElementOfDtype is the element type of a dtype; false for a name that is none.
func fixtureElementOfDtype(dtype string) (TruIdentifier, bool) {
	for id, name := range fixtureDtypes {
		if name == dtype {
			return id, true
		}
	}
	return 0, false
}

// elementNamed finds an element type by its name in either spelling: "Float32" or its dtype,
// "float32", "float8_e4m3fn". ParseTensorType folds "bfloat16" to BFloat16 but never
// "float8_e4m3fn" to Float8E4M3, so the dtype table is read first.
func elementNamed(t *testing.T, name string) TruPrimitive {
	t.Helper()
	if id, ok := fixtureElementOfDtype(name); ok {
		return TruPrimitive{Kind: id}
	}
	d, err := ParseTensorType(name)
	if err != nil {
		t.Fatal(err)
	}
	return TruPrimitive{Kind: d.Element}
}

func (f fixtureTensor) build(t *testing.T) AnyTensor {
	t.Helper()
	tensor, err := TensorFromBytes(elementNamed(t, f.Element), f.Shape, unhex(t, f.DataHex))
	if err != nil {
		t.Fatal(err)
	}
	return tensor
}

func TestTheFixtureIsTheOneThisLibrarySpeaks(t *testing.T) {
	f := loadTensorFixture(t)
	if f.FixtureVersion != 1 || f.ProtocolVersion != 2 {
		t.Fatalf("fixture %d of protocol %d", f.FixtureVersion, f.ProtocolVersion)
	}
	if len(f.Descriptors) != 44 || len(f.Tensors) != 70 || len(f.Rejects) != 33 || len(f.Regions) != 70 {
		t.Fatal("the fixture is not the one these tests were written for")
	}
	// The element types of the fixture are this library's: every one, and no other.
	elements := map[string]bool{}
	for _, e := range f.Tensors {
		elements[e.Element] = true
	}
	if len(elements) != len(tensorElementSizes) || len(fixtureDtypes) != len(tensorElementSizes) {
		t.Fatalf("the fixture has %d element types; this library has %d", len(elements), len(tensorElementSizes))
	}
	for name := range elements {
		if TensorElementSize(elementNamed(t, name).Kind) == 0 {
			t.Fatalf("%s is not an element type here", name)
		}
	}
}

func TestTensorDescriptors(t *testing.T) {
	for _, e := range loadTensorFixture(t).Descriptors {
		t.Run(e.Name, func(t *testing.T) {
			descriptor := TensorType{Element: elementNamed(t, e.Element).Kind, IsNullable: e.Nullable}
			if e.Rank == nil {
				descriptor.AnyRank = true
			} else {
				descriptor.Sizes = []int{}
				for _, size := range e.Sizes {
					if size == nil {
						descriptor.Sizes = append(descriptor.Sizes, Free)
					} else {
						descriptor.Sizes = append(descriptor.Sizes, *size)
					}
				}
			}
			wire := unhex(t, e.Hex)
			if got := descriptor.Compose(); !bytes.Equal(got, wire) {
				t.Fatalf("composed %x, want %x", got, wire)
			}
			back, used, err := ParseTru(wire, 0, len(wire), DefaultMaximumTypeMetadataDepth)
			if err != nil || used != len(wire) {
				t.Fatalf("parse: %v (%d bytes)", err, used)
			}
			if !descriptor.Match(back) || back.Nullable() != e.Nullable || back.String() != descriptor.String() {
				t.Fatalf("parsed %v, want %v", back, descriptor)
			}
			again, err := ParseTensorType(descriptor.String())
			if err != nil || !again.Match(descriptor) || again.IsNullable != e.Nullable {
				t.Fatalf("%q reads as %v (%v)", descriptor.String(), again, err)
			}
			value, err := Parse(MustCompose(descriptor))
			if err != nil || !descriptor.Match(value.(Tru)) {
				t.Fatalf("as a value: %v (%v)", value, err)
			}
		})
	}
}

func TestTensorValues(t *testing.T) {
	for _, e := range loadTensorFixture(t).Tensors {
		t.Run(e.Name, func(t *testing.T) {
			tensor := e.build(t)
			wire := unhex(t, e.Hex)
			if got := MustCompose(tensor); !bytes.Equal(got, wire) {
				t.Fatalf("composed %x, want %x", got, wire)
			}
			if got, err := ComposeTensor(tensor); err != nil || !bytes.Equal(got, wire) {
				t.Fatalf("stored form %x, want %x (%v)", got, wire, err)
			}
			value, err := Parse(wire)
			if err != nil {
				t.Fatal(err)
			}
			// The Go type of a decoded tensor is the one of its element type.
			back, ok := value.(AnyTensor)
			if !ok || reflect.TypeOf(value) != reflect.TypeOf(tensor) || !TensorsEqual(back, tensor) {
				t.Fatalf("parsed %v", value)
			}
			stored, err := ParseStoredTensor(wire)
			if err != nil || !TensorsEqual(stored, tensor) {
				t.Fatalf("stored tensor: %v (%v)", stored, err)
			}
		})
	}
}

func floatsOf(t *testing.T, element, dataHex string) any {
	raw := unhex(t, dataHex)
	if element == "Float32" {
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(le32(raw[i*4:]))
		}
		return out
	}
	out := make([]float64, len(raw)/8)
	for i := range out {
		out[i] = math.Float64frombits(le64(raw[i*8:]))
	}
	return out
}

func TestPackedFloatLists(t *testing.T) {
	for _, e := range loadTensorFixture(t).FloatLists {
		t.Run(e.Name, func(t *testing.T) {
			values := floatsOf(t, e.Element, e.DataHex)
			wire := unhex(t, e.Hex)
			if got := MustCompose(values); !bytes.Equal(got, wire) {
				t.Fatalf("composed %x, want %x", got, wire)
			}
			back, err := Parse(wire)
			if err != nil || reflect.TypeOf(back) != reflect.TypeOf(values) {
				t.Fatalf("parsed %T (%v)", back, err)
			}
			// Compared as bytes, so a NaN keeps its payload.
			if got := MustCompose(back); !bytes.Equal(got, wire) {
				t.Fatalf("recomposed %x, want %x", got, wire)
			}
			if _, err := ParseStoredTensor(wire); !errors.Is(err, ErrNotStoredTensor) {
				t.Fatalf("a float list read as a stored tensor: %v", err)
			}
		})
	}
}

func TestPackedFloatListsOfOtherNumbers(t *testing.T) {
	got := MustCompose(TypedList{Element: T.F32, Values: []any{1, 2.5, float32(-1), math.NaN(), 1e300}})
	want := MustCompose([]float32{1, 2.5, -1, math.Float32frombits(canonicalNaN32), float32(math.Inf(1))})
	if !bytes.Equal(got, want) {
		t.Fatalf("composed %x, want %x", got, want)
	}
	if _, err := Compose(TypedList{Element: T.F64, Values: []any{"x"}}); err == nil {
		t.Fatal("a string was packed as a float")
	}
	// A nullable element is not packed: each element keeps its own header.
	nullable := MustCompose(TypedList{Element: T.Nullable(T.F32), Values: []any{float32(1.5), nil}})
	back, err := Parse(nullable)
	if err != nil || !reflect.DeepEqual(back, []any{float32(1.5), nil}) {
		t.Fatalf("nullable floats: %#v (%v)", back, err)
	}
}

func TestPackedFloatMaps(t *testing.T) {
	for _, e := range loadTensorFixture(t).FloatMaps {
		t.Run(e.Name, func(t *testing.T) {
			values := reflect.ValueOf(floatsOf(t, e.ValueElement, e.ValuesHex))
			entries := Map{}
			for i, key := range e.Keys {
				entries = append(entries, MapEntry{key, values.Index(i).Interface()})
			}
			wire := unhex(t, e.Hex)
			typed := TypedMap{Key: T.I32, Value: elementNamed(t, e.ValueElement), Entries: entries}
			if got := MustCompose(typed); !bytes.Equal(got, wire) {
				t.Fatalf("composed %x, want %x", got, wire)
			}
			back, err := Parse(wire)
			if err != nil || reflect.ValueOf(back).Len() != len(e.Keys) {
				t.Fatalf("parsed %#v (%v)", back, err)
			}
		})
	}
}

func TestListsOfTensors(t *testing.T) {
	for _, e := range loadTensorFixture(t).TensorLists {
		t.Run(e.Name, func(t *testing.T) {
			items := make([]any, len(e.Items))
			for i, item := range e.Items {
				items[i] = item.built(t)
			}
			wire := unhex(t, e.Hex)
			// A list of ragged values is a TypedList<Ragged<E>> of any rank.
			var element Tru = T.AnyTensor(elementNamed(t, e.Element))
			if len(e.Items) > 0 && e.Items[0].Offsets != nil {
				element = T.AnyRagged(elementNamed(t, e.Element))
			}
			list := TypedList{Element: element, Values: items}
			if got := MustCompose(list); !bytes.Equal(got, wire) {
				t.Fatalf("composed %x, want %x", got, wire)
			}
			value, err := Parse(wire)
			back := reflect.ValueOf(value)
			if err != nil || back.Kind() != reflect.Slice || back.Len() != len(items) {
				t.Fatalf("parsed %#v (%v)", value, err)
			}
			for i := range items {
				got := back.Index(i).Interface()
				if r, isRagged := items[i].(AnyRaggedTensor); isRagged {
					if !sameRagged(AsRagged(got), r) {
						t.Fatalf("item %d is %v", i, got)
					}
				} else if item, _ := got.(AnyTensor); !TensorsEqual(item, items[i].(AnyTensor)) {
					t.Fatalf("item %d is %v", i, item)
				}
			}
			// A slice of one tensor type is such a list without being told.
			if typed, ok := value.([]*Tensor[float32]); ok && !bytes.Equal(MustCompose(typed), wire) {
				t.Fatalf("a []*Tensor[float32] composed %x, want %x", MustCompose(typed), wire)
			}
			if _, err := ParseStoredTensor(wire); !errors.Is(err, ErrNotStoredTensor) {
				t.Fatalf("a list read as a stored tensor: %v", err)
			}
		})
	}
}

func TestTensorBytesThatAreRefused(t *testing.T) {
	for _, e := range loadTensorFixture(t).Rejects {
		t.Run(e.Name, func(t *testing.T) {
			wire := unhex(t, e.Hex)
			if value, err := Parse(wire); !errors.Is(err, ErrParse) {
				t.Fatalf("parsed %#v (%v)", value, err)
			}
			if _, err := ParseStoredTensor(wire); !errors.Is(err, ErrNotStoredTensor) {
				t.Fatalf("read as a stored tensor: %v", err)
			}
		})
	}
}

// regionHolder is what a region is copied from and assigned into: a tensor, or a ragged value,
// whose regions are those of its values tensor.
type regionHolder interface {
	CopyRegion(offset, size []int) (AnyTensor, error)
	AssignRegion(region TensorRegion) error
}

func TestTensorRegions(t *testing.T) {
	for _, e := range loadTensorFixture(t).Regions {
		t.Run(e.Name, func(t *testing.T) {
			element := elementNamed(t, e.Dtype)
			var whole regionHolder
			var values AnyTensor
			if e.Offsets != nil {
				ragged, err := RaggedFromBytes(element, e.Shape, e.Offsets, unhex(t, e.Whole))
				if err != nil {
					t.Fatal(err)
				}
				whole, values = ragged, ragged.ValuesTensor()
			} else {
				tensor, err := TensorFromBytes(element, e.Shape, unhex(t, e.Whole))
				if err != nil {
					t.Fatal(err)
				}
				whole, values = tensor, tensor
			}
			region, err := whole.CopyRegion(e.Offset, e.Size)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(region.Type().Sizes, append([]int{}, e.Size...)) || !bytes.Equal(region.Bytes(), unhex(t, e.Region)) {
				t.Fatalf("region %v %x", region, region.Bytes())
			}
			patch, err := TensorFromBytes(element, e.Size, unhex(t, e.Patch))
			if err != nil {
				t.Fatal(err)
			}
			placed, err := NewTensorRegion(e.Offset, patch)
			if err != nil || !placed.FitsInto(values) {
				t.Fatalf("region %v does not fit (%v)", placed, err)
			}
			if err := whole.AssignRegion(placed); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(values.Bytes(), unhex(t, e.After)) {
				t.Fatalf("after %x", values.Bytes())
			}
		})
	}
}

func TestRegionsATensorDoesNotHave(t *testing.T) {
	for _, e := range loadTensorFixture(t).RegionRejects {
		t.Run(e.Name, func(t *testing.T) {
			var whole regionHolder
			if e.Offsets != nil {
				last := e.Offsets[len(e.Offsets)-1]
				descriptor := T.Tensor(elementNamed(t, e.Dtype), int(last[len(last)-1]))
				length, _ := descriptor.ContentLength()
				ragged, err := RaggedFromBytes(elementNamed(t, e.Dtype), e.Shape, e.Offsets, make([]byte, length))
				if err != nil {
					t.Fatal(err)
				}
				whole = ragged
			} else {
				descriptor := T.Tensor(elementNamed(t, e.Dtype), e.Shape...)
				length, _ := descriptor.ContentLength()
				tensor, err := TensorFromBytes(elementNamed(t, e.Dtype), e.Shape, make([]byte, length))
				if err != nil {
					t.Fatal(err)
				}
				whole = tensor
			}
			if _, err := whole.CopyRegion(e.Offset, e.Size); err == nil || err.Error() != e.Message {
				t.Fatalf("got %v, want %s", err, e.Message)
			}
		})
	}
}

func TestTensorElements(t *testing.T) {
	weights := &Tensor[float32]{Shape: []int{2, 3}, Data: []float32{0.5, 0.25, 1, 2, 3, 4}}
	if weights.String() != "Tensor<Float32>[2,3]" || weights.Len() != 6 || weights.Rank() != 2 {
		t.Fatalf("%v", weights)
	}
	decoded, err := Parse(MustCompose(weights))
	values, ok := TensorData[float32](decoded)
	if err != nil || !ok || !reflect.DeepEqual(values, weights.Data) {
		t.Fatalf("%v (%v)", decoded, err)
	}
	if _, ok := TensorData[float64](decoded); ok {
		t.Fatal("Float32 elements were read as float64")
	}
	if _, err := NewTensor([]int{2, 2}, []int16{1, 2, 3}); err == nil {
		t.Fatal("three elements filled a 2 by 2 tensor")
	}
	// A tensor whose elements do not fill its shape is not sent.
	if _, err := Compose(&Tensor[int16]{Shape: []int{2, 2}, Data: []int16{1, 2, 3}}); err == nil ||
		err.Error() != "A tensor of shape [2,2] has 4 elements; the data has 3." {
		t.Fatalf("%v", err)
	}
	if got := MustCompose((*Tensor[int16])(nil)); !bytes.Equal(got, []byte{IDNull}) {
		t.Fatalf("a nil tensor composed %x", got)
	}
	flags, err := Parse(MustCompose(MustTensor([]int{3}, []bool{true, false, true})))
	if back, _ := TensorData[bool](flags); err != nil || !reflect.DeepEqual(back, []bool{true, false, true}) {
		t.Fatalf("%v (%v)", flags, err)
	}
	scalar := MustTensor(nil, []int64{-7})
	if scalar.String() != "Tensor<Int64>[]" || scalar.Len() != 1 {
		t.Fatalf("%v", scalar)
	}
	copied := weights.Copy()
	copied.Data[0] = 1
	if TensorsEqual(weights, copied) || !TensorsEqual(weights, weights.Clone()) {
		t.Fatal("a copy shares its elements")
	}
	if alias := weights.SameBuffer().(*Tensor[float32]); alias == weights || &alias.Data[0] != &weights.Data[0] {
		t.Fatal("SameBuffer is a new object over the same elements")
	}
	// The Go type says the element type: any rank, until a shape is declared.
	if got := TruOf(reflect.TypeOf(weights), nil).String(); got != "Tensor<Float32>" {
		t.Fatalf("a *Tensor[float32] is declared %s", got)
	}
	if got := TruOf(reflect.TypeOf([]*Tensor[Float16]{}), nil).String(); got != "TypedList<Tensor<Float16>>" {
		t.Fatalf("a []*Tensor[Float16] is declared %s", got)
	}
}

func TestFloat16(t *testing.T) {
	for bits := 0; bits < 0x10000; bits++ {
		h := Float16(bits)
		f := h.Float32()
		if back := Float16From(f); back != h {
			t.Fatalf("0x%04x reads as %v and writes as 0x%04x", bits, f, uint16(back))
		}
	}
	cases := map[float32]Float16{1: 0x3C00, -2: 0xC000, 65504: 0x7BFF, 65520: 0x7C00, 1e-10: 0,
		float32(math.Inf(-1)): 0xFC00, 5.9604645e-8: 0x0001, 2.9802322e-8: 0x0000, 1.0004883: 0x3C00, 1.0014648: 0x3C02}
	for f, want := range cases {
		if got := Float16From(f); got != want {
			t.Errorf("%v writes as 0x%04x, want 0x%04x", f, uint16(got), uint16(want))
		}
	}
	halves := MustTensor([]int{2}, []Float16{Float16From(1.5), Float16From(-0.25)})
	value, err := Parse(MustCompose(halves))
	if err != nil || !TensorsEqual(AsTensor(value), halves) {
		t.Fatalf("%v (%v)", value, err)
	}
	if _, err := Parse(MustCompose(T.F16)); !errors.Is(err, ErrParse) {
		t.Fatalf("Float16 outside a tensor: %v", err)
	}
}

// bfloat16Of is a bfloat16 by its bits, as a float32 bit pattern of its own.
func bfloat16Of(bits uint32) float32 { return math.Float32frombits(bits) }

func TestBFloat16(t *testing.T) {
	for bits := 0; bits < 0x10000; bits++ {
		b := BFloat16(bits)
		f := b.Float32()
		if math.Float32bits(f) != uint32(bits)<<16 {
			t.Fatalf("0x%04x widens to 0x%08x", bits, math.Float32bits(f))
		}
		if back := BFloat16From(f); back != b {
			t.Fatalf("0x%04x reads as %v and writes as 0x%04x", bits, f, uint16(back))
		}
		if f != f {
			// The payload survives; widening to float64 may quiet a signalling NaN on the way.
			if back := BFloat16FromFloat64(float64(f)); back != b && back != b|0x40 {
				t.Fatalf("the NaN 0x%04x writes from a float64 as 0x%04x", bits, uint16(back))
			}
		} else if back := BFloat16FromFloat64(float64(f)); back != b {
			t.Fatalf("0x%04x reads as %v and writes from a float64 as 0x%04x", bits, f, uint16(back))
		}
	}
	cases := map[uint32]BFloat16{
		math.Float32bits(1): 0x3F80, math.Float32bits(-2): 0xC000, math.Float32bits(0.333984375): 0x3EAB,
		0x7F7FFFFF: 0x7F80, 0xFF7F7FFF: 0xFF7F, 0x7F800000: 0x7F80, 0xFF800000: 0xFF80, 0x80000000: 0x8000,
		0x00000001: 0x0000, 0x00008000: 0x0000, 0x00008001: 0x0001, 0x00018000: 0x0002,
		// A NaN keeps its sign and the top 7 bits of its payload, and stays a NaN when those are zero.
		0x7FC00000: 0x7FC0, 0xFFC5FFFF: 0xFFC5, 0x7F800001: 0x7F81, 0xFF80FFFF: 0xFF81, 0x7FFFFFFF: 0x7FFF,
	}
	for single, want := range cases {
		if got := BFloat16From(bfloat16Of(single)); got != want {
			t.Errorf("0x%08x writes as 0x%04x, want 0x%04x", single, uint16(got), uint16(want))
		}
	}
	wide := map[float64]BFloat16{
		1: 0x3F80, math.Inf(1): 0x7F80, math.Inf(-1): 0xFF80, math.Copysign(0, -1): 0x8000,
		1e39: 0x7F80, -1e39: 0xFF80, 1e300: 0x7F80, 1e-50: 0x0000, -1e-50: 0x8000,
		// 2^128 - 2^119 is the tie between the largest finite value and 2^128: an infinity.
		0x1p128 - 0x1p119: 0x7F80, math.Nextafter(0x1p128-0x1p119, 0): 0x7F7F,
		0x1p-133: 0x0001, 0x1p-134: 0x0000, math.Nextafter(0x1p-134, 1): 0x0001, 3 * 0x1p-134: 0x0002,
	}
	for f, want := range wide {
		if got := BFloat16FromFloat64(f); got != want {
			t.Errorf("%v writes as 0x%04x, want 0x%04x", f, uint16(got), uint16(want))
		}
	}
	// A NaN keeps its sign and the top 7 bits of its fraction, read from the float64's bits.
	nans := map[uint64]BFloat16{
		0x7FF8000000000000: 0x7FC0, 0xFFFA000000000000: 0xFFD0, 0x7FF4000000000000: 0x7FA0,
		0x7FF0000000000001: 0x7F81, 0xFFF0000000000001: 0xFF81,
	}
	for double, want := range nans {
		if got := BFloat16FromFloat64(math.Float64frombits(double)); got != want {
			t.Errorf("the NaN 0x%016x writes as 0x%04x, want 0x%04x", double, uint16(got), uint16(want))
		}
	}
}

func TestBFloat16RoundsToNearestEvenOnce(t *testing.T) {
	for bits := 0; bits < 0x10000; bits++ {
		if bits&0x7F80 == 0x7F80 {
			continue // an infinity or a NaN has no next value
		}
		b := BFloat16(bits)
		next := BFloat16(bits + 1) // one more unit of magnitude, in either sign
		even := b
		if bits&1 == 1 {
			even = next
		}
		// Halfway, a float32 rounds to the even neighbour, and so does the exact float64.
		middle := uint32(bits)<<16 | 0x8000
		if got := BFloat16From(bfloat16Of(middle)); got != even {
			t.Fatalf("the middle of 0x%04x and its next writes as 0x%04x", bits, uint16(got))
		}
		if got := BFloat16From(bfloat16Of(middle - 1)); got != b {
			t.Fatalf("below the middle of 0x%04x writes as 0x%04x", bits, uint16(got))
		}
		if got := BFloat16From(bfloat16Of(middle + 1)); got != next {
			t.Fatalf("above the middle of 0x%04x writes as 0x%04x", bits, uint16(got))
		}
		exact := float64(bfloat16Of(middle))
		if got := BFloat16FromFloat64(exact); got != even {
			t.Fatalf("the float64 middle of 0x%04x writes as 0x%04x", bits, uint16(got))
		}
		// Next to the middle, a float64 rounds to the float32 middle; rounding again from there
		// would take the even neighbour, which is wrong for one of these two.
		outward := math.Inf(1)
		if exact < 0 {
			outward = math.Inf(-1)
		}
		if got := BFloat16FromFloat64(math.Nextafter(exact, outward)); got != next {
			t.Fatalf("just past the middle of 0x%04x writes as 0x%04x", bits, uint16(got))
		}
		if got := BFloat16FromFloat64(math.Nextafter(exact, 0)); got != b {
			t.Fatalf("just short of the middle of 0x%04x writes as 0x%04x", bits, uint16(got))
		}
	}
}

// numbersOf flattens the numbers of a nested JSON array in row-major order.
func numbersOf(value any) []float64 {
	if list, ok := value.([]any); ok {
		var out []float64
		for _, item := range list {
			out = append(out, numbersOf(item)...)
		}
		return out
	}
	return []float64{value.(float64)}
}

// Go has no JSON form of a tensor, but a nested array of numbers is what BFloat16FromFloat64
// narrows: each number is read as a float64 and rounded once.
func TestBFloat16NarrowsTheNumbersOfTheFixture(t *testing.T) {
	seen := 0
	for _, e := range loadTensorFixture(t).JSONNested {
		if e.Element != "BFloat16" {
			continue
		}
		seen++
		t.Run(e.Name, func(t *testing.T) {
			var nested any
			if err := json.Unmarshal([]byte(e.JSON), &nested); err != nil {
				t.Fatal(err)
			}
			numbers := numbersOf(nested)
			elements := make([]BFloat16, len(numbers))
			for i, n := range numbers {
				elements[i] = BFloat16FromFloat64(n)
			}
			tensor, err := NewTensor(e.Shape, elements)
			if err != nil {
				t.Fatal(err)
			}
			if got := tensor.Bytes(); !bytes.Equal(got, unhex(t, e.DataHex)) {
				t.Fatalf("%s narrows to %x, want %s", e.JSON, got, e.DataHex)
			}
		})
	}
	if seen == 0 {
		t.Fatal("the fixture has no BFloat16 numbers")
	}
}

func TestBFloat16Tensors(t *testing.T) {
	weights := MustTensor([]int{2, 3}, []BFloat16{BFloat16From(1), BFloat16From(0.5), BFloat16From(-2),
		BFloat16(0x7F7F), BFloat16(0x0080), BFloat16(0x7FC5)})
	if weights.String() != "Tensor<BFloat16>[2,3]" {
		t.Fatalf("%v", weights)
	}
	wire := MustCompose(weights)
	if want := "8817" + "4919020200000003000000" + "803f003f00c07f7f8000c57f"; hex.EncodeToString(wire) != want {
		t.Fatalf("composed %x, want %s", wire, want)
	}
	if got := hex.EncodeToString(T.Tensor(T.BF16, 2, 3).Compose()); got != "4919020200000003000000" {
		t.Fatalf("the descriptor is %s", got)
	}
	value, err := Parse(wire)
	if err != nil || !TensorsEqual(AsTensor(value), weights) {
		t.Fatalf("%v (%v)", value, err)
	}
	// The bit patterns travel unchanged and stay BFloat16: never UInt16, never another float.
	if back, ok := TensorData[BFloat16](value); !ok || !reflect.DeepEqual(back, weights.Data) {
		t.Fatalf("%v", value)
	}
	if _, ok := TensorData[uint16](value); ok {
		t.Fatal("BFloat16 elements were read as uint16")
	}
	bits := MustTensor([]int{1, 3}, []uint16{0x3F80, 0x3F80, 0x3F80})
	if err := weights.AssignRegion(TensorRegion{Offset: []int{0, 0}, Value: bits}); err == nil {
		t.Fatal("a region of UInt16 was assigned into BFloat16 elements")
	}
	if CheckTensor("x", T.AnyTensor(T.BF16), bits) == nil || CheckTensor("x", T.AnyTensor(T.U16), weights) == nil ||
		CheckTensor("x", T.Tensor(T.BF16, Free, 3), weights) != nil {
		t.Fatal("a declaration of BFloat16 accepts BFloat16 elements alone")
	}
	if got := TruOf(reflect.TypeOf(weights), nil).String(); got != "Tensor<BFloat16>" {
		t.Fatalf("a *Tensor[BFloat16] is declared %s", got)
	}
	if element, ok := TensorElementOf(reflect.TypeOf(weights)); !ok || element != TruBFloat16 {
		t.Fatalf("the element of a *Tensor[BFloat16] is %v", element)
	}
	if TensorElementSize(TruBFloat16) != 2 || TruBFloat16.String() != "BFloat16" {
		t.Fatal("BFloat16 is two bytes")
	}
	if d, err := ParseTensorType("bfloat16[*,4]"); err != nil || d.String() != "Tensor<BFloat16>[*,4]" {
		t.Fatalf("%v (%v)", d, err)
	}
}

func TestBFloat16IsValidOnlyInATensor(t *testing.T) {
	descriptors := map[string][]byte{
		"alone":         {byte(TruBFloat16)},
		"nullable":      T.Nullable(T.BF16).Compose(),
		"a list":        T.List(T.BF16).Compose(),
		"a map's value": T.Map(T.I32, T.BF16).Compose(),
		"a map's key":   T.Map(T.BF16, T.I32).Compose(),
		"a tuple":       T.Tuple(T.I32, T.BF16).Compose(),
	}
	for name, raw := range descriptors {
		_, _, err := ParseTru(raw, 0, len(raw), DefaultMaximumTypeMetadataDepth)
		if !errors.Is(err, ErrParse) || err.Error() != "BFloat16 is valid only as the element type of a tensor." {
			t.Errorf("BFloat16 in %s: %v", name, err)
		}
	}
	if _, err := Parse(MustCompose(T.BF16)); !errors.Is(err, ErrParse) {
		t.Fatalf("BFloat16 outside a tensor: %v", err)
	}
	if _, err := Parse(MustCompose(T.F16)); err == nil || err.Error() != "Float16 is valid only as the element type of a tensor." {
		t.Fatalf("Float16 outside a tensor: %v", err)
	}
}

// The heads of the fixture's values: a head of every element type reads and composes the same.
func TestTensorHeadsOfTheFixture(t *testing.T) {
	for _, e := range loadTensorFixture(t).Heads {
		if e.Position != "value" {
			continue
		}
		t.Run(e.Name, func(t *testing.T) {
			raw := unhex(t, e.Hex)
			value, used, err := NewParser(nil).ParseStateAt(raw, 0)
			head, ok := value.(*TensorHead)
			if err != nil || !ok || used != len(raw) {
				t.Fatalf("read as %#v (%d of %d bytes, %v)", value, used, len(raw), err)
			}
			element := elementNamed(t, e.Dtype).Kind
			var built *TensorHead
			if e.Offsets != nil {
				// The head of a ragged value: its values tensor, and the descriptor and offsets.
				built, err = NewRaggedHead(T.Ragged(TruPrimitive{Kind: element}, e.Shape...), e.Offsets)
				if err != nil {
					t.Fatal(err)
				}
				if head.Ragged == nil || !head.Ragged.Descriptor.Match(built.Ragged.Descriptor) ||
					!reflect.DeepEqual(head.Ragged.Offsets, e.Offsets) {
					t.Fatalf("read %s with %v", head, head.Ragged)
				}
			} else if built, err = NewTensorHead(element, e.Shape...); err != nil {
				t.Fatal(err)
			}
			if head.Element != element || !reflect.DeepEqual(head.Shape, built.Shape) || head.ByteLength() != e.ByteLength {
				t.Fatalf("read %s (%d bytes)", head, head.ByteLength())
			}
			if got := hex.EncodeToString(MustCompose(built)); got != e.Hex {
				t.Fatalf("composes to %s, want %s", got, e.Hex)
			}
		})
	}
}

func TestTensorDeclarations(t *testing.T) {
	declared := T.Tensor(T.F32, Free, 4)
	if declared.String() != "Tensor<Float32>[*,4]" || declared.IsFixed() {
		t.Fatalf("%v", declared)
	}
	fits := MustTensor([]int{3, 4}, make([]float32, 12))
	wrong := MustTensor([]int{2, 3}, make([]float32, 6))
	if err := CheckTensor("Property `batch`", declared, fits); err != nil {
		t.Fatal(err)
	}
	err := CheckTensor("Property `batch`", T.Nullable(declared), wrong)
	var refused *TensorDeclarationError
	if !errors.As(err, &refused) || err.Error() != "Property `batch` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3]." {
		t.Fatalf("%v", err)
	}
	if CheckTensor("x", T.AnyTensor(T.F32), wrong) != nil || CheckTensor("x", T.AnyTensor(T.F64), wrong) == nil {
		t.Fatal("a declaration of any rank checks the element type alone")
	}
	if CheckTensor("x", T.String, wrong) != nil || CheckTensor("x", declared, "text") != nil {
		t.Fatal("only a tensor that meets a tensor declaration is checked")
	}
	// A declaration stands in for a value's descriptor only when it is fixed and equal.
	fixed := T.Tensor(T.F32, 2, 3)
	if !fixed.Match(wrong.Type()) || declared.Match(fits.Type()) {
		t.Fatal("Match is exact")
	}
	if _, err := NewTensorType(T.String, 1); err == nil {
		t.Fatal("String was taken as an element type")
	}
	if _, err := NewTensorType(T.F32, 1, 2, 3, 4, 5, 6, 7, 8, 9); err == nil {
		t.Fatal("a rank of 9 was accepted")
	}
}

func TestATensorIsBoundedByTheAllocationLimit(t *testing.T) {
	wire := MustCompose(MustTensor([]int{100_000}, make([]uint8, 100_000)))
	p := NewParser(nil)
	if _, err := p.Parse(wire); err != nil {
		t.Fatalf("more elements than the collection limit: %v", err)
	}
	p.Limits.MaximumAllocationSize = 50_000
	if _, err := p.Parse(wire); !errors.Is(err, ErrLimit) {
		t.Fatalf("beyond the allocation limit: %v", err)
	}
}
