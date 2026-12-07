package data

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
	"os"
	"reflect"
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
		Name   string `json:"name"`
		Dtype  string `json:"dtype"`
		Shape  []int  `json:"shape"`
		Offset []int  `json:"offset"`
		Size   []int  `json:"size"`
		Whole  string `json:"whole"`
		Region string `json:"region"`
		Patch  string `json:"patch"`
		After  string `json:"after"`
	} `json:"regions"`
	RegionRejects []struct {
		Name    string `json:"name"`
		Dtype   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offset  []int  `json:"offset"`
		Size    []int  `json:"size"`
		Message string `json:"message"`
	} `json:"regionRejects"`
}

type fixtureTensor struct {
	Name    string `json:"name"`
	Element string `json:"element"`
	Shape   []int  `json:"shape"`
	DataHex string `json:"dataHex"`
	Hex     string `json:"hex"`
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

// elementNamed finds an element type by its name in either spelling: "Float32" or "float32".
func elementNamed(t *testing.T, name string) TruPrimitive {
	t.Helper()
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
	if len(f.Descriptors) != 38 || len(f.Tensors) != 55 || len(f.Rejects) != 24 || len(f.Regions) != 60 {
		t.Fatal("the fixture is not the one these tests were written for")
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
			items := make([]AnyTensor, len(e.Items))
			for i, item := range e.Items {
				items[i] = item.build(t)
			}
			wire := unhex(t, e.Hex)
			list := TypedList{Element: T.AnyTensor(elementNamed(t, e.Element)), Values: items}
			if got := MustCompose(list); !bytes.Equal(got, wire) {
				t.Fatalf("composed %x, want %x", got, wire)
			}
			value, err := Parse(wire)
			back := reflect.ValueOf(value)
			if err != nil || back.Kind() != reflect.Slice || back.Len() != len(items) {
				t.Fatalf("parsed %#v (%v)", value, err)
			}
			for i := range items {
				if item, _ := back.Index(i).Interface().(AnyTensor); !TensorsEqual(item, items[i]) {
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

func TestTensorRegions(t *testing.T) {
	for _, e := range loadTensorFixture(t).Regions {
		t.Run(e.Name, func(t *testing.T) {
			element := elementNamed(t, e.Dtype)
			whole, err := TensorFromBytes(element, e.Shape, unhex(t, e.Whole))
			if err != nil {
				t.Fatal(err)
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
			if err != nil || !placed.FitsInto(whole) {
				t.Fatalf("region %v does not fit (%v)", placed, err)
			}
			if err := whole.AssignRegion(placed); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(whole.Bytes(), unhex(t, e.After)) {
				t.Fatalf("after %x", whole.Bytes())
			}
		})
	}
}

func TestRegionsATensorDoesNotHave(t *testing.T) {
	for _, e := range loadTensorFixture(t).RegionRejects {
		t.Run(e.Name, func(t *testing.T) {
			descriptor := T.Tensor(elementNamed(t, e.Dtype), e.Shape...)
			length, _ := descriptor.ContentLength()
			whole, err := TensorFromBytes(elementNamed(t, e.Dtype), e.Shape, make([]byte, length))
			if err != nil {
				t.Fatal(err)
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
