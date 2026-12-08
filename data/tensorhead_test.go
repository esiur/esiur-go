package data

import (
	"encoding/hex"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"
	"time"
)

// The values esiur-dotnet composes (its Codec.Compose), as hex.
const (
	dotnetTensor2x3      = "8823490a0202000000030000000000803f0000004000004040000080400000a0400000c040"
	dotnetHeadFloat32    = "880b490a020200000003000000"
	dotnetHeadInt16      = "880749070104000000"
	dotnetHeadFloat64    = "880b490d02e803000000030000"
	dotnetHeadUInt8      = "880f490303701101000300000002000000"
	dotnetRegionReply    = "4a1b080c8817490a0201000000030000000000e0400000004100001041"
	dotnetWriteReply     = "080d"
	dotnetReadArguments  = "4a0e08070802880448080100c8020103"
	dotnetWriteArguments = "4a2408070802008804480801008817490a0201000000030000000000e0400000004100001041"
	dotnetWriteWithBase  = "4a250807080208098804480801008817490a0201000000030000000000e0400000004100001041"
	dotnetReattachAges   = "881351060bc9020003c90a0587ffffffffffffffff"
	dotnetReattachDeltas = "883a510601c90102c9324a30080d238000b796ab49de0808094a214a1f8804480801008817490a0201000000030000000000e0400000004100001041"
)

func row789() *Tensor[float32] { return MustTensor([]int{1, 3}, []float32{7, 8, 9}) }

func TestHeadsMatchTheDotnetVectors(t *testing.T) {
	heads := []struct {
		hex     string
		element TruIdentifier
		shape   []int
		text    string
		bytes   int64
	}{
		{dotnetHeadFloat32, TruFloat32, []int{2, 3}, "Tensor<Float32>[2,3]", 24},
		{dotnetHeadInt16, TruInt16, []int{4}, "Tensor<Int16>[4]", 8},
		{dotnetHeadFloat64, TruFloat64, []int{1000, 768}, "Tensor<Float64>[1000,768]", 6144000},
		{dotnetHeadUInt8, TruUInt8, []int{70000, 3, 2}, "Tensor<UInt8>[70000,3,2]", 420000},
	}
	for _, want := range heads {
		raw := unhex(t, want.hex)
		// Read where a head is valid: the state of a property.
		value, used, err := NewParser(nil).ParseStateAt(raw, 0)
		if err != nil {
			t.Fatalf("%s: %v", want.text, err)
		}
		head, ok := value.(*TensorHead)
		if !ok || used != len(raw) {
			t.Fatalf("%s read as %#v (%d of %d bytes)", want.text, value, used, len(raw))
		}
		if head.Element != want.element || !reflect.DeepEqual(head.Shape, want.shape) || head.String() != want.text ||
			head.ByteLength() != want.bytes || head.Rank() != len(want.shape) {
			t.Fatalf("read %s (%d bytes), want %s (%d bytes)", head, head.ByteLength(), want.text, want.bytes)
		}
		// Composed to the same bytes.
		built, err := NewTensorHead(want.element, want.shape...)
		if err != nil {
			t.Fatal(err)
		}
		if got := hex.EncodeToString(MustCompose(built)); got != want.hex {
			t.Fatalf("%s composes to %s, want %s", want.text, got, want.hex)
		}
	}
}

func TestAHeadIsTheDescriptorOfItsTensorAndNoContent(t *testing.T) {
	tensor := MustTensor([]int{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	whole := MustCompose(tensor)
	if got := hex.EncodeToString(whole); got != dotnetTensor2x3 {
		t.Fatalf("the tensor composes to %s", got)
	}
	read, err := Parse(unhex(t, dotnetTensor2x3))
	if err != nil || !TensorsEqual(AsTensor(read), tensor) {
		t.Fatalf("the tensor reads as %v, %v", read, err)
	}
	head := MustCompose(HeadOf(tensor))
	// The same descriptor, 24 bytes of elements fewer, and a shorter length.
	if len(head) != len(whole)-24 || string(head[2:]) != string(whole[2:len(head)]) {
		t.Fatalf("head %x of %x", head, whole)
	}
	// A tensor that is whole is not a head, in a position that allows one either.
	value, _, err := NewParser(nil).ParseStateAt(whole, 0)
	if err != nil || !TensorsEqual(AsTensor(value), tensor) {
		t.Fatalf("a whole tensor in a state position reads as %v, %v", value, err)
	}
}

func TestAHeadIsAParseErrorWhereAValueIsExpected(t *testing.T) {
	head, err := NewTensorHead(TruInt16, 4)
	if err != nil {
		t.Fatal(err)
	}
	refused := func(what string, raw []byte) {
		t.Helper()
		value, err := Parse(raw)
		if !errors.Is(err, ErrParse) || errors.Is(err, ErrLimit) {
			t.Fatalf("a head %s read as %v, %v", what, value, err)
		}
		if !strings.HasSuffix(err.Error(), "requires 8 content bytes; none follow the descriptor.") {
			t.Fatalf("a head %s is refused with %q", what, err)
		}
	}
	refused("as a value", MustCompose(head))
	refused("as a value (esiur-dotnet's bytes)", unhex(t, dotnetHeadInt16))
	// In a list, too: only the state of a property may be a head.
	refused("in a list", MustCompose([]any{1, head}))
	refused("in a map", MustCompose(Map{{Key: "weights", Value: head}}))
	refused("in a list of a list", MustCompose([]any{[]any{head}}))
	// Whatever its size: a head is a value that cannot be decoded, never one that is too large
	// (docs/tensor-arguments.md, "Where a head is valid").
	for _, shape := range [][]int{{2048, 1024}, {1 << 20, 1 << 20, 1 << 20}} {
		large, err := NewTensorHead(TruFloat32, shape...)
		if err != nil {
			t.Fatal(err)
		}
		value, err := Parse(MustCompose(large))
		if !errors.Is(err, ErrParse) || errors.Is(err, ErrLimit) || !strings.HasSuffix(err.Error(), "content bytes; none follow the descriptor.") {
			t.Fatalf("a head of %s read as %v, %v", large, value, err)
		}
	}

	// The one position of a notification that is the state of a property takes it, and no other.
	parser := NewParser(nil)
	list := MustCompose([]any{uint32(7), head, head})
	tdu, err := ParseTdu(list, 0, len(list), parser.Limits)
	if err != nil {
		t.Fatal(err)
	}
	if value, err := parser.DecodeListWithState(&tdu, 1); !errors.Is(err, ErrParse) {
		t.Fatalf("a head beside the state read as %v, %v", value, err)
	}
	value, err := parser.DecodeListWithState(&tdu, 2)
	if !errors.Is(err, ErrParse) {
		t.Fatalf("a head before the state read as %v, %v", value, err)
	}
	list = MustCompose([]any{uint32(7), "x", head})
	tdu, _ = ParseTdu(list, 0, len(list), parser.Limits)
	value, err = parser.DecodeListWithState(&tdu, 2)
	items, _ := value.([]any)
	if err != nil || len(items) != 3 || items[2].(*TensorHead).String() != "Tensor<Int16>[4]" {
		t.Fatalf("the state read as %v, %v", value, err)
	}
	// A head inside the state is not the state.
	list = MustCompose([]any{uint32(7), "x", []any{head}})
	tdu, _ = ParseTdu(list, 0, len(list), parser.Limits)
	if value, err := parser.DecodeListWithState(&tdu, 2); !errors.Is(err, ErrParse) {
		t.Fatalf("a head inside the state read as %v, %v", value, err)
	}
}

func TestATensorWithoutElementsIsNeverAHead(t *testing.T) {
	if _, err := NewTensorHead(TruFloat32, 0, 3); err == nil || err.Error() != "A tensor without elements has no head." {
		t.Fatalf("a head of no elements: %v", err)
	}
	if _, err := NewTensorHead(TruString, 2); err == nil {
		t.Fatal("a head of strings")
	}
	if _, err := NewTensorHead(TruFloat32, -1); err == nil {
		t.Fatal("a head of a negative size")
	}
	if _, err := NewTensorHead(TruFloat64, 1<<31, 1<<31, 1<<31); err == nil {
		t.Fatal("a head larger than can be addressed")
	}
	empty := MustTensor([]int{0, 3}, []float32{})
	if HeadOf(empty) != nil || HeadOf(nil) != nil {
		t.Fatal("a tensor without elements has a head")
	}
	raw := MustCompose(empty)
	value, _, err := NewParser(nil).ParseStateAt(raw, 0)
	if _, isTensor := value.(*Tensor[float32]); err != nil || !isTensor {
		t.Fatalf("an empty tensor in a state position read as %#v, %v", value, err)
	}
	// A rank-0 tensor has one element, and so a head.
	scalar, err := NewTensorHead(TruFloat32)
	if err != nil || scalar.Len() != 1 || scalar.ByteLength() != 4 {
		t.Fatalf("the head of a rank-0 tensor: %v, %v", scalar, err)
	}
	value, _, err = NewParser(nil).ParseStateAt(MustCompose(scalar), 0)
	if head, ok := value.(*TensorHead); err != nil || !ok || head.Rank() != 0 {
		t.Fatalf("the head of a rank-0 tensor read as %#v, %v", value, err)
	}
}

func TestAHeadIsCheckedAgainstADeclaration(t *testing.T) {
	head, _ := NewTensorHead(TruFloat32, 2, 3)
	if got := DescribeHeadMismatch(T.Tensor(T.F32, Free, 3), head); got != "" {
		t.Fatalf("an accepted head: %q", got)
	}
	if got := DescribeHeadMismatch(T.Tensor(T.F32, Free, 4), head); got != "is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3]." {
		t.Fatalf("a refused head: %q", got)
	}
	if got := DescribeHeadMismatch(T.String, head); got != "" {
		t.Fatalf("a head for a declaration that is no tensor: %q", got)
	}
}

func TestRegionRequestsMatchTheDotnetVectors(t *testing.T) {
	compose := func(what string, value any, want string) {
		t.Helper()
		if got := hex.EncodeToString(MustCompose(value)); got != want {
			t.Errorf("%s composes to\n  %s, esiur-dotnet composes\n  %s", what, got, want)
		}
	}
	read := func(want string) any {
		t.Helper()
		value, err := Parse(unhex(t, want))
		if err != nil {
			t.Fatal(err)
		}
		return value
	}
	base := uint64(9)

	// GetPropertyRegion: [resource id, property index, offset, size]. The offset and the size
	// are two neighbours of one type, so the second is a type continuation.
	compose("GetPropertyRegion arguments", []any{uint32(7), uint16(2), []uint32{1, 0}, []uint32{1, 3}}, dotnetReadArguments)
	if got := read(dotnetReadArguments); !reflect.DeepEqual(got, []any{uint8(7), uint8(2), []uint32{1, 0}, []uint32{1, 3}}) {
		t.Fatalf("GetPropertyRegion arguments read as %#v", got)
	}

	// Its reply: [age, region].
	compose("GetPropertyRegion reply", []any{uint64(12), row789()}, dotnetRegionReply)
	reply := read(dotnetRegionReply).([]any)
	if len(reply) != 2 || reply[0] != uint8(12) || !TensorsEqual(AsTensor(reply[1]), row789()) {
		t.Fatalf("GetPropertyRegion reply read as %#v", reply)
	}

	// SetPropertyRegion: [resource id, property index, base age or null, offset, elements].
	compose("SetPropertyRegion arguments", []any{uint32(7), uint16(2), nil, []uint32{1, 0}, row789()}, dotnetWriteArguments)
	compose("SetPropertyRegion arguments with a base", []any{uint32(7), uint16(2), base, []uint32{1, 0}, row789()}, dotnetWriteWithBase)
	for _, vector := range []struct {
		hex  string
		base any
	}{{dotnetWriteArguments, nil}, {dotnetWriteWithBase, uint8(9)}} {
		args := read(vector.hex).([]any)
		if len(args) != 5 || args[0] != uint8(7) || args[1] != uint8(2) || args[2] != vector.base ||
			!reflect.DeepEqual(args[3], []uint32{1, 0}) || !TensorsEqual(AsTensor(args[4]), row789()) {
			t.Fatalf("SetPropertyRegion arguments read as %#v", args)
		}
	}

	// Its reply: the revision.
	compose("SetPropertyRegion reply", uint64(13), dotnetWriteReply)
	if got := read(dotnetWriteReply); got != uint8(13) {
		t.Fatalf("SetPropertyRegion reply read as %#v", got)
	}
}

// This library has no reattach, so it neither sends the ages nor receives the region deltas of
// one. Their bytes are read here so that a later port starts from values this parser reads.
func TestTheReattachMapsOfDotnetAreRead(t *testing.T) {
	ages, err := Parse(unhex(t, dotnetReattachAges))
	if err != nil {
		t.Fatal(err)
	}
	wantAges := map[uint16]uint64{0: 5, 3: 1<<64 - 1}
	if !reflect.DeepEqual(ages, wantAges) {
		t.Fatalf("the ages read as %#v", ages)
	}
	if got := hex.EncodeToString(MustCompose(wantAges)); got != dotnetReattachAges {
		t.Errorf("the ages compose to %s, esiur-dotnet composes %s", got, dotnetReattachAges)
	}

	deltas, err := Parse(unhex(t, dotnetReattachDeltas))
	if err != nil {
		t.Fatal(err)
	}
	// {2: [age, date, base, [[offset, elements]]]}
	delta := reflect.ValueOf(deltas).MapIndex(reflect.ValueOf(uint16(2))).Interface().([]any)
	date, _ := delta[1].(time.Time)
	boxes, _ := delta[3].([]any)
	if len(delta) != 4 || fmt.Sprint(delta[0], delta[2]) != "13 9" || !date.Equal(time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)) || len(boxes) != 1 {
		t.Fatalf("the delta read as %#v", delta)
	}
	box := boxes[0].([]any)
	if !reflect.DeepEqual(box[0], []uint32{1, 0}) || !TensorsEqual(AsTensor(box[1]), row789()) {
		t.Fatalf("the box read as %#v", box)
	}
}

// ---- chunks -----------------------------------------------------------------------------------

func chunksText(boxes []TensorBox) string {
	join := func(values []int) string {
		parts := make([]string, len(values))
		for i, v := range values {
			parts[i] = fmt.Sprint(v)
		}
		return strings.Join(parts, ",")
	}
	parts := make([]string, len(boxes))
	for i, b := range boxes {
		parts[i] = join(b.Offset) + "+" + join(b.Size)
	}
	return strings.Join(parts, " ")
}

// The cases of esiur-dotnet's TensorLargeTests: every library produces the same chunks.
func TestChunkPlans(t *testing.T) {
	plans := []struct {
		name         string
		offset, size []int
		elementSize  int
		maximumBytes int64
		want         string
	}{
		{"slabs of whole rows", nil, []int{64, 256}, 4, 16 * 1024, "0,0+16,256 16,0+16,256 32,0+16,256 48,0+16,256"},
		{"the last slab takes what is left", nil, []int{7, 4}, 2, 24, "0,0+3,4 3,0+3,4 6,0+1,4"},
		{"everything in one chunk when it fits", nil, []int{7, 4}, 2, 56, "0,0+7,4"},
		{"a row that is too large is cut along the next dimension", nil, []int{2, 10}, 4, 16,
			"0,0+1,4 0,4+1,4 0,8+1,2 1,0+1,4 1,4+1,4 1,8+1,2"},
		{"a plane of 6 does not fit 4, a row of 3 does", nil, []int{2, 2, 3}, 1, 4,
			"0,0,0+1,1,3 0,1,0+1,1,3 1,0,0+1,1,3 1,1,0+1,1,3"},
		{"an element larger than the bound is a chunk of its own", nil, []int{2}, 8, 4, "0+1 1+1"},
		{"the chunks of a box keep its offset", []int{8, 2}, []int{5, 3}, 4, 24, "8,2+2,3 10,2+2,3 12,2+1,3"},
		{"a box without elements has no chunks", []int{0, 0}, []int{0, 3}, 4, 24, ""},
		{"a rank-0 tensor is one chunk", nil, []int{}, 4, 1, "+"},
	}
	for _, plan := range plans {
		var got []TensorBox
		if plan.offset == nil {
			got = PlanTensorChunks(plan.size, plan.elementSize, plan.maximumBytes)
		} else {
			got = PlanBoxChunks(plan.offset, plan.size, plan.elementSize, plan.maximumBytes)
		}
		if text := chunksText(got); text != plan.want {
			t.Errorf("%s: %q, want %q", plan.name, text, plan.want)
		}
	}
	// The plan does not keep or change what it was given.
	offset, size := []int{8, 2}, []int{5, 3}
	chunks := PlanBoxChunks(offset, size, 4, 24)
	chunks[0].Offset[0], chunks[0].Size[0] = 99, 99
	if !reflect.DeepEqual(offset, []int{8, 2}) || !reflect.DeepEqual(size, []int{5, 3}) || chunksText(chunks[1:]) != "10,2+2,3 12,2+1,3" {
		t.Fatal("a plan shares its boxes")
	}
}

// The chunks of a plan cover the tensor once, in row-major order, whatever the bound.
func TestChunksCoverTheTensorOnce(t *testing.T) {
	for _, shape := range [][]int{{5}, {7, 4}, {3, 5, 2}, {2, 3, 4, 5}, {1, 1, 9}} {
		count := 1
		for _, size := range shape {
			count *= size
		}
		for bound := int64(1); bound <= int64(count)+1; bound++ {
			seen := MustTensor(shape, make([]uint8, count))
			for _, chunk := range PlanTensorChunks(shape, 1, bound) {
				elements := 1
				for _, size := range chunk.Size {
					elements *= size
				}
				if int64(elements) > bound {
					t.Fatalf("%v at %d: a chunk of %d elements", shape, bound, elements)
				}
				part, err := seen.CopyRegion(chunk.Offset, chunk.Size)
				if err != nil {
					t.Fatalf("%v at %d: %v", shape, bound, err)
				}
				ones := part.(*Tensor[uint8])
				for i := range ones.Data {
					ones.Data[i]++
				}
				if err := seen.AssignRegion(TensorRegion{Offset: chunk.Offset, Value: ones}); err != nil {
					t.Fatal(err)
				}
			}
			for i, n := range seen.Data {
				if n != 1 {
					t.Fatalf("%v at %d: element %d is in %d chunks", shape, bound, i, n)
				}
			}
		}
	}
}

func TestAZeroTensorOfEveryElementType(t *testing.T) {
	for element, size := range tensorElementSizes {
		tensor, err := NewZeroTensor(element, []int{2, 3})
		if err != nil {
			t.Fatal(err)
		}
		if tensor.Type().Element != element || tensor.Len() != 6 || TensorByteLength(tensor) != int64(6*size) || tensor.Validate() != nil {
			t.Fatalf("a zero tensor of %s is %s with %d elements", element, tensor, tensor.Len())
		}
		for _, b := range tensor.Bytes() {
			if b != 0 {
				t.Fatalf("a zero tensor of %s is not zero", element)
			}
		}
	}
	if TensorByteLength(nil) != 0 || TensorByteLength((*Tensor[float32])(nil)) != 0 {
		t.Fatal("no tensor has bytes")
	}
}
