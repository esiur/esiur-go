package data

import (
	"encoding/hex"
	"errors"
	"reflect"
	"strings"
	"testing"
)

// The lease codecs beyond the shared vectors (docs/tensor-arguments.md): what a composer
// refuses, the record forms, and the codecs of GetLeaseRegion, its reply and LeaseEnded.

func testLease(t *testing.T, id uint32, shape ...int) *LeaseRef {
	t.Helper()
	head, err := NewTensorHead(TruFloat32, shape...)
	if err != nil {
		t.Fatal(err)
	}
	lease, err := NewLeaseRef(id, head)
	if err != nil {
		t.Fatal(err)
	}
	return lease
}

type leasedPair struct {
	Weights any `esiur:"weights"`
	Label   any `esiur:"label"`
}

func TestALeaseRefIsOnlyWhereALeasedValueMayBe(t *testing.T) {
	lease := testLease(t, 2, 2048, 1024)
	if lease.String() != "Lease 2: Tensor<Float32>[2048,1024]" || lease.Argument != NoPosition || lease.Member != NoPosition {
		t.Fatalf("%v", lease)
	}
	if _, err := NewLeaseRef(0, lease.Head); err == nil {
		t.Fatal("0 is no lease id")
	}
	if _, err := NewLeaseRef(2, nil); err == nil {
		t.Fatal("a lease without a head")
	}
	types := NewTypeRegistry()
	def, err := types.RegisterRecord(leasedPair{}, "LeasedPair", 1)
	if err != nil {
		t.Fatal(err)
	}
	outer, err := types.RegisterRecord(struct{ Inner any }{}, "Outer", 2)
	if err != nil {
		t.Fatal(err)
	}
	c := &Composer{Types: types}
	target := []any{uint32(7), uint16(0)}

	misplaced := map[string]any{
		"in a list in an argument":  []any{[]any{lease}},
		"in a map in an argument":   []any{Map{{Key: "w", Value: lease}}},
		"in a typed list":           []any{[]any{TypedList{Element: T.Dynamic, Values: []any{lease}}}},
		"two records deep":          []any{&LeasedRecord{Definition: outer, Values: []any{&LeasedRecord{Definition: def, Values: []any{lease, "x"}}}}},
		"a head that is no lease":   []any{lease.Head},
		"a head inside an argument": []any{[]any{lease.Head}},
	}
	for name, args := range misplaced {
		if _, _, err := c.ComposeCallRequest(target, args, 0); err == nil {
			t.Errorf("a leased tensor %s was composed", name)
		}
	}
	if _, _, err := c.ComposeCallRequest([]any{lease, uint16(0)}, []any{}, 0); err == nil {
		t.Error("a leased tensor in the target was composed")
	}
	if _, err := Compose(lease); err == nil || !strings.Contains(err.Error(), "only as an argument of a call or as the value of a Leased reply") {
		t.Errorf("a leased tensor composed as a value: %v", err)
	}
	// An id of the sender named twice; one of the receiver (a return to owner) may repeat.
	if _, _, err := c.ComposeCallRequest(target, []any{lease, lease}, 0); err == nil || err.Error() != "Lease 2 is named twice." {
		t.Errorf("an own lease named twice: %v", err)
	}
	if _, leases, err := c.ComposeCallRequest(target, []any{lease, lease}, 1); err != nil || !reflect.DeepEqual(leases, []uint32{2, 2}) {
		t.Errorf("a return to owner named twice: %v %v", leases, err)
	}
	if _, _, err := c.ComposeLeasedReply([]any{"no head"}, 1); err == nil || err.Error() != LeaseErrors.NoHead {
		t.Errorf("a Leased reply without a head: %v", err)
	}
	if _, _, err := c.ComposeCallRequest(target, "bare", 0); err == nil {
		t.Error("a bare argument was composed")
	}

	// A registered record whose field holds a lease composes as the LeasedRecord of its values.
	viaStruct, ids, err := c.ComposeCallRequest(target, []any{leasedPair{Weights: lease, Label: "dense"}}, 0)
	if err != nil || !reflect.DeepEqual(ids, []uint32{2}) {
		t.Fatal(err)
	}
	viaValues, _, err := c.ComposeCallRequest(target, []any{&LeasedRecord{Definition: def, Values: []any{lease, "dense"}}}, 0)
	if err != nil || !reflect.DeepEqual(viaStruct, viaValues) {
		t.Fatalf("the two record forms compose to %x and %x (%v)", viaStruct, viaValues, err)
	}
	// It reads back as a LeasedRecord; once the lease is replaced, BuildRecord makes the record.
	p := &Parser{Limits: DefaultLimits(), Types: types}
	read, err := p.ParseCallValue(viaStruct, 0, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	record, ok := read.Arguments[0].(*LeasedRecord)
	if !ok || record.Definition != def || len(read.Leases) != 1 || record.Values[0] != any(read.Leases[0]) ||
		read.Leases[0].Argument != 0 || read.Leases[0].Member != 0 || read.Leases[0].Returned {
		t.Fatalf("read as %#v with %v", read.Arguments[0], read.Leases)
	}
	tensor := MustTensor([]int{2048, 1024}, make([]float32, 2048*1024))
	built, err := p.BuildRecord(def, []any{tensor, record.Values[1]})
	if err != nil || built.(leasedPair).Weights != any(tensor) || built.(leasedPair).Label != "dense" {
		t.Fatalf("built %#v, %v", built, err)
	}
	// A record without a head in an argument reads as its Go type.
	plain, _, err := c.ComposeCallRequest(target, []any{leasedPair{Weights: "w", Label: "dense"}}, 0)
	if err != nil {
		t.Fatal(err)
	}
	read, err = p.ParseCallValue(plain, 0, 2, 0)
	if err != nil || !reflect.DeepEqual(read.Arguments, []any{leasedPair{Weights: "w", Label: "dense"}}) || read.Leases != nil {
		t.Fatalf("read as %#v (%v)", read, err)
	}
}

// A head in a record or tuple is always written in full, even where the declaration fixes every
// size: the reader recognizes a head only in its complete typed form.
func TestAHeadIsNeverWrittenShort(t *testing.T) {
	lease := testLease(t, 1, 2, 3)
	declared := T.Tensor(T.F32, 2, 3)
	tuple := TypedTuple{Types: []Tru{declared, declared}, Values: []any{lease, lease}}
	// The sender names its own lease twice: refused.
	if _, _, err := (&Composer{}).ComposeLeasedReply(tuple, 1); err == nil || err.Error() != "Lease 1 is named twice." {
		t.Fatalf("an own lease named twice: %v", err)
	}
	tuple.Values[1] = testLease(t, 3, 2, 3)
	value, _, err := (&Composer{}).ComposeLeasedReply(tuple, 1)
	if err != nil {
		t.Fatal(err)
	}
	head := "880b490a020200000003000000"
	if got := hex.EncodeToString(value); !strings.Contains(got, head+head) {
		t.Fatalf("the heads are not complete: %s", got)
	}
	read, err := NewParser(nil).ParseLeasedReply(value, 0, 1)
	if err != nil || len(read.Leases) != 2 || read.Leases[1].Member != 1 || read.Leases[1].Argument != NoPosition {
		t.Fatalf("read as %v (%v)", read, err)
	}
	// Equal tensors in an argument list: the one after a head is not its continuation.
	inline := MustTensor([]int{2, 3}, make([]float32, 6))
	list, _, err := (&Composer{}).ComposeCallRequest([]any{"p"}, []any{inline, testLease(t, 2, 2, 3), inline}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got := hex.EncodeToString(list); strings.Count(got, "8823490a0202000000030000") != 2 {
		t.Fatalf("an inline tensor after a head is a continuation: %s", got)
	}
}

func TestTheIndexedArgumentsByPosition(t *testing.T) {
	value, _, err := (&Composer{}).ComposeCallRequest([]any{"p"}, map[uint8]any{4: "e", 1: "b"}, 0)
	if err != nil {
		t.Fatal(err)
	}
	read, err := NewParser(nil).ParseCallValue(value, 0, 1, 0)
	if err != nil || read.Form != CallIndexed || !reflect.DeepEqual(read.Positional(), []any{nil, "b", nil, nil, "e"}) {
		t.Fatalf("%+v (%v)", read, err)
	}
	value, _, _ = (&Composer{}).ComposeCallRequest([]any{"p"}, map[uint8]any{}, 0)
	read, err = NewParser(nil).ParseCallValue(value, 0, 1, 0)
	if err != nil || len(read.Positional()) != 0 {
		t.Fatalf("no indexed argument: %+v (%v)", read, err)
	}
}

func TestAnInlineArgumentAboveTheLimitsIsALimitError(t *testing.T) {
	tensor := MustTensor([]int{1000}, make([]float32, 1000))
	c := &Composer{PeerAllocationSize: 3999}
	if _, _, err := c.ComposeCallRequest([]any{"p"}, []any{tensor}, 0); !errors.Is(err, ErrLimit) {
		t.Fatalf("a tensor above the peer's allocation limit: %v", err)
	}
	c.PeerAllocationSize = 4000
	value, _, err := c.ComposeCallRequest([]any{"p"}, []any{tensor}, 0)
	if err != nil {
		t.Fatal(err)
	}
	p := NewParser(nil)
	p.Limits.MaximumAllocationSize = 3999
	if _, err := p.ParseCallValue(value, 0, 1, 1); !errors.Is(err, ErrLimit) {
		t.Fatalf("an inline argument above the allocation limit: %v", err)
	}
}

func TestTheRegionAndEndCodecsRefuseWhatIsNotTheirs(t *testing.T) {
	p := NewParser(nil)
	refused := func(what string, value []byte, err error, message string) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		var read error
		if strings.HasPrefix(what, "LeaseEnded") {
			_, read = p.ParseLeaseEnded(value, 0)
		} else {
			_, read = p.ParseLeaseRegionRequest(value, 0)
		}
		var e *CallValueError
		if !errors.As(read, &e) || !errors.Is(read, ErrParse) || read.Error() != message {
			t.Errorf("%s: %v", what, read)
		}
	}
	compose := func(items ...any) ([]byte, error) { return Compose(items) }
	b, err := compose(uint8(1), []uint32{0})
	refused("GetLeaseRegion with two items", b, err, "GetLeaseRegion has three items: LeaseId, Offset and Size.")
	b, err = compose("1", []uint32{0}, []uint32{1})
	refused("GetLeaseRegion with a text id", b, err, "The LeaseId of GetLeaseRegion is an unsigned integer.")
	b, err = compose(int8(-1), []uint32{0}, []uint32{1})
	refused("GetLeaseRegion with a negative id", b, err, "The LeaseId of GetLeaseRegion is an unsigned integer.")
	b, err = compose(uint8(1), "x", []uint32{1})
	refused("GetLeaseRegion with a text offset", b, err, "The Offset and Size of GetLeaseRegion are lists of indexes.")
	b, err = Compose("x")
	refused("LeaseEnded that is no list", b, err, "LeaseEnded is a list: Leases and Code.")
	b, err = compose([]uint16{1}, nil)
	refused("LeaseEnded of UInt16 ids", b, err, "The Leases of LeaseEnded is a TypedList<UInt32>.")
	b, err = compose([]uint32{1})
	refused("LeaseEnded without a code", b, err, "LeaseEnded has two items: Leases and Code.")
	b, err = compose([]uint32{1}, "x")
	refused("LeaseEnded with a text code", b, err, "The Code of LeaseEnded is a UInt16 or null.")
	b, err = compose([]uint32{1}, uint32(70000))
	refused("LeaseEnded with a code above UInt16", b, err, "The Code of LeaseEnded is a UInt16 or null.")

	// Items after the known ones belong to a later version.
	b, _ = compose(uint8(1), []uint32{0, 0}, []uint32{1, 2}, "later")
	if read, err := p.ParseLeaseRegionRequest(b, 0); err != nil || read.LeaseID != 1 || !reflect.DeepEqual(read.Size, []int{1, 2}) {
		t.Fatalf("%+v (%v)", read, err)
	}
	b, _ = compose([]uint32{1}, nil, "later")
	if read, err := p.ParseLeaseEnded(b, 0); err != nil || read.Code != nil || !reflect.DeepEqual(read.Leases, []uint32{1}) {
		t.Fatalf("%+v (%v)", read, err)
	}

	for name, value := range map[string]any{
		"no list": "x", "one item": []any{uint8(0)}, "no tensor": []any{uint8(0), "x"}, "a text age": []any{"0", MustTensor([]int{1}, []float32{1})},
	} {
		if _, _, err := ReadRegionReply(value); !errors.Is(err, ErrParse) {
			t.Errorf("a region reply of %s: %v", name, err)
		}
	}
	if age, region, err := ReadRegionReply([]any{uint8(3), MustTensor([]int{1}, []float32{1})}); err != nil || age != 3 || region.Len() != 1 {
		t.Fatalf("%d %v %v", age, region, err)
	}
	if LeaseErrors.LeaseRegion(1, &TensorHead{Element: TruFloat32, Shape: []int{2, 3}}, []int{1, 0}, []int{1, 4}) !=
		"Lease 1 is Tensor<Float32>[2,3] and has no region of size [1,4] at offset [1,0]." {
		t.Fatal("the region message is the document's")
	}
}
