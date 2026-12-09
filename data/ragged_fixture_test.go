package data

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

// The ragged sections of the shared tensor vectors (testdata/tensor-v1.json,
// docs/tensor-ragged.md, "Conformance"), and the ragged entries of the sections before them that
// this library checks. Go has no JSON form and no casting: raggedJson, raggedCasting and the json
// member of ragged are not read.

// FixtureShape is a shape of the fixture: a size, null for a free one and "~" for a ragged one.
type FixtureShape []int

func (s *FixtureShape) UnmarshalJSON(b []byte) error {
	if strings.TrimSpace(string(b)) == "null" {
		*s = nil
		return nil
	}
	var raw []json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	out := make(FixtureShape, len(raw))
	for i, size := range raw {
		switch strings.TrimSpace(string(size)) {
		case "null":
			out[i] = Free
		case `"~"`:
			out[i] = RaggedDim
		default:
			if err := json.Unmarshal(size, &out[i]); err != nil {
				return err
			}
		}
	}
	*s = out
	return nil
}

// MarshalJSON writes the shape as the fixture does.
func (s FixtureShape) MarshalJSON() ([]byte, error) {
	if s == nil {
		return []byte("null"), nil
	}
	return json.Marshal(FixtureShapeJSON(s))
}

// FixtureShapeJSON is a shape as the fixture writes it: "~" for a ragged dimension, null for a
// free one.
func FixtureShapeJSON(shape []int) []any {
	out := make([]any, len(shape))
	for i, size := range shape {
		switch size {
		case RaggedDim:
			out[i] = "~"
		case Free:
			out[i] = nil
		default:
			out[i] = size
		}
	}
	return out
}

type raggedFixture struct {
	RaggedDescriptors []struct {
		Name     string       `json:"name"`
		Hex      string       `json:"hex"`
		Text     string       `json:"text"`
		Element  string       `json:"element"`
		Nullable bool         `json:"nullable"`
		Shape    FixtureShape `json:"shape"`
	} `json:"raggedDescriptors"`
	Ragged        []fixtureTensor `json:"ragged"`
	RaggedRejects []struct {
		Name    string `json:"name"`
		Kind    string `json:"kind"`
		Hex     string `json:"hex"`
		Message string `json:"message"`
	} `json:"raggedRejects"`
	RaggedAccepts []struct {
		Name     string  `json:"name"`
		Declared string  `json:"declared"`
		Value    string  `json:"value"`
		Accepted bool    `json:"accepted"`
		Message  *string `json:"message"`
	} `json:"raggedAccepts"`
	HeadRejects []struct {
		Name       string `json:"name"`
		Hex        string `json:"hex"`
		StateIndex *int   `json:"stateIndex"`
		Reason     string `json:"reason"`
	} `json:"headRejects"`
	RegionReads  []raggedRegionEntry `json:"regionReads"`
	RegionWrites []raggedRegionEntry `json:"regionWrites"`
}

type raggedRegionEntry struct {
	Name    string       `json:"name"`
	Dtype   string       `json:"dtype"`
	Shape   FixtureShape `json:"shape"`
	Offsets [][]uint32   `json:"offsets"`
	Rows    *struct {
		First int `json:"first"`
		Count int `json:"count"`
	} `json:"rows"`
	Whole   string  `json:"whole"`
	Offset  []int   `json:"offset"`
	Size    []int   `json:"size"`
	Patch   string  `json:"patch"`
	After   string  `json:"after"`
	Request string  `json:"request"`
	Reply   string  `json:"reply"`
	Region  string  `json:"region"`
	Message *string `json:"message"`
}

func readFixture(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile("testdata/tensor-v1.json")
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func loadRaggedFixture(t *testing.T) *raggedFixture {
	t.Helper()
	var f raggedFixture
	if err := json.Unmarshal(readFixture(t), &f); err != nil {
		t.Fatal(err)
	}
	return &f
}

// built is the value of an entry: a ragged value when it has offsets, a tensor otherwise.
func (f fixtureTensor) built(t *testing.T) any {
	t.Helper()
	if f.Offsets == nil {
		return f.build(t)
	}
	return f.buildRagged(t)
}

func (f fixtureTensor) buildRagged(t *testing.T) AnyRaggedTensor {
	t.Helper()
	r, err := RaggedFromBytes(elementNamed(t, f.Element), f.Shape, f.Offsets, unhex(t, f.DataHex))
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// sameRagged compares two ragged values as they travel.
func sameRagged(a, b AnyRaggedTensor) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return a.Type().Match(b.Type()) && bytes.Equal(a.ContentBytes(), b.ContentBytes())
}

func TestTheRaggedSectionsAreTheOnesThisLibraryReads(t *testing.T) {
	f := loadRaggedFixture(t)
	if len(f.RaggedDescriptors) != 10 || len(f.Ragged) != 26 || len(f.RaggedRejects) != 24 || len(f.RaggedAccepts) != 11 {
		t.Fatalf("the ragged sections have %d, %d, %d and %d entries", len(f.RaggedDescriptors), len(f.Ragged),
			len(f.RaggedRejects), len(f.RaggedAccepts))
	}
	elements := map[string]bool{}
	for _, e := range f.Ragged {
		elements[e.Element] = true
	}
	if len(elements) != len(tensorElementSizes) {
		t.Fatalf("the ragged values have %d element types", len(elements))
	}
}

func TestRaggedDescriptorsOfTheFixture(t *testing.T) {
	for _, e := range loadRaggedFixture(t).RaggedDescriptors {
		t.Run(e.Name, func(t *testing.T) {
			var descriptor RaggedType
			if e.Shape == nil {
				descriptor = T.AnyRagged(elementNamed(t, e.Element))
			} else {
				descriptor = T.Ragged(elementNamed(t, e.Element), e.Shape...)
			}
			descriptor.IsNullable = e.Nullable
			wire := unhex(t, e.Hex)
			if got := descriptor.Compose(); !bytes.Equal(got, wire) {
				t.Fatalf("composed %x, want %x", got, wire)
			}
			if descriptor.String() != e.Text {
				t.Fatalf("prints %s, want %s", descriptor, e.Text)
			}
			back, used, err := ParseTru(wire, 0, len(wire), DefaultMaximumTypeMetadataDepth)
			if err != nil || used != len(wire) {
				t.Fatalf("parse: %v (%d bytes)", err, used)
			}
			if !descriptor.Match(back) || back.Nullable() != e.Nullable || back.String() != e.Text {
				t.Fatalf("parsed %v, want %v", back, descriptor)
			}
			again, err := ParseRaggedType(e.Text)
			if err != nil || !again.Match(descriptor) || again.IsNullable != e.Nullable {
				t.Fatalf("%q reads as %v (%v)", e.Text, again, err)
			}
			if declared, err := ParseTensorDeclaration(e.Text); err != nil || !declared.Match(descriptor) {
				t.Fatalf("%q reads as the declaration %v (%v)", e.Text, declared, err)
			}
			value, err := Parse(MustCompose(descriptor))
			if err != nil || !descriptor.Match(value.(Tru)) {
				t.Fatalf("as a value: %v (%v)", value, err)
			}
			// Two levels of type metadata: the descriptor and its element.
			if _, _, err := ParseTru(wire, 0, len(wire), 1); !errors.Is(err, ErrLimit) {
				t.Fatalf("one level of metadata read it: %v", err)
			}
		})
	}
}

func TestRaggedValuesOfTheFixture(t *testing.T) {
	for _, e := range loadRaggedFixture(t).Ragged {
		t.Run(e.Name, func(t *testing.T) {
			ragged := e.buildRagged(t)
			wire := unhex(t, e.Hex)
			if got := MustCompose(ragged); !bytes.Equal(got, wire) {
				t.Fatalf("composed %x, want %x", got, wire)
			}
			if got, err := ComposeRagged(ragged); err != nil || !bytes.Equal(got, wire) {
				t.Fatalf("stored form %x, want %x (%v)", got, wire, err)
			}
			value, err := Parse(wire)
			if err != nil {
				t.Fatal(err)
			}
			// The Go type of a decoded ragged value is the one of its element type.
			back, ok := value.(AnyRaggedTensor)
			if !ok || reflect.TypeOf(value) != reflect.TypeOf(ragged) || !sameRagged(back, ragged) {
				t.Fatalf("parsed %v", value)
			}
			if err := back.Validate(); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(back.OffsetLists(), e.Offsets) || hex.EncodeToString(back.ValuesTensor().Bytes()) != e.DataHex {
				t.Fatalf("parsed offsets %v and elements %x", back.OffsetLists(), back.ValuesTensor().Bytes())
			}
			stored, err := ParseStoredRagged(wire)
			if err != nil || !sameRagged(stored, ragged) {
				t.Fatalf("stored ragged tensor: %v (%v)", stored, err)
			}
			if _, err := ParseStoredTensor(wire); !errors.Is(err, ErrNotStoredTensor) {
				t.Fatalf("read as a stored tensor: %v", err)
			}
			// A copy shares nothing; every row of it reads back as the rows of the value.
			copied := back.Clone()
			if !sameRagged(copied, ragged) {
				t.Fatal("a copy differs")
			}
			rows, err := back.Rows(0, back.RowCount())
			if err != nil || !sameRagged(rows, ragged) {
				t.Fatalf("every row: %v (%v)", rows, err)
			}
			// The head of a value with elements reads where a head may be, and composes the
			// same descriptor and offsets.
			if head := RaggedHeadOf(back); head != nil {
				raw := MustCompose(head)
				read, used, err := NewParser(nil).ParseStateAt(raw, 0)
				got, isHead := read.(*TensorHead)
				if err != nil || !isHead || used != len(raw) || got.Ragged == nil ||
					!reflect.DeepEqual(got.Ragged.Offsets, e.Offsets) || !reflect.DeepEqual(got.Shape, back.ValuesTensor().Type().Sizes) {
					t.Fatalf("the head reads as %#v (%v)", read, err)
				}
			} else if back.ValuesTensor().Len() != 0 {
				t.Fatal("a value with elements has no head")
			}
		})
	}
}

func TestRaggedRejectsOfTheFixture(t *testing.T) {
	for _, e := range loadRaggedFixture(t).RaggedRejects {
		t.Run(e.Name, func(t *testing.T) {
			wire := unhex(t, e.Hex)
			var err error
			switch e.Kind {
			case "descriptor":
				_, _, err = ParseTru(wire, 0, len(wire), DefaultMaximumTypeMetadataDepth)
			case "value":
				_, err = Parse(wire)
				if _, stored := ParseStoredRagged(wire); !errors.Is(stored, ErrNotStoredRagged) {
					t.Fatalf("read as a stored ragged tensor: %v", stored)
				}
				// Where a head may be, the bytes are refused the same way, but for a head, which
				// is valid there.
				read, _, state := NewParser(nil).ParseStateAt(wire, 0)
				if head, isHead := read.(*TensorHead); e.Name == "head-outside-head-position" {
					if !isHead || head.Ragged == nil || state != nil {
						t.Fatalf("where a head may be: %#v (%v)", read, state)
					}
				} else if state == nil || state.Error() != e.Message {
					t.Fatalf("where a head may be: %v", state)
				}
			default:
				t.Fatalf("an entry of kind %q", e.Kind)
			}
			if !errors.Is(err, ErrParse) || errors.Is(err, ErrLimit) || err.Error() != e.Message {
				t.Fatalf("refused with %v, want %q", err, e.Message)
			}
		})
	}
}

func TestRaggedAcceptsOfTheFixture(t *testing.T) {
	for _, e := range loadRaggedFixture(t).RaggedAccepts {
		t.Run(e.Name, func(t *testing.T) {
			raw := unhex(t, e.Declared)
			declared, _, err := ParseTru(raw, 0, len(raw), DefaultMaximumTypeMetadataDepth)
			if err != nil {
				t.Fatal(err)
			}
			value, err := Parse(unhex(t, e.Value))
			if err != nil {
				t.Fatal(err)
			}
			got := DescribeTensorMismatch(declared, value)
			if e.Accepted != (got == "") || (e.Message != nil && got != *e.Message) || (e.Message == nil && got != "") {
				t.Fatalf("%q, want %v", got, e.Message)
			}
			// The same for the head of the value, where a head may be.
			if r := AsRagged(value); r != nil {
				if head := RaggedHeadOf(r); head != nil && DescribeHeadMismatch(declared, head) != got {
					t.Fatalf("the head: %q", DescribeHeadMismatch(declared, head))
				}
			}
		})
	}
}

// The ragged heads that a reader refuses: in a list, outside any head position, and as the Value
// of a region notification, where the head reader is called with allowRagged false.
func TestRaggedHeadRejectsOfTheFixture(t *testing.T) {
	seen := 0
	for _, e := range loadRaggedFixture(t).HeadRejects {
		if !strings.HasPrefix(e.Name, "ragged-") {
			continue
		}
		seen++
		t.Run(e.Name, func(t *testing.T) {
			raw := unhex(t, e.Hex)
			parser := NewParser(nil)
			var err error
			if e.StateIndex == nil {
				_, err = parser.Parse(raw)
			} else {
				tdu, parseErr := ParseTdu(raw, 0, len(raw), parser.Limits)
				if parseErr != nil {
					t.Fatal(parseErr)
				}
				_, err, parseErr = parser.DecodeRegionNotificationList(&tdu, *e.StateIndex)
				if parseErr != nil {
					t.Fatal(parseErr)
				}
				// As the value of a PropertyModified, the same head is one.
				items, valueErr, _ := parser.DecodeNotificationList(&tdu, *e.StateIndex, true)
				if valueErr != nil || len(items) <= *e.StateIndex {
					t.Fatalf("as the state of a property: %v", valueErr)
				}
				if head, ok := items[*e.StateIndex].(*TensorHead); !ok || head.Ragged == nil {
					t.Fatalf("as the state of a property: %#v", items[*e.StateIndex])
				}
			}
			if !errors.Is(err, ErrParse) || err.Error() != e.Reason {
				t.Fatalf("refused with %v, want %q", err, e.Reason)
			}
		})
	}
	if seen != 2 {
		t.Fatalf("%d ragged head rejects", seen)
	}
}

// The rows a GetRows or a SetRows reads or writes are one run of the values tensor; a region
// reply or request whose Value is a ragged value is refused.
func TestRaggedRegionsOfTheFixture(t *testing.T) {
	f := loadRaggedFixture(t)
	seen := 0
	for _, e := range append(append([]raggedRegionEntry{}, f.RegionReads...), f.RegionWrites...) {
		if e.Offsets == nil {
			continue
		}
		seen++
		t.Run(e.Name, func(t *testing.T) {
			if e.Rows != nil {
				offset, size, rebased := RaggedRowsRegion(e.Shape, e.Offsets, e.Rows.First, e.Rows.Count)
				if !reflect.DeepEqual(offset, e.Offset) || !reflect.DeepEqual(size, e.Size) {
					t.Fatalf("the rows are the region %v %v, want %v %v", offset, size, e.Offset, e.Size)
				}
				whole, err := RaggedFromBytes(elementNamed(t, e.Dtype), e.Shape, e.Offsets, unhex(t, e.Whole))
				if err != nil {
					t.Fatal(err)
				}
				rows, err := whole.Rows(e.Rows.First, e.Rows.Count)
				if err != nil || !reflect.DeepEqual(rows.OffsetLists(), rebased) {
					t.Fatalf("the rows are %v (%v)", rows, err)
				}
				if _, _, _, differ := RaggedLengthMismatch(rows.Type().Sizes, rebased, rows.OffsetLists()); differ {
					t.Fatal("the rows differ from their own lengths")
				}
			}
			if e.Reply != "" && (e.Region != "" || e.Message != nil) {
				reply, err := Parse(unhex(t, e.Reply))
				if err != nil {
					t.Fatal(err)
				}
				_, region, err := ReadRegionReply(reply)
				if e.Message != nil {
					if err == nil || !errors.Is(err, ErrParse) || err.Error() != *e.Message {
						t.Fatalf("the reply read with %v", err)
					}
					return
				}
				if err != nil || hex.EncodeToString(region.Bytes()) != e.Region {
					t.Fatalf("the reply read as %v (%v)", region, err)
				}
			}
			if e.Message != nil && strings.HasPrefix(*e.Message, "The value of a region") && e.Reply == "" {
				// A SetPropertyRegion whose Value is a ragged value: it parses, and is refused.
				request, err := Parse(unhex(t, e.Request))
				items, _ := request.([]any)
				if err != nil || len(items) == 0 {
					t.Fatalf("the request read as %v (%v)", request, err)
				}
				value := AsRagged(items[len(items)-1])
				if value == nil || RaggedRegionValueError(value).Error() != *e.Message {
					t.Fatalf("the request's value is %v", items[len(items)-1])
				}
			}
		})
	}
	if seen != 5 {
		t.Fatalf("%d ragged region entries", seen)
	}
}

func TestARaggedValueIsBoundedByTheAllocationLimit(t *testing.T) {
	rows := make([][]uint8, 1000)
	for i := range rows {
		rows[i] = []uint8{1, 2, 3}
	}
	value := RaggedFromRows(rows...)
	wire := MustCompose(value)
	p := NewParser(nil)
	if _, err := p.Parse(wire); err != nil {
		t.Fatal(err)
	}
	// Its content length, offsets and elements, before anything is read.
	p.Limits.MaximumAllocationSize = int(value.ContentLength()) - 1
	if _, err := p.Parse(wire); !errors.Is(err, ErrLimit) {
		t.Fatalf("beyond the allocation limit: %v", err)
	}
	// And so is the head, by its offsets.
	head := MustCompose(RaggedHeadOf(value))
	p.Limits.MaximumAllocationSize = RaggedHeadOf(value).Ragged.ContentLength() - 1
	if _, _, err := p.ParseStateAt(head, 0); !errors.Is(err, ErrLimit) {
		t.Fatalf("a head beyond the allocation limit: %v", err)
	}
	// A peer that cannot take the value is not sent it.
	c := Composer{PeerAllocationSize: int(value.ContentLength()) - 1}
	if _, err := c.Compose(value); !errors.Is(err, ErrLimit) {
		t.Fatalf("composed for a peer that refuses it: %v", err)
	}
}

func TestRaggedTensors(t *testing.T) {
	tokens := RaggedFromRows([]int32{1, 2, 3}, []int32{4})
	if tokens.String() != "Ragged<Int32>[2,~]" || tokens.DescribeWithValues() != "Ragged<Int32>[2,~] with values Tensor<Int32>[4]" {
		t.Fatalf("%v", tokens.DescribeWithValues())
	}
	if got := hex.EncodeToString(MustCompose(tokens)); got != "88274a090202000000feffffff00000000030000000400000001000000020000000300000004000000" {
		t.Fatalf("composed %s", got)
	}
	if _, err := tokens.CopyRegion([]int{3}, []int{2}); err == nil ||
		err.Error() != "Ragged<Int32>[2,~] with values Tensor<Int32>[4] has no region of size [2] at offset [3]." {
		t.Fatalf("%v", err)
	}
	floats := MustTensor([]int{1}, []float32{1})
	if err := tokens.AssignRegion(TensorRegion{Offset: []int{0}, Value: floats}); err == nil ||
		err.Error() != "Ragged<Int32>[2,~] with values Tensor<Int32>[4] cannot take a region of Float32: the element type of a tensor is never converted." {
		t.Fatalf("%v", err)
	}
	if err := tokens.AssignRegion(TensorRegion{Offset: []int{3}, Value: MustTensor([]int{1}, []int32{9})}); err != nil ||
		tokens.Values.Data[3] != 9 {
		t.Fatalf("%v", err)
	}
	if _, err := tokens.Rows(1, 2); err == nil || err.Error() != "Ragged<Int32>[2,~] has 2 rows; there are no 2 rows from row 1." {
		t.Fatalf("%v", err)
	}
	// Parts that do not make a ragged tensor.
	bad := []struct {
		shape   []int
		offsets [][]uint32
		values  *Tensor[int32]
		message string
	}{
		{[]int{2, RaggedDim}, [][]uint32{{0, 3}}, MustTensor([]int{3}, []int32{1, 2, 3}),
			"Ragged<Int32>[2,~] needs 3 offsets for dimension 1; 2 are given."},
		{[]int{2, RaggedDim}, nil, MustTensor([]int{3}, []int32{1, 2, 3}),
			"Ragged<Int32>[2,~] has 1 ragged dimensions; 0 offset lists are given."},
		{[]int{2, RaggedDim}, [][]uint32{{0, 3, 2}}, MustTensor([]int{3}, []int32{1, 2, 3}),
			"Offsets of dimension 1 decrease at entry 2: 2 after 3."},
		{[]int{2, RaggedDim}, [][]uint32{{0, 1, 3}}, MustTensor([]int{2}, []int32{1, 2}),
			"Ragged<Int32>[2,~] with these offsets has the values Tensor<Int32>[3]; received Tensor<Int32>[2]."},
		{[]int{RaggedDim, 2}, [][]uint32{{0}}, MustTensor([]int{0}, []int32{}), "Dimension 0 of a ragged tensor cannot be ragged."},
		{[]int{2, 2}, nil, MustTensor([]int{4}, []int32{1, 2, 3, 4}), "A ragged tensor has at least one ragged dimension."},
		{[]int{2}, nil, MustTensor([]int{2}, []int32{1, 2}), "Ragged tensor rank 1 is outside 2 to 8."},
	}
	for _, b := range bad {
		if _, err := NewRaggedTensor(b.shape, b.offsets, b.values); err == nil || err.Error() != b.message {
			t.Errorf("%v: %v, want %s", b.shape, err, b.message)
		}
		if _, err := Compose(&RaggedTensor[int32]{b.shape, b.offsets, b.values}); err == nil {
			t.Errorf("%v composed", b.shape)
		}
	}
	// The Go type says the element type: any rank, until a shape is declared.
	if got := TruOf(reflect.TypeOf(tokens), nil).String(); got != "Ragged<Int32>" {
		t.Fatalf("a *RaggedTensor[int32] is declared %s", got)
	}
	if element, ok := RaggedElementOf(reflect.TypeOf(tokens)); !ok || element != TruInt32 {
		t.Fatal("the element of a *RaggedTensor[int32]")
	}
	if got := GoTypeOf(T.Ragged(T.I32, Free, RaggedDim), nil); got != reflect.TypeOf(tokens) {
		t.Fatalf("Ragged<Int32>[*,~] decodes to %v", got)
	}
	if d, err := ParseTensorDeclaration("Int32[*,~,768]"); err != nil || d.String() != "Ragged<Int32>[*,~,768]" {
		t.Fatalf("%v (%v)", d, err)
	}
	if d, err := ParseTensorDeclaration("Float32[*,768]"); err != nil || d.String() != "Tensor<Float32>[*,768]" {
		t.Fatalf("%v (%v)", d, err)
	}
	// A list of ragged values: each its own object.
	list, err := Parse(MustCompose([]*RaggedTensor[int32]{tokens, RaggedFromRows([]int32{5})}))
	if items, ok := list.([]*RaggedTensor[int32]); err != nil || !ok || len(items) != 2 || items[1].Values.Data[0] != 5 {
		t.Fatalf("%#v (%v)", list, err)
	}
	// The value of a stored ragged tensor and nothing else.
	if _, err := ParseStoredRagged(MustCompose(MustTensor([]int{1}, []int32{1}))); !errors.Is(err, ErrNotStoredRagged) {
		t.Fatalf("a tensor read as a stored ragged tensor: %v", err)
	}
	if ErrNotStoredRagged.Error() != "The bytes are not a stored ragged tensor." {
		t.Fatal(ErrNotStoredRagged)
	}
}

func TestRaggedRowsAndTheirLengths(t *testing.T) {
	// Two documents, of the sentences [1, 2], [3] and of the one sentence [4, 5, 6].
	nested := MustRaggedTensor([]int{2, RaggedDim, RaggedDim}, [][]uint32{{0, 2, 3}, {0, 2, 3, 6}},
		MustTensor([]int{6}, []int32{1, 2, 3, 4, 5, 6}))
	offset, size, rebased := RaggedRowsRegion(nested.Shape, nested.Offsets, 1, 1)
	if !reflect.DeepEqual(offset, []int{3}) || !reflect.DeepEqual(size, []int{3}) ||
		!reflect.DeepEqual(rebased, [][]uint32{{0, 1}, {0, 3}}) {
		t.Fatalf("%v %v %v", offset, size, rebased)
	}
	other := [][]uint32{{0, 2, 3}, {0, 2, 4, 6}}
	path, given, held, differ := RaggedLengthMismatch(nested.Shape, nested.Offsets, other)
	if !differ || !reflect.DeepEqual(path, []int{0, 1}) || given != 2 || held != 1 {
		t.Fatalf("%v %d %d %v", path, given, held, differ)
	}
	// A uniform dimension before the ragged one: two sequences of two heads.
	uniform := MustRaggedTensor([]int{2, 2, RaggedDim}, [][]uint32{{0, 1, 1, 3, 4}}, MustTensor([]int{4}, []int32{1, 2, 3, 4}))
	offset, size, _ = RaggedRowsRegion(uniform.Shape, uniform.Offsets, 1, 1)
	if !reflect.DeepEqual(offset, []int{1}) || !reflect.DeepEqual(size, []int{3}) {
		t.Fatalf("%v %v", offset, size)
	}
	// Uniform sizes after the last ragged dimension are whole.
	tokens := MustRaggedTensor([]int{2, RaggedDim, 2}, [][]uint32{{0, 2, 3}}, MustTensor([]int{3, 2}, []float32{1, 2, 3, 4, 5, 6}))
	offset, size, _ = RaggedRowsRegion(tokens.Shape, tokens.Offsets, 1, 1)
	if !reflect.DeepEqual(offset, []int{2, 0}) || !reflect.DeepEqual(size, []int{1, 2}) {
		t.Fatalf("%v %v", offset, size)
	}
}

// The head of a ragged value: a TensorHead of its values tensor with Ragged set, valid where a
// head is; a value with no elements is never one.
func TestRaggedHeads(t *testing.T) {
	value := MustRaggedTensor([]int{2, RaggedDim, 1024}, [][]uint32{{0, 1500, 4000}}, MustTensor([]int{4000, 1024}, make([]float32, 4000*1024)))
	head := RaggedHeadOf(value)
	if head.String() != "Ragged<Float32>[2,~,1024]" || head.ByteLength() != 16384000 ||
		head.DescribeWithValues() != "Ragged<Float32>[2,~,1024] with values Tensor<Float32>[4000,1024]" || head.ContentLength() != 12 {
		t.Fatalf("%v %d %s", head, head.ByteLength(), head.DescribeWithValues())
	}
	if got := hex.EncodeToString(MustCompose(head)); got != "881b4a0a0302000000feffffff0004000000000000dc050000a00f0000" {
		t.Fatalf("composed %s", got)
	}
	if LeaseErrors.LeaseRegion(1, head, []int{0, 0}, []int{1, 2048}) !=
		"Lease 1 is Ragged<Float32>[2,~,1024] with values Tensor<Float32>[4000,1024] and has no region of size [1,2048] at offset [0,0]." {
		t.Fatal(LeaseErrors.LeaseRegion(1, head, []int{0, 0}, []int{1, 2048}))
	}
	built, err := NewRaggedHead(value.Type(), value.Offsets)
	if err != nil || !reflect.DeepEqual(built, head) {
		t.Fatalf("%v (%v)", built, err)
	}
	empty := RaggedFromRows([]int32{}, []int32{})
	if RaggedHeadOf(empty) != nil {
		t.Fatal("a value with no elements has a head")
	}
	// In a head position the value with no elements is read as the value it is.
	read, _, err := NewParser(nil).ParseStateAt(MustCompose(empty), 0)
	if r := AsRagged(read); err != nil || r == nil || r.RowCount() != 2 {
		t.Fatalf("%#v (%v)", read, err)
	}
	// A declaration checks a ragged head by its ragged descriptor.
	if DescribeHeadMismatch(T.Ragged(T.F32, Free, RaggedDim, 1024), head) != "" ||
		DescribeHeadMismatch(T.Tensor(T.F32, Free, 1024), head) != "is declared Tensor<Float32>[*,1024] and cannot hold Ragged<Float32>[2,~,1024]." {
		t.Fatal("a ragged head met a declaration")
	}
	if PlanLeases([]int64{0}, []int64{200}, LeaseChoiceLimits{MaximumPacketSize: 1000, InlineTensorLimit: 100}).Refused {
		t.Fatal("offsets within half the packet were refused")
	}
}

func TestARaggedHeadAboveTheAllocationLimitIsRefusedBeforeItsOffsetsAreRead(t *testing.T) {
	// 1 << 20 rows of one element: 4 MiB of offsets in the head.
	rows := make([][]uint8, 1<<20)
	for i := range rows {
		rows[i] = []uint8{1}
	}
	head := MustCompose(RaggedHeadOf(RaggedFromRows(rows...)))
	p := NewParser(nil)
	p.Limits.MaximumAllocationSize = 1 << 10
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	_, _, err := p.ParseStateAt(head, 0)
	runtime.ReadMemStats(&after)
	if !errors.Is(err, ErrLimit) {
		t.Fatalf("a head beyond the allocation limit: %v", err)
	}
	if allocated := after.TotalAlloc - before.TotalAlloc; allocated > 1<<20 {
		t.Fatalf("refusing the head allocated %d bytes", allocated)
	}
}

func TestRaggedLengthMismatchTakesOffsetsThatAreMissingOrShort(t *testing.T) {
	shape := []int{2, RaggedDim}
	held := [][]uint32{{0, 2, 5}}
	for _, c := range []struct {
		given [][]uint32
		path  []int
		held  int
	}{{nil, []int{0}, 2}, {[][]uint32{}, []int{0}, 2}, {[][]uint32{{0}}, []int{0}, 2}, {[][]uint32{{0, 2}}, []int{1}, 3}} {
		path, givenLength, heldLength, differ := RaggedLengthMismatch(shape, held, c.given)
		if !differ || !reflect.DeepEqual(path, c.path) || givenLength != -1 || heldLength != c.held {
			t.Fatalf("%v: %v %d %d %v", c.given, path, givenLength, heldLength, differ)
		}
	}
	// Held offsets that are short are named the same way.
	if path, givenLength, heldLength, differ := RaggedLengthMismatch(shape, [][]uint32{{0, 2}}, held); !differ ||
		!reflect.DeepEqual(path, []int{1}) || givenLength != 3 || heldLength != -1 {
		t.Fatalf("short held offsets: %v %d %d %v", path, givenLength, heldLength, differ)
	}
	if _, _, _, differ := RaggedLengthMismatch(shape, held, [][]uint32{{0, 2, 5}}); differ {
		t.Fatal("the same offsets differ")
	}
}

func TestARaggedHeadBeforeTheValueOfANotificationIsRefusedBeforeItsOffsetsAreRead(t *testing.T) {
	// 1 << 20 rows of one element: 4 MiB of offsets in a head where no head is valid.
	rows := make([][]uint8, 1<<20)
	for i := range rows {
		rows[i] = []uint8{1}
	}
	wire := MustCompose([]any{RaggedHeadOf(RaggedFromRows(rows...)), int32(1)})
	p := NewParser(nil)
	p.Limits.MaximumAllocationSize = 1 << 10
	tdu, err := ParseTdu(wire, 0, len(wire), p.Limits)
	if err != nil {
		t.Fatal(err)
	}
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	items, valueErr, err := p.DecodeNotificationList(&tdu, 1, true)
	runtime.ReadMemStats(&after)
	// The notification is dropped, the connection kept.
	if err != nil || !errors.Is(valueErr, ErrLimit) || len(items) != 0 {
		t.Fatalf("items %v, value error %v, error %v", items, valueErr, err)
	}
	if allocated := after.TotalAlloc - before.TotalAlloc; allocated > 1<<20 {
		t.Fatalf("refusing the head allocated %d bytes", allocated)
	}
}
