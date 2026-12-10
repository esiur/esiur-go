package data_test

import (
	"bytes"
	"context"
	"errors"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/esiur/esiur-go/data"
)

// QuantizedTensor under the handle API (docs/tensor-quantized.md, "Heads and leases"): the
// QuantizedTensor packets of the lease sections decode without a registry to a LeasedRecord of
// the built-in definition, whose heads QuantizedTensorFromLeased loads after it validates the
// record against them. Each lease is served from deterministic content of its head's shape,
// (i*7+3)&0xff, since no quantized vector has Int8[4096,4096] values.

// servedLease is a lease handle that serves deterministic content and records its loads.
type servedLease struct {
	head   *data.TensorHead
	mu     *sync.Mutex
	loads  *[]string
	name   string
	served data.AnyTensor
}

func (l *servedLease) Head() *data.TensorHead { return l.head }

func (l *servedLease) LoadTensor(ctx context.Context, progress func(done, total int64)) (data.AnyTensor, error) {
	l.mu.Lock()
	*l.loads = append(*l.loads, l.name)
	l.mu.Unlock()
	content := make([]byte, l.head.ByteLength())
	for i := range content {
		content[i] = byte(i*7 + 3)
	}
	tensor, err := data.TensorFromBytes(data.TruPrimitive{Kind: l.head.Element}, l.head.Shape, content)
	l.served = tensor
	return tensor, err
}

var quantizedFieldNames = []string{"Blocks", "Packing", "Scale", "Values", "Width", "ZeroPoint"}

func TestQuantizedTensorFromLeasedOfTheFixture(t *testing.T) {
	f := loadLeaseFixture(t)
	type entry struct {
		name   string
		packet []byte
		call   bool
		opened bool
	}
	var entries []entry
	for _, e := range f.LeasedCalls {
		if strings.HasPrefix(e.Name, "quantized-") {
			entries = append(entries, entry{"leasedCalls/" + e.Name, fromHex(t, e.Packet), true, e.Opened})
		}
	}
	for _, e := range f.LeasedReplies {
		if strings.HasPrefix(e.Name, "quantized-") {
			entries = append(entries, entry{"leasedReplies/" + e.Name, fromHex(t, e.Packet), false, e.Opened})
		}
	}
	if len(entries) != 4 {
		t.Fatalf("%d QuantizedTensor entries in the lease sections", len(entries))
	}
	for _, e := range entries {
		t.Run(e.name, func(t *testing.T) {
			// No registry: the record's definition, and so its lease positions, are built in.
			parser := &data.Parser{Limits: data.DefaultLimits()}
			var value any
			if e.call {
				read, err := parser.ParseCallValue(e.packet, 5, 2, data.LeaseParity(e.opened))
				if err != nil {
					t.Fatal(err)
				}
				value = read.Arguments[0]
			} else {
				read, err := parser.ParseLeasedReply(e.packet, 5, data.LeaseParity(e.opened))
				if err != nil {
					t.Fatal(err)
				}
				value = read.Value
			}
			record, ok := value.(*data.LeasedRecord)
			if !ok || record.Definition.ID != data.QuantizedTensorTypeDefID || len(record.Values) != 6 {
				t.Fatalf("read as %#v", value)
			}
			// The record is checked from its heads' descriptors.
			if err := data.ValidateQuantized(record); err != nil {
				t.Fatal(err)
			}
			// A lease reference has no handle to load it from.
			if _, err := data.QuantizedTensorFromLeased(context.Background(), record); err == nil ||
				!strings.HasSuffix(err.Error(), "is a lease reference with no handle to load it from.") {
				t.Fatalf("loaded a lease reference: %v", err)
			}

			var mu sync.Mutex
			var loads []string
			handles := map[string]*servedLease{}
			fields := append([]any{}, record.Values...)
			for i, field := range fields {
				if ref, ok := field.(*data.LeaseRef); ok {
					handle := &servedLease{head: ref.Head, mu: &mu, loads: &loads, name: quantizedFieldNames[i]}
					handles[quantizedFieldNames[i]] = handle
					fields[i] = handle
				}
			}
			if len(handles) == 0 {
				t.Fatal("the record has no head")
			}
			leased := &data.LeasedRecord{Definition: record.Definition, Values: fields}
			whole, err := data.QuantizedTensorFromLeased(context.Background(), leased)
			if err != nil {
				t.Fatal(err)
			}
			if len(loads) != len(handles) {
				t.Fatalf("loaded %v", loads)
			}
			// Each loaded field is the tensor served; the inline fields are unchanged.
			got := []any{whole.Blocks, whole.Packing, whole.Scale, whole.Values, whole.Width, whole.ZeroPoint}
			for i, name := range quantizedFieldNames {
				if handle, ok := handles[name]; ok {
					if tensor := data.AsTensor(got[i]); tensor == nil || !data.TensorsEqual(tensor, handle.served) {
						t.Fatalf("%s is %v", name, got[i])
					}
					continue
				}
				switch want := record.Values[i].(type) {
				case nil:
					if v := reflect.ValueOf(got[i]); v.IsValid() && !v.IsNil() {

						t.Fatalf("%s is %v, want null", name, got[i])
					}
				case data.AnyTensor:
					if tensor := data.AsTensor(got[i]); tensor == nil || !bytes.Equal(tensor.Bytes(), want.Bytes()) || !tensor.Type().Match(want.Type()) {
						t.Fatalf("%s is %v, want %v", name, got[i], want)
					}
				case []uint32:
					if !reflect.DeepEqual(got[i], want) {
						t.Fatalf("%s is %v, want %v", name, got[i], want)
					}
				default:
					number, _ := data.ToInt64(want)
					if v := reflect.Indirect(reflect.ValueOf(got[i])); v.Convert(reflect.TypeOf(int64(0))).Int() != number {
						t.Fatalf("%s is %v, want %v", name, got[i], want)
					}
				}
			}
			if err := whole.Validate(); err != nil {
				t.Fatal(err)
			}
			if _, err := whole.Dequantize(); err != nil {
				t.Fatal(err)
			}

			// A record that fails the rules loads nothing: validate runs before any load.
			loads = nil
			broken := &data.LeasedRecord{Definition: record.Definition, Values: append([]any{}, fields...)}
			broken.Values[4] = uint32(3) // Width without a packing
			_, err = data.QuantizedTensorFromLeased(context.Background(), broken)
			var refusal *data.QuantizedTensorError
			if !errors.As(err, &refusal) || err.Error() != "QuantizedTensor `Width` must be 0 without a packing, not 3." || len(loads) != 0 {
				t.Fatalf("a broken record: %v, loaded %v", err, loads)
			}
		})
	}
}

// The rules read a head's element type: a Scale head of another element than the four floating
// ones is refused before anything is loaded, and a Float64 scale head is taken.
func TestQuantizedValidationReadsTheHeads(t *testing.T) {
	def, _ := data.WellKnownByID(data.QuantizedTensorTypeDefID)
	head := func(element data.TruIdentifier, shape ...int) *data.LeaseRef {
		return must(data.NewLeaseRef(2, must(data.NewTensorHead(element, shape...))))
	}
	scale := data.MustTensor([]int{}, []float32{0.25})
	for _, element := range []data.TruIdentifier{data.TruFloat16, data.TruBFloat16, data.TruFloat32, data.TruFloat64} {
		values := []any{data.QuantizedPerAxis(2, 0), uint8(0), head(element, 2), head(data.TruInt8, 2, 3), uint32(0), nil}
		if err := data.ValidateQuantized(&data.LeasedRecord{Definition: def.Definition, Values: values}); err != nil {
			t.Errorf("a %s scale head: %v", element, err)
		}
	}
	cases := map[string]struct {
		values  []any
		message string
	}{
		"an Int8 scale head": {[]any{nil, uint8(0), head(data.TruInt8, 2), head(data.TruInt8, 2, 3), uint32(0), nil},
			"QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64, not Tensor<Int8>[2]."},
		"a Float32 values head": {[]any{nil, uint8(0), scale, head(data.TruFloat32, 4), uint32(0), nil},
			"QuantizedTensor `Values` must be a tensor of a quantized element type, not Float32."},
		"a packed head of the wrong width": {[]any{nil, uint8(1), scale, head(data.TruUInt8, 2, 3), uint32(7), nil},
			"QuantizedTensor `Values` with packing Int4 and width 7 must have 4 in its last dimension, not 3."},
		"a values head per axis": {[]any{[]uint32{1, 0}, uint8(0), head(data.TruFloat32, 3), head(data.TruInt8, 4, 2), uint32(0), nil},
			"QuantizedTensor `Scale` is Tensor<Float32>[3]; blocks [1,0] of [4,2] need [4]."},
		"a Float64 scale head in blocks": {[]any{[]uint32{2, 3}, uint8(0), head(data.TruFloat64, 4, 2), head(data.TruInt8, 4, 6), uint32(0), nil},
			"QuantizedTensor `Scale` is Tensor<Float64>[4,2]; blocks [2,3] of [4,6] need [2,2]."},
		"a string for values": {[]any{nil, uint8(0), scale, "weights", uint32(0), nil},
			"QuantizedTensor `Values` must be a tensor of a quantized element type."},
		"a number for the scale": {[]any{nil, uint8(0), 0.25, head(data.TruInt8, 4), uint32(0), nil},
			"QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64."},
		"a float for the packing": {[]any{nil, float32(1), scale, head(data.TruUInt8, 2, 2), uint32(3), nil},
			"QuantizedTensor `Packing` must be an integer from 0 to 255."},
		"a plain list for the blocks": {[]any{[]any{uint8(1), uint8(0)}, uint8(0), head(data.TruFloat32, 2), head(data.TruInt8, 2, 3), uint32(0), nil},
			"QuantizedTensor `Blocks` must be null or a list of integers from 0 to 4294967295."},
		"too many blocks": {[]any{[]uint32{1, 0, 0}, uint8(0), head(data.TruFloat32, 2), head(data.TruInt8, 2, 3), uint32(0), nil},
			"QuantizedTensor `Blocks` has 3 items and the values have rank 2."},
	}
	for name, c := range cases {
		err := data.ValidateQuantized(&data.LeasedRecord{Definition: def.Definition, Values: c.values})
		if err == nil || err.Error() != c.message {
			t.Errorf("%s: %v, want %q", name, err, c.message)
		}
	}
	// A record of another definition is not this check's.
	other := &data.LeasedRecord{Definition: &data.TypeDefinition{ID: 1, Kind: data.KindRecord, Name: "Other"}}
	if err := data.ValidateQuantized(other); err != nil {
		t.Fatal(err)
	}
	if _, err := data.QuantizedTensorFromLeased(context.Background(), other); err == nil {
		t.Fatal("made a QuantizedTensor of another record")
	}
}
