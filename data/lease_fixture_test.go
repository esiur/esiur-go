package data_test

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
)

// The lease sections of the shared tensor vectors (testdata/tensor-v1.json,
// docs/tensor-arguments.md, "Conformance"): call requests and Leased replies with heads compose
// to their packets and read back with their lease ids; GetLeaseRegion and its reply and
// LeaseEnded compose and read; which tensors of a message are leased; the messages a receiver
// refuses, with the error the document gives; the chunk plans with their limits; and the packets
// of the lease scripts, whose outcome is the connection's.

type leaseFixture struct {
	HeadRejects []struct {
		Name string `json:"name"`
	} `json:"headRejects"`
	ChunkPlans []struct {
		Name         string `json:"name"`
		Offset       []int  `json:"offset"`
		Size         []int  `json:"size"`
		ElementSize  int    `json:"elementSize"`
		MaximumBytes int64  `json:"maximumBytes"`
		RawLimits    *struct {
			ChunkSize             int64 `json:"chunkSize"`
			LocalAllocation       int   `json:"localAllocation"`
			LocalPacket           int   `json:"localPacket"`
			RemoteAllocation      int   `json:"remoteAllocation"`
			RemotePacket          int   `json:"remotePacket"`
			Encrypted             bool  `json:"encrypted"`
			LocalEncryptedRecord  int   `json:"localEncryptedRecord"`
			RemoteEncryptedRecord int   `json:"remoteEncryptedRecord"`
		} `json:"limits"`
		Chunks []struct {
			Offset []int `json:"offset"`
			Size   []int `json:"size"`
		} `json:"chunks"`
	} `json:"chunkPlans"`
	LeasedCalls []struct {
		Name       string          `json:"name"`
		Request    string          `json:"request"`
		CallbackID uint32          `json:"callbackId"`
		Opened     bool            `json:"opened"`
		Target     json.RawMessage `json:"target"`
		Form       string          `json:"form"`
		Arguments  []struct {
			Index int             `json:"index"`
			Value json.RawMessage `json:"value"`
		} `json:"arguments"`
		Leases  []uint32          `json:"leases"`
		Heads   []json.RawMessage `json:"heads"`
		Records []leaseRecordType `json:"records"`
		Packet  string            `json:"packet"`
	} `json:"leasedCalls"`
	LeasedReplies []struct {
		Name       string            `json:"name"`
		CallbackID uint32            `json:"callbackId"`
		Opened     bool              `json:"opened"`
		Value      json.RawMessage   `json:"value"`
		Leases     []uint32          `json:"leases"`
		Heads      []json.RawMessage `json:"heads"`
		Records    []leaseRecordType `json:"records"`
		Packet     string            `json:"packet"`
	} `json:"leasedReplies"`
	LeaseReads []struct {
		Name       string            `json:"name"`
		Kind       string            `json:"kind"`
		LeaseID    uint32            `json:"leaseId"`
		CallbackID uint32            `json:"callbackId"`
		Dtype      string            `json:"dtype"`
		Shape      data.FixtureShape `json:"shape"`
		Offsets    [][]uint32        `json:"offsets"`
		Whole      *string           `json:"whole"`
		Offset     []int             `json:"offset"`
		Size       []int             `json:"size"`
		Region     *string           `json:"region"`
		Request    string            `json:"request"`
		Reply      *string           `json:"reply"`
		From       string            `json:"from"`
		Leases     []uint32          `json:"leases"`
		Code       *uint16           `json:"code"`
		Packet     string            `json:"packet"`
	} `json:"leaseReads"`
	LeaseChoices []struct {
		Name   string `json:"name"`
		Limits struct {
			MaximumAllocationSize int64 `json:"maximumAllocationSize"`
			MaximumPacketSize     int64 `json:"maximumPacketSize"`
			InlineTensorLimit     int64 `json:"inlineTensorLimit"`
			AlreadyInline         int64 `json:"alreadyInline"`
		} `json:"limits"`
		ByteLengths []int64 `json:"byteLengths"`
		OffsetBytes []int64 `json:"offsetBytes"`
		Leased      []bool  `json:"leased"`
		Refused     bool    `json:"refused"`
	} `json:"leaseChoices"`
	LeaseRejects []struct {
		Name    string  `json:"name"`
		Message string  `json:"message"`
		Answers *string `json:"answers"`
		Opened  bool    `json:"opened"`
		Packet  string  `json:"packet"`
		Error   *string `json:"error"`
	} `json:"leaseRejects"`
	LeaseScripts []struct {
		Name   string `json:"name"`
		Side   string `json:"side"`
		Opened bool   `json:"opened"`
		Leases []struct {
			LeaseID uint32            `json:"leaseId"`
			Dtype   string            `json:"dtype"`
			Shape   data.FixtureShape `json:"shape"`
		} `json:"leases"`
		Steps []struct {
			From   string `json:"from"`
			Packet string `json:"packet"`
		} `json:"steps"`
		Expect struct {
			Kind      string  `json:"kind"`
			On        string  `json:"on"`
			ErrorType string  `json:"errorType"`
			Code      int     `json:"code"`
			Message   *string `json:"message"`
			Packet    string  `json:"packet"`
			LeaseID   uint32  `json:"leaseId"`
		} `json:"expect"`
	} `json:"leaseScripts"`
}

type leaseRecordType struct {
	// TypeDefID is a decimal string in the fixture, so an id of the reserved range
	// (docs/tensor-quantized.md) survives a JSON reader that reads numbers as float64.
	TypeDefID uint64 `json:"typeDefId,string"`
	Name      string `json:"name"`
	Fields    []struct {
		Name string `json:"name"`
		Type string `json:"type"`
	} `json:"fields"`
}

func loadLeaseFixture(t *testing.T) *leaseFixture {
	t.Helper()
	raw, err := os.ReadFile("testdata/tensor-v1.json")
	if err != nil {
		t.Fatal(err)
	}
	var f leaseFixture
	if err := json.Unmarshal(raw, &f); err != nil {
		t.Fatal(err)
	}
	return &f
}

func fromHex(t *testing.T, s string) []byte {
	t.Helper()
	b, err := hex.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// must is v, and fails the test (as a panic) when err is set.
func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

// elementOf is the element type of a dtype of the fixture, read from the dtype table that
// dtypeName writes with.
func elementOf(t *testing.T, dtype string) data.TruIdentifier {
	t.Helper()
	element, ok := data.FixtureElementOfDtype(dtype)
	if !ok {
		t.Fatalf("%q is not a dtype", dtype)
	}
	return element
}

func truOf(t *testing.T, s string) data.Tru {
	t.Helper()
	b := fromHex(t, s)
	tru, used, err := data.ParseTru(b, 0, len(b), 0)
	if err != nil || used != len(b) {
		t.Fatalf("TRU %s: %v", s, err)
	}
	return tru
}

// The record types of the lease sections, as esiur-ts registers them: LeasedLayer is TypeDef 1
// and LeasedOuter TypeDef 2. Their Go types hold anything, so a field may hold a lease.
type leasedLayer struct {
	Weights any `esiur:"weights"`
	Moments any `esiur:"moments"`
	Bias    any `esiur:"bias"`
	Label   any `esiur:"label"`
}

type leasedOuter struct {
	Inner any `esiur:"inner"`
	Step  any `esiur:"step"`
}

func leaseRegistry(t *testing.T) *data.TypeRegistry {
	t.Helper()
	registry := data.NewTypeRegistry()
	add := func(id uint64, name string, sample any, fields ...data.TypeDefProperty) {
		_, err := registry.Add(&data.TypeDefinition{ID: id, Kind: data.KindRecord, Name: name, GoType: reflect.TypeOf(sample), Properties: fields})
		if err != nil {
			t.Fatal(err)
		}
	}
	add(1, "LeasedLayer", leasedLayer{},
		data.TypeDefProperty{Name: "weights", ValueType: data.T.Tensor(data.T.F32, 2048, 1024)},
		data.TypeDefProperty{Name: "moments", ValueType: data.T.AnyTensor(data.T.F32)},
		data.TypeDefProperty{Name: "bias", ValueType: data.T.Tensor(data.T.F32, 2)},
		data.TypeDefProperty{Name: "label", ValueType: data.T.String})
	add(2, "LeasedOuter", leasedOuter{},
		data.TypeDefProperty{Name: "inner", ValueType: data.T.Dynamic},
		data.TypeDefProperty{Name: "step", ValueType: data.T.String})
	return registry
}

// leaseValue is a value of the lease sections as a sender passes it.
func leaseValue(t *testing.T, registry *data.TypeRegistry, raw json.RawMessage) any {
	t.Helper()
	var v struct {
		Lease *uint32 `json:"lease"`
		Head  *struct {
			Dtype   string            `json:"dtype"`
			Shape   data.FixtureShape `json:"shape"`
			Offsets [][]uint32        `json:"offsets"`
		} `json:"head"`
		Ragged *struct {
			Dtype   string            `json:"dtype"`
			Shape   data.FixtureShape `json:"shape"`
			Offsets [][]uint32        `json:"offsets"`
			Data    string            `json:"data"`
		} `json:"ragged"`
		Tensor *struct {
			Dtype string            `json:"dtype"`
			Shape data.FixtureShape `json:"shape"`
			Data  string            `json:"data"`
		} `json:"tensor"`
		Text      *string  `json:"text"`
		Int32List *[]int32 `json:"int32List"`
		Null      *bool    `json:"null"`
		UInt8     *uint8   `json:"uint8"`
		UInt32    *uint32  `json:"uint32"`
		// UInt32List is the Blocks of a QuantizedTensor: a TypedList<UInt32>.
		UInt32List *[]uint32 `json:"uint32List"`
		Record     *struct {
			TypeDefID uint64            `json:"typeDefId,string"`
			Fields    []json.RawMessage `json:"fields"`
		} `json:"record"`
		Tuple *struct {
			Types    []string          `json:"types"`
			Elements []json.RawMessage `json:"elements"`
		} `json:"tuple"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatal(err)
	}
	switch {
	case v.Lease != nil:
		element := elementOf(t, v.Head.Dtype)
		if v.Head.Offsets != nil {
			head := must(data.NewRaggedHead(data.T.Ragged(data.TruPrimitive{Kind: element}, v.Head.Shape...), v.Head.Offsets))
			return must(data.NewLeaseRef(*v.Lease, head))
		}
		head := must(data.NewTensorHead(element, v.Head.Shape...))
		return must(data.NewLeaseRef(*v.Lease, head))
	case v.Ragged != nil:
		return must(data.RaggedFromBytes(data.TruPrimitive{Kind: elementOf(t, v.Ragged.Dtype)}, v.Ragged.Shape, v.Ragged.Offsets, fromHex(t, v.Ragged.Data)))
	case v.Tensor != nil:
		return must(data.TensorFromBytes(data.TruPrimitive{Kind: elementOf(t, v.Tensor.Dtype)}, v.Tensor.Shape, fromHex(t, v.Tensor.Data)))
	case v.Text != nil:
		return *v.Text
	case v.Int32List != nil:
		return *v.Int32List
	case v.Null != nil:
		return nil
	case v.UInt8 != nil:
		return *v.UInt8
	case v.UInt32 != nil:
		return *v.UInt32
	case v.UInt32List != nil:
		return append([]uint32{}, *v.UInt32List...)
	case v.Record != nil:
		// A well-known record (docs/tensor-quantized.md) is resolved from the built-in table,
		// which every registry answers first, never from the fixture's records.
		def, ok := registry.ByID(v.Record.TypeDefID)
		if !ok {
			t.Fatalf("no record type %d", v.Record.TypeDefID)
		}
		values := make([]any, len(v.Record.Fields))
		for i, field := range v.Record.Fields {
			values[i] = leaseValue(t, registry, field)
		}
		return &data.LeasedRecord{Definition: def, Values: values}
	case v.Tuple != nil:
		tuple := data.TypedTuple{}
		for i, s := range v.Tuple.Types {
			tuple.Types = append(tuple.Types, truOf(t, s))
			tuple.Values = append(tuple.Values, leaseValue(t, registry, v.Tuple.Elements[i]))
		}
		return tuple
	}
	t.Fatalf("a lease value this test does not know: %s", raw)
	return nil
}

// dtypeName is the dtype of an element type, from the fixture's dtype table.
func dtypeName(element data.TruIdentifier) string { return data.FixtureDtypeName(element) }

// describeRecord is a record a receiver read, its id as a decimal string. A field that is Null
// is {"null":true}, a number takes its kind from the field's declared TRU (UInt8 is "uint8",
// UInt32 is "uint32"), and a list of UInt32 is {"uint32List":[...]}.
func describeRecord(t *testing.T, def *data.TypeDefinition, values []any) any {
	t.Helper()
	fields := make([]any, len(values))
	for i, field := range values {
		if field == nil {
			fields[i] = map[string]any{"null": true}
			continue
		}
		if list, ok := field.([]uint32); ok {
			fields[i] = map[string]any{"uint32List": append([]uint32{}, list...)}
			continue
		}
		if n, ok := data.ToInt64(field); ok && def.Properties[i].ValueType != nil {
			switch def.Properties[i].ValueType.Identifier() {
			case data.TruUInt8:
				fields[i] = map[string]any{"uint8": n}
				continue
			case data.TruUInt32:
				fields[i] = map[string]any{"uint32": n}
				continue
			}
		}
		fields[i] = describeLease(t, field)
	}
	return map[string]any{"record": map[string]any{"typeDefId": strconv.FormatUint(def.ID, 10), "fields": fields}}
}

// describeLease is a value a receiver read, as the lease sections write it; a tuple by its
// elements alone.
func describeLease(t *testing.T, value any) any {
	t.Helper()
	switch v := value.(type) {
	case *data.LeaseRef:
		return map[string]any{"lease": v.LeaseID, "head": describeHead(v.Head)}
	case data.AnyRaggedTensor:
		d := v.Type()
		return map[string]any{"ragged": map[string]any{"dtype": dtypeName(d.Element), "shape": data.FixtureShapeJSON(d.Sizes),
			"offsets": v.OffsetLists(), "data": hex.EncodeToString(v.ValuesTensor().Bytes())}}
	case *data.LeasedRecord:
		return describeRecord(t, v.Definition, v.Values)
	case data.QuantizedTensor:
		def, _ := data.WellKnownByID(data.QuantizedTensorTypeDefID)
		var blocks, scale, values, zeroPoint any
		if v.Blocks != nil {
			blocks = v.Blocks
		}
		if v.Scale != nil {
			scale = v.Scale
		}
		if v.Values != nil {
			values = v.Values
		}
		if v.ZeroPoint != nil {
			zeroPoint = v.ZeroPoint
		}
		return describeRecord(t, def.Definition, []any{blocks, v.Packing, scale, values, v.Width, zeroPoint})
	case leasedLayer:
		return map[string]any{"record": map[string]any{"typeDefId": "1", "fields": []any{
			describeLease(t, v.Weights), describeLease(t, v.Moments), describeLease(t, v.Bias), describeLease(t, v.Label)}}}
	case data.TypedTuple:
		elements := make([]any, len(v.Values))
		for i, element := range v.Values {
			elements[i] = describeLease(t, element)
		}
		return map[string]any{"tuple": elements}
	case data.AnyTensor:
		d := v.Type()
		return map[string]any{"tensor": map[string]any{"dtype": dtypeName(d.Element), "shape": d.Sizes, "data": hex.EncodeToString(v.Bytes())}}
	case string:
		return map[string]any{"text": v}
	case []int32:
		return map[string]any{"int32List": v}
	}
	t.Fatalf("read a value this test does not know: %#v", value)
	return nil
}

// comparableLease is a value of the fixture as describeLease writes it.
func comparableLease(t *testing.T, raw json.RawMessage) any {
	t.Helper()
	var v map[string]json.RawMessage
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatal(err)
	}
	if tuple, ok := v["tuple"]; ok {
		var parts struct {
			Elements []json.RawMessage `json:"elements"`
		}
		_ = json.Unmarshal(tuple, &parts)
		elements := make([]any, len(parts.Elements))
		for i, element := range parts.Elements {
			elements[i] = comparableLease(t, element)
		}
		return map[string]any{"tuple": elements}
	}
	if record, ok := v["record"]; ok {
		var parts struct {
			TypeDefID string            `json:"typeDefId"`
			Fields    []json.RawMessage `json:"fields"`
		}

		_ = json.Unmarshal(record, &parts)
		fields := make([]any, len(parts.Fields))
		for i, field := range parts.Fields {
			fields[i] = comparableLease(t, field)
		}
		return map[string]any{"record": map[string]any{"typeDefId": parts.TypeDefID, "fields": fields}}
	}
	var out any
	_ = json.Unmarshal(raw, &out)
	return out
}

// sameJSON compares two values by their JSON.
func sameJSON(t *testing.T, got, want any) bool {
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

// describeHead is a head as the lease sections write it: its dtype and shape, and for the head
// of a ragged value its ragged shape and its offsets.
func describeHead(head *data.TensorHead) map[string]any {
	if head.Ragged != nil {
		return map[string]any{"dtype": dtypeName(head.Element), "shape": data.FixtureShapeJSON(head.Ragged.Descriptor.Sizes),
			"offsets": head.Ragged.Offsets}
	}
	return map[string]any{"dtype": dtypeName(head.Element), "shape": head.Shape}
}

func describeLeaseRef(lease *data.LeaseRef) map[string]any {
	position := func(at int) any {
		if at == data.NoPosition {
			return nil
		}
		return at
	}
	described := map[string]any{
		"leaseId": lease.LeaseID, "argument": position(lease.Argument), "member": position(lease.Member),
		"returned": lease.Returned,
	}
	for key, value := range describeHead(lease.Head) {
		described[key] = value
	}
	return described
}

func rawHeads(heads []json.RawMessage) []any {
	out := make([]any, len(heads))
	for i, head := range heads {
		_ = json.Unmarshal(head, &out[i])
	}
	return out
}

var callRequests = map[string]uint8{
	"InvokeFunction": packet.InvokeFunction, "StaticCall": packet.StaticCall, "ProcedureCall": packet.ProcedureCall,
	"GetPropertyRegion": packet.GetPropertyRegion, "GetLeaseRegion": packet.GetLeaseRegion,
}

// readPacket parses a whole packet of the fixture.
func readPacket(t *testing.T, b []byte, method packet.Method, action uint8) *packet.Packet {
	t.Helper()
	var p packet.Packet
	used, err := p.Parse(b, 0, len(b), 0)
	if err != nil || used != len(b) || p.Method != method || p.Action != action {
		t.Fatalf("the packet is %d/%d bytes, method %d action 0x%02x (%v)", used, len(b), p.Method, p.Action, err)
	}
	return &p
}

func TestTheLeaseSectionsCoverEveryRequiredCase(t *testing.T) {
	f := loadLeaseFixture(t)
	for _, head := range f.HeadRejects {
		if head.Name == "as-an-argument" {
			t.Fatal("headRejects/as-an-argument moved to leaseRejects")
		}
	}
	var moved bool
	for _, reject := range f.LeaseRejects {
		if reject.Name == "head-with-leases-null" {
			moved = reject.Packet == "6005000000"+"4a14"+"0807"+"0800"+"4a0d"+"880b490a020200000003000000"+"00" &&
				*reject.Error == data.LeaseErrors.LeasesNull(1)
		}
	}
	if !moved {
		t.Fatal("head-with-leases-null is not the moved as-an-argument")
	}
	// The record types are those this test registers.
	registry := leaseRegistry(t)
	for _, e := range f.LeasedCalls {
		for _, record := range e.Records {
			def, ok := registry.ByID(record.TypeDefID)
			if !ok || def.Name != record.Name || len(def.Properties) != len(record.Fields) {
				t.Fatalf("record type %d is %s", record.TypeDefID, record.Name)
			}
			for i, field := range record.Fields {
				declared := truOf(t, field.Type)
				if def.Properties[i].Name != field.Name || !declared.Match(def.Properties[i].ValueType) {
					t.Fatalf("field %s of %s is %v", field.Name, record.Name, declared)
				}
			}
		}
	}
	if len(f.LeasedCalls) < 10 || len(f.LeasedReplies) < 3 || len(f.LeaseReads) < 7 || len(f.LeaseChoices) < 5 ||
		len(f.LeaseRejects) < 20 || len(f.LeaseScripts) < 10 {
		t.Fatal("a lease section lost its entries")
	}
	// The continuation vectors: three or more consecutive arguments of one type, in both forms,
	// with a head breaking the run, and a tuple of equal inline tensors whose elements are each
	// written in full.
	names := map[string]bool{}
	for _, e := range f.LeasedCalls {
		names["leasedCalls/"+e.Name] = true
	}
	for _, e := range f.LeasedReplies {
		names["leasedReplies/"+e.Name] = true
	}
	for _, name := range []string{
		"leasedCalls/continuations-three-int32-lists", "leasedCalls/continuations-three-int32-lists-map",
		"leasedCalls/continuations-three-tensors-then-a-head", "leasedCalls/continuations-three-tensors-then-a-head-map",
		"leasedCalls/continuations-head-between-two-pairs", "leasedCalls/continuations-head-between-two-pairs-map",
		"leasedReplies/tuple-three-equal-inline-tensors-and-a-head",
	} {
		if !names[name] {
			t.Fatalf("%s is missing", name)
		}
	}
	encrypted := 0
	for _, plan := range f.ChunkPlans {
		if plan.RawLimits != nil && plan.RawLimits.Encrypted {
			encrypted++
		}
	}
	if encrypted < 2 {
		t.Fatal("chunkPlans has no entries with an encrypted record limit")
	}
}

func TestLeasedCallsOfTheFixture(t *testing.T) {
	registry := leaseRegistry(t)
	for _, e := range loadLeaseFixture(t).LeasedCalls {
		t.Run(e.Name, func(t *testing.T) {
			action := callRequests[e.Request]
			parity := data.LeaseParity(e.Opened)
			var target struct {
				ResourceID *uint32 `json:"resourceId"`
				TypeID     *string `json:"typeId"`
				Index      *uint16 `json:"index"`
				Procedure  *string `json:"procedure"`
			}
			if err := json.Unmarshal(e.Target, &target); err != nil {
				t.Fatal(err)
			}
			var targets []any
			switch e.Request {
			case "InvokeFunction":
				targets = []any{*target.ResourceID, *target.Index}
			case "StaticCall":
				targets = []any{must(strconv.ParseUint(*target.TypeID, 10, 64)), *target.Index}
			default:
				targets = []any{*target.Procedure}
			}
			var args any
			if e.Form == "list" {
				list := []any{}
				for _, arg := range e.Arguments {
					list = append(list, leaseValue(t, registry, arg.Value))
				}
				args = list
			} else {
				indexed := map[uint8]any{}
				for _, arg := range e.Arguments {
					indexed[uint8(arg.Index)] = leaseValue(t, registry, arg.Value)
				}
				args = indexed
			}

			composer := &data.Composer{Types: registry}
			value, leases, err := composer.ComposeCallRequest(targets, args, parity)
			if err != nil {
				t.Fatal(err)
			}
			whole := must(packet.ComposeRequest(action, e.CallbackID, value))
			if got := hex.EncodeToString(whole); got != e.Packet {
				t.Fatalf("composes to\n%s, want\n%s", got, e.Packet)
			}
			if len(leases) != len(e.Leases) || (len(leases) > 0 && !reflect.DeepEqual(leases, e.Leases)) {
				t.Fatalf("leases %v, want %v", leases, e.Leases)
			}

			b := fromHex(t, e.Packet)
			p := readPacket(t, b, packet.MethodRequest, action)
			if p.CallbackID != e.CallbackID {
				t.Fatalf("callback id %d", p.CallbackID)
			}
			count, _ := packet.CallTargetCount(action)
			read, err := (&data.Parser{Limits: data.DefaultLimits(), Types: registry}).ParseCallValue(b, 5, count, parity)
			if err != nil {
				t.Fatal(err)
			}
			if (read.Form == data.CallList) != (e.Form == "list") || len(read.Target) != count {
				t.Fatalf("read in form %d with target %v", read.Form, read.Target)
			}
			got := []any{}
			for i, arg := range read.Arguments {
				index := i
				if read.Form == data.CallIndexed {
					index = read.Indexes[i]
				}
				got = append(got, map[string]any{"index": index, "value": describeLease(t, arg)})
			}
			want := []any{}
			for _, arg := range e.Arguments {
				want = append(want, map[string]any{"index": arg.Index, "value": comparableLease(t, arg.Value)})
			}
			if !sameJSON(t, got, want) {
				t.Fatalf("arguments read as %v, want %v", got, want)
			}
			heads := []any{}
			for _, lease := range read.Leases {
				heads = append(heads, describeLeaseRef(lease))
			}
			if !sameJSON(t, heads, rawHeads(e.Heads)) {
				t.Fatalf("heads read as %v, want %v", heads, rawHeads(e.Heads))
			}
		})
	}
}

func TestLeasedRepliesOfTheFixture(t *testing.T) {
	registry := leaseRegistry(t)
	for _, e := range loadLeaseFixture(t).LeasedReplies {
		t.Run(e.Name, func(t *testing.T) {
			parity := data.LeaseParity(e.Opened)
			composer := &data.Composer{Types: registry}
			value, leases, err := composer.ComposeLeasedReply(leaseValue(t, registry, e.Value), parity)
			if err != nil {
				t.Fatal(err)
			}
			whole := must(packet.ComposeReply(packet.ReplyLeased, e.CallbackID, value))
			if got := hex.EncodeToString(whole); got != e.Packet {
				t.Fatalf("composes to\n%s, want\n%s", got, e.Packet)
			}
			if !reflect.DeepEqual(leases, e.Leases) {
				t.Fatalf("leases %v, want %v", leases, e.Leases)
			}

			b := fromHex(t, e.Packet)
			readPacket(t, b, packet.MethodReply, packet.ReplyLeased)
			read, err := (&data.Parser{Limits: data.DefaultLimits(), Types: registry}).ParseLeasedReply(b, 5, parity)
			if err != nil {
				t.Fatal(err)
			}
			if got, want := describeLease(t, read.Value), comparableLease(t, e.Value); !sameJSON(t, got, want) {
				t.Fatalf("read as %v, want %v", got, want)
			}
			heads := []any{}
			for _, lease := range read.Leases {
				heads = append(heads, describeLeaseRef(lease))
			}
			if !sameJSON(t, heads, rawHeads(e.Heads)) {
				t.Fatalf("heads read as %v, want %v", heads, rawHeads(e.Heads))
			}
		})
	}
}

func TestLeaseReadsAndEndsOfTheFixture(t *testing.T) {
	parser := data.NewParser(nil)
	for _, e := range loadLeaseFixture(t).LeaseReads {
		t.Run(e.Name, func(t *testing.T) {
			if e.Kind == "ended" {
				value := must(data.ComposeLeaseEnded(e.Leases, e.Code))
				if got := hex.EncodeToString(must(packet.ComposeNotification(packet.LeaseEnded, value))); got != e.Packet {
					t.Fatalf("composes to %s, want %s", got, e.Packet)
				}
				b := fromHex(t, e.Packet)
				readPacket(t, b, packet.MethodNotification, packet.LeaseEnded)
				read := must(parser.ParseLeaseEnded(b, 1))
				if !reflect.DeepEqual(read.Leases, e.Leases) || !reflect.DeepEqual(read.Code, e.Code) {
					t.Fatalf("read as %v, %v", read.Leases, read.Code)
				}
				return
			}

			value := must(data.ComposeLeaseRegionRequest(e.LeaseID, e.Offset, e.Size))
			if got := hex.EncodeToString(must(packet.ComposeRequest(packet.GetLeaseRegion, e.CallbackID, value))); got != e.Request {
				t.Fatalf("composes to %s, want %s", got, e.Request)
			}
			b := fromHex(t, e.Request)
			p := readPacket(t, b, packet.MethodRequest, packet.GetLeaseRegion)
			read := must(parser.ParseLeaseRegionRequest(b, 5))
			if p.CallbackID != e.CallbackID || read.LeaseID != e.LeaseID ||
				!reflect.DeepEqual(read.Offset, append([]int{}, e.Offset...)) || !reflect.DeepEqual(read.Size, append([]int{}, e.Size...)) {
				t.Fatalf("read as %+v", read)
			}
			if e.Reply == nil {
				return
			}
			element := data.TruPrimitive{Kind: elementOf(t, e.Dtype)}
			var region data.AnyTensor
			if e.Offsets != nil {
				// A lease of a ragged value serves regions of its values tensor.
				whole := must(data.RaggedFromBytes(element, e.Shape, e.Offsets, fromHex(t, *e.Whole)))
				region = must(whole.CopyRegion(e.Offset, e.Size))
			} else {
				whole := must(data.TensorFromBytes(element, e.Shape, fromHex(t, *e.Whole)))
				region = must(whole.CopyRegion(e.Offset, e.Size))
			}
			reply := must(data.ComposeRegionReply(0, region))
			if got := hex.EncodeToString(must(packet.ComposeReply(packet.ReplyCompleted, e.CallbackID, reply))); got != *e.Reply {
				t.Fatalf("the reply composes to %s, want %s", got, *e.Reply)
			}
			answered, _, err := parser.ParseAt(fromHex(t, *e.Reply), 5)
			if err != nil {
				t.Fatal(err)
			}
			age, tensor, err := data.ReadRegionReply(answered)
			if err != nil || age != 0 || hex.EncodeToString(tensor.Bytes()) != *e.Region ||
				!reflect.DeepEqual(tensor.Type().Sizes, append([]int{}, e.Size...)) {
				t.Fatalf("the reply read as %d %v (%v)", age, tensor, err)
			}
		})
	}
}

func TestLeaseChoicesOfTheFixture(t *testing.T) {
	for _, e := range loadLeaseFixture(t).LeaseChoices {
		limits := data.LeaseChoiceLimits{
			MaximumAllocationSize: e.Limits.MaximumAllocationSize, MaximumPacketSize: e.Limits.MaximumPacketSize,
			InlineTensorLimit: e.Limits.InlineTensorLimit, AlreadyInline: e.Limits.AlreadyInline,
		}
		if e.OffsetBytes == nil {
			if got := data.ChooseLeases(e.ByteLengths, limits); !reflect.DeepEqual(got, append([]bool{}, e.Leased...)) {
				t.Errorf("%s: %v, want %v", e.Name, got, e.Leased)
			}
		}
		plan := data.PlanLeases(e.ByteLengths, e.OffsetBytes, limits)
		if !reflect.DeepEqual(plan.Leased, append([]bool{}, e.Leased...)) || plan.Refused != e.Refused {
			t.Errorf("%s: %v refused %v, want %v refused %v", e.Name, plan.Leased, plan.Refused, e.Leased, e.Refused)
		}
	}
}

func TestLeaseRejectsOfTheFixture(t *testing.T) {
	registry := leaseRegistry(t)
	// Where the fixture leaves the text to each library, this one's own refusal is pinned, so a
	// parse that breaks for another reason is not taken for the refusal: a head is a descriptor
	// with no content, which no reader outside positions 5 to 8 accepts.
	headWithoutContent := "content bytes; none follow the descriptor."
	ownRefusals := map[string]string{
		// The tuple reader of this library reads no continuation, with a head or without, so
		// this vector stops before any head rule.
		"head-as-a-continuation-in-a-tuple": "Unsupported TDU class.",
	}
	for _, e := range loadLeaseFixture(t).LeaseRejects {
		t.Run(e.Name, func(t *testing.T) {
			b := fromHex(t, e.Packet)
			parity := data.LeaseParity(e.Opened)
			parser := &data.Parser{Limits: data.DefaultLimits(), Types: registry}
			if e.Message == "Leased" && e.Error == nil && e.Answers != nil && !packet.IsLeasedAnswerable(callRequests[*e.Answers]) {
				// The value reads; what is refused is the reply itself, which answers no call.
				if _, err := parser.ParseLeasedReply(b, 5, parity); err != nil {
					t.Fatal(err)
				}
				return
			}
			var err error
			if action, isRequest := callRequests[e.Message]; isRequest {
				readPacket(t, b, packet.MethodRequest, action)
				count, _ := packet.CallTargetCount(action)
				_, err = parser.ParseCallValue(b, 5, count, parity)
			} else if e.Message == "Leased" {
				readPacket(t, b, packet.MethodReply, packet.ReplyLeased)
				_, err = parser.ParseLeasedReply(b, 5, parity)
			} else if e.Message == "EventOccurred" {
				readPacket(t, b, packet.MethodNotification, packet.EventOccurred)
				_, _, err = parser.ParseAt(b, 1)
			} else {
				_, _, err = parser.ParseAt(b, 5)
			}
			if err == nil {
				t.Fatal("read")
			}
			// Always a parse error, never one of a limit (docs/tensor-arguments.md, "Where a head
			// is valid").
			if !errors.Is(err, data.ErrParse) || errors.Is(err, data.ErrLimit) {
				t.Fatalf("refused with %v, not a parse error", err)
			}
			switch want, own := ownRefusals[e.Name]; {
			case e.Error != nil:
				if err.Error() != *e.Error {
					t.Fatalf("refused with %q, want %q", err, *e.Error)
				}
			case own:
				if err.Error() != want {
					t.Fatalf("refused with %q, want %q", err, want)
				}
			case !strings.HasSuffix(err.Error(), headWithoutContent):
				t.Fatalf("refused with %q", err)
			}
		})
	}
}

func TestChunkPlansOfTheFixture(t *testing.T) {
	text := func(offset, size []int) string { return stringOf(offset) + "+" + stringOf(size) }
	for _, e := range loadLeaseFixture(t).ChunkPlans {
		t.Run(e.Name, func(t *testing.T) {
			got := data.PlanBoxChunks(e.Offset, e.Size, e.ElementSize, e.MaximumBytes)
			want := make([]string, len(e.Chunks))
			for i, chunk := range e.Chunks {
				want[i] = text(chunk.Offset, chunk.Size)
			}
			have := make([]string, len(got))
			for i, chunk := range got {
				have[i] = text(chunk.Offset, chunk.Size)
			}
			if !reflect.DeepEqual(have, want) {
				t.Fatalf("planned %v, want %v", have, want)
			}
			whole := true
			for _, start := range e.Offset {
				whole = whole && start == 0
			}
			if whole {
				if plan := data.PlanTensorChunks(e.Size, e.ElementSize, e.MaximumBytes); len(plan) != len(got) {
					t.Fatalf("the plan of the whole tensor has %d chunks", len(plan))
				}
			}
			if l := e.RawLimits; l != nil {
				limits := data.ChunkLimits{
					ChunkSize: l.ChunkSize, LocalAllocation: l.LocalAllocation, RemoteAllocation: l.RemoteAllocation,
					LocalPacket: l.LocalPacket, RemotePacket: l.RemotePacket, Encrypted: l.Encrypted,
					LocalEncryptedRecord: l.LocalEncryptedRecord, RemoteEncryptedRecord: l.RemoteEncryptedRecord,
				}
				if got := data.ChunkBytes(limits); got != e.MaximumBytes {
					t.Fatalf("a chunk is %d bytes with these limits, want %d", got, e.MaximumBytes)
				}
			}
		})
	}
}

// The chunks NewBoxChunks gives one at a time are the fixture's, in its order, and Done turns
// true with the last of them, before Next is asked again: a reader knows a transfer has no chunk
// left as it sends the last one.
func TestBoxChunksOfTheFixture(t *testing.T) {
	text := func(offset, size []int) string { return stringOf(offset) + "+" + stringOf(size) }
	for _, e := range loadLeaseFixture(t).ChunkPlans {
		t.Run(e.Name, func(t *testing.T) {
			chunks := data.NewBoxChunks(e.Offset, e.Size, e.ElementSize, e.MaximumBytes)
			have := []string{}
			for !chunks.Done() {
				chunk, ok := chunks.Next()
				if !ok {
					t.Fatalf("Next gave nothing before Done after %d chunks", len(have))
				}
				have = append(have, text(chunk.Offset, chunk.Size))
			}
			if _, ok := chunks.Next(); ok {
				t.Fatal("Next gave a chunk after Done")
			}
			want := make([]string, len(e.Chunks))
			for i, chunk := range e.Chunks {
				want[i] = text(chunk.Offset, chunk.Size)
			}
			if !reflect.DeepEqual(have, want) {
				t.Fatalf("gave %v, want %v", have, want)
			}
		})
	}
}

func stringOf(values []int) string {
	parts := make([]string, len(values))
	for i, v := range values {
		parts[i] = strconv.Itoa(v)
	}
	return strings.Join(parts, ",")
}

// The packets of the lease scripts read; their outcomes are replayed by the connection's tests.
func TestLeaseScriptPacketsOfTheFixture(t *testing.T) {
	parser := data.NewParser(nil)
	for _, e := range loadLeaseFixture(t).LeaseScripts {
		t.Run(e.Name, func(t *testing.T) {
			var last *data.LeaseRegionRequest
			for _, step := range e.Steps {
				b := fromHex(t, step.Packet)
				var p packet.Packet
				if used, err := p.Parse(b, 0, len(b), 0); err != nil || used != len(b) {
					t.Fatalf("%s: %d of %d bytes (%v)", step.Packet, used, len(b), err)
				}
				switch {
				case p.Method == packet.MethodRequest && p.Action == packet.GetLeaseRegion:
					read := must(parser.ParseLeaseRegionRequest(b, 5))
					last = &read
				case p.Method == packet.MethodNotification:
					if p.Action != packet.LeaseEnded {
						t.Fatalf("notification 0x%02x", p.Action)
					}
					must(parser.ParseLeaseEnded(b, 1))
				case p.Method == packet.MethodRequest:
					// A call from this side carries this side's ids, one from the peer the peer's.
					parity := data.LeaseParity(e.Opened)
					if step.From == "peer" {
						parity = 1 - parity
					}
					count, _ := packet.CallTargetCount(p.Action)
					must(parser.ParseCallValue(b, 5, count, parity))
				}
			}
			if e.Expect.Kind == "error" && e.Expect.Code == 48 {
				if last == nil || e.Expect.Message == nil || *e.Expect.Message != data.LeaseErrors.LeaseNotFound(last.LeaseID) {
					t.Fatalf("expects %v", e.Expect.Message)
				}
			}
			if e.Expect.Kind == "reply" {
				readPacket(t, fromHex(t, e.Expect.Packet), packet.MethodReply, packet.ReplyCompleted)
			}
		})
	}
}
