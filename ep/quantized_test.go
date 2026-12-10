package ep

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
	"github.com/esiur/esiur-go/security"
)

// QuantizedTensor at the member boundary (docs/tensor-quantized.md, "Validation" and "Heads and
// leases"): between two Go peers, neither with a TypeRegistry, the record travels as a property,
// an argument, a return value and an event, leased where a head may be; a record that breaks a
// rule is refused on send and on receipt with the rule's message and the outcome of its place.

// Quantizer hosts the QuantizedTensor members of the tests.
type Quantizer struct {
	resource.Base
	Record   resource.Property[*data.QuantizedTensor]
	Anything resource.Property[any]
	Weights  resource.Property[*data.Tensor[data.Float8E4M3]]
	Changed  resource.Event[*data.QuantizedTensor]

	mu    sync.Mutex
	taken int
	give  any
}

func (*Quantizer) FunctionNames() map[string]string {
	return map[string]string{"Requantize": "requantize", "Take": "take", "Give": "give", "Nest": "nest", "Count": "count"}
}

// Requantize returns the record with every FP8 element of its values negated, which changes only
// the sign bit, and its scale doubled. Values of other elements are returned as they came.
func (q *Quantizer) Requantize(x *data.QuantizedTensor) *data.QuantizedTensor {
	return requantize(x)
}

// Take counts the records it is given.
func (q *Quantizer) Take(x *data.QuantizedTensor) bool {
	q.mu.Lock()
	q.taken++
	q.mu.Unlock()
	return x != nil
}

// Give returns what the test put in give.
func (q *Quantizer) Give() any {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.give
}

// Nest returns its list as it came: a record inside it is checked on neither side.
func (q *Quantizer) Nest(items []any) []any { return items }

func (q *Quantizer) Count() int32 {
	q.mu.Lock()
	defer q.mu.Unlock()
	return int32(q.taken)
}

func (q *Quantizer) takenCount() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.taken
}

func requantize(x *data.QuantizedTensor) *data.QuantizedTensor {
	if x == nil {
		return nil
	}
	out := *x
	switch values := x.Values.(type) {
	case *data.Tensor[data.Float8E4M3]:
		negated := values.Copy()
		for i := range negated.Data {
			negated.Data[i] ^= 0x80
		}
		out.Values = negated
	case *data.Tensor[data.Float8E5M2]:
		negated := values.Copy()
		for i := range negated.Data {
			negated.Data[i] ^= 0x80
		}
		out.Values = negated
	}
	if scale, ok := x.Scale.(*data.Tensor[float32]); ok && scale != nil {
		doubled := scale.Copy()
		for i := range doubled.Data {
			doubled.Data[i] *= 2
		}
		out.Scale = doubled
	}
	return &out
}

// fp8Record is a per-tensor record of FP8 values holding 1, NaN, -0, the largest finite value and
// the smallest subnormal, and the same record as Requantize returns it.
func fp8Records(element data.TruIdentifier) (given, negated *data.QuantizedTensor) {
	scale := data.MustTensor([]int{}, []float32{0.5})
	doubled := data.MustTensor([]int{}, []float32{1})
	if element == data.TruFloat8E4M3 {
		return &data.QuantizedTensor{Scale: scale, Values: data.MustTensor([]int{5}, []data.Float8E4M3{0x38, 0x7F, 0x80, 0x7E, 0x01})},
			&data.QuantizedTensor{Scale: doubled, Values: data.MustTensor([]int{5}, []data.Float8E4M3{0xB8, 0xFF, 0x00, 0xFE, 0x81})}
	}
	return &data.QuantizedTensor{Scale: scale, Values: data.MustTensor([]int{5}, []data.Float8E5M2{0x3C, 0x7E, 0x80, 0x7B, 0x01})},
		&data.QuantizedTensor{Scale: doubled, Values: data.MustTensor([]int{5}, []data.Float8E5M2{0xBC, 0xFE, 0x00, 0xFB, 0x81})}
}

// perChannelInt8 is a per-channel record of Int8 values of rows x columns, element i being
// (i*7+3) as an Int8, with a scale of 1/(row+1) along axis 0.
func perChannelInt8(rows, columns int) *data.QuantizedTensor {
	values := make([]int8, rows*columns)
	for i := range values {
		values[i] = int8(i*7 + 3)
	}
	scale := make([]float32, rows)
	for i := range scale {
		scale[i] = 1 / float32(i+1)
	}
	return &data.QuantizedTensor{Blocks: data.QuantizedPerAxis(2, 0), Scale: data.MustTensor([]int{rows}, scale),
		Values: data.MustTensor([]int{rows, columns}, values)}
}

// sameRecord compares two records field by field, tensors by element type, shape and bits.
func sameRecord(t *testing.T, what string, got any, want *data.QuantizedTensor) {
	t.Helper()
	var record *data.QuantizedTensor
	switch v := got.(type) {
	case *data.QuantizedTensor:
		record = v
	case data.QuantizedTensor:
		record = &v
	default:
		t.Fatalf("%s is %T, not a QuantizedTensor", what, got)
	}
	if want == nil || record == nil {
		if (want == nil) != (record == nil) {
			t.Fatalf("%s is %v, want %v", what, record, want)
		}
		return
	}
	if (record.Blocks == nil) != (want.Blocks == nil) || !slices.Equal(record.Blocks, want.Blocks) || record.Packing != want.Packing ||
		record.Width != want.Width {
		t.Fatalf("%s has Blocks %#v, Packing %d, Width %d", what, record.Blocks, record.Packing, record.Width)
	}
	same := func(field string, got, want data.AnyTensor) {
		t.Helper()
		if data.AsTensor(got) == nil || data.AsTensor(want) == nil {
			if (data.AsTensor(got) == nil) != (data.AsTensor(want) == nil) {
				t.Fatalf("%s: %s is %v, want %v", what, field, got, want)
			}
			return
		}
		g, w := got.Bytes(), want.Bytes()
		if got.String() != want.String() || !reflect.DeepEqual(g, w) {
			t.Fatalf("%s: %s is %s %x, want %s %x", what, field, got, g, want, w)
		}
	}
	same("Scale", record.Scale, want.Scale)
	same("Values", record.Values, want.Values)
	same("ZeroPoint", record.ZeroPoint, want.ZeroPoint)
}

// hostQuantizer is a node without a TypeRegistry that hosts a Quantizer at sys/quantizer.
func hostQuantizer(t *testing.T, cfg ServerConfig, setup func(*Quantizer)) (*hostedNode, *Quantizer) {
	t.Helper()
	return hostQuantizerWith(t, cfg, nil, setup)
}

// hostQuantizerWith is hostQuantizer with a warehouse whose registry is registry.
func hostQuantizerWith(t *testing.T, cfg ServerConfig, registry *data.TypeRegistry, setup func(*Quantizer)) (*hostedNode, *Quantizer) {
	t.Helper()
	ctx := context.Background()
	w := resource.NewWarehouse(registry)
	w.RegisterPermissions(security.AllowAll{})
	must(t, w.Put(ctx, "sys", resource.NewMemoryStore()))
	q := &Quantizer{}
	q.Weights.Init(data.MustTensor([]int{2, 2}, []data.Float8E4M3{0x38, 0xC0, 0x30, 0x7E}))
	if setup != nil {
		setup(q)
	}
	must(t, w.Put(ctx, "sys/quantizer", q))
	must(t, w.Open(ctx))
	n := &hostedNode{warehouse: w}
	n.server = NewServer(w, cfg)
	ws, err := n.server.ListenWebSocket("127.0.0.1:0")
	must(t, err)
	tcp, err := n.server.ListenTCP("127.0.0.1:0")
	must(t, err)
	n.ws, n.tcp = "ws://"+ws.String(), "tcp://"+tcp.String()
	t.Cleanup(func() { n.server.Close() })
	return n, q
}

func TestAQuantizedTensorTravelsBetweenGoPeersWithoutARegistry(t *testing.T) {
	given, _ := fp8Records(data.TruFloat8E5M2)
	node, q := hostQuantizer(t, ServerConfig{InlineTensorLimit: 1024}, func(q *Quantizer) { q.Record.Init(given) })
	ctx := timeout(t)
	c, err := Connect(ctx, node.tcp, Config{})
	must(t, err)
	defer c.Close()
	if c.registry != nil {
		t.Fatal("the client has a TypeRegistry")
	}
	quantizer, err := c.Get(ctx, "sys/quantizer")
	must(t, err)

	// The declarations: the built-in definition, nullable for a pointer, by its LocalType64 id.
	record, _ := quantizer.TypeDef().FindProperty("record")
	if record == nil || !reflect.DeepEqual(record.ValueType, data.T.Nullable(data.T.QuantizedTensor)) {
		t.Fatalf("record is declared %v", record)
	}
	requantizeDef, _ := quantizer.TypeDef().FindFunction("requantize")
	if requantizeDef == nil || !reflect.DeepEqual(requantizeDef.ReturnType, data.T.Nullable(data.T.QuantizedTensor)) {
		t.Fatalf("requantize is declared %v", requantizeDef)
	}

	// An FP8 tensor property and a QuantizedTensor property, read from the attach reply.
	weights, ok := data.TensorData[data.Float8E4M3](quantizer.Value("weights"))
	if !ok || !reflect.DeepEqual(weights, []data.Float8E4M3{0x38, 0xC0, 0x30, 0x7E}) {
		t.Fatalf("weights %v", quantizer.Value("weights"))
	}
	sameRecord(t, "the record property", quantizer.Value("record"), given)

	// A record has no region: the node and the proxy refuse one with the existing message.
	const noRegion = "Property `record` holds no tensor to take a region of."
	if err := q.Instance().ModifiedRegion("record", []int{0}, []int{1}); err == nil || err.Error() != noRegion {
		t.Fatalf("ModifiedRegion of a record: %v", err)
	}
	if _, err := quantizer.GetRegion(ctx, "record", []int{0}, []int{1}); err == nil || err.Error() != noRegion {
		t.Fatalf("GetRegion of a record: %v", err)
	}
	asked := make(chan error, 1)
	must(t, c.getPropertyRegion(quantizer.InstanceID(), record.Index, []int{0}, []int{1}, func(_ uint64, _ data.AnyTensor, err error) {
		asked <- err
	}))
	if err := <-asked; err == nil || !strings.Contains(err.Error(), noRegion) {
		t.Fatalf("the node read a region of a record: %v", err)
	}

	// FP8 bit patterns, NaN and -0 among them, there and back: only the sign bit changes.
	for _, element := range []data.TruIdentifier{data.TruFloat8E4M3, data.TruFloat8E5M2} {
		given, negated := fp8Records(element)
		v, err := quantizer.Invoke(ctx, "requantize", given)
		must(t, err)
		sameRecord(t, "requantize of "+element.String(), v, negated)
	}

	// Per-channel Int8 values above the inline limit of both sides: the argument's Values is a
	// head the node loads (position 6), the result's a head the client loads (position 8).
	c.SetInlineTensorLimit(1024)
	ids := allocated(c)
	reads := serveCounting(c)
	large := perChannelInt8(64, 64)
	v, err := quantizer.Invoke(ctx, "requantize", large)
	must(t, err)
	sameRecord(t, "requantize of per-channel Int8", v, requantize(large))
	if got := ids(); len(got) != 1 || reads.count.Load() == 0 {
		t.Fatalf("leased %v and served %d reads", got, reads.count.Load())
	}

	// The handle API: the record arrives with a handle in its leased field, and
	// QuantizedTensorFromLeased loads it.
	v, err = quantizer.InvokeLeased(ctx, "requantize", large)
	must(t, err)
	leased, ok := v.(*data.LeasedRecord)
	if !ok || leased.Definition.ID != data.QuantizedTensorTypeDefID {
		t.Fatalf("the handle API answered %#v", v)
	}
	handle, ok := leased.Values[3].(*TensorLease[int8])
	if !ok || handle.Head().String() != "Tensor<Int8>[64,64]" {
		t.Fatalf("Values is %#v", leased.Values[3])
	}
	loaded, err := data.QuantizedTensorFromLeased(ctx, leased)
	must(t, err)
	sameRecord(t, "the record from its leases", loaded, requantize(large))
	handle.Release()

	// A property written by the client, an event raised by the node.
	events := make(chan any, 1)
	_, err = quantizer.OnEvent(ctx, "changed", func(v any) { events <- v })
	must(t, err)
	written, _ := fp8Records(data.TruFloat8E4M3)
	must(t, quantizer.Set(ctx, "record", written))
	sameRecord(t, "the written property", q.Record.Get(), written)
	q.Changed.Emit(large)
	select {
	case v := <-events:
		sameRecord(t, "the event", v, large)
	case <-ctx.Done():
		t.Fatal("the event did not arrive")
	}
	noLeasesLeft(t, c)
}

// quantizedRefusalOf checks that err is the refusal of a record that breaks a rule: Execution
// RuntimeException with the rule's message.
func quantizedRefusalOf(t *testing.T, what string, err error, message string) {
	t.Helper()
	var e *core.Error
	if !errors.As(err, &e) || e.Type != core.Exception || e.Code != core.RuntimeException || e.Message != message {
		t.Fatalf("%s: %v; want Execution RuntimeException %q", what, err, message)
	}
}

type quantizedReject struct {
	Name    string  `json:"name"`
	Kind    string  `json:"kind"`
	Hex     string  `json:"hex"`
	Message *string `json:"message"`
	// Container is what holds the record of a nested entry.
	Container string `json:"container"`
	Outcomes  *struct {
		Send     string `json:"send"`
		Argument struct {
			ErrorType string `json:"errorType"`
			Code      int    `json:"code"`
		} `json:"argument"`
		WrittenProperty struct {
			ErrorType string `json:"errorType"`
			Code      int    `json:"code"`
		} `json:"writtenProperty"`
		ReturnValue fixtureOutcome `json:"returnValue"`
		Reply       struct {
			ErrorType string `json:"errorType"`
			Code      int    `json:"code"`
			Local     bool   `json:"local"`
		} `json:"reply"`
		AttachReply  string `json:"attachReply"`
		Notification string `json:"notification"`
		// StreamItem is the outcome of a stream item, which Go does not check: it has no streams.
		StreamItem *fixtureOutcome `json:"streamItem"`
	} `json:"outcomes"`
}

// fixtureOutcome is an error of the fixture's outcomes, or a word for what happens instead
// ("notChecked").
type fixtureOutcome struct {
	ErrorType string `json:"errorType"`
	Code      int    `json:"code"`
	Local     bool   `json:"local"`
	Word      string `json:"-"`
}

func (o *fixtureOutcome) UnmarshalJSON(b []byte) error {
	if len(b) > 0 && b[0] == '"' {
		return json.Unmarshal(b, &o.Word)
	}
	type plain fixtureOutcome
	return json.Unmarshal(b, (*plain)(o))
}

func loadQuantizedRejects(t *testing.T) []quantizedReject {
	t.Helper()
	raw, err := os.ReadFile("../data/testdata/tensor-v1.json")
	must(t, err)
	var f struct {
		QuantizedRejects []quantizedReject `json:"quantizedRejects"`
	}
	must(t, json.Unmarshal(raw, &f))
	return f.QuantizedRejects
}

// decodeHex reads a value of the fixture with no TypeRegistry.
func decodeHex(t *testing.T, text string) any {
	t.Helper()
	b, err := hex.DecodeString(text)
	must(t, err)
	v, err := data.Parse(b)
	must(t, err)
	return v
}

// rejectedRecord is the record of a quantizedRejects entry as a *QuantizedTensor.
func rejectedRecord(t *testing.T, e *quantizedReject) *data.QuantizedTensor {
	t.Helper()
	switch v := decodeHex(t, e.Hex).(type) {
	case data.QuantizedTensor:
		return &v
	case *data.QuantizedTensor:
		return v
	default:
		t.Fatalf("%s decodes as %T", e.Name, v)
	}
	return nil
}

// The outcomes of the fixture are the same for every record: refused on send; Execution
// RuntimeException for an argument, a written property and a return value, and for a reply,
// failed by the caller; an attach that fails; a notification that is dropped.
func checkRejectOutcomes(t *testing.T, e *quantizedReject) {
	t.Helper()
	o := e.Outcomes
	if o == nil || o.Send != "refused" || o.AttachReply != "attachFails" || o.Notification != "dropped" || !o.Reply.Local {
		t.Fatalf("%s has outcomes this test does not know: %+v", e.Name, o)
	}
	for _, place := range []struct {
		errorType string
		code      int
	}{{o.Argument.ErrorType, o.Argument.Code}, {o.WrittenProperty.ErrorType, o.WrittenProperty.Code},
		{o.ReturnValue.ErrorType, o.ReturnValue.Code}, {o.Reply.ErrorType, o.Reply.Code}} {
		if place.errorType != "Exception" || core.ExceptionCode(place.code) != core.RuntimeException {
			t.Fatalf("%s has outcomes this test does not know: %+v", e.Name, o)
		}
	}
}

// panicOf is what f panics with.
func panicOf(f func()) (recovered any) {
	defer func() { recovered = recover() }()
	f()
	return nil
}

func TestTheQuantizedRejectsOfTheFixtureAtEveryMemberBoundary(t *testing.T) {
	records := 0
	for _, e := range loadQuantizedRejects(t) {
		e := e
		if e.Kind != "record" {
			continue
		}
		records++
		t.Run(e.Name, func(t *testing.T) {
			checkRejectOutcomes(t, &e)
			rejectedAtEveryMemberBoundary(t, &e)
		})
	}
	if records != 26 {
		t.Fatalf("%d record entries in quantizedRejects", records)
	}
}

// nestedOuter is the Go type of the record LeasedOuter of the lease sections, TypeDef 2.
type nestedOuter struct {
	Inner any `esiur:"inner"`
	Step  any `esiur:"step"`
}

func nestedOuterRegistry(t *testing.T) *data.TypeRegistry {
	t.Helper()
	registry := data.NewTypeRegistry()
	_, err := registry.Add(&data.TypeDefinition{ID: 2, Kind: data.KindRecord, Name: "LeasedOuter", GoType: reflect.TypeOf(nestedOuter{}),
		Properties: []data.TypeDefProperty{{Name: "inner", ValueType: data.T.Dynamic}, {Name: "step", ValueType: data.T.String}}})
	must(t, err)
	return registry
}

// The nested entries of quantizedRejects (docs/tensor-quantized.md, "A record inside another
// value"): the record of values-float32 in a list, a map value, a tuple and a field of a record.
// A sender checks the top level only, so the value is sent; every receiver refuses it with the
// record's message: the node as an argument and as a written property, the caller as a result,
// an attach reply and a notification. Go has no streams, so the streamItem outcome is not
// exercised.
func TestTheNestedQuantizedRejectsOfTheFixture(t *testing.T) {
	var containers []string
	for _, e := range loadQuantizedRejects(t) {
		e := e
		if e.Kind != "nested" {
			continue
		}
		containers = append(containers, e.Container)
		t.Run(e.Name, func(t *testing.T) {
			o := e.Outcomes
			if e.Message == nil || o == nil || o.Send != "notChecked" || o.ReturnValue.Word != "notChecked" ||
				o.AttachReply != "attachFails" || o.Notification != "dropped" || !o.Reply.Local ||
				o.StreamItem == nil || o.StreamItem.ErrorType != "Exception" || o.StreamItem.Code != 0 {
				t.Fatalf("%s has outcomes this test does not know: %+v", e.Name, o)
			}
			for _, place := range []struct {
				errorType string
				code      int
			}{{o.Argument.ErrorType, o.Argument.Code}, {o.WrittenProperty.ErrorType, o.WrittenProperty.Code}, {o.Reply.ErrorType, o.Reply.Code}} {
				if place.errorType != "Exception" || core.ExceptionCode(place.code) != core.RuntimeException {
					t.Fatalf("%s has outcomes this test does not know: %+v", e.Name, o)
				}
			}
			message := *e.Message
			registry := nestedOuterRegistry(t)
			wire, err := hex.DecodeString(e.Hex)
			must(t, err)
			value := func() any {
				v, err := data.NewParser(registry).Parse(wire)
				must(t, err)
				return v
			}
			// The check on send passes it.
			if err := data.ValidateQuantized(value()); err != nil {
				t.Fatalf("a sender checks it: %v", err)
			}

			valid, _ := fp8Records(data.TruFloat8E4M3)
			node, q := hostQuantizerWith(t, ServerConfig{}, registry, func(q *Quantizer) { q.Record.Init(valid) })
			ctx := timeout(t)
			c, err := Connect(ctx, node.tcp, Config{Registry: registry})
			must(t, err)
			defer c.Close()
			quantizer, err := c.Get(ctx, "sys/quantizer")
			must(t, err)

			// An argument: the function does not run.
			_, err = quantizer.Invoke(ctx, "take", value())
			quantizedRefusalOf(t, "the node took the argument", err, message)
			if q.takenCount() != 0 {
				t.Fatal("the function ran")
			}
			// A written property: the property keeps its value.
			if err := quantizer.Set(ctx, "anything", value()); err == nil {
				t.Fatal("the node wrote the property")
			} else {
				quantizedRefusalOf(t, "the node took the written property", err, message)
			}
			if q.Anything.Get() != nil {
				t.Fatal("the node wrote the property")
			}
			// A return value is sent unchecked, and the caller fails the reply.
			q.mu.Lock()
			q.give = value()
			q.mu.Unlock()
			_, err = quantizer.Invoke(ctx, "give")
			quantizedRefusalOf(t, "the caller took the result", err, message)

			rejectedOnReceipt(t, Config{Registry: registry}, &e)
		})
	}
	if !slices.Equal(containers, []string{"list", "map", "tuple", "record"}) {
		t.Fatalf("the nested entries are in %v", containers)
	}
}

// The records of quantizedFields that rule 0 refuses (an integer field sent as another type, out
// of range or Null) decode, and have the outcomes of quantizedRejects at every member boundary:
// the node refuses one sent unchecked as an argument with the rule's message, not a conversion
// error. Those it accepts travel as an argument and are taken.
func TestTheQuantizedFieldsOfTheFixtureAtEveryMemberBoundary(t *testing.T) {
	raw, err := os.ReadFile("../data/testdata/tensor-v1.json")
	must(t, err)
	var f struct {
		QuantizedFields []quantizedReject `json:"quantizedFields"`
	}
	must(t, json.Unmarshal(raw, &f))
	refused, accepted := 0, 0
	for _, e := range f.QuantizedFields {
		e := e
		t.Run(e.Name, func(t *testing.T) {
			if e.Message != nil {
				refused++
				rejectedAtEveryMemberBoundary(t, &e)
				return
			}
			accepted++
			valid, _ := fp8Records(data.TruFloat8E4M3)
			node, q := hostQuantizer(t, ServerConfig{}, func(q *Quantizer) { q.Record.Init(valid) })
			ctx := timeout(t)
			c, err := Connect(ctx, node.tcp, Config{})
			must(t, err)
			defer c.Close()
			quantizer, err := c.Get(ctx, "sys/quantizer")
			must(t, err)
			take, _ := quantizer.TypeDef().FindFunction("take")
			record := rejectedRecord(t, &e)
			_, err = c.sendCall(ctx, packet.InvokeFunction, []any{quantizer.InstanceID(), uint16(take.Index)}, []any{record}, CallOptions{}, false)
			must(t, err)
			if q.takenCount() != 1 {
				t.Fatal("the node did not take the record")
			}
		})
	}
	if refused != 23 || accepted != 6 {
		t.Fatalf("%d refused and %d accepted entries in quantizedFields", refused, accepted)
	}
}

// rejectedAtEveryMemberBoundary checks a record that breaks a rule, decoded from the entry's hex,
// at every member boundary: refused on send, refused by the node on receipt, refused as a return
// value, unchecked when nested, and refused where a caller and a proxy receive it.
func rejectedAtEveryMemberBoundary(t *testing.T, e *quantizedReject) {
	t.Helper()
	valid, _ := fp8Records(data.TruFloat8E4M3)
	message := *e.Message
	record := rejectedRecord(t, e)
	if err := record.Validate(); err == nil || err.Error() != message {
		t.Fatalf("Validate: %v", err)
	}
	node, q := hostQuantizer(t, ServerConfig{}, func(q *Quantizer) { q.Record.Init(valid) })
	ctx := timeout(t)
	c, err := Connect(ctx, node.tcp, Config{})
	must(t, err)
	defer c.Close()
	quantizer, err := c.Get(ctx, "sys/quantizer")
	must(t, err)
	function := func(name string) int {
		f, _ := quantizer.TypeDef().FindFunction(name)
		return f.Index
	}

	// On send, before anything is stored or sent: a property, an event, the arguments of
	// a call and a remote property.
	var refused *data.QuantizedTensorError
	if err := q.Record.TrySet(record); !errors.As(err, &refused) || err.Error() != message || q.Record.Get() != valid {
		t.Fatalf("a property took it: %v", err)
	}
	if err := q.Anything.TrySet(*record); !errors.As(err, &refused) || err.Error() != message || q.Anything.Get() != nil {
		t.Fatalf("a Dynamic property took it: %v", err)
	}
	if r := panicOf(func() { q.Record.Set(record) }); r == nil || r.(error).Error() != message {
		t.Fatalf("Set panicked with %v", r)
	}
	if r := panicOf(func() { q.Changed.Emit(record) }); r == nil || r.(error).Error() != message {
		t.Fatalf("Emit panicked with %v", r)
	}
	if _, err := quantizer.Invoke(ctx, "take", record); !errors.As(err, &refused) || err.Error() != message {
		t.Fatalf("the proxy sent the argument: %v", err)
	}
	_, err = c.Invoke(ctx, quantizer.InstanceID(), function("take"), record)
	quantizedRefusalOf(t, "the connection sent the argument", err, message)
	if errors.As(err, &refused) == false {
		t.Fatal("the refusal does not carry the QuantizedTensorError")
	}
	if err := quantizer.Set(ctx, "record", record); !errors.As(err, &refused) || err.Error() != message {
		t.Fatalf("the proxy wrote the property: %v", err)
	}

	// On receipt by the node: an argument and a written property, sent unchecked as by a
	// peer that does not check; the function does not run, the property keeps its value.
	_, err = c.sendCall(ctx, packet.InvokeFunction, []any{quantizer.InstanceID(), uint16(function("take"))}, []any{record}, CallOptions{}, false)
	quantizedRefusalOf(t, "the node took the argument", err, message)
	property, _ := quantizer.TypeDef().FindProperty("record")
	err = c.SetProperty(ctx, quantizer.InstanceID(), property.Index, rejectedRecord(t, e))
	quantizedRefusalOf(t, "the node took the written property", err, message)
	if q.takenCount() != 0 || q.Record.Get() != valid {
		t.Fatal("the node used the record")
	}

	// A return value: the node answers Execution RuntimeException.
	q.mu.Lock()
	q.give = rejectedRecord(t, e)
	q.mu.Unlock()
	_, err = quantizer.Invoke(ctx, "give")
	quantizedRefusalOf(t, "the node returned the record", err, message)

	// A record nested in another value is sent as it is, and refused where it is received
	// (docs/tensor-quantized.md, "A record inside another value"): by the node as an argument and
	// as a written property, by the caller as a result, which the node sends unchecked.
	_, err = quantizer.Invoke(ctx, "nest", []any{rejectedRecord(t, e)})
	quantizedRefusalOf(t, "the node took a nested argument", err, message)
	anything, _ := quantizer.TypeDef().FindProperty("anything")
	err = c.SetProperty(ctx, quantizer.InstanceID(), anything.Index, []any{rejectedRecord(t, e)})
	quantizedRefusalOf(t, "the node took a nested written property", err, message)
	if q.Anything.Get() != nil {
		t.Fatal("the node wrote the nested record")
	}
	q.mu.Lock()
	q.give = []any{rejectedRecord(t, e)}
	q.mu.Unlock()
	_, err = quantizer.Invoke(ctx, "give")
	quantizedRefusalOf(t, "the caller took a nested result", err, message)

	rejectedOnReceipt(t, Config{}, e)
}

// scriptedQuantizer is a proxy, over a scripted peer, of a resource whose property 0 `record` is a
// nullable QuantizedTensor holding valid, attached at revision 10, with an event 0 `changed`.
func scriptedQuantizer(t *testing.T, valid *data.QuantizedTensor) (*scriptedPeer, *RemoteResource) {
	return scriptedQuantizerWith(t, Config{}, valid)
}

func scriptedQuantizerWith(t *testing.T, cfg Config, valid *data.QuantizedTensor) (*scriptedPeer, *RemoteResource) {
	t.Helper()
	c := NewConnection(cfg)
	peer := &scriptedPeer{t: t, c: c}
	c.Assign(peer)
	t.Cleanup(func() { c.NetworkClose(peer) })
	td := quantizerTypeDef()
	cursor, err := resource.CursorFromWire(scriptedGeneration, uint64(10))
	must(t, err)
	r := newRemoteResource(c, scriptedID, td, 99, cursor, "sys/scripted", 0)
	r.setSnapshot(0, 10, time.Time{}, valid)
	c.mu.Lock()
	c.attached[scriptedID] = r
	c.mu.Unlock()
	return peer, r
}

func quantizerTypeDef() *resource.TypeDef {
	return resource.NewTypeDef(&data.TypeDefInfo{ID: 99, Kind: data.KindResource, Name: "Scripted",
		Properties: []data.PropertyDefInfo{
			{MemberDefInfo: data.MemberDefInfo{Index: 0, Name: "record"}, ValueType: data.T.Nullable(data.T.QuantizedTensor)},
		},
		Events: []data.EventDefInfo{
			{MemberDefInfo: data.MemberDefInfo{Index: 0, Name: "changed"}, ArgumentType: data.T.Nullable(data.T.QuantizedTensor)},
		},
	})
}

// rejectedOnReceipt checks the outcomes of a record that breaks a rule where a caller and a proxy
// receive it: a reply fails its call here, an attach reply fails the attach, a notification is
// dropped without asking for anything again.
func rejectedOnReceipt(t *testing.T, cfg Config, e *quantizedReject) {
	t.Helper()
	message := *e.Message
	value, err := hex.DecodeString(e.Hex)
	must(t, err)
	valid, _ := fp8Records(data.TruFloat8E5M2)

	// A Completed reply that ends a call.
	peer, _ := scriptedQuantizerWith(t, cfg, valid)
	call := async(func() (any, error) { return peer.c.Invoke(context.Background(), scriptedID, 0) })
	id, _ := peer.next(packet.InvokeFunction)
	peer.feed(packet.ComposeReply(packet.ReplyCompleted, id, value))
	_, err = call.wait(t)
	quantizedRefusalOf(t, "the reply", err, message)
	var refused *data.QuantizedTensorError
	if !errors.As(err, &refused) || !peer.quiet() {
		t.Fatal("the refusal of a reply does not carry the QuantizedTensorError, or something was sent")
	}

	// A property in an attach reply: the attach fails, and nothing is attached or sent.
	c := NewConnection(cfg)
	attachPeer := &scriptedPeer{t: t, c: c}
	c.Assign(attachPeer)
	t.Cleanup(func() { c.NetworkClose(attachPeer) })
	c.mu.Lock()
	c.typedefs[99] = quantizerTypeDef()
	c.mu.Unlock()
	attach := async(func() (*RemoteResource, error) { return c.Attach(context.Background(), 8) })
	id, _ = attachPeer.next(packet.AttachResource)
	snapshot := append(append(data.MustCompose(uint64(10)), data.MustCompose(time.Now().UTC())...), value...)
	attachPeer.reply(id, uint64(99), scriptedGeneration, uint64(10), "sys/rejected", uint8(0), snapshot)
	r, err := attach.wait(t)
	quantizedRefusalOf(t, "the attach reply", err, message)
	c.mu.Lock()
	attached, needed := c.attached[8], c.needed[8]
	c.mu.Unlock()
	if r != nil || attached != nil || needed != nil || !attachPeer.quiet() {
		t.Fatal("a resource whose attach failed is attached, or something was sent")
	}

	// A PropertyModified: dropped, the property keeps its value and nothing is asked again.
	peer, proxy := scriptedQuantizerWith(t, cfg, valid)
	peer.feed(rawNotification(packet.PropertyModified, append(scriptedItems(11, 0), value)...))
	if peer.isClosed() || !peer.quiet() || proxy.Value("record") != any(valid) || proxy.Age("record") != 10 {
		t.Fatalf("the notification was applied: %v at %d", proxy.Value("record"), proxy.Age("record"))
	}
	proxy.mu.Lock()
	marked := len(proxy.unsynchronized)
	proxy.mu.Unlock()
	if marked != 0 {
		t.Fatal("a dropped record marked the property")
	}
	// An event: dropped.
	events := make(chan any, 2)
	listener := func(v any) { events <- v }
	proxy.mu.Lock()
	proxy.eventListeners[0] = append(proxy.eventListeners[0], &listener)
	proxy.mu.Unlock()
	peer.feed(rawNotification(packet.EventOccurred, append(scriptedItems(12, 0), value)...))
	// The connection goes on: a valid record in the next of each.
	changed, _ := fp8Records(data.TruFloat8E4M3)
	peer.notify(packet.EventOccurred, scriptedID, scriptedGeneration, uint64(13), time.Now().UTC(), uint16(0), changed)
	select {
	case v := <-events:
		sameRecord(t, "the event after a dropped one", v, changed)
	case <-time.After(5 * time.Second):
		t.Fatal("the event after a dropped one did not arrive")
	}
	if len(events) != 0 || peer.isClosed() || !peer.quiet() {
		t.Fatal("a dropped event reached a listener")
	}
	peer.modified(14, 0, changed)
	sameRecord(t, "the property after a dropped record", proxy.Value("record"), changed)
}

// nextNotification waits for the next packet the connection sent, which must be notification
// action, and returns its values.
func (s *scriptedPeer) nextNotification(action uint8) []any {
	s.t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		s.mu.Lock()
		if s.seen < len(s.sent) {
			p := s.sent[s.seen]
			s.seen++
			s.mu.Unlock()
			if p.Method != packet.MethodNotification || p.Action != action {
				s.t.Fatalf("the connection sent method %d action 0x%02X, want notification 0x%02X", p.Method, p.Action, action)
			}
			value, err := s.c.Decode(p.Tdu)
			must(s.t, err)
			values, isList := value.([]any)
			if !isList {
				values = []any{value}
			}
			return values
		}
		s.mu.Unlock()
		if time.Now().After(deadline) {
			s.t.Fatalf("the connection did not send notification 0x%02X", action)
		}
		time.Sleep(time.Millisecond)
	}
}

// leasedValuesRecord is a per-tensor record whose Values is a lease of the given head.
func leasedValuesRecord(t *testing.T, leaseID uint32, element data.TruIdentifier, shape ...int) *data.LeasedRecord {
	t.Helper()
	head, err := data.NewTensorHead(element, shape...)
	must(t, err)
	ref, err := data.NewLeaseRef(leaseID, head)
	must(t, err)
	builtIn, _ := data.WellKnownByID(data.QuantizedTensorTypeDefID)
	return &data.LeasedRecord{Definition: builtIn.Definition, Values: []any{
		nil, uint8(0), data.MustTensor([]int{}, []float32{0.5}), ref, uint32(0), nil}}
}

// peerLeaseID is the first lease id of c's peer.
func peerLeaseID(c *Connection) uint32 { return 2 - c.peerLeaseParity() }

// peerLeasedReply is the value of a Leased reply of c's peer whose record breaks rule 1: its
// Values is a lease of Tensor<Float32>[4096,4096], 64 MiB.
func peerLeasedReply(t *testing.T, c *Connection) []byte {
	t.Helper()
	value, _, err := c.Composer().ComposeLeasedReply(leasedValuesRecord(t, peerLeaseID(c), data.TruFloat32, 4096, 4096), c.peerLeaseParity())
	must(t, err)
	return value
}

// A record with heads is checked from their descriptors, before any element is read: by the node
// in its step 3, which reads nothing of a record that fails, and by a caller in its step 4, after
// the heads against the declaration and before MaximumResultLoad, which releases the result's
// leases. Under the handle API the same check runs before the handles are handed over.
func TestAQuantizedTensorWithHeadsIsCheckedFromTheirDescriptors(t *testing.T) {
	const message = "QuantizedTensor `Values` must be a tensor of a quantized element type, not Float32."

	// The node: Values above the client's inline limit is leased, and refused unread.
	node, q := hostQuantizer(t, ServerConfig{}, nil)
	ctx := timeout(t)
	c, err := Connect(ctx, node.tcp, Config{})
	must(t, err)
	defer c.Close()
	quantizer, err := c.Get(ctx, "sys/quantizer")
	must(t, err)
	take, _ := quantizer.TypeDef().FindFunction("take")
	c.SetInlineTensorLimit(64)
	ids := allocated(c)
	reads := serveCounting(c)
	values := make([]float32, 256)
	broken := &data.QuantizedTensor{Scale: data.MustTensor([]int{}, []float32{1}), Values: data.MustTensor([]int{256}, values)}
	_, err = c.sendCall(ctx, packet.InvokeFunction, []any{quantizer.InstanceID(), uint16(take.Index)}, []any{broken}, CallOptions{}, false)
	quantizedRefusalOf(t, "a leased argument", err, message)
	if got := ids(); len(got) != 1 || reads.count.Load() != 0 || q.takenCount() != 0 {
		t.Fatalf("leased %v, the node read %d regions and ran %d calls", got, reads.count.Load(), q.takenCount())
	}
	// The same record is refused by the client itself, before it leases anything.
	_, err = c.Invoke(ctx, quantizer.InstanceID(), take.Index, broken)
	quantizedRefusalOf(t, "a leased argument sent by a client that checks", err, message)
	if got := ids(); len(got) != 1 {
		t.Fatalf("leased %v", got)
	}
	noLeasesLeft(t, c, node.server.Connections()[0])

	// The caller: a Leased reply whose record breaks a rule fails the call and releases its lease.
	for _, handles := range []bool{false, true} {
		// A result far above MaximumResultLoad: the record's rule is checked first.
		peer, _ := scriptedQuantizerWith(t, Config{LeaseConfig: LeaseConfig{MaximumResultLoad: 1024}}, nil)
		call := async(func() (any, error) {
			return peer.c.InvokeWith(context.Background(), scriptedID, 0, []any{}, CallOptions{Leased: handles,
				ReturnType: data.T.QuantizedTensor, FunctionName: "give"})
		})
		id, _ := peer.next(packet.InvokeFunction)
		peer.feed(packet.ComposeReply(packet.ReplyLeased, id, peerLeasedReply(t, peer.c)))
		_, err = call.wait(t)
		quantizedRefusalOf(t, "a leased reply", err, message)
		ended := peer.nextNotification(packet.LeaseEnded)
		if len(ended) == 0 || !reflect.DeepEqual(fmt.Sprint(ended[0]), fmt.Sprint([]uint32{peerLeaseID(peer.c)})) {
			t.Fatalf("handle API %v: the lease was ended with %v", handles, ended)
		}
		if peer.c.leases.heldCount() != 0 || !peer.quiet() {
			t.Fatalf("handle API %v: a handle is held, or something more was sent", handles)
		}
	}

	// No field of the record declares a tensor: Scale is Dynamic, so a Scale head of Int8 is
	// refused by rule 3 of the record, from the head's descriptor and before any read.
	peer, _ := scriptedQuantizer(t, nil)
	call := async(func() (any, error) {
		return peer.c.InvokeWith(context.Background(), scriptedID, 0, []any{}, CallOptions{
			ReturnType: data.T.QuantizedTensor, FunctionName: "give"})
	})
	id, _ := peer.next(packet.InvokeFunction)
	record := leasedValuesRecord(t, peerLeaseID(peer.c), data.TruInt8, 64, 64)
	record.Values[2], record.Values[3] = record.Values[3], data.MustTensor([]int{2}, []int8{1, 2})
	value, _, err := peer.c.Composer().ComposeLeasedReply(record, peer.c.peerLeaseParity())
	must(t, err)
	peer.feed(packet.ComposeReply(packet.ReplyLeased, id, value))
	_, err = call.wait(t)
	quantizedRefusalOf(t, "a Scale head of Int8", err,
		"QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64, not Tensor<Int8>[64,64].")
	if peer.c.leases.heldCount() != 0 {
		t.Fatal("a handle of the refused record is held")
	}
}

// quantizedProbe is the resource of the K replays: id 7, function 0, which returns what the test
// put in give and counts what it is given.
type quantizedProbe struct {
	resource.Base
	mu    sync.Mutex
	give  *data.QuantizedTensor
	given []*data.QuantizedTensor
}

func (p *quantizedProbe) Exchange(x *data.QuantizedTensor) *data.QuantizedTensor {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.given = append(p.given, x)
	return p.give
}

// quantizedProbeConnection is a node over a raw peer, which did not open the connection, hosting
// the probe at id 7.
func quantizedProbeConnection(t *testing.T, cfg Config) (*rawPeer, *quantizedProbe) {
	t.Helper()
	ctx := context.Background()
	w := resource.NewWarehouse(nil)
	w.RegisterPermissions(security.AllowAll{})
	must(t, w.Put(ctx, "sys", resource.NewMemoryStore()))
	for i := 2; i < 7; i++ {
		must(t, w.Put(ctx, fmt.Sprintf("sys/filler%d", i), &leaseFiller{}))
	}
	probe := &quantizedProbe{}
	must(t, w.Put(ctx, "sys/probe", probe))
	must(t, w.Open(ctx))
	if instance := resource.InstanceOf(probe); instance.ID != 7 || len(instance.Type.Functions) != 1 {
		t.Fatalf("the probe is %d with %v", instance.ID, instance.Type.Functions)
	}
	cfg.Warehouse = w
	c := NewConnection(cfg)
	peer := &rawPeer{t: t, c: c}
	c.direction = dirResponder
	c.Assign(peer)
	t.Cleanup(func() { c.NetworkClose(peer) })
	return peer, probe
}

// The QuantizedTensor entries of leasedCalls and leasedReplies (docs/tensor-quantized.md,
// "Heads and leases"), against live connections without a TypeRegistry: a caller writes the
// call's packet, a node the reply's, byte for byte; the node takes the call's packet, checks it
// and starts loading its heads, and a caller takes the reply's under the handle API.
func TestTheQuantizedLeaseEntriesOfTheFixtureAgainstALiveConnection(t *testing.T) {
	raw, err := os.ReadFile("../data/testdata/tensor-v1.json")
	must(t, err)
	var f struct {
		LeasedCalls []struct {
			Name   string `json:"name"`
			Packet string `json:"packet"`
		} `json:"leasedCalls"`
		LeasedReplies []struct {
			Name   string `json:"name"`
			Packet string `json:"packet"`
		} `json:"leasedReplies"`
	}
	must(t, json.Unmarshal(raw, &f))
	calls, replies := map[string]string{}, map[string]string{}
	for _, e := range f.LeasedCalls {
		calls[e.Name] = e.Packet
	}
	for _, e := range f.LeasedReplies {
		replies[e.Name] = e.Packet
	}
	values := make([]int8, 4096*4096)
	records := map[string]*data.QuantizedTensor{
		"quantized-values-leased": {Scale: data.MustTensor([]int{}, []float32{0.25}),
			Values: data.MustTensor([]int{4096, 4096}, values)},
		"quantized-scale-and-values-leased": {Blocks: data.QuantizedBlocked(2, 1, 32),
			Scale: data.MustTensor([]int{4096, 128}, make([]float32, 4096*128)), Values: data.MustTensor([]int{4096, 4096}, values)},
	}
	heads := map[string][]string{
		"quantized-values-leased":           {"", "Tensor<Int8>[4096,4096]"},
		"quantized-scale-and-values-leased": {"Tensor<Float32>[4096,128]", "Tensor<Int8>[4096,4096]"},
	}
	for name, record := range records {
		t.Run(name, func(t *testing.T) {
			if calls[name] == "" || replies[name] == "" {
				t.Fatalf("the fixture has no %s in both sections", name)
			}
			must(t, record.Validate())

			// The caller's packet: it opened the connection, its call is callback 5, and the
			// tensors above 4 bytes are leased.
			c := NewConnection(Config{InlineTensorLimit: 4})
			peer := &rawPeer{t: t, c: c}
			c.direction = dirInitiator
			c.Assign(peer)
			t.Cleanup(func() { c.NetworkClose(peer) })
			c.mu.Lock()
			c.callbackCounter = 4
			c.mu.Unlock()
			call := async(func() (any, error) { return c.Invoke(untimed(t), 7, 0, record) })
			if got := hex.EncodeToString(peer.next()); got != calls[name] {
				t.Fatalf("the caller sent\n%s, want\n%s", got, calls[name])
			}
			// The reply's packet, taken under the handle API by a caller that waits for it.
			c.NetworkClose(peer)
			call.wait(t)
			c = NewConnection(Config{})
			peer = &rawPeer{t: t, c: c}
			c.direction = dirInitiator
			c.Assign(peer)
			c.mu.Lock()
			c.callbackCounter = 4
			c.mu.Unlock()
			call = async(func() (any, error) { return c.InvokeLeased(timeout(t), 7, 0) })
			peer.next()
			peer.feed(scriptPacket(t, replies[name]))
			v, err := call.wait(t)
			must(t, err)
			leased, ok := v.(*data.LeasedRecord)
			if !ok || leased.Definition.ID != data.QuantizedTensorTypeDefID || data.ValidateQuantized(leased) != nil {
				t.Fatalf("the handle API answered %#v", v)
			}
			for i, field := range []int{2, 3} {
				handle, isHandle := leased.Values[field].(AnyTensorLease)
				if want := heads[name][i]; (want == "") == isHandle || (isHandle && handle.Head().String() != want) {
					t.Fatalf("field %d is %#v", field, leased.Values[field])
				}
				if isHandle {
					handle.Release()
				}
			}
			c.NetworkClose(peer)

			// The node's packet: the call of a peer that opened the connection, answered with the
			// record and its tensors above 4 bytes leased.
			node, probe := quantizedProbeConnection(t, Config{InlineTensorLimit: 4})
			probe.give = record
			request, _, err := (&data.Composer{}).ComposeCallRequest([]any{uint8(7), uint8(0)}, []any{nil}, 0)
			must(t, err)
			message, err := packet.ComposeRequest(packet.InvokeFunction, 5, request)
			must(t, err)
			node.feed(message)
			if got := hex.EncodeToString(node.next()); got != replies[name] {
				t.Fatalf("the node answered\n%s, want\n%s", got, replies[name])
			}

			// The call's packet, taken by a node: its heads checked and the record's rules, then
			// its leases read before the function runs.
			node, probe = quantizedProbeConnection(t, Config{})
			node.feed(scriptPacket(t, calls[name]))
			sent := readSent(t, node.next())
			if sent.Method != packet.MethodRequest || sent.Action != packet.GetLeaseRegion {
				t.Fatalf("the node sent method %d action 0x%02X, not a lease read", sent.Method, sent.Action)
			}
			if probe.callCount() != 0 {
				t.Fatal("the function ran before its leases were read")
			}
		})
	}
}

func (p *quantizedProbe) callCount() int { p.mu.Lock(); defer p.mu.Unlock(); return len(p.given) }
