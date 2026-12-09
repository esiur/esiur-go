package ep

import (
	"encoding/hex"
	"fmt"
	"reflect"
	"sync/atomic"
	"testing"

	"github.com/esiur/esiur-go/data"
)

// The live exchange of docs/tensor-quantized.md ("Conformance") with a real esiur-ts peer, in both
// directions (see interop_test.go for when these tests run): the first exchanges in which a Go
// peer with no TypeRegistry decodes a record the other side defines. tools/ts-test-server.mjs
// hosts sys/quant; tools/ts-test-client.mjs, with {quantized}, uses the sys/quantizer of a Go node.

func TestAGoClientWithoutARegistryExchangesQuantizedTensorsWithAnEsiurTsNode(t *testing.T) {
	server := startTsServerWith(t, map[string]any{"inlineTensorLimit": 1024})
	ctx := timeout(t)
	c, err := Connect(ctx, fmt.Sprintf("ws://127.0.0.1:%d", server.Port), Config{})
	must(t, err)
	defer c.Close()
	if c.registry != nil {
		t.Fatal("the client has a TypeRegistry")
	}
	quant, err := c.Get(ctx, "sys/quant")
	must(t, err)

	// The declarations name the built-in definition.
	record, _ := quant.TypeDef().FindProperty("record")
	if record == nil || !reflect.DeepEqual(record.ValueType, data.T.Nullable(data.T.QuantizedTensor)) {
		t.Fatalf("record is declared %v", record)
	}
	requantizeDef, _ := quant.TypeDef().FindFunction("requantize")
	if requantizeDef == nil || !reflect.DeepEqual(requantizeDef.ReturnType, data.T.QuantizedTensor) ||
		!reflect.DeepEqual(requantizeDef.Arguments[0].ValueType, data.T.QuantizedTensor) {
		t.Fatalf("requantize is declared %v", requantizeDef)
	}

	// An FP8 tensor property and a QuantizedTensor property of the esiur-ts node.
	weights, ok := data.TensorData[data.Float8E4M3](quant.Value("weights"))
	if !ok || !reflect.DeepEqual(weights, []data.Float8E4M3{0x38, 0xC0, 0x30, 0x7E}) {
		t.Fatalf("weights %#v", quant.Value("weights"))
	}
	stored, _ := fp8Records(data.TruFloat8E5M2)
	sameRecord(t, "the record property", quant.Value("record"), stored)

	// FP8 bit patterns, NaN and -0 among them, there and back.
	for _, element := range []data.TruIdentifier{data.TruFloat8E4M3, data.TruFloat8E5M2} {
		given, negated := fp8Records(element)
		v, err := quant.Invoke(ctx, "requantize", given)
		must(t, err)
		sameRecord(t, "requantize of "+element.String(), v, negated)
	}

	// Per-channel Int8 values above the inline limit of both sides: a head the esiur-ts node loads
	// as a field of an argument, and one this client loads as a field of the result.
	c.SetInlineTensorLimit(1024)
	ids := allocated(c)
	reads := serveCounting(c)
	large := perChannelInt8(64, 64)
	v, err := quant.Invoke(ctx, "requantize", large)
	must(t, err)
	sameRecord(t, "requantize of per-channel Int8", v, requantize(large))
	if got := ids(); len(got) != 1 || reads.count.Load() == 0 {
		t.Fatalf("leased %v and served %d reads", got, reads.count.Load())
	}

	// The handle API, and QuantizedTensorFromLeased.
	v, err = quant.InvokeLeased(ctx, "requantize", large)
	must(t, err)
	leased, ok := v.(*data.LeasedRecord)
	if !ok || leased.Definition.ID != data.QuantizedTensorTypeDefID {
		t.Fatalf("the handle API answered %#v", v)
	}
	handle, ok := leased.Values[4].(*TensorLease[int8])
	if !ok || handle.Head().String() != "Tensor<Int8>[64,64]" || handle.LeaseID()&1 != 1 {
		t.Fatalf("Values is %#v", leased.Values[4])
	}
	loaded, err := data.QuantizedTensorFromLeased(ctx, leased)
	must(t, err)
	sameRecord(t, "the record from its leases", loaded, requantize(large))
	handle.Release()

	// A property written by this client.
	written, _ := fp8Records(data.TruFloat8E4M3)
	must(t, quant.Set(ctx, "record", written))
	c.SetInlineTensorLimit(0)
	other, err := Connect(ctx, fmt.Sprintf("ws://127.0.0.1:%d", server.Port), Config{})
	must(t, err)
	defer other.Close()
	again, err := other.Get(ctx, "sys/quant")
	must(t, err)
	sameRecord(t, "the written property, read by another client", again.Value("record"), written)

	// A record that breaks a rule is refused by this client before anything is sent.
	broken := &data.QuantizedTensor{Scale: written.Scale, Values: data.MustTensor([]int{1}, []float32{1})}
	_, err = c.Invoke(ctx, quant.InstanceID(), requantizeDef.Index, broken)
	quantizedRefusalOf(t, "a record that breaks a rule", err, "QuantizedTensor `Values` must be a tensor of a quantized element type, not Float32.")
	noLeasesLeft(t, c)
}

// recordReport is how tools/ts-test-client.mjs reports a QuantizedTensor: its integer fields, and
// each tensor as its descriptor and the hexadecimal of its little-endian elements.
func recordReport(q *data.QuantizedTensor) map[string]any {
	tensor := func(t data.AnyTensor) any {
		if data.AsTensor(t) == nil {
			return nil
		}
		return map[string]any{"type": t.String(), "hex": hex.EncodeToString(t.Bytes())}
	}
	var axisValue any
	if q.Axis != nil {
		axisValue = float64(*q.Axis)
	}
	var scale data.AnyTensor
	if q.Scale != nil {
		scale = q.Scale
	}
	return map[string]any{"Axis": axisValue, "BlockSize": float64(q.BlockSize), "Packing": float64(q.Packing),
		"Scale": tensor(scale), "Values": tensor(q.Values), "Width": float64(q.Width), "ZeroPoint": tensor(q.ZeroPoint)}
}

func TestAnEsiurTsClientExchangesQuantizedTensorsWithAGoNode(t *testing.T) {
	tsRoot(t)
	stored, _ := fp8Records(data.TruFloat8E5M2)
	node, q := hostQuantizer(t, ServerConfig{InlineTensorLimit: 1024}, func(q *Quantizer) { q.Record.Init(stored) })
	client := runTsClient(t, portOf(node.ws), map[string]any{"quantized": true})
	if report := client.next(t); report["phase"] != "connected" {
		t.Fatalf("the client reported %v", report)
	}
	// The reads of leases this node sends: the Int8 values of the client's calls arrive as heads
	// above the inline limit of both sides, in the argument position.
	connections := node.server.Connections()
	if len(connections) != 1 {
		t.Fatalf("%d connections", len(connections))
	}
	var reads atomic.Int64
	hooks(connections[0], func(l *leaseTables) { l.issued = func(int) { reads.Add(1) } })
	fmt.Fprintln(client.stdin, "go")
	report := client.next(t)
	if report["phase"] != "quantized" {
		t.Fatalf("the client reported %v", report)
	}
	check := func(key string, want any) {
		t.Helper()
		if !reflect.DeepEqual(report[key], want) {
			t.Errorf("%s = %#v, want %#v", key, report[key], want)
		}
	}
	check("error", nil)
	check("declared", "Esiur.QuantizedTensor?")
	check("weights", map[string]any{"type": "Tensor<Float8E4M3>[2,2]", "hex": "38c0307e"})
	check("record", recordReport(stored))
	_, e4m3 := fp8Records(data.TruFloat8E4M3)
	check("e4m3", recordReport(e4m3))
	_, e5m2 := fp8Records(data.TruFloat8E5M2)
	check("e5m2", recordReport(e5m2))
	check("int8", recordReport(requantize(perChannelInt8(64, 64))))
	check("int8Leased", true)
	// Both calls with the Int8 values leased their argument, and the node read each lease.
	if n := reads.Load(); n < 2 {
		t.Errorf("the node read %d leases of arguments; want one for each of the two Int8 calls", n)
	}
	check("refused", "QuantizedTensor `Values` must be a tensor of a quantized element type, not Float32.")
	written, _ := fp8Records(data.TruFloat8E4M3)
	sameRecord(t, "the property the client wrote", q.Record.Get(), written)
	fmt.Fprintln(client.stdin, "go")
}
