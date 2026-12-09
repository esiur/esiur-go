package ep

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
)

// Model has the tensor members of the esiur-ts test server's Model (and esiur-python's): one
// tensor replaced whole and changed in part, one with a free size, a float list, and tensors as
// argument, result and event.
type Model struct {
	resource.Base
	Weights resource.Property[*data.Tensor[float32]] `tensor:"[2,3]"`
	Batch   resource.Property[*data.Tensor[float32]] `tensor:"[*,4]"`
	Label   resource.Property[string]
	Levels  resource.Property[[]float32]
	Any     resource.Property[data.AnyTensor]
	Plain   resource.Property[*data.Tensor[uint8]]
	Sample  resource.Event[*data.Tensor[int16]] `tensor:"[*]"`
}

var initialWeights = []float32{0.5, 0.25, 1, 2, 3, 4}

func newModel() *Model {
	m := &Model{}
	m.Weights.Init(data.MustTensor([]int{2, 3}, append([]float32{}, initialWeights...)))
	m.Label.Init("model")
	m.Levels.Init([]float32{1.5, 2.5})
	return m
}

func (*Model) FunctionNames() map[string]string {
	return map[string]string{"FillRow": "fill_row"}
}

func (*Model) FunctionTypes() map[string]resource.Signature {
	batch := data.T.Tensor(data.T.F32, data.Free, 4)
	return map[string]resource.Signature{
		"Scale": {Returns: batch, Arguments: []data.Tru{batch}},
		"Wrong": {Returns: batch},
	}
}

// FillRow changes one row in place and publishes only that row.
func (m *Model) FillRow(row int32, value float32) error {
	weights := m.Weights.Get()
	if row < 0 || int(row) >= weights.Shape[0] {
		return fmt.Errorf("there is no row %d", row)
	}
	for column := 0; column < 3; column++ {
		weights.Data[int(row)*3+column] = value
	}
	return m.Instance().ModifiedRegion("weights", []int{int(row), 0}, []int{1, 3})
}

func (m *Model) Reset() {
	m.Weights.Set(data.MustTensor([]int{2, 3}, append([]float32{}, initialWeights...)))
}

func (m *Model) Scale(input *data.Tensor[float32]) *data.Tensor[float32] {
	out := input.Copy()
	for i := range out.Data {
		out.Data[i] *= 2
	}
	return out
}

// Wrong returns a tensor its declaration does not accept.
func (m *Model) Wrong() *data.Tensor[float32] {
	return data.MustTensor([]int{2, 3}, make([]float32, 6))
}

// Negate flips the sign bit of each BFloat16 element and leaves the other bits as they came.
func (m *Model) Negate(input *data.Tensor[data.BFloat16]) *data.Tensor[data.BFloat16] {
	out := input.Copy()
	for i := range out.Data {
		out.Data[i] ^= 0x8000
	}
	return out
}

// bfloat16Bits and negatedBits are what Negate is given and gives back: 1, a NaN with a payload,
// infinity, -0 and the smallest subnormal, the bits of each unchanged but the sign.
var (
	bfloat16Bits = []data.BFloat16{0x3F80, 0x7FC5, 0x7F80, 0x8000, 0x0001}
	negatedBits  = []data.BFloat16{0xBF80, 0xFFC5, 0xFF80, 0x0000, 0x8001}
)

func (m *Model) FireSample(count int32) {
	values := make([]int16, count)
	for i := range values {
		values[i] = int16(i)
	}
	m.Sample.Emit(data.MustTensor([]int{int(count)}, values))
}

func hostModel(t *testing.T) (*hostedNode, *Model) {
	t.Helper()
	node := host(t, ServerConfig{})
	model := newModel()
	must(t, node.warehouse.Put(context.Background(), "sys/model", model))
	return node, model
}

func floats(t *testing.T, value any) []float32 {
	t.Helper()
	values, ok := data.TensorData[float32](value)
	if !ok {
		t.Fatalf("%#v is not a tensor of float32", value)
	}
	return values
}

// weightsOf reads the proxy's copy while no update is applied to it.
func weightsOf(t *testing.T, r *RemoteResource) []float32 {
	t.Helper()
	var out []float32
	must(t, r.View("weights", func(value any) {
		if elements, ok := data.TensorData[float32](value); ok {
			out = append([]float32{}, elements...)
		}
	}))
	return out
}

func weightsBecome(t *testing.T, r *RemoteResource, want ...float32) {
	t.Helper()
	eventually(t, func() bool { return reflect.DeepEqual(weightsOf(t, r), want) })
}

// fixtureShape is a shape as the shared vectors write it: a ragged dimension is "~".
type fixtureShape []int

func (s *fixtureShape) UnmarshalJSON(b []byte) error {
	var raw []any
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	*s = make(fixtureShape, len(raw))
	for i, size := range raw {
		switch v := size.(type) {
		case float64:
			(*s)[i] = int(v)
		case string:
			(*s)[i] = data.RaggedDim
		default:
			(*s)[i] = -1
		}
	}
	return nil
}

func TestTensorNotificationsMatchTheSharedVectors(t *testing.T) {
	raw, err := os.ReadFile("../data/testdata/tensor-v1.json")
	must(t, err)
	var fixture struct {
		Notifications []struct {
			Name       string       `json:"name"`
			Action     uint8        `json:"action"`
			ResourceID uint32       `json:"resourceId"`
			Generation string       `json:"generation"`
			Revision   string       `json:"revision"`
			RecordedAt string       `json:"recordedAt"`
			Index      int          `json:"index"`
			Base       *string      `json:"base"`
			Offset     []int        `json:"offset"`
			Dtype      string       `json:"dtype"`
			Shape      fixtureShape `json:"shape"`
			Offsets    [][]uint32   `json:"offsets"`
			Data       string       `json:"data"`
			Packet     string       `json:"packet"`
		} `json:"notifications"`
	}
	must(t, json.Unmarshal(raw, &fixture))
	if len(fixture.Notifications) != 39 {
		t.Fatalf("%d notifications", len(fixture.Notifications))
	}
	// The dtype names the FP8 variant (docs/tensor-quantized.md, "JSON"), which
	// ParseTensorType does not fold to the element name.
	dtypes := map[string]string{"float8_e4m3fn": "Float8E4M3", "float8_e5m2": "Float8E5M2"}
	for _, e := range fixture.Notifications {
		t.Run(e.Name, func(t *testing.T) {
			name := e.Dtype
			if element, ok := dtypes[name]; ok {
				name = element
			}
			element, err := data.ParseTensorType(name)
			must(t, err)

			elements, _ := hex.DecodeString(e.Data)
			// A whole ragged value has offsets (docs/tensor-ragged.md, "Notifications and delivery").
			var value any
			if e.Offsets != nil {
				value, err = data.RaggedFromBytes(data.TruPrimitive{Kind: element.Element}, e.Shape, e.Offsets, elements)
			} else {
				value, err = data.TensorFromBytes(data.TruPrimitive{Kind: element.Element}, e.Shape, elements)
			}
			must(t, err)
			tensor := data.AsTensor(value)
			generation, _ := hex.DecodeString(e.Generation)
			var revision uint64
			fmt.Sscan(e.Revision, &revision)
			cursor, err := resource.CursorFromWire(generation, revision)
			must(t, err)
			at, err := time.Parse(time.RFC3339Nano, e.RecordedAt)
			must(t, err)
			carried := []any{value}
			var base uint64
			if e.Action == packet.PropertyRegionModified {
				fmt.Sscan(*e.Base, &base)
				carried = regionValues(base, data.TensorRegion{Offset: e.Offset, Value: tensor})
			}
			body, err := data.Compose(notificationValues(e.ResourceID, cursor, at, e.Index, carried...))
			must(t, err)
			message, err := packet.ComposeNotification(e.Action, body)
			must(t, err)
			wire, _ := hex.DecodeString(e.Packet)
			if !bytes.Equal(message, wire) {
				t.Fatalf("composed %x\n    want %x", message, wire)
			}

			back, err := data.Parse(body)
			must(t, err)
			values := back.([]any)
			id, _ := asInt(values[0])
			index, _ := asInt(values[4])
			read, err := resource.CursorFromWire(values[1], values[2])
			if uint32(id) != e.ResourceID || int(index) != e.Index || err != nil || read != cursor || !values[3].(time.Time).Equal(at) {
				t.Fatalf("read back %v", values[:5])
			}
			if e.Action == packet.PropertyRegionModified {
				readBase, _ := asInt(values[5])
				offset, ok := regionOffset(values[6])
				if uint64(readBase) != base || !ok || !reflect.DeepEqual(offset, append([]int{}, e.Offset...)) {
					t.Fatalf("region read back as %v %v", values[5], values[6])
				}
			}
			if tensor == nil {
				received := data.AsRagged(values[len(values)-1])
				again, _ := data.Compose(received)
				composed, _ := data.Compose(value)
				if received == nil || !bytes.Equal(again, composed) {
					t.Fatalf("ragged value read back as %v", values[len(values)-1])
				}
				return
			}
			if received := data.AsTensor(values[len(values)-1]); !data.TensorsEqual(received, tensor) {
				t.Fatalf("tensor read back as %v", received)
			}
		})
	}
}

func TestTensorPropertiesBetweenGoPeers(t *testing.T) {
	node, model := hostModel(t)
	ctx := timeout(t)
	c, err := Connect(ctx, node.ws, Config{})
	must(t, err)
	defer c.Close()
	remote, err := c.Get(ctx, "sys/model")
	must(t, err)

	declared := map[string]string{}
	for _, p := range remote.TypeDef().Properties {
		declared[p.Name] = p.ValueType.String()
	}
	want := map[string]string{"weights": "Tensor<Float32>[2,3]", "batch": "Tensor<Float32>[*,4]", "label": "String",
		"levels": "TypedList<Float32>", "any": "Dynamic", "plain": "Tensor<UInt8>"}
	if !reflect.DeepEqual(declared, want) {
		t.Fatalf("declared %v", declared)
	}
	if e, _ := remote.TypeDef().FindEvent("sample"); e == nil || e.ArgumentType.String() != "Tensor<Int16>[*]" {
		t.Fatalf("event %v", e)
	}
	scale, _ := remote.TypeDef().FindFunction("scale")
	if scale.ReturnType.String() != "Tensor<Float32>[*,4]" || scale.Arguments[0].ValueType.String() != "Tensor<Float32>[*,4]" {
		t.Fatalf("scale is %v(%v)", scale.ReturnType, scale.Arguments[0].ValueType)
	}

	if got := floats(t, remote.Value("weights")); !reflect.DeepEqual(got, initialWeights) {
		t.Fatalf("weights %v", got)
	}
	if remote.Value("batch") != nil || !reflect.DeepEqual(remote.Value("levels"), []float32{1.5, 2.5}) {
		t.Fatalf("batch %v, levels %#v", remote.Value("batch"), remote.Value("levels"))
	}

	// A region reaches the proxy as a region, and builds on the copy it has.
	var seen recorder
	_, err = remote.OnProperty("weights", seen.add)
	must(t, err)
	before := remote.Value("weights")
	_, err = remote.Invoke(ctx, "fill_row", int32(1), float32(7.5))
	must(t, err)
	weightsBecome(t, remote, 0.5, 0.25, 1, 7.5, 7.5, 7.5)
	if remote.Value("weights") == before {
		t.Error("a region update leaves the property the same object")
	}
	must(t, model.FillRow(0, -1))
	must(t, model.FillRow(1, 2))
	weightsBecome(t, remote, -1, -1, -1, 2, 2, 2)
	eventually(t, func() bool { return len(seen.get()) == 3 })
	if remote.Age("weights") != model.Instance().AgeOf(0) {
		t.Errorf("age %d, the node is at %d", remote.Age("weights"), model.Instance().AgeOf(0))
	}

	// A whole value replaces the tensor, here with another shape of the free dimension.
	model.Batch.Set(data.MustTensor([]int{3, 4}, make([]float32, 12)))
	eventually(t, func() bool { return remote.Value("batch") != nil })
	if got := data.AsTensor(remote.Value("batch")).String(); got != "Tensor<Float32>[3,4]" {
		t.Fatalf("batch %s", got)
	}

	// Tensors as argument and result, and as the value a peer writes.
	scaled, err := remote.Invoke(ctx, "scale", data.MustTensor([]int{1, 4}, []float32{1, 2, 3, 4}))
	must(t, err)
	if got := floats(t, scaled); !reflect.DeepEqual(got, []float32{2, 4, 6, 8}) || data.AsTensor(scaled).String() != "Tensor<Float32>[1,4]" {
		t.Fatalf("scaled %v", scaled)
	}
	must(t, remote.Set(ctx, "batch", data.MustTensor([]int{1, 4}, []float32{9, 8, 7, 6})))
	if got := floats(t, model.Batch.Get()); !reflect.DeepEqual(got, []float32{9, 8, 7, 6}) {
		t.Fatalf("batch written by the peer: %v", got)
	}
	must(t, remote.Set(ctx, "any", data.MustTensor([]int{2}, []int64{-1, 1})))
	if got := model.Any.Get().String(); got != "Tensor<Int64>[2]" {
		t.Fatalf("any %s", got)
	}

	// An event of tensors.
	var samples recorder
	_, err = remote.OnEvent(ctx, "sample", samples.add)
	must(t, err)
	_, err = remote.Invoke(ctx, "fireSample", int32(3))
	must(t, err)
	eventually(t, func() bool { return len(samples.get()) == 1 })
	if got := data.AsTensor(samples.get()[0]).String(); got != "Tensor<Int16>[3]" {
		t.Fatalf("sample %s", got)
	}
}

func TestTensorDeclarationsAreChecked(t *testing.T) {
	node, model := hostModel(t)
	ctx := timeout(t)
	c, err := Connect(ctx, node.ws, Config{})
	must(t, err)
	defer c.Close()
	remote, err := c.Get(ctx, "sys/model")
	must(t, err)
	wrong := data.MustTensor([]int{2, 3}, make([]float32, 6))
	doubles := data.MustTensor([]int{2, 3}, make([]float64, 6))

	// Where a value is assigned on the node.
	var refused *data.TensorDeclarationError
	err = model.Batch.TrySet(wrong)
	if !errors.As(err, &refused) || err.Error() != "Property `batch` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3]." {
		t.Fatalf("%v", err)
	}
	if model.Batch.Get() != nil {
		t.Fatal("a refused value was kept")
	}
	func() {
		defer func() {
			if r := recover(); r == nil || !strings.Contains(fmt.Sprint(r), "Property `weights` is declared Tensor<Float32>[2,3] and cannot hold Tensor<Float32>[3,2].") {
				t.Errorf("Set recovered %v", r)
			}
		}()
		model.Weights.Set(data.MustTensor([]int{3, 2}, make([]float32, 6)))
	}()
	func() {
		defer func() {
			if r := recover(); r == nil || !strings.Contains(fmt.Sprint(r), "Event `sample` is declared Tensor<Int16>[*] and cannot hold Tensor<Int16>[1,1].") {
				t.Errorf("Emit recovered %v", r)
			}
		}()
		model.Sample.Emit(data.MustTensor([]int{1, 1}, []int16{1}))
	}()
	// A field that declares no shape takes any, and the Go type keeps the element type.
	model.Plain.Set(data.MustTensor([]int{1, 2, 3}, make([]uint8, 6)))

	// Before a proxy sends.
	_, err = remote.Invoke(ctx, "scale", wrong)
	if !errors.As(err, &refused) || err.Error() != "Argument `arg0` of `scale` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3]." {
		t.Fatalf("%v", err)
	}
	if err = remote.Set(ctx, "weights", doubles); !errors.As(err, &refused) {
		t.Fatalf("%v", err)
	}

	// On the node, for a peer that does not check: the requests are sent as they are.
	id := remote.InstanceID()
	scale, _ := remote.TypeDef().FindFunction("scale")
	_, err = c.Invoke(ctx, id, scale.Index, wrong)
	var answered *core.Error
	if !errors.As(err, &answered) || answered.Code != core.RuntimeException ||
		answered.Message != "Argument `arg0` of `scale` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3]." {
		t.Fatalf("%v", err)
	}
	batch, _ := remote.TypeDef().FindProperty("batch")
	err = c.SetProperty(ctx, id, batch.Index, wrong)
	if !errors.As(err, &answered) || answered.Message != "Property `batch` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3]." {
		t.Fatalf("%v", err)
	}
	_, err = remote.Invoke(ctx, "wrong")
	if !errors.As(err, &answered) || answered.Message != "Return value of `wrong` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3]." {
		t.Fatalf("%v", err)
	}

	// Regions a property does not have.
	instance := model.Instance()
	for name, want := range map[string]string{
		"weights": "Property `weights` is Tensor<Float32>[2,3] and has no region of size [1,4] at offset [1,0].",
		"batch":   "Property `batch` holds no tensor to take a region of.",
		"label":   "Property `label` holds no tensor to take a region of.",
	} {
		if err := instance.ModifiedRegion(name, []int{1, 0}, []int{1, 4}); err == nil || err.Error() != want {
			t.Errorf("%s: %v", name, err)
		}
	}
	if err := instance.ModifiedRegion("Weights", []int{0, 0}, []int{2, 3}); err != nil {
		t.Errorf("by the name of the Go field: %v", err)
	}
	if err := instance.ModifiedRegion("missing", nil, nil); err == nil {
		t.Error("a region of a property the type does not have")
	}
}

// regionStore records what a store that can write a part of a tensor is told.
type regionStore struct {
	*resource.MemoryStore
	regions recorder
	wholes  recorder
}

func (s *regionStore) ModifyRegion(_ resource.Resource, index int, region data.TensorRegion, value any, age uint64, _ time.Time) {
	s.regions.add(fmt.Sprintf("%d %s of %s at %d", index, region, value, age))
}

func (s *regionStore) Modify(_ resource.Resource, index int, value any, age uint64, _ time.Time) {
	s.wholes.add(index)
}

func TestARegionStoreIsToldTheRegion(t *testing.T) {
	ctx := context.Background()
	w := resource.NewWarehouse(nil)
	store := &regionStore{MemoryStore: resource.NewMemoryStore()}
	must(t, w.Put(ctx, "sys", store))
	model := newModel()
	must(t, w.Put(ctx, "sys/model", model))
	must(t, w.Open(ctx))
	var changes recorder
	model.Instance().OnPropertyModified(func(change resource.PropertyModified) { changes.add(change) })

	model.Reset()
	must(t, model.FillRow(1, 3))
	if got := store.regions.get(); len(got) != 1 || got[0] != "0 Tensor<Float32>[1,3] at [1,0] of Tensor<Float32>[2,3] at 2" {
		t.Fatalf("regions %v", got)
	}
	if got := store.wholes.get(); len(got) != 1 {
		t.Fatalf("whole values %v", got)
	}
	whole, part := changes.get()[0].(resource.PropertyModified), changes.get()[1].(resource.PropertyModified)
	if whole.Region != nil || whole.BaseAge != 0 || part.Region == nil || part.BaseAge != 1 || part.Age != 2 {
		t.Fatalf("changes %+v %+v", whole, part)
	}
	// The region is a copy: later changes of the tensor do not reach it.
	must(t, model.FillRow(1, 4))
	if got := floats(t, part.Region.Value); !reflect.DeepEqual(got, []float32{3, 3, 3}) {
		t.Fatalf("the region changed to %v", got)
	}
}

func TestACopyThatMissedAnUpdateIsFetchedWhole(t *testing.T) {
	node, model := hostModel(t)
	ctx := timeout(t)
	c, err := Connect(ctx, node.ws, Config{})
	must(t, err)
	defer c.Close()
	remote, err := c.Get(ctx, "sys/model")
	must(t, err)
	var samples recorder
	_, err = remote.OnEvent(ctx, "sample", samples.add)
	must(t, err)
	index := 0

	// As after a missed update: another age than the next region builds on, and elements the
	// node does not have.
	remote.mu.Lock()
	remote.ages[index]--
	remote.values[index] = data.MustTensor([]int{2, 3}, make([]float32, 6))
	remote.mu.Unlock()

	must(t, model.FillRow(1, 5))
	weightsBecome(t, remote, 0.5, 0.25, 1, 5, 5, 5)
	eventually(t, func() bool {
		remote.mu.Lock()
		defer remote.mu.Unlock()
		return !remote.resynchronizing && len(remote.unsynchronized) == 0
	})
	if c.attached[remote.InstanceID()] != remote {
		t.Fatal("the proxy is no longer the attached one")
	}
	// The copy is one later regions build on again, and the event subscription is back.
	must(t, model.FillRow(0, 6))
	weightsBecome(t, remote, 6, 6, 6, 5, 5, 5)
	eventually(t, func() bool {
		model.FireSample(2)
		return len(samples.get()) > 0
	})

	// A region of another element type, or one that does not fit, is not applied either.
	remote.mu.Lock()
	remote.values[index] = data.MustTensor([]int{2, 2}, make([]float32, 4))
	remote.mu.Unlock()
	must(t, model.FillRow(1, 8))
	weightsBecome(t, remote, 6, 6, 6, 8, 8, 8)

	// A whole value that breaks the declaration is dropped, and the state fetched.
	remote.updateProperty(index, data.MustTensor([]int{1}, []float64{1}), resource.Cursor{Generation: remote.Cursor().Generation, Revision: 1 << 40}, time.Time{})
	if got := weightsOf(t, remote); !reflect.DeepEqual(got, []float32{6, 6, 6, 8, 8, 8}) {
		t.Fatalf("a value that breaks the declaration was applied: %v", got)
	}
	// A member this proxy does not know is ignored.
	remote.updateProperty(999, "x", resource.Cursor{Revision: 1}, time.Time{})
	remote.updatePropertyRegion(999, int64(0), []uint32{0}, nil, resource.Cursor{Revision: 1}, time.Time{})
}

func TestMemberLimits(t *testing.T) {
	space := "Acme"
	info := &data.TypeDefInfo{Name: "Wide", Namespace: &space, Properties: make([]data.PropertyDefInfo, data.MaximumMembers)}
	if err := data.CheckMemberLimits(info); err != nil {
		t.Fatal(err)
	}
	info.Properties = append(info.Properties, data.PropertyDefInfo{})
	if err := data.CheckMemberLimits(info); err == nil || err.Error() != "Acme.Wide has more than 65536 properties." {
		t.Fatalf("%v", err)
	}
	info = &data.TypeDefInfo{Name: "Color", Constants: make([]data.ConstantDefInfo, 257)}
	if err := data.CheckMemberLimits(info); err == nil || err.Error() != "Color has more than 256 constants." {
		t.Fatalf("%v", err)
	}
	// An index is written as an unsigned integer in the fewest bytes, up to 16 bits.
	// (The index is followed here by the empty name, 0x41.)
	for index, want := range map[int]string{0: "0800", 255: "08ff", 256: "100001", 65535: "10ffff"} {
		member := data.MemberDefInfo{Index: index}
		composed := hex.EncodeToString(data.MustCompose(&member))
		if !strings.Contains(composed, want+"41") {
			t.Errorf("index %d composes as %s", index, composed)
		}
	}
}

func TestProtocolVersion(t *testing.T) {
	if ProtocolVersion != 2 {
		t.Fatal("these tests are for protocol version 2")
	}
	for name, headers := range map[string]map[uint8]any{
		"stated":   {packet.HeaderVersion: int8(2)},
		"unsigned": {packet.HeaderVersion: uint8(2)},
	} {
		if err := requireProtocolVersion(headers); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	for name, c := range map[string]struct {
		headers map[uint8]any
		spoken  string
	}{
		"absent": {map[uint8]any{}, "1"}, "older": {map[uint8]any{packet.HeaderVersion: int8(1)}, "1"},
		"newer": {map[uint8]any{packet.HeaderVersion: int8(3)}, "3"}, "bool": {map[uint8]any{packet.HeaderVersion: true}, "true"},
	} {
		err := requireProtocolVersion(c.headers)
		var refused *core.Error
		want := "Protocol version mismatch: this peer speaks version 2 and the remote peer speaks version " + c.spoken + "."
		if !errors.As(err, &refused) || refused.Code != core.NotSupported || refused.Message != want {
			t.Errorf("%s: %v", name, err)
		}
	}
	node := host(t, ServerConfig{})
	ctx := timeout(t)
	c, err := Connect(ctx, node.ws, Config{})
	must(t, err)
	defer c.Close()
	if v, _ := data.ToInt64(c.RemoteHeaders()[packet.HeaderVersion]); v != 2 {
		t.Fatalf("the server stated version %v", c.RemoteHeaders()[packet.HeaderVersion])
	}
}

// ---- with a real esiur-ts peer ------------------------------------------------------------

// freshTsModel attaches to sys/model of the esiur-ts test server, whose weights is a
// Tensor<Float32>[2,3] that fillRow changes in part.
func freshTsModel(t *testing.T, ctx context.Context, c *Connection) *RemoteResource {
	t.Helper()
	model, err := c.Get(ctx, "sys/model")
	must(t, err)
	_, err = model.Invoke(ctx, "reset")
	must(t, err)
	weightsBecome(t, model, initialWeights...)
	return model
}

func TestGoClientUsesTheTensorsOfAnEsiurTsServer(t *testing.T) {
	server := startTsServer(t)
	ctx := timeout(t)
	c, err := Connect(ctx, fmt.Sprintf("ws://127.0.0.1:%d", server.Port), Config{})
	must(t, err)
	defer c.Close()
	model := freshTsModel(t, ctx, c)

	declared, _ := model.TypeDef().FindProperty("weights")
	if !declared.ValueType.Match(data.T.Tensor(data.T.F32, 2, 3)) {
		t.Fatalf("weights is declared %v", declared.ValueType)
	}
	if got := data.AsTensor(model.Value("weights")).String(); got != "Tensor<Float32>[2,3]" {
		t.Fatalf("weights %s", got)
	}
	// esiur-ts sends a plain array as a dynamic list, whatever the property declares.
	if fmt.Sprint(model.Value("levels")) != "[1.5 2.5]" {
		t.Fatalf("levels %#v", model.Value("levels"))
	}

	// Region updates.
	var seen recorder
	_, err = model.OnProperty("weights", seen.add)
	must(t, err)
	before := model.Value("weights")
	_, err = model.Invoke(ctx, "fillRow", int32(1), float32(7.5))
	must(t, err)
	weightsBecome(t, model, 0.5, 0.25, 1, 7.5, 7.5, 7.5)
	if model.Value("weights") == before {
		t.Error("a region update leaves the property the same object")
	}
	_, err = model.Invoke(ctx, "fillRow", int32(0), float32(-1))
	must(t, err)
	_, err = model.Invoke(ctx, "fillRow", int32(1), float32(2))
	must(t, err)
	weightsBecome(t, model, -1, -1, -1, 2, 2, 2)
	eventually(t, func() bool { return len(seen.get()) == 3 })
	model.mu.Lock()
	unsynchronized := len(model.unsynchronized)
	model.mu.Unlock()
	if unsynchronized != 0 {
		t.Error("an ordinary region update asked for the whole state")
	}

	// Tensors as arguments and results.
	doubled, err := model.Invoke(ctx, "double", data.MustTensor([]int{2, 2}, []float32{1, 2, 3, 4}))
	must(t, err)
	if got := floats(t, doubled); !reflect.DeepEqual(got, []float32{2, 4, 6, 8}) || data.AsTensor(doubled).String() != "Tensor<Float32>[2,2]" {
		t.Fatalf("doubled %v", doubled)
	}
	counted, err := model.Invoke(ctx, "count", int32(5))
	must(t, err)
	if values, ok := data.TensorData[int16](counted); !ok || !reflect.DeepEqual(values, []int16{0, 1, 2, 3, 4}) {
		t.Fatalf("counted %v", counted)
	}
	var refused *data.TensorDeclarationError
	if _, err := model.Invoke(ctx, "double", data.MustTensor([]int{1}, []float64{1})); !errors.As(err, &refused) ||
		!strings.Contains(err.Error(), "cannot hold Tensor<Float64>[1]") {
		t.Fatalf("%v", err)
	}

	// BFloat16 bit patterns travel unchanged in both directions.
	negated, err := model.Invoke(ctx, "negate", data.MustTensor([]int{5}, bfloat16Bits))
	must(t, err)
	if values, ok := data.TensorData[data.BFloat16](negated); !ok || !reflect.DeepEqual(values, negatedBits) ||
		data.AsTensor(negated).String() != "Tensor<BFloat16>[5]" {
		t.Fatalf("negated %v", negated)
	}
	if _, err := model.Invoke(ctx, "negate", data.MustTensor([]int{1}, []uint16{0x3F80})); !errors.As(err, &refused) ||
		!strings.Contains(err.Error(), "cannot hold Tensor<UInt16>[1]") {
		t.Fatalf("%v", err)
	}
}

func TestACopyThatMissedAnUpdateIsFetchedWholeFromAnEsiurTsServer(t *testing.T) {
	server := startTsServer(t)
	ctx := timeout(t)
	c, err := Connect(ctx, fmt.Sprintf("ws://127.0.0.1:%d", server.Port), Config{})
	must(t, err)
	defer c.Close()
	model := freshTsModel(t, ctx, c)
	declared, _ := model.TypeDef().FindProperty("weights")

	model.mu.Lock()
	model.ages[declared.Index]--
	model.values[declared.Index] = data.MustTensor([]int{2, 3}, make([]float32, 6))
	model.mu.Unlock()

	_, err = model.Invoke(ctx, "fillRow", int32(1), float32(5))
	must(t, err)
	weightsBecome(t, model, 0.5, 0.25, 1, 5, 5, 5)
	eventually(t, func() bool {
		model.mu.Lock()
		defer model.mu.Unlock()
		return !model.resynchronizing && len(model.unsynchronized) == 0
	})
	_, err = model.Invoke(ctx, "fillRow", int32(0), float32(6))
	must(t, err)
	weightsBecome(t, model, 6, 6, 6, 5, 5, 5)
}

func TestEsiurTsClientUsesTheTensorsOfAGoServer(t *testing.T) {
	tsRoot(t)
	node, model := hostModel(t)
	must(t, node.warehouse.Put(context.Background(), "sys/extra", newGreeter()))
	client := runTsClient(t, portOf(node.ws), map[string]any{"model": true})
	attached := client.next(t)
	if attached["phase"] != "attached" {
		t.Fatalf("client reported %v", attached)
	}
	report, _ := attached["model"].(map[string]any)
	check := func(key string, want any) {
		t.Helper()
		if !reflect.DeepEqual(report[key], want) {
			t.Errorf("%s = %#v, want %#v", key, report[key], want)
		}
	}
	numbers := func(values ...float64) []any {
		out := make([]any, len(values))
		for i, v := range values {
			out[i] = v
		}
		return out
	}
	check("declared", "Tensor<Float32>[2,3]")
	check("weights0", map[string]any{"shape": numbers(2, 3), "values": numbers(0.5, 0.25, 1, 2, 3, 4), "type": "Tensor<Float32>[2,3]"})
	// The region this server published after the client's call.
	if after, _ := report["afterRegion"].(map[string]any); !reflect.DeepEqual(after["values"], numbers(0.5, 0.25, 1, 7.5, 7.5, 7.5)) {
		t.Errorf("afterRegion = %#v", report["afterRegion"])
	}
	check("replaced", true)
	check("scaled", map[string]any{"shape": numbers(1, 4), "values": numbers(2, 4, 6, 8), "type": "Tensor<Float32>[1,4]"})
	if !strings.Contains(fmt.Sprint(report["badShape"]), "is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3]") {
		t.Errorf("badShape = %v", report["badShape"])
	}
	check("levels", numbers(1.5, 2.5))
	negated := make([]float64, len(negatedBits))
	for i, bits := range negatedBits {
		negated[i] = float64(bits)
	}
	check("negated", map[string]any{"shape": numbers(5), "values": numbers(negated...), "type": "Tensor<BFloat16>[5]"})

	// Regions this server publishes on its own.
	must(t, model.FillRow(0, -2))
	must(t, model.FillRow(1, 3))
	fmt.Fprintln(client.stdin, "go")
	final := client.next(t)
	if last, _ := final["model"].(map[string]any); !reflect.DeepEqual(last["values"], numbers(-2, -2, -2, 3, 3, 3)) {
		t.Errorf("final model %#v", final["model"])
	}
}
