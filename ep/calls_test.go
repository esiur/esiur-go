package ep

import (
	"context"
	"errors"
	"net"
	"reflect"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
	"github.com/esiur/esiur-go/security"
)

// Tensors above the limits as arguments and return values (docs/tensor-arguments.md): the call
// flow between a Go client and a Go node. The client opened the connection and leases its
// arguments under even ids; the node accepted it and leases its results under odd ids. The first
// tests use the default limits; the others make small tensors travel as heads with
// InlineTensorLimit, which keeps them fast.

// Layer is a record with a tensor field.
type Layer struct {
	Weights *data.Tensor[float32]
	Label   string
}

const layerTypeID = 0x4C61796572

func layerRegistry(t *testing.T) *data.TypeRegistry {
	t.Helper()
	r := data.NewTypeRegistry()
	_, err := r.RegisterRecord(Layer{}, "Layer", layerTypeID)
	must(t, err)
	return r
}

// Lab has functions that take and return tensors.
type Lab struct {
	resource.Base
	mu    sync.Mutex
	calls int
	// gate, while set, holds every call until it is closed.
	gate     chan struct{}
	received []any
	Ticks    resource.Event[*data.Tensor[float32]] `esiur:",auto"`
}

func (*Lab) FunctionTypes() map[string]resource.Signature {
	f32 := data.T.AnyTensor(data.T.F32)
	return map[string]resource.Signature{
		"Fixed":   {Arguments: []data.Tru{data.T.Tensor(data.T.F32, data.Free, 4)}},
		"Bounded": {MaximumBytes: []int64{64}},
		"Halves":  {Returns: data.T.Tuple(f32, f32)},
	}
}

func (l *Lab) enter(received ...any) {
	l.mu.Lock()
	l.calls++
	l.received = append(l.received, received...)
	gate := l.gate
	l.mu.Unlock()
	if gate != nil {
		<-gate
	}
}

func (l *Lab) callCount() int { l.mu.Lock(); defer l.mu.Unlock(); return l.calls }

func (l *Lab) hold() func() {
	gate := make(chan struct{})
	l.mu.Lock()
	l.gate = gate
	l.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			l.mu.Lock()
			l.gate = nil
			l.mu.Unlock()
			close(gate)
		})
	}
}

func sumOf(x *data.Tensor[float32]) float64 {
	total := 0.0
	for _, v := range x.Data {
		total += float64(v)
	}
	return total
}

func (l *Lab) Sum(x *data.Tensor[float32]) float64 {
	l.enter(x)
	return sumOf(x)
}

func (l *Lab) Make(rows, columns int32) *data.Tensor[float32] {
	l.enter()
	return counting(int(rows), int(columns))
}

func (l *Lab) Echo(x *data.Tensor[float32]) *data.Tensor[float32] {
	l.enter(x)
	return x
}

func (l *Lab) Three(a, b, c *data.Tensor[float32]) float64 {
	l.enter(a, b, c)
	return sumOf(a) + 1000*sumOf(b) + 1_000_000*sumOf(c)
}

// Corner reads one region of its argument through the handle.
func (l *Lab) Corner(ctx context.Context, x *TensorLease[float32]) (float64, error) {
	l.enter(x)
	region, err := x.Region(ctx, []int{1, 1}, []int{1, 2})
	if err != nil {
		return 0, err
	}
	return float64(region.Data[0] + region.Data[1]), nil
}

// Keep returns the handle it was given: a return to owner.
func (l *Lab) Keep(x *TensorLease[float32]) *TensorLease[float32] {
	l.enter(x)
	return x
}

// Boom panics with its argument bound.
func (l *Lab) Boom(x *data.Tensor[float32]) float64 {
	l.enter(x)
	panic("boom")
}

func (l *Lab) Fixed(x *data.Tensor[float32]) float64 { l.enter(x); return sumOf(x) }

func (l *Lab) Bounded(x *data.Tensor[float32]) float64 { l.enter(x); return sumOf(x) }

func (l *Lab) Weigh(layer Layer) float64 {
	l.enter(layer)
	return sumOf(layer.Weights) + float64(len(layer.Label))
}

func (l *Lab) Build(rows int32) Layer {
	l.enter()
	return Layer{Weights: counting(int(rows), 8), Label: "built"}
}

func (l *Lab) Halves(rows int32) data.TypedTuple {
	l.enter()
	f32 := data.T.AnyTensor(data.T.F32)
	return data.TypedTuple{Types: []data.Tru{f32, f32}, Values: []any{counting(int(rows), 4), counting(int(rows), 2)}}
}

func (l *Lab) Tick(count int32) {
	l.Ticks.Emit(counting(int(count)))
}

type labNode struct {
	*hostedNode
	lab *Lab
}

// hostLab is a node that hosts a Lab at sys/lab, with Layer registered.
func hostLab(t *testing.T, cfg ServerConfig) *labNode {
	t.Helper()
	ctx := context.Background()
	w := resource.NewWarehouse(layerRegistry(t))
	w.RegisterPermissions(security.AllowAll{})
	must(t, w.Put(ctx, "sys", resource.NewMemoryStore()))
	n := &labNode{hostedNode: &hostedNode{warehouse: w}, lab: &Lab{}}
	must(t, w.Put(ctx, "sys/lab", n.lab))
	must(t, w.Open(ctx))
	n.server = NewServer(w, cfg)
	tcp, err := n.server.ListenTCP("127.0.0.1:0")
	must(t, err)
	ws, err := n.server.ListenWebSocket("127.0.0.1:0")
	must(t, err)
	n.tcp, n.ws = "tcp://"+tcp.String(), "ws://"+ws.String()
	t.Cleanup(func() { n.server.Close() })
	return n
}

type labPair struct {
	node           *labNode
	client, server *Connection
	lab            *RemoteResource
}

func startLab(t *testing.T, serverCfg ServerConfig, clientCfg Config) *labPair {
	t.Helper()
	node := hostLab(t, serverCfg)
	if clientCfg.Registry == nil {
		clientCfg.Registry = layerRegistry(t)
	}
	client, err := Connect(timeout(t), node.tcp, clientCfg)
	must(t, err)
	t.Cleanup(client.Close)
	eventually(t, func() bool {
		connections := node.server.Connections()
		return len(connections) == 1 && connections[0].IsAuthenticated()
	})
	lab, err := client.Get(timeout(t), "sys/lab")
	must(t, err)
	return &labPair{node: node, client: client, server: node.server.Connections()[0], lab: lab}
}

func (p *labPair) index(t *testing.T, name string) int {
	t.Helper()
	f, err := p.lab.TypeDef().FindFunction(name)
	if err != nil || f == nil {
		t.Fatalf("the lab has no function %s", name)
	}
	return f.Index
}

// served counts the replies to lease reads c sends; drop, while set, makes it send none.
type served struct {
	count atomic.Int32
	drop  atomic.Bool
}

func serveCounting(c *Connection) *served {
	s := &served{}
	hooks(c, func(l *leaseTables) {
		l.send = func(message []byte) error {
			if s.drop.Load() {
				return nil
			}
			s.count.Add(1)
			return c.Send(message)
		}
	})
	return s
}

// allocated records the lease ids c allocates.
func allocated(c *Connection) func() []uint32 {
	var mu sync.Mutex
	var ids []uint32
	hooks(c, func(l *leaseTables) {
		l.allocate = func(next func() (uint32, error)) (uint32, error) {
			id, err := next()
			mu.Lock()
			ids = append(ids, id)
			mu.Unlock()
			return id, err
		}
	})
	return func() []uint32 {
		mu.Lock()
		defer mu.Unlock()
		return append([]uint32{}, ids...)
	}
}

func sameTensor(t *testing.T, what string, got any, want *data.Tensor[float32]) {
	t.Helper()
	tensor, ok := got.(*data.Tensor[float32])
	if !ok {
		t.Fatalf("%s is %T, not a Float32 tensor", what, got)
	}
	if !reflect.DeepEqual(tensor.Shape, want.Shape) || !reflect.DeepEqual(tensor.Data, want.Data) {
		t.Fatalf("%s is %s, want %s", what, tensor, want)
	}
}

// numberIs reports whether v is the number want: a float64 result may travel as a narrower number.
func numberIs(v any, want float64) bool {
	r := reflect.ValueOf(v)
	switch r.Kind() {
	case reflect.Float32, reflect.Float64:
		return r.Float() == want
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return float64(r.Int()) == want
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return float64(r.Uint()) == want
	}
	return false
}

func triangle(n int) float64 { return float64(n) * float64(n-1) / 2 }

func noLeasesLeft(t *testing.T, connections ...*Connection) {
	t.Helper()
	eventually(t, func() bool {
		for _, c := range connections {
			if c.leases.ownedCount() != 0 || c.leases.heldCount() != 0 || c.leases.outstandingReads() != 0 {
				return false
			}
		}
		return true
	})
}

// ---- the default limits ---------------------------------------------------------------------

func TestAnEightMiBArgumentIsLeasedAndReadAtTheNodeInTheListAndTheMapForm(t *testing.T) {
	pair := startLab(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	reads := serveCounting(pair.client)
	ids := allocated(pair.client)
	x := counting(2048, 1024) // 8 MiB, above the node's 4 MiB allocation limit

	v, err := pair.lab.Invoke(ctx, "sum", x)
	if err != nil || !numberIs(v, triangle(2048*1024)) {
		t.Fatalf("the list form answered %v, %v", v, err)
	}
	v, err = pair.client.InvokeIndexed(ctx, pair.lab.InstanceID(), pair.index(t, "sum"), map[uint8]any{0: x})
	if err != nil || !numberIs(v, triangle(2048*1024)) {
		t.Fatalf("the map form answered %v, %v", v, err)
	}
	// Eight chunks of 1 MiB each time, under even ids.
	if reads.count.Load() != 16 || !reflect.DeepEqual(ids(), []uint32{2, 4}) {
		t.Fatalf("the client served %d reads of leases %v", reads.count.Load(), ids())
	}
	noLeasesLeft(t, pair.client, pair.server)
}

func TestASixteenMiBResultIsLeasedLoadedAtTheCallerAndReleased(t *testing.T) {
	pair := startLab(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	reads := serveCounting(pair.server)
	v, err := pair.lab.Invoke(ctx, "make", int32(4096), int32(1024))
	must(t, err)
	sameTensor(t, "the result", v, counting(4096, 1024))
	if reads.count.Load() != 16 {
		t.Fatalf("the node served %d reads", reads.count.Load())
	}
	// Each lease is released as its load completes.
	noLeasesLeft(t, pair.client, pair.server)
}

func TestAnEightMiBArgumentComesBackAsALeasedResult(t *testing.T) {
	pair := startLab(t, ServerConfig{}, Config{})
	x := counting(2048, 1024)
	v, err := pair.lab.Invoke(timeout(t), "echo", x)
	must(t, err)
	sameTensor(t, "the echo", v, x)
	if v == any(x) {
		t.Fatal("the echo is the caller's tensor: it should have been read back")
	}
	noLeasesLeft(t, pair.client, pair.server)
}

func TestTheSideThatAcceptedLeasesUnderOddIDs(t *testing.T) {
	// The node calls a Lab its client hosts: an 8 MiB argument and a 16 MiB result.
	ctx := context.Background()
	w := resource.NewWarehouse(layerRegistry(t))
	w.RegisterPermissions(security.AllowAll{})
	must(t, w.Put(ctx, "sys", resource.NewMemoryStore()))
	lab := &Lab{}
	must(t, w.Put(ctx, "sys/lab", lab))
	must(t, w.Open(ctx))
	node := hostLab(t, ServerConfig{})
	client, err := Connect(timeout(t), node.tcp, Config{Warehouse: w})
	must(t, err)
	t.Cleanup(client.Close)
	eventually(t, func() bool {
		return len(node.server.Connections()) == 1 && node.server.Connections()[0].IsAuthenticated()
	})
	server := node.server.Connections()[0]
	ids := allocated(server)
	functions := map[string]int{}
	for i, f := range resource.InstanceOf(lab).Type.Functions {
		functions[f.Name] = i
	}
	id := resource.InstanceOf(lab).ID

	x := counting(2048, 1024)
	v, err := server.Invoke(timeout(t), id, functions["sum"], x)
	if err != nil || !numberIs(v, triangle(2048*1024)) {
		t.Fatalf("the argument: %v, %v", v, err)
	}
	v, err = server.InvokeIndexed(timeout(t), id, functions["sum"], map[uint8]any{0: x})
	if err != nil || !numberIs(v, triangle(2048*1024)) {
		t.Fatalf("the argument in the map form: %v, %v", v, err)
	}
	v, err = server.Invoke(timeout(t), id, functions["make"], int32(4096), int32(1024))
	must(t, err)
	sameTensor(t, "the result", v, counting(4096, 1024))
	if !reflect.DeepEqual(ids(), []uint32{1, 3}) {
		t.Fatalf("the side that accepted allocated %v", ids())
	}
	noLeasesLeft(t, client, server)
}

// ---- positions 5 to 8 -----------------------------------------------------------------------

func TestTwoHeadsWithAnInlineTensorBetweenThemAreLeasedInByteOrder(t *testing.T) {
	pair := startLab(t, ServerConfig{}, Config{InlineTensorLimit: 100})
	ids := allocated(pair.client)
	a, b, c := counting(8, 8), counting(2, 2), counting(10, 10)
	v, err := pair.lab.Invoke(timeout(t), "three", a, b, c)
	if want := triangle(64) + 1000*triangle(4) + 1_000_000*triangle(100); err != nil || !numberIs(v, want) {
		t.Fatalf("three answered %v, %v; want %v", v, err, want)
	}
	if !reflect.DeepEqual(ids(), []uint32{2, 4}) {
		t.Fatalf("the heads were leased as %v", ids())
	}
	noLeasesLeft(t, pair.client, pair.server)
}

func TestARecordFieldOfAnArgumentAndOfAResultAndATupleElementOfAResultAreLeased(t *testing.T) {
	pair := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{InlineTensorLimit: 1})
	ctx := timeout(t)
	clientReads, serverReads := serveCounting(pair.client), serveCounting(pair.server)

	v, err := pair.lab.Invoke(ctx, "weigh", Layer{Weights: counting(4, 4), Label: "abc"})
	if err != nil || !numberIs(v, triangle(16)+3) {
		t.Fatalf("weigh answered %v, %v", v, err)
	}
	if clientReads.count.Load() != 1 {
		t.Fatalf("the record's field was read %d times", clientReads.count.Load())
	}

	v, err = pair.lab.Invoke(ctx, "build", int32(3))
	must(t, err)
	layer, ok := v.(Layer)
	if !ok || layer.Label != "built" {
		t.Fatalf("build answered %#v", v)
	}
	sameTensor(t, "the record's field", layer.Weights, counting(3, 8))

	v, err = pair.lab.Invoke(ctx, "halves", int32(2))
	must(t, err)
	tuple, ok := v.(data.TypedTuple)
	if !ok || len(tuple.Values) != 2 {
		t.Fatalf("halves answered %#v", v)
	}
	sameTensor(t, "the tuple's first element", tuple.Values[0], counting(2, 4))
	sameTensor(t, "the tuple's second element", tuple.Values[1], counting(2, 2))
	if serverReads.count.Load() != 3 {
		t.Fatalf("the node served %d reads", serverReads.count.Load())
	}
	noLeasesLeft(t, pair.client, pair.server)
}

func TestAStaticCallAndAProcedureCallLeaseTheirArguments(t *testing.T) {
	// Go serves no static functions or procedures: the caller's side, against a scripted peer.
	peer, _ := scripted(t)
	peer.c.direction = dirInitiator
	peer.c.SetInlineTensorLimit(1)
	ctx := timeout(t)
	x := counting(2, 3)
	for i, action := range []uint8{packet.StaticCall, packet.ProcedureCall} {
		action, want := action, uint32(2+2*i)
		done := async(func() (any, error) {
			if action == packet.StaticCall {
				return peer.c.StaticCall(ctx, 0x1122334455667788, 3, x)
			}
			return peer.c.ProcedureCall(ctx, "train", x)
		})
		id, value := peer.sentValue(action)
		targets, _ := packet.CallTargetCount(action)
		read, err := data.NewParser(nil).ParseCallValue(value, 0, targets, 0)
		must(t, err)
		if len(read.Leases) != 1 || read.Leases[0].LeaseID != want || read.Leases[0].Head.String() != "Tensor<Float32>[2,3]" ||
			!peer.c.leases.ownsLease(want) {
			t.Fatalf("request 0x%02X leased %v", action, read.Leases)
		}
		peer.reply(id, "ok")
		if v, err := done.wait(t); err != nil || v != "ok" {
			t.Fatalf("request 0x%02X answered %v, %v", action, v, err)
		}
		// The argument lease ended with the call, with no packet.
		if peer.c.leases.ownedCount() != 0 || !peer.quiet() {
			t.Fatal("the argument lease outlived its call")
		}
	}

	// The handle API of a static call: a leased result resolves with a handle, and nothing is read.
	done := async(func() (any, error) { return peer.c.StaticCallLeased(ctx, 0x1122334455667788, 4) })
	id, _ := peer.sentValue(packet.StaticCall)
	head, _ := data.NewTensorHead(data.TruFloat32, 2, 3)
	lease, _ := data.NewLeaseRef(1, head)
	value, _, err := (&data.Composer{}).ComposeLeasedReply(lease, 1)
	must(t, err)
	peer.feed(packet.ComposeReply(packet.ReplyLeased, id, value))
	v, err := done.wait(t)
	must(t, err)
	handle, ok := v.(*TensorLease[float32])
	if !ok || handle.LeaseID() != 1 || handle.Head().String() != "Tensor<Float32>[2,3]" || !peer.quiet() {
		t.Fatalf("the handle API answered %#v", v)
	}
	handle.Release()
	got := peer.notification(t, packet.LeaseEnded)
	ended, err := data.NewParser(nil).ParseLeaseEnded(got, 0)
	if err != nil || !reflect.DeepEqual(ended.Leases, []uint32{1}) || ended.Code != nil {
		t.Fatalf("the release sent %+v (%v)", ended, err)
	}
}

// notification waits for the next notification the scripted connection sent and returns its value.
func (s *scriptedPeer) notification(t *testing.T, action uint8) []byte {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		s.mu.Lock()
		if s.seen < len(s.sent) {
			p := s.sent[s.seen]
			s.seen++
			s.mu.Unlock()
			if p.Method != packet.MethodNotification || p.Action != action || p.Tdu == nil {
				t.Fatalf("the connection sent method %d action 0x%02X, want notification 0x%02X", p.Method, p.Action, action)
			}
			return p.Tdu.Bytes()
		}
		s.mu.Unlock()
		if time.Now().After(deadline) {
			t.Fatalf("the connection did not send notification 0x%02X", action)
		}
		time.Sleep(time.Millisecond)
	}
}

// ---- handles --------------------------------------------------------------------------------

func TestATensorLeaseParameterGetsTheHandleWhichReadsOneRegion(t *testing.T) {
	pair := startLab(t, ServerConfig{}, Config{InlineTensorLimit: 1})
	reads := serveCounting(pair.client)
	x := counting(4, 4)
	v, err := pair.lab.Invoke(timeout(t), "corner", x)
	if err != nil || !numberIs(v, float64(5+6)) {
		t.Fatalf("corner answered %v, %v", v, err)
	}
	if reads.count.Load() != 1 {
		t.Fatalf("the node read %d regions", reads.count.Load())
	}
	// Inline, the parameter gets a handle over the tensor it was sent, which reads nothing.
	pair.client.SetInlineTensorLimit(0)
	v, err = pair.lab.Invoke(timeout(t), "corner", x)
	if err != nil || !numberIs(v, float64(5+6)) || reads.count.Load() != 1 {
		t.Fatalf("corner answered %v, %v with the tensor inline", v, err)
	}
	noLeasesLeft(t, pair.client, pair.server)
}

func TestTheHandleAPIGivesHandlesReadInPartsThenReleased(t *testing.T) {
	pair := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{})
	ctx := timeout(t)
	v, err := pair.lab.InvokeLeased(ctx, "make", int32(4), int32(8))
	must(t, err)
	handle, ok := v.(*TensorLease[float32])
	if !ok || handle.Head().String() != "Tensor<Float32>[4,8]" || handle.LeaseID()&1 != 1 {
		t.Fatalf("the handle API answered %#v", v)
	}
	if pair.server.leases.ownedCount() != 1 || pair.server.leases.ownedResultBytes() != 128 {
		t.Fatal("the node does not hold the result lease")
	}
	region, err := handle.Region(ctx, []int{1, 0}, []int{2, 8})
	must(t, err)
	if !reflect.DeepEqual(region.Data, counting(4, 8).Data[8:24]) {
		t.Fatalf("the region is %v", region.Data)
	}
	region, err = handle.Region(ctx, []int{3, 6}, []int{1, 2})
	if err != nil || !reflect.DeepEqual(region.Data, []float32{30, 31}) {
		t.Fatalf("the corner is %v (%v)", region, err)
	}
	handle.Release()
	noLeasesLeft(t, pair.client, pair.server)
	if _, err := handle.Region(ctx, []int{0, 0}, []int{1, 1}); err == nil {
		t.Fatal("a released handle read")
	}
}

func TestAHandleReturnedToItsOwnerMovesNoElements(t *testing.T) {
	pair := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{})
	ctx := timeout(t)
	clientReads, serverReads := serveCounting(pair.client), serveCounting(pair.server)
	v, err := pair.lab.InvokeLeased(ctx, "make", int32(4), int32(8))
	must(t, err)
	handle := v.(*TensorLease[float32])
	sum, err := pair.lab.Invoke(ctx, "sum", handle)
	if err != nil || !numberIs(sum, triangle(32)) {
		t.Fatalf("sum answered %v, %v", sum, err)
	}
	if clientReads.count.Load() != 0 || serverReads.count.Load() != 0 {
		t.Fatalf("a return to owner read %d and %d regions", clientReads.count.Load(), serverReads.count.Load())
	}
	// The lease lives on: the handle is still the caller's.
	if handle.IsReleased() || handle.IsEnded() || pair.server.leases.ownedCount() != 1 {
		t.Fatal("the lease ended with the call that returned it")
	}
	handle.Release()
	noLeasesLeft(t, pair.client, pair.server)
}

func TestAHandleReturnedToItsOwnerBindsALeaseParameterToTheOwnersTensor(t *testing.T) {
	pair := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{})
	ctx := timeout(t)
	clientReads, serverReads := serveCounting(pair.client), serveCounting(pair.server)
	v, err := pair.lab.InvokeLeased(ctx, "make", int32(4), int32(4))
	must(t, err)
	handle := v.(*TensorLease[float32])

	// corner reads [1,1] and [1,2] of counting(4, 4) through its handle: 5 + 6.
	corner, err := pair.lab.Invoke(ctx, "corner", handle)
	if err != nil || !numberIs(corner, 11) {
		t.Fatalf("corner answered %v, %v", corner, err)
	}
	// keep returns the handle it was given, over the node's own tensor, which is leased again.
	kept, err := pair.lab.InvokeLeased(ctx, "keep", handle)
	must(t, err)
	if clientReads.count.Load() != 0 || serverReads.count.Load() != 0 {
		t.Fatalf("a return to owner read %d and %d regions", clientReads.count.Load(), serverReads.count.Load())
	}
	if handle.IsReleased() || handle.IsEnded() || !pair.server.leases.ownsLease(handle.LeaseID()) {
		t.Fatal("the lease ended with the calls that returned it")
	}
	again, ok := kept.(*TensorLease[float32])
	if !ok {
		t.Fatalf("keep answered %#v", kept)
	}
	loaded, err := again.Load(ctx, nil)
	must(t, err)
	sameTensor(t, "what keep answered", loaded, counting(4, 4))
	again.Release()
	handle.Release()
	noLeasesLeft(t, pair.client, pair.server)
}

func TestAReturnedArgumentLeaseIsTheCallersOwnTensor(t *testing.T) {
	pair := startLab(t, ServerConfig{}, Config{InlineTensorLimit: 1})
	reads := serveCounting(pair.client)
	x := counting(4, 4)
	v, err := pair.lab.Invoke(timeout(t), "keep", x)
	must(t, err)
	if v != any(x) || reads.count.Load() != 0 {
		t.Fatalf("keep answered %v after %d reads; want the caller's own tensor", v, reads.count.Load())
	}
	noLeasesLeft(t, pair.client, pair.server)
}

func TestAHandleOfAnotherConnectionIsLoadedAndSentAsATensor(t *testing.T) {
	first := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{})
	second := startLab(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	v, err := first.lab.InvokeLeased(ctx, "make", int32(4), int32(8))
	must(t, err)
	handle := v.(*TensorLease[float32])
	sum, err := second.lab.Invoke(ctx, "sum", handle)
	if err != nil || !numberIs(sum, triangle(32)) || !handle.IsLoaded() {
		t.Fatalf("sum on another connection answered %v, %v", sum, err)
	}
	handle.Release()
	noLeasesLeft(t, first.client, first.server, second.client, second.server)
}

// ---- refusals before any read ---------------------------------------------------------------

func TestAHeadIsRefusedBeforeAnyReadByItsDeclaration(t *testing.T) {
	pair := startLab(t, ServerConfig{}, Config{InlineTensorLimit: 1})
	ctx := timeout(t)
	reads := serveCounting(pair.client)
	_, err := pair.client.Invoke(ctx, pair.lab.InstanceID(), pair.index(t, "fixed"), counting(2, 3))
	expectError(t, err, core.Exception, core.RuntimeException,
		"Argument `arg0` of `fixed` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].")
	_, err = pair.client.Invoke(ctx, pair.lab.InstanceID(), pair.index(t, "bounded"), counting(4, 8))
	expectError(t, err, core.Management, core.ParserLimitExceeded,
		"Argument `arg0` of `bounded` is declared at most 64 bytes and cannot hold Tensor<Float32>[4,8] (128 bytes).")
	if reads.count.Load() != 0 || pair.node.lab.callCount() != 0 {
		t.Fatal("a refused head was read, or the function ran")
	}
	// Within the bound, it is read.
	if v, err := pair.client.Invoke(ctx, pair.lab.InstanceID(), pair.index(t, "bounded"), counting(4, 4)); err != nil || !numberIs(v, triangle(16)) {
		t.Fatalf("bounded answered %v, %v", v, err)
	}
	noLeasesLeft(t, pair.client, pair.server)
}

func TestMaximumArgumentLoadAndMaximumResultLoadRefuseBeforeAnyRead(t *testing.T) {
	pair := startLab(t, ServerConfig{InlineTensorLimit: 1, LeaseConfig: LeaseConfig{MaximumArgumentLoad: 100}},
		Config{InlineTensorLimit: 1, LeaseConfig: LeaseConfig{MaximumResultLoad: 100}})
	ctx := timeout(t)
	clientReads, serverReads := serveCounting(pair.client), serveCounting(pair.server)
	_, err := pair.lab.Invoke(ctx, "sum", counting(8, 8))
	expectError(t, err, core.Management, core.ParserLimitExceeded, "")
	_, err = pair.lab.Invoke(ctx, "make", int32(8), int32(8))
	expectError(t, err, core.Management, core.ParserLimitExceeded, "The leased result is 256 bytes, above maximumResultLoad (100).")
	if clientReads.count.Load() != 0 || serverReads.count.Load() != 0 || pair.node.lab.callCount() != 1 {
		t.Fatal("a refused load was read, or the refused call ran")
	}
	// The refused result's lease is released.
	noLeasesLeft(t, pair.client, pair.server)
}

func TestTheCallerRefusesAResultHeadTheDeclaredReturnTypeDoesNotAccept(t *testing.T) {
	pair := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{})
	reads := serveCounting(pair.server)
	_, err := pair.client.InvokeWith(timeout(t), pair.lab.InstanceID(), pair.index(t, "make"), []any{int32(2), int32(3)},
		CallOptions{ReturnType: data.T.Tensor(data.T.F32, data.Free, 4), FunctionName: "make"})
	expectError(t, err, core.Exception, core.RuntimeException,
		"Return value of `make` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].")
	if reads.count.Load() != 0 {
		t.Fatal("a refused result was read")
	}
	noLeasesLeft(t, pair.client, pair.server)
}

// ---- argument admission -----------------------------------------------------------------------

func TestACallWaitsForAdmissionFirstComeFirstServed(t *testing.T) {
	pair := startLab(t, ServerConfig{LeaseConfig: LeaseConfig{MaximumArgumentLoad: 512}}, Config{InlineTensorLimit: 1})
	ctx := timeout(t)
	open := pair.node.lab.hold()
	defer open()
	first := async(func() (any, error) { return pair.lab.Invoke(ctx, "sum", counting(8, 8)) }) // 256 bytes
	eventually(t, func() bool { return pair.node.lab.callCount() == 1 })
	second := async(func() (any, error) { return pair.lab.Invoke(ctx, "sum", counting(8, 12)) }) // 384 bytes
	time.Sleep(50 * time.Millisecond)
	if second.isDone() || pair.node.lab.callCount() != 1 {
		t.Fatal("the second call did not wait for the first one's admission")
	}
	open()
	if v, err := first.wait(t); err != nil || !numberIs(v, triangle(64)) {
		t.Fatalf("the first call answered %v, %v", v, err)
	}
	if v, err := second.wait(t); err != nil || !numberIs(v, triangle(96)) {
		t.Fatalf("the second call answered %v, %v", v, err)
	}
	noLeasesLeft(t, pair.client, pair.server)
}

func TestACallThatWaitsForAdmissionLongerThanLeaseStallTimeoutIsAnsweredTimeout(t *testing.T) {
	pair := startLab(t, ServerConfig{LeaseConfig: LeaseConfig{MaximumArgumentLoad: 512, LeaseStallTimeout: 150 * time.Millisecond}},
		Config{InlineTensorLimit: 1})
	ctx := timeout(t)
	open := pair.node.lab.hold()
	defer open()
	first := async(func() (any, error) { return pair.lab.Invoke(ctx, "sum", counting(8, 8)) })
	eventually(t, func() bool { return pair.node.lab.callCount() == 1 })
	_, err := pair.lab.Invoke(ctx, "sum", counting(8, 12))
	expectError(t, err, core.Management, core.Timeout, "")
	open()
	if _, err := first.wait(t); err != nil {
		t.Fatal(err)
	}
	if pair.node.lab.callCount() != 1 {
		t.Fatal("the call that timed out ran")
	}
	noLeasesLeft(t, pair.client, pair.server)
}

// ---- result leases at the node ----------------------------------------------------------------

func TestAResultPastMaximumLeasedBytesOrMaximumLeasesIsRefused(t *testing.T) {
	pair := startLab(t, ServerConfig{InlineTensorLimit: 1, LeaseConfig: LeaseConfig{MaximumLeasedBytes: 100}}, Config{})
	ctx := timeout(t)
	_, err := pair.lab.Invoke(ctx, "make", int32(8), int32(8))
	expectError(t, err, core.Exception, core.ParserLimitExceeded, "")

	pair.server.SetLeaseSettings(LeaseSettings{MaximumLeases: 1, LeaseReadWindow: 4})
	v, err := pair.lab.InvokeLeased(ctx, "make", int32(2), int32(2))
	must(t, err)
	_, err = pair.lab.InvokeLeased(ctx, "make", int32(2), int32(2))
	expectError(t, err, core.Exception, core.ParserLimitExceeded, "1 more lease would take the connection past maximumLeases (1).")
	if pair.node.lab.callCount() != 3 {
		t.Fatalf("the functions ran %d times; a refused result has run", pair.node.lab.callCount())
	}
	v.(AnyTensorLease).Release()
	noLeasesLeft(t, pair.client, pair.server)
}

func TestAResultLeaseNobodyReadsEndsAtLeaseIdleTimeoutAndOnePassedBackStaysAlive(t *testing.T) {
	pair := startLab(t, ServerConfig{InlineTensorLimit: 1, LeaseConfig: LeaseConfig{LeaseIdleTimeout: 200 * time.Millisecond}}, Config{})
	ctx := timeout(t)
	forgotten, err := pair.lab.InvokeLeased(ctx, "make", int32(2), int32(2))
	must(t, err)
	kept, err := pair.lab.InvokeLeased(ctx, "make", int32(2), int32(3))
	must(t, err)
	handle := kept.(*TensorLease[float32])
	// Passed back more often than the timeout, and never read.
	for deadline := time.Now().Add(600 * time.Millisecond); time.Now().Before(deadline); time.Sleep(60 * time.Millisecond) {
		if v, err := pair.lab.Invoke(ctx, "sum", handle); err != nil || !numberIs(v, triangle(6)) {
			t.Fatalf("sum answered %v, %v", v, err)
		}
	}
	ended := forgotten.(AnyTensorLease)
	if code, ok := ended.EndCode(); !ended.IsEnded() || !ok || code != core.Timeout {
		t.Fatalf("the forgotten lease ended %v with %v", ended.IsEnded(), code)
	}
	if handle.IsEnded() {
		t.Fatal("a lease passed back to its owner ended")
	}
	region, err := handle.Region(ctx, []int{1, 0}, []int{1, 3})
	if err != nil || !reflect.DeepEqual(region.Data, []float32{3, 4, 5}) {
		t.Fatalf("the kept lease reads %v (%v)", region, err)
	}
	handle.Release()
	noLeasesLeft(t, pair.client, pair.server)
}

// ---- stalls, give-ups and closes --------------------------------------------------------------

func TestAStalledCallerIsAnsweredTimeoutAndLaterCallsProceed(t *testing.T) {
	pair := startLab(t, ServerConfig{LeaseConfig: LeaseConfig{LeaseStallTimeout: 150 * time.Millisecond}}, Config{InlineTensorLimit: 1})
	ctx := timeout(t)
	reads := serveCounting(pair.client)
	reads.drop.Store(true)
	_, err := pair.lab.Invoke(ctx, "sum", counting(4, 4))
	expectError(t, err, core.Management, core.Timeout, "")
	if pair.node.lab.callCount() != 0 {
		t.Fatal("the function ran without its argument")
	}
	reads.drop.Store(false)
	if v, err := pair.lab.Invoke(ctx, "sum", counting(4, 4)); err != nil || !numberIs(v, triangle(16)) {
		t.Fatalf("a later call answered %v, %v", v, err)
	}
	noLeasesLeft(t, pair.client, pair.server)
}

func TestACallerThatGivesUpWhileTheNodeLoadsStopsIt(t *testing.T) {
	pair := startLab(t, ServerConfig{}, Config{InlineTensorLimit: 1})
	reads := serveCounting(pair.client)
	reads.drop.Store(true)
	ctx, cancel := context.WithCancel(context.Background())
	call := async(func() (any, error) { return pair.lab.Invoke(ctx, "sum", counting(4, 4)) })
	eventually(t, func() bool { return pair.server.leases.outstandingReads() == 1 })
	cancel()
	if _, err := call.wait(t); !errors.Is(err, context.Canceled) {
		t.Fatalf("the call that gave up answered %v", err)
	}
	// LeaseEnded reaches the node, whose load fails at once; the function never runs.
	noLeasesLeft(t, pair.client, pair.server)
	time.Sleep(50 * time.Millisecond)
	if pair.node.lab.callCount() != 0 || pendingRequests(pair.client) != 0 {
		t.Fatal("the function ran after the caller gave up")
	}
}

func TestTheLeasesOfALeasedReplyToACallGivenUpAreReleased(t *testing.T) {
	// The idle timeout cannot be what ends the result lease here.
	pair := startLab(t, ServerConfig{InlineTensorLimit: 1, LeaseConfig: LeaseConfig{LeaseIdleTimeout: time.Hour}}, Config{})
	ids := allocated(pair.server)
	open := pair.node.lab.hold()
	ctx, cancel := context.WithCancel(context.Background())
	call := async(func() (any, error) { return pair.lab.Invoke(ctx, "make", int32(4), int32(4)) })
	eventually(t, func() bool { return pair.node.lab.callCount() == 1 })
	cancel()
	if _, err := call.wait(t); !errors.Is(err, context.Canceled) {
		t.Fatalf("the call that gave up answered %v", err)
	}
	open()
	// The node registers its result lease and replies Leased; the caller releases it.
	eventually(t, func() bool { return len(ids()) == 1 })
	noLeasesLeft(t, pair.client, pair.server)
}

func TestALeasedReplyTakenAsTheCallerGivesUpIsReleased(t *testing.T) {
	for _, leased := range []bool{true, false} {
		name := "loaded"
		if leased {
			name = "the handle API"
		}
		t.Run(name, func(t *testing.T) {
			pair := startLab(t, ServerConfig{InlineTensorLimit: 1, LeaseConfig: LeaseConfig{LeaseIdleTimeout: time.Hour}}, Config{})
			ids := allocated(pair.server)
			ctx, cancel := context.WithCancel(context.Background())
			gaveUp := make(chan struct{})
			// The reply is taken off the requests in progress; then the caller gives up, before
			// it is read.
			hooks(pair.client, func(l *leaseTables) {
				l.leasedReply = func() {
					cancel()
					<-gaveUp
				}
			})
			call := async(func() (any, error) {
				defer close(gaveUp)
				if leased {
					return pair.lab.InvokeLeased(ctx, "make", int32(4), int32(4))
				}
				return pair.lab.Invoke(ctx, "make", int32(4), int32(4))
			})
			if _, err := call.wait(t); !errors.Is(err, context.Canceled) {
				t.Fatalf("the call that gave up answered %v", err)
			}
			eventually(t, func() bool { return len(ids()) == 1 })
			noLeasesLeft(t, pair.client, pair.server)
		})
	}
}

func TestAHostedFunctionThatPanicsEndsItsCall(t *testing.T) {
	pair := startLab(t, ServerConfig{InlineTensorLimit: 1, LeaseConfig: LeaseConfig{LeaseIdleTimeout: time.Hour}},
		Config{InlineTensorLimit: 1})
	ctx := timeout(t)

	// A leased argument: admitted, held, loaded.
	_, err := pair.lab.Invoke(ctx, "boom", counting(8, 8))
	expectError(t, err, core.Exception, core.RuntimeException, "boom")
	if n := pair.server.leases.admittedArgumentLoad(); n != 0 {
		t.Fatalf("the node still admits %d bytes of argument load", n)
	}
	noLeasesLeft(t, pair.client, pair.server)

	// A lease returned to its owner: it is no longer named by the call.
	v, err := pair.lab.InvokeLeased(ctx, "make", int32(4), int32(4))
	must(t, err)
	handle := v.(*TensorLease[float32])
	_, err = pair.lab.Invoke(ctx, "boom", handle)
	expectError(t, err, core.Exception, core.RuntimeException, "boom")
	named := -1
	hooks(pair.server, func(l *leaseTables) {
		if lease := l.owned[handle.LeaseID()]; lease != nil {
			named = lease.namedBy
		}
	})
	if named != 0 {
		t.Fatalf("the lease returned to the call that panicked is named by %d calls", named)
	}
	handle.Release()
	noLeasesLeft(t, pair.client, pair.server)
}

func TestACallerThatGivesUpWhileAHandleOfAnotherConnectionLoadsFailsWithItsOwnError(t *testing.T) {
	first := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{})
	second := startLab(t, ServerConfig{}, Config{})
	v, err := first.lab.InvokeLeased(timeout(t), "make", int32(4), int32(8))
	must(t, err)
	handle := v.(*TensorLease[float32])
	serveCounting(first.server).drop.Store(true)
	ctx, cancel := context.WithCancel(context.Background())
	call := async(func() (any, error) { return second.lab.Invoke(ctx, "sum", handle) })
	eventually(t, func() bool { return first.client.leases.outstandingReads() > 0 })
	cancel()
	if _, err := call.wait(t); !errors.Is(err, context.Canceled) {
		t.Fatalf("the call that gave up while a handle loaded answered %v", err)
	}
	if second.node.lab.callCount() != 0 {
		t.Fatal("the function ran")
	}
	handle.Release()
}

func TestAConnectionThatClosesMidLoadEmptiesBothTables(t *testing.T) {
	t.Run("an argument", func(t *testing.T) {
		pair := startLab(t, ServerConfig{}, Config{InlineTensorLimit: 1})
		serveCounting(pair.client).drop.Store(true)
		call := async(func() (any, error) { return pair.lab.Invoke(context.Background(), "sum", counting(4, 4)) })
		eventually(t, func() bool { return pair.server.leases.outstandingReads() == 1 })
		pair.client.Close()
		expectError(t, func() error { _, err := call.wait(t); return err }(), core.Management, core.HostNotReachable, "")
		noLeasesLeft(t, pair.client, pair.server)
		time.Sleep(50 * time.Millisecond)
		if pair.node.lab.callCount() != 0 {
			t.Fatal("the function ran")
		}
	})
	t.Run("a result", func(t *testing.T) {
		pair := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{})
		serveCounting(pair.server).drop.Store(true)
		call := async(func() (any, error) { return pair.lab.Invoke(context.Background(), "make", int32(4), int32(4)) })
		eventually(t, func() bool { return pair.client.leases.outstandingReads() == 1 })
		pair.server.Close()
		if _, err := call.wait(t); err == nil {
			t.Fatal("a result whose connection closed mid-load resolved")
		}
		noLeasesLeft(t, pair.client, pair.server)
	})
}

func TestAHandleOfAClosedSessionFailsLocallyAndItsReleaseSendsNothing(t *testing.T) {
	first := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{})
	second := startLab(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	v, err := first.lab.InvokeLeased(ctx, "make", int32(2), int32(2))
	must(t, err)
	handle := v.(*TensorLease[float32])
	first.client.Close()
	eventually(t, handle.IsDead)
	_, err = second.lab.Invoke(ctx, "sum", handle)
	expectError(t, err, core.Management, core.TransferFailed, "Lease 1 belongs to a session that has closed.")
	_, err = handle.Region(ctx, []int{0, 0}, []int{1, 1})
	expectError(t, err, core.Management, core.TransferFailed, "Lease 1 belongs to a session that has closed.")
	handle.Release()
	if second.node.lab.callCount() != 0 {
		t.Fatal("a call with a dead handle was sent")
	}
}

func TestAResultThatResolvesAfterTheCallerHasGoneLeasesNothing(t *testing.T) {
	pair := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{})
	open := pair.node.lab.hold()
	call := async(func() (any, error) { return pair.lab.Invoke(context.Background(), "make", int32(4), int32(4)) })
	eventually(t, func() bool { return pair.node.lab.callCount() == 1 })
	allocations := allocated(pair.server)
	pair.client.Close()
	eventually(t, func() bool { return !pair.server.IsConnected() })
	open()
	if _, err := call.wait(t); err == nil {
		t.Fatal("the call resolved without its connection")
	}
	time.Sleep(50 * time.Millisecond)
	if len(allocations()) != 0 || pair.server.leases.ownedCount() != 0 {
		t.Fatalf("the node leased %v for a caller that has gone", allocations())
	}
}

// slowLabPair is two connections over a pipe whose writes are slow, each hosting a Lab.
func slowLabPair(t *testing.T, delay time.Duration) (opened, accepted *Connection, labs [2]*Lab) {
	t.Helper()
	ctx := context.Background()
	var connections [2]*Connection
	a, b := net.Pipe()
	ends := [2]net.Conn{a, b}
	for i := range connections {
		w := resource.NewWarehouse(layerRegistry(t))
		w.RegisterPermissions(security.AllowAll{})
		must(t, w.Put(ctx, "sys", resource.NewMemoryStore()))
		labs[i] = &Lab{}
		must(t, w.Put(ctx, "sys/lab", labs[i]))
		must(t, w.Open(ctx))
		connections[i] = NewConnection(Config{Warehouse: w, TensorChunkSize: 512})
	}
	opened, accepted = connections[0], connections[1]
	opened.direction, accepted.direction = dirInitiator, dirResponder
	for i, c := range connections {
		c.Assign(newStreamSocket(&slowTransport{conn: ends[i], buf: make([]byte, 64*1024), delay: delay}))
		hooks(c, func(l *leaseTables) { l.guardBound = 600 })
	}
	t.Cleanup(func() { opened.Close(); accepted.Close() })
	return opened, accepted, labs
}

func labFunction(lab *Lab, name string) (uint32, int) {
	for i, f := range resource.InstanceOf(lab).Type.Functions {
		if f.Name == name {
			return resource.InstanceOf(lab).ID, i
		}
	}
	return 0, -1
}

func TestCallsOverSlowSocketsCompleteInBothDirectionsAtOnce(t *testing.T) {
	opened, accepted, labs := slowLabPair(t, time.Millisecond)
	opened.SetInlineTensorLimit(1)
	accepted.SetInlineTensorLimit(1)
	ctx := timeout(t)
	x, y := counting(64, 32), counting(48, 32) // 8 and 6 KiB, 16 and 12 chunks of 512 bytes
	// Each loads the other's argument, then the other loads its result, while their replies wait.
	toAccepted := async(func() (any, error) {
		id, index := labFunction(labs[1], "echo")
		return opened.Invoke(ctx, id, index, x)
	})
	toOpened := async(func() (any, error) {
		id, index := labFunction(labs[0], "echo")
		return accepted.Invoke(ctx, id, index, y)
	})
	v, err := toAccepted.wait(t)
	must(t, err)
	sameTensor(t, "the echo of the side that opened", v, x)
	v, err = toOpened.wait(t)
	must(t, err)
	sameTensor(t, "the echo of the side that accepted", v, y)
	noLeasesLeft(t, opened, accepted)
}

// ---- replies that end a call wrongly ----------------------------------------------------------

func TestALeasedReplyToAStreamFailsItAndReleasesItsLeases(t *testing.T) {
	peer, _ := scripted(t)
	ctx := timeout(t)
	done := async(func() (any, error) {
		return peer.c.RequestWith(ctx, packet.InvokeFunction, RequestOptions{OnChunk: func(any) {}}, uint32(7), uint16(0), []any{}, nil)
	})
	id, _ := peer.next(packet.InvokeFunction)
	peer.feed(packet.ComposeReply(packet.ReplyStream, id, nil))
	head, _ := data.NewTensorHead(data.TruFloat32, 2, 3)
	lease, _ := data.NewLeaseRef(2, head) // the scripted side accepted the connection: the node's ids are even
	value, _, err := (&data.Composer{}).ComposeLeasedReply(lease, 0)
	must(t, err)
	peer.feed(packet.ComposeReply(packet.ReplyLeased, id, value))
	_, err = done.wait(t)
	expectError(t, err, core.Management, core.ParseError, "A Leased reply answers a call of a function that does not stream.")
	ended, err := data.NewParser(nil).ParseLeaseEnded(peer.notification(t, packet.LeaseEnded), 0)
	if err != nil || !reflect.DeepEqual(ended.Leases, []uint32{2}) {
		t.Fatalf("the reply's leases were released as %+v (%v)", ended, err)
	}
}

func TestALeasedReplyToAnUnknownCallbackIDReleasesItsLeases(t *testing.T) {
	peer, _ := scripted(t)
	head, _ := data.NewTensorHead(data.TruFloat32, 2, 3)
	first, _ := data.NewLeaseRef(2, head)
	second, _ := data.NewLeaseRef(4, head)
	value, _, err := (&data.Composer{}).ComposeLeasedReply(data.TypedTuple{
		Types:  []data.Tru{data.T.AnyTensor(data.T.F32), data.T.AnyTensor(data.T.F32)},
		Values: []any{first, second},
	}, 0)
	must(t, err)
	peer.feed(packet.ComposeReply(packet.ReplyLeased, 99, value))
	ended, err := data.NewParser(nil).ParseLeaseEnded(peer.notification(t, packet.LeaseEnded), 0)
	if err != nil || !reflect.DeepEqual(ended.Leases, []uint32{2, 4}) || ended.Code != nil {
		t.Fatalf("the reply's leases were released as %+v (%v)", ended, err)
	}
}

// ---- events -------------------------------------------------------------------------------------

func TestAnEventAConnectionsLimitsRefuseIsSkippedForItAlone(t *testing.T) {
	node := hostLab(t, ServerConfig{})
	ctx := timeout(t)
	small := DefaultParserConfig()
	small.MaximumAllocationSize = 1024
	var clients [2]*Connection
	var labs [2]*RemoteResource
	var got [2]recorder
	for i, parser := range []*ParserConfig{&small, nil} {
		c, err := Connect(ctx, node.tcp, Config{Parser: parser})
		must(t, err)
		t.Cleanup(c.Close)
		clients[i] = c
		labs[i], err = c.Get(ctx, "sys/lab")
		must(t, err)
		record := &got[i]
		_, err = labs[i].OnEvent(ctx, "ticks", func(v any) { record.add(v) })
		must(t, err)
	}
	eventually(t, func() bool { return len(node.server.Connections()) == 2 })
	var refusals []EventRefusal
	var mu sync.Mutex
	for _, c := range node.server.Connections() {
		c.OnEventRefused = func(r EventRefusal) { mu.Lock(); refusals = append(refusals, r); mu.Unlock() }
	}

	// 4 KiB: above the first client's allocation limit, not the second's.
	node.lab.Tick(1024)
	node.lab.Tick(4)
	eventually(t, func() bool { return len(got[0].get()) == 1 && len(got[1].get()) == 2 })
	sameTensor(t, "the small event", got[0].get()[0], counting(4))
	sameTensor(t, "the large event", got[1].get()[0], counting(1024))
	var sent, refused uint64
	for _, c := range node.server.Connections() {
		sent += c.Metrics().SentEvents
		refused += c.Metrics().RefusedEvents
	}
	mu.Lock()
	defer mu.Unlock()
	if sent != 3 || refused != 1 || len(refusals) != 1 || refusals[0].ResourceID != labs[0].InstanceID() {
		t.Fatalf("sent %d, refused %d: %+v", sent, refused, refusals)
	}
	if !clients[0].IsConnected() || !clients[1].IsConnected() {
		t.Fatal("a connection closed")
	}
}
