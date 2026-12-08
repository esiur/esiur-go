package ep

import (
	"context"
	"fmt"
	"reflect"
	"testing"

	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/resource"
	"github.com/esiur/esiur-go/security"
)

// Tensors above the limits as arguments and return values between Go and a real esiur-ts peer
// (see interop_test.go for when these tests run), both ways: a pure Go client, which hosts
// nothing, calls an esiur-ts node, and an esiur-ts client calls a Go node.

func TestAPureGoClientLeasesArgumentsAndResultsWithAnEsiurTsNode(t *testing.T) {
	server := startTsServer(t)
	ctx := timeout(t)
	c, err := Connect(ctx, fmt.Sprintf("ws://127.0.0.1:%d", server.Port), Config{})
	must(t, err)
	defer c.Close()
	model, err := c.Get(ctx, "sys/model")
	must(t, err)
	reads := serveCounting(c)
	index := func(name string) int {
		f, err := model.TypeDef().FindFunction(name)
		if err != nil || f == nil {
			t.Fatalf("sys/model has no function %s", name)
		}
		return f.Index
	}

	// An 8 MiB argument, in the list form and in the map form: the node reads it in 1 MiB chunks.
	x := counting(2048, 1024)
	if v, err := model.Invoke(ctx, "sum", x); err != nil || !numberIs(v, triangle(2048*1024)) {
		t.Fatalf("sum answered %v, %v", v, err)
	}
	if v, err := c.InvokeIndexed(ctx, model.InstanceID(), index("sum"), map[uint8]any{0: x}); err != nil || !numberIs(v, triangle(2048*1024)) {
		t.Fatalf("sum with the map form answered %v, %v", v, err)
	}
	if reads.count.Load() != 16 {
		t.Fatalf("the client served %d reads", reads.count.Load())
	}

	// A 16 MiB result, loaded by the client.
	v, err := model.Invoke(ctx, "make", int32(4096), int32(1024))
	must(t, err)
	sameTensor(t, "the result", v, counting(4096, 1024))

	// An 8 MiB argument and its 8 MiB result.
	v, err = model.Invoke(ctx, "double", x)
	must(t, err)
	doubled := floats(t, v)
	for i, e := range x.Data {
		if doubled[i] != 2*e {
			t.Fatalf("element %d of the double is %v", i, doubled[i])
		}
	}

	// Two heads with an inline tensor between them.
	c.SetInlineTensorLimit(100)
	ids := allocated(c)
	if v, err := model.Invoke(ctx, "three", counting(8, 8), counting(2, 2), counting(10, 10)); err != nil ||
		!numberIs(v, triangle(64)+1000*triangle(4)+1_000_000*triangle(100)) {
		t.Fatalf("three answered %v, %v", v, err)
	}
	if got := ids(); len(got) != 2 || got[0]&1 != 0 || got[1] != got[0]+2 {
		t.Fatalf("the heads were leased as %v", got)
	}
	c.SetInlineTensorLimit(0)

	// A lease parameter of the node reads one region; a handle it returns is the client's tensor.
	before := reads.count.Load()
	if v, err := model.Invoke(ctx, "corner", x); err != nil || !numberIs(v, 1025+1026) {
		t.Fatalf("corner answered %v, %v", v, err)
	}
	if reads.count.Load() != before+1 {
		t.Fatalf("the node read %d regions", reads.count.Load()-before)
	}
	if v, err := model.Invoke(ctx, "keep", x); err != nil || v != any(x) || reads.count.Load() != before+1 {
		t.Fatalf("keep answered %T, %v; want the client's own tensor, read nothing", v, err)
	}

	// The handle API: a 16 MiB result read in part, then returned to its owner, then released.
	v, err = model.InvokeLeased(ctx, "make", int32(4096), int32(1024))
	must(t, err)
	handle, ok := v.(*TensorLease[float32])
	if !ok || handle.LeaseID()&1 != 1 || handle.Head().String() != "Tensor<Float32>[4096,1024]" {
		t.Fatalf("the handle API answered %#v", v)
	}
	region, err := handle.Region(ctx, []int{1, 0}, []int{2, 4})
	if err != nil || !reflect.DeepEqual(region.Data, []float32{1024, 1025, 1026, 1027, 2048, 2049, 2050, 2051}) {
		t.Fatalf("the region is %v (%v)", region, err)
	}
	before = reads.count.Load()
	if v, err := model.Invoke(ctx, "sum", handle); err != nil || !numberIs(v, triangle(4096*1024)) || reads.count.Load() != before {
		t.Fatalf("sum of a handle returned to its owner answered %v, %v", v, err)
	}
	if handle.IsLoaded() || handle.IsEnded() {
		t.Fatal("a handle returned to its owner was loaded or ended")
	}
	handle.Release()
	noLeasesLeft(t, c)
}

// TsLab is the functions of a Lab an esiur-ts client calls. It has no function of a record: an
// esiur-ts client fetches the TypeDef of each record a template names, and this node serves the
// TypeDefs of resources alone.
type TsLab struct {
	resource.Base
	lab *Lab
}

func (l *TsLab) Sum(x *data.Tensor[float32]) float64 { return l.lab.Sum(x) }
func (l *TsLab) Make(rows, columns int32) *data.Tensor[float32] {
	return l.lab.Make(rows, columns)
}
func (l *TsLab) Echo(x *data.Tensor[float32]) *data.Tensor[float32] { return l.lab.Echo(x) }
func (l *TsLab) Three(a, b, c *data.Tensor[float32]) float64        { return l.lab.Three(a, b, c) }
func (l *TsLab) Corner(ctx context.Context, x *TensorLease[float32]) (float64, error) {
	return l.lab.Corner(ctx, x)
}
func (l *TsLab) Keep(x *TensorLease[float32]) *TensorLease[float32] { return l.lab.Keep(x) }

// hostTsLab is a node that hosts a TsLab at sys/lab.
func hostTsLab(t *testing.T, cfg ServerConfig) *labNode {
	t.Helper()
	ctx := context.Background()
	w := resource.NewWarehouse(data.NewTypeRegistry())
	w.RegisterPermissions(security.AllowAll{})
	must(t, w.Put(ctx, "sys", resource.NewMemoryStore()))
	n := &labNode{hostedNode: &hostedNode{warehouse: w}, lab: &Lab{}}
	must(t, w.Put(ctx, "sys/lab", &TsLab{lab: n.lab}))
	must(t, w.Open(ctx))
	n.server = NewServer(w, cfg)
	ws, err := n.server.ListenWebSocket("127.0.0.1:0")
	must(t, err)
	n.ws = "ws://" + ws.String()
	t.Cleanup(func() { n.server.Close() })
	return n
}

// tsLeaseClient runs tools/ts-test-client.mjs with {leases} against a node hosting a Lab. The
// client stays connected after its report until a line is written to its stdin.
func tsLeaseClient(t *testing.T, node *labNode, options map[string]any) (map[string]any, *nodeProcess) {
	t.Helper()
	options["leases"] = true
	client := runTsClient(t, portOf(node.ws), options)
	report := client.next(t)
	if report["phase"] != "leases" {
		t.Fatalf("the client reported %v", report)
	}
	return report, client
}

func TestAnEsiurTsClientLeasesArgumentsAndResultsWithAGoNode(t *testing.T) {
	tsRoot(t)
	node := hostTsLab(t, ServerConfig{})
	report, client := tsLeaseClient(t, node, map[string]any{})
	check := func(key string, want any) {
		t.Helper()
		if !reflect.DeepEqual(report[key], want) {
			t.Errorf("%s = %#v, want %#v", key, report[key], want)
		}
	}
	check("error", nil)
	check("sum", triangle(2048*1024))
	check("sumIndexed", triangle(2048*1024))
	check("make", map[string]any{"shape": []any{float64(4096), float64(1024)}, "counting": true})
	check("echo", true)
	check("three", triangle(64)+1000*triangle(4)+1_000_000*triangle(100))
	check("corner", float64(1025+1026))
	check("keep", true)
	check("handle", "Tensor<Float32>[4096,1024]")
	check("handleOdd", true)
	check("region", []any{float64(1024), float64(1025), float64(1026), float64(1027)})
	check("returned", triangle(4096*1024))
	check("released", true)
	// The node holds nothing while the client is still connected: every lease of the client's
	// calls ended with them, and the LeaseEnded of the handle the client released ended the
	// result lease. A closed connection, whose tables are emptied, proves nothing.
	eventually(t, func() bool {
		connections := node.server.Connections()
		if len(connections) != 1 {
			t.Fatalf("the client's connection closed before the node's tables were checked")
		}
		l := connections[0].leases
		return l.ownedCount() == 0 && l.heldCount() == 0 && l.outstandingReads() == 0
	})
	fmt.Fprintln(client.stdin, "go")
	// sum twice, make, echo, three, corner, keep, make for the handle and sum of the handle.
	if n := node.lab.callCount(); n != 9 {
		t.Fatalf("the lab ran %d calls", n)
	}
}
