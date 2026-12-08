package ep

import (
	"fmt"
	"reflect"
	"sync/atomic"
	"testing"

	"github.com/esiur/esiur-go/packet"
)

// The lease tables of a Go connection against a real esiur-ts peer (see interop_test.go for when
// these tests run): a Go client that owns an argument lease serves its reads at the connection
// level, with no warehouse, to an esiur-ts node that loads it before it runs the function.

func TestAnEsiurTsNodeLoadsAnArgumentLeaseAGoClientServes(t *testing.T) {
	server := startTsServer(t)
	ctx := timeout(t)
	c, err := Connect(ctx, fmt.Sprintf("ws://127.0.0.1:%d", server.Port), Config{})
	must(t, err)
	defer c.Close()
	model, err := c.Get(ctx, "sys/model")
	must(t, err)
	double, err := model.typeDef.FindFunction("double")
	must(t, err)

	// 2.5 MiB: the node reads it in three chunks of at most 1 MiB.
	tensor := counting(640, 1024)
	call := &struct{ name string }{"double"}
	ids := register(t, c, call, tensor)
	var served atomic.Int32
	hooks(c, func(l *leaseTables) {
		l.send = func(message []byte) error {
			served.Add(1)
			return c.Send(message)
		}
	})
	ref, err := c.leases.ownedLeaseRef(ids[0])
	must(t, err)
	value, leases, err := c.Composer().ComposeCallRequest([]any{model.InstanceID(), uint16(double.Index)}, []any{ref}, c.ownLeaseParity())
	if err != nil || !reflect.DeepEqual(leases, ids) {
		t.Fatalf("the call names %v (%v)", leases, err)
	}
	p := &pending{done: make(chan reply, 1), resolve: true}
	id, err := c.startComposed(packet.InvokeFunction, p, value)
	must(t, err)
	result, err := c.await(ctx, id, p)
	if ended := c.leases.endCallLeases(call, false); !reflect.DeepEqual(ended, ids) {
		t.Fatalf("the call's end ended %v", ended)
	}
	must(t, err)
	doubled := floats(t, result)
	if len(doubled) != len(tensor.Data) {
		t.Fatalf("the node answered %d elements", len(doubled))
	}
	for i, v := range tensor.Data {
		if doubled[i] != 2*v {
			t.Fatalf("element %d is %v, want %v", i, doubled[i], 2*v)
		}
	}
	if served.Load() != 3 {
		t.Fatalf("the client served %d reads", served.Load())
	}
	if c.leases.ownedCount() != 0 || c.leases.waitingReads() != 0 {
		t.Fatal("the lease outlived its call")
	}
}
