package ep

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/security"
)

// Cancelling calls (docs/call-deadline.md, "Cancel") with a real esiur-ts peer, both ways (see
// interop_test.go for when these tests run), and with an esiur-dotnet node (see
// dotnet_interop_test.go).

// sendUnwatched sends a call whose value is composed as given and that this side never cancels;
// its answer is read from the returned pending.
func sendUnwatched(t *testing.T, c *Connection, value []byte) (uint32, *pending) {
	t.Helper()
	p := &pending{done: make(chan reply, 1), resolve: true}
	id, err := c.startComposed(packet.InvokeFunction, p, value)
	must(t, err)
	return id, p
}

// answerOf waits for the answer p takes.
func answerOf(t *testing.T, p *pending) reply {
	t.Helper()
	select {
	case r := <-p.done:
		return r
	case <-time.After(10 * time.Second):
		t.Fatal("the call was not answered")
	}
	return reply{}
}

func TestAGoCallerCancelsACallOfAnEsiurTsNode(t *testing.T) {
	server := startTsServerWith(t, map[string]any{})
	c, err := Connect(timeout(t), fmt.Sprintf("ws://127.0.0.1:%d", server.Port), Config{})
	must(t, err)
	defer c.Close()
	timed, err := c.Get(timeout(t), "sys/timed")
	must(t, err)
	calls := func() (entries []map[string]any) {
		v, err := timed.Invoke(untimed(t), "report")
		must(t, err)
		must(t, json.Unmarshal([]byte(v.(string)), &entries))
		return entries
	}

	// The caller cancels: the call fails at once, and the node's function is told Cancelled.
	ctx, cancel := context.WithCancel(context.Background())
	call := async(func() (any, error) { return timed.Invoke(ctx, "wait", int32(10_000)) })
	eventually(t, func() bool { return len(calls()) == 1 })
	at := time.Now()
	cancel()
	if _, err := call.wait(t); err != context.Canceled {
		t.Fatalf("a cancelled call failed with %v", err)
	}
	if took := time.Since(at); took > time.Second {
		t.Fatalf("the call failed after %v", took)
	}
	eventually(t, func() bool { return numberIs(calls()[0]["code"], float64(core.Cancelled)) })
	// The TerminateExecution is answered, and nobody waits for it.
	eventually(t, func() bool { return pendingRequests(c) == 0 })

	// The node's own answers, to a call this side does not cancel itself.
	wait, err := timed.TypeDef().FindFunction("wait")
	must(t, err)
	value, _, err := c.Composer().ComposeCallRequestWithin([]any{timed.InstanceID(), uint16(wait.Index)}, []any{int32(10_000)}, 0, nil)
	must(t, err)
	id, p := sendUnwatched(t, c, value)
	eventually(t, func() bool { return len(calls()) == 2 })
	if v, err := c.Request(timeout(t), packet.TerminateExecution, id); err != nil || v != nil {
		t.Fatalf("TerminateExecution answered %v, %v", v, err)
	}
	expectError(t, answerOf(t, p).err, core.Management, core.Cancelled, data.LeaseErrors.Cancelled)
	_, err = c.Request(timeout(t), packet.TerminateExecution, id)
	expectError(t, err, core.Management, core.NotAllowed, "")
	eventually(t, func() bool { return numberIs(calls()[1]["code"], float64(core.Cancelled)) })
	if v, err := timed.Invoke(timeout(t), "wait", int32(1)); err != nil || v != "waited" {
		t.Fatalf("a later call answered %v, %v", v, err)
	}
}

func TestAnEsiurTsCallerCancelsACallOfAGoNode(t *testing.T) {
	tsRoot(t)
	timed, w := hostTimed(t, security.AllowAll{})
	server := NewServer(w, ServerConfig{})
	ws, err := server.ListenWebSocket("127.0.0.1:0")
	must(t, err)
	t.Cleanup(func() { server.Close() })
	client := runTsClient(t, portOf("ws://"+ws.String()), map[string]any{"cancels": true})
	report := client.next(t)
	cancelled := []any{float64(core.Management), float64(core.Cancelled), data.LeaseErrors.Cancelled}
	for key, want := range map[string]any{
		"error":      nil,
		"cancelled":  cancelled,
		"atOnce":     true,
		"terminated": "completed",
		"raw":        cancelled,
		"after":      "quick",
	} {
		if !reflect.DeepEqual(report[key], want) {
			t.Errorf("%s = %#v, want %#v", key, report[key], want)
		}
	}
	if again, _ := report["again"].([]any); len(again) < 2 || again[0] != float64(core.Management) || again[1] != float64(core.NotAllowed) {
		t.Errorf("a second TerminateExecution was answered %#v", report["again"])
	}
	// What ran: wait twice, both cancelled, then quick.
	timed.mu.Lock()
	ctxs := append([]context.Context{}, timed.ctxs...)
	timed.mu.Unlock()
	if len(ctxs) != 3 {
		t.Fatalf("%d functions ran", len(ctxs))
	}
	for i := range 2 {
		eventually(t, func() bool { return isCancelled(ctxs[i]) })
	}
	if ctxs[2].Err() != nil {
		t.Fatal("the ctx of a call that was not cancelled ended")
	}
	fmt.Fprintln(client.stdin, "go")
}

// An esiur-dotnet node hosts sys/deadline (interop/DeadlineProbe.cs), whose Slow counts in
// Cancelled when its call is cancelled. The .NET port of the cancel is written in parallel: until
// it lands this test fails, as a node that cancels only streams runs the call on.
func TestGoClientCancelsACallOfAnEsiurDotnetNode(t *testing.T) {
	endpoint := startDotnetNode(t)
	c, err := Connect(within(t, 60*time.Second), endpoint, Config{})
	must(t, err)
	defer c.Close()
	probe, err := c.Get(timeout(t), "sys/deadline")
	must(t, err)
	number := func(name string) int64 {
		t.Helper()
		v, err := probe.Invoke(untimed(t), memberOf(t, probe, name))
		must(t, err)
		n, ok := data.ToInt64(v)
		if !ok {
			t.Fatalf("%s answered %v", name, v)
		}
		return n
	}
	started, cancelled := number("Started"), number("Cancelled")
	counts := func(ran, stopped int64) {
		t.Helper()
		eventually(t, func() bool { return number("Started") == started+ran && number("Cancelled") == cancelled+stopped })
	}

	// The caller cancels: the call fails at once, and the node's function is told.
	ctx, cancel := context.WithCancel(context.Background())
	slow := memberOf(t, probe, "Slow")
	call := async(func() (any, error) { return probe.Invoke(ctx, slow, int32(30_000)) })
	eventually(t, func() bool { return number("Started") == started+1 })
	cancel()
	if _, err := call.wait(t); err != context.Canceled {
		t.Fatalf("a cancelled call failed with %v", err)
	}
	counts(1, 1)

	// The node's own answers, to a call this side does not cancel itself.
	function, err := probe.TypeDef().FindFunction(slow)
	must(t, err)
	value, _, err := c.Composer().ComposeCallRequestWithin([]any{probe.InstanceID(), uint16(function.Index)}, []any{int32(30_000)}, 0, nil)
	must(t, err)
	id, p := sendUnwatched(t, c, value)
	eventually(t, func() bool { return number("Started") == started+2 })
	if v, err := c.Request(timeout(t), packet.TerminateExecution, id); err != nil || v != nil {
		t.Fatalf("TerminateExecution answered %v, %v", v, err)
	}
	expectError(t, answerOf(t, p).err, core.Management, core.Cancelled, data.LeaseErrors.Cancelled)
	counts(2, 2)
}
