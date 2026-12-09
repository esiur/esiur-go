package ep

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/security"
)

// The deadlines of calls (docs/call-deadline.md) with a real esiur-ts peer (see interop_test.go for
// when these tests run), both ways.

func TestAGoCallerAndAnEsiurTsNodeKeepADeadline(t *testing.T) {
	server := startTsServerWith(t, map[string]any{"inlineTensorLimit": 1})
	c, err := Connect(timeout(t), fmt.Sprintf("ws://127.0.0.1:%d", server.Port), Config{InlineTensorLimit: 1})
	must(t, err)
	defer c.Close()
	timed, err := c.Get(timeout(t), "sys/timed")
	must(t, err)
	model, err := c.Get(timeout(t), "sys/model")
	must(t, err)
	index := func(name string) int {
		f, err := timed.TypeDef().FindFunction(name)
		must(t, err)
		return f.Index
	}
	calls := func() (entries []map[string]any) {
		v, err := timed.Invoke(untimed(t), "report")
		must(t, err)
		must(t, json.Unmarshal([]byte(v.(string)), &entries))
		return entries
	}

	// In time, with leases before the deadline and without.
	if v, err := timed.Invoke(within(t, 5*time.Second), "wait", int32(1)); err != nil || v != "waited" {
		t.Fatalf("a call in time answered %v, %v", v, err)
	}
	if v, err := model.Invoke(within(t, 5*time.Second), "sum", counting(4, 4)); err != nil || !numberIs(v, triangle(16)) {
		t.Fatalf("a call with a leased argument answered %v, %v", v, err)
	}
	if left, _ := calls()[0]["timeLeft"].(float64); left <= 0 || left > 5000 {
		t.Fatalf("the node had %v ms left of 5 s", calls()[0]["timeLeft"])
	}

	// Past it: the caller gives up, and the node's function is told.
	if _, err := timed.Invoke(within(t, 300*time.Millisecond), "wait", int32(10_000)); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("a call past its deadline failed with %v", err)
	}
	eventually(t, func() bool { e := calls(); return len(e) == 2 && numberIs(e[1]["code"], 50) })

	// The node's own answers, to a caller without a clock.
	raw := func(name string, deadline uint32, args ...any) error {
		value, _, err := c.Composer().ComposeCallRequestWithin([]any{timed.InstanceID(), uint16(index(name))}, args, 0, &deadline)
		must(t, err)
		_, err = rawCall(untimed(t), c, packet.InvokeFunction, value)
		return err
	}
	expectError(t, raw("wait", 0, int32(1)), core.Management, core.DeadlineExceeded, "The deadline of 0 ms passed.")
	expectError(t, raw("wait", 100, int32(10_000)), core.Management, core.DeadlineExceeded, "The deadline of 100 ms passed.")
	expectError(t, raw("stubborn", 100, int32(300)), core.Management, core.DeadlineExceeded, "The deadline of 100 ms passed.")
	// A late result is dropped, and the connection goes on.
	eventually(t, func() bool { return len(calls()) == 4 })
	noLeasesLeft(t, c)
	_, err = rawCall(untimed(t), c, packet.InvokeFunction, data.MustCompose([]any{timed.InstanceID(), uint16(0), []any{}, nil, "250"}))
	expectError(t, err, core.Management, core.ParseError, data.LeaseErrors.Deadline)
}

func TestAnEsiurTsCallerAndAGoNodeKeepADeadline(t *testing.T) {
	tsRoot(t)
	timed, w := hostTimed(t, security.AllowAll{})
	server := NewServer(w, ServerConfig{})
	ws, err := server.ListenWebSocket("127.0.0.1:0")
	must(t, err)
	t.Cleanup(func() { server.Close() })
	client := runTsClient(t, portOf("ws://"+ws.String()), map[string]any{"deadlines": true})
	report := client.next(t)
	passed := func(milliseconds uint32) []any {
		return []any{float64(core.Management), float64(core.DeadlineExceeded), data.LeaseErrors.DeadlineExceeded(milliseconds)}
	}
	for key, want := range map[string]any{
		"error":     nil,
		"inTime":    "waited",
		"passed":    passed(300),
		"none":      passed(0),
		"atTheNode": passed(150),
		"onArrival": passed(0),
		"refused":   []any{float64(core.Management), float64(core.ParseError), data.LeaseErrors.Deadline},
		"leased":    float64(15),
		"after":     "quick",
	} {
		if !reflect.DeepEqual(report[key], want) {
			t.Errorf("%s = %#v, want %#v", key, report[key], want)
		}
	}
	// What ran: wait in time, wait past its deadline twice, sum and quick.
	timed.mu.Lock()
	ctxs := append([]context.Context{}, timed.ctxs...)
	timed.mu.Unlock()
	if len(ctxs) != 5 {
		t.Fatalf("%d functions ran", len(ctxs))
	}
	for i, ended := range []error{context.Canceled, context.DeadlineExceeded, context.DeadlineExceeded, context.Canceled, nil} {
		eventually(t, func() bool { return ctxs[i].Err() == ended })
		if _, ok := ctxs[i].Deadline(); ok != (ended != nil) {
			t.Errorf("call %d had a deadline: %v", i, ok)
		}
	}
	fmt.Fprintln(client.stdin, "go")
}
