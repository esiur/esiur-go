package ep

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"runtime"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/security"
)

// The deadlines of calls (docs/call-deadline.md) at the caller, against a scripted node, and both
// sides over TCP. The deadline of a call is that of its ctx.

// sentCall waits for the next call the connection sent and returns its id and its Deadline.
func (s *scriptedPeer) sentCall(action uint8) (uint32, *uint32) {
	s.t.Helper()
	id, value := s.sentValue(action)
	targets, _ := packet.CallTargetCount(action)
	read, err := data.NewParser(nil).ParseCallValue(value, 0, targets, s.c.ownLeaseParity())
	must(s.t, err)
	return id, read.Deadline
}

// fixedDeadline is a ctx with a deadline and no timer.
type fixedDeadline struct {
	context.Context
	at time.Time
}

func (f fixedDeadline) Deadline() (time.Time, bool) { return f.at, true }

func leftOf(left time.Duration) fixedDeadline {
	return fixedDeadline{context.Background(), time.Now().Add(left)}
}

func TestACallSendsWhatIsLeftOfTheDeadlineOfItsCtx(t *testing.T) {
	peer, _ := scripted(t)
	calls := []struct {
		action uint8
		call   func(ctx context.Context) (any, error)
	}{
		{packet.InvokeFunction, func(ctx context.Context) (any, error) { return peer.c.Invoke(ctx, 7, 2, "x") }},
		{packet.InvokeFunction, func(ctx context.Context) (any, error) {
			return peer.c.InvokeIndexed(ctx, 7, 2, map[uint8]any{0: "x"})
		}},
		{packet.InvokeFunction, func(ctx context.Context) (any, error) { return peer.c.InvokeLeased(ctx, 7, 2) }},
		{packet.StaticCall, func(ctx context.Context) (any, error) { return peer.c.StaticCall(ctx, 1, 2) }},
		{packet.StaticCall, func(ctx context.Context) (any, error) { return peer.c.StaticCallLeased(ctx, 1, 2) }},
		{packet.ProcedureCall, func(ctx context.Context) (any, error) { return peer.c.ProcedureCall(ctx, "train") }},
	}
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	past, cancelPast := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancelPast()
	for i, c := range calls {
		// None, 5 s, and more than a request can carry.
		for _, left := range []time.Duration{0, 5 * time.Second, 30 * 24 * time.Hour} {
			ctx := untimed(t)
			if left > 0 {
				ctx = within(t, left)
			}
			done := async(func() (any, error) { return c.call(ctx) })
			id, deadline := peer.sentCall(c.action)
			if sends := left == 5*time.Second; sends != (deadline != nil) {
				t.Fatalf("call %d with %v left sends a deadline: %v", i, left, deadline != nil)
			} else if sends && (*deadline > 5000 || *deadline < 3000) {
				t.Fatalf("call %d sent %d ms of 5 s", i, *deadline)
			}
			peer.reply(id, "ok")
			if v, err := done.wait(t); err != nil || v != "ok" {
				t.Fatalf("call %d answered %v, %v", i, v, err)
			}
		}
		// A ctx that has ended sends nothing.
		for _, ctx := range []context.Context{cancelled, past} {
			if _, err := c.call(ctx); err == nil || err != ctx.Err() {
				t.Fatalf("call %d under a ctx that ended failed with %v", i, err)
			}
		}
	}
	if !peer.quiet() {
		t.Fatal("a call under a ctx that ended was sent")
	}
}

func TestWhatIsLeftIsRoundedUpAndJudgedByTheClock(t *testing.T) {
	for _, c := range []struct {
		left           time.Duration
		least, highest uint32
	}{
		{time.Hour, 3_599_000, 3_600_000},
		{time.Hour + time.Nanosecond, 3_599_000, 3_600_001},
		{data.MaximumCallDeadline * time.Millisecond, data.MaximumCallDeadline - 1000, data.MaximumCallDeadline},
	} {
		if deadline, err := deadlineOf(leftOf(c.left)); err != nil || deadline == nil || *deadline < c.least || *deadline > c.highest {
			t.Fatalf("%v is sent as %v (%v)", c.left, deadline, err)
		}
	}
	// Rounded up: what is sent is never less than what is left.
	for i := 0; i < 1000; i++ {
		ctx := leftOf(time.Second + time.Duration(i)*time.Microsecond)
		deadline, err := deadlineOf(ctx)
		must(t, err)
		if left := time.Until(ctx.at); time.Duration(*deadline)*time.Millisecond < left {
			t.Fatalf("%v is sent as %d ms", left, *deadline)
		}
	}
	if deadline, err := deadlineOf(leftOf((data.MaximumCallDeadline + 60_000) * time.Millisecond)); err != nil || deadline != nil {
		t.Fatalf("a deadline above the bound is sent as %v (%v)", deadline, err)
	}
	// A ctx whose own timer is late.
	peer, _ := scripted(t)
	if _, err := peer.c.Invoke(leftOf(-time.Nanosecond), 7, 2); err != context.DeadlineExceeded || !peer.quiet() {
		t.Fatalf("a call past its deadline failed with %v", err)
	}
}

func TestTheWaitForAHandleOfAnotherConnectionCounts(t *testing.T) {
	first := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{})
	handle := func() any {
		v, err := first.lab.InvokeLeased(timeout(t), "make", int32(2), int32(2))
		must(t, err)
		return v
	}
	one, two := handle(), handle()
	hooks(first.server, func(l *leaseTables) {
		l.send = func(message []byte) error {
			time.AfterFunc(200*time.Millisecond, func() { _ = first.server.Send(message) })
			return nil
		}
	})
	peer, _ := scripted(t)
	done := async(func() (any, error) { return peer.c.Invoke(within(t, 5*time.Second), 7, 2, one) })
	id, deadline := peer.sentCall(packet.InvokeFunction)
	if deadline == nil || *deadline > 4810 || *deadline < 2000 {
		t.Fatalf("after a wait of 200 ms, the call sent %v of 5 s", deadline)
	}
	peer.reply(id, nil)
	_, err := done.wait(t)
	must(t, err)

	// A deadline that passes meanwhile sends nothing.
	serveCounting(first.server).drop.Store(true)
	if _, err := peer.c.Invoke(within(t, 60*time.Millisecond), 7, 2, two); err != context.DeadlineExceeded || !peer.quiet() {
		t.Fatalf("a call whose deadline passed while a handle loaded failed with %v", err)
	}
	if peer.c.leases.ownedCount() != 0 || pendingRequests(peer.c) != 0 {
		t.Fatal("the call left something behind")
	}
}

func TestACallerGivesUpOnTimeAgainstANodeThatIgnoresTheDeadline(t *testing.T) {
	peer, _ := scripted(t)
	peer.c.direction = dirInitiator
	peer.c.SetInlineTensorLimit(1)
	start := time.Now()
	ctx := within(t, 100*time.Millisecond)
	call := async(func() (any, error) { return peer.c.Invoke(ctx, 7, 2, counting(2, 3)) })
	id, deadline := peer.sentCall(packet.InvokeFunction)
	if deadline == nil || *deadline > 100 {
		t.Fatalf("the call sent %v", deadline)
	}
	if _, err := call.wait(t); err != context.DeadlineExceeded || err != ctx.Err() {
		t.Fatalf("the call failed with %v", err)
	}
	if took := time.Since(start); took < 100*time.Millisecond || took > 3*time.Second {
		t.Fatalf("the caller gave up after %v", took)
	}
	// Its argument lease ends with LeaseEnded, and a late reply is one to an unknown id.
	peer.notification(t, packet.LeaseEnded)
	peer.reply(id, "late")
	if peer.c.leases.ownedCount() != 0 || pendingRequests(peer.c) != 0 || peer.isClosed() {
		t.Fatal("the call left something behind")
	}
}

func TestTheLoadOfALeasedResultCountsAndSendsNoDeadline(t *testing.T) {
	peer, _ := scripted(t)
	peer.c.direction = dirInitiator
	ctx := within(t, 300*time.Millisecond)
	call := async(func() (any, error) { return peer.c.Invoke(ctx, 7, 2) })
	id, _ := peer.sentCall(packet.InvokeFunction)
	value, _, err := (&data.Composer{}).ComposeLeasedReply(leasedHead(t, 1, 1, 2), 1)
	must(t, err)
	peer.feed(packet.ComposeReply(packet.ReplyLeased, id, value))
	_, read := peer.sentValue(packet.GetLeaseRegion)
	want, err := data.ComposeLeaseRegionRequest(1, []int{0, 0}, []int{1, 2})
	must(t, err)
	if !bytes.Equal(read, want) {
		t.Fatalf("the read of the result is %x, want %x", read, want)
	}
	if _, err := call.wait(t); err != context.DeadlineExceeded {
		t.Fatalf("a call whose result loads past its deadline failed with %v", err)
	}
	peer.notification(t, packet.LeaseEnded)
	if peer.c.leases.heldCount() != 0 || peer.c.leases.outstandingReads() != 0 {
		t.Fatal("the load goes on")
	}
}

func TestNoOtherRequestUnderTheCtxSendsADeadline(t *testing.T) {
	peer, _ := scripted(t)
	for action, args := range map[uint8][]any{
		packet.SetProperty:         {int64(7), uint16(0), "x"},
		packet.AttachResource:      {int64(7)},
		packet.GetResourceIDByLink: {"sys/x"},
	} {
		sent := func(ctx context.Context) []byte {
			done := async(func() (any, error) { return peer.c.Request(ctx, action, args...) })
			id, value := peer.sentValue(action)
			peer.reply(id, nil)
			done.wait(t)
			return value
		}
		if with, without := sent(within(t, 5*time.Second)), sent(untimed(t)); !bytes.Equal(with, without) {
			t.Fatalf("request 0x%02X is %x under a deadline and %x without", action, with, without)
		}
	}
}

func TestANodeThatAnswersJustBeforeTheCtxEndsGivesTheErrorOfTheCtx(t *testing.T) {
	answered := func(ctx context.Context, action uint8, code core.ExceptionCode) error {
		peer, _ := scripted(t)
		call := async(func() (any, error) { return peer.c.Invoke(ctx, 7, 2) })
		id, _ := peer.sentCall(packet.InvokeFunction)
		peer.feed(packet.ComposeReply(action, id, data.MustCompose([]any{int(code), "The deadline of 250 ms passed."})))
		_, err := call.wait(t)
		return err
	}
	// The ctx has not ended yet: the error is the node's and the ctx's.
	err := answered(within(t, 5*time.Second), packet.ReplyPermissionError, core.DeadlineExceeded)
	expectError(t, err, core.Management, core.DeadlineExceeded, "The deadline of 250 ms passed.")
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("%v is not context.DeadlineExceeded", err)
	}

	// It is the node's alone when no deadline was sent, and any other error stays as it is.
	for _, ctx := range []context.Context{untimed(t), within(t, 30*24*time.Hour)} {
		err := answered(ctx, packet.ReplyPermissionError, core.DeadlineExceeded)
		expectError(t, err, core.Management, core.DeadlineExceeded, "")
		if errors.Is(err, context.DeadlineExceeded) {
			t.Fatal("the deadline of a ctx that sent none passed")
		}
	}
	for action, code := range map[uint8]core.ExceptionCode{
		packet.ReplyPermissionError: core.Timeout, packet.ReplyExecutionError: core.DeadlineExceeded,
	} {
		if err := answered(within(t, 5*time.Second), action, code); errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("%v is the ctx's", err)
		}
	}

	// The ctx has ended, or is due to by the clock: its own error.
	node := core.ManagementError(core.DeadlineExceeded, "The deadline of 250 ms passed.")
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	for _, c := range []struct {
		ctx  context.Context
		want error
	}{{leftOf(-time.Second), context.DeadlineExceeded}, {cancelled, context.Canceled}} {
		if err := (&callState{ctx: c.ctx, deadline: true}).failure(node); err != c.want {
			t.Fatalf("the caller sees %v, want %v", err, c.want)
		}
	}
}

// ---- both sides -----------------------------------------------------------------------------

func TestTheArgumentsOfARunningFunctionAreItsOwnUntilItReturns(t *testing.T) {
	pair := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{InlineTensorLimit: 1})
	ids := allocated(pair.server)
	open := pair.node.lab.hold()
	defer open()
	ctx := within(t, time.Second)
	call := async(func() (any, error) { return pair.lab.Invoke(ctx, "echo", counting(8, 8)) })
	eventually(t, func() bool { return pair.node.lab.callCount() == 1 })
	if _, err := call.wait(t); err != context.DeadlineExceeded {
		t.Fatalf("the call that ran past its deadline failed with %v", err)
	}
	time.Sleep(100 * time.Millisecond)
	if n := pair.server.leases.admittedArgumentLoad(); n != 256 {
		t.Fatalf("%d bytes are admitted while the function runs", n)
	}
	open()
	eventually(t, func() bool { return pair.server.leases.admittedArgumentLoad() == 0 })
	noLeasesLeft(t, pair.client, pair.server)
	if len(ids()) != 0 {
		t.Fatal("the late result was leased")
	}
}

func startTimedPair(t *testing.T) (*Timed, *RemoteResource) {
	t.Helper()
	timed, w := hostTimed(t, security.AllowAll{})
	server := NewServer(w, ServerConfig{})
	tcp, err := server.ListenTCP("127.0.0.1:0")
	must(t, err)
	t.Cleanup(func() { server.Close() })
	client, err := Connect(timeout(t), "tcp://"+tcp.String(), Config{})
	must(t, err)
	t.Cleanup(client.Close)
	remote, err := client.Get(timeout(t), "sys/timed")
	must(t, err)
	return timed, remote
}

func TestCallersAlwaysSeeTheErrorOfTheirCtxAtTheDeadline(t *testing.T) {
	_, remote := startTimedPair(t)
	// The caller's timer and the node's answer come close together, in either order.
	calls := make([]*settled[any], 100)
	for i := range calls {
		ctx := within(t, time.Duration(50+i)*time.Millisecond)
		calls[i] = async(func() (any, error) { return remote.Invoke(ctx, "wait", int32(10_000)) })
	}
	for _, call := range calls {
		if _, err := call.wait(t); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("a call past its deadline failed with %v", err)
		}
	}
	if v, err := remote.Invoke(timeout(t), "quick"); err != nil || v != "quick" {
		t.Fatalf("a later call answered %v, %v", v, err)
	}
}

func TestCallsWithDeadlinesLeaveNoTimerAndNoGoroutine(t *testing.T) {
	timed, remote := startTimedPair(t)
	_, err := remote.Invoke(untimed(t), "quick")
	must(t, err)
	before := runtime.NumGoroutine()
	call := func(left time.Duration, want error, name string, args ...any) *settled[any] {
		return async(func() (any, error) {
			ctx, cancel := context.WithTimeout(context.Background(), left)
			defer cancel()
			if _, err := remote.Invoke(ctx, name, args...); !errors.Is(err, want) {
				return nil, fmt.Errorf("%s answered %v, want %v", name, err, want)
			}
			return nil, nil
		})
	}
	var calls []*settled[any]
	for i := 0; i < 50; i++ {
		calls = append(calls, call(time.Hour, nil, "quick"),
			call(200*time.Millisecond, context.DeadlineExceeded, "wait", int32(10_000)))
	}
	for _, c := range calls {
		_, err := c.wait(t)
		must(t, err)
	}
	// The ctx of every call with a deadline has ended, so its timer is stopped.
	eventually(t, func() bool {
		timed.mu.Lock()
		defer timed.mu.Unlock()
		for _, ctx := range timed.ctxs {
			if _, ok := ctx.Deadline(); ok && ctx.Err() == nil {
				return false
			}
		}
		return len(timed.ctxs) > 50
	})
	eventually(t, func() bool { return runtime.NumGoroutine() <= before })
}
