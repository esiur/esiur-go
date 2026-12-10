package ep

import (
	"context"
	"errors"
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

// The deadlines of calls (docs/call-deadline.md) at the node, against a scripted caller whose
// packets are seen one by one. The caller's side is in deadline_caller_test.go.

// untimed is a ctx without a deadline, which ends with the test.
func untimed(t *testing.T) context.Context {
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	return ctx
}

func within(t *testing.T, d time.Duration) context.Context {
	ctx, cancel := context.WithTimeout(context.Background(), d)
	t.Cleanup(cancel)
	return ctx
}

// Timed has functions that take their time.
type Timed struct {
	resource.Base
	mu   sync.Mutex
	ctxs []context.Context
	errs []error
	// gate holds Stubborn and Read until it is closed.
	gate chan struct{}
	// handle is what Give returns.
	handle any
}

func (r *Timed) enter(ctx context.Context) {
	r.mu.Lock()
	r.ctxs = append(r.ctxs, ctx)
	r.mu.Unlock()
}

func (r *Timed) runs() int { r.mu.Lock(); defer r.mu.Unlock(); return len(r.ctxs) }

// last is the ctx of the last call.
func (r *Timed) last() context.Context {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.ctxs[len(r.ctxs)-1]
}

func (r *Timed) failed(err error) { r.mu.Lock(); r.errs = append(r.errs, err); r.mu.Unlock() }

func (r *Timed) failures() []error {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]error{}, r.errs...)
}

// Quick returns at once.
func (r *Timed) Quick(ctx context.Context) string { r.enter(ctx); return "quick" }

// Wait waits milliseconds, or fails with the error of its ctx.
func (r *Timed) Wait(ctx context.Context, milliseconds int32) (string, error) {
	r.enter(ctx)
	select {
	case <-time.After(time.Duration(milliseconds) * time.Millisecond):
		return "waited", nil
	case <-ctx.Done():
		return "", ctx.Err()
	}
}

// Stubborn ignores its ctx; its result is a tensor.
func (r *Timed) Stubborn(ctx context.Context) *data.Tensor[float32] {
	r.enter(ctx)
	<-r.gate
	return counting(4, 4)
}

// Break panics at the end of its ctx.
func (r *Timed) Break(ctx context.Context) {
	r.enter(ctx)
	<-ctx.Done()
	panic("broken")
}

// Read loads its argument as if it had no ctx, and reads it again at the gate.
func (r *Timed) Read(ctx context.Context, x *TensorLease[float32]) float64 {
	r.enter(ctx)
	_, err := x.Load(context.Background(), nil)
	r.failed(err)
	<-r.gate
	_, err = x.Region(context.Background(), []int{0, 0}, []int{1, 1})
	r.failed(err)
	return 0
}

// Sum loads its argument before it runs.
func (r *Timed) Sum(ctx context.Context, x *data.Tensor[float32]) float64 {
	r.enter(ctx)
	return sumOf(x)
}

// Take takes anything.
func (r *Timed) Take(ctx context.Context, x any) string { r.enter(ctx); return "took" }

// Give returns handle.
func (r *Timed) Give(ctx context.Context) any { r.enter(ctx); return r.handle }

// hostTimed is a warehouse with a Timed at sys/timed.
func hostTimed(t *testing.T, permissions security.PermissionsManager) (*Timed, *resource.Warehouse) {
	t.Helper()
	ctx := context.Background()
	timed := &Timed{gate: make(chan struct{})}
	w := resource.NewWarehouse(nil)
	w.RegisterPermissions(permissions)
	must(t, w.Put(ctx, "sys", resource.NewMemoryStore()))
	must(t, w.Put(ctx, "sys/timed", timed))
	must(t, w.Open(ctx))
	return timed, w
}

// timedNode is a node that hosts a Timed, whose caller is a script.
type timedNode struct {
	*scriptedPeer
	timed *Timed
	calls uint32
}

func startTimed(t *testing.T, cfg Config, permissions security.PermissionsManager) *timedNode {
	t.Helper()
	timed, w := hostTimed(t, permissions)
	cfg.Warehouse = w
	peer, _ := scripted(t)
	c := NewConnection(cfg)
	c.direction = dirResponder
	c.authenticated.Store(true)
	peer.c = c
	c.Assign(peer)
	t.Cleanup(func() { c.NetworkClose(peer) })
	return &timedNode{scriptedPeer: peer, timed: timed}
}

func (n *timedNode) target(name string) []any {
	n.t.Helper()
	instance := resource.InstanceOf(n.timed)
	for i, f := range instance.Type.Functions {
		if f.Name == name {
			return []any{instance.ID, uint16(i)}
		}
	}
	n.t.Fatalf("Timed has no function %s", name)
	return nil
}

func ms(milliseconds uint32) *uint32 { return &milliseconds }

// raw feeds the node a request and returns its callback id.
func (n *timedNode) raw(action uint8, value []byte) uint32 {
	n.t.Helper()
	n.calls++
	n.feed(packet.ComposeRequest(action, n.calls, value))
	return n.calls
}

// call feeds the node a call of a function with a deadline, nil for none.
func (n *timedNode) call(name string, deadline *uint32, args ...any) uint32 {
	n.t.Helper()
	value, _, err := (&data.Composer{}).ComposeCallRequestWithin(n.target(name), argsList(args), 0, deadline)
	must(n.t, err)
	return n.raw(packet.InvokeFunction, value)
}

// replies are the replies to call id so far.
func (n *timedNode) replies(id uint32) (found []packet.Packet) {
	n.mu.Lock()
	defer n.mu.Unlock()
	for _, p := range n.sent {
		if p.Method == packet.MethodReply && p.CallbackID == id {
			found = append(found, p)
		}
	}
	return found
}

// answer waits for the answer to call id.
func (n *timedNode) answer(id uint32) packet.Packet {
	n.t.Helper()
	eventually(n.t, func() bool { return len(n.replies(id)) > 0 })
	return n.replies(id)[0]
}

// refused checks that call id is answered with a management error.
func (n *timedNode) refused(id uint32, code core.ExceptionCode, message string) {
	n.t.Helper()
	p := n.answer(id)
	value, err := n.c.Decode(p.Tdu)
	must(n.t, err)
	gotCode, gotMessage := errorFields(value)
	if p.Action != packet.ReplyPermissionError || gotCode != code || (message != "" && gotMessage != message) {
		n.t.Fatalf("call %d was answered 0x%X %v %q, want %v %q", id, p.Action, gotCode, gotMessage, code, message)
	}
}

// late checks that call id is answered by its deadline.
func (n *timedNode) late(id, milliseconds uint32) {
	n.t.Helper()
	n.refused(id, core.DeadlineExceeded, data.LeaseErrors.DeadlineExceeded(milliseconds))
}

// once checks that call id was answered once and stays so.
func (n *timedNode) once(id uint32) {
	n.t.Helper()
	time.Sleep(50 * time.Millisecond)
	if got := len(n.replies(id)); got != 1 {
		n.t.Fatalf("call %d was answered %d times", id, got)
	}
}

func leasedHead(t *testing.T, id uint32, shape ...int) *data.LeaseRef {
	t.Helper()
	head, err := data.NewTensorHead(data.TruFloat32, shape...)
	must(t, err)
	ref, err := data.NewLeaseRef(id, head)
	must(t, err)
	return ref
}

// votes is a permissions manager that votes after a delay.
type votes struct {
	delay  time.Duration
	ruling security.Ruling
	asked  *atomic.Int32
}

func (v votes) Applicable(any, *security.Session, security.ActionType, any, any) security.Ruling {
	if v.asked != nil {
		v.asked.Add(1)
	}
	time.Sleep(v.delay)
	return v.ruling
}

func TestTheCodeOfACallPastItsDeadline(t *testing.T) {
	if core.DeadlineExceeded != 50 || core.DeadlineExceeded.String() != "DeadlineExceeded" {
		t.Fatalf("DeadlineExceeded is %d", core.DeadlineExceeded)
	}
}

func TestADeadlineOf0IsAnsweredOnArrival(t *testing.T) {
	n := startTimed(t, Config{}, security.AllowAll{})
	target := n.target("quick")
	request := func(items ...any) []byte { return data.MustCompose(items) }

	n.late(n.call("quick", ms(0)), 0)
	// Before the target is looked up, and before the arguments are read.
	n.late(n.raw(packet.InvokeFunction, request(uint32(999), uint16(0), []any{}, nil, uint8(0))), 0)
	n.late(n.raw(packet.InvokeFunction, request(target[0], uint16(99), []any{}, nil, uint8(0))), 0)
	n.late(n.raw(packet.InvokeFunction, request(target[0], target[1], "x", nil, uint8(0))), 0)
	n.late(n.raw(packet.StaticCall, request(uint64(1), uint16(0), []any{}, nil, uint8(0))), 0)

	// What is wrong with Leases, or with the deadline itself, comes before it.
	n.refused(n.raw(packet.InvokeFunction, request(target[0], target[1], []any{}, []uint32{}, uint8(0))),
		core.ParseError, data.LeaseErrors.LeasesEmpty)
	for _, none := range []any{int8(-1), uint32(1 << 31), "250", true, 250.5} {
		n.refused(n.raw(packet.InvokeFunction, request(uint32(999), target[1], "x", nil, none)),
			core.ParseError, data.LeaseErrors.Deadline)
	}
	// With time left, a request is answered as it is without a deadline.
	n.refused(n.raw(packet.StaticCall, request(uint64(1), uint16(0), []any{}, nil, uint16(9000))), core.MethodNotFound, "")
	for id := uint32(1); id <= n.calls; id++ {
		if got := len(n.replies(id)); got != 1 {
			t.Fatalf("request %d was answered %d times", id, got)
		}
	}
	if n.timed.runs() != 0 {
		t.Fatal("a call whose deadline had passed was run")
	}

	// Nor is a manager asked.
	asked := &atomic.Int32{}
	denied := startTimed(t, Config{}, votes{ruling: security.Denied, asked: asked})
	denied.late(denied.call("quick", ms(0)), 0)
	time.Sleep(20 * time.Millisecond)
	if asked.Load() != 0 {
		t.Fatal("a manager was asked about a call whose deadline had passed")
	}
	denied.refused(denied.call("quick", ms(9000)), core.InvokeDenied, "")
}

func TestACallAManagerDelaysPastItsDeadlineIsNotRun(t *testing.T) {
	n := startTimed(t, Config{}, votes{delay: 100 * time.Millisecond, ruling: security.Allowed})
	id := n.call("quick", ms(20))
	n.late(id, 20)
	time.Sleep(100 * time.Millisecond)
	n.once(id)
	if n.timed.runs() != 0 {
		t.Fatal("the function ran after its deadline")
	}
}

func TestACallThatWaitsForAdmissionPastItsDeadlineIsNotRun(t *testing.T) {
	n := startTimed(t, Config{LeaseConfig: LeaseConfig{MaximumArgumentLoad: 24}}, security.AllowAll{})
	l := n.c.leases
	// The first call is admitted and loads for ever: nothing answers its read.
	first := n.call("sum", nil, leasedHead(t, 2, 2, 3))
	eventually(t, func() bool { return l.admittedArgumentLoad() == 24 })
	id := n.call("sum", ms(60), leasedHead(t, 4, 2, 3))
	n.late(id, 60)
	n.once(id)
	waiting := -1
	hooks(n.c, func(l *leaseTables) { waiting = len(l.admissions) })
	if waiting != 0 || l.admittedArgumentLoad() != 24 || l.heldCount() != 1 || n.timed.runs() != 0 || len(n.replies(first)) != 0 {
		t.Fatalf("%d calls wait, %d bytes are admitted, %d leases held, %d calls ran",
			waiting, l.admittedArgumentLoad(), l.heldCount(), n.timed.runs())
	}
}

func TestACallThatLoadsPastItsDeadlineStopsAndIsNotRun(t *testing.T) {
	n := startTimed(t, Config{}, security.AllowAll{})
	l := n.c.leases
	id := n.call("sum", ms(150), leasedHead(t, 2, 2, 3))
	eventually(t, func() bool { return l.outstandingReads() == 1 })
	n.late(id, 150)
	eventually(t, func() bool { return l.outstandingReads() == 0 && l.heldCount() == 0 && l.admittedArgumentLoad() == 0 })
	n.once(id)
	if n.timed.runs() != 0 {
		t.Fatal("the function ran without its argument")
	}
}

func TestARunningFunctionIsToldAndItsLateResultIsDropped(t *testing.T) {
	n := startTimed(t, Config{InlineTensorLimit: 1}, security.AllowAll{})
	ids := allocated(n.c)
	id := n.call("stubborn", ms(150))
	eventually(t, func() bool { return n.timed.runs() == 1 })
	ctx := n.timed.last()
	if at, ok := ctx.Deadline(); !ok || time.Until(at) > 150*time.Millisecond {
		t.Fatalf("the function's ctx ends at %v (%v)", at, ok)
	}
	<-ctx.Done()
	if !errors.Is(context.Cause(ctx), context.DeadlineExceeded) || ConnectionFrom(ctx) != n.c {
		t.Fatalf("the function's ctx ended with %v", context.Cause(ctx))
	}
	// The answer does not wait for a function that runs on.
	n.late(id, 150)
	close(n.timed.gate)
	n.once(id)
	if len(ids()) != 0 || n.c.leases.ownedCount() != 0 {
		t.Fatal("a late result was leased")
	}
}

func TestAResultThatLoadsPastItsDeadlineIsDropped(t *testing.T) {
	// A handle of another connection, whose reads are never answered.
	other := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{})
	handle, err := other.lab.InvokeLeased(timeout(t), "make", int32(2), int32(2))
	must(t, err)
	serveCounting(other.server).drop.Store(true)

	n := startTimed(t, Config{}, security.AllowAll{})
	n.timed.handle = handle
	id := n.call("give", ms(100))
	eventually(t, func() bool { return other.client.leases.outstandingReads() == 1 })
	n.late(id, 100)
	n.once(id)
}

func TestAFunctionThatFailsOrPanicsAtItsDeadlineIsAnsweredByTheDeadlineOnce(t *testing.T) {
	n := startTimed(t, Config{}, security.AllowAll{})
	waits := n.call("wait", ms(60), int32(10_000)) // returns ctx.Err()
	breaks := n.call("break", ms(60))
	n.late(waits, 60)
	n.late(breaks, 60)
	n.once(waits)
	n.once(breaks)
}

func TestTheReadsOfARunningFunctionStopAtItsDeadlineAndItsHandlesEndWithIt(t *testing.T) {
	n := startTimed(t, Config{}, security.AllowAll{})
	l := n.c.leases
	id := n.call("read", ms(150), leasedHead(t, 2, 2, 3))
	eventually(t, func() bool { return l.outstandingReads() == 1 })
	n.late(id, 150)
	eventually(t, func() bool { return len(n.timed.failures()) == 1 })
	const stopped = "A read of lease 2 was stopped: the call has ended."
	expectError(t, n.timed.failures()[0], core.Management, core.TransferFailed, stopped)
	if l.outstandingReads() != 0 || l.heldCount() != 1 {
		t.Fatalf("%d reads are outstanding and %d leases held while the function runs", l.outstandingReads(), l.heldCount())
	}
	close(n.timed.gate)
	eventually(t, func() bool { return l.heldCount() == 0 })
	// Nothing more is read for a call that is over.
	expectError(t, n.timed.failures()[1], core.Management, core.TransferFailed, stopped)
	n.once(id)
}

func TestAResultBeforeTheDeadlineIsTheAnswer(t *testing.T) {
	n := startTimed(t, Config{}, security.AllowAll{})
	id := n.call("wait", ms(400), int32(150))
	if p := n.answer(id); p.Action != packet.ReplyCompleted {
		t.Fatalf("the call was answered 0x%X", p.Action)
	}
	// The call's ctx ends with it, so its timer is not left behind.
	ctx := n.timed.last()
	eventually(t, func() bool { return ctx.Err() != nil })
	if err := ctx.Err(); err != context.Canceled {
		t.Fatalf("the ctx of a call that returned ended with %v", err)
	}
	time.Sleep(350 * time.Millisecond)
	n.once(id)

	// A call without a deadline has none, and its ctx never ends.
	id = n.call("quick", nil)
	n.answer(id)
	n.once(id)
	if _, ok := n.timed.last().Deadline(); ok || n.timed.last().Err() != nil {
		t.Fatal("the ctx of a call without a deadline has one, or ended")
	}
}

func TestAConnectionThatClosesLeavesItsFunctionsTheirDeadline(t *testing.T) {
	n := startTimed(t, Config{}, security.AllowAll{})
	id := n.call("stubborn", ms(300))
	eventually(t, func() bool { return n.timed.runs() == 1 })
	ctx := n.timed.last()
	n.c.NetworkClose(n.scriptedPeer)
	if ctx.Err() != nil {
		t.Fatal("the close ended the ctx of a running function")
	}
	select {
	case <-ctx.Done():
	case <-time.After(5 * time.Second):
		t.Fatal("the deadline did not end the ctx")
	}
	close(n.timed.gate)
	time.Sleep(50 * time.Millisecond)
	if len(n.replies(id)) != 0 {
		t.Fatal("a call whose connection closed was answered")
	}
}

// Lateness is judged by the clock: a result is late even if the timer has not fired.
func TestALateTimerLetsNoLateResultThrough(t *testing.T) {
	var answers atomic.Int32
	start := func(arrived time.Time) *servedDeadline {
		d := newServedDeadline(func(ending *core.Error) {
			if ending.Code != core.DeadlineExceeded || ending.Message != data.LeaseErrors.DeadlineExceeded(30) {
				t.Errorf("answered %v for a deadline of 30 ms", ending)
			}
			answers.Add(1)
		})
		d.arrived = arrived
		d.start(30)
		return d
	}
	check := func(what string, ok bool, want int32) {
		t.Helper()
		if !ok || answers.Load() != want {
			t.Fatalf("%s: %v, with %d answers", what, ok, answers.Load())
		}
	}

	// A deadline far off, and then past without a timer that said so.
	d := start(time.Now().Add(time.Hour))
	check("before the deadline", !d.pass(), 0)
	d.endsAt = time.Now()
	check("after it", !d.settle() && d.pass() && !d.settle(), 1)
	d.end()
	// The clock starts as the request arrives: time spent before its deadline is read counts.
	d = start(time.Now().Add(-40 * time.Millisecond))
	check("a deadline that passed before it was read", !d.settle(), 2)
	d.end()

	// Settled in time, or ended, a call is not answered by its deadline.
	settled, ended := start(time.Now().Add(time.Hour)), start(time.Now().Add(time.Hour))
	check("a result in time", settled.settle(), 2)
	ended.end()
	settled.endsAt, ended.endsAt = time.Now(), time.Now()
	check("a deadline after the result", !settled.pass() && settled.settle(), 2)
	check("a deadline after the end", !ended.pass(), 2)
	settled.end()

	// The result and the deadline race: one of them answers, never both.
	for i := 0; i < 100; i++ {
		var raced atomic.Int32
		d := newServedDeadline(func(*core.Error) { raced.Add(1) })
		d.start(1)
		time.Sleep(time.Millisecond)
		if d.settle() {
			raced.Add(1)
		}
		d.end()
		eventually(t, func() bool { return raced.Load() > 0 })
		if raced.Load() != 1 {
			t.Fatalf("a call was answered %d times", raced.Load())
		}
	}
}
