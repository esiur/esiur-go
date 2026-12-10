package ep

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/security"
)

// Cancelling a call with TerminateExecution (docs/call-deadline.md, "Cancel"): at the node,
// against a scripted caller whose packets are seen one by one; at the caller, against a scripted
// node; and both sides over TCP. Go has no streams and its resources export no static functions,
// so the tests of esiur-ts for those have nothing to run here.

// terminate feeds the node a TerminateExecution for call id and returns the request's id.
func (n *timedNode) terminate(id uint32) uint32 {
	n.t.Helper()
	return n.raw(packet.TerminateExecution, data.MustCompose(id))
}

// cancelled checks that call id is answered Cancelled.
func (n *timedNode) cancelled(id uint32) {
	n.t.Helper()
	n.refused(id, core.Cancelled, data.LeaseErrors.Cancelled)
}

// completed checks that request id is answered Completed.
func (n *timedNode) completed(id uint32) {
	n.t.Helper()
	if p := n.answer(id); p.Action != packet.ReplyCompleted {
		n.t.Fatalf("request %d was answered 0x%X", id, p.Action)
	}
}

// position is where the first reply to request id is among the packets the node sent; -1 for none.
func (n *timedNode) position(id uint32) int {
	n.mu.Lock()
	defer n.mu.Unlock()
	for i, p := range n.sent {
		if p.Method == packet.MethodReply && p.CallbackID == id {
			return i
		}
	}
	return -1
}

// inProgress is the number of calls the node has in progress.
func (n *timedNode) inProgress() int {
	h := n.c.hosted
	h.mu.Lock()
	defer h.mu.Unlock()
	return len(h.served)
}

// isCancelled reports whether ctx ended at a cancel: context.Canceled, the Cancelled error its
// cause.
func isCancelled(ctx context.Context) bool {
	var e *core.Error
	return errors.Is(ctx.Err(), context.Canceled) && errors.As(context.Cause(ctx), &e) &&
		e.Type == core.Management && e.Code == core.Cancelled && e.Message == data.LeaseErrors.Cancelled
}

// managers is a permissions manager that delays the calls (Execute) and refuses TerminateExecution
// as it is told.
type managers struct {
	delay           time.Duration
	judging         time.Duration
	refuseTerminate bool
}

func (m *managers) Applicable(_ any, _ *security.Session, action security.ActionType, _ any, _ any) security.Ruling {
	switch action {
	case security.ActionExecute:
		time.Sleep(m.delay)
	case security.ActionTerminateExecution:
		time.Sleep(m.judging)
		if m.refuseTerminate {
			return security.Denied
		}
	}
	return security.Allowed
}

func TestTheCodeOfACancelledCall(t *testing.T) {
	if core.Cancelled != 51 || core.Cancelled.String() != "Cancelled" || data.LeaseErrors.Cancelled != "The call was cancelled." {
		t.Fatalf("Cancelled is %d %q", core.Cancelled, core.Cancelled)
	}
}

// ---- the clock of a served call -------------------------------------------------------------

func TestAServedCallIsEndedOnceByACancelWhichItsDeadlineDoesNotEndAgain(t *testing.T) {
	var answers []*core.Error
	var done atomic.Int32
	served := newServedDeadline(func(ending *core.Error) { answers = append(answers, ending) })
	served.done = func() { done.Add(1) }
	served.start(250)
	ctx := served.ctx
	if !served.cancel() {
		t.Fatal("a call in progress was not cancelled")
	}
	if len(answers) != 1 || answers[0].Code != core.Cancelled || !served.pass() || done.Load() != 1 || !isCancelled(ctx) {
		t.Fatalf("a cancel answered %v, done %d times, the ctx ended with %v", answers, done.Load(), context.Cause(ctx))
	}
	served.mu.Lock()
	served.endsAt = time.Now()
	served.mu.Unlock()
	if served.cancel() || served.settle() || !served.pass() || len(answers) != 1 {
		t.Fatalf("a cancelled call was ended again: %v", answers)
	}
	served.end()
	if done.Load() != 1 {
		t.Fatalf("done ran %d times", done.Load())
	}

	// A deadline that passed by the clock, behind a late timer, wins over a cancel.
	late := newServedDeadline(func(ending *core.Error) { answers = append(answers, ending) })
	late.arrived = time.Now().Add(time.Hour)
	late.start(100)
	late.mu.Lock()
	late.endsAt = time.Now()
	late.mu.Unlock()
	if late.cancel() || len(answers) != 2 || answers[1].Code != core.DeadlineExceeded ||
		answers[1].Message != data.LeaseErrors.DeadlineExceeded(100) || isCancelled(late.ctx) {
		t.Fatalf("a cancel behind a deadline that passed answered %v", answers)
	}
	late.end()

	// One that was settled, as a call is when it is answered, is not cancelled; nor is one that
	// ended, without a deadline.
	settled := newServedDeadline(func(ending *core.Error) { answers = append(answers, ending) })
	settled.done = func() { done.Add(1) }
	if !settled.settle() || done.Load() != 2 || settled.cancel() {
		t.Fatal("a settled call was cancelled")
	}
	ended := newServedDeadline(func(ending *core.Error) { answers = append(answers, ending) })
	ended.end()
	if ended.cancel() || len(answers) != 2 || ended.ctx.Err() != nil {
		t.Fatalf("a call that ended was cancelled, or the ctx of a call without a deadline ended: %v", answers)
	}

	// A cancel and the result race: one of them answers, never both.
	for i := 0; i < 100; i++ {
		var raced atomic.Int32
		d := newServedDeadline(func(*core.Error) { raced.Add(1) })
		go d.cancel()
		if d.settle() {
			raced.Add(1)
		}
		eventually(t, func() bool { return raced.Load() > 0 })
		time.Sleep(time.Millisecond)
		if raced.Load() != 1 {
			t.Fatalf("a call was answered %d times", raced.Load())
		}
		d.end()
	}
}

// ---- the node ---------------------------------------------------------------------------------

func TestANodeCancelsARunningFunctionAnswersOnceThenTheRequestAndDropsTheLateResult(t *testing.T) {
	n := startTimed(t, Config{InlineTensorLimit: 1}, security.AllowAll{})
	ids := allocated(n.c)
	id := n.call("stubborn", nil)
	eventually(t, func() bool { return n.timed.runs() == 1 })
	ctx := n.timed.last()
	if ctx.Err() != nil || n.inProgress() != 1 {
		t.Fatalf("the ctx of a running call ended with %v; %d calls in progress", ctx.Err(), n.inProgress())
	}

	request := n.terminate(id)
	n.completed(request)
	n.cancelled(id)
	if !isCancelled(ctx) || ConnectionFrom(ctx) != n.c {
		t.Fatalf("the function's ctx ended with %v", context.Cause(ctx))
	}
	// The call is answered before the request.
	if n.position(id) > n.position(request) {
		t.Fatal("the request was answered before the call")
	}
	if n.inProgress() != 0 {
		t.Fatal("a cancelled call is still in progress")
	}

	close(n.timed.gate)
	n.once(id)
	if len(ids()) != 0 || n.c.leases.ownedCount() != 0 {
		t.Fatal("a late result was leased")
	}
	// A second one finds no call in progress.
	n.refused(n.terminate(id), core.NotAllowed, "")
}

func TestANodeStopsLoadingTheArgumentsOfACancelledCallAndDoesNotRunIt(t *testing.T) {
	n := startTimed(t, Config{}, security.AllowAll{})
	l := n.c.leases
	id := n.call("sum", nil, leasedHead(t, 2, 2, 3))
	eventually(t, func() bool { return l.outstandingReads() == 1 })
	n.completed(n.terminate(id))
	n.cancelled(id)
	eventually(t, func() bool { return l.outstandingReads() == 0 && l.heldCount() == 0 && l.admittedArgumentLoad() == 0 })
	n.once(id)
	if n.timed.runs() != 0 {
		t.Fatal("the function ran without its argument")
	}
}

func TestANodeTakesACancelledCallOutOfTheQueueForAdmissionAndTheNextGoesOn(t *testing.T) {
	for _, process := range []bool{false, true} {
		cfg := Config{LeaseConfig: LeaseConfig{MaximumArgumentLoad: 24}}
		if process {
			cfg = Config{}
		}
		n := startTimed(t, cfg, security.AllowAll{})
		if process {
			n.c.warehouse.SetMaximumArgumentLoad(24)
		}
		l := n.c.leases
		waiting := func() (count int) {
			hooks(n.c, func(l *leaseTables) { count = len(l.admissions) })
			return count
		}
		// The first call is admitted and loads for ever: nothing answers its read. The other two
		// wait, in the queue of the connection, or counted by it in that of the process.
		first := n.call("sum", nil, leasedHead(t, 2, 2, 3))
		eventually(t, func() bool { return l.outstandingReads() == 1 })
		second := n.call("sum", nil, leasedHead(t, 4, 2, 3))
		third := n.call("sum", nil, leasedHead(t, 6, 2, 3))
		if process {
			eventually(t, func() bool { return l.admittedArgumentLoad() == 72 && n.c.warehouse.ArgumentLoad() == 24 })
		} else {
			eventually(t, func() bool { return waiting() == 2 && l.admittedArgumentLoad() == 24 })
		}

		n.completed(n.terminate(second))
		n.cancelled(second)
		// It leaves its queue at once, and what was counted for it is given back.
		if process {
			eventually(t, func() bool { return l.admittedArgumentLoad() == 48 })
		} else {
			eventually(t, func() bool { return waiting() == 1 && l.admittedArgumentLoad() == 24 })
		}

		// The first ends too: the third is admitted, and loads.
		n.completed(n.terminate(first))
		n.cancelled(first)
		eventually(t, func() bool {
			return l.admittedArgumentLoad() == 24 && l.outstandingReads() == 1 && l.heldCount() == 1 && waiting() == 0
		})
		if process && n.c.warehouse.ArgumentLoad() != 24 {
			t.Fatalf("the process counts %d bytes", n.c.warehouse.ArgumentLoad())
		}
		n.once(second)
		if n.timed.runs() != 0 || len(n.replies(third)) != 0 {
			t.Fatal("a cancelled call ran, or the third was answered")
		}
	}
}

func TestANodeCancelsACallWhoseManagersDelayItWhichThenDoesNotRun(t *testing.T) {
	n := startTimed(t, Config{}, &managers{delay: 200 * time.Millisecond})
	id := n.call("quick", nil)
	time.Sleep(20 * time.Millisecond)
	n.completed(n.terminate(id))
	n.cancelled(id)
	time.Sleep(250 * time.Millisecond)
	n.once(id)
	if n.timed.runs() != 0 {
		t.Fatal("a cancelled call ran")
	}
}

func TestANodeAnswersNotAllowedForACallbackIDWithNoCallInProgress(t *testing.T) {
	n := startTimed(t, Config{}, security.AllowAll{})
	n.refused(n.terminate(99_999), core.NotAllowed, "")
	n.refused(n.raw(packet.TerminateExecution, data.MustCompose(int64(-1))), core.NotAllowed, "")
	n.refused(n.raw(packet.TerminateExecution, nil), core.ParseError, "")
	id := n.call("quick", nil)
	n.completed(id)
	n.refused(n.terminate(id), core.NotAllowed, "")
	n.once(id)
	if n.inProgress() != 0 {
		t.Fatal("an answered call is in progress")
	}
	// Nor does a TerminateExecution name the requests that are not calls.
	request := n.raw(packet.GetResourceIDByLink, data.MustCompose("sys/timed"))
	n.completed(request)
	n.refused(n.terminate(request), core.NotAllowed, "")
}

func TestANodeLeavesTheCallRunningWhenTheManagersRefuseTheRequest(t *testing.T) {
	n := startTimed(t, Config{}, &managers{refuseTerminate: true})
	id := n.call("wait", nil, int32(300))
	eventually(t, func() bool { return n.timed.runs() == 1 })
	n.refused(n.terminate(id), core.NotAllowed, "Permissions manager '*ep.managers' denied the operation.")
	if n.timed.last().Err() != nil {
		t.Fatal("a refused request ended the function's ctx")
	}
	n.completed(id)
	n.once(id)
}

func TestANodeAnswersACallOnceWhenItsDeadlinePassesWhileTheManagersJudgeTheRequest(t *testing.T) {
	n := startTimed(t, Config{}, &managers{judging: 500 * time.Millisecond})
	id := n.call("wait", ms(300), int32(10_000))
	eventually(t, func() bool { return n.timed.runs() == 1 })
	n.refused(n.terminate(id), core.NotAllowed, "")
	n.late(id, 300)
	n.once(id)
	if isCancelled(n.timed.last()) {
		t.Fatal("the function's ctx ended at a cancel")
	}
}

func TestANodeAnswersACallOnceWhenItIsCancelledBeforeItsDeadline(t *testing.T) {
	n := startTimed(t, Config{}, security.AllowAll{})
	id := n.call("stubborn", ms(150))
	eventually(t, func() bool { return n.timed.runs() == 1 })
	n.completed(n.terminate(id))
	n.cancelled(id)
	time.Sleep(250 * time.Millisecond)
	close(n.timed.gate)
	n.once(id)
	if ctx := n.timed.last(); !isCancelled(ctx) {
		t.Fatalf("the function's ctx ended with %v", context.Cause(ctx))
	}
}

func TestTheReadsOfACancelledFunctionStopAndItsHandlesEndWhenItReturns(t *testing.T) {
	n := startTimed(t, Config{}, security.AllowAll{})
	l := n.c.leases
	id := n.call("read", nil, leasedHead(t, 2, 2, 3))
	eventually(t, func() bool { return l.outstandingReads() == 1 })
	n.completed(n.terminate(id))
	n.cancelled(id)
	eventually(t, func() bool { return len(n.timed.failures()) == 1 })
	const stopped = "A read of lease 2 was stopped: the call has ended."
	expectError(t, n.timed.failures()[0], core.Management, core.TransferFailed, stopped)
	if l.outstandingReads() != 0 || l.heldCount() != 1 {
		t.Fatalf("%d reads are outstanding and %d leases held while the function runs", l.outstandingReads(), l.heldCount())
	}
	close(n.timed.gate)
	eventually(t, func() bool { return l.heldCount() == 0 })
	expectError(t, n.timed.failures()[1], core.Management, core.TransferFailed, stopped)
	n.once(id)
}

func TestAConnectionThatClosesLeavesNothingToCancel(t *testing.T) {
	n := startTimed(t, Config{}, security.AllowAll{})
	n.call("stubborn", nil)
	eventually(t, func() bool { return n.timed.runs() == 1 })
	n.c.NetworkClose(n.scriptedPeer)
	if n.inProgress() != 0 || n.timed.last().Err() != nil {
		t.Fatal("the calls of a closed connection can be cancelled, or were")
	}
	close(n.timed.gate)
}

// ---- the caller -------------------------------------------------------------------------------

// terminated waits for the TerminateExecution the connection sent and returns its id and the
// callback id it names.
func (s *scriptedPeer) terminated() (uint32, uint32) {
	s.t.Helper()
	id, value := s.sentValue(packet.TerminateExecution)
	named, err := data.NewParser(nil).Parse(value)
	must(s.t, err)
	n, ok := data.ToInt64(named)
	if !ok {
		s.t.Fatalf("TerminateExecution names %v", named)
	}
	return id, uint32(n)
}

func TestACallerThatCancelsFailsAtOnceAndSendsTerminateExecution(t *testing.T) {
	peer, _ := scripted(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	call := async(func() (any, error) { return peer.c.Invoke(ctx, 7, 2, "x") })
	id, deadline := peer.sentCall(packet.InvokeFunction)
	if deadline != nil {
		t.Fatal("a ctx without a deadline sent one")
	}
	at := time.Now()
	cancel()
	if _, err := call.wait(t); err != context.Canceled {
		t.Fatalf("a cancelled call failed with %v", err)
	}
	if took := time.Since(at); took > time.Second {
		t.Fatalf("the call failed after %v", took)
	}
	request, named := peer.terminated()
	if named != id {
		t.Fatalf("TerminateExecution names %d, not the call %d", named, id)
	}
	// NotAllowed from a node that cancels only streams, and the late reply, change nothing.
	peer.feed(packet.ComposeReply(packet.ReplyPermissionError, request, data.MustCompose([]any{int(core.NotAllowed), ""})))
	peer.reply(id, "late")
	if pendingRequests(peer.c) != 0 || peer.isClosed() || !peer.quiet() {
		t.Fatal("the cancel left something behind")
	}
	// The next call goes on.
	next := async(func() (any, error) { return peer.c.Invoke(untimed(t), 7, 2, "y") })
	id, _ = peer.sentCall(packet.InvokeFunction)
	peer.reply(id, "ok")
	if v, err := next.wait(t); err != nil || v != "ok" {
		t.Fatalf("the next call answered %v, %v", v, err)
	}
}

func TestACallerSendsNothingForACtxCancelledBeforeOrAfterTheCall(t *testing.T) {
	peer, _ := scripted(t)
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := peer.c.Invoke(cancelled, 7, 2); err != context.Canceled || !peer.quiet() {
		t.Fatalf("a call under a cancelled ctx failed with %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	call := async(func() (any, error) { return peer.c.Invoke(ctx, 7, 2) })
	id, _ := peer.sentCall(packet.InvokeFunction)
	peer.reply(id, "ok")
	if v, err := call.wait(t); err != nil || v != "ok" {
		t.Fatalf("the call answered %v, %v", v, err)
	}
	cancel()
	if !peer.quiet() || pendingRequests(peer.c) != 0 {
		t.Fatal("a cancel after the answer sent something")
	}
}

func TestACallerThatCancelsEndsItsArgumentLeasesFirst(t *testing.T) {
	peer, _ := scripted(t)
	peer.c.direction = dirInitiator
	peer.c.SetInlineTensorLimit(1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	call := async(func() (any, error) { return peer.c.Invoke(ctx, 7, 2, counting(2, 3)) })
	id, _ := peer.sentCall(packet.InvokeFunction)
	cancel()
	if _, err := call.wait(t); err != context.Canceled {
		t.Fatalf("the call failed with %v", err)
	}
	peer.notification(t, packet.LeaseEnded)
	if _, named := peer.terminated(); named != id {
		t.Fatalf("TerminateExecution names %d, not %d", named, id)
	}
	if peer.c.leases.ownedCount() != 0 {
		t.Fatal("an argument lease is left")
	}
}

func TestACallerCancelledWhileTheHandlesOfAnotherConnectionLoadSendsNothing(t *testing.T) {
	first := startLab(t, ServerConfig{InlineTensorLimit: 1}, Config{})
	handle, err := first.lab.InvokeLeased(timeout(t), "make", int32(2), int32(2))
	must(t, err)
	serveCounting(first.server).drop.Store(true)
	peer, _ := scripted(t)
	ctx, cancel := context.WithCancel(context.Background())
	call := async(func() (any, error) { return peer.c.Invoke(ctx, 7, 2, handle) })
	eventually(t, func() bool { return first.client.leases.outstandingReads() == 1 })
	cancel()
	if _, err := call.wait(t); err != context.Canceled || !peer.quiet() {
		t.Fatalf("a call cancelled while a handle loaded failed with %v", err)
	}
	if pendingRequests(peer.c) != 0 {
		t.Fatal("the call left something behind")
	}
}

func TestACallerCancelledWhileItsResultLoadsSendsNoTerminateExecution(t *testing.T) {
	peer, _ := scripted(t)
	peer.c.direction = dirInitiator
	ctx, cancel := context.WithCancel(context.Background())
	call := async(func() (any, error) { return peer.c.Invoke(ctx, 7, 2) })
	id, _ := peer.sentCall(packet.InvokeFunction)
	value, _, err := (&data.Composer{}).ComposeLeasedReply(leasedHead(t, 1, 1, 2), 1)
	must(t, err)
	peer.feed(packet.ComposeReply(packet.ReplyLeased, id, value))
	peer.sentValue(packet.GetLeaseRegion)
	cancel()
	if _, err := call.wait(t); err != context.Canceled {
		t.Fatalf("a call cancelled while its result loads failed with %v", err)
	}
	peer.notification(t, packet.LeaseEnded)
	if !peer.quiet() {
		t.Fatal("a call whose ending reply had arrived sent something more")
	}
}

func TestACallTheNodeAnswersCancelledIsContextCanceled(t *testing.T) {
	answered := func(ctx context.Context, action uint8, code core.ExceptionCode) error {
		peer, _ := scripted(t)
		call := async(func() (any, error) { return peer.c.Invoke(ctx, 7, 2) })
		id, _ := peer.sentCall(packet.InvokeFunction)
		peer.feed(packet.ComposeReply(action, id, data.MustCompose([]any{int(code), data.LeaseErrors.Cancelled})))
		_, err := call.wait(t)
		return err
	}
	// Cancelled by another request than this caller's: the node's error, and context.Canceled.
	for _, ctx := range []context.Context{untimed(t), within(t, 5*time.Second)} {
		err := answered(ctx, packet.ReplyPermissionError, core.Cancelled)
		expectError(t, err, core.Management, core.Cancelled, data.LeaseErrors.Cancelled)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("%v is not context.Canceled", err)
		}
	}
	if err := answered(untimed(t), packet.ReplyExecutionError, core.Cancelled); errors.Is(err, context.Canceled) {
		t.Fatalf("%v is context.Canceled", err)
	}
	// The ctx has ended: its own error.
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if err := (&callState{ctx: cancelled}).failure(callCancelled()); err != context.Canceled {
		t.Fatalf("the caller sees %v", err)
	}
}

// ---- both sides -------------------------------------------------------------------------------

func TestACallerThatCancelsStopsTheFunctionOfAGoNode(t *testing.T) {
	timed, remote := startTimedPair(t)
	ctx, cancel := context.WithCancel(context.Background())
	call := async(func() (any, error) { return remote.Invoke(ctx, "wait", int32(10_000)) })
	eventually(t, func() bool { return timed.runs() == 1 })
	cancel()
	if _, err := call.wait(t); err != context.Canceled {
		t.Fatalf("the call failed with %v", err)
	}
	eventually(t, func() bool { return isCancelled(timed.last()) })
	// The answer to the TerminateExecution arrives and is not waited for.
	eventually(t, func() bool { return pendingRequests(remote.conn) == 0 })
	if v, err := remote.Invoke(timeout(t), "quick"); err != nil || v != "quick" {
		t.Fatalf("a later call answered %v, %v", v, err)
	}
}
