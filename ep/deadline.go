package ep

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
)

// The deadlines of calls (docs/call-deadline.md), and their cancel ("Cancel"). A caller sends what
// is left of the deadline of its ctx; a node answers the call when that has passed, cancels the ctx
// of its function and drops what the function returns after it. A caller whose ctx is cancelled
// gives the call up and sends TerminateExecution for it; a node ends that call as its deadline
// would, with Cancelled.

// ---- the caller ---------------------------------------------------------------------------

// contextEnded is why ctx has ended, by its deadline even if its timer is late; nil while it has
// not.
func contextEnded(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if at, ok := ctx.Deadline(); ok && time.Until(at) <= 0 {
		return context.DeadlineExceeded
	}
	return nil
}

// deadlineOf is the Deadline of a call request composed now under ctx: the whole milliseconds
// left, never less than there are, or nil when ctx has no deadline or one further off than a
// request can carry. The error is that of a ctx that has ended, whose call is not sent.
func deadlineOf(ctx context.Context) (*uint32, error) {
	if err := contextEnded(ctx); err != nil {
		return nil, err
	}
	at, ok := ctx.Deadline()
	if !ok {
		return nil, nil
	}
	left := time.Until(at)
	if left <= 0 {
		return nil, context.DeadlineExceeded
	}
	milliseconds := left / time.Millisecond
	if left%time.Millisecond > 0 {
		milliseconds++
	}
	if milliseconds > data.MaximumCallDeadline {
		return nil, nil
	}
	deadline := uint32(milliseconds)
	return &deadline, nil
}

// failure is the error the caller of s sees for err. A node may answer DeadlineExceeded just
// before the caller's ctx, which had that deadline, ends: the caller sees ctx's error once it has
// ended, and until then the node's, which is context.DeadlineExceeded too for errors.Is. A call
// the node answers Cancelled (docs/call-deadline.md, "Cancel") is seen the same way, as
// context.Canceled: the caller that cancels its ctx has given up and sees ctx's error, and a call
// another request cancelled is the node's Cancelled, for which errors.Is(err, context.Canceled)
// holds.
func (s *callState) failure(err error) error {
	if s == nil || err == nil {
		return err
	}
	var e *core.Error
	if !errors.As(err, &e) || e.Type != core.Management {
		return err
	}
	var cause error
	switch {
	case e.Code == core.DeadlineExceeded && s.deadline:
		cause = context.DeadlineExceeded
	case e.Code == core.Cancelled:
		cause = context.Canceled
	default:
		return err
	}
	if ended := contextEnded(s.ctx); ended != nil {
		return ended
	}
	return &core.Error{Type: e.Type, Code: e.Code, Message: e.Message, Cause: cause}
}

// terminateCall sends TerminateExecution for call id, which this side gave up when its ctx was
// cancelled while the call was pending (docs/call-deadline.md, "Cancel", "Caller"). Its answer is
// not waited for, and neither is the call's: NotAllowed from a node that cancels only streams, and
// the late reply to an id this side forgot, change nothing.
func (c *Connection) terminateCall(id uint32) {
	_, _ = c.start(packet.TerminateExecution, &pending{callback: func(any, error) {}}, []any{id})
}

// ---- the node -----------------------------------------------------------------------------

// callCancelled is the error of a call its caller cancelled (docs/call-deadline.md, "Cancel"):
// Management Cancelled, whose cause is context.Canceled.
func callCancelled() *core.Error {
	return &core.Error{Type: core.Management, Code: core.Cancelled, Message: data.LeaseErrors.Cancelled, Cause: context.Canceled}
}

// servedDeadline is what ends one call this node serves, made as its request is read off the
// connection, which starts its clock: its deadline, once the request turns out to carry one, or a
// TerminateExecution of its caller (cancel). Either ends the call the same way, once, with its own
// error. All of it but pass and cancel is the business of the goroutine that serves the call.
type servedDeadline struct {
	arrived time.Time
	// answer answers the call with the error that ended it: DeadlineExceeded, with the Deadline
	// the request carried, or Cancelled. It is called once, and never once the call is settled.
	answer func(ending *core.Error)
	// done, when set, is called once the call is no longer in progress: it is answered, ended by
	// its deadline or a cancel, or over.
	done     func()
	doneOnce sync.Once

	// base ends at a cancel, with the Cancelled error as its cause.
	base       context.Context
	cancelBase context.CancelCauseFunc

	mu sync.Mutex
	// ctx is what the function runs under: base, and with a deadline it ends at the deadline too,
	// or with the call.
	ctx          context.Context
	cancelCtx    context.CancelFunc
	stop         func() bool
	milliseconds uint32
	endsAt       time.Time
	// settled is set when the call is answered, or ended, in another way; passed when its deadline
	// or a cancel answered it, cancelled when it was a cancel. At most one of settled and passed is.
	settled, passed, cancelled bool
}

func newServedDeadline(answer func(ending *core.Error)) *servedDeadline {
	base, cancelBase := context.WithCancelCause(context.Background())
	return &servedDeadline{arrived: time.Now(), answer: answer, base: base, cancelBase: cancelBase, ctx: base}
}

// start is called when the request carries this Deadline.
func (d *servedDeadline) start(milliseconds uint32) {
	d.mu.Lock()
	d.milliseconds = milliseconds
	d.endsAt = d.arrived.Add(time.Duration(milliseconds) * time.Millisecond)
	d.ctx, d.cancelCtx = context.WithDeadline(d.base, d.endsAt)
	ctx := d.ctx
	d.mu.Unlock()
	if !d.pass() {
		stop := context.AfterFunc(ctx, func() { d.pass() })
		d.mu.Lock()
		d.stop = stop
		d.mu.Unlock()
	}
}

// dueLocked reports whether the deadline has passed, by its timer or by the clock.
func (d *servedDeadline) dueLocked() bool {
	return d.cancelCtx != nil && (d.ctx.Err() != nil || !time.Now().Before(d.endsAt))
}

// finish records that the call is no longer in progress.
func (d *servedDeadline) finish() {
	d.doneOnce.Do(func() {
		if d.done != nil {
			d.done()
		}
	})
}

// pass reports whether the deadline or a cancel ended the call, and ends it when the deadline has
// passed by the clock: a timer that is late does not let a late result through.
func (d *servedDeadline) pass() bool {
	d.mu.Lock()
	if d.passed || d.settled || !d.dueLocked() {
		passed := d.passed
		d.mu.Unlock()
		return passed
	}
	d.passed = true
	milliseconds := d.milliseconds
	d.mu.Unlock()
	d.answer(core.ManagementError(core.DeadlineExceeded, "%s", data.LeaseErrors.DeadlineExceeded(milliseconds)))
	d.finish()
	return true
}

// cancel ends the call as its deadline would, with Cancelled (docs/call-deadline.md, "Cancel"):
// it is answered, then everything that works for it is told, as the ctx of its function ends with
// context.Canceled and the Cancelled error as its cause. It is false when the call has already
// been answered or ended, its deadline included when it has passed by the clock and its timer is
// late: that ends it here.
func (d *servedDeadline) cancel() bool {
	d.mu.Lock()
	if d.passed || d.settled {
		d.mu.Unlock()
		return false
	}
	if d.dueLocked() {
		d.mu.Unlock()
		d.pass()
		return false
	}
	d.passed, d.cancelled = true, true
	d.mu.Unlock()
	ending := callCancelled()
	d.answer(ending)
	d.finish()
	d.cancelBase(ending)
	return true
}

// settle reports whether the goroutine that serves the call is to answer it: from then on neither
// its deadline nor a cancel does. It is false when the deadline has passed, or a cancel came, and
// answered it.
func (d *servedDeadline) settle() bool {
	if d.pass() {
		return false
	}
	// The deadline may pass here, or a cancel come, before the call is settled; it is the answer
	// then.
	d.mu.Lock()
	if d.passed {
		d.mu.Unlock()
		return false
	}
	d.settled = true
	d.mu.Unlock()
	d.finish()
	return true
}

// end is called when the call is over, answered or not: its timer stops, and the ctx of a call
// with a deadline ends. That of a call without one ends only at a cancel.
func (d *servedDeadline) end() {
	d.mu.Lock()
	d.settled = !d.passed
	stop, cancel := d.stop, d.cancelCtx
	d.mu.Unlock()
	d.finish()
	if stop != nil {
		stop()
	}
	if cancel != nil {
		cancel()
	}
}

// whenEnded calls f, on a goroutine of its own, if the ctx of the function ends at the deadline or
// at a cancel; stop keeps it from being called.
func (d *servedDeadline) whenEnded(f func()) (stop func() bool) {
	d.mu.Lock()
	ctx := d.ctx
	d.mu.Unlock()
	return context.AfterFunc(ctx, func() {
		d.mu.Lock()
		cancelled := d.cancelled
		d.mu.Unlock()
		if cancelled || errors.Is(ctx.Err(), context.DeadlineExceeded) {
			f()
		}
	})
}
