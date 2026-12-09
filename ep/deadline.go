package ep

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
)

// The deadlines of calls (docs/call-deadline.md). A caller sends what is left of the deadline of
// its ctx; a node answers the call when that has passed, cancels the ctx of its function and
// drops what the function returns after it.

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
// ended, and until then the node's, which is context.DeadlineExceeded too for errors.Is.
func (s *callState) failure(err error) error {
	if s == nil || !s.deadline || err == nil {
		return err
	}
	var e *core.Error
	if !errors.As(err, &e) || e.Type != core.Management || e.Code != core.DeadlineExceeded {
		return err
	}
	if ended := contextEnded(s.ctx); ended != nil {
		return ended
	}
	return &core.Error{Type: e.Type, Code: e.Code, Message: e.Message, Cause: context.DeadlineExceeded}
}

// ---- the node -----------------------------------------------------------------------------

// servedDeadline is the deadline of one call this node serves, made as its request is read off
// the connection, which starts its clock. It does nothing until the request turns out to carry a
// Deadline. All of it but pass is the business of the goroutine that serves the call.
type servedDeadline struct {
	arrived time.Time
	// answer answers the call with DeadlineExceeded. It is called once, and never once the call
	// is settled.
	answer func(milliseconds uint32)

	// ctx is what the function runs under. With a deadline it ends at the deadline, or with the
	// call.
	ctx          context.Context
	cancel       context.CancelFunc
	stop         func() bool
	milliseconds uint32
	endsAt       time.Time

	mu sync.Mutex
	// settled is set when the call is answered, or ended, in another way; passed when its deadline
	// answered it. At most one of them is.
	settled, passed bool
}

func newServedDeadline(answer func(milliseconds uint32)) *servedDeadline {
	return &servedDeadline{arrived: time.Now(), answer: answer, ctx: context.Background()}
}

// start is called when the request carries this Deadline.
func (d *servedDeadline) start(milliseconds uint32) {
	d.milliseconds = milliseconds
	d.endsAt = d.arrived.Add(time.Duration(milliseconds) * time.Millisecond)
	d.ctx, d.cancel = context.WithDeadline(context.Background(), d.endsAt)
	if !d.pass() {
		d.stop = context.AfterFunc(d.ctx, func() { d.pass() })
	}
}

// isSet reports whether the call has a deadline.
func (d *servedDeadline) isSet() bool { return d.cancel != nil }

// pass reports whether the deadline ended the call, and ends it when the deadline has passed by
// the clock: a timer that is late does not let a late result through.
func (d *servedDeadline) pass() bool {
	if !d.isSet() {
		return false
	}
	d.mu.Lock()
	if d.settled || d.passed || (d.ctx.Err() == nil && time.Now().Before(d.endsAt)) {
		passed := d.passed
		d.mu.Unlock()
		return passed
	}
	d.passed = true
	d.mu.Unlock()
	d.answer(d.milliseconds)
	return true
}

// settle reports whether the goroutine that serves the call is to answer it: from then on its
// deadline does not. It is false when the deadline has passed, and answered it.
func (d *servedDeadline) settle() bool {
	if d.pass() {
		return false
	}
	// The deadline may pass here, before the call is settled; it is the answer then.
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.passed {
		return false
	}
	d.settled = true
	return true
}

// end is called when the call is over, answered or not: its timer stops.
func (d *servedDeadline) end() {
	if !d.isSet() {
		return
	}
	d.mu.Lock()
	d.settled = !d.passed
	d.mu.Unlock()
	if d.stop != nil {
		d.stop()
	}
	d.cancel()
}

// whenPassed calls f, on a goroutine of its own, if the ctx of the function ends at the deadline;
// stop keeps it from being called.
func (d *servedDeadline) whenPassed(f func()) (stop func() bool) {
	return context.AfterFunc(d.ctx, func() {
		if errors.Is(d.ctx.Err(), context.DeadlineExceeded) {
			f()
		}
	})
}
