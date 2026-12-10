package ep

import (
	"container/list"
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
)

// The lease tables of a connection (docs/tensor-arguments.md, "Owner: serving a lease", "Holder:
// loading a lease", "Implementation notes"): the leases this side owns, served with
// GetLeaseRegion behind the sender guard and ended by their call, their idle deadline or
// LeaseEnded; and the leases this side holds, read through handles in chunks within one read
// window per connection. Both belong to a session: a close clears them, and every handle of the
// closed session is dead from then on.
//
// The tables are maps under the connection's mutex (c.mu). Nothing is sent while it is held, and
// nothing waits on the goroutine that reads the connection: a read the sender guard holds back
// waits in the owner's queue, which the socket's write path drains.
//
// The call flow (which tensors are leased, loading arguments and results, return to owner) uses
// the registration and loading methods of leaseTables.

const (
	// maximumLoadedElements is the most elements a tensor this library loads holds.
	maximumLoadedElements = 0x7fff_ffff
	// regionReplyOverhead is what a region reply carries besides the elements: the list, the
	// age and the descriptor, about.
	regionReplyOverhead = 64
	// guardSocketBound is the bound the sender guard gives a socket that has none of its own:
	// the .NET default (docs/tensor-arguments.md, "The sender guard"). The guard admits replies
	// up to half of it.
	guardSocketBound = 16 * 1024 * 1024
	// maximumLeaseID is the largest lease id: a lease id is a UInt32.
	maximumLeaseID = 0xffff_ffff
)

// leaseSession is one connection from its opening to its close. A handle, a message and an
// admission belong to the session they were made in, and nothing of it reaches the next one.
type leaseSession struct{ ended bool }

// ---- errors -------------------------------------------------------------------------------------

func transferFailed(format string, args ...any) *core.Error {
	return core.ManagementError(core.TransferFailed, format, args...)
}

// leaseLimitError is a lease this side may not create: answered Execution ParserLimitExceeded by
// a node and failing a call locally with Management ParserLimitExceeded (errors.Is(err,
// data.ErrLimit)).
func leaseLimitError(format string, args ...any) error {
	return &data.ParserError{Message: fmt.Sprintf(format, args...), Limit: true}
}

// errorText is the message of an error, without the code an *core.Error prints before it.
func errorText(err error) string {
	var e *core.Error
	if errors.As(err, &e) {
		return e.Message
	}
	return err.Error()
}

// codeName is how a LeaseEnded code is told: "released" for none, the name of a code this library
// knows and the number of one it does not.
func codeName(code *uint16) string {
	if code == nil {
		return "released"
	}
	if text := core.ExceptionCode(*code).String(); !strings.HasPrefix(text, "ExceptionCode(") {
		return text
	}
	return strconv.Itoa(int(*code))
}

func extentsText(values []int) string {
	parts := make([]string, len(values))
	for i, v := range values {
		parts[i] = strconv.Itoa(v)
	}
	return "[" + strings.Join(parts, ",") + "]"
}

func elementsOf(size []int) int64 {
	count := int64(1)
	for _, extent := range size {
		count *= int64(extent)
	}
	return count
}

func sameExtents(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// ---- the tables ---------------------------------------------------------------------------------

// ownedLease is a lease this side owns.
type ownedLease struct {
	id   uint32
	head *data.TensorHead
	// tensor is what reads are served from: the tensor, or the values tensor of a ragged value.
	tensor data.AnyTensor
	// value is what was leased, the tensor or the ragged value: what a return to owner gives
	// back (docs/tensor-ragged.md, "Leases").
	value any
	// call is what an argument lease belongs to; nil for a result lease, which has an idle
	// deadline.
	call any
	// bytes are counted against MaximumLeasedBytes and the process bound.
	bytes int64
	// counted is true for a lease counted against MaximumLeases.
	counted bool
	// readsInFlight are reads waiting or being answered; namedBy the calls in progress that name
	// the lease as a return to owner. Either keeps a result lease from being idle.
	readsInFlight int
	namedBy       int
	timer         *time.Timer
	// timerGeneration tells a deadline that was started again from the one that is current.
	timerGeneration uint64
	ended           bool
}

// waitingRead is a read held back by the sender guard.
type waitingRead struct {
	callbackID   uint32
	lease        *ownedLease
	offset, size []int
	replyBytes   int64
}

type heldKind uint8

const (
	// heldArgument is a lease of a call this side runs: it ends with the call, and releasing it
	// sends nothing.
	heldArgument heldKind = iota
	// heldResult is a lease the holder must release.
	heldResult
)

type heldState uint8

const (
	heldLive heldState = iota
	heldReleased
	heldEnded
)

// heldRecord is a lease this side holds: what its handle reads through.
type heldRecord struct {
	id      uint32
	head    *data.TensorHead
	kind    heldKind
	session *leaseSession
	owner   *leaseTables
	state   heldState
	endCode *uint16
	// loaded is the whole tensor once it is loaded; loading the load in progress.
	loaded         data.AnyTensor
	loading        *leaseTransfer
	pins           int
	releasePending bool
	transfers      map[*leaseTransfer]struct{}
	// local is true for a handle over a tensor this side has: one a function that declares a
	// handle parameter is given for an inline argument or for its own lease returned to it. It is
	// loaded from the start, is in no table and reads nothing.
	local bool
	// stopped is set at the deadline of the call the lease is an argument of: what is loaded stays
	// readable and nothing more is read.
	stopped bool
}

// leaseTransfer is the reading of one box of a lease into one buffer, in chunks.
type leaseTransfer struct {
	record *heldRecord
	box    data.TensorBox
	// chunks cuts the box's chunks as the window takes them: the chunks not yet sent are never
	// held, however small a chunk the peer's limits make.
	chunks     *data.BoxChunks
	totalBytes int64
	doneBytes  int64
	buffer     data.AnyTensor
	// whole is true for the load of the whole tensor, which the record keeps once loaded.
	whole    bool
	finished bool
	// outstanding are the reads sent and not answered, by callback id, with their stall timer.
	outstanding map[uint32]*time.Timer
	// queued is the transfer's place in the window's queue while it has chunks left to send, nil
	// once it leaves: it leaves in constant time, however many transfers are queued.
	queued   *list.Element
	progress []func(done, total int64)
	done     chan struct{}
	result   data.AnyTensor
	err      error
}

// leaseAdmission is argument bytes admitted against MaximumArgumentLoad of the connection and of
// the process (docs/tensor-arguments.md, "Node", step 4). They stay admitted until the call ends,
// when release is called.
type leaseAdmission struct {
	tables  *leaseTables
	session *leaseSession
	bytes   int64
	// warehouse counts the bytes against its MaximumArgumentLoad; nil when nothing does.
	warehouse *resource.Warehouse
	once      sync.Once
}

// release gives the bytes back, to the connection and to the process; the first call only. A
// session that closed gave back all it counted, in both.
func (a *leaseAdmission) release() {
	if a == nil {
		return
	}
	a.once.Do(func() {
		t := a.tables
		t.c.mu.Lock()
		defer t.c.mu.Unlock()
		if a.session != t.session {
			return
		}
		t.admitted -= a.bytes
		if t.admitted < 0 {
			t.admitted = 0
		}
		t.admitWaitingLocked()
		if a.warehouse != nil {
			a.warehouse.ReleaseArgumentLoad(a.session, a.bytes)
		}
	})
}

type admissionResult struct {
	admission *leaseAdmission
	err       error
}

// admissionWait is a call waiting for its argument bytes to be admitted: by its connection, in
// leaseTables.admissions, and then by the process, in the warehouse's queue (process), where it
// counts against its connection (counted).
type admissionWait struct {
	bytes   int64
	session *leaseSession
	ready   chan admissionResult // buffered: it takes its one result without a receiver
	timer   *time.Timer
	counted bool
	process *resource.ArgumentLoadWait
}

// leaseTables are the two lease tables of one connection, under the connection's mutex.
type leaseTables struct {
	c       *Connection
	session *leaseSession

	// ---- owner ----
	owned map[uint32]*ownedLease
	// nextID is the next id to try, 0 before the first of the session.
	nextID uint32
	// leasedBytes are the bytes of the result leases; countedLeases the leases counted against
	// MaximumLeases.
	leasedBytes   int64
	countedLeases int
	// waiting are the reads the guard holds back, first come first served, and pendingReads
	// the places they hold against MaximumPendingLeaseReads.
	waiting      []*waitingRead
	pendingReads int
	// heldBack counts the reads the guard has held back, for diagnostics.
	heldBack int
	// draining is true while a goroutine sends waiting replies; rekick asks it to look again.
	draining, rekick bool
	// answering is the bytes of the replies the guard admitted that are not yet handed to the
	// socket: they count as unsent, so two replies admitted together stay within the guard.
	answering int64

	// ---- holder ----
	held              map[uint32]*heldRecord
	windowOutstanding int
	// windowQueue is the transfers with chunks left to send, first come first served: the
	// first sends its chunks before the next sends any. Each element is a *leaseTransfer, which
	// keeps its element, so taking one out is constant time.
	windowQueue list.List
	admitted    int64
	admissions  []*admissionWait

	// ---- what tests replace ----
	// guardBound replaces half of the socket's bound when it is above 0.
	guardBound int64
	// unsent replaces the socket's count of unsent bytes.
	unsent func() int
	// allocate replaces the allocation of an id, given the allocation it replaces.
	allocate func(next func() (uint32, error)) (uint32, error)
	// send replaces Connection.Send for the replies to lease reads.
	send func(message []byte) error
	// issued is told the reads outstanding each time one is sent.
	issued func(outstanding int)
	// leasedReply runs as a Leased reply to a request in progress is taken, before it is read.
	leasedReply func()
}

func newLeaseTables(c *Connection) *leaseTables {
	return &leaseTables{
		c: c, session: &leaseSession{},
		owned: map[uint32]*ownedLease{}, held: map[uint32]*heldRecord{},
	}
}

// openLocked reports whether the connection is open: between its close and the next session
// nothing is registered and nothing is sent.
func (c *Connection) openLocked() bool {
	return !c.isClosed && c.socket != nil && c.socket.Established()
}

// ---- settings -----------------------------------------------------------------------------------

// LeaseSettings are the lease settings this connection applies (docs/tensor-arguments.md, "Limits
// and memory bounds"): 0 is no bound, or never for a timeout.
func (c *Connection) LeaseSettings() LeaseSettings {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.leaseSettings
}

// SetLeaseSettings changes the lease settings of this connection, for the leases, reads and
// calls from here on: 0 is no bound, or never for a timeout, and a LeaseReadWindow below 1 is 1.
func (c *Connection) SetLeaseSettings(settings LeaseSettings) {
	c.mu.Lock()
	c.leaseSettings = settings.normalized()
	c.mu.Unlock()
}

// InlineTensorLimit is the size in bytes above which every tensor this side sends as a property
// value, an argument or a return value travels as a head, whatever the peer allows; 0 leaves the
// decision to the limits the peer advertises. A server's value is the default of its
// connections.
func (c *Connection) InlineTensorLimit() int64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.inlineTensorLimit
}

// SetInlineTensorLimit changes InlineTensorLimit for what is sent from here on; 0 is unset.
func (c *Connection) SetInlineTensorLimit(bytes int64) {
	if bytes < 0 {
		bytes = 0
	}
	c.mu.Lock()
	c.inlineTensorLimit = bytes
	c.mu.Unlock()
}

// ownReadBound is the owner's own bound on the bytes of one read: the smaller of this side's
// allocation limit, half its packet limit and, encrypted, half its record limit. 0 is no bound.
func (c *Connection) ownReadBound() int64 {
	bound := int64(0)
	take := func(limit, divisor int) {
		if limit > 0 && (bound == 0 || int64(limit/divisor) < bound) {
			bound = int64(limit / divisor)
		}
	}
	take(c.parser.MaximumAllocationSize, 1)
	take(c.parser.MaximumPacketSize, 2)
	if c.IsEncrypted() {
		take(c.parser.MaximumEncryptedRecordSize, 2)
	}
	return bound
}

// ---- what tests and diagnostics read ------------------------------------------------------------

func (t *leaseTables) locked(f func()) {
	t.c.mu.Lock()
	defer t.c.mu.Unlock()
	f()
}

// ownedCount is the leases this side owns.
func (t *leaseTables) ownedCount() (n int) { t.locked(func() { n = len(t.owned) }); return }

// heldCount is the leases this side holds and has neither released nor seen end.
func (t *leaseTables) heldCount() (n int) { t.locked(func() { n = len(t.held) }); return }

// ownedResultBytes is the bytes of the result leases this side owns.
func (t *leaseTables) ownedResultBytes() (n int64) { t.locked(func() { n = t.leasedBytes }); return }

// outstandingReads is the reads this side sent and has no reply to.
func (t *leaseTables) outstandingReads() (n int) {
	t.locked(func() { n = t.windowOutstanding })
	return
}

// waitingReads is the reads waiting behind the sender guard.
func (t *leaseTables) waitingReads() (n int) { t.locked(func() { n = t.pendingReads }); return }

// admittedArgumentLoad is the argument bytes admitted for the calls in progress.
func (t *leaseTables) admittedArgumentLoad() (n int64) { t.locked(func() { n = t.admitted }); return }

// ownsLease reports a live lease this side owns.
func (t *leaseTables) ownsLease(id uint32) (owns bool) {
	t.locked(func() { _, owns = t.owned[id] })
	return
}

// sessionToken is the session in progress: a message is taken against the session it arrived
// on, and nothing of it reaches the next one. Compare it with isSession.
func (t *leaseTables) sessionToken() (s *leaseSession) { t.locked(func() { s = t.session }); return }

// isSession reports whether token is the session in progress and the connection is still open.
func (t *leaseTables) isSession(token *leaseSession) (is bool) {
	t.locked(func() { is = token == t.session && !token.ended && t.c.openLocked() })
	return
}

// ---- owner: registration ------------------------------------------------------------------------

// registerOwnedLeases registers leases this side owns, before the message naming them is queued,
// since a read can arrive as soon as the head has (docs/tensor-arguments.md, "Sender: head or
// inline"). A lease is a snapshot: a result lease is copied here unless LeaseCopies is
// LeaseCopiesNone, an argument lease only when it is LeaseCopiesAll, and any other is kept by
// reference. call is what argument leases belong to (compared with ==); nil registers result
// leases, with an idle deadline.
// Either all are registered or none.
//
// It returns the ids in the order of sources. A lease past MaximumLeasedBytes, MaximumLeases or
// the warehouse's MaximumLeasedBytes is an error that errors.Is data.ErrLimit (a node answers
// Execution ParserLimitExceeded, a caller fails with Management ParserLimitExceeded); a closed
// connection is Management TransferFailed.
//
// A source is a tensor or a ragged value. A ragged value's lease serves its values tensor, its
// head carries the offsets, and it is counted by its content length (docs/tensor-ragged.md,
// "Leases").
func (t *leaseTables) registerOwnedLeases(sources []any, call any) ([]uint32, error) {
	c := t.c
	heads := make([]*data.TensorHead, len(sources))
	contents := make([]int64, len(sources))
	for i, source := range sources {
		if heads[i] = data.HeadOfValue(source); heads[i] == nil {
			return nil, errors.New("A lease serves a tensor with at least one element.")
		}
		elements, offsets := data.ValueSizes(source)
		contents[i] = elements + offsets
	}
	idle := call == nil
	bytes, counted := int64(0), 0
	if idle {
		for _, content := range contents {
			bytes += content
			counted++
		}
	}
	warehouse := c.warehouse

	// Every bound is checked before any copy: a lease that will be refused costs no copy. A copy is
	// made once, when the lease is created, and every copy before any table changes; the bounds
	// are checked again, and the process bound reserved, once the copies are made.
	values := append([]any(nil), sources...)
	if c.LeaseSettings().LeaseCopies.copies(idle) {
		c.mu.Lock()
		err := t.checkLeaseBoundsLocked(bytes, counted)
		c.mu.Unlock()
		if err == nil && warehouse != nil && bytes > 0 {
			if bound := warehouse.MaximumLeasedBytes(); bound > 0 && warehouse.LeasedBytes()+bytes > bound {
				err = processLimitError(bytes, bound)
			}
		}
		if err != nil {
			return nil, err
		}
		for i, source := range sources {
			if ragged := data.AsRagged(source); ragged != nil {
				values[i] = ragged.Clone()
				// The head carries the offsets: the copy's, which the caller cannot change.
				heads[i] = data.RaggedHeadOf(values[i].(data.AnyRaggedTensor))
			} else {
				values[i] = data.AsTensor(source).Clone()
			}
		}
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if err := t.checkLeaseBoundsLocked(bytes, counted); err != nil {
		return nil, err
	}
	if warehouse != nil && bytes > 0 {
		bound := warehouse.MaximumLeasedBytes()
		if !warehouse.ReserveLeasedBytes(bytes) {
			return nil, processLimitError(bytes, bound)
		}
	}

	ids := make([]uint32, 0, len(sources))
	registered := make([]*ownedLease, 0, len(sources))
	for i := range sources {
		id, err := t.nextOwnedIDLocked()
		if err != nil {
			// What was registered is taken back: no holder saw it, so nothing is sent.
			for _, lease := range registered {
				t.unregisterLocked(lease)
			}
			if warehouse != nil && bytes > 0 {
				warehouse.ReleaseLeasedBytes(bytes)
			}
			return nil, err
		}
		tensor, _ := data.ValuesOf(values[i])
		lease := &ownedLease{id: id, head: heads[i], tensor: tensor, value: values[i], call: call, counted: idle}
		if idle {
			lease.bytes = contents[i]
		}
		t.owned[id] = lease
		t.leasedBytes += lease.bytes
		if lease.counted {
			t.countedLeases++
		}
		registered = append(registered, lease)
		ids = append(ids, id)
	}
	for _, lease := range registered {
		t.touchLocked(lease)
	}
	return ids, nil
}

// checkLeaseBoundsLocked is why bytes more of result leases and counted more leases cannot be
// registered in the session in progress: it has ended, or MaximumLeasedBytes or MaximumLeases
// refuses them; nil when they can.
func (t *leaseTables) checkLeaseBoundsLocked(bytes int64, counted int) error {
	c := t.c
	if t.session.ended || !c.openLocked() {
		return transferFailed("The connection has closed.")
	}
	settings := c.leaseSettings
	if maximum := settings.MaximumLeasedBytes; maximum > 0 && t.leasedBytes+bytes > maximum {
		return leaseLimitError("Leasing %d more bytes would take the result leases of this connection past maximumLeasedBytes (%d).", bytes, maximum)
	}
	if maximum := settings.MaximumLeases; counted > 0 && maximum > 0 && t.countedLeases+counted > maximum {
		noun := "leases"
		if counted == 1 {
			noun = "lease"
		}
		return leaseLimitError("%d more %s would take the connection past maximumLeases (%d).", counted, noun, maximum)
	}
	return nil
}

func processLimitError(bytes, bound int64) error {
	return leaseLimitError("Leasing %d more bytes would take the result leases of this process past maximumLeasedBytes (%d).", bytes, bound)
}

// unregisterLocked takes back a lease registerOwnedLeases had registered when a later one of the
// same message failed; the process bound is given back by the caller.
func (t *leaseTables) unregisterLocked(lease *ownedLease) {
	lease.ended = true
	t.stopTimerLocked(lease)
	if t.owned[lease.id] == lease {
		delete(t.owned, lease.id)
	}
	t.leasedBytes -= lease.bytes
	if lease.counted {
		t.countedLeases--
	}
}

func (t *leaseTables) nextOwnedIDLocked() (uint32, error) {
	if t.allocate != nil {
		return t.allocate(t.allocateIDLocked)
	}
	return t.allocateIDLocked()
}

// allocateIDLocked counts up by 2 from the last id given, wraps within this side's parity, skips
// live ids and never gives 0 (docs/tensor-arguments.md, "Lease ids").
func (t *leaseTables) allocateIDLocked() (uint32, error) {
	first := uint64(2)
	if t.c.ownLeaseParity() == 1 {
		first = 1
	}
	id := uint64(t.nextID)
	if id == 0 || id&1 != first&1 {
		id = first
	}
	for tries := 0; tries <= 0x8000_0000; tries++ {
		candidate := uint32(id)
		id += 2
		if id > maximumLeaseID {
			id = first
		}
		if _, live := t.owned[candidate]; !live {
			t.nextID = uint32(id)
			return candidate, nil
		}
	}
	return 0, leaseLimitError("Every lease id of this side is live.")
}

// ownedLeaseRef is what a composer writes for a lease this side owns: its id and head.
func (t *leaseTables) ownedLeaseRef(id uint32) (*data.LeaseRef, error) {
	t.c.mu.Lock()
	lease := t.owned[id]
	t.c.mu.Unlock()
	if lease == nil {
		return nil, errors.New(data.LeaseErrors.LeaseNotFound(id))
	}
	return data.NewLeaseRef(lease.id, lease.head)
}

// resolveReturned is the tensor, or the ragged value, of a live lease this side owns, named by a
// message as a return to owner. Its idle deadline starts again. nil when the lease is not live,
// which fails the message with TransferFailed.
func (t *leaseTables) resolveReturned(id uint32) any {
	t.c.mu.Lock()
	defer t.c.mu.Unlock()
	lease := t.owned[id]
	if lease == nil {
		return nil
	}
	t.touchLocked(lease)
	return lease.value
}

// nameInCall marks leases this side owns as named by a call in progress: they are not idle until
// the returned function is called, at the call's ending reply, which starts their deadline
// again. Ids that are not live are skipped.
func (t *leaseTables) nameInCall(ids []uint32) func() {
	t.c.mu.Lock()
	var named []*ownedLease
	for _, id := range ids {
		lease := t.owned[id]
		if lease == nil {
			continue
		}
		lease.namedBy++
		t.touchLocked(lease)
		named = append(named, lease)
	}
	t.c.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			t.c.mu.Lock()
			defer t.c.mu.Unlock()
			for _, lease := range named {
				lease.namedBy--
				if !lease.ended {
					t.touchLocked(lease)
				}
			}
		})
	}
}

// endCallLeases ends the argument leases of a call, at its ending reply or the close, with no
// packet. When the caller gives up, LeaseEnded is sent for them, so a node still loading stops.
// It returns the ids that ended.
func (t *leaseTables) endCallLeases(call any, giveUp bool) []uint32 {
	if call == nil {
		return nil
	}
	t.c.mu.Lock()
	var ended []uint32
	for _, lease := range t.owned {
		if lease.call != call {
			continue
		}
		t.endOwnedLocked(lease)
		ended = append(ended, lease.id)
	}
	t.c.mu.Unlock()
	if giveUp {
		t.sendLeaseEnded(ended, nil)
	}
	return ended
}

// endOwnedLeases ends leases this side owns, as their owner. With notify, or a code, the holder
// is told with LeaseEnded.
func (t *leaseTables) endOwnedLeases(ids []uint32, notify bool, code *uint16) {
	t.c.mu.Lock()
	var ended []uint32
	for _, id := range ids {
		if lease := t.owned[id]; lease != nil {
			t.endOwnedLocked(lease)
			ended = append(ended, id)
		}
	}
	t.c.mu.Unlock()
	if notify || code != nil {
		t.sendLeaseEnded(ended, code)
	}
}

// sendLeaseEnded sends LeaseEnded (docs/tensor-arguments.md, "Notification: LeaseEnded"). A
// connection that cannot send has ended its leases anyway, so a failure is not reported.
func (t *leaseTables) sendLeaseEnded(ids []uint32, code *uint16) {
	if len(ids) == 0 {
		return
	}
	t.c.mu.Lock()
	open := !t.session.ended && t.c.openLocked()
	t.c.mu.Unlock()
	if !open {
		return
	}
	value, err := data.ComposeLeaseEnded(ids, code)
	if err != nil {
		return
	}
	if message, err := packet.ComposeNotification(packet.LeaseEnded, value); err == nil {
		_ = t.c.Send(message)
	}
}

func (t *leaseTables) stopTimerLocked(lease *ownedLease) {
	lease.timerGeneration++
	if lease.timer != nil {
		lease.timer.Stop()
		lease.timer = nil
	}
}

// touchLocked starts the idle deadline of a result lease again (docs/tensor-arguments.md, "Owner:
// serving a lease"). A lease with a read in flight, or named by a call in progress, is never
// idle; an argument lease has no deadline.
func (t *leaseTables) touchLocked(lease *ownedLease) {
	if lease.call != nil || lease.ended {
		return
	}
	t.stopTimerLocked(lease)
	timeout := t.c.leaseSettings.LeaseIdleTimeout
	if lease.readsInFlight > 0 || lease.namedBy > 0 || timeout <= 0 {
		return
	}
	generation := lease.timerGeneration
	lease.timer = time.AfterFunc(timeout, func() { t.idle(lease, generation) })
}

func (t *leaseTables) idle(lease *ownedLease, generation uint64) {
	t.c.mu.Lock()
	if lease.timerGeneration != generation || lease.ended || lease.readsInFlight > 0 || lease.namedBy > 0 {
		t.c.mu.Unlock()
		return
	}
	lease.timer = nil
	t.endOwnedLocked(lease)
	t.c.mu.Unlock()
	timeout := uint16(core.Timeout)
	t.sendLeaseEnded([]uint32{lease.id}, &timeout)
}

func (t *leaseTables) endOwnedLocked(lease *ownedLease) {
	if lease.ended {
		return
	}
	lease.ended = true
	t.stopTimerLocked(lease)
	if t.owned[lease.id] == lease {
		delete(t.owned, lease.id)
	}
	t.leasedBytes -= lease.bytes
	if lease.bytes > 0 && t.c.warehouse != nil {
		t.c.warehouse.ReleaseLeasedBytes(lease.bytes)
	}
	if lease.counted {
		t.countedLeases--
	}
}

// ---- owner: serving reads -----------------------------------------------------------------------

// serveRead answers GetLeaseRegion (docs/tensor-arguments.md, "Request: GetLeaseRegion"), at the
// connection level: no warehouse, no managers, no journal lock, no ordering against
// notifications. It runs on the goroutine that reads the connection and never waits.
func (t *leaseTables) serveRead(callbackID uint32, tdu *data.ParsedTdu) {
	c := t.c
	if tdu == nil {
		t.answerError(callbackID, core.Management, core.ParseError, "GetLeaseRegion has three items: LeaseId, Offset and Size.")
		return
	}
	request, err := c.Parser().ParseLeaseRegionRequest(tdu.Data, tdu.TduOffset)
	if err != nil {
		t.answerError(callbackID, core.Management, core.ParseError, errorText(err))
		return
	}
	remote := int64(c.RemoteLimit(packet.HeaderMaximumAllocationSize))
	own := c.ownReadBound()

	c.mu.Lock()
	lease := t.owned[request.LeaseID]
	if lease == nil {
		c.mu.Unlock()
		t.answerError(callbackID, core.Management, core.LeaseNotFound, data.LeaseErrors.LeaseNotFound(request.LeaseID))
		return
	}
	if !data.RegionFits(lease.head.Shape, request.Offset, request.Size) {
		c.mu.Unlock()
		t.answerError(callbackID, core.Exception, core.RuntimeException,
			data.LeaseErrors.LeaseRegion(request.LeaseID, lease.head, request.Offset, request.Size))
		return
	}
	// Before any copy: the owner's own bound, then what the holder accepts in one value.
	bytes := elementsOf(request.Size) * int64(data.TensorElementSize(lease.head.Element))
	if own > 0 && bytes > own {
		c.mu.Unlock()
		t.answerError(callbackID, core.Exception, core.ParserLimitExceeded,
			fmt.Sprintf("A region of %d bytes is above the %d bytes this side sends in one read.", bytes, own))
		return
	}
	if remote > 0 && bytes > remote {
		c.mu.Unlock()
		t.answerError(callbackID, core.Exception, core.ParserLimitExceeded,
			fmt.Sprintf("A region of %d bytes is above the peer's allocation limit of %d bytes.", bytes, remote))
		return
	}
	read := &waitingRead{callbackID: callbackID, lease: lease, offset: request.Offset, size: request.Size,
		replyBytes: bytes + regionReplyOverhead}
	// Behind the waiting reads and the one the drain is answering, in order.
	if len(t.waiting) == 0 && !t.draining && t.admitsLocked(read.replyBytes) {
		t.answering += read.replyBytes
		lease.readsInFlight++
		t.stopTimerLocked(lease)
		c.mu.Unlock()
		t.answerRead(read, false)
		return
	}
	maximum := c.leaseSettings.MaximumPendingLeaseReads
	if maximum > 0 && t.pendingReads >= maximum {
		c.mu.Unlock()
		t.answerError(callbackID, core.Management, core.RateLimitExceeded,
			fmt.Sprintf("%d lease reads of this connection are waiting already.", maximum))
		return
	}
	t.pendingReads++
	t.heldBack++
	lease.readsInFlight++
	t.touchLocked(lease)
	t.waiting = append(t.waiting, read)
	c.mu.Unlock()
	// The socket may have drained since it was looked at.
	t.kickDrain()
}

// admitsLocked is the sender guard (docs/tensor-arguments.md, "The sender guard"): a reply is
// queued while the unsent bytes and the reply stay within half of the socket's bound, or when
// nothing is unsent.
func (t *leaseTables) admitsLocked(replyBytes int64) bool {
	unsent := t.answering
	if t.unsent != nil {
		unsent += int64(t.unsent())
	} else if paced, ok := t.c.socket.(pacedSocket); ok {
		unsent += int64(paced.unsentBytes())
	}
	bound := t.guardBound
	if bound <= 0 {
		bound = guardSocketBound / 2
	}
	return unsent == 0 || unsent+replyBytes <= bound
}

// kickDrain sends the waiting replies the guard admits now, from a goroutine of its own. The
// socket's write loop calls it each time its count of unsent bytes falls.
func (t *leaseTables) kickDrain() {
	t.c.mu.Lock()
	if len(t.waiting) == 0 {
		t.c.mu.Unlock()
		return
	}
	if t.draining {
		t.rekick = true
		t.c.mu.Unlock()
		return
	}
	t.draining = true
	t.c.mu.Unlock()
	go t.drain()
}

func (t *leaseTables) drain() {
	for {
		t.c.mu.Lock()
		if len(t.waiting) == 0 || !t.admitsLocked(t.waiting[0].replyBytes) {
			if t.rekick && len(t.waiting) > 0 {
				t.rekick = false
				t.c.mu.Unlock()
				continue
			}
			t.draining, t.rekick = false, false
			t.c.mu.Unlock()
			return
		}
		read := t.waiting[0]
		t.waiting = t.waiting[1:]
		t.answering += read.replyBytes
		t.c.mu.Unlock()
		t.answerRead(read, true)
	}
}

// answerRead copies the region, now that the guard admits it, and sends it. Its bytes stop
// counting as admitted once the reply is handed to the socket, and the waiting reads are looked
// at again.
func (t *leaseTables) answerRead(read *waitingRead, counted bool) {
	c := t.c
	lease := read.lease
	defer func() {
		t.locked(func() { t.answering -= read.replyBytes })
		t.kickDrain()
	}()
	c.mu.Lock()
	if counted {
		t.pendingReads--
	}
	lease.readsInFlight--
	ended, tensor := lease.ended, lease.tensor
	send := c.Send
	if t.send != nil {
		send = t.send
	}
	c.mu.Unlock()
	if ended {
		t.answerError(read.callbackID, core.Management, core.LeaseNotFound, data.LeaseErrors.LeaseNotFound(lease.id))
		return
	}
	defer t.locked(func() { t.touchLocked(lease) })

	region, err := tensor.CopyRegion(read.offset, read.size)
	if err != nil {
		t.answerError(read.callbackID, core.Exception, core.RuntimeException, errorText(err))
		return
	}
	// The reply of GetPropertyRegion, [Age, Value], with the age of a lease: 0.
	tdu, err := c.ComposeValue([]any{uint64(0), region})
	if err == nil {
		err = c.ensurePeerPacket(tdu)
	}
	var message []byte
	if err == nil {
		message, err = packet.ComposeReply(packet.ReplyCompleted, read.callbackID, tdu)
	}
	if err != nil {
		code := core.RuntimeException
		var e *core.Error
		if errors.Is(err, data.ErrLimit) || (errors.As(err, &e) && e.Code == core.ParserLimitExceeded) {
			code = core.ParserLimitExceeded
		}
		t.answerError(read.callbackID, core.Exception, code, errorText(err))
		return
	}
	if err := send(message); err != nil {
		// The socket refused the reply: it is answered, never dropped.
		t.answerError(read.callbackID, core.Exception, core.GeneralFailure, errorText(err))
	}
}

func (t *leaseTables) answerError(callbackID uint32, kind core.ErrorType, code core.ExceptionCode, message string) {
	_ = t.c.SendError(kind, callbackID, code, message)
}

// ---- LeaseEnded ---------------------------------------------------------------------------------

// receiveLeaseEnded handles LeaseEnded at the connection level (docs/tensor-arguments.md,
// "Notification: LeaseEnded"): an id of the sender's parity is a lease this side held, which
// ended; an id of this side's parity is a lease the holder released. An id this side does not
// know is ignored, and so is a notification that cannot be read.
func (t *leaseTables) receiveLeaseEnded(tdu *data.ParsedTdu) {
	if tdu == nil {
		return
	}
	ended, err := t.c.Parser().ParseLeaseEnded(tdu.Data, tdu.TduOffset)
	if err != nil {
		return
	}
	own := t.c.ownLeaseParity()
	t.c.mu.Lock()
	for _, id := range ended.Leases {
		if data.ParityOf(id) == own {
			if lease := t.owned[id]; lease != nil {
				t.endOwnedLocked(lease)
			}
		} else if record := t.held[id]; record != nil {
			t.endHeldLocked(record, ended.Code, fmt.Sprintf("Lease %d ended (%s).", id, codeName(ended.Code)), true)
		}
	}
	t.c.mu.Unlock()
	t.pump()
}

// ---- holder: handles ----------------------------------------------------------------------------

// createHandle is the handle of a lease named by a message this side received. An id of this
// side's own parity (a return to owner) is not held: it is resolved with resolveReturned.
// heldArgument is a lease of a call this side runs, which ends with the call and whose release
// sends nothing; heldResult a lease the holder must release.
func (t *leaseTables) createHandle(ref *data.LeaseRef, kind heldKind) (AnyTensorLease, error) {
	if ref == nil || ref.Head == nil {
		return nil, errors.New("A handle is made from the LeaseRef a reader gave.")
	}
	if ref.Returned || data.ParityOf(ref.LeaseID) == t.c.ownLeaseParity() {
		return nil, fmt.Errorf("Lease %d is this side's own; it is resolved, not held.", ref.LeaseID)
	}
	t.c.mu.Lock()
	defer t.c.mu.Unlock()
	if t.session.ended || !t.c.openLocked() {
		return nil, transferFailed("The connection has closed.")
	}
	if previous := t.held[ref.LeaseID]; previous != nil {
		t.endHeldLocked(previous, nil, fmt.Sprintf("Lease %d was given again.", ref.LeaseID), true)
	}
	record := &heldRecord{
		id: ref.LeaseID, head: ref.Head, kind: kind, session: t.session, owner: t,
		transfers: map[*leaseTransfer]struct{}{},
	}
	t.held[record.id] = record
	return newTensorLease(record), nil
}

// isSessionHandle reports whether a handle was received on this connection in its current
// session: composed here, it is a return to owner (docs/tensor-arguments.md, "Sender: head or
// inline", rule 4).
func (t *leaseTables) isSessionHandle(handle AnyTensorLease) bool {
	record := handle.held()
	t.c.mu.Lock()
	defer t.c.mu.Unlock()
	return record.owner == t && record.session == t.session && !record.session.ended && !record.local
}

// localHandle is a handle over a tensor or a ragged value this side has, for a parameter that
// declares one: an inline argument (id 0), or a lease of this side returned to it. It is loaded,
// reads nothing, and releasing it sends nothing.
func (t *leaseTables) localHandle(id uint32, value any) AnyTensorLease {
	tensor, _ := data.ValuesOf(value)
	head := data.HeadOfValue(value)
	if head == nil {
		// A tensor without elements has no head; the handle still says its type.
		descriptor := tensor.Type()
		head = &data.TensorHead{Element: descriptor.Element, Shape: append([]int{}, descriptor.Sizes...)}
		if ragged := data.AsRagged(value); ragged != nil {
			head.Ragged = &data.RaggedHead{Descriptor: ragged.Type().WithNullable(false).(data.RaggedType), Offsets: ragged.OffsetLists()}
		}
	}
	t.c.mu.Lock()
	session := t.session
	t.c.mu.Unlock()
	return newTensorLease(&heldRecord{
		id: id, head: head, kind: heldArgument, session: session, owner: t, loaded: tensor, local: true,
		transfers: map[*leaseTransfer]struct{}{},
	})
}

// loadedCopy is the whole tensor of a handle once it is loaded, the values tensor of a ragged
// head; nil before.
func (t *leaseTables) loadedCopy(record *heldRecord) (loaded data.AnyTensor) {
	t.locked(func() { loaded = record.loaded })
	return
}

// loadedValue is what a handle stands for once it is loaded: the tensor, or for a ragged head the
// ragged value over its values tensor; nil before.
func (t *leaseTables) loadedValue(record *heldRecord) any {
	loaded := t.loadedCopy(record)
	if loaded == nil {
		return nil
	}
	value, err := wholeOf(record, loaded)
	if err != nil {
		return nil
	}
	return value
}

// wholeOf is the value of a handle whose tensor was read: the tensor, or for a ragged head the
// ragged value of its descriptor and offsets over it (docs/tensor-ragged.md, "Leases").
func wholeOf(record *heldRecord, loaded data.AnyTensor) (any, error) {
	ragged := record.head.Ragged
	if ragged == nil {
		return loaded, nil
	}
	return data.RaggedOf(ragged.Descriptor, ragged.Offsets, loaded)
}

// pinHandles keeps handles from being released while a request that carries them is in flight
// (docs/tensor-arguments.md, "Caller", step 5); a release in the meantime happens at
// unpinHandles.
func (t *leaseTables) pinHandles(handles []AnyTensorLease) {
	t.c.mu.Lock()
	defer t.c.mu.Unlock()
	for _, handle := range handles {
		handle.held().pins++
	}
}

// unpinHandles ends what pinHandles began, releasing what was released in the meantime.
func (t *leaseTables) unpinHandles(handles []AnyTensorLease) {
	var due []*heldRecord
	t.c.mu.Lock()
	for _, handle := range handles {
		record := handle.held()
		if record.pins > 0 {
			record.pins--
		}
		if record.pins == 0 && record.releasePending {
			record.releasePending = false
			due = append(due, record)
		}
	}
	t.c.mu.Unlock()
	t.releaseRecords(due)
}

// releaseHandles releases handles, with one LeaseEnded per connection for the result leases
// among them.
func (t *leaseTables) releaseHandles(handles []AnyTensorLease) {
	records := make([]*heldRecord, len(handles))
	for i, handle := range handles {
		records[i] = handle.held()
	}
	t.releaseRecords(records)
}

// releaseRecords releases what it can now and marks the pinned ones, connection by connection.
func (t *leaseTables) releaseRecords(records []*heldRecord) {
	byOwner := map[*leaseTables][]*heldRecord{}
	var owners []*leaseTables
	for _, record := range records {
		if _, seen := byOwner[record.owner]; !seen {
			owners = append(owners, record.owner)
		}
		byOwner[record.owner] = append(byOwner[record.owner], record)
	}
	for _, owner := range owners {
		owner.releaseOwn(byOwner[owner])
	}
}

func (t *leaseTables) releaseOwn(records []*heldRecord) {
	var notify []uint32
	t.c.mu.Lock()
	for _, record := range records {
		if record.session.ended || record.state != heldLive {
			continue
		}
		if record.pins > 0 {
			record.releasePending = true
			continue
		}
		record.state = heldReleased
		if t.held[record.id] == record {
			delete(t.held, record.id)
		}
		t.failTransfersLocked(record, transferFailed("Lease %d was released.", record.id))
		if record.kind == heldResult {
			notify = append(notify, record.id)
		}
	}
	t.c.mu.Unlock()
	t.pump()
	t.sendLeaseEnded(notify, nil)
}

// endHandles forgets argument handles at the end of their call, with no packet: the owner ends
// them with the call (docs/tensor-arguments.md, "Node"). A read of one fails from then on.
func (t *leaseTables) endHandles(handles []AnyTensorLease) {
	t.c.mu.Lock()
	for _, handle := range handles {
		record := handle.held()
		if record.owner == t && record.state == heldLive && !record.session.ended {
			t.endHeldLocked(record, nil, fmt.Sprintf("Lease %d ended with its call.", record.id), false)
		}
	}
	t.c.mu.Unlock()
	t.pump()
}

// releaseIDs releases ids this side was given and holds no handle for: a Leased reply to a call
// it gave up. Ids of this side's own parity are left alone.
func (t *leaseTables) releaseIDs(ids []uint32) {
	peer := 1 - t.c.ownLeaseParity()
	var released []uint32
	t.c.mu.Lock()
	for _, id := range ids {
		if data.ParityOf(id) != peer {
			continue
		}
		released = append(released, id)
		if record := t.held[id]; record != nil {
			t.endHeldLocked(record, nil, fmt.Sprintf("Lease %d was released.", id), false)
		}
	}
	t.c.mu.Unlock()
	t.pump()
	t.sendLeaseEnded(released, nil)
}

// endHeldLocked ends a lease this side holds: ended at its owner (LeaseEnded, ended true) or
// released here with no packet.
func (t *leaseTables) endHeldLocked(record *heldRecord, code *uint16, message string, ended bool) {
	if record.state != heldLive {
		return
	}
	record.state = heldReleased
	if ended {
		record.state = heldEnded
	}
	record.endCode = code
	if t.held[record.id] == record {
		delete(t.held, record.id)
	}
	t.failTransfersLocked(record, transferFailed("%s", message))
}

func (t *leaseTables) failTransfersLocked(record *heldRecord, err error) {
	for transfer := range record.transfers {
		t.failLocked(transfer, err)
	}
}

// refusalLocked is why a handle cannot be read: dead, released or ended; nil when it can.
func (t *leaseTables) refusalLocked(record *heldRecord) error {
	switch {
	case record.session.ended:
		return transferFailed("Lease %d belongs to a session that has closed.", record.id)
	case record.state == heldReleased:
		return transferFailed("Lease %d was released.", record.id)
	case record.state == heldEnded:
		return transferFailed("Lease %d ended (%s).", record.id, codeName(record.endCode))
	case record.stopped:
		return readStopped(record)
	}
	return nil
}

// readStopped is the error of a read of a lease whose call has ended at its deadline.
func readStopped(record *heldRecord) *core.Error {
	return transferFailed("A read of lease %d was stopped: the call has ended.", record.id)
}

// stopReads stops the reads of the argument handles of a call at its deadline, without ending the
// leases: what they have loaded stays readable until the function returns (docs/call-deadline.md,
// "Node", steps 3 and 5).
func (t *leaseTables) stopReads(handles []AnyTensorLease) {
	t.locked(func() {
		for _, handle := range handles {
			record := handle.held()
			if record.owner != t {
				continue
			}
			record.stopped = true
			t.failTransfersLocked(record, readStopped(record))
		}
	})
	t.pump()
}

// ---- holder: reading ----------------------------------------------------------------------------

// load reads the whole tensor of a lease, in chunks of the connection's ChunkBytes, in row-major
// order, within the connection's read window. A second call while it loads shares the load; a
// call after it gives the loaded tensor. A context that ends returns its error and leaves the
// load to whoever else waits for it.
func (t *leaseTables) load(ctx context.Context, record *heldRecord, progress func(done, total int64)) (data.AnyTensor, error) {
	c := t.c
	c.mu.Lock()
	// A dead handle fails, loaded or not (docs/tensor-arguments.md, "Sender: head or inline",
	// rule 4).
	if record.session.ended {
		err := t.refusalLocked(record)
		c.mu.Unlock()
		return nil, err
	}
	if loaded := record.loaded; loaded != nil {
		c.mu.Unlock()
		return loaded, nil
	}
	if err := t.refusalLocked(record); err != nil {
		c.mu.Unlock()
		return nil, err
	}
	transfer := record.loading
	if transfer == nil || transfer.finished {
		c.mu.Unlock()
		started, err := t.begin(record, make([]int, record.head.Rank()), record.head.Shape)
		if err != nil {
			return nil, err
		}
		c.mu.Lock()
		if err := t.refusalLocked(record); err != nil {
			c.mu.Unlock()
			return nil, err
		}
		if loaded := record.loaded; loaded != nil {
			c.mu.Unlock()
			return loaded, nil
		}
		if record.loading != nil && !record.loading.finished {
			transfer = record.loading // another call started it meanwhile
		} else {
			transfer = started
			transfer.whole = true
			record.loading = transfer
			t.startLocked(transfer)
		}
	}
	if progress != nil {
		transfer.progress = append(transfer.progress, progress)
	}
	c.mu.Unlock()
	t.pump()
	return t.wait(ctx, transfer, progress != nil, false)
}

// region reads a region of the tensor of a lease: one read, or the chunks of one box. Once the
// handle is loaded, the region is copied from the loaded tensor. The result is the caller's own.
// A context that ends stops the read.
func (t *leaseTables) region(ctx context.Context, record *heldRecord, offset, size []int) (data.AnyTensor, error) {
	c := t.c
	c.mu.Lock()
	if record.session.ended {
		err := t.refusalLocked(record)
		c.mu.Unlock()
		return nil, err
	}
	if !data.RegionFits(record.head.Shape, offset, size) {
		c.mu.Unlock()
		return nil, core.NewError(core.Exception, core.RuntimeException,
			data.LeaseErrors.LeaseRegion(record.id, record.head, offset, size))
	}
	if loaded := record.loaded; loaded != nil {
		c.mu.Unlock()
		return loaded.CopyRegion(offset, size)
	}
	if err := t.refusalLocked(record); err != nil {
		c.mu.Unlock()
		return nil, err
	}
	c.mu.Unlock()
	if elementsOf(size) == 0 {
		return data.NewZeroTensor(record.head.Element, size)
	}
	transfer, err := t.begin(record, offset, size)
	if err != nil {
		return nil, err
	}
	c.mu.Lock()
	if err := t.refusalLocked(record); err != nil {
		c.mu.Unlock()
		return nil, err
	}
	t.startLocked(transfer)
	c.mu.Unlock()
	t.pump()
	return t.wait(ctx, transfer, false, true)
}

// begin checks that a box can be held here, allocates its destination from the head and starts
// its chunks, which are cut one at a time as the window sends them.
func (t *leaseTables) begin(record *heldRecord, offset, size []int) (*leaseTransfer, error) {
	elements := elementsOf(size)
	if elements > maximumLoadedElements {
		return nil, core.NewError(core.Exception, core.RuntimeException, fmt.Sprintf(
			"Lease %d is %s; a box of %d elements is more than a tensor can hold here. Read it in parts with Region.",
			record.id, record.head, elements))
	}
	elementSize := data.TensorElementSize(record.head.Element)
	bytes := elements * int64(elementSize)
	buffer, err := data.NewZeroTensor(record.head.Element, size)
	if err != nil {
		return nil, core.NewError(core.Exception, core.RuntimeException, fmt.Sprintf(
			"Lease %d: %d bytes could not be allocated for %s: %v", record.id, bytes, record.head, err))
	}
	box := data.TensorBox{Offset: append([]int{}, offset...), Size: append([]int{}, size...)}
	return &leaseTransfer{
		record: record, box: box, totalBytes: bytes, buffer: buffer,
		chunks:      data.NewBoxChunks(box.Offset, box.Size, elementSize, t.c.chunkBytes()),
		outstanding: map[uint32]*time.Timer{}, done: make(chan struct{}),
	}, nil
}

// startLocked puts a transfer in the window's queue, whose chunks the window sends in row-major
// order.
func (t *leaseTables) startLocked(transfer *leaseTransfer) {
	transfer.record.transfers[transfer] = struct{}{}
	if transfer.chunks.Done() {
		t.finishLocked(transfer)
		return
	}
	transfer.queued = t.windowQueue.PushBack(transfer)
}

// dequeueLocked takes a transfer out of the window's queue in constant time: it walks neither the
// transfers queued nor their chunks.
func (t *leaseTables) dequeueLocked(transfer *leaseTransfer) {
	if transfer.queued == nil {
		return
	}
	t.windowQueue.Remove(transfer.queued)
	transfer.queued = nil
}

// clearQueueLocked empties the window's queue, each transfer forgetting its place in it.
func (t *leaseTables) clearQueueLocked() {
	for e := t.windowQueue.Front(); e != nil; e = e.Next() {
		e.Value.(*leaseTransfer).queued = nil
	}
	t.windowQueue.Init()
}

// wait waits for a transfer. With flush the progress the transfer reported has been told before
// it returns; with cancel a context that ends stops the transfer.
func (t *leaseTables) wait(ctx context.Context, transfer *leaseTransfer, flush, cancel bool) (data.AnyTensor, error) {
	select {
	case <-transfer.done:
	case <-ctx.Done():
		if cancel {
			t.c.mu.Lock()
			t.failLocked(transfer, ctx.Err())
			t.c.mu.Unlock()
			t.pump()
		}
		return nil, ctx.Err()
	}
	if transfer.err != nil {
		return nil, transfer.err
	}
	if flush {
		flushed := make(chan struct{})
		t.c.callbacks.post(func() { close(flushed) })
		select {
		case <-flushed:
		case <-t.c.closed:
		case <-ctx.Done():
		}
	}
	return transfer.result, nil
}

// pump sends reads while the connection's window has room, shared by every load and handle read:
// the chunks of the first transfer in the queue, then of the next. A chunk is cut only as a slot
// frees for it. Each read is registered, pending and outstanding, before it is sent, since its
// reply may come at once.
func (t *leaseTables) pump() {
	c := t.c
	for {
		c.mu.Lock()
		if t.windowOutstanding >= c.leaseSettings.LeaseReadWindow || t.windowQueue.Len() == 0 {
			c.mu.Unlock()
			return
		}
		transfer := t.windowQueue.Front().Value.(*leaseTransfer)
		chunk, ok := transfer.chunks.Next()
		if !ok || transfer.finished {
			t.dequeueLocked(transfer)
			c.mu.Unlock()
			continue
		}
		if transfer.chunks.Done() {
			t.dequeueLocked(transfer)
		}
		record := transfer.record
		if c.isClosed {
			t.failLocked(transfer, transferFailed("Lease %d could not be read: Connection closed.", record.id))
			c.mu.Unlock()
			continue
		}
		id := c.nextCallbackIDLocked()
		c.requests[id] = &pending{action: packet.GetLeaseRegion, callback: func(value any, err error) {
			t.chunkArrived(transfer, id, chunk, value, err)
		}}
		t.windowOutstanding++
		var timer *time.Timer
		if stall := c.leaseSettings.LeaseStallTimeout; stall > 0 {
			timer = time.AfterFunc(stall, func() { t.stalled(transfer, id, stall) })
		}
		transfer.outstanding[id] = timer
		issued, outstanding := t.issued, t.windowOutstanding
		c.mu.Unlock()
		if issued != nil {
			issued(outstanding)
		}

		value, err := data.ComposeLeaseRegionRequest(record.id, chunk.Offset, chunk.Size)
		var message []byte
		if err == nil {
			message, err = packet.ComposeRequest(packet.GetLeaseRegion, id, value)
		}
		if err == nil {
			err = c.Send(message)
		}
		if err != nil {
			c.mu.Lock()
			if t.settleLocked(transfer, id) {
				t.failLocked(transfer, transferFailed("Lease %d could not be read: %s", record.id, errorText(err)))
			}
			c.mu.Unlock()
		}
	}
}

// settleLocked frees the window slot of a read and forgets it; false when the read was already
// given up.
func (t *leaseTables) settleLocked(transfer *leaseTransfer, callbackID uint32) bool {
	timer, ok := transfer.outstanding[callbackID]
	if !ok {
		return false
	}
	if timer != nil {
		timer.Stop()
	}
	delete(transfer.outstanding, callbackID)
	delete(t.c.requests, callbackID)
	if t.windowOutstanding > 0 {
		t.windowOutstanding--
	}
	return true
}

// chunkArrived takes the answer to a read. Replies are delivered as they are parsed, not through
// the queue that orders notifications: a lease has no ordering duty.
func (t *leaseTables) chunkArrived(transfer *leaseTransfer, callbackID uint32, chunk data.TensorBox, value any, failure error) {
	defer t.pump()
	c := t.c
	c.mu.Lock()
	defer c.mu.Unlock()
	if !t.settleLocked(transfer, callbackID) || transfer.finished {
		return
	}
	record := transfer.record
	if failure != nil {
		t.failLocked(transfer, transferFailed("Lease %d could not be read: %s", record.id, errorText(failure)))
		return
	}
	reason := ""
	age, region, err := data.ReadRegionReply(value)
	switch {
	case err != nil:
		reason = errorText(err)
	case age != 0:
		// A lease has one revision.
		reason = fmt.Sprintf("Lease %d was answered with age %d; a lease has one revision, 0.", record.id, age)
	case region.Type().Element != record.head.Element || !sameExtents(region.Type().Sizes, chunk.Size):
		reason = fmt.Sprintf("Lease %d was answered with %s for a region of size %s.", record.id, region, extentsText(chunk.Size))
	default:
		at := make([]int, len(chunk.Offset))
		for i, start := range chunk.Offset {
			at[i] = start - transfer.box.Offset[i]
		}
		if err := transfer.buffer.AssignRegion(data.TensorRegion{Offset: at, Value: region}); err != nil {
			reason = err.Error()
		}
	}
	if reason != "" {
		t.failLocked(transfer, transferFailed("%s", reason))
		return
	}
	transfer.doneBytes += elementsOf(chunk.Size) * int64(data.TensorElementSize(record.head.Element))
	done, total := transfer.doneBytes, transfer.totalBytes
	for _, progress := range transfer.progress {
		progress := progress
		c.callbacks.post(func() { progress(done, total) })
	}
	if transfer.chunks.Done() && len(transfer.outstanding) == 0 {
		t.finishLocked(transfer)
	}
}

// stalled fails a transfer whose read had no reply for LeaseStallTimeout.
func (t *leaseTables) stalled(transfer *leaseTransfer, callbackID uint32, stall time.Duration) {
	t.c.mu.Lock()
	if _, outstanding := transfer.outstanding[callbackID]; outstanding && !transfer.finished {
		t.failLocked(transfer, core.ManagementError(core.Timeout, "A read of lease %d had no reply for %d ms.",
			transfer.record.id, stall.Milliseconds()))
	}
	t.c.mu.Unlock()
	t.pump()
}

func (t *leaseTables) finishLocked(transfer *leaseTransfer) {
	transfer.finished = true
	record := transfer.record
	delete(record.transfers, transfer)
	transfer.result = transfer.buffer
	if transfer.whole && record.loading == transfer {
		record.loaded = transfer.buffer
		record.loading = nil
	}
	close(transfer.done)
}

// failLocked fails a transfer: its outstanding reads leave the pending table and free their
// window slots, it leaves the window's queue with the chunks it has not cut, and a late reply to
// one of its reads is ignored, as one to an unknown callback id is. The caller pumps the window
// once the mutex is released.
func (t *leaseTables) failLocked(transfer *leaseTransfer, err error) {
	if transfer.finished {
		return
	}
	transfer.finished = true
	for id, timer := range transfer.outstanding {
		if timer != nil {
			timer.Stop()
		}
		delete(t.c.requests, id)
		if t.windowOutstanding > 0 {
			t.windowOutstanding--
		}
	}
	transfer.outstanding = map[uint32]*time.Timer{}
	t.dequeueLocked(transfer)
	transfer.chunks = nil
	record := transfer.record
	delete(record.transfers, transfer)
	if record.loading == transfer {
		record.loading = nil
	}
	transfer.err = err
	close(transfer.done)
}

// cancelLoad stops the load of a handle that is no longer wanted, without ending the lease.
func (t *leaseTables) cancelLoad(record *heldRecord) {
	t.c.mu.Lock()
	if loading := record.loading; loading != nil && !loading.finished {
		t.failLocked(loading, transferFailed("The load of lease %d was stopped.", record.id))
	}
	t.c.mu.Unlock()
	t.pump()
}

// ---- holder: loading the leased values of a call ------------------------------------------------

// admitArguments admits argument bytes against MaximumArgumentLoad of the connection and then of
// the process, the warehouse's (docs/tensor-arguments.md, "Node", step 4, and "Limits and memory
// bounds", "The process bounds"): more than either bound alone is Management ParserLimitExceeded
// at once, with the connection's message when both are passed; bytes that fit alone but not
// beside the calls in progress wait, first come first served, for the connection and then, still
// counted by the connection, for the process, and a wait longer than LeaseStallTimeout in all is
// Management Timeout.
func (t *leaseTables) admitArguments(ctx context.Context, bytes int64) (*leaseAdmission, error) {
	c := t.c
	c.mu.Lock()
	maximum := c.leaseSettings.MaximumArgumentLoad
	if maximum > 0 && bytes > maximum {
		c.mu.Unlock()
		return nil, core.ManagementError(core.ParserLimitExceeded,
			"The leased arguments of the call are %d bytes, above maximumArgumentLoad (%d).", bytes, maximum)
	}
	if w := c.warehouse; w != nil {
		if process := w.MaximumArgumentLoad(); process > 0 && bytes > process {
			c.mu.Unlock()
			return nil, core.ManagementError(core.ParserLimitExceeded,
				"The leased arguments of the call are %d bytes, above maximumArgumentLoad of this process (%d).", bytes, process)
		}
	}
	if t.session.ended {
		c.mu.Unlock()
		return nil, transferFailed("The connection has closed.")
	}
	wait := &admissionWait{bytes: bytes, session: t.session, ready: make(chan admissionResult, 1)}
	// One stall timeout over both waits, from the start of the first. It is set before the call
	// is queued: the process may admit it from another connection's goroutine, which stops it.
	if stall := c.leaseSettings.LeaseStallTimeout; stall > 0 {
		wait.timer = time.AfterFunc(stall, func() {
			c.mu.Lock()
			defer c.mu.Unlock()
			if t.stopWaitingLocked(wait) {
				wait.ready <- admissionResult{err: core.ManagementError(core.Timeout,
					"The call waited %d ms for %d bytes of argument load.", stall.Milliseconds(), bytes)}
			}
		})
	}
	t.admissions = append(t.admissions, wait)
	t.admitWaitingLocked()
	c.mu.Unlock()

	select {
	case result := <-wait.ready:
		return result.admission, result.err
	case <-ctx.Done():
		c.mu.Lock()
		if t.stopWaitingLocked(wait) {
			c.mu.Unlock()
			return nil, ctx.Err()
		}
		c.mu.Unlock()
		// Settled meanwhile: what was granted goes back.
		if result := <-wait.ready; result.admission != nil {
			result.admission.release()
		}
		return nil, ctx.Err()
	}
}

// stopWaitingLocked takes a call out of the queue it waits in, the connection's or the
// process's, and gives back what its connection counted for it; false when it no longer waits.
func (t *leaseTables) stopWaitingLocked(wait *admissionWait) bool {
	removed := false
	for i, entry := range t.admissions {
		if entry == wait {
			t.admissions = append(t.admissions[:i:i], t.admissions[i+1:]...)
			removed = true
			break
		}
	}
	if !removed && wait.process != nil && t.c.warehouse != nil {
		removed = t.c.warehouse.LeaveArgumentLoadQueue(wait.process)
	}
	if !removed {
		return false
	}
	if wait.timer != nil {
		wait.timer.Stop()
	}
	if wait.counted && wait.session == t.session {
		t.admitted = max(0, t.admitted-wait.bytes)
	}
	wait.counted = false
	// Whoever waited behind it may fit now.
	t.admitWaitingLocked()
	return true
}

// admitWaitingLocked admits the calls at the head of the connection's queue while they fit, and
// passes each to the process's queue, where it still counts against the connection; without a
// warehouse the connection's admission is the whole of it.
func (t *leaseTables) admitWaitingLocked() {
	maximum := t.c.leaseSettings.MaximumArgumentLoad
	warehouse := t.c.warehouse
	for len(t.admissions) > 0 {
		next := t.admissions[0]
		if maximum > 0 && t.admitted+next.bytes > maximum {
			return
		}
		t.admissions = t.admissions[1:]
		t.admitted += next.bytes
		next.counted = true
		admission := &leaseAdmission{tables: t, session: next.session, bytes: next.bytes}
		if warehouse == nil {
			if next.timer != nil {
				next.timer.Stop()
			}
			next.ready <- admissionResult{admission: admission}
			continue
		}
		admission.warehouse = warehouse
		// Granted runs under the warehouse's lock, perhaps for a call of another connection: it
		// only stops the timer and hands over the admission.
		wait := next
		next.process = &resource.ArgumentLoadWait{Bytes: next.bytes, Owner: next.session, Call: next, Granted: func() {
			if wait.timer != nil {
				wait.timer.Stop()
			}
			wait.ready <- admissionResult{admission: admission}
		}}
		warehouse.QueueArgumentLoad(next.process)
	}
}

// loadArguments loads the leased arguments of a call this side runs: admitted against
// MaximumArgumentLoad first, then loaded within the read window. The admission is the caller's
// to release when the call ends; the handles end with it (endHandles). extraBytes are bytes the
// call loads besides handles, admitted with them.
func (t *leaseTables) loadArguments(ctx context.Context, handles []AnyTensorLease, extraBytes int64) ([]any, *leaseAdmission, error) {
	bytes := extraBytes
	for _, handle := range handles {
		bytes += handle.Head().ByteLength()
	}
	admission, err := t.admitArguments(ctx, bytes)
	if err != nil {
		return nil, nil, err
	}
	tensors, err := t.loadEach(ctx, handles, false)
	if err != nil {
		admission.release()
		return nil, nil, err
	}
	return tensors, admission, nil
}

// loadResult loads the leased tensors of a result (docs/tensor-arguments.md, "Caller", step 4):
// above MaximumResultLoad together, nothing is read, every lease is released and the load fails
// with Management ParserLimitExceeded. Each lease is released as its load completes; a load that
// fails releases the rest.
func (t *leaseTables) loadResult(ctx context.Context, handles []AnyTensorLease, extraBytes int64) ([]any, error) {
	bytes := extraBytes
	for _, handle := range handles {
		bytes += handle.Head().ByteLength()
	}
	if maximum := t.c.LeaseSettings().MaximumResultLoad; maximum > 0 && bytes > maximum {
		t.releaseHandles(handles)
		return nil, core.ManagementError(core.ParserLimitExceeded,
			"The leased result is %d bytes, above maximumResultLoad (%d).", bytes, maximum)
	}
	return t.loadEach(ctx, handles, true)
}

// loadEach loads handles: each gives its tensor, or the ragged value of a ragged head.
func (t *leaseTables) loadEach(ctx context.Context, handles []AnyTensorLease, release bool) ([]any, error) {
	type outcome struct {
		index  int
		tensor any
		err    error
	}
	results := make(chan outcome, len(handles))
	for i, handle := range handles {
		go func(i int, record *heldRecord) {
			tensor, err := record.owner.load(ctx, record, nil)
			var value any
			if err == nil {
				value, err = wholeOf(record, tensor)
			}
			results <- outcome{i, value, err}
		}(i, handle.held())
	}
	tensors := make([]any, len(handles))
	for range handles {
		result := <-results
		if result.err != nil {
			if release {
				t.releaseHandles(handles)
			} else {
				for _, handle := range handles {
					handle.held().owner.cancelLoad(handle.held())
				}
			}
			return nil, result.err
		}
		tensors[result.index] = result.tensor
		if release {
			t.releaseHandles(handles[result.index : result.index+1])
		}
	}
	return tensors, nil
}

// ---- the session --------------------------------------------------------------------------------

// closeLocked ends the session (docs/tensor-arguments.md, "Failure, timeout and connection
// loss"): both tables end, loads and reads fail with TransferFailed, waiting admissions fail, and
// every handle of the session is dead. The next session allocates ids from the start. It runs
// with c.mu held, before the pending requests fail, so the reads of failed loads leave them.
func (t *leaseTables) closeLocked() {
	ended := t.session
	t.session.ended = true
	t.session = &leaseSession{}

	t.waiting = nil
	t.pendingReads = 0
	t.rekick = false
	for _, lease := range t.owned {
		t.endOwnedLocked(lease)
	}
	t.owned = map[uint32]*ownedLease{}
	t.nextID = 0

	// The queued reads go first: failing a transfer frees window slots, and a read still queued
	// would be started then, only to fail on the closed connection.
	t.clearQueueLocked()
	closed := transferFailed("Connection closed.")
	for _, record := range t.held {
		if record.state != heldLive {
			continue
		}
		record.state = heldEnded
		t.failTransfersLocked(record, closed)
	}
	t.held = map[uint32]*heldRecord{}
	t.clearQueueLocked()
	t.windowOutstanding = 0

	// The calls of the session leave both counts: those that wait, here or for the process, fail;
	// what the process counted for those in progress is given back.
	waiting := t.admissions
	if w := t.c.warehouse; w != nil {
		for _, left := range w.ReleaseArgumentLoads(ended) {
			if wait, ok := left.Call.(*admissionWait); ok {
				waiting = append(waiting, wait)
			}
		}
	}
	for _, wait := range waiting {
		if wait.timer != nil {
			wait.timer.Stop()
		}
		wait.ready <- admissionResult{err: closed}
	}
	t.admissions = nil
	t.admitted = 0
}

// ---- the handle ---------------------------------------------------------------------------------

// AnyTensorLease is a TensorLease of any element type: every *TensorLease[E]. It is what a
// handle is where its element type is not known in advance, as in a dynamic value.
type AnyTensorLease interface {
	// LeaseID is the lease id the owner gave the tensor on this connection.
	LeaseID() uint32
	// Head is the element type and the shape of the leased tensor.
	Head() *data.TensorHead
	// Connection is the connection the lease was received on.
	Connection() *Connection
	// IsDead reports that the session the lease was received on has closed.
	IsDead() bool
	// IsReleased reports that this side released the lease.
	IsReleased() bool
	// IsEnded reports that the owner ended the lease, or that the session closed.
	IsEnded() bool
	// EndCode is the code the owner ended the lease with; false for none, or while it is live.
	EndCode() (core.ExceptionCode, bool)
	// IsLoaded reports that the whole tensor has been loaded; reads are then answered from the
	// copy.
	IsLoaded() bool
	// LoadTensor is Load, for any element type.
	LoadTensor(ctx context.Context, progress func(done, total int64)) (data.AnyTensor, error)
	// RegionTensor is Region, for any element type.
	RegionTensor(ctx context.Context, offset, size []int) (data.AnyTensor, error)
	// Release ends the lease.
	Release()
	String() string
	held() *heldRecord
}

// TensorLease is a tensor this side holds a lease on (docs/tensor-arguments.md, "Concepts",
// handle): the head, and the elements read from the owner on demand. A function that declares a
// *TensorLease[E] parameter, or a caller that asks for handles, gets one in place of a loaded
// tensor. In a type definition a *TensorLease[E] is declared as a *data.Tensor[E] is.
//
// A handle belongs to the session it was received on. Once that session has closed it is dead:
// reading it fails with TransferFailed and releasing it sends nothing. The owner's idle timeout
// ends a result lease nobody releases.
type TensorLease[E data.TensorElement] struct {
	leaseHandle
}

// leaseHandle is what every handle has: the record it reads through.
type leaseHandle struct {
	record *heldRecord
}

// newTensorLease is the handle of a record, of the element type of its head: a *RaggedLease[E]
// for a ragged head, a *TensorLease[E] otherwise.
func newTensorLease(record *heldRecord) AnyTensorLease {
	if record.head.Ragged != nil {
		return newRaggedLease(record)
	}
	switch record.head.Element {
	case data.TruBool:
		return &TensorLease[bool]{leaseHandle{record}}
	case data.TruUInt8:
		return &TensorLease[uint8]{leaseHandle{record}}
	case data.TruInt8:
		return &TensorLease[int8]{leaseHandle{record}}
	case data.TruUInt16:
		return &TensorLease[uint16]{leaseHandle{record}}
	case data.TruInt16:
		return &TensorLease[int16]{leaseHandle{record}}
	case data.TruFloat16:
		return &TensorLease[data.Float16]{leaseHandle{record}}
	case data.TruBFloat16:
		return &TensorLease[data.BFloat16]{leaseHandle{record}}
	case data.TruFloat8E4M3:
		return &TensorLease[data.Float8E4M3]{leaseHandle{record}}
	case data.TruFloat8E5M2:
		return &TensorLease[data.Float8E5M2]{leaseHandle{record}}
	case data.TruUInt32:
		return &TensorLease[uint32]{leaseHandle{record}}
	case data.TruInt32:
		return &TensorLease[int32]{leaseHandle{record}}
	case data.TruUInt64:
		return &TensorLease[uint64]{leaseHandle{record}}
	case data.TruInt64:
		return &TensorLease[int64]{leaseHandle{record}}
	case data.TruFloat32:
		return &TensorLease[float32]{leaseHandle{record}}
	}
	return &TensorLease[float64]{leaseHandle{record}}
}

func newRaggedLease(record *heldRecord) AnyTensorLease {
	switch record.head.Element {
	case data.TruBool:
		return &RaggedLease[bool]{leaseHandle{record}}
	case data.TruUInt8:
		return &RaggedLease[uint8]{leaseHandle{record}}
	case data.TruInt8:
		return &RaggedLease[int8]{leaseHandle{record}}
	case data.TruUInt16:
		return &RaggedLease[uint16]{leaseHandle{record}}
	case data.TruInt16:
		return &RaggedLease[int16]{leaseHandle{record}}
	case data.TruFloat16:
		return &RaggedLease[data.Float16]{leaseHandle{record}}
	case data.TruBFloat16:
		return &RaggedLease[data.BFloat16]{leaseHandle{record}}
	case data.TruFloat8E4M3:
		return &RaggedLease[data.Float8E4M3]{leaseHandle{record}}
	case data.TruFloat8E5M2:
		return &RaggedLease[data.Float8E5M2]{leaseHandle{record}}
	case data.TruUInt32:
		return &RaggedLease[uint32]{leaseHandle{record}}
	case data.TruInt32:
		return &RaggedLease[int32]{leaseHandle{record}}
	case data.TruUInt64:
		return &RaggedLease[uint64]{leaseHandle{record}}
	case data.TruInt64:
		return &RaggedLease[int64]{leaseHandle{record}}
	case data.TruFloat32:
		return &RaggedLease[float32]{leaseHandle{record}}
	}
	return &RaggedLease[float64]{leaseHandle{record}}
}

func (l *leaseHandle) held() *heldRecord { return l.record }

func (l *leaseHandle) LeaseID() uint32         { return l.record.id }
func (l *leaseHandle) Head() *data.TensorHead  { return l.record.head }
func (l *leaseHandle) Connection() *Connection { return l.record.owner.c }

func (l *leaseHandle) state() (state heldState, dead bool, code *uint16, loaded bool) {
	l.record.owner.locked(func() {
		state, dead, code, loaded = l.record.state, l.record.session.ended, l.record.endCode, l.record.loaded != nil
	})
	return
}

func (l *leaseHandle) IsDead() bool {
	_, dead, _, _ := l.state()
	return dead
}

func (l *leaseHandle) IsReleased() bool {
	state, _, _, _ := l.state()
	return state == heldReleased
}

func (l *leaseHandle) IsEnded() bool {
	state, dead, _, _ := l.state()
	return state == heldEnded || dead
}

func (l *leaseHandle) EndCode() (core.ExceptionCode, bool) {
	_, _, code, _ := l.state()
	if code == nil {
		return 0, false
	}
	return core.ExceptionCode(*code), true
}

func (l *leaseHandle) IsLoaded() bool {
	_, _, _, loaded := l.state()
	return loaded
}

func (l *leaseHandle) LoadTensor(ctx context.Context, progress func(done, total int64)) (data.AnyTensor, error) {
	return l.record.owner.load(ctx, l.record, progress)
}

func (l *leaseHandle) RegionTensor(ctx context.Context, offset, size []int) (data.AnyTensor, error) {
	return l.record.owner.region(ctx, l.record, offset, size)
}

// Release ends the lease: the owner may free the tensor. It sends LeaseEnded for a result lease
// of a live session; an argument lease ends with its call and sends nothing, and so does a
// handle whose session has closed. A loaded copy stays readable. A handle that a request in
// flight carries is released when that request ends.
func (l *leaseHandle) Release() { l.record.owner.releaseRecords([]*heldRecord{l.record}) }

// String is "Lease 2: Tensor<Float32>[2048,1024]".
func (l *leaseHandle) String() string {
	return fmt.Sprintf("Lease %d: %s", l.record.id, l.record.head)
}

// TensorElement is the element type of the tensor a *TensorLease[E] stands for; it does not use
// its receiver (data.TensorLeaseType).
func (*TensorLease[E]) TensorElement() data.TruIdentifier {
	return (&data.Tensor[E]{}).Type().Element
}

// Load loads the whole tensor, in chunks of the connection's chunk size, in row-major order,
// within the connection's read window. A second call while it loads shares the load; a call
// after it gives the loaded tensor. progress, when given, is told the bytes received and the
// bytes in total after every chunk, before Load returns.
func (l *TensorLease[E]) Load(ctx context.Context, progress func(done, total int64)) (*data.Tensor[E], error) {
	tensor, err := l.LoadTensor(ctx, progress)
	if err != nil {
		return nil, err
	}
	return tensor.(*data.Tensor[E]), nil
}

// Region reads a region of the tensor: one read, or the chunks of one box. Once the handle is
// loaded the region is copied from the loaded tensor. The result is the caller's own.
func (l *TensorLease[E]) Region(ctx context.Context, offset, size []int) (*data.Tensor[E], error) {
	tensor, err := l.RegionTensor(ctx, offset, size)
	if err != nil {
		return nil, err
	}
	return tensor.(*data.Tensor[E]), nil
}

// TensorLeaseOf is the handle of element type E that handle is; false when it is of another.
func TensorLeaseOf[E data.TensorElement](handle AnyTensorLease) (*TensorLease[E], bool) {
	typed, ok := handle.(*TensorLease[E])
	return typed, ok
}

// RaggedLease is a ragged value this side holds a lease on (docs/tensor-ragged.md, "Leases"):
// the head, whose Ragged holds the descriptor and the offsets, and the elements of the values
// tensor read from the owner on demand. A function that declares a *RaggedLease[E] parameter,
// or a caller that asks for handles, gets one in place of a loaded ragged value. In a type
// definition a *RaggedLease[E] is declared as a *data.RaggedTensor[E] is.
//
// LoadTensor and RegionTensor read the values tensor; Load gives the ragged value.
type RaggedLease[E data.TensorElement] struct {
	leaseHandle
}

// RaggedElement is the element type of the ragged value a *RaggedLease[E] stands for; it does
// not use its receiver (data.RaggedLeaseType).
func (*RaggedLease[E]) RaggedElement() data.TruIdentifier {
	return (&data.Tensor[E]{}).Type().Element
}

// Load loads the values tensor, as TensorLease.Load loads a tensor, and gives the ragged value of
// the head's offsets over it.
func (l *RaggedLease[E]) Load(ctx context.Context, progress func(done, total int64)) (*data.RaggedTensor[E], error) {
	value, err := l.LoadRagged(ctx, progress)
	if err != nil {
		return nil, err
	}
	return value.(*data.RaggedTensor[E]), nil
}

// LoadRagged is Load, for any element type.
func (l *RaggedLease[E]) LoadRagged(ctx context.Context, progress func(done, total int64)) (data.AnyRaggedTensor, error) {
	values, err := l.LoadTensor(ctx, progress)
	if err != nil {
		return nil, err
	}
	value, err := wholeOf(l.record, values)
	if err != nil {
		return nil, err
	}
	return value.(data.AnyRaggedTensor), nil
}

// Region reads a region of the values tensor, as TensorLease.Region does.
func (l *RaggedLease[E]) Region(ctx context.Context, offset, size []int) (*data.Tensor[E], error) {
	tensor, err := l.RegionTensor(ctx, offset, size)
	if err != nil {
		return nil, err
	}
	return tensor.(*data.Tensor[E]), nil
}

// RaggedLeaseOf is the ragged handle of element type E that handle is; false when it is of another
// or not ragged.
func RaggedLeaseOf[E data.TensorElement](handle AnyTensorLease) (*RaggedLease[E], bool) {
	typed, ok := handle.(*RaggedLease[E])
	return typed, ok
}
