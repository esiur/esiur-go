package ep

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
)

// Tensors above the limits as arguments and return values (docs/tensor-arguments.md), the lease
// tables of a connection, between a Go client and a Go node over TCP. The client opened the
// connection and allocates even ids; the node's end accepted it and allocates odd ids. Leases
// are registered and handles made through the tables directly: the call flow that does it for
// arguments and results is built on them.

type leasePair struct {
	node *hostedNode
	// client is the connection the client opened; server the node's end of it.
	client, server *Connection
}

func startLeasePair(t *testing.T, serverCfg ServerConfig, clientCfg Config) *leasePair {
	t.Helper()
	node := host(t, serverCfg)
	client, err := Connect(timeout(t), node.tcp, clientCfg)
	must(t, err)
	t.Cleanup(client.Close)
	eventually(t, func() bool {
		connections := node.server.Connections()
		return len(connections) == 1 && connections[0].IsAuthenticated()
	})
	return &leasePair{node: node, client: client, server: node.server.Connections()[0]}
}

// counting is a float tensor of shape whose element i is i.
func counting(shape ...int) *data.Tensor[float32] {
	count := 1
	for _, size := range shape {
		count *= size
	}
	values := make([]float32, count)
	for i := range values {
		values[i] = float32(i)
	}
	return data.MustTensor(shape, values)
}

// register registers result leases (call nil) or argument leases of call on c.
func register(t *testing.T, c *Connection, call any, tensors ...data.AnyTensor) []uint32 {
	t.Helper()
	sources := make([]any, len(tensors))
	for i, tensor := range tensors {
		sources[i] = tensor
	}
	ids, err := c.leases.registerOwnedLeases(sources, call)
	must(t, err)
	return ids
}

// hold is the handle on c of lease id serving tensor at the peer.
func hold(t *testing.T, c *Connection, id uint32, tensor data.AnyTensor, kind heldKind) AnyTensorLease {
	t.Helper()
	handle, err := c.leases.createHandle(&data.LeaseRef{LeaseID: id, Head: data.HeadOf(tensor)}, kind)
	must(t, err)
	return handle
}

// readRaw sends a GetLeaseRegion and returns the region of its reply.
func readRaw(ctx context.Context, c *Connection, id uint32, offset, size []int) (data.AnyTensor, error) {
	value, err := c.Request(ctx, packet.GetLeaseRegion, id, wireOffset(offset), wireOffset(size))
	if err != nil {
		return nil, err
	}
	age, region, err := data.ReadRegionReply(value)
	if err == nil && age != 0 {
		err = fmt.Errorf("a lease read was answered with age %d", age)
	}
	return region, err
}

// readAsync sends a GetLeaseRegion whose answer done takes, on the goroutine that reads.
func readAsync(t *testing.T, c *Connection, id uint32, offset, size []int, done func(value any, err error)) {
	t.Helper()
	value, err := data.ComposeLeaseRegionRequest(id, offset, size)
	must(t, err)
	_, err = c.startComposed(packet.GetLeaseRegion, &pending{callback: done}, value)
	must(t, err)
}

func expectError(t *testing.T, err error, kind core.ErrorType, code core.ExceptionCode, message string) {
	t.Helper()
	var e *core.Error
	if !errors.As(err, &e) {
		t.Fatalf("%v (%T) is not an Esiur error", err, err)
	}
	if e.Type != kind || e.Code != code || (message != "" && e.Message != message) {
		t.Fatalf("got %v %v %q, want %v %v %q", e.Type, e.Code, e.Message, kind, code, message)
	}
}

// hooks changes what tests replace in the tables of c.
func hooks(c *Connection, f func(t *leaseTables)) { c.leases.locked(func() { f(c.leases) }) }

// fakeUnsent replaces what the socket of c reports as unsent.
func fakeUnsent(c *Connection, guardBound int64) *atomic.Int64 {
	unsent := &atomic.Int64{}
	hooks(c, func(t *leaseTables) {
		t.guardBound = guardBound
		t.unsent = func() int { return int(unsent.Load()) }
	})
	return unsent
}

// drained sets what the socket reports as unsent and tells the guard, as the write path does.
func drained(c *Connection, unsent *atomic.Int64, value int64) {
	unsent.Store(value)
	c.leases.kickDrain()
}

func pendingRequests(c *Connection) (n int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.requests)
}

// settled is a call made in its own goroutine, whose result is read once.
type settled[T any] struct {
	done  chan struct{}
	value T
	err   error
}

func async[T any](f func() (T, error)) *settled[T] {
	s := &settled[T]{done: make(chan struct{})}
	go func() {
		defer close(s.done)
		s.value, s.err = f()
	}()
	return s
}

func (s *settled[T]) isDone() bool {
	select {
	case <-s.done:
		return true
	default:
		return false
	}
}

func (s *settled[T]) wait(t *testing.T) (T, error) {
	t.Helper()
	select {
	case <-s.done:
	case <-time.After(10 * time.Second):
		t.Fatal("the call did not end")
	}
	return s.value, s.err
}

// ---- lease ids ------------------------------------------------------------------------------------

func TestLeaseIDsAreAllocatedByTheRoleOnTheConnection(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	tensor := counting(2, 3)
	if ids := register(t, pair.server, nil, tensor, tensor); !reflect.DeepEqual(ids, []uint32{1, 3}) {
		t.Fatalf("the side that accepted the connection allocated %v", ids)
	}
	if ids := register(t, pair.client, "call", tensor, tensor); !reflect.DeepEqual(ids, []uint32{2, 4}) {
		t.Fatalf("the side that opened the connection allocated %v", ids)
	}
}

func TestLeaseIDsCountUpWrapWithinTheirParitySkipLiveIDsAndNeverGiveZero(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	tensor := counting(1)
	if ids := register(t, pair.server, nil, tensor); ids[0] != 1 {
		t.Fatalf("the first odd id is %d", ids[0])
	}
	hooks(pair.server, func(l *leaseTables) { l.nextID = 0xffff_ffff })
	// 0xFFFFFFFF, then the start of the parity again, where 1 is live.
	if ids := register(t, pair.server, nil, tensor, tensor); !reflect.DeepEqual(ids, []uint32{0xffff_ffff, 3}) {
		t.Fatalf("the odd ids wrapped to %v", ids)
	}
	hooks(pair.client, func(l *leaseTables) { l.nextID = 0xffff_fffe })
	if ids := register(t, pair.client, nil, tensor, tensor); !reflect.DeepEqual(ids, []uint32{0xffff_fffe, 2}) {
		t.Fatalf("the even ids wrapped to %v", ids)
	}
}

func TestTheLeaseTablesAreEmptyAfterAClose(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	tensor := counting(4)
	ids := register(t, pair.server, nil, tensor)
	hold(t, pair.client, ids[0], tensor, heldResult)
	if pair.server.leases.ownedCount() != 1 || pair.client.leases.heldCount() != 1 {
		t.Fatal("the lease is neither owned nor held")
	}
	pair.client.Close()
	eventually(t, func() bool { return pair.server.leases.ownedCount() == 0 })
	if pair.client.leases.heldCount() != 0 || pair.server.leases.ownedResultBytes() != 0 {
		t.Fatal("a table outlived its session")
	}
}

// ---- GetLeaseRegion ---------------------------------------------------------------------------

func TestALeaseIsReadByRegionAndLoadedInChunksWithProgress(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{TensorChunkSize: 32})
	ctx := timeout(t)
	tensor := counting(8, 4) // 128 bytes: four chunks of two rows
	ids := register(t, pair.server, nil, tensor)
	handle := hold(t, pair.client, ids[0], tensor, heldResult)
	typed, ok := TensorLeaseOf[float32](handle)
	if !ok || handle.LeaseID() != 1 || handle.Head().String() != "Tensor<Float32>[8,4]" ||
		handle.Connection() != pair.client || handle.String() != "Lease 1: Tensor<Float32>[8,4]" {
		t.Fatalf("the handle is %v", handle)
	}

	region, err := typed.Region(ctx, []int{1, 1}, []int{2, 2})
	must(t, err)
	if !reflect.DeepEqual(region.Shape, []int{2, 2}) || !reflect.DeepEqual(region.Data, []float32{5, 6, 9, 10}) {
		t.Fatalf("the region is %v %v", region.Shape, region.Data)
	}
	// A box that spans several chunks is read in pieces into one tensor.
	box, err := typed.Region(ctx, []int{1, 0}, []int{5, 4})
	must(t, err)
	if !reflect.DeepEqual(box.Data, tensor.Data[4:24]) {
		t.Fatalf("the box is %v", box.Data)
	}

	var progress [][2]int64
	loaded, err := typed.Load(ctx, func(done, total int64) { progress = append(progress, [2]int64{done, total}) })
	must(t, err)
	if !reflect.DeepEqual(loaded.Data, tensor.Data) {
		t.Fatalf("the load is %v", loaded.Data)
	}
	if !reflect.DeepEqual(progress, [][2]int64{{32, 128}, {64, 128}, {96, 128}, {128, 128}}) {
		t.Fatalf("the progress is %v", progress)
	}
	again, err := typed.Load(ctx, nil)
	if err != nil || again != loaded || !handle.IsLoaded() {
		t.Fatal("a loaded handle loads again")
	}
	// Answered from the copy: no read leaves.
	last, err := typed.Region(ctx, []int{7, 3}, []int{1, 1})
	if err != nil || !reflect.DeepEqual(last.Data, []float32{31}) || pair.client.leases.outstandingReads() != 0 {
		t.Fatalf("the last element is %v (%v)", last, err)
	}
	empty, err := typed.Region(ctx, []int{1, 1}, []int{0, 2})
	if err != nil || len(empty.Data) != 0 {
		t.Fatalf("an empty region is %v (%v)", empty, err)
	}
}

func TestGetLeaseRegionRefusesAnIDThatIsNoLiveLeaseOfTheOwner(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	ids := register(t, pair.server, nil, counting(2, 3))
	// Never held, of the other parity, 0.
	for _, id := range []uint32{5, 2, 0} {
		_, err := readRaw(ctx, pair.client, id, []int{0, 0}, []int{1, 1})
		expectError(t, err, core.Management, core.LeaseNotFound, fmt.Sprintf("Lease %d is not held on this connection.", id))
	}
	pair.server.leases.endOwnedLeases(ids, false, nil)
	_, err := readRaw(ctx, pair.client, ids[0], []int{0, 0}, []int{1, 1})
	expectError(t, err, core.Management, core.LeaseNotFound, "")
}

func TestGetLeaseRegionRefusesARegionOutsideTheShape(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	ids := register(t, pair.server, nil, counting(2, 3))
	_, err := readRaw(timeout(t), pair.client, ids[0], []int{1, 0}, []int{1, 4})
	expectError(t, err, core.Exception, core.RuntimeException,
		"Lease 1 is Tensor<Float32>[2,3] and has no region of size [1,4] at offset [1,0].")
}

func TestGetLeaseRegionRefusesARegionAboveTheOwnersOwnBoundBeforeCopying(t *testing.T) {
	parser := DefaultParserConfig()
	parser.MaximumAllocationSize = 128
	pair := startLeasePair(t, ServerConfig{Parser: &parser}, Config{})
	ctx := timeout(t)
	ids := register(t, pair.server, nil, counting(8, 8)) // 256 bytes
	_, err := readRaw(ctx, pair.client, ids[0], []int{0, 0}, []int{8, 8})
	expectError(t, err, core.Exception, core.ParserLimitExceeded,
		"A region of 256 bytes is above the 128 bytes this side sends in one read.")
	region, err := readRaw(ctx, pair.client, ids[0], []int{0, 0}, []int{4, 8})
	if err != nil || len(floats(t, region)) != 32 {
		t.Fatalf("a region within the bound: %v", err)
	}

	// Half of the packet limit bounds it too, and, encrypted, half of the record limit.
	bound := func(parser ParserConfig) int64 { return NewConnection(Config{Parser: &parser}).ownReadBound() }
	if b := bound(ParserConfig{MaximumPacketSize: 200}); b != 100 {
		t.Fatalf("the bound of a packet limit of 200 is %d", b)
	}
	if b := bound(ParserConfig{MaximumAllocationSize: 64, MaximumPacketSize: 200}); b != 64 {
		t.Fatalf("the bound of an allocation limit of 64 is %d", b)
	}
	if b := bound(ParserConfig{}); b != 0 {
		t.Fatalf("no limit bounds a read at %d", b)
	}
	encrypted := NewConnection(Config{Parser: &ParserConfig{MaximumPacketSize: 1000, MaximumEncryptedRecordSize: 600}})
	if b := encrypted.ownReadBound(); b != 500 {
		t.Fatalf("an unencrypted session is bounded at %d", b)
	}
	encrypted.encryptionActive.Store(true)
	if b := encrypted.ownReadBound(); b != 300 {
		t.Fatalf("an encrypted session is bounded at %d", b)
	}
}

func TestGetLeaseRegionRefusesARegionTheHoldersLimitsRefuse(t *testing.T) {
	parser := DefaultParserConfig()
	parser.MaximumAllocationSize = 16 * 1024
	pair := startLeasePair(t, ServerConfig{}, Config{Parser: &parser})
	ids := register(t, pair.server, nil, counting(64, 128)) // 32 KiB
	_, err := readRaw(timeout(t), pair.client, ids[0], []int{0, 0}, []int{64, 128})
	expectError(t, err, core.Exception, core.ParserLimitExceeded,
		"A region of 32768 bytes is above the peer's allocation limit of 16384 bytes.")
}

func TestGetLeaseRegionAnswersARequestItCannotReadWithParseError(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	for _, args := range [][]any{{}, {"lease"}, {uint32(1), "x", []uint32{1}}} {
		_, err := pair.client.Request(ctx, packet.GetLeaseRegion, args...)
		expectError(t, err, core.Management, core.ParseError, "")
	}
	_, err := pair.client.Request(ctx, packet.GetLeaseRegion)
	expectError(t, err, core.Management, core.ParseError, "GetLeaseRegion has three items: LeaseId, Offset and Size.")
}

func TestAReadReplyTheSocketRefusesIsAnsweredNeverDropped(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	ids := register(t, pair.server, nil, counting(2, 3))
	var refused atomic.Bool
	hooks(pair.server, func(l *leaseTables) {
		l.send = func(message []byte) error {
			if refused.CompareAndSwap(false, true) {
				return errors.New("The socket refused the packet.")
			}
			return pair.server.Send(message)
		}
	})
	_, err := readRaw(ctx, pair.client, ids[0], []int{0, 0}, []int{2, 3})
	expectError(t, err, core.Exception, core.GeneralFailure, "The socket refused the packet.")
	if _, err := readRaw(ctx, pair.client, ids[0], []int{0, 0}, []int{1, 1}); err != nil {
		t.Fatal(err)
	}
}

func TestLeaseReadsAreKeyedByTheWireCallbackIDPast2To32Requests(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	ids := register(t, pair.server, nil, counting(2, 3))
	pair.client.mu.Lock()
	pair.client.callbackCounter = 0xffff_fffe
	pair.client.mu.Unlock()
	last, err := readRaw(ctx, pair.client, ids[0], []int{0, 0}, []int{1, 1})
	must(t, err)
	wrapped, err := readRaw(ctx, pair.client, ids[0], []int{1, 2}, []int{1, 1})
	must(t, err)
	if floats(t, last)[0] != 0 || floats(t, wrapped)[0] != 5 {
		t.Fatal("a read past the wrap was answered with another's region")
	}
	pair.client.mu.Lock()
	counter := pair.client.callbackCounter
	pair.client.mu.Unlock()
	if counter != 1 {
		t.Fatalf("the callback id wrapped to %d", counter)
	}
}

func TestALeaseIsServedAtTheConnectionLevelByAClientWithoutAWarehouse(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	if pair.client.hosted != nil {
		t.Fatal("the client hosts resources")
	}
	tensor := counting(3, 2)
	ids := register(t, pair.client, "call", tensor)
	if ids[0] != 2 {
		t.Fatalf("the client allocated %d", ids[0])
	}
	handle := hold(t, pair.server, ids[0], tensor, heldArgument)
	loaded, err := handle.LoadTensor(timeout(t), nil)
	if err != nil || !reflect.DeepEqual(floats(t, loaded), tensor.Data) {
		t.Fatalf("the node loaded %v (%v)", loaded, err)
	}
}

// ---- the sender guard -------------------------------------------------------------------------

func TestTheGuardHoldsAReplyWhileTheUnsentBytesAndTheReplyPassHalfTheBound(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	unsent := fakeUnsent(pair.server, 512)
	ids := register(t, pair.server, nil, counting(8, 8))

	unsent.Store(400) // 400 + 256 + the reply's overhead > 512
	waiting := async(func() (data.AnyTensor, error) { return readRaw(ctx, pair.client, ids[0], []int{0, 0}, []int{8, 8}) })
	eventually(t, func() bool { return pair.server.leases.waitingReads() == 1 })

	// The packet reader is not blocked: a read that needs no copy is answered meanwhile.
	_, err := readRaw(ctx, pair.client, 9, []int{0, 0}, []int{1, 1})
	expectError(t, err, core.Management, core.LeaseNotFound, "")
	time.Sleep(50 * time.Millisecond)
	if waiting.isDone() {
		t.Fatal("the guard let the reply pass")
	}

	drained(pair.server, unsent, 100) // 100 + 256 + the overhead <= 512
	region, err := waiting.wait(t)
	if err != nil || !reflect.DeepEqual(floats(t, region), counting(8, 8).Data) {
		t.Fatalf("the waiting read was answered %v (%v)", region, err)
	}
	if pair.server.leases.waitingReads() != 0 {
		t.Fatal("the read still waits")
	}
}

func TestTheGuardQueuesOneReplyAloneOnASocketWithNothingUnsent(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	fakeUnsent(pair.server, 64) // half of it is below the reply
	ids := register(t, pair.server, nil, counting(8, 8))
	region, err := readRaw(timeout(t), pair.client, ids[0], []int{0, 0}, []int{8, 8})
	if err != nil || !reflect.DeepEqual(region.Type().Sizes, []int{8, 8}) {
		t.Fatalf("the reply is %v (%v)", region, err)
	}
}

func TestTheGuardAnswersRateLimitExceededPastTheWaitingReadsAndServesThemInOrder(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{LeaseConfig: LeaseConfig{MaximumPendingLeaseReads: 2}}, Config{})
	ctx := timeout(t)
	unsent := fakeUnsent(pair.server, 1024)
	ids := register(t, pair.server, nil, counting(8, 8))

	unsent.Store(1000)
	var mu sync.Mutex
	var order []int
	done := make(chan error, 2)
	for i := 0; i < 2; i++ {
		i := i
		readAsync(t, pair.client, ids[0], []int{i, 0}, []int{1, 8}, func(_ any, err error) {
			mu.Lock()
			order = append(order, i)
			mu.Unlock()
			done <- err
		})
	}
	eventually(t, func() bool { return pair.server.leases.waitingReads() == 2 })
	_, err := readRaw(ctx, pair.client, ids[0], []int{2, 0}, []int{1, 8})
	expectError(t, err, core.Management, core.RateLimitExceeded, "2 lease reads of this connection are waiting already.")

	drained(pair.server, unsent, 0)
	for i := 0; i < 2; i++ {
		must(t, <-done)
	}
	if !reflect.DeepEqual(order, []int{0, 1}) {
		t.Fatalf("the waiting reads were answered in the order %v", order)
	}
}

func TestAReadArrivingWhileTheGuardAnswersAWaitingOneQueuesBehindIt(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	unsent := fakeUnsent(pair.server, 1024)
	ids := register(t, pair.server, nil, counting(8, 8))

	// The first reply the node sends waits until it is let go: the drain is answering it.
	sending, letGo := make(chan struct{}), make(chan struct{})
	var first atomic.Bool
	hooks(pair.server, func(l *leaseTables) {
		l.send = func(message []byte) error {
			if first.CompareAndSwap(false, true) {
				close(sending)
				<-letGo
			}
			return pair.server.Send(message)
		}
	})
	var mu sync.Mutex
	var order []int
	done := make(chan error, 2)
	read := func(i int) {
		readAsync(t, pair.client, ids[0], []int{i, 0}, []int{1, 8}, func(_ any, err error) {
			mu.Lock()
			order = append(order, i)
			mu.Unlock()
			done <- err
		})
	}

	unsent.Store(1000)
	read(0)
	eventually(t, func() bool { return pair.server.leases.waitingReads() == 1 })
	drained(pair.server, unsent, 0)
	<-sending // nothing waits, nothing is unsent, and the reply of read 0 is not sent yet

	read(1)
	time.Sleep(100 * time.Millisecond)
	mu.Lock()
	early := len(order)
	mu.Unlock()
	if early != 0 {
		t.Fatal("a read was answered while the guard was answering the one before it")
	}
	close(letGo)
	for i := 0; i < 2; i++ {
		must(t, <-done)
	}
	if !reflect.DeepEqual(order, []int{0, 1}) {
		t.Fatalf("the reads were answered in the order %v", order)
	}
	if pair.server.leases.waitingReads() != 0 {
		t.Fatal("a read still waits")
	}
}

func TestAWaitingReadWhoseLeaseEndedIsAnsweredLeaseNotFound(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	unsent := fakeUnsent(pair.server, 1024)
	ids := register(t, pair.server, nil, counting(8, 8))
	unsent.Store(1000)
	waiting := async(func() (data.AnyTensor, error) { return readRaw(ctx, pair.client, ids[0], []int{0, 0}, []int{8, 8}) })
	eventually(t, func() bool { return pair.server.leases.waitingReads() == 1 })
	pair.server.leases.endOwnedLeases(ids, false, nil)
	drained(pair.server, unsent, 0)
	_, err := waiting.wait(t)
	expectError(t, err, core.Management, core.LeaseNotFound, "")
}

// ---- the socket's count of unsent bytes --------------------------------------------------------

// gatedTransport writes only when its gate lets it.
type gatedTransport struct {
	gate    chan struct{}
	written chan []byte
	closed  chan struct{}
	once    sync.Once
}

func (g *gatedTransport) read() ([]byte, error) { <-g.closed; return nil, io.EOF }
func (g *gatedTransport) write(b []byte) error {
	select {
	case <-g.gate:
	case <-g.closed:
		return io.EOF
	}
	g.written <- b
	return nil
}
func (g *gatedTransport) close() error       { g.once.Do(func() { close(g.closed) }); return nil }
func (g *gatedTransport) remoteAddr() string { return "gated" }

type nopReceiver struct{}

func (nopReceiver) NetworkReceive(Socket, []byte) {}
func (nopReceiver) NetworkClose(Socket)           {}

func TestAStreamSocketCountsItsUnsentBytesAndReportsTheirDrain(t *testing.T) {
	transport := &gatedTransport{gate: make(chan struct{}), written: make(chan []byte, 8), closed: make(chan struct{})}
	s := newStreamSocket(transport)
	var drains atomic.Int32
	s.setDrained(func() { drains.Add(1) })
	s.Start(nopReceiver{})
	defer s.Close()

	s.Send(make([]byte, 100))
	s.Send(make([]byte, 50))
	if n := s.unsentBytes(); n != 150 {
		t.Fatalf("the socket counts %d unsent bytes", n)
	}
	transport.gate <- struct{}{}
	<-transport.written
	eventually(t, func() bool { return s.unsentBytes() == 50 && drains.Load() == 1 })
	transport.gate <- struct{}{}
	<-transport.written
	eventually(t, func() bool { return s.unsentBytes() == 0 && drains.Load() == 2 })
}

// slowTransport writes each packet after a delay, as a slow link does.
type slowTransport struct {
	conn  net.Conn
	buf   []byte
	delay time.Duration
}

func (s *slowTransport) read() ([]byte, error) {
	n, err := s.conn.Read(s.buf)
	if n > 0 {
		return append([]byte(nil), s.buf[:n]...), nil
	}
	return nil, err
}
func (s *slowTransport) write(b []byte) error {
	time.Sleep(s.delay)
	_, err := s.conn.Write(b)
	return err
}
func (s *slowTransport) close() error       { return s.conn.Close() }
func (s *slowTransport) remoteAddr() string { return "slow" }

// slowPair is two connections over a pipe whose writes are slow, with no handshake: one opened
// the connection (even lease ids) and the other accepted it (odd ids).
func slowPair(t *testing.T, cfg Config, delay time.Duration) (opened, accepted *Connection) {
	t.Helper()
	a, b := net.Pipe()
	opened, accepted = NewConnection(cfg), NewConnection(cfg)
	opened.direction, accepted.direction = dirInitiator, dirResponder
	opened.Assign(newStreamSocket(&slowTransport{conn: a, buf: make([]byte, 64*1024), delay: delay}))
	accepted.Assign(newStreamSocket(&slowTransport{conn: b, buf: make([]byte, 64*1024), delay: delay}))
	t.Cleanup(func() { opened.Close(); accepted.Close() })
	return opened, accepted
}

func TestLeaseReadsOverSlowSocketsAreAllAnsweredBothWays(t *testing.T) {
	// The guard holds replies back until the socket's write path reports that it drained.
	opened, accepted := slowPair(t, Config{TensorChunkSize: 512}, 2*time.Millisecond)
	ctx := timeout(t)
	hooks(opened, func(l *leaseTables) { l.guardBound = 600 })
	hooks(accepted, func(l *leaseTables) { l.guardBound = 600 })
	fromAccepted, fromOpened := counting(64, 32), counting(48, 32) // 8 and 6 KiB
	result := register(t, accepted, nil, fromAccepted)
	argument := register(t, opened, "call", fromOpened)
	atOpened := hold(t, opened, result[0], fromAccepted, heldResult)
	atAccepted := hold(t, accepted, argument[0], fromOpened, heldArgument)

	// Two peers that load from each other keep reading while their replies wait.
	loads := []*settled[data.AnyTensor]{
		async(func() (data.AnyTensor, error) { return atOpened.LoadTensor(ctx, nil) }),
		async(func() (data.AnyTensor, error) { return atAccepted.LoadTensor(ctx, nil) }),
	}
	for i, want := range []*data.Tensor[float32]{fromAccepted, fromOpened} {
		loaded, err := loads[i].wait(t)
		if err != nil || !reflect.DeepEqual(floats(t, loaded), want.Data) {
			t.Fatalf("load %d: %v", i, err)
		}
	}
	for _, c := range []*Connection{opened, accepted} {
		held := 0
		c.leases.locked(func() { held = c.leases.heldBack })
		if held == 0 || c.leases.waitingReads() != 0 {
			t.Fatalf("the guard held back %d reads", held)
		}
	}
}

// ---- loads ------------------------------------------------------------------------------------

func TestLoadsShareOneReadWindowPerConnection(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{TensorChunkSize: 64, LeaseConfig: LeaseConfig{LeaseReadWindow: 2}})
	ctx := timeout(t)
	if pair.client.LeaseSettings().LeaseReadWindow != 2 {
		t.Fatal("the window is not taken from the configuration")
	}
	a, b := counting(16, 16), counting(12, 16)
	ids := register(t, pair.server, nil, a, b)
	handleA := hold(t, pair.client, ids[0], a, heldResult)
	handleB := hold(t, pair.client, ids[1], b, heldResult)
	var reads, most atomic.Int32
	hooks(pair.client, func(l *leaseTables) {
		l.issued = func(outstanding int) {
			reads.Add(1)
			for {
				seen := most.Load()
				if int32(outstanding) <= seen || most.CompareAndSwap(seen, int32(outstanding)) {
					break
				}
			}
		}
	})

	loadA := async(func() (data.AnyTensor, error) { return handleA.LoadTensor(ctx, nil) })
	loadB := async(func() (data.AnyTensor, error) { return handleB.LoadTensor(ctx, nil) })
	region := async(func() (data.AnyTensor, error) { return handleB.RegionTensor(ctx, []int{2, 0}, []int{4, 16}) })
	for i, want := range [][]float32{a.Data, b.Data, b.Data[32:96]} {
		got, err := []*settled[data.AnyTensor]{loadA, loadB, region}[i].wait(t)
		if err != nil || !reflect.DeepEqual(floats(t, got), want) {
			t.Fatalf("read %d: %v", i, err)
		}
	}
	if reads.Load() != 16+12+4 || most.Load() != 2 {
		t.Fatalf("%d reads, %d at most outstanding", reads.Load(), most.Load())
	}
}

func TestALoadWhoseReadStallsFailsWithTimeoutAndFreesTheWindow(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{TensorChunkSize: 64, LeaseConfig: LeaseConfig{LeaseStallTimeout: 100 * time.Millisecond}})
	ctx := timeout(t)
	tensor := counting(8, 16)
	ids := register(t, pair.server, nil, tensor)
	handle := hold(t, pair.client, ids[0], tensor, heldResult)

	// The node answers late: after the holder gave up.
	hooks(pair.server, func(l *leaseTables) {
		l.send = func(message []byte) error {
			go func() {
				time.Sleep(250 * time.Millisecond)
				_ = pair.server.Send(message)
			}()
			return nil
		}
	})
	_, err := handle.LoadTensor(ctx, nil)
	expectError(t, err, core.Management, core.Timeout, "A read of lease 1 had no reply for 100 ms.")
	if pair.client.leases.outstandingReads() != 0 || pendingRequests(pair.client) != 0 {
		t.Fatal("the reads of the stalled load are still pending")
	}

	time.Sleep(300 * time.Millisecond) // the late replies arrive and are ignored
	hooks(pair.server, func(l *leaseTables) { l.send = nil })
	loaded, err := handle.LoadTensor(ctx, nil)
	if err != nil || !reflect.DeepEqual(floats(t, loaded), tensor.Data) {
		t.Fatalf("the load after the stall: %v", err)
	}
}

// hostileAllocation makes c's peer advertise an allocation limit of bytes: every chunk c reads
// from it is at most that.
func hostileAllocation(c *Connection, bytes uint32) {
	c.mu.Lock()
	defer c.mu.Unlock()
	headers := map[uint8]any{}
	for header, value := range c.remoteHeaders {
		headers[header] = value
	}
	headers[packet.HeaderMaximumAllocationSize] = bytes
	c.remoteHeaders = headers
}

// A load of very many tiny chunks holds, at its start, the reads of its window and the transfer
// in the queue: no chunk past the window is cut until a slot frees for it. Then it loads.
func TestALoadOfManyTinyChunksCutsThemOnlyAsTheWindowFrees(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{LeaseConfig: LeaseConfig{LeaseReadWindow: 3}})
	ctx := timeout(t)
	hostileAllocation(pair.client, 4)
	if got := pair.client.chunkBytes(); got != 4 {
		t.Fatalf("a chunk is %d bytes", got)
	}
	tensor := counting(32, 32) // 1024 chunks of one element
	ids := register(t, pair.server, nil, tensor)
	handle := hold(t, pair.client, ids[0], tensor, heldResult)
	var reads atomic.Int32
	hooks(pair.client, func(l *leaseTables) { l.issued = func(int) { reads.Add(1) } })
	gate := make(chan struct{})
	hooks(pair.server, func(l *leaseTables) {
		l.send = func(message []byte) error {
			go func() {
				<-gate
				_ = pair.server.Send(message)
			}()
			return nil
		}
	})

	load := async(func() (data.AnyTensor, error) { return handle.LoadTensor(ctx, nil) })
	eventually(t, func() bool { return reads.Load() == 3 })
	time.Sleep(50 * time.Millisecond) // nothing more is sent while the window is full
	hooks(pair.client, func(l *leaseTables) {
		if l.windowQueue.Len() != 1 || l.windowOutstanding != 3 || reads.Load() != 3 {
			t.Fatalf("%d transfers queued, %d reads outstanding, %d sent", l.windowQueue.Len(), l.windowOutstanding, reads.Load())
		}
		if l.windowQueue.Front().Value.(*leaseTransfer).chunks.Done() {
			t.Fatal("the load has no chunk left to cut")
		}
	})

	close(gate)
	got, err := load.wait(t)
	if err != nil || !reflect.DeepEqual(floats(t, got), tensor.Data) {
		t.Fatalf("the load: %v", err)
	}
	if reads.Load() != 1024 || pair.client.leases.outstandingReads() != 0 {
		t.Fatalf("%d reads, %d outstanding", reads.Load(), pair.client.leases.outstandingReads())
	}
	hooks(pair.client, func(l *leaseTables) {
		if l.windowQueue.Len() != 0 {
			t.Fatal("the finished transfer is still queued")
		}
	})
}

// A peer that advertises an allocation limit of 4 bytes no longer makes a load plan millions of
// chunks before its first read: starting it allocates its buffer and nothing per chunk, and
// failing it drops it without walking its chunks.
func TestATinyAllocationLimitDoesNotPlanTheLoadUpFront(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	hostileAllocation(pair.client, 4)
	head := &data.TensorHead{Element: data.TruFloat32, Shape: []int{2048, 2048}} // 16 MiB, 4M chunks
	handle, err := pair.client.leases.createHandle(&data.LeaseRef{LeaseID: 1, Head: head}, heldResult)
	must(t, err)
	record := handle.held()

	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	transfer, err := pair.client.leases.begin(record, []int{0, 0}, head.Shape)
	must(t, err)
	runtime.ReadMemStats(&after)
	// The buffer is 16 MiB; a plan of 4M chunks would be hundreds more.
	if grown := after.TotalAlloc - before.TotalAlloc; grown > 24<<20 {
		t.Fatalf("starting the load allocated %d bytes", grown)
	}
	if transfer.chunks.Done() {
		t.Fatal("the load has no chunks")
	}

	pair.client.mu.Lock()
	pair.client.leases.startLocked(transfer)
	queued := pair.client.leases.windowQueue.Len()
	pair.client.leases.failLocked(transfer, transferFailed("stopped"))
	left := pair.client.leases.windowQueue.Len()
	pair.client.mu.Unlock()
	if queued != 1 || left != 0 || transfer.queued != nil || transfer.chunks != nil {
		t.Fatalf("%d queued, %d left after the failure", queued, left)
	}
	if transfer.err == nil {
		t.Fatal("the transfer did not fail")
	}
}

// Very many queued transfers leave the window's queue in constant time each: taking ones out of
// the middle keeps the order of the rest, and failing them all when the lease ends is not
// quadratic in how many are queued.
func TestQueuedTransfersLeaveTheWindowQueueInConstantTime(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	const rows = 250000
	head := &data.TensorHead{Element: data.TruFloat32, Shape: []int{rows, 1}}
	handle, err := pair.client.leases.createHandle(&data.LeaseRef{LeaseID: 1, Head: head}, heldResult)
	must(t, err)
	record := handle.held()
	transfers := make([]*leaseTransfer, rows)
	for row := range transfers {
		transfers[row], err = pair.client.leases.begin(record, []int{row, 0}, []int{1, 1})
		must(t, err)
	}

	l := pair.client.leases
	pair.client.mu.Lock()
	defer pair.client.mu.Unlock()
	for _, transfer := range transfers {
		l.startLocked(transfer)
	}
	// Out of the middle, the head and the tail: the rest keep their order.
	for _, row := range []int{rows / 2, 0, rows - 1, 1, rows/2 + 1} {
		l.failLocked(transfers[row], transferFailed("stopped"))
		if transfers[row].queued != nil {
			t.Fatalf("transfer %d is still queued", row)
		}
	}
	if l.windowQueue.Len() != rows-5 {
		t.Fatalf("%d transfers queued", l.windowQueue.Len())
	}
	want := []int{2, 3, 4}
	e := l.windowQueue.Front()
	for _, row := range want {
		if e.Value.(*leaseTransfer) != transfers[row] {
			t.Fatalf("transfer %d is out of order", row)
		}
		e = e.Next()
	}
	if l.windowQueue.Back().Value.(*leaseTransfer) != transfers[rows-2] {
		t.Fatal("the tail is out of order")
	}

	// The removal walked the queue before: 250,000 failures in the record's map order took
	// about five seconds.
	started := time.Now()
	l.failTransfersLocked(record, transferFailed("ended"))
	if elapsed := time.Since(started); elapsed > time.Second {
		t.Fatalf("failing %d queued transfers took %v", rows, elapsed)
	}
	if l.windowQueue.Len() != 0 || len(record.transfers) != 0 {
		t.Fatalf("%d transfers queued, %d left on the record", l.windowQueue.Len(), len(record.transfers))
	}
	for row, transfer := range transfers {
		if transfer.queued != nil || transfer.err == nil {
			t.Fatalf("transfer %d did not leave the queue failed", row)
		}
	}
}

func TestALoadFailsWithTransferFailedWhenAReplyBreaksTheLease(t *testing.T) {
	peer, _ := scripted(t) // the scripted side accepted the connection: the peer's ids are even
	ctx := timeout(t)
	tensor := data.MustTensor([]int{1, 2}, []float32{1, 2}) // one chunk of 8 bytes
	for _, c := range []struct {
		name    string
		reply   any
		message string
	}{
		{"an age other than 0", []any{uint64(5), tensor}, "Lease 2 was answered with age 5; a lease has one revision, 0."},
		{"another shape", []any{uint64(0), data.MustTensor([]int{2, 1}, []float32{1, 2})},
			"Lease 2 was answered with Tensor<Float32>[2,1] for a region of size [1,2]."},
		{"another element type", []any{uint64(0), data.MustTensor([]int{1, 2}, []int32{1, 2})},
			"Lease 2 was answered with Tensor<Int32>[1,2] for a region of size [1,2]."},
	} {
		handle := hold(t, peer.c, 2, tensor, heldArgument) // released with no packet
		load := async(func() (data.AnyTensor, error) { return handle.LoadTensor(ctx, nil) })
		id, value := peer.sentValue(packet.GetLeaseRegion)
		request, err := peer.c.Parser().ParseLeaseRegionRequest(value, 0)
		if err != nil || request.LeaseID != 2 || !reflect.DeepEqual(request.Size, []int{1, 2}) {
			t.Fatalf("%s: the read is %+v (%v)", c.name, request, err)
		}
		peer.feed(packet.ComposeReply(packet.ReplyCompleted, id, data.MustCompose(c.reply)))
		_, err = load.wait(t)
		expectError(t, err, core.Management, core.TransferFailed, c.message)
		handle.Release()
	}
}

func TestALoadFailsWithTransferFailedWhenAReadFails(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	handle := hold(t, pair.client, 7, counting(2, 3), heldResult) // the node owns no lease 7
	_, err := handle.LoadTensor(timeout(t), nil)
	expectError(t, err, core.Management, core.TransferFailed, "Lease 7 could not be read: Lease 7 is not held on this connection.")
}

func TestARegionOutsideTheHeadIsRefusedLocally(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	handle := hold(t, pair.client, 1, counting(2, 3), heldResult)
	_, err := handle.RegionTensor(timeout(t), []int{0, 0}, []int{3, 3})
	expectError(t, err, core.Exception, core.RuntimeException, "Lease 1 is Tensor<Float32>[2,3] and has no region of size [3,3] at offset [0,0].")
}

func TestARegionReadStopsWhenItsContextEnds(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	unsent := fakeUnsent(pair.server, 1024)
	tensor := counting(8, 8)
	ids := register(t, pair.server, nil, tensor)
	handle := hold(t, pair.client, ids[0], tensor, heldResult)
	unsent.Store(1000)
	ctx, cancel := context.WithCancel(context.Background())
	read := async(func() (data.AnyTensor, error) { return handle.RegionTensor(ctx, []int{0, 0}, []int{8, 8}) })
	eventually(t, func() bool { return pair.server.leases.waitingReads() == 1 })
	cancel()
	if _, err := read.wait(t); !errors.Is(err, context.Canceled) {
		t.Fatalf("the read ended with %v", err)
	}
	if pair.client.leases.outstandingReads() != 0 || pendingRequests(pair.client) != 0 {
		t.Fatal("the read is still pending")
	}
	drained(pair.server, unsent, 0)
}

// ---- LeaseEnded -------------------------------------------------------------------------------

func TestLeaseEndedFromTheOwnerFailsALoadInProgress(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	unsent := fakeUnsent(pair.server, 1024)
	tensor := counting(8, 8)
	ids := register(t, pair.server, nil, tensor)
	handle := hold(t, pair.client, ids[0], tensor, heldResult)
	unsent.Store(1000)
	load := async(func() (data.AnyTensor, error) { return handle.LoadTensor(timeout(t), nil) })
	eventually(t, func() bool { return pair.server.leases.waitingReads() > 0 })
	pair.server.leases.endOwnedLeases(ids, true, nil)

	_, err := load.wait(t)
	expectError(t, err, core.Management, core.TransferFailed, "Lease 1 ended (released).")
	if !handle.IsEnded() || pair.client.leases.outstandingReads() != 0 {
		t.Fatal("the handle did not end")
	}
	drained(pair.server, unsent, 0)
	eventually(t, func() bool { return pendingRequests(pair.client) == 0 })
}

func TestLeaseEndedFromTheHolderReleasesTheOwnersLease(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	tensor := counting(2, 3)
	ids := register(t, pair.server, nil, tensor)
	if pair.server.leases.ownedResultBytes() != 24 {
		t.Fatal("the lease's bytes are not counted")
	}
	handle := hold(t, pair.client, ids[0], tensor, heldResult)
	handle.Release()
	if !handle.IsReleased() {
		t.Fatal("the handle is not released")
	}
	eventually(t, func() bool { return pair.server.leases.ownedCount() == 0 })
	if pair.server.leases.ownedResultBytes() != 0 {
		t.Fatal("the bytes of a released lease are counted")
	}
	handle.Release() // once
	_, err := handle.LoadTensor(timeout(t), nil)
	expectError(t, err, core.Management, core.TransferFailed, "Lease 1 was released.")
}

// A LeaseEnded from the holder ends the owner's lease whatever its kind: an argument lease, and
// one the holder is still reading (docs/tensor-arguments.md, "Notification: LeaseEnded";
// docs/review-follow-ups.md, item 7). A read of it waiting at the owner and a later read are
// answered LeaseNotFound, a holder's read fails with TransferFailed, and the call the lease
// belongs to goes on.
func TestLeaseEndedFromTheHolderEndsAnArgumentLeaseItIsStillReading(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	call := &struct{ name string }{"call"}
	read, other := counting(8, 8), counting(2, 3)
	ids := register(t, pair.client, call, read, other)
	handle := hold(t, pair.server, ids[0], read, heldArgument)

	// A read the owner's guard holds back, then the holder ends the lease.
	unsent := fakeUnsent(pair.client, 1024)
	unsent.Store(1000)
	waiting := async(func() (data.AnyTensor, error) { return readRaw(ctx, pair.server, ids[0], []int{0, 0}, []int{8, 8}) })
	eventually(t, func() bool { return pair.client.leases.waitingReads() == 1 })
	pair.server.leases.sendLeaseEnded([]uint32{ids[0]}, nil)
	eventually(t, func() bool { return !pair.client.leases.ownsLease(ids[0]) })
	drained(pair.client, unsent, 0)
	_, err := waiting.wait(t)
	expectError(t, err, core.Management, core.LeaseNotFound, "")
	_, err = readRaw(ctx, pair.server, ids[0], []int{0, 0}, []int{1, 1})
	expectError(t, err, core.Management, core.LeaseNotFound, "")
	_, err = handle.RegionTensor(ctx, []int{0, 0}, []int{1, 1})
	expectError(t, err, core.Management, core.TransferFailed, "")

	// The call goes on: its other argument lease is served, and ends with the call.
	region, err := readRaw(ctx, pair.server, ids[1], []int{0, 0}, []int{2, 3})
	if err != nil || !reflect.DeepEqual(floats(t, region), other.Data) {
		t.Fatalf("the call's other lease read as %v (%v)", region, err)
	}
	if ended := pair.client.leases.endCallLeases(call, false); !reflect.DeepEqual(ended, ids[1:]) {
		t.Fatalf("the call's end ended %v", ended)
	}
}

func TestLeaseEndedIsNotSentForAnArgumentHandleWhichEndsWithItsCall(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	tensor := counting(2, 3)
	call := &struct{ name string }{"call"}
	ids := register(t, pair.client, call, tensor)
	handle := hold(t, pair.server, ids[0], tensor, heldArgument)
	handle.Release()
	time.Sleep(100 * time.Millisecond)
	if !pair.client.leases.ownsLease(ids[0]) {
		t.Fatal("releasing an argument handle ended the caller's lease")
	}
	if ended := pair.client.leases.endCallLeases(call, false); !reflect.DeepEqual(ended, ids) || pair.client.leases.ownsLease(ids[0]) {
		t.Fatalf("the call's end ended %v", ended)
	}
}

func TestLeaseEndedIsSentWhenTheCallerGivesUp(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	tensor := counting(2, 3)
	call := &struct{ name string }{"call"}
	ids := register(t, pair.client, call, tensor)
	handle := hold(t, pair.server, ids[0], tensor, heldArgument)
	pair.client.leases.endCallLeases(call, true)
	eventually(t, handle.IsEnded)
	if _, has := handle.EndCode(); has {
		t.Fatal("a give-up has a code")
	}
	_, err := handle.RegionTensor(timeout(t), []int{0, 0}, []int{1, 1})
	expectError(t, err, core.Management, core.TransferFailed, "Lease 2 ended (released).")
}

func TestLeaseEndedIgnoresIDsItDoesNotKnowAndANotificationItCannotRead(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	tensor := counting(2, 3)
	ids := register(t, pair.server, nil, tensor)
	handle := hold(t, pair.client, ids[0], tensor, heldResult)
	send := func(value []byte, err error) {
		t.Helper()
		must(t, err)
		message, err := packet.ComposeNotification(packet.LeaseEnded, value)
		must(t, err)
		must(t, pair.client.Send(message))
	}
	code := uint16(1234)
	send(data.ComposeLeaseEnded([]uint32{99, 100}, nil)) // 99: the node's parity, not live; 100: the client's own
	send(data.ComposeLeaseEnded([]uint32{5}, &code))     // an unknown code
	send([]byte{0x4a, 0x01, 0x00}, nil)                  // not [Leases, Code]
	time.Sleep(100 * time.Millisecond)
	if !pair.client.IsConnected() || pair.server.leases.ownedCount() != 1 {
		t.Fatal("an unknown LeaseEnded ended something")
	}
	loaded, err := handle.LoadTensor(timeout(t), nil)
	if err != nil || !reflect.DeepEqual(floats(t, loaded), tensor.Data) {
		t.Fatal(err)
	}
	// A code this library does not know is kept as its number.
	pair.server.leases.endOwnedLeases(ids, false, &code)
	eventually(t, handle.IsEnded)
	if got, has := handle.EndCode(); !has || got != 1234 {
		t.Fatalf("the end code is %d", got)
	}
}

// ---- idle deadlines ---------------------------------------------------------------------------

func TestAResultLeaseNobodyReadsEndsWithLeaseEndedTimeout(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{LeaseConfig: LeaseConfig{LeaseIdleTimeout: 100 * time.Millisecond}}, Config{})
	tensor := counting(2, 3)
	ids := register(t, pair.server, nil, tensor)
	handle := hold(t, pair.client, ids[0], tensor, heldResult)
	eventually(t, handle.IsEnded)
	if code, has := handle.EndCode(); !has || code != core.Timeout || pair.server.leases.ownedCount() != 0 {
		t.Fatalf("the lease ended with %v", code)
	}
	_, err := handle.LoadTensor(timeout(t), nil)
	expectError(t, err, core.Management, core.TransferFailed, "Lease 1 ended (Timeout).")
}

func TestTheIdleDeadlineStartsAgainWithEachReadAndStopsWhileAReadWaitsOrACallNamesTheLease(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{LeaseConfig: LeaseConfig{LeaseIdleTimeout: 150 * time.Millisecond}}, Config{})
	ctx := timeout(t)
	unsent := fakeUnsent(pair.server, 1024)
	tensor := counting(8, 8)
	ids := register(t, pair.server, nil, tensor)
	id := ids[0]

	for i := 0; i < 4; i++ {
		time.Sleep(75 * time.Millisecond)
		_, err := readRaw(ctx, pair.client, id, []int{i, 0}, []int{1, 8})
		must(t, err)
	}
	if !pair.server.leases.ownsLease(id) {
		t.Fatal("a lease read every 75 ms went idle")
	}

	// A read waiting behind the guard keeps it.
	unsent.Store(1000)
	waiting := async(func() (data.AnyTensor, error) { return readRaw(ctx, pair.client, id, []int{0, 0}, []int{8, 8}) })
	time.Sleep(250 * time.Millisecond)
	if !pair.server.leases.ownsLease(id) {
		t.Fatal("a lease with a waiting read went idle")
	}
	drained(pair.server, unsent, 0)
	_, err := waiting.wait(t)
	must(t, err)

	// So does a call in progress that names it as a return to owner.
	done := pair.server.leases.nameInCall(ids)
	// A result lease is a copy by default: the node gets the leased tensor back, not the one the
	// function returned.
	if returned := pair.server.leases.resolveReturned(id); returned == any(tensor) || data.AsTensor(returned) == nil || !data.TensorsEqual(data.AsTensor(returned), tensor) {
		t.Fatal("a return to owner is not the leased tensor")
	}
	time.Sleep(250 * time.Millisecond)
	if !pair.server.leases.ownsLease(id) {
		t.Fatal("a lease a call names went idle")
	}
	done()
	done() // once
	eventually(t, func() bool { return !pair.server.leases.ownsLease(id) })
	if pair.server.leases.resolveReturned(id) != nil {
		t.Fatal("an ended lease is returned to its owner")
	}
}

func TestArgumentLeasesHaveNoIdleDeadline(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{LeaseConfig: LeaseConfig{LeaseIdleTimeout: 50 * time.Millisecond}})
	ids := register(t, pair.client, "call", counting(2))
	time.Sleep(150 * time.Millisecond)
	if !pair.client.leases.ownsLease(ids[0]) {
		t.Fatal("an argument lease went idle")
	}
}

// ---- owner bounds -----------------------------------------------------------------------------

func TestResultLeasesAreRefusedPastTheOwnersBounds(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	leases := pair.server.leases
	settings := pair.server.LeaseSettings()
	settings.MaximumLeasedBytes = 100
	pair.server.SetLeaseSettings(settings)
	register(t, pair.server, nil, counting(16)) // 64 bytes
	_, err := leases.registerOwnedLeases([]any{counting(4), counting(8)}, nil)
	if !errors.Is(err, data.ErrLimit) || err.Error() !=
		"Leasing 48 more bytes would take the result leases of this connection past maximumLeasedBytes (100)." {
		t.Fatalf("past MaximumLeasedBytes: %v", err)
	}
	if leases.ownedCount() != 1 {
		t.Fatal("some of the leases of a refused message were registered")
	}

	settings.MaximumLeasedBytes, settings.MaximumLeases = 0, 2
	pair.server.SetLeaseSettings(settings)
	register(t, pair.server, nil, counting(1))
	_, err = leases.registerOwnedLeases([]any{counting(1)}, nil)
	if !errors.Is(err, data.ErrLimit) || err.Error() != "1 more lease would take the connection past maximumLeases (2)." {
		t.Fatalf("past MaximumLeases: %v", err)
	}
	// An argument lease counts against neither.
	register(t, pair.server, "call", counting(1000))

	settings.MaximumLeases = 0
	pair.server.SetLeaseSettings(settings)
	pair.node.warehouse.SetMaximumLeasedBytes(80)
	_, err = leases.registerOwnedLeases([]any{counting(4)}, nil)
	if !errors.Is(err, data.ErrLimit) || !strings.Contains(err.Error(), "process past maximumLeasedBytes (80)") {
		t.Fatalf("past the warehouse's bound: %v", err)
	}
	if pair.node.warehouse.LeasedBytes() != 68 {
		t.Fatalf("the warehouse counts %d bytes", pair.node.warehouse.LeasedBytes())
	}
	pair.server.leases.endOwnedLeases([]uint32{1}, false, nil)
	if pair.node.warehouse.LeasedBytes() != 4 {
		t.Fatalf("an ended lease left %d bytes counted", pair.node.warehouse.LeasedBytes())
	}
}

func TestLeaseCopiesCopiesATensorWhenItIsLeased(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{LeaseConfig: LeaseConfig{LeaseCopies: LeaseCopiesAll}}, Config{})
	tensor := counting(2, 3)
	ids := register(t, pair.server, nil, tensor)
	for i := range tensor.Data {
		tensor.Data[i] = -1
	}
	region, err := readRaw(timeout(t), pair.client, ids[0], []int{0, 0}, []int{2, 3})
	if err != nil || !reflect.DeepEqual(floats(t, region), []float32{0, 1, 2, 3, 4, 5}) {
		t.Fatalf("the copy reads %v (%v)", region, err)
	}
}

// cloneCounting is a tensor that counts the copies made of it.
type cloneCounting struct {
	*data.Tensor[float32]
	clones *atomic.Int32
}

func (c cloneCounting) Clone() data.AnyTensor {
	c.clones.Add(1)
	return c.Tensor.Clone()
}

func TestLeaseCopiesCopiesNothingForALeaseTheBoundsRefuse(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{LeaseConfig: LeaseConfig{LeaseCopies: LeaseCopiesAll}}, Config{})
	leases := pair.server.leases
	clones := &atomic.Int32{}
	tensor := cloneCounting{counting(8, 8), clones} // 256 bytes
	refused := func(what, message string) {
		t.Helper()
		_, err := leases.registerOwnedLeases([]any{tensor}, nil)
		if !errors.Is(err, data.ErrLimit) || !strings.Contains(err.Error(), message) {
			t.Fatalf("past %s: %v", what, err)
		}
		if clones.Load() != 0 {
			t.Fatalf("a lease past %s was copied first", what)
		}
	}

	settings := pair.server.LeaseSettings()
	settings.MaximumLeasedBytes = 100
	pair.server.SetLeaseSettings(settings)
	refused("MaximumLeasedBytes", "connection past maximumLeasedBytes (100)")

	settings.MaximumLeasedBytes, settings.MaximumLeases = 0, 1
	pair.server.SetLeaseSettings(settings)
	register(t, pair.server, nil, counting(1))
	refused("MaximumLeases", "past maximumLeases (1)")

	settings.MaximumLeases = 0
	pair.server.SetLeaseSettings(settings)
	pair.node.warehouse.SetMaximumLeasedBytes(200)
	refused("the warehouse's bound", "process past maximumLeasedBytes (200)")
	if pair.node.warehouse.LeasedBytes() != 4 {
		t.Fatalf("the warehouse counts %d bytes", pair.node.warehouse.LeasedBytes())
	}

	pair.node.warehouse.SetMaximumLeasedBytes(0)
	register(t, pair.server, nil, tensor)
	if clones.Load() != 1 {
		t.Fatalf("a lease the bounds admit was copied %d times", clones.Load())
	}
}

func TestTheLeasesOfAMessageAreAllRegisteredOrNone(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	leases := pair.server.leases
	pair.node.warehouse.SetMaximumLeasedBytes(1024)
	given := 0
	hooks(pair.server, func(l *leaseTables) {
		l.allocate = func(next func() (uint32, error)) (uint32, error) {
			given++
			if given == 2 {
				return 0, errors.New("Every lease id of this side is live.")
			}
			return next()
		}
	})
	_, err := leases.registerOwnedLeases([]any{counting(4, 4), counting(8, 8)}, nil)
	if err == nil || err.Error() != "Every lease id of this side is live." {
		t.Fatalf("the second id: %v", err)
	}
	if leases.ownedCount() != 0 || leases.ownedResultBytes() != 0 || pair.node.warehouse.LeasedBytes() != 0 {
		t.Fatal("the first lease of a refused message stayed registered")
	}
	// Its bytes left the process bound too: 1024 bytes fit again.
	hooks(pair.server, func(l *leaseTables) { l.allocate = nil })
	if ids := register(t, pair.server, nil, counting(16, 16)); len(ids) != 1 {
		t.Fatal("the bound kept the bytes of the refused message")
	}
}

func TestLeasesAreNotRegisteredOnAConnectionThatHasClosed(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	pair.client.Close()
	eventually(t, pair.server.isDone)
	_, err := pair.server.leases.registerOwnedLeases([]any{counting(2, 3)}, nil)
	expectError(t, err, core.Management, core.TransferFailed, "The connection has closed.")
	if pair.server.leases.ownedCount() != 0 {
		t.Fatal("a lease was registered after the close")
	}
}

// ---- loading the leased values of a call ------------------------------------------------------

func TestAResultIsLoadedReleasingEachLeaseOrRefusedAboveMaximumResultLoad(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	a, b := counting(4, 4), counting(2, 2)
	ids := register(t, pair.server, nil, a, b)
	handles := []AnyTensorLease{hold(t, pair.client, ids[0], a, heldResult), hold(t, pair.client, ids[1], b, heldResult)}
	tensors, err := pair.client.leases.loadResult(ctx, handles, 0)
	if err != nil || !reflect.DeepEqual(floats(t, tensors[0]), a.Data) || !reflect.DeepEqual(floats(t, tensors[1]), b.Data) {
		t.Fatalf("the result loaded as %v (%v)", tensors, err)
	}
	eventually(t, func() bool { return pair.server.leases.ownedCount() == 0 })

	settings := pair.client.LeaseSettings()
	settings.MaximumResultLoad = 64
	pair.client.SetLeaseSettings(settings)
	ids = register(t, pair.server, nil, a, b)
	handles = []AnyTensorLease{hold(t, pair.client, ids[0], a, heldResult), hold(t, pair.client, ids[1], b, heldResult)}
	_, err = pair.client.leases.loadResult(ctx, handles, 0)
	expectError(t, err, core.Management, core.ParserLimitExceeded, "The leased result is 80 bytes, above maximumResultLoad (64).")
	eventually(t, func() bool { return pair.server.leases.ownedCount() == 0 })
}

func TestArgumentsAreLoadedAfterTheyAreAdmittedAgainstMaximumArgumentLoad(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	tensor := counting(4, 4) // 64 bytes
	ids := register(t, pair.client, "call", tensor)
	handle := hold(t, pair.server, ids[0], tensor, heldArgument)
	tensors, admission, err := pair.server.leases.loadArguments(timeout(t), []AnyTensorLease{handle}, 0)
	if err != nil || !reflect.DeepEqual(floats(t, tensors[0]), tensor.Data) {
		t.Fatalf("the arguments loaded as %v (%v)", tensors, err)
	}
	if admission.bytes != 64 || pair.server.leases.admittedArgumentLoad() != 64 {
		t.Fatal("the arguments' bytes are not admitted")
	}
	admission.release()
	pair.server.leases.endHandles([]AnyTensorLease{handle})
	if pair.server.leases.admittedArgumentLoad() != 0 || !handle.IsReleased() {
		t.Fatal("the end of the call kept the arguments")
	}
	time.Sleep(50 * time.Millisecond)
	if !pair.client.leases.ownsLease(ids[0]) {
		t.Fatal("the end of an argument handle was sent")
	}
}

func TestArgumentLoadIsAdmittedFirstComeFirstServed(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{LeaseConfig: LeaseConfig{
		MaximumArgumentLoad: 150, LeaseStallTimeout: 100 * time.Millisecond,
	}}, Config{})
	ctx := timeout(t)
	leases := pair.server.leases

	_, err := leases.admitArguments(ctx, 151)
	expectError(t, err, core.Management, core.ParserLimitExceeded, "The leased arguments of the call are 151 bytes, above maximumArgumentLoad (150).")

	first, err := leases.admitArguments(ctx, 100)
	must(t, err)
	_, err = leases.admitArguments(ctx, 100)
	expectError(t, err, core.Management, core.Timeout, "The call waited 100 ms for 100 bytes of argument load.")

	settings := pair.server.LeaseSettings()
	settings.LeaseStallTimeout = 0
	pair.server.SetLeaseSettings(settings)
	waiting := async(func() (*leaseAdmission, error) { return leases.admitArguments(ctx, 100) })
	eventually(t, func() bool { n := 0; leases.locked(func() { n = len(leases.admissions) }); return n == 1 })
	later := async(func() (*leaseAdmission, error) { return leases.admitArguments(ctx, 10) }) // behind, though it fits
	time.Sleep(20 * time.Millisecond)
	if later.isDone() {
		t.Fatal("a later call overtook one that waits")
	}
	first.release()
	first.release() // once
	if granted, err := waiting.wait(t); err != nil || granted.bytes != 100 {
		t.Fatalf("the waiting call: %v", err)
	}
	if granted, err := later.wait(t); err != nil || granted.bytes != 10 {
		t.Fatalf("the later call: %v", err)
	}
	if leases.admittedArgumentLoad() != 110 {
		t.Fatalf("%d bytes are admitted", leases.admittedArgumentLoad())
	}

	// A call whose context ends stops waiting.
	cancelled, cancel := context.WithCancel(ctx)
	gone := async(func() (*leaseAdmission, error) { return leases.admitArguments(cancelled, 100) })
	time.Sleep(20 * time.Millisecond)
	cancel()
	if _, err := gone.wait(t); !errors.Is(err, context.Canceled) {
		t.Fatalf("a cancelled wait: %v", err)
	}

	// The close fails the calls that wait.
	closing := async(func() (*leaseAdmission, error) { return leases.admitArguments(ctx, 100) })
	time.Sleep(20 * time.Millisecond)
	pair.server.Close()
	_, err = closing.wait(t)
	expectError(t, err, core.Management, core.TransferFailed, "Connection closed.")
}

// The process bound on argument loads (docs/tensor-arguments.md, "Limits and memory bounds",
// "The process bounds"): a call is admitted by its connection and then by the process, whose one
// queue serves the calls of every connection first come first served; a call waits in it counted
// by its connection, one LeaseStallTimeout over both waits, and a closing connection's calls
// leave both counts.
func TestArgumentLoadIsAdmittedByTheProcessAcrossConnections(t *testing.T) {
	node := host(t, ServerConfig{LeaseConfig: LeaseConfig{MaximumArgumentLoad: 1000, LeaseStallTimeout: 100 * time.Millisecond}})
	node.warehouse.SetMaximumArgumentLoad(150)
	for range 2 {
		client, err := Connect(timeout(t), node.tcp, Config{})
		must(t, err)
		t.Cleanup(client.Close)
	}
	eventually(t, func() bool {
		connections := node.server.Connections()
		return len(connections) == 2 && connections[0].IsAuthenticated() && connections[1].IsAuthenticated()
	})
	connections := node.server.Connections()
	a, b := connections[0], connections[1]
	w := node.warehouse
	ctx := timeout(t)

	// Above the process bound alone: refused before anything is counted. Above both: the
	// connection's message.
	_, err := a.leases.admitArguments(ctx, 151)
	expectError(t, err, core.Management, core.ParserLimitExceeded,
		"The leased arguments of the call are 151 bytes, above maximumArgumentLoad of this process (150).")
	_, err = a.leases.admitArguments(ctx, 1001)
	expectError(t, err, core.Management, core.ParserLimitExceeded, "The leased arguments of the call are 1001 bytes, above maximumArgumentLoad (1000).")
	if w.ArgumentLoad() != 0 || a.leases.admittedArgumentLoad() != 0 {
		t.Fatal("a refused call was counted")
	}

	// Beside a call of another connection: it waits counted by its connection, and times out.
	first, err := a.leases.admitArguments(ctx, 100)
	must(t, err)
	if w.ArgumentLoad() != 100 {
		t.Fatalf("the process counts %d bytes", w.ArgumentLoad())
	}
	timedOut := async(func() (*leaseAdmission, error) { return b.leases.admitArguments(ctx, 100) })
	eventually(t, func() bool { return b.leases.admittedArgumentLoad() == 100 })
	_, err = timedOut.wait(t)
	expectError(t, err, core.Management, core.Timeout, "The call waited 100 ms for 100 bytes of argument load.")
	if b.leases.admittedArgumentLoad() != 0 || w.ArgumentLoad() != 100 {
		t.Fatal("a call that timed out is still counted")
	}

	// First come first served across the connections: a call that fits does not pass one of
	// another connection that waits.
	for _, c := range []*Connection{a, b} {
		settings := c.LeaseSettings()
		settings.LeaseStallTimeout = 0
		c.SetLeaseSettings(settings)
	}
	waiting := async(func() (*leaseAdmission, error) { return b.leases.admitArguments(ctx, 100) })
	eventually(t, func() bool { return b.leases.admittedArgumentLoad() == 100 })
	later := async(func() (*leaseAdmission, error) { return a.leases.admitArguments(ctx, 10) })
	eventually(t, func() bool { return a.leases.admittedArgumentLoad() == 110 })
	time.Sleep(20 * time.Millisecond)
	if later.isDone() || waiting.isDone() {
		t.Fatal("a call was admitted past the process bound, or overtook one that waits")
	}
	first.release()
	first.release() // once
	if granted, err := waiting.wait(t); err != nil || granted.bytes != 100 {
		t.Fatalf("the waiting call: %v", err)
	}
	if granted, err := later.wait(t); err != nil || granted.bytes != 10 {
		t.Fatalf("the later call: %v", err)
	}
	if w.ArgumentLoad() != 110 || a.leases.admittedArgumentLoad() != 10 || b.leases.admittedArgumentLoad() != 100 {
		t.Fatalf("the process counts %d bytes", w.ArgumentLoad())
	}

	// A call whose context ends while it waits for the process leaves both counts.
	cancelled, cancel := context.WithCancel(ctx)
	gone := async(func() (*leaseAdmission, error) { return a.leases.admitArguments(cancelled, 100) })
	eventually(t, func() bool { return a.leases.admittedArgumentLoad() == 110 })
	cancel()
	if _, err := gone.wait(t); !errors.Is(err, context.Canceled) {
		t.Fatalf("a cancelled wait: %v", err)
	}
	if a.leases.admittedArgumentLoad() != 10 || w.ArgumentLoad() != 110 {
		t.Fatal("a cancelled call is still counted")
	}

	// A closing connection: its waiting calls fail, its admitted calls leave the process's
	// count, and the calls of the other connection behind them are admitted.
	behind := async(func() (*leaseAdmission, error) { return a.leases.admitArguments(ctx, 100) })
	eventually(t, func() bool { return a.leases.admittedArgumentLoad() == 110 })
	closing := async(func() (*leaseAdmission, error) { return b.leases.admitArguments(ctx, 40) })
	eventually(t, func() bool { return b.leases.admittedArgumentLoad() == 140 })
	b.Close()
	_, err = closing.wait(t)
	expectError(t, err, core.Management, core.TransferFailed, "Connection closed.")
	if granted, err := behind.wait(t); err != nil || granted.bytes != 100 {
		t.Fatalf("the call behind the closed connection's: %v", err)
	}
	if w.ArgumentLoad() != 110 {
		t.Fatalf("the process counts %d bytes after the close", w.ArgumentLoad())
	}
}

// ---- sessions ---------------------------------------------------------------------------------

func TestEveryHandleIsDeadOnceItsSessionHasClosed(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	ctx := timeout(t)
	tensor := counting(2, 3)
	ids := register(t, pair.server, nil, tensor)
	handle := hold(t, pair.client, ids[0], tensor, heldResult)
	_, err := handle.LoadTensor(ctx, nil)
	must(t, err)
	session := pair.client.leases.sessionToken()
	if !pair.client.leases.isSessionHandle(handle) || !pair.client.leases.isSession(session) {
		t.Fatal("the handle is not of the session in progress")
	}

	pair.server.Close()
	eventually(t, pair.client.isDone)
	if !handle.IsDead() || !handle.IsEnded() || pair.client.leases.isSessionHandle(handle) || pair.client.leases.isSession(session) {
		t.Fatal("a handle outlived its session")
	}
	_, err = handle.LoadTensor(ctx, nil)
	expectError(t, err, core.Management, core.TransferFailed, "Lease 1 belongs to a session that has closed.")
	_, err = handle.RegionTensor(ctx, []int{0, 0}, []int{1, 1})
	expectError(t, err, core.Management, core.TransferFailed, "Lease 1 belongs to a session that has closed.")
	handle.Release() // sends nothing
	if _, err := pair.client.leases.createHandle(&data.LeaseRef{LeaseID: 3, Head: data.HeadOf(tensor)}, heldResult); err == nil {
		t.Fatal("a handle was made after the close")
	}
	if _, err := pair.client.leases.ownedLeaseRef(2); err == nil {
		t.Fatal("a lease outlived its session")
	}
}

func TestALoadInFlightFailsWithTransferFailedAtTheClose(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{}, Config{})
	unsent := fakeUnsent(pair.server, 1024)
	tensor := counting(8, 8)
	ids := register(t, pair.server, nil, tensor)
	handle := hold(t, pair.client, ids[0], tensor, heldResult)
	unsent.Store(1000)
	load := async(func() (data.AnyTensor, error) { return handle.LoadTensor(timeout(t), nil) })
	eventually(t, func() bool { return pair.server.leases.waitingReads() > 0 })
	pair.client.Close()
	_, err := load.wait(t)
	expectError(t, err, core.Management, core.TransferFailed, "Connection closed.")
	if pair.client.leases.outstandingReads() != 0 || pendingRequests(pair.client) != 0 {
		t.Fatal("a read outlived the close")
	}
	eventually(t, func() bool { return pair.server.leases.ownedCount() == 0 && pair.server.leases.waitingReads() == 0 })
}

// ---- settings and declarations ----------------------------------------------------------------

func TestTheLeaseSettingsHaveTheDefaultsOfTheDocument(t *testing.T) {
	defaults := NewConnection(Config{}).LeaseSettings()
	want := LeaseSettings{
		MaximumArgumentLoad: 256 << 20, MaximumResultLoad: 256 << 20, MaximumLeasedBytes: 256 << 20,
		MaximumLeases: 1024, LeaseIdleTimeout: 60 * time.Second, MaximumPendingLeaseReads: 64,
		LeaseCopies: LeaseCopiesResults, LeaseReadWindow: 4, LeaseStallTimeout: 30 * time.Second,
	}
	if defaults != want || DefaultLeaseSettings() != want {
		t.Fatalf("the defaults are %+v", defaults)
	}
	if NewConnection(Config{}).InlineTensorLimit() != 0 {
		t.Fatal("InlineTensorLimit is set by default")
	}
	// The process bounds are 1 GiB each by default (docs/review-follow-ups.md, item 3).
	if leased, arguments := resourceWarehouseBounds(t); leased != 1<<30 || arguments != 1<<30 ||
		resource.DefaultProcessMaximumLeasedBytes != 1<<30 || resource.DefaultProcessMaximumArgumentLoad != 1<<30 {
		t.Fatalf("the process bounds are %d and %d by default", leased, arguments)
	}
	w := resource.NewWarehouse(nil)
	w.SetMaximumArgumentLoad(-1)
	if w.MaximumArgumentLoad() != 0 {
		t.Fatal("a negative process bound")
	}

	// In a configuration a negative value is no bound; on a connection 0 is.
	c := NewConnection(Config{InlineTensorLimit: 1000, LeaseConfig: LeaseConfig{
		MaximumLeases: 3, LeaseIdleTimeout: 5 * time.Millisecond, LeaseStallTimeout: -1, MaximumArgumentLoad: -1,
	}})
	got := c.LeaseSettings()
	if c.InlineTensorLimit() != 1000 || got.MaximumLeases != 3 || got.LeaseIdleTimeout != 5*time.Millisecond ||
		got.LeaseStallTimeout != 0 || got.MaximumArgumentLoad != 0 || got.MaximumResultLoad != 256<<20 {
		t.Fatalf("the settings are %+v", got)
	}
	got.LeaseReadWindow, got.MaximumLeases = 0, -5
	c.SetLeaseSettings(got)
	if s := c.LeaseSettings(); s.LeaseReadWindow != 1 || s.MaximumLeases != 0 {
		t.Fatalf("the settings were set to %+v", s)
	}
	c.SetInlineTensorLimit(-1)
	if c.InlineTensorLimit() != 0 {
		t.Fatal("a negative inline limit")
	}

	// A server's values are the defaults of its connections.
	pair := startLeasePair(t, ServerConfig{InlineTensorLimit: 4096, LeaseConfig: LeaseConfig{MaximumLeases: 7}}, Config{})
	if pair.server.InlineTensorLimit() != 4096 || pair.server.LeaseSettings().MaximumLeases != 7 ||
		pair.client.LeaseSettings().MaximumLeases != 1024 {
		t.Fatal("the server's settings did not reach its connection")
	}
}

func resourceWarehouseBounds(t *testing.T) (leased, arguments int64) {
	t.Helper()
	node := host(t, ServerConfig{})
	return node.warehouse.MaximumLeasedBytes(), node.warehouse.MaximumArgumentLoad()
}

func TestATensorLeaseIsDeclaredAsTheTensorItStandsFor(t *testing.T) {
	for _, c := range []struct {
		lease, tensor reflect.Type
		element       data.TruIdentifier
	}{
		{reflect.TypeOf((*TensorLease[float32])(nil)), reflect.TypeOf((*data.Tensor[float32])(nil)), data.TruFloat32},
		{reflect.TypeOf((*TensorLease[int64])(nil)), reflect.TypeOf((*data.Tensor[int64])(nil)), data.TruInt64},
		{reflect.TypeOf((*TensorLease[data.BFloat16])(nil)), reflect.TypeOf((*data.Tensor[data.BFloat16])(nil)), data.TruBFloat16},
	} {
		element, ok := data.TensorLeaseElementOf(c.lease)
		if !ok || element != c.element {
			t.Fatalf("%v stands for %v", c.lease, element)
		}
		if got, want := data.TruOf(c.lease, nil), data.TruOf(c.tensor, nil); !got.Match(want) || got.String() != want.String() {
			t.Fatalf("%v is declared %v, %v is %v", c.lease, got, c.tensor, want)
		}
	}
	if _, ok := data.TensorLeaseElementOf(reflect.TypeOf((*data.Tensor[float32])(nil))); ok {
		t.Fatal("a tensor is a lease")
	}
	// Every element type has its handle.
	for _, element := range []data.TruIdentifier{data.TruBool, data.TruUInt8, data.TruInt8, data.TruUInt16, data.TruInt16,
		data.TruFloat16, data.TruBFloat16, data.TruUInt32, data.TruInt32, data.TruUInt64, data.TruInt64, data.TruFloat32, data.TruFloat64} {
		head, err := data.NewTensorHead(element, 2)
		must(t, err)
		handle := newTensorLease(&heldRecord{id: 1, head: head})
		if got := handle.(data.TensorLeaseType).TensorElement(); got != element {
			t.Fatalf("the handle of %v stands for %v", element, got)
		}
	}
}
