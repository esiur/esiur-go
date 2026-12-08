package ep

import (
	"context"
	"encoding/hex"
	"errors"
	"reflect"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
)

// The wire of docs/tensor-arguments.md as a connection speaks it: the call value with its
// Leases item, both argument forms, the Leased reply, the new codes, and the chunk bound of an
// encrypted session.

func TestTheCodesOfLeases(t *testing.T) {
	if packet.GetLeaseRegion != 0x07 || packet.ReplyLeased != 0x03 || packet.LeaseEnded != 0x0C {
		t.Fatal("the lease codes moved")
	}
	if core.LeaseNotFound != 48 || core.TransferFailed != 49 ||
		core.LeaseNotFound.String() != "LeaseNotFound" || core.TransferFailed.String() != "TransferFailed" {
		t.Fatalf("LeaseNotFound is %d and TransferFailed %d", core.LeaseNotFound, core.TransferFailed)
	}
	for action, targets := range map[uint8]int{packet.InvokeFunction: 2, packet.StaticCall: 2, packet.ProcedureCall: 1} {
		if n, ok := packet.CallTargetCount(action); !ok || n != targets || !packet.IsLeasedAnswerable(action) {
			t.Fatalf("request 0x%02X has %d targets", action, n)
		}
	}
	if _, ok := packet.CallTargetCount(packet.GetPropertyRegion); ok || packet.IsLeasedAnswerable(packet.GetPropertyRegion) ||
		!packet.IsLeasedAnswerable(packet.IndirectCall) {
		t.Fatal("only a call is answered Leased")
	}
	if !knownRequest(packet.GetLeaseRegion) || knownRequest(0x16) || knownRequest(0x17) || !knownReply(packet.ReplyLeased) {
		t.Fatal("GetLeaseRegion and Leased are codes of protocol version 2")
	}
}

// sentValue waits for the next request the scripted connection sent and returns its id and the
// bytes of its value.
func (s *scriptedPeer) sentValue(action uint8) (uint32, []byte) {
	s.t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		s.mu.Lock()
		if s.seen < len(s.sent) {
			p := s.sent[s.seen]
			s.seen++
			s.mu.Unlock()
			if p.Method != packet.MethodRequest || p.Action != action || p.Tdu == nil {
				s.t.Fatalf("the connection sent method %d action 0x%02X, want request 0x%02X", p.Method, p.Action, action)
			}
			return p.CallbackID, p.Tdu.Bytes()
		}
		s.mu.Unlock()
		if time.Now().After(deadline) {
			s.t.Fatalf("the connection did not send request 0x%02X", action)
		}
		time.Sleep(time.Millisecond)
	}
}

func TestACallCarriesItsArgumentsAndLeases(t *testing.T) {
	peer, _ := scripted(t)
	ctx := timeout(t)
	type answer struct {
		value any
		err   error
	}
	call := func(f func() (any, error)) chan answer {
		done := make(chan answer, 1)
		go func() {
			v, err := f()
			done <- answer{v, err}
		}()
		return done
	}
	expect := func(action uint8, target []any, args any) uint32 {
		t.Helper()
		id, value := peer.sentValue(action)
		want, leases, err := (&data.Composer{}).ComposeCallRequest(target, args, 1)
		if err != nil || len(leases) != 0 {
			t.Fatal(err)
		}
		if hex.EncodeToString(value) != hex.EncodeToString(want) || value[len(value)-1] != 0x00 {
			t.Fatalf("request 0x%02X carries %x, want %x", action, value, want)
		}
		return id
	}

	// [ResourceId, Index, Arguments, Leases]; Leases is Null when no argument is leased.
	done := call(func() (any, error) { return peer.c.Invoke(ctx, 7, 2, "x", int32(5)) })
	id := expect(packet.InvokeFunction, []any{uint32(7), uint16(2)}, []any{"x", int32(5)})
	peer.reply(id, "ok")
	if r := <-done; r.err != nil || r.value != "ok" {
		t.Fatalf("the call answered %v, %v", r.value, r.err)
	}

	// The indexed form: a TypedMap<UInt8, Dynamic>, never the dynamic Map.
	done = call(func() (any, error) { return peer.c.InvokeIndexed(ctx, 7, 2, map[uint8]any{3: "x", 0: true}) })
	id, value := peer.sentValue(packet.InvokeFunction)
	read, err := data.NewParser(nil).ParseCallValue(value, 0, 2, 1)
	if err != nil || read.Form != data.CallIndexed || !reflect.DeepEqual(read.Indexes, []int{0, 3}) ||
		!reflect.DeepEqual(read.Positional(), []any{true, nil, nil, "x"}) {
		t.Fatalf("the indexed call reads as %+v (%v)", read, err)
	}
	peer.reply(id, nil)
	if r := <-done; r.err != nil {
		t.Fatal(r.err)
	}

	done = call(func() (any, error) { return peer.c.StaticCall(ctx, 0x1122334455667788, 3) })
	id = expect(packet.StaticCall, []any{uint64(0x1122334455667788), uint16(3)}, []any{})
	peer.reply(id, nil)
	<-done
	done = call(func() (any, error) { return peer.c.ProcedureCall(ctx, "train", "x") })
	id = expect(packet.ProcedureCall, []any{"train"}, []any{"x"})
	peer.reply(id, nil)
	<-done

	// A Leased reply whose value has no head fails the call with ParseError, and ends it.
	done = call(func() (any, error) { return peer.c.Invoke(ctx, 7, 2) })
	id, _ = peer.sentValue(packet.InvokeFunction)
	peer.feed(packet.ComposeReply(packet.ReplyLeased, id, data.MustCompose([]any{"no head", []uint32{2}})))
	r := <-done
	if code, message := messageOf(t, r.err); code != core.ParseError || message != data.LeaseErrors.NoHead {
		t.Fatalf("a Leased reply without a head: %v", r.err)
	}

	// A Leased reply to a request that is not a call fails it with ParseError, and ends it.
	head, _ := data.NewTensorHead(data.TruFloat32, 2, 3)
	lease, _ := data.NewLeaseRef(2, head)
	reply, _, err := (&data.Composer{}).ComposeLeasedReply(lease, 0)
	must(t, err)
	done = call(func() (any, error) { return peer.c.Request(ctx, packet.Query, "sys") })
	id, _ = peer.next(packet.Query)
	peer.feed(packet.ComposeReply(packet.ReplyLeased, id, reply))
	r = <-done
	if code, message := messageOf(t, r.err); code != core.ParseError || message != "A Leased reply answers a call of a function that does not stream." {
		t.Fatalf("a Leased reply to a query: %v", r.err)
	}
	peer.c.mu.Lock()
	pending := len(peer.c.requests)
	peer.c.mu.Unlock()
	if pending != 0 || peer.isClosed() {
		t.Fatalf("%d requests pending, closed %v", pending, peer.isClosed())
	}
}

// A head in Completed or in a Chunk is a value that cannot be decoded: the request fails with
// ParseError, never ParserLimitExceeded, and the connection stays open (docs/tensor-arguments.md,
// "Where a head is valid").
func TestAHeadInCompletedOrAChunkFailsTheRequestWithParseError(t *testing.T) {
	peer, _ := scripted(t)
	ctx := timeout(t)
	large, _ := data.NewTensorHead(data.TruFloat32, 4096, 1024) // 16 MiB: above every limit
	for name, send := range map[string]func(id uint32){
		"as the value of Completed":     func(id uint32) { peer.reply(id, large) },
		"inside the value of Completed": func(id uint32) { peer.reply(id, []any{"x", large}) },
		"as a Chunk": func(id uint32) {
			peer.feed(packet.ComposeReply(packet.ReplyChunk, id, data.MustCompose(large)))
		},
	} {
		done := make(chan error, 1)
		go func() {
			_, err := peer.c.RequestWith(ctx, packet.InvokeFunction, RequestOptions{OnChunk: func(any) {}}, uint32(7), uint16(0), []any{}, nil)
			done <- err
		}()
		id, _ := peer.next(packet.InvokeFunction)
		send(id)
		err := <-done
		if code, message := messageOf(t, err); code != core.ParseError ||
			message != "Tensor<Float32>[4096,1024] requires 16777216 content bytes; none follow the descriptor." {
			t.Fatalf("a head %s: %v", name, err)
		}
		peer.c.mu.Lock()
		pending := len(peer.c.requests)
		peer.c.mu.Unlock()
		if pending != 0 || peer.isClosed() {
			t.Fatalf("a head %s: %d requests pending, closed %v", name, pending, peer.isClosed())
		}
	}
}

func TestACallerRefusesAnInlineTensorThePeerWouldNotAllocate(t *testing.T) {
	node := host(t, ServerConfig{})
	ctx := timeout(t)
	c, err := Connect(ctx, node.tcp, Config{})
	must(t, err)
	defer c.Close()
	greeter, err := c.Get(ctx, "sys/greeter")
	must(t, err)
	// Inside a list a tensor cannot be a head (docs/tensor-arguments.md, "Sender: head or inline",
	// rule 5): one the peer would not allocate fails the call locally.
	large := data.MustTensor([]int{5 << 20}, make([]uint8, 5<<20))
	_, err = c.Invoke(ctx, greeter.InstanceID(), 0, []any{large})
	var e *core.Error
	if !errors.As(err, &e) || e.Type != core.Management || e.Code != core.ParserLimitExceeded ||
		e.Message != "Composed tensor would allocate 5242880 bytes at the peer, exceeding its advertised 4194304-byte limit." {
		t.Fatalf("a tensor above the peer's allocation limit: %v", err)
	}
	if !c.IsConnected() {
		t.Fatal("the connection closed")
	}
}

// rawCall sends a call whose value is composed as given, past the checks of the caller.
func rawCall(ctx context.Context, c *Connection, action uint8, value []byte) (any, error) {
	p := &pending{done: make(chan reply, 1), resolve: true}
	id, err := c.startComposed(action, p, value)
	if err != nil {
		return nil, err
	}
	return c.await(ctx, id, p)
}

func TestANodeReadsTheCallValue(t *testing.T) {
	node := host(t, ServerConfig{})
	ctx := timeout(t)
	c, err := Connect(ctx, node.tcp, Config{})
	must(t, err)
	defer c.Close()
	greeter, err := c.Get(ctx, "sys/greeter")
	must(t, err)
	greet, _ := greeter.TypeDef().FindFunction("greet")
	add, _ := greeter.TypeDef().FindFunction("add")
	target := []any{greeter.InstanceID(), uint16(greet.Index)}

	// Both forms of the arguments.
	if v, err := c.Invoke(ctx, greeter.InstanceID(), greet.Index, "list"); err != nil || v != "Hi list" {
		t.Fatalf("the list form: %v, %v", v, err)
	}
	if v, err := c.InvokeIndexed(ctx, greeter.InstanceID(), add.Index, map[uint8]any{1: int32(40), 0: int32(2)}); err != nil || v != int8(42) {
		t.Fatalf("the indexed form: %#v, %v", v, err)
	}

	refused := func(what string, value []byte, code core.ExceptionCode, message string) {
		t.Helper()
		_, err := rawCall(ctx, c, packet.InvokeFunction, value)
		var e *core.Error
		if !errors.As(err, &e) || e.Type != core.Management || e.Code != code || (message != "" && e.Message != message) {
			t.Fatalf("%s: %v", what, err)
		}
	}
	compose := func(items ...any) []byte { return data.MustCompose(items) }
	refused("a bare argument", compose(target[0], target[1], "x", nil), core.ParseError, data.LeaseErrors.Arguments)
	refused("a dynamic map of arguments", compose(target[0], target[1], data.Map{{Key: uint8(0), Value: "x"}}, nil),
		core.ParseError, data.LeaseErrors.Arguments)
	refused("no Leases item", compose(target[0], target[1], []any{"x"}), core.ParseError, data.LeaseErrors.CallItems(3, 4))
	refused("an empty Leases list", compose(target[0], target[1], []any{"x"}, []uint32{}), core.ParseError, data.LeaseErrors.LeasesEmpty)
	refused("ids without a head", compose(target[0], target[1], []any{"x"}, []uint32{2}), core.ParseError, data.LeaseErrors.LeasesCount(1, 0))

	// A head beside Leases Null: the moved headRejects/as-an-argument.
	head, _ := data.NewTensorHead(data.TruFloat32, 2, 3)
	refused("a head beside Leases Null", compose(target[0], target[1], []any{head}, nil), core.ParseError, data.LeaseErrors.LeasesNull(1))
	// A head anywhere else in an argument is a value that cannot be decoded.
	refused("a head in a list in an argument", compose(target[0], target[1], []any{[]any{head}}, []uint32{2}), core.ParseError,
		"Tensor<Float32>[2,3] requires 24 content bytes; none follow the descriptor.")

	// An inline argument above this node's allocation limit: ParserLimitExceeded, not ParseError.
	large := data.MustTensor([]int{5 << 20}, make([]uint8, 5<<20))
	refused("an inline tensor above the allocation limit", compose(target[0], target[1], []any{large}, nil), core.ParserLimitExceeded, "")

	// The connection stays open, and a correct call still answers.
	if v, err := c.Invoke(ctx, greeter.InstanceID(), greet.Index, "again"); err != nil || v != "Hi again" {
		t.Fatalf("after the refusals: %v, %v", v, err)
	}
}

func TestAChunkIsBoundedByTheEncryptedRecordLimits(t *testing.T) {
	c := NewConnection(Config{Parser: &ParserConfig{
		MaximumPacketSize: 8 << 20, MaximumAllocationSize: 4 << 20, MaximumCollectionItems: 65536,
		MaximumTypeMetadataDepth: 64, MaximumEncryptedRecordSize: 24000,
	}})
	c.mu.Lock()
	c.remoteHeaders = map[uint8]any{
		packet.HeaderMaximumPacketSize: uint32(8 << 20), packet.HeaderMaximumAllocationSize: uint32(4 << 20),
		packet.HeaderMaximumEncryptedRecordSize: uint32(20001),
	}
	c.mu.Unlock()
	if got := c.chunkBytes(); got != DefaultTensorChunkSize {
		t.Fatalf("a chunk of a plain session is %d bytes", got)
	}
	c.encryptionActive.Store(true)
	if got := c.chunkBytes(); got != 10000 {
		t.Fatalf("a chunk of an encrypted session is %d bytes, want half the smaller record limit", got)
	}
}
