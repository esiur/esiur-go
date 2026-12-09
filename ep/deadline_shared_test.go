package ep

import (
	"context"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
	"github.com/esiur/esiur-go/security"
)

// What a ctx that ends does not end: the requests that keep this side and the peer agreed on what
// is attached and subscribed to (attach, detach, subscribe, unsubscribe). The ctx bounds the wait
// for them only.

// knows gives the connection the type Scripted, 99, with a tensor, a string and an event, and type
// 98, whose use panics.
func (s *scriptedPeer) knows(r *RemoteResource) {
	info := *r.typeDef.Info
	info.Events = []data.EventDefInfo{{MemberDefInfo: data.MemberDefInfo{Index: 0, Name: "changed"}, ArgumentType: data.T.String}}
	r.typeDef = resource.NewTypeDef(&info)
	s.c.mu.Lock()
	defer s.c.mu.Unlock()
	s.c.typedefs[99] = r.typeDef
	s.c.typedefs[98] = &resource.TypeDef{}
}

// attached replies to an attach with a Scripted whose weights are a head of two rows.
func (s *scriptedPeer) attached(id uint32) {
	s.t.Helper()
	head, err := data.NewTensorHead(data.TruFloat32, 2, 2)
	must(s.t, err)
	var snapshot []byte
	for _, part := range []any{uint64(10), time.Now().UTC(), head, uint64(3), time.Now().UTC(), "a"} {
		snapshot = append(snapshot, data.MustCompose(part)...)
	}
	s.reply(id, uint64(99), scriptedGeneration, uint64(10), "sys/scripted", uint8(0), snapshot)
}

func (s *scriptedPeer) attach(ctx context.Context, id uint32) *settled[*RemoteResource] {
	return async(func() (*RemoteResource, error) { return s.c.Attach(ctx, id) })
}

func ended[T any](t *testing.T, s *settled[T], want error) {
	t.Helper()
	if _, err := s.wait(t); err != want {
		t.Fatalf("it ended with %v, want %v", err, want)
	}
}

func TestADeadlineThatCutsTheAttachOfAnArgumentLeavesItToOtherCalls(t *testing.T) {
	n := startTimed(t, Config{}, security.AllowAll{})
	_, r := scripted(t)
	n.knows(r)
	theirs := data.ResourceID{ID: 9}
	first := n.call("take", ms(100), theirs)
	attach, _ := n.next(packet.AttachResource)
	// Two calls that wait for the same attach, one with no deadline.
	second := n.call("take", nil, theirs)
	n.late(first, 100)
	if len(n.replies(second)) != 0 {
		t.Fatal("the deadline of one call ended another")
	}
	n.attached(attach)
	third := n.call("take", ms(5000), theirs)
	for _, id := range []uint32{second, third} {
		if p := n.answer(id); p.Action != packet.ReplyCompleted {
			t.Fatalf("call %d was answered 0x%X", id, p.Action)
		}
	}
	n.once(first)
	if n.timed.runs() != 2 {
		t.Fatalf("%d calls ran", n.timed.runs())
	}
}

func TestACtxThatEndsDoesNotEndTheAttachOthersWaitFor(t *testing.T) {
	peer, r := scripted(t)
	peer.knows(r)
	peer.c.SetMaximumTensorSize(1 << 20)
	ctx, cancel := context.WithCancel(context.Background())
	first := peer.attach(ctx, 8)
	id, _ := peer.next(packet.AttachResource)
	second := peer.attach(untimed(t), 8)
	if !peer.quiet() {
		t.Fatal("a resource being attached was attached to again")
	}
	cancel()
	ended(t, first, context.Canceled)

	// loads answers the attach, and the two reads of the tensor that end it.
	loads := func(id uint32, meanwhile func()) {
		t.Helper()
		peer.attached(id)
		one, _ := peer.next(packet.GetPropertyRegion)
		two, _ := peer.next(packet.GetPropertyRegion)
		meanwhile()
		peer.reply(one, uint64(10), rowOf(1, 2))
		peer.reply(two, uint64(10), rowOf(3, 4))
	}
	loads(id, func() {})
	proxy, err := second.wait(t)
	must(t, err)
	again, err := peer.c.Attach(untimed(t), 8)
	if err != nil || again != proxy || !peer.quiet() {
		t.Fatalf("attaching again gave %v, %v", again, err)
	}

	// Nor does one that ends while the tensor loads, after the attach was answered, undo it.
	ctx, cancel = context.WithCancel(context.Background())
	first = peer.attach(ctx, 9)
	id, _ = peer.next(packet.AttachResource)
	loads(id, func() {
		cancel()
		ended(t, first, context.Canceled)
		if !peer.quiet() {
			t.Fatal("something was sent")
		}
	})
	if proxy, err = peer.c.Attach(untimed(t), 9); err != nil {
		t.Fatal(err)
	}
	eventually(t, func() bool { return proxy.TensorState("weights") == TensorLoaded })
	if !peer.quiet() {
		t.Fatal("the resource was attached again")
	}
}

func TestAnAttachThatFailsEndsForAllAndIsUndoneBeforeTheNext(t *testing.T) {
	peer, r := scripted(t)
	peer.knows(r)
	peer.c.SetMaximumTensorSize(1 << 20)

	// The tensors cannot be loaded: it is detached, and a new attach waits for that.
	first := peer.attach(untimed(t), 8)
	id, _ := peer.next(packet.AttachResource)
	peer.attached(id)
	one, _ := peer.next(packet.GetPropertyRegion)
	peer.next(packet.GetPropertyRegion)
	peer.fail(one, core.RuntimeException, "no")
	detach, _ := peer.next(packet.DetachResource)
	second := peer.attach(untimed(t), 8)
	if !peer.quiet() || first.isDone() {
		t.Fatal("the next attach did not wait for the detach")
	}
	peer.reply(detach, nil)
	for _, attach := range []*settled[*RemoteResource]{first, second} {
		_, err := attach.wait(t)
		expectError(t, err, core.Exception, core.RuntimeException, "no")
	}
	next := peer.attach(untimed(t), 8)
	id, _ = peer.next(packet.AttachResource)
	peer.fail(id, core.ResourceNotFound, "gone")
	_, err := next.wait(t)
	expectError(t, err, core.Exception, core.ResourceNotFound, "gone")

	// A panic fails those who wait, and leaves nothing for the next to wait for.
	panics := peer.attach(untimed(t), 8)
	id, _ = peer.next(packet.AttachResource)
	peer.reply(id, uint64(98), scriptedGeneration, uint64(10), "sys/scripted", uint8(0))
	if _, err = panics.wait(t); err == nil {
		t.Fatal("an attach that panicked did not fail")
	}

	// The close of the connection ends it.
	closed := peer.attach(untimed(t), 8)
	peer.next(packet.AttachResource)
	peer.c.NetworkClose(peer)
	_, err = closed.wait(t)
	expectError(t, err, core.Management, core.HostNotReachable, "Connection closed.")
	peer.c.mu.Lock()
	defer peer.c.mu.Unlock()
	if len(peer.c.attaching) != 0 || len(peer.c.needed) != 0 {
		t.Fatal("the attach left something behind")
	}
}

func TestADetachThatWasCutIsSeenThrough(t *testing.T) {
	peer, r := scripted(t)
	peer.knows(r)
	cut := func() uint32 {
		t.Helper()
		ctx, cancel := context.WithCancel(context.Background())
		detach := async(func() (any, error) { return nil, r.Detach(ctx) })
		id, _ := peer.next(packet.DetachResource)
		cancel()
		ended(t, detach, context.Canceled)
		return id
	}

	// The node refused it: the proxy stays.
	id := cut()
	again := peer.attach(untimed(t), scriptedID)
	peer.fail(id, core.NotAllowed, "no")
	if proxy, err := again.wait(t); err != nil || proxy != r || !peer.quiet() {
		t.Fatalf("after a detach that was refused, attaching gave %v, %v", proxy, err)
	}

	// Attaching again waits for the detach, and asks the node anew.
	id = cut()
	again = peer.attach(untimed(t), scriptedID)
	if !peer.quiet() || again.isDone() {
		t.Fatal("an attach did not wait for the detach in flight")
	}
	peer.reply(id, nil)
	id, _ = peer.next(packet.AttachResource)
	peer.attached(id)
	proxy, err := again.wait(t)
	if err != nil || proxy == r {
		t.Fatalf("after a detach, attaching gave %v, %v", proxy, err)
	}

	// With nobody waiting, the proxy is dropped all the same.
	r = proxy
	peer.reply(cut(), nil)
	eventually(t, func() bool {
		peer.c.mu.Lock()
		defer peer.c.mu.Unlock()
		return peer.c.attached[scriptedID] == nil && len(peer.c.detaching) == 0
	})
}

func TestASubscriptionThatWasCutIsSeenThrough(t *testing.T) {
	peer, r := scripted(t)
	peer.knows(r)
	type listening = *settled[func(context.Context) error]
	listen := func(ctx context.Context) listening {
		return async(func() (func(context.Context) error, error) { return r.OnEvent(ctx, "changed", func(any) {}) })
	}
	subscribed := func(id uint32) { peer.reply(id, scriptedGeneration, uint64(10)) }
	waits := func(l listening) {
		t.Helper()
		if !peer.quiet() || l.isDone() {
			t.Fatal("a subscription did not wait for the request in flight")
		}
	}

	// Subscribe: the next listener finds the event subscribed to.
	ctx, cancel := context.WithCancel(context.Background())
	first := listen(ctx)
	id, _ := peer.next(packet.Subscribe)
	cancel()
	ended(t, first, context.Canceled)
	second := listen(untimed(t))
	waits(second)
	subscribed(id)
	stop, err := second.wait(t)
	must(t, err)
	if !peer.quiet() {
		t.Fatal("the event was subscribed to twice")
	}

	// Unsubscribe: the next listener finds it not subscribed to.
	ctx, cancel = context.WithCancel(context.Background())
	stopping := async(func() (any, error) { return nil, stop(ctx) })
	id, _ = peer.next(packet.Unsubscribe)
	cancel()
	ended(t, stopping, context.Canceled)
	third := listen(untimed(t))
	waits(third)
	peer.reply(id, nil)
	id, _ = peer.next(packet.Subscribe)
	subscribed(id)
	stop, err = third.wait(t)
	must(t, err)
	stopping = async(func() (any, error) { return nil, stop(untimed(t)) })
	id, _ = peer.next(packet.Unsubscribe)
	peer.reply(id, nil)
	ended(t, stopping, nil)

	// A subscription nobody waits for any more is undone.
	ctx, cancel = context.WithCancel(context.Background())
	last := listen(ctx)
	id, _ = peer.next(packet.Subscribe)
	cancel()
	ended(t, last, context.Canceled)
	subscribed(id)
	id, _ = peer.next(packet.Unsubscribe)
	peer.reply(id, nil)
	eventually(t, func() bool { r.mu.Lock(); defer r.mu.Unlock(); return len(r.subscribed) == 0 })
	if !peer.quiet() {
		t.Fatal("something more was sent")
	}
}
